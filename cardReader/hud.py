"""Draw the reader's overlay on top of the camera feed, for the browser page's video.

    * seat outlines: the dealer strip and the player arc, each labelled with its
      display name (else its id), centred just below the midpoint of the zone's
      top-most edge. It moves down where the zone narrows towards that edge,
      is shortened with ".." when it still crosses the outline, and is left
      out of a zone too small for any of it. In
      edit mode (key E) every corner gets a white handle, every edge a '+' to add
      a corner, and the zone last clicked is tinted; the page lists the mouse controls.
    * every corner index the detector sees: a box in the card's colour when the
      tracker has matched it to a confirmed card, even on a frame that misreads
      its name; otherwise a thin grey box, not matched to a confirmed card yet
      (key G hides these). An unmatched box too weak to start a track (below
      Hud.start_confidence) is not drawn
    * a tag on each card of the round, above the topmost box bound to that card (the
      tracker's resolved state, never the card's name): its name, the rank followed by the
      suit's shape, or BACK for a face-down card. Key N (Hud.show_order, off
      at start) puts its placement number in a yellow badge before the name.
      A hidden (covered) card keeps a grey tag where it was last seen. With
      two or three decks, a held copy (placed beside a card of its name, not
      counted yet) has a magenta "?" after its name.
    * bottom bar: the main keys, the source ("cam 1"), fps, detect milliseconds, the preprocess mode
      and its milliseconds ("showing raw" when the raw camera frame is shown,
      key Shift+V), and short messages such as "new round"
    * "no signal: press C to reconnect" across the video when the camera has
      stopped sending frames

The count, the Cards Left grid, and the hands are on the browser page (cardReader/sidebar/),
which uses DealtCards, count_cue, seat_title, KEY_LIST, and EDIT_HELP from here.

Colours follow the cards: red for hearts and diamonds, white for spades and
clubs, amber for face-down cards. Text and line sizes scale with the frame
width so the overlay stays readable from 720p to 4K.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from .blackjack import DEFAULT_COUNT_SYSTEM, count_lean
from .cards import Card, Detection
from .deck import BACK, RANKS, RED_SUITS, SUITS, rank_of, suit_of
from .seats import DEALER, MAX_PLAYERS, SeatLayout, ZoneEditor

FONT = cv2.FONT_HERSHEY_DUPLEX
PANEL = (25, 25, 25)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREY = (150, 150, 150)
DIM = (95, 95, 95)
RED = (70, 70, 255)
GREEN = (90, 220, 90)
AMBER = (0, 190, 255)
BADGE = (0, 220, 255)
SEAT_LINE = (255, 220, 120)
DUPLICATE = (255, 60, 255)
HELD_MARK = "?"  # drawn in DUPLICATE after the name, a space apart, on the video tag of a held copy
# the bottom bar
KEYS = "[R] round    [X] rescan    [Shift+R] shoe    [< >] turn    [E] zones    [Q] quit"
# Related keys sit together, in the order of the browser page's key groups (sidebar/snapshot.py KEY_GROUPS).
KEY_LIST = [(f"1-{MAX_PLAYERS}", "players"), ("R", "new round"), ("X", "rescan round"), ("U", "undo last card"),
            ("M", "merge cards"), ("Shift+R", "new shoe"), (f"Shift+1-{MAX_PLAYERS}", "split seat"),
            ("G", "grey boxes"), ("N", "placement numbers"),
            ("P", "preprocess mode"), ("Shift+V", "raw or enhanced"), ("< >", "turn view"),
            ("C Shift+C", "camera: retry, next"), ("Q", "quit"), ("E", "edit zones"), ("S", "save frame")]
SPLIT_KEYS = "!@#$%"  # Shift+1 to Shift+5 on a US layout: split or join P1 to P5
EDIT_HELP = ["drag a corner: reshape", "drag a +: add a corner", "right-click a corner: remove it",
             "drag inside: move the zone", "right-click inside: reset the zone", "E: save and lock"]
NO_SIGNAL = "no signal: press C to reconnect"
CUE_SEPARATOR = " \u00b7 "  # a middle dot between the count cue's halves
GRID_RANKS = RANKS[1:] + RANKS[:1]  # 2 to 10, J, Q, K, A: the rows of the Cards Left grid
# Suit symbols built from filled shapes, since OpenCV text has no suit glyphs. Units are the
# symbol's half-height, centred on 0: circles are (x, y, radius), polygons lists of (x, y).
SUIT_SHAPES = {
    "S": ([(-0.48, 0.22, 0.48), (0.48, 0.22, 0.48)],
          [[(0, -1), (-0.94, 0.12), (0.94, 0.12)], [(0, 0.2), (-0.35, 1), (0.35, 1)]]),
    "H": ([(-0.48, -0.4, 0.5), (0.48, -0.4, 0.5)], [[(-0.96, -0.25), (0.96, -0.25), (0, 1)]]),
    "D": ([], [[(0, -1), (0.75, 0), (0, 1), (-0.75, 0)]]),
    "C": ([(0, -0.52, 0.42), (-0.5, 0.14, 0.42), (0.5, 0.14, 0.42)], [[(0, -0.1), (-0.35, 1), (0.35, 1)]]),
}




@dataclass
class DealtCards:
    """What the Cards Left grid shows. Names are face labels such as "10H".

    locked and pending count copies per name; a set counts each of its names once."""
    locked: Counter = field(default_factory=Counter)   # copies counted before this round began
    pending: Counter = field(default_factory=Counter)  # copies counted this round
    duplicates: set[str] = field(default_factory=set)  # reported as a duplicate this shoe
    unrevealed: int = 0                                # face-down cards dealt and never turned over
    decks: int = 1                                     # copies of each card in the shoe

    def __post_init__(self):
        self.locked, self.pending = Counter(self.locked), Counter(self.pending)

    @classmethod
    def from_tracker(cls, tracker) -> DealtCards:
        """The shoe's cards as a CardTracker holds them."""
        return cls(tracker.locked_copies, tracker.pending_copies, tracker.shoe_duplicates, tracker.shoe_unrevealed,
                   tracker.cfg.decks)

    def state(self, name: str) -> str:
        """The grid state of one face name: "pending" when a copy was counted this round, else
        "locked" when one was counted earlier, else "unseen"."""
        if self.pending[name]:
            return "pending"
        if self.locked[name]:
            return "locked"
        return "unseen"

    def seen(self, name: str) -> int:
        """Copies of the name counted this shoe, at most decks (fewer decks chosen mid-shoe)."""
        return min(self.locked[name] + self.pending[name], self.decks)

    def copies_left(self, name: str) -> int:
        return self.decks - self.seen(name)

    def unseen(self) -> list[str]:
        """Every copy the Cards Left grid shows as unseen, in grid order, a name once per copy left:
        the cards still to come, the face-down cards never revealed among them."""
        names = [rank + suit for rank in GRID_RANKS for suit in SUITS]
        return [name for name in names for _ in range(self.copies_left(name))]

    def left(self, ranks) -> int:
        """How many copies of these ranks are unseen, as the Cards Left grid counts them."""
        return sum(self.copies_left(rank + suit) for rank in ranks for suit in SUITS)


def card_colour(label: str):
    if label == BACK:
        return AMBER
    return RED if suit_of(label) in RED_SUITS else WHITE


def count_cue(true: float, system: str = DEFAULT_COUNT_SYSTEM) -> tuple[str, tuple]:
    """What a true count in the COUNT_SYSTEMS entry system says about the cards left and whom they
    favour (blackjack.count_lean), in words, and its colour: "high cards left" (or "even deck" at 0)
    with "house still ahead" (amber) below the system's player_edge_at, "high cards left" with
    "favours player" (green) from it, and "low cards left" with "favours dealer" (red) below 0.
    The halves are joined by CUE_SEPARATOR, a middle dot."""
    lean = count_lean(true, system)
    if lean == "dealer":
        return CUE_SEPARATOR.join(["low cards left", "favours dealer"]), RED
    cards = "high cards left" if true > 0 else "even deck"
    if lean == "player":
        return CUE_SEPARATOR.join([cards, "favours player"]), GREEN
    return CUE_SEPARATOR.join([cards, "house still ahead"]), AMBER


def status_text(fps: float, stage_ms: dict[str, float] | None, capture_mode: bool,
                preprocess: str = "off", showing_raw: bool = False, camera: str = "") -> str:
    """The right end of the bottom bar: the source's label (Camera.label, such as "cam 1") when
    given, fps, the smoothed detect milliseconds, the preprocess mode and its milliseconds, and
    "showing raw" when the video shows the raw camera frame instead of the preprocessed one the
    detector gets."""
    stage_ms = stage_ms or {}
    detect_ms, preprocess_ms = stage_ms.get("detect", 0.0), stage_ms.get("preprocess", 0.0)
    status = f"{fps:4.1f} fps  detect {detect_ms:.1f} ms  prep {preprocess} {preprocess_ms:.1f} ms"
    if camera:
        status = f"{camera}  {status}"
    if showing_raw:
        status += "  showing raw"
    if capture_mode:
        status = "CAPTURE MODE (no model)    " + status
    return status


def seat_title(seat: str, names: dict[str, str] | None = None) -> str:
    """How a seat id is shown: its display name from names if it has one, else DEALER or the id."""
    if names and seat in names:
        return names[seat]
    return "DEALER" if seat == DEALER else seat


def _top_of_overlap(tags: list[tuple], rect: tuple) -> int | None:
    """Top edge of the first tag rectangle that overlaps rect, or None. Rectangles are (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = rect
    for left, top, right, bottom in tags:
        if x1 < right and x2 > left and y1 < bottom and y2 > top:
            return top
    return None




class Hud:
    def __init__(self, start_confidence: float = 0.0):
        """start_confidence: an unmatched box scoring below this is not drawn, as it can start no
        track (TrackerConfig.start_confidence)."""
        self.start_confidence = start_confidence
        self._message = ""
        self._message_until = 0.0
        self._unsent_flash: tuple[str, float] | None = None
        self.show_unmatched = True  # False: thin grey boxes are not drawn (key G)
        self.show_order = False     # True: video tags carry the placement number badge (key N)
        self._to_image = None       # the draw's reference-view-to-frame map, if any (see draw)

    def flash(self, text: str, seconds: float = 1.5):
        """Show a short message above the bottom bar."""
        self._message, self._message_until = text, time.time() + seconds
        self._unsent_flash = (text, seconds)

    def pop_flash(self) -> tuple[str, float] | None:
        """The latest (text, seconds) passed to flash since the last call, or None. For the
        browser dashboard, which must show each message once even if it lasts under a frame."""
        unsent, self._unsent_flash = self._unsent_flash, None
        return unsent

    def draw(self, frame: np.ndarray, dets: list[Detection], cards: list[Card], fps: float,
             layout: SeatLayout, capture_mode: bool = False, editor: ZoneEditor | None = None,
             stage_ms: dict[str, float] | None = None, no_signal: bool = False,
             preprocess: str = "off", showing_raw: bool = False,
             bound: list[Card | None] | None = None, seat_names: dict[str, str] | None = None,
             camera: str = "", to_image=None) -> np.ndarray:
        """Return the frame with the overlay and the bottom bar, the frame's size. The frame is not changed.

        cards: every card of the round, hidden ones included, in placement order.
        bound: per detection, in the order of dets, the confirmed card it belongs to or None
        (CardTracker.bound). A bound box takes its card's colour even when this frame misreads
        its name; any other box is thin grey, drawn only while show_unmatched is set and only
        when it scores at least start_confidence. A detection without an entry, or every
        detection when bound is None, is not bound.
        editor: the zone editor, drawn with handles while it is active.
        stage_ms: smoothed milliseconds per stage; "detect" and "preprocess" go in the bottom bar.
        no_signal: the camera has stopped sending frames; says so over the video.
        preprocess, showing_raw: the preprocess mode, and whether `frame` is the raw camera
        frame rather than the preprocessed one; both are named in the bottom bar.
        seat_names: display names by seat id (Reader.seat_names) for the zone labels; a seat
        without one shows its id (DEALER for the dealer).
        camera: the source's label (Camera.label), shown first in the bottom bar's status.
        to_image: maps a point of the reference view (cards, zones) into this frame, (x, y) -> (x, y), while
        the camera's registration is not the identity (cameraModel.Calibration.to_image); None: the same."""
        view = frame.copy()
        W = view.shape[1]
        self.s = min(max(W / 1600, 0.6), 2.5)  # 1.2 at 1080p, 2.4 at 4K
        self.thick = max(1, round(2 * self.s))
        self.pad = round(10 * self.s)
        self.r = round(15 * self.s)

        self._to_image = to_image
        if to_image is not None:  # zones live in the reference view: draw them where this frame shows them
            layout = SeatLayout(layout.players, layout.width, layout.height,
                                [np.array([to_image(x, y) for x, y in seat.polygon]).round().astype(np.int32)
                                 for seat in layout.seats])
        editing = editor is not None and editor.active
        self._seat_outlines(view, layout, editor if editing else None, seat_names or {})
        bound = bound or []
        for i, det in enumerate(dets):
            card = bound[i] if i < len(bound) else None
            x1, y1, x2, y2 = map(int, det.box)
            if card is not None:
                cv2.rectangle(view, (x1, y1), (x2, y2), card_colour(card.label), self.thick)
            elif self.show_unmatched and det.conf >= self.start_confidence:
                cv2.rectangle(view, (x1, y1), (x2, y2), GREY, 1)

        placed: list[tuple] = []
        for card in cards:
            box = None if card.hidden else self._card_box(card, dets, bound)
            placed.append(self._card_tag(view, card, box, placed))
        if no_signal:
            self._no_signal(view)
        self._bottom_bar(view, status_text(fps, stage_ms, capture_mode, preprocess, showing_raw, camera), capture_mode)
        return view

    def _text(self, img, text, org, scale, colour):
        cv2.putText(img, text, (int(org[0]), int(org[1])), FONT, scale * self.s, colour, self.thick, cv2.LINE_AA)

    def _size(self, text, scale):
        (w, h), base = cv2.getTextSize(text, FONT, scale * self.s, self.thick)
        return w, h, base

    def _fit(self, text: str, max_w: int, scale) -> str:
        """text, or as much of it as fits in max_w pixels followed by "..", keeping at least one character."""
        for cut in self._cuts(text):
            if self._size(cut, scale)[0] <= max_w:
                return cut
        return text[:1] + ".."

    @staticmethod
    def _cuts(text: str):
        """text, then ever shorter cuts of it ending in "..", down to its first character."""
        yield text
        for end in range(len(text) - 1, 0, -1):
            yield text[:end].rstrip() + ".."

    def _panel(self, img, x1, y1, x2, y2, alpha=0.7, colour=PANEL):
        H, W = img.shape[:2]
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
        if x2 <= x1 or y2 <= y1:
            return
        roi = img[y1:y2, x1:x2]
        img[y1:y2, x1:x2] = (roi * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)

    def _badge(self, img, number, cx, cy, colour=BADGE, scale=0.6):
        cv2.circle(img, (int(cx), int(cy)), self.r, colour, -1, cv2.LINE_AA)
        w, h, _ = self._size(str(number), scale)
        self._text(img, str(number), (cx - w // 2, cy + h // 2), scale, (0, 0, 0))

    def _name_size(self, label: str, scale) -> tuple[int, int, int]:
        """Width, height, and baseline of a card name as _name draws it at this text scale."""
        if label == BACK:
            return self._size(label, scale)
        w, h, base = self._size(rank_of(label), scale)
        return w + h // 4 + h, h, base  # the rank, a gap, then a suit shape as wide as the text is tall

    def _name(self, img, label: str, x, cy, scale, colour) -> int:
        """A card name from x, centred vertically on cy, all in colour: BACK as the word, a face
        card as its rank followed by its suit's shape. Returns its width."""
        width, h, _ = self._name_size(label, scale)
        if label == BACK:
            self._text(img, label, (x, cy + h // 2), scale, colour)
            return width
        self._text(img, rank_of(label), (x, cy + h // 2), scale, colour)
        r = max(1, h // 2)
        self._suit_glyph(img, suit_of(label), round(x + width - h / 2), round(cy), r, colour)
        return width

    def _held_mark(self, img, x, cy, scale) -> int:
        """HELD_MARK in DUPLICATE from x, centred vertically on cy. Returns its width."""
        w, h, _ = self._size(HELD_MARK, scale)
        self._text(img, HELD_MARK, (x, cy + h // 2), scale, DUPLICATE)
        return w

    def _chip(self, img, card: Card, x, cy):
        """Badge + card name at (x, centre y). Hidden cards are drawn greyed out. Returns its width."""
        badge, colour = (DIM, GREY) if card.hidden else (BADGE, card_colour(card.label))
        self._badge(img, card.order, x + self.r, cy, badge)
        w = self._name(img, card.label, x + 2 * self.r + self.pad // 2, cy, 0.8, colour)
        return 2 * self.r + self.pad // 2 + w

    def _seat_outlines(self, img, layout: SeatLayout, editor: ZoneEditor | None, names: dict[str, str]):
        """Each zone's outline and its display name (from names, else its id), the name centred
        under the midpoint of the zone's top-most edge."""
        for i, seat in enumerate(layout.seats):
            colour = AMBER if seat.name == DEALER else SEAT_LINE
            if editor is not None and editor.selected == i:
                tint = img.copy()
                cv2.fillPoly(tint, [seat.polygon], BADGE)
                cv2.addWeighted(tint, 0.18, img, 0.82, 0, dst=img)
                colour = BADGE
            line = self.thick if editor is not None else max(1, self.thick // 2)
            cv2.polylines(img, [seat.polygon], True, colour, line, cv2.LINE_AA)
            self._zone_label(img, seat.polygon, seat_title(seat.name, names), colour)
        if editor is None:
            return
        r = max(6, editor.handle_radius() // 2)  # drawn smaller than the grab area
        for seat in layout.seats:
            for cx, cy in ZoneEditor.midpoints(seat.polygon):  # '+': drag to add a corner
                plus_r = max(4, r * 2 // 3)
                cv2.circle(img, (int(cx), int(cy)), plus_r, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.line(img, (int(cx) - plus_r + 3, int(cy)), (int(cx) + plus_r - 3, int(cy)), BADGE, 2, cv2.LINE_AA)
                cv2.line(img, (int(cx), int(cy) - plus_r + 3), (int(cx), int(cy) + plus_r - 3), BADGE, 2, cv2.LINE_AA)
            for cx, cy in seat.polygon:  # corners: drag to move, right-click to remove
                cv2.circle(img, (int(cx), int(cy)), r, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (int(cx), int(cy)), r - 2, WHITE, -1, cv2.LINE_AA)

    def _zone_label(self, img, polygon: np.ndarray, title: str, colour):
        """title on a dark panel, centred on the midpoint of the polygon's top-most edge (the edge
        whose midpoint is highest) and just below it, low enough to clear a tilted edge. Where the
        outline cuts into the panel (sides closing in, or a notch in an edited zone), the panel
        moves down, its top at most to the zone's middle height; a title
        that fits nowhere there is shortened and ends in "..". Nothing is drawn when no cut fits."""
        starts = polygon.astype(float)
        ends = np.roll(starts, -1, axis=0)
        midpoints = (starts + ends) / 2
        top = int(np.argmin(midpoints[:, 1]))
        (ax, ay), (bx, by), (mid_x, mid_y) = starts[top], ends[top], midpoints[top]
        slope = abs(by - ay) / abs(bx - ax) if bx != ax else 0.0
        lowest_top = (starts[:, 1].min() + starts[:, 1].max()) / 2
        half_pad = self.pad // 2
        for cut in self._cuts(title):
            w, h, _ = self._size(cut, 0.6)
            x = round(mid_x - w / 2)
            # start below where the tilted edge crosses the panel's left or right side
            panel_top = mid_y + slope * (w / 2 + half_pad) + half_pad
            while True:
                y = round(panel_top + h + half_pad)
                panel = (x - half_pad, y - h - half_pad, x + w + half_pad, y + half_pad)
                if self._inside(polygon, panel):
                    self._panel(img, *panel, 0.6)
                    self._text(img, cut, (x, y), 0.6, colour)
                    return
                panel_top += self.pad
                if panel_top > lowest_top:
                    break

    @staticmethod
    def _inside(polygon: np.ndarray, rect: tuple) -> bool:
        """Whether the whole of rect (x1, y1, x2, y2) lies inside or on the polygon, a concave one
        included: its corners pass the exact point test and every pixel it covers is filled."""
        x1, y1, x2, y2 = rect
        contour = polygon.reshape(-1, 1, 2)
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if not all(cv2.pointPolygonTest(contour, (float(cx), float(cy)), False) >= 0 for cx, cy in corners):
            return False
        mask = np.zeros((y2 - y1 + 1, x2 - x1 + 1), np.uint8)
        cv2.fillPoly(mask, [(polygon - (x1, y1)).astype(np.int32)], 1)
        return bool(mask.all())

    @staticmethod
    def _suit_glyph(img, suit: str, cx: int, cy: int, r: int, colour=None):
        """The suit's symbol, r pixels from its centre to its top, in colour (default: the suit's colour)."""
        colour = colour or (RED if suit in RED_SUITS else WHITE)
        circles, polygons = SUIT_SHAPES[suit]
        for dx, dy, radius in circles:
            centre = (round(cx + dx * r), round(cy + dy * r))
            cv2.circle(img, centre, max(1, round(radius * r)), colour, -1, cv2.LINE_AA)
        for polygon in polygons:
            points = np.array([(cx + dx * r, cy + dy * r) for dx, dy in polygon]).round().astype(np.int32)
            cv2.fillPoly(img, [points], colour, cv2.LINE_AA)
    @staticmethod
    def _card_box(card: Card, dets: list[Detection], bound: list[Card | None]):
        """The box of this frame the card's tag sits on: the topmost of the detections bound to this
        card (bound, per detection, from CardTracker.bound), whatever name each reads. None when no
        detection is bound to it, so the tag stays at its last position. A card's name never picks
        its boxes: two cards of one name each keep their own tag."""
        mine = [det for det, owner in zip(dets, bound, strict=False) if owner is card]
        if not mine:
            return None
        return min(mine, key=lambda det: det.box[1]).box

    def _card_tag(self, img, card: Card, box, tags):
        """The card's name, after its placement badge while show_order is set and followed by
        HELD_MARK while the card is held, just above the card's topmost corner index (below it
        if there is no room).
        tags: tags already drawn; this one stacks above any it would cover. Returns its rectangle."""
        H, W = img.shape[:2]
        w, h, base = self._name_size(card.label, 0.8)
        badge_w = 2 * self.r + self.pad // 2 if self.show_order else 0
        space_w = self._size(" ", 0.8)[0]
        mark_w = space_w + self._size(HELD_MARK, 0.8)[0] if card.held else 0
        tag_w = self.pad // 2 + badge_w + w + mark_w + self.pad
        tag_h = max(2 * self.r, h + base) + self.pad
        gap = self.pad // 2
        if box is None:  # hidden, or not detected this frame: use the last known position
            x, y = (card.x, card.y) if self._to_image is None else self._to_image(card.x, card.y)
            box = (x, y, x, y)
        x = int(min(max(box[0], 0), W - tag_w))
        y = int(box[1] - gap - tag_h)
        if y < 0:
            y = int(box[3] + gap)
        # Moving above one tag can cover another, so repeat once per tag at most.
        for _ in range(len(tags) + 1):
            covered_top = _top_of_overlap(tags, (x, y, x + tag_w, y + tag_h))
            if covered_top is None:
                break
            above = covered_top - tag_h - gap
            if above < 0:
                break  # no room above it: stay put
            y = above
        y = int(min(max(y, 0), H - tag_h))
        self._panel(img, x, y, x + tag_w, y + tag_h, alpha=0.8)
        if self.show_order:
            drawn_w = self._chip(img, card, x + self.pad // 2, y + tag_h // 2)
        else:
            colour = GREY if card.hidden else card_colour(card.label)
            drawn_w = self._name(img, card.label, x + self.pad // 2, y + tag_h // 2, 0.8, colour)
        if card.held:
            self._held_mark(img, x + self.pad // 2 + drawn_w + space_w, y + tag_h // 2, 0.8)
        return x, y, x + tag_w, y + tag_h

    def _no_signal(self, img):
        """The no-signal message in a dark panel across the middle of the video."""
        H, W = img.shape[:2]
        scale = min(1.2, 0.8 * W / self._size(NO_SIGNAL, 1.0)[0])  # shrink to fit a small video
        w, h, base = self._size(NO_SIGNAL, scale)
        x, y = (W - w) // 2, (H + h) // 2
        self._panel(img, x - 2 * self.pad, y - h - 2 * self.pad, x + w + 2 * self.pad, y + base + 2 * self.pad, 0.85)
        self._text(img, NO_SIGNAL, (x, y), scale, AMBER)

    def _bottom_bar(self, img, status: str, capture_mode: bool):
        """Keys and the status (fps, timings) across the bottom of the video; messages centred above it."""
        H, W = img.shape[:2]
        _, kh, base = self._size(KEYS, 0.5)
        bar_h = kh + base + 2 * self.pad
        self._panel(img, 0, H - bar_h, W, H, alpha=0.75)
        ty = H - self.pad - base
        self._text(img, KEYS, (self.pad, ty), 0.5, WHITE)
        status_w = self._size(status, 0.5)[0]
        self._text(img, status, (W - status_w - self.pad, ty), 0.5, AMBER if capture_mode else GREY)

        if self._message and time.time() < self._message_until:
            mw, mh, mb = self._size(self._message, 0.9)
            x = (W - mw) // 2
            y2 = H - bar_h - self.pad
            self._panel(img, x - 2 * self.pad, y2 - mh - mb - 2 * self.pad, x + mw + 2 * self.pad, y2, alpha=0.85)
            self._text(img, self._message, (x, y2 - self.pad - mb), 0.9, BADGE)
