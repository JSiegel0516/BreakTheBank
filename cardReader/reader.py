"""What the reader does with each frame and each key press.

read.py owns the camera, the browser page's server, and the command line; this class owns
everything in between, so it can be driven in a test without either:

    reader = Reader(tracker, layout, hud, seats_file, frames_dir, log=csv_writer)
    events = reader.process(frame, detections, now)  # tracker -> seats -> print, log, flash
    keep_going = reader.handle_key(key, frame)     # the keys listed in hud.KEY_LIST (C is read.py's)
    reader.rename_seat("P1", "Ann")                # from the browser page; "" restores P1
    reader.split_seat("P1"), reader.join_seat("P1") # from the browser page; keys Shift+1-5 toggle_split
    reader.double_hand("P1", "2")                  # the page's Double toggle on a hand ("" for an unsplit seat)
    reader.set_count_system("uston_apc")           # from the browser page's dropdown: recounts the shoe
    reader.cycle_decks()                           # from the browser page's deck button: 1 -> 2 -> 3 -> 1
    reader.undo_last()                             # key U: take back the card placed last this round
    reader.merge_cards("4", "2")                   # the page's merge fields, or key M then 4 Enter 2 Enter

reader.count_system is the blackjack.COUNT_SYSTEMS id reader.count is made in.
The running count printed with each placed card and logged in the CSV follows it.
reader.decks is the decks in the shoe, from the tracker's config; the count's
cards left start from 52 per deck. cycle_decks changes it and recounts the
cards already seen. reader.count.cards_left is the cards still in the shoe,
which the true count divides by once floored and turned into decks or half-decks
(ShoeCount.units_left); cards_left_text() gives what every display shows,
the unseen copies with the face-down cards among them named beside it.

reader.shoe_log (shoeLog.ShoeLog) records each closed round of the shoe with the
count as it ended, the counting system of that count, and the player hands it held, each with its
settled result and whether the page's Double toggle marked it (double_hand). A round closes on
the tracker's round_over event and on key R; Shift+R clears the record. Undo and merge rewrite the
open round and close nothing; rescan drops its results and doubled marks, keeps its hands, and closes nothing.
Hands are noted every frame (after the tracker moves
the cards, so a frame that resizes the layout is noted with the cards' new positions), after any table
change made between frames (a layout, split, join, or merge, a completed zone edit: a released drag or
a right-click), and as R closes the round. A card the tracker removes freezes the result of the hand it
was in first (ShoeLog.freeze), so the hands the dealer collects keep what they settled. Each hand's
decisions (hit, double, split, stand) are scored against the tip the page last showed for its cards,
which the page reports once it has drawn it (note_tips).

reader.seat_names maps seat ids to display names, loaded from and saved to the
seats file and shared by every player count. They are for people only: events
are printed and logged with the seat ids, so evaluate.py reads any run.

A player seat holding a pair can be split into two hands (see table.py). The
split is for the totals and hints only: both hands keep the seat id in the
terminal and the CSV log. Every split is cleared by keys R, X, Shift+R, a
change of player count, and the end of a round.

reader.preprocess (key P) and reader.show_enhanced (key Shift+V) tell read.py
how to preprocess each frame for the detector and which frame to show.
reader.rotation (keys < and >) is how many quarter turns clockwise read.py
turns each camera frame before anything else sees it. A turn moves the
tracker's cards with the frame and reloads the seat layout for the turned size.

Events are printed as they happen and appended to the CSV log as
    time, frame, event, order, card, seat, running_count, x, y
A duplicate event (a card whose name already has every copy dealt, one per
deck; see tracker.py for the placement and rename rules) and a removed
event (a card hidden too long) are logged like the rest, with the card's seat
where it was last seen; neither changes the count. With more than one deck,
a held event follows the placed event of a second copy beside a card of its
name: it is on the table but not in the count. A counted event, printed with
the running count, marks it counted at last. Key X (rescan) logs one
rescan row, with the running count after the rescan and no card, so
evaluate.py reads the round again under the same number. A rescan before the
round's first card logs nothing, since there is nothing to read again.
Key U logs an undo row: the card taken back, with its number, name, seat, and
position, and the running count after it. A merge logs a merge row: the card
folded in, with its number, seat, and position, but the number of the card it
joined in the card column. The tracker's own merged event (a card renamed to the
name of a card beside it, one card read twice) is printed with the running count
and logged as the same merge row. evaluate.py scores an undone card as never
placed and a merged card as the card it joined.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .blackjack import COUNT_SYSTEMS, DEFAULT_COUNT_SYSTEM, MAX_DECKS, ShoeCount, is_pair, shoe_count
from .calibrationTemplate import CalibrationSession
from .cameraModel import (
    CALIBRATION_MODES,
    Calibration,
    incompatibilities,
    load_camera_profile,
    refine,
    save_camera_profile,
)
from .cardGeometry import CardPose
from .cards import Card, Detection, Event
from .deck import BACK
from .hud import SPLIT_KEYS, DealtCards, Hud, seat_title
from .preprocess import MODES
from .sceneRegistration import SceneRegistration
from .seats import DEALER, MAX_PLAYERS, SeatLayout, ZoneEditor, load_seat_names, save_seat_names
from .shoeLog import ShoeLog
from .table import Table
from .tracker import CardTracker

LOG_HEADER = ["time", "frame", "event", "order", "card", "seat", "running_count", "x", "y"]
MAX_NAME_LENGTH = 16  # characters in a seat's display name
ENTER_KEYS = (13, 10, 32)  # cv2.waitKey codes that end a typed merge number: Enter (macOS, Linux) and space
BACKSPACE_KEYS = (8, 127)
ESCAPE_KEY = 27
REFINE_EVERY = 30        # frames between automatic calibration refinements (cameraModel.refine)
LAST_GOOD = "last good"  # the camera profile Apply saves and Last good restores


class Reader:
    def __init__(self, tracker: CardTracker, layout: SeatLayout, hud: Hud,
                 seats_file: Path, frames_dir: Path, log=None, preprocess: str = "off", rotation: int = 0,
                 count_system: str = DEFAULT_COUNT_SYSTEM, motion: bool = False):
        """preprocess: the starting preprocess mode, one of preprocess.MODES (key P cycles it).
        rotation: the starting turn in clockwise quarter turns, 0 to 3 (settings.CAMERA_ROTATION // 90).
        count_system: the starting COUNT_SYSTEMS id (settings.COUNT_SYSTEM); set_count_system changes it.
        motion: follow camera motion from each frame's table texture (settings.MOTION_COMPENSATION)."""
        self.tracker, self.hud, self.log = tracker, hud, log
        self.seats_file, self.frames_dir = Path(seats_file), Path(frames_dir)
        self.editor = ZoneEditor(layout)
        self.table = Table(layout)
        self.count_system = count_system  # the COUNT_SYSTEMS id every count is made in
        self.count: ShoeCount = self._recount()
        self.preprocess = preprocess  # read.py preprocesses each frame with this mode before detection
        self.show_enhanced = True     # False: the video shows the raw camera frame instead (key Shift+V)
        self.rotation = rotation % 4  # read.py turns each camera frame this many quarter turns clockwise
        self.seat_names = load_seat_names(self.seats_file)  # seat id -> display name, for renamed seats only
        self.merge_typing: list[str] | None = None  # after key M: the card numbers typed so far, else None
        self.shoe_log = ShoeLog()  # this shoe's closed rounds: the count and the hands played in each
        # the camera layers (cameraModel): boxes reach the tracker in the reference view, so a nudged camera
        # does not move the table under the cards and zones
        self.calibration = Calibration(card_profile=tracker.cfg.profile.name)
        self.calibrating: CalibrationSession | None = None  # the template on a paused frame, while calibrating
        self.motion = SceneRegistration() if motion else None  # measures the registration each frame
        self.last_detections: list[Detection] = []          # the last frame's boxes, in image pixels
        self.stage_ms: dict[str, float] = {}  # the last process(): registration, tracker and state milliseconds
        self.cameras_file = self.seats_file.with_name("cameras.json")  # named camera profiles, beside the zones

    @property
    def layout(self) -> SeatLayout:
        return self.table.layout

    @property
    def decks(self) -> int:
        """Decks in the shoe, held by the tracker's config (settings.DECKS at start-up)."""
        return self.tracker.cfg.decks

    def _recount(self) -> ShoeCount:
        return shoe_count(self.counted_cards(), decks=self.decks, unrevealed=self.tracker.shoe_unrevealed,
                          system=self.count_system)

    def counted_cards(self) -> list[str]:
        """tracker.shoe_seen with each name kept at most `decks` times, its first copies.

        After fewer decks are chosen mid-shoe the tracker keeps every copy it saw, so a
        later return to more decks counts them again; only the count leaves out the extra
        copies, as the Cards Left grid and the odds do (hud.DealtCards.seen)."""
        copies: Counter = Counter()
        counted = []
        for name in self.tracker.shoe_seen:
            copies[name] += 1
            if copies[name] <= self.decks:
                counted.append(name)
        return counted

    def new_shoe(self):
        """Start a new shoe after a reshuffle (key Shift+R): the count goes back to 0, every split is
        cleared, and the shoe log forgets its rounds."""
        self.tracker.new_shoe()
        self.table.clear_splits()
        self.shoe_log.clear()
        self.count = self._recount()
        print("--- new shoe: count reset ---")
        self.hud.flash("new shoe: count reset to 0")

    def set_count_system(self, system: str) -> bool:
        """Count in another COUNT_SYSTEMS entry from now on, recounting the cards already seen this
        shoe; prints and flashes the new running count. Returns False, with a message and nothing
        changed, for an unknown system id."""
        if system not in COUNT_SYSTEMS:
            self.hud.flash(f"no counting system {system!r}", 2.5)
            return False
        self.count_system = system
        self.count = self._recount()
        name = COUNT_SYSTEMS[system].name
        print(f"--- counting with {name}: running count {self.count.running:+d} ---")
        self.hud.flash(f"counting with {name}")
        return True

    def cycle_decks(self) -> int:
        """Use the next deck count, 1 -> 2 -> ... -> MAX_DECKS -> 1, from the browser page's button.

        The cards already seen this shoe are recounted against the new shoe; nothing is cleared
        (Shift+R starts a new shoe). Copies of a name beyond the new deck count stay in the
        tracker but leave the count until more decks are chosen again. Prints and flashes the
        new deck count. Returns it."""
        return self.set_decks(self.decks % MAX_DECKS + 1)

    def set_decks(self, decks: int) -> int:
        """Use `decks` decks in the shoe (1 to MAX_DECKS), recounting as cycle_decks does. Returns it."""
        self.tracker.cfg = replace(self.tracker.cfg, decks=decks)
        self.count = self._recount()
        shoe = f"{decks} deck{'s' if decks > 1 else ''}"
        print(f"--- {shoe}: running count {self.count.running:+d}, {self.cards_left_text()} ---")
        self.hud.flash(shoe)
        return decks

    def cards_left_text(self) -> str:
        """Cards left for the terminal, as the page shows them: the unseen copies
        (hud.DealtCards.unseen), then the face-down cards never revealed among them when there
        are any, e.g. "99 cards left, 2 face down"."""
        dealt = DealtCards.from_tracker(self.tracker)
        text = f"{len(dealt.unseen())} cards left"
        return f"{text}, {dealt.unrevealed} face down" if dealt.unrevealed else text

    def set_layout(self, layout: SeatLayout):
        """Swap the seat layout everywhere it is held (an operator's change: players, a turn, a camera
        switch), and note the hands it makes with the cards where they are now (note_hands)."""
        self._swap_layout(layout)
        self.note_hands()

    def _swap_layout(self, layout: SeatLayout):
        self.table.layout = self.editor.layout = layout
        self.editor.selected = None

    def note_tips(self, shown: list[tuple[str, int | None, str | None, list[int]]]):
        """Note the tips a page drew, so the shoe log scores each hand's next decision against the tip
        shown for its cards (ShoeLog.show_tip). shown: (seat, part, the tip's play or None, the hand's card
        numbers) per player hand with cards, from the page's tips_shown action (read.note_shown_tips)."""
        for seat, part, play, orders in shown:
            self.shoe_log.show_tip(seat, part, play, orders)

    def note_hands(self):
        """Note the hands on the table now in the shoe log's open round. process does this every frame,
        after the tracker update; a change to the table between frames (a layout, split, join, merge, or
        completed zone edit while the camera sends nothing) calls it too, so the round records the hands
        the page showed. read.py calls it before each page snapshot it publishes while zones are edited on
        a stale camera, so a hand a drag shows, then moves off before its release, still counts."""
        self.shoe_log.observe(self.table.hands(self.tracker.round))

    def process(self, frame: np.ndarray, dets: list[Detection], now: float | None = None) -> list[Event]:
        """Feed one frame's detections to the tracker and report what changed.

        now: the frame's capture time in seconds, passed to CardTracker.update (None: one nominal frame on).
        Follows a change of frame size by rescaling the seat layout. Prints each
        event, freezes the shoe log's result for the hand of a removed card, flashes "round over" on
        the overlay, clears every split and closes the shoe log's round, and appends a row per event
        to the CSV log if there is one. The hands on the table are then noted in the shoe log's open
        round. Returns the tracker's events for this frame. Sets stage_ms."""
        start = time.perf_counter()
        h, w = frame.shape[:2]
        if (w, h) != (self.layout.width, self.layout.height):
            # not set_layout: the cards still have the old frame's positions until the tracker updates,
            # and noting hands now could drop a split whose seeds sit near a zone's edge (Table.seeds)
            self._swap_layout(self.layout.resized(w, h))
        self.last_detections = dets
        if self.motion is not None and not self.calibration.locked:   # a locked calibration keeps its registration
            self.calibration.registration = self.motion.update(frame, dets)
        registered = time.perf_counter()
        events = self.tracker.update([self.calibration.to_reference_detection(det) for det in dets], now)
        if self.tracker.frame % REFINE_EVERY == 0:
            refine(self.calibration, self.tracker.span_estimate, (w / 2, h / 2))
        tracked = time.perf_counter()
        self.count = self._recount()
        for event in events:
            card = event.card
            seat = self.table.seat_of(card) if card else None
            seat_text = f"({seat})" if seat else ""
            counted = event.kind in ("placed", "renamed", "merged", "counted")
            count_text = f"count {self.count.running:+d}" if counted else ""
            print(event, seat_text, count_text)
            if event.kind == "removed":
                self.shoe_log.freeze(card.order)
            if event.kind == "round_over":
                self.table.clear_splits()
                self.shoe_log.close(self.count)
                self.hud.flash("round over: table cleared")
            if event.kind == "merged":  # logged as the operator's merge is, so evaluate.py scores it the same way
                self.hud.flash(f"#{card.order} {card.label} was #{event.into.order} {event.into.label} read twice: "
                               "merged", 2.5)
                self._log("merge", event.frame, card, card_text=str(event.into.order))
            else:
                self._log(event.kind, event.frame, card)
        self.note_hands()
        done = time.perf_counter()
        self.stage_ms = {"registration": 1000 * (registered - start), "tracker": 1000 * (tracked - registered),
                         "state": 1000 * (done - tracked)}
        return events

    def _log(self, kind: str, frame: int, card: Card | None = None, card_text: str | None = None):
        """Append one row to the CSV log, if there is one, with the running count now. A card fills
        order, card (its label, or card_text when given), its seat, x, and y; without one they are empty."""
        if not self.log:
            return
        if card is None:
            self.log.writerow([f"{time.time():.3f}", frame, kind, "", "", "", self.count.running, "", ""])
            return
        seat = self.table.seat_of(card) or ""
        label = card.label if card_text is None else card_text
        self.log.writerow([f"{time.time():.3f}", frame, kind, card.order, label, seat, self.count.running,
                           round(card.x), round(card.y)])

    def handle_key(self, k: int, frame: np.ndarray) -> bool:
        """Act on a key code (typed on the page, or a page button's key). Returns False when the reader should quit.

        frame: the camera frame as turned by rotation, before preprocessing; S saves it, and
        < and > turn from its size. After M, keys type the merge first (see type_merge_key)."""
        if self.merge_typing is not None and self.type_merge_key(k):
            return True
        if k == ord("q"):
            return False
        if ord("1") <= k <= ord(str(MAX_PLAYERS)):
            self.set_players(k - ord("0"), frame.shape[1], frame.shape[0])
        elif k in map(ord, SPLIT_KEYS):
            self.toggle_split(f"P{SPLIT_KEYS.index(chr(k)) + 1}")
        elif k == ord("e"):
            self.toggle_edit()
        elif k == ord("g"):
            self.hud.show_unmatched = not self.hud.show_unmatched
            self.hud.flash("unmatched boxes shown" if self.hud.show_unmatched else "unmatched boxes hidden")
        elif k == ord("n"):
            self.hud.show_order = not self.hud.show_order
            self.hud.flash("placement numbers shown" if self.hud.show_order else "placement numbers hidden")
        elif k == ord("r"):
            self.new_round()
            self.hud.flash("new round: numbering restarts at 1")
        elif k == ord("x"):
            self.note_hands()   # the shoe log keeps hands collected by now, even those still hidden
            placed_this_round = self.tracker.rescan()
            self.table.clear_splits()
            self.shoe_log.rescan()
            self.count = self._recount()
            print("--- rescan: this round is read again ---")
            self.hud.flash("rescan: reading this round again")
            # R logs nothing, so a rescan row before this round's first card would drop the round R ended.
            if placed_this_round:
                self._log("rescan", self.tracker.frame)
        elif k == ord("u"):
            self.undo_last()
        elif k == ord("m"):
            self.merge_typing = [""]
            self._flash_merge_typing()
        elif k == ord("R"):
            self.new_shoe()
        elif k == ord("p"):
            self.preprocess = MODES[(MODES.index(self.preprocess) + 1) % len(MODES)]
            self.hud.flash(f"preprocess: {self.preprocess}")
        elif k == ord("V"):
            self.show_enhanced = not self.show_enhanced
            self.hud.flash("showing the frame the detector sees" if self.show_enhanced
                           else "showing the raw camera frame")
        elif k == ord("s"):
            self.save_frame(frame)
        elif k == ord(">"):
            self.turn(1, frame.shape[1], frame.shape[0])
        elif k == ord("<"):
            self.turn(-1, frame.shape[1], frame.shape[0])
        return True

    def new_round(self):
        """Start a new round (key R): numbering restarts at 1, the shoe count is kept, splits are cleared,
        and the shoe log closes the round if a card was placed in it, with the hands on the table now
        noted first, since R can come with no detection frame since the last change."""
        self.note_hands()
        self.tracker.new_round()
        self.table.clear_splits()
        self.shoe_log.close(self.count)
        print("--- new round ---")

    def undo_last(self) -> Card | None:
        """Take back the card placed last this round (key U, see CardTracker.undo_last): recount,
        print and flash it, and log an undo row with its number. Returns the card, or None, with a
        message and nothing logged, when the round has no card."""
        card = self.tracker.undo_last()
        if card is None:
            self.hud.flash("undo: no card placed this round", 2.5)
            return None
        self.count = self._recount()
        message = f"undo: #{card.order} {card.label} taken back"
        print(f"--- {message} ---")
        self.hud.flash(message)
        self._log("undo", self.tracker.frame, card)
        return card

    def merge_cards(self, order_from: str, order_to: str) -> bool:
        """Fold card order_from into card order_to, one card placed twice (see CardTracker.merge), from
        the page's merge fields or key M: recount, print and flash it, and log a merge row with
        order_from's number and its label's place taken by order_to's number. Returns False, with a
        message and nothing changed, unless both are numbers of two different cards of this round."""
        try:
            source, target = int(order_from), int(order_to)
        except ValueError:
            self.hud.flash("merge needs two card numbers", 2.5)
            return False
        cards = {card.order: card for card in self.tracker.round}
        missing = next((order for order in (source, target) if order not in cards), None)
        if missing is not None:
            self.hud.flash(f"merge: no card #{missing} this round", 2.5)
            return False
        if source == target:
            self.hud.flash(f"merge: #{source} cannot be merged into itself", 2.5)
            return False
        survivor = cards[target]
        merged = self.tracker.merge(source, target)
        self.count = self._recount()
        message = f"merge: #{merged.order} {merged.label} into #{survivor.order} {survivor.label}"
        print(f"--- {message} ---")
        self.hud.flash(message)
        self._log("merge", self.tracker.frame, merged, card_text=str(target))
        self.note_hands()
        return True

    def type_merge_key(self, k: int) -> bool:
        """One key of the typed merge after M: digits type a card number, Backspace deletes one,
        and Enter or space ends the number. The first number is the card to fold in, the second the
        card it joins; ending the second merges them (merge_cards). Escape cancels. Returns False for
        any other key, which cancels the merge too and is then handled as usual."""
        typed = self.merge_typing
        if ord("0") <= k <= ord("9"):
            typed[-1] += chr(k)
        elif k in BACKSPACE_KEYS:
            typed[-1] = typed[-1][:-1]
        elif k in ENTER_KEYS:
            if len(typed) == 2 and typed[-1]:
                self.merge_typing = None
                self.merge_cards(*typed)
                return True
            if typed[-1]:
                typed.append("")
        else:
            self.merge_typing = None
            self.hud.flash("merge cancelled")
            return k == ESCAPE_KEY
        self._flash_merge_typing()
        return True

    def _flash_merge_typing(self):
        first, second = (self.merge_typing + [""])[:2]
        self.hud.flash(f"merge #{first or '?'} into #{second or '?'}: Enter after each number, Esc cancels", 10)

    def turn(self, quarter_turns: int, width: int, height: int):
        """Turn the view clockwise by quarter_turns (-1: anticlockwise). width, height: the frame size before it.

        The tracker's cards turn with the frame, so they keep their numbers. The seat layout is
        reloaded for the turned size: the one saved for this player count, else the template."""
        self.rotation = (self.rotation + quarter_turns) % 4
        self.tracker.rotate(quarter_turns, width, height)
        if self.motion is not None:   # the turned frame is a new reference view
            self.motion.reset()
            self.calibration.registration = self.motion.registration
        if quarter_turns % 2:
            width, height = height, width
        players = self.layout.players
        self.set_layout(SeatLayout.load(self.seats_file, width, height, players) or SeatLayout(players, width, height))
        degrees = 90 * self.rotation
        print(f"camera turned to {degrees} degrees: set CAMERA_ROTATION = {degrees} in settings.py to start there")
        self.hud.flash(f"camera turned to {degrees} degrees: CAMERA_ROTATION = {degrees} keeps it", 2.5)

    def set_players(self, n: int, width: int, height: int):
        """Switch to n seats: the layout saved for that count, else the template. Clears every split."""
        saved = SeatLayout.load(self.seats_file, width, height, n)
        self.table.clear_splits()
        self.set_layout(saved or SeatLayout(n, width, height))
        self.hud.flash(f"{n} player{'s' if n > 1 else ''}: {'your saved layout' if saved else 'template layout'}")

    def rename_seat(self, seat: str, name: str) -> bool:
        """Give a seat of the current layout a display name, trimmed, and save it to seats_file.
        An empty name restores the default (P1, DEALER). Returns False, with a message and
        nothing saved, for a seat not at the table or a name over MAX_NAME_LENGTH characters."""
        default = seat_title(seat)
        name = name.strip()
        if seat not in self.layout.names():
            self.hud.flash(f"no seat {seat} at a {self.layout.players}-player table", 2.5)
            return False
        if len(name) > MAX_NAME_LENGTH:
            self.hud.flash(f"names can be at most {MAX_NAME_LENGTH} characters", 2.5)
            return False
        if name:
            self.seat_names[seat] = name
            self.hud.flash(f"{default} is now {name}")
        else:
            self.seat_names.pop(seat, None)
            self.hud.flash(f"{default} is {default} again")
        save_seat_names(self.seats_file, self.seat_names)
        return True

    def split_seat(self, seat: str) -> bool:
        """Split a player seat's pair into two hands, part 1 the card further left; prints and flashes it.

        Returns False, with a message and nothing changed, unless the seat is a player seat at
        the table, not split already, holding exactly two face-up cards of equal value."""
        if seat not in self.layout.names():
            self.hud.flash(f"no seat {seat} at a {self.layout.players}-player table", 2.5)
            return False
        if seat == DEALER:
            self.hud.flash("the dealer's hand cannot be split", 2.5)
            return False
        cards = self._seat_cards(seat)
        labels = [c.label for c in cards]
        if self.table.seeds(seat, cards):
            self.hud.flash(f"{seat} is already split", 2.5)
            return False
        if len(cards) != 2:
            self.hud.flash(f"{seat} can split two cards, not {len(cards)}", 2.5)
            return False
        if BACK in labels:
            self.hud.flash(f"{seat} cannot split a face-down card", 2.5)
            return False
        if not is_pair(labels):
            self.hud.flash(f"{seat} cannot split {labels[0]} and {labels[1]}: not a pair", 2.5)
            return False
        self.table.split(seat, cards)
        first, second = self.table.seeds(seat, cards)
        message = f"{seat} split: {first.label} | {second.label}"
        print(f"--- {message} ---")
        self.hud.flash(message)
        self.note_hands()
        return True

    def join_seat(self, seat: str) -> bool:
        """Make a split seat one hand again; prints it with the seed cards and flashes it. The shoe log
        drops the parts' results and doubled marks (ShoeLog.join).
        Returns False, with a message and nothing changed, when the seat is not split."""
        seeds = self.table.seeds(seat, self._seat_cards(seat))
        if not seeds:
            self.hud.flash(f"{seat} is not split", 2.5)
            return False
        self.table.join(seat)
        self.shoe_log.join(seat)
        print(f"--- {seat} joined: {seeds[0].label} | {seeds[1].label} ---")
        self.hud.flash(f"{seat} joined")
        self.note_hands()
        return True

    def double_hand(self, seat: str, part: str = "") -> bool:
        """Mark a player hand doubled in the shoe log's open round, or unmark it (the page's Double toggle);
        flashes which. part: "1" or "2" for a hand of a split seat, "" for a seat that is one hand.

        Returns False, with a message and nothing changed, unless the hand is a player hand on the
        table holding two or three cards. The mark clears when the round closes, on rescan, and on join, and
        goes off once the cards it was set on leave the table (ShoeLog.doubled)."""
        label = f"{seat} {part}" if part else seat
        if seat not in self.layout.names():
            self.hud.flash(f"no seat {seat} at a {self.layout.players}-player table", 2.5)
            return False
        if seat == DEALER:
            self.hud.flash("the dealer's hand cannot be doubled", 2.5)
            return False
        if part not in ("", "1", "2"):
            self.hud.flash(f"{seat} has no hand {part}", 2.5)
            return False
        part_number = int(part) if part else None
        hands = self.table.hands(self.tracker.round)
        hand = next((h for h in hands if h.seat == seat and h.part == part_number), None)
        if hand is None:
            self.hud.flash(f"{seat} is not split" if part else f"{seat} is split", 2.5)
            return False
        if len(hand.cards) not in (2, 3):
            self.hud.flash(f"{label} can double two or three cards, not {len(hand.cards)}", 2.5)
            return False
        doubled = self.shoe_log.double_hand(seat, part_number)
        self.hud.flash(f"{label} doubled" if doubled else f"{label} not doubled")
        return True

    def toggle_split(self, seat: str) -> bool:
        """Join the seat if it is split, else split it. Returns whether anything changed."""
        if self.table.seeds(seat, self._seat_cards(seat)):
            return self.join_seat(seat)
        return self.split_seat(seat)

    def _seat_cards(self, seat: str) -> list[Card]:
        return [c for c in self.tracker.round if self.table.seat_of(c) == seat]

    def edit_zone(self, event: int, x: int, y: int):
        """Pass one mouse event (a cv2.EVENT_* code) at (x, y) on the turned frame to the zone editor.
        An edit that is complete when it lands, a drag's release or a right-click (a corner deleted, a
        zone reset), notes the hands the zones now make (note_hands), so a round closed with no
        detection frame since still counts them."""
        x, y = (round(v) for v in self.calibration.to_reference(x, y))  # zones live in the reference view
        self.editor.on_mouse(event, x, y)
        if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONDOWN):
            self.note_hands()

    def toggle_edit(self):
        """Enter zone editing, or leave it, save the zones, and note the hands they make (note_hands)."""
        self.editor.active = not self.editor.active
        if self.editor.active:
            self.hud.flash("edit zones: drag corners or zones", 2.5)
            return
        self.layout.save(self.seats_file)
        self.editor.selected = None
        self.note_hands()
        print(f"{self.layout.players}-player zones saved to {self.seats_file}")
        self.hud.flash(f"{self.layout.players}-player zones saved")

    def start_calibration(self):
        """Open the template on the last frame's boxes (read.py pauses the video on that frame): at the applied
        template when there is one, else upright mid-frame at the measured span."""
        estimate = self.tracker.span_estimate
        session = CalibrationSession(self.tracker.cfg.profile, (self.layout.width, self.layout.height),
                                     list(self.last_detections), span=estimate.median if estimate else None,
                                     registration=self.calibration.registration)
        template = self.calibration.template
        if template:
            session.pose = CardPose(*template["pose"])
            if template.get("corners"):
                session.corners, session.measured["outline"] = [tuple(c) for c in template["corners"]], True
        self.calibrating = session
        self.hud.flash("calibrate: lay the template over one card, then Snap", 3)

    def apply_calibration(self) -> bool:
        """Make the template the camera perspective, as the manual base hybrid refines, and save it to
        cameras_file as the last good calibration. The reference view stays the session's keyframe: the
        template, drawn on the paused frame, is mapped into it through the registration at the pause
        (CalibrationSession.result), so the zones and cards need no re-mapping. Refused, with a flash, while locked."""
        if self.calibrating is None:
            return False
        if self.calibration.locked:
            self.hud.flash("calibration is locked: unlock it to apply", 2.5)
            return False
        perspective, template, quality = self.calibrating.result()
        cal = self.calibration
        cal.perspective = cal.base = perspective
        cal.template, cal.quality, cal.held = template, quality, False
        cal.reference_size = self.calibrating.frame_size
        cal.card_profile = self.calibrating.profile.name
        cal.last_good = cal.to_dict()
        estimate = self.tracker.span_estimate
        save_camera_profile(self.cameras_file, LAST_GOOD, cal, estimate.median if estimate else None)
        self.calibrating = None
        self.hud.flash("calibration applied")
        return True

    def cancel_calibration(self):
        self.calibrating = None

    def last_good_calibration(self) -> list[str]:
        """Put the template where the last good calibration had it (this session's, else the one saved in
        cameras_file). Returns, and flashes, why the saved one may not fit this camera (incompatibilities)."""
        if self.calibrating is None:
            return []
        saved = self.calibration.last_good
        span = None
        if saved is None:
            try:
                loaded, span = load_camera_profile(self.cameras_file, LAST_GOOD)
            except ValueError:
                self.hud.flash("no last good calibration yet", 2.5)
                return []
            saved = loaded.to_dict()
        restored = Calibration.from_dict(saved)
        estimate = self.tracker.span_estimate
        problems = incompatibilities(restored, self.calibrating.frame_size, span, estimate.median if estimate else None)
        if restored.template:
            self.calibrating.reset()
            self.calibrating.pose = CardPose(*restored.template["pose"])
            if restored.template.get("corners"):
                self.calibrating.corners = [tuple(c) for c in restored.template["corners"]]
                self.calibrating.measured["outline"] = True
        self.hud.flash("; ".join(problems) if problems else "last good calibration restored", 3)
        return problems

    def set_calibration_mode(self, mode: str) -> bool:
        if mode not in CALIBRATION_MODES:
            self.hud.flash(f"no calibration mode {mode!r}", 2.5)
            return False
        self.calibration.mode = mode
        self.calibration.held = False
        return True

    def toggle_calibration_lock(self):
        self.calibration.locked = not self.calibration.locked
        self.hud.flash("calibration locked" if self.calibration.locked else "calibration unlocked")

    def reset_calibration(self):
        """Forget the perspective and the applied template (the last good one is kept for Last good)."""
        cal = self.calibration
        cal.perspective = cal.base = cal.template = None
        cal.quality, cal.held = {}, False
        self.hud.flash("calibration reset")

    def save_frame(self, frame: np.ndarray) -> Path:
        """Write the raw frame, without the overlay, to frames_dir as frame_<ms>.jpg. Returns its path."""
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        path = self.frames_dir / f"frame_{int(time.time() * 1000)}.jpg"
        cv2.imwrite(str(path), frame)
        print("saved", path)
        self.hud.flash(f"frame saved: {path.name}")
        return path
