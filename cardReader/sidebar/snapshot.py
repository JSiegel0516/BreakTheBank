"""The reader's state for one frame, as the plain dict the browser dashboard renders,
and the buttons the page offers in place of keys.

build_snapshot depends only on its arguments, so it can be tested without a camera,
a page, or a server. Every value is a JSON type. "timing" changes on almost every
frame, so the server leaves it out when deciding whether anything changed.
Each hand carries the figures for its odds tiles (see _hand): the next card's odds and the
stand odds for a player hand, and the dealer's final totals and an insurance call for the dealer.
A finished hand carries instead how likely its result was ("was").

A page button posts its action name; read.py presses ACTION_KEYS[name] for it, so a
button does exactly what its key does. Renaming a seat posts "rename_seat" with the
seat id and the new name, which read.py passes to Reader.rename_seat. A hand's split
and join buttons post "split_seat" and "join_seat" with the seat id, for
Reader.split_seat and Reader.join_seat; they stand in for keys Shift+1-5, which
have no button in the keys list. A hand's Double toggle posts "double_hand" with the seat
id and, on a line of a split seat, "part" ("1" or "2"), for Reader.double_hand; it has no
key. Once the page has drawn the hands it posts "tips_shown" with "tips", the tips it shows
(each player hand's "hint", by seat, part, and card numbers), for read.note_shown_tips,
whenever they change. Choosing a model posts "switch_model" with its
weights path, which read.LiveDetector loads. Choosing a counting system posts
"switch_count" with its COUNT_SYSTEMS id, which read.py passes to Reader.set_count_system.
Choosing a camera posts "switch_camera" with its number as "index", for read.switch_camera.
The decks button posts "cycle_decks", for Reader.cycle_decks; there is no key for it.
The merge button opens two number fields on the page and posts "merge" with "from"
(the card to fold in) and "to" (the card it joins), which read.py passes to
Reader.merge_cards instead of pressing M, which starts typing the numbers.
A key typed on the page posts "key" with the key's name (its KeyboardEvent.key), which
read.page_key_code turns into a key code. The video's size buttons post
"stream_scale" with a STREAM_SCALES name, for read.VideoStream.
The Calibration row and the toolbar under the video post "calibrate" with "do" (start, pose, corners,
tool, snap, reset, last_good, cancel, apply), "calibration_mode" with "mode", "calibration_lock",
and "calibration_reset", for read.calibrate and the Reader's calibration methods.

Each entry of the keys list names its group (KEY_GROUPS): table, overlay, image,
camera, or more (E, S). The page shows each group's keys side by side on one row.
"""
from __future__ import annotations

from ..blackjack import (
    CARDS_PER_DECK,
    COUNT_SYSTEMS,
    TEN_RANKS,
    CountSystem,
    count_lean,
    dealer_final_chance,
    dealer_final_odds,
    insurance,
    is_pair,
    last_card_odds,
    milestone,
    outcome,
    player_odds,
    stand_odds,
    stood_odds,
)
from ..calibrationTemplate import SEARCH_SHARE, TOOLS
from ..cameraModel import CALIBRATION_MODES, quality_word
from ..deck import SUITS
from ..hud import EDIT_HELP, GRID_RANKS, KEY_LIST, DealtCards, count_cue, seat_title
from ..reader import Reader
from ..seats import DEALER, MAX_PLAYERS
from ..shoeLog import SeatResults, ShoeLog, TipFigures, signed_units, units_text
from ..table import OTHER, Hand
from ..tips import Tip, bet_tip, tip

# The page's buttons, by the KEY_LIST key they stand for: (action name, the key it presses).
# Shift+1-5 has its buttons on the hands instead. The page places each button by purpose (Hands toolbar,
# View row, Stream bar, Settings); the keys list feeds its key cheat sheet.
# The merge button posts its card numbers rather than pressing M (see read.page_keys).
BUTTONS = {
    f"1-{MAX_PLAYERS}": [(f"players_{n}", str(n)) for n in range(1, MAX_PLAYERS + 1)],
    "G": [("grey_boxes", "g")],
    "N": [("placement_numbers", "n")],
    "R": [("new_round", "r")],
    "X": [("rescan", "x")],
    "U": [("undo", "u")],
    "M": [("merge", "m")],
    "Shift+R": [("new_shoe", "R")],
    "C Shift+C": [("reconnect", "c"), ("next_camera", "C")],
    "P": [("preprocess", "p")],
    "Shift+V": [("raw_or_enhanced", "V")],
    "< >": [("turn_left", "<"), ("turn_right", ">")],
    "Q": [("quit", "q")],
    "E": [("edit_zones", "e")],
    "S": [("save_frame", "s")],
}
ACTION_KEYS = {action: ord(key) for buttons in BUTTONS.values() for action, key in buttons}  # name -> key code
# The page's row for each KEY_LIST key. Rows appear in KEY_LIST order, which keeps each group's keys together.
KEY_GROUPS = {
    f"1-{MAX_PLAYERS}": "table", "R": "table", "X": "table", "U": "table", "M": "table", "Shift+R": "table",
    f"Shift+1-{MAX_PLAYERS}": "table",
    "G": "overlay", "N": "overlay",
    "P": "image", "Shift+V": "image", "< >": "image",
    "C Shift+C": "camera", "Q": "camera",
    "E": "more", "S": "more",
}


def build_snapshot(reader: Reader, *, fps: float, stage_ms: dict[str, float], no_signal: bool,
                   capture_mode: bool, showing_raw: bool, flash: tuple[str, float] | None, model: dict,
                   camera: dict, stream: dict, cut_card: float, game: dict | None = None) -> dict:
    """The dashboard's view of reader (its tracker, layout, count, and modes) this frame.

    count: the true count as "headline" with its "cue" (hud.count_cue) and "lean" ("dealer",
    "house", or "player": blackjack.count_lean, which the page colours), and the running count.
    "divisor" is what the true count divides by
    (ShoeCount.units_left): those cards floored at MIN_DECKS_LEFT of a deck and turned into the
    system's units, as text to one decimal, so the quarter-deck floor shows as "0.2" decks ("0.5"
    half-decks). "unit" names the units: "decks", or "half-decks" for Uston APC.
    decks: the decks in the shoe, shown on the decks button.
    Each grid card gives "seen" of its "copies" (one per deck).
    shoe: the SHOE section (_shoe): the cards "dealt" of the shoe's "size" (the shoe less
    ShoeCount.cards_left), their exact "dealt_share", the "cut_card" share (settings.CUT_CARD, passed
    in), whether the shoe is "past_cut", the unseen "cards_left" of "deck_size" (52 per deck), tens
    (10, J, Q, K: "tens_left" of "tens_total") and aces ("aces_left" of "aces_total"), how "rich" the
    cards left are in tens and aces together (whole cards above or below an even share, _richness),
    the open "round" number, the "hands" played in the closed rounds, the count "history" by closed
    round (ShoeLog.history), and the "tips" lines (_tips), which the page shows under the count.
    cards_left, tens_left, and aces_left count unseen copies (DealtCards.unseen), matching the grid's
    "left" column. A face-down card never revealed is unseen, so it is still left; unlike dealt,
    which goes by the cards still in the shoe (ShoeCount.cards_left, a raw count of cards).
    count_system: the counting-system dropdown, {"current": the COUNT_SYSTEMS id reader counts
    in, "choices": [{"id", "name"}]}. Each grid row's "value" is its rank's value in that system.

    stage_ms: smoothed milliseconds per stage; "detect", "preprocess", and "stream" are shown.
    showing_raw: the video shows the raw camera frame rather than the preprocessed one.
    view: the View row's toggles, whether grey boxes (key G) and placement numbers (key N) are shown.
    flash: Hud.pop_flash(), a message (text, seconds) flashed since the last snapshot, or None.
    model: the model dropdown, {"current": weights path or None, "choices": [{"path", "label"}]}
    (read.LiveDetector.snapshot), passed through as it is.
    camera: the camera dropdown, {"current": camera number or None, "label", "choices": [numbers]}
    (read.camera_snapshot), passed through as it is.
    stream: the video's size buttons, {"scale": a STREAM_SCALES name, "choices": [names],
    "size": [width, height] of the last frame sent, or None} (read.VideoStream.snapshot), passed through as it is.
    portrait: the turned frame is taller than it is wide, so the page stands Cards Left beside the video.
    game: the Game bar's state (read.game_snapshot), passed through as it is: None before the first game.
    editing: None, or while zones are edited (key E) what the page needs to send drags and preview them
    (_editing): the frame's [width, height], the editor's handle radius, and each zone's corners, all
    in pixels of the turned frame.
    calibration: the Settings row and status-bar item, and while calibrating the template (_calibration).
    """
    count = reader.count
    dealt = DealtCards.from_tracker(reader.tracker)
    hands = reader.table.hands(reader.tracker.round)
    dealer_labels = next((hand.labels for hand in hands if hand.seat == DEALER), [])
    unseen = dealt.unseen()
    bet = bet_tip(count.true, count.system)
    return {
        "count": {
            "headline": f"{count.true:+.1f}",
            "cue": count_cue(count.true, count.system)[0],
            "lean": count_lean(count.true, count.system),
            "running": f"{count.running:+d}",
            "divisor": f"{count.units_left:.1f}",
            "unit": "decks" if COUNT_SYSTEMS[count.system].unit_cards == CARDS_PER_DECK else "half-decks",
        },
        "shoe": _shoe(reader, cut_card, dealt, len(unseen)),
        "decks": reader.decks,
        "count_system": {
            "current": count.system,
            "choices": [{"id": system_id, "name": system.name} for system_id, system in COUNT_SYSTEMS.items()],
        },
        "grid": [_grid_row(rank, dealt, COUNT_SYSTEMS[count.system]) for rank in GRID_RANKS],
        "hands": [_hand(hand, dealer_labels, reader.seat_names, unseen, bet, reader.shoe_log) for hand in hands],
        "players": reader.layout.players,
        "portrait": reader.layout.height > reader.layout.width,
        "edit_help": EDIT_HELP if reader.editor.active else [],
        "editing": _editing(reader),
        "calibration": _calibration(reader),
        "keys": [_key(key, label) for key, label in KEY_LIST],
        "preprocess": reader.preprocess,
        "showing_raw": showing_raw,
        "view": {"grey_boxes": reader.hud.show_unmatched, "numbers": reader.hud.show_order},
        "capture_mode": capture_mode,
        "model": model,
        "camera": camera,
        "stream": stream,
        "game": game,
        "no_signal": no_signal,
        "flash": {"text": flash[0], "seconds": flash[1]} if flash else None,
        "timing": {
            "fps": round(fps, 1),
            "detect_ms": round(stage_ms.get("detect", 0.0), 1),
            "preprocess_ms": round(stage_ms.get("preprocess", 0.0), 1),
            "stream_ms": round(stage_ms.get("stream", 0.0), 1),
        },
    }


def _richness(high_left: int, high_total: int, cards_left: int, deck_size: int) -> int:
    """How many more tens and aces are left than an even share of the cards left would hold, as a
    whole card: positive when the cards left are rich in them, negative when poor, 0 when even."""
    expected = high_total * cards_left / deck_size
    return round(high_left - expected)


def _shoe(reader: Reader, cut_card: float, cards: DealtCards, unseen: int) -> dict:
    """The SHOE section's figures (see build_snapshot), with unseen the number of unseen copies. Cards
    dealt is the shoe less the cards still in it (ShoeCount.cards_left, before the true count's floor),
    so a face-down card never revealed counts as dealt. The share dealt is exact: it decides past_cut,
    and only the page rounds it for display."""
    count, log = reader.count, reader.shoe_log
    size = count.decks * CARDS_PER_DECK
    dealt = size - count.cards_left
    dealt_share = dealt / size
    per_rank = len(SUITS) * cards.decks
    tens_left, tens_total = cards.left(TEN_RANKS), len(TEN_RANKS) * per_rank
    aces_left, aces_total = cards.left(["A"]), per_rank
    return {
        "dealt": dealt,
        "size": size,
        "dealt_share": dealt_share,
        "cut_card": cut_card,
        "past_cut": dealt_share >= cut_card,
        "cards_left": unseen,
        "deck_size": size,
        "tens_left": tens_left,
        "tens_total": tens_total,
        "aces_left": aces_left,
        "aces_total": aces_total,
        "rich": _richness(tens_left + aces_left, tens_total + aces_total, unseen, size),
        "round": log.round,
        "hands": log.hands_played,
        "history": log.history(),
        "tips": _tips(log.tip_figures()),
    }


def _tips(figures: TipFigures) -> dict:
    """The SHOE section's tips lines: the "hands" scored against the tips, how many "followed" every tip
    and their "share" in whole percent (None with no scored hand), and the net units of the hands that
    followed and of those that ignored a tip, as text ("+2 units", "\u22121 unit")."""
    share = round(100 * figures.followed / figures.hands) if figures.hands else None
    return {"hands": figures.hands, "followed": figures.followed, "share": share,
            "followed_units": units_text(figures.followed_units), "ignored_units": units_text(figures.ignored_units)}


def _editing(reader: Reader) -> dict | None:
    """The zones being edited, for the page's drags and their preview; None when not editing.
    Zones are listed dealer first, as SeatLayout.seats, which ZoneEditor's tie rules depend on."""
    editor = reader.editor
    if not editor.active:
        return None
    layout = editor.layout
    return {
        "frame": [layout.width, layout.height],
        "radius": editor.handle_radius(),
        "zones": [{"seat": seat.name, "points": [[round(v, 1) for v in reader.calibration.to_image(x, y)]
                                                 for x, y in seat.polygon.tolist()]} for seat in layout.seats],
    }


def _calibration(reader: Reader) -> dict:
    """The calibration's "mode" (of "modes"), "locked", "held" (hybrid refinement or camera motion held),
    "status" for Settings (e.g. "hybrid, locked, 2.1 px error, 2 of 2 anchors, good", then how the camera
    is followed), "short" for the status bar (e.g. "cal hybrid 2.1 px", with " held" while camera motion is
    held), and "session":
    None, or while calibrating what the page draws the template from: the frame's [width, height], the tool
    (of "tools"), the profile's shape in seed diagonals, the "pose" (centre and span in image pixels, rotation
    in radians), the Perspective "corners", the anchors' "search" radius as a share of the span, which parts
    are "measured" (drawn solid), the template's "quality", and the last "snap"."""
    cal = reader.calibration
    rms = cal.quality.get("rms")
    if cal.base is not None:
        error = f"{rms:.1f} px error" if rms is not None else "error not measured"
        anchors = f"{cal.quality.get('anchors', 0)} of {cal.quality.get('of', 2)} anchors"
        word = [quality_word(rms)] if rms is not None else []
        detail = [error, anchors, *word]
        short = f"cal {cal.mode} {rms:.1f} px" if rms is not None else f"cal {cal.mode}"
    elif cal.calibrated:
        detail, short = ["from card spans"], f"cal {cal.mode} spans"
    else:
        detail, short = ["not calibrated"], f"cal {cal.mode} none"
    flags = ["locked"] if cal.locked else []
    flags += ["held"] if cal.held else []
    motion = reader.motion.stats if reader.motion is not None else None
    camera = []
    if motion is not None and motion.state == "tracking":
        camera = [f"camera followed by {motion.inliers} points over {motion.coverage:.0%} of the table"]
    elif motion is not None and motion.state == "held":
        camera = [f"camera motion held for {motion.held_frames} frames ({motion.inliers} points)"]
        short += " held"
    return {
        "mode": cal.mode,
        "modes": list(CALIBRATION_MODES),
        "locked": cal.locked,
        "held": cal.held or bool(motion and motion.state == "held"),
        "status": ", ".join([cal.mode, *flags, *detail, *camera]),
        "short": short,
        "session": _calibration_session(reader),
    }


def _calibration_session(reader: Reader) -> dict | None:
    session = reader.calibrating
    if session is None:
        return None
    profile, pose = session.profile, session.pose
    quality = session.quality()
    quality["word"] = quality_word(quality["rms"]) if quality["rms"] is not None else None
    snapped = session.snapped
    return {
        "frame": list(session.frame_size),
        "tool": session.tool,
        "tools": list(TOOLS),
        "profile": {"name": profile.name, "seed_width": profile.seed_width, "seed_height": profile.seed_height,
                    "card_width": profile.card_width, "card_height": profile.card_height},
        "pose": {"x": round(pose.x, 1), "y": round(pose.y, 1), "span": round(pose.span, 1),
                 "rotation": round(pose.rotation, 4)},
        "corners": [[round(v, 1) for v in corner] for corner in session.corners] if session.corners else None,
        "search": SEARCH_SHARE,
        "measured": dict(session.measured),
        "quality": quality,
        "snap": None if snapped is None else {"label": snapped.label, "fits": snapped.fits,
                                              "reason": snapped.reason, "checks": snapped.checks},
    }


def _key(key: str, label: str) -> dict:
    """One entry of the keys list: its page buttons (none for a key without one) and the row it sits on."""
    buttons = [{"action": action, "text": text} for action, text in BUTTONS.get(key, [])]
    return {"key": key, "label": label, "buttons": buttons, "group": KEY_GROUPS[key]}


def _grid_row(rank: str, dealt: DealtCards, counting: CountSystem) -> dict:
    """One rank's row of the Cards Left grid: its value in the counting system, each suit's state
    and copies seen, and how many copies are left."""
    cards = []
    for suit in SUITS:
        name = rank + suit
        cards.append({"name": name, "rank": rank, "suit": suit, "state": dealt.state(name),
                      "duplicate": name in dealt.duplicates, "seen": dealt.seen(name), "copies": dealt.decks})
    left = sum(dealt.copies_left(card["name"]) for card in cards)
    return {"rank": rank, "value": counting.values[rank], "cards": cards, "left": left}


def _hand(hand: Hand, dealer_labels: list[str], names: dict[str, str], unseen: list[str], bet: Tip,
          log: ShoeLog) -> dict:
    """One hand's block: its seat id ("dealer", "P1", "OTHER"), the seat's display name, and its cards.

    part: 1 or 2 for a hand of a split seat, else None; the page shows it after the name.
    can_split: a player seat that is not split and holds a pair, so the page offers a split button.
    can_double: a player hand of two or three cards, so the page offers its Double toggle; doubled is
    the toggle's state in the shoe log's open round (ShoeLog.doubled), False for other hands.
    results: the seat's results chip from the shoe's closed rounds (_results), on a player seat's
    first line only (part None or 1), so a split seat shows it once; None without a recorded hand.
    hint and tip: only player seats get them. A player hand gets tips.tip against the unseen
    cards, which never says split for a hand of a split seat; an empty player seat gets bet,
    the bet tip for the true count (tips.bet_tip). hint is the tip's play, which names the
    pill's colour ("stand", "bet-more", ...), and tip is {"text", "tone", "gap", "title"}
    (see tips.Tip); both None for no tip.
    outcome: blackjack.outcome against the dealer for a player hand; the dealer's own
    blackjack.milestone ('blackjack', 'twenty-one', 'bust', or None); None for OTHER.
    odds: the hand's chances from the unseen card labels: blackjack.player_odds for a player
    hand, such as {"blackjack": 7}, and blackjack.dealer_final_odds for the dealer, such as
    {"blackjack": 31, "21": 5, "20": 13, "19": 13, "18": 13, "17": 13, "bust": 12};
    None for OTHER and for a hand with no odds row.
    stand: blackjack.stand_odds for a player hand, {"win", "push", "lose"} if it stands now, else None.
    insurance: blackjack.insurance for the dealer, "take" or "skip" while an ace shows over a
    face-down card, else None. The dealer's finals are cached in blackjack, so the dealer's
    odds and every player's stand share one computation per frame.
    was: how likely a finished hand's result was, for the page's "Odds were" row. A player:
    blackjack.last_card_odds with a "stand" entry, blackjack.stood_odds or None, such as
    {"result": "21", "chance": 8, "stand": {"result": "win", "chance": 42}}. The dealer:
    blackjack.dealer_final_chance, such as {"result": "19", "chance": 13}. None for OTHER, for
    an unfinished hand, and when nothing is unseen."""
    kind = {DEALER: "dealer", OTHER: "other"}.get(hand.seat, "player")
    cards = [{"order": card.order, "label": card.label, "hidden": card.hidden} for card in hand.cards]
    unsplit = hand.part is None
    hand_tip = None
    if kind == "player":
        hand_tip = tip(hand.labels, dealer_labels, unseen, can_split=unsplit) if hand.cards else bet
    return {
        "seat": hand.seat,
        "name": seat_title(hand.seat, names),
        "part": hand.part,
        "kind": kind,
        "cards": cards,
        "total": hand.total,
        "hint": hand_tip.play if hand_tip else None,
        "tip": _tip_fields(hand_tip),
        "can_split": kind == "player" and unsplit and is_pair(hand.labels),
        "outcome": _outcome(kind, hand.labels, dealer_labels),
        "odds": _odds(kind, hand.labels, dealer_labels, unseen),
        "stand": stand_odds(hand.labels, dealer_labels, unseen) if kind == "player" else None,
        "insurance": insurance(hand.labels, unseen) if kind == "dealer" else None,
        "was": _was(kind, hand.labels, dealer_labels, unseen),
        "can_double": kind == "player" and len(hand.cards) in (2, 3),
        "doubled": kind == "player" and log.doubled(hand.seat, hand.part),
        "results": _results(log.seat_results(hand.seat)) if kind == "player" and hand.part != 2 else None,
    }


def _results(results: SeatResults | None) -> dict | None:
    """A seat's results chip: "text", wins-pushes-losses and the net units ("4-1-3 +1.5"), and its hover
    "title", the full breakdown ("4 wins (1 blackjack), 1 push, 3 losses (1 bust), 1 unsettled, net +1.5
    units"). Blackjacks count as wins and busts as losses; unsettled hands show only when there are any."""
    if results is None:
        return None
    parts = [_plural(results.wins, "win") + _aside(results.blackjacks, "blackjack"),
             _plural(results.pushes, "push", "pushes"),
             _plural(results.losses, "loss", "losses") + _aside(results.busts, "bust")]
    if results.unsettled:
        parts.append(f"{results.unsettled} unsettled")
    parts.append(f"net {units_text(results.units)}")
    return {"text": f"{results.wins}-{results.pushes}-{results.losses} {signed_units(results.units)}",
            "title": ", ".join(parts)}


def _plural(count: int, one: str, many: str | None = None) -> str:
    return f"{count} {one if count == 1 else many or one + 's'}"


def _aside(count: int, one: str) -> str:
    return f" ({_plural(count, one)})" if count else ""


def _tip_fields(hand_tip: Tip | None) -> dict | None:
    """What the page shows of a tip beside its colour: its text, tone, gap, and hover title."""
    if hand_tip is None:
        return None
    return {"text": hand_tip.text, "tone": hand_tip.tone, "gap": hand_tip.gap, "title": hand_tip.title}


def _outcome(kind: str, labels: list[str], dealer_labels: list[str]) -> str | None:
    if kind == "player":
        return outcome(labels, dealer_labels)
    if kind == "dealer":
        return milestone(labels)
    return None


def _odds(kind: str, labels: list[str], dealer_labels: list[str], unseen: list[str]) -> dict[str, int] | None:
    if kind == "player":
        return player_odds(labels, dealer_labels, unseen)
    if kind == "dealer":
        return dealer_final_odds(labels, unseen)
    return None


def _was(kind: str, labels: list[str], dealer_labels: list[str], unseen: list[str]) -> dict | None:
    if kind == "dealer":
        return dealer_final_chance(labels, unseen)
    if kind != "player":
        return None
    last_card = last_card_odds(labels, dealer_labels, unseen)
    if last_card is None:
        return None
    return last_card | {"stand": stood_odds(labels, dealer_labels, unseen)}
