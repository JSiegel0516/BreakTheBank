import http.client
import json
import queue
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from cardReader.blackjack import _dealer_finals, dealer_final_chance, shoe_count, stood_odds
from cardReader.cards import Detection
from cardReader.hud import EDIT_HELP, GRID_RANKS, KEY_LIST, DealtCards, Hud
from cardReader.reader import Reader
from cardReader.seats import SeatLayout
from cardReader.sidebar import server as server_module
from cardReader.sidebar.server import SidebarServer
from cardReader.sidebar.snapshot import ACTION_KEYS, BUTTONS, KEY_GROUPS, build_snapshot
from cardReader.tracker import CardTracker, TrackerConfig

FRAME = 1 / TrackerConfig.nominal_fps  # one update() given no time

W, H = 1280, 720


def place(reader, *cards):
    """Show the (label, seat index, x offset) cards for two frames, enough to confirm them."""
    dets = []
    for label, seat, dx in cards:
        cx, cy = reader.layout.seats[seat].polygon.mean(axis=0)
        dets.append(Detection(label, 0.9, float(cx) + dx, float(cy)))
    frame = np.zeros((H, W, 3), np.uint8)
    reader.process(frame, dets)
    reader.process(frame, dets)


@pytest.fixture
def reader(tmp_path):
    """Round 1 dealt a 2S, which is locked. Round 2: dealer 6C, P1 KS 6H, and a 2S again in P2 (a duplicate)."""
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20)
    reader = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    empty = np.zeros((H, W, 3), np.uint8)
    place(reader, ("2S", 1, 0))
    for _ in range(5):
        reader.process(empty, [])                  # the 2S is swept away
    reader.handle_key(ord("r"), empty)
    place(reader, ("6C", 0, 0), ("KS", 1, -30), ("6H", 1, 30), ("2S", 2, 0))
    return reader


MODEL = {"current": "models/cards/weights/best.pt",
         "choices": [{"path": "models/cards/weights/best.pt", "label": "cards (live: model_5)"}]}
CAMERA = {"current": 1, "label": "cam 1", "choices": [0, 1, 2, 3, 4, 5]}
STREAM = {"scale": "half", "choices": ["full", "half", "quarter"], "size": [960, 540]}


NO_TIPS = {"hands": 0, "followed": 0, "share": None, "followed_units": "0 units", "ignored_units": "0 units"}


def snapshot_of(reader, flash=None, cut_card=0.75):
    return build_snapshot(reader, fps=12.345, stage_ms={"detect": 31.26, "preprocess": 0.44, "stream": 4.26},
                          no_signal=False, capture_mode=False, showing_raw=True, flash=flash, model=MODEL,
                          camera=CAMERA, stream=STREAM, cut_card=cut_card)


def test_snapshot_holds_the_count_grid_hands_and_status(reader):
    snapshot = snapshot_of(reader, flash=("new round: numbering restarts at 1", 1.5))
    assert snapshot["count"] == {"headline": "+2.2", "cue": "high cards left \u00b7 favours player", "lean": "player",
                                 "running": "+2", "divisor": "0.9", "unit": "decks"}  # +2 over 48/52 decks left
    # round 1 (the 2S, +1 over 51/52 decks) closed on R; 4 of the 52 cards are dealt. 15 tens (the KS is seen)
    # and 4 aces, 19 of the 48 cards left against an even share of 20 * 48 / 52 = 18.5, so one card rich
    assert snapshot["shoe"] == {"dealt": 4, "size": 52, "dealt_share": 4 / 52, "cut_card": 0.75, "past_cut": False,
                                "cards_left": 48, "deck_size": 52, "tens_left": 15, "tens_total": 16,
                                "aces_left": 4, "aces_total": 4, "rich": 1, "round": 2, "hands": 0,
                                "history": [{"round": 0, "running": 0, "true": 0.0, "system": "Hi-Lo"},
                                            {"round": 1, "running": 1, "true": 1.02, "system": "Hi-Lo"}],
                                "tips": NO_TIPS}
    rows = {row["rank"]: row for row in snapshot["grid"]}
    assert [row["rank"] for row in snapshot["grid"]] == ["2", "3", "4", "5", "6", "7", "8", "9", "10",
                                                         "J", "Q", "K", "A"]
    assert rows["2"]["cards"][0] == {"name": "2S", "rank": "2", "suit": "S", "state": "locked", "duplicate": True,
                                     "seen": 1, "copies": 1}
    assert snapshot["decks"] == 1
    assert [card["state"] for card in rows["6"]["cards"]] == ["unseen", "pending", "unseen", "pending"]
    assert (rows["2"]["left"], rows["6"]["left"], rows["K"]["left"], rows["A"]["left"]) == (3, 2, 3, 4)
    assert (rows["2"]["value"], rows["8"]["value"], rows["A"]["value"]) == (1, 0, -1)
    assert snapshot["count_system"] == {"current": "hi_lo", "choices": [
        {"id": "hi_lo", "name": "Hi-Lo"}, {"id": "hi_opt_ii", "name": "Hi-Opt II"},
        {"id": "uston_apc", "name": "Uston APC"}]}
    assert "unrevealed" not in snapshot                              # face-down counts are not shown

    hands = {hand["seat"]: hand for hand in snapshot["hands"]}
    assert list(hands) == ["dealer", "P1", "P2", "P3"]
    assert [hand["name"] for hand in snapshot["hands"]] == ["DEALER", "P1", "P2", "P3"]
    assert hands["dealer"]["kind"] == "dealer" and hands["dealer"]["hint"] is None
    assert [card["label"] for card in hands["P1"]["cards"]] == ["KS", "6H"]
    assert hands["P1"]["total"] == "16" and hands["P1"]["hint"] == "stand"   # hard 16 against a 6
    assert hands["P1"]["tip"]["tone"] == "firm" and hands["P1"]["tip"]["text"] == "Stand."
    assert hands["P2"]["hint"] is None and hands["P2"]["tip"] is None        # one card: no tip
    assert hands["dealer"]["tip"] is None
    assert hands["P3"] == {"seat": "P3", "name": "P3", "part": None, "kind": "player", "cards": [], "total": "-",
                           "hint": "bet-more", "can_split": False, "outcome": None,   # true count +2.2
                           "tip": {"text": "Bet more", "tone": "normal", "gap": None,
                                   "title": "true count +2.2 (Hi-Lo): bet more at +2 or above, less at -1 or below"},
                           "odds": {"blackjack": 5}, "stand": None, "insurance": None,  # 2 * 4/48 aces * 15/47 tens
                           "was": None, "can_double": False, "doubled": False, "results": None}
    # 48 unseen: 16 needs a 5, 4, 3, or 2 (three 2s left) for 21 to 18; a 6 (two left), 7, 8, 9, or ten busts
    assert hands["P1"]["odds"] == {"21": 8, "20": 8, "19": 8, "18": 6, "bust": 60}
    assert hands["P2"]["odds"] == {"blackjack": 0}                           # a 2 cannot make a blackjack
    # a 6 up and no hole card yet: the dealer draws on, with no blackjack entry
    assert hands["dealer"]["odds"] == {"21": 10, "20": 10, "19": 11, "18": 10, "17": 17, "bust": 42}
    assert hands["dealer"]["insurance"] is None and hands["dealer"]["stand"] is None
    assert hands["P1"]["stand"] == {"win": 42, "push": 0, "lose": 58}       # 16 wins only on a dealer bust
    assert hands["P2"]["stand"] is None and hands["P3"]["stand"] is None and hands["P1"]["insurance"] is None
    assert hands["dealer"]["outcome"] is None and hands["P1"]["outcome"] is None and hands["P2"]["outcome"] is None

    assert snapshot["players"] == 3 and snapshot["edit_help"] == [] and snapshot["editing"] is None
    keys = {entry["key"]: entry for entry in snapshot["keys"]}
    assert [(entry["key"], entry["label"]) for entry in snapshot["keys"]] == KEY_LIST
    assert keys["R"]["buttons"] == [{"action": "new_round", "text": "r"}]
    assert keys["X"]["buttons"] == [{"action": "rescan", "text": "x"}]
    assert [button["text"] for button in keys["1-5"]["buttons"]] == ["1", "2", "3", "4", "5"]
    assert keys["N"]["buttons"] == [{"action": "placement_numbers", "text": "n"}]
    assert keys["S"]["buttons"] == [{"action": "save_frame", "text": "s"}]
    assert "V" not in keys and "L" not in keys                                       # the pixel sidebar's keys are gone
    assert snapshot["view"] == {"grey_boxes": True, "numbers": False}
    assert keys["E"]["buttons"] == [{"action": "edit_zones", "text": "e"}]
    assert (keys["1-5"]["group"], keys["G"]["group"], keys["E"]["group"]) == ("table", "overlay", "more")
    assert (snapshot["preprocess"], snapshot["showing_raw"], snapshot["no_signal"]) == ("off", True, False)
    assert snapshot["model"] == MODEL
    assert snapshot["camera"] == CAMERA
    assert snapshot["stream"] == STREAM
    assert keys["C Shift+C"]["buttons"] == [{"action": "reconnect", "text": "c"},
                                            {"action": "next_camera", "text": "C"}]
    assert snapshot["flash"] == {"text": "new round: numbering restarts at 1", "seconds": 1.5}
    assert snapshot["timing"] == {"fps": 12.3, "detect_ms": 31.3, "preprocess_ms": 0.4, "stream_ms": 4.3}
    assert json.loads(json.dumps(snapshot)) == snapshot


def test_snapshot_shows_the_edit_help_while_editing(reader):
    reader.editor.active = True
    assert snapshot_of(reader)["edit_help"] == EDIT_HELP
    assert snapshot_of(reader)["flash"] is None


def test_while_editing_the_snapshot_gives_the_page_the_zones_to_drag_in_frame_pixels(reader):
    reader.editor.active = True
    editing = snapshot_of(reader)["editing"]
    layout = reader.layout
    assert editing["frame"] == [layout.width, layout.height]
    assert editing["radius"] == reader.editor.handle_radius()
    assert [zone["seat"] for zone in editing["zones"]] == ["dealer", "P1", "P2", "P3"]   # dealer first, as _hit expects
    assert editing["zones"][1]["points"] == layout.seats[1].polygon.tolist()
    json.dumps(editing)                                                                  # plain JSON types


def test_the_page_edits_zones_by_dragging_on_the_video_and_previews_the_drag():
    page = server_module.PAGE.read_text()
    assert 'data-action="edit_zones"' in page and '"Save zones" : "Edit zones"' in page
    assert '<div id="editHelp" class="edithelp"></div>' in page
    assert '<svg id="zonePreview" aria-hidden="true"></svg>' in page
    for event in ("down", "move", "up", "right"):
        assert f'sendZone("{event}"' in page
    assert 'actionQueue.push({ action: "zone_mouse", event, x: String(x), y: String(y) });' in page
    assert "picture.setPointerCapture(event.pointerId);" in page
    assert '<div class="edit">' not in page                       # the help left the Hands section


def test_snapshot_hands_carry_the_seat_id_and_its_display_name(reader):
    reader.rename_seat("P1", "Ann")
    reader.rename_seat("dealer", "House")
    hands = {hand["seat"]: hand["name"] for hand in snapshot_of(reader)["hands"]}
    assert hands == {"dealer": "House", "P1": "Ann", "P2": "P2", "P3": "P3"}


def new_reader(tmp_path, players):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20)
    return Reader(tracker, SeatLayout(players, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")


def outcomes_of(reader):
    return [(hand["seat"], hand["part"], hand["outcome"]) for hand in snapshot_of(reader)["hands"]]


def test_snapshot_gives_each_player_hand_its_outcome_and_the_dealer_its_own_mark(tmp_path):
    reader = new_reader(tmp_path, 3)
    place(reader, ("KC", 0, -30), ("7D", 0, 30), ("AS", 1, -30), ("KH", 1, 30), ("9S", 2, -30), ("8H", 2, 30),
          ("5C", 3, -30), ("6H", 3, 30))
    frame = np.zeros((H, W, 3), np.uint8)
    corner = Detection("2C", 0.9, 5.0, H - 5.0)                         # in no seat
    reader.process(frame, [corner])
    reader.process(frame, [corner])
    assert outcomes_of(reader) == [("dealer", None, None), ("P1", None, "blackjack"), ("P2", None, "push"),
                                   ("P3", None, "lose"), ("OTHER", None, None)]


def test_snapshot_marks_a_dealer_blackjack_and_a_player_loss(tmp_path):
    reader = new_reader(tmp_path, 1)
    place(reader, ("AC", 0, -30), ("QS", 0, 30), ("KS", 1, -30), ("8H", 1, 30))
    assert outcomes_of(reader) == [("dealer", None, "blackjack"), ("P1", None, "lose")]


def test_each_hand_of_a_split_seat_gets_its_own_outcome(tmp_path):
    reader = new_reader(tmp_path, 1)
    place(reader, ("8S", 1, -30), ("8H", 1, 30))
    reader.split_seat("P1")
    table = [("KC", 0, -30), ("8D", 0, 30), ("8S", 1, -30), ("8H", 1, 30), ("KS", 1, -70), ("3C", 1, 70)]
    place(reader, *table)
    assert outcomes_of(reader) == [("dealer", None, None), ("P1", 1, "push"), ("P1", 2, "lose")]   # 18, 11 v 18

    place(reader, *table, ("QD", 1, 110))
    assert outcomes_of(reader) == [("dealer", None, None), ("P1", 1, "push"), ("P1", 2, "win")]    # 21 v 18


def hand_rows(snapshot):
    return [(hand["seat"], hand["name"], hand["part"], [card["label"] for card in hand["cards"]], hand["hint"],
             hand["can_split"]) for hand in snapshot["hands"]]


def test_player_hands_get_a_firm_a_close_and_a_normal_tip_from_the_unseen_cards(tmp_path):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20, decks=2)
    reader = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    place(reader, ("10D", 0, -30), ("BACK", 0, 30), ("10S", 1, -30), ("QH", 1, 30), ("10C", 2, -30), ("6H", 2, 30),
          ("AS", 3, -30), ("7H", 3, 30))
    hands = {hand["seat"]: hand for hand in snapshot_of(reader)["hands"]}
    assert (hands["P1"]["hint"], hands["P1"]["tip"]["text"], hands["P1"]["tip"]["tone"]) == ("stand", "Stand.", "firm")
    assert hands["P1"]["tip"]["gap"] >= 10
    assert hands["P1"]["tip"]["title"].endswith("over hit, against 97 unseen cards")   # 104 less 7 faces
    close = hands["P2"]                                              # hard 16 against a 10
    assert close["tip"]["tone"] == "close" and close["tip"]["text"] == f"Close: {close['hint']}"
    normal = hands["P3"]                                             # soft 18 against a 10
    assert (normal["hint"], normal["tip"]["text"], normal["tip"]["tone"]) == ("hit", "Hit", "normal")
    assert 3 <= normal["tip"]["gap"] < 10
    assert hands["dealer"]["tip"] is None and hands["dealer"]["hint"] is None


def test_a_player_hand_falls_back_to_basic_strategy_without_values(reader, monkeypatch):
    monkeypatch.setattr("cardReader.tips.play_values", lambda *args: None)
    hands = {hand["seat"]: hand for hand in snapshot_of(reader)["hands"]}
    assert hands["P1"]["hint"] == "stand"                            # hard 16 against a 6
    assert hands["P1"]["tip"]["text"] == "Stand" and hands["P1"]["tip"]["tone"] == "normal"
    assert hands["P1"]["tip"]["gap"] is None and "basic strategy" in hands["P1"]["tip"]["title"]


@pytest.mark.parametrize(("seen", "hint", "text"), [
    ([], "bet-flat", "Bet flat"),                                    # true count 0
    (["2S", "3S"], "bet-more", "Bet more"),                          # +2 over 50 cards: +2.1
    (["2S", "3S", "4S", "5S", "6S"], "bet-more", "Bet more."),       # +5.5: firm at +4
    (["KS"], "bet-less", "Bet less"),                                # -1.0
    (["KS", "QS", "JS", "10S", "AS"], "bet-less", "Bet less."),      # -5.5: firm at -2
])
def test_empty_player_seats_get_a_bet_tip_from_the_true_count(tmp_path, seen, hint, text):
    reader = new_reader(tmp_path, 3)
    place(reader, *[(label, 0, 60 * i - 120) for i, label in enumerate(seen)])   # all in the dealer's strip
    hands = {hand["seat"]: hand for hand in snapshot_of(reader)["hands"]}
    for seat in ["P1", "P2", "P3"]:
        assert (hands[seat]["hint"], hands[seat]["tip"]["text"], hands[seat]["tip"]["gap"]) == (hint, text, None)
    assert hands["dealer"]["tip"] is None


def test_snapshot_offers_a_split_only_on_a_players_pair_and_shows_split_hands_by_part(tmp_path):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20)
    reader = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    reader.rename_seat("P1", "Ann")
    table = [("6C", 0, -30), ("6D", 0, 30), ("8S", 1, -30), ("8H", 1, 30), ("9S", 2, -30), ("9H", 2, 30)]
    place(reader, *table)
    assert hand_rows(snapshot_of(reader)) == [
        ("dealer", "DEALER", None, ["6C", "6D"], None, False),         # the dealer's pair is never split
        ("P1", "Ann", None, ["8S", "8H"], "split", True),
        ("P2", "P2", None, ["9S", "9H"], "split", True),
        ("P3", "P3", None, [], "bet-more", False)]                     # true count +2.3

    reader.split_seat("P1")
    assert hand_rows(snapshot_of(reader))[1:3] == [
        ("P1", "Ann", 1, ["8S"], None, False), ("P1", "Ann", 2, ["8H"], None, False)]

    place(reader, *table, ("8D", 1, -70), ("3C", 1, 70))
    assert hand_rows(snapshot_of(reader))[1:3] == [
        ("P1", "Ann", 1, ["8S", "8D"], "stand", False),                # 8,8 again: hard 16, no resplit
        ("P1", "Ann", 2, ["8H", "3C"], "double", False)]


def test_snapshot_offers_a_double_toggle_on_two_and_three_card_player_hands_and_lights_it(reader):
    def doubles(reader):
        return [(hand["seat"], hand["can_double"], hand["doubled"]) for hand in snapshot_of(reader)["hands"]]

    assert doubles(reader) == [("dealer", False, False), ("P1", True, False), ("P2", False, False),
                               ("P3", False, False)]                   # the dealer's 6C and P2's 2S are one card
    assert reader.double_hand("P1", "") is True
    assert doubles(reader)[1] == ("P1", True, True)
    table = [("6C", 0, 0), ("KS", 1, -30), ("6H", 1, 30), ("2S", 2, 0)]
    place(reader, *table, ("4D", 1, 0))                                # three cards: still offered, still lit
    assert doubles(reader)[1] == ("P1", True, True)
    place(reader, *table, ("4D", 1, 0), ("AC", 1, 60))                 # four: no toggle, the mark kept for the record
    assert doubles(reader)[1] == ("P1", False, True)
    reader.new_round()
    assert doubles(reader)[1] == ("P1", False, False)


def test_the_snapshot_gives_each_seat_its_results_chip_once_with_the_breakdown_in_its_hover_text(tmp_path):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=2 * FRAME, match_dist=20, hidden_seconds=3 * FRAME)
    reader = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")

    def sweep():
        for _ in range(5):
            reader.process(np.zeros((H, W, 3), np.uint8), [])             # every card is collected
        reader.new_round()

    dealer = [("9C", 0, -30), ("8D", 0, 30)]                                 # 17
    place(reader, *dealer, ("AS", 1, -30), ("KD", 1, 30), ("KS", 2, -30), ("8H", 2, 30))   # a blackjack; 18 wins
    reader.double_hand("P2", "")
    sweep()
    place(reader, *dealer, ("KH", 1, -30), ("6D", 1, 30), ("KS", 2, -30), ("9H", 2, 30))   # 16 loses; 19 wins
    sweep()
    place(reader, *dealer, ("7H", 1, -60), ("8C", 1, 0), ("9S", 1, 60), ("KS", 2, -30), ("7S", 2, 30))  # a bust; a push
    sweep()
    place(reader, ("9C", 0, 0), ("KH", 1, -30), ("6D", 1, 30))               # the dealer never finishes: unsettled
    sweep()
    assert [record.units for closed in reader.shoe_log.rounds for record in closed.records] == [1.5, 2, -1, 1, -1, 0, 0]

    place(reader, ("8S", 1, -30), ("8H", 1, 30))
    reader.split_seat("P1")
    results = [(hand["seat"], hand["part"], hand["results"]) for hand in snapshot_of(reader)["hands"]]
    assert results == [
        ("dealer", None, None),
        ("P1", 1, {"text": "1-0-2 \u22120.5",                                   # 1.5 - 1 - 1 = -0.5 over 4 hands
                   "title": "1 win (1 blackjack), 0 pushes, 2 losses (1 bust), 1 unsettled, net \u22120.5 units"}),
        ("P1", 2, None),                                                       # a split seat shows its chip once
        ("P2", None, {"text": "2-1-0 +3", "title": "2 wins, 1 push, 0 losses, net +3 units"}),
        ("P3", None, None)]                                                    # no hand recorded yet


@pytest.mark.parametrize(("units", "text"), [(0, "0"), (1, "+1"), (-1, "\u22121"), (1.5, "+1.5"), (-2.5, "\u22122.5")])
def test_the_chips_units_carry_a_sign_with_a_true_minus_and_a_singular_unit_at_one(units, text):
    from cardReader.shoeLog import SeatResults
    from cardReader.sidebar.snapshot import _results

    chip = _results(SeatResults(units=units))
    assert chip["text"].endswith(" " + text)
    assert chip["title"].endswith(f"net {text} unit" if abs(units) == 1 else f"net {text} units")


def test_the_page_shows_each_seats_results_chip_and_a_double_toggle_beside_split():
    page = server_module.PAGE.read_text()
    assert ".results { margin-left: .4em; font-size: .7em;" in page
    assert "grid-template-columns: 9rem minmax(0, 1fr) auto auto;" in page    # a name and its chip side by side
    assert ": `${esc(title)}${resultsChip(hand)}`;" in page and '<div class="seat"${renamable}>${name}</div>' in page
    assert '`<span class="results" title="${esc(results.title)}">${esc(results.text)}</span>`' in page
    assert 'if (event.target.closest(".results")) return;' in page            # a click on the chip is no rename
    assert ".play button.on { background: var(--badge); border-color: var(--badge); color: #000;" in page
    assert '<button data-action="double_hand" data-seat="${seat}"${part}${hand.doubled ? \' class="on"\' : ""}`' in page
    assert 'const part = hand.part ? ` data-part="${hand.part}"` : "";' in page
    assert "postAction({ action: button.dataset.action, seat: button.dataset.seat, part: button.dataset.part });" \
        in page
    assert "#seats { grid-area: seats; container-type: inline-size; }" in page
    assert '.hand.player { grid-template-areas: "seat total" "cards cards" "hint hint"; }' in page   # narrow Hands


@pytest.fixture
def server():
    server = SidebarServer("127.0.0.1", 0)
    yield server
    server.close()


def test_the_snapshot_says_when_the_turned_frame_stands_portrait(reader):
    assert snapshot_of(reader)["portrait"] is False
    reader.turn(1, W, H)
    assert snapshot_of(reader)["portrait"] is True


def test_cards_left_lies_across_under_a_landscape_video_and_stands_beside_a_portrait_one():
    page = server_module.PAGE.read_text()
    assert 'grid-template-areas: "video" "stream" "deck";' in page
    assert 'grid-template-areas: "video deck" "stream stream";' in page   # portrait: the Stream bar under both
    assert "const across = wideScreen.matches && !latest.portrait;" in page
    assert 'setHtml("deckBody", across ? renderDeckAcross(latest.grid, marked) : renderDeck(latest.grid, marked));' \
        in page
    assert "grid-template-columns: 2.2em repeat(13, minmax(0, 1fr));" in page            # tiles fill the width
    assert ".tile .face .pip { font-size: 2em;" in page and ".suitlabel { font-size: 2em;" in page   # big suits
    assert "grid-template-rows: var(--row) var(--row) repeat(4, minmax(var(--card), 1fr)) var(--row);" in page


def test_suits_are_drawn_as_svg_shapes_in_the_text_colour_rather_than_font_characters():
    page = server_module.PAGE.read_text()
    for code in ("2660", "2663", "2665", "2666"):                 # no suit character, in any spelling
        assert f"0x{code}" not in page and f"\\u{code}" not in page
    assert not any(symbol in page for symbol in "♠♣♥♦")
    for suit in "SHDC":
        assert f"    {suit}: '<" in page                          # one shape per suit in SUIT_SHAPES
    assert '`<svg class="suit" viewBox="2 0 20 24" role="img" aria-label="${SUIT_NAMES[suit]}">' in page
    assert "fill: currentColor;" in page and "overflow: visible;" in page
    assert "SUIT[card.suit]" in page and "SUIT[suit]" in page and "SUIT[label.slice(-1)]" in page   # all three places


def test_cards_left_fits_its_columns_height_at_any_turn_on_a_wide_screen():
    page = server_module.PAGE.read_text()
    assert "grid-template-rows: auto auto minmax(var(--deck-min), 1fr);" in page        # landscape: the height left
    assert "#deck { container-type: size; display: flex; flex-direction: column; }" in page   # sized by its height
    assert "(100cqh - var(--deck-chrome)) / 14.2" in page and "(100cqh - var(--deck-chrome)) / 5.9" in page  # rows only
    assert "--card-w: calc(var(--card-h) / 1.17);" in page                              # tiles keep a card-like shape
    assert "#zonePreview { position: absolute; left: 0; top: 0; width: 0; height: 0;" in page  # adds no height


def test_the_rotate_buttons_turn_the_view_as_the_angle_keys_do():
    page = server_module.PAGE.read_text()
    assert 'data-action="turn_left" title="Turn anticlockwise (&lt;)" aria-label="Turn anticlockwise">' in page
    assert 'data-action="turn_right" title="Turn clockwise (&gt;)" aria-label="Turn clockwise">' in page
    assert (ACTION_KEYS["turn_left"], ACTION_KEYS["turn_right"]) == (ord("<"), ord(">"))


def test_the_chips_are_decoration_behind_the_page_credited_in_their_licence():
    page = server_module.PAGE.read_text()
    assert '<div id="chips" aria-hidden="true"></div>' in page
    assert "#chips { position: fixed; inset: 0; z-index: 0; overflow: hidden; pointer-events: none; }" in page
    assert "background: var(--panel); border-radius: .6rem;  /* so no chip sits behind the text */" in page
    licence = server_module.PAGE.with_name("PokerChip-LICENSE.txt").read_text()
    assert "react-pokerchip by yh54321" in licence and "MIT License" in licence
    assert "Copyright (c) 2023 yh54321" in licence


def test_the_server_serves_a_saved_game_summary_and_nothing_outside_its_folder(tmp_path):
    (tmp_path / "2026-12-03_214012_dim-lamp.png").write_bytes(b"\x89PNG fake")
    (tmp_path / "secret.txt").write_text("no")
    games = SidebarServer("127.0.0.1", 0, tmp_path)
    try:
        with urllib.request.urlopen(games.url + "games/2026-12-03_214012_dim-lamp.png", timeout=5) as png:
            assert png.headers.get_content_type() == "image/png" and png.read() == b"\x89PNG fake"
        for path in ("games/missing.png", "games/secret.txt", "games/..%2Fsecret.png", "games/a/b.png", "games/.png"):
            with pytest.raises(urllib.error.HTTPError, match="404"):
                urllib.request.urlopen(games.url + path, timeout=5)
    finally:
        games.close()


def test_the_page_logs_mistakes_from_the_video_hands_and_tiles_and_shows_the_summary():
    page = server_module.PAGE.read_text()
    assert '<div class="headrow"><h2>GAME</h2><span class="headtools">' in page and '<div id="gameBody"></div>' in page
    assert 'postAction({ action: "start_game", decks: startDecks, label });' in page
    assert "const POPUP_KEYS = { w: \"wrong\", d: \"double\", n: \"phantom\" };" in page
    assert 'const body = { action: "mark", kind, card: target.label };' in page
    assert 'postAction({ action: "missed", name })' in page
    assert 'picture.addEventListener("click", (event) => {' in page          # a card on the video
    assert 'const chip = event.target.closest(".chip[data-order]");' in page   # its chip under Hands
    assert 'const tile = event.target.closest(".tile[data-name]:not(.unseen)");' in page   # a counted card's tile
    assert '<div id="summaryPanel" role="dialog" aria-label="Game summary" hidden>' in page
    assert "function parseCardName(text) {" in page


def test_server_serves_the_page_and_streams_the_last_snapshot(server):
    page = urllib.request.urlopen(server.url, timeout=5).read().decode()
    assert "new EventSource(\"/events\")" in page
    with pytest.raises(urllib.error.HTTPError, match="404"):
        urllib.request.urlopen(server.url + "missing", timeout=5)
    with urllib.request.urlopen(server.url + "Inter-Regular.woff2", timeout=5) as font:
        assert font.headers.get_content_type() == "font/woff2"
        assert font.read() == server_module.FONT.read_bytes() and server_module.FONT.read_bytes()[:4] == b"wOF2"

    snapshot = {"count": {"headline": "+1.0"}, "timing": {"fps": 12.0}}
    server.publish(snapshot)
    port = int(server.url.rsplit(":", 1)[1].strip("/"))
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("GET", "/events")
    response = connection.getresponse()
    assert response.getheader("Content-Type") == "text/event-stream"
    line = response.readline().decode()
    assert line.startswith("data: ") and json.loads(line[len("data: "):]) == snapshot
    connection.close()


def read_part(response) -> tuple[str, bytes]:
    """The next part of a /video response: its content type and its body."""
    assert response.readline() == b"--frame\r\n"
    headers = {}
    while (line := response.readline().decode().strip()):
        name, value = line.split(": ", 1)
        headers[name] = value
    body = response.read(int(headers["Content-Length"]))
    assert response.read(2) == b"\r\n"
    return headers["Content-Type"], body


def test_the_video_sends_the_last_frame_at_once_then_each_new_one_and_counts_its_viewers(server):
    assert not server.watching
    server.publish_frame(b"first")
    port = int(server.url.rsplit(":", 1)[1].strip("/"))
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("GET", "/video")
    response = connection.getresponse()
    assert response.getheader("Content-Type") == "multipart/x-mixed-replace; boundary=frame"
    assert read_part(response) == ("image/jpeg", b"first")
    assert server.watching
    server.publish_frame(b"second")
    assert read_part(response) == ("image/jpeg", b"second")

    response.close()
    connection.close()
    deadline = time.monotonic() + 5
    while server.watching and time.monotonic() < deadline:  # a closed stream is noticed when a frame is sent
        server.publish_frame(b"more")
        time.sleep(0.01)
    assert not server.watching


def test_a_slow_viewer_skips_to_the_newest_frame_and_waits_only_so_long_for_one(server, monkeypatch):
    monkeypatch.setattr(server_module, "KEEPALIVE_SECONDS", 0.01)
    assert server._next_frame(0) == (None, 0)
    server.publish_frame(b"one")
    server.publish_frame(b"two")
    assert server._next_frame(0) == (b"two", 2)
    assert server._next_frame(2) == (None, 2)


def test_the_page_shows_the_video_beside_the_sections_with_size_buttons_and_forwards_typed_keys():
    page = server_module.PAGE.read_text()
    assert '<img id="videoFeed" alt="Live camera view" draggable="false">' in page
    assert "videoFeed.src = `/video?${Date.now()}`;" in page
    assert "grid-template-columns: minmax(0, 3fr) minmax(26rem, 2fr);" in page
    assert 'postAction({ action: "stream_scale", scale: button.dataset.scale });' in page
    assert 'if (key === "q") postAction({ action: "quit" });' in page   # q asks first, like the Q button
    assert 'else postAction({ action: "key", key });' in page
    assert "if (dialogOpen() || event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;" in page


def post(server, body: bytes, content_type="application/json") -> int:
    """POST body to /action; returns the status code."""
    request = urllib.request.Request(server.url + "action", data=body, headers={"Content-Type": content_type})
    try:
        return urllib.request.urlopen(request, timeout=5).status
    except urllib.error.HTTPError as error:
        return error.code


def test_posted_actions_are_drained_in_order_and_bad_posts_are_refused(server):
    assert server.drain_actions() == []
    assert post(server, b'{"action": "new_round"}') == 204
    assert post(server, b'{"action": "quit"}') == 204
    assert post(server, b'{"action": "rename_seat", "seat": "P1", "name": "Ann"}') == 204
    assert server.drain_actions() == [{"action": "new_round"}, {"action": "quit"},
                                      {"action": "rename_seat", "seat": "P1", "name": "Ann"}]
    assert server.drain_actions() == []

    assert post(server, b'{"action": "quit"}', content_type="text/plain") == 415   # what another site could send
    assert post(server, b"not json") == 400
    assert post(server, b'["new_round"]') == 400
    assert post(server, b'"new_round"') == 400
    assert post(server, b'{"action": 7}') == 400
    assert post(server, b'{"button": "quit"}') == 400
    assert post(server, b'{"action": "rename_seat", "seat": "P1", "name": 5}') == 400
    assert post(server, b'{"action": "rename_seat", "seat": ["P1"], "name": "Ann"}') == 400
    assert post(server, b'{"action": "' + b"x" * 2000 + b'"}') == 400
    assert server.drain_actions() == []


def test_stop_actions_returns_every_action_taken_and_refuses_any_after(server):
    assert post(server, b'{"action": "new_round"}') == 204
    assert post(server, b'{"action": "end_game"}') == 204
    assert server.stop_actions() == [{"action": "new_round"}, {"action": "end_game"}]
    assert post(server, b'{"action": "end_game"}') == 503         # after the cutoff: refused, never a lost 204
    assert server.drain_actions() == [] and server.stop_actions() == []


def test_no_action_is_both_taken_and_left_behind_when_intake_stops_mid_stream(server):
    results, stop = queue.Queue(), threading.Event()

    def keep_posting():
        try:
            while not stop.is_set():
                results.put(post(server, b'{"action": "new_round"}'))
        except Exception as error:                               # handed to the test thread, which raises it
            results.put(error)

    def next_status() -> int:
        status = results.get(timeout=10)   # longer than post's own timeout: a stuck post fails, never hangs
        if isinstance(status, Exception):
            raise status
        return status

    poster = threading.Thread(target=keep_posting, daemon=True)
    poster.start()
    try:
        statuses = [next_status() for _ in range(5)]
        taken = server.stop_actions()
        deadline = time.monotonic() + 10
        while statuses[-1] != 503:                                # posts go on after the cutoff until one is refused
            assert time.monotonic() < deadline, "no post was refused after stop_actions"
            statuses.append(next_status())
    finally:
        stop.set()
        poster.join(timeout=10)
    assert not poster.is_alive()
    while not results.empty():                                    # the post in flight when the worker stopped
        statuses.append(next_status())
    # every 204 was taken before the cutoff and is in what stop_actions returned; every post after it got 503
    assert statuses.count(204) == len(taken) and set(statuses) == {204, 503}
    assert server.drain_actions() == []


def test_every_button_presses_a_key_the_reader_handles():
    assert ACTION_KEYS["players_3"] == ord("3") and ACTION_KEYS["new_shoe"] == ord("R")
    assert set(ACTION_KEYS) == {f"players_{n}" for n in range(1, 6)} | {
        "placement_numbers", "grey_boxes", "new_round", "rescan", "undo", "merge", "new_shoe", "reconnect",
        "next_camera", "preprocess", "raw_or_enhanced", "turn_left", "turn_right", "quit", "edit_zones", "save_frame"}
    assert set(BUTTONS) <= {key for key, _ in KEY_LIST}


def test_undo_and_merge_are_buttons_in_the_table_row_and_merge_opens_two_number_fields(reader):
    keys = {entry["key"]: entry for entry in snapshot_of(reader)["keys"]}
    assert keys["U"]["buttons"] == [{"action": "undo", "text": "u"}] and keys["U"]["group"] == "table"
    assert keys["M"]["buttons"] == [{"action": "merge", "text": "m"}] and keys["M"]["group"] == "table"
    page = server_module.PAGE.read_text()
    assert 'if (button.dataset.action === "merge") startMerge(button);' in page
    assert 'postAction({ action: "merge", from: from.value.trim(), to: to.value.trim() });' in page
    assert 'aria-label="Card to fold in"' in page and 'aria-label="Card it joins"' in page


def test_every_key_has_one_page_group_and_each_group_is_one_run_of_the_list():
    assert set(KEY_GROUPS) == {key for key, _ in KEY_LIST}
    groups = [KEY_GROUPS[key] for key, _ in KEY_LIST]
    rows = [group for i, group in enumerate(groups) if i == 0 or group != groups[i - 1]]
    assert rows == ["table", "overlay", "image", "camera", "more"]   # each group's keys are consecutive


def test_controls_sit_by_purpose_with_plain_labels_and_keys_in_hover_text_and_a_sheet():
    page = server_module.PAGE.read_text()
    assert 'id="keys"' not in page and "keysCollapsed" not in page                  # the Keys section is gone
    # the Hands toolbar: players and decks by the heading, the round's actions under it
    assert '<h2 id="seatsTitle">HANDS</h2><div id="tableBody" class="toolbar"></div>' in page
    assert '["new_round", "New round", "R"], ["rescan", "Rescan", "X"], ["undo", "Undo", "U"]' in page
    assert '`<button data-action="${action}" title="${label} (${key})">${label}</button>`' in page
    assert 'postAction({ action: "set_decks", decks: button.dataset.decks });' in page
    # the View row under the Stream bar, its toggles lit when on
    assert 'toggle("grey_boxes", "Grey boxes", snapshot.view.grey_boxes, "G")' in page
    assert 'toggle("placement_numbers", "Numbers", snapshot.view.numbers, "N")' in page
    assert 'data-action="save_frame" title="Save this frame for labelling (S)"' in page
    # Settings behind the gear, and the ? key sheet
    assert '<div id="settingsPanel" role="dialog" aria-label="Settings" hidden></div>' in page
    assert 'postAction({ action: "switch_camera", index: button.dataset.camera });' in page
    assert '<button id="sheetButton" title="Every key (?)" aria-label="Keys">?</button>' in page
    assert "if (key === \"?\") {" in page and "renderSheet(latest.keys)" in page


def test_the_page_colours_every_count_cue_and_stacks_hands_above_cards_left_when_narrow():
    page = server_module.PAGE.read_text()
    assert "const tone = `lean-${count.lean}`;" in page                      # coloured by blackjack.count_lean
    for lean, colour in [("player", "green"), ("house", "amber"), ("dealer", "red")]:
        assert f".lean-{lean} {{ color: var(--{colour}); }}" in page
    assert 'grid-template-areas: "video" "stream" "game" "count" "shoe" "seats" "deck" "status";' in page  # narrow
    assert 'grid-template-areas: "game" "count" "shoe" "seats" "status";' in page                          # wide, right


def test_the_page_styles_tips_by_tone_and_play_and_shows_their_lead_and_hover():
    page = server_module.PAGE.read_text()
    assert ".hint.firm { font-weight: 700; text-transform: uppercase; }" in page
    assert ".hint.close { background: none; color: var(--tip); }" in page
    for play, colour in [("hit", "amber"), ("stand", "green"), ("double", "seat"), ("split", "duplicate"),
                         ("bet-more", "green"), ("bet-less", "red"), ("bet-flat", "dim")]:
        assert f".hint.{play} {{ --tip: var(--{colour}); }}" in page
    assert 'class="hint ${esc(hand.hint)} ${esc(tip.tone)}" title="${esc(tip.title)}">${esc(tip.text)}</div>' in page
    assert '${tip.gap >= 0 ? "+" : ""}${tip.gap}</span>' in page
    assert "${handButtons(hand)}${renderTip(hand)}" in page


def test_the_shoe_writes_left_tens_and_aces_as_one_size_count_of_total_and_no_face_down_count_is_shown():
    page = server_module.PAGE.read_text()
    assert "<span class=\"value\">${left} of ${total}</span>" in page            # "39 of 52", one size
    for label, left, total in [("Left", "cards_left", "deck_size"), ("Tens", "tens_left", "tens_total"),
                               ("Aces", "aces_left", "aces_total")]:
        assert f'figure("{label}", shoe.{left}, shoe.{total})' in page
    assert "return `${bar}${figures}<div class=\"shoefacts\">" in page           # under the bar, above Rich
    for gone in ["fraction(", ".fraction", "face down", "Face down", "unrevealed"]:
        assert gone not in page


def test_the_count_facts_match_the_grid_after_a_shoe_of_high_cards(tmp_path):
    reader = new_reader(tmp_path, 3)
    place(reader, ("AS", 1, -30), ("KH", 1, 30), ("10D", 2, -30), ("AC", 2, 30))
    snapshot = snapshot_of(reader)
    rows = {row["rank"]: row for row in snapshot["grid"]}
    high_in_grid = sum(rows[rank]["left"] for rank in ["10", "J", "Q", "K", "A"])
    tens_in_grid = sum(rows[rank]["left"] for rank in ["10", "J", "Q", "K"])
    assert (snapshot["shoe"]["tens_left"], snapshot["shoe"]["aces_left"]) == (14, 2)   # tens apart from aces
    assert (tens_in_grid, rows["A"]["left"], high_in_grid) == (14, 2, 16)
    assert snapshot["count"]["cue"] == "low cards left \u00b7 favours dealer"


def test_with_two_decks_the_count_grid_and_odds_use_every_copy(tmp_path):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20, decks=2)
    reader = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    place(reader, ("AS", 1, -30), ("KH", 1, 30), ("10D", 2, 0))
    snapshot = snapshot_of(reader)
    shoe = snapshot["shoe"]
    assert snapshot["decks"] == 2
    assert (shoe["cards_left"], shoe["deck_size"]) == (101, 104)
    assert (shoe["tens_left"], shoe["tens_total"], shoe["aces_left"], shoe["aces_total"]) == (30, 32, 7, 8)
    rows = {row["rank"]: row for row in snapshot["grid"]}
    ace_of_spades = rows["A"]["cards"][0]
    assert (ace_of_spades["state"], ace_of_spades["seen"], ace_of_spades["copies"]) == ("pending", 1, 2)
    assert (rows["A"]["cards"][1]["state"], rows["A"]["cards"][1]["seen"]) == ("unseen", 0)
    assert (rows["A"]["left"], rows["K"]["left"], rows["10"]["left"], rows["2"]["left"]) == (7, 7, 7, 8)
    hands = {hand["seat"]: hand for hand in snapshot["hands"]}
    assert hands["P2"]["odds"] == {"blackjack": 7}                # 7 aces among 101 unseen copies (one deck: 6%)


def test_cards_left_is_one_figure_with_face_down_cards_a_duplicate_and_fewer_decks(tmp_path):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20, decks=3)
    reader = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    empty = np.zeros((H, W, 3), np.uint8)
    place(reader, ("KH", 1, 0), ("KH", 2, 0), ("KH", 3, 0))     # three copies with three decks
    for _ in range(5):
        reader.process(empty, [])
    reader.handle_key(ord("r"), empty)
    reader.cycle_decks()
    assert reader.cycle_decks() == 2                             # lowered mid-shoe: two KH still count
    place(reader, ("5C", 0, -30), ("BACK", 0, 30), ("KH", 1, -30), ("9D", 1, 30), ("2S", 2, -30), ("BACK", 2, 30))
    snapshot = snapshot_of(reader)
    shoe = snapshot["shoe"]
    grid_left = sum(row["left"] for row in snapshot["grid"])
    unseen = DealtCards.from_tracker(reader.tracker).unseen()
    assert "KH" in DealtCards.from_tracker(reader.tracker).duplicates   # the third KH this round
    assert shoe["cards_left"] == grid_left == len(unseen) == 99      # KH twice, 5C, 9D, 2S seen; both BACKs left
    assert shoe["deck_size"] == 104
    assert reader.count.cards_left == 97                             # the true count's divisor leaves out both


def test_the_page_offers_the_decks_on_the_hands_toolbar_and_dims_tiles_by_copies_seen():
    page = server_module.PAGE.read_text()
    assert 'title="${n} deck${n > 1 ? "s" : ""} in the shoe">${n}</button>`' in page
    assert 'setHtml("tableBody", renderPlayersDecks(latest));' in page
    assert "linear-gradient(to right, var(--seen-tint) var(--seen), #fff var(--seen))" in page
    assert "`${card.seen} of ${card.copies} seen`" in page
    assert "--seen: ${(100 * card.seen / card.copies).toFixed(1)}%" in page


def test_the_snapshot_follows_the_counting_system(reader):
    reader.set_count_system("uston_apc")          # seen: 2S (locked), 6C, KS, 6H
    snapshot = snapshot_of(reader)
    rows = {row["rank"]: row for row in snapshot["grid"]}
    assert snapshot["count_system"]["current"] == "uston_apc"
    assert [rows[rank]["value"] for rank in ["2", "5", "9", "K", "A"]] == [1, 3, -1, -3, 0]
    assert snapshot["count"]["running"] == "+2"     # 1 + 2 - 3 + 2
    assert snapshot["count"]["headline"] == "+1.1"  # +2 per 48/26 half-decks left
    assert (snapshot["count"]["divisor"], snapshot["count"]["unit"]) == ("1.8", "half-decks")


def test_the_dealer_with_a_hole_card_gets_its_blackjack_chance_and_loose_cards_none(tmp_path):
    reader = new_reader(tmp_path, 2)
    place(reader, ("AS", 0, -30), ("BACK", 0, 30))
    loose = [Detection("7C", 0.9, 5.0, 5.0)]                       # a corner of the frame, in no seat
    frame = np.zeros((H, W, 3), np.uint8)
    reader.process(frame, loose)
    reader.process(frame, loose)
    hands = {hand["seat"]: hand for hand in snapshot_of(reader)["hands"]}
    # 16 tens among 50 unseen (AS, 7C seen); "21" leaves blackjack out
    assert hands["dealer"]["odds"] == {"blackjack": 32, "21": 5, "20": 13, "19": 13, "18": 11, "17": 13, "bust": 12}
    assert hands["dealer"]["insurance"] == "skip"                  # 16 of 50 is under a third
    assert hands["OTHER"]["odds"] is None and hands["OTHER"]["insurance"] is None and hands["OTHER"]["stand"] is None
    assert hands["P1"]["odds"] == {"blackjack": 4}                 # 2 * 3/50 aces * 16/49 tens = 3.9%


def test_the_page_renders_each_hands_odds_as_a_row_of_stat_tiles():
    page = server_module.PAGE.read_text()
    assert "${renderOdds(hand)}" in page
    assert 'const NEXT_CARD = ["21", "20", "19", "18", "bust"];' in page
    assert 'statTile("BLACKJACK", hand.odds.blackjack)' in page
    assert '<span class="stat"><span class="label">${esc(label)}</span><span class="value">' in page
    assert ".hand .odds { grid-column: 1 / -1; display: flex; flex-wrap: wrap;" in page
    assert "font-size: 1.4rem; font-weight: 700;" in page
    assert "next card:" not in page and "blackjack chance" not in page


def test_the_page_renders_the_dealers_finals_insurance_and_each_players_stand_row():
    page = server_module.PAGE.read_text()
    assert 'const DEALER_FINALS = ["blackjack", "21", "20", "19", "18", "17", "bust"];' in page
    assert 'if (hand.kind === "dealer") return renderDealerOdds(hand);' in page
    assert 'textTile("INSURANCE", hand.insurance.toUpperCase())' in page
    assert 'const STAND = ["win", "push", "lose"];' in page
    assert '<div class="odds"><span class="group">STAND</span>${percentTiles(hand.stand, STAND)}</div>' in page
    assert ".hand .odds .group {" in page


def test_a_snapshot_plays_the_dealer_out_once_for_every_hand(tmp_path):
    reader = new_reader(tmp_path, 3)
    place(reader, ("9C", 0, 0), ("KS", 1, -30), ("6H", 1, 30), ("10D", 2, -30), ("2H", 2, 30),
          ("5S", 3, -30), ("7C", 3, 30))
    _dealer_finals.cache_clear()
    hands = {hand["seat"]: hand for hand in snapshot_of(reader)["hands"]}
    assert _dealer_finals.cache_info().misses == 1
    for seat in ("P1", "P2", "P3"):
        stand = hands[seat]["stand"]
        assert set(stand) == {"win", "push", "lose"} and 99 <= sum(stand.values()) <= 101
    assert "blackjack" not in hands["dealer"]["odds"] and hands["dealer"]["insurance"] is None
    assert 99 <= sum(hands["dealer"]["odds"].values()) <= 101


def test_the_page_shows_a_finished_hand_how_likely_its_result_was_in_place_of_its_live_odds():
    page = server_module.PAGE.read_text()
    render_odds = page[page.index("function renderOdds(hand) {"):page.index("function renderDealerOdds(hand)")]
    first_line = render_odds.splitlines()[1].strip()
    assert first_line == "if (hand.was) return renderWas(hand.was);"     # before the live rows and the dealer's
    assert "let tiles = statTile(was.result.toUpperCase(), was.chance);" in page
    assert "if (was.stand) tiles += statTile(was.stand.result.toUpperCase(), was.stand.chance);" in page
    assert '<div class="odds"><span class="group">Odds were</span>${tiles}</div>' in page


def test_a_finished_dealer_has_no_finals_and_its_players_no_stand_row(tmp_path):
    reader = new_reader(tmp_path, 1)
    place(reader, ("KC", 0, -30), ("7D", 0, 30), ("9S", 1, -30), ("8H", 1, 30))
    hands = {hand["seat"]: hand for hand in snapshot_of(reader)["hands"]}
    assert hands["dealer"]["odds"] is None and hands["dealer"]["insurance"] is None
    assert hands["P1"]["outcome"] == "push" and hands["P1"]["stand"] is None


def test_finished_hands_carry_how_likely_their_results_were(tmp_path):
    reader = new_reader(tmp_path, 2)
    place(reader, ("KC", 0, -30), ("7D", 0, 30), ("9S", 1, -30), ("8H", 1, 30), ("5C", 2, 0))
    loose = [Detection("7C", 0.9, 5.0, 5.0)]                       # a corner of the frame, in no seat
    frame = np.zeros((H, W, 3), np.uint8)
    reader.process(frame, loose)
    reader.process(frame, loose)
    unseen = DealtCards.from_tracker(reader.tracker).unseen()
    hands = {hand["seat"]: hand for hand in snapshot_of(reader)["hands"]}
    # P1 pushed with 17: 4 eights among the 46 unseen and its 8H; the stand figure replays the dealer from its KC
    assert hands["P1"]["was"] == {"result": "17", "chance": 9,
                                  "stand": stood_odds(["9S", "8H"], ["KC", "7D"], unseen)}
    assert hands["P1"]["was"]["stand"]["result"] == "push"
    assert hands["dealer"]["was"] == dealer_final_chance(["KC", "7D"], unseen)
    assert hands["dealer"]["was"]["result"] == "17"
    assert hands["P2"]["was"] is None and hands["P2"]["odds"] is not None   # one card: still playing
    assert hands["OTHER"]["was"] is None
    for hand in (hands["P1"], hands["dealer"]):
        assert hand["odds"] is None and hand["stand"] is None and hand["insurance"] is None


def test_a_hand_finished_before_the_dealer_has_no_stand_figure_yet(tmp_path):
    reader = new_reader(tmp_path, 1)
    place(reader, ("9C", 0, 0), ("KS", 1, -30), ("AH", 1, 30))
    hands = {hand["seat"]: hand for hand in snapshot_of(reader)["hands"]}
    # a blackjack over 49 unseen plus the KS and AH: 2 * 4/51 aces * 16/50 tens
    assert hands["P1"]["was"] == {"result": "blackjack", "chance": 5, "stand": None}
    assert hands["dealer"]["was"] is None


def test_the_shoe_figures_follow_two_decks_and_the_cut_card(tmp_path):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20, decks=2)
    reader = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    place(reader, ("AS", 1, -30), ("KH", 1, 30), ("10D", 2, -30), ("AC", 2, 30))
    snapshot = snapshot_of(reader)
    count = snapshot["count"]
    assert (count["headline"], count["divisor"], count["unit"]) == ("-2.1", "1.9", "decks")   # -4 over 100/52
    # 36 of 40 tens and aces are left of 100 cards: an even share is 40 * 100 / 104 = 38.5, so two cards poor.
    # The round is still open, so no hand is played yet.
    # Of 100 cards left, 30 of 32 tens and 6 of 8 aces.
    assert snapshot["shoe"] == {"dealt": 4, "size": 104, "dealt_share": 4 / 104, "cut_card": 0.75, "past_cut": False,
                                "cards_left": 100, "deck_size": 104, "tens_left": 30, "tens_total": 32,
                                "aces_left": 6, "aces_total": 8, "rich": -2, "round": 1, "hands": 0,
                                "history": [{"round": 0, "running": 0, "true": 0.0, "system": None}], "tips": NO_TIPS}
    past = snapshot_of(reader, cut_card=0.03)["shoe"]
    assert (past["cut_card"], past["past_cut"]) == (0.03, True)


FULL_DECK = [rank + suit for suit in "SHDC" for rank in GRID_RANKS]


@pytest.mark.parametrize("dealt, cut_card, past", [(38, 0.731, False), (38, 0.73, True), (39, 0.75, True)])
def test_the_cut_card_is_passed_on_the_exact_share_dealt_not_a_rounded_one(tmp_path, dealt, cut_card, past):
    reader = new_reader(tmp_path, 3)
    reader.count = shoe_count(FULL_DECK[:dealt])                  # 38 of 52 is 0.730769, 39 of 52 is 0.75
    shoe = snapshot_of(reader, cut_card=cut_card)["shoe"]
    assert (shoe["dealt"], shoe["dealt_share"], shoe["past_cut"]) == (dealt, dealt / 52, past)


def test_the_share_dealt_is_sent_unrounded_so_the_page_rounds_it_once():
    # 7 of 52 is 13.46%: the page's Math.round(100 * share) shows 13%, where a share rounded to 0.135 showed 14%
    page = server_module.PAGE.read_text()
    assert "const dealt = 100 * shoe.dealt_share, cut = 100 * shoe.cut_card;" in page
    assert "${Math.round(dealt)}% dealt</span>" in page


def test_seven_of_fifty_two_dealt_is_an_unrounded_share(tmp_path):
    reader = new_reader(tmp_path, 3)
    reader.count = shoe_count(FULL_DECK[:7])
    share = snapshot_of(reader)["shoe"]["dealt_share"]
    assert share == 7 / 52 and round(100 * share) == 13


def test_an_untouched_shoe_is_even_with_nothing_dealt(tmp_path):
    snapshot = snapshot_of(new_reader(tmp_path, 3))
    assert snapshot["shoe"] == {"dealt": 0, "size": 52, "dealt_share": 0.0, "cut_card": 0.75, "past_cut": False,
                                "cards_left": 52, "deck_size": 52, "tens_left": 16, "tens_total": 16,
                                "aces_left": 4, "aces_total": 4, "rich": 0, "round": 1, "hands": 0,
                                "history": [{"round": 0, "running": 0, "true": 0.0, "system": None}], "tips": NO_TIPS}
    assert (snapshot["count"]["divisor"], snapshot["count"]["unit"]) == ("1.0", "decks")


def test_a_face_down_card_never_revealed_is_dealt_and_the_rounds_hands_follow_the_shoe_log(tmp_path):
    reader = new_reader(tmp_path, 3)
    place(reader, ("BACK", 0, 0), ("KS", 1, -30), ("6H", 1, 30))
    reader.new_round()
    snapshot = snapshot_of(reader)["shoe"]
    assert (snapshot["dealt"], snapshot["round"], snapshot["hands"]) == (3, 2, 1)
    assert snapshot["history"][-1] == {"round": 1, "running": 0, "true": 0.0, "system": "Hi-Lo"}


def test_the_shoe_history_names_the_system_each_round_was_counted_in(tmp_path):
    reader = new_reader(tmp_path, 3)
    place(reader, ("KS", 1, -30))
    reader.new_round()                                               # Hi-Lo: the king is -1
    reader.set_count_system("uston_apc")
    place(reader, ("5H", 1, 30))
    reader.new_round()                                               # Uston APC: -3 for the king, +3 for the five
    history = snapshot_of(reader)["shoe"]["history"]
    assert [(point["running"], point["system"]) for point in history] == [(0, "Hi-Lo"), (-1, "Hi-Lo"),
                                                                          (0, "Uston APC")]


def test_the_page_shows_the_shoe_between_the_count_and_hands_and_the_divisor_in_the_true_counts_hover():
    page = server_module.PAGE.read_text()
    assert '<section id="shoe"><h2>SHOE</h2><div id="shoeBody"></div></section>' in page
    assert page.index('id="count"') < page.index('id="shoe"') < page.index('id="seats"')
    assert 'setHtml("shoeBody", renderShoe(latest.shoe, chartWidth()));' in page
    assert "const worked = `Running ${count.running} \\u00f7 ${count.divisor} ${count.unit} left`;" in page
    assert '<span class="true ${tone}" title="${esc(worked)}">${esc(count.headline)}</span>' in page
    assert 'class="divisor"' not in page                                  # no line of its own
    # the running count beside the true count at two thirds its size, then the cue, then the tips lines
    assert '<span class="running"><span class="label">Running</span> ${esc(count.running)}</span></div>' in page
    assert ".true { font-size: 3.6rem;" in page and ".running { font-size: 2.4rem;" in page
    count_html = page[page.index("function renderCount("):page.index("function figure(")]
    assert count_html.index('class="counts"') < count_html.index('class="cue ${tone}"') \
        < count_html.index("${renderTips(tips)}")
    # the penetration bar: filled by the share dealt, a marker at the cut card, amber with a warning once past it
    assert '<div class="fill" style="width: ${dealt.toFixed(1)}%"></div>' in page
    assert '<div class="cut" style="left: ${cut.toFixed(1)}%"></div>' in page
    assert "${Math.round(dealt)}% dealt</span>${note}<span>Cut ${Math.round(cut)}%</span>" in page
    assert '`<div class="penetration${shoe.past_cut ? " past" : ""}"' in page
    assert '<span class="cutnote">Past the cut card: reshuffle due</span>' in page
    assert ".penetration.past .fill { background: var(--amber); }" in page
    # rich in green, poor in red, even in grey, then the round and hands played
    assert '<span class="richness even">Even</span>' in page
    assert '${rich > 0 ? "Rich" : "Poor"} ${sign}${Math.abs(rich)} tens &amp; aces</span>' in page
    for state, colour in [("rich", "green"), ("poor", "red"), ("even", "grey")]:
        assert f".richness.{state} {{ color: var(--{colour}); }}" in page
    assert 'Round ${shoe.round} \\u00b7 ${shoe.hands} hand${shoe.hands === 1 ? "" : "s"}</span>' in page


def test_the_shoe_section_shows_the_tips_followed_from_the_closed_rounds_and_a_note_before_any(tmp_path):
    from cardReader.shoeLog import HandRecord, ShoeRound

    reader = new_reader(tmp_path, 3)
    assert snapshot_of(reader)["shoe"]["tips"] == NO_TIPS
    reader.shoe_log.rounds.append(ShoeRound(1, 0, 0.0, 4, records=[
        HandRecord("P1", None, "win", followed=True), HandRecord("P2", None, "lose", followed=False),
        HandRecord("P3", None, "blackjack"), HandRecord("P1", None, None, followed=True)]))
    assert snapshot_of(reader)["shoe"]["tips"] == {"hands": 3, "followed": 2, "share": 67,
                                                   "followed_units": "+1 unit", "ignored_units": "\u22121 unit"}


# Browser stand-ins for running the whole page script in node: any element is a stub that takes every call and
# property, except Hands' rename field. `mounted` is that field as a browser draws it each time Hands is written:
# a new {session, value, selectionStart, selectionEnd} from the HTML's input, or null without one; a scenario types
# by changing it. querySelector finds it, unless the selector names another session. fetch records each posted body
# in `posted`.
PAGE_STUBS = """
const stub = new Proxy(function () {}, {
  get: (target, key) => key === Symbol.toPrimitive ? () => "" : key === "then" ? undefined : stub,
  set: () => true, apply: () => stub, construct: () => stub,
});
let mounted = null;
const posted = [];
function mount(html) {
  const input = html.match(/<input class="rename"[^>]*>/);
  const attribute = (name) => input[0].match(new RegExp(`${name}="([^"]*)"`))[1];
  mounted = input && { session: attribute("data-session"), value: attribute("value"), selectionStart: 0,
    selectionEnd: 0, focus() {},
    setSelectionRange(start, end) { Object.assign(this, { selectionStart: start, selectionEnd: end }); } };
}
const seatsBody = new Proxy(function () {}, {
  get: (target, key) => stub[key],
  set: (target, key, value) => { if (key === "innerHTML") mount(value); return true; },
});
const renameSelector = (selector) => {
  const sessions = selector.match(/data-session="([^"]*)"/);
  return mounted && (!sessions || sessions[1] === mounted.session) ? mounted : null;
};
globalThis.document = new Proxy({}, {
  get: (target, key) => {
    if (key === "getElementById") return (id) => id === "seatsBody" ? seatsBody : stub;
    if (key === "querySelector") {
      return (selector) => selector.includes("input.rename") ? renameSelector(selector) : stub;
    }
    return stub;
  },
});
for (const name of ["EventSource", "matchMedia", "addEventListener", "requestAnimationFrame", "cancelAnimationFrame",
                    "getComputedStyle", "localStorage", "navigator", "location", "Image", "ResizeObserver"]) {
  globalThis[name] = stub;
}
globalThis.confirm = () => true;
globalThis.fetch = (url, options) => { posted.push(JSON.parse(options.body)); return Promise.resolve({ ok: true }); };
"""


def run_page(tmp_path, scenario: str) -> dict:
    """Run the page's whole script with PAGE_STUBS, then scenario; its printed result."""
    page = server_module.PAGE.read_text()
    code = page[page.index("<script>") + len("<script>"):page.index("</script>")]
    script = tmp_path / "page.js"
    script.write_text(PAGE_STUBS + code + scenario)
    result = subprocess.run([shutil.which("node"), str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_a_hand_dealt_while_another_seat_is_renamed_shows_its_tip_and_keeps_the_name_being_typed(reader, tmp_path):
    before = snapshot_of(reader)                                     # P2 holds a 2S: no tip yet
    place(reader, ("6C", 0, 0), ("KS", 1, -30), ("6H", 1, 30), ("2S", 2, 0), ("9D", 2, 40))
    after = snapshot_of(reader)                                      # P2 is dealt a 9D: 11 against a 6
    p2 = next(hand for hand in after["hands"] if hand["seat"] == "P2")
    assert p2["hint"] == "double"
    result = run_page(tmp_path, f"""
latest = {json.dumps(before)};
render();
startRename({{ dataset: {{ seat: "P1", part: "", name: "P1" }} }});   // a click on P1's name
Object.assign(mounted, {{ value: "Ann", selectionStart: 3, selectionEnd: 3 }});   // a name half typed
latest = {json.dumps(after)};
render();
setTimeout(() => console.log(JSON.stringify({{ hands: written.get("seatsBody"), renaming, mounted, posted }})), 50);
""")
    hands = result["hands"]
    assert '<input class="rename" data-session="1" maxlength="16" value="P1"' in hands   # still open, redrawn
    assert 'class="hint double' in hands                              # the new hand's tip is drawn at once
    field = result["mounted"]                                         # the redrawn field keeps what was typed
    assert (field["session"], field["value"], field["selectionStart"], field["selectionEnd"]) == ("1", "Ann", 3, 3)
    assert result["renaming"]["value"] == "Ann"
    reports = [json.loads(body["tips"]) for body in result["posted"] if body["action"] == "tips_shown"]
    assert reports == [[["P1", None, "stand", [2, 3]], ["P2", None, None, [4]]],
                       [["P1", None, "stand", [2, 3]], ["P2", None, "double", [4, 5]]]]
    assert not any(body["action"] == "rename_seat" for body in result["posted"])


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_the_page_reports_the_tips_it_drew_once_per_change_and_again_after_reconnecting(reader, tmp_path):
    snapshot = json.dumps(snapshot_of(reader))
    result = run_page(tmp_path, f"""
render();                                                         // no snapshot yet: nothing drawn, nothing sent
latest = {snapshot};
render();
render();                                                         // a heartbeat with the same tips sends nothing
reportedTips = null;                                              // what the stream's reconnection does
render();
setTimeout(() => console.log(JSON.stringify({{ posted }})), 50);
""")
    # P1's 16 against a 6 shows Stand; P2's one card shows no tip
    report = {"action": "tips_shown", "tips": '[["P1",null,"stand",[2,3]],["P2",null,null,[4]]]'}
    assert result["posted"] == [report, report]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_hands_holds_still_through_a_press_so_its_button_is_there_for_the_click(reader, tmp_path):
    # pressing Double with a seat's name field open closes the field, posting the rename, and the reader's answer
    # renders the page; until the press ends, Hands keeps the button the pointer is on
    before = snapshot_of(reader)
    place(reader, ("6C", 0, 0), ("KS", 1, -30), ("6H", 1, 30), ("2S", 2, 0), ("9D", 2, 40))
    result = run_page(tmp_path, f"""
latest = {json.dumps(before)};
render();
const drawn = written.get("seatsBody");
pressingHands = true;                                             // what a pointerdown on Hands does
latest = {json.dumps(snapshot_of(reader))};
render();
const held = written.get("seatsBody");
releaseHands();                                                   // what the pointerup does; its click runs first
const releasing = pressingHands;
setTimeout(() => console.log(JSON.stringify({{
  heldStill: held === drawn, releasing, pressing: pressingHands, redrawn: written.get("seatsBody") !== drawn,
  reports: posted.filter((body) => body.action === "tips_shown").length,
}})), 20);
""")
    # the press kept Hands (and its tips report) as drawn; after the click it redraws with P2's card and reports it
    assert result == {"heldStill": True, "releasing": True, "pressing": False, "redrawn": True, "reports": 2}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_renaming_one_seat_then_clicking_another_opens_it_with_its_own_name_and_leaving_it_renames_nothing(reader,
                                                                                                         tmp_path):
    result = run_page(tmp_path, f"""
latest = {json.dumps(snapshot_of(reader))};
render();
startRename({{ dataset: {{ seat: "P1", part: "", name: "P1" }} }});   // P1's name clicked
Object.assign(mounted, {{ value: "Ann", selectionStart: 3, selectionEnd: 3 }});   // Ann typed
pressingHands = true;                                             // P2's name pressed: P1's field loses the focus ...
closeRename(true);                                                // ... and saves, while Hands holds P1's field
startRename({{ dataset: {{ seat: "P2", part: "", name: "P2" }} }});   // the click opens P2's
releaseHands();
setTimeout(() => {{
  const opened = {{ ...mounted }};
  closeRename(true);                                              // a click away, P2's name left as it was
  setTimeout(() => console.log(JSON.stringify({{ opened, renaming,
    renames: posted.filter((body) => body.action === "rename_seat") }})), 20);
}}, 10);
""")
    opened = result["opened"]
    assert (opened["session"], opened["value"], opened["selectionStart"], opened["selectionEnd"]) == ("2", "P2", 0, 2)
    assert result["renames"] == [{"action": "rename_seat", "seat": "P1", "name": "Ann"}]   # only P1's
    assert result["renaming"] is None


def test_the_page_draws_the_rename_field_in_hands_and_saves_it_on_leaving_but_not_on_a_rewrite():
    page = server_module.PAGE.read_text()
    assert "    renderHands();\n" in page and "if (!renaming) setHtml" not in page
    # a browser can report the field's focus leaving as Hands is rewritten, or once the old field is gone
    assert "const removed = rewritingHands || !event.target.isConnected;" in page
    assert "if (event.target === renameField() && !removed) closeRename(true);" in page
    assert "rewritingHands = true;\n    try {\n      setHtml(\"seatsBody\", renderSeats(latest));" in page
    assert "events.onopen = () => { connected = true; reportedTips = null;" in page
    assert '|| body.action === "tips_shown") return;' in page          # a refused report is not flashed
    assert 'getElementById("seatsBody").addEventListener("pointerdown", () => { pressingHands = true; });' in page
    assert 'addEventListener("pointerup", releaseHands);' in page
    assert 'addEventListener("pointercancel", releaseHands);' in page
    assert "  function renderHands() {\n    if (pressingHands) return;" in page


def test_the_page_renders_the_tips_lines_under_the_counts_cue():
    page = server_module.PAGE.read_text()
    assert 'setHtml("countBody", renderCount(latest.count, latest.shoe.tips));' in page
    assert "renderTips(shoe.tips)" not in page                               # no longer in the Shoe section
    assert '`<div class="tips none">Tips are scored as hands close</div>`' in page
    assert 'Tips followed on ${tips.followed} of ${tips.hands} hand${tips.hands === 1 ? "" : "s"} (${tips.share}%)' \
        in page
    assert 'followed: ${esc(tips.followed_units)} \\u00b7 ignored: ${esc(tips.ignored_units)}</span>' in page
    assert ".tips.none { color: var(--grey); font-size: .9rem; }" in page


def test_the_page_draws_the_count_by_round_as_an_inline_svg_with_a_legend_zero_line_labels_and_hover_values():
    page = server_module.PAGE.read_text()
    assert "+ renderChart(shoe.history, chartWidth);" in page and "renderShoe(latest.shoe, chartWidth())" in page
    assert '`<div class="chartnote">The chart starts after the first round</div>`' in page
    assert '<span class="key key-true">True count</span><span class="key key-running">Running count</span>' in page
    assert '<line class="zero" x1="${CHART_PAD.left}" y1="${y(0)}"' in page
    # the true line is solid with round markers; the running line is dashed with smaller square markers,
    # drawn after it, so both show when the counts are equal (a balanced first round)
    assert ('`<polyline class="line-true" points="${line("true", run)}"/>`\n'
            '      + `<polyline class="line-running" points="${line("running", run)}"/>`') in page
    assert ".chart .line-running { stroke: var(--seat); stroke-dasharray: 5 3; }" in page
    assert '<circle cx="${x(i + 1)}" cy="${y(point.true)}" r="3.5" fill="var(--badge)"/>' in page
    square = '<rect x="${(xr - 2).toFixed(1)}" y="${(yr - 2).toFixed(1)}" width="4" height="4" fill="var(--seat)"/>'
    assert square in page
    assert "repeating-linear-gradient(90deg, var(--seat) 0 5px, transparent 5px 8px)" in page   # a dashed legend key
    # the lines break where the counting system changed, and a dotted line names the new system
    assert "i === 0 || history[i].system !== history[i - 1].system" in page
    assert '<line class="switch" x1="${at.toFixed(1)}"' in page and "${esc(history[i].system)}</text>" in page
    assert 'text-anchor="middle">R${point.round}</text>` : "";' in page
    # every round keeps a hover column with its system and its stored two-decimal true count, bounded to the chart
    assert ("<title>Round ${point.round} (${esc(point.system)}): true ${signedTrue(point.true)}, "
            "running ${signedValue(point.running)}") in page
    assert "${value.toFixed(2)}" in page
    clamp = "const left = Math.max(CHART_PAD.left, centre - slot / 2), right = Math.min(width, centre + slot / 2);"
    assert clamp in page
    # labels thin out to every few rounds when they would sit closer than ROUND_LABEL_PX
    assert "const labelEvery = Math.max(1, Math.ceil(ROUND_LABEL_PX / slot));" in page
    assert "const label = point.round % labelEvery === 0" in page
    assert "const CHART_HEIGHT = 80;" in page and ".chart { display: block; width: 100%; height: 80px;" in page
    assert 'addEventListener("resize", render);' in page
    assert "<script src=" not in page                                               # no chart library


# Stubs for running the page's own senders (postAction, sendZone, queueMove) in node: fetch's first request is
# slow to reach the reader, as a browser's separate connections can be, and an animation frame comes 16 ms on.
# The scenario after the page's code prints the requests in the order they arrived (a zone drag as
# "zone_mouse:<event>"), the most ever in flight at once, and which had started while the first was still on its way.
PAGE_SENDER_STUBS = """
let connected = true;
const confirm = () => true, showFlash = () => {}, render = () => {}, previewDrag = () => {};
const requestAnimationFrame = (callback) => setTimeout(callback, 16), cancelAnimationFrame = clearTimeout;
const arrived = [], started = [];
let inFlight = 0, mostInFlight = 0;
function fetch(url, options) {
  const body = JSON.parse(options.body);
  const name = body.event ? `${body.action}:${body.event}` : body.action;
  started.push(name);
  inFlight += 1;
  mostInFlight = Math.max(mostInFlight, inFlight);
  const delay = started.length === 1 ? 60 : 1;
  return new Promise((resolve) => setTimeout(() => {
    arrived.push(body.event === "move" ? `${name}@${body.x},${body.y}` : name);
    inFlight -= 1;
    resolve({ ok: true });
  }, delay));
}
let startedWhileFirstSent;
setTimeout(() => { startedWhileFirstSent = [...started]; }, 30);
setTimeout(() => console.log(JSON.stringify({ arrived, mostInFlight, startedWhileFirstSent })), 400);
"""


def page_function_block(page: str, first_line: str, last_function: str) -> str:
    """The page's code from the line starting first_line to the end of function last_function."""
    start = page.index(first_line)
    return page[start:page.index("\n  }\n", page.index(f"function {last_function}(", start)) + len("\n  }\n")]


def run_page_senders(tmp_path, scenario: str) -> dict:
    """Run the page's action queue and zone sender with PAGE_SENDER_STUBS, then scenario; its printed result."""
    page = server_module.PAGE.read_text()
    senders = page_function_block(page, "  // body: {action:", "sendNextAction")
    zones = page_function_block(page, "  // Zone drags go", "flushMove")
    script = tmp_path / "senders.js"
    script.write_text(PAGE_SENDER_STUBS + senders + zones + scenario)
    result = subprocess.run([shutil.which("node"), str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_page_actions_are_sent_one_at_a_time_in_click_order(tmp_path):
    result = run_page_senders(tmp_path, """
postAction({ action: "new_round" });
postAction({ action: "switch_count", system: "uston_apc" });
postAction({ action: "end_game" });
""")
    # the reader gets New round, Switch count, End game as clicked, though the first request was slow
    assert result == {"arrived": ["new_round", "switch_count", "end_game"], "mostInFlight": 1,
                      "startedWhileFirstSent": ["new_round"]}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_a_zone_drag_released_before_new_round_reaches_the_reader_first(tmp_path):
    result = run_page_senders(tmp_path, """
sendZone("down", [100, 120]);
sendZone("move", [140, 120]);
sendZone("move", [180, 120]);
sendZone("move", [230, 119]);
sendZone("up", [230, 119]);
postAction({ action: "new_round" });
""")
    # the drag's first request was slow, yet its release reaches the reader before the New round pressed after
    # it; the moves still waiting while it was on its way were merged into the newest
    assert result == {"arrived": ["zone_mouse:down", "zone_mouse:move@230,119", "zone_mouse:up", "new_round"],
                      "mostInFlight": 1, "startedWhileFirstSent": ["zone_mouse:down"]}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_a_pointer_move_still_waiting_for_its_animation_frame_is_sent_before_a_new_round_pressed_after_it(tmp_path):
    page = server_module.PAGE.read_text()
    assert "if (rect) queueMove(framePoint(event, rect));" in page          # what the pointermove handler does
    result = run_page_senders(tmp_path, """
sendZone("down", [100, 120]);
queueMove([140, 120]);                          // a pointer move, its animation frame not yet come
queueMove([180, 121]);
postAction({ action: "new_round" });            // R pressed before that frame
""")
    # the move goes ahead of New round, at its newest point, and the cancelled frame sends nothing more
    assert result == {"arrived": ["zone_mouse:down", "zone_mouse:move@180,121", "new_round"], "mostInFlight": 1,
                      "startedWhileFirstSent": ["zone_mouse:down"]}


def test_the_page_offers_the_counting_systems_in_settings_and_scales_the_row_shading():
    page = server_module.PAGE.read_text()
    assert '`<button data-system="${esc(choice.id)}"`' in page
    assert 'postAction({ action: "switch_count", system: button.dataset.system });' in page
    assert "TRUE COUNT \\u00b7 ${systemName(latest.count_system)}" in page
    assert "background: ${shade(row.value)}" in page and "color: ${valueColour(row.value)}" in page
    assert "row.hi_lo" not in page


def test_the_page_marks_hand_outcomes_and_holds_a_confetti_canvas():
    page = server_module.PAGE.read_text()
    assert '<canvas id="confetti" aria-hidden="true"></canvas>' in page
    assert "outcome-${hand.outcome}" in page
    for cue in ["blackjack", "twenty-one", "win", "bust", "lose"]:
        assert f".outcome-{cue}" in page
    assert 'const OUTCOME_TAG = { win: "Win", push: "Push", lose: "Lost" };' in page
    assert '<span class="tag ${hand.outcome}">' in page
    assert ".hand.dealer.pulse" in page and ".hand.dealer.outcome-bust" in page


def test_the_page_writes_labels_in_sentence_case_and_keeps_headings_and_tile_labels_uppercase():
    page = server_module.PAGE.read_text()
    for label in ['<span class="label">Running</span>', 'figure("Left", ', 'figure("Tens", ', 'figure("Aces", ',
                  'title="Split into two hands">Split</button>', 'title="Make one hand again">Join</button>',
                  '<div id="countBody">Waiting for read.py ...</div>',
                  "Not connected: is read.py running?", "No signal: press C to reconnect",
                  "<span>Model ${esc(modelName(snapshot.model))}</span>",
                  "<span>Detect ${t.detect_ms.toFixed(1)} ms</span>",
                  "<span>Prep ${esc(snapshot.preprocess)} ${t.preprocess_ms.toFixed(1)} ms</span>",
                  "<span>Showing raw</span>", "${t.fps.toFixed(1)} fps", 'title="Click to rename"',
                  '<span class="lbl">Model</span>', '<span class="lbl">Count</span>',
                  '<span class="lbl">Players</span>', '<span class="lbl">Decks</span>']:
        assert label in page
    # labels the snapshot sends in lower case, and that the window shares, get a capital on the page
    assert "groups.get(entry.group).push([entry.key, sentence(entry.label)]);" in page   # the key sheet
    assert '<div class="cue ${tone}">${esc(sentence(count.cue))}</div>' in page
    assert "flash = sentence(message.text);" in page
    assert "${esc(sentence(hand.total))}" in page                                       # "Soft 18"
    assert "snapshot.edit_help.map((line) => esc(sentence(line)))" in page
    for heading in ["TRUE COUNT \\u00b7 ${systemName(latest.count_system)}", "<h2>CARDS LEFT</h2>",
                    '<h2 id="seatsTitle">HANDS</h2>', "<b>KEYS</b>"]:
        assert heading in page
    assert 'statTile("BLACKJACK", hand.odds.blackjack)' in page and "<span class=\"group\">STAND</span>" in page
    assert ".tag {" in page and "text-transform: uppercase; vertical-align" not in page   # tags keep their case


def _colours(page: str) -> dict[str, str]:
    root = page[page.index(":root {"):page.index("}", page.index(":root {"))]
    return dict(re.findall(r"--([a-z-]+):\s*(#[0-9A-Fa-f]{6})", root))


def _contrast(foreground: str, background: str) -> float:
    def luminance(colour: str) -> float:
        channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    lighter, darker = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_the_page_uses_the_darker_greens_and_every_text_colour_stays_readable_on_a_section():
    colours = _colours(server_module.PAGE.read_text())
    assert (colours["panel"], colours["card"], colours["well"]) == ("#003F22", "#2A523E", "#002E19")
    for text in ["text", "grey", "dim", "badge", "amber", "red", "green", "seat"]:
        assert _contrast(colours[text], colours["card"]) >= 4.5, text


def test_the_page_sets_its_text_in_the_bundled_inter_with_the_system_fonts_behind_it():
    page = server_module.PAGE.read_text()
    assert '@font-face {\n    font-family: "Inter";' in page
    assert 'src: url("/Inter-Regular.woff2") format("woff2");' in page
    assert 'body { font: 16px/1.3 "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }' in page
    assert "fonts.googleapis" not in page and "https://" not in page                  # works offline
    assert server_module.FONT.name == "Inter-Regular.woff2" and server_module.FONT.with_name("Inter-OFL.txt").exists()
    assert 'matchMedia("(prefers-reduced-motion: reduce)")' in page
    assert "requestAnimationFrame(drawConfetti)" in page


def received(client: queue.Queue) -> list[dict]:
    messages = []
    while not client.empty():
        messages.append(json.loads(client.get_nowait()))
    return messages


def test_publish_sends_changes_at_once_and_unchanged_state_only_on_the_heartbeat(server, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(server_module.time, "monotonic", lambda: clock[0])
    client = server._subscribe()
    for seconds, count, fps in [(0.0, 1, 12.0), (0.1, 1, 12.5), (0.1, 2, 12.5), (0.1, 2, 12.6), (0.5, 2, 13.0)]:
        clock[0] += seconds
        server.publish({"count": count, "timing": {"fps": fps}})
    assert received(client) == [{"count": 1, "timing": {"fps": 12.0}},   # first
                                {"count": 2, "timing": {"fps": 12.5}},   # changed
                                {"count": 2, "timing": {"fps": 13.0}}]   # heartbeat; fps alone waits for it


def test_a_flash_is_sent_once(server):
    client = server._subscribe()
    flash = {"text": "new round", "seconds": 1.5}
    for snapshot in [{"flash": None}, {"flash": flash}, {"flash": None}, {"flash": None}]:
        server.publish(snapshot)
    assert [message["flash"] for message in received(client)] == [None, flash, None]


def test_a_page_that_falls_behind_skips_events_instead_of_growing_its_queue(server, monkeypatch):
    monkeypatch.setattr(server_module, "QUEUE_SIZE", 2)
    client = server._subscribe()
    for count in range(5):
        server.publish({"count": count})
    assert received(client) == [{"count": 0}, {"count": 1}]


def test_a_one_deck_game_offers_no_double_count_in_the_mistake_popup():
    page = server_module.PAGE.read_text()
    assert 'const ONE_DECK_HINT = "1 deck: no card is counted twice. Use N for an extra card.";' in page
    assert '.filter(([, kind]) => !(oneDeck && kind === "double"))' in page          # D left out of the popup
    assert '(oneDeck ? `<div class="note">${ONE_DECK_HINT}</div>` : "")' in page
    assert 'class="hint"' not in page.split("function openCardPopup")[1].split("function choose")[0]   # not a tip pill
    assert 'if (kind === "double" && oneDeckGame()) showFlash({ text: ONE_DECK_HINT, seconds: 2.5 });' in page
    assert 'const double = game.decks === 1 ? "\\u2013" : t.double;' in page          # the Game bar's tally


def test_the_snapshot_gives_the_calibration_status_and_while_calibrating_the_template(reader):
    calibration = snapshot_of(reader)["calibration"]
    assert calibration["status"] == "hybrid, not calibrated" and calibration["short"] == "cal hybrid none"
    assert calibration["modes"] == ["auto", "hybrid", "manual"] and calibration["session"] is None
    reader.start_calibration()
    session = snapshot_of(reader)["calibration"]["session"]
    assert session["frame"] == [W, H] and session["tool"] == "editable" and session["tools"][0] == "locked"
    assert session["pose"]["x"] == W / 2 and session["measured"] == {"seeds": False, "outline": False}
    assert session["quality"] == {"rms": None, "anchors": 0, "of": 2, "model": "similarity", "checks": {},
                                  "word": None}
    json.dumps(session)
    reader.calibration.base = reader.calibration.perspective = reader.calibrating.result()[0]
    reader.calibration.quality, reader.calibration.locked = {"rms": 2.14, "anchors": 2, "of": 2}, True
    calibration = snapshot_of(reader)["calibration"]
    assert calibration["status"] == "hybrid, locked, 2.1 px error, 2 of 2 anchors, good"
    assert calibration["short"] == "cal hybrid 2.1 px"


def test_the_page_calibrates_from_settings_with_a_toolbar_and_a_template_over_the_video():
    page = server_module.PAGE.read_text()
    assert '<svg id="calibrationLayer"' in page and '<div id="calibrationBar" class="calbar"></div>' in page
    assert 'data-calmode="${mode}"' in page and 'data-calibrate="start"' in page
    assert 'data-action="calibration_lock"' in page and 'data-action="calibration_reset"' in page
    for step in ("snap", "reset", "last_good", "cancel", "apply"):
        assert f'data-calibrate="{step}"' in page
    assert 'data-caltool="${tool}"' in page and 'do: "corners"' in page and 'do: "pose"' in page
    for handle in ('data-handle="rotate"', "`scale-${i}`", "`corner-${i}`"):
        assert handle in page
    assert 'stroke="#fff"' in page and 'stroke="#ffdc00"' in page and "stroke-dasharray" in page
    assert 'calibration.held ? " class=\\"alert\\"' in page                # amber in the status bar while held


def test_the_calibration_status_says_how_the_camera_is_followed_and_turns_amber_when_held(reader):
    from cardReader.sceneRegistration import MotionStats, SceneRegistration
    reader.motion = SceneRegistration()
    reader.motion.stats = MotionStats(state="tracking", inliers=160, coverage=0.75)
    calibration = snapshot_of(reader)["calibration"]
    assert calibration["status"] == "hybrid, not calibrated, camera followed by 160 points over 75% of the table"
    assert not calibration["held"]
    reader.motion.stats = MotionStats(state="held", inliers=12, held_frames=4)
    calibration = snapshot_of(reader)["calibration"]
    assert calibration["held"] and calibration["short"] == "cal hybrid none held"
    assert calibration["status"].endswith("camera motion held for 4 frames (12 points)")
