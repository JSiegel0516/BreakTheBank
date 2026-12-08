import csv
import io
import json
from dataclasses import replace

import numpy as np
import pytest

import settings
from cardReader.cardGeometry import STANDARD_345
from cardReader.cards import Detection
from cardReader.hud import GRID_RANKS, DealtCards, Hud
from cardReader.reader import LOG_HEADER, Reader
from cardReader.seats import SeatLayout
from cardReader.shoeLog import TipFigures
from cardReader.tracker import CardTracker, TrackerConfig

FRAME = 1 / TrackerConfig.nominal_fps  # one update() given no time

W, H = 640, 360


def make_reader(tmp_path, players=3, log=None):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20)
    layout = SeatLayout(players, W, H)
    return Reader(tracker, layout, Hud(), tmp_path / "seats.json", tmp_path / "frames", log=log)


def frame():
    return np.zeros((H, W, 3), np.uint8)


def test_process_places_cards_logs_them_with_their_seat_and_counts(tmp_path):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    seat = r.layout.seats[1].polygon.mean(axis=0)  # inside P1
    dets = [Detection("5H", 0.9, float(seat[0]), float(seat[1]))]
    assert r.process(frame(), dets) == []
    events = r.process(frame(), dets)
    assert [(e.kind, e.card.label) for e in events] == [("placed", "5H")]
    assert r.count.running == 1
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    assert len(rows) == 1 and len(rows[0]) == len(LOG_HEADER)
    assert rows[0][2:7] == ["placed", "1", "5H", "P1", "1"]


@pytest.mark.parametrize("decks, cards_left", [(1, 51), (2, 103), (3, 155)])
def test_reader_counts_cards_left_from_the_trackers_decks(tmp_path, decks, cards_left):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20, decks=decks)
    r = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    assert r.decks == decks and r.count.cards_left == 52 * decks
    seat = r.layout.seats[1].polygon.mean(axis=0)
    dets = [Detection("5H", 0.9, float(seat[0]), float(seat[1]))]
    r.process(frame(), dets)
    r.process(frame(), dets)
    assert r.count.cards_left == cards_left


def test_rename_seat_trims_saves_and_an_empty_name_restores_the_default(tmp_path):
    r = make_reader(tmp_path)
    assert r.seat_names == {}
    assert r.rename_seat("P1", "  Ann  ") is True
    assert r.seat_names == {"P1": "Ann"} and r.hud._message == "P1 is now Ann"
    assert r.rename_seat("dealer", "x" * 16) is True
    assert make_reader(tmp_path).seat_names == {"P1": "Ann", "dealer": "x" * 16}   # survives a restart
    assert r.rename_seat("P1", "   ") is True
    assert r.seat_names == {"dealer": "x" * 16} and r.hud._message == "P1 is P1 again"
    assert make_reader(tmp_path).seat_names == {"dealer": "x" * 16}


def test_rename_seat_refuses_an_unknown_seat_or_a_long_name(tmp_path):
    r = make_reader(tmp_path, players=3)
    assert r.rename_seat("P4", "Ann") is False
    assert r.hud._message == "no seat P4 at a 3-player table"
    assert r.rename_seat("OTHER", "Ann") is False
    assert r.rename_seat("P1", "x" * 17) is False
    assert r.hud._message == "names can be at most 16 characters"
    assert r.seat_names == {} and not (tmp_path / "seats.json").exists()


def test_names_are_shared_by_every_player_count_and_kept_when_zones_are_saved(tmp_path):
    r = make_reader(tmp_path, players=3)
    r.rename_seat("P2", "Bo")
    r.handle_key(ord("5"), frame())
    r.handle_key(ord("e"), frame())
    r.handle_key(ord("e"), frame())                      # saves the 5-player zones
    assert r.seat_names == {"P2": "Bo"}
    assert make_reader(tmp_path, players=5).seat_names == {"P2": "Bo"}
    assert SeatLayout.load(tmp_path / "seats.json", W, H).players == 5


def test_a_renamed_seat_is_still_logged_and_printed_by_its_id(tmp_path, capsys):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    r.rename_seat("P1", "Ann")
    seat = r.layout.seats[1].polygon.mean(axis=0)
    dets = [Detection("5H", 0.9, float(seat[0]), float(seat[1]))]
    r.process(frame(), dets)
    r.process(frame(), dets)
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    assert rows[0][2:6] == ["placed", "1", "5H", "P1"]
    out = capsys.readouterr().out
    assert "(P1)" in out and "Ann" not in out


def test_duplicate_is_logged_with_its_seat_and_leaves_the_count(tmp_path):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    seat = r.layout.seats[2].polygon.mean(axis=0)  # inside P2
    dets = [Detection("KD", 0.9, float(seat[0]), float(seat[1]))]
    r.process(frame(), dets)
    r.process(frame(), dets)
    for _ in range(5):
        r.process(frame(), [])                     # the KD is swept away
    r.handle_key(ord("r"), frame())
    r.process(frame(), dets)
    events = r.process(frame(), dets)              # a KD again in the next round
    assert [e.kind for e in events] == ["placed", "duplicate"]
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    assert rows[-1][2:7] == ["duplicate", "1", "KD", "P2", "-1"]
    assert r.count.running == -1


def test_removed_card_is_printed_and_logged_and_leaves_the_count(tmp_path, capsys):
    buf = io.StringIO()
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=2 * FRAME, match_dist=20, hidden_seconds=3 * FRAME)
    r = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames",
               log=csv.writer(buf))
    seat = r.layout.seats[1].polygon.mean(axis=0)  # inside P1
    dets = [Detection("KD", 0.9, float(seat[0]), float(seat[1]))]
    r.process(frame(), dets)
    r.process(frame(), dets)
    for _ in range(2 + 3):
        r.process(frame(), [])                     # hidden, then removed
    assert r.tracker.round == [] and r.count.running == -1
    assert "removed  #1   KD (P1)" in capsys.readouterr().out
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    assert rows[-1][2:7] == ["removed", "1", "KD", "P1", "-1"]


def test_a_held_copy_is_printed_and_logged_and_its_count_follows_when_counted(tmp_path, capsys):
    buf = io.StringIO()
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20, decks=2,
                          copy_hold_seconds=2 * FRAME)
    r = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames",
               log=csv.writer(buf))
    x, y = map(float, r.layout.seats[1].polygon.mean(axis=0))  # inside P1
    first = [Detection("KH", 0.9, x, y), Detection("KH", 0.9, x + 30, y + 40)]  # both corners of a KH
    copy = Detection("KH", 0.9, x + 40, y)                     # a second KH fanned over it
    for _ in range(2):
        r.process(frame(), first)
    events = [e.kind for _ in range(3) for e in r.process(frame(), [*first, copy])]
    assert events == ["placed", "held", "counted"]
    out = capsys.readouterr().out
    assert "held     #2   KH (P1)" in out and "counted  #2   KH (P1) count -2" in out
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    assert [row[2:7] for row in rows[-3:]] == [["placed", "2", "KH", "P1", "-1"], ["held", "2", "KH", "P1", "-1"],
                                               ["counted", "2", "KH", "P1", "-2"]]


def test_switching_the_counting_system_recounts_the_shoe_and_the_log_follows(tmp_path, capsys):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    seat = r.layout.seats[1].polygon.mean(axis=0)  # inside P1
    five = [Detection("5H", 0.9, float(seat[0]), float(seat[1]))]
    r.process(frame(), five)
    r.process(frame(), five)
    assert (r.count_system, r.count.running) == ("hi_lo", 1)

    assert r.set_count_system("uston_apc")
    assert (r.count_system, r.count.system, r.count.running) == ("uston_apc", "uston_apc", 3)
    assert "--- counting with Uston APC: running count +3 ---" in capsys.readouterr().out
    assert r.hud.pop_flash() == ("counting with Uston APC", 1.5)

    ten = [Detection("5H", 0.9, float(seat[0]), float(seat[1])), Detection("10S", 0.9, float(seat[0]) + 60, 100)]
    r.process(frame(), ten)
    r.process(frame(), ten)
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    assert rows[-1][2:7] == ["placed", "2", "10S", "", "0"]       # +3 for the 5, -3 for the 10
    assert "count +0" in capsys.readouterr().out


def test_cycling_the_decks_recounts_the_cards_seen_and_keeps_the_shoe(tmp_path, capsys):
    r = make_reader(tmp_path)
    seat = r.layout.seats[1].polygon.mean(axis=0)
    five = [Detection("5H", 0.9, float(seat[0]), float(seat[1]))]
    r.process(frame(), five)
    r.process(frame(), five)
    shown = []
    for _ in range(4):
        decks = r.cycle_decks()
        shown.append((decks, r.decks, r.tracker.cfg.decks, r.count.cards_left, r.count.decks, r.hud.pop_flash()))
    assert shown == [(2, 2, 2, 103, 2, ("2 decks", 1.5)), (3, 3, 3, 155, 3, ("3 decks", 1.5)),
                     (1, 1, 1, 51, 1, ("1 deck", 1.5)), (2, 2, 2, 103, 2, ("2 decks", 1.5))]
    assert r.tracker.shoe_seen == ["5H"] and r.count.running == 1   # recounted, not cleared
    assert "--- 2 decks: running count +1, 103 cards left ---" in capsys.readouterr().out


def test_fewer_decks_mid_shoe_count_extra_copies_once_and_more_decks_bring_them_back(tmp_path):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20, decks=3)
    r = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    p1, p2 = r.layout.seats[1].polygon.mean(axis=0), r.layout.seats[2].polygon.mean(axis=0)
    two_kings = [Detection("KH", 0.9, float(p1[0]), float(p1[1])), Detection("KH", 0.9, float(p2[0]), float(p2[1]))]
    r.process(frame(), two_kings)
    r.process(frame(), two_kings)
    assert r.tracker.shoe_seen == ["KH", "KH"] and (r.count.cards_left, r.count.running) == (154, -2)

    def agree():
        """The count, the grid's copies left, and the odds' unseen cards tell the same story."""
        dealt = DealtCards.from_tracker(r.tracker)
        return r.count.cards_left == len(dealt.unseen()) == dealt.left(GRID_RANKS)

    assert r.cycle_decks() == 1
    assert (r.count.cards_left, r.count.running) == (51, -1) and agree()
    r.process(frame(), two_kings)                                   # a later frame refreshes the count
    assert (r.count.cards_left, r.count.running) == (51, -1) and agree()
    assert r.tracker.shoe_seen == ["KH", "KH"]                      # the shoe's history is kept
    assert r.cycle_decks() == 2
    assert (r.count.cards_left, r.count.running) == (102, -2) and agree()
    assert r.cycle_decks() == 3
    assert (r.count.cards_left, r.count.running) == (154, -2) and agree()


def test_an_unknown_counting_system_changes_nothing(tmp_path):
    r = make_reader(tmp_path)
    assert not r.set_count_system("ko")
    assert (r.count_system, r.count.system) == ("hi_lo", "hi_lo")
    assert r.hud.pop_flash() == ("no counting system 'ko'", 2.5)


def test_the_reader_starts_in_the_counting_system_it_is_given(tmp_path):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20)
    r = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames",
               count_system="hi_opt_ii")
    assert (r.count_system, r.count.system) == ("hi_opt_ii", "hi_opt_ii")


def test_face_down_card_takes_one_card_off_cards_left(tmp_path):
    r = make_reader(tmp_path)
    dets = [Detection("BACK", 0.9, 100, 100), Detection("5H", 0.9, 300, 100)]
    r.process(frame(), dets)
    r.process(frame(), dets)
    assert (r.count.running, r.count.cards_left) == (1, 50)   # the true count's divisor: cards still in the shoe
    assert r.cards_left_text() == "51 cards left, 1 face down"  # unseen copies, as the grid and the page show


def test_the_terminal_gives_cards_left_as_the_grid_counts_them(tmp_path, capsys):
    r = make_reader(tmp_path)
    assert r.cards_left_text() == "52 cards left"
    dets = [Detection("BACK", 0.9, 100, 100), Detection("5H", 0.9, 300, 100)]
    r.process(frame(), dets)
    r.process(frame(), dets)
    r.cycle_decks()
    assert "--- 2 decks: running count +1, 103 cards left, 1 face down ---" in capsys.readouterr().out


def test_frame_of_another_size_rescales_the_layout(tmp_path):
    r = make_reader(tmp_path)
    r.process(np.zeros((H * 2, W * 2, 3), np.uint8), [])
    assert (r.layout.width, r.layout.height) == (W * 2, H * 2)
    assert r.editor.layout is r.layout and r.table.layout is r.layout


def test_number_keys_switch_players_and_prefer_a_saved_layout(tmp_path):
    r = make_reader(tmp_path)
    assert r.handle_key(ord("5"), frame()) is True
    assert r.layout.players == 5 and r.editor.layout.players == 5
    r.layout.seats[1].polygon += (40, 0)                 # edit ...
    r.handle_key(ord("e"), frame())                      # enter edit mode
    assert r.editor.active
    r.handle_key(ord("e"), frame())                      # leave: saves
    assert not r.editor.active and (tmp_path / "seats.json").exists()
    moved = r.layout.seats[1].polygon.copy()
    r.handle_key(ord("3"), frame())
    r.handle_key(ord("5"), frame())                      # back to 5: the saved zones come back
    assert np.abs(r.layout.seats[1].polygon - moved).max() <= 1


def test_round_shoe_save_and_quit_keys(tmp_path):
    r = make_reader(tmp_path)
    seat = r.layout.seats[1].polygon.mean(axis=0)
    dets = [Detection("KD", 0.9, float(seat[0]), float(seat[1]))]
    r.process(frame(), dets)
    r.process(frame(), dets)
    assert r.tracker.round and r.count.running == -1
    r.handle_key(ord("r"), frame())
    assert r.tracker.round == [] and r.tracker.shoe_seen == ["KD"]
    r.handle_key(ord("R"), frame())
    assert r.tracker.shoe_seen == [] and r.count.running == 0
    for removed in ("v", "l"):                          # the pixel sidebar's keys are gone
        r.hud._message = ""
        assert r.handle_key(ord(removed), frame()) is True and r.hud._message == ""
    r.handle_key(ord("s"), frame())
    assert len(list((tmp_path / "frames").glob("frame_*.jpg"))) == 1
    assert r.handle_key(ord("z"), frame()) is True       # unknown keys are ignored
    assert r.handle_key(ord("q"), frame()) is False


def test_rounds_close_on_r_and_round_over_but_not_on_x_u_or_m_and_a_new_shoe_clears_them(tmp_path):
    r = make_reader(tmp_path)
    assert r.shoe_log.round == 1
    r.handle_key(ord("r"), frame())                                  # nothing dealt: no round to record
    assert r.shoe_log.rounds == [] and r.shoe_log.round == 1
    two_cards(r)                                                     # 5H in P1, KD in P2
    r.handle_key(ord("x"), frame())
    two_cards(r)
    r.handle_key(ord("u"), frame())                                  # the KD is taken back
    deal(r, ("5H", 0, 0), ("8S", 30, 0))                             # P1 holds two cards: #1 5H and #3 8S
    r.merge_cards("3", "1")
    assert r.shoe_log.rounds == [] and r.count.running == 1
    kinds = []
    while "round_over" not in kinds and r.tracker.frame < 200:                   # the table is cleared
        kinds = [e.kind for e in r.process(frame(), [])]
    assert [(c.round, c.running, c.hands) for c in r.shoe_log.rounds] == [(1, 1, 1)]
    assert r.shoe_log.round == 2
    deal(r, ("2C", -25, 40), ("3C", 25, 40))
    r.handle_key(ord("r"), frame())
    assert [(c.round, c.running, c.hands) for c in r.shoe_log.rounds] == [(1, 1, 1), (2, 3, 1)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.round == 3
    r.handle_key(ord("R"), frame())
    assert r.shoe_log.rounds == [] and r.shoe_log.round == 1


def test_a_hand_made_by_a_layout_change_between_detection_frames_counts_when_the_round_closes(tmp_path):
    r = make_reader(tmp_path, players=2)
    dets = [Detection("5H", 0.9, 300.0, 280.0), Detection("9S", 0.9, 340.0, 280.0)]
    for _ in range(3):
        r.process(frame(), dets)
    assert {r.table.seat_of(card) for card in r.tracker.round} == {None}        # loose at a two-seat table
    r.set_players(1, W, H)                                           # with no detection frame after it (a stale camera)
    assert {r.table.seat_of(card) for card in r.tracker.round} == {"P1"}
    r.new_round()
    assert r.shoe_log.rounds[-1].hands == 1                          # P1's two cards, as the page showed them


def test_a_split_near_a_zones_edge_survives_a_resize_and_both_parts_count_as_hands(tmp_path):
    r = make_reader(tmp_path)
    pair = [Detection("8S", 0.9, 85.0, 177.0), Detection("8H", 0.9, 115.0, 167.0)]   # near P1's bottom edge
    for _ in range(3):
        r.process(frame(), pair)
    assert r.split_seat("P1")
    shrink = 344 / H
    resized = r.layout.resized(W, 344)
    # until the tracker moves them, the cards' old positions lie outside the resized P1; their new ones inside it
    assert [resized.assign(d.cx, d.cy) for d in pair] == [None, None]
    assert [resized.assign(d.cx, d.cy * shrink) for d in pair] == ["P1", "P1"]
    small = np.zeros((344, W, 3), np.uint8)
    moved = [Detection(d.label, 0.9, d.cx, d.cy * shrink) for d in pair]
    r.process(small, moved)                                          # the frame size changes here
    assert {r.table.seat_of(card) for card in r.tracker.round} == {"P1"}   # both in P1 once the tracker moved them
    assert "P1" in r.table.splits                                    # so the split was kept
    drawn = [*moved, Detection("3D", 0.9, 80.0, 150.0), Detection("7D", 0.9, 120.0, 150.0)]
    for _ in range(3):
        r.process(small, drawn)                                      # each part draws a second card
    assert [len(h.cards) for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [2, 2]
    r.new_round()
    assert r.shoe_log.rounds[-1].hands == 2


@pytest.mark.parametrize("drawn, hands", [([], 1), (["3D"], 1), (["3D", "7D"], 2)])
def test_a_round_counts_a_hand_for_each_player_seat_or_split_part_that_held_two_cards(tmp_path, drawn, hands):
    r = make_reader(tmp_path)
    p1, p2, dealer = (r.layout.seats[i].polygon.mean(axis=0) for i in (1, 2, 0))
    dets = [Detection("8S", 0.9, float(p1[0]) - 25, float(p1[1])),
            Detection("8H", 0.9, float(p1[0]) + 25, float(p1[1])),
            Detection("KD", 0.9, float(p2[0]), float(p2[1])),
            Detection("6C", 0.9, float(dealer[0]), float(dealer[1])),
            Detection("9C", 0.9, float(dealer[0]) + 30, float(dealer[1]))]
    r.process(frame(), dets)
    r.process(frame(), dets)
    r.split_seat("P1")
    for label, side in zip(drawn, (-25, 25), strict=False):           # neither part draws, part 1, or both
        dets.append(Detection(label, 0.9, float(p1[0]) + side, float(p1[1]) + 40))
    r.process(frame(), dets)
    r.process(frame(), dets)
    r.new_round()
    # P1 counts its parts that reached two cards, else one hand for its pair; P2 and the dealer count none
    assert r.shoe_log.rounds[-1].hands == hands


def test_x_rescans_the_round_recounts_and_logs_a_rescan_row(tmp_path, capsys):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    seat = r.layout.seats[1].polygon.mean(axis=0)
    dets = [Detection("5H", 0.9, float(seat[0]), float(seat[1]))]
    r.process(frame(), dets)
    r.process(frame(), dets)
    assert r.count.running == 1
    capsys.readouterr()
    assert r.handle_key(ord("x"), frame()) is True
    assert r.tracker.round == [] and r.tracker.shoe_seen == [] and r.count.running == 0
    assert "--- rescan" in capsys.readouterr().out
    assert r.hud._message.startswith("rescan")
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    assert len(rows[-1]) == len(LOG_HEADER)
    assert rows[-1][1:] == [str(r.tracker.frame), "rescan", "", "", "", "0", "", ""]


def two_cards(r, second="KD"):
    """Place 5H in P1, then `second` in P2. Returns the detections of both."""
    p1, p2 = (r.layout.seats[i].polygon.mean(axis=0) for i in (1, 2))
    first = [Detection("5H", 0.9, float(p1[0]), float(p1[1]))]
    both = first + [Detection(second, 0.9, float(p2[0]), float(p2[1]))]
    r.process(frame(), first)
    r.process(frame(), first)
    r.process(frame(), both)
    r.process(frame(), both)
    return both


def test_u_undoes_the_last_card_recounts_and_logs_an_undo_row(tmp_path, capsys):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    two_cards(r)
    assert [c.order for c in r.tracker.round] == [1, 2] and r.count.running == 0
    capsys.readouterr()
    assert r.handle_key(ord("u"), frame()) is True
    assert [c.order for c in r.tracker.round] == [1] and r.count.running == 1
    assert "--- undo: #2 KD taken back ---" in capsys.readouterr().out
    assert r.hud._message == "undo: #2 KD taken back"
    row = list(csv.reader(io.StringIO(buf.getvalue())))[-1]
    assert len(row) == len(LOG_HEADER) and row[1:7] == [str(r.tracker.frame), "undo", "2", "KD", "P2", "1"]


def test_u_with_no_card_this_round_says_so_and_logs_nothing(tmp_path):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    assert r.handle_key(ord("u"), frame()) is True
    assert r.hud._message == "undo: no card placed this round" and buf.getvalue() == ""


def test_merge_cards_folds_one_card_into_another_and_logs_a_merge_row(tmp_path, capsys):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    two_cards(r)
    capsys.readouterr()
    assert r.merge_cards("2", "1") is True
    assert [c.order for c in r.tracker.round] == [1] and r.count.running == 1
    assert "--- merge: #2 KD into #1 5H ---" in capsys.readouterr().out
    assert r.hud._message == "merge: #2 KD into #1 5H"
    row = list(csv.reader(io.StringIO(buf.getvalue())))[-1]
    assert len(row) == len(LOG_HEADER) and row[1:7] == [str(r.tracker.frame), "merge", "2", "1", "P2", "1"]


@pytest.mark.parametrize(("order_from", "order_to", "message"), [
    ("3", "1", "merge: no card #3 this round"),
    ("2", "7", "merge: no card #7 this round"),
    ("2", "2", "merge: #2 cannot be merged into itself"),
    ("two", "1", "merge needs two card numbers"),
    ("", "1", "merge needs two card numbers"),
])
def test_merge_cards_with_a_missing_number_changes_nothing_and_says_why(tmp_path, order_from, order_to, message):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    two_cards(r)
    rows = buf.getvalue()
    assert r.merge_cards(order_from, order_to) is False
    assert [c.order for c in r.tracker.round] == [1, 2] and r.count.running == 0
    assert r.hud._message == message and buf.getvalue() == rows


def press(r, keys):
    for key in keys:
        r.handle_key(key if isinstance(key, int) else ord(key), frame())


def test_m_types_two_card_numbers_in_the_window_and_merges_them(tmp_path):
    r = make_reader(tmp_path, players=3)
    two_cards(r)
    press(r, ["m", "2"])
    assert r.hud._message.startswith("merge #2 into #?")
    press(r, [13, "1"])                                  # Enter ends the first number; 1 is not the player count
    assert r.layout.players == 3 and r.hud._message.startswith("merge #2 into #1")
    press(r, [13])
    assert [c.order for c in r.tracker.round] == [1] and r.merge_typing is None


def test_m_entry_takes_backspace_and_escape_or_another_key_cancels_it(tmp_path):
    r = make_reader(tmp_path, players=3)
    two_cards(r)
    press(r, ["m", "2", "5", 8, 32, 27])                 # 25, Backspace, space, then Escape
    assert r.hud._message == "merge cancelled" and r.merge_typing is None
    assert [c.order for c in r.tracker.round] == [1, 2] and r.layout.players == 3
    press(r, ["m", "2", "g"])                            # any other key cancels and does what it does
    assert r.merge_typing is None and r.hud.show_unmatched is False
    press(r, ["m", 13, 13])                              # Enter with no number typed waits for one
    assert r.merge_typing == [""]


def test_p_cycles_the_preprocess_modes_and_shift_v_toggles_the_displayed_frame(tmp_path):
    r = make_reader(tmp_path)
    assert (r.preprocess, r.show_enhanced) == ("off", True)
    modes = []
    for _ in range(4):
        r.handle_key(ord("p"), frame())
        modes.append(r.preprocess)
        assert r.hud._message == f"preprocess: {r.preprocess}"
    assert modes == ["gamma", "clahe", "auto", "off"]
    r.handle_key(ord("V"), frame())
    assert r.show_enhanced is False and r.hud._message == "showing the raw camera frame"
    r.handle_key(ord("V"), frame())
    assert r.show_enhanced is True and r.hud._message == "showing the frame the detector sees"


def test_g_hides_and_shows_the_unmatched_boxes(tmp_path):
    r = make_reader(tmp_path)
    assert r.hud.show_unmatched is True
    r.handle_key(ord("g"), frame())
    assert r.hud.show_unmatched is False and r.hud._message == "unmatched boxes hidden"
    r.handle_key(ord("g"), frame())
    assert r.hud.show_unmatched is True and r.hud._message == "unmatched boxes shown"


def test_n_toggles_the_placement_badges_with_a_message(tmp_path):
    r = make_reader(tmp_path)
    assert r.hud.show_order is False
    r.handle_key(ord("n"), frame())
    assert r.hud.show_order is True and r.hud._message == "placement numbers shown"
    r.handle_key(ord("n"), frame())
    assert r.hud.show_order is False and r.hud._message == "placement numbers hidden"


def test_keys_6_and_7_do_nothing(tmp_path):
    r = make_reader(tmp_path)
    for key in "67":
        r.handle_key(ord(key), frame())
        assert r.layout.players == 3


def test_reader_starts_in_the_mode_it_is_given(tmp_path):
    r = Reader(CardTracker(), SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames",
               preprocess="clahe")
    r.handle_key(ord("p"), frame())
    assert r.preprocess == "auto"


def test_angle_keys_turn_the_view_a_quarter_turn_and_wrap_around(tmp_path):
    r = make_reader(tmp_path)
    assert r.rotation == 0
    r.handle_key(ord(">"), frame())
    assert r.rotation == 1
    assert r.hud._message == "camera turned to 90 degrees: CAMERA_ROTATION = 90 keeps it"
    turned = np.zeros((W, H, 3), np.uint8)               # the next frame arrives turned
    for _ in range(3):
        r.handle_key(ord(">"), turned)
        turned = np.zeros(turned.shape[1::-1] + (3,), np.uint8)
    assert r.rotation == 0 and r.hud._message.startswith("camera turned to 0 degrees")
    r.handle_key(ord("<"), frame())
    assert r.rotation == 3 and r.hud._message == "camera turned to 270 degrees: CAMERA_ROTATION = 270 keeps it"


def test_a_quarter_turn_reloads_the_layout_for_the_turned_size(tmp_path):
    r = make_reader(tmp_path)
    r.handle_key(ord("4"), frame())
    r.handle_key(ord(">"), frame())
    assert (r.layout.width, r.layout.height, r.layout.players) == (H, W, 4)
    assert r.editor.layout is r.layout and r.table.layout is r.layout
    assert (r.layout.seats[0].polygon == SeatLayout(4, H, W).seats[0].polygon).all()  # the template, not stretched
    r.layout.seats[1].polygon += (5, 0)
    r.layout.save(r.seats_file)
    saved = r.layout.seats[1].polygon.copy()
    r.handle_key(ord("<"), np.zeros((W, H, 3), np.uint8))
    r.handle_key(ord(">"), frame())
    assert np.abs(r.layout.seats[1].polygon - saved).max() <= 1  # the saved layout for 4 players


def test_a_card_on_the_table_keeps_its_number_through_a_turn(tmp_path, capsys):
    r = make_reader(tmp_path)
    dets = [Detection("KH", 0.9, 100, 50)]
    r.process(frame(), dets)
    r.process(frame(), dets)
    r.handle_key(ord(">"), frame())
    turned = np.zeros((W, H, 3), np.uint8)
    capsys.readouterr()
    for _ in range(3):
        assert r.process(turned, [Detection("KH", 0.9, H - 1 - 50, 100)]) == []
    assert [(c.order, c.label, c.x, c.y) for c in r.tracker.round] == [(1, "KH", H - 1 - 50, 100)]
    assert r.tracker.cfg.match_dist == 20 * H / W


def test_reader_starts_at_the_rotation_it_is_given(tmp_path):
    r = Reader(CardTracker(), SeatLayout(3, H, W), Hud(), tmp_path / "seats.json", tmp_path / "frames",
               rotation=1)
    r.handle_key(ord(">"), np.zeros((W, H, 3), np.uint8))
    assert r.rotation == 2 and "180 degrees" in r.hud._message


def deal(r, *cards, seat=1):
    """Show cards (label, dx, dy), placed around the centre of seat i, until they are confirmed.
    Every card still on the table must be in cards, or it goes hidden."""
    cx, cy = r.layout.seats[seat].polygon.mean(axis=0)
    dets = [Detection(label, 0.9, float(cx + dx), float(cy + dy)) for label, dx, dy in cards]
    r.process(frame(), dets)
    return r.process(frame(), dets)


def p1_hands(r):
    return [(h.part, h.labels) for h in r.table.hands(r.tracker.round) if h.seat == "P1"]


def test_split_seat_makes_two_hands_and_later_cards_go_to_the_nearest_seed(tmp_path, capsys):
    buf = io.StringIO()
    r = make_reader(tmp_path, log=csv.writer(buf))
    pair = [("8H", 25, 0), ("8S", -25, 0)]
    deal(r, *pair)
    assert r.split_seat("P1") is True
    assert r.hud._message == "P1 split: 8S | 8H"
    assert "--- P1 split: 8S | 8H ---" in capsys.readouterr().out
    assert p1_hands(r) == [(1, ["8S"]), (2, ["8H"])]
    deal(r, *pair, ("3D", -25, 30), ("KC", 25, -30))
    assert p1_hands(r) == [(1, ["8S", "3D"]), (2, ["8H", "KC"])]
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    # cards confirmed on one frame are numbered top to bottom, then left to right
    assert [row[4:6] for row in rows] == [["8S", "P1"], ["8H", "P1"], ["KC", "P1"], ["3D", "P1"]]


def test_split_seat_allows_a_jack_and_a_queen(tmp_path):
    r = make_reader(tmp_path)
    deal(r, ("JS", -25, 0), ("QH", 25, 0))
    assert r.split_seat("P1") is True
    assert p1_hands(r) == [(1, ["JS"]), (2, ["QH"])]


@pytest.mark.parametrize(("seat", "cards", "message"), [
    ("P1", [("8S", 0, 0)], "P1 can split two cards, not 1"),
    ("P1", [("8S", -25, 0), ("8H", 25, 0), ("8D", 0, 30)], "P1 can split two cards, not 3"),
    ("P1", [("8S", -25, 0), ("BACK", 25, 0)], "P1 cannot split a face-down card"),
    ("P1", [("8S", -25, 0), ("9H", 25, 0)], "P1 cannot split 8S and 9H: not a pair"),
    ("P4", [("8S", -25, 0), ("8H", 25, 0)], "no seat P4 at a 3-player table"),
    ("dealer", [("8S", -25, 0), ("8H", 25, 0)], "the dealer's hand cannot be split"),
])
def test_split_seat_refuses_anything_but_a_face_up_pair(tmp_path, seat, cards, message):
    r = make_reader(tmp_path)
    deal(r, *cards, seat=0 if seat == "dealer" else 1)
    assert r.split_seat(seat) is False
    assert r.hud._message == message and r.table.splits == {}


def test_split_seat_refuses_a_seat_already_split(tmp_path):
    r = make_reader(tmp_path)
    deal(r, ("8S", -25, 0), ("8H", 25, 0))
    r.split_seat("P1")
    splits = dict(r.table.splits)
    assert r.split_seat("P1") is False
    assert r.hud._message == "P1 is already split" and r.table.splits == splits


def test_join_seat_and_toggle_split_undo_a_split(tmp_path, capsys):
    r = make_reader(tmp_path)
    deal(r, ("8S", -25, 0), ("8H", 25, 0))
    assert r.join_seat("P1") is False and r.hud._message == "P1 is not split"
    r.split_seat("P1")
    assert r.join_seat("P1") is True
    assert r.hud._message == "P1 joined" and "--- P1 joined: 8S | 8H ---" in capsys.readouterr().out
    assert p1_hands(r) == [(None, ["8S", "8H"])]
    assert r.toggle_split("P1") is True and r.table.splits
    assert r.toggle_split("P1") is True and r.table.splits == {}


def test_shift_digit_keys_toggle_the_split_of_p1_to_p5(tmp_path):
    r = make_reader(tmp_path)
    deal(r, ("8S", -25, 0), ("8H", 25, 0), seat=2)
    assert r.handle_key(ord("@"), frame()) is True
    assert r.hud._message == "P2 split: 8S | 8H" and set(r.table.splits) == {"P2"}
    r.handle_key(ord("@"), frame())
    assert r.hud._message == "P2 joined" and r.table.splits == {}
    r.handle_key(ord("!"), frame())
    assert r.hud._message == "P1 can split two cards, not 0"
    r.handle_key(ord("%"), frame())
    assert r.hud._message == "no seat P5 at a 3-player table"


@pytest.mark.parametrize("key", ["r", "x", "R", "5"])
def test_round_rescan_shoe_and_player_count_keys_clear_every_split(tmp_path, key):
    r = make_reader(tmp_path)
    dets = []
    for seat, (left, right) in [(1, ("8S", "8H")), (2, ("5C", "5D"))]:
        cx, cy = r.layout.seats[seat].polygon.mean(axis=0)
        dets += [Detection(left, 0.9, float(cx - 25), float(cy)), Detection(right, 0.9, float(cx + 25), float(cy))]
    r.process(frame(), dets)
    r.process(frame(), dets)
    r.split_seat("P1")
    r.split_seat("P2")
    assert set(r.table.splits) == {"P1", "P2"}
    r.handle_key(ord(key), frame())
    assert r.table.splits == {}


def test_the_end_of_a_round_clears_every_split(tmp_path):
    r = make_reader(tmp_path)
    deal(r, ("8S", -25, 0), ("8H", 25, 0))
    r.split_seat("P1")
    kinds = []
    while "round_over" not in kinds and r.tracker.frame < 200:
        kinds = [e.kind for e in r.process(frame(), [])]
    assert "round_over" in kinds and r.table.splits == {}


def test_a_merged_card_is_printed_with_the_count_logged_as_a_merge_row_and_flashed(tmp_path, capsys):
    buf = io.StringIO()
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20, decks=2)
    r = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames",
               log=csv.writer(buf))
    x, y = map(float, r.layout.seats[1].polygon.mean(axis=0))  # inside P1
    top, bottom = Detection("2S", 0.9, x, y), Detection("2S", 0.9, x + 30, y + 40)
    for _ in range(3):
        r.process(frame(), [top, Detection("2C", 0.9, bottom.cx, bottom.cy)])  # the bottom corner reads 2C
    assert [c.label for c in tracker.round] == ["2S", "2C"] and r.count.running == 2
    events = [e.kind for _ in range(8) for e in r.process(frame(), [top, bottom])]
    assert events == ["merged"]
    assert "merged   #2   2C into #1 2S (P1) count +1" in capsys.readouterr().out
    assert r.hud._message == "#2 2C was #1 2S read twice: merged"
    row = list(csv.reader(io.StringIO(buf.getvalue())))[-1]
    assert len(row) == len(LOG_HEADER) and row[2:7] == ["merge", "2", "1", "P1", "1"]
    assert [c.label for c in tracker.round] == ["2S"] and r.count.running == 1


def show(r, *cards, frames=1):
    """Show cards (label, seat index, dx, dy[, confidence]) for `frames` frames. Returns the last frame's
    event kinds. Cards confirmed together are placed by confidence, then top to bottom, left to right."""
    dets = []
    for label, seat, dx, dy, *conf in cards:
        cx, cy = r.layout.seats[seat].polygon.mean(axis=0)
        dets.append(Detection(label, conf[0] if conf else 0.9, float(cx + dx), float(cy + dy)))
    kinds = []
    for _ in range(frames):
        kinds = [e.kind for e in r.process(frame(), dets)]
    return kinds


def removing_reader(tmp_path):
    """A reader whose tracker hides a card missing 2 frames and removes it 3 frames later."""
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=2 * FRAME, match_dist=20, hidden_seconds=3 * FRAME)
    return Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")


def records_of(r):
    return [(record.seat, record.part, record.result, record.doubled) for record in r.shoe_log.rounds[-1].records]


def test_a_removed_card_freezes_its_hand_and_a_removed_dealer_card_every_hand_as_the_dealer_sweeps(tmp_path):
    r = removing_reader(tmp_path)
    dealer = [("9C", 0, -40, 0), ("8D", 0, 0, 0), ("3S", 0, 40, 0)]                     # 20
    p1 = [("5S", 1, -40, 0), ("6H", 1, 0, 0), ("KD", 1, 40, 0)]                         # 21: win
    p2 = [("KS", 2, -25, 0), ("9H", 2, 25, 0)]                                          # 19: lose
    show(r, *dealer, *p1, *p2, frames=2)
    assert show(r, *dealer[:2], *p1, *p2, frames=5) == ["removed"]                     # the 3S is swept first
    # the dealer now shows 17, so P2 would win and, once the KD goes, P1's 11 would lose
    assert show(r, *dealer[:2], *p1[:2], *p2, frames=5) == ["removed"]
    show(r, frames=5)                                                                   # the rest is swept
    kinds = []
    while "round_over" not in kinds and r.tracker.frame < 200:
        kinds = [e.kind for e in r.process(frame(), [])]
    assert records_of(r) == [("P1", None, "win", False), ("P2", None, "lose", False)]


def test_a_busted_split_part_collected_mid_round_keeps_its_bust_and_the_collapsed_row_records_nothing(tmp_path):
    r = removing_reader(tmp_path)
    dealer = [("9C", 0, 0, 0)]
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=2)
    r.split_seat("P1")
    first = [("KD", 1, -25, 40), ("5C", 1, -45, 15)]                                    # part 1: 23, bust
    second = [("3C", 1, 25, 40)]                                                        # part 2: 11
    show(r, *dealer, *pair, *first, *second, frames=2)
    assert [(h.part, h.labels) for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [
        (1, ["8S", "5C", "KD"]), (2, ["8H", "3C"])]                                     # 5C lies higher
    show(r, *dealer, pair[1], *second, frames=5)                                        # the dealer collects part 1
    assert r.table.splits == {}                                                         # its seed left: one row again
    show(r, *dealer, ("8D", 0, 40, 0), pair[1], *second, ("9S", 1, 45, 20), frames=2)   # the row draws to 20 against 17
    r.new_round()
    assert records_of(r) == [("P1", 1, "bust", False), ("P1", 2, None, False)]


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_x_after_a_split_part_was_collected_counts_it_unsettled_beside_the_other_read_again(tmp_path, close):
    r = removing_reader(tmp_path)
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]                                        # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=2)
    r.split_seat("P1")
    first = [("KD", 1, -25, 40), ("5C", 1, -45, 15)]                                    # part 1: 23, bust
    second = [("KH", 1, 25, 40)]                                                        # part 2: 18
    show(r, *dealer, *pair, *first, *second, frames=2)
    assert [len(h.cards) for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [3, 2]
    show(r, *dealer, pair[1], *second, frames=5)                                        # the dealer collects part 1
    r.handle_key(ord("x"), frame())
    show(r, *dealer, pair[1], *second, frames=2)                                        # 18 read again: it wins
    if close == "new round":
        r.new_round()
    else:
        kinds = []
        while "round_over" not in kinds and r.tracker.frame < 200:
            kinds = [e.kind for e in r.process(frame(), [])]
    # the busted part was collected before the rescan: still a hand, unsettled; the hand read again wins
    assert records_of(r) == [("P1", 1, None, False), ("P1", None, "win", False)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 1


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_x_while_a_split_part_lies_hidden_counts_it_unsettled_beside_the_other_read_again(tmp_path, close):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=2 * FRAME, match_dist=20,
                          hidden_seconds=settings.HIDDEN_SECONDS)                       # the default hidden window
    r = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]                                        # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=2)
    r.split_seat("P1")
    first = [("KD", 1, -25, 40), ("5C", 1, -45, 15)]                                    # part 1: 23, bust
    second = [("KH", 1, 25, 40)]                                                        # part 2: 18
    show(r, *dealer, *pair, *first, *second, frames=2)
    kinds = show(r, *dealer, pair[1], *second, frames=round(3 / FRAME))                 # part 1 picked up 3 s ago
    assert "removed" not in kinds and all(card.hidden for card in r.tracker.round if card.label in ("8S", "KD", "5C"))
    r.handle_key(ord("x"), frame())
    show(r, *dealer, pair[1], *second, frames=2)                                        # 18 read again: it wins
    if close == "new round":
        r.new_round()
    else:
        kinds = []
        while "round_over" not in kinds and r.tracker.frame < 400:
            kinds = [e.kind for e in r.process(frame(), [])]
    assert records_of(r) == [("P1", 1, None, False), ("P1", None, "win", False)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 1


SECOND = round(1 / FRAME)   # frames in a second at the nominal rate


def split_eights_then_rescan(tmp_path):
    """A reader on settings.py's tracker settings, with P1's eights split and each part on 18 against the
    dealer's 17, then X pressed. Returns (reader, the dealer's cards, P1's four cards)."""
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    p1 = [*pair, ("KD", 1, -25, 40), ("KH", 1, 25, 40)]
    show(r, *dealer, *p1, frames=SECOND)
    assert [len(h.cards) for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [2, 2]
    r.handle_key(ord("x"), frame())                                                     # clears the split
    return r, dealer, p1


def close_round(r, close):
    if close == "new round":
        r.new_round()
        return
    kinds = []
    while "round_over" not in kinds and r.tracker.frame < 2000:
        kinds = [e.kind for e in r.process(frame(), [])]


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_split_read_again_one_card_late_still_counts_its_parts_unsettled_and_not_the_row(tmp_path, close):
    r, dealer, p1 = split_eights_then_rescan(tmp_path)
    show(r, *dealer, *p1[:3], frames=SECOND)                                            # the KH obscured a moment
    assert [h.labels for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [["8S", "8H", "KD"]]   # 26
    show_tips(r, {("P1", None): "stand"})
    show(r, *dealer, *p1, frames=SECOND)                                                # then all four: the split
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_split_read_again_and_collected_a_card_at_a_time_still_counts_its_parts_unsettled(tmp_path, close):
    r, dealer, p1 = split_eights_then_rescan(tmp_path)
    show(r, *dealer, *p1, frames=SECOND)                                                # all four read again
    for left in (3, 2, 1, 0):                                                           # the dealer takes one at a time
        kinds = show(r, *dealer, *p1[:left], frames=7 * SECOND)
        assert len([h for h in r.table.hands(r.tracker.round) if h.seat == "P1"][0].cards) == left, kinds
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_split_read_again_with_a_draw_corrected_still_counts_its_parts_unsettled(tmp_path, close):
    r, dealer, p1 = split_eights_then_rescan(tmp_path)
    corrected = [*p1[:3], ("9H", 1, 25, 40)]                                            # the KH was a 9H
    show(r, *dealer, *corrected, frames=SECOND)
    assert [h.labels for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [["8S", "8H", "KD", "9H"]]   # 35
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]                         # both seeds read again
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_second_rescan_that_corrects_a_seed_records_the_one_hand_it_reads(tmp_path, close):
    r, dealer, p1 = split_eights_then_rescan(tmp_path)
    show(r, *dealer, *p1, frames=SECOND)                                                # the first rescan: the split
    r.handle_key(ord("x"), frame())
    corrected = [p1[0], ("3H", 1, 25, 0), *p1[2:]]                                      # the 8H was a 3H: no pair
    show(r, *dealer, *corrected, frames=SECOND)
    assert [h.labels for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [["8S", "3H", "KD", "KH"]]   # 31
    close_round(r, close)
    assert followed_of(r) == [(None, "bust", None)]
    assert r.shoe_log.hands_played == 1 and r.shoe_log.seat_results("P1").units == -1


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_part_collected_during_a_reread_still_counts_when_a_later_rescan_reads_the_other(tmp_path, close):
    r, dealer, p1 = split_eights_then_rescan(tmp_path)
    show(r, *dealer, *p1, frames=SECOND)                                                # the first rescan: the split
    survivors = [p1[1], p1[3]]                                                          # 8H and KH: 18
    show(r, *dealer, *survivors, frames=7 * SECOND)                                     # 8S and KD collected
    assert sorted(card.label for card in r.tracker.round) == ["8D", "8H", "9C", "KH"]
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *survivors, frames=SECOND)                                         # 18 read again: it wins
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (None, "win", None)]                     # part 1 collected, unsettled
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 1


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_part_hidden_during_a_reread_still_counts_when_a_later_rescan_reads_the_other(tmp_path, close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]                                        # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    bust, standing = [pair[0], ("KD", 1, -25, 40), ("5C", 1, -45, 15)], [pair[1], ("KH", 1, 25, 40)]   # 23 and 18
    show(r, *dealer, *bust, *standing, frames=SECOND)
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *bust, *standing, frames=SECOND)                                   # one row of all five
    show(r, *dealer, *standing, frames=3 * SECOND)                                      # the bust picked up 3 s ago
    assert sorted(card.label for card in r.tracker.round if card.hidden) == ["5C", "8S", "KD"]
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *standing, frames=SECOND)                                          # 18 read again: it wins
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (None, "win", None)]                     # the bust collected, unsettled
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 1


@pytest.mark.parametrize("close", ["new round", "round over"])
@pytest.mark.parametrize("timing", ["read so at once", "renamed later"])
def test_a_seed_corrected_to_another_suit_keeps_the_split_read_back_as_one_row(tmp_path, timing, close):
    r, dealer, p1 = split_eights_then_rescan(tmp_path)
    corrected = [p1[0], ("8C", 1, 25, 0), *p1[2:]]                                      # the 8H was an 8C: still a pair
    if timing == "renamed later":
        show(r, *dealer, *p1, frames=SECOND)                                            # read as 8H first ...
        order = {card.label: card.order for card in r.tracker.round}["8H"]
        show(r, *dealer, *corrected, frames=3 * SECOND)                                 # ... then renamed in place
        assert {card.order: card.label for card in r.tracker.round}[order] == "8C"
    else:
        show(r, *dealer, *corrected, frames=SECOND)
    assert [h.labels for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [["8S", "8C", "KD", "KH"]]
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_part_whose_seed_was_corrected_to_another_suit_is_still_the_one_collected(tmp_path, close):
    r, dealer, p1 = split_eights_then_rescan(tmp_path)
    corrected = [p1[0], ("8C", 1, 25, 0), *p1[2:]]
    show(r, *dealer, *corrected, frames=SECOND)
    first = [p1[0], p1[2]]                                                              # 8S and KD: 18
    show(r, *dealer, *first, frames=7 * SECOND)                                         # part 2 (8C, KH) collected
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *first, frames=SECOND)                                             # 18 read again: it wins
    close_round(r, close)
    assert followed_of(r) == [(2, None, None), (None, "win", None)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 1


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_draw_collected_before_a_rescan_leaves_the_split_read_back_with_both_seeds(tmp_path, close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]                                        # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    show(r, *dealer, *pair, ("KD", 1, -25, 40), ("KH", 1, 25, 40), frames=SECOND)      # 18 and 18
    left = [*pair, ("KH", 1, 25, 40)]
    show(r, *dealer, *left, frames=7 * SECOND)                                          # the KD collected first
    assert sorted(card.label for card in r.tracker.round) == ["8D", "8H", "8S", "9C", "KH"]
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *left, frames=SECOND)                                              # one row: 8S 8H KH
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]                         # both seeds still there
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
@pytest.mark.parametrize(("draws", "seconds"), [("removed", 7), ("hidden", 3)])   # past or within HIDDEN_SECONDS
def test_both_draws_collected_before_a_rescan_leave_the_seeds_as_the_split_not_a_new_hand(tmp_path, draws, seconds,
                                                                                          close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]                                        # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    show(r, *dealer, *pair, ("KD", 1, -25, 40), ("KH", 1, 25, 40), frames=SECOND)      # 18 and 18
    show(r, *dealer, *pair, frames=seconds * SECOND)                                    # both draws picked up first
    on_table = {card.label: card.hidden for card in r.tracker.round}
    if draws == "removed":
        assert sorted(on_table) == ["8D", "8H", "8S", "9C"]
    else:
        assert on_table["KD"] and on_table["KH"] and not on_table["8S"]                  # still hidden, not removed
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *pair, frames=SECOND)                                              # the eights left behind
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]                         # no new hand of 16
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_draws_picked_up_from_a_reread_split_leave_the_seeds_as_the_split_at_the_next_rescan(tmp_path, close):
    r, dealer, p1 = split_eights_then_rescan(tmp_path)
    show(r, *dealer, *p1, frames=SECOND)                                                # the first rescan: the split
    eights = p1[:2]
    show(r, *dealer, *eights, frames=3 * SECOND)                                        # both kings picked up
    on_table = {card.label: card.hidden for card in r.tracker.round}
    assert on_table["KD"] and on_table["KH"] and not on_table["8S"]                      # still hidden, not removed
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *eights, frames=SECOND)                                            # the eights left behind
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
@pytest.mark.parametrize("rescans", [2, 3])
@pytest.mark.parametrize(("draw", "seconds"), [("removed", 7), ("hidden", 3)])
def test_a_draw_corrected_at_the_rescan_and_picked_up_leaves_the_seeds_as_the_split(tmp_path, draw, seconds, rescans,
                                                                                    close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]                                        # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    show(r, *dealer, *pair, ("KD", 1, -25, 40), frames=SECOND)                          # part 1 draws, read as KD
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *pair, ("4D", 1, -25, 40), frames=SECOND)                          # read again: a 4D
    show(r, *dealer, *pair, frames=seconds * SECOND)                                    # the 4D picked up
    assert ("4D" in {card.label for card in r.tracker.round}) == (draw == "hidden")
    for _ in range(rescans - 1):                                                        # the second, then any third
        r.handle_key(ord("x"), frame())
        show(r, *dealer, *pair, frames=SECOND)                                          # the eights left behind
    close_round(r, close)
    assert followed_of(r) == [(1, None, None)]                                          # part 1, unsettled
    assert r.shoe_log.hands_played == 1 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_starting_card_read_back_late_takes_its_place_from_a_draw_of_its_rank(tmp_path, close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("10C", 0, 0, 0), ("7S", 0, 40, 0)]                                       # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    draws = [("8C", 1, -25, 40), ("8D", 1, 25, 40)]                                     # 16 and 16
    show(r, *dealer, *pair, *draws, frames=SECOND)
    r.handle_key(ord("x"), frame())
    show(r, *dealer, pair[0], *draws, frames=SECOND)                                    # the 8H covered a moment ...
    show(r, *dealer, *pair, *draws, frames=SECOND)                                      # ... then read again too
    show(r, *dealer, *pair, draws[1], frames=7 * SECOND)                                # the 8C collected
    assert "8C" not in {card.label for card in r.tracker.round}
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *pair, draws[1], frames=SECOND)                                    # both starting eights remain
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_starting_card_corrected_in_place_takes_its_place_from_a_draw_of_its_rank(tmp_path, close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("10C", 0, 0, 0), ("7S", 0, 40, 0)]                                       # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    draws = [("8C", 1, -25, 40), ("8D", 1, 25, 40)]                                     # 16 and 16
    show(r, *dealer, *pair, *draws, frames=SECOND)
    r.handle_key(ord("x"), frame())
    show(r, *dealer, pair[0], ("9H", 1, 25, 0), *draws, frames=SECOND)                  # the 8H read as a 9H ...
    order = {card.label: card.order for card in r.tracker.round}["9H"]
    show(r, *dealer, *pair, *draws, frames=3 * SECOND)                                  # ... then corrected in place
    assert {card.order: card.label for card in r.tracker.round}[order] == "8H"
    show(r, *dealer, *pair, draws[1], frames=7 * SECOND)                                # the 8C collected
    assert "8C" not in {card.label for card in r.tracker.round}
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *pair, draws[1], frames=SECOND)                                    # both starting eights remain
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
@pytest.mark.parametrize("confirmed", [["8S", "8H", "8C", "8D"], ["8H", "8C", "8D", "8S"]])
def test_a_starting_card_collected_during_a_reread_keeps_its_place_from_a_draw_of_its_rank(tmp_path, confirmed,
                                                                                         close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("10C", 0, 0, 0), ("7S", 0, 40, 0)]                                       # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    draws = [("8C", 1, -25, 40), ("8D", 1, 25, 40)]                                     # read as 8C and 8D
    show(r, *dealer, *pair, *draws, frames=SECOND)
    r.handle_key(ord("x"), frame())
    by_label = {card[0]: card for card in [*pair, *draws]}
    ranked = [(*by_label[label], 0.9 - 0.01 * i) for i, label in enumerate(confirmed)]
    show(r, *dealer, *ranked, frames=SECOND)                                            # read again in this order
    placed = sorted((card for card in r.tracker.round if card.label in by_label), key=lambda card: card.order)
    assert [card.label for card in placed] == confirmed
    show(r, *dealer, pair[0], *draws, frames=7 * SECOND)                                # the 8H collected
    assert "8H" not in {card.label for card in r.tracker.round}
    order = {card.label: card.order for card in r.tracker.round}["8C"]
    show(r, *dealer, pair[0], ("3C", 1, -25, 40), draws[1], frames=3 * SECOND)          # the 8C was a 3C
    assert {card.order: card.label for card in r.tracker.round}[order] == "3C"
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]                         # no win for 8S 3C 8D
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_the_fourth_card_of_a_rank_read_back_with_a_split_is_a_draw_not_a_seed(tmp_path, close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("10C", 0, 0, 0), ("7S", 0, 40, 0)]                                       # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    eights = [*pair, ("8C", 1, -25, 40), ("8D", 1, 25, 40)]                             # 16 and 16
    show(r, *dealer, *eights, frames=SECOND)
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *eights, frames=SECOND)                                            # the four eights, in order
    show(r, *dealer, *eights[:3], frames=7 * SECOND)                                    # the 8D collected
    assert "8D" not in {card.label for card in r.tracker.round}
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *eights[:3], frames=SECOND)                                        # both starting eights remain
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (2, None, None)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_surviving_part_that_lost_a_draw_is_recorded_once_when_read_again(tmp_path, close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]                                        # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    left, right = [pair[0], ("KD", 1, -25, 40)], [pair[1], ("2D", 1, 25, 40), ("KH", 1, 45, 20)]   # 18 and 20
    show(r, *dealer, *left, *right, frames=SECOND)
    survivors = [pair[1], ("KH", 1, 45, 20)]
    show(r, *dealer, *left, *survivors, frames=7 * SECOND)                              # the 2D swept first
    show(r, *dealer, *survivors, frames=7 * SECOND)                                     # then the left part
    assert sorted(card.label for card in r.tracker.round) == ["8D", "8H", "9C", "KH"]
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *survivors, frames=SECOND)                                         # 18 read again: it wins
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (None, "win", None)]                     # the right part once
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 1


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_surviving_part_drawing_the_collected_seeds_rank_is_not_taken_for_the_split(tmp_path, close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]                                        # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    bust, second = [pair[0], ("KD", 1, -25, 40), ("5C", 1, -45, 15)], [pair[1], ("8C", 1, 25, 40)]   # 23 and 16
    show(r, *dealer, *bust, *second, frames=SECOND)
    show(r, *dealer, *second, frames=7 * SECOND)                                        # the bust collected
    assert sorted(card.label for card in r.tracker.round) == ["8C", "8D", "8H", "9C"]
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *second, frames=SECOND)
    show(r, *dealer, *second, ("3C", 1, 45, 20), frames=SECOND)                         # part 2 hits to 19
    close_round(r, close)
    assert followed_of(r) == [(1, None, None), (None, "win", None)]                     # the 8C was no seed
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 1


def split_eights_drawing_once_then_rescan_and_reread(tmp_path):
    """P1's eights split, part 1 drawing a KD against the dealer's 17, then X pressed and the three cards read
    again as one row. Returns (reader, the dealer's cards, P1's three cards)."""
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    p1 = [*pair, ("KD", 1, -25, 40)]
    show(r, *dealer, *p1, frames=SECOND)
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *p1, frames=SECOND)                                                # the KD placed last
    assert [h.labels for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [["8S", "8H", "KD"]]
    return r, dealer, p1


@pytest.mark.parametrize("close", ["new round", "round over"])
@pytest.mark.parametrize("correction", ["merge", "undo"])
def test_undo_or_merge_of_the_card_that_made_a_reread_a_split_reads_the_row_again(tmp_path, correction, close):
    r, dealer, p1 = split_eights_drawing_once_then_rescan_and_reread(tmp_path)
    order = {card.label: card.order for card in r.tracker.round}
    if correction == "merge":                                                           # the 8H was the 8S read twice
        assert r.merge_cards(str(order["8H"]), str(order["8S"]))
        left, result, units = [p1[0], p1[2]], "win", 1                                  # 18
    else:                                                                               # the KD was no card
        assert r.undo_last().label == "KD"
        left, result, units = p1[:2], "lose", -1                                        # 16
    show(r, *dealer, *left, frames=SECOND)
    close_round(r, close)
    assert followed_of(r) == [(None, result, None)]
    assert r.shoe_log.hands_played == 1 and r.shoe_log.seat_results("P1").units == units


@pytest.mark.parametrize("close", ["new round", "round over"])
@pytest.mark.parametrize(("renamed", "read_as", "records", "units"), [
    ("8H", ("3H", 1, 25, 0), [(None, "win", None)], 1),           # a seed: no pair after all, a winning 21
    ("KD", ("9D", 1, -25, 40), [(1, None, None)], 0),             # a draw: still the split, its part unsettled
])
def test_a_tracker_rename_during_a_reread_reads_the_row_again_only_when_a_seed_changes(tmp_path, renamed, read_as,
                                                                                    records, units, close):
    r, dealer, p1 = split_eights_drawing_once_then_rescan_and_reread(tmp_path)
    order = {card.label: card.order for card in r.tracker.round}[renamed]
    corrected = [read_as if card[0] == renamed else card for card in p1]
    show(r, *dealer, *corrected, frames=3 * SECOND)                                    # the vote corrects the card
    assert {card.order: card.label for card in r.tracker.round}[order] == read_as[0]   # renamed, same number
    close_round(r, close)
    assert followed_of(r) == records
    assert r.shoe_log.seat_results("P1").units == units


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_pair_read_again_before_either_part_drew_plays_a_double_as_one_hand(tmp_path, close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("6C", 0, 0, 0)]
    pair = [("5S", 1, -25, 0), ("5H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    show(r, *dealer, *pair, frames=SECOND)
    r.handle_key(ord("x"), frame())                                                     # before either part drew
    show(r, *dealer, *pair, frames=SECOND)                                              # 10 read again
    show_tips(r, {("P1", None): "double"})
    assert r.double_hand("P1", "")
    doubled = [*pair, ("KD", 1, -25, 40)]                                               # 20
    show(r, *dealer, *doubled, frames=SECOND)
    show(r, *dealer, ("2D", 0, 40, 0), ("KC", 0, 80, 0), *doubled, frames=SECOND)       # the dealer stands on 18
    close_round(r, close)
    assert followed_of(r) == [(None, "win", True)]
    assert r.shoe_log.seat_results("P1").units == 2
    assert r.shoe_log.tip_figures() == TipFigures(hands=1, followed=1, followed_units=2.0)


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_a_pair_read_again_and_split_once_more_scores_the_split_against_the_stand_tip_shown(tmp_path, close):
    r = Reader(CardTracker(TrackerConfig.from_settings(settings, W)), SeatLayout(3, W, H), Hud(),
               tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("6C", 0, 0, 0)]
    pair = [("10S", 1, -25, 0), ("10H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=SECOND)
    r.split_seat("P1")
    show(r, *dealer, *pair, frames=SECOND)
    r.handle_key(ord("x"), frame())                                                     # before either part drew
    show(r, *dealer, *pair, frames=SECOND)                                              # the pair read again
    show_tips(r, {("P1", None): "stand"})                                               # the page shows Stand ...
    assert r.split_seat("P1")                                                           # ... and P1 splits anyway
    parts = [*pair, ("8D", 1, -25, 40), ("8C", 1, 25, 40)]                              # 18 and 18
    show(r, *dealer, *parts, frames=SECOND)
    show_tips(r, {("P1", 1): "stand", ("P1", 2): "stand"})                              # both stand, as tipped
    show(r, *dealer, ("KC", 0, 40, 0), ("9D", 0, 80, 0), *parts, frames=SECOND)         # the dealer busts: 25
    close_round(r, close)
    assert followed_of(r) == [(1, "win", False), (2, "win", False)]                     # the split ignored Stand
    assert r.shoe_log.tip_figures() == TipFigures(hands=2, followed=0, followed_units=0.0, ignored_units=2.0)


@pytest.mark.parametrize("close", ["new round", "round over"])
def test_x_on_a_split_seat_reads_both_parts_as_one_row_and_counts_the_parts_unsettled(tmp_path, close):
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=2 * FRAME, match_dist=20,
                          hidden_seconds=settings.HIDDEN_SECONDS)
    r = Reader(tracker, SeatLayout(3, W, H), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    dealer = [("9C", 0, 0, 0), ("8D", 0, 40, 0)]                                        # 17
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=2)
    r.split_seat("P1")
    table = [*dealer, *pair, ("KD", 1, -25, 40), ("KH", 1, 25, 40)]                     # 18 and 18, both visible
    show(r, *table, frames=2)
    r.handle_key(ord("x"), frame())                                                     # clears the split ...
    show(r, *table, frames=2)
    assert [len(h.cards) for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [4]   # ... one row: 36
    show_tips(r, {("P1", None): "stand"})                                               # a tip for that row
    if close == "new round":
        r.new_round()
    else:
        kinds = []
        while "round_over" not in kinds and r.tracker.frame < 400:
            kinds = [e.kind for e in r.process(frame(), [])]
    # the two parts counted before the rescan stay hands, unsettled; the row of both is no bust and scores no stand
    assert followed_of(r) == [(1, None, None), (2, None, None)]
    assert r.shoe_log.hands_played == 2 and r.shoe_log.seat_results("P1").units == 0


def test_x_drops_the_open_rounds_results_and_doubled_marks(tmp_path):
    r = make_reader(tmp_path)
    show(r, ("9C", 0, -25, 0), ("8D", 0, 25, 0), ("KS", 1, -25, 0), ("9H", 1, 25, 0), frames=2)   # 19 v 17: win
    r.double_hand("P1", "")
    r.handle_key(ord("x"), frame())
    assert r.shoe_log.doubled("P1", None) is False
    show(r, ("9C", 0, -25, 0), ("8D", 0, 25, 0), ("KS", 1, -25, 0), ("6H", 1, 25, 0), frames=2)   # read again: 16, lose
    r.new_round()
    assert records_of(r) == [("P1", None, "lose", False)]


def test_x_after_a_bust_was_collected_keeps_that_hand_in_the_count_unsettled(tmp_path):
    r = removing_reader(tmp_path)
    dealer = [("9C", 0, -25, 0), ("8D", 0, 25, 0)]                                      # 17
    p1 = [("KS", 1, -25, 0), ("6H", 1, 25, 0), ("QD", 1, -25, 40)]                      # 26: bust
    p2 = [("KH", 2, -25, 0), ("9S", 2, 25, 0)]                                          # 19: win
    show(r, *dealer, *p1, *p2, frames=2)
    assert "removed" in [kind for _ in range(5) for kind in show(r, *dealer, *p2)]      # the dealer collects P1
    assert [h.cards for h in r.table.hands(r.tracker.round) if h.seat == "P1"] == [[]]
    r.handle_key(ord("x"), frame())
    show(r, *dealer, *p2, frames=2)                                                     # the table is read again
    kinds = []
    while "round_over" not in kinds and r.tracker.frame < 200:
        kinds = [e.kind for e in r.process(frame(), [])]
    assert records_of(r) == [("P1", None, None, False), ("P2", None, "win", False)]
    assert r.shoe_log.hands_played == 2


def test_double_hand_marks_a_two_or_three_card_player_hand_and_the_round_close_clears_it(tmp_path):
    r = make_reader(tmp_path)
    assert r.double_hand("P4", "") is False and r.hud._message == "no seat P4 at a 3-player table"
    assert r.double_hand("dealer", "") is False and r.hud._message == "the dealer's hand cannot be doubled"
    assert r.double_hand("P1", "3") is False and r.hud._message == "P1 has no hand 3"
    assert r.double_hand("P1", "") is False and r.hud._message == "P1 can double two or three cards, not 0"
    deal(r, ("5H", -25, 0), ("6S", 25, 0))
    assert r.double_hand("P1", "1") is False and r.hud._message == "P1 is not split"
    assert r.double_hand("P1", "") is True and r.shoe_log.doubled("P1", None) is True
    assert r.hud._message == "P1 doubled"
    assert r.double_hand("P1", "") is True and r.shoe_log.doubled("P1", None) is False
    assert r.hud._message == "P1 not doubled"
    deal(r, ("5H", -25, 0), ("6S", 25, 0), ("KD", -25, 40))
    assert r.double_hand("P1", "") is True and r.shoe_log.doubled("P1", None) is True
    deal(r, ("5H", -25, 0), ("6S", 25, 0), ("KD", -25, 40), ("2C", 25, 40))
    assert r.double_hand("P1", "") is False and r.hud._message == "P1 can double two or three cards, not 4"
    r.new_round()
    assert r.shoe_log.doubled("P1", None) is False
    assert records_of(r) == [("P1", None, "bust", True)]                                 # 23, marked doubled


def test_double_hand_marks_one_part_of_a_split_seat_and_join_clears_the_parts(tmp_path):
    r = make_reader(tmp_path)
    deal(r, ("8S", -25, 0), ("8H", 25, 0))
    r.split_seat("P1")
    assert r.double_hand("P1", "1") is False and r.hud._message == "P1 1 can double two or three cards, not 1"
    deal(r, ("8S", -25, 0), ("8H", 25, 0), ("3D", -25, 40))
    assert r.double_hand("P1", "1") is True and r.hud._message == "P1 1 doubled"
    assert r.shoe_log.doubled("P1", 1) is True and r.shoe_log.doubled("P1", 2) is False
    r.join_seat("P1")
    assert r.shoe_log.doubled("P1", 1) is False


def test_note_tips_scores_each_player_hands_next_decision_against_the_tip_the_page_showed(tmp_path):
    r = make_reader(tmp_path)
    table = [("KC", 0, 0, 0), ("KS", 1, -25, 0), ("6H", 1, 25, 0), ("9D", 2, -25, 0), ("8H", 2, 25, 0)]
    show(r, *table, frames=2)                                                           # 16 and 17 against a ten
    r.note_tips([("P1", None, "hit", [2, 3]), ("P2", None, "hit", [4, 5])])             # what the page drew
    show(r, *table, ("2C", 1, -25, 40), frames=2)                                       # P1 hits, P2 stands
    r.new_round()
    assert records_of(r) == [("P1", None, None, False), ("P2", None, None, False)]      # no dealer hole card: unsettled
    assert [record.followed for record in r.shoe_log.rounds[-1].records] == [True, False]


def show_tips(r, plays):
    """Note the tips the page would show: plays maps (seat, part) to a tip play; other player hands show none."""
    hands = r.table.hands(r.tracker.round)
    r.note_tips([(h.seat, h.part, plays.get((h.seat, h.part)), [c.order for c in h.cards])
                 for h in hands if h.seat.startswith("P") and h.cards])


def followed_of(r):
    return [(record.part, record.result, record.followed) for record in r.shoe_log.rounds[-1].records]


def test_a_split_that_collapses_before_either_part_draws_keeps_its_followed_split_whatever_the_row_does(tmp_path):
    r = removing_reader(tmp_path)
    dealer = [("9C", 0, 0, 0)]
    show(r, *dealer, ("8S", 1, -25, 0), ("8H", 1, 25, 0), frames=2)
    show_tips(r, {("P1", None): "split"})
    r.split_seat("P1")                                                                  # the split tip followed
    show(r, *dealer, ("8H", 1, 25, 0), frames=5)                                        # the 8S goes before a draw
    assert r.table.splits == {}                                                         # one row again: 8H
    show(r, *dealer, ("8H", 1, 25, 0), ("3C", 1, 25, 40), frames=2)                     # it draws to 11
    show_tips(r, {("P1", None): "double"})
    show(r, *dealer, ("8H", 1, 25, 0), ("3C", 1, 25, 40), ("KD", 1, -45, 15), frames=2)   # and hits to 21
    r.new_round()
    assert followed_of(r) == [(None, None, True)]                                       # the pair: split, followed


def test_a_split_part_that_plays_on_after_the_other_is_collected_scores_no_stand_against_its_old_tip(tmp_path):
    r = removing_reader(tmp_path)
    dealer = [("9C", 0, 0, 0)]
    pair = [("8S", 1, -25, 0), ("8H", 1, 25, 0)]
    show(r, *dealer, *pair, frames=2)
    show_tips(r, {("P1", None): "split"})
    r.split_seat("P1")                                                                  # the split tip followed
    first = [("KD", 1, -25, 40), ("5C", 1, -45, 15)]                                    # part 1: 23, bust
    second = [("3C", 1, 25, 40)]                                                        # part 2: 11
    show(r, *dealer, *pair, *first, *second, frames=2)
    show_tips(r, {("P1", 2): "double"})
    show(r, *dealer, pair[1], *second, frames=5)                                        # part 1 is collected
    assert r.table.splits == {}                                                         # part 2 plays on as one row
    show(r, *dealer, ("8D", 0, 40, 0), pair[1], *second, ("9S", 1, 45, 20), frames=2)   # it draws to 20 against 17
    show_tips(r, {("P1", None): "stand"})
    r.new_round()
    # part 2's double tip covered cards its row no longer shows, so the close scores no stand against it
    assert followed_of(r) == [(1, "bust", True), (2, None, True)]


def test_a_hand_undone_to_one_card_scores_no_stand_against_the_tip_its_two_cards_had(tmp_path):
    r = make_reader(tmp_path)
    show(r, ("KC", 0, 0, 0), ("KS", 1, -25, 0), frames=2)
    show(r, ("KC", 0, 0, 0), ("KS", 1, -25, 0), ("6H", 1, 25, 0), frames=2)            # 16 against a ten
    show_tips(r, {("P1", None): "hit"})
    assert r.undo_last().label == "6H"                                                  # it was no card
    show(r, ("KC", 0, 0, 0), ("KS", 1, -25, 0))
    r.new_round()
    assert followed_of(r) == [(None, None, None)]                                       # one card left: no decision


def test_a_nudged_camera_leaves_cards_and_seats_where_they_were_in_the_reference_view(tmp_path):
    from cardReader.cardGeometry import Similarity
    r = make_reader(tmp_path)
    x, y = map(float, r.layout.seats[1].polygon.mean(axis=0))      # inside P1
    for _ in range(3):
        r.process(frame(), [Detection("KH", 0.9, x, y, (x - 8, y - 10, x + 8, y + 10))])
    card = r.tracker.round[0]
    r.calibration.registration = Similarity(1.0, 0.0, -30.0, -15.0)   # the camera moved by (30, 15)
    for _ in range(3):
        r.process(frame(), [Detection("KH", 0.9, x + 30, y + 15, (x + 22, y + 5, x + 38, y + 25))])
    assert r.tracker.round == [card] and (card.x, card.y) == pytest.approx((x, y))
    assert r.table.seat_of(card) == "P1"


def test_the_overlay_draws_a_covered_card_where_the_moved_camera_shows_it(tmp_path):
    from cardReader.cards import Card
    r = make_reader(tmp_path)
    tags = []
    original = r.hud._card_tag
    r.hud._card_tag = lambda img, card, box, drawn: tags.append(original(img, card, box, drawn)) or tags[-1]
    card = Card(1, "KH", 300.0, 300.0, 1, hidden=True)
    r.hud.draw(frame(), [], [card], 12.0, r.layout)
    r.hud.draw(frame(), [], [card], 12.0, r.layout, to_image=lambda px, py: (px + 30.0, py + 15.0))
    still, moved = tags
    assert (moved[0] - still[0], moved[1] - still[1]) == (30, 15)


def calibration_card():
    """A KH's two corner boxes in the middle of the frame, and its pose."""
    from cardReader.cardGeometry import CardPose
    pose = CardPose(320.0, 180.0, 100.0, 0.2)
    boxes = [Detection("KH", 0.9, x, y, (x - 5, y - 7.5, x + 5, y + 7.5)) for x, y in pose.seeds(STANDARD_345)]
    return pose, boxes


def calibrated_reader(tmp_path):
    r = make_reader(tmp_path)
    r.tracker.cfg = replace(r.tracker.cfg, profile=STANDARD_345)
    pose, boxes = calibration_card()
    r.process(frame(), boxes)
    r.start_calibration()
    r.calibrating.move(replace(pose, x=pose.x + 6, rotation=0.25, span=95.0))
    assert r.calibrating.snap().fits
    return r, pose


def test_a_snapped_template_applied_becomes_the_perspective_and_the_saved_last_good(tmp_path):
    r, pose = calibrated_reader(tmp_path)
    assert r.apply_calibration() and r.calibrating is None
    cal = r.calibration
    assert cal.calibrated and cal.base == cal.perspective and cal.reference_size == (W, H)
    for (x, y), local in zip(pose.seeds(STANDARD_345), STANDARD_345.anchors, strict=True):
        assert cal.perspective.forward(x, y) == pytest.approx(local, abs=1e-6)
    assert cal.quality["anchors"] == 2 and cal.quality["rms"] == pytest.approx(0.0, abs=1e-6)
    saved = json.loads((tmp_path / "cameras.json").read_text())
    assert saved["last good"]["template"]["pose"] == pytest.approx([pose.x, pose.y, pose.span, pose.rotation])


def test_a_locked_calibration_refuses_apply_and_cancel_leaves_it_as_it_was(tmp_path):
    r, _ = calibrated_reader(tmp_path)
    r.toggle_calibration_lock()
    assert not r.apply_calibration() and not r.calibration.calibrated
    r.cancel_calibration()
    assert r.calibrating is None and not r.calibration.calibrated


def test_last_good_restores_the_saved_template_and_warns_when_the_camera_changed(tmp_path):
    r, pose = calibrated_reader(tmp_path)
    r.apply_calibration()
    fresh = make_reader(tmp_path)                       # a new session: uncalibrated, the file kept
    assert not fresh.calibration.calibrated
    fresh.start_calibration()
    assert fresh.last_good_calibration() == []
    assert (fresh.calibrating.pose.x, fresh.calibrating.pose.span) == pytest.approx((pose.x, pose.span))
    bigger = make_reader(tmp_path)
    bigger.process(np.zeros((720, 1280, 3), np.uint8), [])
    bigger.start_calibration()
    assert bigger.last_good_calibration() == ["saved for 640x360 frames, now 1280x720"]


def test_calibration_mode_lock_and_reset(tmp_path):
    r, _ = calibrated_reader(tmp_path)
    r.apply_calibration()
    assert r.set_calibration_mode("manual") and r.calibration.mode == "manual"
    assert not r.set_calibration_mode("sometimes") and r.calibration.mode == "manual"
    r.reset_calibration()
    assert not r.calibration.calibrated and r.calibration.template is None and r.calibration.last_good is not None


def test_motion_compensation_follows_the_camera_unless_locked_and_a_turn_starts_again(tmp_path):
    from cardReader.sceneVideo import MotionScene, camera_motion, render
    tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=5 * FRAME, match_dist=20)
    r = Reader(tracker, SeatLayout(3, 1920, 1080), Hud(), tmp_path / "seats.json", tmp_path / "frames", motion=True)
    scene = MotionScene("nudge", "", camera_motion(start=0.1, seconds=0.2, shift=(-30, 20)))
    r.process(render(scene, 0.0), [])
    r.toggle_calibration_lock()
    r.process(render(scene, 0.4), [])
    assert not r.calibration.registered                       # locked: the registration stays
    r.toggle_calibration_lock()
    r.process(render(scene, 0.4), [])
    assert r.calibration.to_reference(1000.0, 500.0) == pytest.approx((1030.0, 480.0), abs=0.5)
    r.turn(1, 1920, 1080)
    assert not r.calibration.registered and r.motion.stats.state == "off"


def test_apply_maps_the_template_into_the_reference_through_the_registration_at_the_pause(tmp_path):
    from cardReader.cardGeometry import Similarity
    r, pose = calibrated_reader(tmp_path)
    moved = Similarity(1.0, 0.0, 30.0, -20.0)                # image -> reference when paused
    r.calibrating.registration = moved
    r.apply_calibration()
    for (x, y), local in zip(pose.seeds(STANDARD_345), STANDARD_345.anchors, strict=True):
        reference = moved.forward(x, y)
        assert r.calibration.perspective.forward(*reference) == pytest.approx(local, abs=1e-6)


def test_process_times_the_registration_the_tracker_and_the_state_updates(tmp_path):
    r = make_reader(tmp_path)
    r.process(np.zeros((H, W, 3), np.uint8), [Detection("KH", 0.9, 100, 100)], 0.0)
    assert set(r.stage_ms) == {"registration", "tracker", "state"} and all(ms >= 0 for ms in r.stage_ms.values())
