import csv
import dataclasses
import errno
import os
import re
import socket
import stat
import struct
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import evaluate as evaluate_module
from cardReader.cards import Detection
from cardReader.gameLog import save_csv
from cardReader.hud import Hud
from cardReader.reader import LOG_HEADER, Reader
from cardReader.seats import SeatLayout
from cardReader.tracker import CardTracker, TrackerConfig
from evaluate import (
    draw_trend,
    games_report,
    main,
    pooled,
    read_expected,
    read_game,
    read_games,
    read_log,
    render_trend,
    report,
    score,
)

FRAME = 1 / TrackerConfig.nominal_fps  # one update() given no time

HEADER = "time,frame,event,order,card,seat,running_count,x,y\n"


def log_file(tmp_path, *events):
    """A read.py --log CSV with one row per (event, order, card, seat, running count)."""
    rows = [f"0.0,{frame},{kind},{order},{card},{seat},{count},0,0"
            for frame, (kind, order, card, seat, count) in enumerate(events, start=1)]
    path = tmp_path / "log.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n")
    return path


def expected_file(tmp_path, text):
    path = tmp_path / "expected.csv"
    path.write_text(text)
    return path


def evaluate(tmp_path, expected_text, *events):
    read, count = read_log(log_file(tmp_path, *events))
    return score(read_expected(expected_file(tmp_path, expected_text)), read, count)


def kinds(result):
    return [(p.kind, p.round, p.order) for p in result.problems]


ROUND_1 = "round,order,card\n1,1,10H\n1,2,6C\n"


def test_perfect_match(tmp_path):
    result = evaluate(tmp_path, ROUND_1,
                      ("placed", 1, "10H", "P1", -1), ("placed", 2, "6C", "P2", 0))
    assert (result.matched, result.correct, result.problems) == (2, 2, [])
    assert (result.count_read, result.count_expected) == (0, 0)


def test_missed_card(tmp_path):
    result = evaluate(tmp_path, ROUND_1, ("placed", 1, "10H", "P1", -1))
    assert kinds(result) == [("missed", 1, 2)]
    assert result.count_read - result.count_expected == -1


def test_extra_card(tmp_path):
    result = evaluate(tmp_path, ROUND_1, ("placed", 1, "10H", "P1", -1), ("placed", 2, "6C", "P2", 0),
                      ("placed", 3, "9D", "P2", 0))
    assert kinds(result) == [("extra", 1, 3)]
    assert result.matched == 2


def test_wrong_suit_and_wrong_rank_are_told_apart(tmp_path):
    result = evaluate(tmp_path, ROUND_1, ("placed", 1, "10D", "P1", -1), ("placed", 2, "9C", "P2", -1))
    assert kinds(result) == [("wrong suit", 1, 1), ("wrong rank", 1, 2)]
    assert (result.matched, result.correct) == (2, 0)


def test_face_down_card_left_down_is_a_wrong_rank(tmp_path):
    result = evaluate(tmp_path, "round,order,card\n1,1,KS\n", ("placed", 1, "BACK", "dealer", 0))
    assert kinds(result) == [("wrong rank", 1, 1)]


def test_rename_fixes_the_name(tmp_path):
    result = evaluate(tmp_path, ROUND_1, ("placed", 1, "10H", "P1", -1), ("placed", 2, "9C", "P2", -1),
                      ("renamed", 2, "6C", "P2", 0), ("hidden", 2, "6C", "P2", 0))
    assert (result.correct, result.problems) == (2, [])


def test_removed_card_is_still_scored_and_its_number_is_not_reused(tmp_path):
    expected = "round,order,card\n1,1,10H\n1,2,6C\n1,3,4D\n"
    result = evaluate(tmp_path, expected, ("placed", 1, "10H", "P1", -1), ("placed", 2, "6C", "P2", 0),
                      ("removed", 1, "10H", "P1", 0), ("placed", 3, "4D", "P1", 1))
    assert (result.cards_read, result.correct, result.problems) == (3, 3, [])


def test_held_and_counted_rows_leave_the_placements_alone(tmp_path):
    expected = "round,order,card\n1,1,KH\n1,2,KH\n"
    result = evaluate(tmp_path, expected, ("placed", 1, "KH", "P1", -1), ("placed", 2, "KH", "P1", -1),
                      ("held", 2, "KH", "P1", -1), ("counted", 2, "KH", "P1", -2))
    assert (result.cards_read, result.correct, result.problems, result.count_read) == (2, 2, [], -2)


def test_multiple_rounds_split_at_round_over(tmp_path):
    expected = "round,order,card\n1,1,10H\n1,2,6C\n2,1,4D\n2,2,AS\n"
    result = evaluate(tmp_path, expected, ("placed", 1, "10H", "P1", -1), ("placed", 2, "6C", "P2", 0),
                      ("round_over", "", "", "", 0),
                      ("placed", 1, "4D", "P1", 1), ("placed", 2, "AS", "P2", 0))
    assert (result.cards_expected, result.cards_read, result.correct) == (4, 4, 4)
    assert (result.count_read, result.count_expected) == (0, 0)


def test_a_reused_number_starts_a_new_round(tmp_path):
    read, _ = read_log(log_file(tmp_path, ("placed", 1, "10H", "P1", -1), ("placed", 1, "4D", "P1", 0)))
    assert {r: [p.card for p in placements.values()] for r, placements in read.items()} == {1: ["10H"], 2: ["4D"]}


def test_a_rescan_scores_the_round_once_with_the_cards_read_again(tmp_path):
    first = [("placed", 1, "10H", "P1", -1), ("placed", 2, "9C", "P2", -1), ("placed", 3, "KS", "dealer", -2)]
    again = [("placed", 1, "10H", "P1", -1), ("placed", 2, "6C", "P2", 0), ("placed", 3, "KS", "dealer", -1)]
    read, count = read_log(log_file(tmp_path, *first, ("rescan", "", "", "", 0), *again,
                                    ("round_over", "", "", "", -1), ("placed", 1, "4D", "P1", 0)))
    assert {r: [p.card for p in placements.values()] for r, placements in read.items()} == {
        1: ["10H", "6C", "KS"], 2: ["4D"]}
    assert count == 0


def test_a_rescan_before_any_card_changes_nothing(tmp_path):
    read, _ = read_log(log_file(tmp_path, ("rescan", "", "", "", 0), ("placed", 1, "10H", "P1", -1)))
    assert {r: [p.card for p in placements.values()] for r, placements in read.items()} == {1: ["10H"]}


def cards_of(read):
    return {r: {order: p.card for order, p in placements.items()} for r, placements in read.items()}


def test_an_undone_card_is_scored_as_never_placed(tmp_path):
    result = evaluate(tmp_path, ROUND_1, ("placed", 1, "10H", "P1", -1), ("placed", 2, "KH", "P2", -2),
                      ("undo", 2, "KH", "P2", -1), ("placed", 3, "6C", "P2", -1))
    assert (result.cards_read, result.correct, result.problems) == (2, 2, [])


def test_a_merged_card_is_scored_as_the_card_it_joined(tmp_path):
    expected = "round,order,card\n1,1,10H\n1,2,6C\n1,3,4D\n"
    result = evaluate(tmp_path, expected, ("placed", 1, "10H", "P1", -1), ("placed", 2, "6H", "P2", 0),
                      ("placed", 3, "6C", "P2", 1), ("merge", 2, "3", "P2", 0), ("placed", 4, "4D", "P1", 1))
    assert (result.cards_read, result.correct, result.problems) == (3, 3, [])


def test_the_numbers_after_an_undone_or_merged_card_close_up(tmp_path):
    read, _ = read_log(log_file(tmp_path, ("placed", 1, "10H", "P1", -1), ("placed", 2, "KH", "P2", -2),
                                ("placed", 3, "6C", "P2", -2), ("merge", 3, "2", "P2", -2),
                                ("renamed", 2, "6C", "P2", 0), ("placed", 4, "9D", "P1", 0),
                                ("undo", 4, "9D", "P1", 0), ("placed", 5, "4D", "P1", 1)))
    assert cards_of(read) == {1: {1: "10H", 2: "6C", 3: "4D"}}


def test_a_round_whose_every_card_was_undone_is_no_round(tmp_path):
    read, _ = read_log(log_file(tmp_path, ("placed", 1, "KH", "P1", -1), ("undo", 1, "KH", "P1", 0),
                                ("round_over", "", "", "", 0), ("placed", 1, "10H", "P1", -1),
                                ("undo", 1, "10H", "P1", 0), ("placed", 2, "4D", "P1", 1),
                                ("rescan", "", "", "", 0), ("placed", 1, "6C", "P2", 1)))
    assert cards_of(read) == {1: {1: "6C"}}


def test_wrong_seat_is_listed_but_not_an_error(tmp_path):
    result = evaluate(tmp_path, "round,order,card,seat\n1,1,10H,P2\n", ("placed", 1, "10H", "P1", -1))
    assert kinds(result) == [("wrong seat", 1, 1)]
    assert result.correct == 1


def test_report_shows_the_counts_and_each_problem(tmp_path):
    result = evaluate(tmp_path, ROUND_1, ("placed", 1, "10D", "P1", -1))
    text = report(result)
    assert "matched: 1 (0 right name, 1 wrong name: 1 wrong suit, 0 wrong rank)" in text
    assert "missed: 1" in text
    assert "running count: read -1, expected +0, difference -1" in text
    assert "round 1 #1: expected 10H, read 10D (wrong suit)" in text
    assert "round 1 #2: 6C missed" in text


@pytest.mark.parametrize("text, message", [
    ("round,card\n1,10H\n", "missing column order"),
    ("round,order,card\n1,x,10H\n", "'x' is not a whole number"),
    ("round,order,card\n1,1,1H\n", "'1H' is not a card name"),
    ("round,order,card\n1,1,10H\n1,1,6C\n", "given twice"),
])
def test_bad_expected_file_is_an_error(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read_expected(expected_file(tmp_path, text))


def test_exit_code_is_non_zero_only_on_input_errors(tmp_path, monkeypatch, capsys):
    log = log_file(tmp_path, ("placed", 1, "9C", "P1", 0))
    good = expected_file(tmp_path, ROUND_1)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--log", str(log), "--expected", str(good)])
    main()                                               # mismatches alone: returns normally
    assert "wrong rank" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--log", str(log), "--expected", str(tmp_path / "nope.csv")])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert "nope.csv" in str(stopped.value.code)         # a message, which exits with status 1


def test_a_log_written_by_the_reader_is_scored(tmp_path):
    path = tmp_path / "log.csv"
    with open(path, "w", newline="") as file:
        log = csv.writer(file)
        log.writerow(LOG_HEADER)
        tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=3 * FRAME, round_end_seconds=5 * FRAME,
                              match_dist=20)
        reader = Reader(tracker, SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json", tmp_path / "frames", log=log)
        frame = np.zeros((360, 640, 3), np.uint8)
        p1, p2 = (reader.layout.seats[i].polygon.mean(axis=0) for i in (1, 2))
        for _ in range(3):
            reader.process(frame, [Detection("10H", 0.9, *map(float, p1)), Detection("6C", 0.9, *map(float, p2))])
        for _ in range(10):
            reader.process(frame, [])                    # swept: round over
        for _ in range(3):
            reader.process(frame, [Detection("10H", 0.9, *map(float, p1))])  # a misread 4D, flagged duplicate
    read, count = read_log(path)
    expected = read_expected(expected_file(tmp_path, "round,order,card,seat\n1,1,10H,P1\n1,2,6C,P2\n2,1,4D,P1\n"))
    result = score(expected, read, count)
    assert kinds(result) == [("wrong rank", 2, 1)]
    assert (result.correct, result.count_read, result.count_expected) == (2, 0, 1)


def test_a_rescan_right_after_r_keeps_the_round_r_ended(tmp_path):
    path = tmp_path / "log.csv"
    with open(path, "w", newline="") as file:
        log = csv.writer(file)
        tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=3 * FRAME, match_dist=20)
        reader = Reader(tracker, SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json", tmp_path / "frames", log=log)
        frame = np.zeros((360, 640, 3), np.uint8)
        for _ in range(3):
            reader.process(frame, [Detection("5H", 0.9, 100, 100)])
        for _ in range(5):
            reader.process(frame, [])                    # swept, before the round ends on its own
        reader.handle_key(ord("r"), frame)               # R logs nothing
        reader.handle_key(ord("x"), frame)               # nothing placed this round yet
        for _ in range(3):
            reader.process(frame, [Detection("6C", 0.9, 300, 100)])
    read, _ = read_log(path)
    assert {r: [p.card for p in placements.values()] for r, placements in read.items()} == {1: ["5H"], 2: ["6C"]}


def test_a_log_with_the_readers_undo_and_merge_rows_is_scored(tmp_path):
    path = tmp_path / "log.csv"
    with open(path, "w", newline="") as file:
        log = csv.writer(file)
        tracker = CardTracker(confirm_seconds=2 * FRAME, drop_seconds=3 * FRAME, match_dist=20, decks=2)
        reader = Reader(tracker, SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json", tmp_path / "frames", log=log)
        frame = np.zeros((360, 640, 3), np.uint8)
        table = [Detection("10H", 0.9, 100, 100), Detection("6C", 0.9, 300, 100)]
        for _ in range(3):
            reader.process(frame, table + [Detection("6C", 0.9, 300, 250)])   # 6C read twice, far apart
        reader.merge_cards("3", "2")
        for _ in range(3):
            reader.process(frame, table + [Detection("KS", 0.9, 500, 250)])   # a phantom KS
        reader.handle_key(ord("u"), frame)
        for _ in range(3):
            reader.process(frame, table + [Detection("4D", 0.9, 100, 250)])
    read, count = read_log(path)
    expected = read_expected(expected_file(tmp_path, "round,order,card\n1,1,10H\n1,2,6C\n1,3,4D\n"))
    result = score(expected, read, count)
    assert (result.correct, result.problems) == (3, [])
    assert (result.count_read, result.count_expected) == (1, 1)


MARK = {"id": 1, "kind": "wrong", "read": "6H", "true": "9H", "order": 4, "seat": "P1", "round": 1, "seconds": 12.0}
STARTED = 1764800000.0   # seconds since the epoch, 2025-12-03 in UTC


def game_summary(**changes):
    """A GameLog.end summary with its figures in the order save_csv writes them. Its real and correct cards
    and its accuracy are worked out from the cards counted and the marks, as GameLog.figures does, unless
    the changes give them."""
    summary = {"counted": 50, "wrong": 1, "double": 0, "phantom": 0, "missed": 1, "real": None, "correct": None,
               "accuracy": None, "running_read": 2, "running_corrected": 1, "count_system": "Hi-Lo", "decks": 1,
               "label": "dim lamp", "model": "model_5", "preprocess": "auto", "seconds": 600.0,
               "started_wall": STARTED, "brightness": 90.0, "rounds": 12, "marks": [MARK], "shoe_rounds": [],
               **changes}
    counted, wrong, double, phantom, missed = (summary[key] for key in ("counted", "wrong", "double", "phantom",
                                                                        "missed"))
    if "real" not in changes:
        summary["real"] = counted - double - phantom + missed
    if "correct" not in changes:
        summary["correct"] = counted - wrong - double - phantom
    if "accuracy" not in changes and summary["real"] > 0:
        summary["accuracy"] = summary["correct"] / summary["real"]
    return summary


def scored(cards, correct):
    """The counts of a game of `cards` real cards with `correct` of them right: the rest marked wrong."""
    return {"counted": cards, "wrong": cards - correct, "double": 0, "phantom": 0, "missed": 0}


def game_csv(folder, name, **changes):
    path = folder / name
    save_csv(game_summary(**changes), path)
    return path


def started_text(seconds):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(seconds))


# A game saved by the first game logger (TASK-038): the file ends straight after the last figure, with no
# blank row and no rounds table.
FIRST_FORMAT_GAME = """id,kind,read,true,order,seat,round,seconds
1,wrong,6H,9H,4,P1,1,12.0

figure,value
counted,50
wrong,1
double,0
phantom,0
missed,1
real,51
correct,49
accuracy,0.9607843137254902
running_read,2
running_corrected,1
count_system,Hi-Lo
decks,1
label,dim lamp
model,model_5
preprocess,auto
seconds,600.0
started_wall,1764800000.0
brightness,90.0
rounds,12
"""


def test_a_game_csv_in_the_first_format_gives_its_figures(tmp_path):
    path = tmp_path / "g.csv"
    path.write_text(FIRST_FORMAT_GAME)
    game = read_game(path)
    assert (game.started, game.label, game.model, game.preprocess, game.decks) == (STARTED, "dim lamp", "model_5",
                                                                                  "auto", 1)
    assert (game.rounds, game.seconds, game.brightness) == (12, 600.0, 90.0)
    assert (game.counted, game.real, game.correct, game.accuracy) == (50, 51, 49, pytest.approx(49 / 51))
    assert (game.wrong, game.double, game.phantom, game.missed) == (1, 0, 0, 1)


def test_the_figures_are_read_with_later_tables_appended_after_them(tmp_path):
    path = game_csv(tmp_path, "g.csv", shoe_rounds=[{"shoe": 1, "round": 1, "running": 2, "true": 2.1, "hands": 3}])
    with open(path, "a", newline="") as file:
        rows = csv.writer(file)
        rows.writerow([])
        rows.writerow(["seat", "hands", "won", "pushed", "lost"])
        rows.writerow(["P1", "3", "2", "0", "1"])
        rows.writerow([])
        rows.writerow(["round", "seat", "tip", "followed"])
        rows.writerow(["1", "P1", "stand", "yes"])
    game = read_game(path)
    assert (game.correct, game.real, game.label) == (49, 51, "dim lamp")


def use_utf8(monkeypatch):
    """Makes save_csv write and evaluate read files as UTF-8, whatever this computer's default encoding,
    keeping the other arguments each gives open (newline, errors): a byte such as 0x81 is never text, and
    a character such as U+2028 can always be saved. Files opened as bytes (the chart) are left alone."""
    opened = open

    def utf8(file, mode="r", *args, **kwargs):
        return opened(file, mode, *args, **(kwargs if "b" in mode else {**kwargs, "encoding": "utf-8"}))

    monkeypatch.setattr("evaluate.open", utf8, raising=False)
    monkeypatch.setattr("cardReader.gameLog.open", utf8, raising=False)


def test_bytes_that_are_not_text_after_the_figures_leave_the_game_in_the_report(tmp_path, monkeypatch, capsys):
    use_utf8(monkeypatch)
    path = game_csv(tmp_path, "g.csv")
    with open(path, "ab") as file:
        file.write(b"\r\nseat,hands,won\r\nP\x811,3,2\r\n")   # 0x81 starts no character in UTF-8
    assert read_game(path).correct == 49
    games_main_charting(monkeypatch, tmp_path)                            # nothing skipped
    assert ["dim", "lamp", "model_5", "1", "51", "49", "96.1%"] in [line.split()[3:10] for line in
                                                                    capsys.readouterr().out.splitlines()]


def test_bytes_that_are_not_text_in_the_marks_or_figures_skip_the_file(tmp_path, monkeypatch):
    use_utf8(monkeypatch)
    for name, before, after in [("figures.csv", b"label,dim lamp", b"label,dim \x81lamp"),
                                ("marks.csv", b"wrong,6H", b"wrong,6\x81H")]:
        path = game_csv(tmp_path / name, name)
        path.write_bytes(path.read_bytes().replace(before, after))
        with pytest.raises(ValueError, match=r"^line \d+: bytes that are not text in the file's encoding$"):
            read_game(path)


def test_a_game_with_no_real_cards_has_no_accuracy_or_brightness(tmp_path):
    game = read_game(game_csv(tmp_path, "g.csv", counted=0, wrong=0, missed=0, brightness=None, marks=[]))
    assert (game.accuracy, game.brightness, game.real) == (None, None, 0)


def test_a_file_without_figures_or_with_a_bad_value_is_skipped_and_the_rest_are_read(tmp_path):
    good = game_csv(tmp_path, "good.csv")
    (tmp_path / "marks-only.csv").write_text("id,kind,read,true,order,seat,round,seconds\n1,wrong,6H,9H,4,P1,1,12.0\n")
    bad = game_csv(tmp_path, "bad.csv")
    bad.write_text(bad.read_text().replace("decks,1", "decks,one"))
    (tmp_path / "short.csv").write_text("id,kind\n\nfigure,value\ncounted,3\n\n")
    games, skipped = read_games(tmp_path)
    assert [game.path for game in games] == [good]
    assert {path.name: reason for path, reason in skipped} == {
        "marks-only.csv": "no figure section",
        "bad.csv": "decks: 'one' is not a whole number",
        "short.csv": "no figure wrong",
    }


def test_a_figure_given_twice_or_a_badly_quoted_row_skips_the_file_and_the_good_game_is_still_reported(
        tmp_path, monkeypatch, capsys):
    game_csv(tmp_path, "good.csv")
    twice = game_csv(tmp_path, "twice.csv", label="given twice")
    twice.write_text(twice.read_text().replace("accuracy,", "accuracy,garbage\r\naccuracy,", 1))
    quoted = game_csv(tmp_path, "quoted.csv", label="dim lamp")
    quoted.write_text(quoted.read_text().replace("label,dim lamp", 'label,"dim" lamp'))
    games, skipped = read_games(tmp_path)
    assert [game.path.name for game in games] == ["good.csv"]
    reasons = {path.name: reason for path, reason in skipped}
    assert reasons["twice.csv"] == "figure accuracy is given twice"
    assert reasons["quoted.csv"].startswith("line ") and "expected after" in reasons["quoted.csv"]
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    out = capsys.readouterr().out
    assert exit_status(stopped) == 1 and "given twice" not in out.split("skipped")[0]
    assert ["dim", "lamp", "1", "51", "49", "96.1%"] in [line.split() for line in out.splitlines()]


@pytest.mark.parametrize("changes, reason", [
    ({"started_wall": "nan"}, "started_wall: 'nan' is not a finite number"),
    ({"started_wall": "inf"}, "started_wall: 'inf' is not a finite number"),
    ({"started_wall": 1e99}, "started_wall: '1e+99' is not a time"),
    ({"seconds": "-inf"}, "seconds: '-inf' is not a finite number"),
    ({"brightness": "nan"}, "brightness: 'nan' is not a finite number"),
    ({"accuracy": "inf"}, "accuracy: 'inf' is not a finite number"),
    ({"accuracy": None}, "accuracy: blank, but the game has 51 real cards"),
    ({"counted": 0, "wrong": 0, "missed": 0, "accuracy": 0.5}, "accuracy: given, but the game has no real card"),
    ({"accuracy": 1e308}, "accuracy: '1e+308' is not correct / real cards, 49 / 51"),
    ({"accuracy": 0.5}, "accuracy: '0.5' is not correct / real cards, 49 / 51"),
    ({"correct": int("9" * 311), "accuracy": 1.0}, "correct: out of range, expected -1000000 to 1000000"),
    ({"real": -2_000_000}, "real: out of range, expected -1000000 to 1000000"),
    ({"counted": 1_000_001}, "counted: out of range, expected 0 to 1000000"),
    ({"wrong": -1}, "wrong: out of range, expected 0 to 1000000"),
    ({"counted": 1, "wrong": 0, "missed": 0, "correct": 2}, "correct: 2 is not counted - wrong - double - phantom (1)"),
    ({"counted": 10, "wrong": 10, "missed": 0, "correct": 10},
     "correct: 10 is not counted - wrong - double - phantom (0)"),
    ({"counted": 10, "wrong": 0, "missed": 0, "real": 12}, "real: 12 is not counted - double - phantom + missed (10)"),
    ({"decks": -1}, "decks: -1 is not 1 to 3"),
    ({"decks": 4}, "decks: 4 is not 1 to 3"),
    ({"rounds": 0}, "rounds: 0 is less than 1"),
    ({"seconds": -5.0}, "seconds: '-5.0' is less than 0"),
    ({"brightness": 300.0}, "brightness: '300.0' is not 0 to 255"),
    ({"brightness": -0.5}, "brightness: '-0.5' is not 0 to 255"),
])
def test_a_figure_that_is_not_finite_or_does_not_fit_the_game_is_a_bad_value(tmp_path, changes, reason):
    with pytest.raises(ValueError) as error:
        read_game(game_csv(tmp_path, "g.csv", **changes))
    assert str(error.value) == reason


def test_a_bad_start_time_skips_its_file_and_the_good_game_is_still_reported_and_charted(tmp_path, monkeypatch,
                                                                                       capsys):
    game_csv(tmp_path, "good.csv")
    game_csv(tmp_path, "far.csv", started_wall=1e99, label="far future")
    game_csv(tmp_path, "nan.csv", started_wall="nan", label="no time")
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    out = capsys.readouterr().out
    assert exit_status(stopped) == 1
    assert "dim lamp" in out and "far future" not in out and "no time" not in out
    assert "skipped far.csv: started_wall: '1e+99' is not a time" in out
    assert "skipped nan.csv: started_wall: 'nan' is not a finite number" in out
    assert_charted(tmp_path)


def test_figures_the_game_logger_can_save_are_read_however_low_the_score(tmp_path):
    game = read_game(game_csv(tmp_path, "g.csv", counted=1, wrong=5, missed=0))
    assert (game.real, game.correct, game.accuracy) == (1, -4, -4.0)
    game = read_game(game_csv(tmp_path, "g.csv", counted=1, wrong=0, double=3, missed=0))
    assert (game.real, game.correct, game.accuracy) == (-2, -2, None)
    game = read_game(game_csv(tmp_path, "g.csv", counted=0, wrong=0, missed=0, rounds=1, seconds=0.0, decks=3,
                              brightness=0.0))
    assert (game.real, game.rounds, game.seconds, game.decks, game.brightness) == (0, 1, 0.0, 3, 0.0)


def test_a_figure_out_of_range_skips_its_file_and_the_good_game_is_still_reported_and_charted(tmp_path, monkeypatch,
                                                                                            capsys):
    game_csv(tmp_path, "good.csv")
    game_csv(tmp_path, "huge.csv", accuracy=1e308, label="huge accuracy")
    game_csv(tmp_path, "long.csv", correct=int("9" * 311), accuracy=1.0, label="long count")
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    out = capsys.readouterr().out
    assert exit_status(stopped) == 1
    assert "dim lamp" in out and "huge accuracy" not in out and "long count" not in out
    assert "skipped huge.csv: accuracy: '1e+308' is not correct / real cards, 49 / 51" in out
    assert "skipped long.csv: correct: out of range, expected -1000000 to 1000000" in out
    assert_charted(tmp_path)


def test_a_score_or_details_the_game_logger_cannot_save_skip_the_file_and_the_good_game_is_still_reported(
        tmp_path, monkeypatch, capsys):
    game_csv(tmp_path, "good.csv", **scored(1, 1), model="model_5")
    game_csv(tmp_path, "over.csv", counted=1, wrong=0, missed=0, correct=2, model="model_5", label="over the top")
    game_csv(tmp_path, "marks.csv", counted=10, wrong=10, missed=0, correct=10, model="model_5", label="all wrong")
    game_csv(tmp_path, "details.csv", decks=-1, rounds=0, seconds=-5.0, brightness=300.0, label="odd details")
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    out = capsys.readouterr().out
    lines = [line.split() for line in out.splitlines()]
    assert exit_status(stopped) == 1
    assert "over the top" not in out and "all wrong" not in out and "odd details" not in out
    assert ["model_5", "1", "1", "1", "100.0%"] in lines
    by_decks = out.split("by decks\n")[1].split("\n\n")[0].splitlines()[1:]   # the rows under its header
    assert [row.split()[0] for row in by_decks] == ["1"]                     # no -1 deck group
    assert "skipped over.csv: correct: 2 is not counted - wrong - double - phantom (1)" in out
    assert "skipped marks.csv: correct: 10 is not counted - wrong - double - phantom (0)" in out
    assert "skipped details.csv: decks: -1 is not 1 to 3" in out
    assert_charted(tmp_path)


def test_games_are_listed_in_time_order_whatever_their_file_names(tmp_path):
    game_csv(tmp_path, "a.csv", started_wall=STARTED + 3600, label="later")
    game_csv(tmp_path, "b.csv", started_wall=STARTED, label="earlier")
    games, skipped = read_games(tmp_path)
    assert [game.label for game in games] == ["earlier", "later"] and skipped == []


def test_pooled_accuracy_by_model_label_and_decks(tmp_path):
    games = [read_game(game_csv(tmp_path, "1.csv", model="model_5", label="dim lamp", decks=1, **scored(50, 45))),
             read_game(game_csv(tmp_path, "2.csv", model="model_5", label="daylight", decks=2, **scored(100, 99))),
             read_game(game_csv(tmp_path, "3.csv", model="model_4", label="dim lamp", decks=1, **scored(50, 40)))]
    assert pooled(games, "model") == [("model_4", 1, 50, 40), ("model_5", 2, 150, 144)]
    assert pooled(games, "label") == [("daylight", 1, 100, 99), ("dim lamp", 2, 100, 85)]
    assert pooled(games, "decks") == [(1, 2, 100, 85), (2, 1, 100, 99)]


def test_a_blank_label_and_a_label_typed_as_the_placeholder_are_kept_apart(tmp_path):
    games = [read_game(game_csv(tmp_path, "1.csv", label="", **scored(1, 1), started_wall=STARTED)),
             read_game(game_csv(tmp_path, "2.csv", label="(no label)", **scored(1, 0), started_wall=STARTED + 60))]
    assert pooled(games, "label") == [("", 1, 1, 1), ("(no label)", 1, 1, 0)]
    groups = [line.split() for line in games_report(games, []).splitlines()]
    assert ["(no", "label)", "1", "1", "1", "100.0%"] in groups
    assert ['"(no', 'label)"', "1", "1", "0", "0.0%"] in groups
    assert ["2", *started_text(STARTED + 60).split(), '"(no', 'label)"'] == groups[2][:5]


def test_a_label_typed_as_the_placeholder_and_one_typed_in_quotes_show_apart(tmp_path):
    games = [read_game(game_csv(tmp_path, "1.csv", label="(no label)", started_wall=STARTED)),
             read_game(game_csv(tmp_path, "2.csv", label='"(no label)"', started_wall=STARTED + 60)),
             read_game(game_csv(tmp_path, "3.csv", label='"quoted" lamp', started_wall=STARTED + 120)),
             read_game(game_csv(tmp_path, "4.csv", label='lamp "a"', started_wall=STARTED + 180))]
    lines = games_report(games, []).splitlines()
    by_label = lines[lines.index("by label") + 2:lines.index("by label") + 6]
    assert [line.split("  ")[0] for line in by_label] == ['"\\"(no label)\\""', '"\\"quoted\\" lamp"', '"(no label)"',
                                                          'lamp "a"']   # sorted by the saved label


def test_the_games_report_has_a_row_per_game_then_the_pooled_tables(tmp_path):
    # 50 counted, 3 wrong, 1 double, 1 phantom, 2 missed: 50 - 1 - 1 + 2 = 50 real, 50 - 3 - 1 - 1 = 45 correct
    games = [read_game(game_csv(tmp_path, "1.csv", model="model_5", label="dim lamp", counted=50, wrong=3, double=1,
                                phantom=1, missed=2, started_wall=STARTED)),
             read_game(game_csv(tmp_path, "2.csv", model="", label="", decks=2, counted=0, wrong=0, missed=0,
                                started_wall=STARTED + 60))]
    text = games_report(games, [(tmp_path / "x.csv", "no figure section")])
    lines = text.splitlines()
    assert lines[0].split() == ["game", "started", "label", "model", "decks", "cards", "correct", "accuracy", "wrong",
                                "double", "phantom", "missed"]
    assert lines[1].split() == ["1", *started_text(STARTED).split(), "dim", "lamp", "model_5", "1", "50", "45",
                                "90.0%", "3", "1", "1", "2"]   # numbered as the chart numbers it
    assert lines[2].split() == ["2", *started_text(STARTED + 60).split(), "(no", "label)", "(no", "model)", "2", "0",
                                "0", "-", "0", "0", "0", "0"]
    assert "by model" in text and "by label" in text and "by decks" in text
    groups = [line.split() for line in lines]
    assert ["model_5", "1", "50", "45", "90.0%"] in groups
    assert ["(no", "model)", "1", "0", "0", "-"] in groups
    assert "skipped x.csv: no figure section" in text


def games_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--games", *args])
    main()


PNG = b"\x89PNG\r\n\x1a\n"
posix_only = pytest.mark.skipif(os.name != "posix", reason="file modes and the umask are POSIX")
# this user's private folder beside trend.png, where the work is done and the replaced chart is kept
PRIVATE = f".trend.png.{os.geteuid() if hasattr(os, 'geteuid') else 0}.d"
REPLACED = "trend.png.replaced-"   # how each chart a save replaced is named, followed by its date and time


def replaced_charts(workspace):
    """The charts kept in the private folder workspace, as the saves that replaced them named them, in the
    order they were kept."""
    def order(path):   # REPLACED, then <date>-<time>, then "-2", "-3", ... when a chart was kept that second
        stamp, _, again = path.name[len(REPLACED):].partition("-")[2].partition("-")
        return path.name[len(REPLACED):len(REPLACED) + 8], stamp, int(again or 1)

    return sorted((path for path in workspace.iterdir() if path.name.startswith(REPLACED)), key=order)
# why the chart is not saved on Windows, where its access cannot be read or set (evaluate.KEEPS_ACCESS)
NOT_KEPT = "the chart is saved only on macOS and Linux, where its access can be kept; the old chart, if any, is kept"


def games_main_charting(monkeypatch, folder):
    """games_main for a folder of good games only: it returns normally where the chart is saved, and on
    Windows stops with exit code 1 and NOT_KEPT, after the report."""
    if evaluate_module.KEEPS_ACCESS:
        games_main(monkeypatch, "--games-dir", str(folder))
        return
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(folder))
    assert str(stopped.value) == f"cannot save {folder / 'trend.png'}: {NOT_KEPT}"


def exit_status(stopped) -> int:
    """The exit status of a caught SystemExit: 1 for a message, as Python gives."""
    code = stopped.value.code
    return 1 if isinstance(code, str) else code


def assert_charted(folder):
    """folder's trend.png is a PNG where the chart is saved; on Windows there is none."""
    chart = folder / "trend.png"
    if evaluate_module.KEEPS_ACCESS:
        assert chart.read_bytes()[:8] == PNG
    else:
        assert not chart.exists()


def assert_rendered(games, path):
    """render_trend saves games' chart at path where the chart is saved; on Windows it refuses."""
    if evaluate_module.KEEPS_ACCESS:
        render_trend(games, path)
    else:
        with pytest.raises(PermissionError, match="only on macOS and Linux"):
            render_trend(games, path)
    assert_charted(path.parent)


def test_games_mode_prints_the_report_and_saves_the_trend_chart(tmp_path, monkeypatch, capsys):
    game_csv(tmp_path, "1.csv")
    game_csv(tmp_path, "2.csv", started_wall=STARTED + 60, model="model_4", label="daylight")
    if evaluate_module.KEEPS_ACCESS:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    else:   # Windows: the report alone (test_where_file_access_cannot_be_kept_no_chart_is_saved_and_an_old_one_stays)
        with pytest.raises(SystemExit):
            games_main(monkeypatch, "--games-dir", str(tmp_path))
    out = capsys.readouterr().out
    assert "dim lamp" in out and "daylight" in out and "by model" in out
    if evaluate_module.KEEPS_ACCESS:
        assert (tmp_path / "trend.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert f"saved {tmp_path / 'trend.png'}" in out


def test_games_mode_with_no_game_csvs_says_so_and_saves_no_chart(tmp_path, monkeypatch, capsys):
    (tmp_path / "notes.txt").write_text("not a game")
    games_main(monkeypatch, "--games-dir", str(tmp_path))                 # returns normally: exit code 0
    assert f"no game CSVs found in {tmp_path}" in capsys.readouterr().out
    assert not (tmp_path / "trend.png").exists()
    games_main(monkeypatch, "--games-dir", str(tmp_path / "missing"))     # a folder not made yet: no games either
    assert "no game CSVs found" in capsys.readouterr().out


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are POSIX")
def test_a_named_pipe_named_like_a_game_csv_is_skipped_unread_and_the_games_are_still_reported(tmp_path):
    game_csv(tmp_path, "good.csv")
    os.mkfifo(tmp_path / "pipe.csv")   # nothing ever writes to it: reading it would wait for ever
    # in a process of its own with a deadline, so a scan that waits on the pipe fails here instead of hanging
    scan = ("import sys; from pathlib import Path; from evaluate import read_games; "
            "games, skipped = read_games(Path(sys.argv[1])); "
            "print([game.path.name for game in games], [(path.name, reason) for path, reason in skipped])")
    done = subprocess.run([sys.executable, "-c", scan, str(tmp_path)], cwd=Path(__file__).resolve().parent.parent,
                          capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stdout) == (0, "['good.csv'] [('pipe.csv', 'not a regular file')]\n"), done.stderr


def test_a_skipped_file_is_reported_on_one_line_with_its_name_and_reason_escaped(tmp_path):
    game_csv(tmp_path, "good.csv")
    twice = game_csv(tmp_path, "twice.csv")
    twice.write_bytes(twice.read_bytes().replace(b"label,dim lamp",
                                                 b'"x\r\ny",1\r\n"x\r\ny",2\r\nlabel,dim lamp'))
    if os.name == "posix":
        (tmp_path / "odd\nname.csv").write_text("a,b\n")
    games, skipped = read_games(tmp_path)
    lines = games_report(games, skipped).splitlines()
    skips = [line for line in lines if line.startswith("skipped ")]
    assert len(skips) == len(skipped) and lines[-len(skips):] == skips   # one line each, nothing between
    assert "skipped twice.csv: figure x\\r\\ny is given twice" in skips
    if os.name == "posix":
        assert "skipped odd\\nname.csv: no figure section" in skips


def test_a_game_saved_under_the_bare_name_dot_csv_is_read(tmp_path):
    game_csv(tmp_path, ".csv")                                             # its name matches *.csv; it has no suffix
    games, skipped = read_games(tmp_path)
    assert [game.path.name for game in games] == [".csv"] and skipped == []


def test_a_folder_named_like_a_game_csv_is_no_game(tmp_path, monkeypatch, capsys):
    (tmp_path / "archive.csv").mkdir()
    games_main(monkeypatch, "--games-dir", str(tmp_path))                 # returns normally: exit code 0
    assert capsys.readouterr().out == f"no game CSVs found in {tmp_path}\n"
    assert not (tmp_path / "trend.png").exists()


@pytest.mark.parametrize("target", ["outside log", "missing log"])
def test_a_link_among_the_game_csvs_is_skipped_and_never_followed(tmp_path, monkeypatch, capsys, target):
    folder = tmp_path / "games"
    game_csv(folder, "1.csv", label="dim lamp", started_wall=STARTED)
    outside = tmp_path / "private"
    outside.mkdir()
    log = outside / "secret.csv"   # a log readable only by whoever runs the report, outside the games folder
    if target == "outside log":
        game_csv(outside, "secret.csv", label="secret label", model="secret model", started_wall=STARTED + 60)
    try:
        (folder / "2.csv").symlink_to(log)
    except OSError as error:
        pytest.skip(f"this system makes no symbolic link: {error}")
    drawn = []
    monkeypatch.setattr(evaluate_module, "_trend_png", lambda games: drawn.append(games) or PNG)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(folder))
    out = capsys.readouterr().out
    assert stopped.value.code == 1 or str(stopped.value).endswith(NOT_KEPT)   # Windows saves no chart
    assert "dim lamp" in out and "secret" not in out
    assert "skipped 2.csv: a link; only files in the games folder itself are read" in out
    assert [[game.label for game in games] for games in drawn] == ([["dim lamp"]] if evaluate_module.KEEPS_ACCESS
                                                                   else [])


def normalizing_refused(monkeypatch):
    """_final_path as on a Windows network share whose folders above cannot be queried: a normalized final
    path is refused (PermissionError), and only the path as opened can be had."""
    final_path = evaluate_module._final_path

    def as_opened_only(descriptor, opened=False):
        if not opened:
            raise PermissionError(errno.EACCES, "Access is denied")
        return final_path(descriptor, opened)

    monkeypatch.setattr(evaluate_module, "_final_path", as_opened_only)


FINAL_PATHS = pytest.mark.parametrize("paths", ["normalized", "as opened, normalizing refused"])


@FINAL_PATHS
def test_the_scan_by_path_reads_every_game_in_the_folder(tmp_path, monkeypatch, paths):
    """The ordinary report by path (Windows), however the final paths can be had."""
    folder = tmp_path / "games"
    game_csv(folder, "1.csv", label="dim lamp", started_wall=STARTED)
    game_csv(folder, "2.csv", label="daylight", started_wall=STARTED + 60)
    monkeypatch.setattr(evaluate_module, "KEEPS_ACCESS", False)   # the scan by path, as on Windows
    if paths != "normalized":
        normalizing_refused(monkeypatch)
    games, skipped = read_games(folder)
    assert [game.label for game in games] == ["dim lamp", "daylight"] and skipped == []


@FINAL_PATHS
@pytest.mark.parametrize("replaced", ["the name, by a link to an outside log", "the folder, by a link elsewhere",
                                      "the folder, by a link elsewhere, put back before the check"])
def test_the_scan_by_path_skips_what_is_replaced_between_its_look_and_its_open(tmp_path, monkeypatch, replaced,
                                                                               paths):
    """The scan Windows makes (by path) reads a file only if it really lies in the games folder it holds,
    and refuses it before any of its rows is parsed, however the final paths can be had. Runs on Windows
    too, with the right to make symbolic links (Developer Mode): there the held folder cannot be moved at
    all, so a swap of it must be refused and both games are read from it; elsewhere the swap takes place
    and the check refuses the file."""
    if paths != "normalized":
        normalizing_refused(monkeypatch)
    folder = tmp_path / "games"
    game_csv(folder, "1.csv", label="dim lamp", started_wall=STARTED)
    game_csv(folder, "2.csv", label="daylight", started_wall=STARTED + 60)
    outside = tmp_path / "private"   # logs only whoever runs the report may read, outside the games folder
    game_csv(outside, "2.csv", label="secret label", started_wall=STARTED + 120)
    try:
        (tmp_path / "probe link").symlink_to(outside)
    except OSError as error:
        pytest.skip(f"this system makes no symbolic link: {error}")
    monkeypatch.setattr(evaluate_module, "KEEPS_ACCESS", False)   # the scan by path, as on Windows
    opened, looked = os.open, os.lstat
    done = []

    def link_put_at_the_name(path, *args, **kwargs):   # after 2.csv was looked at, before it is opened
        if str(path).endswith("2.csv") and not done:
            done.append(path)
            (tmp_path / "link").symlink_to(outside / "2.csv")
            os.replace(tmp_path / "link", path)
        return opened(path, *args, **kwargs)

    def folder_swapped(path, *args, **kwargs):   # as 2.csv is looked at, its folder leads elsewhere
        if str(path).endswith("2.csv") and not done:
            done.append(path)
            try:
                folder.rename(tmp_path / "moved")
            except PermissionError:   # Windows: the scan holds the folder, which cannot be moved meanwhile
                refused.append(path)
            else:
                folder.symlink_to(outside, target_is_directory=True)
        return looked(path, *args, **kwargs)

    def folder_put_back(path, *args, **kwargs):   # once 2.csv is opened, before it is checked
        descriptor = opened(path, *args, **kwargs)
        if str(path).endswith("2.csv") and done and not refused and not put_back:
            put_back.append(path)
            folder.unlink()
            (tmp_path / "moved").rename(folder)
        return descriptor

    refused, put_back, parsed = [], [], []
    if replaced.startswith("the name"):
        monkeypatch.setattr(os, "open", link_put_at_the_name)
    else:
        monkeypatch.setattr(os, "lstat", folder_swapped)
    if replaced.endswith("put back before the check"):
        monkeypatch.setattr(os, "open", folder_put_back)
    text_row = evaluate_module._text_row
    monkeypatch.setattr(evaluate_module, "_text_row", lambda row, line: parsed.append(row) or text_row(row, line))
    games, skipped = read_games(folder)
    assert done
    assert not any("secret" in value for row in parsed for value in row)   # refused before a row was parsed
    # Windows holds the folder so that it cannot be moved: the swap must be refused there, and only there
    assert bool(refused) == (os.name == "nt" and replaced.startswith("the folder"))
    if refused:   # nothing was swapped, so both games are read, from the games folder
        assert [game.label for game in games] == ["dim lamp", "daylight"] and skipped == []
        return
    assert bool(put_back) == replaced.endswith("put back before the check")
    if put_back:
        assert sorted(path.name for path in folder.iterdir()) == ["1.csv", "2.csv"]   # the path leads home again
    assert [game.label for game in games] == ["dim lamp"]
    assert skipped == [(folder / "2.csv", "it was replaced as it was opened; only files in the games folder itself "
                                          "are read")]


@pytest.mark.skipif(os.name != "nt", reason="the games folder is held against a move only on Windows")
def test_the_games_folder_held_for_the_scan_by_path_cannot_be_moved_or_removed(tmp_path):
    folder = tmp_path / "games"
    game_csv(folder, "1.csv")
    with evaluate_module._held_folder(folder):
        with pytest.raises(PermissionError):
            folder.rename(tmp_path / "moved")
        (folder / "1.csv").unlink()   # its files may still change meanwhile
        with pytest.raises(PermissionError):
            folder.rmdir()
        game_csv(folder, "2.csv")   # and games are still saved into it
    folder.rename(tmp_path / "moved")   # let go once the scan is done


@pytest.mark.parametrize("seen", ["as it is", "in another case"])
def test_the_scan_by_path_checks_the_folder_a_file_lies_in_without_folding_case(tmp_path, monkeypatch, seen):
    """On a case-sensitive folder, games and Games are two folders: a file whose final path lies in a
    folder named like the held one but for case is refused, before any row is read."""
    folder = tmp_path / "games"
    game = game_csv(folder, "1.csv")
    final_path = evaluate_module._final_path
    with evaluate_module._held_folder(folder) as held:
        descriptor = os.open(game, os.O_RDONLY)
        try:
            def as_seen(opened):   # the file's own final path, its folder's name in another case
                path = final_path(opened)
                if opened != descriptor or seen == "as it is":
                    return path
                return os.path.join(os.path.dirname(os.path.dirname(path)), "GAMES", os.path.basename(path))

            monkeypatch.setattr(evaluate_module, "_final_path", as_seen)
            if seen == "as it is":
                evaluate_module._check_opened(descriptor, os.lstat(game), held)
            else:
                with pytest.raises(ValueError, match="it was replaced as it was opened"):
                    evaluate_module._check_opened(descriptor, os.lstat(game), held)
        finally:
            os.close(descriptor)


def test_the_scan_by_path_checks_the_folder_at_the_held_folders_path_is_the_held_folder(tmp_path, monkeypatch):
    """Should the held folder's path, as read, name another folder by the time it is looked at (the held
    folder having moved between the two), a file in that other folder is refused by the folders' identity."""
    folder, outside = tmp_path / "games", tmp_path / "private"
    folder.mkdir()
    secret = game_csv(outside, "1.csv", label="secret label")
    final_path = evaluate_module._final_path
    with evaluate_module._held_folder(folder) as held:
        descriptor = os.open(secret, os.O_RDONLY)
        try:   # the held folder's path read as the other folder's
            monkeypatch.setattr(evaluate_module, "_final_path",
                                lambda opened: os.path.dirname(final_path(descriptor)) if opened == held
                                else final_path(opened))
            with pytest.raises(ValueError, match="it was replaced as it was opened"):
                evaluate_module._check_opened(descriptor, os.lstat(secret), held)
        finally:
            os.close(descriptor)


def test_a_game_csv_that_cannot_be_opened_is_still_listed_as_skipped(tmp_path, monkeypatch):
    game_csv(tmp_path, "good.csv")
    game_csv(tmp_path, "locked.csv")
    opened = open
    refused = []

    def refuse(path, *args, **kwargs):
        if str(path).endswith("locked.csv"):
            refused.append(PermissionError(13, "Permission denied", str(path)))
            raise refused[-1]
        return opened(path, *args, **kwargs)

    is_dir = Path.is_dir

    def refuse_stat(path):   # as Python 3.12 does in a folder that can be listed but not entered
        if path.name == "locked.csv":
            raise PermissionError(13, "Permission denied", str(path))
        return is_dir(path)

    monkeypatch.setattr("builtins.open", refuse)
    monkeypatch.setattr(Path, "is_dir", refuse_stat)
    games, skipped = read_games(tmp_path)
    assert [game.path.name for game in games] == ["good.csv"]
    [error] = refused
    assert (error.errno, Path(error.filename).name) == (13, "locked.csv")
    assert [(path.name, reason) for path, reason in skipped] == [("locked.csv", str(error))]


def test_games_mode_exits_with_1_when_the_games_folder_is_a_file(tmp_path, monkeypatch):
    game = game_csv(tmp_path, "g.csv")
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(game))
    assert str(stopped.value.code).startswith(f"cannot read the games folder {game}: ")


def refusing(folder):
    """A stand-in that raises PermissionError for folder, as a folder that refuses access does, and the
    list of the errors it raised."""
    refused = []

    def refuse(*args, **kwargs):
        refused.append(PermissionError(13, "Permission denied", str(folder)))
        raise refused[-1]

    return refuse, refused


def test_games_mode_exits_with_1_when_the_games_folder_cannot_be_listed(tmp_path, monkeypatch):
    game_csv(tmp_path, "g.csv")
    refuse, refused = refusing(tmp_path)
    listed = os.listdir
    monkeypatch.setattr(Path, "iterdir", refuse)   # read by path (Windows)
    monkeypatch.setattr(os, "listdir", lambda where=".": refuse() if isinstance(where, int) else listed(where))
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    [error] = refused
    assert (error.errno, error.filename) == (13, str(tmp_path))
    assert str(stopped.value.code) == f"cannot read the games folder {tmp_path}: {error}"
    assert not (tmp_path / "trend.png").exists()


def test_games_mode_exits_with_1_when_the_games_folder_lies_in_a_folder_it_cannot_enter(tmp_path, monkeypatch):
    folder = tmp_path / "locked" / "games"
    game_csv(folder, "g.csv")
    refuse, refused = refusing(folder)
    opened = os.open

    def refuse_open(path, flags, *args, **kwargs):   # opening a folder inside a locked one (macOS, Linux)
        if str(path) == str(folder):
            refuse()
        return opened(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", refuse_open)
    monkeypatch.setattr(Path, "exists", lambda path: False)   # as Python 3.14 answers when the parent is locked
    monkeypatch.setattr(Path, "iterdir", refuse)   # listing it by path (Windows)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(folder))
    [error] = refused
    assert (error.errno, error.filename) == (13, str(folder))
    assert str(stopped.value.code) == f"cannot read the games folder {folder}: {error}"


def text_boxes(figure, texts):
    renderer = figure.canvas.get_renderer()
    return [text.get_window_extent(renderer) for text in texts if text.get_text()]


def overlapping(boxes):
    return [(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:] if a.overlaps(b)]


def test_the_trend_chart_numbers_its_games_and_keys_each_number_to_its_label_without_overlap(tmp_path):
    labels = [f"lamp {number:02d} " + "x" * 32 for number in range(1, 21)]   # 40 characters, the page's limit
    games = [read_game(game_csv(tmp_path, f"{number}.csv", label=label, **scored(10, 9),
                                started_wall=STARTED + 60 * number))
             for number, label in enumerate(labels, start=1)]
    figure = draw_trend(games)
    figure.canvas.draw()
    axes = figure.axes[0]
    assert [tick.get_text() for tick in axes.get_xticklabels()] == [str(number) for number in range(1, 21)]
    key = [text for text in figure.texts if text.get_text().lstrip()[:2].strip().isdigit()]
    assert [text.get_text().split()[0] for text in key] == [str(number) for number in range(1, 21)]
    assert all(label in text.get_text() for label, text in zip(labels, key, strict=True))
    assert started_text(STARTED + 60) in key[0].get_text()
    assert overlapping(text_boxes(figure, key)) == []
    assert overlapping(text_boxes(figure, axes.get_xticklabels())) == []
    close_chart(figure)


def test_quoted_labels_within_the_page_limit_keep_their_endings_in_the_key(tmp_path):
    labels = ['"' + "x" * 32 + "near A", '"' + "x" * 32 + "near B"]   # 39 characters, shown quoted and escaped
    for number, label in enumerate(labels):
        game_csv(tmp_path, f"{number}.csv", label=label, started_wall=STARTED + 60 * number)
    games, _ = read_games(tmp_path)
    figure = draw_trend(games)
    figure.canvas.draw()
    key = [text.get_text() for text in figure.texts if text.get_text().lstrip()[:1].isdigit()]
    assert [line.endswith(ending) for line, ending in zip(key, ['near A"', 'near B"'], strict=True)] == [True, True]
    assert '"\\"' + "x" * 32 + 'near A"' in key[0]
    close_chart(figure)


def key_entries(figure):
    """The key's entries in game order, each as the text artists of its lines."""
    entries = {}
    for text in figure.texts:
        gid = text.get_gid() or ""
        if gid.startswith("key "):
            entries.setdefault(int(gid.removeprefix("key ")), []).append(text)
    return [entries[number] for number in sorted(entries)]


def key_label(lines):
    """The label an entry of the key shows, rebuilt from its lines: each starts after the number and start
    time, or after an indent of the same width."""
    width = len(f"{1:>3}  {started_text(STARTED)}  ")
    return "".join(line.get_text()[width:] for line in lines)


def charted_labels(tmp_path, labels):
    """draw_trend's figure, drawn, of one game per label in the order given."""
    for number, label in enumerate(labels):
        game_csv(tmp_path, f"{number}.csv", label=label, started_wall=STARTED + 60 * number)
    games, _ = read_games(tmp_path)
    figure = draw_trend(games)
    figure.canvas.draw()
    return figure


def inside_the_figure(figure, texts):
    edge = figure.bbox
    return all(edge.x0 <= box.x0 and box.x1 <= edge.x1 and edge.y0 <= box.y0 and box.y1 <= edge.y1
               for box in text_boxes(figure, texts))


def test_labels_whose_escapes_outgrow_a_key_column_wrap_and_keep_their_endings(tmp_path):
    labels = ['"' + "\\" * 16 + "x" * 16 + "lamp A", '"' + "\\" * 16 + "x" * 16 + "lamp B"]   # 39 characters
    figure = charted_labels(tmp_path, labels)
    entries = key_entries(figure)
    assert [key_label(lines) for lines in entries] == ['"\\"' + "\\\\" * 16 + "x" * 16 + 'lamp A"',
                                                       '"\\"' + "\\\\" * 16 + "x" * 16 + 'lamp B"']
    assert [len(lines) for lines in entries] == [2, 2]                    # 58 characters shown: two lines each
    assert [lines[-1].get_text()[-4:] for lines in entries] == ['p A"', 'p B"']   # the endings stay told apart
    key = [line for lines in entries for line in lines]
    assert overlapping(text_boxes(figure, key)) == []
    assert inside_the_figure(figure, key)
    close_chart(figure)


def test_a_label_of_escapes_only_wraps_whole_escapes_and_pushes_the_next_entry_down(tmp_path, monkeypatch):
    use_utf8(monkeypatch)
    labels = ["\u2028" * 40, "lamp", "bulb"]   # the first shows as 242 characters; the third starts column two
    figure = charted_labels(tmp_path, labels)
    entries = key_entries(figure)
    assert [key_label(lines) for lines in entries] == ['"' + "\\u2028" * 40 + '"', "lamp", "bulb"]
    assert len(entries[0]) > 1 and [len(lines) for lines in entries[1:]] == [1, 1]
    assert all(line.get_text().rstrip('"').endswith("\\u2028") for line in entries[0])   # no escape is split
    key = [line for lines in entries for line in lines]
    assert overlapping(text_boxes(figure, key)) == []
    assert inside_the_figure(figure, key)
    close_chart(figure)


def drawn_by_their_fonts(lines):
    """Whether the font that draws each text holds a glyph for every character of it."""
    from matplotlib.font_manager import findfont
    from matplotlib.ft2font import FT2Font

    glyphs = {}
    for line in lines:
        font = findfont(line.get_fontproperties())
        glyphs.setdefault(font, FT2Font(font).get_charmap())
        if not all(ord(char) in glyphs[font] for char in line.get_text()):
            return False
    return True


def test_labels_in_characters_the_key_font_lacks_show_as_escapes_that_fit_their_columns(tmp_path, monkeypatch):
    use_utf8(monkeypatch)
    labels = ["暖色灯" * 12 + " A", "暖色灯" * 12 + " B", "lamp \U0001f600"]   # 38 characters, accepted by the page
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)                        # matplotlib warns of a missing glyph
        figure = charted_labels(tmp_path, labels)
    entries = key_entries(figure)
    escaped = "".join(f"\\u{ord(char):04x}" for char in "暖色灯") * 12
    assert [key_label(lines) for lines in entries] == [f'"{escaped} A"', f'"{escaped} B"', '"lamp \\U0001f600"']
    key = [line for lines in entries for line in lines]
    assert drawn_by_their_fonts(key)
    assert overlapping(text_boxes(figure, key)) == []
    assert inside_the_figure(figure, key)
    close_chart(figure)


@posix_only
@pytest.mark.parametrize("link", ["symbolic", "hard"])
def test_saving_the_trend_chart_replaces_a_link_at_its_path_and_leaves_the_linked_game_alone(tmp_path, monkeypatch,
                                                                                             link):
    game = game_csv(tmp_path, "1.csv")
    saved = game.read_bytes()
    try:
        (os.symlink if link == "symbolic" else os.link)(game, tmp_path / "trend.png")
    except OSError as error:
        pytest.skip(f"this file system makes no {link} link: {error}")
    games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert game.read_bytes() == saved
    chart = tmp_path / "trend.png"
    assert not chart.is_symlink() and chart.read_bytes().startswith(b"\x89PNG")
    assert sorted(path.name for path in tmp_path.iterdir()) == [PRIVATE, "1.csv", "trend.png"]
    [replaced] = replaced_charts(tmp_path / PRIVATE)   # the link itself, kept as the replaced chart
    assert replaced.is_symlink() if link == "symbolic" else replaced.stat().st_ino == game.stat().st_ino


@posix_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("entry", ["folder", "named pipe", "socket"])
def test_a_folder_pipe_or_socket_at_the_charts_name_is_left_in_place(tmp_path, monkeypatch, entry):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    reason = (f"[Errno {errno.EISDIR}] a folder is there" if entry == "folder"
              else f"[Errno {errno.EEXIST}] a socket, pipe or device is there")
    listening = None
    if entry == "folder":
        chart.mkdir()
    elif entry == "named pipe":
        os.mkfifo(chart)
    else:   # bound by its short name, as a socket's path has a length limit
        monkeypatch.chdir(tmp_path)
        listening = socket.socket(socket.AF_UNIX)
        try:
            listening.bind("trend.png")
        except OSError as error:   # such as a sandbox that lets no socket be bound
            listening.close()
            pytest.skip(f"no socket can be bound here: {error}")
    try:
        before = chart.lstat()
        with pytest.raises(SystemExit) as stopped:
            games_main(monkeypatch, "--games-dir", str(tmp_path))
        assert str(stopped.value) == (f"cannot save {chart}: cannot find the access the new chart should get "
                                      f"({reason}: '{chart}'); the old chart is kept")
        after = chart.lstat()
        assert (after.st_ino, stat.S_IFMT(after.st_mode)) == (before.st_ino, stat.S_IFMT(before.st_mode))
        assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]
    finally:
        if listening is not None:
            listening.close()


@posix_only
def test_a_chart_that_cannot_be_put_in_place_leaves_the_old_one_and_no_partial_file(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    (tmp_path / "trend.png").write_bytes(b"old chart")

    def refuse(source, source_name, target, target_name, how):
        raise PermissionError(13, "Permission denied", target_name)

    monkeypatch.setattr(evaluate_module, "_rename", refuse)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value) == f"cannot save {tmp_path / 'trend.png'}: [Errno 13] Permission denied: 'trend.png'"
    assert (tmp_path / "trend.png").read_bytes() == b"old chart"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


@pytest.fixture
def umask_022():
    """The process umask set to 0o022, the usual one, for the test; the one before is put back after."""
    previous = os.umask(0o022)
    yield
    os.umask(previous)



@posix_only
@pytest.mark.usefixtures("umask_022")
def test_a_chart_readable_only_by_its_owner_stays_so_when_replaced(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")
    chart.chmod(0o600)
    games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert chart.read_bytes().startswith(b"\x89PNG")
    assert chart.stat().st_mode & 0o777 == 0o600


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_a_new_chart_is_private_while_written_and_takes_the_usual_mode_after(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    modes = []
    synced = os.fsync

    def record(descriptor):   # called once the chart is written, before it is put in place
        modes.append(os.fstat(descriptor).st_mode & 0o777)
        synced(descriptor)

    monkeypatch.setattr(os, "fsync", record)
    games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert modes == [0o600]
    assert (tmp_path / "trend.png").stat().st_mode & 0o777 == 0o644


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_a_link_at_the_charts_path_gives_the_chart_the_usual_mode_not_its_targets(tmp_path, monkeypatch):
    game = game_csv(tmp_path, "1.csv")
    game.chmod(0o640)
    (tmp_path / "trend.png").symlink_to(game)
    games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert (tmp_path / "trend.png").lstat().st_mode & 0o777 == 0o644
    assert game.stat().st_mode & 0o777 == 0o640


def another_group(folder):
    """A group of this user other than the one a new file in folder is given, or None when it has one."""
    probe = folder / "probe"
    probe.touch()
    given = probe.stat().st_gid
    probe.unlink()
    return next((group for group in os.getgroups() if group != given), None)


def group_readable_chart(folder):
    """A game and an old chart, mode 0640, in a group of this user that a new file in folder is not given."""
    group = another_group(folder)
    if group is None:
        pytest.skip("this user is in one group only")
    game_csv(folder, "1.csv")
    chart = folder / "trend.png"
    chart.write_bytes(b"old chart")
    os.chown(chart, -1, group)
    chart.chmod(0o640)
    return chart, group


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_a_group_readable_chart_keeps_its_group_when_replaced(tmp_path, monkeypatch):
    chart, group = group_readable_chart(tmp_path)
    games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert chart.read_bytes().startswith(b"\x89PNG")
    assert (chart.stat().st_gid, chart.stat().st_mode & 0o777) == (group, 0o640)


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_a_group_readable_chart_whose_group_cannot_be_kept_is_left_in_place(tmp_path, monkeypatch):
    chart, group = group_readable_chart(tmp_path)

    def refuse(descriptor, user, group):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "fchown", refuse)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value).startswith(f"cannot save {chart}: ")
    assert str(stopped.value).endswith(f"group {group}, which may read it; the old chart is kept")
    assert chart.read_bytes() == b"old chart"
    assert (chart.stat().st_gid, chart.stat().st_mode & 0o777) == (group, 0o640)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


macos_only = pytest.mark.skipif(sys.platform != "darwin", reason="these access control lists are macOS's")


def add_access_entry(path, entry):
    """Add an access control entry, such as "user:nobody deny read", to path (macOS chmod +a)."""
    subprocess.run(["chmod", "+a", entry, str(path)], check=True)


def access_entries(path):
    """path's access control entries as macOS ls -led lists them, each without its number."""
    listing = subprocess.run(["ls", "-led", str(path)], capture_output=True, text=True, check=True).stdout
    return [line.split(": ", 1)[1] for line in listing.splitlines()[1:]]


@macos_only
@pytest.mark.usefixtures("umask_022")
def test_a_charts_own_access_entries_carry_over_when_it_is_replaced(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")
    add_access_entry(chart, "user:nobody deny read")   # a restriction of this file alone, past its mode 0644
    games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert chart.read_bytes().startswith(b"\x89PNG")
    assert access_entries(chart) == ["user:nobody deny read"]
    assert chart.stat().st_mode & 0o777 == 0o644


def sharing_folder(tmp_path):
    """A folder that gives every new file in it an entry letting everyone read it."""
    folder = tmp_path / "games"
    folder.mkdir()
    add_access_entry(folder, "group:everyone allow read,file_inherit")
    return folder


@macos_only
@pytest.mark.usefixtures("umask_022")
def test_a_new_chart_is_private_from_its_creation_even_where_new_files_are_shared(tmp_path, monkeypatch):
    folder = sharing_folder(tmp_path)
    game_csv(folder, "1.csv")
    created = []
    opened = os.open

    def record(path, flags, *args, **kwargs):   # the chart file, as it is made, before anything is written
        descriptor = opened(path, flags, *args, **kwargs)
        if flags & os.O_CREAT and Path(path).name.startswith("trend.png."):
            staging = folder / PRIVATE
            made_in = os.fstat(kwargs["dir_fd"])   # it is made relative to the private folder, as checked
            created.append(((made_in.st_dev, made_in.st_ino) == (staging.stat().st_dev, staging.stat().st_ino),
                            access_entries(staging / path), access_entries(staging), made_in.st_mode & 0o777))
        return descriptor

    monkeypatch.setattr(os, "open", record)
    games_main(monkeypatch, "--games-dir", str(folder))
    # made in a folder of its own that nobody else may enter, with no entry of the games folder's on either
    assert created == [(True, [], [], 0o700)]
    assert access_entries(folder / "trend.png") == ["group:everyone inherited allow read"]   # as any new file
    assert sorted(path.name for path in folder.iterdir()) == ["1.csv", "trend.png"]


@macos_only
@pytest.mark.usefixtures("umask_022")
def test_a_chart_with_no_access_entries_is_replaced_by_one_with_none_where_new_files_are_shared(tmp_path,
                                                                                               monkeypatch):
    folder = tmp_path / "games"
    folder.mkdir()
    game_csv(folder, "1.csv")
    chart = folder / "trend.png"
    chart.write_bytes(b"old chart")
    chart.chmod(0o600)
    add_access_entry(folder, "group:everyone allow read,file_inherit")   # after the old chart was made
    games_main(monkeypatch, "--games-dir", str(folder))
    assert chart.read_bytes().startswith(b"\x89PNG")
    assert (access_entries(chart), chart.stat().st_mode & 0o777) == ([], 0o600)


@macos_only
@pytest.mark.usefixtures("umask_022")
def test_a_first_chart_gets_the_access_of_an_ordinary_new_file_where_the_folder_restricts_it(tmp_path, monkeypatch):
    folder = tmp_path / "games"
    folder.mkdir()
    add_access_entry(folder, "user:nobody deny read,file_inherit,only_inherit")   # for each new file, not the folder
    game_csv(folder, "1.csv")
    ordinary = folder / "ordinary.png"
    ordinary.touch()
    games_main(monkeypatch, "--games-dir", str(folder))
    chart = folder / "trend.png"
    assert access_entries(chart) == access_entries(ordinary) == ["user:nobody inherited deny read"]
    assert chart.stat().st_mode & 0o777 == ordinary.stat().st_mode & 0o777


NOBODY = 65534   # the user and group nobody on Linux
# Linux POSIX access control entries as (tag, permission bits, id): tags 1 owner, 2 named user, 4 owning group,
# 8 named group, 0x10 mask, 0x20 others; None for the id of an entry that names nobody
NOBODY_READS = [(0x01, 6, None), (0x02, 4, NOBODY), (0x04, 4, None), (0x10, 4, None), (0x20, 0, None)]
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="these access control lists are Linux's")


def linux_access_list(entries):
    """entries as the Linux kernel takes them in a POSIX access control list attribute: version 2, then
    each entry's tag, permission bits and id, little-endian."""
    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", tag, bits, 0xFFFFFFFF if named is None else named)
                                           for tag, bits, named in entries)


def set_linux_access_list(path, attribute, entries):
    """Give path the list entries in attribute ("system.posix_acl_access", or "_default" for a folder's
    list for new files), or skip the test where its file system keeps none."""
    try:
        os.setxattr(path, attribute, linux_access_list(entries))
    except OSError as error:
        pytest.skip(f"this file system keeps no access control lists: {error}")


def named_entries(path):
    """The entries of path's own access control list that name a user or group: macOS ls -led lines, or
    Linux (tag, permission bits, id) entries."""
    if sys.platform == "darwin":
        return access_entries(path)
    try:
        listed = os.getxattr(path, "system.posix_acl_access")
    except OSError:
        return []
    entries = [struct.unpack_from("<HHI", listed, offset) for offset in range(4, len(listed), 8)]
    return [entry for entry in entries if entry[0] in (0x02, 0x08)]


def give_nobody_an_entry(path):
    """An entry of path's own that names the user nobody: a macOS one that keeps nobody from reading it,
    or a Linux one that lets nobody read it. path's mode is 0640 after."""
    if sys.platform == "darwin":
        add_access_entry(path, "user:nobody deny read")
        path.chmod(0o640)
    else:
        set_linux_access_list(path, "system.posix_acl_access", NOBODY_READS)


@linux_only
@pytest.mark.usefixtures("umask_022")
def test_a_first_chart_gets_the_mode_and_list_of_an_ordinary_new_file_under_a_default_list(tmp_path, monkeypatch):
    folder = tmp_path / "games"
    folder.mkdir()
    # new files here: the owner may read and write, the group and the user nobody read, and others nothing,
    # whatever the umask. Mode bits cannot say this, so only a copied list gives it to the chart.
    set_linux_access_list(folder, "system.posix_acl_default", NOBODY_READS)
    game_csv(folder, "1.csv")
    ordinary = folder / "ordinary.png"
    ordinary.touch()
    games_main(monkeypatch, "--games-dir", str(folder))
    chart = folder / "trend.png"
    assert chart.stat().st_mode & 0o777 == ordinary.stat().st_mode & 0o777 == 0o640
    assert named_entries(chart) == named_entries(ordinary) == [(0x02, 4, NOBODY)]
    assert os.getxattr(chart, "system.posix_acl_access") == os.getxattr(ordinary, "system.posix_acl_access")


def old_chart_and_unrelated_folder(tmp_path):
    """A games folder with a game and an old chart (mode 0640), and a folder of this user's elsewhere."""
    folder = tmp_path / "games"
    folder.mkdir()
    game_csv(folder, "1.csv")
    chart = folder / "trend.png"
    chart.write_bytes(b"old chart")
    chart.chmod(0o640)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("keep")
    unrelated.chmod(0o755)
    return folder, chart, unrelated


def swap_the_private_folder(monkeypatch, put):
    """Once this run has made its private folder, and before it opens it, someone removes it and
    put(games folder descriptor, name) puts another entry at its name."""
    made = evaluate_module._make_private_folder

    def swap(descriptor, name):
        made(descriptor, name)
        os.rmdir(name, dir_fd=descriptor)
        put(descriptor, name)

    monkeypatch.setattr(evaluate_module, "_make_private_folder", swap)


@posix_only
@pytest.mark.parametrize("substitute", ["link", "folder", "empty folder"])
def test_a_staging_folder_swapped_for_another_entry_leaves_that_entry_and_the_old_chart_alone(tmp_path, monkeypatch,
                                                                                            substitute):
    folder, chart, unrelated = old_chart_and_unrelated_folder(tmp_path)
    empty = substitute == "empty folder"   # an empty folder of this user's, with an entry of its own on macOS
    if empty:
        (unrelated / "keep.txt").unlink()
        if sys.platform == "darwin":
            add_access_entry(unrelated, "user:nobody deny read")
    def put(descriptor, name):
        if substitute == "link":
            os.symlink(unrelated, name, dir_fd=descriptor)
        else:
            os.rename(unrelated, name, dst_dir_fd=descriptor)

    swap_the_private_folder(monkeypatch, put)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(folder))
    assert str(stopped.value).startswith(f"cannot save {chart}: ")
    assert str(stopped.value).endswith("; the old chart is kept")
    entry = folder / PRIVATE                                 # left as it was found, not removed
    assert entry.is_symlink() if substitute == "link" else entry.is_dir()
    kept = unrelated if substitute == "link" else entry
    assert kept.stat().st_mode & 0o777 == 0o755
    assert [path.name for path in kept.iterdir()] == ([] if empty else ["keep.txt"])
    if sys.platform == "darwin":
        assert access_entries(kept) == (["user:nobody deny list"] if empty else [])   # "read", on a folder
    assert (chart.read_bytes(), chart.stat().st_mode & 0o777) == (b"old chart", 0o640)


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_an_empty_private_folder_a_group_member_swaps_in_is_never_changed_or_removed(tmp_path, monkeypatch):
    folder, chart, _ = old_chart_and_unrelated_folder(tmp_path)
    folder.chmod(0o775)   # its group may rename entries here
    unrelated = tmp_path / "made meanwhile"
    inherited = []

    def put(descriptor, name):   # an empty folder of this user's, made after the private folder was made
        unrelated.mkdir(0o700)   # so its birth time is no earlier than that mkdir; closed to others by its mode
        if sys.platform == "darwin":   # with an entry inherited from where it was made
            subprocess.run(["chmod", "+ai", "user:nobody allow list,search", str(unrelated)], check=True)
            inherited.extend(access_entries(unrelated))
        os.rename(unrelated, name, dst_dir_fd=descriptor)

    swap_the_private_folder(monkeypatch, put)
    if sys.platform == "darwin":   # its entry lets someone in: it is refused, as it is
        with pytest.raises(SystemExit) as stopped:
            games_main(monkeypatch, "--games-dir", str(folder))
        assert str(stopped.value) == (f"cannot save {chart}: {folder / PRIVATE} is not a private folder of "
                                      "this user's, so the chart cannot be written there safely; the old chart is "
                                      "kept")
        assert chart.read_bytes() == b"old chart"
    else:   # private as it is: used as it is, and kept, as names here may change, with the replaced chart
        games_main(monkeypatch, "--games-dir", str(folder))
        assert chart.read_bytes()[:8] == PNG
    entry = folder / PRIVATE
    assert entry.is_dir() and entry.stat().st_mode & 0o777 == 0o700
    assert len(list(entry.iterdir())) == len(replaced_charts(entry)) == (0 if sys.platform == "darwin" else 1)
    assert inherited == ([] if sys.platform != "darwin" else ["user:nobody inherited allow list,search"])
    if sys.platform == "darwin":
        assert access_entries(entry) == inherited


@posix_only
@pytest.mark.usefixtures("umask_022")
# others or the group may rename entries (no sticky bit), or only this user and root may (the sticky bit)
@pytest.mark.parametrize(("mode", "shared"), [(0o777, True), (0o775, True), (0o1777, False)])
@pytest.mark.parametrize("old", [False, True])
def test_a_folder_others_may_change_gets_a_chart_and_keeps_its_private_folder(tmp_path, monkeypatch, mode, shared,
                                                                              old):
    folder, chart, _ = old_chart_and_unrelated_folder(tmp_path)
    folder.chmod(mode)
    if not old:
        chart.unlink()
    games_main(monkeypatch, "--games-dir", str(folder))
    assert (chart.read_bytes()[:8], chart.stat().st_mode & 0o777) == (PNG, 0o640 if old else 0o644)
    # where others may rename entries, the private folder is kept for the next run, not removed by name;
    # a replaced chart is kept in it in any folder
    kept = [PRIVATE] if shared or old else []
    assert sorted(path.name for path in folder.iterdir()) == [*kept, "1.csv", "trend.png"]
    if kept:
        everything, charts = list((folder / PRIVATE).iterdir()), replaced_charts(folder / PRIVATE)
        assert len(everything) == len(charts) == (1 if old else 0)
    if old:
        assert charts[0].read_bytes() == b"old chart"


@posix_only
@pytest.mark.usefixtures("umask_002")
def test_another_users_private_folder_left_in_a_shared_folder_does_not_stop_this_users_chart(tmp_path, monkeypatch):
    folder = group_games_folder(tmp_path)
    (folder / "trend.png").write_bytes(b"a teammate's chart")
    theirs = folder / f".trend.png.{os.geteuid() + 1}.d"   # as a teammate's run left it: each user has their own
    theirs.mkdir(0o700)
    their_kept = theirs / f"{REPLACED}20261201-090000"
    their_kept.write_bytes(b"the chart their save replaced")
    games_main(monkeypatch, "--games-dir", str(folder))
    assert (folder / "trend.png").read_bytes()[:8] == PNG
    assert sorted(path.name for path in folder.iterdir()) == sorted([theirs.name, PRIVATE, "1.csv", "trend.png"])
    assert list(theirs.iterdir()) == [their_kept] and theirs.stat().st_mode & 0o777 == 0o700
    assert their_kept.read_bytes() == b"the chart their save replaced"
    [kept] = replaced_charts(folder / PRIVATE)
    assert kept.read_bytes() == b"a teammate's chart"


@macos_only
@pytest.mark.usefixtures("umask_022")
def test_a_folder_whose_access_list_lets_another_user_add_files_gets_a_chart(tmp_path, monkeypatch):
    folder, chart, _ = old_chart_and_unrelated_folder(tmp_path)
    add_access_entry(folder, "user:nobody allow add_file,add_subdirectory,delete_child")
    games_main(monkeypatch, "--games-dir", str(folder))
    assert chart.read_bytes()[:8] == PNG
    assert sorted(path.name for path in folder.iterdir()) == [PRIVATE, "1.csv", "trend.png"]
    assert len(list((folder / PRIVATE).iterdir())) == len(replaced_charts(folder / PRIVATE)) == 1


@macos_only
@pytest.mark.usefixtures("umask_022")
def test_a_folder_that_passes_entries_to_new_folders_gets_a_chart_made_privately(tmp_path, monkeypatch):
    folder, chart, _ = old_chart_and_unrelated_folder(tmp_path)
    add_access_entry(folder, "user:nobody allow list,search,read,file_inherit,directory_inherit")
    entries = []
    written = evaluate_module._write_private

    def look(workspace, *args):   # the private folder this run made, as the new chart is made in it
        entries.append(access_entries(folder / PRIVATE))
        return written(workspace, *args)

    monkeypatch.setattr(evaluate_module, "_write_private", look)
    games_main(monkeypatch, "--games-dir", str(folder))
    assert entries == [[]]   # the folder this run made inherited no entry, so none had to be removed
    assert chart.read_bytes()[:8] == PNG
    assert sorted(path.name for path in folder.iterdir()) == [PRIVATE, "1.csv", "trend.png"]


@macos_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("old", [False, True])
def test_a_folder_that_passes_deny_entries_to_new_files_gets_a_chart_that_keeps_them(tmp_path, monkeypatch, old):
    folder, chart, _ = old_chart_and_unrelated_folder(tmp_path)
    add_access_entry(folder, "user:nobody deny read,file_inherit,directory_inherit")
    if old:   # the old chart has a list of its own, which the new one gets
        add_access_entry(chart, "user:nobody deny write")
    else:   # a first chart gets what a new file there inherits
        chart.unlink()
    entries = []
    written = evaluate_module._write_private

    def look(*args):   # the private folder, and the new chart made in it, still private
        descriptor, name = written(*args)
        entries.append((access_entries(folder / PRIVATE), access_entries(folder / PRIVATE / name)))
        return descriptor, name

    monkeypatch.setattr(evaluate_module, "_write_private", look)
    games_main(monkeypatch, "--games-dir", str(folder))
    assert entries == [([], [])]   # nothing inherited where the chart is made
    assert chart.read_bytes()[:8] == PNG
    assert access_entries(chart) == (["user:nobody deny write"] if old else ["user:nobody inherited deny read"])


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_a_private_folder_already_there_is_used_and_left_in_place(tmp_path, monkeypatch):
    folder, chart, _ = old_chart_and_unrelated_folder(tmp_path)   # only this user and root may rename here
    chart.unlink()   # a first chart: nothing replaced is kept in the folder, which is left empty
    already = folder / PRIVATE
    already.mkdir(0o700)
    games_main(monkeypatch, "--games-dir", str(folder))
    assert chart.read_bytes()[:8] == PNG
    assert already.is_dir() and already.stat().st_mode & 0o777 == 0o700 and list(already.iterdir()) == []


def meanwhile(monkeypatch, step, change):
    """Run change() once, as another program would, after evaluate's _target_access returns or before its
    first _rename (the step)."""
    real = getattr(evaluate_module, step)
    done = []

    def then_change(*args, **kwargs):
        if step == "_rename" and not done:
            done.append(change())
        result = real(*args, **kwargs)
        if step == "_target_access":
            change()
        return result

    monkeypatch.setattr(evaluate_module, step, then_change)


def changed_message(chart):
    return f"cannot save {chart}: {chart} changed while the new chart was written; what is there now is kept"


@posix_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("old", [None, b"old chart"])
@pytest.mark.parametrize("step", ["_target_access", "_rename"])   # after the access is read, or as it goes in
def test_a_chart_another_program_puts_in_place_meanwhile_is_kept(tmp_path, monkeypatch, old, step):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    if old:
        chart.write_bytes(old)

    def another_program_saves():   # its chart is private, where this run read 0644
        theirs = tmp_path / "theirs.png"
        theirs.write_bytes(b"another program's chart")
        theirs.chmod(0o600)
        theirs.replace(chart)

    meanwhile(monkeypatch, step, another_program_saves)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value) == changed_message(chart)
    assert (chart.read_bytes(), chart.stat().st_mode & 0o777) == (b"another program's chart", 0o600)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_an_old_chart_removed_while_the_new_one_is_written_is_not_replaced_by_it(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")
    chart.chmod(0o600)   # the access this run read, which a chart put there now would wrongly get
    meanwhile(monkeypatch, "_rename", chart.unlink)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value) == changed_message(chart)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv"]


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_an_old_chart_whose_access_changes_while_the_new_one_is_written_is_kept(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")   # 0644 as read; made private before the new one goes in
    meanwhile(monkeypatch, "_rename", lambda: chart.chmod(0o600))
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value) == changed_message(chart)
    assert (chart.read_bytes(), chart.stat().st_mode & 0o777) == (b"old chart", 0o600)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_an_old_chart_rewritten_in_place_while_the_new_one_is_written_is_kept(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")

    def another_program_rewrites():   # same file, size, access and time; only what it holds differs
        times = chart.stat()
        with chart.open("r+b") as file:
            file.write(b"new bytes")
        os.utime(chart, ns=(times.st_atime_ns, times.st_mtime_ns))

    meanwhile(monkeypatch, "_rename", another_program_rewrites)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value) == changed_message(chart)
    assert (chart.read_bytes(), chart.stat().st_mode & 0o777) == (b"new bytes", 0o644)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_writes_to_an_old_chart_after_it_is_checked_are_kept_through_later_saves(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")
    given = evaluate_module._give_access
    with chart.open("r+b") as writer:   # another program has the old chart open, and keeps writing to it

        def write(text):
            writer.seek(0, os.SEEK_END)
            writer.write(text)
            writer.flush()

        def checked_then_written(*args):   # after the old chart is checked, as the new one gets its access
            write(b", and a late write")
            given(*args)

        monkeypatch.setattr(evaluate_module, "_give_access", checked_then_written)
        games_main(monkeypatch, "--games-dir", str(tmp_path))
        first = chart.read_bytes()
        monkeypatch.setattr(evaluate_module, "_give_access", given)
        write(b", and one between the saves")
        games_main(monkeypatch, "--games-dir", str(tmp_path))   # a second save, the writer still open
        write(b", and one after both")
    assert chart.read_bytes()[:8] == PNG
    workspace = tmp_path / PRIVATE
    kept = replaced_charts(workspace)
    assert len(kept) == len(list(workspace.iterdir())) == 2   # each chart replaced, under a name of its own
    assert kept[0].read_bytes() == b"old chart, and a late write, and one between the saves, and one after both"
    assert kept[1].read_bytes() == first


@posix_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("overtaken", [False, True])   # another program saves before the swap back
def test_an_interrupt_as_the_swap_returns_puts_the_old_chart_back(tmp_path, monkeypatch, overtaken):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")
    renamed = evaluate_module._rename
    swaps = []

    def rename(*args):   # Ctrl+C lands once the first swap is done, before its result is seen
        if swaps and overtaken:
            theirs = tmp_path / "theirs.png"
            theirs.write_bytes(b"another program's chart")
            theirs.replace(chart)
        renamed(*args)
        swaps.append(args[-1])
        if len(swaps) == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(evaluate_module, "_rename", rename)
    with pytest.raises(KeyboardInterrupt) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert swaps == ["swap", "swap"]
    assert (chart.read_bytes(), chart.stat().st_mode & 0o777) == (b"old chart", 0o644)
    if overtaken:
        [kept] = (tmp_path / PRIVATE).iterdir()
        assert kept.read_bytes() == b"another program's chart"
        assert stopped.value.__notes__ == [f"{chart} changed again while what was there was put back; the file "
                                           f"taken from it is kept at {kept}"]
    else:
        assert not getattr(stopped.value, "__notes__", None)
        assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_an_interrupt_before_the_swap_takes_place_leaves_the_old_chart(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")
    swaps = []

    def rename(*args):   # Ctrl+C before anything is swapped: nothing is to be put back
        swaps.append(args[-1])
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluate_module, "_rename", rename)
    with pytest.raises(KeyboardInterrupt):
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert swaps == ["swap"]
    assert (chart.read_bytes(), chart.stat().st_mode & 0o777) == (b"old chart", 0o644)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


@posix_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("tightened", [False, True])   # another program makes the old chart private first
def test_a_replacement_is_readable_only_by_its_owner_until_the_old_chart_is_checked(tmp_path, monkeypatch,
                                                                                   tightened):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")   # 0644
    real = evaluate_module._rename
    seen = []

    def swap_and_look(*args):   # what is at trend.png right after the first swap
        if tightened and not seen:
            chart.chmod(0o600)
        real(*args)
        if not seen:
            seen.append((chart.read_bytes()[:8], chart.stat().st_mode & 0o777,
                         access_entries(chart) if sys.platform == "darwin" else []))

    monkeypatch.setattr(evaluate_module, "_rename", swap_and_look)
    if tightened:
        with pytest.raises(SystemExit) as stopped:
            games_main(monkeypatch, "--games-dir", str(tmp_path))
        assert str(stopped.value) == changed_message(chart)
        assert (chart.read_bytes(), chart.stat().st_mode & 0o777) == (b"old chart", 0o600)
    else:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
        assert (chart.read_bytes()[:8], chart.stat().st_mode & 0o777) == (PNG, 0o644)
    assert seen == [(PNG, 0o600, [])]
    assert sorted(path.name for path in tmp_path.iterdir()) == ([] if tightened else [PRIVATE]) + ["1.csv",
                                                                                                    "trend.png"]


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_an_old_chart_whose_access_cannot_be_read_after_the_swap_is_put_back(tmp_path, monkeypatch):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")
    renamed, listed = evaluate_module._rename, evaluate_module._access_list
    swaps = []

    def rename(*args):
        renamed(*args)
        swaps.append(args[-1])

    def access_list(descriptor):   # fails once the new chart is in place
        if swaps:
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return listed(descriptor)

    monkeypatch.setattr(evaluate_module, "_rename", rename)
    monkeypatch.setattr(evaluate_module, "_access_list", access_list)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value) == (f"cannot save {chart}: the new chart could not be checked or given its access in "
                                  f"place ([Errno {errno.EIO}] {os.strerror(errno.EIO)}); what was at {chart} is "
                                  "put back")
    assert swaps == ["swap", "swap"]
    assert (chart.read_bytes(), chart.stat().st_mode & 0o777) == (b"old chart", 0o644)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


@posix_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("overtaken", [False, True])   # another program saves before the swap back
def test_an_interrupt_while_the_old_chart_is_checked_puts_it_back_and_goes_on(tmp_path, monkeypatch, overtaken):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")
    renamed, listed = evaluate_module._rename, evaluate_module._access_list
    swaps = []

    def rename(*args):
        if swaps and overtaken:
            theirs = tmp_path / "theirs.png"
            theirs.write_bytes(b"another program's chart")
            theirs.replace(chart)
        renamed(*args)
        swaps.append(args[-1])

    def access_list(descriptor):   # Ctrl+C once the new chart is in place, as the old one is checked
        if swaps:
            raise KeyboardInterrupt
        return listed(descriptor)

    monkeypatch.setattr(evaluate_module, "_rename", rename)
    monkeypatch.setattr(evaluate_module, "_access_list", access_list)
    with pytest.raises(KeyboardInterrupt) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert swaps == ["swap", "swap"]
    assert (chart.read_bytes(), chart.stat().st_mode & 0o777) == (b"old chart", 0o644)
    if overtaken:   # the swap back brought the other chart out: it is kept, and the interrupt says where
        [kept] = (tmp_path / PRIVATE).iterdir()
        assert kept.read_bytes() == b"another program's chart"
        assert stopped.value.__notes__ == [f"{chart} changed again while what was there was put back; the file "
                                           f"taken from it is kept at {kept}"]
    else:
        assert not getattr(stopped.value, "__notes__", None)
        assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_a_chart_put_in_place_twice_while_the_old_one_is_put_back_is_kept_and_none_is_removed(tmp_path,
                                                                                            monkeypatch):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")
    real = evaluate_module._rename
    calls = []

    def two_other_programs(*args):   # one saves before the swap, one before the swap back
        calls.append(args[-1])
        theirs = tmp_path / "theirs.png"
        if len(calls) <= 2:
            theirs.write_bytes(b"first program's chart" if len(calls) == 1 else b"second program's chart")
            theirs.replace(chart)
        real(*args)

    monkeypatch.setattr(evaluate_module, "_rename", two_other_programs)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    [kept] = (tmp_path / PRIVATE).iterdir()
    assert str(stopped.value) == (f"cannot save {chart}: {chart} changed again while what was there was put "
                                  f"back; the file taken from it is kept at {kept}")
    assert calls == ["swap", "swap"]
    assert chart.read_bytes() == b"first program's chart"
    assert kept.read_bytes() == b"second program's chart"


@posix_only
@pytest.mark.parametrize("old", [None, b"old chart"])
def test_where_a_chart_cannot_go_in_without_a_chance_of_overwriting_another_trend_png_is_left_alone(tmp_path,
                                                                                                 monkeypatch, old):
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    if old:
        chart.write_bytes(old)

    def unsupported(source, source_name, target, target_name, how):   # no exclusive or swapping rename
        raise OSError(errno.ENOTSUP, os.strerror(errno.ENOTSUP), target_name)

    renamed = os.rename

    def overwrite(source, target, **folders):   # into the private folder, as the empty probe file goes, is fine
        if Path(target).name == "trend.png":
            raise AssertionError("a rename that may overwrite another chart")
        renamed(source, target, **folders)

    monkeypatch.setattr(evaluate_module, "_rename", unsupported)
    monkeypatch.setattr(os, "replace", overwrite)
    monkeypatch.setattr(os, "rename", overwrite)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value) == (f"cannot save {chart}: {tmp_path} cannot take a chart without a chance of "
                                  "overwriting another file there; the old chart, if any, is kept")
    assert (chart.read_bytes() if old else chart.exists()) == (old or False)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv"] + (["trend.png"] if old else [])


@posix_only
@pytest.mark.skipif(not sys.platform.startswith(("darwin", "linux")), reason="macOS and Linux access lists")
@pytest.mark.usefixtures("umask_022")
def test_the_old_charts_access_is_read_from_it_in_the_locked_folder_when_the_folders_path_moves(tmp_path,
                                                                                             monkeypatch):
    folder = tmp_path / "games"
    folder.mkdir()
    game_csv(folder, "1.csv")
    chart = folder / "trend.png"
    chart.write_bytes(b"old chart")
    give_nobody_an_entry(chart)
    entries = named_entries(chart)
    moved, other = tmp_path / "moved", tmp_path / "other"
    check, written = evaluate_module._shared, evaluate_module._write_private

    def then_the_path_moves(descriptor):   # once the folder is open and locked, its path leads to another
        answer = check(descriptor)
        folder.rename(moved)
        folder.mkdir()
        (folder / "trend.png").write_bytes(b"another folder's chart")   # mode 0644, with no list
        return answer

    def then_it_comes_back(*args):   # the old chart's access has been read: the path leads here again
        folder.rename(other)
        moved.rename(folder)
        return written(*args)

    monkeypatch.setattr(evaluate_module, "_shared", then_the_path_moves)
    monkeypatch.setattr(evaluate_module, "_write_private", then_it_comes_back)
    games_main(monkeypatch, "--games-dir", str(folder))
    assert chart.read_bytes().startswith(b"\x89PNG")
    assert entries and (named_entries(chart), chart.stat().st_mode & 0o777) == (entries, 0o640)
    assert (other / "trend.png").read_bytes() == b"another folder's chart"


@posix_only
def test_a_games_folder_replaced_after_its_games_are_read_gets_no_chart(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "games"
    game_csv(folder, "1.csv")
    moved = tmp_path / "moved"
    scan = evaluate_module._read_games_in

    def then_replaced(*args):   # after the scan, before the chart is saved
        found = scan(*args)
        folder.rename(moved)
        folder.mkdir()
        return found

    monkeypatch.setattr(evaluate_module, "_read_games_in", then_replaced)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(folder))
    assert str(stopped.value) == moved_message(folder)
    assert "dim lamp" in capsys.readouterr().out
    assert sorted(path.name for path in folder.iterdir()) == []
    assert sorted(path.name for path in moved.iterdir()) == ["1.csv"]


def moved_message(folder):
    return f"cannot save {folder / 'trend.png'}: {folder} was moved or replaced before the chart was saved; no " \
           "chart is saved"


@posix_only
def test_a_games_folder_moved_while_the_save_waits_for_the_lock_gets_no_chart(tmp_path, monkeypatch, capsys):
    import fcntl

    folder = tmp_path / "games"
    game_csv(folder, "1.csv")
    moved = tmp_path / "moved"
    locked, private = fcntl.flock, evaluate_module._private_folder
    made = []

    def moved_while_waiting(descriptor, operation):   # as another run holds the lock, the folder is moved
        if operation == fcntl.LOCK_EX and folder.exists():
            folder.rename(moved)
        locked(descriptor, operation)

    def private_folder(*args):
        made.append(args)
        return private(*args)

    monkeypatch.setattr(fcntl, "flock", moved_while_waiting)
    monkeypatch.setattr(evaluate_module, "_private_folder", private_folder)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(folder))
    assert str(stopped.value) == moved_message(folder)
    assert f"saved {folder / 'trend.png'}" not in capsys.readouterr().out
    assert made == []   # told once the lock is held, before anything is made in the moved folder
    assert sorted(path.name for path in moved.iterdir()) == ["1.csv"]


@posix_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("old", [None, b"old chart"])
def test_a_games_folder_moved_after_the_new_chart_is_written_gets_no_chart(tmp_path, monkeypatch, old):
    folder = tmp_path / "games"
    game_csv(folder, "1.csv")
    if old:
        (folder / "trend.png").write_bytes(old)
    moved = tmp_path / "moved"
    written = evaluate_module._write_private

    def then_moved(*args):   # the chart is ready in the private folder; the folder's path then leads nowhere
        answer = written(*args)
        folder.rename(moved)
        return answer

    monkeypatch.setattr(evaluate_module, "_write_private", then_moved)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(folder))
    assert str(stopped.value) == moved_message(folder)
    assert sorted(path.name for path in moved.iterdir()) == ["1.csv"] + (["trend.png"] if old else [])
    if old:
        assert (moved / "trend.png").read_bytes() == old


@posix_only
def test_a_games_folder_path_that_leads_elsewhere_during_the_scan_still_gives_its_own_games(tmp_path, monkeypatch,
                                                                                           capsys):
    folder = tmp_path / "games"
    game_csv(folder, "a.csv", label="ours A")
    game_csv(folder, "b.csv", label="ours B", started_wall=STARTED + 60)
    other = tmp_path / "other"
    game_csv(other, "a.csv", label="theirs A")
    game_csv(other, "b.csv", label="theirs B", started_wall=STARTED + 60)
    aside = tmp_path / "aside"
    rows, report = evaluate_module._figure_rows, evaluate_module.games_report

    def swapped_in(*args):   # the path leads to the other folder while the games are read
        if not aside.exists():
            folder.rename(aside)
            other.rename(folder)
        return rows(*args)

    def swapped_back(*args):   # and to this one again before the chart is saved
        folder.rename(other)
        aside.rename(folder)
        return report(*args)

    monkeypatch.setattr(evaluate_module, "_figure_rows", swapped_in)
    monkeypatch.setattr(evaluate_module, "games_report", swapped_back)
    games_main(monkeypatch, "--games-dir", str(folder))
    out = capsys.readouterr().out
    assert "ours A" in out and "ours B" in out and "theirs" not in out
    assert (folder / "trend.png").read_bytes()[:8] == PNG
    assert sorted(path.name for path in other.iterdir()) == ["a.csv", "b.csv"]


@pytest.fixture
def umask_002():
    """The process umask set to 0o002, which shares new files and folders with the group, for the test."""
    previous = os.umask(0o002)
    yield
    os.umask(previous)


@posix_only
@pytest.mark.usefixtures("umask_002")
def test_a_games_folder_the_game_logger_makes_under_a_umask_of_002_gets_a_chart(tmp_path, monkeypatch):
    folder = tmp_path / "games"
    game_csv(folder, "1.csv")   # save_csv makes the folder, as when a game is saved from the page
    assert folder.stat().st_mode & 0o777 == 0o775
    games_main(monkeypatch, "--games-dir", str(folder))
    chart = folder / "trend.png"
    assert (chart.read_bytes()[:8], chart.stat().st_mode & 0o777) == (PNG, 0o664)   # as any new file there
    assert folder.stat().st_mode & 0o777 == 0o775
    # the private folder stays, empty, for the next run: names here may change, so none is removed by name
    assert sorted(path.name for path in folder.iterdir()) == [PRIVATE, "1.csv", "trend.png"]
    workspace = folder / PRIVATE
    assert workspace.stat().st_mode & 0o777 == 0o700 and list(workspace.iterdir()) == []
    first = chart.read_bytes()
    games_main(monkeypatch, "--games-dir", str(folder))   # and the next run uses it again
    assert chart.read_bytes()[:8] == PNG
    assert [path.read_bytes() for path in replaced_charts(workspace)] == [first]   # the chart it replaced
    second = chart.read_bytes()
    games_main(monkeypatch, "--games-dir", str(folder))   # a third run keeps that one too, beside the first
    assert [path.read_bytes() for path in replaced_charts(workspace)] == [first, second]
    assert len(list(workspace.iterdir())) == 2


def _same_folder(descriptor, folder):
    """Whether the open folder descriptor is folder."""
    if descriptor is None:
        return False
    one, other = os.fstat(descriptor), folder.stat()
    return (one.st_dev, one.st_ino) == (other.st_dev, other.st_ino)


def group_games_folder(tmp_path):
    """A games folder with one game that its group may change (mode 0775)."""
    folder = tmp_path / "games"
    game_csv(folder, "1.csv")
    folder.chmod(0o775)
    return folder


@posix_only
@pytest.mark.usefixtures("umask_002")
@pytest.mark.parametrize("when", ["once it is made", "just before it is moved away"])
def test_a_file_a_group_member_puts_at_the_probes_name_is_left_alone(tmp_path, monkeypatch, when):
    folder = group_games_folder(tmp_path)
    theirs = tmp_path / "theirs"
    theirs.write_bytes(b"a group member's file")
    opened, renamed, unlinked = os.open, os.rename, os.unlink
    moved_away = evaluate_module._rename

    def made_then_swapped(path, flags, *args, **kwargs):   # the empty file that shows the access, as made
        descriptor = opened(path, flags, *args, **kwargs)
        if str(path).endswith(".probe"):
            renamed(theirs, path, dst_dir_fd=kwargs["dir_fd"])
        return descriptor

    def swap_in(name, descriptor):   # theirs put at the probe's name in the games folder, once
        if str(name).endswith(".probe") and theirs.exists() and _same_folder(descriptor, folder):
            renamed(theirs, name, dst_dir_fd=descriptor)

    def swapped_then_moved(source, source_name, target, target_name, how):   # as it leaves the games folder
        swap_in(source_name, source)
        moved_away(source, source_name, target, target_name, how)

    def swapped_then_unlinked(name, *, dir_fd=None):   # or as it is removed from it by name
        swap_in(name, dir_fd)
        unlinked(name, dir_fd=dir_fd)

    if when == "once it is made":
        monkeypatch.setattr(os, "open", made_then_swapped)
    else:
        monkeypatch.setattr(evaluate_module, "_rename", swapped_then_moved)
        monkeypatch.setattr(os, "unlink", swapped_then_unlinked)
    games_main(monkeypatch, "--games-dir", str(folder))
    [probe] = folder.glob(".trend.png.*.probe")
    assert probe.read_bytes() == b"a group member's file"
    assert (folder / "trend.png").read_bytes()[:8] == PNG
    assert list((folder / PRIVATE).iterdir()) == []


@posix_only
@pytest.mark.usefixtures("umask_002")
def test_a_file_at_the_probes_name_stays_there_where_no_exclusive_rename_is_had(tmp_path, monkeypatch):
    folder = group_games_folder(tmp_path)   # others may rename entries here
    theirs = tmp_path / "theirs"
    theirs.write_bytes(b"a group member's file")
    opened, renamed = os.open, os.rename

    def made_then_swapped(path, flags, *args, **kwargs):   # their file put at the probe's name once it is made
        descriptor = opened(path, flags, *args, **kwargs)
        if str(path).endswith(".probe"):
            renamed(theirs, path, dst_dir_fd=kwargs["dir_fd"])
        return descriptor

    def no_exclusive_rename(source, source_name, target, target_name, how):   # as on such a file system
        raise OSError(errno.ENOTSUP, os.strerror(errno.ENOTSUP), target_name)

    monkeypatch.setattr(os, "open", made_then_swapped)
    monkeypatch.setattr(evaluate_module, "_rename", no_exclusive_rename)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(folder))
    [probe] = folder.glob(".trend.png.*.probe")
    assert str(stopped.value) == (f"cannot save {folder / 'trend.png'}: cannot find the access the new chart should "
                                  f"get ({folder} cannot move a file without a chance of replacing another, so "
                                  f"whatever is at {probe} is left untouched: it could not be checked to be the "
                                  "empty file this run made); the old chart is kept")
    assert probe.read_bytes() == b"a group member's file"   # at its own name, never moved
    assert sorted(path.name for path in folder.iterdir()) == sorted([PRIVATE, "1.csv", probe.name])
    assert list((folder / PRIVATE).iterdir()) == []


@posix_only
@pytest.mark.usefixtures("umask_002")
@pytest.mark.parametrize("moved", ["this run's probe", "their file", "their file, its name taken again"])
def test_an_interrupt_as_the_probe_leaves_the_games_folder_puts_back_what_was_moved(tmp_path, monkeypatch, moved):
    folder = group_games_folder(tmp_path)
    theirs, again = tmp_path / "theirs", tmp_path / "again"
    theirs.write_bytes(b"a group member's file")
    again.write_bytes(b"another file at that name")
    renamed, moved_away = os.rename, evaluate_module._rename

    def moved_then_interrupted(source, source_name, target, target_name, how):   # Ctrl+C as the move returns
        leaving = source_name.endswith(".probe") and _same_folder(source, folder)
        if leaving and moved != "this run's probe":
            renamed(theirs, source_name, dst_dir_fd=source)
        moved_away(source, source_name, target, target_name, how)
        if leaving:
            if moved == "their file, its name taken again":
                renamed(again, source_name, dst_dir_fd=source)
            raise KeyboardInterrupt

    monkeypatch.setattr(evaluate_module, "_rename", moved_then_interrupted)
    with pytest.raises(KeyboardInterrupt) as stopped:
        games_main(monkeypatch, "--games-dir", str(folder))
    assert not (folder / "trend.png").exists()
    probes = {path.read_bytes() for path in folder.glob(".trend.png.*.probe")}
    kept = list((folder / PRIVATE).iterdir())
    if moved == "this run's probe":   # this run's own empty file: removed
        assert (probes, kept) == (set(), [])
        assert not getattr(stopped.value, "__notes__", None)
    elif moved == "their file":   # put back where it was
        assert (probes, kept) == ({b"a group member's file"}, [])
        assert not getattr(stopped.value, "__notes__", None)
    else:   # it cannot go back: it is kept, and the interrupt says where
        [kept] = kept
        assert probes == {b"another file at that name"} and kept.read_bytes() == b"a group member's file"
        [note] = stopped.value.__notes__
        assert note.startswith(f"a file put at {folder / kept.name} could not be put back (")
        assert note.endswith(f"); it is kept at {kept}")


@posix_only
@pytest.mark.usefixtures("umask_002")
def test_a_file_kept_in_the_private_folder_under_the_probes_name_is_never_replaced(tmp_path, monkeypatch):
    folder = group_games_folder(tmp_path)
    workspace = folder / PRIVATE
    workspace.mkdir(0o700)
    kept = workspace / f".trend.png.{os.getpid()}-0.probe"   # as an earlier run of this process number left it
    kept.write_bytes(b"a file an earlier run kept")
    games_main(monkeypatch, "--games-dir", str(folder))
    assert kept.read_bytes() == b"a file an earlier run kept"
    assert [path.name for path in workspace.iterdir()] == [kept.name]
    assert (folder / "trend.png").read_bytes()[:8] == PNG
    assert not list(folder.glob(".trend.png.*.probe"))


@posix_only
@pytest.mark.usefixtures("umask_002")
def test_a_folder_a_group_member_puts_at_the_private_folders_name_is_left_alone(tmp_path, monkeypatch):
    folder = group_games_folder(tmp_path)
    published = evaluate_module._publish

    def then_swapped(games, workspace, workspace_name, *args):   # once the chart is in, before the run ends
        published(games, workspace, workspace_name, *args)
        os.rename(workspace_name, ".moved", src_dir_fd=games, dst_dir_fd=games)
        os.mkdir(workspace_name, 0o755, dir_fd=games)

    monkeypatch.setattr(evaluate_module, "_publish", then_swapped)
    games_main(monkeypatch, "--games-dir", str(folder))
    theirs = folder / PRIVATE
    assert theirs.is_dir() and theirs.stat().st_mode & 0o777 == 0o755
    assert (folder / "trend.png").read_bytes()[:8] == PNG


@pytest.mark.parametrize("old", [None, b"old chart"])
def test_where_file_access_cannot_be_kept_no_chart_is_saved_and_an_old_one_stays(tmp_path, monkeypatch, capsys,
                                                                                old):
    if os.name == "posix":   # as on Windows, where the access of a file cannot be read or set here
        monkeypatch.setattr(evaluate_module, "KEEPS_ACCESS", False)
    drawn = []
    monkeypatch.setattr(evaluate_module, "draw_trend", lambda games: drawn.append(games))
    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    if old:
        chart.write_bytes(old)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value) == f"cannot save {chart}: {NOT_KEPT}"
    assert "dim lamp" in capsys.readouterr().out   # the report, as on any system
    with pytest.raises(PermissionError, match="only on macOS and Linux"):
        render_trend(read_games(tmp_path)[0], chart)
    assert drawn == []   # no chart is drawn, so nothing it draws can fail
    assert (chart.read_bytes() if old else chart.exists()) == (old or False)


def test_names_that_differ_only_by_spaces_at_their_ends_are_told_apart(tmp_path):
    figure = charted(tmp_path, ["model", "model ", " model"])
    assert legend_names(figure) == ["model", '"model "', '" model"']
    close_chart(figure)
    games, _ = read_games(tmp_path)
    lines = games_report(games, []).splitlines()
    by_model = lines[lines.index("by model") + 2:lines.index("by model") + 5]
    assert [re.split(r"\s{2,}", line)[0] for line in by_model] == ['" model"', "model", '"model "']


def test_model_names_in_characters_the_legend_font_lacks_show_as_escapes_and_stay_told_apart(tmp_path, monkeypatch):
    use_utf8(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)                        # matplotlib warns of a missing glyph
        figure = charted(tmp_path, ["暖色灯 A", "昼色灯 A"])
    escaped = ["".join(f"\\u{ord(char):04x}" for char in name) for name in ("暖色灯", "昼色灯")]
    assert legend_names(figure) == [f'"{escaped[0]} A"', f'"{escaped[1]} A"']
    assert drawn_by_their_fonts(figure.legends[0].get_texts())
    close_chart(figure)


def test_a_label_saved_past_the_page_limit_is_cut_in_the_key(tmp_path):
    game_csv(tmp_path, "g.csv", label="y" * 45)
    games, _ = read_games(tmp_path)
    figure = draw_trend(games)
    key = [text.get_text() for text in figure.texts if text.get_text().lstrip()[:1].isdigit()]
    assert key[0].endswith("  " + "y" * 38 + "..")
    close_chart(figure)


def test_the_trend_chart_draws_labels_and_model_names_with_dollar_signs_as_written(tmp_path):
    game_csv(tmp_path, "1.csv", label=r"$\dimlamp$", model=r"$\model$")
    game_csv(tmp_path, "2.csv", label="$5 lamp $10 bulb", started_wall=STARTED + 60)
    games, _ = read_games(tmp_path)
    figure = draw_trend(games)
    figure.canvas.draw()
    shown = [text.get_text() for text in figure.texts] + legend_names(figure)
    assert any(r"$\dimlamp$" in text for text in shown) and r"$\model$" in shown
    close_chart(figure)
    assert_rendered(games, tmp_path / "trend.png")


def test_the_chart_draws_saved_labels_and_models_as_written_even_with_tex_turned_on(tmp_path, monkeypatch):
    import matplotlib
    from matplotlib.texmanager import TexManager
    from matplotlib.text import Text

    game_csv(tmp_path, "1.csv", label="#1 $5 lamp $10", model="model_a", started_wall=STARTED)
    game_csv(tmp_path, "2.csv", label="50% off_light", model=r"run_\b$x$", started_wall=STARTED + 60)
    games, _ = read_games(tmp_path)
    handed = []

    def tex_refuses(*args, **kwargs):   # as a TeX that cannot take the text would
        handed.append(args)
        raise RuntimeError("latex was not able to process the following string")

    for name in ("make_dvi", "make_png", "get_grey", "get_text_width_height_descent"):
        monkeypatch.setattr(TexManager, name, tex_refuses)
    figures, draw = [], evaluate_module.draw_trend
    monkeypatch.setattr(evaluate_module, "draw_trend", lambda games: figures.append(draw(games)) or figures[-1])
    with matplotlib.rc_context({"text.usetex": True}):
        png = evaluate_module._trend_png(games)
        assert matplotlib.rcParams["text.usetex"]   # the setting is left as it was
    assert png.startswith(b"\x89PNG") and handed == []   # drawn, and nothing went to TeX
    [figure] = figures
    texts = figure.findobj(Text)
    assert texts and not any(text.get_usetex() for text in texts)   # tick labels made as it was drawn too
    shown = [text.get_text() for text in texts]
    assert any("#1 $5 lamp $10" in text for text in shown) and any("50% off_light" in text for text in shown)
    assert {"model_a", r"run_\b$x$"} <= set(legend_names(figure))


def legend_names(figure):
    return [text.get_text() for text in figure.legends[0].get_texts()]


def charted(tmp_path, models):
    """draw_trend's figure, drawn, of one game per model in the order given."""
    for number, model in enumerate(models):
        game_csv(tmp_path, f"{number}.csv", model=model, started_wall=STARTED + 60 * number)
    games, _ = read_games(tmp_path)
    figure = draw_trend(games)
    figure.canvas.draw()
    return figure


def test_a_model_named_with_a_leading_underscore_is_in_the_legend(tmp_path):
    figure = charted(tmp_path / "alone", ["_night"])
    assert legend_names(figure) == ["_night"]
    close_chart(figure)
    figure = charted(tmp_path / "beside", ["model_5", "_night"])
    assert legend_names(figure) == ["model_5", "_night"]
    close_chart(figure)
    assert_rendered(read_games(tmp_path / "alone")[0], tmp_path / "trend.png")


def test_long_model_names_sharing_a_start_keep_their_own_endings_in_the_legend(tmp_path):
    start = "models/archive/2026-autumn/lighting-study/yolo11n_imgsz1024_"   # 60 characters
    figure = charted(tmp_path, [start + "run_a", start + "run_b"])
    names = legend_names(figure)
    assert len(set(names)) == 2 and all(len(name) <= 60 for name in names)
    assert names[0].endswith("run_a") and names[1].endswith("run_b") and names[0].startswith("models/archive")
    close_chart(figure)


def test_long_model_names_sharing_both_ends_keep_the_part_where_they_differ_in_the_legend(tmp_path):
    start, end = "models/archive/2026-autumn/lighting-study/", "/yolo11n_imgsz1024_epochs150_batch8"
    models = [start + "run_a" + end, start + "run_b" + end]
    assert models[0][:29] == models[1][:29] and models[0][-29:] == models[1][-29:]   # alike when cut in the middle
    figure = charted(tmp_path, models)
    names = legend_names(figure)
    assert len(set(names)) == 2 and all(len(name) <= 60 for name in names)
    assert "run_a" in names[0] and "run_b" in names[1]
    close_chart(figure)


def test_legend_names_still_alike_when_cut_are_tagged_with_their_first_game_and_fit_their_column(tmp_path):
    a27, a25, b27 = "a" * 27, "a" * 25, "b" * 27
    label = ".." + a27 + ".." + b27 + ".."                 # 60 characters
    long_x = label[:32] + "X" + a25 + ".." + b27 + ".."   # cut in the middle like label, and cut around where
    long_q = long_x[:61] + "Q" + b27 + ".."               # they differ like label's own cut text
    zed = "ZZ" + a27 + ".." + b27 + "ZZZZ"                # cut around where it differs from zed_q: label's text
    zed_q = "ZZ" + a27 + ".Q" + b27 + "ZZZZ"
    models = [label, long_x, long_q, zed, zed_q]
    figure = charted(tmp_path, models)
    names = legend_names(figure)
    assert len(set(names)) == 5
    # still alike when cut: tagged with the model's first game, whose report row shows its full name
    assert names[0].endswith(" (from game 1)") and names[1].endswith(" (from game 2)")
    assert all(name.endswith(f" (from game {number})") for number, name in enumerate(names, start=1)
               if "(from game" in name)
    boxes = text_boxes(figure, figure.legends[0].get_texts())
    assert all(box.x0 >= 0 and box.x1 <= figure.bbox.width for box in boxes)   # nothing past the figure
    close_chart(figure)
    games, _ = read_games(tmp_path)
    report = games_report(games, []).splitlines()
    assert long_x in report[2] and report[2].split()[0] == "2"


def test_a_model_name_too_wide_as_drawn_is_cut_to_fit_its_legend_column(tmp_path):
    figure = charted(tmp_path, ["W" * 60, "model_5"])   # 60 characters, but wide ones
    names = legend_names(figure)
    assert names[0].startswith("WWW") and names[0].endswith("WWW") and ".." in names[0] and len(names[0]) < 60
    assert names[1] == "model_5"
    boxes = text_boxes(figure, figure.legends[0].get_texts())
    assert all(box.x0 >= 0 and box.x1 <= figure.bbox.width for box in boxes)
    close_chart(figure)


def test_a_model_name_with_a_line_break_stays_on_one_line_of_each_table(tmp_path):
    games = [read_game(game_csv(tmp_path, "1.csv", model="archive\nrun", started_wall=STARTED)),
             read_game(game_csv(tmp_path, "2.csv", model="archive", started_wall=STARTED + 60))]
    assert [value for value, *_ in pooled(games, "model")] == ["archive", "archive\nrun"]
    lines = games_report(games, []).splitlines()
    assert len(lines) == 1 + 2 + 2 + 3 + 2 + 2 + 2 + 2           # header and games, then each pooled table
    shown = '"archive\\nrun"'
    assert lines[1].split()[5] == shown                          # the game's row: number, date, time, dim lamp, model
    assert [line.split()[0] for line in lines[lines.index("by model") + 2:][:2]] == ["archive", shown]
    figure = draw_trend(games)
    assert shown in legend_names(figure)
    close_chart(figure)


def test_a_label_with_any_line_separator_or_unprintable_character_stays_on_one_line(tmp_path, monkeypatch):
    use_utf8(monkeypatch)
    plain = games_report([read_game(game_csv(tmp_path, "plain.csv", label="lamp"))], []).splitlines()
    for label, shown in [("lamp\r\nB", '"lamp\\r\\nB"'), ("lamp\u2028B", '"lamp\\u2028B"'),
                         ("lamp\x7fB", '"lamp\\u007fB"'), ("lamp\tB", '"lamp\\tB"')]:
        lines = games_report([read_game(game_csv(tmp_path, "odd.csv", label=label))], []).splitlines()
        assert len(lines) == len(plain)
        assert lines[1].split()[3] == shown and lines[lines.index("by label") + 2].split()[0] == shown


def test_a_model_really_named_other_models_is_told_apart_from_the_later_models(tmp_path):
    figure = charted(tmp_path, ["other models", "m2", "m3", "m4", "m5", "m6"])
    assert legend_names(figure) == ['"other models"', "m2", "m3", "m4", "m5", "other models"]
    close_chart(figure)


def test_the_legend_has_its_own_rows_under_the_title_with_the_projects_model_names(tmp_path):
    models = ["cards (live: model_5_2026-10-31_n150rot)", "model_1_2026-09-17", "model_2_2026-10-13",
              "model_3_2026-10-14_n150", "model_4_2026-10-15_s150", "capture mode"]
    figure = charted(tmp_path, models)
    title = next(text for text in figure.texts if text.get_text() == "Reader accuracy by game")
    legend = figure.legends[0]
    renderer = figure.canvas.get_renderer()
    names = text_boxes(figure, legend.get_texts())
    assert legend_names(figure) == [*models[:5], "other models"]
    assert overlapping([title.get_window_extent(renderer), *names]) == []
    assert legend.get_window_extent(renderer).y0 >= figure.axes[0].get_window_extent(renderer).y1
    assert all(box.x0 >= 0 and box.x1 <= figure.bbox.width for box in names)
    assert len({round(box.y0) for box in names}) > 1                       # wrapped onto more than one row
    close_chart(figure)


def test_the_trend_chart_keeps_a_negative_accuracy_in_view(tmp_path):
    game_csv(tmp_path, "1.csv", counted=1, wrong=2, double=0, phantom=0, missed=0, real=1, correct=-1, accuracy=-1.0)
    game_csv(tmp_path, "2.csv", started_wall=STARTED + 60)
    games, _ = read_games(tmp_path)
    figure = draw_trend(games)
    bottom, top = figure.axes[0].get_ylim()
    assert bottom < -100 and top >= 100
    close_chart(figure)


def close_chart(figure):
    import matplotlib.pyplot as plt
    plt.close(figure)


def wide_and_alike_models():
    """Five model names of up to 241 characters: three alike however they are cut (tagged in the legend;
    the full-name fallback once drew one 89 characters wide), and two of 241 wide characters."""
    a27, a25, b27 = "a" * 27, "a" * 25, "b" * 27
    label = ".." + a27 + ".." + b27 + ".."
    long_x = label[:32] + "X" + a25 + ".." + b27 + ".."
    long_q = long_x[:61] + "Q" + b27 + ".."
    return [label, long_x, long_q, "W" * 241, "M" * 200 + "W" * 41]


def test_a_large_archive_whose_charted_games_have_no_score_says_so_of_those_games(tmp_path):
    scored_game = read_game(game_csv(tmp_path, "1.csv", **scored(10, 9)))
    unscored = read_game(game_csv(tmp_path, "2.csv", counted=0, wrong=0, missed=0))
    games = [dataclasses.replace(scored_game if number <= 100 else unscored, path=tmp_path / f"{number}.csv",
                                 started=STARTED + 60 * number) for number in range(1, 1001)]
    figure = draw_trend(games)
    [note] = [text for text in figure.texts if text.get_gid() == "left out of the key"]
    assert note.get_text().startswith("Games 1 to ")   # game 100, the last scored, is among those left out
    assert int(note.get_text().split()[3]) >= 100
    assert [text.get_text() for text in figure.axes[0].texts] == ["No game charted here counted a real card."]
    assert figure.axes[0].get_lines() == [] and figure.legends == []
    close_chart(figure)


def archive(tmp_path, count, models=("model_5",)) -> list:
    """count scored games of label "dim lamp", a minute apart, the models taking turns game by game."""
    first = read_game(game_csv(tmp_path, "1.csv", **scored(10, 9)))
    return [dataclasses.replace(first, path=tmp_path / f"{number}.csv", started=STARTED + 60 * number,
                                model=models[(number - 1) % len(models)]) for number in range(1, count + 1)]


@pytest.mark.parametrize("count, left_out", [(533, 0), (534, 0), (535, 3)])
def test_an_archive_charted_whole_when_it_fits_without_the_note_of_games_left_out(tmp_path, count, left_out):
    """534 games of short labels fit the chart's largest size only without the note a shorter run needs:
    they are charted and keyed whole, not cut to the run that fits beside a note (games 3 to 534)."""
    games = archive(tmp_path, count)
    figure = draw_trend(games)
    numbers = [int(lines[0].get_gid().removeprefix("key ")) for lines in key_entries(figure)]
    assert numbers == list(range(left_out + 1, count + 1))
    assert sorted(charted_points(figure)) == numbers
    notes = [text.get_text() for text in figure.texts if text.get_gid() == "left out of the key"]
    assert notes == ([f"Games 1 to {left_out} are not charted or listed here, so the chart stays a size that can be "
                      "drawn; the report lists every game."] if left_out else [])
    assert figure.get_size_inches()[1] <= evaluate_module.MAX_FIGURE_INCHES
    close_chart(figure)


def test_the_key_splits_its_columns_by_the_lines_drawn_so_a_mix_of_long_and_short_entries_fits_whole(tmp_path):
    """60 labels escaped onto several key lines, then 200 of one line: split by entry count, the first column
    took every long entry and the chart could hold only games 25 to 260; split where the drawn lines
    balance, each entry kept whole and in order, all 260 fit."""
    games = archive(tmp_path, 260)
    games[:60] = [dataclasses.replace(game, label="暖" * 40) for game in games[:60]]   # escaped: the key font lacks it
    figure = draw_trend(games)
    entries = key_entries(figure)
    numbers = [int(lines[0].get_gid().removeprefix("key ")) for lines in entries]
    assert numbers == list(range(1, 261)) and sorted(charted_points(figure)) == numbers   # all charted and keyed
    assert [text for text in figure.texts if text.get_gid() == "left out of the key"] == []
    assert {len(lines) for lines in entries[:60]} == {5} and {len(lines) for lines in entries[60:]} == {1}
    columns = {}
    for lines in entries:   # each entry whole in one column, the columns in order
        assert len({line.get_position()[0] for line in lines}) == 1
        columns.setdefault(lines[0].get_position()[0], []).append(len(lines))
    assert len(columns) == 2 and sum(columns[min(columns)]) - sum(columns[max(columns)]) in (0, 1, 2, 3, 4)
    assert figure.get_size_inches()[1] <= evaluate_module.MAX_FIGURE_INCHES
    close_chart(figure)


@pytest.mark.parametrize("sizes, columns", [([], []), ([1, 1, 1], [[1, 1], [1]]), ([1, 1, 1, 1], [[1, 1], [1, 1]]),
                                            ([5, 5, 1, 1, 1, 1, 1, 1, 1, 1], [[5, 5], [1, 1, 1, 1, 1, 1, 1, 1]]),
                                            ([1, 1, 1, 1, 1, 5], [[1, 1, 1, 1, 1], [5]]),
                                            ([5, 1, 1, 1, 1, 1], [[5], [1, 1, 1, 1, 1]]), ([2, 3], [[2], [3]])])
def test_key_columns_keep_entries_whole_and_in_order_with_the_fewest_lines_in_the_fullest(sizes, columns):
    entries = [[f"{index} line {line}" for line in range(size)] for index, size in enumerate(sizes)]
    split, most = evaluate_module._key_columns(entries)
    assert [[len(lines) for lines in column] for column in split] == columns
    assert [lines for column in split for lines in column] == entries
    assert most == max((sum(column) for column in columns), default=0)


def test_the_model_series_of_an_archive_of_a_model_per_game_are_grouped_in_time_proportional_to_it(tmp_path):
    """A distinct model per game once took time growing with the square of the games (1.7 s for 20,000):
    the grey series' games are now told by set membership. 50,000 games take well under a second."""
    games = archive(tmp_path, 50_000, models=[f"model {number}" for number in range(50_000)])
    started = time.perf_counter()
    series = evaluate_module._model_series(games)
    assert time.perf_counter() - started < 2
    assert [name for name, *_ in series] == [*(f"model {number}" for number in range(5)), "other models"]
    assert [len(played) for *_, played in series] == [1, 1, 1, 1, 1, 49_995]
    assert series[-1][3] == games[5:]   # in time order


def test_a_model_keeps_its_colour_and_marker_as_the_charted_games_move_on(tmp_path):
    """Colours and markers go by the order the models first played in the whole archive: model_a, game 1's,
    stays yellow circles and model_b blue squares, whether the chart starts on a game of either."""
    drawn = []
    for count in (600, 601):
        figure = draw_trend(archive(tmp_path, count, models=("model_a", "model_b")))
        numbers = [int(lines[0].get_gid().removeprefix("key ")) for lines in key_entries(figure)]
        lines = figure.axes[0].get_lines()
        drawn.append((numbers[0] % 2, {name: (line.get_color(), line.get_marker())
                                       for name, line in zip(legend_names(figure), lines, strict=True)}))
        close_chart(figure)
    assert {starts_on for starts_on, _ in drawn} == {0, 1}   # one chart starts on a game of each model
    for _, looks in drawn:
        assert looks == {"model_a": (evaluate_module.MODEL_COLOURS[0], "o"),
                         "model_b": (evaluate_module.MODEL_COLOURS[1], "s")}


def charted_points(figure) -> list[float]:
    """The game numbers of every point the chart draws, in the order its lines draw them."""
    return [x for line in figure.axes[0].get_lines() for x in line.get_xdata()]


@pytest.mark.parametrize("count", [600, 10_000])
def test_a_large_archive_charts_and_keys_the_latest_games_within_the_charts_largest_size(tmp_path, count):
    """Every point drawn has its game's label in the key; games that do not fit are neither charted nor keyed,
    and the report lists them (600 games of short labels once drew 600 points but keyed only 532)."""
    first = read_game(game_csv(tmp_path, "1.csv", label="dim lamp", **scored(10, 9)))
    models = wide_and_alike_models()
    games = [dataclasses.replace(first, path=tmp_path / f"{number}.csv", started=STARTED + 60 * number,
                                 label=f"lamp {number % 7}", model=models[(number - 1) % len(models)])
             for number in range(1, count + 1)]
    figure = draw_trend(games)
    figure.canvas.draw()
    entries = key_entries(figure)
    numbers = [int(lines[0].get_gid().removeprefix("key ")) for lines in entries]
    names = legend_names(figure)
    assert len(set(names)) == len(models)   # every model told apart, each within its column
    # in the order the models first played in the whole archive, a tag naming the model's first charted
    # game, which the key lists
    firsts = [next(number for number in numbers if games[number - 1].model == model) for model in models]
    tagged = [name.endswith(f" (from game {number})") for number, name in zip(firsts, names, strict=True)]
    assert tagged.count(True) >= 2
    boxes = text_boxes(figure, figure.legends[0].get_texts())
    assert all(box.x0 >= 0 and box.x1 <= figure.bbox.width for box in boxes)
    assert figure.legends[0].get_window_extent().x1 <= figure.bbox.width
    assert figure.dpi == 150 and figure.get_size_inches()[0] == 12
    assert figure.get_size_inches()[1] <= evaluate_module.MAX_FIGURE_INCHES
    assert numbers == list(range(numbers[0], count + 1)) and 100 < len(numbers) < count   # the latest that fit
    points = charted_points(figure)
    assert sorted(points) == numbers   # one point per game keyed, and none for a game left out of the key
    assert figure.axes[0].get_xlim() == (numbers[0] - 0.5, count + 0.5)
    for number, lines in zip(numbers, entries, strict=True):   # each as the report's game column numbers it
        assert lines[0].get_text().startswith(f"{number:>3}  {started_text(games[number - 1].started)}  ")
        assert lines[0].get_text().endswith(games[number - 1].label)
    [note] = [text for text in figure.texts if text.get_gid() == "left out of the key"]
    assert note.get_text() == (f"Games 1 to {numbers[0] - 1} are not charted or listed here, so the chart stays a "
                               "size that can be drawn; the report lists every game.")
    report = games_report(games, []).splitlines()
    assert report[numbers[0]].split()[:4] == [str(numbers[0]), *started_text(games[numbers[0] - 1].started).split(),
                                              "lamp"]
    close_chart(figure)
    png = evaluate_module._trend_png(games)   # drawn in full, within the pixel budget
    width, height = struct.unpack(">II", png[16:24])
    assert width <= 1800 and height <= evaluate_module.MAX_FIGURE_INCHES * 150


def renderers_made(monkeypatch) -> list[tuple[int, int]]:
    """The width and height of every Agg renderer made from now on, as it is made: before it draws."""
    from matplotlib.backends.backend_agg import RendererAgg

    made, make = [], RendererAgg.__init__

    def recorded(self, width, height, dpi):
        made.append((int(width), int(height)))
        make(self, width, height, dpi)

    monkeypatch.setattr(RendererAgg, "__init__", recorded)
    return made


@pytest.mark.parametrize("lowest", [(10, 9), (10, -90), (1, -9_999), (1, -125_000), (1, -999_999)],
                         ids=["90%", "-900%", "-999,900%", "-12,500,000%", "-99,999,900%"])
def test_every_accuracy_tick_label_stays_inside_the_saved_chart(tmp_path, lowest):
    from matplotlib.transforms import Bbox

    game_csv(tmp_path, "1.csv", label="dim lamp", started_wall=STARTED, **scored(10, 10))
    game_csv(tmp_path, "2.csv", label="daylight", started_wall=STARTED + 60, **scored(*lowest))
    games, skipped = read_games(tmp_path)
    assert skipped == [] and games[1].accuracy == lowest[1] / lowest[0]   # a score the report accepts
    figure = draw_trend(games)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    axes = figure.axes[0]
    bottom, top = axes.get_ylim()
    shown = [label for label, at in zip(axes.get_yticklabels(), axes.get_yticks(), strict=True)
             if bottom <= at <= top and label.get_visible() and label.get_text()]
    assert len(shown) >= 2
    assert all(len(label.get_text()) <= 8 for label in shown)   # e.g. "−100M%", "−12.5M%"
    # what the export keeps: what is drawn, padded, within the figure (_trend_png)
    edge = Bbox.from_bounds(0, 0, *figure.get_size_inches())
    crop = Bbox.intersection(figure.get_tightbbox(renderer).padded(evaluate_module.CHART_PAD_INCHES), edge)
    for label in shown:
        box = label.get_window_extent(renderer)
        assert box.x0 >= crop.x0 * figure.dpi and box.x1 <= crop.x1 * figure.dpi, label.get_text()
        assert box.y0 >= crop.y0 * figure.dpi and box.y1 <= crop.y1 * figure.dpi, label.get_text()
    close_chart(figure)


def test_a_chart_of_games_without_a_score_has_a_percentage_scale_and_a_note(tmp_path):
    game_csv(tmp_path, "1.csv", counted=0, wrong=0, missed=0)
    games, skipped = read_games(tmp_path)
    assert skipped == [] and games[0].accuracy is None
    figure = draw_trend(games)
    figure.canvas.draw()
    axes = figure.axes[0]
    bottom, top = axes.get_ylim()
    shown = [label.get_text() for label, at in zip(axes.get_yticklabels(), axes.get_yticks(), strict=True)
             if bottom <= at <= top]
    assert (bottom, top) == (0, 100)
    assert shown == ["0%", "20%", "40%", "60%", "80%", "100%"]   # each tick labelled once, none alike
    assert [text.get_text() for text in axes.texts] == ["No game counted a real card."]
    assert axes.get_lines() == []
    close_chart(figure)


@pytest.mark.parametrize("value, text", [(95, "95%"), (0, "0%"), (-250, "−250%"), (9_999, "9999%"),
                                         (-12_500, "−12.5k%"), (-1_250_000, "−1.25M%"),
                                         (-100_000_000, "−100M%")])
def test_accuracy_ticks_are_labelled_compactly(value, text):
    import matplotlib

    with matplotlib.rc_context({"axes.unicode_minus": True}):
        assert evaluate_module._percent_tick(value) == text


@pytest.mark.parametrize("settings", [{}, {"savefig.dpi": 240},
                                      {"savefig.dpi": 240, "savefig.bbox": "tight", "savefig.pad_inches": 2}],
                         ids=["default export", "export at 240 dpi", "tight export at 240 dpi, padded"])
@pytest.mark.parametrize("names", ["fitted", "uncut, drawn past the edge"])
def test_the_saved_chart_and_every_renderer_stay_within_the_figure(tmp_path, monkeypatch, settings, names):
    import matplotlib

    first = read_game(game_csv(tmp_path, "1.csv", **scored(10, 9)))
    models = wide_and_alike_models()
    games = [dataclasses.replace(first, path=tmp_path / f"{number}.csv", started=STARTED + 60 * number,
                                 model=models[number % len(models)]) for number in range(1, 6)]
    if names.startswith("uncut"):   # the legend's names as they are, as the full-name fallback once drew them
        monkeypatch.setattr(evaluate_module, "_legend_names", lambda names, firsts, fits: names)
    expected = struct.unpack(">II", evaluate_module._trend_png(games)[16:24])   # under Matplotlib's defaults
    figures, made = [], renderers_made(monkeypatch)
    draw = evaluate_module.draw_trend
    monkeypatch.setattr(evaluate_module, "draw_trend", lambda games: figures.append(draw(games)) or figures[-1])
    with matplotlib.rc_context(settings):
        png = evaluate_module._trend_png(games)
    [figure] = figures
    most_wide, most_high = (round(inches * 150) for inches in figure.get_size_inches())
    assert most_wide == 1800 and most_high <= evaluate_module.MAX_FIGURE_INCHES * 150
    assert made and all(wide <= most_wide and high <= most_high for wide, high in made)   # the renderers' budget
    assert struct.unpack(">II", png[16:24]) == expected   # 150 pixels per inch, whatever the settings say
    assert expected[0] <= most_wide and expected[1] <= most_high


@posix_only
@pytest.mark.parametrize("failure", [ValueError("Image size of 1800x150962 pixels is too large. It must be less "
                                                "than 2^16 in each direction."), MemoryError()])
def test_a_chart_the_renderer_cannot_draw_is_reported_as_not_saved(tmp_path, monkeypatch, capsys, failure):
    from matplotlib.figure import Figure

    game_csv(tmp_path, "1.csv")
    chart = tmp_path / "trend.png"
    chart.write_bytes(b"old chart")

    def cannot_draw(*args, **kwargs):
        raise failure

    monkeypatch.setattr(Figure, "savefig", cannot_draw)
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    assert str(stopped.value) == (f"cannot save {chart}: the chart could not be drawn ({failure}); the old chart, "
                                  "if any, is kept")
    assert "dim lamp" in capsys.readouterr().out   # after the report
    assert chart.read_bytes() == b"old chart"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.csv", "trend.png"]


def test_games_mode_exits_with_1_after_reporting_when_a_file_was_skipped(tmp_path, monkeypatch, capsys):
    game_csv(tmp_path, "good.csv")
    (tmp_path / "stray.csv").write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--games-dir", str(tmp_path))
    out = capsys.readouterr().out
    assert exit_status(stopped) == 1
    assert "dim lamp" in out and "skipped stray.csv: no figure section" in out
    assert_charted(tmp_path)


def test_games_mode_cannot_be_combined_with_log_or_expected(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit) as stopped:
        games_main(monkeypatch, "--log", "x.csv")
    assert stopped.value.code == 2 and "--games" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--log", "x.csv"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2 and "--expected" in capsys.readouterr().err
