import csv

import numpy as np
import pytest

from cardReader.gameLog import GameLog, parse_card_name, save_csv
from cardReader.gameSummary import header_lines, mark_rows, render_png, tiles


@pytest.mark.parametrize(("typed", "name"), [("ah", "AH"), ("AH", "AH"), (" 10d ", "10D"), ("td", "10D"),
                                             ("Qs", "QS"), ("back", "BACK"), ("1h", None), ("ahh", None),
                                             ("", None), ("10", None), ("zz", None)])
def test_a_card_name_is_read_in_any_case(typed, name):
    assert parse_card_name(typed) == name


def started(decks=1, label="dim lamp"):
    game = GameLog()
    game.start(decks, label, "model_5", "auto", "hi_lo", now=0.0, wall=1_800_000_000.0)
    return game


def test_marks_score_the_game_and_correct_the_running_count():
    game = started(decks=2)
    counted = ["6H", "KS", "2C", "KS", "5D", "AC", "9S", "3H", "QD", "4C"] * 4   # Hi-Lo +1 each ten: +4
    game.observe(counted, object(), np.full((360, 640, 3), 90, np.uint8), now=1.0)
    game.add("wrong", read="6H", true="9H", order=4, seat="P1", now=60)
    game.add("double", read="KS", order=2, seat="dealer", now=120)
    game.add("phantom", read="2C", now=200)
    game.add("missed", true="AC", now=300)
    assert game.tally() == {"counted": 40, "wrong": 1, "double": 1, "phantom": 1, "missed": 1}

    summary = game.end(now=840.0)
    assert (summary["real"], summary["correct"]) == (39, 37)              # 40 - 1 - 1 + 1, and 40 - 1 - 1 - 1
    assert summary["accuracy"] == pytest.approx(37 / 39)
    # 6H (+1) was really 9H (0), the extra KS (-1) and the 2C (+1) were not cards, and an AC (-1) was missed
    assert (summary["running_read"], summary["running_corrected"]) == (4, 2)
    assert (summary["brightness"], summary["seconds"], summary["decks"]) == (90.0, 840.0, 2)
    assert [mark["kind"] for mark in summary["marks"]] == ["wrong", "double", "phantom", "missed"]
    assert game.running is False and game.last_summary is summary


def test_a_game_with_nothing_counted_has_no_accuracy():
    assert started().end(now=5.0)["accuracy"] is None


def test_marks_need_their_names_and_can_be_cleared_or_undone():
    game = started()
    with pytest.raises(ValueError, match="real card"):
        game.add("wrong", read="6H")
    with pytest.raises(ValueError, match="real card"):
        game.add("missed", true="ZZ")
    with pytest.raises(ValueError, match="counted"):
        game.add("double")
    with pytest.raises(ValueError, match="unknown"):
        game.add("lost", read="6H")
    first = game.add("double", read="KS")
    second = game.add("phantom", read="2C")
    assert game.clear(first.id) and not game.clear(first.id)
    assert game.undo() is second and game.undo() is None and game.marks == []


def test_each_new_round_list_is_a_new_round_and_a_new_shoe_keeps_the_cards_counted_before():
    game = started()
    first, second = [], []
    game.observe(["KS"], first, None, 1.0)
    game.observe(["KS", "2C"], first, None, 2.0)
    assert game.add("double", read="2C").round == 1
    game.observe(["KS", "2C", "5D"], second, None, 3.0)
    assert game.add("phantom", read="5D").round == 2
    game.archive(["KS", "2C", "5D"])                                   # Shift+R mid-game
    game.observe(["AH"], second, None, 4.0)
    assert game.counted() == ["KS", "2C", "5D", "AH"]


def test_nothing_is_observed_or_archived_outside_a_game():
    game = GameLog()
    game.observe(["KS"], [], None, 1.0)
    game.archive(["KS"])
    assert game.counted() == [] and game.round == 0


def test_the_summary_is_saved_as_a_png_and_a_csv(tmp_path):
    game = started(decks=2)
    game.observe(["6H", "KS"] * 5, object(), None, 1.0)
    game.add("wrong", read="6H", true="9H", order=4, seat="P1")
    game.add("missed", true="AC")
    summary = game.end(now=65.0)
    png, table = tmp_path / "games" / "g.png", tmp_path / "games" / "g.csv"
    render_png(summary, png)
    save_csv(summary, table)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    rows = list(csv.reader(table.open()))
    assert rows[0] == ["id", "kind", "read", "true", "order", "seat", "round", "seconds"]
    assert rows[1][1:6] == ["wrong", "6H", "9H", "4", "P1"] and rows[2][1:4] == ["missed", "", "AC"]
    figures = dict(row for row in rows[4:] if len(row) == 2)
    assert (figures["counted"], figures["correct"], figures["label"]) == ("10", "9", "dim lamp")


def test_the_summary_text_names_the_game_and_lists_each_mark():
    game = started(decks=2)
    game.observe(["6H"], object(), None, 1.0)
    game.add("wrong", read="6H", true="9H", order=1, seat="P1")
    summary = game.end(now=125.0)
    title, details = header_lines(summary)
    assert "2 decks" in title and title.endswith("dim lamp")
    assert "model_5" in details and "2 min 05 s" in details
    assert tiles(summary)[:3] == [("0.0%", "accuracy"), ("1", "counted"), ("0", "correct")]
    assert mark_rows(summary) == [["round 1", "#1 (P1)", "6H", "9H", "Wrong card"]]
