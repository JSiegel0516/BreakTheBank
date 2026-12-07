import csv

import numpy as np
import pytest

from cardReader.gameLog import GameLog, parse_card_name, save_csv
from cardReader.gameSummary import (
    ROUND_LABEL_INCHES,
    count_by_round_lines,
    header_lines,
    kind_value,
    mark_rows,
    render_png,
    results_rows,
    round_ticks,
    system_runs,
    tiles,
    tip_lines,
)
from cardReader.shoeLog import HandRecord, ShoeRound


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


def test_a_game_keeps_the_closed_rounds_of_every_shoe_it_spans():
    game = started()
    first_shoe = [ShoeRound(1, 2, 2.1, 3), ShoeRound(2, -1, -1.0, 2)]
    game.observe(["KS"], [], None, 1.0, rounds=first_shoe)
    game.archive(["KS"], rounds=first_shoe)                               # Shift+R mid-game
    game.observe(["AH"], [], None, 2.0, rounds=[])                        # the new shoe has no closed round yet
    game.observe(["AH", "2C"], [], None, 3.0, rounds=[ShoeRound(1, 0, 0.0, 1)])
    assert game.shoe_rounds() == [
        {"shoe": 1, "round": 1, "running": 2, "true": 2.1, "hands": 3, "system": "Hi-Lo"},
        {"shoe": 1, "round": 2, "running": -1, "true": -1.0, "hands": 2, "system": "Hi-Lo"},
        {"shoe": 2, "round": 1, "running": 0, "true": 0.0, "hands": 1, "system": "Hi-Lo"},
    ]
    # closed since the last frame, after the page switched to Uston APC
    summary = game.end(4.0, rounds=[ShoeRound(1, 0, 0.0, 1), ShoeRound(2, 3, 3.25, 2, "uston_apc")])
    assert summary["shoe_rounds"][-1] == {"shoe": 2, "round": 2, "running": 3, "true": 3.25, "hands": 2,
                                          "system": "Uston APC"}
    assert summary["shoe_rounds"] == game.shoe_rounds()
    # the summary's Count by round panel: one pair of lines per shoe, each from a round-0 point at 0
    assert count_by_round_lines(summary) == [
        {"shoe": 1, "rounds": [0, 1, 2], "true": [0.0, 2.1, -1.0], "running": [0, 2, -1],
         "systems": ["Hi-Lo"] * 3},
        {"shoe": 2, "rounds": [0, 1, 2], "true": [0.0, 0.0, 3.25], "running": [0, 0, 3],
         "systems": ["Hi-Lo", "Hi-Lo", "Uston APC"]},
    ]
    assert started().shoe_rounds() == []                                  # a new game starts afresh


def test_end_takes_the_current_shoes_cards_as_they_stand_and_keeps_the_earlier_shoes_and_brightness():
    game = started()
    game.observe(["KS", "6H"], [], np.full((360, 640, 3), 80, np.uint8), 1.0)
    game.archive(["KS", "6H"])                                              # Shift+R mid-game
    game.observe(["AH", "2C"], [], np.full((360, 640, 3), 100, np.uint8), 2.0)
    summary = game.end(3.0, counted=["AH"])                                 # 2C undone since the last frame
    assert game.counted() == ["KS", "6H", "AH"] and summary["counted"] == 3
    assert summary["running_read"] == -1 and summary["brightness"] == 90.0  # Hi-Lo: -1 +1 -1; (80 + 100) / 2


def test_archive_without_rounds_keeps_the_rounds_last_observed_and_an_empty_list_means_none_closed():
    game = started()
    game.observe(["KS"], [], None, 1.0, rounds=[ShoeRound(1, -1, -1.02, 1)])
    game.archive(["KS"])                                                  # rounds omitted: those last observed
    assert [(r["shoe"], r["round"], r["running"]) for r in game.shoe_rounds()] == [(1, 1, -1)]
    game.observe(["AH"], [], None, 2.0, rounds=[ShoeRound(1, -1, -1.02, 1)])   # a stale list from the shoe before
    game.archive(["AH"], rounds=[])                                       # explicitly: this shoe closed no round
    assert [(r["shoe"], r["round"], r["running"]) for r in game.shoe_rounds()] == [(1, 1, -1)]


def test_nothing_is_observed_or_archived_outside_a_game():
    game = GameLog()
    game.observe(["KS"], [], None, 1.0, rounds=[ShoeRound(1, -1, -1.0, 1)])
    game.archive(["KS"], rounds=[ShoeRound(1, -1, -1.0, 1)])
    assert game.counted() == [] and game.round == 0 and game.shoe_rounds() == []


def test_the_summary_is_saved_as_a_png_and_a_csv(tmp_path):
    game = started(decks=2)
    first_shoe = [ShoeRound(1, 2, 2.1, 3), ShoeRound(2, -1, -1.0, 2)]
    game.observe(["6H", "KS"] * 5, object(), None, 1.0, rounds=first_shoe)
    game.add("wrong", read="6H", true="9H", order=4, seat="P1")
    game.add("missed", true="AC")
    game.archive(["6H", "KS"] * 5, rounds=first_shoe)
    game.observe([], object(), None, 2.0, rounds=[ShoeRound(1, 0, 0.0, 1, "uston_apc")])
    summary = game.end(now=65.0)
    png, table = tmp_path / "games" / "g.png", tmp_path / "games" / "g.csv"
    render_png(summary, png)
    save_csv(summary, table)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    rows = list(csv.reader(table.open()))
    assert rows[0] == ["id", "kind", "read", "true", "order", "seat", "round", "seconds"]
    assert rows[1][1:6] == ["wrong", "6H", "9H", "4", "P1"] and rows[2][1:4] == ["missed", "", "AC"]
    assert rows[3] == [] and rows[4] == ["figure", "value"]
    figure_rows = rows[5:rows.index([], 5)]                      # up to the blank row before the rounds table
    figures = dict(figure_rows)
    assert (figures["counted"], figures["correct"], figures["label"]) == ("10", "9", "dim lamp")
    assert "shoe_rounds" not in figures and "marks" not in figures
    rounds_at = rows.index([], 5) + 1
    assert figures["count_system"] == "Hi-Lo"                     # the system the game started in
    assert "seat_results" not in figures and "tips" not in figures
    # the approved five columns; each round's system (Uston APC for the last) stays in the summary for the PNG
    assert rows[rounds_at] == ["shoe", "round", "running", "true", "hands"]
    results_at = rows.index([], rounds_at) + 1
    assert rows[rounds_at + 1:results_at - 1] == [["1", "1", "2", "2.1", "3"], ["1", "2", "-1", "-1.0", "2"],
                                                  ["2", "1", "0", "0.0", "1"]]
    assert summary["shoe_rounds"][-1]["system"] == "Uston APC"
    # then the results by seat and the tip figures: none, since these rounds hold no hand records
    assert rows[results_at:] == [SEAT_COLUMNS, [], ["tips", "value"], ["hands", "0"], ["followed", "0"],
                                 ["followed_units", "0.0"], ["ignored_units", "0.0"]]


SEAT_COLUMNS = ["seat", "hands", "wins", "blackjacks", "pushes", "losses", "busts", "unsettled", "units"]


def test_the_summary_sums_the_results_by_seat_and_the_tip_figures_over_every_shoe_and_saves_them(tmp_path):
    game = started()
    first = [ShoeRound(1, 0, 0.0, 2, records=[HandRecord("P1", None, "win", followed=True),
                                             HandRecord("P2", None, "lose", followed=False)])]
    game.observe(["KS"], object(), None, 1.0, rounds=first)
    game.archive(["KS"], rounds=first)                                    # Shift+R mid-game keeps the hands
    second = [ShoeRound(1, 0, 0.0, 2, records=[HandRecord("P1", 1, "bust", doubled=True),
                                              HandRecord("P1", 2, None, followed=True)])]
    summary = game.end(2.0, rounds=second)
    assert summary["seat_results"] == [
        {"seat": "P1", "hands": 3, "wins": 1, "blackjacks": 0, "pushes": 0, "losses": 1, "busts": 1, "unsettled": 1,
         "units": -1.0},
        {"seat": "P2", "hands": 1, "wins": 0, "blackjacks": 0, "pushes": 0, "losses": 1, "busts": 0, "unsettled": 0,
         "units": -1.0}]
    assert summary["tips"] == {"hands": 3, "followed": 2, "followed_units": 1.0, "ignored_units": -1.0}
    assert results_rows(summary) == [["P1", "3", "1-0-1", "\u22121"], ["P2", "1", "0-0-1", "\u22121"]]
    assert tip_lines(summary) == ["Tips followed on 2 of 3 hands (67%)", "followed +1 unit", "ignored \u22121 unit"]

    table = tmp_path / "g.csv"
    save_csv(summary, table)
    render_png(summary, tmp_path / "g.png")
    rows = list(csv.reader(table.open()))
    rounds_at = rows.index(["shoe", "round", "running", "true", "hands"])
    assert rows[rounds_at + 1:] == [["1", "1", "0", "0.0", "2"], ["2", "1", "0", "0.0", "2"], [],
                                    SEAT_COLUMNS, ["P1", "3", "1", "0", "0", "1", "1", "1", "-1.0"],
                                    ["P2", "1", "0", "0", "0", "1", "0", "0", "-1.0"], [],
                                    ["tips", "value"], ["hands", "3"], ["followed", "2"], ["followed_units", "1.0"],
                                    ["ignored_units", "-1.0"]]
    assert (tmp_path / "g.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_game_with_no_recorded_hand_says_so_on_the_summary():
    summary = started().end(now=5.0)
    assert summary["seat_results"] == [] and results_rows(summary) == []
    assert tip_lines(summary) == ["No hand scored against the tips."]


def test_a_summary_saved_before_rounds_were_kept_exports_with_no_rounds_beside_a_two_shoe_game(tmp_path):
    game = started()
    game.observe(["6H", "KS"], object(), None, 1.0, rounds=[ShoeRound(1, 0, 0.0, 2)])
    game.add("missed", true="AC")
    game.archive(["6H", "KS"])
    game.observe(["AH"], object(), None, 2.0, rounds=[ShoeRound(1, -1, -1.0, 1)])
    current = game.end(now=30.0)
    old_fields = ("shoe_rounds", "seat_results", "tips")                   # GameLog.end's fields before each was kept
    previous = {name: value for name, value in current.items() if name not in old_fields}
    assert [lines["shoe"] for lines in count_by_round_lines(current)] == [1, 2]
    assert count_by_round_lines(previous) == [] and results_rows(previous) == []
    for name, summary in [("current", current), ("previous", previous)]:
        render_png(summary, tmp_path / f"{name}.png")
        save_csv(summary, tmp_path / f"{name}.csv")
        assert (tmp_path / f"{name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    current_rows = list(csv.reader((tmp_path / "current.csv").open()))
    previous_rows = list(csv.reader((tmp_path / "previous.csv").open()))
    header_at = current_rows.index(["shoe", "round", "running", "true", "hands"])
    assert previous_rows[:header_at + 1] == current_rows[:header_at + 1]   # the same marks and figures
    assert current_rows[header_at + 1:header_at + 3] == [["1", "1", "0", "0.0", "2"], ["2", "1", "-1", "-1.0", "1"]]
    # the old summary gets the rounds and seat headers alone, and zero tip figures
    assert previous_rows[header_at:] == [["shoe", "round", "running", "true", "hands"], [], SEAT_COLUMNS, [],
                                         ["tips", "value"], ["hands", "0"], ["followed", "0"],
                                         ["followed_units", "0.0"], ["ignored_units", "0.0"]]


def long_game(shoes, rounds):
    """A summary of `shoes` shoes with `rounds` closed rounds each."""
    entries = [{"shoe": shoe, "round": number, "running": number % 5 - 2, "true": (number % 5 - 2) / 2, "hands": 2,
                "system": "Hi-Lo"} for shoe in range(1, shoes + 1) for number in range(1, rounds + 1)]
    return {"shoe_rounds": entries}


def test_every_round_is_labelled_while_the_labels_fit():
    ticks = round_ticks(count_by_round_lines(long_game(2, 3)), width_inches=10.68)
    assert ticks == [(1, "R1"), (2, "R2"), (3, "R3"), (6, "R1"), (7, "R2"), (8, "R3")]   # slot 4 is the gap


def test_crowded_rounds_are_labelled_every_few_rounds_far_enough_apart():
    shoes = count_by_round_lines(long_game(6, 12))
    ticks = round_ticks(shoes, width_inches=10.68)
    slot_inches = 10.68 / (6 * 13 + 5)                         # 78 points and 5 gap slots, half a slot either side
    assert {label for _, label in ticks} == {"R3", "R6", "R9", "R12"}
    gaps = [(right - left) * slot_inches for (left, _), (right, _) in zip(ticks, ticks[1:], strict=False)]
    assert min(gaps) >= ROUND_LABEL_INCHES


def test_the_summarys_round_labels_never_overlap_however_long_the_game(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cardReader.gameSummary import _draw_count_by_round

    for shoes, rounds in [(1, 1), (1, 40), (6, 12), (3, 60)]:
        figure = plt.figure(figsize=(12, 10.7), dpi=150)
        axes = figure.add_axes((0.07, 0.2, 0.89, 0.15))
        _draw_count_by_round(axes, long_game(shoes, rounds))
        figure.canvas.draw()
        boxes = [label.get_window_extent() for label in axes.get_xticklabels() if label.get_text()]
        assert boxes
        assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:], strict=False)), (shoes, rounds)
        assert len(axes.lines) >= 2 * shoes and all(len(line.get_xdata()) == rounds + 1 for line in axes.lines[:2])
        plt.close(figure)


def draw_panel(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cardReader.gameSummary import _draw_count_by_round

    figure = plt.figure(figsize=(12, 10.7), dpi=150)
    axes = figure.add_axes((0.07, 0.2, 0.89, 0.15))
    _draw_count_by_round(axes, summary)
    figure.canvas.draw()
    return figure, axes


def close(figure):
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_a_counting_system_change_breaks_the_lines_and_is_named_on_the_panel():
    assert system_runs(["Hi-Lo", "Hi-Lo", "Uston APC", "Uston APC", "Hi-Lo"]) == [(0, 2), (2, 4), (4, 5)]
    assert system_runs(["Hi-Lo"]) == [(0, 1)]
    summary = {"shoe_rounds": [{"shoe": 1, "round": 1, "running": -1, "true": -1.0, "hands": 1, "system": "Hi-Lo"},
                               {"shoe": 1, "round": 2, "running": -3, "true": -6.12, "hands": 1,
                                "system": "Uston APC"}]}
    figure, axes = draw_panel(summary)
    plotted = [line for line in axes.lines if line.get_label() in ("True count", "Running count")]
    # Hi-Lo from round 0 to round 1, then Uston APC alone at round 2: no line joins -1 to -3
    assert [list(line.get_xdata()) for line in plotted] == [[0, 1], [0, 1], [2], [2]]
    assert [line.get_xdata()[0] for line in axes.lines if line.get_linestyle() == ":"] == [1.5]
    assert [text.get_text() for text in axes.texts] == ["Hi-Lo", "Uston APC"]   # the first system, then the switch
    close(figure)


def shoes_in(*systems):
    """A summary with one closed round in each shoe, shoe n counted in systems[n - 1]."""
    return {"shoe_rounds": [{"shoe": shoe, "round": 1, "running": -1, "true": -1.0, "hands": 1, "system": system}
                            for shoe, system in enumerate(systems, start=1)]}


def test_a_counting_system_change_at_a_new_shoe_is_named_with_the_new_shoe():
    figure, axes = draw_panel(shoes_in("Hi-Lo", "Uston APC", "Uston APC"))
    # the first system is named where the lines start; the second shoe's caption names its new system,
    # and the third shoe, in the same system as the one before it, is just a new shoe
    assert [text.get_text() for text in axes.texts] == ["Hi-Lo", "new shoe · Uston APC", "new shoe"]
    close(figure)
    figure, axes = draw_panel(shoes_in("Hi-Lo", "Hi-Lo"))
    assert [text.get_text() for text in axes.texts] == ["Hi-Lo", "new shoe"]
    close(figure)


def test_equal_true_and_running_counts_both_stay_visible():
    summary = {"shoe_rounds": [{"shoe": 1, "round": 1, "running": 0, "true": 0.0, "hands": 2, "system": "Hi-Lo"}]}
    figure, axes = draw_panel(summary)
    true, running = axes.lines[:2]
    assert list(true.get_ydata()) == list(running.get_ydata()) == [0, 0]      # a balanced first round
    # the running line is dashed with smaller square markers, drawn over the solid true line with round ones
    assert (true.get_linestyle(), true.get_marker()) == ("-", "o")
    assert running.get_linestyle() == "--" and running.get_marker() == "s"
    assert running.get_markersize() < true.get_markersize() and running.get_zorder() >= true.get_zorder()
    assert axes.lines.index(running) > axes.lines.index(true)
    (zero,) = [line for line in axes.lines if list(line.get_ydata()) == [0, 0] and line not in (true, running)]
    assert zero.get_zorder() < true.get_zorder()                               # the zero line lies under both
    close(figure)


def test_a_game_without_a_closed_round_saves_an_empty_rounds_table_and_draws_the_png(tmp_path):
    game = started()
    game.observe(["6H"], object(), None, 1.0)
    summary = game.end(now=5.0)
    render_png(summary, tmp_path / "g.png")
    save_csv(summary, tmp_path / "g.csv")
    rows = list(csv.reader((tmp_path / "g.csv").open()))
    rounds_at = rows.index(["shoe", "round", "running", "true", "hands"])
    assert rows[rounds_at - 1] == [] and rows[rounds_at + 1] == []    # the header alone, then the seats table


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


@pytest.mark.parametrize(("decks", "shown"), [(1, "\u2013"), (2, "0")])
def test_a_one_deck_summary_shows_a_dash_for_double_counts_which_cannot_happen(decks, shown, tmp_path):
    game = started(decks)
    game.observe(["KH"], object(), None, 1.0)
    summary = game.end(now=5.0)
    assert kind_value(summary, "double") == shown and kind_value(summary, "wrong") == "0"
    assert ("\u2013" if decks == 1 else "0", "double count") in tiles(summary)
    render_png(summary, tmp_path / "game.png")                       # the bar chart labels the slot the same way
    assert (tmp_path / "game.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
