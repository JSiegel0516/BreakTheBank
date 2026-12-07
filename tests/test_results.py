import csv

from cardReader.gameLog import GameLog, save_csv
from cardReader.resultsDashboard import (
    DEALER,
    SavedGame,
    Tally,
    all_tallies,
    bar_note,
    game_label,
    read_saved_games,
    render_results,
    seat_tallies,
    share_label,
    win_shares,
)
from cardReader.shoeLog import HandRecord, ShoeRound
from cardReader.sidebar import server as server_module

PNG = b"\x89PNG\r\n\x1a\n"


def seat(name, hands, wins, blackjacks, pushes, losses, busts, unsettled=0, units=0.0):
    return {"seat": name, "hands": hands, "wins": wins, "blackjacks": blackjacks, "pushes": pushes,
            "losses": losses, "busts": busts, "unsettled": unsettled, "units": units}


def saved_game(folder, stem, results):
    """Save a one-round-per-result game with P1 and P2 to folder as stem.csv; returns its summary."""
    game = GameLog()
    game.start(decks=1, label="dim lamp", model="model_5", preprocess="auto", count_system="hi_lo", now=0.0,
               wall=1_765_000_000)
    rounds = [ShoeRound(i + 1, 0, 0.0, 2, records=[HandRecord("P1", None, p1), HandRecord("P2", None, p2)])
              for i, (p1, p2) in enumerate(results)]
    game.observe([], object(), None, 1.0, rounds=rounds)
    summary = game.end(60.0, rounds=rounds)
    save_csv(summary, folder / f"{stem}.csv")
    return summary


def test_the_dealer_mirrors_every_players_hands_and_comes_first():
    tallies = seat_tallies([seat("P2", 4, 1, 0, 1, 2, 1), seat("P1", 5, 3, 1, 0, 1, 1, unsettled=1)])
    assert list(tallies) == [DEALER, "P1", "P2"]
    assert tallies["P1"] == Tally(hands=5, wins=3, win_slice=1, pushes=0, losses=1, loss_slice=1)
    # its wins are the players' losses (their busts darker), its losses their wins (their blackjacks darker)
    assert tallies[DEALER] == Tally(hands=9, wins=3, win_slice=2, pushes=1, losses=4, loss_slice=1)
    assert (tallies["P1"].settled, tallies[DEALER].settled) == (4, 8)   # an unsettled hand is in hands only
    assert seat_tallies([]) == {}


def test_saved_games_are_read_back_oldest_first_by_seat_position(tmp_path, capsys):
    saved_game(tmp_path, "2026-12-02_100000", [("win", "lose"), ("blackjack", "push")])
    saved_game(tmp_path, "2026-12-01_100000", [("bust", "win")])
    (tmp_path / "2026-11-30_100000_old.csv").write_text("id,kind\n\nfigure,value\naccuracy,1.0\n")
    broken = tmp_path / "2026-12-03_100000_broken.csv"
    with broken.open("w", newline="") as file:
        csv.writer(file).writerows([["seat", "hands", "wins", "blackjacks", "pushes", "losses", "busts",
                                     "unsettled", "units"], ["P1", "two", "0", "0", "0", "0", "0", "0", "0"]])
    games = read_saved_games(tmp_path)
    assert [game.name for game in games] == ["2026-11-30_100000_old", "2026-12-01_100000", "2026-12-02_100000"]
    assert games[0].seats == []                                     # saved before results were kept
    assert games[2].seats[0] == seat("P1", 2, 2, 1, 0, 0, 0, units=2.5)
    assert "skipping 2026-12-03_100000_broken.csv" in capsys.readouterr().out
    totals = all_tallies(games)
    assert totals["P1"] == Tally(hands=3, wins=2, win_slice=1, pushes=0, losses=1, loss_slice=1)
    assert totals["P2"] == Tally(hands=3, wins=1, win_slice=0, pushes=1, losses=1, loss_slice=0)
    assert totals[DEALER].hands == 6


def test_the_win_share_by_game_skips_games_without_a_settled_hand():
    games = [SavedGame("2026-11-30_100000_old", []),
             SavedGame("2026-12-01_100000", [seat("P1", 2, 1, 0, 0, 1, 0)]),
             SavedGame("2026-12-02_100000", [seat("P1", 4, 3, 0, 0, 1, 0), seat("P2", 1, 0, 0, 0, 0, 0, unsettled=1)])]
    names, shares = win_shares(games)
    assert names == ["2026-12-01_100000", "2026-12-02_100000"]
    assert shares == {DEALER: [(0, 0.5), (1, 0.25)], "P1": [(0, 0.5), (1, 0.75)]}   # P2 settled nothing


def test_bars_are_labelled_with_share_and_count_and_noted_with_hands_and_slices():
    assert share_label(4, 8) == "50% (4)" and share_label(1, 3) == "33% (1)"
    player = Tally(hands=9, wins=5, win_slice=1, pushes=1, losses=2, loss_slice=1)
    assert bar_note("P1", player) == ("9 hands · 5-1-2 · 1 unsettled", "1 blackjack · 1 bust")
    dealer = Tally(hands=1, wins=1, win_slice=2, pushes=0, losses=0, loss_slice=0)
    assert bar_note(DEALER, dealer) == ("1 hand · 1-0-0", "2 player busts · 0 player blackjacks")
    assert game_label("2026-12-06_153000_dim-lamp") == "12-06 15:30" and game_label("notes") == "notes"


def test_the_dashboard_draws_this_game_and_every_saved_game(tmp_path):
    saved_game(tmp_path, "2026-12-01_100000", [("bust", "win")])
    summary = saved_game(tmp_path, "2026-12-02_100000", [("win", "lose"), ("blackjack", "push")])
    render_results(summary, tmp_path, tmp_path / "now_results.png")
    assert (tmp_path / "now_results.png").read_bytes()[:8] == PNG
    empty = {**summary, "seat_results": []}                         # a game with no hand, and no saved game
    render_results(empty, tmp_path / "none", tmp_path / "empty_results.png")
    assert (tmp_path / "empty_results.png").read_bytes()[:8] == PNG


def test_the_summary_panel_shows_the_results_dashboard_under_the_summary():
    page = server_module.PAGE.read_text()
    assert '<img id="summaryImage" alt="The game\'s summary"><img id="resultsImage"' in page
    assert "results.hidden = !summary.results;" in page                  # hidden for a summary without one
    assert "if (summary.results) results.src = summary.results;" in page
