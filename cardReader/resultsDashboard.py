"""Draw a game's results dashboard: each seat's wins, pushes, and losses in this game and over every
saved game, as a PNG beside the game's summary.

    render_results(summary, Path("results/games"), Path("results/games/2026-12-06_153000_dim-lamp_results.png"))

Each seat is a 100% stacked bar of its settled hands, in the order win, push, loss. Blackjacks are a
darker slice of the wins and busts a darker slice of the losses. Each category is labelled "50% (4)"
where it is wide enough, and the bar's end gives the seat's hands and W-P-L. Unsettled hands count in
hands played but not in the shares. The dealer mirrors the players (seat_tallies): every player loss is
a dealer win, with player busts its darker slice; every player win is a dealer loss, with player
blackjacks its darker slice; pushes are shared.

"All games" sums every game saved in the folder (read_saved_games, from the CSVs gameLog.save_csv
writes), the game just saved among them, by seat position. Under it, each seat's win share game by game
(win_shares), over the games where it settled a hand. matplotlib is imported only when a dashboard is
drawn.
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

from .gameLog import SEAT_COLUMNS
from .gameSummary import BAR, CARD, DOT, GREY, PANEL, TEXT

DEALER = "Dealer"
WIN, BLACKJACK, PUSH, LOSS, BUST = "#b0ffb0", "#5fcf6f", "#9aaea3", "#ffc8c8", "#e57373"  # the page's tints
INK = "#0b2416"         # the labels on the bars
LABEL_SHARE = 0.12      # the least share of a bar wide enough for its "50% (4)" label
WIDTH_INCHES = 16       # wide enough for both views and the notes at their bars' ends
ROW_INCHES = 0.5        # one seat's bar row
TREND_ROW_INCHES = 0.75  # one seat's row of the win-share trend


@dataclass
class Tally:
    """A seat's hands and settled results. wins include win_slice and losses include loss_slice: blackjacks
    and busts for a player, and for the dealer the players' busts and blackjacks."""
    hands: int = 0
    wins: int = 0
    win_slice: int = 0
    pushes: int = 0
    losses: int = 0
    loss_slice: int = 0

    @property
    def settled(self) -> int:
        return self.wins + self.pushes + self.losses

    def add(self, other: Tally):
        for name in ("hands", "wins", "win_slice", "pushes", "losses", "loss_slice"):
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass
class SavedGame:
    name: str           # the CSV's file name without its suffix, which starts with the game's start time
    seats: list[dict]   # its results by seat (SEAT_COLUMNS as keys); none for a game saved before they were kept


def _seat_order(seat: str) -> tuple[int, str]:
    return (0, "") if seat == DEALER else (1, seat.rjust(3))


def seat_tallies(seat_results: list[dict]) -> dict[str, Tally]:
    """Each seat's Tally from rows of results by seat (gameLog.GameLog.seat_results, or a saved CSV's), the
    Dealer first as the mirror of every player, then the players in seat order. Empty for no rows."""
    tallies: dict[str, Tally] = {}
    for row in seat_results:
        tally = Tally(row["hands"], row["wins"], row["blackjacks"], row["pushes"], row["losses"], row["busts"])
        tallies.setdefault(row["seat"], Tally()).add(tally)
    if not tallies:
        return {}
    dealer = Tally()
    for player in tallies.values():
        dealer.add(Tally(player.hands, player.losses, player.loss_slice, player.pushes, player.wins, player.win_slice))
    return {seat: tallies.get(seat, dealer) for seat in sorted([DEALER, *tallies], key=_seat_order)}


def read_saved_games(games_dir: Path) -> list[SavedGame]:
    """Every game CSV in games_dir, oldest first by file name (its start time), with its results by seat.
    A file that cannot be read is left out with a printed note."""
    games = []
    for path in sorted(games_dir.glob("*.csv")):
        try:
            games.append(SavedGame(path.stem, _seat_rows(path)))
        except (OSError, ValueError, csv.Error) as error:
            print(f"skipping {path.name} in the results dashboard: {error}")
    return games


def _seat_rows(path: Path) -> list[dict]:
    """The results-by-seat table of a saved game's CSV: the rows after the SEAT_COLUMNS header up to the next
    blank row, numbers converted; none when the file has no such table."""
    rows = list(csv.reader(path.open(newline="")))
    if SEAT_COLUMNS not in rows:
        return []
    seats = []
    for row in rows[rows.index(SEAT_COLUMNS) + 1:]:
        if not row:
            break
        values = dict(zip(SEAT_COLUMNS, row, strict=True))
        seats.append({name: value if name == "seat" else float(value) if name == "units" else int(value)
                      for name, value in values.items()})
    return seats


def all_tallies(games: list[SavedGame]) -> dict[str, Tally]:
    """The seats' tallies summed over games, by seat position, the Dealer first."""
    return seat_tallies([row for game in games for row in game.seats])


def win_shares(games: list[SavedGame]) -> tuple[list[str], dict[str, list[tuple[int, float]]]]:
    """The win share by game: the names of the games with a settled hand, in order, and for each seat the
    (game index, wins over settled hands) of the games where it settled one."""
    names, shares = [], {}
    for game in games:
        tallies = {seat: tally for seat, tally in seat_tallies(game.seats).items() if tally.settled}
        if not tallies:
            continue
        for seat, tally in tallies.items():
            shares.setdefault(seat, []).append((len(names), tally.wins / tally.settled))
        names.append(game.name)
    return names, {seat: shares[seat] for seat in sorted(shares, key=_seat_order)}


def share_label(count: int, settled: int) -> str:
    """A category's label on its bar: its share of the settled hands and its count, "50% (4)"."""
    return f"{round(100 * count / settled)}% ({count})"


def bar_note(seat: str, tally: Tally) -> tuple[str, str]:
    """The text at a bar's end: hands, W-P-L, and any unsettled hands, then the darker slices' counts."""
    hands = f"{tally.hands} hand{'s' if tally.hands != 1 else ''}{DOT}{tally.wins}-{tally.pushes}-{tally.losses}"
    unsettled = tally.hands - tally.settled
    if unsettled:
        hands += f"{DOT}{unsettled} unsettled"
    if seat == DEALER:
        slices = [f"{tally.win_slice} player bust{'s' if tally.win_slice != 1 else ''}",
                  f"{tally.loss_slice} player blackjack{'s' if tally.loss_slice != 1 else ''}"]
    else:
        slices = [f"{tally.win_slice} blackjack{'s' if tally.win_slice != 1 else ''}",
                  f"{tally.loss_slice} bust{'s' if tally.loss_slice != 1 else ''}"]
    return hands, DOT.join(slices)


def game_label(name: str) -> str:
    """A saved game's short name for the trend's axis, from its file name: "12-06 15:30"."""
    try:
        return time.strftime("%m-%d %H:%M", time.strptime(name[:17], "%Y-%m-%d_%H%M%S"))
    except ValueError:
        return name[:12]


def render_results(summary: dict, games_dir: Path, path: Path):
    """Draw the results dashboard of the game in summary (gameLog.GameLog.end), with every game saved in
    games_dir, to path (its folder is created)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    games = read_saved_games(games_dir)
    this_game = seat_tallies(summary.get("seat_results", []))
    every_game = all_tallies(games)
    names, shares = win_shares(games)

    bar_rows = max(len(this_game), len(every_game), 1)
    trend_rows = max(len(shares), 1)
    bars_inches = 0.9 + ROW_INCHES * bar_rows
    trend_inches = 0.7 + TREND_ROW_INCHES * trend_rows
    height = 1.65 + bars_inches + 0.55 + trend_inches + 0.6
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(WIDTH_INCHES, height), dpi=150, facecolor=PANEL)

    def band(top: float, size: float) -> tuple[float, float]:
        return 1 - (top + size) / height, size / height

    started = time.strftime("%Y-%m-%d %H:%M", time.localtime(summary["started_wall"]))
    decks = f"{summary['decks']} deck{'s' if summary['decks'] > 1 else ''}"
    title = DOT.join(part for part in ["Results", started, decks, summary["label"]] if part)
    figure.text(0.03, 1 - 0.38 / height, title, color=TEXT, fontsize=18, fontweight="bold", va="top")
    recorded = sum(1 for game in games if game.seats)
    all_hands = every_game[DEALER].hands if every_game else 0
    totals = f"All games: {len(games)} game{'s' if len(games) != 1 else ''}, {all_hands} hands"
    if recorded < len(games):
        totals += f" ({len(games) - recorded} saved before results were kept)"
    this_hands = this_game[DEALER].hands if this_game else 0
    figure.text(0.03, 1 - 0.75 / height, DOT.join([f"This game: {this_hands} hands", totals]), color=GREY,
                fontsize=11, va="top")
    _draw_legend(figure, 1 - 1.15 / height)

    bottom, size = band(1.65, bars_inches)
    _draw_bars(figure.add_axes((0.065, bottom, 0.23, size)), "This game", this_game, bar_rows)
    _draw_bars(figure.add_axes((0.56, bottom, 0.23, size)), f"All games ({len(games)})", every_game, bar_rows)

    bottom, size = band(1.65 + bars_inches + 0.55, trend_inches)
    _draw_trend(figure, (0.065, bottom, 0.725, size), names, shares)

    figure.text(0.03, 0.3 / height, "The dealer mirrors the players: its wins are their losses (darker: their busts), "
                "its losses their wins (darker: their blackjacks).", color=GREY, fontsize=9, va="center")
    figure.savefig(path, facecolor=PANEL)
    plt.close(figure)


def _draw_legend(figure, y: float):
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=colour, edgecolor=PANEL, label=label) for colour, label in
               [(WIN, "Win"), (BLACKJACK, "Blackjack"), (PUSH, "Push"), (LOSS, "Loss"), (BUST, "Bust")]]
    figure.legend(handles=handles, loc="center left", bbox_to_anchor=(0.025, y), ncol=5, frameon=False,
                  labelcolor=TEXT, fontsize=10, handlelength=1.4, columnspacing=1.6)


def _draw_bars(axes, title: str, tallies: dict[str, Tally], rows: int):
    """One view's bars, a row per seat from the top, with the notes at their ends past the axes' right edge."""
    axes.set_facecolor(PANEL)
    axes.set_xlim(0, 1)
    axes.set_ylim(rows - 0.5, -0.5)
    axes.set_xticks([])
    axes.set_yticks(range(len(tallies)), list(tallies), color=TEXT, fontsize=11)
    axes.tick_params(length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(title, color=TEXT, fontsize=12, loc="left", pad=10)
    if not tallies:
        axes.text(0, 0, "No hand recorded.", color=GREY, fontsize=11, va="center")
        return
    for row, (seat, tally) in enumerate(tallies.items()):
        hands, slices = bar_note(seat, tally)
        axes.text(1.04, row - 0.12, hands, color=TEXT, fontsize=10, va="center", transform=axes.transData)
        axes.text(1.04, row + 0.2, slices, color=GREY, fontsize=8.5, va="center", transform=axes.transData)
        if not tally.settled:
            axes.barh(row, 1, height=0.62, color=PANEL, edgecolor=CARD, linewidth=1)
            axes.text(0.5, row, "no settled hand", color=GREY, fontsize=9, ha="center", va="center")
            continue
        segments = [(tally.win_slice, BLACKJACK), (tally.wins - tally.win_slice, WIN), (tally.pushes, PUSH),
                    (tally.losses - tally.loss_slice, LOSS), (tally.loss_slice, BUST)]
        left = 0.0
        for count, colour in segments:
            width = count / tally.settled
            if width:
                axes.barh(row, width, left=left, height=0.62, color=colour, edgecolor=PANEL, linewidth=1.5)
            left += width
        left = 0.0
        for count, colour in ((tally.wins, WIN), (tally.pushes, PUSH), (tally.losses, LOSS)):
            width = count / tally.settled
            if width >= LABEL_SHARE:   # on a pill of its category's colour, over any slice's edge
                axes.text(left + width / 2, row, share_label(count, tally.settled), color=INK, fontsize=9.5,
                          fontweight="bold", ha="center", va="center",
                          bbox={"boxstyle": "round,pad=0.2", "facecolor": colour, "edgecolor": "none"})
            left += width


def _draw_trend(figure, box: tuple[float, float, float, float], names: list[str],
                shares: dict[str, list[tuple[int, float]]]):
    """Win share by game: a small line per seat on a shared game axis, 0 to 100% between faint lines with a
    dotted 50% guide, the seat's latest share beside its last point."""
    x, bottom, width, height = box
    figure.text(x, bottom + height + 0.1 * height / max(len(shares), 1), "Win share by game", color=TEXT,
                fontsize=12, va="bottom")
    if not names:
        figure.text(x, bottom + height / 2, "No game with a settled hand yet.", color=GREY, fontsize=11)
        return
    row_height = height / len(shares)
    step = max(1, round(len(names) / 8))                      # about eight game labels at most
    for row, (seat, points) in enumerate(shares.items()):
        axes = figure.add_axes((x, bottom + height - (row + 1) * row_height + 0.2 * row_height, width,
                                0.6 * row_height), facecolor=PANEL)   # a gap between rows keeps them apart
        axes.set_xlim(-0.5, len(names) - 0.5)
        axes.set_ylim(-0.05, 1.05)
        for edge in (0, 1):                                    # the row's 0% and 100%, so its scale shows
            axes.axhline(edge, color=CARD, linewidth=0.8)
        axes.axhline(0.5, color=GREY, linewidth=0.8, linestyle=":", alpha=0.6)
        indexes, values = zip(*points, strict=True)
        axes.plot(indexes, values, color=BAR, linewidth=2, marker="o", markersize=4)
        axes.set_yticks([])
        axes.set_ylabel(seat, color=TEXT, fontsize=10, rotation=0, ha="right", va="center")
        axes.annotate(f"{round(100 * values[-1])}%", (indexes[-1], values[-1]), xytext=(7, 0),
                      textcoords="offset points", color=TEXT, fontsize=9, fontweight="bold", va="center")
        for spine in axes.spines.values():
            spine.set_visible(False)
        last = row == len(shares) - 1
        axes.set_xticks(range(0, len(names), step) if last else [])
        if last:
            axes.set_xticklabels([game_label(names[i]) for i in range(0, len(names), step)], color=GREY, fontsize=8.5)
        axes.tick_params(length=0)
