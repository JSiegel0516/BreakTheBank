"""Draw a game's summary (gameLog.GameLog.end) as a PNG, in the browser page's colours.

    render_png(summary, Path("results/games/2026-12-03_214012_dim-lamp.png"))

The picture holds a header (date, decks, lighting label, model, preprocess mode, duration, mean
brightness), a row of tiles (accuracy, cards counted, correct, and each kind of mistake), a bar
chart of mistakes by kind, the reader's running count against the corrected one, the true and
running count by round (count_by_round_lines: the starting counting system named at the top left,
a gap and a dashed "new shoe" line where a new shoe started, which also names the new system when
the shoe is counted in a different one from the shoe before, and a break with a dotted line naming
the new system where the system changed between rounds of one shoe), the results by seat beside the
tips followed (results_rows, tip_lines), and a table of every mark.
matplotlib is imported only when a summary is drawn.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from .shoeLog import signed_units, units_text

PANEL, CARD, TEXT, GREY, BAR = "#003F22", "#2A523E", "#f2f2f2", "#d2e4d8", "#ffdc00"  # page.html's colours
RUNNING = "#9ae6ff"  # the running count line, page.html's seat blue; the true count line is BAR
KIND_NAMES = {"wrong": "Wrong card", "double": "Double count", "phantom": "Not a card", "missed": "Missed"}
TABLE_ROWS = 12  # marks listed in the table; more are summed up in a last line
DOT = " · "
HEIGHT_INCHES = 12.5  # the figure's height; _band places each panel in inches from the top
ROUND_LABEL_INCHES = 0.35  # least space between the centres of two round labels (R12 at 9 points is about 0.22)


def header_lines(summary: dict) -> tuple[str, str]:
    """The summary's title line and its details line."""
    started = time.strftime("%Y-%m-%d %H:%M", time.localtime(summary["started_wall"]))
    decks = f"{summary['decks']} deck{'s' if summary['decks'] > 1 else ''}"
    title = DOT.join(part for part in ["Game summary", started, decks, summary["label"]] if part)
    minutes, seconds = divmod(round(summary["seconds"]), 60)
    details = [summary["model"] or "no model", f"preprocess {summary['preprocess']}", f"{minutes} min {seconds:02d} s",
               f"{summary['rounds']} round{'s' if summary['rounds'] != 1 else ''}"]
    if summary["brightness"] is not None:
        details.append(f"mean brightness {summary['brightness']:.0f} of 255")
    return title, DOT.join(details)


def kind_value(summary: dict, kind: str) -> str:
    """A mistake kind's count as shown, or "–" for a double count in a 1-deck game, where the reader never
    counts a card twice and the mark is not offered."""
    return "–" if kind == "double" and summary["decks"] == 1 else str(summary[kind])


def tiles(summary: dict) -> list[tuple[str, str]]:
    """(value, label) for each tile, accuracy first."""
    accuracy = "-" if summary["accuracy"] is None else f"{100 * summary['accuracy']:.1f}%"
    return [(accuracy, "accuracy"), (str(summary["counted"]), "counted"), (str(summary["correct"]), "correct"),
            *[(kind_value(summary, kind), KIND_NAMES[kind].lower()) for kind in KIND_NAMES]]


def mark_rows(summary: dict) -> list[list[str]]:
    """The table's rows: card number and seat, read as, really, and the kind of mistake."""
    rows = []
    for mark in summary["marks"]:
        where = f"#{mark['order']}" if mark["order"] is not None else "-"
        if mark["seat"]:
            where += f" ({mark['seat']})"
        rows.append([f"round {mark['round']}", where, mark["read"] or "-", mark["true"] or "-",
                     KIND_NAMES[mark["kind"]]])
    if len(rows) > TABLE_ROWS:
        rows = rows[:TABLE_ROWS - 1] + [["", "", "", "", f"... and {len(rows) - TABLE_ROWS + 1} more"]]
    return rows


def results_rows(summary: dict) -> list[list[str]]:
    """The Results by seat table's rows: seat, hands, wins-pushes-losses, and net units ("\u22121", "+1.5"),
    from summary["seat_results"]; none for a summary saved before results were kept."""
    return [[seat["seat"], str(seat["hands"]), f"{seat['wins']}-{seat['pushes']}-{seat['losses']}",
             signed_units(seat["units"])] for seat in summary.get("seat_results", [])]


def tip_lines(summary: dict) -> list[str]:
    """The Tips followed panel's lines from summary["tips"]: the share of scored hands that followed every
    tip, then the net units of those hands and of the hands that ignored a tip; one line saying so when
    no hand was scored (or the summary was saved before tips were kept)."""
    tips = summary.get("tips", {})
    if not tips.get("hands"):
        return ["No hand scored against the tips."]
    share = round(100 * tips["followed"] / tips["hands"])
    hands = f"{tips['hands']} hand{'s' if tips['hands'] != 1 else ''}"
    return [f"Tips followed on {tips['followed']} of {hands} ({share}%)",
            f"followed {units_text(tips['followed_units'])}", f"ignored {units_text(tips['ignored_units'])}"]


def count_by_round_lines(summary: dict) -> list[dict]:
    """The Count by round panel's lines, one entry per shoe of the game that closed a round: its
    "shoe" number, and from a round-0 point at 0 the "rounds" with the "true" and "running" count as
    each closed and the "systems" they were counted in (summary["shoe_rounds"]; the round-0 point
    takes the shoe's first round's system). A summary saved before rounds were kept has no
    "shoe_rounds" and draws no lines."""
    shoes: dict[int, dict] = {}
    for closed in summary.get("shoe_rounds", []):
        lines = shoes.setdefault(closed["shoe"], {"shoe": closed["shoe"], "rounds": [0], "true": [0.0], "running": [0],
                                                  "systems": [closed["system"]]})
        lines["rounds"].append(closed["round"])
        lines["true"].append(closed["true"])
        lines["running"].append(closed["running"])
        lines["systems"].append(closed["system"])
    return list(shoes.values())


def system_runs(systems: list[str]) -> list[tuple[int, int]]:
    """The (start, stop) index ranges of a shoe's points (count_by_round_lines) counted in one system,
    in order: a new range starts wherever the system differs from the point before."""
    starts = [0] + [i for i in range(1, len(systems)) if systems[i] != systems[i - 1]]
    return list(zip(starts, [*starts[1:], len(systems)], strict=True))


def _shoe_positions(shoes: list[dict]) -> tuple[list[list[int]], int]:
    """Each shoe's x positions in the Count by round panel, its round-0 point first, one slot per point
    and one empty slot before each new shoe; and the last position."""
    shoe_xs, start = [], 0
    for shoe in shoes:
        shoe_xs.append(list(range(start, start + len(shoe["rounds"]))))
        start += len(shoe["rounds"]) + 1
    return shoe_xs, start - 2


def round_ticks(shoes: list[dict], width_inches: float) -> list[tuple[int, str]]:
    """The round labels under the Count by round panel (count_by_round_lines), as (x position, "R3"), for
    an axis width_inches wide spanning half a slot either side of the points. Every round is labelled
    while labels fit ROUND_LABEL_INCHES apart; else every step-th round of each shoe (R3, R6, ...), the
    smallest step that keeps them apart. Every point is still drawn."""
    shoe_xs, last_x = _shoe_positions(shoes)
    slot_inches = width_inches / (last_x + 1)
    step = max(1, math.ceil(ROUND_LABEL_INCHES / slot_inches))
    ticks = []
    for shoe, xs in zip(shoes, shoe_xs, strict=True):
        ticks += [(x, f"R{number}") for x, number in zip(xs[1:], shoe["rounds"][1:], strict=True) if number % step == 0]
    return ticks


def _band(top: float, height: float) -> tuple[float, float]:
    """A panel's bottom and height as figure fractions, from its top edge and height in inches."""
    return 1 - (top + height) / HEIGHT_INCHES, height / HEIGHT_INCHES


def _panel(axes, x: float, y: float, width: float, height: float):
    """A rounded CARD rectangle in axes coordinates, its corners circular whatever the axes' shape."""
    from matplotlib.patches import FancyBboxPatch

    box = axes.get_position()
    figure_w, figure_h = axes.figure.get_size_inches()
    aspect = (box.width * figure_w) / (box.height * figure_h)   # axes width over height, in inches
    axes.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.012",
                                  mutation_aspect=aspect, facecolor=CARD, edgecolor="none",
                                  transform=axes.transAxes))


def render_png(summary: dict, path: Path):
    """Draw the summary to path (its folder is created)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(12, HEIGHT_INCHES), dpi=150, facecolor=PANEL)
    title, details = header_lines(summary)
    figure.text(0.04, 1 - 0.38 / HEIGHT_INCHES, title, color=TEXT, fontsize=18, fontweight="bold", va="top")
    figure.text(0.04, 1 - 0.75 / HEIGHT_INCHES, details, color=GREY, fontsize=11, va="top")

    tiles_bottom, tiles_height = _band(1.1, 1.28)
    row = figure.add_axes((0.04, tiles_bottom, 0.92, tiles_height))
    row.set_axis_off()
    values = tiles(summary)
    width = 1 / len(values)
    for i, (value, label) in enumerate(values):
        _panel(row, i * width + 0.006, 0.02, width - 0.012, 0.96)
        row.text(i * width + width / 2, 0.6, value, color=TEXT, fontsize=22, fontweight="bold", ha="center",
                 va="center", transform=row.transAxes)
        row.text(i * width + width / 2, 0.2, label, color=GREY, fontsize=10, ha="center", va="center",
                 transform=row.transAxes)

    middle_bottom, middle_height = _band(3.06, 1.87)
    bars = figure.add_axes((0.07, middle_bottom, 0.5, middle_height), facecolor=PANEL)
    names = list(KIND_NAMES.values())
    counts = [summary[kind] for kind in KIND_NAMES]
    drawn = bars.bar(names, counts, color=BAR, width=0.55)
    bars.bar_label(drawn, labels=[kind_value(summary, kind) for kind in KIND_NAMES], color=TEXT, fontsize=11, padding=3)
    bars.set_title("Mistakes by kind", color=TEXT, fontsize=12, loc="left", pad=10)
    bars.set_ylim(0, max([*counts, 1]) * 1.25)
    bars.tick_params(colors=GREY, labelsize=10, length=0)
    bars.yaxis.get_major_locator().set_params(integer=True)
    for side in ("top", "right", "left"):
        bars.spines[side].set_visible(False)
    bars.spines["bottom"].set_color(GREY)
    bars.grid(axis="y", color=CARD, linewidth=0.8)
    bars.set_axisbelow(True)

    side = figure.add_axes((0.63, middle_bottom, 0.33, middle_height))
    side.set_axis_off()
    _panel(side, 0, 0, 1, 1)
    side.text(0.06, 0.82, f"Running count ({summary['count_system']})", color=GREY, fontsize=11,
              transform=side.transAxes)
    side.text(0.06, 0.5, f"Reader  {summary['running_read']:+d}", color=TEXT, fontsize=18, fontweight="bold",
              transform=side.transAxes)
    side.text(0.06, 0.2, f"Corrected  {summary['running_corrected']:+d}", color=TEXT, fontsize=18,
              fontweight="bold", transform=side.transAxes)

    chart_bottom, chart_height = _band(5.8, 1.6)
    _draw_count_by_round(figure.add_axes((0.07, chart_bottom, 0.89, chart_height), facecolor=PANEL), summary)

    results_bottom, results_height = _band(7.9, 1.6)
    results = figure.add_axes((0.04, results_bottom, 0.5, results_height))
    results.set_axis_off()
    results.text(0, 1.0, "Results by seat", color=TEXT, fontsize=12, va="bottom", transform=results.transAxes)
    seat_rows = results_rows(summary)
    if not seat_rows:
        results.text(0, 0.85, "No hand recorded.", color=GREY, fontsize=11, transform=results.transAxes)
    else:
        _draw_table(results, seat_rows, ["Seat", "Hands", "W-P-L", "Units"], 0.15)
    tips = figure.add_axes((0.63, results_bottom, 0.33, results_height))
    tips.set_axis_off()
    _panel(tips, 0, 0, 1, 1)
    for i, line in enumerate(tip_lines(summary)):
        tips.text(0.06, 0.78 - 0.28 * i, line, color=TEXT if i == 0 else GREY, fontsize=12 if i == 0 else 11,
                  fontweight="bold" if i == 0 else "normal", transform=tips.transAxes)

    table_bottom, table_height = _band(9.7, 2.7)
    table = figure.add_axes((0.04, table_bottom, 0.92, table_height))
    table.set_axis_off()
    rows = mark_rows(summary)
    table.text(0, 1.0, "Mistakes logged", color=TEXT, fontsize=12, va="bottom", transform=table.transAxes)
    if not rows:
        table.text(0, 0.85, "None: every counted card was right.", color=GREY, fontsize=11, transform=table.transAxes)
    else:
        _draw_table(table, rows, ["Round", "Card", "Read as", "Really", "Mistake"], 0.075)

    figure.savefig(path, facecolor=PANEL)
    plt.close(figure)


def _draw_table(axes, rows: list[list[str]], labels: list[str], row_height: float):
    """A table of rows under its column labels from the top of axes, each row row_height of its height,
    in the page's colours: a CARD header line over PANEL rows."""
    height = row_height * (len(rows) + 1)
    cells = axes.table(cellText=rows, colLabels=labels, loc="upper left", cellLoc="left", colLoc="left",
                       bbox=(0, 1 - height, 1, height))
    cells.auto_set_font_size(False)
    cells.set_fontsize(10)
    for (line, _), cell in cells.get_celld().items():
        cell.set_edgecolor(PANEL)
        cell.set_facecolor(CARD if line == 0 else PANEL)
        cell.get_text().set_color(GREY if line == 0 else TEXT)


def _draw_count_by_round(axes, summary: dict):
    """The Count by round panel: the true count (BAR, solid with round markers) and running count
    (RUNNING, dashed with smaller square markers drawn over it, so both show where they are equal)
    lines of each shoe (count_by_round_lines), each shoe's rounds labelled R1, R2, ... (or every few
    rounds when they would crowd, round_ticks) with a gap and a dashed "new shoe" line between shoes,
    over a zero line. The first counting system is named where the lines start. Where the system
    changed within a shoe (system_runs) the lines break, and a dotted line between the rounds names
    the new system; a new shoe in a different system from the shoe before names it in its caption
    ("new shoe · Uston APC"). A game that closed no round says so instead."""
    axes.set_title("Count by round", color=TEXT, fontsize=12, loc="left", pad=10)
    axes.tick_params(colors=GREY, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GREY)
    shoes = count_by_round_lines(summary)
    if not shoes:
        axes.set_xticks([])
        axes.set_yticks([])
        axes.text(0, 0.5, "No round closed during the game.", color=GREY, fontsize=11, transform=axes.transAxes)
        return
    shoe_xs, last_x = _shoe_positions(shoes)
    on_top = axes.get_xaxis_transform()   # x in rounds, y as a share of the panel's height
    axes.text(-0.4, 0.97, shoes[0]["systems"][0], color=GREY, fontsize=8, va="top", transform=on_top)
    previous = shoes[0]["systems"][0]   # the system the shoe before ended in
    for shoe, xs in zip(shoes, shoe_xs, strict=True):
        if xs[0]:
            axes.axvline(xs[0] - 1, color=GREY, linestyle="--", linewidth=0.8)   # the gap slot before the shoe
            caption = "new shoe" + (DOT + shoe["systems"][0] if shoe["systems"][0] != previous else "")
            late = xs[0] > 0.7 * last_x   # name it on the line's left, clear of the panel's right edge
            axes.text(xs[0] - (1.1 if late else 0.9), 0.97, caption, color=GREY, fontsize=8, va="top",
                      ha="right" if late else "left", transform=on_top)
        previous = shoe["systems"][-1]
        for start, stop in system_runs(shoe["systems"]):
            if start:
                axes.axvline(xs[start] - 0.5, color=GREY, linestyle=":", linewidth=1)
                late = xs[start] > 0.7 * last_x   # name it on the line's left, clear of the panel's right edge
                axes.text(xs[start] - (0.6 if late else 0.4), 0.97, shoe["systems"][start], color=GREY, fontsize=8,
                          va="top", ha="right" if late else "left", transform=on_top)
            axes.plot(xs[start:stop], shoe["true"][start:stop], color=BAR, marker="o", markersize=5, linewidth=1.6,
                      label="True count")
            axes.plot(xs[start:stop], shoe["running"][start:stop], color=RUNNING, marker="s", markersize=3,
                      linewidth=1.6, linestyle=(0, (4, 2)), label="Running count")
    axes.set_xlim(-0.5, last_x + 0.5)
    axes.axhline(0, color=GREY, linewidth=0.8, zorder=1)   # under the lines, which can lie along it
    width_inches = axes.get_position().width * axes.figure.get_size_inches()[0]
    ticks = round_ticks(shoes, width_inches)
    axes.set_xticks([x for x, _ in ticks], [label for _, label in ticks])
    axes.yaxis.get_major_locator().set_params(integer=True)
    axes.grid(axis="y", color=CARD, linewidth=0.8)
    axes.set_axisbelow(True)
    handles, names = axes.get_legend_handles_labels()
    axes.legend(handles[:2], names[:2], loc="lower right", bbox_to_anchor=(1, 1), fontsize=9, frameon=False,
                labelcolor=GREY, ncol=2)   # on the title's line, clear of the lines and the new-shoe marks
