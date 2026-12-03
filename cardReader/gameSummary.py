"""Draw a game's summary (gameLog.GameLog.end) as a PNG, in the browser page's colours.

    render_png(summary, Path("results/games/2026-12-03_214012_dim-lamp.png"))

The picture holds a header (date, decks, lighting label, model, preprocess mode, duration, mean
brightness), a row of tiles (accuracy, cards counted, correct, and each kind of mistake), a bar
chart of mistakes by kind, the reader's running count against the corrected one, and a table of
every mark. matplotlib is imported only when a summary is drawn.
"""
from __future__ import annotations

import time
from pathlib import Path

PANEL, CARD, TEXT, GREY, BAR = "#003F22", "#2A523E", "#f2f2f2", "#d2e4d8", "#ffdc00"  # page.html's colours
KIND_NAMES = {"wrong": "Wrong card", "double": "Double count", "phantom": "Not a card", "missed": "Missed"}
TABLE_ROWS = 12  # marks listed in the table; more are summed up in a last line
DOT = " · "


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


def tiles(summary: dict) -> list[tuple[str, str]]:
    """(value, label) for each tile, accuracy first."""
    accuracy = "-" if summary["accuracy"] is None else f"{100 * summary['accuracy']:.1f}%"
    return [(accuracy, "accuracy"), (str(summary["counted"]), "counted"), (str(summary["correct"]), "correct"),
            *[(str(summary[kind]), KIND_NAMES[kind].lower()) for kind in KIND_NAMES]]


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
    figure = plt.figure(figsize=(12, 8.5), dpi=150, facecolor=PANEL)
    title, details = header_lines(summary)
    figure.text(0.04, 0.955, title, color=TEXT, fontsize=18, fontweight="bold", va="top")
    figure.text(0.04, 0.912, details, color=GREY, fontsize=11, va="top")

    row = figure.add_axes((0.04, 0.72, 0.92, 0.15))
    row.set_axis_off()
    values = tiles(summary)
    width = 1 / len(values)
    for i, (value, label) in enumerate(values):
        _panel(row, i * width + 0.006, 0.02, width - 0.012, 0.96)
        row.text(i * width + width / 2, 0.6, value, color=TEXT, fontsize=22, fontweight="bold", ha="center",
                 va="center", transform=row.transAxes)
        row.text(i * width + width / 2, 0.2, label, color=GREY, fontsize=10, ha="center", va="center",
                 transform=row.transAxes)

    bars = figure.add_axes((0.07, 0.42, 0.5, 0.22), facecolor=PANEL)
    names = list(KIND_NAMES.values())
    counts = [summary[kind] for kind in KIND_NAMES]
    drawn = bars.bar(names, counts, color=BAR, width=0.55)
    bars.bar_label(drawn, labels=[str(count) for count in counts], color=TEXT, fontsize=11, padding=3)
    bars.set_title("Mistakes by kind", color=TEXT, fontsize=12, loc="left", pad=10)
    bars.set_ylim(0, max([*counts, 1]) * 1.25)
    bars.tick_params(colors=GREY, labelsize=10, length=0)
    bars.yaxis.get_major_locator().set_params(integer=True)
    for side in ("top", "right", "left"):
        bars.spines[side].set_visible(False)
    bars.spines["bottom"].set_color(GREY)
    bars.grid(axis="y", color=CARD, linewidth=0.8)
    bars.set_axisbelow(True)

    side = figure.add_axes((0.63, 0.42, 0.33, 0.22))
    side.set_axis_off()
    _panel(side, 0, 0, 1, 1)
    side.text(0.06, 0.82, f"Running count ({summary['count_system']})", color=GREY, fontsize=11,
              transform=side.transAxes)
    side.text(0.06, 0.5, f"Reader  {summary['running_read']:+d}", color=TEXT, fontsize=18, fontweight="bold",
              transform=side.transAxes)
    side.text(0.06, 0.2, f"Corrected  {summary['running_corrected']:+d}", color=TEXT, fontsize=18,
              fontweight="bold", transform=side.transAxes)

    table = figure.add_axes((0.04, 0.03, 0.92, 0.33))
    table.set_axis_off()
    rows = mark_rows(summary)
    table.text(0, 1.0, "Mistakes logged", color=TEXT, fontsize=12, va="bottom", transform=table.transAxes)
    if not rows:
        table.text(0, 0.85, "None: every counted card was right.", color=GREY, fontsize=11, transform=table.transAxes)
    else:
        cells = table.table(cellText=rows, colLabels=["Round", "Card", "Read as", "Really", "Mistake"],
                            loc="upper left", cellLoc="left", colLoc="left", bbox=(0, 1 - 0.075 * (len(rows) + 1),
                                                                                     1, 0.075 * (len(rows) + 1)))
        cells.auto_set_font_size(False)
        cells.set_fontsize(10)
        for (line, _), cell in cells.get_celld().items():
            cell.set_edgecolor(PANEL)
            cell.set_facecolor(CARD if line == 0 else PANEL)
            cell.get_text().set_color(GREY if line == 0 else TEXT)

    figure.savefig(path, facecolor=PANEL)
    plt.close(figure)
