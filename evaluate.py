"""Score the whole reader against the cards that were really dealt.

    python read.py --source round1.mp4 --log round1.csv --no-display
    python evaluate.py --log round1.csv --expected round1Expected.csv

The expected file is a CSV with one row per card placed, in the order placed:

    round,order,card,seat
    1,1,10H,P1
    1,2,6C,P2
    1,3,KS,dealer
    2,1,4D,P1

round counts from 1 and order restarts at 1 every round. seat is optional; a
wrong seat is listed but not counted as an error. Write a face-down card that
was never turned over as BACK.

In the log, a round ends at each round_over event. A placed event whose number
was already used in the round also starts a new one, since pressing r and
appending a second read.py run to the same log write no event of their own.
A rescan row (key x) drops the cards of the round in progress, and the cards
placed after it fill that same round again.
An undo row (key u) drops its card as if it was never placed. A merge row
drops the card folded in, so the card it joined stands for both. Either way the
numbers after it close up, and a round left with no card is not scored.
Each card's name is the one it was placed with, or its last renamed name.
Cards are matched by round and placement number, so a missed card shifts the
numbers of the cards after it in that round.

The report lists cards matched, missed, extra, and wrong names (wrong suit and
wrong rank separately), and the final running count against the Hi-Lo count of
the expected cards. Use one shoe per log: Shift+R resets the logged count.
The exit code is 1 only when a file cannot be read or has a bad row.

    python evaluate.py --games
    python evaluate.py --games --games-dir results/games

--games compares the reader's accuracy over the games logged from the page (read.py's GAME bar): it
reads the figures of every game CSV file in GAMES_DIR (settings.py), or in --games-dir, prints one row
per game in time order, numbered in its game column, and the accuracy pooled by model, by lighting
label, and by decks, and saves the accuracy per game as trend.png in that folder, its games numbered as
in the report and keyed to their start and label (only the latest games, charted and keyed, when not
all fit the chart's largest size). A file that cannot be read, has no figure section, holds bytes that
are not text before its figures end, or has a figure missing or bad, is listed as skipped, as is a link
(never followed, so a log outside the folder is never read); the rest are still reported, and the exit
code is 1. With no game CSVs, or no folder yet, it says so and exits with 0. A path that is no folder,
or a folder that cannot be listed, stops it with 1.

trend.png is saved on macOS and Linux only. On Windows, where its access cannot be read or set here, the
report is printed, no chart is saved, an old one is kept, and the exit code is 1 ("cannot save ...").
A chart that cannot be drawn or saved safely is reported the same way, the old one kept. Each chart a
save replaces is kept in the user's private folder beside it, for the user to remove.
"""
from __future__ import annotations

import argparse
import bisect
import contextlib
import csv
import errno
import functools
import hashlib
import io
import itertools
import json
import math
import os
import stat
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import settings
from cardReader.blackjack import MAX_DECKS, hi_lo
from cardReader.deck import BACK, CLASSES, rank_of
from cardReader.gameLog import FIGURE_COLUMNS, KINDS
from cardReader.gameSummary import BAR, CARD, GREY, PANEL, RUNNING, TEXT
from cardReader.reader import LOG_HEADER

# trend.png: one colour and marker per model, in the order the models first played; later models share GREY
MODEL_COLOURS = (BAR, RUNNING, "#ff6f9f", "#c48cff", "#ff9b4a")
MODEL_MARKERS = ("o", "s", "^", "D", "v")
OTHER_MODELS = "other models"   # the grey series of the sixth and later models
LEGEND_COLUMNS = 2      # the legend's names fill rows of this many under the chart's title
LEGEND_ROW_INCHES = 0.21
LEGEND_NAME_CHARS = 60  # a longer model name is cut to fit its legend column
LEGEND_HANDLE_INCHES = 0.7   # room in a legend column for its line and marker and the gap to the next column
TICK_INCHES = 0.3       # least space between the centres of two game numbers under the chart
KEY_COLUMNS = 2         # columns of the key under the chart, which lists each game number's start and label
KEY_ROW_INCHES = 0.2
KEY_LABEL_CHARS = 40    # the page's limit on a game label; the key shows a label within it in full
KEY_GAP_INCHES = 0.15   # least room, as drawn, between the end of a key line and the next column
# tallest trend.png grows, however many games: 9,000 pixels at its 150 per inch, so its 1,800-pixel-wide
# raster stays near 65 MB, well inside the renderer's 2^16-pixel limit
MAX_FIGURE_INCHES = 60
CHART_DPI = 150          # pixels per inch of the chart, drawn and saved, whatever Matplotlib's settings say
CHART_PAD_INCHES = 0.1   # margin kept around what is drawn when trend.png is trimmed to it
# Matplotlib settings the chart is made and drawn under: no external TeX, so saved labels and model names
# are drawn as written and never run through TeX, whatever text.usetex says
PLAIN_TEXT = {"text.usetex": False}
TIME_FORMAT = "%Y-%m-%d %H:%M"
# Most cards or marks of each kind a game's figures may hold: far past any game played, and small enough
# that the pooled totals and percentages stay finite.
MAX_GAME_CARDS = 1_000_000
# why a link among the game CSVs is skipped: only files in the games folder itself are read
LINKED = "a link; only files in the games folder itself are read"
# why a game CSV, or the games folder, replaced while it was opened by path (Windows) is skipped unread
REPLACED_ENTRY = "it was replaced as it was opened; only files in the games folder itself are read"
ACL_TYPE_EXTENDED = 0x100                  # macOS: the kind of a file's access control list (sys/acl.h)
ACL_FLAG_NO_INHERIT = 1 << 17              # macOS: a list flag that keeps a new file from inheriting entries
FILESEC_MODE, FILESEC_ACL = 4, 5           # macOS: filesec properties for mkdirx_np (sys/acl.h, filesec)
LINUX_ACL = "system.posix_acl_access"      # Linux: the extended attribute that holds a file's POSIX one
# macOS access rights that only read a folder: a list entry allowing any other right lets someone change it
MACOS_READ_RIGHTS = {"read", "list", "search", "execute", "readattr", "readextattr", "readsecurity"}
# The chart is saved only where its access can be read, kept, and set here (macOS and Linux); not on Windows
KEEPS_ACCESS = os.name == "posix"
# flags of a rename in one step: macOS renameatx_np's RENAME_EXCL and RENAME_SWAP (sys/stdio.h), Linux
# renameat2's RENAME_NOREPLACE and RENAME_EXCHANGE (linux/fs.h)
RENAME_FLAGS = {"exclusive": 0x4, "swap": 0x2} if sys.platform == "darwin" else {"exclusive": 0x1, "swap": 0x2}


@dataclass
class Placement:
    card: str
    seat: str = ""


Rounds = dict[int, dict[int, Placement]]  # round -> placement number -> card


@dataclass
class Problem:
    kind: str  # "missed" | "extra" | "wrong suit" | "wrong rank" | "wrong seat"
    round: int
    order: int
    expected: str = ""
    read: str = ""


@dataclass
class Score:
    cards_expected: int
    cards_read: int
    count_expected: int  # Hi-Lo running count of the expected cards
    count_read: int      # the last running count in the log
    correct: int = 0     # right name at the right number
    problems: list[Problem] = field(default_factory=list)

    def tally(self, kind: str) -> int:
        return sum(1 for problem in self.problems if problem.kind == kind)

    @property
    def matched(self) -> int:
        """Cards placed under a number the expected file also has, whatever their name."""
        return self.correct + self.tally("wrong suit") + self.tally("wrong rank")


def read_log(path: Path) -> tuple[Rounds, int]:
    """Cards placed in each round of a read.py --log CSV, and the last running count logged.

    An undone or merged card is left out, as if never placed: the numbers after it close up, and
    a round left with no card is no round. Raises ValueError for a row with the wrong number of
    columns or a bad number."""
    rounds: list[dict[int, Placement]] = []
    current: dict[int, Placement] | None = None  # the round in progress by logged number, once it placed a card
    used: set[int] = set()  # numbers placed in the round in progress, undone and merged ones too
    running_count = 0
    with open(path, newline="") as file:
        for line, row in enumerate(csv.reader(file), start=1):
            if not row or row == LOG_HEADER:
                continue
            if len(row) != len(LOG_HEADER):
                raise ValueError(f"{path} line {line}: {len(row)} columns, expected {len(LOG_HEADER)}")
            event = dict(zip(LOG_HEADER, row, strict=True))
            running_count = _whole_number(event["running_count"], path, line)
            kind = event["event"]
            if kind == "round_over":
                current = None
                continue
            if kind == "rescan":  # the round in progress is read again under the same number
                if current is not None:
                    rounds.pop()
                current = None
                continue
            if kind not in ("placed", "renamed", "undo", "merge"):
                continue
            order = _whole_number(event["order"], path, line)
            if kind in ("undo", "merge"):
                if current is not None:
                    current.pop(order, None)
                continue
            if kind == "placed" and order in used:
                current = None
            if current is None:  # the round's first card: store the round, then keep filling it in place
                current, used = {}, set()
                rounds.append(current)
            used.add(order)
            current[order] = Placement(event["card"], event["seat"])
    kept = [placements for placements in rounds if placements]
    return {number: _renumbered(placements) for number, placements in enumerate(kept, start=1)}, running_count


def _renumbered(placements: dict[int, Placement]) -> dict[int, Placement]:
    """The placements numbered 1, 2, ... in their logged order, closing the gaps undone and merged cards left."""
    return {number: placements[order] for number, order in enumerate(sorted(placements), start=1)}


def read_expected(path: Path) -> Rounds:
    """The expected-cards CSV (round,order,card[,seat]) as rounds of placements.

    Raises ValueError for a missing column, a bad number or card name, or a
    round and placement number given twice."""
    rounds: Rounds = {}
    with open(path, newline="") as file:
        rows = csv.DictReader(file, restval="")
        missing = {"round", "order", "card"} - set(rows.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column {', '.join(sorted(missing))}")
        for row in rows:
            line = rows.line_num
            round_number = _whole_number(row["round"], path, line)
            order = _whole_number(row["order"], path, line)
            card = row["card"].strip().upper()
            if card not in CLASSES:
                raise ValueError(f"{path} line {line}: {row['card']!r} is not a card name such as 10H or BACK")
            placements = rounds.setdefault(round_number, {})
            if order in placements:
                raise ValueError(f"{path} line {line}: round {round_number} card {order} is given twice")
            placements[order] = Placement(card, row.get("seat", "").strip())
    return rounds


def score(expected: Rounds, read: Rounds, count_read: int) -> Score:
    """Compare the read cards with the expected ones, round by round and number by number."""
    count_expected = sum(hi_lo(p.card) for placements in expected.values() for p in placements.values())
    result = Score(cards_expected=sum(len(placements) for placements in expected.values()),
                   cards_read=sum(len(placements) for placements in read.values()),
                   count_expected=count_expected, count_read=count_read)
    for round_number in sorted(expected.keys() | read.keys()):
        want, got = expected.get(round_number, {}), read.get(round_number, {})
        for order in sorted(want.keys() | got.keys()):
            want_card = want[order].card if order in want else ""
            got_card = got[order].card if order in got else ""
            kind = _name_problem(want_card, got_card)
            if kind:
                result.problems.append(Problem(kind, round_number, order, want_card, got_card))
            else:
                result.correct += 1
            if not (want_card and got_card):
                continue
            want_seat, got_seat = want[order].seat, got[order].seat
            if want_seat and want_seat != got_seat:
                result.problems.append(Problem("wrong seat", round_number, order, want_seat, got_seat))
    return result


def report(result: Score) -> str:
    """The score as a few lines of text, then one line per problem."""
    wrong_suit, wrong_rank = result.tally("wrong suit"), result.tally("wrong rank")
    difference = result.count_read - result.count_expected
    lines = [
        f"cards: {result.cards_expected} expected, {result.cards_read} placed",
        f"matched: {result.matched} ({result.correct} right name, {wrong_suit + wrong_rank} wrong name: "
        f"{wrong_suit} wrong suit, {wrong_rank} wrong rank)",
        f"missed: {result.tally('missed')}",
        f"extra: {result.tally('extra')}",
        f"wrong seat: {result.tally('wrong seat')} (listed, not counted as errors)",
        f"running count: read {result.count_read:+d}, expected {result.count_expected:+d}, "
        f"difference {difference:+d}",
    ]
    if result.problems:
        lines.append("")
    for problem in result.problems:
        where = f"round {problem.round} #{problem.order}"
        if problem.kind == "missed":
            lines.append(f"{where}: {problem.expected} missed")
        elif problem.kind == "extra":
            lines.append(f"{where}: {problem.read} extra")
        else:
            lines.append(f"{where}: expected {problem.expected}, read {problem.read} ({problem.kind})")
    return "\n".join(lines)


def _name_problem(expected: str, read: str) -> str:
    """The kind of name mismatch between two cards at the same number, or "" when they agree."""
    if not read:
        return "missed"
    if not expected:
        return "extra"
    if expected == read:
        return ""
    same_rank = BACK not in (expected, read) and rank_of(expected) == rank_of(read)
    return "wrong suit" if same_rank else "wrong rank"


def _whole_number(text: str, path: Path, line: int) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"{path} line {line}: {text!r} is not a whole number") from None


@dataclass
class Game:
    """The figures of one saved game (gameLog.save_csv), for --games."""
    path: Path
    started: float          # seconds since the epoch at the start (the summary's started_wall)
    label: str
    model: str
    preprocess: str
    decks: int
    rounds: int
    seconds: float
    brightness: float | None
    counted: int
    real: int
    correct: int
    accuracy: float | None  # correct / real, None when no real card was dealt
    wrong: int
    double: int
    phantom: int
    missed: int


def read_game(path: Path) -> Game:
    """The figures of a game CSV (gameLog.save_csv): the figure,value rows after the marks, up to the
    blank row that ends them, so the tables saved after them are left alone.

    Raises ValueError naming the figure when the file has no figure section, a figure is missing, a
    number is bad or not finite, or a figure is one the game logger (gameLog.GameLog.figures) cannot
    save: a start time that is no date, decks outside 1 to MAX_DECKS, rounds below 1, seconds below 0, a
    brightness outside 0 to 255 (blank stays blank), cards counted or marks outside 0 to MAX_GAME_CARDS,
    real or correct cards outside that many either side of 0 or unlike the logger's formulas (real =
    counted - double - phantom + missed, correct = counted - wrong - double - phantom), or an accuracy
    blank for a game with real cards, given for one without, or not correct over real cards. Real and
    correct cards below 0, and a negative accuracy, from marks outnumbering the cards, are kept."""
    return _game(path, _figure_rows(path))


def _game(path: Path, figures: dict[str, str]) -> Game:
    """The game of path from its figure rows (_figure_rows), checked as read_game says."""
    mistakes = {kind: _figure(figures, kind, int) for kind in KINDS}
    game = Game(path=path, started=_figure(figures, "started_wall", _finite), label=_figure(figures, "label"),
                model=_figure(figures, "model"), preprocess=_figure(figures, "preprocess"),
                decks=_figure(figures, "decks", int), rounds=_figure(figures, "rounds", int),
                seconds=_figure(figures, "seconds", _finite),
                brightness=_figure(figures, "brightness", _finite, optional=True),
                counted=_figure(figures, "counted", int), real=_figure(figures, "real", int),
                correct=_figure(figures, "correct", int),
                accuracy=_figure(figures, "accuracy", _finite, optional=True), **mistakes)
    try:
        _started_text(game.started)
    except (OverflowError, OSError, ValueError):
        raise ValueError(f"started_wall: {figures['started_wall']!r} is not a time") from None
    if not 1 <= game.decks <= MAX_DECKS:
        raise ValueError(f"decks: {game.decks} is not 1 to {MAX_DECKS}")
    if game.rounds < 1:
        raise ValueError(f"rounds: {game.rounds} is less than 1")
    if game.seconds < 0:
        raise ValueError(f"seconds: {figures['seconds']!r} is less than 0")
    if game.brightness is not None and not 0 <= game.brightness <= 255:
        raise ValueError(f"brightness: {figures['brightness']!r} is not 0 to 255")
    for name in ("counted", *KINDS):
        if not 0 <= getattr(game, name) <= MAX_GAME_CARDS:
            raise ValueError(f"{name}: out of range, expected 0 to {MAX_GAME_CARDS}")
    for name in ("real", "correct"):
        if not -MAX_GAME_CARDS <= getattr(game, name) <= MAX_GAME_CARDS:
            raise ValueError(f"{name}: out of range, expected -{MAX_GAME_CARDS} to {MAX_GAME_CARDS}")
    real = game.counted - game.double - game.phantom + game.missed
    if game.real != real:
        raise ValueError(f"real: {game.real} is not counted - double - phantom + missed ({real})")
    correct = game.counted - game.wrong - game.double - game.phantom
    if game.correct != correct:
        raise ValueError(f"correct: {game.correct} is not counted - wrong - double - phantom ({correct})")
    if game.accuracy is None and game.real > 0:
        raise ValueError(f"accuracy: blank, but the game has {game.real} real cards")
    if game.accuracy is not None and game.real <= 0:
        raise ValueError("accuracy: given, but the game has no real card")
    if game.accuracy is not None and not math.isclose(game.accuracy, game.correct / game.real):
        raise ValueError(f"accuracy: {figures['accuracy']!r} is not correct / real cards, "
                         f"{game.correct} / {game.real}")
    return game


def _figure_rows(path: Path, folder: int | None = None, check=None) -> dict[str, str]:
    """The figure,value rows of a game CSV by name, read strictly up to the blank row that closes them;
    later tables are not read. The file is read in the default encoding, as save_csv writes it. Raises
    ValueError without a FIGURE_COLUMNS header, for bytes before the closing blank row that are not text
    in that encoding, for a badly quoted row (such as `label,"dim" lamp`), for a figure row without two
    columns, for a figure given twice, and for a path that is no regular file (_open_regular). With folder,
    an open folder, the file is path.name in it, opened relative to it. check is _open_regular's: it may
    refuse the opened file before any row is read."""
    figures = {}
    # surrogateescape lets undecodable bytes past the figures through; _text_row refuses them before
    opener = functools.partial(_open_regular, folder=folder, check=check)
    with open(path if folder is None else path.name, newline="", errors="surrogateescape", opener=opener) as file:
        rows = csv.reader(file, strict=True)
        try:
            for row in rows:
                _text_row(row, rows.line_num)
                if row == FIGURE_COLUMNS:
                    break
            else:
                raise ValueError("no figure section")
            for row in rows:
                _text_row(row, rows.line_num)
                if not row:
                    break
                if len(row) != 2:
                    raise ValueError(f"figure row {row!r} has {len(row)} columns, expected 2")
                if row[0] in figures:
                    raise ValueError(f"figure {row[0]} is given twice")
                figures[row[0]] = row[1]
        except csv.Error as error:
            raise ValueError(f"line {rows.line_num}: {error}") from None
    return figures


def _open_regular(path, flags: int, folder: int | None = None, check=None) -> int:
    """An opener for open: the descriptor of path, opened without waiting (O_NONBLOCK), so a named pipe
    or a device is never read and cannot stall the scan. Raises ValueError, the descriptor closed, when
    what was opened is no regular file. With folder (the scan of a games folder), path is a name in that
    open folder, and a link at that name is never followed (O_NOFOLLOW): ValueError (LINKED), so a file
    outside the folder, such as another user's log, is never read into the report or the chart. check,
    when given, is called with the descriptor before anything is read, and may refuse it by raising
    (_check_opened, for the scan by path); the descriptor is closed then."""
    no_follow = getattr(os, "O_NOFOLLOW", 0) if folder is not None else 0
    try:
        descriptor = os.open(path, flags | getattr(os, "O_NONBLOCK", 0) | no_follow, dir_fd=folder)
    except OSError as error:
        if no_follow and error.errno == errno.ELOOP:   # what O_NOFOLLOW gives for a link
            raise ValueError(LINKED) from None
        raise
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("not a regular file")
        if check is not None:
            check(descriptor)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _is_link(entry: os.stat_result) -> bool:
    """Whether entry, looked at without following a link (os.lstat), is a link: a symbolic link, or on
    Windows any reparse point, such as a junction."""
    return stat.S_ISLNK(entry.st_mode) or bool(getattr(entry, "st_file_attributes", 0)
                                                & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _check_opened(descriptor: int, entry: os.stat_result, held: int):
    """For the scan by path (Windows): raises ValueError (REPLACED_ENTRY), before any row is read, unless
    the open file descriptor is the file entry was (os.lstat of its name, no link) and really lies in the
    games folder held open as held (_held_folder). The folder of its final path, every link and junction
    resolved (_final_path), must be the held folder's final path exactly, with no case folded, since a
    case-sensitive folder may hold two folders whose names differ only in case; and the folder now at that
    path must be the held folder itself (device and file number). So a link, or any other file, put at
    the name, or a link put in place of the folder or a folder above it, is never read, even when the path
    is put back before this check.

    The final paths are normalized ones. Where Windows cannot normalize them (PermissionError: on a network
    share, a folder above may refuse to be queried), both are taken as opened instead, which still has
    every link resolved, and the same checks apply; the identity check then also covers two spellings of
    one folder, such as a short 8.3 name, only by refusing the file."""
    if not _same(os.fstat(descriptor), entry):
        raise ValueError(REPLACED_ENTRY)
    try:
        lies_in, held_at = os.path.dirname(_final_path(descriptor)), _final_path(held)
    except PermissionError:
        lies_in, held_at = os.path.dirname(_final_path(descriptor, opened=True)), _final_path(held, opened=True)
    if lies_in != held_at or not _same(_looked_at(Path(lies_in)), os.fstat(held)):
        raise ValueError(REPLACED_ENTRY)


def _final_path(descriptor: int, opened: bool = False) -> str:
    """Where the open file descriptor really is: its full path as the system has it for the open file itself,
    every link and junction resolved, whatever path it was opened by. Windows: GetFinalPathNameByHandleW,
    normalized, or with opened the name as opened (FILE_NAME_OPENED), which needs no folder above it to be
    queried; macOS: fcntl F_GETPATH; Linux: /proc/self/fd (opened changes nothing there). Raises OSError
    when it cannot be had: PermissionError where Windows cannot normalize it."""
    if os.name == "nt":
        import msvcrt
        return _handle_path(msvcrt.get_osfhandle(descriptor), opened)
    if sys.platform == "darwin":
        import fcntl
        return os.fsdecode(fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0])
    return os.readlink(f"/proc/self/fd/{descriptor}")


def _kernel32():
    """Windows' kernel32 functions that _final_path and _held_folder call, with their argument types."""
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetFinalPathNameByHandleW.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
    kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    kernel32.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                     wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _handle_path(handle: int, opened: bool = False) -> str:
    """Windows: the final path of the open handle (GetFinalPathNameByHandleW, as \\\\?\\C:\\...), normalized, or
    with opened as opened. Raises OSError."""
    import ctypes
    kernel32 = _kernel32()
    flags = 0x8 if opened else 0x0   # FILE_NAME_OPENED or FILE_NAME_NORMALIZED, each with VOLUME_NAME_DOS (0)
    size = 512
    while True:
        buffer = ctypes.create_unicode_buffer(size)
        length = kernel32.GetFinalPathNameByHandleW(handle, buffer, size, flags)
        if length == 0:
            raise ctypes.WinError(ctypes.get_last_error())
        if length < size:
            return buffer.value
        size = length + 1


@contextlib.contextmanager
def _held_folder(folder: Path):
    """For the scan by path: folder held open while the scan runs, as a file descriptor, so _check_opened
    can tell whether a file opened by path lies in it. On Windows it is opened to list it
    (FILE_LIST_DIRECTORY), access that takes part in the file system's sharing checks (unlike attribute
    access alone), and without delete sharing, so nobody can move or remove it while it is held: a rename
    needs delete access, which that sharing refuses. Raises FileNotFoundError when folder does not exist,
    and OSError when it cannot be opened."""
    if os.name != "nt":   # macOS and Linux scan by path only in tests (KEEPS_ACCESS off); there it is held so
        descriptor = os.open(folder, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    else:
        import ctypes
        import msvcrt
        from ctypes import wintypes
        kernel32 = _kernel32()
        # FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE; FILE_SHARE_READ | FILE_SHARE_WRITE, no
        # FILE_SHARE_DELETE; OPEN_EXISTING; FILE_FLAG_BACKUP_SEMANTICS, which a folder needs to be opened
        handle = kernel32.CreateFileW(str(folder), 0x1 | 0x80 | 0x100000, 0x1 | 0x2, None, 3, 0x02000000, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY)   # closing it closes the handle
        except BaseException:
            kernel32.CloseHandle(handle)
            raise
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _text_row(row: list[str], line: int):
    """Raises ValueError when a field of row, read with errors="surrogateescape", holds bytes that were not
    text in the file's encoding (they stand in it as lone surrogates, which do not encode)."""
    for value in row:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"line {line}: bytes that are not text in the file's encoding") from None


def _figure(figures: dict[str, str], name: str, convert=str, optional: bool = False):
    """The named figure converted; None for an empty optional one. Raises ValueError when missing or bad."""
    if name not in figures:
        raise ValueError(f"no figure {name}")
    text = figures[name]
    if optional and text == "":
        return None
    try:
        return convert(text)
    except ValueError:
        what = {int: "a whole number", _finite: "a finite number"}.get(convert, "a number")
        raise ValueError(f"{name}: {text!r} is not {what}") from None


def _finite(text: str) -> float:
    """text as a float. Raises ValueError for text that is no number, and for nan or infinity."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def _started_text(seconds: float) -> str:
    return time.strftime(TIME_FORMAT, time.localtime(seconds))


def _is_folder(path: Path) -> bool:
    """Whether path is a folder. A path that cannot be looked at counts as none, so a broken link or a file
    that refuses access stays a game file, which read_games then lists as skipped."""
    try:
        return path.is_dir()
    except OSError:   # Python 3.12 raises for a folder that can be listed but not entered
        return False


def read_games(folder: Path) -> tuple[list[Game], list[tuple[Path, str]]]:
    """Every *.csv file in folder as games in time order, and the files skipped as (path, reason): one that
    cannot be read, has no figure section, or has a figure missing or bad, and a link (LINKED), which is
    never followed, so a log outside folder never reaches the report or the chart. A folder inside it
    named *.csv is no game file and is left out. A folder that does not exist holds no games. Raises OSError when
    folder cannot be listed (it, or a folder it lies in, refuses access) or is not a folder.

    On macOS and Linux (KEEPS_ACCESS) folder is opened once and every file is listed, looked at, and opened
    relative to it (_read_games_in), so a path that leads elsewhere meanwhile cannot lend it another
    folder's games. Elsewhere (Windows) they go by path."""
    if not KEEPS_ACCESS:
        return _read_games_in(folder, None)
    try:
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        return [], []
    try:
        return _read_games_in(folder, descriptor)
    finally:
        os.close(descriptor)


def _read_games_in(folder: Path, descriptor: int | None) -> tuple[list[Game], list[tuple[Path, str]]]:
    """read_games for folder, open as descriptor: its *.csv files listed, looked at, and opened relative to
    it. With descriptor None, by path, and a folder that does not exist holds no games: each name is
    looked at without following a link (a link is skipped, LINKED), folder is held open (_held_folder), and
    the file opened is read only if it is the one looked at and really lies in the held folder
    (_check_opened), so an entry, or the folder, replaced in between is skipped (REPLACED_ENTRY) unread."""
    if descriptor is not None:
        return _scan(folder, descriptor, None)
    try:
        with _held_folder(folder) as held:
            return _scan(folder, None, held)
    except FileNotFoundError:
        return [], []


def _scan(folder: Path, descriptor: int | None, held: int | None) -> tuple[list[Game], list[tuple[Path, str]]]:
    """_read_games_in's listing and reading, relative to descriptor or, with held (folder held open by
    _held_folder), by path."""
    try:
        # by name, not suffix: a file named just .csv has no suffix but matches *.csv
        if descriptor is None:
            names = [path.name for path in folder.iterdir() if path.name.endswith(".csv") and not _is_folder(path)]
        else:
            names = [name for name in os.listdir(descriptor)
                     if name.endswith(".csv") and not _is_folder_in(descriptor, name)]
    except FileNotFoundError:
        return [], []
    games, skipped = [], []
    for name in sorted(names):
        path = folder / name
        try:
            check = None
            if descriptor is None:   # by path (Windows): what _open_regular's O_NOFOLLOW does, and more
                entry = os.lstat(path)
                if _is_link(entry):
                    raise ValueError(LINKED)
                check = functools.partial(_check_opened, entry=entry, held=held)
            games.append(_game(path, _figure_rows(path, descriptor, check)))
        except (OSError, ValueError, csv.Error) as error:
            skipped.append((path, str(error)))
    games.sort(key=lambda game: game.started)
    return games, skipped


def _is_folder_in(descriptor: int, name: str) -> bool:
    """Whether name in the open folder descriptor is a folder (following a link), as _is_folder says."""
    try:
        return stat.S_ISDIR(os.stat(name, dir_fd=descriptor).st_mode)
    except OSError:
        return False


def pooled(games: list[Game], key: str) -> list[tuple[str | int, int, int, int]]:
    """The games grouped by their saved "model", "label", or "decks": (value, games, real cards, correct)
    sorted by value. A blank model or label is its own group, "" (see _shown)."""
    groups: dict[str | int, tuple[int, int, int]] = {}
    for game in games:
        value = getattr(game, key)
        count, cards, correct = groups.get(value, (0, 0, 0))
        groups[value] = (count + 1, cards + game.real, correct + game.correct)
    return [(value, *totals) for value, totals in sorted(groups.items())]


def _shown(key: str, value, drawable=None) -> str:
    """A model, label, or decks as the report and chart show it, on one line: a blank one as "(no model)"
    or "(no label)". A saved value that reads like one of the names the report and chart make up (that
    placeholder, or OTHER_MODELS for a model), that starts with a quote, that starts or ends with a space
    (which a padded column would hide), or that holds a character with no print form (a line break, a
    tab) is shown in quotes, with its quotes, backslashes, and such characters escaped ("archive\\nrun",
    "model "), so no two saved values, nor a saved value and a made-up name, look alike. Groups are
    still kept by the value as saved. drawable, for the chart, escapes characters its font lacks too
    (_shown_parts)."""
    return "".join(_shown_parts(key, value, drawable))


def _shown_parts(key: str, value, drawable=None) -> list[str]:
    """_shown's text in parts: each saved character as shown, with a quote and an escape kept whole, so a
    line may break between any two parts. A placeholder is one part. drawable(char), when given, says
    whether the font to draw with holds char; a value with a character it lacks is quoted too, and that
    character escaped, so nothing is drawn as a missing-glyph box."""
    placeholder = f"(no {key})"
    if value == "":
        return [placeholder]
    reserved = {placeholder, OTHER_MODELS} if key == "model" else {placeholder}
    text = str(value)
    drawable = drawable or (lambda char: True)
    if not (text in reserved or text.startswith('"') or text != text.strip() or not text.isprintable()
            or not all(map(drawable, text))):
        return list(text)
    return ['"', *[_escaped(char, drawable) for char in text], '"']


def _escaped(char: str, drawable) -> str:
    """char as it shows inside quotes: as JSON escapes it (quotes, backslashes, control characters), and
    any other character with no print form (U+2028 and such), or not drawable, as \\uXXXX, or \\UXXXXXXXX
    past U+FFFF, so every escape reads back to one character."""
    quoted = json.dumps(char, ensure_ascii=False)[1:-1]
    return "".join(part if part.isprintable() and drawable(part)
                   else f"\\u{ord(part):04x}" if ord(part) <= 0xFFFF else f"\\U{ord(part):08x}" for part in quoted)


def _percent(share: float | None) -> str:
    return "-" if share is None else f"{100 * share:.1f}%"


def _pooled_accuracy(correct: int, cards: int) -> float | None:
    return correct / cards if cards else None


def games_report(games: list[Game], skipped: list[tuple[Path, str]]) -> str:
    """One row per game in the order given, numbered from 1 in its game column as draw_trend numbers it,
    the accuracy pooled by model, by label, and by decks (total correct over total real cards, with the
    games and cards in each group), then the files skipped."""
    rows = [[number, _started_text(game.started), _shown("label", game.label), _shown("model", game.model),
             game.decks, game.real, game.correct, _percent(game.accuracy), *[getattr(game, kind) for kind in KINDS]]
            for number, game in enumerate(games, start=1)]
    lines = _table(["game", "started", "label", "model", "decks", "cards", "correct", "accuracy", *KINDS], rows,
                   numeric_from=4)
    for key in ("model", "label", "decks"):
        groups = [[_shown(key, value), count, cards, correct, _percent(_pooled_accuracy(correct, cards))]
                  for value, count, cards, correct in pooled(games, key)]
        lines += ["", f"by {key}", *_table([key, "games", "cards", "correct", "accuracy"], groups, numeric_from=1)]
    if skipped:
        lines += ["", *[f"skipped {_one_line(path.name)}: {_one_line(reason)}" for path, reason in skipped]]
    return "\n".join(lines)


def _one_line(text: str) -> str:
    """text with each character that has no print form (a line break, a tab, a byte of a file name that
    is no text) escaped as _escaped writes it ("\\n", "\\u2028"), so a skipped file's name and reason
    stay on its one line."""
    return "".join(char if char.isprintable() else _escaped(char, str.isprintable) for char in text)


def _table(headers: list[str], rows: list[list], numeric_from: int) -> list[str]:
    """The headers and rows as lines of columns two spaces apart; columns from numeric_from are right-aligned."""
    cells = [headers, *[[str(value) for value in row] for row in rows]]
    widths = [max(len(row[column]) for row in cells) for column in range(len(headers))]
    lines = []
    for row in cells:
        aligned = [value.rjust(width) if column >= numeric_from else value.ljust(width)
                   for column, (value, width) in enumerate(zip(row, widths, strict=True))]
        lines.append("  ".join(aligned).rstrip())
    return lines


def render_trend(games: list[Game], path: Path):
    """Save draw_trend's chart of the games to path as a PNG, through _replace_with. Only on macOS and Linux
    (KEEPS_ACCESS); elsewhere it raises PermissionError before anything is drawn. Raises OSError, nothing
    saved, when the chart cannot be drawn (_trend_png)."""
    _check_saved_here()
    _replace_with(path, _trend_png(games))


def _check_saved_here():
    """Raises PermissionError where the chart is not saved (not KEEPS_ACCESS: Windows), before any drawing."""
    if not KEEPS_ACCESS:
        raise PermissionError("the chart is saved only on macOS and Linux, where its access can be kept; "
                              "the old chart, if any, is kept")


def _trend_png(games: list[Game]) -> bytes:
    """draw_trend's chart of the games as PNG bytes at CHART_DPI, whatever Matplotlib's settings say
    (savefig.dpi, savefig.bbox), trimmed to what is drawn plus CHART_PAD_INCHES but never larger than the
    figure itself (at most 12 by MAX_FIGURE_INCHES inches). What is drawn is measured with a renderer of
    the figure's own size, and anything past the figure's edge is cut off before the chart is rasterized,
    so no renderer, and no image, grows past the figure. It is measured and drawn with external TeX off
    (PLAIN_TEXT), as draw_trend makes it, so every text, saved labels and model names included, is drawn
    as written, never by TeX, whatever text.usetex says. Raises OSError, so the chart is reported as not
    saved ("cannot save ..."), when the renderer cannot draw it: an image too large for it (ValueError), or
    too little memory."""
    try:
        figure = draw_trend(games)
        import matplotlib  # after draw_trend, which picks the Agg backend
        import matplotlib.pyplot as plt
        from matplotlib.transforms import Bbox

        image = io.BytesIO()
        try:
            with matplotlib.rc_context(PLAIN_TEXT):
                edge = Bbox.from_bounds(0, 0, *figure.get_size_inches())
                drawn = figure.get_tightbbox(figure.canvas.get_renderer())   # in inches, at the figure's dpi
                crop = Bbox.intersection(drawn.padded(CHART_PAD_INCHES), edge) or edge
                figure.savefig(image, format="png", dpi=CHART_DPI, facecolor=PANEL, bbox_inches=crop)
        finally:
            plt.close(figure)
    except (ValueError, OverflowError, MemoryError) as error:
        raise OSError(f"the chart could not be drawn ({error}); the old chart, if any, is kept") from error
    return image.getvalue()


def _replace_with(path: Path, data: bytes, folder: int | None = None):
    """Put a file holding data at path. It is written in full to a new file, then moved into path's place,
    so a file or link already at path is replaced, never written through (a link's target keeps its
    contents), and a failed write leaves it as it was, with no partial file behind.

    Only on systems that keep file access here (KEEPS_ACCESS: macOS and Linux); elsewhere it raises
    PermissionError and writes nothing. folder is path's folder already open, as report_games opens it
    before it reads the games; None opens path's folder here. Every step works relative to that open
    folder, which is locked (flock) for the whole save, so two runs saving there take turns. path's folder
    must still be that open folder once the lock is held, and again just before the chart goes in: the
    save commits to the open folder at that last check. Otherwise PermissionError, and nothing is written
    to path. Any folder this user may write in will do. Where anyone but this user and root may rename
    entries (_shared), such as a folder of the group's, or another user's, nothing is removed or changed by
    a name that someone else could have swapped meanwhile.

    The work happens in this user's private folder beside path (_private_folder), which only its owner may
    enter, so nobody else can open or swap what is in it. Every chart a save replaces is kept there, each
    under a name of its own (_keep_replaced), until the user removes it, so the folder stays once a chart
    was replaced; otherwise it is removed when this run made it and nobody else may rename entries
    beside it. The new file is made
    there, mode 0600, and inherits no
    access that applies to anyone else. It then takes the access _target_access finds (_give_access): that
    of a regular file already at path, read from that file as opened in the folder, or else that of an
    ordinary new file in path's folder. That is its permission bits, its access control list
    (_access_list, or none), and its group when the bits let a group read.

    It goes in by one rename that cannot overwrite what it should not (_publish): a first chart, already
    given its access, only while path is still free; a replacement, still private, by swapping it with
    the file looked at, and given its access only once what came out is known to be that file, with the
    same contents and access (else, or when interrupted, the swap is undone). If the private folder cannot
    be used, the access cannot be read or copied, path changed meanwhile, a folder, socket, named pipe or
    device is at path, or the file system cannot rename so, PermissionError is raised and whatever is at
    path is kept. The new file belongs to whoever runs
    this. Other extended attributes are not copied."""
    _check_saved_here()
    import fcntl

    opened = folder is None
    if opened:
        folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(folder, fcntl.LOCK_EX)   # let go when folder is closed; this may wait for another run
        _check_still_there(folder, path)
        shared = _shared(folder)
        workspace, workspace_name, ours = _private_folder(folder, path)
        try:
            target = _target_access(folder, workspace, workspace_name, path, shared)
            try:
                chart, name = _write_private(workspace, path.name, data, target)
                written = None
                try:
                    written = os.fstat(chart)
                    _check_still_there(folder, path)   # the last check: from here the chart goes into folder
                    _publish(folder, workspace, workspace_name, name, path, target, chart, written)
                except BaseException:
                    with contextlib.suppress(OSError):   # this run's own file, never one taken from path
                        _remove_own(workspace, name, written, os.unlink)
                    raise
                finally:
                    os.close(chart)
            finally:
                if target.descriptor is not None:
                    os.close(target.descriptor)
        finally:
            made = os.fstat(workspace)
            os.close(workspace)
            if ours and not shared:   # this run's folder, and nobody else may rename it here
                with contextlib.suppress(OSError):   # not when it holds anything, such as a file kept there
                    _remove_own(folder, workspace_name, made, os.rmdir)
    finally:
        if opened:
            os.close(folder)


def _check_still_there(folder: int, path: Path):
    """Raises PermissionError when path's folder is no longer the open folder folder (moved or replaced)."""
    if not _same(_looked_at(path.parent), os.fstat(folder)):
        raise PermissionError(f"{path.parent} was moved or replaced before the chart was saved; no chart is "
                              "saved")


@dataclass
class _Target:
    """What _target_access found at the chart's name, and the access the new chart gets."""
    found: os.stat_result | None   # what is there, looked at without following a link; None for nothing
    descriptor: int | None         # found opened, when it is a regular file: held until the save ends
    mode: int                      # permission bits
    group: int
    access: str | bytes | None     # access control list, from _access_list
    digest: bytes | None = None    # found's contents, hashed (_digest), when it is a regular file


def _same(one: os.stat_result | None, other: os.stat_result | None) -> bool:
    """Whether two looks at files saw the same file (device and inode)."""
    return one is not None and other is not None and (one.st_dev, one.st_ino) == (other.st_dev, other.st_ino)


def _looked_at(path: Path) -> os.stat_result | None:
    """path's os.stat, or None when it cannot be looked at."""
    try:
        return os.stat(path)
    except OSError:
        return None


def _entry(folder: int, name: str) -> os.stat_result | None:
    """name in the open folder folder, looked at without following a link; None when it cannot be."""
    try:
        return os.stat(name, dir_fd=folder, follow_symlinks=False)
    except OSError:
        return None


def _digest(descriptor: int) -> bytes:
    """A SHA-256 hash of the contents of the open file descriptor, read from its start."""
    contents, offset = hashlib.sha256(), 0
    while block := os.pread(descriptor, 1 << 16, offset):
        contents.update(block)
        offset += len(block)
    return contents.digest()


def _shared(folder: int) -> bool:
    """Whether a user other than this one and root may rename entries in the open folder folder: another
    user owns it, its mode lets the group or others write without the sticky bit, or its macOS access
    control list lets anyone do more than read it (MACOS_READ_RIGHTS)."""
    made = os.fstat(folder)
    if made.st_uid not in (os.geteuid(), 0):
        return True
    if made.st_mode & 0o022 and not made.st_mode & stat.S_ISVTX:
        return True
    if sys.platform == "darwin":
        for entry in (_access_list(folder) or "").splitlines()[1:]:   # tag:uuid:name:id:kind[,flags]:rights
            fields = entry.split(":")
            kind, rights = fields[4].split(","), set(fields[5].split(","))
            if "allow" in kind and "only_inherit" not in kind and rights - MACOS_READ_RIGHTS:
                return True
    return False


def _remove_own(folder: int, name: str, made: os.stat_result | None, remove):
    """Remove name from the open folder folder with remove (os.unlink or os.rmdir) if it is the file made.
    Only for a folder where nobody else may rename it meanwhile: the private folder, or a folder that is not
    _shared."""
    if _same(_entry(folder, name), made):
        remove(name, dir_fd=folder)


def _discard(folder: int, workspace: int, workspace_name: str, name: str, made: os.stat_result, path: Path):
    """Remove the file this run made at name in the open folder folder (made: how it looked), where others
    may rename entries. It is first moved, without replacing anything there, to a free name in the open
    private folder workspace (workspace_name), where nobody else can swap it, and removed there only if it
    is that file. Another file, put at name before the move, is moved back; if its name was taken
    meanwhile, it is kept in workspace, and PermissionError says where. Where the file system has no
    exclusive rename (ENOTSUP), nothing is moved, since a file put at name could not be put back without a
    chance of replacing another: PermissionError, whatever is at name left untouched, since it cannot be
    checked to be this run's file without the move.

    The move, the check and the move back are one step to recover from: if any of them fails or is
    interrupted (KeyboardInterrupt), what is at the free name in workspace tells whether the move took
    place. Only this user adds names there, and the name was free before the move. This run's own file
    is removed, and another file is put back; if it cannot be, the interrupt goes on with a note of where
    it is kept."""
    for attempt in range(100):   # a free name: a file kept there already, such as one an earlier run could
        kept = name if attempt == 0 else f"{name}.{attempt}"   # not put back, is never replaced
        if _entry(workspace, kept) is None:
            break
    else:
        raise FileExistsError(f"no free name in {path.parent / workspace_name} for the empty file beside {path}")
    try:
        try:
            _rename(folder, name, workspace, kept, "exclusive")
        except FileNotFoundError:
            return
        except OSError as error:   # nothing was moved: another file at name stays where it is
            if error.errno != errno.ENOTSUP:
                raise
            raise PermissionError(f"{path.parent} cannot move a file without a chance of replacing another, so "
                                  f"whatever is at {path.parent / name} is left untouched: it could not be "
                                  "checked to be the empty file this run made") from error
        if _same(_entry(workspace, kept), made):
            os.unlink(kept, dir_fd=workspace)
            return
        _rename(workspace, kept, folder, name, "exclusive")
    except BaseException as error:
        moved = _entry(workspace, kept)
        if moved is None:   # nothing was moved here, or it is back where it was
            raise
        if _same(moved, made):   # this run's own empty file
            with contextlib.suppress(OSError):
                os.unlink(kept, dir_fd=workspace)
            raise
        try:
            _rename(workspace, kept, folder, name, "exclusive")
        except OSError as lost:
            message = (f"a file put at {path.parent / name} could not be put back ({lost}); it is kept at "
                       f"{path.parent / workspace_name / kept}")
            if isinstance(error, Exception):
                raise PermissionError(message) from error
            error.add_note(message)
            raise error from None
        raise


def _write_private(workspace: int, base: str, data: bytes, target: _Target) -> tuple[int, str]:
    """Write data to a new file in the open private folder workspace, named base and a number of this run,
    give it target's group when target's mode lets a group read, and return it open, still mode 0600, for
    _give_access, and its name. Raises PermissionError if the new file is not private as made (on Linux,
    its group bits bound every list entry it inherits), or the group cannot be given; a file it made is
    removed then."""
    for attempt in range(100):
        name = f"{base}.{os.getpid()}-{attempt}"
        try:
            descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                                 dir_fd=workspace)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(f"no free name for the new chart in the private folder beside {base}")
    try:
        listed = _access_list(descriptor)   # raises for a Linux list this cannot copy
        if os.fstat(descriptor).st_mode & 0o077 or (sys.platform == "darwin" and listed):
            raise PermissionError("cannot make the new chart private while it is written; the old chart is kept")
        with open(descriptor, "wb", closefd=False) as file:
            file.write(data)
        os.fsync(descriptor)
        if target.mode & 0o070 and os.fstat(descriptor).st_gid != target.group:
            try:   # the bits are for that group, not for the one this file was given
                os.fchown(descriptor, -1, target.group)
            except OSError as error:
                raise PermissionError(f"cannot give the new chart the group {target.group}, which may read it; "
                                      "the old chart is kept") from error
        return descriptor, name
    except BaseException:
        os.close(descriptor)
        with contextlib.suppress(OSError):
            os.unlink(name, dir_fd=workspace)
        raise


def _give_access(descriptor: int, target: _Target):
    """Give the open new chart target's access control list (or none) and permission bits."""
    _set_access_list(descriptor, target.access)
    os.chmod(descriptor, target.mode)


def _publish(folder: int, workspace: int, workspace_name: str, name: str, path: Path, target: _Target,
             chart: int, written: os.stat_result):
    """Move the new chart, name in the open private folder workspace (workspace_name; chart: it open,
    written: how it looked), to path.name in the open folder folder, in one rename (_rename). With nothing
    at path before (target.found None), it is given its access, then goes in only if the name is still
    free. Else it is swapped, still private, with what is there; only if what comes out is target's file,
    with the contents and access read from it (_unchanged), is the chart given that access. What came out
    is then kept in workspace under a name of its own (_keep_replaced), beside every chart replaced
    before, and is never removed here: a program that still has an old chart open may write to it after
    the check, and nothing can stop that, so such a write is always kept.

    The swap and the check are one step to undo: if either fails or is interrupted (KeyboardInterrupt),
    whether the swap happened is told from what is at name in workspace, and if it did, it is swapped back
    (_put_back). An interrupt then goes on, with a note of where a file is kept if the swap back could not
    finish. Raises PermissionError, keeping what is at path, when that changed, and also when the file
    system cannot rename so: a rename that might overwrite another file is never used."""
    changed = PermissionError(f"{path} changed while the new chart was written; what is there now is kept")
    unsupported = (f"{path.parent} cannot take a chart without a chance of overwriting another file there; the "
                   "old chart, if any, is kept")
    if target.found is None:
        _give_access(chart, target)
        try:
            _rename(workspace, name, folder, path.name, "exclusive")
        except (FileExistsError, FileNotFoundError):   # a file put there meanwhile
            raise changed from None
        except OSError as error:
            if error.errno != errno.ENOTSUP:
                raise
            raise PermissionError(unsupported) from error
        return
    try:
        try:
            _rename(workspace, name, folder, path.name, "swap")
        except FileNotFoundError:   # the file looked at is gone
            raise changed from None
        except OSError as error:
            if error.errno != errno.ENOTSUP:
                raise
            raise PermissionError(unsupported) from error
        if not _unchanged(target, os.stat(name, dir_fd=workspace, follow_symlinks=False)):
            raise changed
        _give_access(chart, target)   # only now may anyone but its owner read it
    except BaseException as error:
        there = _entry(workspace, name)
        if there is None or _same(there, written):   # the swap did not happen: nothing to undo
            raise
        try:
            _put_back(folder, workspace, workspace_name, name, path, written)
        except PermissionError as lost:
            if isinstance(error, Exception):
                raise
            error.add_note(str(lost))
            raise error from None
        if error is changed or not isinstance(error, Exception):
            raise
        raise PermissionError(f"the new chart could not be checked or given its access in place ({error}); "
                              f"what was at {path} is put back") from error
    _keep_replaced(workspace, name, path)


def _keep_replaced(workspace: int, name: str, path: Path):
    """Give the chart _publish took out of path, name in the open private folder workspace, a name of its
    own there, "{path.name}.replaced-<date>-<time>" (with "-2", "-3", ... after it when that is taken),
    by a rename that never replaces another file, so every chart replaced stays kept. A program that
    still has one open may write to it at any time, which nothing here can rule out, so none is ever
    removed here: removing them is left to the user. If no such name can be given, it stays kept at name,
    which no later save reuses (_write_private makes only new names)."""
    base = f"{path.name}.replaced-{time.strftime('%Y%m%d-%H%M%S')}"
    for attempt in range(1, 1000):
        kept = base if attempt == 1 else f"{base}-{attempt}"
        if _entry(workspace, kept) is not None:   # only this user adds names in workspace
            continue
        try:
            _rename(workspace, name, workspace, kept, "exclusive")
            return
        except FileExistsError:
            continue
        except OSError as error:
            if error.errno != errno.ENOTSUP:
                return
            with contextlib.suppress(OSError):   # kept is free, as looked, and only this user adds names here
                os.rename(name, kept, src_dir_fd=workspace, dst_dir_fd=workspace)
            return


def _put_back(folder: int, workspace: int, workspace_name: str, name: str, path: Path,
              written: os.stat_result):
    """Swap name in the open private folder workspace back with path.name in the open folder folder, so
    what _publish swapped out of path is there again and the new chart (written) in workspace. Raises
    PermissionError when what comes back to workspace is another file, which is then kept there."""
    try:
        _rename(workspace, name, folder, path.name, "swap")
    except FileNotFoundError:   # the new chart was taken away meanwhile: put what was there back alone
        with contextlib.suppress(OSError):
            _rename(workspace, name, folder, path.name, "exclusive")
    except OSError:
        pass
    there = _entry(workspace, name)
    if there is not None and not _same(there, written):
        raise PermissionError(f"{path} changed again while what was there was put back; the file taken "
                              f"from it is kept at {path.parent / workspace_name / name}")


def _unchanged(target: _Target, taken: os.stat_result) -> bool:
    """Whether taken, the file swapped out of the chart's place, is target's file: for a regular file, still
    with the size, modification time, contents (_digest) and access read from it, so a file written in place
    meanwhile is told apart."""
    if not _same(taken, target.found):
        return False
    if target.descriptor is None:   # a link or other entry: its access was never copied
        return True
    now, then = os.fstat(target.descriptor), target.found
    return ((now.st_size, now.st_mtime_ns, now.st_mode & 0o777, now.st_gid)
            == (then.st_size, then.st_mtime_ns, target.mode, target.group)
            and _access_list(target.descriptor) == target.access and _digest(target.descriptor) == target.digest)


@functools.cache
def _rename_with_flags():
    """libc's rename that takes flags (renameatx_np on macOS, renameat2 on Linux), set up for ctypes, or
    None when this system has none."""
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c") if sys.platform == "darwin" else None, use_errno=True)
    function = getattr(libc, "renameatx_np" if sys.platform == "darwin" else "renameat2", None)
    if function is not None:
        function.restype = ctypes.c_int
        function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    return function


def _rename(source: int, source_name: str, target: int, target_name: str, how: str):
    """Move source_name in the open folder source to target_name in the open folder target in one step
    (RENAME_FLAGS): "exclusive" raises FileExistsError if target has one; "swap" trades the two, and raises
    FileNotFoundError if either is missing. Raises OSError with errno ENOTSUP where this system or file
    system cannot."""
    import ctypes

    function = _rename_with_flags()
    if function is None:
        raise OSError(errno.ENOTSUP, "this system has no rename that takes flags", target_name)
    if function(source, os.fsencode(source_name), target, os.fsencode(target_name), RENAME_FLAGS[how]) != 0:
        code = ctypes.get_errno()
        if code in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):   # Linux says EINVAL for a flag it lacks
            code = errno.ENOTSUP
        raise OSError(code, os.strerror(code), target_name)


def _target_access(folder: int, workspace: int, workspace_name: str, path: Path, shared: bool) -> _Target:
    """What is at path.name in the open folder folder, looked at without following a link, and the access
    a new file there should get. For a regular file there, that is its own permission bits, group and
    access control list, all read from it as opened relative to folder (kept open in the result, for
    _publish to know it again, with a hash of its contents). Otherwise it is those of an ordinary new file
    in the folder, read from an empty file made there as any program makes one (mode 0666, so the umask and
    the folder's default lists apply) and then removed: where others may rename entries (shared), through
    the open private folder workspace (_discard); elsewhere by its name, if it is still that file
    (_remove_own), as nobody but this user and root can put another there. Only a regular file or a link
    (which is replaced, never followed) may be at path. Raises PermissionError, whatever is there kept,
    when the access cannot be read so, or when a folder, socket, named pipe or device is at path, before
    anything is staged."""
    try:
        try:
            found = os.stat(path.name, dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:
            found = None
        if found is not None and stat.S_ISDIR(found.st_mode):
            raise IsADirectoryError(errno.EISDIR, "a folder is there", str(path))
        if found is not None and not (stat.S_ISREG(found.st_mode) or stat.S_ISLNK(found.st_mode)):
            raise FileExistsError(errno.EEXIST, "a socket, pipe or device is there", str(path))
        if found is not None and stat.S_ISREG(found.st_mode):
            descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
            try:
                held = os.fstat(descriptor)
                if not _same(held, found):
                    raise FileExistsError(errno.EEXIST, "it changed while it was read", str(path))
                return _Target(held, descriptor, held.st_mode & 0o777, held.st_gid, _access_list(descriptor),
                               _digest(descriptor))
            except BaseException:
                os.close(descriptor)
                raise
        for attempt in range(100):
            probe = f".{path.name}.{os.getpid()}-{attempt}.probe"
            try:
                descriptor = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666,
                                     dir_fd=folder)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(f"no free name for a file beside {path}")
        try:
            made = os.fstat(descriptor)
            try:
                return _Target(found, None, made.st_mode & 0o777, made.st_gid, _access_list(descriptor))
            finally:
                if shared:
                    _discard(folder, workspace, workspace_name, probe, made, path)
                else:
                    _remove_own(folder, probe, made, os.unlink)
        finally:
            os.close(descriptor)
    except OSError as error:
        raise PermissionError(f"cannot find the access the new chart should get ({error}); "
                              "the old chart is kept") from error


def _private_folder(folder: int, path: Path) -> tuple[int, str, bool]:
    """This user's private folder beside path in the open folder folder, ".{path.name}.{uid}.d", open, its
    name, and whether this run made it. Each user has their own, so users who share a games folder do not
    get in each other's way. It is made (_make_private_folder: mode 0700, inheriting no access control
    list entries) when missing, and otherwise reused as it is, as one is kept between runs where others
    may rename entries (_shared), and holds every chart a save replaced and any file kept there. It is opened
    without following a link and used only if it is a folder of this user's whose mode lets no group or
    others in (on Linux those bits also bound every access control list entry, there and on a file made
    0600 in it), and on macOS whose list allows no one anything. Its list is never changed, so a folder
    someone swaps in at its name between the mkdir and the open keeps the access it has. Anything else
    found there is left as it is, and PermissionError is raised, the old chart kept."""
    name = f".{path.name}.{os.geteuid()}.d"
    try:
        _make_private_folder(folder, name)
        created = True
    except FileExistsError:
        created = False
    refused = PermissionError(f"{path.parent / name} is not a private folder of this user's, so the chart cannot "
                              "be written there safely; the old chart is kept")
    try:
        workspace = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
    except OSError as error:   # a link, or no folder, put in its place
        raise refused from error
    try:
        made = os.fstat(workspace)
        if not stat.S_ISDIR(made.st_mode) or made.st_uid != os.geteuid() or made.st_mode & 0o077:
            raise refused
        if sys.platform == "darwin":
            entries = (_access_list(workspace) or "").splitlines()[1:]   # tag:uuid:name:id:kind[,flags]:rights
            if any("allow" in entry.split(":")[4].split(",") for entry in entries):
                raise refused
    except BaseException:
        os.close(workspace)
        raise
    return workspace, name, created


def _make_private_folder(folder: int, name: str):
    """Make the folder name, mode 0700, in the open folder folder; FileExistsError when name is taken. On
    macOS it is made by mkdirx_np with an empty access control list flagged to inherit nothing
    (ACL_FLAG_NO_INHERIT), so entries that folder passes to new folders never reach it and nothing need be
    removed from it afterwards. mkdirx_np takes only a path, so the working folder is folder for that one
    call (this runs on one thread), and is put back after it."""
    if sys.platform != "darwin":
        os.mkdir(name, 0o700, dir_fd=folder)
        return
    import ctypes

    libc = _macos_libc()
    acl, security = libc.acl_init(1), None
    if not acl:
        raise _macos_error(name)
    try:
        flags = ctypes.c_void_p()
        if libc.acl_get_flagset_np(acl, ctypes.byref(flags)) != 0 or libc.acl_add_flag_np(
                flags, ACL_FLAG_NO_INHERIT) != 0:
            raise _macos_error(name)
        security = libc.filesec_init()
        if not security:
            raise _macos_error(name)
        held, mode = ctypes.c_void_p(acl), ctypes.c_uint16(0o700)
        if (libc.filesec_set_property(security, FILESEC_ACL, ctypes.byref(held)) != 0
                or libc.filesec_set_property(security, FILESEC_MODE, ctypes.byref(mode)) != 0):
            raise _macos_error(name)
        back = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fchdir(folder)
            made = libc.mkdirx_np(os.fsencode(name), security)
            failed = None if made == 0 else _macos_error(name)
        finally:
            os.fchdir(back)
            os.close(back)
        if failed is not None:
            raise failed
    finally:
        if security:
            libc.filesec_free(security)
        libc.acl_free(acl)


def _access_list(descriptor: int) -> str | bytes | None:
    """The access control list of the open file descriptor in the form _set_access_list takes, or None
    when it has no entries. macOS lists are read through libc; Linux POSIX lists through their extended
    attribute (LINUX_ACL). Raises PermissionError for a Linux list of another kind (such as an NFSv4 one),
    which this cannot copy. Other systems (Windows) have none to read here."""
    if sys.platform == "darwin":
        return _macos_access_list(descriptor)
    if not hasattr(os, "listxattr"):
        return None
    try:
        names = os.listxattr(descriptor)
    except OSError as error:
        if error.errno in (errno.ENOTSUP, errno.EOPNOTSUPP):   # a file system with no extended attributes
            return None
        raise
    foreign = [name for name in names if name.startswith("system.") and "acl" in name and name != LINUX_ACL]
    if foreign:
        raise PermissionError(f"an access control list of a kind this cannot copy ({foreign[0]})")
    return os.getxattr(descriptor, LINUX_ACL) if LINUX_ACL in names else None


def _set_access_list(descriptor: int, access: str | bytes | None):
    """Give the open file descriptor the access control list access (from _access_list), or none."""
    if sys.platform == "darwin":
        _set_macos_access_list(descriptor, access)
    elif access is not None:
        os.setxattr(descriptor, LINUX_ACL, access)
    elif hasattr(os, "removexattr"):
        try:
            os.removexattr(descriptor, LINUX_ACL)
        except OSError as error:
            if error.errno not in (errno.ENODATA, errno.ENOTSUP, errno.EOPNOTSUPP):   # none there, or none allowed
                raise


@functools.cache
def _macos_libc():
    """macOS libc, its access control list calls set up for ctypes."""
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    pointer, number = ctypes.c_void_p, ctypes.c_int
    for name, result, arguments in [("acl_get_fd_np", pointer, [number, number]),
                                    ("acl_set_fd_np", number, [number, pointer, number]),
                                    ("acl_get_entry", number, [pointer, number, ctypes.POINTER(pointer)]),
                                    ("acl_to_text", pointer, [pointer, pointer]),
                                    ("acl_from_text", pointer, [ctypes.c_char_p]),
                                    ("acl_init", pointer, [number]),
                                    ("acl_free", number, [pointer]),
                                    ("acl_get_flagset_np", number, [pointer, ctypes.POINTER(pointer)]),
                                    ("acl_add_flag_np", number, [pointer, number]),
                                    ("filesec_init", pointer, []),
                                    ("filesec_set_property", number, [pointer, number, pointer]),
                                    ("filesec_free", None, [pointer]),
                                    ("mkdirx_np", number, [ctypes.c_char_p, pointer])]:
        function = getattr(libc, name)
        function.restype, function.argtypes = result, arguments
    return libc


def _macos_error(target) -> OSError:
    import ctypes

    code = ctypes.get_errno()
    return OSError(code, os.strerror(code), str(target))


def _macos_access_list(descriptor: int) -> str | None:
    """The open file descriptor's macOS access control list as text (acl_to_text), or None when it has no
    entries."""
    import ctypes

    libc = _macos_libc()
    acl = libc.acl_get_fd_np(descriptor, ACL_TYPE_EXTENDED)
    if not acl:
        if ctypes.get_errno() == errno.ENOENT:   # no list at all
            return None
        raise _macos_error(descriptor)
    try:
        entry = ctypes.c_void_p()
        if libc.acl_get_entry(acl, 0, ctypes.byref(entry)) != 0:   # 0 is ACL_FIRST_ENTRY: an empty list
            return None
        text = libc.acl_to_text(acl, None)
        if not text:
            raise _macos_error(descriptor)
        try:
            return ctypes.string_at(text).decode()
        finally:
            libc.acl_free(text)
    finally:
        libc.acl_free(acl)


def _set_macos_access_list(descriptor: int, access: str | None):
    """Give the open file descriptor the macOS access control list access (text), or an empty one."""
    libc = _macos_libc()
    acl = libc.acl_from_text(access.encode()) if access else libc.acl_init(1)
    if not acl:
        raise _macos_error(descriptor)
    try:
        if libc.acl_set_fd_np(descriptor, acl, ACL_TYPE_EXTENDED) != 0:
            raise _macos_error(descriptor)
    finally:
        libc.acl_free(acl)


def draw_trend(games: list[Game]):
    """A matplotlib figure, in the game summary's colours, of the accuracy of each game in the order given:
    one line per model with its own colour and marker (MODEL_COLOURS, in the order the models first
    played; a sixth and later model share grey as OTHER_MODELS), a legend naming the models in rows of
    LEGEND_COLUMNS between the title and the chart, and the games numbered 1, 2, ... along the bottom
    (every few games when the numbers would crowd). A key under the chart lists each charted game's
    number, start time, and label, in KEY_COLUMNS columns: _key_lines escapes characters the key font
    lacks and wraps an entry onto further lines by its drawn width, and the figure grows to fit them, but
    never past MAX_FIGURE_INCHES tall. So every point drawn has its label in the key. When not every entry
    fits, the chart and the key hold the longest run of latest games that fits with its own legend and a
    line (gid "left out of the key") saying which earlier games they leave out, numbered as the report
    numbers them; the report lists every game. A model's colour and marker go by the order the models first
    played in the whole archive, so they stay the same whichever games are charted. Each line of an entry
    has the gid "key <number>". Labels and model names are drawn as written, dollar signs and leading
    underscores included. A game with no real card draws no point; the accuracy
    axis reaches down to the lowest point, a negative one too.

    The figure is made with Matplotlib's external TeX off (PLAIN_TEXT), whatever text.usetex says, so a
    saved label or model name, such as one with "#", "$" or "_", is never handed to TeX: each of its texts
    keeps TeX off when drawn later too, and tick labels added as it is drawn copy the first one's. _trend_png
    measures and draws it under PLAIN_TEXT as well, for any text Matplotlib makes only then."""
    import matplotlib
    matplotlib.use("Agg")

    with matplotlib.rc_context(PLAIN_TEXT):
        return _draw_trend(games)


def _draw_trend(games: list[Game]):
    """draw_trend's figure, made under the Matplotlib settings in force."""
    import matplotlib.pyplot as plt

    legend_font, legend_drawable = _font_with_glyphs(size=9)
    legend_top, chart_height = 0.6, 4.0   # inches from the figure's top edge, under the title; the chart's own
    # colours and markers go by the order the models first played in the whole archive, so a model keeps
    # them however many earlier games the chart leaves out
    archive_series = _model_series(games, legend_drawable)
    series_of = {id(game): index for index, (*_, played) in enumerate(archive_series) for game in played}

    def key_top_for(legend_entries: int) -> float:   # inches from the top to the key, under that many entries
        return legend_top + math.ceil(legend_entries / LEGEND_COLUMNS) * LEGEND_ROW_INCHES + 0.25 + chart_height + 0.8

    def key_room(legend_entries: int, note_rows: int) -> int:   # key rows that fit under MAX_FIGURE_INCHES
        return int((MAX_FIGURE_INCHES - key_top_for(legend_entries) - 0.35 - 0.2) / KEY_ROW_INCHES) - note_rows

    figure = plt.figure(figsize=(12, 1), dpi=CHART_DPI, facecolor=PANEL)   # its height follows from the key's lines
    font, drawable = _font_with_glyphs(family="monospace", size=8)
    renderer = figure.canvas.get_renderer()
    room = (12 * 0.89 / KEY_COLUMNS - KEY_GAP_INCHES) * figure.dpi    # pixels a key line may span

    def fits(line: str) -> bool:
        return renderer.get_text_width_height_descent(line, font, ismath=False)[0] <= room

    # the chart and its key hold every game when all their key entries fit within MAX_FIGURE_INCHES, and
    # otherwise the longest run of latest games that fits with its own legend and a row to say which earlier
    # games it leaves out; the report numbers and lists every game alike. A longer run never needs fewer
    # lines, nor more room than the legend leaves, so the search ends once even its lines spread evenly
    # over KEY_COLUMNS columns, without a note, cannot fit.
    entries, total, scored = [], 0, set()   # entries: games[index:]'s, in order; total: their lines
    first = len(games)   # first: how many games, from game 1 on, the chart leaves out
    for index in range(len(games) - 1, -1, -1):
        game = games[index]
        entries.insert(0, _key_lines(game.label, f"{index + 1:>3}  {_started_text(game.started)}  ", fits,
                                     drawable))
        total += len(entries[0])
        if game.accuracy is not None:
            scored.add(series_of[id(game)])
        if math.ceil(total / KEY_COLUMNS) > key_room(len(scored), 0):
            break
        if _key_columns(entries)[1] <= key_room(len(scored), 1 if index else 0):
            first = index
    key_lines = entries[first - len(games) + len(entries):] if first < len(games) else []
    shown = {id(game) for game in games[first:]}
    series = [(name, colour, marker, [game for game in played if id(game) in shown])
              for name, colour, marker, played in archive_series]
    series = [entry for entry in series if any(game.accuracy is not None for game in entry[3])]
    chart_top = key_top_for(len(series)) - chart_height - 0.8
    key_top = key_top_for(len(series))
    columns, key_rows = _key_columns(key_lines)
    note_rows = 1 if first else 0
    height = key_top + 0.35 + (note_rows + key_rows) * KEY_ROW_INCHES + 0.2
    figure.set_size_inches(12, height)
    figure.text(0.07, 1 - 0.2 / height, "Reader accuracy by game", color=TEXT, fontsize=12, va="top")
    axes = figure.add_axes((0.07, 1 - (chart_top + chart_height) / height, 0.89, chart_height / height),
                           facecolor=PANEL)
    lines = _plot_accuracy(axes, games[first:], series, first)
    if lines:
        numbers = {id(game): number for number, game in enumerate(games, start=1)}
        legend_room = (12 * 0.89 / LEGEND_COLUMNS - LEGEND_HANDLE_INCHES) * figure.dpi   # pixels a name may span

        def legend_fits(name: str) -> bool:
            return renderer.get_text_width_height_descent(name, legend_font, ismath=False)[0] <= legend_room

        names = _legend_names([name for name, *_ in series], [numbers[id(played[0])] for *_, played in series],
                              legend_fits)
        _draw_legend(figure, lines, names, (0.07, 1 - legend_top / height), legend_font)
    figure.text(0.07, 1 - key_top / height, "Games", color=TEXT, fontsize=10, va="top")
    if first:
        figure.text(0.07, 1 - (key_top + 0.35) / height,
                    f"Games 1 to {first} are not charted or listed here, so the chart stays a size that can be "
                    "drawn; the report lists every game.", color=GREY, fontproperties=font, va="top",
                    parse_math=False, gid="left out of the key")
    number = first
    for column, entries in enumerate(columns):
        row = note_rows
        for lines in entries:
            number += 1
            for line in lines:
                figure.text(0.07 + column * 0.89 / KEY_COLUMNS, 1 - (key_top + 0.35 + row * KEY_ROW_INCHES) / height,
                            line, color=GREY, fontproperties=font, va="top", parse_math=False, gid=f"key {number}")
                row += 1
    return figure


def _key_columns(entries: list[list[str]]) -> tuple[list[list[list[str]]], int]:
    """The key entries (each a list of lines) split in order into at most KEY_COLUMNS columns, each entry
    kept whole, so that the column with the most lines, as drawn, holds as few as can be: entries that wrap
    onto several lines count for each of them. Each column but the last takes entries while it can within
    that most; returns the columns and that most. Entries all one line long split as evenly by count."""
    if not entries:
        return [], 0
    ends = list(itertools.accumulate(len(lines) for lines in entries))   # lines up to each entry's end

    def starts_within(most: int) -> list[int]:   # where each column starts, filling each up to most lines
        starts, start = [], 0
        while start < len(entries):
            starts.append(start)
            start = bisect.bisect_right(ends, (ends[start - 1] if start else 0) + most)
        return starts

    low, high = max(len(lines) for lines in entries), ends[-1]   # the fewest lines the fullest column may hold
    while low < high:
        most = (low + high) // 2
        low, high = (low, most) if len(starts_within(most)) <= KEY_COLUMNS else (most + 1, high)
    starts = [*starts_within(low), len(entries)]
    columns = [entries[start:end] for start, end in itertools.pairwise(starts)]
    return columns, max(sum(len(lines) for lines in column) for column in columns)


def _font_with_glyphs(**properties):
    """A matplotlib FontProperties of properties (the key's: family="monospace", size=8; the legend's:
    size=9), and drawable(char): whether the font it resolves to holds a glyph for char."""
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.ft2font import FT2Font

    font = FontProperties(**properties)
    glyphs = FT2Font(findfont(font)).get_charmap()
    return font, lambda char: ord(char) in glyphs


def _key_lines(label: str, lead: str, fits, drawable) -> list[str]:
    """The lines of a key entry: lead (the game's number and start), then label as the key shows it,
    each further line indented as far as lead. A saved label within KEY_LABEL_CHARS is shown in full; a
    longer one is cut to KEY_LABEL_CHARS - 2 characters and "..". Either is then shown as _shown_parts
    shows it: quoted and escaped only when the report would quote it, or when it holds a character the
    key font lacks (drawable), so a plain cut label stays unquoted. A label that would
    not fit its column, as fits(line) measures it drawn, wraps onto the next line, between whole
    characters, so no escape is split."""
    if len(label) > KEY_LABEL_CHARS:
        label = label[:KEY_LABEL_CHARS - 2] + ".."
    indent = " " * len(lead)
    lines, empty = [lead], lead
    for part in _shown_parts("label", label, drawable):
        if lines[-1] != empty and not fits(lines[-1] + part):
            lines.append(indent)
            empty = indent
        lines[-1] += part
    return lines


def _legend_names(names: list[str], firsts: list[int], fits) -> list[str]:
    """The legend's text for each of the (different) model names, every one different too and each within
    its legend column, as fits(text) measures it drawn: a name of up to LEGEND_NAME_CHARS as it is, a
    longer one cut in its middle (_shortened). Names that cut leaves alike show instead the part around
    where they differ (_around_difference). Any text too wide as drawn is cut shorter the same way until
    it fits. Texts still alike, but for one shown in full, are tagged with the number of the model's first
    game shown on the chart, firsts[i] ("... (from game 12)"), cut to fit as well: the report's row for that
    game, numbered alike, shows the model's full name. Tags differ, so this ends with every text different."""
    def fitted(make, lowest: int) -> str:   # make(limit): the text cut to limit characters
        for limit in range(LEGEND_NAME_CHARS, lowest, -1):
            if fits(text := make(limit)):
                return text
        return make(lowest)

    shortened = [_shortened(name, LEGEND_NAME_CHARS) for name in names]
    shown = []
    for name, text in zip(names, shortened, strict=True):
        alike = [other for other, other_text in zip(names, shortened, strict=True)
                 if other_text == text and other != name]
        shown.append(fitted(lambda limit, name=name, alike=alike: _around_difference(name, alike, limit) if alike
                            else _shortened(name, limit), 5))
    tagged: set[int] = set()
    while len(set(shown)) < len(shown):
        alike = [i for i, text in enumerate(shown) if shown.count(text) > 1 and i not in tagged]
        cut = [i for i in alike if shown[i] != names[i]]   # a name shown in full keeps it while another can go
        for i in cut or alike:
            tag = f" (from game {firsts[i]})"
            shown[i] = fitted(lambda limit, name=names[i], tag=tag: _shortened(name, max(3, limit - len(tag))) + tag,
                              len(tag) + 3)
            tagged.add(i)
        if not alike:
            break   # every text alike is tagged, and tags differ: cannot happen
    return shown


def _shortened(name: str, limit: int) -> str:
    """name cut to limit characters by dropping its middle for "..", so it keeps its start and its end,
    where model folders that share a start differ (their run suffix)."""
    if len(name) <= limit:
        return name
    head = (limit - 2) // 2
    tail = limit - 2 - head
    return name[:head] + ".." + name[-tail:]


def _around_difference(name: str, others: list[str], limit: int) -> str:
    """limit characters of name around the first character where it differs from the others (the last
    such character, among them), with ".." where it was cut."""
    differs_at = max(len(os.path.commonprefix([name, other])) for other in others)
    keep = limit - 4   # room for a ".." at each end
    start = max(0, min(differs_at - keep // 2, len(name) - keep))
    end = start + keep
    return (".." if start else "") + name[start:end] + (".." if end < len(name) else "")


def _draw_legend(figure, lines: list, names: list[str], corner: tuple[float, float], font):
    """The legend of the model lines in font, its top left at corner (in figure fractions), in rows of
    LEGEND_COLUMNS. matplotlib leaves out every entry whose label starts with "_", so the entries are made
    under neutral text and then given the names, drawn as written."""
    legend = figure.legend(lines, [f"model {number}" for number in range(len(lines))], loc="upper left",
                           bbox_to_anchor=corner, ncol=LEGEND_COLUMNS, borderaxespad=0, borderpad=0,
                           frameon=False, prop=font, labelcolor=GREY)
    for text, name in zip(legend.get_texts(), names, strict=True):
        text.set_text(name)
        text.set_parse_math(False)


def _plot_accuracy(axes, games: list[Game], series: list[tuple[str, str, str, list[Game]]], first: int = 0) -> list:
    """The chart of draw_trend: a line of accuracy per game for each model series (_model_series) with a
    point to draw, the games numbered along the bottom from first + 1 (games are the charted ones, the
    first games before them left out), as the report numbers them. With no point to draw, a note says so
    over a 0% to 100% scale. Returns the lines, in the series' order."""
    from matplotlib.ticker import FuncFormatter

    positions = {game.path: x for x, game in enumerate(games, start=first + 1)}
    accuracies, lines = [], []
    for _, colour, marker, played in series:
        points = [(positions[game.path], 100 * game.accuracy) for game in played if game.accuracy is not None]
        xs, ys = zip(*points, strict=True)
        lines += axes.plot(xs, ys, color=colour, marker=marker, markersize=7, linewidth=1.6)
        accuracies += ys
    if not accuracies:
        axes.text(0, 0.5, "No game charted here counted a real card." if first else "No game counted a real card.",
                  color=GREY, fontsize=11, transform=axes.transAxes)
        axes.set_ylim(0, 100)   # a percentage scale, not matplotlib's 0 to 1, which whole percents label 0%, 0%, 1%
    else:
        axes.set_ylim(min(accuracies) - 5, max(*accuracies, 100) + 2)
    axes.set_xlim(first + 0.5, first + len(games) + 0.5)
    width_inches = axes.get_position().width * axes.figure.get_size_inches()[0]
    step = max(1, math.ceil(TICK_INCHES * len(games) / width_inches))
    numbers = [number for number in range(first + 1, first + len(games) + 1) if (number - first - 1) % step == 0]
    axes.set_xticks(numbers, [str(number) for number in numbers])
    axes.set_xlabel("Game (see the key below)", color=GREY, fontsize=9)
    axes.yaxis.set_major_formatter(FuncFormatter(_percent_tick))
    axes.tick_params(colors=GREY, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GREY)
    axes.grid(axis="y", color=CARD, linewidth=0.8)
    axes.set_axisbelow(True)
    return lines


def _percent_tick(value: float, _position=None) -> str:
    """An accuracy tick's label, short enough that any score a game may hold (down to -100,000,000%: a
    million correct cards below 0 over one real card) fits the chart's left margin: whole percents up to
    9,999% either way ("95%", "-250%"), then thousands or millions with up to two decimals ("-12.5k%",
    "-100M%"). Minus signs are drawn as matplotlib draws them (axes.unicode_minus)."""
    from matplotlib.ticker import Formatter

    size = abs(value)
    if size < 10_000:
        text = f"{round(value):d}"
    else:
        scale, suffix = (1e6, "M") if size >= 1e6 else (1e3, "k")
        text = f"{value / scale:.2f}".rstrip("0").rstrip(".") + suffix
    return Formatter.fix_minus(text + "%")


def _model_series(games: list[Game], drawable=None) -> list[tuple[str, str, str, list[Game]]]:
    """(legend name, colour, marker, games) per model in the order the models first played, the models
    past MODEL_COLOURS gathered into one grey "other models" series. A name is shown as _shown shows it,
    with the characters the legend font lacks (drawable) escaped too, so different models never share
    a name drawn as missing-glyph boxes. It takes time in proportion to the games, however many models
    they hold: a game goes to the grey series by whether its model is among the named ones."""
    named = list(dict.fromkeys(game.model for game in games))[:len(MODEL_COLOURS)]
    series = [(_shown("model", model, drawable), MODEL_COLOURS[i], MODEL_MARKERS[i],
               [game for game in games if game.model == model])
              for i, model in enumerate(named)]
    named_set = set(named)
    others = [game for game in games if game.model not in named_set]
    if others:
        series.append((OTHER_MODELS, GREY, "x", others))
    return series


def report_games(folder: Path):
    """Print games_report for the game CSVs in folder and save trend.png there. With no game CSVs, or no
    folder yet, it says so and saves nothing. Exits with 1 after the report when a file was skipped, or
    with 1 and "cannot save ..." when the chart cannot be saved (the old one, if any, is kept), and
    with 1 and a message, before any report, when folder is not a folder or cannot be listed.

    On macOS and Linux, folder is opened once: its games are read relative to it (_read_games_in) and the
    chart goes into it, only while folder's path still leads to it (_replace_with); one moved or replaced
    meanwhile gets no chart. On Windows (not KEEPS_ACCESS) the games are read by path and no chart is
    drawn or saved: after the report it exits with 1 and "cannot save ..."."""
    held = None
    if KEEPS_ACCESS:
        try:
            held = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        except FileNotFoundError:
            print(f"no game CSVs found in {folder}")
            return
        except OSError as error:
            raise SystemExit(f"cannot read the games folder {folder}: {error}") from None
    try:
        try:
            games, skipped = _read_games_in(folder, held)
        except OSError as error:
            raise SystemExit(f"cannot read the games folder {folder}: {error}") from None
        if not games and not skipped:
            print(f"no game CSVs found in {folder}")
            return
        print(games_report(games, skipped))
        if games:
            chart = folder / "trend.png"
            try:
                _check_saved_here()   # before anything is drawn
                _replace_with(chart, _trend_png(games), held)
            except OSError as error:
                raise SystemExit(f"cannot save {chart}: {error}") from None
            print(f"saved {chart}")
        if skipped:
            raise SystemExit(1)
    finally:
        if held is not None:
            os.close(held)


def main():
    ap = argparse.ArgumentParser(description="Score a read.py --log CSV against the cards really dealt, or compare "
                                             "the reader's accuracy over the games saved from the page.")
    ap.add_argument("--log", type=Path, help="CSV written by read.py --log")
    ap.add_argument("--expected", type=Path, help="CSV of the cards dealt: round,order,card[,seat]")
    ap.add_argument("--games", action="store_true",
                    help="report the accuracy of every saved game CSV and save trend.png beside them (on macOS "
                         "and Linux; on Windows the report alone, with exit code 1)")
    ap.add_argument("--games-dir", type=Path,
                    help=f"the folder of game CSVs for --games (default {settings.GAMES_DIR})")
    args = ap.parse_args()
    if args.games:
        if args.log or args.expected:
            ap.error("--games cannot be combined with --log or --expected")
        report_games(args.games_dir or settings.PROJECT_ROOT / settings.GAMES_DIR)
        return
    if args.games_dir:
        ap.error("--games-dir needs --games")
    if not (args.log and args.expected):
        ap.error("--log and --expected are required, unless --games is given")
    try:
        read, count_read = read_log(args.log)
        expected = read_expected(args.expected)
    except (OSError, ValueError) as error:
        raise SystemExit(error) from None
    print(report(score(expected, read, count_read)))


if __name__ == "__main__":
    main()
