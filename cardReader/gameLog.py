"""Log the reader's mistakes by hand during a game, then score the game.

    game = GameLog()
    game.start(decks=2, label="dim lamp", model="model_5", preprocess="auto", count_system="hi_lo", now=t)
    game.observe(reader.counted_cards(), reader.tracker.round, frame, now,
                 rounds=reader.shoe_log.rounds)                               # every frame
    game.add("wrong", read="6H", true="9H", order=4, seat="P1")              # a misread card
    game.add("missed", true="AC")                                             # a card never counted
    summary = game.end(now, rounds=reader.shoe_log.rounds,
                       counted=reader.counted_cards())                        # the figures for the summary

The person at the table marks only mistakes; every other counted card is correct:

    wrong    a card counted under the wrong name; `true` is its real name
    double   one physical card counted a second time; `read` is the extra copy
    phantom  something counted that is not a card (a chip, a glare)
    missed   a real card never counted; `true` is its name

A game is one or more shoes: archive() keeps the cards counted, and the rounds the shoe log closed
(shoeLog.ShoeLog), before a new shoe started mid-game. shoe_rounds() lists every closed round of the
game by shoe, each with the counting system its count was made in, since the page can switch systems
mid-game; the summary carries them as "shoe_rounds" (the PNG marks each switch), and save_csv writes
them as a table after the figures, without the system (ROUND_COLUMNS). The figures' count_system is
the system the game started in. The rounds' hand records (shoeLog.HandRecord) are summed over every
shoe into the summary's results by seat ("seat_results") and tip figures ("tips"), which save_csv
writes as two more tables after the rounds.
"""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .blackjack import COUNT_SYSTEMS
from .deck import CLASSES
from .shoeLog import HandRecord, ShoeRound, sum_results, sum_tips

KINDS = ("wrong", "double", "phantom", "missed")
BRIGHTNESS_EVERY = 1.0  # seconds between samples of the frame's mean grey level


def parse_card_name(text: str) -> str | None:
    """A card class from typed text in any case, such as "ah" -> "AH", "10d" or "td" -> "10D",
    "back" -> "BACK"; None when it names no card."""
    name = text.strip().upper()
    if name.startswith("T") and len(name) == 2:
        name = "10" + name[1]
    return name if name in CLASSES else None


@dataclass
class Mark:
    id: int
    kind: str               # one of KINDS
    read: str | None        # the name the reader counted (None for a missed card)
    true: str | None        # the real card (wrong and missed), else None
    order: int | None       # the card's placement number in its round, when known
    seat: str | None
    round: int              # the game's round the card was in, counting from 1
    seconds: float          # since the game started


@dataclass
class GameLog:
    running: bool = False
    decks: int = 1
    label: str = ""
    model: str = ""
    preprocess: str = ""
    count_system: str = "hi_lo"
    started: float = 0.0              # the monotonic clock at start
    started_wall: float = 0.0         # seconds since the epoch at start, for the page's clock and file names
    marks: list[Mark] = field(default_factory=list)
    round: int = 0                    # the game's current round, counting from 1
    last_summary: dict | None = None
    _archived: list[str] = field(default_factory=list)   # cards counted in earlier shoes of this game
    _counted: list[str] = field(default_factory=list)    # cards counted in the current shoe
    _archived_rounds: list[dict] = field(default_factory=list)  # closed rounds of earlier shoes (see shoe_rounds)
    _archived_records: list[HandRecord] = field(default_factory=list)  # their hand records
    _rounds: list[ShoeRound] = field(default_factory=list)      # closed rounds of the current shoe
    _shoe: int = 1                                        # the game's current shoe, counting from 1
    _round_list: object = None                            # the tracker's round list, to notice a new round
    _brightness: list[float] = field(default_factory=list)
    _sampled_at: float = float("-inf")
    _next_id: int = 1

    def start(self, decks: int, label: str, model: str, preprocess: str, count_system: str, now: float,
              wall: float = 0.0):
        """Begin a game, forgetting the last one's marks. The caller starts the new shoe."""
        self.running, self.decks, self.label = True, decks, label.strip()
        self.model, self.preprocess, self.count_system = model, preprocess, count_system
        self.started, self.started_wall = now, wall
        self.marks, self.round, self._next_id = [], 0, 1
        self._archived, self._counted, self._round_list = [], [], None
        self._archived_rounds, self._archived_records, self._rounds, self._shoe = [], [], [], 1
        self._brightness, self._sampled_at = [], float("-inf")

    def observe(self, counted: list[str], round_list: object, frame: np.ndarray | None, now: float,
                rounds: list[ShoeRound] = ()):
        """Take this frame's state: the cards counted this shoe, the tracker's round list (a new list
        object is a new round), about once a second the frame's mean grey level, and the shoe's closed
        rounds so far (Reader.shoe_log.rounds), kept for shoe_rounds."""
        if not self.running:
            return
        self._counted = list(counted)
        self._rounds = list(rounds)
        if round_list is not self._round_list:
            self._round_list, self.round = round_list, self.round + 1
        if frame is not None and now - self._sampled_at >= BRIGHTNESS_EVERY:
            small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            self._brightness.append(float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()))
            self._sampled_at = now

    def archive(self, counted: list[str], rounds: list[ShoeRound] | None = None):
        """Keep the cards counted and the rounds closed so far before a new shoe starts mid-game
        (key Shift+R); the next shoe's rounds are numbered under the next shoe.

        rounds: the shoe's closed rounds as they stand now (Reader.shoe_log.rounds), as for end. None
        keeps the rounds last observed; an empty list says the shoe closed none."""
        if self.running:
            closed = self._rounds if rounds is None else rounds
            self._archived += counted
            self._archived_rounds += self._round_entries(closed)
            self._archived_records += _records_of(closed)
            self._counted, self._rounds, self._shoe = [], [], self._shoe + 1

    def _round_entries(self, rounds: list[ShoeRound]) -> list[dict]:
        return [{"shoe": self._shoe, "round": closed.round, "running": closed.running, "true": closed.true,
                 "hands": closed.hands, "system": COUNT_SYSTEMS[closed.system].name} for closed in rounds]

    def shoe_rounds(self) -> list[dict]:
        """Every closed round of the game in order, each {"shoe": its shoe in the game from 1, "round": its
        number in that shoe, "running", "true": the count as it closed, "hands": player hands it held,
        "system": the name of the counting system that count was made in, which can change mid-game}."""
        return self._archived_rounds + self._round_entries(self._rounds)

    def records(self) -> list[HandRecord]:
        """Every hand recorded in the game's closed rounds, earlier shoes first."""
        return self._archived_records + _records_of(self._rounds)

    def seat_results(self) -> list[dict]:
        """The results by seat over the game, in seat order: each the seat, its "hands", and the fields of
        shoeLog.SeatResults (wins, blackjacks, pushes, losses, busts, unsettled, units)."""
        records = self.records()
        rows = []
        for seat in sorted({record.seat for record in records}):
            of_seat = [record for record in records if record.seat == seat]
            rows.append({"seat": seat, "hands": len(of_seat), **asdict(sum_results(of_seat))})
        return rows

    def add(self, kind: str, read: str | None = None, true: str | None = None, order: int | None = None,
            seat: str | None = None, now: float = 0.0) -> Mark:
        """Log one mistake (see the module docstring). Raises ValueError for an unknown kind, or a
        name the kind needs and lacks."""
        if kind not in KINDS:
            raise ValueError(f"unknown mistake {kind!r}")
        if kind in ("wrong", "missed") and true not in CLASSES:
            raise ValueError(f"{kind} needs the real card's name")
        if kind != "missed" and read not in CLASSES:
            raise ValueError(f"{kind} needs the name the reader counted")
        mark = Mark(self._next_id, kind, read, true, order, seat, max(self.round, 1), max(0.0, now - self.started))
        self._next_id += 1
        self.marks.append(mark)
        return mark

    def clear(self, mark_id: int) -> bool:
        """Remove the mark with this id. Returns False when there is none."""
        kept = [mark for mark in self.marks if mark.id != mark_id]
        removed = len(kept) < len(self.marks)
        self.marks = kept
        return removed

    def undo(self) -> Mark | None:
        """Remove the latest mark and return it, or None when there are none."""
        return self.marks.pop() if self.marks else None

    def counted(self) -> list[str]:
        """Every card the reader counted this game, in order."""
        return self._archived + self._counted

    def tally(self) -> dict[str, int]:
        """The live tally: cards counted, then marks of each kind."""
        kinds = Counter(mark.kind for mark in self.marks)
        return {"counted": len(self.counted()), **{kind: kinds[kind] for kind in KINDS}}

    def figures(self, now: float) -> dict:
        """The game's score so far (see end)."""
        tally = self.tally()
        counted, wrong, double, phantom, missed = (tally[key] for key in ("counted", *KINDS))
        real = counted - double - phantom + missed
        correct = counted - wrong - double - phantom
        system = COUNT_SYSTEMS[self.count_system]
        corrected = Counter(self.counted())
        for mark in self.marks:
            if mark.kind in ("wrong", "double", "phantom"):
                corrected[mark.read] -= 1
            if mark.kind in ("wrong", "missed"):
                corrected[mark.true] += 1
        return {
            **tally,
            "real": real,
            "correct": correct,
            "accuracy": correct / real if real > 0 else None,
            "running_read": sum(system.value(name) for name in self.counted()),
            "running_corrected": sum(system.value(name) * copies for name, copies in corrected.items() if copies > 0),
            "count_system": system.name,
            "decks": self.decks,
            "label": self.label,
            "model": self.model,
            "preprocess": self.preprocess,
            "seconds": max(0.0, now - self.started),
            "started_wall": self.started_wall,
            "brightness": round(sum(self._brightness) / len(self._brightness), 1) if self._brightness else None,
            "rounds": max(self.round, 1),
        }

    def end(self, now: float, rounds: list[ShoeRound] | None = None, counted: list[str] | None = None) -> dict:
        """Close the game and return its summary: figures() plus every mark as a dict ("marks"), every
        closed round by shoe ("shoe_rounds", see shoe_rounds), the results by seat ("seat_results", see
        seat_results), and the tip figures ("tips": the fields of shoeLog.TipFigures over every hand).

        rounds and counted: the current shoe's closed rounds (Reader.shoe_log.rounds) and counted cards
        (Reader.counted_cards()) as they stand now, which replace those last observed, since keys can
        act after the last frame observe saw (Undo then New round on a recording's last frame, or while
        the camera sends nothing). None keeps what was last observed. Earlier shoes' archived cards and
        rounds, and the brightness samples, are kept either way.

        real cards = counted - double - phantom + missed; correct = counted - wrong - double - phantom;
        accuracy = correct / real cards (None with no real cards). running_corrected counts the cards
        as they really were: no doubles or phantoms, each wrong card under its true name, and the
        missed cards added, in the game's counting system."""
        if rounds is not None:
            self._rounds = list(rounds)
        if counted is not None:
            self._counted = list(counted)
        summary = {**self.figures(now), "marks": [asdict(mark) for mark in self.marks],
                   "shoe_rounds": self.shoe_rounds(), "seat_results": self.seat_results(),
                   "tips": asdict(sum_tips(self.records()))}
        self.running = False
        self.last_summary = summary
        return summary


def _records_of(rounds: list[ShoeRound]) -> list[HandRecord]:
    return [record for closed in rounds for record in closed.records]


# the CSV's tables after the figures: one row per closed round (each round's "system" stays in the summary,
# for the PNG), then one per seat with a recorded hand, then the tip figures as name, value rows
ROUND_COLUMNS = ["shoe", "round", "running", "true", "hands"]
SEAT_COLUMNS = ["seat", "hands", "wins", "blackjacks", "pushes", "losses", "busts", "unsettled", "units"]
TIP_FIGURES = ["hands", "followed", "followed_units", "ignored_units"]
TABLES = ("marks", "shoe_rounds", "seat_results", "tips")  # summary entries written as tables, not figures


def save_csv(summary: dict, path: Path):
    """Write the summary as CSV: one row per mark, a blank row, the figures as name, value rows, then
    after a blank row each the rounds table (ROUND_COLUMNS), the results by seat (SEAT_COLUMNS), and
    the tip figures (TIP_FIGURES as name, value rows under a "tips" header). A summary saved before a
    table was kept gets its header alone, with zero tip figures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "kind", "read", "true", "order", "seat", "round", "seconds"]
    tips = summary.get("tips", {})
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for mark in summary["marks"]:
            writer.writerow([mark[column] if mark[column] is not None else "" for column in columns])
        writer.writerow([])
        writer.writerow(["figure", "value"])
        for name, value in summary.items():
            if name not in TABLES:
                writer.writerow([name, "" if value is None else value])
        writer.writerow([])
        writer.writerow(ROUND_COLUMNS)
        for closed in summary.get("shoe_rounds", []):
            writer.writerow([closed[column] for column in ROUND_COLUMNS])
        writer.writerow([])
        writer.writerow(SEAT_COLUMNS)
        for seat in summary.get("seat_results", []):
            writer.writerow([seat[column] for column in SEAT_COLUMNS])
        writer.writerow([])
        writer.writerow(["tips", "value"])
        for name in TIP_FIGURES:
            writer.writerow([name, tips.get(name, 0.0 if name.endswith("units") else 0)])
