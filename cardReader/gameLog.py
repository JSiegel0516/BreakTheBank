"""Log the reader's mistakes by hand during a game, then score the game.

    game = GameLog()
    game.start(decks=2, label="dim lamp", model="model_5", preprocess="auto", count_system="hi_lo", now=t)
    game.observe(reader.counted_cards(), reader.tracker.round, frame, now)   # every frame
    game.add("wrong", read="6H", true="9H", order=4, seat="P1")              # a misread card
    game.add("missed", true="AC")                                             # a card never counted
    summary = game.end(now)                                                   # the figures for the summary

The person at the table marks only mistakes; every other counted card is correct:

    wrong    a card counted under the wrong name; `true` is its real name
    double   one physical card counted a second time; `read` is the extra copy
    phantom  something counted that is not a card (a chip, a glare)
    missed   a real card never counted; `true` is its name

A game is one or more shoes: archive() keeps the cards counted before a new shoe started mid-game.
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
        self._brightness, self._sampled_at = [], float("-inf")

    def observe(self, counted: list[str], round_list: object, frame: np.ndarray | None, now: float):
        """Take this frame's state: the cards counted this shoe, the tracker's round list (a new list
        object is a new round), and about once a second the frame's mean grey level."""
        if not self.running:
            return
        self._counted = list(counted)
        if round_list is not self._round_list:
            self._round_list, self.round = round_list, self.round + 1
        if frame is not None and now - self._sampled_at >= BRIGHTNESS_EVERY:
            small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            self._brightness.append(float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()))
            self._sampled_at = now

    def archive(self, counted: list[str]):
        """Keep the cards counted so far before a new shoe starts mid-game (key Shift+R)."""
        if self.running:
            self._archived += counted
            self._counted = []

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

    def end(self, now: float) -> dict:
        """Close the game and return its summary: figures() plus every mark as a dict.

        real cards = counted - double - phantom + missed; correct = counted - wrong - double - phantom;
        accuracy = correct / real cards (None with no real cards). running_corrected counts the cards
        as they really were: no doubles or phantoms, each wrong card under its true name, and the
        missed cards added, in the game's counting system."""
        summary = {**self.figures(now), "marks": [asdict(mark) for mark in self.marks]}
        self.running = False
        self.last_summary = summary
        return summary


def save_csv(summary: dict, path: Path):
    """Write the summary as CSV: one row per mark, then the figures as name, value rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "kind", "read", "true", "order", "seat", "round", "seconds"]
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for mark in summary["marks"]:
            writer.writerow([mark[column] if mark[column] is not None else "" for column in columns])
        writer.writerow([])
        writer.writerow(["figure", "value"])
        for name, value in summary.items():
            if name != "marks":
                writer.writerow([name, "" if value is None else value])
