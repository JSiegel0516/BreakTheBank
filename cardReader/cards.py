"""The data that flows through the reader.

    Detection   one box the detector drew in one frame
    Card        one physical card of the current round, with its placement number
    Event       something that changed: placed, hidden, returned, removed (hidden
                too long, taken off the table), renamed, merged (a card renamed
                to the name of a card beside it was that card read twice: it is
                folded into it and leaves the round), duplicate (a name already
                counted in an earlier round), held (a second copy placed beside
                a card of its name, not counted yet), counted (a held copy
                counted at last), round_over

detector.py makes Detections, tracker.py turns them into Cards and Events,
table.py groups Cards into hands, hud.py draws all three.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    label: str
    conf: float
    cx: float
    cy: float
    box: tuple[float, float, float, float] = (0, 0, 0, 0)  # x1, y1, x2, y2
    angle: float | None = None  # radians: which way the index glyph's x axis points (see cardGeometry), if known
    directed: bool = False      # the angle tells which way the glyph faces, not only its axis


@dataclass
class Card:
    order: int                      # 1 for the first card placed this round, 2 for the next ...
    label: str
    x: float                        # latest known position in pixels
    y: float
    placed_frame: int
    hidden: bool = False            # not visible right now, but still on the table
    hidden_since: float = 0.0       # the tracker's clock when it went hidden, while hidden
    counted: bool = False           # this card added its label to the shoe count
    held: bool = False              # a copy beside a card of its name: not counted until both are seen together
    held_seconds: float = 0.0       # while held: seconds this card and that card were both seen
    instance: int = 0               # never reused in a run, unlike order: names the physical card in diagnostics
    last_seen: float = 0.0          # the tracker's clock when a track of this card was last seen
    centre: tuple[float, float] | None = None  # midpoint of its two corner indices, once both were seen
    span: float = 0.0               # pixels between those two corner indices when the centre was set
    returned_at: float | None = None  # the tracker's clock when it last came back into view
    retired: bool = False           # picked up (removed) or left behind by the end of its round

    @property
    def seat_point(self) -> tuple[float, float]:
        """Where the card is for its seat: its centre when known, else its corner index (x, y)."""
        return self.centre if self.centre is not None else (self.x, self.y)


@dataclass
class Event:
    # "placed" | "hidden" | "returned" | "removed" | "renamed" | "merged" | "duplicate" | "held" | "counted"
    # | "round_over"
    kind: str
    card: Card | None
    frame: int
    was: str | None = None    # renamed: the label before
    into: Card | None = None  # merged: the card this one was folded into, which keeps its number

    def __str__(self):
        if self.card is None:
            return f"[{self.frame:6d}] {self.kind}"
        s = f"[{self.frame:6d}] {self.kind:8s} #{self.card.order:<3d} {self.card.label}"
        if self.into is not None:
            return f"{s} into #{self.into.order} {self.into.label}"
        return f"{s} (was {self.was})" if self.was else s
