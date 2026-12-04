# ruff: noqa: N999  (the module keeps the repository's camelCase file names, as gameLog.py does)
"""The record of the current shoe, one entry per closed round: the count as the round ended, the
counting system it was made in, and the player hands it held. Reader owns one and drives it:

    log = ShoeLog()
    log.observe(table.hands(tracker.round))   # every frame, after a table change between frames, and before R
    log.close(reader.count)                   # the tracker's round_over event, or key R
    log.clear()                               # key Shift+R, or a game's start

The counting system can change between rounds (Reader.set_count_system recounts the shoe in the new
system), so each round keeps the system its count was made in, and the charts mark where it changed.

A round is recorded only if a card was placed in it at some point, so a New round pressed
on an empty table adds nothing. Rescan, Undo, and Merge rewrite the open round and close nothing.

A player hand is a player seat, or one part of a split seat, that held two or more cards at any
time in the round. Once a seat is split its pair is the two parts' seeds, so the seat counts
the parts that reached two cards rather than the pair itself. If neither part reached two
cards, the seat still counts as one hand, for the pair it held before the split. The dealer
and loose cards (OTHER) are never hands.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .blackjack import COUNT_SYSTEMS, DEFAULT_COUNT_SYSTEM, ShoeCount
from .seats import DEALER
from .table import OTHER, Hand


@dataclass
class ShoeRound:
    round: int       # its number in the shoe, counting from 1
    running: int     # the running count as the round closed
    true: float      # the true count then, to two decimals
    hands: int       # player hands that held two or more cards at some time in the round
    system: str = DEFAULT_COUNT_SYSTEM   # the COUNT_SYSTEMS id the count was made in


@dataclass
class ShoeLog:
    rounds: list[ShoeRound] = field(default_factory=list)
    _dealt: bool = False                                           # a card was placed in the open round
    _parts: dict[str, set[int | None]] = field(default_factory=dict)  # seat -> parts that reached two cards

    @property
    def round(self) -> int:
        """The open round's number in the shoe, counting from 1."""
        return len(self.rounds) + 1

    @property
    def hands_played(self) -> int:
        """Player hands in every closed round of the shoe."""
        return sum(closed.hands for closed in self.rounds)

    def observe(self, hands: list[Hand]):
        """Take this frame's hands (Table.hands): note that the round holds cards, and each player
        seat or split part holding two or more."""
        for hand in hands:
            if hand.cards:
                self._dealt = True
            if hand.seat in (DEALER, OTHER) or len(hand.cards) < 2:
                continue
            self._parts.setdefault(hand.seat, set()).add(hand.part)

    def close(self, count: ShoeCount) -> ShoeRound | None:
        """Close the open round with the shoe count as it stands, in its counting system, and start the
        next. Returns the record, or None, with nothing recorded, when no card was placed in the round."""
        if not self._dealt:
            return None
        closed = ShoeRound(self.round, count.running, round(count.true, 2), self._count_hands(), count.system)
        self.rounds.append(closed)
        self._dealt, self._parts = False, {}
        return closed

    def _count_hands(self) -> int:
        """A seat counts its split parts that reached two cards, else one hand for the seat itself."""
        total = 0
        for parts in self._parts.values():
            split_parts = {part for part in parts if part is not None}
            total += len(split_parts) if split_parts else 1
        return total

    def clear(self):
        """Forget every round and the open round's cards: a new shoe."""
        self.rounds, self._dealt, self._parts = [], False, {}

    def history(self) -> list[dict]:
        """The count by round for a chart: a round-0 point at 0, then each closed round's {"round",
        "running", "true", "system": the name of the counting system it was counted in}. The round-0
        point takes the first closed round's system (None before a round closes)."""
        first = COUNT_SYSTEMS[self.rounds[0].system].name if self.rounds else None
        points = [{"round": 0, "running": 0, "true": 0.0, "system": first}]
        points += [{"round": closed.round, "running": closed.running, "true": closed.true,
                    "system": COUNT_SYSTEMS[closed.system].name} for closed in self.rounds]
        return points
