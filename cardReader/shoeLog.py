# ruff: noqa: N999  (the module keeps the repository's camelCase file names, as gameLog.py does)
"""The record of the current shoe, one entry per closed round: the count as the round ended, the
counting system it was made in, and each player hand it held with the hand's result. Reader owns
one and drives it:

    log = ShoeLog()
    log.observe(table.hands(tracker.round))   # every frame, after a table change between frames, and before R
    log.show_tip("P1", None, "hit", [2, 3])   # the tip play the page shows for the hand's cards (Reader.note_tips)
    log.freeze(card.order)                    # the tracker's removed event, before the frame's hands are observed
    log.double_hand("P1", None)               # the page's Double toggle on a hand; doubled() reads it back
    log.clear_doubled()                       # End game: every Double mark goes off
    log.join("P1")                            # the seat's split parts are dropped with their results
    log.rescan()                              # key X: the open round's results and flags are dropped, its hands kept
    log.close(reader.count)                   # the tracker's round_over event, or key R
    log.clear()                               # key Shift+R, or a game's start
    log.seat_results("P1")                    # the seat's wins, pushes, losses, and net units this shoe
    log.tip_figures()                         # hands scored against the tips, and the units of followed and ignored

The counting system can change between rounds (Reader.set_count_system recounts the shoe in the new
system), so each round keeps the system its count was made in, and the charts mark where it changed.

A round is recorded only if a card was placed in it at some point, so a New round pressed
on an empty table adds nothing. Rescan, Undo, and Merge rewrite the open round and close nothing.

A player hand is a player seat, or one part of a split seat, that held two or more cards at any
time in the round. Once a seat is split, only its parts 1 and 2 record: a row that collapses back to
one hand (a seed card left the seat) records nothing, and if neither part reached two cards the seat
records one hand for the pair it held before the split. Join drops the parts, and the seat records as
one hand again. The dealer and loose cards (OTHER) are never hands.

Each hand keeps the latest settled result blackjack.outcome gave it (SETTLED: win, push, lose,
blackjack, or bust; 21 and None do not count). A hand freezes when the tracker removes one of its
cards, or any dealer card, since the hand is then being collected: later frames never change a frozen
result. Undo and Merge remove nothing, so they re-settle the hand. A hand that never settled is
recorded with no result. Units assume a flat bet of one (UNITS), twice for a hand marked doubled.

The Double mark belongs to the hand's cards, not its seat: it is set on the cards the hand holds and is
live (doubled) only while one of them is still on the table. Once the tracker removes them all, the
seat's next hand starts unmarked, even when no round end was seen between the two hands. The hand's
record still says doubled, as the mark was set during the round.

Each hand's decisions are scored against the tip the page last showed for its cards (show_tip):
another card means hit, or double when the hand of two cards has a live Double mark (a mark set or
cleared once the third card lies there rescores it); the seat being split means split, which each
part inherits; the hand holding the same cards when it freezes or the round closes means stand.
A hand that is bust, blackjack, or 21 decides nothing more, and a decision with no tip shown is not
scored. A tip covers only the cards it was shown for: a hand whose row goes, or drops below two cards,
loses it, so no stand is scored against it. A hand with a scored decision followed the tips when every
decision matched (HandRecord.followed).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .blackjack import COUNT_SYSTEMS, DEFAULT_COUNT_SYSTEM, ShoeCount, milestone, outcome
from .deck import rank_of
from .seats import DEALER
from .table import OTHER, Hand

SETTLED = ("win", "push", "lose", "blackjack", "bust")  # blackjack.outcome values that settle a hand
UNITS = {"win": 1.0, "blackjack": 1.5, "push": 0.0, "lose": -1.0, "bust": -1.0}  # net units on a flat 1-unit bet

HandKey = tuple[str, int | None]  # a player hand this round: its seat id and split part (None for one hand)


@dataclass
class HandRecord:
    seat: str
    part: int | None        # 1 or 2 for a hand of a split seat, else None
    result: str | None      # a SETTLED result, or None for a hand that never settled
    doubled: bool = False   # marked doubled on the page
    followed: bool | None = None  # every scored decision matched its tip; None with no scored decision

    @property
    def units(self) -> float:
        """Net units on a flat bet of one, twice when doubled, 0 when unsettled."""
        if self.result is None:
            return 0.0
        return UNITS[self.result] * (2 if self.doubled else 1)


@dataclass
class SeatResults:
    """A seat's recorded hands this shoe: blackjacks are among the wins and busts among the losses."""
    wins: int = 0
    blackjacks: int = 0
    pushes: int = 0
    losses: int = 0
    busts: int = 0
    unsettled: int = 0
    units: float = 0.0


@dataclass
class TipFigures:
    """The hands scored against the tips, how many followed every tip, and the net units of each side."""
    hands: int = 0
    followed: int = 0
    followed_units: float = 0.0
    ignored_units: float = 0.0


def sum_results(records: list[HandRecord]) -> SeatResults | None:
    """The records' wins, pushes, losses, unsettled hands, and net units; None for no record."""
    if not records:
        return None
    results = SeatResults()
    for record in records:
        if record.result is None:
            results.unsettled += 1
        elif record.result in ("win", "blackjack"):
            results.wins += 1
            results.blackjacks += record.result == "blackjack"
        elif record.result == "push":
            results.pushes += 1
        else:
            results.losses += 1
            results.busts += record.result == "bust"
        results.units += record.units
    return results


def sum_tips(records: list[HandRecord]) -> TipFigures:
    """The records' tip figures: unsettled hands count toward the hands but add no units."""
    figures = TipFigures()
    for record in records:
        if record.followed is None:
            continue
        figures.hands += 1
        if record.followed:
            figures.followed += 1
            figures.followed_units += record.units
        else:
            figures.ignored_units += record.units
    return figures


def signed_units(units: float) -> str:
    """Net units with their sign, a true minus for a loss and no sign at 0: "+1.5", "\u22122", "0"."""
    if units == 0:
        return "0"
    return f"{'+' if units > 0 else '\u2212'}{abs(units):g}"


def units_text(units: float) -> str:
    """signed_units with the word: "+1.5 units", "\u22121 unit", "0 units"."""
    return f"{signed_units(units)} unit{'' if abs(units) == 1 else 's'}"


@dataclass
class ShoeRound:
    round: int       # its number in the shoe, counting from 1
    running: int     # the running count as the round closed
    true: float      # the true count then, to two decimals
    hands: int       # player hands that held two or more cards at some time in the round: len(records)
    system: str = DEFAULT_COUNT_SYSTEM   # the COUNT_SYSTEMS id the count was made in
    records: list[HandRecord] = field(default_factory=list)  # one per hand, in seat order, parts 1 then 2


@dataclass
class _OpenHand:
    result: str | None = None  # the latest SETTLED outcome
    frozen: bool = False       # one of its cards, or a dealer card, was removed: the result is final
    cards: tuple[int, ...] = ()  # the placement numbers of its cards when last observed
    done: bool = False         # bust, blackjack, or 21 when last observed: no further decision
    tip: str | None = None     # the tip play the page showed for those cards, None until shown
    kept: bool = False         # kept by Rescan for the hand count, and not observed since
    collected: bool = False    # the tracker removed one of its own cards (not only a dealer card)
    hidden: bool = False       # every card hidden when last observed: being collected, not yet removed
    seed_gone: bool = False    # a split part whose first card (its seed) the tracker removed, or hid at Rescan
    draws_hidden: bool = False  # a split part whose drawn cards were all hidden when last observed: picked up
    decisions: list[tuple[str, str]] = field(default_factory=list)  # each scored (play, the tip's play)

    @property
    def followed(self) -> bool | None:
        if not self.decisions:
            return None
        return all(play == tip for play, tip in self.decisions)

    def decide(self, play: str):
        """Score a decision against the tip shown, if one was and the hand was not finished."""
        if self.tip is not None and not self.done:
            self.decisions.append((play, self.tip))

    def stand(self):
        """The hand kept its cards to the end: score a stand once, whatever tips are shown later."""
        self.decide("stand")
        self.tip, self.frozen = None, True


@dataclass
class ShoeLog:
    rounds: list[ShoeRound] = field(default_factory=list)
    _dealt: bool = False                                              # a card was placed in the open round
    _hands: dict[HandKey, _OpenHand] = field(default_factory=dict)    # hands that held two cards this round
    _doubled: dict[HandKey, set[int]] = field(default_factory=dict)   # hand -> the card numbers its Double mark is on
    _split_seats: set[str] = field(default_factory=set)               # seats seen split this round
    _hand_of: dict[int, HandKey] = field(default_factory=dict)        # card order -> the hand it was last seen in
    # seat -> each part's labels, the seed first, when last seen split with a part that had drawn
    _split_parts: dict[str, dict[int, list[str]]] = field(default_factory=dict)
    _reread_seats: set[str] = field(default_factory=set)              # seats whose split this scan read as one row
    # seat -> each card order its reread row has held: the starting label whose slot it holds, or None for a draw
    _reread_cards: dict[str, dict[int, str | None]] = field(default_factory=dict)
    _removed: set[int] = field(default_factory=set)                   # card orders the tracker removed this scan
    _seed_of: dict[int, HandKey] = field(default_factory=dict)        # card order -> the split part it is seed of

    @property
    def round(self) -> int:
        """The open round's number in the shoe, counting from 1."""
        return len(self.rounds) + 1

    @property
    def hands_played(self) -> int:
        """Player hands in every closed round of the shoe."""
        return sum(closed.hands for closed in self.rounds)

    def observe(self, hands: list[Hand]):
        """Take this frame's hands (Table.hands): note that the round holds cards, each player seat or
        split part holding two or more, the settled result of each hand that is not frozen, and the
        decisions its cards show: a seat split since (the pair's split, inherited once by each part, a part
        Rescan kept included) or a card arrived (a hit, or a double on a marked hand of two cards). A hand
        not among them with two or more cards (its row gone, as a split part whose seed left, or down to one
        card after Undo) drops the tip shown for its cards, keeping its result and the decisions already
        scored. The one row a split seat collapses back to (a seed left) changes nothing until Join or
        Rescan, so the pair keeps its split; nor does the one row Rescan reads a split seat's parts as
        (_rereads_split)."""
        dealer_labels = next((hand.labels for hand in hands if hand.seat == DEALER), [])
        holding = set()  # the hands observed with two or more cards
        split_parts: dict[str, dict[int, list[str]]] = {}  # each split seat's parts' labels this frame
        split_drew = set()  # the split seats with a part that has drawn this frame
        for hand in hands:
            if hand.cards:
                self._dealt = True
            if hand.seat == OTHER:
                continue
            key = (hand.seat, hand.part)
            for card in hand.cards:
                self._hand_of[card.order] = key
            if hand.part is not None and hand.cards:
                split_parts.setdefault(hand.seat, {})[hand.part] = hand.labels
                self._seed_of[hand.cards[0].order] = key
                if len(hand.cards) > 1:
                    split_drew.add(hand.seat)
            if hand.part is not None and hand.seat not in self._split_seats:
                self._split_seats.add(hand.seat)
                self._split(hand.seat)
            if hand.seat == DEALER or len(hand.cards) < 2 or self._collapsed(key) or self._rereads_split(hand):
                continue
            if key not in self._hands:
                pair = self._hands.get((hand.seat, None)) if hand.part is not None else None
                self._hands[key] = _OpenHand(decisions=list(pair.decisions) if pair else [])
            open_hand = self._hands[key]
            open_hand.kept = False
            open_hand.hidden = all(card.hidden for card in hand.cards)
            open_hand.draws_hidden = hand.part is not None and all(card.hidden for card in hand.cards[1:])
            holding.add(key)
            if open_hand.frozen:
                continue
            result = outcome(hand.labels, dealer_labels)
            if result in SETTLED:
                open_hand.result = result
            orders = tuple(card.order for card in hand.cards)
            if orders != open_hand.cards:
                if open_hand.cards and set(open_hand.cards) < set(orders):
                    doubled = self.doubled(*key) and len(open_hand.cards) == 2
                    open_hand.decide("double" if doubled else "hit")
                open_hand.cards, open_hand.tip = orders, None
            open_hand.done = milestone(hand.labels) is not None
        for key, open_hand in self._hands.items():
            if key not in holding:
                open_hand.tip = None
        for seat, parts in split_parts.items():
            if seat in split_drew:
                self._split_parts[seat] = parts
            elif not any(hand_seat == seat and part is not None for hand_seat, part in self._hands):
                self._split_parts.pop(seat, None)   # no part ever drew: no draw to account for
            # else a part drew earlier and its draws were taken away: the split's cards stay as they were

    def show_tip(self, seat: str, part: int | None, play: str | None, orders: list[int]):
        """The page showed the tip `play` (tips.Tip.play, or None for no tip) for the hand holding the cards
        with these placement numbers; the hand's next decision is scored against it. Ignored for a hand
        not observed with those cards, one frozen since, or a split seat's collapsed row."""
        open_hand = self._hands.get((seat, part))
        if open_hand is None or open_hand.frozen or self._collapsed((seat, part)):
            return
        if tuple(orders) == open_hand.cards:
            open_hand.tip = play

    def _split(self, seat: str):
        """The seat was split: score the split against the pair's tip and hand the pair's decisions to any
        part already entered (a part Rescan kept for the hand count); a part entered later copies them then."""
        pair = self._hands.get((seat, None))
        if pair is None:
            return
        pair.decide("split")
        for part in (1, 2):
            if (seat, part) in self._hands:
                self._hands[seat, part].decisions[:0] = pair.decisions

    def _collapsed(self, key: HandKey) -> bool:
        """Whether key is the one row of a seat split this round: it records nothing (see _records)."""
        seat, part = key
        return part is None and seat in self._split_seats

    def _rereads_split(self, hand: Hand) -> bool:
        """Whether hand is a split seat's parts read again as one row, Rescan having cleared the split: a
        one-hand row that holds, or once held, both seeds of a split that had drawn (its parts' first cards)
        and a card drawn besides, whatever Rescan read the draws as. It settles and scores nothing, and the
        parts Rescan kept are recorded unsettled instead (see _records). A row of the two seeds alone is the
        pair, which plays, shows its tip, and may be split again, as does a pair whose split had not drawn;
        but when a part's draws were collected before Rescan (removed, or picked up and still hidden), the
        two seeds alone are what collection left of the split, and are its reread. A misread pair read anew
        lacks a seed. A split whose part has lost its seed (seed_gone) is never read back, since that seed has
        left the table. Once a row of the seat qualifies, the seat is marked (_reread_seats) until the next
        Rescan, which reads the seeds again, so its row stays the reread through collection, and what the row
        settled or scored while some of its cards were still being read again is dropped, the entry going
        back to the one Rescan kept. The row is read again when one
        of its cards leaves it without the tracker removing it (Undo or Merge took it back), or when a card
        it holds as a seed is renamed (_reread_holds); a draw renamed changes nothing. Each card of the
        reread is credited to the part that held its label (_credit_parts), so collecting it collects that
        part."""
        if hand.part is not None or hand.seat in self._split_seats:
            return False
        if hand.seat in self._reread_seats:
            if self._reread_holds(hand):
                self._credit_parts(hand)
                return True
            self._reread_seats.discard(hand.seat)
        parts = self._split_parts.get(hand.seat, {})
        kept = [self._hands[hand.seat, part] for part in parts if (hand.seat, part) in self._hands]
        if any(part.seed_gone for part in kept):   # a same-rank draw must not stand in for a seed collected
            return False
        seeds = Counter(rank_of(labels[0]) for labels in parts.values())   # by rank: a suit corrected keeps the pair
        seed_count = sum(seeds.values())
        row_ranks = Counter(rank_of(label) for label in hand.labels)
        # a draw removed, or picked up and still hidden, whether a part's or one the last reread held but
        # could not credit to a part (the row's entry): the seeds may be all that collection left
        row = self._hands.get((hand.seat, None))
        drawn = [*kept, row] if row is not None else kept
        drawn_collected = any(entry.collected or entry.draws_hidden for entry in drawn)
        if seed_count < 2 or seeds - row_ranks or (len(hand.cards) <= seed_count and not drawn_collected):
            return False
        self._reread_seats.add(hand.seat)
        self._reread_cards[hand.seat] = self._mark_seeds(hand, [labels[0] for labels in parts.values()])
        # drop what the row settled or scored, keeping the collection it showed, which recognised it
        self._hands[hand.seat, None] = _OpenHand(kept=True, collected=row is not None and row.collected,
                                                 draws_hidden=row is not None and row.draws_hidden)
        self._credit_parts(hand)
        return True

    @staticmethod
    def _mark_seeds(hand: Hand, seed_labels: list[str]) -> dict[int, str | None]:
        """Each card order of a reread row, mapped to the starting label whose slot it holds, or None for a draw:
        a card of a seed's label first, then of its rank (a seed corrected in suit), each slot taken by one
        card only."""
        labels_left = Counter(seed_labels)
        known: dict[int, str | None] = dict.fromkeys((card.order for card in hand.cards), None)
        for card in hand.cards:
            if labels_left[card.label] > 0:
                labels_left[card.label] -= 1
                known[card.order] = card.label
        for card in hand.cards:
            rank = rank_of(card.label)
            slot = next((label for label, left in labels_left.items() if left > 0 and rank_of(label) == rank), None)
            if known[card.order] is None and slot is not None:
                labels_left[slot] -= 1
                known[card.order] = slot
        return known

    def _reread_holds(self, hand: Hand) -> bool:
        """Whether a seat's reread row still holds its split (see _rereads_split): every card it has held is
        still in it, the seeds still of their ranks (a suit corrected keeps the pair), or was removed by the
        tracker. Then the cards in the row are marked again (_mark_seeds), so a starting card read late, or
        corrected in place to its own label, takes its place from a draw of its rank that held it meanwhile.
        Cards no longer in the row keep their marks, and a seed the tracker removed keeps its own slot (the
        starting label it held), so no draw takes it."""
        known = self._reread_cards[hand.seat]
        labels = {card.order: card.label for card in hand.cards}
        for order, seed in known.items():
            gone = order not in labels and order not in self._removed
            if gone or (order in labels and seed is not None and rank_of(labels[order]) != rank_of(seed)):
                return False
        seed_labels = [part[0] for part in self._split_parts[hand.seat].values()]
        for order, seed in known.items():
            if order not in labels and seed in seed_labels:   # a seed removed: its slot stays taken
                seed_labels.remove(seed)
        known.update(self._mark_seeds(hand, seed_labels))
        return True

    def _credit_parts(self, hand: Hand):
        """Map each card of a reread row to the split part, among those Rescan kept, that held a card of its
        label, else of its rank (a card read again in another suit), so the tracker removing it collects that
        part (freeze); a card of neither stays the row's. A part whose credited cards are all hidden counts
        as hidden, so a Rescan then counts it collected; one whose credited draws (not its seed) are all
        hidden has its draws hidden (draws_hidden), so a Rescan then takes the seeds left for the split. A
        draw credited to no part (read again as another rank) sets the row entry's draws_hidden the same
        way, and its removal collects the row entry, so it counts toward the same check."""
        parts = {part: labels for part, labels in self._split_parts[hand.seat].items()
                 if (hand.seat, part) in self._hands}
        labels_left = {part: Counter(labels) for part, labels in parts.items()}
        ranks_left = {part: Counter(map(rank_of, labels)) for part, labels in parts.items()}
        credit: dict[int, int] = {}   # card order -> the part it is credited to
        for card in hand.cards:       # first by label ...
            part = next((part for part, left in labels_left.items() if left[card.label]), None)
            if part is not None:
                labels_left[part][card.label] -= 1
                ranks_left[part][rank_of(card.label)] -= 1
                credit[card.order] = part
        for card in hand.cards:       # ... then by rank
            rank = rank_of(card.label)
            part = next((part for part, left in ranks_left.items() if left[rank]), None)
            if card.order not in credit and part is not None:
                ranks_left[part][rank] -= 1
                credit[card.order] = part
        hidden: dict[int, list[bool]] = {}         # part -> whether each card credited to it is hidden
        draws_hidden: dict[int, list[bool]] = {}   # part -> the same for its credited draws alone
        seeds = self._reread_cards[hand.seat]       # card order -> the starting label it holds, or None for a draw
        for card in hand.cards:
            is_seed = seeds.get(card.order) is not None
            if not is_seed:
                self._seed_of.pop(card.order, None)   # a draw now, though once marked a seed: no seed removed
            if card.order in credit:
                part = credit[card.order]
                self._hand_of[card.order] = (hand.seat, part)
                hidden.setdefault(part, []).append(card.hidden)
                if is_seed:
                    self._seed_of[card.order] = (hand.seat, part)
                else:
                    draws_hidden.setdefault(part, []).append(card.hidden)
            elif not is_seed:   # a draw of no part's label or rank: the row's own (None)
                draws_hidden.setdefault(None, []).append(card.hidden)
        for part, flags in hidden.items():
            self._hands[hand.seat, part].hidden = all(flags)
        for part, flags in draws_hidden.items():
            self._hands[hand.seat, part].draws_hidden = all(flags)

    def freeze(self, order: int):
        """The tracker removed the card with this placement number: the hand it was last observed in keeps
        its result from now on, having stood on its cards, and counts as collected; a dealer card freezes
        every player hand, collecting none. A split part's seed removed marks its seed gone (see
        _rereads_split); a draw removed does not. An unknown number does nothing."""
        self._removed.add(order)
        key = self._hand_of.get(order)
        if key is None:
            return
        if key[0] == DEALER:
            for open_hand in self._hands.values():
                open_hand.stand()
        elif key in self._hands:
            self._hands[key].stand()
            self._hands[key].collected = True
        if self._seed_of.get(order) in self._hands:
            self._hands[self._seed_of[order]].seed_gone = True

    def double_hand(self, seat: str, part: int | None) -> bool:
        """Toggle the hand's Double mark (the caller checks the hand holds cards). Returns the new state.
        A live mark is cleared; otherwise the mark is set on the cards the hand holds now, replacing a mark
        whose cards have all left the table. On a hand of three cards the card that arrived is rescored as
        a double, or a hit again."""
        key = (seat, part)
        if self.doubled(seat, part):
            del self._doubled[key]
        else:
            self._doubled[key] = self._cards_in(key)
        doubled = key in self._doubled
        open_hand = self._hands.get(key)
        if open_hand is not None and len(open_hand.cards) == 3:
            drawn = "double" if doubled else "hit"
            open_hand.decisions = [(drawn if play in ("hit", "double") else play, tip)
                                   for play, tip in open_hand.decisions]
        return doubled

    def clear_doubled(self):
        """Turn off every Double mark (End game): the hands still on the table record as not doubled."""
        self._doubled = {}

    def doubled(self, seat: str, part: int | None) -> bool:
        """The hand's Double mark is live: set, with one of the cards it was set on still on the table."""
        key = (seat, part)
        return key in self._doubled and bool(self._doubled[key] & self._cards_in(key))

    def _cards_in(self, key: HandKey) -> set[int]:
        """The numbers of the cards last observed in the hand and not removed by the tracker since."""
        return {order for order, hand in self._hand_of.items() if hand == key and order not in self._removed}

    def join(self, seat: str):
        """The seat was joined: drop its split parts, their results, and its doubled marks, so it records
        as one hand again from the hands observed next."""
        self._hands = {key: open_hand for key, open_hand in self._hands.items() if key[0] != seat}
        self._doubled = {key: cards for key, cards in self._doubled.items() if key[0] != seat}
        self._split_seats.discard(seat)
        self._split_parts.pop(seat, None)
        self._reread_seats.discard(seat)
        self._reread_cards.pop(seat, None)

    def rescan(self):
        """Key X: the open round is read again from scratch, so its results and doubled marks go. Its hands
        stay counted, a hand already collected included, and settle again from the cards read anew; a seat
        read again records what was read (a split of a misread pair gives way to the hand read anew). A
        hand whose cards were all hidden when last observed counts as collected, as the tracker would have
        removed them, its seed included. The caller observes the hands first, so that is the table as Rescan
        finds it. A split read back as one row (_rereads_split) is recognised afresh from what this scan
        reads. The round stays open and still closes if a card was placed in it."""
        self._hands = {key: _OpenHand(kept=True, collected=hand.collected or hand.hidden,
                                      seed_gone=hand.seed_gone or hand.hidden, draws_hidden=hand.draws_hidden)
                       for key, hand in self._hands.items()}
        self._doubled, self._split_seats, self._hand_of = {}, set(), {}
        self._reread_seats, self._reread_cards, self._removed, self._seed_of = set(), {}, set(), {}   # numbers restart

    def _start_round(self):
        """Forget the open round's hands, results, and marks: the next round starts empty."""
        self._dealt, self._hands, self._doubled, self._split_seats, self._hand_of = False, {}, {}, set(), {}
        self._split_parts, self._reread_seats, self._reread_cards, self._removed = {}, set(), {}, set()
        self._seed_of = {}

    def close(self, count: ShoeCount) -> ShoeRound | None:
        """Close the open round with the shoe count as it stands, in its counting system, and start the
        next. Returns the record, or None, with nothing recorded, when no card was placed in the round."""
        if not self._dealt:
            return None
        records = self._records()
        closed = ShoeRound(self.round, count.running, round(count.true, 2), len(records), count.system, records)
        self.rounds.append(closed)
        self._start_round()
        return closed

    def _records(self) -> list[HandRecord]:
        """One record per hand: a seat's split parts that reached two cards, in order, else one hand for
        the seat itself, with no result when the seat was split this round (the parts never drew). A seat
        not observed since Rescan (its hands collected before it) records the hands Rescan kept. A seat
        observed since records the hands observed since, after any kept split part that left the table (its
        seed collected before Rescan: seed_gone), which counts unsettled. Its other kept hands were misread,
        or are the hand observed since: a part that lost only a draw is read again, and counts once."""
        records = []
        for seat in dict.fromkeys(seat for seat, _ in self._hands):
            seat_keys = [key for key in self._hands if key[0] == seat]
            keys = [key for key in seat_keys if not self._hands[key].kept]
            if keys:
                left_table = [key for key in seat_keys if self._hands[key].kept and self._hands[key].seed_gone]
                records += [self._record(*key) for key in left_table]
            else:
                keys = seat_keys
            parts = sorted(part for _, part in keys if part is not None)
            if parts:
                records += [self._record(seat, part) for part in parts]
            elif seat in self._split_seats:
                pair = self._hands[seat, None]
                records.append(HandRecord(seat, None, None, (seat, None) in self._doubled, pair.followed))
            else:
                records.append(self._record(seat, None))
        return records

    def _record(self, seat: str, part: int | None) -> HandRecord:
        """The hand's record as the round closes: a hand still holding its cards stood on them."""
        open_hand = self._hands[seat, part]
        open_hand.stand()
        return HandRecord(seat, part, open_hand.result, (seat, part) in self._doubled, open_hand.followed)

    @property
    def records(self) -> list[HandRecord]:
        """Every hand recorded in the closed rounds, in order."""
        return [record for closed in self.rounds for record in closed.records]

    def seat_results(self, seat: str) -> SeatResults | None:
        """The seat's recorded hands over the closed rounds, or None when it has none yet."""
        return sum_results([record for record in self.records if record.seat == seat])

    def tip_figures(self) -> TipFigures:
        """The closed rounds' hands scored against the tips (sum_tips)."""
        return sum_tips(self.records)

    def clear(self):
        """Forget every round and the open round's cards: a new shoe."""
        self.rounds = []
        self._start_round()

    def history(self) -> list[dict]:
        """The count by round for a chart: a round-0 point at 0, then each closed round's {"round",
        "running", "true", "system": the name of the counting system it was counted in}. The round-0
        point takes the first closed round's system (None before a round closes)."""
        first = COUNT_SYSTEMS[self.rounds[0].system].name if self.rounds else None
        points = [{"round": 0, "running": 0, "true": 0.0, "system": first}]
        points += [{"round": closed.round, "running": closed.running, "true": closed.true,
                    "system": COUNT_SYSTEMS[closed.system].name} for closed in self.rounds]
        return points
