"""Scripted table scenes with known physical cards, and how well a replay of one found them.

    python replay.py --scenarios                 # every scenario, at each deck count it allows
    python replay.py --scenarios --only identical_two_zones --decks 2 --trace trace.jsonl

A scenario lays physical cards in the default 5-player seat zones of a 1920x1080 frame and
writes the boxes a detector would give each frame at FPS: one per visible corner index (seed),
at the card's two opposite seeds. The seeds sit at the ends of the card's seed diagonal, a 3:4:5
rectangle (0.6 by 0.8 of the diagonal), turned by the card's angle. A seed can be covered by
another card, a card can be out of view for a while, slid, or missed on chosen frames or at
random, and the camera can shift or zoom. Each box carries the id of its physical card as truth.

score_run compares a replay's trace (detectionLog.TracedFrame per frame) with that truth:

    cards           tracker cards placed (instance ids seen in the trace)
    physical        physical cards in the scenario
    recall          share of physical cards that some tracker card stands for (its main truth)
    precision       share of tracker cards that are the main card of a distinct physical card
    false_merges    tracker cards bound to boxes of two or more physical cards (each for MIN_FRAMES)
    false_splits    physical cards whose boxes were bound to two tracker cards on one frame
    id_switches     changes of the tracker card a physical card's boxes are bound to, frame to frame
    duplicate_counts, missed_counts   copies counted beyond, or short of, the cards really dealt
    wrong_seats     physical cards whose main tracker card ends in another seat than the card
    seat_changes    frames on which a tracker card's seat differs from the frame before
    tag_errors      frames on which a card's overlay tag sits on a box of another physical card
    idf1            identity F1 over boxes from each physical card's first binding on (the confirmation wait is
                    detection delay, not identity): physical cards mapped one to one to their main tracker
                    card; 2 IDTP / (2 IDTP + IDFP + IDFN), IDTP the boxes bound to their card's mapped instance
    fragments       times a physical card's boxes went back to its main tracker card after leaving it
    false_creations tracker cards standing for no physical card (cards minus the physical cards found)
    false_retirements  tracker cards removed (picked up) while their physical card was still in view
    ownership_errors   frames on which a tracker card moved into a seat its physical card was not in then
    unobserved      physical cards no box ever showed (stacked under a twin): left out of recall and counts
    hota, det_a, ass_a  HOTA at one localisation threshold (the boxes are scripted, so a box either is its
                    card's or is not): DetA = TP / (TP + FN + FP) over boxes (TP bound to a card, FN unbound, from
                    the card's first box on, so the confirmation wait counts); AssA = the mean over TP boxes of
                    TPA / (TPA + FNA + FPA) for the box's (physical card, tracker card) pair; HOTA = sqrt(DetA AssA)
    occlusions, recovered  times a physical card went OCCLUSION_SECONDS or more without a box and came back,
                    and how many of those came back bound to the tracker card it had before
    bind_latency    mean seconds from a physical card's first box to its first box bound to a card
    rebind_latency  mean seconds from a physical card's return after an occlusion to its first bound box
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from .cardGeometry import STANDARD_345, CardProfile
from .cards import Detection
from .deck import BACK
from .detectionLog import RecordedFrame, Recording, TracedFrame, make_header
from .seats import SeatLayout

WIDTH, HEIGHT, FPS, PLAYERS = 1920, 1080, 15, 5
SEED_HALF = (0.3, 0.4)        # a seed's offset from the card centre, as shares of the seed diagonal (3:4:5)
INDEX_ASPECT = 0.73          # an upright corner-index box's width over its height, as on real detections
BOX_CONFIDENCE = 0.9          # every scripted box's score
MIN_FRAMES = 3                # boxes a tracker card needs from a physical card before it stands for it
OCCLUSION_SECONDS = 0.4       # a physical card this long without a box was occluded (score_run)


@dataclass
class PhysicalCard:
    id: int
    label: str
    seat: str                          # the zone holding the card's centre: where it should be assigned
    offset: tuple[float, float] = (0.0, 0.0)  # pixels from the seat zone's centre
    diag: float = 200.0                # pixels between the centres of its two seeds
    angle: float = 0.0                 # degrees the card is turned clockwise
    appear: float = 0.0                # seconds into the scene it is dealt
    covered: tuple[int, ...] = ()      # seeds under another card: 0 top-left, 1 bottom-right
    slides: tuple[tuple[float, float, float, float], ...] = ()  # (start, end, dx, dy) seconds and pixels
    away: tuple[tuple[float, float], ...] = ()  # (start, end) seconds with no seed in view (a hand over it)
    missed_frames: tuple[int, ...] = ()  # frame numbers (from 1) on which none of its seeds is detected
    seed_labels: tuple[str | None, str | None] = (None, None)  # a name a seed is misread as, for good (None: its own)
    seed_confidence: tuple[float, float] = (BOX_CONFIDENCE, BOX_CONFIDENCE)  # each seed's score


@dataclass
class Scenario:
    name: str
    summary: str
    cards: list[PhysicalCard]
    seconds: float = 4.0        # scenes with a second copy run 6 s: its hold needs both seen for 1.5 s
    min_decks: int = 1          # decks the scene needs: two cards of one name need 2
    miss_rate: float = 0.0      # chance each box is missed on a frame, drawn from seed
    seed: int = 0
    camera: Callable[[float, float, float], tuple[float, float]] | None = None  # (t, x, y) -> image (x, y)
    index_ratio: float = 7.2    # the deck's seed diagonal in index-box lengths: 7.2 as measured on the live model
    calibrated: bool = True     # whether the tracker's profile knows index_ratio (else span_per_index is None)
    angles: bool = False        # boxes carry their glyph's true angle, directed, as an orientation estimator would
    perspective: float = 0.0    # a tilted camera: cards this share bigger at the frame's bottom edge than its top
    confidence_wave: tuple[float, float] = (0.0, 0.0)  # (depth, hertz): scores dip by up to depth, in a sine wave

    def profile(self) -> CardProfile:
        """The profile the tracker replays this scene with: 3:4:5 seeds, calibrated or not."""
        return replace(STANDARD_345, span_per_index=self.index_ratio if self.calibrated else None)

    def layout(self) -> SeatLayout:
        return SeatLayout(PLAYERS, WIDTH, HEIGHT)

    def centre(self, card: PhysicalCard, t: float) -> tuple[float, float]:
        """The card's centre in image pixels at t seconds: its seat zone's centre plus its offset and
        slides, then moved by the camera."""
        polygon = next(seat.polygon for seat in self.layout().seats if seat.name == card.seat)
        x = float(polygon[:, 0].mean()) + card.offset[0]
        y = float(polygon[:, 1].mean()) + card.offset[1]
        for start, end, dx, dy in card.slides:
            share = min(max((t - start) / (end - start), 0.0), 1.0)
            x, y = x + share * dx, y + share * dy
        return self.camera(t, x, y) if self.camera else (x, y)

    def recording(self, start_confidence: float) -> Recording:
        """The scene as a recording with truth, one frame every 1 / FPS seconds. start_confidence: the
        score a box needs to start a track, recorded as the run's conf (settings.CONFIDENCE)."""
        layout = self.layout()
        rng = random.Random(self.seed)
        header = make_header(f"scenario:{self.name}", None, 0, start_confidence, self.min_decks, WIDTH, HEIGHT, 0,
                             [seat.polygon for seat in layout.seats])
        recording = Recording(header)
        for number in range(1, round(self.seconds * FPS) + 1):
            t = (number - 1) / FPS
            detections, truth = [], []
            for card in self.cards:
                for det in self._boxes(card, t, number):
                    if self.miss_rate and rng.random() < self.miss_rate:
                        continue
                    detections.append(det)
                    truth.append(card.id)
            recording.items.append(RecordedFrame(number, t, WIDTH, HEIGHT, detections, truth=truth))
        return recording

    def _boxes(self, card: PhysicalCard, t: float, number: int) -> list[Detection]:
        if t < card.appear or number in card.missed_frames or any(a <= t < b for a, b in card.away):
            return []
        cx, cy = self.centre(card, t)
        diag = card.diag * (1 + self.perspective * cy / HEIGHT)
        turn = math.radians(card.angle)
        boxes = []
        for seed, sign in enumerate((-1, 1)):
            if seed in card.covered:
                continue
            ox, oy = sign * SEED_HALF[0] * diag, sign * SEED_HALF[1] * diag
            x = cx + ox * math.cos(turn) - oy * math.sin(turn)
            y = cy + ox * math.sin(turn) + oy * math.cos(turn)
            half_h = diag / self.index_ratio / 2
            half_w = INDEX_ASPECT * half_h
            hw = abs(half_w * math.cos(turn)) + abs(half_h * math.sin(turn))  # the turned index's upright box
            hh = abs(half_w * math.sin(turn)) + abs(half_h * math.cos(turn))
            glyph = turn + math.pi * seed if self.angles else None  # the bottom-right index is printed upside down
            depth, hertz = self.confidence_wave
            conf = card.seed_confidence[seed] - depth * (0.5 + 0.5 * math.sin(2 * math.pi * hertz * t + seed))
            boxes.append(Detection(card.seed_labels[seed] or card.label, conf, x, y,
                                   (x - hw, y - hh, x + hw, y + hh), glyph,
                                   self.angles))
        return boxes


def _shift(start: float, dx: float, dy: float, ramp: float = 0.5):
    def camera(t: float, x: float, y: float) -> tuple[float, float]:
        share = min(max((t - start) / ramp, 0.0), 1.0)
        return x + share * dx, y + share * dy
    return camera


def _zoom(start: float, factor: float, ramp: float = 0.5):
    def camera(t: float, x: float, y: float) -> tuple[float, float]:
        scale = 1 + (factor - 1) * min(max((t - start) / ramp, 0.0), 1.0)
        return WIDTH / 2 + (x - WIDTH / 2) * scale, HEIGHT / 2 + (y - HEIGHT / 2) * scale
    return camera


def _three_cards() -> list[PhysicalCard]:
    return [PhysicalCard(1, "KH", "P1"), PhysicalCard(2, "5C", "P3", appear=0.5),
            PhysicalCard(3, "9D", "dealer", appear=1.0)]


def _fanned(first: str, second: str) -> list[PhysicalCard]:
    """Two cards in P2, the second dealt 2 s later half a card to the right, over the first's
    bottom-right seed."""
    return [PhysicalCard(1, first, "P2", offset=(-30, 0), covered=(1,)),
            PhysicalCard(2, second, "P2", offset=(30, 0), appear=2.0)]


def _turned(first: int) -> list[PhysicalCard]:
    """Six different cards, one per zone, turned first, first + 30, ... degrees."""
    seats = ["dealer", "P1", "P2", "P3", "P4", "P5"]
    labels = ["QS", "7H", "AD", "4C", "JH", "9S"]
    return [PhysicalCard(i + 1, label, seat, angle=first + 30 * i, appear=0.2 * i)
            for i, (seat, label) in enumerate(zip(seats, labels, strict=True))]


def _row(label: str, spacing: float, appear: tuple[float, ...]) -> list[PhysicalCard]:
    """Cards of one name side by side in the dealer zone, spacing pixels apart, dealt at the given times."""
    first = -spacing * (len(appear) - 1) / 2
    return [PhysicalCard(i + 1, label, "dealer", offset=(first + spacing * i, 0), appear=t)
            for i, t in enumerate(appear)]


def _confirm_frame(appear: float) -> int:
    """The frame number about when a card dealt at `appear` seconds is first confirmed."""
    return round(appear * FPS) + 1 + 7


SCENARIOS = [
    Scenario("one_seed", "one card, one seed covered", [PhysicalCard(1, "KH", "P1", covered=(1,))]),
    Scenario("two_seeds", "one card, both seeds in view", [PhysicalCard(1, "KH", "P1")]),
    Scenario("distinct_cards", "three different cards in three zones", _three_cards()),
    Scenario("identical_two_zones", "two KH in P1 and P4", [PhysicalCard(1, "KH", "P1"),
                                                            PhysicalCard(2, "KH", "P4", appear=2.0)],
             min_decks=2),
    Scenario("identical_same_zone", "two KH fanned in P2", _fanned("KH", "KH"), seconds=6.0, min_decks=2),
    Scenario("overlapping_distinct", "KH and 5C fanned in P2", _fanned("KH", "5C")),
    Scenario("identical_adjacent", "two KH side by side in P3, both seeds in view",
             [PhysicalCard(1, "KH", "P3", offset=(-70, 0)), PhysicalCard(2, "KH", "P3", offset=(70, 0), appear=2.0)],
             seconds=6.0, min_decks=2),
    Scenario("rotated", "QS turned 90 degrees, 7H turned 30", [PhysicalCard(1, "QS", "P1", angle=90),
                                                                PhysicalCard(2, "7H", "P3", angle=30)]),
    Scenario("scale_small", "one card, seed diagonal 150 px", [PhysicalCard(1, "KH", "P3", diag=150)]),
    Scenario("scale_large", "one card, seed diagonal 300 px (a close camera)",
             [PhysicalCard(1, "KH", "P3", diag=300)]),
    Scenario("occlusion", "two cards out of view for 2 s, then back",
             [PhysicalCard(1, "KH", "P1", away=((1.5, 3.5),)), PhysicalCard(2, "4S", "P2", away=((1.5, 3.5),))],
             seconds=6.0),
    Scenario("stationary_noisy", "two KH and an 8C still for 30 s, 15% of boxes missed",
             [PhysicalCard(1, "KH", "P1"), PhysicalCard(2, "KH", "P4", appear=1.0), PhysicalCard(3, "8C", "P2")],
             seconds=30.0, min_decks=2, miss_rate=0.15, seed=7),
    Scenario("copy_while_covered", "a second KH dealt while the first is covered for a third of a second",
             [PhysicalCard(1, "KH", "P1", missed_frames=tuple(range(_confirm_frame(2.0) - 2,
                                                                     _confirm_frame(2.0) + 3))),
              PhysicalCard(2, "KH", "P4", appear=2.0)], min_decks=2),
    Scenario("straddling_edge", "a card in P3 whose top-left seed lies outside every zone",
             [PhysicalCard(1, "9C", "P3", offset=(0, -90))]),
    Scenario("uncalibrated_ratio4", "three cards of a deck whose span is 4 index lengths, not calibrated",
             _three_cards(), min_decks=2, index_ratio=4.0, calibrated=False),
    Scenario("rotations_a", "six cards turned 0 to 150 degrees", _turned(0)),
    Scenario("rotations_b", "six cards turned 15 to 165 degrees", _turned(15)),
    Scenario("cross_card_pairing", "a KH showing one seed, then a KH whose far seed lies a span from it",
             [PhysicalCard(1, "KH", "P3", offset=(90, 0), diag=150, covered=(1,)),
              PhysicalCard(2, "KH", "P3", offset=(-90, 0), diag=150, appear=2.0)], seconds=6.0, min_decks=2),
    Scenario("one_seed_angled", "one card in P3, its seed outside every zone and the other covered; angles known",
             [PhysicalCard(1, "9C", "P3", offset=(0, -90), covered=(1,))], angles=True),
    Scenario("perspective", "a tilted camera: cards 2.4 times as big at the bottom; two KH fanned in P3",
             [PhysicalCard(1, "QS", "dealer", diag=120), PhysicalCard(2, "7H", "P1", diag=120),
              PhysicalCard(3, "4C", "P5", diag=120), PhysicalCard(4, "KH", "P3", diag=120, offset=(-25, 0),
                                                                    covered=(1,), appear=1.0),
              PhysicalCard(5, "KH", "P3", diag=120, offset=(25, 0), appear=3.0)],
             seconds=6.0, min_decks=2, perspective=1.4, calibrated=False),
    Scenario("contaminated_spans", "a QS, then three pairs of copies dealt apart, one corner each, 1.55 spans "
             "apart (false lone pairs) for ten seconds; then a 5C",
             [PhysicalCard(1, "QS", "P1"),
              PhysicalCard(2, "KH", "P3", offset=(-70, -62), covered=(1,), appear=0.5),
              PhysicalCard(3, "KH", "P3", offset=(70, -52), covered=(0,), appear=1.5),
              PhysicalCard(4, "7D", "dealer", offset=(-250, 13), covered=(1,), appear=0.7),
              PhysicalCard(5, "7D", "dealer", offset=(-70, -67), covered=(0,), appear=1.7),
              PhysicalCard(6, "9S", "P2", offset=(-140, 80), covered=(1,), appear=0.9),
              PhysicalCard(7, "9S", "P2", offset=(-30, 130), covered=(0,), appear=1.9),
              PhysicalCard(8, "5C", "P5", appear=12.0)],
             seconds=14.0, min_decks=2, calibrated=False),
    Scenario("three_copies_row", "three KH in a row in the dealer zone, dealt a second apart (3 decks)",
             _row("KH", 240, (0.0, 1.0, 2.0)), seconds=6.0, min_decks=3),
    Scenario("three_copies_together", "three KH in a row dealt at once: every neighbouring seed pair is a span "
             "apart, so only a global pairing finds the cards (3 decks)",
             _row("KH", 240, (0.0, 0.0, 0.0)), seconds=6.0, min_decks=3),
    Scenario("competing_pairs", "two KH dealt at once side by side: a cross pair lies nearly a span apart",
             _row("KH", 250, (0.0, 0.0))[:2], seconds=6.0, min_decks=2),
    Scenario("three_copies_fanned", "three KH fanned in one hand in P3, each covering the last's far corner",
             [PhysicalCard(1, "KH", "P3", offset=(-50, 0), covered=(1,)),
              PhysicalCard(2, "KH", "P3", offset=(0, 0), covered=(1,), appear=1.5),
              PhysicalCard(3, "KH", "P3", offset=(50, 0), appear=3.0)], seconds=7.0, min_decks=3),
    Scenario("conflicting_class", "a KH whose far corner reads KD, weakly; a second KH dealt later",
             [PhysicalCard(1, "KH", "P2", seed_labels=(None, "KD"), seed_confidence=(0.9, 0.7)),
              PhysicalCard(2, "KH", "P4", appear=2.0)], seconds=6.0, min_decks=2),
    Scenario("mixed_confidence", "a KH with one strong and one barely confirmable seed, and a KH nearby",
             [PhysicalCard(1, "KH", "P3", offset=(-80, 0), seed_confidence=(0.95, 0.72)),
              PhysicalCard(2, "KH", "P3", offset=(80, 0), appear=2.0)], seconds=6.0, min_decks=2),
    Scenario("sliding_pair", "two KH side by side slid together from P2 to P3 in a second",
             [PhysicalCard(1, "KH", "P3", offset=(-463 - 70, -133), slides=((2.0, 3.0, 463, 133),)),
              PhysicalCard(2, "KH", "P3", offset=(-463 + 70, -133), slides=((2.0, 3.0, 463, 133),))],
             seconds=5.0, min_decks=2),
    Scenario("crossing_paths", "a KH slid from P2 to P4 while another slides from P4 to P2, crossing in P3",
             [PhysicalCard(1, "KH", "P4", offset=(-925, -40), slides=((2.0, 3.5, 925, 0),)),
              PhysicalCard(2, "KH", "P2", offset=(925, 40), slides=((2.0, 3.5, -925, 0),))],
             seconds=5.5, min_decks=2),
    Scenario("fast_slide", "a KH dealt by a fast slide, 400 px in 0.3 s, past a KH lying in P1",
             [PhysicalCard(1, "KH", "P1"),
              PhysicalCard(2, "KH", "P3", offset=(-400, 0), appear=1.0, slides=((2.0, 2.3, 400, 0),))],
             seconds=4.5, min_decks=2),
    Scenario("hand_slide", "three KH fanned in P3, slid together to P2",
             [PhysicalCard(1, "KH", "P2", offset=(463 - 50, 133), covered=(1,), slides=((3.5, 4.5, -463, -133),)),
              PhysicalCard(2, "KH", "P2", offset=(463, 133), covered=(1,), appear=1.0,
                           slides=((3.5, 4.5, -463, -133),)),
              PhysicalCard(3, "KH", "P2", offset=(463 + 50, 133), appear=2.0, slides=((3.5, 4.5, -463, -133),))],
             seconds=6.5, min_decks=3),
    Scenario("occluded_twins", "two KH side by side, both covered for 2 s, then back",
             [PhysicalCard(1, "KH", "P3", offset=(-70, 0), away=((1.5, 3.5),)),
              PhysicalCard(2, "KH", "P3", offset=(70, 0), appear=0.5, away=((1.5, 3.5),))],
             seconds=6.0, min_decks=2),
    Scenario("stacked_twins", "a KH, then a second KH laid exactly on it: the first is never seen again",
             [PhysicalCard(1, "KH", "P3", away=((2.0, 99.0),)), PhysicalCard(2, "KH", "P3", appear=2.0)],
             seconds=5.0, min_decks=2),
    Scenario("confidence_flicker", "two KH whose scores swing between 0.65 and 0.95 three times a second",
             [PhysicalCard(1, "KH", "P2", seed_confidence=(0.95, 0.95)),
              PhysicalCard(2, "KH", "P4", appear=1.0, seed_confidence=(0.95, 0.95))],
             seconds=5.0, min_decks=2, confidence_wave=(0.3, 3.0)),
    Scenario("covered_corner_slide", "a 6D with its far corner covered, slid from P2 to P3",
             [PhysicalCard(1, "6D", "P3", offset=(-463, -133), covered=(1,), slides=((2.0, 3.0, 463, 133),))],
             seconds=4.5),
    Scenario("zone_change", "6D slid from P2 to P3", [PhysicalCard(1, "6D", "P3", offset=(-463, -133),
                                                                   slides=((2.0, 3.0, 463, 133),))]),
    Scenario("camera_shift", "three cards, the camera shifts 30 px", _three_cards(), camera=_shift(2.0, 30, 20)),
    Scenario("camera_zoom", "three cards, the camera zooms in 10%", _three_cards(), camera=_zoom(2.0, 1.1)),
]


@dataclass
class Score:
    scenario: str
    decks: int
    frames: int
    cards: int = 0
    physical: int = 0
    recall: float = 0.0
    precision: float = 0.0
    false_merges: int = 0
    false_splits: int = 0
    id_switches: int = 0
    duplicate_counts: int = 0
    missed_counts: int = 0
    wrong_seats: int = 0
    seat_changes: int = 0
    tag_errors: int = 0
    idf1: float = 0.0
    fragments: int = 0
    false_creations: int = 0
    false_retirements: int = 0
    ownership_errors: int = 0
    unobserved: int = 0
    hota: float = 0.0
    det_a: float = 0.0
    ass_a: float = 0.0
    occlusions: int = 0
    recovered: int = 0
    bind_latency: float = 0.0
    rebind_latency: float = 0.0
    process_ms: float = 0.0
    notes: list[str] = field(default_factory=list)


def score_run(scenario: Scenario, decks: int, traces: list[TracedFrame], counted: list[str]) -> Score:
    """Score one replay of a scenario. counted: the names in the shoe count afterwards
    (Reader.counted_cards())."""
    observed = {box.truth for frame in traces for box in frame.boxes if box.truth is not None}
    seen_cards = [physical for physical in scenario.cards if physical.id in observed]
    score = Score(scenario.name, decks, len(traces), physical=len(seen_cards),
                  unobserved=len(scenario.cards) - len(seen_cards))
    boxes_of: dict[int, Counter] = defaultdict(Counter)   # tracker card (instance) -> physical id -> boxes
    previous_card: dict[int, int] = {}
    split: set[int] = set()
    for frame in traces:
        cards_of: dict[int, set[int]] = defaultdict(set)  # physical id -> tracker cards this frame
        for box in frame.boxes:
            if box.instance is not None and box.truth is not None:
                boxes_of[box.instance][box.truth] += 1
                cards_of[box.truth].add(box.instance)
        for truth, cards in cards_of.items():
            if len(cards) > 1 and truth not in split:
                split.add(truth)
                score.notes.append(f"frame {frame.frame}: physical card {truth} bound to cards {sorted(cards)}")
            if len(cards) != 1:
                continue
            card = next(iter(cards))
            if previous_card.get(truth, card) != card:
                score.id_switches += 1
            previous_card[truth] = card
    score.false_splits = len(split)

    main_truth = {card: truths.most_common(1)[0][0] for card, truths in boxes_of.items()}
    placed = {card.instance for frame in traces for card in frame.cards}
    score.cards = len(placed)
    score.false_merges = sum(1 for truths in boxes_of.values()
                             if sum(1 for n in truths.values() if n >= MIN_FRAMES) > 1)
    main_card = {}  # physical id -> the tracker card with the most of its boxes
    for physical in seen_cards:
        candidates = [(boxes_of[card][physical.id], card) for card in boxes_of if main_truth[card] == physical.id]
        if candidates:
            main_card[physical.id] = max(candidates)[1]
    score.recall = len(main_card) / max(score.physical, 1)
    score.precision = len(main_card) / max(score.cards, 1)

    dealt = Counter(card.label for card in seen_cards if card.label != BACK)
    expected = Counter({label: min(n, decks) for label, n in dealt.items()})
    actual = Counter(counted)
    score.duplicate_counts = sum((actual - expected).values())
    score.missed_counts = sum((expected - actual).values())

    last_seat: dict[int, str | None] = {}
    for frame in traces:
        for card in frame.cards:
            if card.instance in last_seat and last_seat[card.instance] != card.seat:
                score.seat_changes += 1
            last_seat[card.instance] = card.seat
            main = main_truth.get(card.instance)
            if card.tag_truth is not None and main is not None and card.tag_truth != main:
                score.tag_errors += 1
    score.wrong_seats = sum(1 for physical in seen_cards
                            if physical.id in main_card and last_seat.get(main_card[physical.id]) != physical.seat)
    _identity_scores(score, scenario, traces, main_card)
    _temporal_scores(score, traces)
    score.process_ms = sum(frame.process_ms for frame in traces) / max(len(traces), 1)
    return score


def _temporal_scores(score: Score, traces: list[TracedFrame]):
    """HOTA with DetA and AssA, occlusions and recoveries, and binding latencies (see the module docstring)."""
    pair_boxes: Counter = Counter()    # (physical id, tracker card) -> TP boxes
    truth_boxes: Counter = Counter()   # physical id -> its boxes
    card_boxes: Counter = Counter()    # tracker card -> its bound boxes
    tp = fn = fp = 0
    first_box: dict[int, float] = {}
    first_bound: dict[int, float] = {}
    last_box: dict[int, float] = {}
    last_card: dict[int, int] = {}     # physical id -> the tracker card its boxes were last bound to
    pending: dict[int, tuple[float, int | None]] = {}  # physical id -> (return time, card before) after an occlusion
    rebinds: list[float] = []
    for frame in traces:
        bound_now: dict[int, int] = {}
        for box in frame.boxes:
            if box.truth is None:
                if box.instance is not None:
                    fp += 1
                    card_boxes[box.instance] += 1
                continue
            truth_boxes[box.truth] += 1
            if box.instance is None:
                fn += 1
                continue
            tp += 1
            pair_boxes[box.truth, box.instance] += 1
            card_boxes[box.instance] += 1
            bound_now.setdefault(box.truth, box.instance)
        seen = {box.truth for box in frame.boxes if box.truth is not None}
        for truth in seen:
            first_box.setdefault(truth, frame.time)
            if truth in last_box and frame.time - last_box[truth] >= OCCLUSION_SECONDS:
                score.occlusions += 1
                pending[truth] = (frame.time, last_card.get(truth))
            last_box[truth] = frame.time
        for truth, card in bound_now.items():
            first_bound.setdefault(truth, frame.time)
            if truth in pending:
                returned_at, before = pending.pop(truth)
                rebinds.append(frame.time - returned_at)
                score.recovered += card == before
            last_card[truth] = card
    score.det_a = tp / max(tp + fn + fp, 1)
    association = sum(n * n / (truth_boxes[p] + card_boxes[c] - n) for (p, c), n in pair_boxes.items())
    score.ass_a = association / max(tp, 1)
    score.hota = math.sqrt(score.det_a * score.ass_a)
    latencies = [first_bound[p] - first_box[p] for p in first_bound]
    score.bind_latency = sum(latencies) / len(latencies) if latencies else 0.0
    score.rebind_latency = sum(rebinds) / len(rebinds) if rebinds else 0.0


def _identity_scores(score: Score, scenario: Scenario, traces: list[TracedFrame], main_card: dict[int, int]):
    """IDF1, fragments, false creations and retirements, and ownership errors (see the module docstring)."""
    true_boxes = predicted = matched = 0
    on_main: dict[int, bool] = {}
    bound_once: set[int] = set()  # physical cards whose boxes have been bound to a card
    layout = scenario.layout()
    by_id = {physical.id: physical for physical in scenario.cards}
    instance_of = {instance: physical for physical, instance in main_card.items()}
    last_seat: dict[int, str | None] = {}
    for frame in traces:
        in_view: set[int] = set()
        bound_once |= {box.truth for box in frame.boxes if box.truth is not None and box.instance is not None}
        for box in frame.boxes:
            counted = box.truth is None or box.truth in bound_once
            if box.truth is not None and counted:
                true_boxes += 1
                in_view.add(box.truth)
            if box.instance is not None:
                predicted += 1
                matched += box.truth is not None and main_card.get(box.truth) == box.instance
        for truth in in_view:
            now_on_main = any(box.truth == truth and box.instance == main_card.get(truth) for box in frame.boxes)
            if now_on_main and on_main.get(truth) is False:
                score.fragments += 1  # back on its card after leaving it
            if now_on_main or truth in on_main:
                on_main[truth] = now_on_main
        score.false_retirements += sum(1 for instance in frame.retired if instance_of.get(instance) in in_view)
        for card in frame.cards:
            physical = instance_of.get(card.instance)
            truth_seat = None if physical is None else layout.assign(*scenario.centre(by_id[physical], frame.time))
            if card.instance in last_seat and card.seat != last_seat[card.instance] and physical is not None \
                    and card.seat != truth_seat:
                score.ownership_errors += 1  # a late move into the right seat is not an error; a wrong seat is
            last_seat[card.instance] = card.seat
    score.idf1 = 2 * matched / max(2 * matched + (predicted - matched) + (true_boxes - matched), 1)
    score.false_creations = score.cards - len(main_card)
