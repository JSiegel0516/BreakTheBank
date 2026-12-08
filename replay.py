"""Rerun the reader on recorded detections, without YOLO, and trace or score what it did.

    python read.py --source clip.mp4 --record clip.jsonl --no-display   # record a clip once
    python replay.py clip.jsonl                          # replay it: events, count, timings
    python replay.py clip.jsonl --decks 2                # as if the shoe held 2 decks
    python replay.py clip.jsonl --frames 120-180         # print what each box became, frame by frame
    python replay.py clip.jsonl --trace trace.jsonl      # the same for every frame, as JSONL
    python replay.py clip.jsonl --log clip.csv           # event CSV, for evaluate.py --expected
    python replay.py clip.jsonl --shuffle --seed 3       # boxes in a random order each frame
    python replay.py clip.jsonl --jitter 0.05 --drop 0.1 # confidence noise, 10% of boxes missed
    python replay.py clip.jsonl --copy KH:400,0          # every KH box also seen 400 px to the right
    python replay.py --scenarios                         # every scripted scenario, scored
    python replay.py --scenarios --only rotated occlusion --decks 2 --csv scores.csv
    python replay.py --scenarios --angles learned        # boxes carry angles with the learned model's errors
    python replay.py --motion                            # synthetic video with a moving camera, with and
    python replay.py --motion --only bump --csv motion.csv   #   without motion compensation
    python replay.py --motion --video clips --video-scale 2  # write those scenes as 4K .mp4s, for read.py --profile
    python replay.py --suite                             # every scene x 5 perturbations x seeds 1 and 2: failing runs
    python replay.py --suite --ablate global_matching    # the same with one component switched off
    python replay.py --suite --skip-frames 0.2           # ... or with frames missing (also --repeat-frames, --late,
    python replay.py --suite --seek 2:-1.5 --speed 2     #   --seek, --speed, --reset 2:round)
    python replay.py RECORD.jsonl --ablate inventory     # a recording with a component switched off
    python replay.py --calibration                       # the template snapped on one card, checked on the others
    python replay.py RECORD.jsonl --phases               # the same inputs on every phase's code, scored alike
    python replay.py --phases original final --only occlusion --csv phases.csv

A replay feeds each recorded frame's boxes to a headless Reader (tracker, seat zones, shoe
log) at the recorded times, so every time-based setting holds as it did live. The tracker
uses settings.py as it is now, so a recording made before a change compares old with new.
After each frame it replays the keys and page actions the live reader took then: R, X, U,
M with its numbers, Shift+R, 1-5, Shift+1-5, < and >, merge, split_seat, join_seat,
double_hand, cycle_decks, set_decks, and zone_mouse. Others (camera, model, stream, game,
names, tips) change no tracking and are skipped. --decks overrides the recorded decks.

The trace links each box to its track, the card the track is bound to (by placement
number), that card's seat, and where its overlay tag is drawn: the chain from a detection to a
counted card. Perturbations are drawn from --seed, so a run repeats exactly.

process ms is the time Reader.process took per frame, everything after the detector.
detect ms is what the live run recorded for the detector. Peak memory comes from the
resource module: macOS and Linux only.

--scenarios replays cardReader/scenarios.py's scripted scenes, at each deck count from the
scene's least up to 2, or at its least when that is 3 (or at --decks alone), and prints one score
row per run (see that module for the columns).

--suite replays every scene (or --only) under SUITE's five perturbations (clean, shuffled, confidence
jitter 0.1, 10% dropped, and all three heavier) at seeds 1 and 2, and prints the runs failing on any of
FAILURES, with totals and mean IDF1. Frame faults and --ablate apply on top.

Frame faults change the frames delivered, from their own random stream: --skip-frames misses whole
frames, --repeat-frames delivers one twice at the same time, --late delays frames (times stay in order,
so frames bunch up), --seek AT:JUMP skips forward or plays a stretch again, --speed divides every time,
and --reset presses R or Shift+R at a time.

--ablate switches components off, each onto a fallback path the code already has (ABLATION_NAMES):
global_matching (greedy corner pairing on the same edges), motion_filter (no prediction),
measured_spans (the profile's span only), inventory (no limit of decks copies), geometry (the span and
box-size pairing terms weigh 0), hysteresis (no sustain band: weak boxes are not seen). Live, nothing is
ever switched off.

--phases exports every scene under each SUITE setting and seed (the perturbations applied), and any recording
given, then replays them on each phase's merge commit (PHASES) in a temporary git worktree, through
cardReader/phaseReplay.py, and scores every phase with today's score_run. Each phase runs with its own code
and settings.py. Columns: failing runs and FAILURES totals over the 540 runs; mean recall, precision, F1 and
HOTA over the clean runs; mean IDF1; the reader's ms per frame. --csv also writes the summaries as JSON,
with each phase's failing runs and the recording's events.

--calibration calibrates on the first card of each motion scene's last frame, by snapping the template
and by placing its four Perspective corners by hand (with noise), and measures every distance between
the other cards' seeds in table units against the truth: checks the fit never saw.

--motion renders cardReader/sceneVideo.py's scenes (a drawn table, the card art, a camera that is
nudged, turned, zoomed, tilted or knocked, a passing hand) and replays each twice, without and with
motion compensation (settings.MOTION_COMPENSATION), against the true camera. Columns: the scene
scores above, the registration's error against the true camera (mean, worst, and mean over the last second
for drift, pixels, over a 5x5 grid of the frame), seconds to recover once the camera stops, frames held,
mean inliers, the models chosen, and ms per frame for registration.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

import settings
from cardReader.calibrationTemplate import CalibrationSession
from cardReader.cardGeometry import CardPose, CardProfile
from cardReader.cards import Detection
from cardReader.detectionLog import (
    RecordedFrame,
    Recording,
    TracedBox,
    TracedCard,
    TracedFrame,
    read_recording,
    trace_from_dict,
    write_recording,
)
from cardReader.hud import Hud
from cardReader.profiling import peak_memory_mb
from cardReader.reader import LOG_HEADER, Reader
from cardReader.scenarios import FPS, HEIGHT, SCENARIOS, WIDTH, Score, score_run
from cardReader.sceneVideo import MOTION_SCENES, MotionScene, render, true_registration
from cardReader.seats import SeatLayout
from cardReader.tracker import ABLATIONS, CardTracker, TrackerConfig

SKIPPED_KEYS = set(map(ord, "qcCsS"))  # quit, camera, and save-frame keys: no tracking change
REPLAYED_ACTIONS = ("merge", "split_seat", "join_seat", "double_hand", "cycle_decks", "set_decks", "zone_mouse")
COPY_TRUTH_OFFSET = 1000  # a box copied by --copy is truth id + this: a physical card of its own
MAX_DECKS_SCORED = 2
REPLAY_ABLATIONS = {  # --ablate switches applied here, through settings the tracker already has
    "geometry": "the span and box-size terms of corner pairing weigh 0 (the span gate stays)",
    "hysteresis": "no sustain band: boxes below the start confidence are not seen at all",
}
ABLATION_NAMES = sorted(ABLATIONS | REPLAY_ABLATIONS)
SUITE = {"clean": {}, "shuffle": {"shuffle": True}, "jitter": {"jitter": 0.1}, "drop": {"drop": 0.1},
         "heavy": {"shuffle": True, "jitter": 0.1, "drop": 0.2}}  # --suite: every scene under each, at SUITE_SEEDS
SUITE_SEEDS = (1, 2)
FAILURES = ("false_merges", "false_splits", "id_switches", "duplicate_counts", "missed_counts", "wrong_seats",
            "tag_errors")  # a scene run with any of these fails
SCORE_COLUMNS = ["scenario", "decks", "frames", "cards", "physical", "recall", "precision", "false_merges",
                 "false_splits", "id_switches", "duplicate_counts", "missed_counts", "wrong_seats",
                 "seat_changes", "tag_errors", "idf1", "fragments", "false_creations", "false_retirements",
                 "ownership_errors", "unobserved", "hota", "det_a", "ass_a", "occlusions", "recovered",
                 "bind_latency", "rebind_latency", "process_ms"]


@dataclass
class Perturbation:
    shuffle: bool = False
    jitter: float = 0.0       # standard deviation added to each box's confidence, clipped to 0..1
    drop: float = 0.0         # chance each box is missed
    copies: list[tuple[str, float, float]] = field(default_factory=list)  # (label, dx, dy) pixels
    angle_errors: list[float] = field(default_factory=list)  # radians: one is drawn and added to each box's angle
    skip: float = 0.0         # chance a whole frame is missing
    repeat: float = 0.0       # chance a frame is delivered twice, at the same time
    late: float = 0.0         # seconds: each frame arrives up to this late, so frames bunch up; times stay in order
    seek: tuple[float, float] | None = None  # (at, jump) seconds: playback jumps by jump at `at` (back if negative)
    speed: float = 1.0        # playback speed: every time is divided by it
    resets: list[tuple[float, str]] = field(default_factory=list)  # (seconds, "round" or "shoe"): R or Shift+R then

    def apply(self, frame: RecordedFrame, rng: random.Random) -> tuple[list[Detection], list[int | None]]:
        """The frame's boxes, and their truth ids (None without truth), changed as asked."""
        truth = frame.truth or [None] * len(frame.detections)
        pairs = list(zip(frame.detections, truth, strict=True))
        for label, dx, dy in self.copies:
            pairs += [(_moved(det, dx, dy), None if t is None else t + COPY_TRUTH_OFFSET)
                      for det, t in pairs if det.label == label]
        if self.drop:
            pairs = [pair for pair in pairs if rng.random() >= self.drop]
        if self.jitter:
            pairs = [(_with_conf(det, det.conf + rng.gauss(0, self.jitter)), t) for det, t in pairs]
        if self.angle_errors:   # their own stream, so the drops and noise match a run without angle errors
            errors = random.Random(frame.frame)
            pairs = [(_with_angle_error(det, errors.choice(self.angle_errors)), t) for det, t in pairs]
        if self.shuffle:
            rng.shuffle(pairs)
        return [det for det, _ in pairs], [t for _, t in pairs]

    def timeline(self, items: list, rng: random.Random) -> list:
        """The recording's items as delivered: a seek first (frames skipped forward, or played again back),
        then missing, repeated and late frames, the speed, and the resets as keys before the first frame
        at or after their time. Keys and actions stay after the frame they followed."""
        if self.seek:
            at, jump = self.seek
            start = next((i for i, item in enumerate(items) if isinstance(item, RecordedFrame) and item.time >= at),
                         len(items))
            resume = [item for item in items if isinstance(item, RecordedFrame) and item.time >= at + jump]
            if jump >= 0:
                items = items[:start] + [item for item in items[start:] if not isinstance(item, RecordedFrame)
                                         or item.time >= at + jump]
            else:
                replayed = [item for item in resume if item.time < at]
                items = items[:start] + replayed + items[start:]
        delivered, resets, last_time = [], sorted(self.resets), -math.inf
        for item in items:
            if not isinstance(item, RecordedFrame):
                delivered.append(item)
                continue
            while resets and resets[0][0] <= item.time:
                delivered.append(ord("r") if resets.pop(0)[1] == "round" else ord("R"))
            if self.skip and rng.random() < self.skip:
                continue
            time_ = item.time / self.speed
            if self.late:
                time_ = max(last_time, time_ + rng.uniform(0, self.late))
                last_time = time_
            frame = replace(item, time=time_)
            delivered.append(frame)
            if self.repeat and rng.random() < self.repeat:
                delivered.append(frame)
        return delivered


@dataclass
class ReplayResult:
    reader: Reader
    traces: list[TracedFrame]
    detect_ms: list[float]
    skipped: Counter
    motion: list = field(default_factory=list)   # per frame with motion on: (registration, MotionStats)


def replay(recording: Recording, decks: int | None = None, perturbation: Perturbation | None = None,
           seed: int = 0, log=None, profile: CardProfile | None = None, frames=None,
           motion: bool = False, ablate: frozenset[str] = frozenset()) -> ReplayResult:
    """Run a recording through a headless Reader. log: a csv.writer for the event rows, or None.
    profile: the deck profile (default: settings.card_profile()). The Reader's printed lines are swallowed.
    frames: a function giving each RecordedFrame's picture (default: black, as a recording holds no pictures).
    motion: run motion compensation on those pictures, keeping each frame's registration in the result.
    ablate: components switched off (ABLATION_NAMES). Frame faults draw from their own stream, so the
    boxes' perturbations match a run without them."""
    header = recording.header
    perturbation = perturbation or Perturbation()
    rng = random.Random(seed)
    first = recording.frames[0] if recording.frames else None
    width = first.width if first else header["width"]
    height = first.height if first else header["height"]
    config = ablated(TrackerConfig.from_settings(settings, width, profile or settings.card_profile()), ablate)
    tracker = CardTracker(config, decks=decks or header["decks"], start_confidence=header["conf"])
    layout = SeatLayout(len(header["seats"]) - 1, width, height, header["seats"])
    traces, detect_ms, skipped, motion_log = [], [], Counter(), []
    with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()):
        hud = Hud(start_confidence=header["conf"])
        reader = Reader(tracker, layout, hud, Path(scratch) / "seats.json", Path(scratch) / "frames", log=log,
                        rotation=header["rotation"], count_system=settings.COUNT_SYSTEM, motion=motion)
        blank = np.zeros((height, width, 3), np.uint8)
        for item in perturbation.timeline(recording.items, random.Random(f"timeline {seed}")):
            if not isinstance(item, RecordedFrame):
                _act(reader, item, blank, skipped)
                continue
            if blank.shape[:2] != (item.height, item.width):
                blank = np.zeros((item.height, item.width, 3), np.uint8)
            detections, truth = perturbation.apply(item, rng)
            if "hysteresis" in ablate:   # no sustain band: a box too weak to start a track is not seen at all
                kept = [i for i, det in enumerate(detections) if det.conf >= header["conf"]]
                detections, truth = [detections[i] for i in kept], [truth[i] for i in kept]
            picture = frames(item) if frames else blank
            start = time.perf_counter()
            events = reader.process(picture, detections, item.time)
            process_ms = 1000 * (time.perf_counter() - start)
            if reader.motion is not None:
                motion_log.append((reader.calibration.registration, replace(reader.motion.stats)))
            traces.append(_trace(item, reader, detections, truth, events, process_ms))
            if item.detect_ms is not None:
                detect_ms.append(item.detect_ms)
    return ReplayResult(reader, traces, detect_ms, skipped, motion_log)


def ablated(config: TrackerConfig, ablate: frozenset[str]) -> TrackerConfig:
    """The tracker config with the named components switched off: the tracker's own ABLATIONS, and
    geometry through the pairing weights. hysteresis acts on the boxes, in replay."""
    unknown = set(ablate) - set(ABLATION_NAMES)
    if unknown:
        raise ValueError(f"no ablation named {', '.join(sorted(unknown))}; choose from {', '.join(ABLATION_NAMES)}")
    weights = dict(config.association_weights)
    if "geometry" in ablate:
        weights.update(geometry=0.0, scale=0.0)
    return replace(config, ablate=frozenset(ablate) & set(ABLATIONS), association_weights=weights)


def _act(reader: Reader, item: int | dict, frame: np.ndarray, skipped: Counter):
    """Replay one key or page action, or count it as skipped."""
    if isinstance(item, int):
        if item in SKIPPED_KEYS:
            skipped[f"key {chr(item)}"] += 1
        else:
            reader.handle_key(item, frame)
        return
    name = item.get("action", "")
    if name not in REPLAYED_ACTIONS:
        skipped[name] += 1
    elif name == "merge":
        reader.merge_cards(item.get("from", ""), item.get("to", ""))
    elif name == "split_seat":
        reader.split_seat(item.get("seat", ""))
    elif name == "join_seat":
        reader.join_seat(item.get("seat", ""))
    elif name == "double_hand":
        reader.double_hand(item.get("seat", ""), item.get("part", ""))
    elif name == "cycle_decks":
        reader.cycle_decks()
    elif name == "set_decks":
        reader.set_decks(int(item["decks"]))
    else:
        from read import zone_mouse  # read.py's own check of a page's zone drag
        zone_mouse(reader, item)


def _trace(frame: RecordedFrame, reader: Reader, detections: list[Detection], truth: list[int | None],
           events, process_ms: float) -> TracedFrame:
    tracker = reader.tracker
    boxes = []
    for i, det in enumerate(detections):
        card = tracker.bound[i]
        boxes.append(TracedBox(i, det.label, round(det.conf, 4), tracker.matched[i],
                               None if card is None else card.order, None if card is None else card.instance,
                               truth[i]))
    cards = []
    for card in tracker.round:
        box = None if card.hidden else Hud._card_box(card, detections, tracker.bound)
        tag = next((i for i, det in enumerate(detections) if det.box is box), None)
        centre = None if card.centre is None else (round(card.centre[0], 1), round(card.centre[1], 1))
        virtual = [(round(seed.x, 1), round(seed.y, 1), round(seed.radius, 1)) for seed in tracker.virtual_seeds(card)]
        cards.append(TracedCard(card.order, card.instance, card.label, round(card.x, 1), round(card.y, 1), centre,
                                reader.table.seat_of(card), card.hidden, card.held, tag,
                                None if tag is None else truth[tag], virtual, tracker.state(card)))
    pairings = [f"{_vertex(a)} + {_vertex(b)}: weight {weight:.2f}, margin {margin:.2f}"
                for a, b, weight, margin in tracker.association]
    pairings += [f"track {track_id} waits: its pairing is in doubt" for track_id in sorted(tracker._delayed)]
    retired = [event.card.instance for event in events if event.kind == "removed"]
    return TracedFrame(frame.frame, frame.time, boxes, cards, [str(event).split("] ", 1)[1] for event in events],
                       round(process_ms, 3), pairings, retired)


def _vertex(vertex) -> str:
    kind, key = vertex
    return f"track {key}" if kind == "track" else f"card #{key.order}"


def _moved(det: Detection, dx: float, dy: float) -> Detection:
    x1, y1, x2, y2 = det.box
    return replace(det, cx=det.cx + dx, cy=det.cy + dy, box=(x1 + dx, y1 + dy, x2 + dx, y2 + dy))


def _with_angle_error(det: Detection, error: float) -> Detection:
    return det if det.angle is None else replace(det, angle=(det.angle + error) % (2 * math.pi))


def _with_conf(det: Detection, conf: float) -> Detection:
    return replace(det, conf=min(max(conf, 0.0), 1.0))


def parse_copy(text: str) -> tuple[str, float, float]:
    """'KH:400,0' -> ('KH', 400.0, 0.0)."""
    try:
        label, offset = text.split(":")
        dx, dy = (float(value) for value in offset.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--copy takes LABEL:DX,DY, such as KH:400,0, not {text!r}") from None
    return label, dx, dy


def parse_range(text: str) -> tuple[int, int]:
    """'120-180' -> (120, 180); '150' -> (150, 150)."""
    try:
        first, _, last = text.partition("-")
        return int(first), int(last or first)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--frames takes FIRST-LAST, such as 120-180, not {text!r}") from None


def parse_seek(text: str) -> tuple[float, float]:
    """'2:-1.5' -> (2.0, -1.5): at 2 s, jump 1.5 s back."""
    try:
        at, jump = (float(value) for value in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--seek takes AT:JUMP seconds, such as 2:-1.5, not {text!r}") from None
    return at, jump


def parse_reset(text: str) -> tuple[float, str]:
    """'2.5:round' -> (2.5, 'round'); the kind is round (R) or shoe (Shift+R)."""
    at, _, kind = text.partition(":")
    try:
        if kind not in ("round", "shoe"):
            raise ValueError
        return float(at), kind
    except ValueError:
        raise argparse.ArgumentTypeError(f"--reset takes SECONDS:round or SECONDS:shoe, not {text!r}") from None


def describe_frame(trace: TracedFrame) -> str:
    """One frame of the trace as lines of text, for --frames."""
    lines = [f"frame {trace.frame} at {trace.time:.2f} s, {trace.process_ms:.2f} ms"]
    for box in trace.boxes:
        truth = "" if box.truth is None else f" truth {box.truth}"
        card = "-" if box.card is None else f"#{box.card} (instance {box.instance})"
        lines.append(f"  box {box.index} {box.label} {box.conf:.2f} -> track {box.track} -> card {card}{truth}")
    for card in trace.cards:
        state = f" {card.state}" if card.state and card.state != "confirmed" else ""
        tag = "-" if card.tag_box is None else f"box {card.tag_box}"
        centre = "" if card.centre is None else f", centre ({card.centre[0]:.0f}, {card.centre[1]:.0f})"
        lines.append(f"  card #{card.order} (instance {card.instance}) {card.label} at ({card.x:.0f}, {card.y:.0f})"
                     f"{centre} seat {card.seat}{state}, tag on {tag}")
        lines += [f"    virtual seed at ({x:.0f}, {y:.0f}) within {r:.0f} px" for x, y, r in card.virtual_seeds]
    lines += [f"  pairing {pairing}" for pairing in trace.pairings]
    lines += [f"  event {event}" for event in trace.events]
    return "\n".join(lines)


def summary(result: ReplayResult) -> str:
    reader = result.reader
    events = Counter(event.split()[0] for trace in result.traces for event in trace.events)
    process = [trace.process_ms for trace in result.traces]
    lines = [f"frames {len(result.traces)}, decks {reader.decks}",
             "events " + (", ".join(f"{kind} {n}" for kind, n in sorted(events.items())) or "none"),
             f"counted {' '.join(reader.counted_cards()) or '-'}",
             "inventory " + ", ".join(f"{key} {value}" for key, value in reader.tracker.inventory().items()),
             f"running count {reader.count.running:+d}"]
    if process:
        p95 = statistics.quantiles(process, n=20)[-1] if len(process) > 1 else process[0]
        lines.append(f"process ms per frame: mean {statistics.fmean(process):.2f}, p95 {p95:.2f}")
    if result.detect_ms:
        lines.append(f"recorded detect ms per frame: mean {statistics.fmean(result.detect_ms):.1f}")
    memory = peak_memory_mb()
    if memory is not None:
        lines.append(f"peak memory {memory:.0f} MB")
    if result.skipped:
        lines.append("skipped " + ", ".join(f"{name} {n}" for name, n in sorted(result.skipped.items())))
    return "\n".join(lines)


def deck_counts(scenario) -> range:
    """The deck counts a scene is scored at: from its least up to MAX_DECKS_SCORED, or its least when more."""
    return range(scenario.min_decks, max(MAX_DECKS_SCORED, scenario.min_decks) + 1)


def run_scenarios(names: list[str] | None, decks: int | None, perturbation: Perturbation,
                  seed: int, angles: bool = False, ablate: frozenset[str] = frozenset()
                  ) -> list[tuple[Score, ReplayResult]]:
    """Replay and score each chosen scenario (all when names is empty) at each deck count it allows,
    or at `decks` alone. angles: every box carries its glyph's true directed angle (with any
    perturbation.angle_errors added). ablate: components switched off. Raises SystemExit for an unknown name."""
    unknown = set(names or []) - {scenario.name for scenario in SCENARIOS}
    if unknown:
        raise SystemExit(f"no scenario named {', '.join(sorted(unknown))}; "
                         f"choose from {', '.join(s.name for s in SCENARIOS)}")
    runs = []
    for scenario in SCENARIOS:
        if names and scenario.name not in names:
            continue
        if angles:
            scenario = replace(scenario, angles=True)
        for n in [decks] if decks else deck_counts(scenario):
            if n < scenario.min_decks:
                continue
            result = replay(scenario.recording(settings.CONFIDENCE), n, perturbation, seed,
                            profile=scenario.profile(), ablate=ablate)
            runs.append((score_run(scenario, n, result.traces, result.reader.counted_cards()), result))
    return runs


def run_suite(names: list[str] | None, base: Perturbation, angles: bool = False,
              ablate: frozenset[str] = frozenset()) -> dict:
    """Every chosen scene under each SUITE setting (on top of base's frame faults and angle errors) at
    SUITE_SEEDS. Returns runs, failing (runs with any FAILURES), totals per failure, mean IDF1, and the
    failing runs as scene/decks/setting/seed."""
    runs, failing, totals, idf1 = 0, [], Counter(), []
    for setting, changes in SUITE.items():
        for seed in SUITE_SEEDS:
            for score, _ in run_scenarios(names, None, replace(base, **changes), seed, angles, ablate):
                runs += 1
                found = {name: getattr(score, name) for name in FAILURES if getattr(score, name)}
                totals.update(found)
                idf1.append(score.idf1)
                if found:
                    failing.append(f"{score.scenario}/{score.decks}/{setting}/{seed}")
    return {"runs": runs, "failing": len(failing), "totals": {name: totals[name] for name in FAILURES},
            "idf1": round(statistics.fmean(idf1), 4) if idf1 else None, "failed": failing}


PHASES = (  # (label, merge commit, what it added); None is the working tree
    ("original", "c67e816", "Phase 00: the reader before the plan (replay and scenes added, tracking unchanged)"),
    ("identity", "c717e90", "Phase 01: physical identity fixes D1-D4"),
    ("geometry", "5595788", "Phase 02: deck profiles, pair validation"),
    ("statistics", "5d4bfb8", "Phase 03: robust spans, global corner matching"),
    ("temporal", "97b96bd", "Phase 04: motion filter, lifecycle, inventory"),
    ("calibration", "4608044", "Phase 05: table space, calibration template, motion compensation"),
    ("learned", "17feb1c", "Phase 06: learned orientation measured, not deployed"),
    ("final", None, "Phase 07: the code as it is now"),
)
PHASE_COLUMNS = ["phase", "commit", "runs", "failing", *FAILURES, "recall", "precision", "f1", "idf1", "hota",
                 "ms_mean", "ms_p95"]
PHASE_DRIVER = Path(__file__).resolve().parent / "cardReader" / "phaseReplay.py"


def perturbed(recording: Recording, perturbation: Perturbation, seed: int) -> Recording:
    """The recording as replay() with this perturbation and seed would deliver it: the same frames and boxes, drawn
    from the same streams, so replaying the result unperturbed gives the same run."""
    rng = random.Random(seed)
    items = []
    for item in perturbation.timeline(recording.items, random.Random(f"timeline {seed}")):
        if isinstance(item, RecordedFrame):
            detections, truth = perturbation.apply(item, rng)
            item = replace(item, detections=detections, truth=truth)
        items.append(item)
    return Recording(recording.header, items)


def _without_angles(recording: Recording) -> Recording:
    items = [replace(item, detections=[replace(det, angle=None, directed=False) for det in item.detections])
             if isinstance(item, RecordedFrame) else item for item in recording.items]
    return Recording(recording.header, items)


def export_phase_inputs(names: list[str] | None, directory: Path, live: list[Path]) -> list[dict]:
    """Write every chosen scene at each deck count under each SUITE setting and seed (perturbations applied), and
    each live recording at 1 and 2 decks, to directory with a manifest.json for cardReader/phaseReplay.py. A scene
    whose boxes carry glyph angles also gets a copy without them ("plain_file"), for phases before angles.
    Returns the manifest's runs."""
    directory.mkdir(parents=True, exist_ok=True)
    runs = []
    for scenario in SCENARIOS:
        if names and scenario.name not in names:
            continue
        recording = scenario.recording(settings.CONFIDENCE)
        for decks in deck_counts(scenario):
            for setting, changes in SUITE.items():
                for seed in SUITE_SEEDS:
                    name = f"{scenario.name}-{decks}-{setting}-{seed}.jsonl"
                    run = perturbed(recording, Perturbation(**changes), seed)
                    write_recording(directory / name, run)
                    runs.append({"file": name, "scene": scenario.name, "decks": decks, "setting": setting,
                                 "seed": seed, "span_per_index": scenario.profile().span_per_index})
                    if scenario.angles:   # phases before angles existed read the same boxes without them
                        runs[-1]["plain_file"] = f"plain-{name}"
                        write_recording(directory / runs[-1]["plain_file"], _without_angles(run))
    for path in live:
        for decks in (1, 2):
            name = f"live-{path.stem}-{decks}.jsonl"
            write_recording(directory / name, read_recording(path))
            runs.append({"file": name, "live": path.name, "decks": decks, "span_per_index": "settings"})
    (directory / "manifest.json").write_text(json.dumps({"runs": runs}))
    return runs


def run_phases(labels: list[str] | None, names: list[str] | None, live: list[Path], work: Path) -> list[dict]:
    """Replay the same exported inputs on each chosen phase's merge commit (PHASES; all when labels is empty), each
    in a temporary git worktree of its own code and settings, and score every phase with today's scorer.
    Returns one phase_summary per phase. Raises SystemExit for an unknown label."""
    unknown = set(labels or []) - {label for label, _, _ in PHASES}
    if unknown:
        raise SystemExit(f"no phase named {', '.join(sorted(unknown))}; choose from "
                         f"{', '.join(label for label, _, _ in PHASES)}")
    repository = PHASE_DRIVER.parent.parent
    runs = export_phase_inputs(names, work / "inputs", live)
    summaries = []
    for label, commit, _ in PHASES:
        if labels and label not in labels:
            continue
        tree = repository if commit is None else work / f"tree-{label}"
        if commit is not None:
            subprocess.run(["git", "worktree", "add", "--detach", str(tree), commit], cwd=repository, check=True,
                           capture_output=True)
        try:
            code = f"import runpy; runpy.run_path({str(PHASE_DRIVER)!r}, run_name='__main__')"
            subprocess.run([sys.executable, "-c", code, str(work / "inputs"), str(work / label)], cwd=tree,
                           check=True, stdout=subprocess.DEVNULL)
        finally:
            if commit is not None:
                subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=repository, check=True)
        summaries.append(phase_summary(label, commit or "working tree", runs, work / label))
    return summaries


def phase_summary(label: str, commit: str, runs: list[dict], outputs: Path) -> dict:
    """One phase's results: failing runs and FAILURES totals over every scene run; mean recall, precision, their F1,
    IDF1 and HOTA over the clean runs at the first seed (the --scenarios table); the reader's ms per frame over
    every frame; and each live recording's event counts per deck count ("live")."""
    by_name = {scenario.name: scenario for scenario in SCENARIOS}
    scores, process, live = [], [], {}
    for run in runs:
        with open(outputs / run["file"]) as file:
            counted = json.loads(next(file))["counted"]
            traces = [trace_from_dict(json.loads(line)) for line in file]
        process += [trace.process_ms for trace in traces]
        if "live" in run:
            events = Counter(event.split()[0] for trace in traces for event in trace.events)
            live[f"{run['live']} {run['decks']} deck"] = dict(sorted(events.items()))
            continue
        scores.append((run, score_run(by_name[run["scene"]], run["decks"], traces, counted)))
    failing = [score for _, score in scores if any(getattr(score, name) for name in FAILURES)]
    clean = [score for run, score in scores if run["setting"] == "clean" and run["seed"] == SUITE_SEEDS[0]]
    recall = statistics.fmean(score.recall for score in clean) if clean else 0.0
    precision = statistics.fmean(score.precision for score in clean) if clean else 0.0
    ordered = sorted(process)
    summary = {"phase": label, "commit": commit, "runs": len(scores), "failing": len(failing)}
    summary |= {name: sum(getattr(score, name) for _, score in scores) for name in FAILURES}
    summary |= {"recall": round(recall, 4), "precision": round(precision, 4),
                "f1": round(2 * recall * precision / (recall + precision), 4) if recall + precision else 0.0,
                "idf1": round(statistics.fmean(score.idf1 for _, score in scores), 4) if scores else None,
                "hota": round(statistics.fmean(score.hota for score in clean), 4) if clean else None,
                "ms_mean": round(statistics.fmean(ordered), 3) if ordered else None,
                "ms_p95": round(ordered[round(0.95 * (len(ordered) - 1))], 3) if ordered else None,
                "failed": sorted(f"{run['scene']}/{run['decks']}/{run['setting']}/{run['seed']}"
                                 for run, score in scores if score in failing),
                "live": live}
    return summary


MOTION_COLUMNS = ["scene", "compensated", "recall", "precision", "merges", "splits", "switches", "wrong_seats",
                  "seat_changes", "ownership_errors", "duplicates", "missed", "error_mean", "error_max", "error_last",
                  "recovery_s", "held", "inliers", "models", "motion_ms"]
RECOVERED_PX = 1.0   # a registration within this of the true camera has recovered (MOTION_COLUMNS recovery_s)


def run_motion_scenes(names: list[str] | None, seed: int = 0) -> list[list]:
    """Replay each chosen motion scene (all when names is empty) without and with motion compensation, and
    return one MOTION_COLUMNS row per run. Raises SystemExit for an unknown name."""
    unknown = set(names or []) - {scene.name for scene in MOTION_SCENES}
    if unknown:
        raise SystemExit(f"no motion scene named {', '.join(sorted(unknown))}; "
                         f"choose from {', '.join(scene.name for scene in MOTION_SCENES)}")
    rows = []
    for scene in MOTION_SCENES:
        if names and scene.name not in names:
            continue
        scenario = scene.scenario()
        recording = scenario.recording(settings.CONFIDENCE)
        for compensated in (False, True):
            rng = np.random.default_rng(seed)
            result = replay(recording, 1, profile=scenario.profile(), motion=compensated,
                            frames=lambda item, scene=scene, rng=rng: render(scene, item.time, rng))
            s = score_run(scenario, 1, result.traces, result.reader.counted_cards())
            row = [scene.name, compensated, round(s.recall, 2), round(s.precision, 2), s.false_merges,
                   s.false_splits, s.id_switches, s.wrong_seats, s.seat_changes, s.ownership_errors,
                   s.duplicate_counts, s.missed_counts]
            rows.append(row + _motion_figures(scene, recording, result))
    return rows


def write_motion_videos(names: list[str] | None, directory: Path, scale: float = 1.0, seed: int = 0) -> list[Path]:
    """Write each chosen motion scene (all when names is empty) as DIRECTORY/<name>.mp4 at the scenes' frame
    rate, each frame resized by scale (2: 3840x2160), for read.py --source ... --profile. Returns the paths."""
    import cv2
    directory.mkdir(parents=True, exist_ok=True)
    size = (round(WIDTH * scale), round(HEIGHT * scale))
    paths = []
    for scene in MOTION_SCENES:
        if names and scene.name not in names:
            continue
        rng = np.random.default_rng(seed)
        path = directory / f"{scene.name}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
        for number in range(round(scene.seconds * FPS)):
            image = render(scene, number / FPS, rng)
            writer.write(image if scale == 1 else cv2.resize(image, size, interpolation=cv2.INTER_LINEAR))
        writer.release()
        paths.append(path)
    return paths


def _motion_figures(scene: MotionScene, recording: Recording, result: ReplayResult) -> list:
    """Registration error against the true camera on a grid the fit never used (mean, worst, and mean over
    the last second, for drift), seconds from the camera coming to rest to the error staying under
    RECOVERED_PX, frames held, mean inliers, models, mean ms."""
    if not result.motion:
        return ["-"] * 8
    grid = [(x, y) for x in np.linspace(100, recording.frames[0].width - 100, 5)
            for y in np.linspace(100, recording.frames[0].height - 100, 5)]
    errors = []
    for item, (registration, _) in zip(recording.frames, result.motion, strict=True):
        truth = true_registration(scene, item.time)
        errors.append(max(float(np.hypot(*np.subtract(registration.forward(x, y), truth.forward(x, y))))
                          for x, y in grid))
    times = [item.time for item in recording.frames]
    last_second = [error for time_, error in zip(times, errors, strict=True) if time_ >= times[-1] - 1]
    stats = [s for _, s in result.motion]
    models = sorted({s.model for s in stats if s.model})
    return [round(statistics.mean(errors), 2), round(max(errors), 1), round(statistics.mean(last_second), 2),
            _recovery_seconds(scene, times, errors), sum(s.state == "held" for s in stats),
            round(statistics.mean(s.inliers for s in stats)), "+".join(models) or "-",
            round(statistics.mean(s.ms for s in stats), 1)]


def _recovery_seconds(scene: MotionScene, times: list[float], errors: list[float]) -> float | str:
    """Seconds from the frame the true camera stops moving to the first frame after which the error stays under
    RECOVERED_PX; 0 for a still camera, "-" when it never recovers."""
    cameras = [scene.camera(time_) for time_ in times]
    moving = [i for i in range(1, len(cameras)) if not np.allclose(cameras[i], cameras[i - 1])]
    rest = moving[-1] if moving else 0
    late = [i for i in range(rest, len(errors)) if errors[i] >= RECOVERED_PX]
    if not late:
        return 0.0
    if late[-1] == len(errors) - 1:
        return "-"
    return round(times[late[-1] + 1] - times[rest], 2)


CALIBRATION_COLUMNS = ["scene", "tool", "fits", "pairs", "error_mean_pct", "error_max_pct", "rms_px"]
BOX_NOISE_PX = 1.5     # --calibration: standard deviation of each box centre's error, as the detector's
CORNER_NOISE_PX = 3.0  # ... and of each Perspective corner placed by hand


def run_calibration_checks(names: list[str] | None, seed: int = 0) -> list[list]:
    """Calibrate on the first card of each chosen motion scene's last frame, two ways: the template dragged near
    it and snapped (a similarity), and its four Perspective corners placed by hand (a homography). Then measure
    the other cards' seeds in table units: every distance between two of them against the true distance, as a
    percentage. The fit never sees the other cards, so they are independent checks. Boxes carry BOX_NOISE_PX of
    noise and corners CORNER_NOISE_PX. rms_px is the template's own error on its two boxes."""
    rng = random.Random(seed)
    rows = []
    for scene in MOTION_SCENES:
        if names and scene.name not in names:
            continue
        scenario = scene.scenario()
        true = replace(scenario, camera=None).recording(settings.CONFIDENCE).frames[-1]
        camera = true_registration(scene, true.time)   # image -> reference; its inverse is the camera
        seen = []
        for det in true.detections:
            x, y = camera.inverse(det.cx, det.cy)
            seen.append(_moved(det, x + rng.gauss(0, BOX_NOISE_PX) - det.cx, y + rng.gauss(0, BOX_NOISE_PX) - det.cy))
        card = scenario.cards[0]
        first = [i for i, truth in enumerate(true.truth) if truth == card.id]
        (ax, ay), (bx, by) = [(seen[i].cx, seen[i].cy) for i in first]
        span = math.dist((ax, ay), (bx, by))
        reference_pose = CardPose(true.detections[first[0]].cx / 2 + true.detections[first[1]].cx / 2,
                                  true.detections[first[0]].cy / 2 + true.detections[first[1]].cy / 2,
                                  card.diag, math.radians(card.angle))
        corners = [camera.inverse(x, y) for x, y in reference_pose.outline(scenario.profile())]
        corners = [(x + rng.gauss(0, CORNER_NOISE_PX), y + rng.gauss(0, CORNER_NOISE_PX)) for x, y in corners]
        others = [i for i, truth in enumerate(true.truth) if truth != card.id]
        for tool in ("snap", "corners"):
            session = CalibrationSession(scenario.profile(), (WIDTH, HEIGHT), seen, span=span,
                                         pose=CardPose((ax + bx) / 2 + 12, (ay + by) / 2 - 9, 1.1 * span, 0.05))
            fits = session.snap().fits
            if tool == "corners":
                session.set_tool("perspective")
                fits = session.set_corners(corners)
            image_to_table, _, quality = session.result()
            errors = []
            for n, i in enumerate(others):
                for j in others[n + 1:]:
                    measured = math.dist(image_to_table.forward(seen[i].cx, seen[i].cy),
                                         image_to_table.forward(seen[j].cx, seen[j].cy))
                    truth = math.dist((true.detections[i].cx, true.detections[i].cy),
                                      (true.detections[j].cx, true.detections[j].cy)) / card.diag
                    errors.append(100 * abs(measured - truth) / truth)
            rows.append([scene.name, tool, fits, len(errors), round(statistics.mean(errors), 2),
                         round(max(errors), 2), quality["rms"]])
    return rows


ANGLE_SOURCES = ("none", "true", "learned")


def learned_angle_errors(method: str = "cnn") -> list[float]:
    """The learned orientation model's signed test errors in radians, from ORIENTATION_DIR/report.json."""
    report = settings.PROJECT_ROOT / settings.ORIENTATION_DIR / "report.json"
    if not report.exists():
        raise SystemExit(f"no {report}: run python train.py --orientation first")
    return json.loads(report.read_text())["signed_errors"][method]


def score_rows(scores: list[Score]) -> list[list]:
    rows = []
    for score in scores:
        values = asdict(score)
        rows.append([round(values[name], 3) if isinstance(values[name], float) else values[name]
                     for name in SCORE_COLUMNS])
    return rows


def print_table(rows: list[list], columns: list[str] = SCORE_COLUMNS):
    widths = [max(len(str(value)) for value in column) for column in zip(columns, *rows, strict=True)]
    for row in [columns, *rows]:
        print("  ".join(str(value).rjust(width) for value, width in zip(row, widths, strict=True)))


def main():
    ap = argparse.ArgumentParser(description="Rerun the reader on recorded detections, without YOLO.")
    ap.add_argument("recording", nargs="?", type=Path, help="JSONL written by read.py --record")
    ap.add_argument("--scenarios", action="store_true", help="replay and score the scripted scenarios instead")
    ap.add_argument("--phases", nargs="*", metavar="PHASE",
                    help="replay the same inputs on each phase's code (PHASES; all when none named) and score them "
                         "alike; a recording given is replayed too, at 1 and 2 decks")
    ap.add_argument("--suite", action="store_true",
                    help="every scene under each SUITE perturbation at seeds 1 and 2: failing runs and totals")
    ap.add_argument("--motion", action="store_true",
                    help="replay the synthetic moving-camera scenes, without and with motion compensation")
    ap.add_argument("--calibration", action="store_true",
                    help="snap the calibration template on one card of each motion scene and check it on the others")
    ap.add_argument("--video", type=Path, metavar="DIR",
                    help="with --motion: write each scene as DIR/<name>.mp4 instead of replaying it")
    ap.add_argument("--video-scale", type=float, default=1.0, help="with --video: resize frames (2 gives 3840x2160)")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="with --scenarios or --motion: just these scenes")
    ap.add_argument("--decks", type=int, choices=range(1, 4), help="decks in the shoe (default: as recorded)")
    ap.add_argument("--frames", type=parse_range, help="print the trace of these frames, such as 120-180")
    ap.add_argument("--trace", type=Path, help="write the trace of every frame to this JSONL file")
    ap.add_argument("--log", type=Path, help="write the event CSV (read.py --log format) to this file")
    ap.add_argument("--csv", type=Path, help="with --scenarios or --motion: write the score rows to this CSV file")
    ap.add_argument("--shuffle", action="store_true", help="put each frame's boxes in a random order")
    ap.add_argument("--jitter", type=float, default=0.0, help="add noise of this standard deviation to confidences")
    ap.add_argument("--drop", type=float, default=0.0, help="miss each box with this chance")
    ap.add_argument("--copy", type=parse_copy, action="append", default=[], metavar="LABEL:DX,DY",
                    help="also see every box of LABEL moved DX,DY pixels: a synthetic second copy")
    ap.add_argument("--skip-frames", type=float, default=0.0, help="miss each whole frame with this chance")
    ap.add_argument("--repeat-frames", type=float, default=0.0,
                    help="deliver each frame twice, at the same time, with this chance")
    ap.add_argument("--late", type=float, default=0.0, help="deliver each frame up to this many seconds late")
    ap.add_argument("--seek", type=parse_seek, metavar="AT:JUMP", help="jump playback JUMP seconds at AT (back if <0)")
    ap.add_argument("--speed", type=float, default=1.0, help="play back this many times as fast")
    ap.add_argument("--reset", type=parse_reset, action="append", default=[], metavar="SECONDS:round|shoe",
                    help="press R (round) or Shift+R (shoe) at this time")
    ap.add_argument("--ablate", nargs="+", choices=ABLATION_NAMES, default=[], metavar="NAME",
                    help=f"switch components off, each onto its fallback: {', '.join(ABLATION_NAMES)}")
    ap.add_argument("--seed", type=int, default=0, help="seed for the perturbations")
    ap.add_argument("--angles", choices=ANGLE_SOURCES, default="none",
                    help="with --scenarios: boxes carry no angle, the true one, or the true one plus an error drawn "
                         "from the learned model's measured test errors (train.py --orientation)")
    args = ap.parse_args()
    if args.speed <= 0:
        ap.error("--speed must be above 0")
    perturbation = Perturbation(args.shuffle, args.jitter, args.drop, args.copy,
                                learned_angle_errors() if args.angles == "learned" else [], args.skip_frames,
                                args.repeat_frames, args.late, args.seek, args.speed, args.reset)
    ablate = frozenset(args.ablate)

    if args.phases is not None:
        with tempfile.TemporaryDirectory() as work:
            summaries = run_phases(args.phases, args.only, [args.recording] if args.recording else [], Path(work))
        rows = [[phase[name] for name in PHASE_COLUMNS] for phase in summaries]
        print_table(rows, PHASE_COLUMNS)
        for phase in summaries:
            for run, events in phase["live"].items():
                print(f"{phase['phase']} {run}: " + ", ".join(f"{kind} {n}" for kind, n in events.items()))
        if args.csv:
            with open(args.csv, "w", newline="") as file:
                csv.writer(file).writerows([PHASE_COLUMNS, *rows])
            args.csv.with_suffix(".json").write_text(json.dumps(summaries, indent=1))
        return
    if args.suite:
        result = run_suite(args.only, perturbation, args.angles != "none", ablate)
        print(f"{result['runs']} runs, {result['failing']} failing, mean IDF1 {result['idf1']}")
        print(", ".join(f"{name} {n}" for name, n in result["totals"].items()))
        print("\n".join(f"  failing: {run}" for run in result["failed"]))
        return

    if args.calibration:
        rows = run_calibration_checks(args.only, args.seed)
        print_table(rows, CALIBRATION_COLUMNS)
        return
    if args.motion and args.video:
        for path in write_motion_videos(args.only, args.video, args.video_scale, args.seed):
            print(f"wrote {path}")
        return
    if args.motion:
        rows = run_motion_scenes(args.only, args.seed)
        print_table(rows, MOTION_COLUMNS)
        if args.csv:
            with open(args.csv, "w", newline="") as file:
                csv.writer(file).writerows([MOTION_COLUMNS, *rows])
        return
    if args.scenarios:
        runs = run_scenarios(args.only, args.decks, perturbation, args.seed, args.angles != "none", ablate)
        rows = score_rows([score for score, _ in runs])
        print_table(rows)
        for score, _ in runs:
            for note in score.notes:
                print(f"{score.scenario} ({score.decks} decks): {note}")
        if args.csv:
            with open(args.csv, "w", newline="") as file:
                csv.writer(file).writerows([SCORE_COLUMNS, *rows])
        if args.frames or args.trace:
            if len(runs) != 1:
                ap.error("--frames and --trace need one scenario run: --only NAME --decks N")
            show_traces(runs[0][1], args.frames, args.trace)
        return
    if args.recording is None:
        ap.error("give a recording, or --scenarios")
    try:
        recording = read_recording(args.recording)
    except (OSError, ValueError) as error:
        raise SystemExit(error) from None
    with contextlib.ExitStack() as files:
        log = None
        if args.log:
            log = csv.writer(files.enter_context(open(args.log, "w", newline="")))
            log.writerow(LOG_HEADER)
        result = replay(recording, args.decks, perturbation, args.seed, log, ablate=ablate)
    show_traces(result, args.frames, args.trace)
    print(summary(result))


def show_traces(result: ReplayResult, frames: tuple[int, int] | None, trace_path: Path | None):
    """Write every frame's trace to trace_path, and print the frames in the range, when given."""
    if trace_path:
        with open(trace_path, "w") as file:
            for trace in result.traces:
                file.write(json.dumps(asdict(trace), separators=(",", ":")) + "\n")
    if frames:
        first, last = frames
        for trace in result.traces:
            if first <= trace.frame <= last:
                print(describe_frame(trace))

if __name__ == "__main__":
    main()
