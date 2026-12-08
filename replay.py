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

--motion renders cardReader/sceneVideo.py's scenes (a drawn table, the card art, a camera that is
nudged, turned, zoomed, tilted or knocked, a passing hand) and replays each twice, without and with
motion compensation (settings.MOTION_COMPENSATION), against the true camera. Columns: the scene
scores above, the registration's error against the true camera (mean and worst, pixels, over a 5x5
grid of the frame), frames held, mean inliers, the models chosen, and ms per frame for registration.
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
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

import settings
from cardReader.cardGeometry import CardProfile
from cardReader.cards import Detection
from cardReader.detectionLog import RecordedFrame, Recording, TracedBox, TracedCard, TracedFrame, read_recording
from cardReader.hud import Hud
from cardReader.reader import LOG_HEADER, Reader
from cardReader.scenarios import SCENARIOS, Score, score_run
from cardReader.sceneVideo import MOTION_SCENES, MotionScene, render, true_registration
from cardReader.seats import SeatLayout
from cardReader.tracker import CardTracker, TrackerConfig

SKIPPED_KEYS = set(map(ord, "qcCsS"))  # quit, camera, and save-frame keys: no tracking change
REPLAYED_ACTIONS = ("merge", "split_seat", "join_seat", "double_hand", "cycle_decks", "set_decks", "zone_mouse")
COPY_TRUTH_OFFSET = 1000  # a box copied by --copy is truth id + this: a physical card of its own
MAX_DECKS_SCORED = 2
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


@dataclass
class ReplayResult:
    reader: Reader
    traces: list[TracedFrame]
    detect_ms: list[float]
    skipped: Counter
    motion: list = field(default_factory=list)   # per frame with motion on: (registration, MotionStats)


def replay(recording: Recording, decks: int | None = None, perturbation: Perturbation | None = None,
           seed: int = 0, log=None, profile: CardProfile | None = None, frames=None,
           motion: bool = False) -> ReplayResult:
    """Run a recording through a headless Reader. log: a csv.writer for the event rows, or None.
    profile: the deck profile (default: settings.card_profile()). The Reader's printed lines are swallowed.
    frames: a function giving each RecordedFrame's picture (default: black, as a recording holds no pictures).
    motion: run motion compensation on those pictures, keeping each frame's registration in the result."""
    header = recording.header
    perturbation = perturbation or Perturbation()
    rng = random.Random(seed)
    first = recording.frames[0] if recording.frames else None
    width = first.width if first else header["width"]
    height = first.height if first else header["height"]
    config = TrackerConfig.from_settings(settings, width, profile or settings.card_profile())
    tracker = CardTracker(config, decks=decks or header["decks"], start_confidence=header["conf"])
    layout = SeatLayout(len(header["seats"]) - 1, width, height, header["seats"])
    traces, detect_ms, skipped, motion_log = [], [], Counter(), []
    with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()):
        hud = Hud(start_confidence=header["conf"])
        reader = Reader(tracker, layout, hud, Path(scratch) / "seats.json", Path(scratch) / "frames", log=log,
                        rotation=header["rotation"], count_system=settings.COUNT_SYSTEM, motion=motion)
        blank = np.zeros((height, width, 3), np.uint8)
        for item in recording.items:
            if not isinstance(item, RecordedFrame):
                _act(reader, item, blank, skipped)
                continue
            if blank.shape[:2] != (item.height, item.width):
                blank = np.zeros((item.height, item.width, 3), np.uint8)
            detections, truth = perturbation.apply(item, rng)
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


def peak_memory_mb() -> float | None:
    """The process's peak resident memory in MB, or None where the resource module is missing (Windows)."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KiB on Linux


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


def run_scenarios(names: list[str] | None, decks: int | None, perturbation: Perturbation,
                  seed: int, angles: bool = False) -> list[tuple[Score, ReplayResult]]:
    """Replay and score each chosen scenario (all when names is empty) at each deck count it allows,
    or at `decks` alone. angles: every box carries its glyph's true directed angle (with any
    perturbation.angle_errors added). Raises SystemExit for an unknown name."""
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
        deck_counts = [decks] if decks else range(scenario.min_decks, max(MAX_DECKS_SCORED, scenario.min_decks) + 1)
        for n in deck_counts:
            if n < scenario.min_decks:
                continue
            result = replay(scenario.recording(settings.CONFIDENCE), n, perturbation, seed,
                            profile=scenario.profile())
            runs.append((score_run(scenario, n, result.traces, result.reader.counted_cards()), result))
    return runs


MOTION_COLUMNS = ["scene", "compensated", "recall", "precision", "merges", "splits", "switches", "wrong_seats",
                  "seat_changes", "ownership_errors", "duplicates", "missed", "error_mean", "error_max", "held",
                  "inliers", "models", "motion_ms"]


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


def _motion_figures(scene: MotionScene, recording: Recording, result: ReplayResult) -> list:
    """Registration error against the true camera (mean, worst), frames held, mean inliers, models, mean ms."""
    if not result.motion:
        return ["-"] * 6
    grid = [(x, y) for x in np.linspace(100, recording.frames[0].width - 100, 5)
            for y in np.linspace(100, recording.frames[0].height - 100, 5)]
    errors = []
    for item, (registration, _) in zip(recording.frames, result.motion, strict=True):
        truth = true_registration(scene, item.time)
        errors.append(max(float(np.hypot(*np.subtract(registration.forward(x, y), truth.forward(x, y))))
                          for x, y in grid))
    stats = [s for _, s in result.motion]
    models = sorted({s.model for s in stats if s.model})
    return [round(statistics.mean(errors), 2), round(max(errors), 1), sum(s.state == "held" for s in stats),
            round(statistics.mean(s.inliers for s in stats)), "+".join(models) or "-",
            round(statistics.mean(s.ms for s in stats), 1)]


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
    ap.add_argument("--motion", action="store_true",
                    help="replay the synthetic moving-camera scenes, without and with motion compensation")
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
    ap.add_argument("--seed", type=int, default=0, help="seed for the perturbations")
    ap.add_argument("--angles", choices=ANGLE_SOURCES, default="none",
                    help="with --scenarios: boxes carry no angle, the true one, or the true one plus an error drawn "
                         "from the learned model's measured test errors (train.py --orientation)")
    args = ap.parse_args()
    perturbation = Perturbation(args.shuffle, args.jitter, args.drop, args.copy,
                                learned_angle_errors() if args.angles == "learned" else [])

    if args.motion:
        rows = run_motion_scenes(args.only, args.seed)
        print_table(rows, MOTION_COLUMNS)
        if args.csv:
            with open(args.csv, "w", newline="") as file:
                csv.writer(file).writerows([MOTION_COLUMNS, *rows])
        return
    if args.scenarios:
        runs = run_scenarios(args.only, args.decks, perturbation, args.seed, angles=args.angles != "none")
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
        result = replay(recording, args.decks, perturbation, args.seed, log)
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
