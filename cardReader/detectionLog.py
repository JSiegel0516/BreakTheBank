"""Record every frame's detections to a file, and read them back for replay.py.

    python read.py --source clip.mp4 --record clip.jsonl   # writes the recording
    python replay.py clip.jsonl                             # reruns the tracker on it, no YOLO

A recording is JSONL: one JSON object per line, each with a "type".

    header   once, first: source, model, imgsz, conf, decks, width, height, rotation, and seats
             (each seat's polygon in pixels of the turned frame, dealer first), plus the
             tracker settings the run used (settings, for reference: replay.py uses settings.py)
    frame    one per frame the tracker processed: frame (the tracker's frame number), time (the
             tracker clock in seconds), width and height of the turned frame, detect_ms (None when the
             detections of an earlier frame were reused), and boxes, each [label, conf, x1, y1, x2, y2]
             in pixels, followed by [angle, directed] when the box carries a glyph angle (radians,
             Detection.angle). A scripted frame may also carry truth: the physical card id of each box.
    action   a key code or page action the reader acted on after the frame with that number

Boxes are kept exactly as the detector gave them, in its order, so a replay sees what the
live tracker saw.

TracedFrame, TracedBox, and TracedCard are what a replay reports per frame (replay.py --trace
writes them as JSONL): each box's track and card, and each card's seat and tag box.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from .cards import Detection

FORMAT_VERSION = 1
TRACKER_SETTINGS = ("CONFIRM_SECONDS", "CONFIRM_WINDOW_SECONDS", "CONFIRM_AGREEMENT", "CONFIRM_CONFIDENCE",
                    "STILL_DISTANCE", "DROP_SECONDS", "HIDDEN_SECONDS", "MATCH_DISTANCE", "SAME_CARD_DISTANCE",
                    "NMS_IOU", "LABEL_WINDOW_SECONDS", "ROUND_END_SECONDS", "COPY_HOLD_SECONDS",
                    "SUSTAIN_CONFIDENCE")


@dataclass
class RecordedFrame:
    frame: int
    time: float
    width: int
    height: int
    detections: list[Detection]
    detect_ms: float | None = None
    truth: list[int] | None = None  # scripted only: the physical card id of each detection


@dataclass
class TracedBox:
    """One detection followed through the reader: its track, the card the track is bound to, and truth."""
    index: int                 # position in the frame's detections
    label: str
    conf: float
    track: int                 # track id, 0 for a weak box paired with no track
    card: int | None           # placement number of the confirmed card, None while unconfirmed
    instance: int | None       # that card's instance id (Card.instance), never reused
    truth: int | None = None   # scripted only: the physical card id


@dataclass
class TracedCard:
    """One card of the round after a frame: where it is, its seat, and where its overlay tag sits."""
    order: int
    instance: int
    label: str
    x: float
    y: float
    centre: tuple[float, float] | None  # midpoint of its two corners, which places its seat
    seat: str | None
    hidden: bool
    held: bool
    tag_box: int | None        # index of the detection the overlay tag is drawn above, None when none
    tag_truth: int | None = None  # scripted only: the physical card id of that detection
    virtual_seeds: list[tuple[float, float, float]] = field(default_factory=list)  # (x, y, radius), predicted
    state: str = ""            # Card.state: confirmed, held, occluded, recovered


@dataclass
class TracedFrame:
    frame: int
    time: float
    boxes: list[TracedBox]
    cards: list[TracedCard]
    events: list[str]
    process_ms: float
    pairings: list[str] = field(default_factory=list)  # the corner matching's pairs, weights and margins
    retired: list[int] = field(default_factory=list)   # instances removed this frame (picked up)


def trace_from_dict(data: dict) -> TracedFrame:
    """A frame's trace read back from JSON (replay.py --trace, cardReader/phaseReplay.py), from today's code or an
    earlier phase's. Fields a phase did not trace yet take their defaults; a card's instance, traced from Phase 01
    on, is its placement number before that (unique within a round)."""
    boxes = [TracedBox(box["index"], box["label"], box["conf"], box["track"], box["card"],
                       box.get("instance", box["card"]), box.get("truth")) for box in data["boxes"]]
    cards = []
    for card in data["cards"]:
        centre = card.get("centre")
        cards.append(TracedCard(card["order"], card.get("instance", card["order"]), card["label"], card["x"],
                                card["y"], None if centre is None else tuple(centre), card["seat"], card["hidden"],
                                card["held"], card["tag_box"], card.get("tag_truth"),
                                [tuple(seed) for seed in card.get("virtual_seeds", [])], card.get("state", "")))
    return TracedFrame(data["frame"], data["time"], boxes, cards, data["events"], data["process_ms"],
                       data.get("pairings", []), data.get("retired", []))


@dataclass
class Recording:
    header: dict
    items: list[RecordedFrame | int | dict] = field(default_factory=list)  # frames, then the actions after each

    @property
    def frames(self) -> list[RecordedFrame]:
        return [item for item in self.items if isinstance(item, RecordedFrame)]


def make_header(source: str, model: str | None, imgsz: int, conf: float, decks: int, width: int, height: int,
                rotation: int, seats: list, settings_module=None, profile=None) -> dict:
    """The header line. seats: each seat's polygon as pixel corners, dealer first (SeatLayout.seats).
    profile: the deck profile the run used (cardGeometry.CardProfile), recorded by name and ratio."""
    tracker_settings = {}
    if settings_module is not None:
        tracker_settings = {name: getattr(settings_module, name) for name in TRACKER_SETTINGS}
    return {"type": "header", "version": FORMAT_VERSION, "source": str(source), "model": model, "imgsz": imgsz,
            "conf": conf, "decks": decks, "width": width, "height": height, "rotation": rotation,
            "seats": [[[round(float(x), 1), round(float(y), 1)] for x, y in polygon] for polygon in seats],
            "settings": tracker_settings,
            "profile": None if profile is None else {"name": profile.name, "span_per_index": profile.span_per_index}}


class DetectionRecorder:
    """Writes a recording line by line, flushing each, so a run that crashes keeps every frame before it."""

    def __init__(self, file: IO[str], header: dict):
        self.file = file
        self._write(header)

    def frame(self, frame: int, time: float, width: int, height: int, detections: list[Detection],
              detect_ms: float | None = None, truth: list[int] | None = None):
        line = {"type": "frame", "frame": frame, "time": round(time, 4), "width": width, "height": height,
                "detect_ms": None if detect_ms is None else round(detect_ms, 2),
                "boxes": [_box(det) for det in detections]}
        if truth is not None:
            line["truth"] = truth
        self._write(line)

    def action(self, frame: int, item: int | dict):
        self._write({"type": "action", "frame": frame, "item": item})

    def _write(self, line: dict):
        self.file.write(json.dumps(line, separators=(",", ":")) + "\n")
        self.file.flush()


def write_recording(path: str | Path, recording: Recording):
    """Save a recording made in memory, such as a scripted scenario, as a file replay.py reads."""
    with open(path, "w") as file:
        recorder = DetectionRecorder(file, recording.header)
        last_frame = 0
        for item in recording.items:
            if isinstance(item, RecordedFrame):
                recorder.frame(item.frame, item.time, item.width, item.height, item.detections, item.detect_ms,
                               item.truth)
                last_frame = item.frame
            else:
                recorder.action(last_frame, item)


def read_recording(path: str | Path) -> Recording:
    """Load a recording. Raises ValueError naming the line for a line that is not a recording line,
    or when the file does not start with a header."""
    lines = list(_lines(Path(path)))
    if not lines or lines[0][1].get("type") != "header":
        raise ValueError(f"{path}: the first line is not a recording header")
    recording = Recording(lines[0][1])
    for number, line in lines[1:]:
        kind = line.get("type")
        if kind == "frame":
            recording.items.append(_frame(line))
        elif kind == "action":
            recording.items.append(line["item"])
        else:
            raise ValueError(f"{path}:{number}: unknown line type {kind!r}")
    return recording


def _lines(path: Path) -> Iterator[tuple[int, dict]]:
    with open(path) as file:
        for number, text in enumerate(file, start=1):
            if not text.strip():
                continue
            try:
                yield number, json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: not JSON ({error.msg})") from None


def _box(det: Detection) -> list:
    x1, y1, x2, y2 = det.box
    box = [det.label, round(det.conf, 4), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
    return box if det.angle is None else [*box, round(det.angle, 4), det.directed]


def _frame(line: dict) -> RecordedFrame:
    detections = []
    for label, conf, x1, y1, x2, y2, *angle in line["boxes"]:
        detections.append(Detection(label, conf, (x1 + x2) / 2, (y1 + y2) / 2, (x1, y1, x2, y2),
                                    angle[0] if angle else None, bool(angle and angle[1])))
    return RecordedFrame(line["frame"], line["time"], line["width"], line["height"], detections,
                         line.get("detect_ms"), line.get("truth"))
