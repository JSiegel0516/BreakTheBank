"""The card reader. Point it at the table and it lists cards in the order they are placed.

    python read.py                                   # camera and model from settings.py; opens the page
    python read.py --source 1                        # another camera or a capture card
    python read.py --web-host 0.0.0.0                # a phone on the same network can open the page too
    python read.py --source round1.mp4 --log round1.csv --no-display   # headless: no page
    python read.py --source round1.mp4 --record round1.jsonl --no-display   # detections for replay.py
    python read.py --list-cameras                    # which number is which camera?
    python read.py --preprocess auto                 # contrast help for a dim or washed-out table
    python read.py --conf 0.7                        # only boxes scoring 0.7 or more start a track
    python read.py --device cpu                      # force the CPU (default: the Apple or NVIDIA GPU if present)
    python read.py --source clip.mp4 --no-display --profile profile.json   # time every stage of every frame

Per frame:  camera -> rotate -> preprocess -> detector -> tracker -> table (seats, hands, card count) -> overlay

Every event (placed, hidden, returned, removed, renamed, merged, duplicate, held, counted,
round over) is printed as it happens, and appended to --log as CSV if given. --record writes every frame's
detections and every key and page action taken to a JSONL file (cardReader/detectionLog.py), which
replay.py reruns without the model. Without a trained model it runs
in capture mode: it shows the live feed and lets you press 's' to save frames
for labelling.

The reader's screen is a browser page served on WEB_PORT in settings.py (cardReader/sidebar/),
opened in the default browser at start. It shows the video with its overlay (cardReader/hud.py)
beside the count, the Cards Left grid, every seat's hand with a tip (tips.py: the play the
unseen cards favour, or a bet tip on an empty seat) and a row of odds from the unseen cards
(blackjack.player_odds, dealer_final_odds), the SHOE section (how far the shoe has gone against
CUT_CARD from settings.py, how rich the cards left are in tens and aces, and the round and
hands played, from Reader.shoe_log), the keys, and the status. It updates as the reader runs.
--no-display serves no page and draws nothing, for logging a video file; stop a live source
with Ctrl+C.

Every key also has a button on the page, placed by what it changes: the Hands toolbar (players,
decks, round actions), the Stream bar and its View row (zones, turns, overlay toggles, preprocess,
raw frame, save frame), and Settings behind the gear (model, counting system, camera, quit);
Shift+1-5 has its buttons on the hands. A button does exactly what its key does and names the key
in its hover text. A key typed on the page, outside a text field or dropdown and without Cmd,
Ctrl, or Alt, is pressed too (page_key_code). ? opens the page's key sheet, and q asks before
quitting. Clicking a seat's name on the page renames it (up to 16 characters; empty restores P1
or DEALER). Names are saved in SEATS_FILE and shown
on the page and the video; the terminal and --log keep the seat ids. The model dropdown in
the page's Settings lists every models/<run>/weights/best.pt (provenance.available_models) and
its status line names the model running. Choosing one loads it in place of the
current model (the video pauses for the load), prints and flashes its name, and
keeps the tracker's cards; from capture mode it starts detection.

The video is sent as MJPEG (a JPEG per frame) and encoded only while a page has it open. Its
Full, Half, and Quarter buttons shrink what is sent (STREAM_SCALE in settings.py at start);
detection always sees the full frame. While zones are edited (E, or the page's pencil button),
dragging on the page's video edits them (zone_mouse, passed to the seats' ZoneEditor).

The page's Game bar scores a live game (cardReader/gameLog.py): Start game begins a new shoe of 1
or 2 decks, a click on a card the reader got wrong logs the mistake (game_action, mark_card), and
End game saves the summary as a PNG (cardReader/gameSummary.py) and a CSV in GAMES_DIR.

The count starts in COUNT_SYSTEM from settings.py (Hi-Lo, Hi-Opt II, or Uston APC).
The counting-system buttons in the page's Settings switch it and recount the cards already
seen this shoe. The page, the terminal, and --log's
running_count column all follow it; there is no key for it.
The shoe holds DECKS decks from settings.py (1 to 3): each card may be counted
once per deck before another read of it is reported as a duplicate. The Decks buttons on
the page's Hands panel set 1, 2, or 3 (set_decks) and recount the cards already seen; there
is no key for it.

A player holding a pair can split it: the split button on the page's hand, or
Shift+1-5 for P1-P5. The seat then shows two hands, its name followed
by 1 and 2, each with its own total and tip; a later card joins the hand whose
first card lies nearest. The join button, or the same key again, makes one hand.
r, x, Shift+R, a player count change, and the end of a round clear every split.
The terminal and --log keep the seat id. A Double toggle on a hand of two or three
cards marks it doubled for the shoe log's results (Reader.double_hand); it has no
key. Each seat's name carries a chip with its results this shoe (wins-pushes-losses
and net units on a flat bet), from Reader.shoe_log, and the SHOE section says how often
the tips were followed and what following or ignoring them earned. A page reports
each tip once it has drawn it (the tips_shown action, note_shown_tips), and the hands'
next moves are scored against those (Reader.note_tips). Headless, no tip is shown and
no move is scored, nor is a hand whose cards never had a tip drawn; a tip drawn before
the page closed still scores the hand holding its cards.

Card tags on the video show only the card's name. Press n to add each card's
placement number in a yellow badge, and n again to hide it; the hands on the page
always show the numbers. Keys and buttons waiting together are pressed one per frame,
in order, so each gets the frame a turn before it left and each message reaches the page.

Keys: 1-5 number of players | Shift+1-5 split or join the pair of P1-P5 (! @ # $ % on a US layout)
      e edit zones by dragging on the video (e again saves them) | g show or hide the grey boxes
      n show or hide the placement numbers on the video tags
      r new round | x rescan this round (fix a misread) | Shift+R new shoe (count back to 0)
      u undo the card placed last | m merge one card into another: m 4 Enter 2 Enter folds #4 into #2
      s save frame to data/raw/frames
      c reconnect the camera | Shift+C next camera | p preprocess mode (off, gamma, clahe, auto)
      Shift+V show the raw camera frame or the preprocessed one
      < > turn the view a quarter turn anticlockwise or clockwise | q quit

The detector always gets the preprocessed frame (cardReader/preprocess.py); the
video shows it too unless Shift+V switches to the raw frame. s always saves the
raw frame.

Each camera frame is first turned by CAMERA_ROTATION in settings.py (0, 90, 180, or
270 degrees clockwise), for a camera mounted sideways or upside down. < and > turn
it live; the message names the CAMERA_ROTATION that keeps the new angle. Everything
after uses the turned frame: detection, zones, tags, and the frame s saves.

Each frame is passed to the tracker with its capture time (capture_time), so the
*_SECONDS settings in settings.py hold in real time at any frame rate. A video file's
frames are timed by their position in the file, so a replay times every card as the
live run did.

If a live camera sends no new frame for two seconds (a cable pulled, the phone
locked), the video says "no signal" over the last frame and the tracker waits: the
time without a signal is left off its clock. Press c to reopen the same source.

Shift+C (or Next in the page's Settings) switches to the next camera number that opens,
from 0 to MAX_CAMERA_INDEX in cardReader/camera.py, wrapping around; the camera buttons in
Settings switch to the number chosen. Each number tried that does not open pauses the
video for a moment. A switch starts a new round and keeps the count, as R does, and a new
frame size reloads the seat zones. The bottom bar names the source: "cam 1", "file", or
"stream". A video file has no other cameras to switch to.

The bottom bar shows the fps, the smoothed detect milliseconds, and the preprocess
mode with its milliseconds. On quit the average milliseconds per stage are printed: read (the newest
camera frame), preprocess, detect, draw (the overlay), and stream (shrinking and encoding the
page's video).

--profile FILE times every stage of every frame, PROFILE_STAGES: detect split into YOLO's preprocess,
inference and NMS (the GPU synchronised after each), the reader's registration, tracker and state
updates, the game log, and the page's snapshot, besides the stages above. Drawing and encoding run
every frame even with no page open, so they are measured. On quit it prints, and writes as JSON, each
stage's mean, median, p95, worst and share of the frame, with sustained fps, CPU use, peak memory and
the run's environment (cardReader/profiling.py). For example, on synthetic 4K video:

    python replay.py --motion --video clips --video-scale 2
    python read.py --source clips/bump.mp4 --no-display --profile profile.json

While editing zones (key E) the detector runs on one frame in EDIT_DETECT_EVERY and the
cards found are reused in between, so a drag follows the pointer even when detection is slow.
The frame after < or > is always detected, since reused cards would be in the old turn's
coordinates.

This file only owns the command line, the camera, and the page's server. What happens
per frame and per key is cardReader/reader.py; the overlay is cardReader/hud.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
import webbrowser
from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

import settings
from cardReader.blackjack import COUNT_SYSTEMS, MAX_DECKS
from cardReader.camera import MAX_CAMERA_INDEX, Camera, parse_source, rotate, snapshot_cameras
from cardReader.cardGeometry import CardPose
from cardReader.cards import Card
from cardReader.detectionLog import DetectionRecorder, make_header
from cardReader.gameLog import GameLog, parse_card_name, save_csv
from cardReader.gameSummary import render_png
from cardReader.hud import Hud
from cardReader.preprocess import MODES, PreprocessConfig, enhance
from cardReader.profiling import cpu_seconds, gpu_memory_mb, peak_memory_mb, run_environment, stage_statistics
from cardReader.provenance import available_models, live_model
from cardReader.reader import BACKSPACE_KEYS, ENTER_KEYS, ESCAPE_KEY, LOG_HEADER, Reader
from cardReader.resultsDashboard import render_results
from cardReader.seats import MAX_PLAYERS, SeatLayout
from cardReader.sidebar.server import STREAM_SCALES, SidebarServer
from cardReader.sidebar.snapshot import ACTION_KEYS, build_snapshot
from cardReader.table import OTHER
from cardReader.tracker import CardTracker, TrackerConfig

STAGES = ("read", "preprocess", "detect", "draw", "stream")  # the timed parts of one pass of the loop
# --profile's stages: STAGES with detect split into YOLO's own steps and the reader's, the game log, the
# page's snapshot, and the whole frame
PROFILE_STAGES = ("read", "preprocess", "detect", "yolo_preprocess", "yolo_inference", "yolo_nms", "registration",
                  "tracker", "state", "game", "draw", "stream", "snapshot", "frame")
EDIT_DETECT_EVERY = 3  # while editing zones, detect on one frame in this many and reuse its detections between
JPEG_QUALITY = 80      # the page's video, 0 to 100: lower sends less and blurs more
# the page's zone_mouse events on the video -> OpenCV's mouse events, which ZoneEditor.on_mouse takes
ZONE_EVENTS = {"down": cv2.EVENT_LBUTTONDOWN, "move": cv2.EVENT_MOUSEMOVE, "up": cv2.EVENT_LBUTTONUP,
               "right": cv2.EVENT_RBUTTONDOWN}
# the page's keys that type no character -> the key codes Reader.handle_key takes for them
PAGE_KEY_CODES = {"Enter": ENTER_KEYS[0], "Escape": ESCAPE_KEY, "Backspace": BACKSPACE_KEYS[0]}
GAME_ACTIONS = ("start_game", "end_game", "mark", "missed", "clear_mark", "undo_mark")  # the Game bar's (game_action)
MARK_KINDS = {"wrong": "wrong card", "double": "double count", "phantom": "not a card"}  # marks on a counted card
MAX_GAME_LABEL = 40  # characters in a game's lighting label


class StageTimer:
    """Milliseconds spent in each stage of the loop: smoothed like the fps for the bottom
    bar, and averaged over the whole run for the summary printed on quit. With keep_samples
    (--profile), every stage's every time is kept in samples, PROFILE_STAGES included."""

    def __init__(self, keep_samples: bool = False):
        self.smoothed = dict.fromkeys(STAGES, 0.0)
        self._total = dict.fromkeys(STAGES, 0.0)
        self._count = dict.fromkeys(STAGES, 0)
        self.samples: dict[str, list[float]] | None = {stage: [] for stage in PROFILE_STAGES} if keep_samples else None

    def add(self, stage: str, ms: float):
        if self.samples is not None:
            self.samples[stage].append(ms)
        if stage not in self.smoothed:
            return   # a profile-only stage
        self.smoothed[stage] = ms if self._count[stage] == 0 else 0.9 * self.smoothed[stage] + 0.1 * ms
        self._total[stage] += ms
        self._count[stage] += 1

    def lap(self, stage: str, since: float) -> float:
        """Record the time from `since` (a time.perf_counter() value) to now. Returns now."""
        now = time.perf_counter()
        self.add(stage, 1000 * (now - since))
        return now

    def averages(self) -> dict[str, float]:
        """Mean milliseconds per stage; 0 for a stage never timed."""
        return {stage: self._total[stage] / max(self._count[stage], 1) for stage in STAGES}

    def summary(self) -> str:
        return ", ".join(f"{stage} {ms:.1f} ms" for stage, ms in self.averages().items())


def profile_report(timer: StageTimer, wall_seconds: float, cpu: float | None, context: dict) -> dict:
    """read.py --profile's report: the run's context and environment, frames, sustained fps (frames over wall
    time), CPU use (CPU seconds over wall seconds: 100% is one core busy), peak memory, the Apple GPU's
    memory, and each stage's mean, median, p95, worst and share of the frame (profiling.stage_statistics)."""
    frames = len(timer.samples["frame"])
    return {**context, "environment": run_environment(), "frames": frames, "wall_seconds": round(wall_seconds, 2),
            "fps": round(frames / wall_seconds, 2) if wall_seconds else None,
            "cpu_percent": round(100 * cpu / wall_seconds) if cpu is not None and wall_seconds else None,
            "peak_memory_mb": round(peak_memory_mb() or 0), "gpu_memory_mb": gpu_memory_mb(),
            "stages": stage_statistics(timer.samples)}


def print_profile(report: dict):
    print(f"{report['frames']} frames in {report['wall_seconds']} s: {report['fps']} fps sustained, "
          f"CPU {report['cpu_percent']}%, peak memory {report['peak_memory_mb']} MB")
    print(f"{'stage':>16}  {'mean':>7}  {'median':>7}  {'p95':>7}  {'worst':>7}  {'share':>6}")
    for stage, figures in report["stages"].items():
        share = "" if figures["share"] is None else f"{100 * figures['share']:.0f}%"
        print(f"{stage:>16}  {figures['mean']:7.2f}  {figures['median']:7.2f}  {figures['p95']:7.2f}  "
              f"{figures['max']:7.2f}  {share:>6}")


def capture_time(cam: Camera) -> float:
    """When the frame cam.read() just returned was captured, in seconds, for the tracker's clock.

    A video file's frame is timed by its position in the file, so a replay times every card as
    the live run it recorded did, however fast it is processed. A live frame is timed by
    time.monotonic() as it is read."""
    if cam.is_file:
        return cam.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    return time.monotonic()


def list_cameras():
    """Print every camera number and show one window with a labelled snapshot from each."""
    found = snapshot_cameras()
    if not found:
        print("no cameras found (check System Settings > Privacy & Security > Camera)")
        return
    tiles = []
    for i, frame in found:
        if frame is None:
            print(f"--source {i}: opened but sent no picture (permission, or the device is asleep)")
            frame = np.zeros((360, 640, 3), np.uint8)
            note = "no picture"
        else:
            h, w = frame.shape[:2]
            # almost no edges: lens blocked, out of focus, or pointing at a plain wall or ceiling
            blank = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 20
            note = f"{w}x{h}" + ("  nearly blank: lens blocked or no detail in view" if blank else "")
            print(f"--source {i}: {note}")
        tile = cv2.resize(frame, (640, round(640 * frame.shape[0] / frame.shape[1])))
        cv2.rectangle(tile, (0, 0), (640, 44), (25, 25, 25), -1)
        cv2.putText(tile, f"--source {i}   {note}", (12, 31), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 220, 255), 2,
                    cv2.LINE_AA)
        tiles.append(tile)
    height = max(tile.shape[0] for tile in tiles)
    padded = [cv2.copyMakeBorder(tile, 0, height - tile.shape[0], 0, 0, cv2.BORDER_CONSTANT) for tile in tiles]
    sheet = np.hstack(padded)
    cv2.imshow("cameras (press any key to close)", sheet)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("then run: python read.py --source <number>   (or set CAMERA_SOURCE in settings.py)")


def reconnect(cam: Camera, hud: Hud, source):
    """Reopen the camera, e.g. after a cable or power interruption. Prints and flashes how it went."""
    print(f"reconnecting to source {source} ...")
    if cam.reopen():
        W, H = cam.size
        print(f"reconnected to source {source} at {W}x{H}")
        hud.flash("camera reconnected")
    else:
        print(f"could not reopen source {source}: check the cable or wake the phone, then press C again")
        hud.flash("reconnect failed: press C to try again", 2.5)


def _camera_switched(cam: Camera, reader: Reader):
    """After cam switched device: start a new round, keeping the count, and fit the seat zones and the
    tracker's distances to the new frame size if it changed. The cards in view are read afresh."""
    reader.new_round()
    W, H = cam.size
    width, height = (H, W) if reader.rotation % 2 else (W, H)
    layout = reader.layout
    if (layout.width, layout.height) != (width, height):
        saved = SeatLayout.load(reader.seats_file, width, height, layout.players)
        reader.set_layout(saved or SeatLayout(layout.players, width, height))
        kept = reader.tracker.cfg
        reader.tracker.cfg = replace(TrackerConfig.from_settings(settings, width),
                                     decks=kept.decks, start_confidence=kept.start_confidence)
    print(f"switched to camera {cam.source} at {W}x{H}")


def next_camera(cam: Camera, reader: Reader, hud: Hud) -> bool:
    """Switch to the next camera number after the current one that opens, wrapping from MAX_CAMERA_INDEX
    to 0 (Shift+C). Each number that fails to open pauses the loop while it is tried. Returns False, with
    a flash and the current camera kept, when no other camera opens or the source is a video file."""
    if cam.is_file:
        hud.flash("a video file has no other cameras", 2.5)
        return False
    current = cam.source if isinstance(cam.source, int) else -1
    for step in range(1, MAX_CAMERA_INDEX + 2):
        index = (current + step) % (MAX_CAMERA_INDEX + 1)
        if index != current and cam.switch(index):
            _camera_switched(cam, reader)
            return True
    print("no other camera found")
    hud.flash("no other camera found", 2.5)
    return False


def switch_camera(cam: Camera, reader: Reader, hud: Hud, requested: str) -> bool:
    """Switch to camera number `requested` (a camera button in the page's Settings, 0 to MAX_CAMERA_INDEX
    as text). Returns False, with a flash and the current camera kept, for a video file, a number out of
    range, or a camera that does not open. Choosing the current camera does nothing."""
    if cam.is_file:
        hud.flash("a video file has no other cameras", 2.5)
        return False
    if not requested.isdigit() or int(requested) > MAX_CAMERA_INDEX:
        hud.flash(f"no camera {requested!r}: choose 0 to {MAX_CAMERA_INDEX}", 2.5)
        return False
    index = int(requested)
    if index == cam.source:
        return False
    if not cam.switch(index):
        print(f"could not open camera {index}")
        hud.flash(f"camera {index} not found", 2.5)
        return False
    _camera_switched(cam, reader)
    return True


def camera_snapshot(cam: Camera) -> dict:
    """The camera buttons in the page's Settings: the current camera number (None for a video file or stream), the
    source's bottom-bar label, and every number that can be chosen."""
    current = cam.source if isinstance(cam.source, int) and not cam.is_file else None
    return {"current": current, "label": cam.label, "choices": list(range(MAX_CAMERA_INDEX + 1))}


class LiveDetector:
    """The detector read.py runs, and the models the page can switch it to.

    load: weights path (str) -> detector, built with the command line's size and device, keeping boxes
    down to SUSTAIN_CONFIDENCE (or --conf, if lower).
    models_dir: the folder whose runs can be chosen (MODELS_DIR); any other path is refused.
    detector, path: the model loaded at start-up and its weights, or None for capture mode."""

    def __init__(self, load, models_dir: Path, detector=None, path: str | None = None):
        self.load, self.models_dir = load, Path(models_dir)
        self.detector = detector
        self.weights = Path(path).resolve() if path else None
        self.choices = available_models(self.models_dir)  # (label, weights path), as the page lists them

    def switch(self, requested: str, hud: Hud) -> bool:
        """Load requested (a weights path relative to the project folder) in place of the current
        detector, then print and flash its name. The loop waits for the load, so the video pauses.
        The tracker is untouched, so the cards on the table keep their numbers; from capture mode
        detection starts. Returns False, with a message and the current detector kept, for a path
        outside models_dir, one that is not a run's weights/best.pt, or weights that fail to load.
        The list of models is read again either way, so a run trained since start-up appears."""
        self.choices = available_models(self.models_dir)
        weights = (settings.PROJECT_ROOT / requested).resolve()
        if not weights.is_relative_to(self.models_dir.resolve()):
            hud.flash(f"not a model in {settings.MODELS_DIR}/: {requested}", 2.5)
            return False
        labels = {path.resolve(): label for label, path in self.choices}
        if weights not in labels:
            hud.flash(f"no weights at {requested}", 2.5)
            return False
        label = labels[weights]
        print(f"loading model {label} ...")
        try:
            detector = self.load(str(weights))
        except Exception as error:  # a corrupt or incompatible .pt file must not stop a live session
            print(f"could not load {label}: {error}")
            hud.flash(f"could not load {label}: see the terminal", 2.5)
            return False
        self.detector, self.weights = detector, weights
        print(f"model {label} on {detector.device_used}")
        hud.flash(f"model: {label}", 2.5)
        return True

    def snapshot(self) -> dict:
        """The model dropdown in the page's Settings: the current weights path (None in capture mode) and every
        choice as {"path", "label"}. Paths are relative to the project folder where they can be."""
        return {"current": _project_path(self.weights) if self.weights else None,
                "choices": [{"path": _project_path(path), "label": label} for label, path in self.choices]}


class VideoStream:
    """The page's video: each drawn frame shrunk to the chosen STREAM_SCALES share of its size, as JPEG."""

    def __init__(self, scale: str):
        self.scale = scale
        self.size: list[int] | None = None  # [width, height] of the last frame encoded

    def encode(self, frame: np.ndarray) -> bytes:
        factor = STREAM_SCALES[self.scale]
        if factor != 1:
            frame = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        self.size = [frame.shape[1], frame.shape[0]]
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return jpeg.tobytes()

    def set_scale(self, requested: str):
        """Send later frames at the STREAM_SCALES size `requested`; an unknown one is printed and ignored."""
        if requested in STREAM_SCALES:
            self.scale = requested
        else:
            print(f"ignored unknown video size {requested!r}")

    def snapshot(self) -> dict:
        """The page's size buttons: the current scale, every choice, and the last frame's size."""
        return {"scale": self.scale, "choices": list(STREAM_SCALES), "size": self.size}


def page_key_code(key: str) -> int | None:
    """The key code Reader.handle_key takes for a key typed on the page, named by its KeyboardEvent.key:
    a printable ASCII character, or Enter, Escape, or Backspace. None for any other key."""
    if key in PAGE_KEY_CODES:
        return PAGE_KEY_CODES[key]
    if len(key) == 1 and " " <= key <= "~":
        return ord(key)
    return None


def zone_mouse(reader: Reader, action: dict[str, str]) -> bool:
    """Pass one mouse event on the page's video to the zone editor (Reader.edit_zone, which notes the
    hands a released drag or a right-click edit makes, though no detection frame follows).

    action: "event" (a ZONE_EVENTS name) and "x", "y", whole pixels of the turned frame, which may lie
    past its edge (the editor clamps a drag there). Returns False, after printing it, for a bad one."""
    event = ZONE_EVENTS.get(action.get("event", ""))
    try:
        x, y = int(action.get("x", "")), int(action.get("y", ""))
    except ValueError:
        event = None
    if event is None:
        print(f"ignored zone drag {action!r}")
        return False
    reader.edit_zone(event, x, y)
    return True


def calibrate(reader: Reader, action: dict[str, str]) -> bool:
    """Do one step of the calibration template, from the page's "calibrate" action and its "do": start,
    pose ("x", "y", "span", "rotation": the template in image pixels and radians), corners ("points": eight
    comma-separated numbers, the outline's corners clockwise from its top-left), tool ("tool", a
    calibrationTemplate.TOOLS name), snap, reset, last_good, cancel, or apply. Returns False, after
    printing it, for a bad one or a step with no calibration open."""
    step = action.get("do", "")
    if step == "start":
        reader.start_calibration()
        return True
    session = reader.calibrating
    if session is None:
        print(f"ignored calibration step {step!r}: not calibrating")
        return False
    try:
        if step == "pose":
            fields = (float(action.get(name, "")) for name in ("x", "y", "span", "rotation"))
            return session.move(CardPose(*fields))
        if step == "corners":
            values = [float(v) for v in action.get("points", "").split(",")]
            if len(values) != 8:
                raise ValueError("eight numbers")
            return session.set_corners(list(zip(values[::2], values[1::2], strict=True)))
    except ValueError:
        print(f"ignored calibration step {action!r}")
        return False
    steps = {"tool": lambda: session.set_tool(action.get("tool", "")), "snap": session.snap, "reset": session.reset,
             "last_good": reader.last_good_calibration, "cancel": reader.cancel_calibration,
             "apply": reader.apply_calibration}
    if step not in steps:
        print(f"ignored calibration step {step!r}")
        return False
    steps[step]()
    return True


def note_shown_tips(reader: Reader, text: str) -> bool:
    """Pass the tips a page drew to Reader.note_tips. text: the tips_shown action's "tips", a JSON list
    of [seat, part (1, 2, or null), play (a tips.Tip.play, or null for no tip), [card numbers]] per player
    hand with cards. Returns False, after printing it, for anything else, noting nothing."""
    try:
        entries = json.loads(text)
        if not isinstance(entries, list):
            raise TypeError
        shown = [(seat, part, play, [int(order) for order in orders]) for seat, part, play, orders in entries]
    except (ValueError, TypeError):
        shown = None
    if shown is None or not all(_is_shown_tip(seat, part, play) for seat, part, play, _ in shown):
        print(f"ignored tips {text!r}")
        return False
    reader.note_tips(shown)
    return True


def _is_shown_tip(seat, part, play) -> bool:
    return isinstance(seat, str) and part in (None, 1, 2) and (play is None or isinstance(play, str))


def _project_path(path: Path) -> str:
    """path relative to the project folder, with forward slashes, or in full if it lies outside it."""
    path = Path(path).resolve()
    root = settings.PROJECT_ROOT.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def model_name(models: LiveDetector) -> str:
    """The running model's name for a game summary: its Settings label, else its path, else capture mode."""
    snapshot = models.snapshot()
    labels = {choice["path"]: choice["label"] for choice in snapshot["choices"]}
    current = snapshot["current"]
    return labels.get(current, current) if current else "capture mode"


def round_cards(reader: Reader) -> list[tuple[Card, str]]:
    """This round's cards in placement order, each with the seat whose hand holds it (OTHER when loose)."""
    pairs = [(card, hand.seat) for hand in reader.table.hands(reader.tracker.round) for card in hand.cards]
    return sorted(pairs, key=lambda pair: pair[0].order)


def game_snapshot(game: GameLog, reader: Reader) -> dict | None:
    """The page's Game bar: None before the first game. Else whether a game runs, its decks, label,
    start (seconds since the epoch), tally, and marks ("current": in this round); while it runs, this
    round's cards with their seats and positions in this frame's pixels (to pick one on the video) and the
    frame size; after it ends, the saved summary's PNG address, project path, and accuracy, and the address
    of its results dashboard ("results": None for a summary saved without one)."""
    if not game.running and game.last_summary is None:
        return None
    summary = game.last_summary
    cards = []
    for card, seat in round_cards(reader) if game.running else []:
        x, y = reader.calibration.to_image(card.x, card.y)   # the tracker works in the reference view
        cards.append({"order": card.order, "label": card.label, "seat": seat, "x": round(x), "y": round(y)})
    return {
        "running": game.running,
        "decks": game.decks,
        "label": game.label,
        "started": game.started_wall,
        "tally": game.tally(),
        "marks": [{"id": mark.id, "kind": mark.kind, "read": mark.read, "true": mark.true, "order": mark.order,
                   "seat": mark.seat, "current": mark.round == game.round} for mark in game.marks],
        "cards": cards,
        "frame": [reader.layout.width, reader.layout.height],
        "summary": None if game.running or summary is None else
        {"png": f"/games/{summary['png']}", "path": summary["path"], "accuracy": summary["accuracy"],
         "results": f"/games/{summary['results_png']}" if summary.get("results_png") else None},
    }


def save_game(game: GameLog, reader: Reader, now: float) -> Path:
    """End the game and save its summary in GAMES_DIR as a PNG and a CSV, named by its start time and
    label (2026-12-03_214012_dim-lamp.png), and its results dashboard beside them (..._results.png:
    resultsDashboard.render_results, with every game saved in GAMES_DIR, this one included). The
    current shoe's rounds and counted cards are read from the reader as they stand, so a round closed,
    or a card undone, since the last frame the game observed is saved as it now is. Returns the
    summary PNG's path."""
    summary = game.end(now, rounds=reader.shoe_log.rounds, counted=reader.counted_cards())
    stem = time.strftime("%Y-%m-%d_%H%M%S", time.localtime(game.started_wall))
    slug = re.sub(r"[^A-Za-z0-9]+", "-", game.label).strip("-").lower()
    png = settings.PROJECT_ROOT / settings.GAMES_DIR / (f"{stem}_{slug}.png" if slug else f"{stem}.png")
    save_csv(summary, png.with_suffix(".csv"))
    render_png(summary, png)
    results = png.with_name(f"{png.stem}_results.png")
    render_results(summary, png.parent, results)
    summary["png"], summary["path"], summary["results_png"] = png.name, _project_path(png), results.name
    return png


def mark_card(game: GameLog, reader: Reader, action: dict[str, str], now: float) -> bool:
    """Log a mistake on a counted card: "kind" (a MARK_KINDS key), the card by "order" in this round
    (from the video or Hands; "card" then names it, to catch a card renamed since) or by "card" alone
    (a Cards Left tile: this round's latest card of that name, else one from an earlier round), and for
    a wrong card its real name in "name". The card must have been counted this game, and a 1-deck game
    takes no double count. Flashes what was logged, or why nothing was."""
    hud, kind = reader.hud, action.get("kind", "")
    if kind not in MARK_KINDS:
        hud.flash(f"no such mistake {kind!r}")
        return False
    if kind == "double" and game.decks == 1:   # one deck: the reader never counts a card name twice
        hud.flash("1 deck: no card is counted twice. Use N for an extra card.", 2.5)
        return False
    label, order, seat = action.get("card", ""), None, None
    cards = round_cards(reader)
    if action.get("order"):
        found = next(((card, seat) for card, seat in cards if str(card.order) == action["order"]), None)
        if found is None or (label and found[0].label != label):
            hud.flash("that card changed: click it again", 2.5)
            return False
        (card, seat), label = found, found[0].label
        order = card.order
    else:
        named = [(card, seat) for card, seat in cards if card.label == label]
        if named:
            order, seat = named[-1][0].order, named[-1][1]
    if label not in game.counted():
        hud.flash(f"no {label} was counted this game", 2.5)
        return False
    true = None
    if kind == "wrong":
        true = parse_card_name(action.get("name", ""))
        if true is None:
            hud.flash(f"{action.get('name', '')!r} is not a card name", 2.5)
            return False
        if true == label:
            hud.flash(f"{label} is the name it was read as", 2.5)
            return False
    try:
        game.add(kind, read=label, true=true, order=order, seat=None if seat == OTHER else seat, now=now)
    except ValueError as error:
        hud.flash(str(error), 2.5)
        return False
    where = f"#{order} {label}" if order is not None else label
    hud.flash(f"{where}: {MARK_KINDS[kind]}" + (f", really {true}" if true else ""))
    return True


def game_action(game: GameLog, reader: Reader, models: LiveDetector, action: dict[str, str]):
    """Do one of the Game bar's GAME_ACTIONS: start_game ("decks" 1 or 2, optional "label"; starts a new
    shoe), end_game (saves the summary, save_game, and turns off every Double mark), mark (mark_card),
    missed ("name" of a card never counted), clear_mark ("id"), and undo_mark. Anything but start_game
    needs a running game. A bad action flashes why and changes nothing."""
    name, hud, now = action["action"], reader.hud, time.monotonic()
    if name == "start_game":
        decks = action.get("decks", "")
        if decks not in ("1", "2"):
            hud.flash(f"a game is 1 or 2 decks, not {decks!r}", 2.5)
            return
        reader.new_shoe()
        reader.set_decks(int(decks))
        game.start(int(decks), action.get("label", "")[:MAX_GAME_LABEL], model_name(models), reader.preprocess,
                   reader.count_system, now, time.time())
        print(f"--- game started: {decks} deck{'s' if decks == '2' else ''} {game.label} ---")
        hud.flash(f"game started: {decks} deck{'s' if decks == '2' else ''}")
        return
    if not game.running:
        hud.flash("start a game first", 2.5)
        return
    if name == "end_game":
        reader.shoe_log.clear_doubled()   # the game is over: no hand on the table stays marked doubled
        png = save_game(game, reader, now)
        print(f"--- game saved: {_project_path(png)} and its .csv ---")
        hud.flash(f"game saved: {png.name}", 3.0)
    elif name == "mark":
        mark_card(game, reader, action, now)
    elif name == "missed":
        true = parse_card_name(action.get("name", ""))
        if true is None:
            hud.flash(f"{action.get('name', '')!r} is not a card name", 2.5)
            return
        game.add("missed", true=true, now=now)
        hud.flash(f"missed {true} logged")
    elif name == "clear_mark":
        cleared = action.get("id", "").isdigit() and game.clear(int(action["id"]))
        hud.flash("mark cleared" if cleared else "no such mark")
    elif name == "undo_mark":
        mark = game.undo()
        hud.flash(f"undid the {mark.kind} mark" if mark else "no mark to undo")


def page_keys(actions: list[dict[str, str]], reader: Reader, models: LiveDetector, cam: Camera,
              stream: VideoStream, game: GameLog, queued: int = 0,
              recorder: DetectionRecorder | None = None) -> list[int | dict[str, str]]:
    """The page's button actions and typed keys, in page order: the key codes to press one per frame,
    and the actions that must wait behind them.

    A button in ACTION_KEYS stands for its key, and key (with "key", a KeyboardEvent.key) presses that
    key (page_key_code); a key without a code is printed and skipped. Every other action presses no key
    (page_action) and is done straight away while no key waits, and the game then observes the reader
    (observe_now), as after a queued item. queued: keys and actions still waiting from earlier batches.
    An action behind a waiting key (one queued, or one earlier in this batch) is returned in its place in
    the list instead, to be done (do_pending) once everything before it is: so New round, Switch count,
    End game closes the round in the old system, then switches, then saves.
    recorder: an action done straight away is recorded to it (read.py --record)."""
    keys = []
    for action in actions:
        name = action["action"]
        if name in ACTION_KEYS and name != "merge":  # merge's button stands for M but is done as page_action
            keys.append(ACTION_KEYS[name])
        elif name == "key":
            code = page_key_code(action.get("key", ""))
            if code is None:
                print(f"ignored page key {action.get('key', '')!r}")
            else:
                keys.append(code)
        elif keys or queued:
            keys.append(action)
        else:
            if recorder:
                recorder.action(reader.tracker.frame, action)
            page_action(action, reader, models, cam, stream, game)
            observe_now(game, reader)
    return keys


def page_action(action: dict[str, str], reader: Reader, models: LiveDetector, cam: Camera, stream: VideoStream,
                game: GameLog):
    """Do one page action that presses no key: zone_mouse (see zone_mouse), merge (with "from" and "to",
    card numbers), rename_seat (with "seat" and "name"), split_seat and join_seat (with "seat"),
    double_hand (with "seat" and, on a split seat's line, "part"), tips_shown (with "tips", see note_shown_tips),
    switch_model (with "path"), switch_count (with "system", a COUNT_SYSTEMS id), switch_camera (with
    "index", a camera number), stream_scale (with "scale", a STREAM_SCALES name), cycle_decks, set_decks
    (with "decks", 1 to MAX_DECKS), calibrate (see calibrate), calibration_mode (with "mode", a
    cameraModel.CALIBRATION_MODES name), calibration_lock, calibration_reset, and the Game bar's
    GAME_ACTIONS (game_action). An unknown action name is printed and skipped."""
    name = action["action"]
    if name == "merge":  # its button stands for M, which as a key starts typing the numbers instead
        reader.merge_cards(action.get("from", ""), action.get("to", ""))
    elif name == "rename_seat":
        reader.rename_seat(action.get("seat", ""), action.get("name", ""))
    elif name == "split_seat":
        reader.split_seat(action.get("seat", ""))
    elif name == "join_seat":
        reader.join_seat(action.get("seat", ""))
    elif name == "double_hand":
        reader.double_hand(action.get("seat", ""), action.get("part", ""))
    elif name == "tips_shown":
        note_shown_tips(reader, action.get("tips", ""))
    elif name == "switch_model":
        models.switch(action.get("path", ""), reader.hud)
    elif name == "switch_count":
        reader.set_count_system(action.get("system", ""))
    elif name == "switch_camera":
        switch_camera(cam, reader, reader.hud, action.get("index", ""))
    elif name == "stream_scale":
        stream.set_scale(action.get("scale", ""))
    elif name == "zone_mouse":
        zone_mouse(reader, action)
    elif name == "calibrate":
        calibrate(reader, action)
    elif name == "calibration_mode":
        reader.set_calibration_mode(action.get("mode", ""))
    elif name == "calibration_lock":
        reader.toggle_calibration_lock()
    elif name == "calibration_reset":
        reader.reset_calibration()
    elif name == "cycle_decks":
        reader.cycle_decks()
    elif name == "set_decks":
        if action.get("decks", "") in [str(n) for n in range(1, MAX_DECKS + 1)]:
            reader.set_decks(int(action["decks"]))
        else:
            reader.hud.flash(f"decks are 1 to {MAX_DECKS}, not {action.get('decks', '')!r}", 2.5)
    elif name in GAME_ACTIONS:
        game_action(game, reader, models, action)
    else:
        print(f"ignored unknown page action {name!r}")


def do_pending(item: int | dict[str, str], reader: Reader, models: LiveDetector, cam: Camera, stream: VideoStream,
               game: GameLog, frame: np.ndarray, recorder: DetectionRecorder | None = None) -> bool:
    """Do one item page_keys queued: an action (page_action) or a key code (press_key, with frame).
    Returns False when the reader should quit. The game then observes the reader (observe_now).
    recorder: the item is recorded to it first (read.py --record)."""
    if recorder:
        recorder.action(reader.tracker.frame, item)
    if isinstance(item, dict):
        page_action(item, reader, models, cam, stream, game)
        going = True
    else:
        going = press_key(item, reader, cam, reader.hud, frame, game)
    observe_now(game, reader)
    return going


def next_pending(pending: deque[int | dict[str, str]]) -> list[int | dict[str, str]]:
    """Take from pending (oldest first) what the live loop does this frame: the oldest item, and when
    it is a zone drag event (zone_mouse), every zone drag event right behind it as well. A drag sends
    several moves a frame, so one per frame would leave it, and the release and any control behind it,
    further behind every frame. A key, or another action, still waits for the next frame."""
    def is_zone(item):
        return isinstance(item, dict) and item["action"] == "zone_mouse"

    taken = [pending.popleft()] if pending else []
    while taken and is_zone(taken[0]) and pending and is_zone(pending[0]):
        taken.append(pending.popleft())
    return taken


def observe_now(game: GameLog, reader: Reader):
    """Have the game observe the reader as a page key or action left it, with no frame (so no brightness
    sample): a round that New round or a camera switch opened counts now, for the next action to mark
    in, even with no frame between them (one batch, a recording's end, a lost signal), and the next
    frame sees the same round and counts it once."""
    game.observe(reader.counted_cards(), reader.tracker.round, None, time.monotonic(), rounds=reader.shoe_log.rounds)


def press_key(key: int, reader: Reader, cam: Camera, hud: Hud, frame: np.ndarray,
              game: GameLog | None = None) -> bool:
    """Act on one key code, typed on the page or from a page button. Returns False when the reader should quit.

    C reconnects a live camera and Shift+C switches to the next camera here, since read.py owns the
    camera; every other key goes to Reader.handle_key. Shift+R during a game keeps the shoe's
    counted cards and closed rounds in the game (GameLog.archive) before the new shoe clears them."""
    if key == ord("R") and game is not None:
        game.archive(reader.counted_cards(), rounds=reader.shoe_log.rounds)
    if key == ord("c") and not cam.is_file:
        reconnect(cam, hud, cam.source)
        return True
    if key == ord("C"):
        next_camera(cam, reader, hud)
        return True
    return reader.handle_key(key, frame)


def start_web(host: str, port: int, games_dir: Path | None = None) -> SidebarServer:
    """Start the page's server, print its address, and open it in the default browser.
    Exits with a message if the port is taken."""
    try:
        server = SidebarServer(host, port, games_dir)
    except OSError as error:
        raise SystemExit(f"could not serve the page on {host}:{port} ({error}): "
                         "set WEB_PORT in settings.py to a free port") from None
    print(f"dashboard at {server.url}")
    if host not in ("127.0.0.1", "localhost"):
        print(f"  from another device on this network: http://<this computer's address>:{port}/ "
              "(on macOS: ipconfig getifaddr en0)")
    webbrowser.open(server.url)
    return server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=settings.CAMERA_SOURCE, help="camera index, video file, or stream URL")
    ap.add_argument("--model", default=settings.MODEL_PATH,
                    help="trained .pt weights; capture mode if the file is missing")
    ap.add_argument("--imgsz", type=int, default=settings.INPUT_SIZE)
    ap.add_argument("--conf", type=float, default=settings.CONFIDENCE,
                    help="score a box needs to start a track (default: CONFIDENCE in settings.py); "
                         "weaker boxes down to SUSTAIN_CONFIDENCE only keep tracks seen")
    ap.add_argument("--device", default=None, help="mps, cuda, or cpu (default: mps, else cuda, else cpu)")
    ap.add_argument("--width", type=int, default=settings.CAMERA_WIDTH)
    ap.add_argument("--height", type=int, default=settings.CAMERA_HEIGHT)
    ap.add_argument("--players", type=int, default=None,
                    help=f"player seats, 1 to {MAX_PLAYERS} "
                         "(default: the count used last, else PLAYERS in settings.py)")
    ap.add_argument("--preprocess", choices=MODES, default=settings.PREPROCESS,
                    help="contrast help before detection (default: PREPROCESS in settings.py; key P cycles it)")
    ap.add_argument("--log", default=None, help="append every event to this CSV file")
    ap.add_argument("--record", default=None,
                    help="write every frame's detections and the keys acted on to this JSONL file, for replay.py")
    ap.add_argument("--no-display", action="store_true",
                    help="run headless: serve no page and draw nothing (for logging a video file)")
    ap.add_argument("--list-cameras", action="store_true", help="show a snapshot from every camera, then exit")
    ap.add_argument("--profile", default=None, metavar="FILE",
                    help="time every stage of every frame (drawing and encoding too, page or not) and write the "
                         "statistics to this JSON file on quit")
    ap.add_argument("--web-host", default="127.0.0.1",
                    help="address the page is served on; 0.0.0.0 lets other devices on the network open it")
    args = ap.parse_args()
    try:
        settings.validate(settings)
    except ValueError as error:
        raise SystemExit(error) from None
    if args.list_cameras:
        list_cameras()
        return

    def load(weights: str):
        from cardReader.detector import Detector  # slow import, only paid when a model is used
        return Detector(weights, args.imgsz, min(settings.SUSTAIN_CONFIDENCE, args.conf), args.device,
                        iou=settings.NMS_IOU)

    detector = None
    if Path(args.model).exists():
        detector = load(args.model)
        live = live_model(settings.PROJECT_ROOT / settings.LIVE_MODEL_DIR)
        is_live = Path(args.model).resolve() == (settings.PROJECT_ROOT / settings.MODEL_PATH).resolve()
        print(f"model {args.model} on {detector.device_used}" + (f" (live model: {live})" if live and is_live else ""))
    else:
        print(f"no model at {args.model}: running in capture mode (press s to save frames)")

    cam = Camera(parse_source(args.source), args.width, args.height)
    W, H = cam.size
    print(f"source {args.source} at {W}x{H}")
    rotation = settings.CAMERA_ROTATION // 90
    view_w, view_h = (H, W) if rotation % 2 else (W, H)  # the frame size after the starting turn

    seats_file = settings.PROJECT_ROOT / settings.SEATS_FILE
    layout = SeatLayout.load(seats_file, view_w, view_h, args.players)
    if layout is not None:
        print(f"loaded your saved {layout.players}-player zones from {settings.SEATS_FILE}")
    else:
        layout = SeatLayout(args.players or settings.PLAYERS, view_w, view_h)

    with ExitStack() as cleanup:  # closes the log file, if any, on the way out
        log = None
        if args.log:
            new_file = not Path(args.log).exists()
            log = csv.writer(cleanup.enter_context(open(args.log, "a", newline="")))
            if new_file:
                log.writerow(LOG_HEADER)

        config = TrackerConfig.from_settings(settings, view_w, settings.card_profile())
        tracker = CardTracker(config, decks=settings.DECKS, start_confidence=args.conf)
        recorder = None
        if args.record:
            header = make_header(args.source, args.model if detector else None, args.imgsz, args.conf, settings.DECKS,
                                 view_w, view_h, rotation, [seat.polygon for seat in layout.seats], settings,
                                 config.profile)
            recorder = DetectionRecorder(cleanup.enter_context(open(args.record, "w")), header)
        hud = Hud(start_confidence=args.conf)
        reader = Reader(tracker, layout, hud, seats_file, settings.PROJECT_ROOT / settings.FRAMES_DIR, log=log,
                        preprocess=args.preprocess, rotation=rotation, count_system=settings.COUNT_SYSTEM,
                        motion=settings.MOTION_COMPENSATION)
        preprocess_config = PreprocessConfig.from_settings(settings)
        models = LiveDetector(load, settings.PROJECT_ROOT / settings.MODELS_DIR, detector,
                              args.model if detector else None)
        del detector  # models owns it now, so switching away frees the start-up model's memory
        server = None if args.no_display else start_web(args.web_host, settings.WEB_PORT,
                                                        settings.PROJECT_ROOT / settings.GAMES_DIR)
        game = GameLog()
        if server:
            cleanup.callback(server.close)
        stream = VideoStream(settings.STREAM_SCALE)
        timer = StageTimer(keep_samples=args.profile is not None)
        profile_started, cpu_started = time.perf_counter(), cpu_seconds()
        t_last, fps = time.time(), 0.0
        signal_lost = False
        lost_at, offline_seconds = 0.0, 0.0  # time without a signal is kept off the tracker's clock
        dets, frames_processed = [], 0
        dets_rotation = reader.rotation  # the turn the cached dets were detected at
        pending_keys: deque[int | dict[str, str]] = deque()  # page keys and actions not done yet, oldest first
        last_raw = None  # the latest frame as the camera sent it, for keys still queued when a recording ends
        try:
            while True:
                frame_started = start = time.perf_counter()
                ok, frame = cam.read()
                captured = capture_time(cam)
                timer.lap("read", start)
                if not ok and cam.is_file:
                    # The recording ended: stop taking actions (the page gets 503 from now on) and take every
                    # one it got a 204 for, in one step, then finish it all in queue order before stopping.
                    # Each item gets the last frame at the turn it has then, so a second turn turns the
                    # turned view and S saves what the page shows.
                    last_actions = server.stop_actions() if server else []
                    if last_raw is not None:   # a recording with no frame at all just stops
                        pending_keys.extend(page_keys(last_actions, reader, models, cam, stream, game,
                                                      queued=len(pending_keys), recorder=recorder))
                        while pending_keys and do_pending(pending_keys.popleft(), reader, models, cam, stream, game,
                                                          rotate(last_raw, reader.rotation), recorder):
                            pass
                    break
                if not ok and not cam.stale:
                    time.sleep(0.01)  # a live source still starting up
                    continue
                if not ok:  # it never sent a frame: say so over black, at the size of the camera now in use
                    width, height = cam.size
                    frame = np.zeros((height, width, 3), np.uint8)
                last_raw = frame
                frame = rotate(frame, reader.rotation)

                # A stale camera repeats its last frame: nothing new to detect, so the tracker is left
                # alone, and its clock waits too, so no card times out over the gap.
                no_signal = cam.stale
                if no_signal and not signal_lost:
                    print(f"no signal from source {cam.source}: press C on the page to reconnect")
                    lost_at = captured
                elif signal_lost and not no_signal:
                    print(f"signal back from source {cam.source}")
                    offline_seconds += captured - lost_at
                signal_lost = no_signal

                start = time.perf_counter()
                enhanced = enhance(frame, reader.preprocess, preprocess_config)
                timer.lap("preprocess", start)
                if no_signal:
                    dets = []
                    time.sleep(0.01)
                else:
                    turned = dets_rotation != reader.rotation  # cached dets are in the old frame's coordinates
                    editing_skip = reader.editor.active and frames_processed % EDIT_DETECT_EVERY != 0
                    detect_ms = None
                    if models.detector and (turned or not editing_skip):
                        start = time.perf_counter()
                        if args.profile:
                            dets, yolo_ms = models.detector.profiled(enhanced)
                            for stage, ms in yolo_ms.items():
                                timer.add(stage, ms)
                        else:
                            dets = models.detector(enhanced)
                        dets_rotation = reader.rotation
                        detect_ms = 1000 * (timer.lap("detect", start) - start)
                    reader.process(frame, dets, captured - offline_seconds)
                    for stage, ms in reader.stage_ms.items():
                        timer.add(stage, ms)
                    if recorder:
                        recorder.frame(tracker.frame, captured - offline_seconds, frame.shape[1], frame.shape[0], dets,
                                       detect_ms)
                    start = time.perf_counter()
                    game.observe(reader.counted_cards(), reader.tracker.round, frame, time.monotonic(),
                                 rounds=reader.shoe_log.rounds)
                    timer.lap("game", start)
                    frames_processed += 1

                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
                t_last = now
                shown = enhanced if reader.show_enhanced else frame
                showing_raw = shown is not enhanced  # the video shows something other than what was detected
                drawn_dets = dets
                if reader.calibrating is not None:  # the video holds the frame calibration started on
                    if reader.calibrating.frame is None:
                        reader.calibrating.frame = shown.copy()
                    shown, drawn_dets = reader.calibrating.frame, reader.calibrating.detections
                if (server is not None and server.watching) or args.profile:   # --profile times them unwatched
                    start = time.perf_counter()
                    drawn = hud.draw(shown, drawn_dets, tracker.round, fps, reader.layout,
                                     bound=tracker.bound, capture_mode=models.detector is None,
                                     editor=reader.editor, stage_ms=timer.smoothed, no_signal=no_signal,
                                     preprocess=reader.preprocess, showing_raw=showing_raw,
                                     seat_names=reader.seat_names, camera=cam.label,
                                     to_image=reader.calibration.to_image if reader.calibration.registered else None)
                    start = timer.lap("draw", start)
                    encoded = stream.encode(drawn)
                    timer.lap("stream", start)
                    if server is not None:
                        server.publish_frame(encoded)
                if server or args.profile:
                    if no_signal and reader.editor.active:
                        reader.note_hands()   # process noted none: count the hands this snapshot shows mid-drag
                    start = time.perf_counter()
                    snapshot = build_snapshot(reader, fps=fps, stage_ms=timer.smoothed, no_signal=no_signal,
                                              capture_mode=models.detector is None, showing_raw=showing_raw,
                                              flash=hud.pop_flash(), model=models.snapshot(),
                                              camera=camera_snapshot(cam), stream=stream.snapshot(),
                                              cut_card=settings.CUT_CARD, game=game_snapshot(game, reader))
                    timer.lap("snapshot", start)
                if server:
                    server.publish(snapshot)
                    pending_keys.extend(page_keys(server.drain_actions(), reader, models, cam, stream, game,
                                                  queued=len(pending_keys), recorder=recorder))
                # One key per frame: the next one gets the frame a turn leaves behind, and each key's
                # message is published before the next key can replace it. The frame is turned but
                # not preprocessed, so S saves what the camera sent. An action behind a key waits its
                # turn; a run of zone drag events goes together (next_pending), so a drag keeps up.
                if not all(do_pending(item, reader, models, cam, stream, game, frame, recorder)
                           for item in next_pending(pending_keys)):
                    break
                timer.lap("frame", frame_started)
        finally:
            cam.release()
            if args.profile:
                cpu_now = cpu_seconds()
                context = {"source": str(args.source), "frame_size": list(cam.size),
                           "model": str(models.weights) if models.weights else None,
                           "device": getattr(models.detector, "device_used", None), "imgsz": args.imgsz,
                           "preprocess": reader.preprocess, "motion_compensation": settings.MOTION_COMPENSATION}
                report = profile_report(timer, time.perf_counter() - profile_started,
                                        None if cpu_started is None else cpu_now - cpu_started, context)
                Path(args.profile).write_text(json.dumps(report, indent=1))
                print_profile(report)
            count = reader.count
            print("counted this shoe:", " ".join(tracker.shoe_seen) or "-")
            print(f"{COUNT_SYSTEMS[count.system].name} running count {count.running:+d}, "
                  f"true count {count.true:+.1f}, {reader.cards_left_text()}")
            print(f"average time per frame: {timer.summary()}")


if __name__ == "__main__":
    main()
