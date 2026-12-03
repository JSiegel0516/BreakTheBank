"""The card reader. Point it at the table and it lists cards in the order they are placed.

    python read.py                                   # camera and model from settings.py
    python read.py --source 1                        # another camera or a capture card
    python read.py --source round1.mp4 --log round1.csv --no-display
    python read.py --list-cameras                    # which number is which camera?
    python read.py --preprocess auto                 # contrast help for a dim or washed-out table
    python read.py --conf 0.7                        # only boxes scoring 0.7 or more start a track
    python read.py --web                             # the sidebar moves to a browser page; open the printed URL
    python read.py --web --web-host 0.0.0.0          # ... which a phone on the same network can open too
    python read.py --no-display --web                # no window: the page shows the video, everything, and the buttons

Per frame:  camera -> rotate -> preprocess -> detector -> tracker -> table (seats, hands, card count) -> overlay

Every event (placed, hidden, returned, removed, renamed, merged, duplicate, held, counted,
round over) is printed as it happens, and appended to --log as CSV if given. Without a trained model it runs
in capture mode: it shows the live feed and lets you press 's' to save frames
for labelling.

Tabs at the top of the sidebar name the two views, CARDS LEFT and GAME, and
highlight the current one. It starts in the Cards Left view, a rank by suit grid
of the deck: a card counted this round is slashed (pending), one counted in an
earlier round is crossed off (locked), and a duplicate is ringed. Press v for
the Game view, each seat's hand.

With --web the window shows the video and the bottom bar only, and a page served
on WEB_PORT in settings.py (cardReader/sidebar/) shows the count, the Cards Left
grid, every seat's hand with a tip (tips.py: the play the unseen cards favour,
or a bet tip on an empty seat) and a row of odds from the
unseen cards (blackjack.player_odds, dealer_odds), the keys, and the status. It
updates as the reader runs. Most keys also have a button on the page (all but E, V,
L, and S; Shift+1-5 has its buttons on the hands), which does exactly what the key
does. Clicking a seat's name on the page renames it (up to 16 characters; empty
restores P1 or DEALER). Names are saved in SEATS_FILE and shown on the page and in
the window's Game view; the terminal and --log keep the seat ids. The page's model
dropdown lists every models/<run>/weights/best.pt (provenance.available_models) and
its status line names the model running. Choosing one loads it in place of the
current model (the video pauses for the load), prints and flashes its name, and
keeps the tracker's cards; from capture mode it starts detection.

The page also shows the video beside its sections, the same picture as the window's,
sent as MJPEG (a JPEG per frame) and encoded only while a page has it open. Its Full,
Half, and Quarter buttons shrink what is sent (STREAM_SCALE in settings.py at start);
detection always sees the full frame. While zones are edited (E, or the page's pencil button),
dragging on the page's video edits them as the mouse does in the window (zone_mouse). A key typed
on the page, outside a text field or
dropdown and without Cmd, Ctrl, or Alt, is pressed as in the window (page_key_code). K
stays the page's own key for folding its keys list, and q asks before quitting.

The count starts in COUNT_SYSTEM from settings.py (Hi-Lo, Hi-Opt II, or Uston APC).
The page's counting-system dropdown, beside the model dropdown, switches it and
recounts the cards already seen this shoe. The page, the window, the terminal,
and --log's running_count column all follow it; there is no key for it.
The shoe holds DECKS decks from settings.py (1 to 3): each card may be counted
once per deck before another read of it is reported as a duplicate. The page's
decks button, in the table row of the keys, cycles 1, 2, 3 and recounts the
cards already seen; there is no key for it.

A player holding a pair can split it: the split button on the page's hand, or
Shift+1-5 in the window for P1-P5. The seat then shows two hands, its name followed
by 1 and 2, each with its own total and tip; a later card joins the hand whose
first card lies nearest. The join button, or the same key again, makes one hand.
r, x, Shift+R, a player count change, and the end of a round clear every split.
The terminal and --log keep the seat id.

Card tags on the video show only the card's name. Press n to add each card's
placement number in a yellow badge, and n again to hide it; the hands on the page
and in the Game view always show the numbers. Keys and buttons waiting together
are pressed one per frame, in order, so each gets the frame a turn before it left and
each message reaches the page. With --no-display --web there is no window and the
page is the only way to drive the reader; its Q button quits.

Keys: 1-5 number of players | Shift+1-5 split or join the pair of P1-P5 (! @ # $ % on a US layout)
      e edit zones with the mouse (e again saves them)
      v Cards Left or Game view | l legend and key list | g show or hide the grey boxes
      n show or hide the placement numbers on the video tags
      r new round | x rescan this round (fix a misread) | Shift+R new shoe (count back to 0)
      u undo the card placed last | m merge one card into another: m 4 Enter 2 Enter folds #4 into #2
      s save frame to data/raw/frames
      c reconnect the camera | Shift+C next camera | p preprocess mode (off, gamma, clahe, auto)
      Shift+V show the raw camera frame or the preprocessed one
      < > turn the view a quarter turn anticlockwise or clockwise | q quit

The detector always gets the preprocessed frame (cardReader/preprocess.py); the
window shows it too unless Shift+V switches to the raw frame. s always saves the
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
locked), the window says "no signal" over the last frame and the tracker waits: the
time without a signal is left off its clock. Press c to reopen the same source.

Shift+C (or the page's next camera button) switches to the next camera number that opens,
from 0 to MAX_CAMERA_INDEX in cardReader/camera.py, wrapping around; the page's camera
dropdown switches to the number chosen. Each number tried that does not open pauses the
video for a moment. A switch starts a new round and keeps the count, as R does, and a new
frame size reloads the seat zones. The bottom bar names the source: "cam 1", "file", or
"stream". A video file has no other cameras to switch to.

The bottom bar shows the fps, the smoothed detect milliseconds, and the preprocess
mode with its milliseconds. On quit the average milliseconds per stage are printed: read (the newest
camera frame), preprocess, detect, draw (the overlay and the window), and stream (shrinking
and encoding the page's video).

While editing zones (key E) the detector runs on one frame in EDIT_DETECT_EVERY and the
cards found are reused in between, and each frame spends EDIT_MOUSE_MS handling the mouse
(counted in draw), so a drag starts where it was clicked even when detection is slow.
The frame after < or > is always detected, since reused cards would be in the old turn's
coordinates.

This file only owns the command line, the camera, and the window. What happens
per frame and per key is cardReader/reader.py; the overlay is cardReader/hud.py.
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

import settings
from cardReader.blackjack import COUNT_SYSTEMS
from cardReader.camera import MAX_CAMERA_INDEX, Camera, parse_source, rotate, snapshot_cameras
from cardReader.hud import DealtCards, Hud
from cardReader.preprocess import MODES, PreprocessConfig, enhance
from cardReader.provenance import available_models, live_model
from cardReader.reader import BACKSPACE_KEYS, ENTER_KEYS, ESCAPE_KEY, LOG_HEADER, Reader
from cardReader.seats import MAX_PLAYERS, SeatLayout
from cardReader.sidebar.server import STREAM_SCALES, SidebarServer
from cardReader.sidebar.snapshot import ACTION_KEYS, build_snapshot
from cardReader.tracker import CardTracker, TrackerConfig

WINDOW = "card reader"
STAGES = ("read", "preprocess", "detect", "draw", "stream")  # the timed parts of one pass of the loop
EDIT_DETECT_EVERY = 3  # while editing zones, detect on one frame in this many and reuse its detections between
EDIT_MOUSE_MS = 40     # while editing zones, time per frame spent handling mouse events
NO_KEY = 0xFF          # cv2.waitKey's -1 (no key pressed) after & 0xFF
JPEG_QUALITY = 80      # the page's video, 0 to 100: lower sends less and blurs more
# the page's zone_mouse events on the video -> the window's mouse events, for ZoneEditor.on_mouse
ZONE_EVENTS = {"down": cv2.EVENT_LBUTTONDOWN, "move": cv2.EVENT_MOUSEMOVE, "up": cv2.EVENT_LBUTTONUP,
               "right": cv2.EVENT_RBUTTONDOWN}
# the page's keys that type no character -> the window's code for them
PAGE_KEY_CODES = {"Enter": ENTER_KEYS[0], "Escape": ESCAPE_KEY, "Backspace": BACKSPACE_KEYS[0]}


def wait_key_draining_mouse(budget_ms: float) -> int:
    """Call cv2.waitKey(1) until budget_ms have passed or a key is pressed; returns that key, else -1.

    The macOS Cocoa backend handles one queued mouse event per waitKey call (each takes about
    12 ms) and reports the pointer where it is when the event is handled. With one call per slow
    frame, a click is handled after the pointer has left the handle, so the drag misses."""
    deadline = time.perf_counter() + budget_ms / 1000
    while True:
        key = cv2.waitKey(1)
        if key != -1 or time.perf_counter() >= deadline:
            return key


class StageTimer:
    """Milliseconds spent in each stage of the loop: smoothed like the fps for the bottom
    bar, and averaged over the whole run for the summary printed on quit."""

    def __init__(self):
        self.smoothed = dict.fromkeys(STAGES, 0.0)
        self._total = dict.fromkeys(STAGES, 0.0)
        self._count = dict.fromkeys(STAGES, 0)

    def add(self, stage: str, ms: float):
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
    """Switch to camera number `requested` (the page's camera dropdown, a number from 0 to MAX_CAMERA_INDEX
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
    """The page's camera dropdown: the current camera number (None for a video file or stream), the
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
        """The page's model dropdown: the current weights path (None in capture mode) and every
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
    """The window's key code for a key typed on the page, named by its KeyboardEvent.key: a printable
    ASCII character, or Enter, Escape, or Backspace. None for any other key."""
    if key in PAGE_KEY_CODES:
        return PAGE_KEY_CODES[key]
    if len(key) == 1 and " " <= key <= "~":
        return ord(key)
    return None


def zone_mouse(reader: Reader, action: dict[str, str]) -> bool:
    """Pass one mouse event on the page's video to the zone editor, as the window's mouse would.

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
    reader.editor.on_mouse(event, x, y)
    return True


def _project_path(path: Path) -> str:
    """path relative to the project folder, with forward slashes, or in full if it lies outside it."""
    path = Path(path).resolve()
    root = settings.PROJECT_ROOT.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def page_keys(actions: list[dict[str, str]], reader: Reader, models: LiveDetector, cam: Camera,
              stream: VideoStream) -> list[int]:
    """The key codes for the page's button actions and typed keys, in order, to be pressed one per frame.

    key (with "key", a KeyboardEvent.key) presses that key as the window would (page_key_code); a key
    the window has no code for is printed and skipped. zone_mouse (see zone_mouse), merge (with "from"
    and "to", card numbers), rename_seat (with "seat" and "name"), split_seat and join_seat (with
    "seat"), switch_model (with "path"), switch_count (with "system", a COUNT_SYSTEMS id), switch_camera
    (with "index", a camera number), stream_scale (with "scale", a STREAM_SCALES name), and cycle_decks
    are done straight away and press no key. An unknown action name is printed and skipped."""
    keys = []
    for action in actions:
        name = action["action"]
        if name == "merge":  # its button stands for M, which in the window starts typing the numbers instead
            reader.merge_cards(action.get("from", ""), action.get("to", ""))
        elif name in ACTION_KEYS:
            keys.append(ACTION_KEYS[name])
        elif name == "key":
            code = page_key_code(action.get("key", ""))
            if code is None:
                print(f"ignored page key {action.get('key', '')!r}")
            else:
                keys.append(code)
        elif name == "rename_seat":
            reader.rename_seat(action.get("seat", ""), action.get("name", ""))
        elif name == "split_seat":
            reader.split_seat(action.get("seat", ""))
        elif name == "join_seat":
            reader.join_seat(action.get("seat", ""))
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
        elif name == "cycle_decks":
            reader.cycle_decks()
        else:
            print(f"ignored unknown page action {name!r}")
    return keys


def press_key(key: int, reader: Reader, cam: Camera, hud: Hud, frame: np.ndarray) -> bool:
    """Act on one key code, from the window or a page button. Returns False when the reader should quit.

    C reconnects a live camera and Shift+C switches to the next camera here, since read.py owns the
    camera; every other key goes to Reader.handle_key."""
    if key == ord("c") and not cam.is_file:
        reconnect(cam, hud, cam.source)
        return True
    if key == ord("C"):
        next_camera(cam, reader, hud)
        return True
    return reader.handle_key(key, frame)


def start_web(host: str, port: int) -> SidebarServer:
    """Start the browser dashboard's server and print where to open it. Exits with a message if the port is taken."""
    try:
        server = SidebarServer(host, port)
    except OSError as error:
        raise SystemExit(f"could not serve the page on {host}:{port} ({error}): "
                         "set WEB_PORT in settings.py to a free port") from None
    print(f"dashboard at {server.url}")
    if host not in ("127.0.0.1", "localhost"):
        print(f"  from another device on this network: http://<this computer's address>:{port}/ "
              "(on macOS: ipconfig getifaddr en0)")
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
    ap.add_argument("--device", default=None, help="mps, cuda, or cpu (auto if omitted)")
    ap.add_argument("--width", type=int, default=settings.CAMERA_WIDTH)
    ap.add_argument("--height", type=int, default=settings.CAMERA_HEIGHT)
    ap.add_argument("--players", type=int, default=None,
                    help=f"player seats, 1 to {MAX_PLAYERS} "
                         "(default: the count used last, else PLAYERS in settings.py)")
    ap.add_argument("--preprocess", choices=MODES, default=settings.PREPROCESS,
                    help="contrast help before detection (default: PREPROCESS in settings.py; key P cycles it)")
    ap.add_argument("--log", default=None, help="append every event to this CSV file")
    ap.add_argument("--no-display", action="store_true",
                    help="run without the window; with --web the page's buttons drive the reader")
    ap.add_argument("--list-cameras", action="store_true", help="show a snapshot from every camera, then exit")
    ap.add_argument("--web", action="store_true",
                    help="show the sidebar on a browser page (port WEB_PORT in settings.py) instead of in the window")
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

        tracker = CardTracker(TrackerConfig.from_settings(settings, view_w), decks=settings.DECKS,
                              start_confidence=args.conf)
        hud = Hud(start_confidence=args.conf)
        reader = Reader(tracker, layout, hud, seats_file, settings.PROJECT_ROOT / settings.FRAMES_DIR, log=log,
                        preprocess=args.preprocess, rotation=rotation, count_system=settings.COUNT_SYSTEM)
        preprocess_config = PreprocessConfig.from_settings(settings)
        models = LiveDetector(load, settings.PROJECT_ROOT / settings.MODELS_DIR, detector,
                              args.model if detector else None)
        del detector  # models owns it now, so switching away frees the start-up model's memory
        server = start_web(args.web_host, settings.WEB_PORT) if args.web else None
        if server:
            cleanup.callback(server.close)
        if not args.no_display:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)  # resizable, so a 4K feed fits on a laptop screen
            cv2.setMouseCallback(WINDOW, reader.editor.on_mouse)
        stream = VideoStream(settings.STREAM_SCALE)
        timer = StageTimer()
        t_last, fps = time.time(), 0.0
        signal_lost = False
        lost_at, offline_seconds = 0.0, 0.0  # time without a signal is kept off the tracker's clock
        dets, frames_processed = [], 0
        dets_rotation = reader.rotation  # the turn the cached dets were detected at
        pending_keys: deque[int] = deque()  # window keys and page buttons not pressed yet, oldest first
        try:
            while True:
                start = time.perf_counter()
                ok, frame = cam.read()
                captured = capture_time(cam)
                timer.lap("read", start)
                if not ok and cam.is_file:
                    break
                if not ok and not cam.stale:
                    time.sleep(0.01)  # a live source still starting up
                    continue
                if not ok:  # it never sent a frame: say so over black, at the size of the camera now in use
                    width, height = cam.size
                    frame = np.zeros((height, width, 3), np.uint8)
                frame = rotate(frame, reader.rotation)

                # A stale camera repeats its last frame: nothing new to detect, so the tracker is left
                # alone, and its clock waits too, so no card times out over the gap.
                no_signal = cam.stale
                if no_signal and not signal_lost:
                    print(f"no signal from source {cam.source}: press C in the window to reconnect")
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
                    if models.detector and (turned or not editing_skip):
                        start = time.perf_counter()
                        dets = models.detector(enhanced)
                        dets_rotation = reader.rotation
                        timer.lap("detect", start)
                    reader.process(frame, dets, captured - offline_seconds)
                    frames_processed += 1

                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
                t_last = now
                shown = enhanced if reader.show_enhanced else frame
                showing_raw = shown is not enhanced  # the window shows something other than what was detected
                window_key = NO_KEY
                watching = server is not None and server.watching
                if not args.no_display or watching:
                    start = time.perf_counter()
                    drawn = hud.draw(shown, dets, tracker.round, fps, reader.layout, reader.count,
                                     bound=tracker.bound, capture_mode=models.detector is None,
                                     editor=reader.editor, dealt=DealtCards.from_tracker(tracker),
                                     stage_ms=timer.smoothed, no_signal=no_signal,
                                     preprocess=reader.preprocess, showing_raw=showing_raw,
                                     sidebar=server is None, seat_names=reader.seat_names,
                                     splits=reader.table.splits, camera=cam.label)
                    if not args.no_display:
                        cv2.imshow(WINDOW, drawn)
                        key = wait_key_draining_mouse(EDIT_MOUSE_MS) if reader.editor.active else cv2.waitKey(1)
                        window_key = key & 0xFF
                    timer.lap("draw", start)
                    if watching:
                        start = time.perf_counter()
                        server.publish_frame(stream.encode(drawn))
                        timer.lap("stream", start)
                if server:
                    server.publish(build_snapshot(reader, fps=fps, stage_ms=timer.smoothed, no_signal=no_signal,
                                                  capture_mode=models.detector is None, showing_raw=showing_raw,
                                                  flash=hud.pop_flash(), model=models.snapshot(),
                                                  camera=camera_snapshot(cam), stream=stream.snapshot()))
                    pending_keys.extend(page_keys(server.drain_actions(), reader, models, cam, stream))
                if window_key != NO_KEY:
                    pending_keys.append(window_key)
                # One key per frame: the next one gets the frame a turn leaves behind, and each key's
                # message is published before the next key can replace it. The frame is turned but
                # not preprocessed, so S saves what the camera sent.
                if pending_keys and not press_key(pending_keys.popleft(), reader, cam, hud, frame):
                    break
        finally:
            cam.release()
            cv2.destroyAllWindows()
            count = reader.count
            print("counted this shoe:", " ".join(tracker.shoe_seen) or "-")
            print(f"{COUNT_SYSTEMS[count.system].name} running count {count.running:+d}, "
                  f"true count {count.true:+.1f}, {reader.cards_left_text()}")
            print(f"average time per frame: {timer.summary()}")


if __name__ == "__main__":
    main()
