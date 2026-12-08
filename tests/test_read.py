import gc
import json
import sys
import time
import urllib.request
import weakref
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest

import read
from cardReader.cards import Detection
from cardReader.hud import Hud
from cardReader.shoeLog import ShoeLog
from cardReader.sidebar.server import SidebarServer
from cardReader.tracker import TrackerConfig
from read import STAGES, StageTimer, VideoStream, capture_time, page_key_code, reconnect

FRAME = 1 / TrackerConfig.nominal_fps  # one frame at the tracker's nominal rate


class FakeCamera:
    """A live camera number 0 sending flat frames of grey `level`. From read `stale_from` on it is stale
    until reopened. switch() opens only the numbers in `opens`, taking the size `sizes` gives (else its own)."""

    is_file, size, source = False, (640, 360), 0

    def __init__(self, level=0, stale_from=None, opens=(1, 2, 3), sizes=None):
        self.level, self.stale_from = level, stale_from
        self.reads, self.stale, self.reopened = 0, False, 0
        self.opens, self.sizes, self.tried = set(opens), sizes or {}, []

    def read(self):
        self.reads += 1
        self.stale = self.stale or self.reads == self.stale_from
        width, height = self.size
        return True, np.full((height, width, 3), self.level, np.uint8)

    def reopen(self):
        self.reopened += 1
        self.stale = False
        return True

    def switch(self, index):
        self.tried.append(index)
        if index not in self.opens:
            return False
        self.source, self.size = index, self.sizes.get(index, self.size)
        return True

    @property
    def label(self):
        return f"cam {self.source}"

    def release(self):
        pass


class KeyServer:
    """Stands in for SidebarServer: types one of `keys` on the page per frame (255: none), and records
    what read.py publishes. `watching`: a page has the video open, so every frame is drawn and encoded."""

    watching = True

    def __init__(self, keys, host, port):
        self.keys, self.host, self.port = iter(keys), host, port
        self.published, self.frames, self.closed = [], [], False
        self.url = f"http://{host}:{port}/"

    def publish(self, snapshot):
        self.published.append(snapshot)

    def publish_frame(self, jpeg):
        self.frames.append(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))

    def drain_actions(self):
        key = next(self.keys, None)
        assert key is not None, "the test ran out of keys before q"
        return [] if key == 255 else [{"action": "key", "key": chr(key)}]

    def close(self):
        self.closed = True


def run_reader(monkeypatch, tmp_path, cam, keys, detect, *args, make_detector=None, server=None):
    """Run read.main() on a fake camera and detector, typing one of `keys` on the page per frame.
    server: makes the page's server from (host, port); default a KeyServer typing `keys`. Servers
    made are in run_reader.servers. args: extra command-line arguments. Saved frames go to
    tmp_path / "frames". Every model load returns detect, unless make_detector is given: then each
    load calls make_detector(weights). The camera runs at the tracker's nominal rate: read n is
    captured at n * FRAME seconds. The browser is never opened; the addresses it would open are in
    run_reader.opened. Returns the arguments of every Detector built, in order: the positional ones,
    then a dict of the keywords."""
    monkeypatch.setattr(read, "Camera", lambda *a: cam)
    monkeypatch.setattr(read, "capture_time", lambda camera: camera.reads * FRAME)
    detect.device_used = "mps"
    built = []

    def build(weights, *a, **kw):
        built.append((weights, *a, kw))
        return make_detector(weights) if make_detector else detect

    detector = ModuleType("cardReader.detector")
    detector.Detector = build
    monkeypatch.setitem(sys.modules, "cardReader.detector", detector)
    monkeypatch.setattr(read, "live_model", lambda path: None)
    monkeypatch.setattr(read.SeatLayout, "load", staticmethod(lambda *a: None))
    monkeypatch.setattr(read.settings, "FRAMES_DIR", str(tmp_path / "frames"))
    run_reader.servers, run_reader.opened = [], []
    make_server = server or (lambda host, port: KeyServer(keys, host, port))
    monkeypatch.setattr(read, "SidebarServer", lambda host, port, games_dir=None:
                        run_reader.servers.append(make_server(host, port)) or run_reader.servers[-1])
    monkeypatch.setattr(read.webbrowser, "open", run_reader.opened.append)
    (tmp_path / "x.pt").touch()
    monkeypatch.setattr(sys, "argv", ["read.py", "--model", str(tmp_path / "x.pt"), "--players", "3", *args])
    read.main()
    return built


def test_record_writes_each_frame_and_key_and_replays_to_the_same_count(monkeypatch, tmp_path):
    from cardReader.detectionLog import read_recording
    from replay import replay

    def detect(frame):
        return [Detection("5C", 0.9, 100.0, 200.0, (90.0, 190.0, 110.0, 210.0))]

    keys = [255] * 10 + [ord("r"), 255, ord("q")]
    run_reader(monkeypatch, tmp_path, FakeCamera(), keys, detect, "--record", str(tmp_path / "run.jsonl"))
    recording = read_recording(tmp_path / "run.jsonl")
    assert (recording.header["width"], recording.header["height"], recording.header["decks"]) == (640, 360, 1)
    assert len(recording.header["seats"]) == 4  # the dealer and --players 3
    frames = recording.frames
    assert [frame.frame for frame in frames] == list(range(1, len(frames) + 1))
    assert all(frame.detections[0].label == "5C" and frame.detect_ms is not None for frame in frames)
    assert [item for item in recording.items if not hasattr(item, "frame")] == [ord("r"), ord("q")]
    assert replay(recording).reader.counted_cards() == ["5C"]


@pytest.mark.parametrize(("args", "start", "floor"), [((), 0.6, 0.4), (("--conf", "0.7"), 0.7, 0.4),
                                                      (("--conf", "0.3"), 0.3, 0.3)])
def test_the_detector_keeps_boxes_down_to_the_sustain_floor_and_only_conf_starts_a_track(monkeypatch, tmp_path,
                                                                                          args, start, floor):
    monkeypatch.setattr(read.settings, "CONFIDENCE", 0.6)
    monkeypatch.setattr(read.settings, "SUSTAIN_CONFIDENCE", 0.4)
    monkeypatch.setattr(read.settings, "NMS_IOU", 0.55)
    built = {}
    for cls in (read.CardTracker, read.Hud):
        init = cls.__init__

        def watched_init(self, *a, _init=init, **kw):
            _init(self, *a, **kw)
            built[type(self).__name__] = self

        monkeypatch.setattr(cls, "__init__", watched_init)
    detectors = run_reader(monkeypatch, tmp_path, FakeCamera(), [ord("q")], lambda frame: [], *args)

    assert [conf for _, _, conf, _, _ in detectors] == [floor]
    assert [kw["iou"] for *_, kw in detectors] == [0.55]          # NMS_IOU reaches the detector
    assert built["CardTracker"].cfg.start_confidence == start
    assert built["Hud"].start_confidence == start


def test_stale_camera_shows_no_signal_feeds_nothing_to_the_tracker_and_c_reconnects(monkeypatch, capsys, tmp_path):
    cam = FakeCamera(stale_from=5)
    seen = []                                               # (camera stale, "fed" to the tracker or no_signal drawn)
    process, draw = read.Reader.process, read.Hud.draw

    def watched_process(self, *args):
        seen.append((cam.stale, "fed"))
        return process(self, *args)

    def watched_draw(self, *args, **kw):
        seen.append((cam.stale, kw["no_signal"]))
        return draw(self, *args, **kw)

    monkeypatch.setattr(read.Reader, "process", watched_process)
    monkeypatch.setattr(read.Hud, "draw", watched_draw)
    keys = [255] * 6 + [ord("c")] + [255] * 3 + [ord("q")]
    run_reader(monkeypatch, tmp_path, cam, keys, lambda frame: [Detection("5H", 0.9, 100, 100)])

    assert cam.reopened == 1
    assert (True, "fed") not in seen                         # nothing from a stale frame reached the tracker
    assert [no_signal for stale, no_signal in seen if stale] == [True, True, True]   # reads 5 to 7, until C
    assert (False, "fed") in seen and (False, False) in seen
    out = capsys.readouterr().out
    assert f"model {tmp_path / 'x.pt'} on mps" in out
    assert "no signal from source" in out and "reconnected to source" in out
    assert "average time per frame: read" in out and "detect" in out


def test_each_frame_reaches_the_tracker_with_its_capture_time_less_the_time_without_signal(monkeypatch, tmp_path):
    cam = FakeCamera(stale_from=5)
    fed = []
    update = read.CardTracker.update

    def watched_update(self, detections, now=None):
        fed.append(now)
        return update(self, detections, now)

    monkeypatch.setattr(read.CardTracker, "update", watched_update)
    keys = [255] * 6 + [ord("c")] + [255] * 3 + [ord("q")]
    run_reader(monkeypatch, tmp_path, cam, keys, lambda frame: [])
    # reads 5 to 7 had no signal; reads 8 on are fed 3 frames earlier, so the tracker's clock waited
    assert fed == pytest.approx([n * FRAME for n in range(1, 9)])


def test_capture_time_is_a_video_files_position_or_the_monotonic_clock(monkeypatch):
    video = SimpleNamespace(is_file=True, cap=SimpleNamespace(get=lambda prop: {cv2.CAP_PROP_POS_MSEC: 2500.0}[prop]))
    assert capture_time(video) == 2.5                        # a replay is timed as the recording was
    monkeypatch.setattr(read.time, "monotonic", lambda: 42.0)
    assert capture_time(FakeCamera()) == 42.0


def test_detector_gets_the_preprocessed_frame_shift_v_shows_the_raw_one_and_s_saves_raw(monkeypatch, tmp_path):
    raw, brightened = 50, round(255 * (50 / 255) ** read.settings.PREPROCESS_BRIGHTEN_GAMMA)
    detected, drawn = [], []
    draw = read.Hud.draw

    def detect(frame):
        detected.append(int(frame[0, 0, 0]))
        return []

    def watched_draw(self, frame, *args, **kw):
        drawn.append((int(frame[0, 0, 0]), kw["preprocess"], kw["showing_raw"]))
        return draw(self, frame, *args, **kw)

    monkeypatch.setattr(read.Hud, "draw", watched_draw)
    keys = [255, ord("V"), 255, ord("s"), ord("q")]
    run_reader(monkeypatch, tmp_path, FakeCamera(level=raw), keys, detect, "--preprocess", "gamma")

    assert detected == [brightened] * 5
    assert drawn == [(brightened, "gamma", False)] * 2 + [(raw, "gamma", True)] * 3
    saved = list((tmp_path / "frames").glob("frame_*.jpg"))
    assert len(saved) == 1
    assert abs(int(cv2.imread(str(saved[0]))[0, 0, 0]) - raw) <= 2


def test_frames_are_turned_by_the_setting_and_the_keys_before_detection_and_s_saves_them_turned(monkeypatch,
                                                                                                  tmp_path):
    monkeypatch.setattr(read.settings, "CAMERA_ROTATION", 90)
    detected = []

    def detect(frame):
        detected.append(frame.shape[:2])
        return []

    keys = [ord("s"), ord(">"), 255, ord("q")]
    run_reader(monkeypatch, tmp_path, FakeCamera(), keys, detect)

    assert detected == [(640, 360)] * 2 + [(360, 640)] * 2  # 90 degrees from the setting, then 180 after >
    saved = list((tmp_path / "frames").glob("frame_*.jpg"))
    assert len(saved) == 1 and cv2.imread(str(saved[0])).shape[:2] == (640, 360)


def test_a_turn_while_editing_detects_on_the_next_frame_so_cards_keep_their_numbers(monkeypatch, tmp_path):
    cam = FakeCamera()
    detected, fed, events = [], [], []
    process = read.Reader.process

    def detect(frame):
        detected.append(cam.reads)
        upright = frame.shape[:2] == (360, 640)
        x, y = (100, 50) if upright else (359 - 50, 100)  # the same card, turned with the frame
        return [Detection("KH", 0.9, x, y)]

    def watched_process(self, frame, dets, now=None):
        fed.append((frame.shape[:2], [(det.cx, det.cy) for det in dets]))
        found = process(self, frame, dets, now)
        events.extend((cam.reads, event.kind, event.card.order) for event in found if event.card)
        return found

    monkeypatch.setattr(read.Reader, "process", watched_process)
    monkeypatch.setattr(read.settings, "SEATS_FILE", str(tmp_path / "seats.json"))
    # 7 frames to place the card, E after read 8 starts editing, > after read 10 (a detect frame) turns
    keys = [255] * 7 + [ord("e"), 255, ord(">")] + [255] * 6 + [ord("q")]
    run_reader(monkeypatch, tmp_path, cam, keys, detect)

    assert 11 in detected                                # the frame after the turn is detected, not skipped
    turned = [dets for shape, dets in fed[10:]]
    assert all(shape == (640, 360) for shape, _ in fed[10:]) and turned == [[(309, 100)]] * len(turned)
    assert [kind for _, kind, _ in events] == ["placed"]  # no hidden, returned, or second placed event
    assert events[0][2] == 1


def test_editing_detects_every_third_frame_and_reuses_the_cards(monkeypatch, tmp_path):
    cam = FakeCamera()
    detected, fed = [], []
    process = read.Reader.process

    def detect(frame):
        detected.append(cam.reads)
        return [Detection("5H", 0.9, 100, 100)]

    def watched_process(self, frame, dets, now=None):
        fed.append(len(dets))
        return process(self, frame, dets, now)

    monkeypatch.setattr(read.Reader, "process", watched_process)
    monkeypatch.setattr(read.settings, "SEATS_FILE", str(tmp_path / "seats.json"))
    keys = [255, ord("e")] + [255] * 5 + [ord("e"), 255, ord("q")]  # E after read 2 starts editing, after 8 ends it
    run_reader(monkeypatch, tmp_path, cam, keys, detect)

    assert detected == [1, 2, 4, 7, 9, 10]   # every frame, then one in three while editing, then every frame again
    assert fed == [1] * 10                  # frames without a detection pass reuse the last cards
    assert (tmp_path / "seats.json").exists()


def test_the_reader_serves_the_page_opens_it_and_publishes_every_frame(monkeypatch, capsys, tmp_path):
    keys = [255, ord("r"), 255, ord("q")]
    run_reader(monkeypatch, tmp_path, FakeCamera(), keys, lambda frame: [])

    (server,) = run_reader.servers
    url = f"http://127.0.0.1:{read.settings.WEB_PORT}/"
    assert (server.host, server.port, server.closed) == ("127.0.0.1", read.settings.WEB_PORT, True)
    assert f"dashboard at {url}" in capsys.readouterr().out
    assert run_reader.opened == [url]                         # opened in the default browser
    assert len(server.published) == len(server.frames) == 4  # a snapshot and a video frame per frame
    flashes = [snapshot["flash"] for snapshot in server.published]
    assert flashes == [None, None, {"text": "new round: numbering restarts at 1", "seconds": 1.5}, None]


class FileCamera(FakeCamera):
    """A video file of `frames` flat frames, after which read() fails."""

    is_file, source, label = True, "round1.mp4", "file"

    def __init__(self, frames):
        super().__init__()
        self.frames = frames

    def read(self):
        if self.reads >= self.frames:
            return False, None
        return super().read()


def test_no_display_runs_headless_with_no_page_and_nothing_drawn(monkeypatch, tmp_path):
    drawn = []
    monkeypatch.setattr(read.Hud, "draw", lambda *a, **kw: drawn.append(1))
    cam = FileCamera(5)
    detectors = run_reader(monkeypatch, tmp_path, cam, [], lambda frame: [], "--no-display")

    assert len(detectors) == 1 and cam.reads == 5          # every frame of the file, then the end stops it
    assert run_reader.servers == [] and run_reader.opened == [] and drawn == []


@pytest.mark.parametrize(("scale", "size"), [("full", (640, 360)), ("quarter", (160, 90)), ("half", (320, 180))])
def test_a_watched_page_gets_every_drawn_frame_at_the_stream_scale(monkeypatch, tmp_path, scale, size):
    drawn = []
    draw = read.Hud.draw

    def watched_draw(self, *args, **kw):
        drawn.append(draw(self, *args, **kw))
        return drawn[-1]

    monkeypatch.setattr(read.Hud, "draw", watched_draw)
    monkeypatch.setattr(read.settings, "STREAM_SCALE", scale)
    cam = FakeCamera(level=200)
    run_reader(monkeypatch, tmp_path, cam, [255, 255, ord("q")], lambda frame: [])

    (server,) = run_reader.servers
    assert len(server.frames) == len(drawn) == 3
    assert {frame.shape[1::-1] for frame in server.frames} == {size}
    assert {image.shape[1::-1] for image in drawn} == {(640, 360)}   # drawn at the frame's size, then shrunk
    assert abs(int(server.frames[0][10, 10, 0]) - int(drawn[0][10, 10, 0])) <= 3  # the drawn frame, as JPEG
    assert server.published[-1]["stream"] == {"scale": scale, "choices": ["full", "half", "quarter"],
                                              "size": list(size)}


def test_the_stream_shrinks_by_its_scale_and_ignores_an_unknown_one(capsys):
    stream = VideoStream("full")
    frame = np.full((360, 640, 3), 90, np.uint8)
    assert stream.snapshot() == {"scale": "full", "choices": ["full", "half", "quarter"], "size": None}
    stream.set_scale("half")
    stream.set_scale("huge")
    decoded = cv2.imdecode(np.frombuffer(stream.encode(frame), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (180, 320, 3) and stream.size == [320, 180]
    assert stream.scale == "half"
    assert "ignored unknown video size 'huge'" in capsys.readouterr().out


@pytest.mark.parametrize(("key", "code"), [("r", ord("r")), ("R", ord("R")), ("!", ord("!")), (" ", 32),
                                           ("<", ord("<")), ("Enter", 13), ("Escape", 27), ("Backspace", 8),
                                           ("ArrowUp", None), ("Shift", None), ("\u00e9", None), ("", None)])
def test_a_key_typed_on_the_page_gets_the_windows_code(key, code):
    assert page_key_code(key) == code


class RecordingServer(SidebarServer):
    """A real dashboard server that also keeps every snapshot read.py publishes."""

    def __init__(self, host, port):
        super().__init__(host, port)
        self.published = []

    def publish(self, snapshot):
        self.published.append(snapshot)
        super().publish(snapshot)


class PostingCamera(FakeCamera):
    """A live camera that presses page buttons: each action in posts[n] is POSTed to the dashboard
    just before read n, so several can wait for the reader at once. An action is a bare name or
    the whole body as a dict. With ends_after it is a recording instead, whose read ends_after
    is its last frame: every read after it fails, as at the end of a file."""

    def __init__(self, servers, posts, ends_after=None):
        super().__init__()
        self.servers, self.posts, self.ends_after = servers, posts, ends_after
        self.is_file = ends_after is not None

    def read(self):
        assert self.reads < 200, "the test never posted quit"
        for action in self.posts.get(self.reads + 1, []):
            body = json.dumps(action if isinstance(action, dict) else {"action": action}).encode()
            request = urllib.request.Request(self.servers[0].url + "action", data=body,
                                             headers={"Content-Type": "application/json"})
            assert urllib.request.urlopen(request, timeout=5).status == 204
        if self.ends_after is not None and self.reads >= self.ends_after:
            return False, None
        return super().read()


def run_with_page(monkeypatch, tmp_path, posts, *args, detect=lambda frame: [], make_detector=None, ends_after=None):
    """Run read.main() with a real dashboard on a free port, pressing page buttons per `posts`.
    make_detector: as for run_reader. ends_after: the camera is a recording ending after that read.
    Returns (the server, the key codes Reader.handle_key received other than 255, the camera)."""
    servers, handled = [], []
    handle_key = read.Reader.handle_key

    def watched_handle_key(self, key, frame):
        if key != 255:
            handled.append(key)
        return handle_key(self, key, frame)

    monkeypatch.setattr(read.Reader, "handle_key", watched_handle_key)
    def open_server(host, port):  # a free port in place of WEB_PORT, so the test never clashes with a running reader
        servers.append(RecordingServer(host, 0))
        return servers[-1]

    cam = PostingCamera(servers, posts, ends_after)
    run_reader(monkeypatch, tmp_path, cam, [], detect, *args, make_detector=make_detector, server=open_server)
    return servers[0], handled, cam


def test_page_buttons_reach_the_key_handler_and_flash_like_their_keys(monkeypatch, capsys, tmp_path):
    posts = {2: ["new_round"], 3: ["players_5"], 4: ["reconnect"], 5: ["dance"], 6: ["quit"]}
    server, handled, cam = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("r"), ord("5"), ord("q")]       # reconnect is read.py's, like the C key
    assert cam.reopened == 1
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert flashes == ["new round: numbering restarts at 1", "5 players: template layout", "camera reconnected"]
    assert server.published[-1]["players"] == 5
    assert "ignored unknown page action 'dance'" in capsys.readouterr().out


def test_a_page_rename_reaches_the_reader_and_the_next_snapshot(monkeypatch, tmp_path):
    seats_file = tmp_path / "seats.json"
    monkeypatch.setattr(read.settings, "SEATS_FILE", str(seats_file))
    posts = {2: [{"action": "rename_seat", "seat": "P1", "name": "Ann"}],
             3: [{"action": "rename_seat", "seat": "P9", "name": "Bo"}], 4: ["quit"]}
    server, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("q")]                                     # a rename presses no key
    names = [{hand["seat"]: hand["name"] for hand in snapshot["hands"]} for snapshot in server.published]
    assert names[1]["P1"] == "P1" and names[2]["P1"] == "Ann"       # shown on the frame after the post
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert flashes == ["P1 is now Ann", "no seat P9 at a 3-player table"]
    assert json.loads(seats_file.read_text())["names"] == {"P1": "Ann"}


def test_page_split_and_join_reach_the_reader_and_press_no_key(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(read.Reader, "split_seat", lambda self, seat: calls.append(("split", seat)))
    monkeypatch.setattr(read.Reader, "join_seat", lambda self, seat: calls.append(("join", seat)))
    posts = {2: [{"action": "split_seat", "seat": "P1"}], 3: [{"action": "join_seat", "seat": "P2"}], 4: ["quit"]}
    _, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("q")]
    assert calls == [("split", "P1"), ("join", "P2")]


def test_a_round_played_with_no_page_connected_scores_no_tip(monkeypatch, tmp_path):
    shown, closed = [], []
    show_tip, close = ShoeLog.show_tip, ShoeLog.close
    monkeypatch.setattr(ShoeLog, "show_tip", lambda self, *tip: shown.append(tip) or show_tip(self, *tip))
    monkeypatch.setattr(ShoeLog, "close", lambda self, count: closed.append(close(self, count)) or closed[-1])
    layout = read.SeatLayout(3, 640, 360)
    dealer, p1 = (layout.seats[i].polygon.mean(axis=0) for i in (0, 1))
    table = [Detection("9C", 0.9, float(dealer[0]) - 30, float(dealer[1])),   # 17
             Detection("8D", 0.9, float(dealer[0]) + 30, float(dealer[1])),
             Detection("KS", 0.9, float(p1[0]) - 25, float(p1[1])),           # 19 stands and wins
             Detection("9H", 0.9, float(p1[0]) + 25, float(p1[1]))]
    server, _, _ = run_with_page(monkeypatch, tmp_path, {14: ["new_round"], 16: ["quit"]}, detect=lambda frame: table)

    published = [hand for snapshot in server.published for hand in snapshot["hands"]]
    published_tips = [hand["hint"] for hand in published if hand["seat"] == "P1"]
    assert "stand" in published_tips                                 # the server published P1's tip ...
    assert shown == []                                               # ... but no page drew it, so nothing is scored
    (round_one,) = [shoe_round for shoe_round in closed if shoe_round]
    assert [(record.seat, record.result, record.followed) for record in round_one.records] == [("P1", "win", None)]


def test_the_tips_a_page_reports_drawing_reach_the_reader_and_a_bad_report_is_ignored(monkeypatch, capsys, tmp_path):
    noted = []
    monkeypatch.setattr(read.Reader, "note_tips", lambda self, shown: noted.append(shown))
    tips = json.dumps([["P1", None, "hit", [2, 3]], ["P2", 1, None, [4]]])
    posts = {2: [{"action": "tips_shown", "tips": tips}], 3: [{"action": "tips_shown", "tips": "[1, 2]"}],
             4: ["quit"]}
    _, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("q")]                                     # a report presses no key
    assert noted == [[("P1", None, "hit", [2, 3]), ("P2", 1, None, [4])]]
    assert "ignored tips '[1, 2]'" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["", "not json", "{}", '[["P1", null, "hit"]]', '[["P1", 3, "hit", [2]]]',
                                  '[[1, null, "hit", [2]]]', '[["P1", null, 5, [2]]]', '[["P1", null, "hit", ["x"]]]'])
def test_a_tips_report_that_is_not_a_list_of_seat_part_play_and_card_numbers_notes_nothing(tmp_path, text):
    reader = read.Reader(read.CardTracker(), read.SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json",
                         tmp_path / "frames")
    reader.note_tips = lambda shown: pytest.fail("noted a bad report")
    assert read.note_shown_tips(reader, text) is False


def test_the_page_double_toggle_reaches_the_reader_with_its_seat_and_part_and_presses_no_key(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(read.Reader, "double_hand", lambda self, seat, part: calls.append((seat, part)))
    posts = {2: [{"action": "double_hand", "seat": "P1", "part": "2"}], 3: [{"action": "double_hand", "seat": "P2"}],
             4: ["quit"]}
    _, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("q")]
    assert calls == [("P1", "2"), ("P2", "")]                        # a one-hand line posts no part


def test_page_merge_reaches_the_reader_with_its_numbers_and_undo_presses_u(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(read.Reader, "merge_cards", lambda self, source, target: calls.append((source, target)))
    posts = {2: [{"action": "merge", "from": "4", "to": "2"}], 3: ["undo"], 4: ["quit"]}
    server, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("u"), ord("q")]                  # merge presses no key: M would start typing it
    assert calls == [("4", "2")]
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert flashes == ["undo: no card placed this round"]


def test_a_page_count_switch_reaches_the_reader_and_presses_no_key(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(read.settings, "COUNT_SYSTEM", "hi_opt_ii")
    posts = {2: [{"action": "switch_count", "system": "uston_apc"}],
             3: [{"action": "switch_count", "system": "ko"}], 4: ["quit"]}
    server, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("q")]
    systems = [snapshot["count_system"]["current"] for snapshot in server.published]
    assert systems[:3] == ["hi_opt_ii", "hi_opt_ii", "uston_apc"]   # starts on the setting, switches on the post
    assert systems[-1] == "uston_apc"                                 # an unknown id changes nothing
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert flashes == ["counting with Uston APC", "no counting system 'ko'"]
    assert "Uston APC running count +0" in capsys.readouterr().out


def test_the_page_decks_button_cycles_the_shoe_and_presses_no_key(monkeypatch, tmp_path):
    monkeypatch.setattr(read.settings, "DECKS", 2)
    posts = {2: [{"action": "cycle_decks"}], 3: [{"action": "cycle_decks"}], 4: ["quit"]}
    server, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("q")]
    shoes = [(snapshot["decks"], snapshot["shoe"]["deck_size"]) for snapshot in server.published]
    assert shoes[:4] == [(2, 104), (2, 104), (3, 156), (1, 52)]     # starts on the setting, cycles on each post
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert flashes == ["3 decks", "1 deck"]


def test_the_page_drives_the_reader_and_nothing_is_drawn_while_no_page_shows_the_video(monkeypatch, tmp_path):
    drawn = []
    monkeypatch.setattr(read.Hud, "draw", lambda *a, **kw: drawn.append(1))
    server, handled, cam = run_with_page(monkeypatch, tmp_path, {3: ["new_shoe"], 4: ["quit"]})

    assert handled == [ord("R"), ord("q")]
    assert drawn == [] and cam.reads == 4
    assert [snapshot["flash"] for snapshot in server.published][-1] == {"text": "new shoe: count reset to 0",
                                                                         "seconds": 1.5}


def test_buttons_pressed_together_each_flash_on_the_page(monkeypatch, tmp_path):
    posts = {2: ["new_round", "preprocess", "grey_boxes"], 6: ["quit"]}
    server, handled, _ = run_with_page(monkeypatch, tmp_path, posts, "--preprocess", "gamma")

    assert handled == [ord("r"), ord("p"), ord("g"), ord("q")]
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert flashes == ["new round: numbering restarts at 1", "preprocess: clahe", "unmatched boxes hidden"]


def test_queued_turns_and_a_turn_then_players_each_get_the_frame_the_turn_left(monkeypatch, tmp_path):
    readers, turns, player_changes = [], [], []
    turn, set_players = read.Reader.turn, read.Reader.set_players

    def watched_turn(self, quarter_turns, width, height):
        readers.append(self)
        turns.append((width, height))
        return turn(self, quarter_turns, width, height)

    def watched_set_players(self, n, width, height):
        player_changes.append((n, width, height))
        return set_players(self, n, width, height)

    monkeypatch.setattr(read.Reader, "turn", watched_turn)
    monkeypatch.setattr(read.Reader, "set_players", watched_set_players)
    cam_reads = []

    def detect(frame):  # a KH at (100, 50) on the upright 640x360 frame for 8 frames, then nothing
        cam_reads.append(1)
        return [Detection("KH", 0.9, 100, 50)] if len(cam_reads) <= 8 else []

    posts = {9: ["turn_right", "turn_right"], 12: ["turn_right", "players_4"], 14: ["quit"]}
    run_with_page(monkeypatch, tmp_path, posts, detect=detect)

    assert turns == [(640, 360), (360, 640), (640, 360)]  # each turn sees the frame the one before left
    assert player_changes == [(4, 360, 640)]                # three quarter turns leave the frame 360 wide
    reader = readers[0]
    assert (reader.layout.width, reader.layout.height, reader.layout.players) == (360, 640, 4)
    (card,) = reader.tracker.round
    assert (card.label, card.x, card.y) == ("KH", 50, 539)  # (100, 50) turned 180 is (539, 309), then 90 more


def test_a_taken_port_stops_the_reader_with_a_message():
    first = SidebarServer("127.0.0.1", 0)
    try:
        port = int(first.url.rsplit(":", 1)[1].strip("/"))
        with pytest.raises(SystemExit, match="set WEB_PORT in settings.py to a free port"):
            read.start_web("127.0.0.1", port)
    finally:
        first.close()


def test_preprocess_flag_only_takes_a_known_mode(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["read.py", "--preprocess", "sharpen"])
    with pytest.raises(SystemExit):
        read.main()
    assert "invalid choice: 'sharpen'" in capsys.readouterr().err


@pytest.mark.parametrize(("opens", "said", "flashed"), [(True, "reconnected to source 1 at 1920x1080",
                                                          "camera reconnected"),
                                                         (False, "could not reopen source 1",
                                                          "reconnect failed: press C to try again")])
def test_reconnect_prints_and_flashes_how_it_went(capsys, opens, said, flashed):
    cam = SimpleNamespace(reopen=lambda: opens, size=(1920, 1080))
    hud = Hud()
    reconnect(cam, hud, 1)
    assert said in capsys.readouterr().out
    assert hud._message == flashed


def test_stage_timer_smooths_for_the_bar_and_averages_for_the_summary():
    timer = StageTimer()
    timer.add("detect", 20.0)                     # the first sample is taken as it is
    assert timer.smoothed["detect"] == 20.0
    timer.add("detect", 30.0)
    assert timer.smoothed["detect"] == pytest.approx(21.0)
    assert timer.averages()["detect"] == pytest.approx(25.0)
    assert timer.averages()["preprocess"] == 0.0  # a stage never timed averages 0
    assert timer.summary() == "read 0.0 ms, preprocess 0.0 ms, detect 25.0 ms, draw 0.0 ms, stream 0.0 ms"
    assert list(timer.averages()) == list(STAGES)


def test_a_profiling_timer_keeps_every_sample_and_leaves_the_bar_as_it_was():
    timer = StageTimer(keep_samples=True)
    for ms in (10.0, 12.0, 30.0):
        timer.add("detect", ms)
        timer.add("yolo_inference", ms / 2)
        timer.add("frame", 2 * ms)
    assert timer.samples["detect"] == [10.0, 12.0, 30.0] and "yolo_inference" not in timer.smoothed
    report = read.profile_report(timer, wall_seconds=0.5, cpu=0.25, context={"source": "clip.mp4"})
    assert report["frames"] == 3 and report["fps"] == 6.0 and report["cpu_percent"] == 50
    assert report["source"] == "clip.mp4" and "revision" in report["environment"]
    assert report["stages"]["detect"]["share"] == pytest.approx(0.5)
    assert StageTimer().samples is None   # a live run keeps no samples


def test_lap_records_the_time_since_the_last_lap_and_returns_now():
    timer = StageTimer()
    start = time.perf_counter()
    time.sleep(0.01)
    end = timer.lap("read", start)
    assert end > start
    assert timer.smoothed["read"] == pytest.approx(1000 * (end - start))
    assert timer.smoothed["read"] >= 10.0


def make_models(root, *runs):
    """A models folder under root with weights for each run; "cards" is promoted from model_1."""
    for run in runs:
        (root / "models" / run / "weights").mkdir(parents=True)
        (root / "models" / run / "weights" / "best.pt").write_bytes(b"weights")
    if "cards" in runs:
        (root / "models" / "cards" / "LIVE.txt").write_text("model_1\n")
    return root / "models"


def test_switch_model_loads_a_run_and_refuses_paths_outside_models_or_without_weights(monkeypatch, capsys,
                                                                                       tmp_path):
    monkeypatch.setattr(read.settings, "PROJECT_ROOT", tmp_path)
    models_dir = make_models(tmp_path, "cards", "model_1")
    (models_dir / "model_2").mkdir()                                  # a run that never finished
    (tmp_path / "elsewhere.pt").write_bytes(b"weights")
    loaded = []

    def load(path):
        loaded.append(path)
        if "broken" in path:
            raise RuntimeError("not a YOLO file")
        return SimpleNamespace(device_used="cpu")

    models = read.LiveDetector(load, models_dir)
    hud = Hud()
    assert models.detector is None
    assert models.snapshot() == {"current": None, "choices": [
        {"path": "models/cards/weights/best.pt", "label": "cards (live: model_1)"},
        {"path": "models/model_1/weights/best.pt", "label": "model_1"}]}

    assert models.switch("models/model_1/weights/best.pt", hud) is True
    first = models.detector
    assert loaded == [str(models_dir / "model_1" / "weights" / "best.pt")]
    assert hud._message == "model: model_1" and "model model_1 on cpu" in capsys.readouterr().out
    assert models.snapshot()["current"] == "models/model_1/weights/best.pt"

    refusals = {"elsewhere.pt": "not a model in models/: elsewhere.pt",
                "models/../elsewhere.pt": "not a model in models/: models/../elsewhere.pt",
                "models/model_2/weights/best.pt": "no weights at models/model_2/weights/best.pt"}
    for path, message in refusals.items():
        assert models.switch(path, hud) is False
        assert hud._message == message
    (models_dir / "broken" / "weights").mkdir(parents=True)
    (models_dir / "broken" / "weights" / "best.pt").write_bytes(b"junk")
    assert models.switch("models/broken/weights/best.pt", hud) is False
    assert hud._message == "could not load broken: see the terminal"
    assert models.detector is first and len(loaded) == 2
    assert models.snapshot()["current"] == "models/model_1/weights/best.pt"
    assert [choice["label"] for choice in models.snapshot()["choices"]] == [
        "cards (live: model_1)", "broken", "model_1"]                 # the list is read again on each switch


def test_choosing_a_model_on_the_page_starts_detection_and_keeps_the_cards(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(read.settings, "PROJECT_ROOT", tmp_path)
    make_models(tmp_path, "model_1")
    rounds = []
    record = read.Reader.process

    def watched_process(self, frame, dets, now=None):
        events = record(self, frame, dets, now)
        rounds.append([(card.order, card.label) for card in self.tracker.round])
        return events

    monkeypatch.setattr(read.Reader, "process", watched_process)
    switch = {"action": "switch_model", "path": "models/model_1/weights/best.pt"}
    posts = {4: [switch], 20: [switch], 24: ["quit"]}
    server, _, _ = run_with_page(monkeypatch, tmp_path, posts, "--model", str(tmp_path / "none.pt"),
                                 detect=lambda frame: [Detection("KH", 0.9, 100, 50)])

    capture = [snapshot["capture_mode"] for snapshot in server.published]
    assert capture[:4] == [True] * 4 and not any(capture[4:])     # detection starts on the frame after the post
    assert rounds[18] == [(1, "KH")]                                # confirmed before the second switch
    assert server.published[0]["model"]["current"] is None
    assert server.published[-1]["model"] == {"current": "models/model_1/weights/best.pt", "choices": [
        {"path": "models/model_1/weights/best.pt", "label": "model_1"}]}
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert flashes == ["model: model_1", "model: model_1"]
    assert rounds[-1] == [(1, "KH")]                                # the second switch kept the card and its number
    assert "model model_1 on mps" in capsys.readouterr().out


class FakeDetector:
    """A distinct detector per load, so a test can tell the start-up model from a switched-to one."""

    device_used = "cpu"

    def __init__(self, weights):
        self.weights = weights

    def __call__(self, frame):
        return []


def test_the_start_up_model_is_freed_after_switching_away(monkeypatch, tmp_path):
    monkeypatch.setattr(read.settings, "PROJECT_ROOT", tmp_path)
    make_models(tmp_path, "model_1")
    refs, alive = [], []

    def make_detector(weights):  # keeps only a weak reference, so the reader holds the sole strong one
        detector = FakeDetector(weights)
        refs.append(weakref.ref(detector))
        return detector

    process = read.Reader.process

    def watched_process(self, frame, dets, now=None):
        gc.collect()
        alive.append([ref() is not None for ref in refs])
        return process(self, frame, dets, now)

    monkeypatch.setattr(read.Reader, "process", watched_process)
    posts = {3: [{"action": "switch_model", "path": "models/model_1/weights/best.pt"}], 6: ["quit"]}
    run_with_page(monkeypatch, tmp_path, posts, make_detector=make_detector)

    assert len(refs) == 2                                           # the start-up model, then model_1
    assert alive[1] == [True]                                       # before the switch: the start-up model runs
    assert alive[-1] == [False, True]                               # after it: only model_1 is still held


def watch_camera_switches(monkeypatch):
    """Record the bottom bar's camera label on every draw, each new round, and the reader."""
    labels, rounds, readers = [], [], []
    draw, new_round, process = read.Hud.draw, read.Reader.new_round, read.Reader.process

    def watched_draw(self, *args, **kw):
        labels.append(kw["camera"])
        return draw(self, *args, **kw)

    def watched_new_round(self):
        rounds.append(len(labels))
        return new_round(self)

    def watched_process(self, *args):
        readers[:] = [self]
        return process(self, *args)

    monkeypatch.setattr(read.Hud, "draw", watched_draw)
    monkeypatch.setattr(read.Reader, "new_round", watched_new_round)
    monkeypatch.setattr(read.Reader, "process", watched_process)
    return labels, rounds, readers


def test_shift_c_switches_to_the_next_camera_that_opens_and_starts_a_new_round(monkeypatch, capsys, tmp_path):
    labels, rounds, _ = watch_camera_switches(monkeypatch)
    cam = FakeCamera(opens={2})
    keys = [255] * 3 + [ord("C")] + [255] * 2 + [ord("q")]
    run_reader(monkeypatch, tmp_path, cam, keys, lambda frame: [])

    assert cam.tried == [1, 2] and cam.source == 2          # 1 does not open, so 2 is next
    assert labels[:4] == ["cam 0"] * 4 and labels[-1] == "cam 2"
    assert rounds == [4]                                     # one new round, at the switch
    assert "switched to camera 2 at 640x360" in capsys.readouterr().out


def test_shift_c_with_no_other_camera_keeps_the_current_one(monkeypatch, capsys, tmp_path):
    labels, rounds, _ = watch_camera_switches(monkeypatch)
    cam = FakeCamera(opens=())
    run_reader(monkeypatch, tmp_path, cam, [255, ord("C"), 255, ord("q")], lambda frame: [])

    assert cam.tried == [1, 2, 3, 4, 5] and cam.source == 0   # every other number, wrapping stops at 0
    assert set(labels) == {"cam 0"} and rounds == []
    assert "no other camera found" in capsys.readouterr().out


def test_a_camera_of_another_size_reloads_the_zones_and_rescales_the_tracker(monkeypatch, tmp_path):
    _, _, readers = watch_camera_switches(monkeypatch)
    monkeypatch.setattr(read.settings, "DECKS", 2)
    cam = FakeCamera(sizes={1: (1280, 720)})
    run_reader(monkeypatch, tmp_path, cam, [255, ord("C"), 255, 255, ord("q")], lambda frame: [], "--conf", "0.7")

    reader = readers[0]
    assert (reader.layout.width, reader.layout.height, reader.layout.players) == (1280, 720, 3)
    assert reader.tracker.cfg.match_dist == pytest.approx(read.settings.MATCH_DISTANCE * 1280)
    assert reader.tracker.cfg.still_distance == pytest.approx(read.settings.STILL_DISTANCE * 1280)
    assert (reader.tracker.cfg.decks, reader.tracker.cfg.start_confidence) == (2, 0.7)   # kept from before


def test_the_page_camera_dropdown_and_next_button_switch_cameras_and_press_no_key(monkeypatch, tmp_path):
    posts = {2: [{"action": "switch_camera", "index": "3"}], 3: [{"action": "switch_camera", "index": "4"}],
             4: [{"action": "switch_camera", "index": "9"}], 5: ["next_camera"], 7: ["quit"]}
    server, handled, cam = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("q")]                             # the button's C is read.py's, like the key
    assert cam.tried == [3, 4, 4, 5, 0, 1]                   # after 3: 4 fails twice, next tries 4, 5, 0, then 1
    cameras = [snapshot["camera"]["current"] for snapshot in server.published]
    assert cameras[0] == 0 and 3 in cameras and cameras[-1] == 1
    assert server.published[-1]["camera"] == {"current": 1, "label": "cam 1", "choices": [0, 1, 2, 3, 4, 5]}
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert flashes == ["camera 4 not found", "no camera '9': choose 0 to 5"]


def test_keys_typed_on_the_page_reach_the_key_handler_and_the_size_buttons_press_no_key(monkeypatch, capsys,
                                                                                         tmp_path):
    posts = {2: [{"action": "key", "key": "r"}], 3: [{"action": "key", "key": "ArrowUp"}],
             4: [{"action": "stream_scale", "scale": "quarter"}], 5: [{"action": "stream_scale", "scale": "huge"}],
             6: [{"action": "key", "key": "q"}]}
    server, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("r"), ord("q")]
    scales = [snapshot["stream"]["scale"] for snapshot in server.published]
    assert scales[:5] == ["full", "full", "full", "full", "quarter"]   # changed on the post, kept on a bad one
    assert scales[-1] == "quarter"
    out = capsys.readouterr().out
    assert "ignored page key 'ArrowUp'" in out and "ignored unknown video size 'huge'" in out


def test_a_merge_typed_on_the_page_reaches_the_reader_as_in_the_window(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(read.Reader, "merge_cards", lambda self, source, target: calls.append((source, target)))
    typed = ["m", "4", "Enter", "2", "Enter"]
    posts = {2: [{"action": "key", "key": key} for key in typed], 9: ["quit"]}
    _, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("m"), ord("4"), 13, ord("2"), 13, ord("q")]
    assert calls == [("4", "2")]


def zone_reader(tmp_path):
    """A 3-player reader at 640x360 with zone editing on, whose tracker confirms a card in two frames."""
    frame_seconds = 1 / TrackerConfig.nominal_fps
    tracker = read.CardTracker(confirm_seconds=2 * frame_seconds, drop_seconds=5 * frame_seconds, match_dist=20)
    reader = read.Reader(tracker, read.SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    reader.toggle_edit()
    return reader


def drag_zone(reader, start, end, steps=4):
    """Drag a zone on the page from start to end and release it (zone_mouse)."""
    (x0, y0), (x1, y1) = start, end
    read.zone_mouse(reader, {"action": "zone_mouse", "event": "down", "x": str(x0), "y": str(y0)})
    for i in range(1, steps + 1):
        x, y = round(x0 + (x1 - x0) * i / steps), round(y0 + (y1 - y0) * i / steps)
        read.zone_mouse(reader, {"action": "zone_mouse", "event": "move", "x": str(x), "y": str(y)})
    read.zone_mouse(reader, {"action": "zone_mouse", "event": "up", "x": str(x1), "y": str(y1)})


def page_hand(reader, seat):
    """The labels of seat's cards as the page's Hands section shows them (build_snapshot)."""
    snapshot = read.build_snapshot(reader, fps=10.0, stage_ms={}, no_signal=True, capture_mode=False,
                                   showing_raw=False, flash=None, model={"current": None, "choices": []},
                                   camera={"current": 0, "label": "cam 0", "choices": [0]},
                                   stream={"scale": "half", "choices": ["half"], "size": None}, cut_card=0.75)
    return [card["label"] for hand in snapshot["hands"] if hand["seat"] == seat for card in hand["cards"]]


def test_a_hand_a_completed_zone_drag_makes_counts_though_no_frame_follows_it(tmp_path):
    reader = zone_reader(tmp_path)
    p1 = tuple(int(v) for v in reader.layout.seats[1].polygon.mean(axis=0))
    over = (p1[0] + 150, p1[1])                                       # loose cards, right of P1
    cards = [Detection("5H", 0.9, over[0] - 10.0, float(over[1])), Detection("9S", 0.9, over[0] + 10.0, float(over[1]))]
    for _ in range(3):
        reader.process(np.zeros((360, 640, 3), np.uint8), cards)
    assert page_hand(reader, "P1") == []
    drag_zone(reader, p1, over)                                       # the camera is stale: no frame from here on
    assert sorted(page_hand(reader, "P1")) == ["5H", "9S"]            # the page shows P1 holding both
    drag_zone(reader, over, p1)                                       # and back again
    assert page_hand(reader, "P1") == []
    reader.new_round()
    assert reader.shoe_log.rounds[-1].hands == 1                      # P1 held two cards after the first drag


def test_a_hand_a_right_click_zone_reset_makes_counts_though_no_frame_follows_it(tmp_path):
    reader = zone_reader(tmp_path)
    p1 = tuple(int(v) for v in reader.layout.seats[1].polygon.mean(axis=0))
    away = (p1[0] + 150, p1[1])
    drag_zone(reader, p1, away)                                       # P1 moved off its template place
    cards = [Detection("5H", 0.9, p1[0] - 10.0, float(p1[1])), Detection("9S", 0.9, p1[0] + 10.0, float(p1[1]))]
    for _ in range(3):
        reader.process(np.zeros((360, 640, 3), np.uint8), cards)       # loose where P1 used to be
    assert page_hand(reader, "P1") == []
    read.zone_mouse(reader, {"action": "zone_mouse", "event": "right", "x": str(away[0]), "y": str(away[1])})
    assert sorted(page_hand(reader, "P1")) == ["5H", "9S"]            # the reset puts P1 back over them
    drag_zone(reader, p1, away)
    reader.new_round()
    assert reader.shoe_log.rounds[-1].hands == 1


class ScriptServer(KeyServer):
    """A KeyServer whose page sends script[n], a list of whole actions, after read n is published."""

    def __init__(self, script, host, port):
        super().__init__([], host, port)
        self.script, self.drains = script, 0

    def drain_actions(self):
        self.drains += 1
        assert self.drains < 50, "the test never sent q"
        return self.script.get(self.drains, [])


def test_a_hand_shown_mid_drag_on_a_stale_camera_counts_though_the_seat_moves_away_before_release(monkeypatch,
                                                                                                  tmp_path):
    p1 = tuple(int(v) for v in read.SeatLayout(3, 640, 360).seats[1].polygon.mean(axis=0))
    over = (p1[0] + 150, p1[1])                                         # two loose cards, right of P1

    def drag(event, at):
        return {"action": "zone_mouse", "event": event, "x": str(at[0]), "y": str(at[1])}

    def key(name):
        return {"action": "key", "key": name}

    steps = [(round(a + (b - a) * i / 4), round(c + (d - c) * i / 4)) for (a, c), (b, d) in [(p1, over)]
             for i in range(1, 5)]
    script = {5: [key("e")],
              20: [drag("down", p1), *[drag("move", at) for at in steps]],         # the camera is stale from read 20
              21: [*[drag("move", at) for at in reversed([p1, *steps[:-1]])], drag("up", p1)],
              22: [key("r")], 23: [key("q")]}
    cam = FakeCamera(stale_from=20)
    detect = lambda frame: [Detection("5H", 0.9, over[0] - 10.0, float(over[1])),  # noqa: E731
                            Detection("9S", 0.9, over[0] + 10.0, float(over[1]))]
    readers = []
    process = read.Reader.process
    monkeypatch.setattr(read.Reader, "process", lambda self, *a: (readers.append(self), process(self, *a))[1])
    run_reader(monkeypatch, tmp_path, cam, [], detect, server=lambda host, port: ScriptServer(script, host, port))

    published = run_reader.servers[0].published
    shown = [sorted(card["label"] for hand in snapshot["hands"] if hand["seat"] == "P1" for card in hand["cards"])
             for snapshot in published]
    assert shown[20] == ["5H", "9S"] and shown[21] == [], (shown, readers[-1].counted_cards())
    assert readers[-1].shoe_log.rounds[-1].hands == 1                   # so the round R closed counts that hand


def test_a_drag_on_the_page_moves_a_zone_corner_and_e_saves_it(monkeypatch, capsys, tmp_path):
    seats_file = tmp_path / "seats.json"
    monkeypatch.setattr(read.settings, "SEATS_FILE", str(seats_file))
    corners = []
    monkeypatch.setattr(read.Reader, "toggle_edit",
                        lambda self, toggle=read.Reader.toggle_edit: (corners.append(self), toggle(self))[1])

    def drag(event, x, y):
        return {"action": "zone_mouse", "event": event, "x": str(x), "y": str(y)}

    # the dealer's first corner is at (W * 0.30, H * 0.03) of the 640x360 frame: (192, 10)
    posts = {2: ["edit_zones"], 4: [drag("down", 193, 11), drag("move", 250, 40), drag("move", 260, 50),
                                    drag("up", 260, 50)],
             5: [drag("wiggle", 1, 2), drag("move", "x", 2)], 6: ["edit_zones"], 8: ["quit"]}
    server, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("e"), ord("e"), ord("q")]
    reader = corners[0]
    assert reader.layout.seats[0].polygon[0].tolist() == [260, 50]
    editing = [snapshot["editing"] for snapshot in server.published]
    assert editing[0] is None and editing[3]["zones"][0]["points"][0] == [192, 10]
    assert editing[4]["zones"][0]["points"][0] == [260, 50] and editing[-1] is None
    saved = json.loads(seats_file.read_text())
    assert saved["layouts"]["3"][0]["polygon"][0] == [round(260 / 640, 5), round(50 / 360, 5)]   # saved as fractions
    out = capsys.readouterr().out
    assert "ignored zone drag {'action': 'zone_mouse', 'event': 'wiggle'" in out
    assert "ignored zone drag {'action': 'zone_mouse', 'event': 'move', 'x': 'x'" in out


def test_a_drag_behind_a_key_keeps_up_with_the_frames_and_releases_before_new_round(monkeypatch, tmp_path):
    reads, events = [], []
    real_read = PostingCamera.read
    monkeypatch.setattr(PostingCamera, "read", lambda self: (reads.append(self.reads + 1), real_read(self))[1])
    edit_zone, new_round = read.Reader.edit_zone, read.Reader.new_round
    monkeypatch.setattr(read.Reader, "edit_zone", lambda self, event, x, y: (
        events.append((event, x, y, reads[-1])), edit_zone(self, event, x, y))[1])
    monkeypatch.setattr(read.Reader, "new_round", lambda self: (events.append(("new round", reads[-1])),
                                                                new_round(self))[1])

    def drag(event, x, y):
        return {"action": "zone_mouse", "event": event, "x": str(x), "y": str(y)}

    # the dealer's first corner is at (192, 10); G waits for its frame, and the drag sends six moves a frame behind it
    posts = {2: ["edit_zones"], 4: [{"action": "key", "key": "g"}, drag("down", 193, 11)],
             **{frame: [drag("move", 200 + 10 * frame + step, 20) for step in range(6)] for frame in range(5, 25)},
             25: [drag("up", 449, 20), "new_round"], 30: ["quit"]}
    run_with_page(monkeypatch, tmp_path, posts)
    moves = [event for event in events if event[0] == read.cv2.EVENT_MOUSEMOVE]
    assert len(moves) == 20 * 6 and moves[-1][1:3] == (445, 20)       # every move, in order, none dropped
    assert all(read_at <= frame + 1 for (_, x, _, read_at), frame in zip(moves, [m // 6 + 5 for m in range(120)],
                                                                      strict=True))
    (up,) = [event for event in events if event[0] == read.cv2.EVENT_LBUTTONUP]
    (round_at,) = [event[1] for event in events if event[0] == "new round"]
    assert up[3] <= 26 and up[3] <= round_at <= 27                   # the release, then New round, within a frame


def test_a_video_file_has_no_other_cameras(tmp_path):
    video = SimpleNamespace(is_file=True, source=str(tmp_path / "round1.mp4"), label="file")
    hud = Hud()
    assert read.next_camera(video, None, hud) is False
    assert hud.pop_flash()[0] == "a video file has no other cameras"
    assert read.switch_camera(video, None, hud, "1") is False
    assert read.camera_snapshot(video) == {"current": None, "label": "file", "choices": [0, 1, 2, 3, 4, 5]}


def test_a_game_logged_on_the_page_is_scored_and_saved(monkeypatch, tmp_path):
    games = tmp_path / "games"
    monkeypatch.setattr(read.settings, "GAMES_DIR", str(games))
    monkeypatch.setattr(read.settings, "SEATS_FILE", str(tmp_path / "seats.json"))

    def mark(kind, **fields):
        return {"action": "mark", "kind": kind, **fields}

    posts = {2: [mark("double", card="KH")],                                  # before a game: refused
             3: [{"action": "start_game", "decks": "2", "label": "dim lamp"}],
             20: [mark("wrong", order="1", card="KH", name="qh")], 21: [mark("wrong", order="1", card="KH", name="zz")],
             22: [mark("double", card="KH")], 23: [mark("wrong", order="7", card="KH", name="AS")],
             24: [{"action": "missed", "name": "ac"}], 25: [{"action": "undo_mark"}],
             26: [mark("phantom", card="2C")], 27: [{"action": "end_game"}],
             29: ["quit"]}   # one a frame, so each message reaches the page
    server, _, _ = run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)])

    snapshots = [snapshot["game"] for snapshot in server.published]
    assert snapshots[0] is None and snapshots[3]["running"] and snapshots[3]["decks"] == 2
    assert [card["label"] for card in snapshots[19]["cards"]] == ["KH"]      # the round's card, to click on
    assert snapshots[23]["tally"] == {"counted": 1, "wrong": 1, "double": 1, "phantom": 0, "missed": 0}
    final = snapshots[-1]
    assert final["running"] is False
    (png,) = games.glob("*_dim-lamp.png")
    assert final["summary"]["png"] == f"/games/{png.name}" and png.with_suffix(".csv").exists()
    results = png.with_name(f"{png.stem}_results.png")                  # the results dashboard beside it
    assert final["summary"]["results"] == f"/games/{results.name}" and results.exists()
    assert [(m["kind"], m["read"], m["true"], m["order"]) for m in final["marks"]] == [
        ("wrong", "KH", "QH", 1), ("double", "KH", None, 1)]
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    for text in ("start a game first", "game started: 2 decks", "#1 KH: wrong card, really QH",
                 "'zz' is not a card name", "#1 KH: double count", "that card changed: click it again",
                 "missed AC logged", "undid the missed mark", "no 2C was counted this game",
                 f"game saved: {png.name}"):
        assert text in flashes


def test_end_game_saves_the_rounds_the_reader_closed_since_the_last_frame_the_game_observed(monkeypatch, tmp_path):
    monkeypatch.setattr(read.settings, "GAMES_DIR", str(tmp_path / "games"))
    frame_seconds = 1 / TrackerConfig.nominal_fps
    tracker = read.CardTracker(confirm_seconds=2 * frame_seconds, drop_seconds=5 * frame_seconds, match_dist=20)
    reader = read.Reader(tracker, read.SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    game = read.GameLog()
    game.start(1, "", "model_5", "off", "hi_lo", now=0.0)
    seat = reader.layout.seats[1].polygon.mean(axis=0)
    frame = np.zeros((360, 640, 3), np.uint8)
    for _ in range(3):                                                        # KH confirmed in P1
        reader.process(frame, [Detection("KH", 0.9, float(seat[0]), float(seat[1]))])
    game.observe(reader.counted_cards(), tracker.round, frame, 1.0, rounds=reader.shoe_log.rounds)
    reader.new_round()                                  # New round with no live frame after it (a stale camera)
    assert len(reader.shoe_log.rounds) == 1 and game.shoe_rounds() == []
    read.game_action(game, reader, None, {"action": "end_game"})
    # -1 over 51/52 decks left; one card in P1 is no hand
    assert game.last_summary["shoe_rounds"] == [{"shoe": 1, "round": 1, "running": -1, "true": -1.02, "hands": 0,
                                                 "system": "Hi-Lo"}]
    (table,) = (tmp_path / "games").glob("*.csv")
    assert "1,1,-1,-1.02,0" in table.read_text().splitlines()


def test_shift_r_during_a_game_keeps_the_shoes_cards_in_the_game(monkeypatch, tmp_path):
    games = []
    real_game = read.GameLog

    def watched_game():
        games.append(real_game())
        return games[-1]

    monkeypatch.setattr(read, "GameLog", watched_game)
    posts = {2: [{"action": "start_game", "decks": "1"}], 12: ["new_round"], 20: ["new_shoe"], 30: ["new_round"],
             34: ["quit"]}
    run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)])
    assert games[0].counted()[:1] == ["KH"]                                   # counted before the new shoe
    rounds = games[0].shoe_rounds()                                           # one round closed in each shoe
    assert [(closed["shoe"], closed["round"], closed["running"]) for closed in rounds] == [(1, 1, -1), (2, 1, -1)]


def watch_games(monkeypatch, tmp_path):
    """Save games under tmp_path / "games" and return the list every GameLog read.main makes joins."""
    monkeypatch.setattr(read.settings, "GAMES_DIR", str(tmp_path / "games"))
    games = []
    real_game = read.GameLog

    def watched_game():
        games.append(real_game())
        return games[-1]

    monkeypatch.setattr(read, "GameLog", watched_game)
    return games


def test_new_round_then_end_game_in_one_batch_saves_the_round_new_round_closes(monkeypatch, tmp_path):
    games_dir = tmp_path / "games"
    games = watch_games(monkeypatch, tmp_path)
    posts = {2: [{"action": "start_game", "decks": "1"}],
             12: ["new_round", {"action": "end_game"}],            # drained together, in this order
             16: ["quit"]}
    server, _, _ = run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)])
    summary = games[0].last_summary
    assert [(closed["shoe"], closed["round"], closed["running"]) for closed in summary["shoe_rounds"]] == [(1, 1, -1)]
    (table,) = games_dir.glob("*.csv")
    assert any(line.startswith("1,1,-1,") for line in table.read_text().splitlines())
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert flashes.index("new round: numbering restarts at 1") < next(
        i for i, text in enumerate(flashes) if text.startswith("game saved"))


@pytest.mark.parametrize(("decks", "taken"), [(1, False), (2, True)])
def test_a_one_deck_game_takes_no_double_count(decks, taken, tmp_path):
    frame_seconds = 1 / TrackerConfig.nominal_fps
    tracker = read.CardTracker(confirm_seconds=2 * frame_seconds, drop_seconds=5 * frame_seconds, match_dist=20)
    reader = read.Reader(tracker, read.SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    game = read.GameLog()
    game.start(decks=decks, label="", model="m", preprocess="off", count_system="hi_lo", now=0.0)
    game.observe(["KH"], object(), None, 1.0)
    assert read.mark_card(game, reader, {"kind": "double", "card": "KH"}, 2.0) is taken
    assert [mark.kind for mark in game.marks] == (["double"] if taken else [])
    if not taken:
        assert reader.hud.pop_flash()[0] == "1 deck: no card is counted twice. Use N for an extra card."


def test_end_game_turns_off_the_double_mark_and_saves_only_the_closed_rounds(monkeypatch, tmp_path):
    monkeypatch.setattr(read.settings, "GAMES_DIR", str(tmp_path / "games"))
    frame_seconds = 1 / TrackerConfig.nominal_fps
    tracker = read.CardTracker(confirm_seconds=2 * frame_seconds, drop_seconds=5 * frame_seconds, match_dist=20)
    reader = read.Reader(tracker, read.SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    game = read.GameLog()
    game.start(decks=1, label="", model="m", preprocess="off", count_system="hi_lo", now=0.0)
    x, y = (float(v) for v in reader.layout.seats[1].polygon.mean(axis=0))
    pair = [Detection("KS", 0.9, x - 30, y), Detection("6H", 0.9, x + 30, y)]
    for _ in range(2):
        reader.process(np.zeros((360, 640, 3), np.uint8), pair)
    assert reader.double_hand("P1") is True and reader.shoe_log.doubled("P1", None)
    read.game_action(game, reader, None, {"action": "end_game"})
    assert not game.running and reader.shoe_log.doubled("P1", None) is False     # the page's toggle goes off
    assert game.last_summary["shoe_rounds"] == []                    # the open round stays unsaved, as before


def test_actions_queued_on_a_recordings_last_frame_are_done_before_the_reader_stops(monkeypatch, tmp_path):
    games = watch_games(monkeypatch, tmp_path)
    posts = {2: [{"action": "start_game", "decks": "1"}],
             12: ["new_round", {"action": "end_game"}]}             # with the recording's last usable frame
    run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)], ends_after=12)
    game = games[0]
    assert game.running is False and game.last_summary is not None             # End game ran, after New round
    assert [(closed["round"], closed["running"]) for closed in game.last_summary["shoe_rounds"]] == [(1, -1)]
    (table,) = (tmp_path / "games").glob("*.csv")
    assert table.with_suffix(".png").exists()
    assert any(line.startswith("1,1,-1,") for line in table.read_text().splitlines())


def test_end_game_sent_while_the_recording_reports_its_end_is_still_done(monkeypatch, tmp_path):
    games = watch_games(monkeypatch, tmp_path)
    posts = {2: [{"action": "start_game", "decks": "1"}], 12: ["new_round"],
             13: [{"action": "end_game"}]}                          # reaches the server during the read that fails
    run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)], ends_after=12)
    game = games[0]
    assert game.running is False
    assert [(closed["round"], closed["running"]) for closed in game.last_summary["shoe_rounds"]] == [(1, -1)]
    (table,) = (tmp_path / "games").glob("*.csv")
    assert table.with_suffix(".png").exists()


def test_end_game_sent_while_the_last_queued_action_runs_is_refused_not_lost(monkeypatch, tmp_path):
    games = watch_games(monkeypatch, tmp_path)
    statuses, turns = [], []
    real_turn = read.Reader.turn

    def turn_then_post(self, quarter_turns, width, height):
        turns.append(quarter_turns)
        if len(turns) == 2:                                       # the last queued action, run as the recording ended
            cam = read.Camera()                                   # run_reader's camera, which knows the server
            request = urllib.request.Request(cam.servers[0].url + "action", data=b'{"action": "end_game"}',
                                             headers={"Content-Type": "application/json"})
            try:
                statuses.append(urllib.request.urlopen(request, timeout=5).status)
            except urllib.error.HTTPError as error:
                statuses.append(error.code)
        real_turn(self, quarter_turns, width, height)

    monkeypatch.setattr(read.Reader, "turn", turn_then_post)
    posts = {2: [{"action": "start_game", "decks": "1"}], 12: ["turn_right", "turn_right"]}
    server, _, _ = run_with_page(monkeypatch, tmp_path, posts, ends_after=12)
    # intake closed before the final drain, so End game was refused rather than taken and never done
    assert statuses == [503] and games[0].running is True and server.drain_actions() == []
    assert not (tmp_path / "games").exists()


def test_keys_queued_at_a_recordings_end_each_get_the_frame_as_turned_so_far(monkeypatch, tmp_path):
    sizes = []
    real_turn = read.Reader.turn
    monkeypatch.setattr(read.Reader, "turn", lambda self, quarter_turns, width, height: (
        sizes.append((width, height)), real_turn(self, quarter_turns, width, height))[1])
    run_with_page(monkeypatch, tmp_path, {12: ["turn_right", "turn_right"]}, ends_after=12)
    assert sizes == [(640, 360), (360, 640)]                         # the second turns the already-turned view

    (tmp_path / "save").mkdir()
    run_with_page(monkeypatch, tmp_path / "save", {12: ["turn_right", "save_frame"]}, ends_after=12)
    (saved,) = (tmp_path / "save" / "frames").glob("*.jpg")
    assert cv2.imread(str(saved)).shape[:2] == (640, 360)          # saved as turned: 360 wide, 640 tall


def test_undo_then_end_game_without_a_frame_between_saves_the_cards_as_undone(monkeypatch, tmp_path):
    games = watch_games(monkeypatch, tmp_path)
    posts = {2: [{"action": "start_game", "decks": "1"}], 12: ["undo", "new_round", {"action": "end_game"}]}
    run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)], ends_after=12)
    summary = games[0].last_summary
    # Undo took the king back, so the figures agree with the round New round closed
    assert (summary["counted"], summary["running_read"]) == (0, 0)
    assert [(closed["round"], closed["running"]) for closed in summary["shoe_rounds"]] == [(1, 0)]


def test_new_round_missed_card_end_game_at_a_recordings_end_put_the_mark_in_the_new_round(monkeypatch, tmp_path):
    games = watch_games(monkeypatch, tmp_path)
    posts = {2: [{"action": "start_game", "decks": "1"}],
             12: ["new_round", {"action": "missed", "name": "5D"}, {"action": "end_game"}]}
    run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)], ends_after=12)
    summary = games[0].last_summary
    assert [(mark["kind"], mark["round"]) for mark in summary["marks"]] == [("missed", 2)]
    assert summary["rounds"] == 2
    (table,) = (tmp_path / "games").glob("*.csv")
    assert "missed,,5D,,,2," in table.read_text() and "rounds,2" in table.read_text().splitlines()


def test_a_new_round_a_queued_action_already_counted_is_not_counted_again_by_the_next_frame(monkeypatch, tmp_path):
    games = watch_games(monkeypatch, tmp_path)
    posts = {2: [{"action": "start_game", "decks": "1"}],
             12: ["new_round", {"action": "missed", "name": "5D"}],
             18: [{"action": "end_game"}], 22: ["quit"]}
    run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)])
    summary = games[0].last_summary
    assert [(mark["kind"], mark["round"]) for mark in summary["marks"]] == [("missed", 2)]
    assert summary["rounds"] == 2


def test_a_camera_switch_missed_card_end_game_in_one_batch_put_the_mark_in_the_new_round(monkeypatch, tmp_path):
    games = watch_games(monkeypatch, tmp_path)
    posts = {2: [{"action": "start_game", "decks": "1"}],
             12: [{"action": "switch_camera", "index": "1"}, {"action": "missed", "name": "5D"},
                  {"action": "end_game"}],                         # done at once, with no frame between them
             16: ["quit"]}
    run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)])
    summary = games[0].last_summary
    assert [(closed["round"], closed["running"]) for closed in summary["shoe_rounds"]] == [(1, -1)]
    assert [(mark["kind"], mark["round"]) for mark in summary["marks"]] == [("missed", 2)]
    assert summary["rounds"] == 2


def test_a_count_switch_waits_behind_new_round_so_the_round_closes_in_its_own_system(monkeypatch, tmp_path):
    games = watch_games(monkeypatch, tmp_path)
    posts = {2: [{"action": "start_game", "decks": "1"}],
             12: ["new_round", {"action": "switch_count", "system": "uston_apc"}, {"action": "end_game"}],
             16: ["quit"]}
    server, _, _ = run_with_page(monkeypatch, tmp_path, posts, detect=lambda frame: [Detection("KH", 0.9, 100, 50)])
    # the king closed round 1 in Hi-Lo (-1 over 51/52 decks), not in Uston APC (-3 over 102/52 half-decks)
    assert games[0].last_summary["shoe_rounds"] == [{"shoe": 1, "round": 1, "running": -1, "true": -1.02,
                                                     "hands": 0, "system": "Hi-Lo"}]
    (table,) = (tmp_path / "games").glob("*.csv")
    assert "1,1,-1,-1.02,0" in table.read_text().splitlines()
    assert server.published[-1]["count_system"]["current"] == "uston_apc"      # the switch still happened


def test_the_page_sets_the_decks_and_its_view_toggles_follow_the_keys(monkeypatch, tmp_path):
    posts = {2: [{"action": "set_decks", "decks": "2"}], 3: [{"action": "set_decks", "decks": "9"}],
             4: [{"action": "key", "key": "g"}], 5: [{"action": "placement_numbers"}], 7: ["quit"]}
    server, handled, _ = run_with_page(monkeypatch, tmp_path, posts)

    assert handled == [ord("g"), ord("n"), ord("q")]                  # set_decks presses no key
    decks = [snapshot["decks"] for snapshot in server.published]
    assert decks[1] == 1 and decks[2:] == [2] * (len(decks) - 2)      # set on its post, kept on a bad one
    views = [snapshot["view"] for snapshot in server.published]
    assert views[0] == {"grey_boxes": True, "numbers": False}
    assert views[-1] == {"grey_boxes": False, "numbers": True}         # lit and unlit as the keys toggle them
    flashes = [snapshot["flash"]["text"] for snapshot in server.published if snapshot["flash"]]
    assert "2 decks" in flashes and "decks are 1 to 3, not '9'" in flashes


def test_calibration_steps_from_the_page_move_the_template_and_bad_ones_are_refused(tmp_path, capsys):
    reader = read.Reader(read.CardTracker(), read.SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json",
                         tmp_path / "frames")
    assert not read.calibrate(reader, {"action": "calibrate", "do": "snap"})        # nothing open yet
    read.page_action({"action": "calibrate", "do": "start"}, reader, None, None, None, None)
    session = reader.calibrating
    assert read.calibrate(reader, {"action": "calibrate", "do": "pose", "x": "300", "y": "170", "span": "90",
                                   "rotation": "0.1"})
    assert (session.pose.x, session.pose.y, session.pose.span, session.pose.rotation) == (300, 170, 90, 0.1)
    assert not read.calibrate(reader, {"action": "calibrate", "do": "pose", "x": "left"})
    assert read.calibrate(reader, {"action": "calibrate", "do": "tool", "tool": "perspective"})
    corners = "250,120,350,120,355,230,245,230"
    assert read.calibrate(reader, {"action": "calibrate", "do": "corners", "points": corners})
    assert session.corners[2] == (355.0, 230.0) and session.measured["outline"]
    assert not read.calibrate(reader, {"action": "calibrate", "do": "corners", "points": "1,2,3"})
    assert not read.calibrate(reader, {"action": "calibrate", "do": "wiggle"})
    read.page_action({"action": "calibration_mode", "mode": "manual"}, reader, None, None, None, None)
    read.page_action({"action": "calibration_lock"}, reader, None, None, None, None)
    assert reader.calibration.mode == "manual" and reader.calibration.locked
    read.page_action({"action": "calibrate", "do": "cancel"}, reader, None, None, None, None)
    assert reader.calibrating is None
    assert "ignored calibration step 'wiggle'" in capsys.readouterr().out


def test_the_game_bar_gives_card_positions_in_the_frame_the_page_shows_after_a_nudge(tmp_path):
    from cardReader.cardGeometry import Similarity
    from cardReader.gameLog import GameLog
    tracker = read.CardTracker(TrackerConfig(confirm_seconds=2 * FRAME))
    reader = read.Reader(tracker, read.SeatLayout(3, 640, 360), Hud(), tmp_path / "seats.json", tmp_path / "frames")
    for _ in range(4):
        reader.process(np.zeros((360, 640, 3), np.uint8), [Detection("KH", 0.9, 200.0, 250.0, (195, 243, 205, 257))])
    game = GameLog(running=True)
    reader.calibration.registration = Similarity(1.0, 0.0, 30.0, -20.0)   # image -> reference: the camera moved
    (card,) = read.game_snapshot(game, reader)["cards"]
    assert (card["x"], card["y"]) == (round(reader.tracker.round[0].x - 30), round(reader.tracker.round[0].y + 20))
