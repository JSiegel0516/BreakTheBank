"""A small local web server for the browser dashboard, run from a daemon thread.

    server = SidebarServer("127.0.0.1", 8765)   # serves straight away; OSError if the port is taken
    print(server.url)
    server.publish(snapshot)                     # once per frame, from the reader loop
    if server.watching:
        server.publish_frame(jpeg)               # the drawn frame as JPEG bytes, for the page's video
    for action in server.drain_actions(): ...    # what the page posted since the last call, as dicts
    last = server.stop_actions()                 # before stopping: take no more, and get what was taken
    server.close()

Routes:
    GET /          page.html
    GET /Inter-Regular.woff2
                   the page's font, bundled so the page needs no network
    GET /events   a Server-Sent Events stream: each event is one "data:" line of snapshot JSON
    GET /video    the live video as MJPEG (Motion JPEG): one multipart/x-mixed-replace response
                   holding a JPEG part per published frame, which an <img> shows as video
    GET /games/<name>.png
                   a saved game summary from games_dir (a plain file name only; 404 otherwise,
                   and for trend.png, the cross-game accuracy chart that evaluate.py --games saves there)
    POST /action   a JSON object with an "action" name and optional string fields, such as
                   {"action": "new_round"} or {"action": "rename_seat", "seat": "P1", "name": "Ann"},
                   queues it for drain_actions; 204 when queued, 400 for any other body, 503
                   when the queue is full or stop_actions has run (the reader is stopping).
                   Only a JSON body is taken: a browser will not send one from another site
                   without asking first, which this server never allows, so other web pages
                   cannot press buttons.

publish sends a snapshot to every open page only when it differs from the last one
sent, leaving "timing" out of the comparison, plus a heartbeat every HEARTBEAT_SECONDS
so the fps stays live. An idle table sends about two events a second. A page that
opens gets the last snapshot sent straight away. A page more than QUEUE_SIZE events
behind skips the newest until it catches up; the next heartbeat brings it up to date.

A video stream sends the newest frame each time it is ready for one, so a slow viewer
skips frames instead of falling behind. A new viewer gets the last frame published straight
away. `watching` says whether any video stream is open, so the reader encodes frames only
then. A stream closed while no frames come is only noticed at the next frame.
"""
from __future__ import annotations

import contextlib
import json
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("page.html")
FONT = Path(__file__).with_name("Inter-Regular.woff2")  # the page's typeface, SIL Open Font License (Inter-OFL.txt)
HEARTBEAT_SECONDS = 0.5  # an unchanged snapshot is sent again this often
KEEPALIVE_SECONDS = 1.0  # a stream with nothing to send writes a comment this often, to notice a closed page
QUEUE_SIZE = 64          # events waiting per page, and actions waiting for the reader
MAX_ACTION_BYTES = 1024  # a longer POST /action body is refused
STREAM_SCALES = {"full": 1.0, "half": 0.5, "quarter": 0.25}  # the page's video sizes, as a share of the frame's
BOUNDARY = "frame"  # separates the JPEG parts of the /video response
GAME_PNG = re.compile(r"/games/([A-Za-z0-9_.-]+\.png)")  # a summary's file name, no folders
# evaluate.py --games saves this cross-game accuracy chart, games' labels and scores, in games_dir; it is no
# game summary, so the page never serves it, in any case of its name (a folder may ignore case)
TREND_PNG = "trend.png"


class SidebarServer:
    def __init__(self, host: str, port: int, games_dir: Path | None = None):
        """Start serving on host:port (port 0 picks a free one). Raises OSError if the port is taken.
        games_dir: the folder of saved game summaries served at /games/; None serves none."""
        self.games_dir = games_dir
        self._clients: list[queue.Queue] = []
        self._actions: queue.Queue = queue.Queue(QUEUE_SIZE)
        self._taking_actions = True  # False once stop_actions has run; _intake guards it and every put
        self._intake = threading.Lock()
        self._lock = threading.Lock()
        self._last_state: str | None = None  # the last snapshot sent, without "timing"
        self._last_message: str | None = None
        self._last_sent = 0.0
        self._closing = threading.Event()
        self._new_frame = threading.Condition()  # guards the three below; video streams wait on it
        self._frame: bytes | None = None
        self._frame_number = 0
        self._viewers = 0
        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self._httpd.daemon_threads = True
        self._httpd.sidebar = self
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        """The page's address on this computer."""
        host, port = self._httpd.server_address[:2]
        if host == "0.0.0.0":
            host = "localhost"
        return f"http://{host}:{port}/"

    def publish(self, snapshot: dict):
        """Send snapshot to every open page if it changed, or if the heartbeat is due."""
        state = json.dumps({key: value for key, value in snapshot.items() if key != "timing"})
        now = time.monotonic()
        if state == self._last_state and now - self._last_sent < HEARTBEAT_SECONDS:
            return
        message = json.dumps(snapshot)
        with self._lock:
            self._last_state, self._last_message, self._last_sent = state, message, now
            for client in self._clients:
                with contextlib.suppress(queue.Full):
                    client.put_nowait(message)

    @property
    def watching(self) -> bool:
        """True while at least one page has the video open."""
        with self._new_frame:
            return self._viewers > 0

    def publish_frame(self, jpeg: bytes):
        """Send one JPEG image to every open video stream, replacing any frame not sent yet."""
        with self._new_frame:
            self._frame, self._frame_number = jpeg, self._frame_number + 1
            self._new_frame.notify_all()

    def drain_actions(self) -> list[dict[str, str]]:
        """The actions posted since the last call, oldest first, each the body as posted: "action"
        and any other string fields. Names and fields are not checked."""
        actions = []
        while True:
            try:
                actions.append(self._actions.get_nowait())
            except queue.Empty:
                return actions

    def stop_actions(self) -> list[dict[str, str]]:
        """Stop taking actions and return every one taken and not yet drained, oldest first: the cutoff
        and the drain are one step, so each action the page got a 204 for is returned here or by an
        earlier drain_actions, and each posted after gets 503. For the reader's last actions before it
        stops (a recording's end)."""
        with self._intake:
            self._taking_actions = False
            return self.drain_actions()

    def _take_action(self, action: dict[str, str]) -> bool:
        """Queue one posted action for drain_actions. False when it is refused: the queue is full, or
        stop_actions has run."""
        with self._intake:
            if not self._taking_actions:
                return False
            try:
                self._actions.put_nowait(action)
            except queue.Full:
                return False
            return True

    def close(self):
        """Stop serving and end every open stream."""
        self._closing.set()
        with self._new_frame:
            self._new_frame.notify_all()
        self._httpd.shutdown()
        self._httpd.server_close()

    def _subscribe(self) -> queue.Queue:
        """A new page's queue of messages, starting with the last snapshot sent."""
        client = queue.Queue(QUEUE_SIZE)
        with self._lock:
            if self._last_message is not None:
                client.put_nowait(self._last_message)
            self._clients.append(client)
        return client

    def _unsubscribe(self, client: queue.Queue):
        with self._lock:
            self._clients.remove(client)

    def _count_viewer(self, change: int):
        with self._new_frame:
            self._viewers += change

    def _next_frame(self, after: int) -> tuple[bytes | None, int]:
        """The newest frame and its number once one newer than number `after` is published.
        (None, after) if none comes within KEEPALIVE_SECONDS or the server is closing."""
        with self._new_frame:
            self._new_frame.wait_for(lambda: self._frame_number > after or self._closing.is_set(),
                                     timeout=KEEPALIVE_SECONDS)
            if self._frame_number > after and not self._closing.is_set():
                return self._frame, self._frame_number
            return None, after


def _is_action(body) -> bool:
    """Whether a decoded POST /action body is an object with an "action" and only string values."""
    if not isinstance(body, dict) or "action" not in body:
        return False
    return all(isinstance(value, str) for value in body.values())


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (the name http.server calls)
        path = self.path.split("?")[0]
        if path == "/":
            self._file(PAGE, "text/html; charset=utf-8")
        elif path == f"/{FONT.name}":
            self._file(FONT, "font/woff2")
        elif path == "/events":
            self._events()
        elif path == "/video":
            self._video()
        elif (match := GAME_PNG.fullmatch(path)) and self._game_png(match[1]):
            pass
        else:
            self.send_error(404)

    def do_POST(self):  # noqa: N802 (the name http.server calls)
        if self.path.split("?")[0] != "/action":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415, "send the action as JSON")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if not 0 < length <= MAX_ACTION_BYTES:
            self.send_error(400, f"the body must be 1 to {MAX_ACTION_BYTES} bytes")
            return
        try:
            action = json.loads(self.rfile.read(length))
        except ValueError:
            action = None
        if not _is_action(action):
            self.send_error(400, 'send {"action": "<name>"}, with any other fields as strings')
            return
        if not self.server.sidebar._take_action(action):
            self.send_error(503, "the reader is not taking actions")
            return
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass  # the terminal is kept for card events

    def _game_png(self, name: str) -> bool:
        """Serve a saved summary PNG; False (nothing sent) when there is no such file, and for TREND_PNG."""
        games_dir = self.server.sidebar.games_dir
        if (games_dir is None or name.startswith(".") or name.casefold() == TREND_PNG
                or not (games_dir / name).is_file()):
            return False
        self._file(games_dir / name, "image/png")
        return True

    def _file(self, path: Path, content_type: str):
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _events(self):
        sidebar: SidebarServer = self.server.sidebar
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        client = sidebar._subscribe()
        try:
            while not sidebar._closing.is_set():
                try:
                    chunk = f"data: {client.get(timeout=KEEPALIVE_SECONDS)}\n\n"
                except queue.Empty:
                    chunk = ": keepalive\n\n"
                self.wfile.write(chunk.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page was closed or reloaded
        finally:
            sidebar._unsubscribe(client)

    def _video(self):
        sidebar: SidebarServer = self.server.sidebar
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        sidebar._count_viewer(+1)
        sent = 0
        try:
            while not sidebar._closing.is_set():
                jpeg, number = sidebar._next_frame(sent)
                if jpeg is None:
                    continue
                header = f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                self.wfile.write(header.encode() + jpeg + b"\r\n")
                self.wfile.flush()
                sent = number
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page was closed or reloaded, or stopped the video
        finally:
            sidebar._count_viewer(-1)
