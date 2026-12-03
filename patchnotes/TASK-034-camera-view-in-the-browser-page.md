# Patch notes: Camera view in the browser page

## For users
- The browser page now shows the live video beside the count, hands, and cards left.
- Stream buttons under the video choose Full, Half, or Quarter size.
- A smaller size costs the reader less time and sends less data. Detection still uses the full frame.
- Keys typed on the page now act as they do in the window.
- K still folds the keys list, and Q asks before quitting.
- A new setting, STREAM_SCALE, sets the starting size.

## For developers
- `cardReader/sidebar/server.py` adds a `/video` route that streams MJPEG (Motion JPEG, one JPEG image per frame).
- The server also gains `publish_frame()` and a `watching` flag.
- `read.py` adds `VideoStream`, which shrinks and encodes each drawn frame.
- The reader encodes frames only while a page has the video open.
- `page_keys()` takes a new `stream` argument and handles the `key` and `stream_scale` actions.
- `page_key_code()` turns a browser key name into the window's key code.
- `build_snapshot()` takes a `stream` dict and reports `stream_ms` in its timing.
- The stage timer gains a `stream` stage.
- `cardReader/sidebar/page.html` adds the video column, the size buttons, and key forwarding.
- The page's sections follow their column's width through a container query.

## Checks
- Ruff, the linter, reports no problems. All 937 tests pass.
- A live run on a test video showed the video in headless Chrome.
- Half switched the stream to 960 by 960 pixels.
- Typing r on the page started a new round.
- On the M4 Pro, one 1080p frame took 3.0, 0.7, and 0.2 milliseconds to encode at Full, Half, and Quarter.

## Known gaps
- Safari, a phone, and a live camera are not tested yet.
- Zone editing still needs the separate video window.
