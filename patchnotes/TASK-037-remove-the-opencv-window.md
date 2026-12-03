# Patch notes: Remove the OpenCV window

## For users
- The reader now has one screen: the browser page. The separate video window is gone.
- Running `python read.py` serves the page and opens it in your default browser.
- The `--web` option is removed, since the page is always on.
- `--no-display` now runs fully headless, with no page. Use it to log a video file.
- The V key (sidebar view) and the L key (legend) are removed. The page already shows both.
- The video's bottom bar lists the E key for editing zones.
- `--list-cameras` still opens its own small preview window.

## For developers
- `read.py` drops the window, its key and mouse loop, `wait_key_draining_mouse`, and `EDIT_MOUSE_MS`.
- `start_web()` now opens the page with `webbrowser.open`.
- The loop draws and encodes a frame only while a page shows the video.
- `cardReader/hud.py` loses the pixel sidebar: views, tabs, legend, grid, and hands.
- `Hud.draw()` drops its `count`, `dealt`, `splits`, and `sidebar` arguments.
- `Reader.handle_key()` no longer handles V and L.
- The page's key group for E and S is renamed from "window" to "more".
- Tests now type keys through a fake page server instead of a mocked window.

## Checks
- Ruff, the linter, reports no problems. All 876 tests pass.
- The count is lower because tests of the removed sidebar are gone.
- A live run in headless Chrome served the page with no window.
- It showed the video and turned the view both ways.
- It edited, reset, and saved zones. The browser console showed no errors.

## Known gaps
- Safari and a live camera are not tested yet.
