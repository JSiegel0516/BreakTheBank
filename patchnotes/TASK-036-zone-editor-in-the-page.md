# Patch notes: Zone editor in the page

## For users
- Player zones can now be edited by dragging on the browser page's video.
- Every gesture works as in the window: reshape, add or remove corners, move, and reset.
- A pencil "Edit zones" button on the Stream bar starts editing.
- While editing, the button turns yellow and reads "Save zones". Pressing it saves.
- The E key and a new E button under Keys do the same.
- A strip under the video lists the mouse controls while editing.
- The page shows the dragged zone in yellow at once, before the video catches up.
- Zones save to the seats file when editing ends, as before.

## For developers
- The snapshot gains `editing`: the frame size, the handle radius, and each zone's corners.
- It is `None` when not editing.
- `BUTTONS` gains `edit_zones`, which presses `e`.
- `read.py` adds `zone_mouse()`, which passes page drags to `ZoneEditor.on_mouse`.
- `page_keys()` handles the new `zone_mouse` action.
- `cardReader/sidebar/page.html` converts pointer positions to frame pixels and sends them in order.
- Moves still waiting to be sent merge into the newest one.
- The page copies the editor's hit rules to draw its SVG (Scalable Vector Graphics) preview.
- The edit help moves from the Hands section to the strip under the video.

## Checks
- Ruff, the linter, reports no problems. All 944 tests pass.
- A live run in headless Chrome used a test video and a copy of the seats file.
- It started editing, dragged a dealer corner, and right-clicked a zone to reset it.
- The preview and the reader agreed on the moved corner, at 1228 by 658.
- Saving wrote the new corner to the file. The browser console showed no errors.

## Known gaps
- Safari, touch screens, and a live camera are not tested yet.
