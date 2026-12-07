# Patch notes: Phase 05, the calibration template

## For users
Settings has a new Calibration row with Auto, Hybrid and Manual modes, and Calibrate, Lock and Reset. Calibrate pauses the video and lays a card template over it. Drag, turn and size the template onto one card, then press Snap to fit it to the card's corners. Perspective mode moves each outline corner on its own for a tilted camera. A solid line was measured on the table; a dashed line is assumed. The toolbar shows the measured error in pixels with good, check or poor. The status bar shows the calibration, in amber when it is held. Counting is unchanged.

## For developers
- Adds `cardReader/calibrationTemplate.py`. It holds the template session, snapping and Perspective corners.
- Snapping uses only boxes inside each anchor's search circle, so an identical card elsewhere is ignored.
- `cameraModel` adds `invert`, `scaled`, `units_per_pixel`, `refine` and `auto_perspective`.
- `Calibration` gains `base`, `template` and `held`.
- The Reader gains start, apply, cancel, last good, mode, lock and reset methods. Apply saves to `data/cameras.json`.
- `read.py` handles the new page actions and holds the paused frame while calibrating.
- The snapshot adds a `calibration` section. The page adds the row, toolbar, template drawing and status item.
- A first tilt formula was off by 3% at the frame edges. It now uses the exact homography scale law.

## Checks
Ruff passes. 1317 tests pass. The recording replays with identical events at one and two decks. Automatic calibration on it matches the measured card size to 0.1 pixels across the frame. A headless browser showed the template, snapping and Perspective mode drawing as designed.

## Known gaps
Apply does not yet re-map seat zones when the reference view changes. This matters once camera motion is measured.
