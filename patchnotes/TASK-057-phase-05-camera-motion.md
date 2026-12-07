# Patch notes: Phase 05, camera motion compensation

## For users
The reader now follows a nudged or knocked camera from the table's own texture. Seats and cards stay where they are on the table, and the overlay follows. A sudden jump is taken only after three frames agree on it. When too little of the table is visible, the last good position is kept and the status bar shows "held" in amber. Lock in Settings freezes it. A setting turns it off.

## For developers
- Adds `cardReader/sceneRegistration.py`. It follows keyframe features into each frame with optical flow, with ORB (oriented FAST and rotated BRIEF) matching to recover from large jumps.
- RANSAC (random sample consensus) separates the table from hands and cards. The camera model is chosen by evidence.
- Adds `cardReader/sceneVideo.py`, a drawn table with card art seen through a known camera.
- `replay.py --motion` scores each synthetic scene without and with compensation.
- The Reader takes a `motion` flag; `read.py` passes the new `MOTION_COMPENSATION` setting.
- Apply previously made the paused frame the reference view, which would misplace zones after a nudge. Apply now maps the template through the registration at the pause.
- The Game bar sends card positions in the shown frame's pixels.
- ORB matches alone covered too little of the table. They now only seed a second optical-flow pass.

## Checks
Ruff passes. 1332 tests pass. On synthetic nudges, the registration error stays under 0.2 pixels. A one-frame knock is held two frames, then followed. Compensation removes the wrong seat in three scenes. Registration takes about 6 milliseconds a frame at 4K. The live recording replays with identical events.

## Known gaps
Only synthetic video tests the registration: recordings hold no pictures. Plain felt may have too little texture.
