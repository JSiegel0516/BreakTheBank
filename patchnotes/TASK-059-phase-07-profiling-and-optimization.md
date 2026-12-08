# Patch notes: Phase 07 part A, profiling and optimization

## For users
The detector now runs on the Apple GPU (graphics processing unit) by default, not silently on the CPU (central processing unit). A 4K frame takes 38 milliseconds instead of 67: 26 frames per second instead of 15. The cards found are identical. A new `--profile` option times every stage of every frame. Counting, tracking and the page are unchanged.

## For developers
- `cardReader/detector.py` adds `best_device()`, used when no device is named. Its `profiled()` call times the YOLO (You Only Look Once) model's three steps.
- The tracker reruns each pairing margin on its own group of corners only. It also caches the index size until a new box arrives. The worst crowded frame drops from 13.7 to 4.6 milliseconds.
- `TrackerConfig.ablate` switches components onto simpler paths for replay. It is always empty live.
- `replay.py` adds:
  - `--suite`, the 540 perturbed scene runs;
  - `--ablate`;
  - frame faults: skipped, repeated and late frames, seeks, speed and resets;
  - `--calibration`, a check on cards the fit never saw;
  - `--motion --video`, which writes test clips.
- `cardReader/profiling.py` adds stage statistics, memory figures and the run's environment.
- `docs/vision/PHASE_07.md` and benchmark entry B-013 record the results. Debt TD-25 is fixed. TD-32, TD-33 and TD-34 are new.

## Checks
Ruff passes. 1,363 tests pass and 58 are skipped. The recording replays with identical events at one and two decks. Scene scores and the 540 perturbed runs are unchanged. On 320 validation photos, the GPU finds exactly the corners the CPU finds.

## Known gaps
Profiling used synthetic video on one machine. GPU utilization is not measured: macOS needs root for it. Hand-placed perspective corners on one card give large errors on far cards (TD-33).
