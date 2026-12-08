# Patch notes: Phase 07 part B, final validation

## For users
Fixes a bug that could show a phantom card. With two decks, dealing a second identical card could put it in a hand twice. The count was right, but the hand showed an extra copy until the next round. A new guide section explains which calibration tool to use and what to do when something looks wrong.

## For developers
- `replay.py --phases` replays the same inputs on every phase's merged code, in temporary git worktrees, and scores them alike.
- `cardReader/phaseReplay.py` runs inside each worktree against that phase's own replay code.
- `cardReader/detectionLog.py` adds `trace_from_dict`, which reads traces from older phases too.
- The span model's tilt plane caused the phantom card. One card measured twice in one place gave a plane steep enough to reject a true pair elsewhere. `cardReader/spanModel.py` now merges measurements within half a span into one place before fitting.
- The audit removes code nothing calls: `pair_fit`, `IMAGE_TO_TABLE`, an unused colour and `deck.display`. It also drops the `pathlib` backport from the dependencies.
- `docs/vision/ARCHITECTURE.md` maps the pipeline, the algorithm choices, the limits and future work.
- Benchmark entry B-014 and the end of `docs/vision/PHASE_07.md` record the final results.

## Checks
Ruff passes. 1,367 tests pass and 58 are skipped. Across 540 perturbed scene runs, failing runs fall from 253 in the original reader to 20 now. Duplicate counts fall from 19 to 0. The recording, every scene, the 540 runs and the camera scenes are unchanged by the fix. Nine headless browser checks of the page pass.

## Known gaps
No annotated real gameplay video exists, so gameplay accuracy is measured on scripted scenes only.
