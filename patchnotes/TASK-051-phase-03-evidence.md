# Patch notes: Phase 03, robust card size and detector evidence

## For users
With a tilted camera, cards nearer the camera look bigger. The reader now expects that and keeps such cards whole. Two copies of a card, each showing one corner for a long time, no longer mislead the reader about card size. Two new benchmark modes report how trustworthy the model's confidence is and which box-merging settings work best. Reading and counting otherwise behave as before.

## For developers
- `cardReader/spanModel.py` keeps span samples with their positions. It estimates the median, a robust sigma and, for a tilted camera, a RANSAC (random sample consensus) plane.
- Samples from validated cards outvote lone pairs.
- `CardTracker` fits a pair within three sigmas of the local span. `same_card_dist` takes the point it is asked for.
- `Detector.scored` returns each box's full class scores. `Detector.raw_predictions` and `to_frame` support it.
- `benchmark.py --calibration` measures calibration and fusion. `--nms` compares suppression variants.
- Two new scenes cover a tilted camera and false lone pairs.
- `docs/vision/PHASE_03.md` records the findings.

## Checks
Ruff passes. 1251 tests pass and 9 are skipped. All 41 scene runs score perfectly; on the previous release the two new scenes each counted a card twice. Raw confidence is underconfident, and Platt scaling cuts calibration error from 0.168 to 0.006. Fusing reads matched the vote exactly. The current suppression setting was already the best.

## Known gaps
Class scores are not used live, since fusion did not help. The dataset file names an old folder.
