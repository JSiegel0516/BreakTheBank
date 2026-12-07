# Patch notes: Phase 02, corner-index orientation measured

## For users
Reading and counting behave as before. A new benchmark, `benchmark.py --orientation`, measures four ways to tell which way a corner index faces from the image. They are accurate on rendered card art. On real photos, one index in ten is off by 20 degrees or more, so the reader does not use them yet. The team deck profile is measured again from the rank's centre, the part the detector boxes.

## For developers
- `cardReader/seedOrientation.py` adds four methods: PCA (principal component analysis), image moments, a minimum-area rectangle and template matching.
- Each method returns an `Orientation` with an angle, a direction flag and a score.
- `benchmark.py` gains `synthetic_index_samples`, `real_index_samples` and `orientation_rows`.
- `calibrate.py --from-art` now measures seeds from the rank's centre. It used the centre of rank and suit together.
- `cardProfiles.yaml` updates `team_deck` to 0.576 by 0.818.
- `docs/vision/PHASE_02.md` records the results, the decision and the Phase 03 recommendations.

## Checks
Ruff passes. 1240 tests pass and 7 are skipped. Every scripted scene still scores perfectly. On 2,026 real index boxes, the best axis method has a 90th-percentile error of 19.9 degrees. Templates face the right way 88% of the time, at 10 milliseconds per box.

## Known gaps
Image orientation misses both gates: 10 degrees and 95%. Synthetic training labels cover rank and suit, while real labels cover the rank only.
