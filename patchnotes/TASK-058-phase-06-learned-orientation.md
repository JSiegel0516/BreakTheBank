# Patch notes: Phase 06, learned corner orientation

## For users
Reading and counting are unchanged. This phase tested whether machine learning could improve card tracking. A small neural network now reads which way a corner index faces far better than the old image methods. It still is not used live: even perfectly known angles did not reduce tracking failures in the test scenes. The study and its tools stay for a future retest on real video.

## For developers
- Adds `cardReader/learnedOrientation.py`. It builds crops with exact directed truth from cards labelled twice, and splits photos by time burst.
- It trains HOG (histogram of oriented gradients) features with support vector regression, and a small convolutional neural network (CNN).
- `train.py --orientation` fits both models and compares them with the classical methods on held-out bursts. It saves them in `models/orientation/`, which git ignores.
- `replay.py --scenarios --angles none|true|learned` replays the scenes with angles on the boxes. The learned errors come from the saved report.
- Angle errors use their own random stream. Sharing the noise stream had changed which boxes were dropped.
- `docs/vision/PHASE_06.md` records the deficiency review, the pairing feature list and dataset method, and the deferrals.

## Checks
Ruff passes. 1341 tests pass. On 344 held-out real crops, the CNN reaches a 90th-percentile error of 3.9 degrees. It faces the right way 99.4% of the time, at 0.11 milliseconds per box. Classical methods reach 16.3 degrees and 87.2%. Over 540 noisy scene runs, failures go from 20 without angles to 21 with the CNN, and 21 with perfect angles. The recording replays with identical events.

## Known gaps
The models were trained on one deck's photos from one day, not on live camera crops.
