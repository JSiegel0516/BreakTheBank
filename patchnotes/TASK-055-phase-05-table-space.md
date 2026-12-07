# Patch notes: Phase 05, table space and camera transforms

## For users
Reading and counting are unchanged. The reader now tracks cards in a fixed view of the table. A later update will use it to keep seats and cards in place when the camera is nudged. Named camera setups can be saved to a local file that is never committed.

## For developers
- Adds `cardReader/cameraModel.py` with affine and homography transforms beside the existing similarity.
- It fits each from point pairs. The homography uses the direct linear transformation, or random sample consensus (RANSAC) for outliers.
- `choose_model` picks the simplest model the points support. A general model needs two spare points and a clearly lower error.
- `Calibration` holds the mode, lock, card profile, registration, perspective and quality.
- The reader maps every box into the reference view before tracking. The overlay, zone editor and zone preview map back.
- The registration is the identity, so nothing is mapped yet.
- Camera profiles save to `data/cameras.json`. A loaded profile reports a changed frame size or card span.
- A degenerate four-point set did not raise an error. The check now counts the missing ninth singular value.

## Checks
Ruff passes. 1299 tests pass. The live recording replays with identical events at one and two decks. Processing stays at 0.19 milliseconds per frame. Mapping one box takes 2.2 microseconds for a similarity and 8.7 for a homography.

## Known gaps
Nothing estimates the registration yet. The calibration template and camera motion compensation follow.
