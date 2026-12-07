# Phase 05: hybrid calibration and camera support

Status: in progress. TASK-055 (table space and transforms) is done. TASK-056 (the calibration template) and
TASK-057 (camera motion compensation) follow. Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) B-009.

## Plan

Let the reader work in a fixed table space, so that a nudged camera or a tilted view does not move the seat
zones, the cards or the distance thresholds. Calibration is hybrid: a manual template gives the base, and
automatic estimates refine it only within limits.

Decisions (user, 2026-12-07):

- The camera is fixed but sometimes nudged.
  - Stage 1 (translation, rotation and zoom) and Stage 2 (static tilt) are built.
  - Stage 3 (dynamic perspective) is built only if measurements call for it.
- Three pull requests: table space (TASK-055), the template (TASK-056), then motion (TASK-057).
- The camera model is chosen by evidence: a similarity by default, then an affine, then a homography.
- Motion compensation is measured on synthetic video with known transforms.
- The interface:
  - a Calibration row in Settings, and a toolbar under the video while calibrating;
  - the template's outline white and its seed rectangle yellow, solid where measured and dashed where assumed;
  - quality as measured numbers, with the words good, check and poor only from the thresholds below;
  - a status-bar item in play ("cal hybrid 2.1 px"), amber while calibration is held.

## Evidence

On `RECORD` (3840×2160), the fitted span plane runs from 277 px on the left of the table to 295 px on the
right. That is a 6% change across the frame, so the tilt is mild. A similarity is nearly enough, and a
homography is a small correction.

## Three layers

| Layer | Maps | Held in | Used for |
|---|---|---|---|
| Card geometry | seed diagonal units to the card | `cardProfiles.yaml` (Phase 02) | reconstruction, the template |
| Camera perspective | the reference view to the table plane, in mm | `Calibration.perspective` | metric geometry, the template, diagnostics |
| Scene registration | the current frame to the reference view | `Calibration.registration` | everything the tracker sees |

The reference view is the frame as it was when calibration was applied. Each frame's boxes are mapped
through the registration before the tracker sees them. So the tracker, the seat zones and every pixel
threshold work in the reference view, and stay still when the camera is nudged. The overlay, the zone
editor and the page's zone preview map back through the inverse.

The registration is the identity until TASK-057 estimates it. With the identity, nothing is mapped and
`RECORD` replays unchanged.

## TASK-055: table space and transforms

`cardReader/cameraModel.py`:

- `Affine` and `Homography`, beside Phase 02's `Similarity`, each with `forward` and `inverse`.
- Estimators:
  - `fit_similarity`: weighted Umeyama, without reflection (2 points or more);
  - `fit_affine`: least squares (3 points or more, not in a line);
  - `fit_homography`: normalised DLT, the direct linear transformation (4 points or more, no 3 in a line),
    or OpenCV's RANSAC (random sample consensus) when `ransac_px` is given.
  - A degenerate set raises `ValueError`.
- `choose_model` picks the simplest model the points support. A more general model is chosen only when:
  - there are at least 2 spare points beyond its minimum, so it cannot fit noise exactly;
  - its RMS (root mean square) error is below 0.7 of the simpler model's;
  - and its RMS is at least 0.5 px lower.
- `Calibration` holds the mode (auto, hybrid or manual), the lock, the card profile, the reference frame size,
  the registration, the perspective, the quality and the last good state.
  - `to_reference_detection` maps a box's centre, and its box as the bounds of its four mapped corners.
- Camera profiles are saved by name in `data/cameras.json`, which is git-ignored like `seats.json`.
  - A new session starts uncalibrated.
  - `incompatibilities` checks a loaded profile against the current frame size and the measured card span
    (within 15%), and lists each mismatch.

### Quality thresholds

The reprojection error is the RMS distance between the fitted anchors and where the model puts them.

| Word | Reprojection RMS | Reason |
|---|---|---|
| good | 3 px or less | within a corner box's centre jitter |
| check | over 3 px, up to 8 px | about a quarter of a corner box at 1920 wide |
| poor | over 8 px | a seat-zone edge could move by a card's corner |

The number is always shown. The word only summarises it.
