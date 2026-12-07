# Phase 05: hybrid calibration and camera support

Status: in progress. TASK-055 (table space and transforms) and TASK-056 (the calibration template) are done.
TASK-057 (camera motion compensation) follows. Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) B-009
and B-010.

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
| Camera perspective | the reference view to the table plane, in card units | `Calibration.perspective` | metric geometry, the template, diagnostics |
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

## TASK-056: the calibration template

Table units are seed diagonals of the card profile, centred on the reference card. Profiles hold no physical
size, so millimetres would be a guess.

### The page

- Settings has a Calibration row:
  - the mode: Auto, Hybrid (the default) or Manual;
  - Calibrate, Lock and Reset;
  - the status, such as "hybrid, locked, 2.1 px error, 2 of 2 anchors, good".
- Calibrate pauses the video on the current frame and shows a toolbar under it:
  - the tools: Locked (review only), Editable (move, rotate, scale) and Perspective (move each outline corner);
  - Snap, Reset and Last good;
  - x, y, angle and scale fields;
  - the measured quality and the last snap's checks;
  - Cancel and Apply.
- The template is an SVG drawing over the paused frame:
  - the card outline in white, the seed rectangle and its diagonal in yellow;
  - each solid when measured on this table, dashed when assumed;
  - round anchor handles with dashed search circles, a rotate knob above, scale squares at the corners.
- The status bar shows "cal hybrid 2.1 px", in amber while the calibration is held.

### Snapping (`cardReader/calibrationTemplate.py`)

- Only boxes inside the search circles (a quarter of the span around each anchor) are used. So a second
  card of the same name elsewhere is never used.
- One card name must have a box in both circles. With a calibrated `span_per_index`, their distance must fit
  the boxes' size. Without one, the boxes must be smaller than their distance.
- The two centres are fitted by weighted Umeyama (weights are the boxes' confidences).
- Two points fit a similarity exactly, so the snap reports independent checks instead:
  - the two boxes' size ratio (the snap is refused below 1 minus the profile's tolerance);
  - the span against `span_per_index`, when calibrated;
  - how far the snap moved the template.
- The reprojection error is measured where it means something: a template placed by hand, and Perspective
  corners against the seed boxes.

### Apply, Last good and modes

- Apply makes the template the perspective and the manual base. It saves the calibration as "last good" in
  `data/cameras.json`. Lock refuses Apply.
- Last good restores that template, in a later session too. It warns when the frame size or the card span
  no longer fits.
- Automatic refinement runs every 30 frames on validated spans only (never unvalidated same-name pairs):
  - Auto, or Hybrid with no manual base: the perspective follows the span and its tilt plane.
  - Hybrid with a base: the base is rescaled when the span is within 10% of it. Otherwise the calibration
    is held (amber).
  - Manual, or locked: never changed.
- The tilt plane becomes a homography with linear scale k / w^1.5, so span(p) = w^1.5 / k. On `RECORD`
  it reproduces the plane's span to 0.1 px across the frame (B-010).

### Left for TASK-057

- Apply takes the paused frame as the reference view. Once the registration is no longer the identity,
  Apply must also map the zones into the new reference.
- `replay.py` skips calibration actions. They do not change tracking until the registration moves.
