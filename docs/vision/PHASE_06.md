# Phase 06: advanced machine learning

Status: done (2026-12-07): TASK-058. No learned model is deployed. Results:
[BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) B-012.

## Plan

Find out whether learned seed compatibility or learned orientation measurably beats the geometric and
statistical pipeline, and deploy a model only on end-to-end evidence. The YOLO detector stays as it is.

Decisions (user, 2026-12-07):

- Scope: an orientation study. Seed compatibility gets a feasibility study, a feature specification and a
  dataset method; its training is deferred.
- No new libraries: torch for the CNN, OpenCV for HOG and the SVM, numpy for the rest.
- A model that passed would ship off by default. After the results, the user chose not to wire the CNN in.

## Remaining deficiencies (the implementation gate)

| Plan's trigger | Evidence | Learned model justified? |
|---|---|---|
| Persistent incorrect seed association | Every scripted scene passes. The 20 of 540 perturbed runs that fail are `stacked_twins` (10), `occluded_twins` (4), `hand_slide` (3) and 3 others under noise: identity and timing (TD-26 to TD-28), not pairing. | No |
| Unreliable seed orientation | Classical methods fail on real photos (TD-20, B-004) | Yes: studied below |
| Poor scale estimation | The span model (Phase 03) tracks card size per table region; `RECORD` fits a plane to 0.1 px (B-010) | No |
| Difficult overlapping cards | `stacked_twins` fails because the lower card is never seen; no evidence can recover it | No |
| Classification ambiguity | Class evidence and NMS were measured in Phase 03 (B-005); the model is underconfident, not confused (TD-23) | No |

## Orientation study

### Dataset (`cardReader/learnedOrientation.py`)

- `playingCards`: 353 photos of one two-index deck, from one day. Every card labelled exactly twice gives
  two crops: 1,013 cards, 2,026 crops.
- Truth is directed and exact. For one card's corners A and B, A's glyph faces atan2(B - A) minus the seed
  angle, whichever corner A is, because the card looks the same turned half round.
- Photos more than 20 s apart start a new burst: 13 bursts. Whole bursts go to one split, so near-duplicate
  shots never sit on both sides: 1,070 train, 612 validation, 344 test crops.
- Training crops are turned to 8 random angles each, with the truth turned with them.
- Crops are cut 3.2 index lengths wide, then the middle 2.2 lengths are resized to the model's input.
- The test bursts were used once, for the final table. The CNN picks its epoch on validation.

### Models

| Method | Input | Output | Size |
|---|---|---|---|
| `pca` (classical) | ink pixels | axis only | – |
| `template` (classical) | turned card-art templates | directed | – |
| `hog_svr` | HOG of a 32 px crop | two RBF epsilon-SVRs for cos and sin | 19.7 MB of support vectors |
| `cnn` | 48 px grey crop | three conv blocks to (cos, sin), cosine loss | 171k parameters, 0.7 MB |

(cos θ, sin θ) is the right target for a directed index: rank above suit faces one way. The axis error is
read from the same prediction, for the axis gate.

### Results on the held-out bursts (344 crops)

| Method | Axis p50 | Axis p90 | Directed p90 | Faces the right way | Smallest third, axis p90 | ms per box | Gates |
|---|---|---|---|---|---|---|---|
| pca | 2.8° | 16.3° | – | – | 24.7° | 0.13 | fail |
| template | 2.9° | 21.5° | 24.5° | 87.2% | 28.5° | 10.7 | fail |
| hog_svr | 5.0° | 12.7° | 12.7° | 95.9% | 13.4° | 0.06 | fail (axis) |
| cnn | 1.5° | 3.9° | 3.9° | 99.4% | 3.9° | 0.11 | pass |

The gates are those of Phase 02: axis p90 within 10° and at least 95% facing the right way. "Faces the right
way" means the predicted other corner lands within the profile's tolerance of the span, which is a directed
error within 20°.

### End to end (`replay.py --scenarios --angles`)

The same 540 runs each time: every scene at each deck count, 5 noise settings (clean, shuffle, confidence
jitter 0.1, 10% dropped, and all three heavy), seeds 1 and 2. A run fails on any merge, split, switch,
duplicate, missed count, wrong seat or tag error. The learned errors are the model's signed test errors,
drawn per box from their own random stream, so the drops and noise match the run without angles.

| Angles on the boxes | Failing runs | Merges | Splits | Switches | Wrong seats | Mean IDF1 |
|---|---|---|---|---|---|---|
| None (deployed) | 20 | 22 | 3 | 28 | 1 | 0.9803 |
| CNN, with its test errors | 21 | 22 | 2 | 27 | 2 | 0.9807 |
| Perfect | 21 | 22 | 2 | 27 | 2 | 0.9807 |
| HOG + SVR, with its test errors | 50 | 22 | 30 | 204 | 8 | 0.9748 |

- Perfect angles fix one run (`fast_slide`, 10% dropped, seed 2) and add two (`covered_corner_slide` under
  heavy noise). The CNN matches perfect angles run for run.
- None of the failures that remain is one angles address: the lower of two stacked twins is never seen,
  and the occlusion and hand-slide failures are timing.
- Inaccurate angles are harmful: HOG's 12.7° tail causes 204 switches through the tracker's 15° angle check.

### Decision

Not deployed. The CNN passes the accuracy gates, but angles bring no end-to-end gain on the scenes, so the
plan's rule (negligible improvement: keep the classical implementation) applies. The reader is unchanged.

Kept for re-measurement:

- `python train.py --orientation` refits both models, prints the comparison and saves them with
  `report.json` in `models/orientation/` (git-ignored).
- `python replay.py --scenarios --angles learned` replays the scenes with the saved errors.

Limits of the evidence:

- One deck, one day of photos: the live camera's crops (video, another deck) may differ.
- The scenes' angle errors are drawn independently per box; a real model's errors on a still card are
  correlated from frame to frame.

## Seed compatibility: feasibility

Training is deferred. No real labelled data holds identical copies: `cardsComplete` and `blackjackCorners`
show four boxes per card (four-index decks), and `playingCards` shows two. A model trained on scripted scenes
would learn the simulator's rules, which the tracker already encodes.

### Feature specification

Each feature is computable at inference from the two seeds and the past, never from the truth.

| Feature | Definition | Leakage risk |
|---|---|---|
| Normalised distance | distance over the expected span at their midpoint (span model) | none |
| Diagonal residual | (distance - span) / sigma, as `_pair_score` | none |
| Scale ratio | the smaller box's length over the larger's | none |
| Orientation difference | the two glyph angles against the pair's predicted ones | none, once angles exist |
| Predicted counterpart residual | distance from each seed's predicted partner to the other | none |
| Class compatibility | the product of the two names' probabilities | none |
| Seed confidence | both scores | none |
| Card boundary | whether the rebuilt card overlaps a confirmed card | none |
| Zone compatibility | whether both seeds lie in one seat zone (TD-24) | none |
| Temporal consistency | seconds seen together; distance change over the last second | must use past frames only |
| Calibration quality | the registration's state and reprojection error | none |
| Missing evidence | flags for no angle, uncalibrated span, one seed covered | none |
| Track or instance ids | – | **excluded**: they encode the answer |

### Dataset method, for when real footage exists

- Record games with known cards as video (`read.py --record` plus the video), at 2 and 3 decks, with the
  shot list from Phase 00.
- Label instance ids on sampled frames; positives are a card's two seeds. Hard negatives:
  - identical cards in different zones and in one zone;
  - nearby seeds of different cards and geometrically plausible wrong pairs;
  - overlapping cards and misread names.
- Difficult positives: turned, small, partly covered, low-confidence and tilted-camera cards, and other
  decks' profiles.
- Split by session and deck configuration, never by frame.

### Models, in order, when the data exists

Logistic regression first (numpy), then boosted trees (OpenCV's `cv2.ml.Boost`, or XGBoost or LightGBM if
approved), then a small MLP only if both fall short. The model would replace `_pair_score`'s weighted sum
behind `ASSOCIATION_WEIGHTS`, keeping the exclusive matching, lifecycle and event rules, with the
classical score as the fallback.

## YOLO keypoints

Not justified now. Orientation is solved by crops (the CNN), and scale by the span model. Keypoints (rank
centre, suit centre, card corners) would need every photo relabelled. Revisit only if real footage shows
association errors that orientation and scale do not explain.

## Acceptance criteria

| Criterion | Met by |
|---|---|
| Remaining deficiencies documented | The gate table above |
| Evaluated without leakage | Burst splits; test used once; independent angle-error stream |
| Probabilities calibrated where required | No probability model was trained; orientation reports angles |
| Deployed models improve end to end | None deployed: no end-to-end gain |
| Latency acceptable | 0.11 ms per box for the CNN, had it shipped |
| YOLO preserved | Untouched |
| Classical fallback | The only pipeline in use |
| Unnecessary models not deployed | Both models stay out of the reader |

## Recommendations for Phase 07

1. Real video with known cards is the missing evidence for TD-12, TD-26, TD-30 and any learned model. Record
   a short shot list as video before final validation.
2. The remaining scene failures are `stacked_twins` (by construction), `occluded_twins` and `hand_slide`
   under heavy noise: timing rules, not models.
3. If live crops are available, re-run `train.py --orientation` on them, since angles may matter more on
   real tables than in the scenes.
