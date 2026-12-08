# Blackjack computer vision: geometric reconstruction, physical instance tracking and adaptive calibration

Status, kept current by each phase:

| Phase | Title | Status |
|---|---|---|
| [00](PHASE_00.md) | Repository investigation and baseline | Done: findings, replay, scenarios, baseline |
| [01](PHASE_01.md) | Physical identity and bug resolution | Done: D1–D4 fixed, seats by centre, order-independent |
| [02](PHASE_02.md) | Geometric reconstruction | Done: profiles, calibration, pair validation; image orientation measured, not deployed |
| [03](PHASE_03.md) | Statistical inference and spatial association | Done: robust spans, class evidence and NMS measured, global corner matching |
| [04](PHASE_04.md) | Temporal tracking and multi-deck support | Done: motion filter, lifecycle states, inventory, identity and temporal metrics |
| [05](PHASE_05.md) | Hybrid calibration and camera support | Done: table space, the calibration template, camera motion compensation |
| [06](PHASE_06.md) | Advanced machine learning | Done: orientation CNN passes its gates but brings no end-to-end gain, so nothing is deployed; pairing models deferred |
| [07](PHASE_07.md) | Optimization and final validation | Done: detector on the GPU, TD-25, ablations and stress (TASK-059); every phase replayed on identical inputs (253 → 20 failing runs of 540), audit, UI checks, span-plane fix, [ARCHITECTURE.md](ARCHITECTURE.md) (TASK-060) |

Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md). Known problems: [TECHNICAL_DEBT.md](TECHNICAL_DEBT.md).
Architecture, algorithm choices, limitations and future work: [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Project objective

Improve the existing YOLO-based blackjack card recognition application through geometric reconstruction,
statistical inference, spatial association, temporal tracking, and adaptive camera calibration.

The system must reliably distinguish physical cards from individual rank/suit detections, including multiple
cards with identical ranks and suits in multi-deck games.

Preserve existing application functionality and the trained YOLO model wherever possible.

## 2. Known system characteristics

- YOLO detects combined rank/suit corner indicators.
- Each detected rank/suit indicator is referred to as a seed.
- A physical card may contain two observable opposite seeds.
- Two seeds belonging to one card are reportedly counted once.
- The existing deduplication mechanism remains unverified.
- Gameplay typically uses a top-down camera perspective.
- Multiple decks may be used simultaneously.

## 3. Known defects

When multiple physical cards share the same rank and suit:

- YOLO bounding boxes may remain correctly positioned.
- Classification labels may stack over one physical card.
- Cards may be incorrectly assigned to the same player.
- Game tracking may become inaccurate.
- Incorrect associations may persist indefinitely.
- Associations may flicker between correct and incorrect states even when the cards remain stationary.

Do not assume these defects share a single root cause.

## 4. Mandatory outcomes

- Distinguish classification identity from physical identity.
- Preserve independent instances of identical cards.
- Associate opposite seeds belonging to the same card.
- Support reconstruction from partially observable cards.
- Maintain stable physical instance IDs.
- Prevent duplicate counting across consecutive frames.
- Maintain consistent rendering, player assignment, game tracking, and inventory state.
- Support rotation, translation, and variable card scale.
- Support hybrid automatic and manual calibration.
- Provide an interactive geometric calibration template.
- Support perspective correction and variable cameras through progressively implemented calibration
  capabilities.
- Preserve uncertainty when observations are ambiguous.
- Maintain acceptable accuracy and processing performance.

## 5. Geometric foundation

The default internal seed rectangle is defined using two congruent 3:4:5 right triangles.

Reference measurements:

| Measure | Value |
|---|---|
| Width a | 2.1 |
| Height b | 2.8 |
| Diagonal c | 3.5 |
| Triangle altitude h | 1.68 |
| Alpha | 36.86989765 degrees |
| Beta | 53.13010235 degrees |

Normalized relative to diagonal d: a = 0.6d, b = 0.8d, h = 0.48d.

The diagonal endpoints represent the centers of opposite rank/suit seeds, not the external physical card
corners. The internal seed rectangle and external card boundary must be represented independently.

The 3:4:5 profile is a configurable default, not a universal assumption about all card manufacturers.

Two arbitrary points can always define a scaled 3:4:5 rectangle. Consequently, the geometric ratio alone is
insufficient to establish valid seed correspondence. Independent evidence must validate candidate
associations.

## 6. Proposed data architecture

Maintain distinct representations for:

1. Raw YOLO detections
2. Validated seed observations
3. Frame-level physical card hypotheses
4. Persistent physical card instances
5. Game events and inventory records

Conceptual pipeline:

```
Video Frame
    -> YOLO Inference
    -> Seed Observation Processing
    -> Coordinate Transformation
    -> Geometric Candidate Generation
    -> Statistical Compatibility Scoring
    -> Global Seed Association
    -> Physical Instance Tracking
    -> Authoritative Card State
    -> Rendering / Player Zones / Game Tracking / Inventory
```

This architecture is conceptual. Investigate existing abstractions before introducing new services,
classes, modules, or state containers. [PHASE_00.md](PHASE_00.md#existing-architecture) maps each layer to
the code that exists today.

## 7. Coordinate systems

Maintain explicit coordinate-space definitions.

- **Image space:** raw video pixel coordinates, YOLO bounding boxes, visual overlays and user interactions.
- **Table space:** calibrated or rectified planar coordinates, geometric reconstruction, spatial
  association, persistent player zones, temporal tracking.
- **Card-local space:** normalized seed positions, card dimensions and aspect ratio, internal geometric
  constraints, card-specific orientation and scale.

Use explicit forward and inverse coordinate transformations. Avoid mixing coordinates from different spaces.

## 8. Implementation philosophy

### 8.1 Investigation first

Before each phase: scan the repository; identify relevant modules and dependencies; review previous phase
findings; identify existing implementations of proposed algorithms; establish the current behavioral
baseline; identify possible regressions and architectural risks.

### 8.2 Conditional implementation

- If an existing implementation satisfies the requirements: preserve it, document its behavior, and add
  regression coverage where necessary.
- If it partially satisfies them: extend or refactor it with minimal disruption.
- If it is demonstrably incorrect: identify the root cause, replace or repair the affected behavior, and
  benchmark the result.
- If no suitable implementation exists: introduce the simplest viable approach, and evaluate more
  sophisticated alternatives only as needed.

### 8.3 Algorithm selection

All proposed algorithms must remain documented. Their inclusion in this plan does not require simultaneous
implementation or deployment. Prefer the simplest approach that satisfies the measured accuracy, robustness,
and performance requirements. Do not introduce additional machine learning merely because a machine learning
solution is available.

### 8.4 Modularity

Algorithms should be independently configurable, testable, benchmarkable, replaceable, and observable
through diagnostics. Reuse existing interfaces and abstractions where appropriate.

### 8.5 Configuration

Use the existing configuration architecture (`settings.py`). Avoid unexplained hardcoded thresholds. Support
normalized, calibrated, or adaptive thresholds instead of fixed pixel distances wherever practical.

### 8.6 Iterative refinement

Allow up to three implementation and refinement iterations per task. Each iteration should identify a
measurable deficiency, implement a targeted improvement, run regression tests, compare against the previous
baseline, and document the result. If requirements remain unmet, record the limitation and recommended next
steps rather than hiding the failure.

### 8.7 Code quality

- Follow existing repository conventions: Python names in `snake_case`, classes in `PascalCase`; module
  file names in this package are often camelCase (`shoeLog.py`).
- Avoid unnecessary comments and duplicated logic.
- Update relevant docstrings and documentation.
- Identify obsolete or unreachable code. Do not remove suspected dead code without verification.
- Record technical debt and architectural concerns.
- Treat noncritical warnings as documented findings rather than automatic blockers.

## 9. Algorithm inventory

| Area | Algorithms |
|---|---|
| Geometry and image processing | Normalized geometric constraints, PCA (principal component analysis), image moments, minimum-area rectangles, rotated template matching, similarity, affine and homography transformations, Procrustes analysis, Umeyama similarity estimation, camera intrinsic calibration |
| Statistical inference | Median estimation, MAD (median absolute deviation), robust residual estimation, RANSAC (random sample consensus), confidence calibration, Bayesian evidence fusion, log-likelihood scoring, temporal smoothing, hysteresis |
| Spatial association | Spatial indexing, candidate pruning, NMS (non-maximum suppression), oriented intersection over union, maximum-weight graph matching, Hungarian assignment, integer linear programming, global constrained optimization |
| Temporal tracking | Kalman filtering, ByteTrack, BoT-SORT, OC-SORT, multiple hypothesis tracking, occlusion recovery, track lifecycle management |
| Camera motion compensation | Shi-Tomasi feature detection, Lucas-Kanade optical flow, ORB and SIFT feature matching, ArUco reference markers, robust transformation estimation |
| Advanced machine learning | Logistic regression, HOG (histogram of oriented gradients) features, support vector machines, XGBoost, LightGBM, multilayer perceptrons, convolutional neural networks, YOLO keypoint estimation |

[PHASE_00.md](PHASE_00.md#existing-algorithm-inventory) lists which of these the code already uses.

## 10. Phase organization

Phases 00 and 01 establish the initial foundation. Later phases may be partially parallelized where
dependencies permit. Advanced machine learning is conditional on demonstrated limitations of simpler
methods. Basic calibration interfaces may be introduced during Phase 02 without waiting for Phase 05.

## 11. Evaluation requirements

Track, where applicable: seed detection precision and recall; classification accuracy; physical card
precision and recall; seed association accuracy; false merges; false splits; duplicate count events; missed
count events; incorrect player assignments; instance ID switches; label positioning errors; occlusion
recovery accuracy; calibration residuals; camera motion compensation accuracy; end-to-end latency;
processing FPS; CPU, GPU, and memory utilization.

Use identical replay inputs for algorithm comparisons (`replay.py`, see [PHASE_00.md](PHASE_00.md#replay)).
Establish quantitative targets after measuring the baseline.

## 12. Required project documentation

- `MASTER_PLAN.md` (this file)
- Phase-specific implementation files (`PHASE_00.md`, ...)
- [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md): algorithm and configuration, dataset or replay sequence,
  hardware and software environment, baseline and updated measurements, known limitations, deployment
  recommendation.
- [TECHNICAL_DEBT.md](TECHNICAL_DEBT.md): affected module, description, severity, evidence, recommended
  resolution, dependencies, current status.

## 13. Final definition of success

The system must reliably represent physical cards rather than merely grouping detections by classification.

Two identical cards must remain independent when evidence supports two physical instances.

Two opposite seeds belonging to one physical card must not produce two counting events.

Rendering, player ownership, game history, and inventory must consume a consistent resolved state.

When available visual evidence cannot distinguish physical instances, the system must preserve ambiguity
rather than invent certainty.
