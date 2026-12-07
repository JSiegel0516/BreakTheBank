# Phase 03: statistical inference and spatial association

Status: done (2026-12-07).

- TASK-051 (evidence): [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) B-005.
- TASK-052 (compatibility scores and global matching): B-006.

## Plan

Combine geometric, classification, spatial and contextual evidence to resolve seed correspondence, without
greedy class-based deduplication. The plan's parts:

- robust scene calibration (median, MAD, a sigma floor), with RANSAC where justified;
- class evidence beyond the top name, and whether the model's confidence is calibrated;
- Bayesian fusion that avoids overconfidence;
- an NMS investigation;
- compatibility scores and global matching;
- ambiguity management.

Decisions (user, 2026-12-07):

- Measure class scores first, and wire them live only if fusion beats the vote by 1 point or more.
- `networkx` for matching.

## Robust scene calibration (TASK-051)

| Plan | Implementation | Evidence |
|---|---|---|
| Median and MAD | `spanModel.SpanModel`: the span is the samples' median, and `sigma = 1.4826 * MAD` | Neutral on the scenes. With the 10% sigma floor, 3 sigma is at least 30%, close to the old fixed 35%. |
| Dispersion floor | `SIGMA_FLOOR`: sigma is at least 10% of the span | Unit test: identical samples (MAD 0) keep a usable tolerance |
| Independently validated observations | Validated samples (a card's own two corners) alone count once there are 12; lone pairs are used only before | `contaminated_spans` |
| Calibration by table region | A RANSAC plane, span = a + b x + c y, over each owner's median span. It needs 3 or more owners spread 2 spans apart, exhaustive over triples, refitted on its inliers, clamped. It is used only when it cuts the residual MAD by 30%. | `perspective` (cards 2.4× bigger at the bottom of the frame) |
| Outlier rejection | The plane's inliers (within 10%); validated-first; lone pairs at most 8.5 index lengths (no longer 8.5 × 1.35) | Unit test: a wrong pair far off the plane does not move it |

`same_card_dist` and the pair check read the span where the pair lies, from the plane.

The ablation shows what each part does:

- Without the plane, or without validated-first, `perspective` splits its fanned King of Hearts.
- `contaminated_spans` passes with validated-first alone, or with the tighter lone-pair limit alone.

RANSAC is used only for the span plane, the one model with contaminated samples to fit. The camera itself
is not modelled until Phase 05.

## Class evidence (TASK-051)

- `Detector.scored(frame)` returns each kept box with its full row of class scores. It takes the raw
  predictions at the indices the same agnostic NMS keeps (`non_max_suppression(..., return_idxs=True)`), so
  its boxes are exactly `__call__`'s. No retraining is needed.
- The scores are independent sigmoids. A box's 53 scores sum to 0.80 on average, not 1, and the runner-up
  classes are near 0: the model is very peaked.

## Confidence calibration (`benchmark.py --calibration`, B-005)

The calibration was fitted on the first 160 validation photos and scored on the other 160.

| Confidence | Accuracy | ECE | Brier | NLL |
|---|---|---|---|---|
| Raw | 0.991 | 0.168 | 0.039 | 0.208 |
| Platt | 0.991 | 0.006 | 0.009 | 0.051 |
| Isotonic | 0.991 | 0.009 | 0.009 | 0.071 |

The raw confidence is strongly underconfident:

- Boxes scored 0.7–0.8 are right 99.5% of the time.
- Boxes scored 0.6–0.7 are right 96.6% of the time.

So `CONFIRM_CONFIDENCE` = 0.7, a mean raw confidence, already means about 99% right. Calibration is not
wired in: nothing downstream needs a probability, since fusion did not help (below).

## Fusion (same command)

Each labelled corner was read at 5 levels: the photo, and brighter, darker, overexposed and hazy copies,
like frames of a video in changing light. That gives 3,406 corners.

| Fusion | Accuracy | NLL |
|---|---|---|
| Count vote (the tracker's way) | 0.9950 | – |
| Sum of log scores (naive Bayes) | 0.9950 | 0.122 |
| The same, tempered by 0.5 | 0.9950 | 0.080 |
| Sum of scores | 0.9950 | – |

- Reads disagree on only 36 corners, and every method resolves them the same way.
- Tempering lowers the NLL, which shows that untempered multiplication of correlated reads is
  overconfident.
- The gate (1 point or more over the vote) fails. Live detections and recordings keep the top name only.
  `Detector.scored` stays as the interface for evidence beyond it.

## NMS (`benchmark.py --nms`, B-005)

The live floor (`SUSTAIN_CONFIDENCE` 0.4) on 320 photos, 3,449 labelled corners:

| NMS | Found | Right | Extra boxes | Corners with 2+ boxes | Missed |
|---|---|---|---|---|---|
| Agnostic, IoU 0.3, 0.5 or 0.7 (today 0.7) | 99.33% | 98.70% | 64 | 10 | 23 |
| Agnostic, IoU 0.9 | 99.33% | 98.67% | 121 | 57 | 23 |
| Class-aware, IoU 0.7 | 99.33% | 98.64% | 70 | 16 | 23 |
| Gaussian soft-NMS, sigma 0.5 | 99.33% | 98.70% | 63 | 10 | 23 |

- Agnostic NMS is right for this model. Class-aware suppression leaves two names on one corner.
- Thresholds from 0.3 to 0.7 make no difference, because one corner's anchors overlap far more than two
  corners do.
- NMS never removed a distinct seed: every variant misses the same 23 corners.
- `NMS_IOU` stays 0.7. NMS only removes duplicate boxes of one seed, and pairing a card's two seeds stays
  with the tracker.

## Compatibility scoring and global matching (TASK-052)

### Why

Six new scenes test association. The greedy rules on main fail three of them, on clean replays and under
every perturbation:

| Scene | Main (greedy) |
|---|---|
| `three_copies_together`: three KH in a row dealt at once (3 decks) | 2 cards for 3, 2 merges, 3 splits, 1 missed count |
| `competing_pairs`: two KH dealt at once, a cross pair nearly a span apart | 2 merges, 2 splits |
| `conflicting_class`: one corner misread as KD | 3 cards for 2, 1 duplicate count |
| `three_copies_row`, `three_copies_fanned`, `mixed_confidence` | perfect |

The cause: the greedy rule took the first corner that fitted, not the best set of pairs, and a misread
corner had no route to its card before the span was measured.

### Score (`CardTracker._pair_score`)

A log-likelihood per pair of face tracks, 0 at a typical fit. Missing evidence adds nothing.

| Evidence | Term | Weight (`settings.ASSOCIATION_WEIGHTS`) |
|---|---|---|
| Span residual, in robust sigmas (spanModel) | −z²/2 | `geometry` 1.0 |
| The two boxes' size ratio, as a log over 0.15 | −z²/2 | `scale` 1.0 |
| Came into view within 0.3 s (a card being dealt) | +1 | `co_appear` 3.0 |
| One rank in two suits (a misread corner) | −1 | `other_suit` 3.0 |
| The weaker corner's mean score, minus 0.8 | linear | `confidence` 1.0 |
| Glyph angles, when present | gate (Phase 02) | – |

The hard gates:

- a pair must be of one rank;
- more than half a match distance apart;
- within the local same-card distance;
- within 3 sigmas of the span;
- other-suit pairs only against a known span, since two suits of one rank may be two cards.

Zone evidence is not used: a card's corners can straddle a seat edge, and the tracker has no seats (TD-24).

### Matching (`CardTracker._associate`)

- **Vertices:** each frame with 2+ decks, every unbound face track is a vertex. So is each card showing one
  corner, in view or missed for a moment.
- **Edges:** an edge's weight is the score plus `ASSOCIATION_THRESHOLD` (4.5). Edges at or below 0 are
  dropped, so the optimiser is never forced to pair unrelated corners.
- **Solver:** `networkx.max_weight_matching` (Edmonds' blossom, a general graph: two new corners can pair
  with each other, not only with cards) picks exclusive pairs.
- **Ambiguity:** each chosen pair's margin is the best matching's weight minus the best weight without that
  pair. Under `AMBIGUITY_MARGIN` (1.0), every unbound track joined to it waits, up to 0.5 s after it was
  confirmed. Then the best matching commits.
- **Diagnostics:** `replay.py --frames` prints each pairing with its weight and margin, and which tracks
  wait.

What still runs before the matching: the same corner, a pip on the card's body, a moved card (out of
sight), and a hole card turning over. With one deck, cards still join by name.

Integer programming was not needed. Pair exclusivity, the one global constraint the scenes need, is what
matching expresses. Shoe inventory stays in the count, as before.

### Results (B-006)

- Every one of the 45 scene runs is perfect, the three greedy failures included.
- Under `--drop`, `--shuffle`, `--jitter` and all three together (seeds 1 and 2), the only misses are ones
  greedy has too: a single switch in `perspective` and in `three_copies_fanned` at seed 1, and
  `straddling_edge`'s seat settle.
- Matching is no worse on any scene and better on three, so it is deployed.
- On the real recording, 16 cards at 1, 2 and 3 decks: a mean of 0.64 ms per frame, worst 10.8 ms (the
  frame 32 corners confirm on).

## Recommendations for Phase 04

1. Track-to-box matching is still greedy nearest-first (TD-09). Phase 04's crossing-paths and moving-card
   scenes should test it before adding Hungarian assignment or a Kalman prediction.
2. Card lifecycle states exist (`hidden`, `held`, removed, `round_over`). Map them to the plan's
   tentative, confirmed, occluded, lost, recovered and retired, rather than adding a second state machine.
3. The matcher's margin and delay are the existing tool for keeping ambiguity. Multiple hypothesis tracking
   should be needed by a scene first.
