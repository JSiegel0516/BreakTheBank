# Phase 02: geometric reconstruction

Status: done (2026-12-07).

- TASK-049 (profiles, calibration, reconstruction, validation): [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md)
  B-003.
- TASK-050 (seed orientation from the image): B-004. The methods were measured, and they are not accurate
  enough on real photos to use in the tracker.

## Plan

Introduce configurable geometric constraints that improve card reconstruction and seed association across
rotation, translation, scale and partial occlusion, reusing the existing YOLO model. The plan's parts:

- configurable card profiles, with internal (seed) and external (card edge) geometry kept apart;
- dual-seed and single-seed reconstruction;
- independent validation, since two points always fit some 3:4:5 rectangle;
- orientation and scale estimation for seeds;
- predicted counterpart search regions;
- candidate pruning;
- coordinate-space interfaces.

Decisions (user, 2026-12-07):

- Profiles go in `cardProfiles.yaml`, and calibration is a CLI (a page panel waits for Phase 05).
- Orientation is measured, then used only if accurate enough (TASK-050).
- Virtual seeds are diagnostics only.
- Only two-index decks are supported.

## Findings

- **Deck geometry differs by deck.**
  - The team deck's card art puts the seed rectangle at 0.632 × 0.775 of its diagonal: 50.8°, against 3:4:5's
    53.1°.
  - The card's edge is 0.791 × 1.107 diagonals.
  - The 3:4:5 profile stays the locked default.
- **Index-box size per span depends on the deck and the labels.** The live model gives these medians:
  - 7.1 on playingCards photos;
  - 4.1 on cardsComplete;
  - 2.3 on blackjackCorners, a four-index deck. That 2.3 comes from adjacent corners, so it is out of scope.

  The card art's index rectangle covers the whole glyph and is about twice the model's box, so
  `span_per_index` must be measured on detections.
- **Phase 01's fixed 7.2 was a regression risk.** On main, a two-index deck whose span is 4 index lengths
  split every card at 2 decks: 3 cards became 6, with 3 duplicate counts. The boxes made the minimum corner
  distance larger than the real span, and no span was ever measured.
- **Seeds of different cards fit the ratio too.** A card showing one corner, and a new card of its name
  whose far corner lies a span away, merged on main: 1 merge and 1 split in `cross_card_pairing`.

## What changed (TASK-049)

| Plan part | Implementation |
|---|---|
| Card profiles | `cardProfiles.yaml` and `cardGeometry.CardProfile`: seed rectangle, card edge, `span_per_index` (null when not calibrated), tolerance, lock, note. `settings.CARD_PROFILE` picks one, checked at start-up. |
| Calibration | `calibrate.py --from-art` (seed and card shape) and `--from-recording` (`span_per_index` from lone pairs). A locked profile needs `--unlock`. |
| Coordinate spaces | `Transform` protocol, `Similarity` (forward and inverse), `IMAGE_TO_TABLE` as the identity until Phase 05, and `CardPose.to_image()` for card-local space |
| Dual-seed reconstruction | `poses_from_two_seeds`: centre, span, rotation `phi - atan2(h, w)`, and the mirrored hypothesis. The order of the two seeds does not matter (half-turn symmetry). |
| Single-seed reconstruction | `predict_opposite_seed`: `p + R(angle)(w, h)·span` from either seed, with a radius from the span, angle and box errors. An axis-only angle gives two hypotheses. |
| Independent validation | `CardTracker._pair_fits`: the distance against a span known independently, either measured on the table or from the pair's own box sizes under a calibrated profile. When boxes carry glyph angles, the predicted counterpart region is also checked. The ratio alone never accepts a pair. |
| Temporal evidence | Two new corners of one name first seen within 0.3 s pair with each other before joining an older card (`_fresh_partner`, `_co_appeared`) |
| Scale | Lone pairs (a name with two plausible boxes) measure the span at any deck count. `calibration_holds` lets three disagreeing spans overrule a wrong profile. |
| Virtual seeds | `CardTracker.virtual_seeds` are in the trace (`TracedCard.virtual_seeds`, `--frames`) and are never counted. A one-corner card with a directed angle is centred, and seated, by its virtual seed. |
| Candidate pruning | Measured, not added. On the 16-card real recording, association costs 0.02 ms per frame, of 0.47 ms in all. That is below the 0.2 ms threshold for a spatial grid. |
| Recording | Boxes may carry `[angle, directed]`, and the header records the profile used |

Glyph angles are not yet estimated from the image. Only scripted scenes supply them, until TASK-050. So
today, on live video, the angle check and virtual seeds are idle, and validation uses distances only.

## Regression tests

| Plan §14 | Test |
|---|---|
| Arbitrary in-plane rotation | `rotations_a` and `rotations_b` scenes (0–165° in 15° steps); `test_two_seeds_rebuild_their_card_at_any_rotation_scale_and_place` (8 angles × 2 profiles) |
| Uniform scale, translation | `scale_small` and `scale_large`, `camera_shift` and `camera_zoom` scenes; the same reconstruction test |
| Different deck profiles | Both profiles in the reconstruction tests; `uncalibrated_ratio4`; `test_two_decks_an_uncalibrated_deck_keeps_each_card_whole_whatever_its_index_size` |
| One and two visible seeds | `one_seed`, `two_seeds` and `one_seed_angled` scenes; the prediction tests |
| Partial occlusion | `occlusion` and `copy_while_covered` scenes |
| Identical cards near each other | `identical_adjacent`, `identical_same_zone` and `cross_card_pairing` scenes |
| Incorrect cross-card pairing | `cross_card_pairing` scene; `test_two_decks_glyph_angles_reject_a_pair_turned_the_wrong_way`; `test_two_decks_a_calibrated_profile_rejects_a_corner_too_far_for_its_boxes` |
| Mirrored and ambiguous orientations | `test_the_mirrored_reading_puts_the_same_seeds_on_a_card_flipped_over_its_diagonal`; `test_an_axis_only_angle_keeps_both_places_the_other_seed_could_be` |
| Virtual seeds | `test_a_lone_corner_with_a_directed_angle_gets_a_virtual_seed_and_its_centre` (not counted) |
| Incorrect or missing calibration | `test_two_decks_a_profile_calibrated_for_another_deck_is_overruled_by_the_table`; `uncalibrated_ratio4`; the calibrate.py tests |

## Seed orientation (TASK-050)

### What the detector boxes

The live model boxes the rank glyph only. On real detections the box holds "Q", "10" or "7", and the suit
sits just past it. The card art's index rectangle covers rank and suit, about twice as tall; the rank is
its top 56%, measured over 36 faces. Three consequences:

- An index crop must reach past the box to hold the suit: 2.2 box lengths for the axis methods, and 3.2 for
  templates, which need room to slide.
- A seed's centre is the rank's centre. `calibrate.py --from-art` now measures from it. `team_deck` is
  recalibrated to 0.576 × 0.818 (54.9°); TASK-049's 0.632 × 0.775 was measured from the whole index.
- `synthetic.py` labels synthetic training cards with the whole index (TD-21), unlike the real labels.

### Methods (`cardReader/seedOrientation.py`)

| Method | Gives | How |
|---|---|---|
| `pca` | Axis | Major axis of the ink pixels' covariance. Ink is pixels under 0.65 of the paper's brightness, in pieces not touching the crop's edge. |
| `moments` | Axis | `0.5 * atan2(2 mu11, mu20 - mu02)` of the same ink mask |
| `min_area_rect` | Axis | Long side of the ink's minimum-area rectangle |
| `template` | Direction | The card art's rank-and-suit index for the detected rank. It is turned every 15°, then refined by ±10°, ±5° and ±2.5°, and matched by masked normalised correlation. |

### Results (`benchmark.py --orientation`, B-004)

| Set | Method | Axis p50 | Axis p90 | Faces the right way | ms per box |
|---|---|---|---|---|---|
| Synthetic (800 boxes) | PCA, moments | 1.0° | 3.4° | – | 0.09–0.12 |
| Synthetic | Minimum-area rectangle | 1.4° | 5.6° | – | 0.10 |
| Synthetic | Template | 1.0° | 2.2° | 100% | 13.6 |
| Real (2,026 boxes) | PCA, moments | 2.6° | **19.9°** | – | 0.08–0.11 |
| Real | Minimum-area rectangle | 2.2° | **31.6°** | – | 0.09 |
| Real | Template | 3.5° | **20.8°** | **88%** | 10.2 |

- On real boxes, "faces the right way" counts a directed angle as right when it predicts where the card's
  other corner lies.
- The real axis truth comes from each card's two labelled corners and the profile's seed angle. The
  photographed deck's best-fitting seed angle is 56.5°, from half the cards, tested on the other half;
  with it, PCA's median falls to 2.1°, and its p90 stays near 20°.
- The tail comes from small boxes. Boxes at least 25 px across have a p90 of 4.2°, but they are 9% of
  boxes. Filtering by ink elongation keeps p90 at 17° or above.

### Decision

Both gates fail on real photos:

- The axis p90 of 19.9° is over the 10° gate.
- The template's 88% is under the 95% gate.
- The template also costs about 10 ms per box: some 300 ms per frame with 30 boxes, against 61 ms for the
  detector.

So, as the plan's conditional says, `read.py` does not estimate angles, and the tracker keeps validating
by distance, co-appearance and the measured span. The methods and `benchmark.py --orientation` stay for
measuring any change. The tracker's angle checks and virtual seeds stay ready for angles from a better
source. Recommended next steps are in TD-20.

## Recommendations for Phase 03

1. Statistical scoring of corner pairs (log-likelihood from the distance residual against the measured
   span, co-appearance time, and a box-size ratio) instead of today's pass or fail. Keep the global pairing
   step small: association costs about 0.02 ms per frame.
2. Orientation from a higher-resolution crop of the camera frame, since the detector sees 1,280 px. Or try
   a template bank built from the deck in play, from recordings. Only then reconsider the gates. A learned
   estimator stays for Phase 06.
3. Fix the synthetic training labels to the rank only (TD-21) before the next model is trained.
