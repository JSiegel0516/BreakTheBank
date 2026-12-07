# Phase 02: geometric reconstruction

Status: in progress.

- TASK-049 (profiles, calibration, reconstruction, validation) is done. Results are in
  [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) B-003.
- TASK-050 (seed orientation from the image) is next.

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

## TASK-050: seed orientation (next)

1. Implement PCA, image moments, a minimum-area rectangle, and rotated template matching on index crops
   (`cardReader/seedOrientation.py`).
2. Measure them with `benchmark.py --orientation`. Synthetic renders give exact angles. Real playingCards
   photos give the axis from each card's two corners.
3. Integrate only if accurate enough:
   - Axis p90 within 10° lets angles validate pairs.
   - Directed accuracy of 95% or more also lets them place one-corner cards.
   - `read.py` then fills `Detection.angle`, and `--record` stores it.
