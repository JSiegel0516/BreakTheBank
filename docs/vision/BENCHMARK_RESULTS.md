# Benchmark results

Each entry records one measured configuration. Compare entries only on identical replay inputs.
Rerun a scene table with `python replay.py --scenarios --csv scores.csv`.

## B-000: Phase 00 baseline (2026-12-07)

### Algorithm and configuration

- The reader as of main 937a5a3 (after TASK-046), with no tracking changes.
- Tracker: `CardTracker` with `TrackerConfig.from_settings` and the `settings.py` defaults. Start confidence
  0.6, sustain 0.4, match distance 3% of width, same-card distance 12% of width, confirm 0.5 s in a 0.7 s
  window, drop 1 s, hidden 5 s, round end 3 s, copy hold 1.5 s.
- Detector (real recording only): model 5 (`model_5_2026-10-31_n150rot`, YOLO11n), input 1280 px,
  agnostic NMS IoU 0.7.

### Dataset or replay sequence

- **Scenes:** the 15 scripted scenes in `cardReader/scenarios.py`. Each is 1920×1080 at 15 fps, with perfect
  boxes at 0.9 confidence unless the scene misses some. Each scene runs at every deck count from its least up
  to 2.
- **Real recording `still`:** one labelled table photo (`playingCards` export, 16 cards) written as a 6 s,
  15 fps, 1920×1920 video. It was recorded with `read.py --record` (90 frames, 32 boxes per frame). The
  recording is not committed.
- **Perturbations, seed 1:** `--shuffle`; `--jitter 0.1`; `--drop 0.1`.

### Environment

| | |
|---|---|
| Hardware | Apple M4 Pro, 24 GB |
| OS | macOS 26.6.2 |
| Software | Python 3.12.13, torch 2.14.1, ultralytics 8.4.182, OpenCV 4.14.0, NumPy 2.5.4 |
| Detector device | MPS (Apple GPU) |

### Baseline measurements: scenes

| Scene | Decks | Cards | Physical | Recall | Precision | Merges | Splits | Switches | Dup. counts | Missed counts | Wrong seats | Seat changes | Tag errors | ms/frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `one_seed` | 1 | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.044 |
| `one_seed` | 2 | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.014 |
| `two_seeds` | 1 | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.018 |
| `two_seeds` | 2 | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.018 |
| `distinct_cards` | 1 | 3 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.042 |
| `distinct_cards` | 2 | 3 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.049 |
| `identical_two_zones` | 2 | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **23** | 0.027 |
| `identical_same_zone` | 2 | 2 | 2 | 1.0 | 1.0 | **1** | **1** | 0 | 0 | 0 | 0 | 0 | **23** | 0.025 |
| `overlapping_distinct` | 1 | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.023 |
| `overlapping_distinct` | 2 | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.022 |
| `rotated` | 1 | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.033 |
| `rotated` | 2 | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.034 |
| `scale_small` | 1 | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.019 |
| `scale_small` | 2 | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.019 |
| `scale_large` | 1 | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.018 |
| `scale_large` | 2 | **2** | 1 | 1.0 | **0.5** | 0 | **1** | 0 | **1** | 0 | 0 | 0 | 0 | 0.029 |
| `occlusion` | 1 | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.027 |
| `occlusion` | 2 | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.025 |
| `stationary_noisy` | 2 | 3 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **428** | 0.048 |
| `copy_while_covered` | 2 | **1** | 2 | **0.5** | 1.0 | **1** | 0 | 0 | 0 | **1** | 0 | 0 | **5** | 0.023 |
| `zone_change` | 1 | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0.020 |
| `zone_change` | 2 | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0.020 |
| `camera_shift` | 1 | 3 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.047 |
| `camera_shift` | 2 | 3 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.044 |
| `camera_zoom` | 1 | 3 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.042 |
| `camera_zoom` | 2 | 3 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.043 |

Bold cells are the defects in [PHASE_00.md](PHASE_00.md#defect-reproduction). `zone_change`'s one seat change
is the slide itself. The first run's ms/frame includes warm-up.

### Under perturbation

The same scenes with each perturbation (seed 1) gave the same rows, with these differences:

| Perturbation | Changed rows |
|---|---|
| `--shuffle` | `identical_same_zone`: 25 tag errors (23 before). Nothing else. |
| `--jitter 0.1` | `stationary_noisy`: 404 tag errors (428 before). Nothing else. |
| `--drop 0.1` | `identical_same_zone`: 1 switch, 1 missed count, 21 tag errors. `scale_large` (2 decks): 7 switches. `stationary_noisy`: 427 tag errors; `copy_while_covered`: 6. |

### Baseline measurements: real recording `still`

| Run | Cards placed | Counted | Running count (Hi-Lo) | Process ms per frame |
|---|---|---|---|---|
| live `read.py`, 1 deck | 16 | 16 | −3 | not separated (detect 61.1 ms) |
| `replay.py`, 1 deck | 16 | 16 | −3 | mean 0.41, p95 0.45 |
| `replay.py`, 2 decks | **32** | **32** | **−6** | mean 0.62, p95 0.71 |
| `replay.py --shuffle`, `--jitter 0.1`, `--drop 0.1` or `0.3`, 1 deck | 16 | 16 | −3 | – |

- The live event log and its replay matched row for row, apart from the wall-clock time column.
- Corner spans on this photo were 287–297 px, against a 230 px same-card distance at 1920 px wide.
- Peak replay memory was 60 MB (macOS `ru_maxrss`).
- Detector accuracy is unchanged: model 5 scores precision 0.977 and recall 0.984 on the real validation
  photos ([docs/results.md](../results.md)).

### Known limitations

- The scenes are scripted: perfect box positions, one confidence, and no misreads unless perturbed. They
  test association logic, not the detector.
- The real recording is a still photo: no motion, occlusion, or dealing order.
- Not measured: seed association accuracy on real footage (it needs annotated clips), GPU utilisation (no
  portable reading), and end-to-end FPS on live video.
- ms/frame is `Reader.process` in replay. It excludes drawing and streaming, which read.py times separately
  (`StageTimer`).

### Deployment recommendation

Keep the baseline as is. It is a measurement, not a change. Phase 01 targets:

- 0 tag errors, merges, splits, duplicate counts and missed counts on every scene, under every perturbation.
- The real 2-deck replay of `still` counting 16 cards.
- No change to any perfect row.
- Process time under 1 ms per frame.

## B-001: Phase 01 baseline on realistic index boxes (2026-12-07)

### Algorithm and configuration

The B-000 reader unchanged (main c67e816). Only the scenes changed:

- **Box size:** index boxes are now sized as on real detections. A card's corner span is 7.2 times its index box's
  longer side, and an index is 0.73 as wide as it is tall. B-000's boxes were about twice that size.
- **Rotation:** a turned index gets its turned box's upright bounds.
- **New scenes:** `identical_adjacent` (two KH side by side in one zone) and `straddling_edge` (a card whose
  top-left seed lies outside every zone).

The measured ratio comes from the `still` recording (6.7–7.8) and 1,362 labelled same-name pairs (median 7.2,
p95 8.2).

### Measurements

Every scene matched B-000 except:

| Scene | Decks | Difference from B-000 |
|---|---|---|
| `identical_adjacent` (new) | 2 | 23 tag errors (D1) |
| `straddling_edge` (new) | 1, 2 | 1 wrong seat: seated by its first corner, outside every zone (TD-06) |

`identical_same_zone` and `identical_adjacent` ran 4 s in B-001. B-002 runs them 6 s, because a second copy
dealt at 2 s is held until both copies are seen together for 1.5 s (`COPY_HOLD_SECONDS`). With 10% of boxes
dropped, that hold could still be open at 4 s. The defects these scenes show do not depend on the length.

## B-002: Phase 01 fixes (2026-12-07)

### Algorithm and configuration

TASK-048 (Phase 01). The changes:

- **D1:** tags sit on the boxes bound to their own card.
- **D2:** a card is never in two places. The out-of-sight join needs the card last seen before the new track
  first appeared.
- **D3, D4:** the card size comes from the index boxes before any span is measured. That is
  `expected_span` = 7.2 × the median longer side of the face boxes.
- **Seats:** a card is seated by its centre.
- **Determinism:** ties break by position, not by detection order.

The scenes are the same as B-001, with the two copy scenes run for 6 s. The environment is as in B-000.

### Measurements: scenes (B-001 → B-002)

| Scene | Decks | Cards | Recall | Precision | Merges | Splits | Switches | Dup. | Missed | Wrong seats | Seat chg. | Tag errors | ms/frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `one_seed` | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.045 |
| `one_seed` | 2 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.014 |
| `two_seeds` | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.021 |
| `two_seeds` | 2 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.020 |
| `distinct_cards` | 1 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.049 |
| `distinct_cards` | 2 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.054 |
| `identical_two_zones` | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 23 → **0** | 0.031 |
| `identical_same_zone` | 2 | 2 | 1.0 | 1.0 | 1 → **0** | 1 → **0** | 0 | 0 | 0 | 0 | 0 | 23 → **0** | 0.032 |
| `overlapping_distinct` | 1 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.025 |
| `overlapping_distinct` | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.026 |
| `identical_adjacent` | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 23 → **0** | 0.040 |
| `rotated` | 1 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.039 |
| `rotated` | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.042 |
| `scale_small` | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.021 |
| `scale_small` | 2 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.021 |
| `scale_large` | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.021 |
| `scale_large` | 2 | 2 → **1** | 1.0 | 0.5 → **1.0** | 0 | 1 → **0** | 0 | 1 → **0** | 0 | 0 | 0 | 0 | 0.021 |
| `occlusion` | 1 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.027 |
| `occlusion` | 2 | 2 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.029 |
| `stationary_noisy` | 2 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 428 → **0** | 0.055 |
| `copy_while_covered` | 2 | 1 → **2** | 0.5 → **1.0** | 1.0 | 1 → **0** | 0 | 0 | 0 | 1 → **0** | 0 | 0 | 5 → **0** | 0.030 |
| `straddling_edge` | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 1 → **0** | 0 | 0 | 0.021 |
| `straddling_edge` | 2 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 1 → **0** | 0 | 0 | 0.021 |
| `zone_change` | 1 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0.022 |
| `zone_change` | 2 | 1 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0.023 |
| `camera_shift` | 1 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.049 |
| `camera_shift` | 2 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.050 |
| `camera_zoom` | 1 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.054 |
| `camera_zoom` | 2 | 3 | 1.0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.057 |

`zone_change`'s one seat change is the slide itself.

### Under perturbation (seed 1)

- `--shuffle` and `--jitter 0.1`: every row perfect.
- `--drop 0.1`, and `--drop 0.2 --jitter 0.1 --shuffle` together: every row perfect, except
  `straddling_edge`. Its one seat change is the card settling: its second corner confirms a frame after the
  first, so it is seated by its corner until then.
- Shuffled boxes resolve to identical cards (instance, number, name, position, centre) and identical counts
  (`tests/test_replay.py`).

### Measurements: real recording `still`

| Run | B-000 | B-002 |
|---|---|---|
| 1 deck | 16 cards, count −3 | 16 cards, count −3 |
| 2 decks | **32 cards, count −6** | 16 cards, count −3 |
| 3 decks | – | 16 cards, count −3 |
| 2 decks with `--shuffle`, `--jitter 0.1`, `--drop 0.1` or `--drop 0.3` | – | 16 cards, count −3 |
| Process ms per frame, 1 deck | 0.41 (p95 0.45) | 0.47 (p95 0.60) |

Against the live log, the 1-deck replay differs only in five seats:

- Four cards that lay outside every zone by their first corner are seated by their centre: three in the
  dealer zone, one in P1.
- One card moves from P2 to the dealer zone.

The recording used a saved 2-player layout. The card names, numbers and count are unchanged.

### Known limitations

- `SPAN_PER_INDEX` (7.2) is measured on one deck design. Another deck's index proportions change it.
- The centre needs both corners seen once. A card seen only by one corner is still seated by that corner.
- The scenes are still scripted, and the real recording is still one photo. No gameplay clips exist yet.

### Deployment recommendation

Deploy:

- Every defect row is fixed, and every perfect B-001 row stays perfect.
- Process time stays under 1 ms per frame.
- The 2-deck count on real detections is now right.

## B-003: Phase 02, profiles and pair validation (2026-12-07)

### Algorithm and configuration

TASK-049:

- **Profiles:** deck profiles in `cardProfiles.yaml`. The active one is `team_deck`, not calibrated.
- **Spans:** spans are measured from lone pairs. A calibrated `span_per_index` is used only while the table
  agrees with it.
- **Pair validation:** distance against an independent span, plus glyph angles when present.
- **Partners:** corners first seen within 0.3 s pair first.
- **Card size:** `INDEX_SAMPLES` falls from 12 to 5, so the cards' size is known before a card confirms.

Each scene replays with its own profile: 3:4:5, calibrated at its box ratio (7.2), except
`uncalibrated_ratio4`. The environment is as in B-000.

### Measurements: new scenes, main (B-002 code) → B-003

| Scene | Decks | Main | B-003 |
|---|---|---|---|
| Ratio-4 deck, not calibrated (`uncalibrated_ratio4`) | 2 | **6 cards for 3, 3 duplicate counts** | 3 cards, perfect |
| `cross_card_pairing` | 2 | **1 merge, 1 split** | perfect |
| `one_seed_angled` | 1, 2 | **1 wrong seat** (no angles on main) | perfect, seated by its virtual seed |
| `rotations_a`, `rotations_b` (0–165°) | 1, 2 | perfect | perfect |

On main, the ratio-4 rows were scored with main's scenes and boxes resized to that deck. The other "Main"
rows were scored with main's scenes rebuilt without angles.

### Measurements: all scenes

- Every one of the 37 scene runs is perfect: recall 1.0, precision 1.0, and 0 merges, splits, switches,
  duplicate counts, missed counts, wrong seats and tag errors. Seat changes are 0, except `zone_change`'s
  slide.
- The same holds with `--shuffle`, with `--drop 0.1`, and with `--drop 0.2 --jitter 0.1 --shuffle` at seeds
  1–3. The one exception is `straddling_edge`, with 1 seat change under dropped boxes: its seat settles when
  its second corner confirms a frame later.
- A profile miscalibrated at 7.2 on a ratio-4 deck (unit tests and a probe) counts one card per card, with
  one card or three. Three disagreeing spans overrule it before the first card confirms.
- Process time per frame: 0.02–0.11 ms on scenes; the six-card rotation scenes are the slowest.

### Measurements: real recording `still`

| Run | B-002 | B-003 |
|---|---|---|
| 1, 2 and 3 decks | 16 cards, count −3 | 16 cards, count −3 |
| Process ms per frame, 2 decks | 0.45 | 0.47 (association 0.02, lone-pair spans 0.03) |
| `calibrate.py --from-recording` | – | `span_per_index` 7.29 from 1,440 pairs (10% 6.87, 90% 7.57) |

### Known limitations

- Glyph angles come only from scripted scenes until TASK-050. On live video, validation uses distances,
  co-appearance and the measured span.
- The lone-pair span can be fooled if two copies of a name each show one corner, at a plausible distance,
  for most of the frames. The median needs most samples to be true.
- `team_deck` is not calibrated. 7.29 was measured on the playingCards photo, which may not be the team's
  deck.

### Deployment recommendation

Deploy:

- It removes the Phase 01 risk for two-index decks whose boxes differ from the playingCards style.
- It fixes cross-card pairing.
- Every earlier perfect row stays perfect.

## B-004: Phase 02, seed orientation from the image (2026-12-07)

### Algorithm and configuration

TASK-050, `cardReader/seedOrientation.py`: PCA, image moments, minimum-area rectangle, and rotated
template matching. Crops are 2.2 index lengths, and 3.2 for templates. Templates are the team deck's card
art. The profile is `team_deck`, recalibrated from rank centres: seed angle 54.9°.

### Dataset

- **Synthetic:** 400 card-art cards turned to uniform random angles on noisy felt, blurred slightly. That
  gives 800 boxes, sized as the detector boxes ranks, about 34 px long at a 200 px span.
- **Real:** every playingCards labelled photo with a name labelled exactly twice: 1,013 cards, 2,026 boxes.

The environment is as in B-000.

### Measurements

| Set | Method | Estimated | Axis p50 | Axis p90 | Faces right | ms/box |
|---|---|---|---|---|---|---|
| Synthetic | pca | 748/800 | 1.0° | 3.4° | – | 0.12 |
| Synthetic | moments | 748/800 | 1.0° | 3.4° | – | 0.09 |
| Synthetic | min_area_rect | 748/800 | 1.4° | 5.6° | – | 0.10 |
| Synthetic | template | 800/800 | 1.0° | 2.2° | 100% | 13.57 |
| Real | pca | 1,978/2,026 | 2.6° | 19.9° | – | 0.11 |
| Real | moments | 1,978/2,026 | 2.6° | 19.9° | – | 0.08 |
| Real | min_area_rect | 1,978/2,026 | 2.2° | 31.6° | – | 0.09 |
| Real | template | 2,026/2,026 | 3.5° | 20.8° | 88% | 10.22 |

Filters tried on real PCA, measured at the fitted 56.5° seed angle:

| Filter | Kept | Axis p90 |
|---|---|---|
| None | 100% | 19.8° |
| Ink elongation 2.5 or more | 90% | 17.2° |
| Box short side 20 px or more | 59% | 14.4° |
| Box short side 25 px or more | 9% | 4.2° |

### Known limitations

- The real axis truth depends on the photographed deck's seed angle. The best fit is 56.5°, against the
  team deck's 54.9°, which moves the medians by about 1°.
- The template bank is the team deck's art; the photographed deck's font differs.
- Directed truth on real boxes is indirect: the predicted other corner within the profile's tolerance.

### Deployment recommendation

Do not deploy image angles:

- The axis gate (p90 within 10°) and the direction gate (95%) both fail on real photos.
- The template's 10 ms per box would also cost about 300 ms per frame.

The tracker is unchanged by TASK-050, apart from `team_deck`'s recalibrated shape. That shape is used only
with angles.

## B-005: Phase 03, robust spans, class evidence, NMS (2026-12-07)

### Algorithm and configuration

TASK-051:

- `SpanModel`: median, MAD and a sigma floor of 10%; validated-first; the RANSAC span plane.
- Lone pairs are capped at 8.5 index lengths.
- `same_card_dist` and the pair check use the local span.
- Class-score and NMS measurements use the live model (model 5) on the 320 validation photos.

The environment is as in B-000.

### Measurements: new scenes, main → B-005

| Scene | Decks | Main | B-005 |
|---|---|---|---|
| `perspective` (cards 2.4× bigger at the bottom; two fanned KH in P3) | 2 | **6 cards for 5, 1 split** | perfect |
| `contaminated_spans` (three pairs of copies faking lone pairs for 10 s, then a 5C) | 2 | **9 cards for 8, 1 split, 1 duplicate count** | perfect |

- All 41 scene runs are perfect, also under `--shuffle` and `--drop 0.1`.
- With `--drop 0.2 --jitter 0.1 --shuffle`, there is one switch and one tag error in `perspective` at seed
  1. Seeds 2–4 are clean.
- `straddling_edge` still settles its seat once under dropped boxes (TD-19).
- Process time: 0.02–0.22 ms per frame on scenes.
- On the real `still` recording, 16 cards at 1 and 2 decks, running count −3:
  - mean 0.54 and 0.61 ms per frame (p95 0.71 and 0.81);
  - worst frame 5.7 ms, the frame all 32 boxes confirm on.
- A first version took 640 ms on that frame: it refitted the plane on every call. The estimate is now
  cached until a sample changes, and the plane's triples are solved in one batch.

### Measurements: confidence calibration (fitted on 160 photos, scored on the other 160)

| Confidence | Accuracy | ECE | Brier | NLL |
|---|---|---|---|---|
| Raw | 0.991 | 0.1684 | 0.0387 | 0.2076 |
| Platt | 0.991 | 0.0063 | 0.0086 | 0.0510 |
| Isotonic | 0.991 | 0.0089 | 0.0089 | 0.0708 |

Reliability of the raw confidence, on 3,386 boxes:

| Raw confidence | Right |
|---|---|
| 0.6–0.7 | 96.6% (88 boxes) |
| 0.7–0.8 | 99.5% (1,712) |
| 0.8–0.9 | 99.7% (1,539) |
| 0.9–1.0 | 100% (47) |

### Measurements: fusion over 5 light levels (3,406 corners)

| Method | Accuracy | NLL |
|---|---|---|
| Vote | 0.9950 | – |
| Log scores | 0.9950 | 0.122 |
| Log scores, tempered 0.5 | 0.9950 | 0.080 |
| Sum of scores | 0.9950 | – |

### Measurements: NMS at the live floor of 0.4 (3,449 corners)

| Variant | Found | Right | Extra | Corners with 2+ boxes | Missed |
|---|---|---|---|---|---|
| Agnostic 0.3 / 0.5 / 0.7 | 99.33% | 98.70% | 64 | 10 | 23 |
| Agnostic 0.9 | 99.33% | 98.67% | 121 | 57 | 23 |
| Class-aware 0.7 | 99.33% | 98.64% | 70 | 16 | 23 |
| Soft-NMS 0.5 | 99.33% | 98.70% | 63 | 10 | 23 |

### Known limitations

- The validation photos are stills. The light levels stand in for frames, but real frames can also differ
  in blur and angle.
- `data/dataset/realVal.yaml` still names the project's old folder (TD-22), so these runs used a corrected
  copy.

### Deployment recommendation

- Deploy the span model: it fixes two scenes and keeps every other scene perfect.
- Do not wire class scores or calibration into the reader: fusion matches the vote exactly.
- Keep NMS as it is.

## B-006: Phase 03, compatibility scores and global corner matching (2026-12-07)

### Algorithm and configuration

TASK-052:

- **Score:** `_pair_score` (log-likelihood: span residual, size ratio, co-appearance, suit, confidence).
- **Matching:** `networkx.max_weight_matching` over unbound corners and one-corner cards, with threshold
  4.5.
- **Delay:** 0.5 s for pairings whose margin is under 1.0.

The scenes are B-005's plus six association scenes, at 1, 2 or 3 decks. The environment is as in B-000.

### Measurements: association scenes, main (greedy) → B-006

| Scene | Decks | Main | B-006 |
|---|---|---|---|
| `three_copies_together` | 3 | **2 cards for 3, 2 merges, 3 splits, 1 missed count** | perfect |
| `competing_pairs` | 2 | **2 merges, 2 splits** | perfect |
| `conflicting_class` | 2 | **3 cards for 2, 1 split, 1 duplicate count** | perfect |
| `three_copies_row`, `three_copies_fanned`, `mixed_confidence` | 2–3 | perfect | perfect |

Under perturbation (seed 1, main → B-006):

| Perturbation | Main: failing rows | B-006: failing rows |
|---|---|---|
| `--drop 0.1` | the 3 above (8–16 switches, up to 76 tag errors), `straddling_edge` settle | `straddling_edge` settle |
| `--shuffle` | the 3 above (up to 110 tag errors) | none |
| `--drop 0.2 --jitter 0.1 --shuffle` | the 3 above, plus 1 switch in each of `perspective` and `three_copies_fanned` | 1 switch in each of `perspective` and `three_copies_fanned` |

At seed 2, B-006's only miss is `straddling_edge`'s settle.

### Measurements: timing

| Run | Mean ms/frame | Worst frame |
|---|---|---|
| Scenes | 0.02–0.34 | – |
| `still`, 1 / 2 / 3 decks (16 cards counted each time) | 0.68 / 0.64 / 0.63 | 8.1 / 10.8 / 9.7 ms |

An early version imported `networkx` on the first frame needing it (126 ms once). It is now imported at
start-up.

### Deployment recommendation

Deploy: global matching fixes three scenes and is no worse on any.

## B-007: Phase 04, motion, lifecycle and identity metrics (2026-12-07)

### Algorithm and configuration

TASK-053:

- the Kalman motion filter (search by prediction while moving faster than 3 match distances a second;
  lag-free position after a sustained slide);
- a rank cost in box matching;
- `face_name` for a hole card turning over;
- `CardTracker.state` and `inventory`;
- identity metrics in `score_run`: IDF1 from first binding, fragments, false creations and retirements,
  ownership errors, unobserved cards.

### Dataset

- The scenes: B-006's, plus 8 moving and occlusion scenes, 54 runs.
- `RECORD`: the user's live recording, 9,305 frames from camera 0 at 3840×2160, a 2-deck game.
  Unlabelled; kept local.

The environment is as in B-000.

### Measurements: new scenes, main → B-007 (clean replays)

| Scene | Main | B-007 |
|---|---|---|
| `sliding_pair` | 3 cards for 2, 2 merges, 25 tag errors | perfect, IDF1 1.0 |
| `crossing_paths` | 2 merges, 2 wrong seats, 38 tag errors | perfect, IDF1 1.0 |
| `hand_slide` (3 decks) | 2 merges, 1 split, 4 switches | perfect, IDF1 1.0 (4 ownership errors: one-corner cards) |
| `fast_slide`, `covered_corner_slide`, `zone_change` | perfect | perfect (`fast_slide` IDF1 0.92) |
| `occluded_twins` | IDF1 0.92 | IDF1 0.92 |
| `confidence_flicker` (scores 0.65–0.95) | perfect | perfect |
| `stacked_twins` | 1 card for 2 | 1 card for 2, by design: the hidden twin is never seen again |

Every other scene is perfect, IDF1 1.0, except:

- `occlusion` and `occluded_twins`: 0.93 and 0.92, the 0.5 s re-confirmation after a full occlusion;
- `fast_slide`: 0.92;
- `stationary_noisy`: 0.999.

### Measurements: under perturbation (seeds 1 and 2, 5 settings each)

| | Main | B-007 |
|---|---|---|
| Failing runs, out of 540 | 37 | 10 |

Every B-007 failure also fails on main:

- `occluded_twins` under confidence noise (2 merges on both);
- `fast_slide` with 10% dropped boxes, seed 2;
- under the heaviest noise:
  - 1 switch in `perspective` and in `three_copies_fanned`;
  - `hand_slide`: 7 and 9 switches here, against 4 on main.

### Measurements: `RECORD`, main → B-007

| Decks | Placed | Duplicate | Renamed | Returned | Hidden | Removed | Mean / worst ms |
|---|---|---|---|---|---|---|---|
| 1 | 129 → 129 | 52 → 52 | 10 → 10 | 11 → 11 | 109 → 109 | 39 → 39 | 0.15 / – → 0.19 / – |
| 2 | 133 → 133 | 3 → 3 | 10 → 10 | 11 → 11 | 113 → 113 | 41 → 41 | 0.18 / 31.0 → 0.21 / 19.0 |

The event logs differ in 6 rows. A 9♠ hole card turning over is renamed 3 frames earlier, with its
position in the next rows.

At the end, the inventory at 2 decks shows 91 names counted, 2 face down and 41 retired, and reports 6♥ and
8♥ over their copies.

### Known limitations

- The scenes have no positional jitter. `RECORD` has real jitter but no truth.
- The motion and gate choices were checked for no regression on `RECORD`, not for gains: it has no ground
  truth.

### Deployment recommendation

Deploy:

- Slides and crossings are fixed.
- `RECORD`'s events are unchanged.
- No perturbed scene fails here that passes on main.

## B-008: Phase 04 gaps, temporal metrics and optimal assignment (2026-12-07)

### Algorithm and configuration

TASK-054:

- HOTA, DetA and AssA, occlusion recovery and binding latencies in `score_run`.
- Optimal box-to-track assignment (networkx maximum-weight matching on contested frames), measured and not
  deployed.

The scenes, `RECORD` and the environment are as in B-007.

### Measurements: temporal metrics (B-007 tracker)

| Scenes | HOTA | Bind latency | Occlusions recovered | Rebind latency |
|---|---|---|---|---|
| Still scenes, perfect identity | 0.82–0.96 | 0.48–0.58 s | – | – |
| `occlusion`, `occluded_twins` | 0.75, 0.74 | 0.50–0.53 s | 2 of 2 each | 0.47 s |
| `fast_slide` | 0.76 | 0.50 s | – | – |
| `stacked_twins` | 0.70 (AssA 0.55) | 0.27 s | – | – |

### Measurements: optimal assignment against greedy

| | Greedy (deployed) | Optimal |
|---|---|---|
| `RECORD` events, 1 and 2 decks | as B-007 | identical |
| `RECORD` mean ms per frame | 0.21 | 0.22 (0.45 without the no-contest shortcut) |
| Failing perturbed runs, of 540 | 10 | 11 |
| `hand_slide`, heaviest noise, seed 1 | 2 merges, 7 switches, 48 tags | 3 merges, 9 switches, 86 tags |
| `hand_slide`, heaviest noise, seed 2 | 2 merges, 9 switches, 48 tags | 0 merges, 9 switches, 6 tags |
| `three_copies_fanned`, heaviest noise, seed 2 | pass | 2 merges, 6 switches |

### Deployment recommendation

- Keep greedy assignment.
- Keep the new metrics.

## B-009: Phase 05 table space and transforms (2026-12-07)

### Algorithm and configuration

TASK-055:

- `cardReader/cameraModel.py`: similarity, affine and homography transforms, their estimators, and model
  choice by evidence.
- The reader maps every box through the scene registration before tracking, and draws back through its
  inverse.
- The registration is the identity until TASK-057.

The scenes, `RECORD` and the environment are as in B-007.

### Measurements

| | main | TASK-055 |
|---|---|---|
| `RECORD` events, 1 deck | duplicate 52, hidden 109, placed 129, removed 39, renamed 10, returned 11, round_over 11 | identical |
| `RECORD` events, 2 decks | counted 1, duplicate 3, held 1, hidden 113, placed 133, removed 41, renamed 10, returned 11, round_over 11 | identical |
| `RECORD` process ms per frame, 2 decks | mean 0.19, p95 0.39 | mean 0.19, p95 0.39 |
| Mapping one box, similarity | – | 2.2 µs |
| Mapping one box, homography | – | 8.7 µs |

With about 10 boxes a frame, a homography registration adds under 0.1 ms per frame.

### Deployment recommendation

- Deploy: with the identity registration, behaviour is unchanged.
- A camera moved by (30, 15) px keeps the same card at the same seat (`tests/test_reader.py`).

## B-010: Phase 05 calibration template and automatic calibration (2026-12-07)

### Algorithm and configuration

TASK-056:

- The calibration template, snapping by weighted Umeyama, and Perspective corners (`calibrationTemplate.py`).
- Automatic and hybrid refinement from validated spans every 30 frames (`cameraModel.refine`).

The scenes, `RECORD` and the environment are as in B-007.

### Measurements

| | main (TASK-055) | TASK-056 |
|---|---|---|
| `RECORD` events, 1 deck | duplicate 52, hidden 109, placed 129, removed 39, renamed 10, returned 11, round_over 11 | identical |
| `RECORD` events, 2 decks | counted 1, duplicate 3, held 1, hidden 113, placed 133, removed 41, renamed 10, returned 11, round_over 11 | identical |
| `RECORD` process ms per frame, 1 and 2 decks | mean 0.19, p95 0.39 | mean 0.18 and 0.20, p95 0.38 and 0.42 |

Automatic calibration on `RECORD` (2 decks, Auto mode forced in a scratch replay):

- 285 refinements; the last used a median span of 284.9 px and the plane 277.1 + 0.0045 x px.
- The perspective is a homography. Its span matches the plane to 0.1 px at 10%, 50% and 90% of the width
  (278.7, 285.7 and 292.7 px).
- A first-order version (w equal to the span) was off by up to 3% at the edges and was replaced.

Snapping, on synthetic boxes (`tests/test_calibration_template.py`):

- A template laid 15 px and 5° off, 10% too big, snaps to the card's pose exactly.
- An identical card outside the search circles is never used.
- Boxes of different sizes, or too far apart for a calibrated `span_per_index`, are refused.

### Deployment recommendation

- Deploy: calibration is opt-in, tracking is unchanged, and the template was checked in a headless browser.

## B-011: Phase 05 camera motion compensation (2026-12-07)

### Algorithm and configuration

TASK-057:

- `sceneRegistration.py`: keyframe features followed by optical flow each frame, ORB recovery, RANSAC, the
  model chosen by evidence, and drift guards. On in `read.py` (`MOTION_COMPENSATION = True`).
- `sceneVideo.py`: a drawn table and card art seen through a known camera, 1920x1080 at 15 frames a second,
  4 s a scene, with sensor noise. `python replay.py --motion` runs each scene without and with compensation.

### Measurements: synthetic scenes

Registration error is the worst distance, over a 5x5 grid of the frame, between the estimated and the true
image-to-reference map.

| Scene | Wrong seats without / with | Error mean, px | Error worst, px | Frames held | Inliers | Model | ms per frame |
|---|---|---|---|---|---|---|---|
| `still_hand` | 0 / 0 | 0.00 | 0.0 | 0 | 158 | similarity | 5.0 |
| `nudge_shift` (72 px) | 1 / 0 | 0.01 | 0.1 | 0 | 165 | similarity | 4.4 |
| `nudge_rotate` (2.5°) | 0 / 0 | 0.07 | 0.2 | 0 | 167 | similarity | 4.3 |
| `nudge_zoom` (8%) | 0 / 0 | 0.04 | 0.1 | 0 | 164 | similarity | 4.2 |
| `nudge_tilt` (6%) | 0 / 0 | 0.06 | 0.1 | 0 | 167 | homography | 4.4 |
| `bump` (92 px, 1.5°, one frame) | 1 / 0 | 3.83 | 113.6 | 2 | 164 | similarity | 4.3 |
| `bump_under_hand` | 1 / 0 | 3.87 | 113.6 | 2 | 159 | similarity | 4.5 |

- Every run kept recall and precision at 1.0, with no merges, splits or switches, with or without compensation.
- A knock is held for 2 frames (0.13 s) while it is confirmed; those frames carry its full error.
- A 300 px, 4 degree knock (`tests/test_scene_registration.py`) is recovered by ORB then optical flow to under
  1.5 px.
- A one-frame glitch is never taken, and a black frame holds the last good registration.
- At 3840x2160 (frames resized from the scenes), registration takes 6.1 ms a frame on average (p95 12.3 ms),
  beside the detector's 42.5 ms.

### Measurements: `RECORD`

| | main (TASK-056) | TASK-057 |
|---|---|---|
| Events, 1 deck | duplicate 52, hidden 109, placed 129, removed 39, renamed 10, returned 11, round_over 11 | identical |
| Events, 2 decks | counted 1, duplicate 3, held 1, hidden 113, placed 133, removed 41, renamed 10, returned 11, round_over 11 | identical |
| Process ms per frame, 1 and 2 decks | mean 0.18 and 0.20 | mean 0.19 and 0.20 |

`RECORD` holds detections, not pictures, so it cannot exercise the registration (TD-30).

### Deployment recommendation

- Deploy, on by default: a still camera keeps exactly the identity, and every guard holds rather than guesses.
- Validate on real video with deliberate nudges before relying on it for plain felt.

## B-012: Phase 06 learned seed orientation (2026-12-07)

### Algorithm and configuration

TASK-058, `cardReader/learnedOrientation.py` (`python train.py --orientation`):

- HOG of a 32 px crop with two RBF epsilon-SVRs (OpenCV), and a 171k-parameter CNN on a 48 px crop (torch),
  each predicting the directed glyph angle as (cos, sin).
- Trained on 8 turned copies of each training crop; the CNN keeps its best validation epoch (25 epochs).
- Classical baselines from B-004: PCA and card-art templates.

### Dataset

- `playingCards`: 2,026 crops from 1,013 cards labelled exactly twice, with exact directed truth.
- 13 bursts of photos (more than 20 s apart), whole bursts per split: 1,070 train, 612 validation, 344 test.
- Box lengths 26–31 px (10th to 90th percentile).

### Measurements: the held-out bursts

| Method | Axis p50 | Axis p90 | Directed p90 | Faces right | Smallest third, axis p90 | ms per box | Gates |
|---|---|---|---|---|---|---|---|
| pca | 2.8° | 16.3° | – | – | 24.7° | 0.13 | fail |
| template | 2.9° | 21.5° | 24.5° | 87.2% | 28.5° | 10.7 | fail |
| hog_svr | 5.0° | 12.7° | 12.7° | 95.9% | 13.4° | 0.06 | fail |
| cnn | 1.5° | 3.9° | 3.9° | 99.4% | 3.9° | 0.11 | pass |

A first training run gave the CNN 3.8° and 99.1%: run-to-run variation is a few tenths of a degree.

### Measurements: end to end (`replay.py --scenarios --angles`)

540 runs per row: every scene and deck count, 5 noise settings, seeds 1 and 2.

| Angles | Failing runs | Merges | Splits | Switches | Duplicates | Missed | Wrong seats | Mean IDF1 |
|---|---|---|---|---|---|---|---|---|
| None (deployed) | 20 | 22 | 3 | 28 | 0 | 11 | 1 | 0.9803 |
| CNN errors | 21 | 22 | 2 | 27 | 0 | 11 | 2 | 0.9807 |
| Perfect | 21 | 22 | 2 | 27 | 0 | 11 | 2 | 0.9807 |
| HOG + SVR errors | 50 | 22 | 30 | 204 | 17 | 11 | 8 | 0.9748 |

- Without angles, the failing runs are `stacked_twins` (10), `occluded_twins` (4), `hand_slide` (3),
  `fast_slide`, `three_copies_fanned` and `perspective` (1 each).
- Perfect or CNN angles fix `fast_slide` (10% dropped, seed 2) and break `covered_corner_slide` under heavy
  noise at 1 and 2 decks.

### Measurements: `RECORD`

Events are identical to main at 1 and 2 decks: the reader is unchanged.

### Deployment recommendation

Do not deploy (the user agreed): the CNN passes the accuracy gates, but angles give no end-to-end gain on the
scenes. The training and the ablation stay for re-measurement on real video (TD-31).

## B-013: Phase 07 profiling, optimization, ablations and stress (2026-12-07)

### Algorithm and configuration

TASK-059:

- Detector on `best_device()` when no `--device` is given: the Apple GPU (mps), else cuda, else cpu. Before, it
  was on the CPU, since ultralytics picks the CPU on a Mac.
- TD-25 fixed: each pairing's margin is rerun on its own connected component, and a component of one edge
  needs no rerun. `index_size` is kept until the next face box.
- Replay-only switches (`replay.py --ablate`) and frame faults (`--skip-frames`, `--repeat-frames`, `--late`,
  `--seek`, `--speed`, `--reset`); `--suite` runs the 540 perturbed scene runs.
- `read.py --profile` times every stage; `replay.py --calibration` checks the template on held-out cards.

### Dataset or replay sequence

- Profiling: synthetic table video (`replay.py --motion --video`), the `still_hand` and `bump` scenes looped to
  360 frames, at 1920x1080 and 3840x2160 (`--video-scale 2`).
- Detector accuracy: the 320 real validation photos (3,449 corners) at light levels 1, 0.6 and 1.8, no
  preprocessing.
- The scenes, the 540 runs and `RECORD`, as in B-012.

### Environment

As B-000: Apple M4 Pro, 24 GB; macOS 26.6.2; Python 3.12.13, torch 2.14.1, ultralytics 8.4.182, OpenCV
4.14.0, NumPy 2.5.4. Revision: TASK-059's branch, from main 17feb1c.

### Measurements: profile (ms per frame, mean)

| Stage | 1080p GPU | 4K GPU | 4K CPU (before) |
|---|---|---|---|
| Decode | 0.49 | 1.83 | 1.37 |
| Preprocess | 0.60 | 2.25 | 2.37 |
| Detect | 11.52 | 12.30 | 40.53 |
| – YOLO preprocess, inference, NMS | 1.44, 6.77, 1.00 | 1.92, 6.99, 1.03 | 1.51, 38.48, 0.42 |
| Registration | 3.69 | 4.54 | 4.99 |
| Tracker | 0.16 | 0.16 | 0.17 |
| State updates, game log | 0.02 | 0.02 | 0.02 |
| Draw | 1.79 | 4.77 | 5.00 |
| Page video encode (Full) | 3.04 | 11.42 | 11.80 |
| Snapshot | 0.66 | 0.72 | 0.77 |
| Frame mean, median, p95 | 22.0, 21.7, 22.5 | 38.1, 37.7, 39.1 | 67.1, 66.3, 69.5 |
| Worst (the first frame) | 179 | 171 | 187 |
| FPS sustained | 45.5 | 26.3 | 14.9 |
| CPU | 90% | 111% | 273% |
| Peak memory | 748 MB | 1,097 MB | 1,127 MB |

GPU memory held by torch: 1,084 MB. GPU utilization is not measured (it needs root on macOS).

### Measurements: detector device and precision

| Device | Found % (levels 1 / 0.6 / 1.8) | Right % | Extra | ms per photo |
|---|---|---|---|---|
| CPU | 99.3 / 99.2 / 99.2 | 98.7 / 98.7 / 98.3 | 64 / 67 / 66 | 54.5 |
| mps | identical | identical | identical | 16.0 |
| mps, half precision | 99.3 / 99.3 / 99.2 | 98.7 / 98.7 / 98.3 (one corner fewer at level 1) | 64 / 67 / 66 | 15.1 |

### Measurements: reader worst case (3 decks, 24 cards appearing in one frame)

| | Worst frame | Mean |
|---|---|---|
| Before | 13.7 ms | 1.39 ms |
| Margins per component | 7.6 ms | 1.26 ms |
| And `index_size` kept | 4.6 ms | 1.19 ms |

`RECORD` events, every scene row and the 540 runs are identical before and after.

### Measurements: ablations (540 runs; `RECORD`)

| Switched off | Failing | Merges | Splits | Switches | Missed | Mean IDF1 | `RECORD` events |
|---|---|---|---|---|---|---|---|
| Nothing | 20 | 22 | 3 | 28 | 11 | 0.9803 | as B-012 |
| `global_matching` | 22 | 26 | 9 | 87 | 11 | 0.9783 | unchanged |
| `motion_filter` | 47 | 73 | 22 | 103 | 11 | 0.9389 | unchanged |
| `measured_spans` | 30 | 52 | 3 | 28 | 41 | 0.9740 | 1 more placed, hidden and duplicate; 1 fewer renamed |
| `geometry` | 28 | 36 | 20 | 109 | 13 | 0.9704 | unchanged |
| `inventory` | 20 | 22 | 3 | 28 | 11 | 0.9803 | no duplicate reports (52 at 1 deck, 3 at 2) |
| `hysteresis` | 20 | 22 | 3 | 28 | 11 | 0.9804 | 2 to 3 more hidden and removed |

### Measurements: frame faults (540 runs each)

| Fault | Failing | Duplicates | Missed |
|---|---|---|---|
| None | 20 | 0 | 11 |
| `--skip-frames 0.2` | 34 | 1 | 10 |
| `--repeat-frames 0.3` | 22 | 1 | 11 |
| `--late 0.3` | 45 | 0 | 12 |
| `--seek 2:-1.5` | 21 | 0 | 10 |
| `--seek 1:1.5` | 73 | 21 | 12 |
| `--speed 0.5` | 62 | 20 | 10 |
| `--speed 2` | 70 | 0 | 76 |
| `--reset 2:round`, `2:shoe` | 540 (by design) | 1 | 12, 14 |

The duplicates under a forward seek and at half speed are TD-32. The missed counts at double speed are copies
still held when the halved scene ends.

### Measurements: calibration on held-out cards (`replay.py --calibration`)

Distance error between the cards the fit never saw, in table units, with 1.5 px box noise:

| Camera | Snap mean (worst) | Perspective corners, 3 px noise, mean (worst) |
|---|---|---|
| Still | 0.34% (0.54%) | 15.3% (30.2%) |
| Shifted | 0.75% (1.03%) | 8.7% (10.9%) |
| Turned 2.5° | 1.06% (2.0%) | 16.3% (42.9%) |
| Zoomed 8% | 0.74% (1.01%) | 25.5% (54.7%) |
| Tilted 6% | 3.75% (4.01%) | 6.6% (18.5%) |
| Knocked | 2.41% (3.31%) | 12.2% (22.4%) |

Registration (`--motion`): 0.0 px drift over 30 s; a knock is recovered 0.13 s after it, holding 2 frames.

### Known limitations

- Synthetic video only: real felt, real lighting and real camera noise are untested (TD-30).
- The profile is one machine. The detector's share would be larger without a GPU.

### Deployment recommendation

- Keep the GPU default, the TD-25 fix and the `index_size` cache.
- Keep full precision.
- Leave the page's video at Full by default. Half saves about 6 to 8 ms a frame at 4K, and the page offers it.
- Keep every component the ablations measured: each one the scenes exercise reduces failures.

## B-014: Final benchmark, every phase on identical inputs (2026-12-07)

### Algorithm and configuration

TASK-060, `python replay.py RECORD --phases`. The same exported inputs are replayed on each phase's merge commit,
each in a temporary git worktree with that commit's own code and `settings.py`, through
`cardReader/phaseReplay.py`. Every phase is then scored by today's `score_run`. This replaces comparisons across
B-entries, whose inputs and scorers changed from phase to phase.

| # | Configuration | Commit | Algorithms added |
|---|---|---|---|
| 1 | Original application | c67e816 | Phase 00: replay and scenes only; tracking as before the plan |
| 2 | Physical identity fixes | c717e90 | D1–D4 fixed, seats by card centre, order independence |
| 3 | Geometric reconstruction | 5595788 | Deck profiles, pair validation, measured spans |
| 4 | Statistical association | 5d4bfb8 | Robust span model, compatibility scores, global corner matching |
| 5 | Temporal tracking | 97b96bd | Kalman motion, lifecycle states, inventory |
| 6 | Hybrid calibration | 4608044 | Table space, calibration template, camera motion compensation |
| 7 | Advanced ML (not deployed) | 17feb1c | Learned orientation measured only |
| 8 | Final optimized | TASK-060 | GPU default, TD-25, span-plane places (TASK-059, TASK-060) |

Detector, for the live figures in B-013: model 5 (`model_5_2026-10-31_n150rot`, YOLO11n, best.pt sha256 d3f501c2…),
input 1280 px, boxes kept from 0.4, tracks started from 0.6. The replays use no detector.

### Dataset or replay sequence

- **Scenes:** 38 scripted scenes, each at every deck count from its least up to 2 (54 runs). 21 of them hold
  identical cards. 3 move or tilt the camera (`camera_shift`, `camera_zoom`, `perspective`); the rest are top-down
  and still.
- **Perturbations:** each run under 5 settings (clean, shuffled, confidence jitter 0.1, 10% of boxes dropped, and
  all three with 20% dropped) at seeds 1 and 2, applied at export. That gives 540 runs, 43,140 frames and 1,290
  physical card instances.
- **Live:** `RECORD`, 9,305 frames of 4K detections from one live session, at 1 and 2 decks. It has no truth, so
  only events are compared.
- **Phase differences in the inputs:**
  - Phases before Phase 02 read the one angled scene (`one_seed_angled`) without its glyph angles, which they
    could not use.
  - Phases before Phase 02 had no profiles and used their fixed span of 7.2 index lengths, as the scenes assume.

### Environment

Apple M4 Pro, 24 GB; macOS 26.6.2; Python 3.12.13, torch 2.14.1, ultralytics 8.4.182, OpenCV 4.14.0, NumPy 2.5.4
(`profiling.run_environment`).

### Measurements: the 540 runs

| Phase | Failing | Merges | Splits | Switches | Dup. counts | Missed | Wrong seats | Tag errors | Recall | Precision | F1 | IDF1 | HOTA | ms mean | ms p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original | 253 | 138 | 123 | 354 | 19 | 45 | 48 | 21,162 | 0.969 | 0.969 | 0.969 | 0.885 | 0.783 | 0.066 | 0.236 |
| Identity | 131 | 131 | 148 | 377 | 39 | 22 | 40 | 2,596 | 0.960 | 0.948 | 0.954 | 0.890 | 0.782 | 0.074 | 0.266 |
| Geometry | 97 | 109 | 110 | 310 | 16 | 18 | 19 | 2,265 | 0.969 | 0.955 | 0.962 | 0.909 | 0.791 | 0.080 | 0.271 |
| Statistics | 47 | 73 | 22 | 103 | 0 | 11 | 19 | 1,231 | 0.991 | 0.994 | 0.992 | 0.939 | 0.815 | 0.091 | 0.295 |
| Temporal | 20 | 22 | 3 | 28 | 0 | 11 | 1 | 396 | 0.991 | 1.000 | 0.995 | 0.980 | 0.864 | 0.106 | 0.355 |
| Calibration | 20 | 22 | 3 | 28 | 0 | 11 | 1 | 396 | 0.991 | 1.000 | 0.995 | 0.980 | 0.864 | 0.111 | 0.367 |
| Learned | 20 | 22 | 3 | 28 | 0 | 11 | 1 | 396 | 0.991 | 1.000 | 0.995 | 0.980 | 0.864 | 0.112 | 0.367 |
| Final | 20 | 22 | 3 | 28 | 0 | 11 | 1 | 396 | 0.991 | 1.000 | 0.995 | 0.980 | 0.864 | 0.116 | 0.374 |

How the columns are computed:
- Recall, precision, F1 and HOTA are means over the 54 clean runs. IDF1 is the mean over all 540.
- ms is the reader alone, per frame, on all 43,140 frames.
- 10 of the final 20 failing runs, and 10 of its 11 missed counts, are `stacked_twins`: a card laid exactly on its
  twin can never be seen.

Original to final:

| Measure | Original | Final | Change |
|---|---|---|---|
| Failing runs | 253 | 20 | −92% |
| Merges, splits, switches | 138, 123, 354 | 22, 3, 28 | −84%, −98%, −92% |
| Duplicate counts | 19 | 0 | all removed |
| Missed counts | 45 | 11 | −76% |
| Wrong seats | 48 | 1 | −98% |
| Tags on the wrong card | 21,162 frames | 396 | −98% |
| Physical F1 | 0.969 | 0.995 | +2.6 points |
| IDF1 | 0.885 | 0.980 | +9.5 points |
| Reader ms per frame, mean (p95) | 0.066 (0.236) | 0.116 (0.374) | +76% (+58%), still under 1% of a frame |

### Measurements: `RECORD` events

| Phase | 1 deck | 2 decks |
|---|---|---|
| Original | duplicate 52, placed 129, hidden 109, removed 39, renamed 10, returned 11, rounds 11 | counted 1, duplicate 4, held 1, placed 133, hidden 113, removed 41 |
| Identity | identical to original | **counted 13, held 13, placed 146, hidden 120, removed 47**, returned 12 |
| Geometry | identical to original | as original |
| Statistics to final | identical to original | duplicate 3 (one fewer), otherwise as original |

At 1 deck, a duplicate report is a card dealt again after the shoe ran out without a new shoe. All 52 are
reported, never counted, in every phase.

### Regressions

- **Phase 01 (identity):**
  - duplicate counts rose from 19 to 39, splits from 123 to 148 and switches from 354 to 377;
  - `RECORD` at 2 decks placed 13 extra held copies.

  The likely cause is Phase 01's two-deck rules, which leaned on a span estimated from index boxes before any
  span was measured (TD-03). This was not isolated further. Phase 02's profiles and measured spans removed all of
  it, and the count went below the original.
- **Reader cost** grew with each phase, from 0.066 to 0.116 ms per frame. That is negligible against the
  detector's 12 ms (B-013).
- None from Phase 05 on: phases 5 to 8 score identically. Phases 5, 6 and 7 add calibration and measurement,
  which change nothing on still, uncalibrated scenes, and Phase 07's changes keep events identical.

### Measurements: TASK-060's own changes

- **Span-plane places.** The UI check found the bug: the second of two identical KH became two cards plus a
  reported duplicate, because one card measured twice tilted the span plane. With the fix:
  - the live clip places 3 cards, not 4;
  - `RECORD` events, every scene row, the 540 runs and the `--motion` table are identical.
- **Dead code and dependencies removed:**
  - `cardGeometry.pair_fit` and `PairFit`, superseded by `CardTracker._pair_fits`;
  - `IMAGE_TO_TABLE`, superseded by `cameraModel`;
  - `hud.BLACK`, `deck.display`;
  - the `pathlib` backport.

  The results are unchanged.

### Failed experiments (from B-004 to B-013)

| Experiment | Entry |
|---|---|
| Classical seed orientation from crops (PCA, templates) | B-004 |
| Confidence calibration and evidence fusion; soft and class-aware NMS | B-005 |
| Optimal box-to-track assignment | B-008 |
| Learned orientation: passes its gates, no end-to-end gain | B-012 |
| Half precision and the other speed ideas | B-013 |

### Known limitations

- Scripted boxes and one unlabelled live recording. No annotated real gameplay footage exists, so gameplay accuracy
  against true events is measured on the scenes only.
- Trackers before Phase 04 were scored by a scorer they were not tuned against. The absolute numbers are today's
  definitions, applied alike.

### Deployment recommendation

Deploy the final configuration (configuration 8). It matches or beats every earlier phase on every measure except
reader time, which stays under 0.4 ms at p95. Rerun `python replay.py RECORD --phases` after any tracker change.
