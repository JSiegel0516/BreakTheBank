# Phase 07: optimization and final validation

Status: part A done (2026-12-07): TASK-059, profiling, optimization, ablations, stress tests, calibration
checks and failure handling. Part B (TASK-060) follows: the cross-phase benchmark on identical inputs, the
code audit, and the final documentation. Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) B-013.

## Decisions (user, 2026-12-07)

- Two tasks: TASK-059 measures and fixes; TASK-060 validates and documents.
- Optimization:
  - profile every stage;
  - fix the measured reader hot spot (TD-25);
  - trial half precision on the detector;
  - document rejected options with their numbers.
- Ablations: switches used only by replay. `TrackerConfig.ablate` is empty live, and each switch takes a
  fallback path the code already has.
- Profiler: `read.py --profile`, extending the stage timer the reader already had.
- Stress: frame faults, seeking and speed, and resets mid-scene, as `replay.py` options.
- GPU default (decided after the trial): with no `--device`, the detector prefers the Apple GPU.

## Profiling (`read.py --profile`)

Stages timed per frame:
- decode;
- preprocess;
- detect, with YOLO's preprocess, inference and NMS each timed with the GPU synchronised;
- registration, tracker and state updates, inside `Reader.process`;
- the game log, drawing, the page's video encode, and the page's snapshot.

The report adds sustained FPS, CPU use, peak memory, and the GPU memory torch holds.
GPU utilization needs root on macOS (`powermetrics`), so it is not measured.

The input is synthetic table video (`replay.py --motion --video`): the `still_hand` and `bump` scenes looped
to 360 frames. The table below is the GPU run, means in ms.

| Stage | 1080p | Share | 4K | Share |
|---|---|---|---|---|
| Decode | 0.49 | 2% | 1.83 | 5% |
| Preprocess | 0.60 | 3% | 2.25 | 6% |
| Detect | 11.52 | 52% | 12.30 | 32% |
| – YOLO preprocess | 1.44 | 7% | 1.92 | 5% |
| – YOLO inference | 6.77 | 31% | 6.99 | 18% |
| – YOLO NMS | 1.00 | 5% | 1.03 | 3% |
| Registration | 3.69 | 17% | 4.54 | 12% |
| Tracker | 0.16 | 1% | 0.16 | 0% |
| State, game log | 0.02 | 0% | 0.02 | 0% |
| Draw | 1.79 | 8% | 4.77 | 13% |
| Video encode (Full) | 3.04 | 14% | 11.42 | 30% |
| Snapshot | 0.66 | 3% | 0.72 | 2% |
| **Frame** (p95) | **22.0** (22.5) | | **38.1** (39.1) | |
| FPS sustained | 45.5 | | 26.3 | |
| CPU | 90% | | 111% | |
| Peak memory | 748 MB | | 1,097 MB | |

- The worst frame is the first: YOLO's first call at a new size, and the keyframe. From the second frame on,
  no frame passes 35 ms at 1080p.
- Inference is separated from downstream work as the plan asks. The reader's own work (registration, tracker
  and state) is 3.9 ms at 1080p, mostly registration. The tracker itself is 0.16 ms.
- On `RECORD` (9,305 frames, 4K detections), `replay.py` gives the reader 0.18 ms per frame (p95 0.38).
- Tracker internals were profiled once with cProfile on a crowded scene: 24 cards appearing in one frame
  at 3 decks. Two costs dominated:
  - each pairing's margin reran the whole matching;
  - `index_size` sorted the same 600 box sizes up to 1,286 times a frame.

## Optimizations

Rule: change a stage only if it takes at least 10% of the frame, or causes p95 or worst-case spikes.

| Option | Evidence | Decision |
|---|---|---|
| Detector on the Apple GPU | Validation photos (320, 3,449 corners, 3 light levels): identical found, right and extra counts; 54.5 → 16.0 ms. 4K video: frame 67.1 → 38.1 ms, 14.9 → 26.3 fps. Ultralytics picks the CPU on a Mac when no device is named, so live runs used the CPU (`RECORD` recorded 42.5 ms detect). | Adopted: `best_device()` prefers mps, then cuda, then cpu |
| Half precision (mps) | 16.0 → 15.1 ms; one corner differs at one light level; ultralytics deprecates `half` | Rejected |
| Margins per connected component (TD-25) | A matching splits over components, so each margin is rerun on its own component only; a lone edge needs no rerun. Crowded worst frame 13.7 → 7.6 ms. Events identical on `RECORD`, every scene and the 540 runs. | Adopted |
| Cache `index_size` until the next face box | Recomputed only when a face box adds a size. Crowded worst frame 7.6 → 4.6 ms; identical events. | Adopted |
| Spatial index (grid, KD-tree, R-tree) | Tracker 0.16 ms (under 1% of a frame); candidate pairs are filtered by rank and the same-card distance before scoring, about 660 a frame at the 24-card worst case | Rejected: no measurable gain possible |
| Skip still cards, reuse geometry | The tracker is under 1% of the frame | Rejected |
| Registration every few frames | 12–17% of the frame, but it is what sees a knock within one frame: a skipped frame maps every card through a stale camera, and a knock is already confirmed over 3 frames | Rejected: the saving is 3–4 ms and the risk is wrong seats |
| Smaller page video by default | Encoding a 4K frame costs 9.4 ms at Full, 3.1 at Half and 1.1 at Quarter. The page's video buttons already offer each size. | Not changed: a visible quality choice for the user; documented in the reading guide |
| Draw on a shrunk frame | 4.8 ms at 4K (13%); it would change how the overlay looks | Not changed |
| Rectify every frame | The reader maps detections, not pixels (Phase 05); rectifying a 4K frame would cost a warp per frame for no accuracy gain | Rejected |

Crowded probe (3 decks, reader only, ms per frame):

| Cards | Dealt | Mean | p95 | Worst |
|---|---|---|---|---|
| 12 | one at a time | 0.41 | 0.69 | 3.25 |
| 24 | one at a time | 0.88 | 1.51 | 1.74 |
| 36 | one at a time | 1.30 | 2.41 | 2.97 |
| 24 | all at once | 1.19 | 1.62 | 4.59 (13.7 before) |

## Ablations (`replay.py --ablate`)

The switches:

- `global_matching`: corners are paired greedily on the same edges.
- `motion_filter`: no prediction.
- `measured_spans`: the profile's span only.
- `inventory`: no limit of `decks` copies.
- `geometry`: the span and box-size pairing terms weigh 0; the span gate stays.
- `hysteresis`: weak boxes are not seen at all.

Each runs the 540 scene runs (`--suite`) and `RECORD` at 1 and 2 decks.

| Switched off | Failing runs | Merges | Splits | Switches | Missed counts | Mean IDF1 | `RECORD` |
|---|---|---|---|---|---|---|---|
| Nothing | 20 | 22 | 3 | 28 | 11 | 0.9803 | as before |
| `global_matching` | 22 | 26 | 9 | 87 | 11 | 0.9783 | unchanged |
| `motion_filter` | 47 | 73 | 22 | 103 | 11 | 0.9389 | unchanged |
| `measured_spans` | 30 | 52 | 3 | 28 | 41 | 0.9740 | at each deck count: 1 more placed, hidden and duplicate, 1 fewer renamed |
| `geometry` | 28 | 36 | 20 | 109 | 13 | 0.9704 | unchanged |
| `inventory` | 20 | 22 | 3 | 28 | 11 | 0.9803 | the 52 (1 deck) and 3 (2 decks) duplicate reports vanish |
| `hysteresis` | 20 | 22 | 3 | 28 | 11 | 0.9804 | cards drop out more: 2 to 3 more hidden and removed at each deck count; 1 more placed at 2 decks |

- Every component the scenes exercise earns its place. The motion filter matters most, then measured spans
  and the geometry terms.
- Inventory limits act only when more copies appear than the shoe holds. No scene does that; `RECORD` does,
  because a deck was dealt twice without a new shoe.
- Hysteresis matters only on real confidences: scripted boxes score 0.65 or more.
- The remaining items are documented, not switched:
  - Orientation and motion compensation have their own ablations: `--angles` (B-012) and `--motion` (B-011).
  - Confidence calibration, Bayesian fusion and learned compatibility were never deployed (B-005, B-012).
  - Robust calibration is measured below.

## Stress tests

Frame faults on top of the 540 runs (`replay.py --suite` plus the option; `stacked_twins`' 10 failures are
in every row).

| Fault | Failing runs | Duplicate counts | Missed counts | What fails |
|---|---|---|---|---|
| None | 20 | 0 | 11 | as B-012 |
| 20% of frames missing | 34 | 1 | 10 | slides under noise (`hand_slide`, `sliding_pair`, `crossing_paths`); one slide split in two under the heavy setting |
| 30% of frames repeated | 22 | 1 | 11 | a repeated frame repeats its name votes: a weak KD corner outvoted KH once (`conflicting_class`, 10% dropped) |
| Frames up to 0.3 s late | 45 | 0 | 12 | slides: the motion filter needs true capture times |
| Seek back 1.5 s | 21 | 0 | 10 | as none |
| Seek forward 1.5 s | 73 | 21 | 12 | `occlusion`: a whole table unseen past `ROUND_END_SECONDS` (TD-32); cards slid during the gap switch |
| Half speed | 62 | 20 | 10 | `occlusion`: its 2 s cover lasts 4 s, past `ROUND_END_SECONDS` (TD-32) |
| Double speed | 70 | 0 | 76 | every missed count is a copy still held when the halved scene ends: an artefact of the scene's length |
| R at 2 s | 540 | 1 | 12 | identity restarts each round by design (TD-16), so every run switches; counts hold |
| Shift+R at 2 s | 540 | 1 | 14 | the same; the new shoe counts the cards still down |

Coverage of the plan's list (§11):

| Plan item | Covered by |
|---|---|
| Identical cards: two zones, one zone, larger shoes, rotations, visible seeds, close together | `identical_two_zones`, `identical_same_zone`, `three_copies_*`, `rotations_*`, `one_seed*`, `identical_adjacent`, `competing_pairs` |
| Occlusion: one seed, both seeds, overlap, hands, reappearing, stacked | `one_seed`, `occlusion`, `occluded_twins`, `overlapping_distinct`, `hand_slide`, `copy_while_covered`, `stacked_twins` |
| Geometry: rotation, scale, layouts, wrong default profile, partial view, ambiguity | `rotated`, `scale_*`, `perspective`, `uncalibrated_ratio4`, `straddling_edge`, `cross_card_pairing`, `contaminated_spans` |
| Camera: translation, rotation, zoom, tilt, combined, landmark loss, calibration failure, manual recalibration | `--motion` scenes, `camera_shift`, `camera_zoom`; landmark loss and failure in `test_scene_registration.py`; recalibration in `test_calibration_template.py` |
| State: order, confidence, missing frames, delays, repeats, resets, seeking, speed | `--shuffle`, `--jitter`, `--drop`, and the frame faults above |

## Calibration evaluation (`replay.py --calibration`, `--motion`)

Every check uses points the fit never saw.

- **Snap, held out.** The template is snapped onto the first card of each camera scene's last frame. Box
  centres carry 1.5 px of noise. Distances between the other two cards' seeds are compared with the truth
  in table units:
  - 0.3 to 2.7% mean error under a still, shifted, turned, zoomed or knocked camera;
  - 3.8% under a 6% tilt, which a similarity cannot express.
- **Perspective corners, held out.** The four outline corners are placed by hand with 3 px of noise. Mean
  error is 6 to 25%, and up to 55%. One card is a short baseline, and the homography magnifies corner error
  across the table (TD-33).

  | Corner error | Mean distance error | Worst |
  |---|---|---|
  | 0 px | 0.3% | 2.6% |
  | 0.5 px | 2.1% | 10.3% |
  | 1 px | 4.0% | 19.3% |
  | 2 px | 7.8% | 33.6% |
  | 3 px | 11.7% | 44.4% |

  This is over 5 seeds and 3 scenes. Corners beat Snap on the tilted camera only within about 0.5 px.
- **Registration.** Error against the true camera on a 5x5 grid of the frame:
  - mean 0.0 to 0.07 px for nudges;
  - drift over a 30 s still scene with a passing hand: 0.0 px. Each frame is matched to the keyframe, so
    nothing accumulates;
  - a knock is held 2 frames, then recovered within 0.13 s.

## Failure handling (§14)

| Condition | Safe behaviour | Test |
|---|---|---|
| No calibration | The registration is the identity; tracking is in image pixels as before | `test_an_uncalibrated_session_maps_nothing` |
| Unreliable calibration | Hybrid refinement beyond 10% holds, amber in the status bar | `test_refining_follows_the_mode_the_lock_and_the_gate`, `test_the_calibration_status_says_how_the_camera_is_followed_and_turns_amber_when_held` |
| Camera motion beyond support | Too few matched points hold the last good registration; a knock is taken only after 3 frames | `test_a_covered_lens_holds_the_last_good_registration_and_recovers`, `test_a_knock_is_taken_only_once_it_lasts_and_a_one_frame_glitch_never` |
| Low classification confidence | Weak boxes keep a track seen but start none and sway no name | `test_weak_sightings_add_nothing_to_confirmation`, `test_weak_reads_do_not_sway_a_cards_name` |
| Ambiguous pairing | The pairing waits up to `DELAY_SECONDS` before either card is placed | `test_two_decks_a_pairing_in_doubt_waits_then_commits` |
| Identity unresolvable | A twin never seen is not invented: one card, one count | `test_a_card_laid_exactly_on_its_twin_is_one_card_and_no_second_is_invented` |
| Inconsistent inventory | An excess name is reported as a duplicate, never relabelled or counted | `test_card_seen_in_a_later_round_is_reported_as_a_duplicate`, `test_two_decks_a_held_copy_counted_after_the_last_copy_was_dealt_is_a_duplicate` |
| Learned model missing | Nothing live depends on one; the replay stops and says how to train it | `test_a_missing_learned_model_stops_with_how_to_train_it` |

## New debt

- **TD-32:** a whole table unseen for `ROUND_END_SECONDS` ends the round, so cards that come back are a new
  deal.
- **TD-33:** Perspective corners from one card are ill-conditioned.
- **TD-34:** repeated frames repeat name votes.

## Left for TASK-060

- **Cross-phase benchmark.** The scenes, their perturbed variants and `RECORD` are exported as recordings,
  replayed on each phase's merged code, and scored with today's scorer.
- **Benchmark configuration records.** Each one gets the revision, environment and inputs
  (`profiling.run_environment`).
- **Dead-code scan (TD-13).** Plus an unused-settings check, and a stale-documentation review.
- **New documentation.** Architecture, algorithm selection, and calibration usage.
- **Final material.** Limitations, recommendations, and a UI checklist.
