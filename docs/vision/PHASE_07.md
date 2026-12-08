# Phase 07: optimization and final validation

Status: done (2026-12-07).

- Part A, TASK-059: profiling, optimization, ablations, stress tests, calibration checks and failure handling
  (B-013).
- Part B, TASK-060: the cross-phase benchmark on identical inputs, the code audit, UI checks, the architecture
  document and the final acceptance review (B-014).

Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md). Architecture and algorithm choices:
[ARCHITECTURE.md](ARCHITECTURE.md).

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

## Part B decisions (user, 2026-12-07)

- `replay.py --phases` for the cross-phase benchmark, with `cardReader/phaseReplay.py` as the driver in each
  phase's worktree.
- `uvx vulture` for dead code, not added to the project. Only verified-unused items are removed.
- UI checks run headless (read.py on synthetic video, the page driven over Chrome DevTools), with screenshots
  for the user's review.
- Fix the span-plane bug the UI check found, keeping it only with no regression (agreed after it was found).

## Cross-phase benchmark (`replay.py RECORD --phases`)

The 540 runs and `RECORD` were replayed on the merge commit of every phase, each with its own code and settings,
and scored alike (B-014).

| Phase | Failing runs | Duplicate counts | Wrong seats | IDF1 |
|---|---|---|---|---|
| Original | 253 | 19 | 48 | 0.885 |
| Phase 01 | 131 | 39 | 40 | 0.890 |
| Phase 02 | 97 | 16 | 19 | 0.909 |
| Phase 03 | 47 | 0 | 19 | 0.939 |
| Phases 04 to 07 | 20 | 0 | 1 | 0.980 |

Before scoring old phases, the exported inputs replayed on today's code reproduced `--scenarios` and `--suite`
exactly. The only regression in the history is Phase 01's two-deck duplicates, which Phase 02 removed.

## Code audit (§15)

| Check | Finding | Action |
|---|---|---|
| Dead code (`uvx vulture --min-confidence 60`) | 33 hits, each checked by hand:<br>• HTTP handler methods and score fields read through `asdict` are false positives;<br>• `dealer_odds`, `poses_from_two_seeds`, `shoe_pending` and `shoe_locked` are tested, documented helpers;<br>• `pair_fit` with `PairFit`, `IMAGE_TO_TABLE`, `hud.BLACK` and `deck.display` have no caller. | The last four removed (TD-13 fixed) |
| Unused settings | Every name in `settings.py` is read somewhere | None |
| Dependencies | `pathlib` is a PyPI backport of a standard-library module. `pandas` is not imported by any `.py` file, but the report notebook uses it. `torchvision` is needed by ultralytics. | `pathlib` removed. `pandas` and `torchvision` kept, with comments. |
| Duplicate state | Each of the five representations exists once (ARCHITECTURE.md). The seat of a card is derived, never stored twice. | None |
| Stale documentation | read.py's docstring named `dealer_odds` for the page, which uses `dealer_final_odds` | Fixed |
| Naming | camelCase module files (`shoeLog.py`) are the package's convention, with snake_case code | None (master plan 8.7) |
| Complexity | `tracker.py` is 1,800 lines (TD-08). `replay.py` is 900 lines: replay, scoring suites, motion, calibration and phases. | Recorded (TD-08, TD-36) |
| Missing tests | Every module is imported by a test except `cardArt.py`, which the synthetic scenes exercise. `phaseReplay.py` gained one. | Test added |

## UI checks (§13)

read.py ran on a 300 s synthetic clip in a temporary worktree, so your `data/` was untouched. The clip showed:
- two identical KH in P1 and P4, and a 9D;
- a camera nudge of (−50, 30) px;
- a passing hand.

The page was driven over Chrome DevTools at 1600×1000. Screenshots are in the scratchpad for review, not
committed.

| Check | Result | Evidence |
|---|---|---|
| Labels stay on their cards | Pass | Screenshot 01: each tag over its own card |
| Identical cards have separate labels and hands | Pass after the fix | P1 KH #1, P4 KH #2. Before the fix, P4 also showed a phantom KH #3 (TD-35) |
| Diagnostic overlays can be hidden | Pass | Numbers and grey boxes toggle off and on (`latest.view`) |
| Calibration controls work | Pass | Calibrate opens the toolbar. Snap fits (size ratio 0.97). Apply stores it at 0.0 px error, 2 of 2 anchors. |
| Template manipulation is responsive | Pass | A drag round trip to the reader and back takes 157 ms |
| Calibration persists | Pass | Apply writes `data/cameras.json`. After a restart, Last good restores the pose to 0.1 px. |
| Zones follow the camera | Pass | After the nudge, the zone overlay moves (−24.1, 14.6) page px and the table (−24.1, 14.4): one motion. Labels stay on their cards. |
| Game controls, reporting, export | Pass | Start and End game save the summary PNG, the CSV and the results dashboard |
| No page errors | Pass | No script exceptions in any run |

## Final acceptance criteria (§17)

| Requirement | Status | Evidence |
|---|---|---|
| Independent identities for identical cards | Met on scenes; partly unmet under heavy noise | 21 identical-card scenes. Final failures: `stacked_twins` (impossible), `occluded_twins` and `hand_slide` under heavy noise (TD-26, TD-27). |
| Correct association of opposite seeds | Met | Global matching, geometry and spans each measured by ablation (B-013). The span-plane fix closes the one live failure found. |
| Stable labels and player assignments | Met on scenes | Wrong seats from 48 to 1, tag errors −98% (B-014) |
| Accurate game events and counting | Met on scenes and `RECORD`; unverified on annotated footage | 0 duplicate counts in 540 runs. `RECORD` reports every excess. No annotated real games exist (see below). |
| Robust partial observations | Met, with one limit | One-seed and covered-corner scenes pass. A whole table unseen for 3 s ends the round (TD-32). |
| Configurable card profiles | Met | `cardProfiles.yaml`, `calibrate.py` (B-003) |
| Functional hybrid calibration | Met | B-010; UI check |
| Interactive manual template alignment | Met, with one limit | UI check. Perspective corners on one card are ill-conditioned (TD-33). |
| Supported camera transformations | Met on synthetic video; unverified on real felt | B-011, B-013 drift and recovery; UI zones follow (TD-30) |
| Explicit uncertainty | Met | Pairings in doubt wait. Copies are held. Calibration and camera motion hold. Excess names are reported, never relabelled. |
| Reproducible benchmarks | Met | `--suite`, `--phases`, `--profile`, fixed seeds, the environment record |
| Existing functionality preserved | Met | 1,367 tests; UI game controls; `RECORD` at 1 deck identical in every phase |
| Acceptable performance | Met | 26 fps at 4K and 45 fps at 1080p on the GPU. The reader takes under 0.4 ms at p95 (B-013, B-014). |

### Unmet or unverified requirements

1. **Gameplay accuracy on annotated real footage (§10).**
   - Reproduction: no labelled game video exists. `RECORD` holds detections without truth.
   - Root cause: the project has had no recordings with known cards (the user's choice, for now).
   - Severity: high for confidence, unknown for behaviour.
   - Operational limit: real-table accuracy is inferred from the scenes, photos and one unlabelled session.
   - Next steps: record the Phase 00 shot list as video with a written card log. Then score it with
     `evaluate.py --expected`, and replay it with `replay.py --suite`-style perturbations (ARCHITECTURE.md, future
     work 1).
2. **Identical twins under heavy noise (TD-26, TD-27).**
   - Reproduction: `replay.py --suite`, failing runs `occluded_twins/2/heavy`, `hand_slide/3/*`.
   - Root cause (hypothesis): when twins return together, or three copies slide together, the boxes are
     reassigned by timing and distance only.
   - Severity: medium.
   - Operational limit: with 2–3 decks, identical cards moved together under poor detection can swap labels.
   - Next steps: measure on real video first. Optimal assignment and perfect angles were tried without gain
     (B-008, B-012).
3. **Round end after 3 s of an empty table (TD-32).**
   - Reproduction: `replay.py --suite --speed 0.5`, `occlusion` runs.
   - Root cause: a timed round end.
   - Severity: medium.
   - Operational limit: cover the whole table for no more than 3 s mid-round.
   - Next steps: ARCHITECTURE.md, future work 2.
4. **Perspective corners (TD-33).**
   - Reproduction: `replay.py --calibration`.
   - Root cause: one card is too short a baseline.
   - Severity: medium.
   - Operational limit: prefer Snap with Hybrid.
   - Next steps: ARCHITECTURE.md, future work 3.
5. **Real felt for camera motion (TD-30).**
   - Reproduction: none possible without video.
   - Severity: medium.
   - Operational limit: plain felt may hold too little texture, and the status shows `held`.
   - Next steps: real video; ArUco markers if needed.

## Deliverables (§18)

| Deliverable | Where |
|---|---|
| Optimized production pipeline | GPU default, TD-25, the index-size cache and span-plane places (B-013, B-014) |
| Regression suite | 1,367 tests; `replay.py --suite` and `--phases` |
| Final benchmark results | BENCHMARK_RESULTS.md, B-014 |
| Final technical debt | TECHNICAL_DEBT.md |
| Architecture and algorithm selection | ARCHITECTURE.md |
| Calibration usage | [reading.md, Camera calibration](../reading.md#camera-calibration) |
| Known limitations and recommendations | ARCHITECTURE.md; the unmet list above |
