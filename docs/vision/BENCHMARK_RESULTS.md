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
