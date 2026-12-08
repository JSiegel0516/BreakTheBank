# Architecture and algorithm selection

How the reader turns a video frame into counted cards, which algorithms each stage uses and why, and what is
left. This describes the code after Phase 07 (TASK-060). Measurements are in
[BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md), and known problems in [TECHNICAL_DEBT.md](TECHNICAL_DEBT.md).

## Pipeline

```
camera frame (camera.py)
  -> rotate, preprocess (preprocess.py)
  -> YOLO corner indices, one box per seed (detector.py)                       image space
  -> camera registration: image -> reference view (sceneRegistration.py)
  -> boxes mapped into the reference view (cameraModel.Calibration)            reference space
  -> tracks: one per corner index, Kalman-predicted while moving (tracker.py, motion.py)
  -> seed association: corners paired into cards by a global matching on
     geometry, scale, timing, class and confidence evidence (tracker._associate, spanModel.py)
  -> cards: lifecycle, copies, inventory and counting (tracker.py)
  -> seats and hands (table.py), the count (blackjack.py), the shoe log (shoeLog.py)
  -> overlay (hud.py) and the page (sidebar/), mapped back to image space
```

`cardReader/reader.py` runs this once per frame (`Reader.process`), and `read.py` owns the camera, the detector
and the page. `replay.py` runs the same `Reader` on recorded boxes, without the detector.

### Representations

The master plan asks for five distinct representations. Each one exists once:

| Representation | Type | Where |
|---|---|---|
| Raw detections | `cards.Detection` (label, confidence, centre, box, optional glyph angle) | detector output; `Reader.last_detections` |
| Validated seed observations | `tracker.Track`: one corner index over time, with its sightings, name votes and motion | `CardTracker.tracks` |
| Frame-level card hypotheses | the corner matching's pairings and margins | `CardTracker.association`, `_paired` |
| Persistent physical cards | `cards.Card` with a never-reused `instance`, a placement number per round, a state | `CardTracker.round` |
| Game events and inventory | `cards.Event`; `shoe_seen`, `shoe_duplicates`, `inventory()` | tracker, `shoeLog.py`, `gameLog.py` |

Rendering, seats, the count, the game log and the inventory all read the tracker's cards, so they always
agree.

### Coordinate spaces

| Space | Units | Used for | Transform |
|---|---|---|---|
| Image | pixels of the current frame | boxes, the overlay, the page's clicks | from the camera |
| Reference | pixels of the session's keyframe | tracking, seats, spans | `Calibration.registration` maps image to reference, measured per frame |
| Table | seed diagonals (card units) | calibration quality, scale across a tilted table | `Calibration.perspective` maps reference to table (template or span plane) |
| Card-local | seed diagonals from the card's centre | profiles, reconstruction, the template | `CardPose.to_image()` |

Every conversion goes through a `Transform` (`cameraModel.py`), and every transform has an inverse. With a
still camera and no calibration, the registration is the identity, and tracking runs in image pixels exactly
as before Phase 05.

### Configuration

- Every threshold is in `settings.py`. It is validated at import, and the tracker receives it through
  `TrackerConfig.from_settings`.
- Deck geometry lives in `cardProfiles.yaml` and is chosen by `CARD_PROFILE`. `calibrate.py` measures a
  profile.
- Per-installation state is not committed: `data/seats.json` (zones), `data/cameras.json` (the applied
  calibration and the last good one) and `results/` (games).
- `TrackerConfig.ablate` switches components off for `replay.py --ablate`. It is always empty live.

## Algorithm selection

Each choice below was measured on identical replay inputs. The B numbers point to the evidence.

### Selected

| Stage | Algorithm | Why |
|---|---|---|
| Detection | YOLO11n (model 5), 1280 px, agnostic NMS at IoU 0.7, on the GPU by default | 98.7% of corners right on real photos. The GPU detects in 16 ms per photo instead of 54.5, with identical boxes (B-013). |
| Card geometry | Per-deck profiles of the seed rectangle (3:4:5 by default), with `span_per_index` calibrated from data | A wrong default split close-up cards in two (B-000 D3). Profiles and measured spans fixed it (B-002, B-003). |
| Seed scale | A robust span: median and MAD, validated samples first, and a RANSAC tilt plane over distinct places | Removing measured spans adds 10 failing runs and 30 missed counts (B-013). The place rule stops one card from tilting the plane (B-014). |
| Seed association | Weighted log-likelihood edges (geometry, scale, co-appearance, suit, confidence), with a maximum-weight matching per connected component, and a wait while the margin is under 1.0 | Greedy pairing has 3× the switches (B-013). Without the geometry terms, failing runs go from 20 to 28. |
| Temporal tracking | A constant-velocity Kalman filter per track, used only while the track moves | Without it, failing runs go from 20 to 47 and wrong seats from 1 to 19: the largest single gain (B-013). |
| Box-to-track matching | Greedy on a cost of distance and name | Optimal assignment was no better: 11 failing runs against 10 (B-008). |
| Lifecycle | Confirm in 0.5 s with name agreement and confidence; hide after 1 s; retire after 5 s; copy hold 1.5 s | Fixed the four Phase 00 defects D1 to D4 (B-002). |
| Confidence | A start and a sustain band (0.6, 0.4), and a name vote over a window | Weak boxes keep a track seen but never start one (B-013 hysteresis ablation). |
| Inventory | `decks` copies per name; an excess is reported as a duplicate, never relabelled | RECORD's 52 repeated cards (a deck dealt twice) are reported, not counted (B-013). |
| Camera motion | Shi-Tomasi features on the keyframe, Lucas-Kanade flow seeded by ORB, RANSAC, then a model chosen by evidence, with step and coverage guards | Under 0.2 px error and no drift over 30 s; a knock is recovered in 0.13 s, at 4–5 ms per frame (B-011, B-013) |
| Calibration | A card template snapped to one card's corners (similarity), Perspective corners, and Hybrid refinement from the span plane | Snap is within 0.3–3.8% on cards the fit never saw (B-013) |

### Rejected or not deployed

| Algorithm | Result | Entry |
|---|---|---|
| Seed orientation from crops (PCA, templates) | Axis p90 19.9° and 88% facing right on real photos: fails the gates | B-004 |
| Learned orientation (HOG + SVR, CNN) | The CNN passes its gates (3.9°, 99.4%), but even perfect angles bring no end-to-end gain | B-012 |
| Confidence calibration (Platt, isotonic) and evidence fusion | The model is underconfident, not confused; corner misses are rare | B-005 |
| Soft and class-aware NMS | No gain over agnostic NMS at the live floor | B-005 |
| Optimal box-to-track assignment | No better than greedy | B-008 |
| Half precision, spatial indexing, skipping still cards, sparser registration, full-frame rectification | Under 1 ms saved, or under 1% of the frame, or a risk of wrong seats | B-013 |
| Learned pairing, keypoint models | No real labelled data with identical copies; no deficiency they would address | PHASE_06 |
| ArUco markers | Not needed while table texture is enough on synthetic video; kept as the fallback if real felt holds too often | PHASE_05, TD-30 |

## Known limitations

- **Validated on scripted boxes, synthetic video and one live recording, not on annotated real footage.**
  Gameplay accuracy against ground-truth events, real felt for motion compensation, and learned models on
  live crops all wait for recorded video (TD-12, TD-30, TD-31).
- **Identical twins:**
  - A card laid exactly on its twin is one card: nothing in the image shows the lower one (`stacked_twins`).
  - Twins covered together and returned under heavy noise can merge (TD-26).
  - Three copies slid together can switch under heavy noise (TD-27).
- **A whole table unseen for 3 s ends the round,** and cards that come back are a new deal (TD-32).
- **Perspective corners placed on one card are ill-conditioned:** 1 px of corner error gives 4% distance
  error across the table (TD-33).
- **Four-index decks are out of scope:** two boxes per card are assumed (TD-17).
- **Detection limits:** a 4K frame is shrunk to 1280 px with no tiling. Synthetic training boxes cover the
  whole index, while real labels cover the rank only (TD-21).

## Future work, in order

1. Record short real sessions as video with known cards: the Phase 00 shot list, at 1 to 3 decks, with
   deliberate camera nudges. Replay them with `replay.py --suite`-style perturbations, and label the events
   for `evaluate.py`. This single step unblocks TD-12, TD-26, TD-27, TD-30, TD-31 and the gameplay accuracy
   criteria.
2. Make the round end a decision on evidence rather than a timeout. A card reappearing where a card of its
   name lay within a few seconds of a timed round end is that card (TD-32).
3. Fit the calibration's perspective to several snapped cards, each adding two points, instead of one card's
   corners (TD-33).
4. Split `tracker.py` (1,800 lines) into association, lifecycle and counting modules, behind its present
   interface (TD-08).
5. Re-measure learned orientation on live crops before any deployment (TD-31).
