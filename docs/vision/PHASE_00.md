# Phase 00: repository investigation and baseline

Status: done (2026-12-07). Findings start at [Existing architecture](#existing-architecture).
Recommendations for Phase 01 are at the end.

## Plan

### Objective

Establish a complete understanding of the existing application before introducing architectural changes.
Reproduce known duplicate-card defects and establish repeatable accuracy and performance benchmarks.

### Dependencies

[MASTER_PLAN.md](MASTER_PLAN.md), the existing repository, the existing trained YOLO model, and
representative gameplay footage.

### Scope

1. **Repository investigation:** YOLO inference entry points, detection output structures, model classes
   and confidence values, bounding box conventions, NMS configuration, seed deduplication, existing
   geometric calculations, card identity generation, tracking algorithms, player zone assignment, game-state
   updates, card counting and inventory, rendering and label positioning, configuration, existing tests and
   benchmarks, and calibration. Produce a data-flow diagram from detections to rendered labels and game
   events.
2. **Duplicate-class defect investigation:** reproduce two identical cards in different player zones,
   correctly positioned boxes, both labels stacked over one card, correct game state despite incorrect
   rendering, incorrect duplicate assignment to one player, persistent incorrect assignment, and flickering
   while cards stay still. Trace each detection through the pipeline. Treat these as hypotheses: dictionaries
   keyed by rank and suit, nonunique rendering keys, detection array index reuse, confidence-based sorting,
   stale coordinate references, shared mutable objects, asynchronous state updates, nonexclusive spatial
   assignment, class-based deduplication, track ID collisions, player zone ownership assumptions, and
   single-deck assumptions.
3. **Existing seed deduplication:** how opposite seeds of one card become one counted card, with the
   conditional decisions in the master plan (spatial, class-based, fixed pixel distances, player zones,
   several mechanisms, or none).
4. **Frame replay:** capture frame id and time, the source, raw detections (boxes, classes, confidences),
   track ids, player zones, calibration state, and game lifecycle state. Replay without rerunning YOLO,
   sequentially and frame by frame, repeatably, with detection order permutation, confidence perturbation,
   detection removal, and synthetic duplicate-class scenarios. Keep raw observations apart from processed
   state.
5. **Baseline dataset:** sequences with one visible seed, two opposite seeds, multiple distinct cards,
   identical cards in different zones and in the same zone, overlapping cards, rotated cards, different card
   scales, temporary occlusions, cards still for many frames, cards entering and leaving zones, camera
   translation and zoom, and angled footage. Annotate physical instances and game events.
6. **Baseline measurements:** detection accuracy, physical card count accuracy, seed association accuracy,
   false merges and splits, incorrect player assignments, duplicate and missed count events, label
   positioning errors, instance ID switches, latency, FPS (frames per second), and resource use, with YOLO
   inference latency apart from downstream processing.
7. **Diagnostic output:** trace detection, seed, observation, physical instance, player zone, rendered label,
   and game event, through structured logs rather than permanent interface clutter.

### Acceptance criteria

- The existing architecture is documented, and current deduplication is understood.
- Known defects are reproduced where possible; unreproduced ones are documented.
- Suspected root causes are supported or rejected by evidence.
- Deterministic frame replay is available, with baseline accuracy and performance measurements.
- No unnecessary production behavior changes.

## Existing architecture

Everything runs in image space: pixels of the frame after the camera rotation. There is no table space,
card-local space, homography, or calibration.

| Plan layer | Code today |
|---|---|
| Raw YOLO detections | `cardReader/detector.py` `Detector` returns `cards.Detection`: label, confidence, centre, and xyxy box in frame pixels. 53 classes (52 faces and `BACK`). Agnostic NMS at `NMS_IOU` 0.7, kept down to `SUSTAIN_CONFIDENCE` 0.4. |
| Seed observations | `tracker.Track`: one corner index followed across frames. Each box joins the nearest track within `MATCH_DISTANCE` (3% of frame width). A track keeps its recent sightings, a name vote, and a confirmed flag. |
| Frame-level card hypotheses | None separate. Corner association happens once, when a confirmed track is first bound to a card (`CardTracker._card_for`). |
| Persistent physical instances | `cards.Card`, numbered by placement within a round. A bound track never moves to another card. |
| Game events and inventory | `cards.Event`; `CardTracker.shoe_seen` (names counted this shoe, at most `decks` copies each); `shoeLog.ShoeLog` (hands per round); `gameLog.GameLog` (marks, accuracy). |
| Player zones | `seats.SeatLayout` polygons in image pixels, saved as frame fractions. `table.Table.seat_of` tests the card's position, which is its oldest live corner index. |
| Rendering | `hud.Hud.draw`, the video overlay. The browser page renders `sidebar/snapshot.py`, which reads the tracker's cards, not the boxes. |

### Data flow

```mermaid
flowchart LR
    cam[Camera frame] --> rot[rotate] --> pre[preprocess] --> det[Detector<br/>YOLO + agnostic NMS]
    det -->|Detection list| match[CardTracker._match<br/>greedy nearest track]
    match -->|track per box<br/>tracker.matched| confirm[confirmation checks<br/>time, rank vote, confidence, still]
    confirm --> bind[_card_for<br/>bind track to a Card]
    bind -->|tracker.bound| cards[(round: Card list)]
    cards --> events[Events<br/>placed, renamed, held, merged ...]
    events --> count[(shoe_seen<br/>running count)]
    cards --> table[Table.seat_of<br/>point in seat polygon]
    table --> shoelog[(ShoeLog hands)]
    cards --> snap[snapshot.py] --> page[Browser page]
    det -->|Detection list| hud[Hud.draw]
    cards --> hud
    hud -->|_card_box: topmost box<br/>with the card's name| tags[Video tags]
    events --> csv[--log CSV]
    count --> game[GameLog]
```

The overlay tags are the one consumer that does not use the tracker's resolved state. `Hud.draw` colours
each box by `tracker.bound`, but places each card's tag by its name alone (`Hud._card_box`).

### Existing algorithm inventory

| Master plan algorithm | In the code |
|---|---|
| NMS | YOLO's agnostic NMS, IoU (intersection over union) 0.7 |
| Spatial association | Greedy nearest neighbour, one to one, within `MATCH_DISTANCE` (`_nearest_pairs`). Not Hungarian. |
| Temporal smoothing | Name vote over `LABEL_WINDOW_SECONDS` (1.5 s) |
| Hysteresis | Confirmation needs 0.5 s seen within 0.7 s, 80% rank agreement, mean confidence 0.7, and movement under 0.6% of width. A suit change needs 2/3 of the reads. |
| Track lifecycle | Unseen 1 s: hidden. Hidden 5 s: removed. No card for 3 s: round over. |
| Median estimation | Corner span: median of the last 600 two-corner distances, after 12. Card size: median face-down box diagonal. |
| Normalized geometric constraints | Pip band (25–75% along the corner line, 15% across), span tolerance ±35% |
| Assignment | Face-down spots matched one to one, nearest first, with one reassignment step (`_claim_back_spot`) |
| Not present | PCA, image moments, homography, calibration, Procrustes, RANSAC, MAD, Kalman, ByteTrack and similar, optical flow, ArUco, extra machine learning |

## Existing seed deduplication

How two opposite seeds of one card become one counted card depends on the deck count.

- **1 deck: class-based.** A new face track joins the round's card of its name anywhere on the table. Any
  two boxes of one name are one card. This is correct only while the shoe really holds one copy of each
  card. With two physical King of Hearts on the table, the probe gave one card with four tracks, counted
  once, and tagged on one box.
- **2–3 decks: spatial, several mechanisms.** In order: the same corner (within 0.5 match distances), the
  card's body (pip band), out of sight (any distance), and the same-card distance with at most two live
  corners. Then the other-suit corner, held copies (`COPY_HOLD_SECONDS`), and folding on rename.
- **Fixed pixel distance.** The same-card distance is `SAME_CARD_DISTANCE`, 12% of frame width (230 px at
  1920). It widens to 1.2× the face-down box diagonal only once 12 `BACK` boxes are measured. The corner
  span is measured, but only checks a track nearer than the span. It never widens the join distance.
- **Player zones** play no part in deduplication.

The 2-deck mechanisms disagree in two places:

- The out-of-sight rule ignores distance entirely and fires on one missed frame.
- The span rules are off until some card has shown both corners.

## Defect reproduction

All four are fixed in [Phase 01](PHASE_01.md). Each defect was reproduced with `replay.py` on scripted scenes (`cardReader/scenarios.py`, 1920×1080,
15 fps, `settings.py` values). Defect 3 was also reproduced on real detections. Each is pinned as an
expected failure in `tests/test_replay.py`.

| # | Defect | Root cause | Evidence |
|---|---|---|---|
| D1 | Tags of identical cards stack on one card and jump between cards | `Hud._card_box` takes the topmost box with the card's name, not the boxes bound to the card. Its docstring assumes one deck. | `identical_two_zones`: 23 tag errors. `stationary_noisy`: 428 tag errors in 450 frames as missed boxes change which box is topmost. The cards, seats and count are right. |
| D2 | A second copy is absorbed into the first: it is never placed or counted, and its seat is lost, permanently | Out-of-sight rule: a card whose every track missed this frame (`missed > 0`) takes a new track of its name at any distance. A bound track never rebinds. | `copy_while_covered`: copy 1 missed for 5 frames while copy 2 confirms. Result: 1 card holding 4 tracks, recall 0.5, 1 missed count. Probe: one missed frame at the confirming step is enough. |
| D3 | One card becomes two cards, counted twice | Fixed same-card distance (12% of width) at 2+ decks, before any face-down card is measured | `scale_large` (300 px seed diagonal): 2 cards, 1 duplicate count. Real photo (`still`, 1920 px wide): corner spans 287–297 px. At 2 decks its 16 cards become 32, and the running count is −6 instead of −3. |
| D4 | Two fanned copies in one zone share seeds | With the first card's far corner covered and no span measured, the copy's near corner is free to join the first card | `identical_same_zone`: 1 false merge, 1 false split, 23 tag errors. The count is right, since the copy hold counts the copy later. |

The master plan's observations against this evidence:

| Observation | Status |
|---|---|
| Labels stacked over one physical card | Reproduced: D1 |
| Correct game state despite incorrect rendering | Reproduced: D1 leaves cards, seats and count right |
| Incorrect duplicate assignment to one player | Reproduced: D2 (the copy joins the first card's seat) |
| Incorrect associations persist | Reproduced: D2 and D4 (bound tracks never rebind) |
| Flicker while cards stay still | Reproduced for tags (D1). Seat flicker not reproduced: 0 seat changes in every scenario. |

The hypotheses from the plan:

| Hypothesis | Verdict | Evidence |
|---|---|---|
| Dictionaries keyed by rank and suit | Supported | `_card_box` filters by name. The 1-deck join is by name. |
| Nonunique rendering keys | Supported | D1 |
| Detection array index reuse | Rejected | `tracker.bound` and `matched` are rebuilt per frame in detection order. The trace stays consistent under `--shuffle`. |
| Confidence-based sorting | Minor | New tracks start highest confidence first. This changes placement numbers only; the count is unchanged under `--shuffle`. |
| Stale coordinate references | Not supported | `card.x, card.y` update every frame from the oldest bound track. Hidden cards keep their last spot by design. |
| Shared mutable objects | Not supported | Cards are shared by reference on purpose; nothing copies or mutates them out of turn |
| Asynchronous state updates | Rejected | One loop thread. The page server only queues actions for the loop (`drain_actions`). |
| Nonexclusive spatial assignment | Supported | D2 (one card takes tracks of two physical cards) and D1 (tags are not exclusive) |
| Class-based deduplication | Supported | 1-deck mode, by design |
| Track ID collisions | Rejected | Track ids only increase (`_next_id`) |
| Player zone ownership assumptions | Untested risk | The seat comes from the oldest corner index, not the card's centre. A card straddling a zone edge can land in either zone. |
| Single-deck assumptions | Supported | `_card_box` ("one deck, so they are all this card") |

## Replay

`read.py --record` writes every processed frame's boxes and every key or page action to a JSONL file
(`cardReader/detectionLog.py`). `replay.py` reruns a headless `Reader` on it at the recorded times, with
`settings.py` as it is now. A recorded live run and its replay gave identical event logs.

```bash
python read.py --source clip.mp4 --record clip.jsonl --no-display
python replay.py clip.jsonl                        # events, count, timings
python replay.py clip.jsonl --decks 2              # as if the shoe held 2 decks
python replay.py clip.jsonl --frames 120-180       # box -> track -> card -> seat -> tag, per frame
python replay.py clip.jsonl --trace trace.jsonl    # the same for every frame, as JSONL
python replay.py clip.jsonl --log clip.csv         # then: python evaluate.py --log clip.csv --expected ...
python replay.py clip.jsonl --shuffle --jitter 0.05 --drop 0.1 --seed 3
python replay.py clip.jsonl --copy KH:400,0        # a synthetic second KH 400 px right of every KH
python replay.py --scenarios --csv scores.csv      # every scripted scene, scored
python replay.py --scenarios --only copy_while_covered --decks 2 --frames 38-46
```

The trace is the diagnostic chain the plan asks for: detection index, track id, card number, seat, tag box,
events. Scripted scenes add the physical card id of every box.

What a recording does not hold yet: calibration state (none exists), the Game bar's state (game actions are
recorded but not replayed), and alternative class scores (YOLO's NMS output keeps one class per box).

## Baseline dataset

There is no gameplay footage in the repository or on the development machine. Phase 00 therefore measures
on 15 scripted scenes, each with known physical cards, plus one real recording.

| Scene | Covers |
|---|---|
| `one_seed`, `two_seeds` | one visible seed; two opposite seeds |
| `distinct_cards` | several distinct cards |
| `identical_two_zones`, `identical_same_zone` | identical cards in different zones and in one zone |
| `overlapping_distinct` | overlapping cards |
| `rotated`, `scale_small`, `scale_large` | rotation (90°, 30°); seed diagonals of 150 and 300 px |
| `occlusion` | every seed out of view for 2 s |
| `stationary_noisy` | 30 s still, 15% of boxes missed at random |
| `copy_while_covered` | a copy dealt while the first is covered |
| `zone_change` | a card slid from one zone to another |
| `camera_shift`, `camera_zoom` | camera translation and zoom |

The real recording is `still`: one labelled table photo of 16 cards, held for 6 s. Its
detections come from the live model. It is not committed: it is a frame of a team export, rebuilt by
writing the photo to a video and recording it.

### Shot list for real clips

Record each at the usual camera height, 10–20 s, with `DECKS = 2` and
`python read.py --source <camera> --record <name>.jsonl --log <name>.csv`. Write `<name>Expected.csv`
(see docs/reading.md, "Scoring a recorded run"). Note which cards are the same physical card.

1. One card dealt to P1, then its far corner covered by a finger.
2. Three different cards to three seats.
3. Two copies of one card (two decks) in different seats, dealt 2 s apart.
4. The same, while a hand passes over the first copy as the second lands.
5. Two copies fanned in one hand.
6. A card turned sideways, and one at about 30°.
7. Every card still for 60 s.
8. A card slid from one seat to the next.
9. The camera nudged, and zoomed in about 10%.
10. The camera lowered until the cards are about a third bigger, then items 2 and 3 again.
11. Angled footage: the camera tilted about 20° from straight down.

## Baseline measurements

[BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) has the full tables and environment. In short:

- 11 of the 15 scenes score perfectly at every deck count they allow. The 4 that do not are D1–D4.
- The picture is unchanged under shuffled box order, confidence noise of 0.1, and 10% dropped boxes. One
  exception: with 10% dropped boxes, `identical_same_zone` also misses one count.
- Downstream processing (`Reader.process`) takes 0.02–0.05 ms per frame on the scenes. It takes 0.41 ms
  (p95 0.45) on the 32-box real recording at 1 deck, and 0.62 ms at 2 decks.
- YOLO takes 61 ms per frame on Apple M4 Pro (MPS, 1280 px). Downstream processing is under 1% of the
  frame budget.
- Detection accuracy is unchanged from [docs/results.md](../results.md): model 5 has precision 0.977 and
  recall 0.984 on the real validation photos.

## Recommendations for Phase 01

In order of value for effort:

1. **D1, tags:** place each tag on a box bound to its own card (`tracker.bound`), falling back to the card's
   position. This is the rendering defect the plan opened with, and it is local to `hud.py`.
2. **D2, out of sight:** limit the out-of-sight rule. A copy far away (beyond a card span) while the first
   card is merely missed this frame should be a new card. Candidates: require the card hidden, or missed
   for longer than a short time, or within a measured span.
3. **D3, scale:** derive the same-card distance from the measured corner span, not a fixed share of the
   width. Each card's own two corners provide the span; the 3:4:5 geometry gives the expected seed
   rectangle. This is the first use of the geometric foundation (Phase 02 can generalise it).
4. **D4, fanned copies:** until a span is measured, do not let a track much nearer than a plausible span
   join a card showing one corner. Alternatively, measure the span from the first card showing both
   corners at once.
5. Keep `tests/test_replay.py`'s expected failures as the acceptance tests. Each fix turns one green, and
   the strict marker fails the suite if a fix lands without removing it.
6. Record the shot list, then add the clips to the baseline before Phase 01 changes land, so each fix is
   compared on real footage too.
