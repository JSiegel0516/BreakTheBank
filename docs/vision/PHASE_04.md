# Phase 04: temporal tracking and multi-deck support

Status: done (2026-12-07): TASK-053, and TASK-054 for the gaps. Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) B-007 and B-008.

## Plan

Keep physical card identities stable over time, and support several decks without merging identical cards
or repeating game events. The plan's parts:

- explicit lifecycle states;
- Kalman motion estimation;
- temporal association, with a tracker comparison;
- hysteresis;
- occlusion recovery;
- multiple hypothesis tracking if needed;
- multi-deck inventory, inventory consistency, and event integrity.

Decisions (user, 2026-12-07):

- Analyse the external trackers, and build what moving-card scenes need.
- `RECORD` (the user's 9,305-frame live recording of a 2-deck game) is an unlabelled regression replay.
- Lifecycle is a derived state.

## Lifecycle (`CardTracker.state`)

Derived from what the tracker keeps; there is no second state machine. It stays apart from the game's
rounds (ShoeLog, GameLog).

| Plan state | State | Meaning |
|---|---|---|
| Tentative | – | A track not yet confirmed: no card |
| Confirmed | `confirmed` | In view |
| – | `held` | A copy beside a card of its name, not counted yet |
| Temporarily occluded, lost | `occluded` | Hidden: covered, kept with its number. One state here. |
| Recovered | `recovered` | Back in view within 1 s of returning |
| Retired | `retired` | Picked up (removed after `HIDDEN_SECONDS`), or its round ended. It stays counted. |

`replay.py --frames` shows each card's state.

## Motion (`cardReader/motion.py`)

Six moving scenes show the need. On main, `sliding_pair`, `crossing_paths` and `hand_slide` fail on clean
replays, with merges, switches and up to 38 tag errors. The root cause is the track smoothing:

- A track moved 0.3 of the way to each box.
- At constant speed it lags about 2.3 boxes' motion per frame behind.
- So any card slid faster than about 25 px per frame (at 1080p) lost its tracks.

What now runs:

- **Filter:** a constant-velocity Kalman filter per track (x, y, vx, vy, real frame times; q = 5·10⁶ px²/s³,
  r = 9 px²).
- **Prediction:** it uses the velocity only after 4 sightings, and extrapolates at most 0.2 s past the last
  one.
- **Search:** a track faster than 3 match distances a second is also searched at its predicted position,
  whichever of predicted and current lies nearer. The gate stays the match distance.
- **Position:** once it has gone a match distance in 0.25 s (a slide, not jitter), it follows the filter's
  lag-free position. Otherwise the old smoothing is kept.
- **Matching cost:** a box of another rank costs one match distance more, so a track keeps its own name's
  box.

Evaluated and rejected, on evidence:

| Tried | Why dropped |
|---|---|
| Mahalanobis gate (3 sigmas of the innovation) | On `RECORD`, tracks unseen under a hand grew gates wide enough to take other cards' boxes: renames rose from 10 to 28, duplicates from 3 to 13 |
| The filter's position for every track | Jumpy face-down boxes and twin swaps threw it: extra cards on `RECORD`, and `three_copies_fanned` under heavy noise went from 1 switch to 7 |
| Prediction only once motion is sustained | It reacts too late: the smoothed track loses the box before the slide is recognised |
| Quick recovery (0.15 s re-confirmation where a hidden card was) | IDF1 after occlusion rose from 0.93 to 0.98, but `RECORD` renames rose from 10 to 21 and duplicates from 3 to 7 |
| Hungarian or optimal box-to-track assignment | Not needed: with prediction, the crossing paths keep their identities, and greedy matching on a cost gives the scenes' results (TD-09 stays open, to watch) |

With motion, every moving scene is perfect on clean replays. `hand_slide`'s two cards that only ever show
one corner have 4 ownership errors: they are seated by their corner (TD-19).

## Temporal hysteresis and occlusion

These already existed and are kept:

- the confirmation checks;
- the name vote over a window, with the suit rename share;
- the seat by centre;
- hidden, not removed, for `HIDDEN_SECONDS`;
- the out-of-sight rule, through which a covered card returns with its number.

A card back from a full occlusion is confirmed again (0.5 s) before it is bound. Its IDF1 is about 0.93,
with one fragment per card (TD-28).

## Tracker comparison

| Tracker | Its idea | Here |
|---|---|---|
| ByteTrack | Low-score boxes keep tracks alive | Already: boxes down to `SUSTAIN_CONFIDENCE` keep a track seen without voting |
| BoT-SORT | Camera-motion compensation and appearance (re-identification) features | Camera motion is Phase 05. Appearance cannot tell two copies of one card apart; the name does what re-identification would. |
| OC-SORT | Observation-centric re-update after occlusion; observation-based momentum | Close to the out-of-sight rule and returning hidden cards. Its momentum is what motion.py adds, for moving tracks only. |
| Custom geometry-aware tracker | Kalman filter plus assignment, on card observations | Built: motion.py, plus Phase 03's corner matching on top of seed tracks |

No external tracker is deployed. They all track boxes as objects. Here a physical card is two seeds, which
corner matching (Phase 03) joins: their association layer would duplicate it.

## Multiple hypothesis tracking

Not built. Phase 03's matcher already delays a close pairing by up to 0.5 s.

The one truly indistinguishable case is `stacked_twins`: a KH laid exactly on its twin. It reads as one
card, and no second is invented. Keeping that ambiguity is what the plan asks for.

## Multi-deck inventory (`CardTracker.inventory`)

The report covers:

- decks and size;
- visible cards and cards on the table;
- cards retired this shoe;
- names counted;
- face-down cards never revealed;
- remaining cards;
- names over their decks copies.

An excess is reported (as `duplicate` events always were), never relabelled or deleted. The replay summary
prints it.

## Event integrity

Covered by tests:

- a frame repeated 300 times counts once;
- two identical cards are counted twice, and again in a new shoe after R and Shift+R;
- occlusion and return;
- seat changes (`zone_change`, the slide scenes);
- split hands and round transitions (the existing reader tests).

## Gaps closed (TASK-054)

### Metrics added to `score_run`

| Plan metric | Score fields |
|---|---|
| HOTA | `hota`, `det_a`, `ass_a`, at one localisation threshold: the scripted boxes are exact, so a box either is its card's or is not |
| Occlusion recovery rate | `occlusions` (0.4 s or more without a box, then back) and `recovered` (back on the tracker card it had before) |
| Tracking latency | `bind_latency` (a card's first box to its first bound box) and `rebind_latency` (return after an occlusion to the first bound box) |

HOTA counts the boxes seen before a card is confirmed as misses, so a perfect scene scores about 0.86–0.91.
IDF1, counted from each card's first binding, scores those scenes 1.0.

On the scenes:

- first binding takes 0.48–0.58 s (`CONFIRM_SECONDS` 0.5);
- both occlusion scenes recover 2 of 2 occlusions;
- rebinding takes 0.47 s (TD-28).

### Optimal box-to-track assignment

A maximum-weight matching (networkx) replaced the greedy cheapest-first matching, with the same costs and
gate. It ran only on frames where boxes and tracks compete, since without a contest every pair stands. Two
variants were tried: most matches first, and least total cost alone. Both gave the same results:

- `RECORD`: event counts unchanged at 1 and 2 decks; mean time 0.22 ms per frame (0.45 before the
  no-contest shortcut).
- Clean scenes: unchanged.
- Under the heaviest noise:
  - `hand_slide`, seed 1, got worse: 3 merges, 9 switches and 86 tag errors, against 2, 7 and 48;
  - `hand_slide`, seed 2, got better: 0 merges and 6 tag errors, against 2 and 48;
  - `three_copies_fanned`, seed 2, newly failed: 2 merges and 6 switches.

The deploy rule (no worse anywhere) fails, so greedy stays. TD-27 needs better evidence per box, such as
glyph orientation, not a better solver over the same costs.

### Still not done, by evidence

- **Orientation and angular velocity in the Kalman state:** no reliable orientation source (Phase 02, image
  orientation failed its gates on real photos).
- **Scale in the state:** the span model (Phase 03) already tracks card size, per table region.
- **Mahalanobis gating:** rejected in TASK-053 on `RECORD`.

## Recommendations for Phase 05

1. Camera calibration and motion compensation:
   - `Similarity` and `IMAGE_TO_TABLE` (Phase 02) are the place for a homography;
   - `camera_shift` and `camera_zoom` already pass by tracking;
   - a calibrated table space would let spans and seats be set in table units.
2. Record `RECORD`-style clips with known cards, so the identity metrics run on real footage.
