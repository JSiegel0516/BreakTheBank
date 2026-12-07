# Phase 01: physical identity and bug resolution

Status: done (2026-12-07, TASK-048). Results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) B-001 and B-002.

## Plan

Resolve duplicate-class identity collisions and establish consistent physical card identity throughout the
application, before any sophisticated geometry or machine learning. The work:

- separate class, detection, observation and physical-instance identity;
- find or build one authoritative instance state;
- anchor rendering to instances;
- assign zones from spatial and temporal evidence;
- keep consumers on one state version;
- make game events idempotent;
- make association independent of detection order, and keep ambiguity when evidence is short.

Required regression scenarios are listed in [Regression tests](#regression-tests).

## Identity model in the code

| Plan identity | Code | Notes |
|---|---|---|
| Class identity (`classId`) | `Card.label`, `Detection.label` | Never used as a unique key after Phase 01 (see [Rendering](#rendering-consistency)) |
| Detection identity | Index in the frame's detection list | Traced by `replay.py` as `TracedBox.index` |
| Observation identity | `Track.id` (one corner index over time), `CardTracker.matched` | Track ids only increase |
| Physical instance identity (`instanceId`) | `Card` object; `Card.instance` (new) | `Card.order` is the placement number, restarting each round |

`Card` fields against the plan's suggestions:

| Plan field | Card field |
|---|---|
| `instanceId` | `instance` |
| `classId` | `label` |
| `imagePosition` | `x, y` (oldest live corner), `centre` (new) |
| `playerZoneId` | `Table.seat_of(card)` |
| `trackStatus`, `lifecycleState` | `hidden`, `held`, `counted`, and membership of `round` |
| `firstObservedAt` | `placed_frame` |
| `lastObservedAt` | `last_seen` (new) |
| `associatedSeedIds` | The tracks bound to it (`CardTracker._tracks_of_card`) |
| `classProbabilities` | The name vote over its tracks |

Not added: table position, boundary, orientation and scale. They belong to Phase 02.

## Authoritative instance state

`CardTracker.round` is the one registry. Every consumer reads the same `Card` objects:

- `Table` (seats, hands);
- `ShoeLog` (results);
- `GameLog` (marks);
- `snapshot.py` (page);
- `Hud` (video).

Phase 00 found one consumer that resolved identity on its own: the video tags (`Hud._card_box`, by name). It
now reads the tracker's per-box binding (`CardTracker.bound`). No competing registry remains.

## Root causes and fixes

| Defect | Origin (plan §10) | Root cause | Fix |
|---|---|---|---|
| D1 tags stack and jump | Rendering | `Hud._card_box` took the topmost box of the card's name | It takes the topmost box bound to the card. With none bound, the tag stays at the card's last position. |
| D2 copy absorbed | Seed association | The out-of-sight rule joined a card missed for one frame at any distance | Not in two places: the card must have been last seen before the new track was first seen (`Card.last_seen`, `Track.first_seen`) |
| D3 large card split | Seed association, fixed pixel threshold | A fixed 12% of frame width joined a card's corners until a face-down card was measured | `expected_span`: the measured corner span, else 7.2 × the median index box length. The join distance is at least 1.35 × it. |
| D4 fanned copies share a corner | Seed association | The minimum corner distance waited for a measured span | It uses `expected_span`, known from the first frames |
| TD-06 seat by first corner | Zone assignment | `seat_of` used the oldest corner | It uses `Card.centre`, the midpoint of the two corners |

The ratio 7.2 was measured, not assumed:

- 6.7–7.8 on the 16 cards of the real `still` recording;
- median 7.2 and p95 8.2 over 1,362 same-name pairs in the labelled photos.

It is the minimal spatial validation Phase 01 allows. Phase 02 replaces it with per-seed scale and
orientation.

## Rendering consistency

The hypotheses from the plan:

- **Class-based keys:** removed (D1).
- **Reused coordinates:** no. Each tag uses this frame's bound boxes, or the card's own last position.
- **Array indexing:** `bound` is built per frame in detection order, and the overlay zips it with the same
  frame's boxes.
- **Shared references:** intended. Tags reference the tracker's `Card`s.
- **Stale frame state:** see [Atomic state](#atomic-state-updates).
- **Duplicate overlays:** one tag per card per frame, in `Hud.draw`'s single loop.

## Player zone assignment

A card is seated by its centre once both corners have been seen. Before that, it is seated by its one
corner.

- The centre is kept while one corner is covered, as long as the other corner still lies half a span from it
  (within 35%). So a covered corner does not move the seat.
- One card has one seat at a time (`Table.seat_of` returns one zone or none).
- Moving a card keeps its instance: its tracks follow it, and the D2 rule still lets a moved card keep its
  number.
- Identical cards in one or two zones stay independent (`identical_same_zone`, `identical_adjacent`,
  `identical_two_zones`).

Zone hysteresis was considered and not chosen. No scene showed seat flicker, at 0 seat changes. Card
boundary and oriented IoU need the card's outline, which comes in Phase 02.

## Atomic state updates

No change needed. The loop is single-threaded:

1. Detect.
2. `Reader.process`, which updates the tracker, seats and shoe log.
3. `Hud.draw` and `build_snapshot`, from that same state and the same frame's boxes.

The page server's thread only queues actions, which the loop takes between frames (`drain_actions`). A
frame with no signal skips `process`, and the overlay then draws no boxes.

## Idempotent game events

Existing lifecycle events already separate the stages the plan lists:

| Plan stage | Events |
|---|---|
| Instance creation | `placed` |
| Ambiguity | `held` (a possible second read of a card beside it) |
| Confirmed counting | `counted` (a held copy), or `placed` |
| Ownership | Derived each frame from the centre. Not an event. |
| Discard | `removed` |
| Round end | `round_over`, R |
| Shoe reset | Shift+R |

The count lives in `shoe_seen`, per copy. A card is counted once per shoe, whatever it does afterwards:

- it can be hidden, returned or renamed (within the vote);
- it can be seen again in a later round.

New tests confirm that a frame repeated 300 times places and counts its card once.

## Deterministic association

Detection order used to decide two things:

- which of two equally distant boxes took a track;
- the order new tracks started, for boxes of equal confidence.

Both now break ties by confidence, then position (top to bottom, left to right), then name. Shuffled boxes
give identical instances, numbers, positions and counts, on scenes and on the real recording.

Ambiguity is kept where evidence is short:

- a copy beside a card of its name is held until both are seen together;
- a card seen by one corner keeps that corner as its position rather than an invented centre.

## Regression tests

Each scenario in the plan maps to a test:

| Scenario | Test |
|---|---|
| One card, one seed, one instance | `one_seed` scene |
| One card, two seeds, one instance | `two_seeds` scene |
| Two identical cards, two instances | `identical_two_zones` and `identical_adjacent` scenes |
| Identical cards in different zones | `identical_two_zones` scene |
| Identical cards in one zone | `identical_same_zone` and `identical_adjacent` scenes |
| Four seeds of two identical cards | `identical_adjacent` scene, with every seed in view |
| Still cards do not flicker | `stationary_noisy` scene: 0 seat changes, 0 tag errors, 0 switches |
| Reordered detections | `test_shuffled_boxes_resolve_to_the_same_cards` |
| Repeated frames | `test_the_same_frame_seen_again_and_again_places_and_counts_its_card_once` |
| A temporary loss keeps the instance | `occlusion` scene |
| Gameplay and reporting | The full suite |

The four scenes rows run through `test_every_scene_resolves_each_physical_card_to_one_instance`, at 1 and 2
decks.

## Recommendations for Phase 02

1. Replace `SPAN_PER_INDEX` with a card profile (3:4:5 seed rectangle) and per-seed scale and orientation.
   The constant is a single-deck-design measurement.
2. Give single-seed cards a reconstructed centre, with its uncertainty, so their seat need not fall back to
   the corner.
3. Use the reconstructed rectangle to validate corner pairs. Today a card showing one corner accepts any
   track of its name 0.65–1.35 spans away, in any direction.
4. Make the pip rule independent of binding order (TD-14).
