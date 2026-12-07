# Technical debt

One entry per known problem. Severity:

- **High:** a wrong count, card, or seat.
- **Medium:** wrong display, or a risk not yet seen.
- **Low:** maintainability.

Evidence links to [PHASE_00.md](PHASE_00.md) and [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

| Id | Module | Description | Severity | Evidence | Recommended resolution | Dependencies | Status |
|---|---|---|---|---|---|---|---|
| TD-01 | `cardReader/hud.py` (`Hud._card_box`) | A card's video tag sits on the topmost box with its name, not on a box bound to the card. Identical cards stack their tags, which jump as boxes are missed. | Medium | D1: `identical_two_zones` 23 tag errors, `stationary_noisy` 428 | Place the tag on the card's bound boxes (`tracker.bound`), else its position | None | Open, Phase 01 |
| TD-02 | `cardReader/tracker.py` (`_card_for`, `_out_of_sight`) | A card whose tracks all missed one frame takes a new track of its name at any distance. A copy confirmed at that moment is absorbed: never placed or counted, and its seat is lost. The binding is permanent. | High | D2: `copy_while_covered` recall 0.5, 1 missed count | Bound the rule by distance (a measured span) or by time unseen | TD-03 for the span | Open, Phase 01 |
| TD-03 | `cardReader/tracker.py` (`same_card_dist`), `settings.SAME_CARD_DISTANCE` | With 2+ decks, a card's two corners join only within 12% of the frame width until a face-down card is measured. A close camera splits every card in two and counts it twice. | High | D3: `scale_large` 1 duplicate count. The real `still` replay at 2 decks: 32 cards for 16 (spans 287–297 px against 230). | Derive it from the measured corner span and the 3:4:5 seed rectangle, not a share of the width | None | Open, Phase 01 |
| TD-04 | `cardReader/tracker.py` (`_takes_corner`) | Before any corner span is measured, a fanned copy's near corner can join the first card when that card's far corner is covered | Medium | D4: `identical_same_zone` 1 merge and 1 split; with 10% dropped boxes, 1 missed count too | A minimum corner distance before the span is known, or measure the span sooner | TD-03 | Open, Phase 01 |
| TD-05 | `cardReader/tracker.py` (1-deck join by name) | With one deck, any two boxes of a name are one card. If the shoe really holds more decks than set, identical cards collapse into one. | Medium | Probe: two KH at 1 deck gave one card with 4 tracks | Keep it, as one deck cannot hold two copies. Say so in the deck setting's help. Revisit if Phase 04 unifies the modes. | TD-02, TD-03 | Accepted, by design |
| TD-06 | `cardReader/table.py` (`seat_of`), `tracker.py` (`card.x, card.y`) | A card's seat comes from its oldest live corner index, not its centre. A card straddling a zone edge can be seated by whichever corner was seen first. | Medium | Code reading; no scene straddles an edge yet | Seat by the card's centre once the seed rectangle is reconstructed (Phase 02) | Phase 02 | Open |
| TD-07 | All of `cardReader` | Image space only: no table space, calibration, or homography. Seat zones and every distance are in frame pixels or shares of the width. | Medium | PHASE_00 "Existing architecture" | Phases 02 and 05 | None | Open |
| TD-08 | `cardReader/tracker.py` | 1,290 lines. Association, lifecycle, counting, holds and folding are interleaved. Rules interact in ways only scenes reveal (D2, D4). | Low | Size; D2 and D4 | Split association from the count bookkeeping when Phase 01–03 change association | Phase 01 | Open |
| TD-09 | `cardReader/tracker.py` (`_nearest_pairs`) | Greedy nearest-neighbour box-to-track matching, not a global assignment. It can swap tracks when two corners pass close together. | Low | None seen in any scene | Measure on real clips first; Hungarian assignment if swaps appear | Real clips | Open, watch |
| TD-10 | `cardReader/tracker.py` (`_match`) | New tracks start in descending confidence order, so placement numbers of cards confirmed on the same frame follow the detector's ordering | Low | `--shuffle` changes numbering only; the count is unchanged | Keep; tie-break by position if numbering must be stable | None | Accepted |
| TD-11 | `replay.py` | A replay skips Game bar, camera, model and stream actions. The trace has no calibration state, as none exists. | Low | `replay.py` docstring | Replay game actions if game scoring is benchmarked | None | Open |
| TD-12 | `cardReader/scenarios.py` | The scenes are scripted: ideal box positions, one confidence, no misreads. The truth seat is the zone holding the card's centre. | Low | BENCHMARK_RESULTS limitations | Add the recorded shot-list clips as the real baseline | The user's clips | Open |
| TD-13 | Repository | Obsolete or unreachable code is not yet scanned for | Low | Not run | Run a dead-code scan (for example vulture) and verify each hit before removing it | None | Open |
