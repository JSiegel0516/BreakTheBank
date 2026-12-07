# Patch notes: Phase 01, one card per physical card

## For users
Two cards with the same name now each keep their own label on the video. A second copy dealt while the first is briefly covered now counts. With two or three decks, cards that look large to a close camera no longer count twice. A card's seat now follows its centre, not the corner seen first. Cards confirmed together are numbered top to bottom, then left to right.

## For developers
- `Hud._card_box` places a tag on the boxes bound to its card (`CardTracker.bound`).
- The tracker joins a far track to a missed card only if that card was last seen before the track first appeared.
- `CardTracker.expected_span` estimates card size from index boxes (7.2 box lengths) until a span is measured.
- The same-card distance and the corner check use that estimate.
- `Card` gains `instance`, `last_seen`, `centre` and `span`. `Table.seat_of` uses `Card.seat_point`.
- Ties between equal boxes now break by confidence, position and name, never by list order.
- Scripted scenes use measured index box sizes, plus two new scenes.
- `docs/vision/PHASE_01.md` records the root causes and the identity model.
- Six tests relied on list order. Their expected numbers, or input confidences, now follow the position rule.

## Checks
Ruff passes. 1181 tests pass and 5 are skipped. Every scripted scene scores perfectly at one and two decks, including with shuffled, noisy or dropped boxes. The real photo now counts 16 cards at two decks, where it counted 32.

## Known gaps
The 7.2 ratio comes from one deck design. A card seen by one corner only is still seated by that corner. No gameplay clips exist yet.
