# Patch notes: Phase 03, best-fit pairing of card corners

## For users
With two or three decks, the reader now pairs card corners all at once, choosing the best overall fit. Before, it took the first corner that fitted. Copies of one card dealt side by side, or three in a row, now each stay one card. A corner misread as another suit joins its own card once the card size is known, instead of counting as an extra card. When two pairings are almost equally good, the reader waits up to half a second before deciding.

## For developers
- `CardTracker._pair_score` scores a pair of corners on span, box size, co-appearance, suit and confidence.
- `CardTracker._associate` runs `networkx.max_weight_matching` over unbound corners and one-corner cards each frame, with a threshold.
- In-doubt pairings wait through `_delayed`. `Track.confirmed_at` times the wait.
- `settings.ASSOCIATION_WEIGHTS` and `ASSOCIATION_THRESHOLD` set the scoring, and start-up validates them.
- `pyproject.toml` now declares `networkx`.
- The replay trace lists each pairing with its weight and margin.
- Scenes gain per-corner names and confidences, six association scenes, and 3-deck scoring.

## Checks
Ruff passes. 1263 tests pass and 44 are skipped. All 45 scene runs score perfectly. The previous release failed three of them, and it still failed them under every perturbation tried. The real photo averages 0.64 milliseconds per frame.

## Known gaps
Seat zones play no part in pairing. Matching cost grows with the number of new corners on one frame.
