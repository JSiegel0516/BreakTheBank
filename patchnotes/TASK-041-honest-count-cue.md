# Patch notes: Honest count cue

## For users
- The words under the true count now say who actually has the edge.
- Below 0 they read "low cards left · favours dealer", in red.
- From 0 up to the player's edge they read "house still ahead", in amber.
- From the player's edge up they read "favours player", in green.
- The player's edge starts at +1 in Hi-Lo, +2 in Hi-Opt II, and +1.5 in Uston APC.
- Before, any count above 0 said "favours player", though the house keeps its edge until about +1.

## For developers
- `cardReader/blackjack.py` adds `player_edge_at` to `CountSystem` and a new `count_lean()` function.
- `count_lean()` returns "dealer", "house", or "player".
- `count_cue()` in `cardReader/hud.py` now takes the counting system and gives three cues.
- The snapshot's count gains `lean`. The page colours the cue from `lean` instead of matching its text.

## Checks
- Ruff, the linter, reports no problems. All 967 tests pass, with the shoe analytics change merged underneath.
- New tests check the cue at each step for all three counting systems.
- No live browser run was made for this change.

## Known gaps
- The edge points are rules of thumb.
- The real point depends on the table's rules and the number of decks.
