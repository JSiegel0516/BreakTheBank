# Patch notes: Phase 04, cards that move keep who they are

## For users
A card slid across the table now keeps its number and seat. Before, a fast slide could lose the card or swap two identical cards. Two copies of a card crossing paths stay apart. A face-down card turning over pairs its corners sooner. The replay summary now reports the shoe's inventory: cards counted, face-down, picked up, remaining, and any name seen more often than the decks allow.

## For developers
- `cardReader/motion.py` adds a constant-velocity Kalman filter per track, run on real frame times.
- While a track moves fast, `CardTracker` also looks for its box at the predicted position. After a sustained slide, the track follows the filter's lag-free position.
- Box matching adds a rank cost, so a track keeps its own name's box.
- `CardTracker.state(card)` derives the lifecycle: confirmed, held, occluded, recovered or retired.
- `CardTracker.inventory()` reports the shoe.
- `score_run` adds IDF1 (identity F1), fragments, false creations and retirements, ownership errors and unobserved cards.
- Eight new moving and occlusion scenes.
- `docs/vision/PHASE_04.md` records the rejected options and the tracker comparison.

## Checks
Ruff passes. 1281 tests pass. All 54 scene runs score as intended. On the previous release, three slide scenes failed. Across 540 perturbed runs, failures fall from 37 to 10, and each of those also fails on the previous release. The live recording replays to the same counts as before.

## Known gaps
Identical cards covered together can merge under confidence noise, as before. A card back from a full occlusion takes half a second to rejoin.
