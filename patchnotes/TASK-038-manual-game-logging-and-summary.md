# Patch notes: Manual game logging and summary

## For users
- A new GAME bar on the page scores the reader on a live game.
- "Start game" asks for 1 or 2 decks and an optional label, such as the lighting.
- Click a card the reader got wrong: its tag on the video, its chip under Hands, or its tile.
- In the popup, press W for a wrong card, D for a double count, or N for "not a card".
- A wrong card asks for its real name in any case, such as "ah" or "10d".
- Click empty felt, or "Missed card", to log a card the reader never counted.
- "End game" shows a summary and saves it as a PNG and a CSV in `results/games/`.
- The summary gives accuracy, each kind of mistake, and the corrected running count.

## For developers
- `cardReader/gameLog.py` adds `GameLog`, which stores marks and scores the game.
- `cardReader/gameSummary.py` draws the summary PNG with matplotlib.
- `read.py` adds page actions for starting, marking, and ending a game.
- The snapshot gains a `game` field. The server serves saved PNGs at `/games/`.
- `Reader` gains `new_shoe()` and `set_decks()`, and `counted_cards()` is now public.
- A new `GAMES_DIR` setting names the folder, which git ignores.
- A mark on a card never counted this game is refused.

## Checks
- Ruff, the linter, reports no problems. All 898 tests pass.
- A live run in headless Chrome logged a game with a test video.
- It logged a wrong card, a double, and a missed card, and refused a bad name.
- End game saved the PNG and CSV and opened the summary.
- The corrected count matched a hand calculation. The browser console showed no errors.

## Known gaps
- Safari, a phone, and a live camera are not tested yet.
