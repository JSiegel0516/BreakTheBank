# Patch notes: No double-count mark in a 1-deck game

## For users
- A 1-deck game no longer offers the Double count mark.
- With one deck the reader never counts a card's name twice, so that mark could only be a mistake.
- Before, pressing D removed a real card from the score.
- The mistake popup now shows only W and N, with a note to use N for an extra card.
- Pressing D shows the same note and logs nothing.
- The Game bar's tally and the summary image show "–" for double counts in a 1-deck game.
- Two-deck games keep the Double count mark as before.
- The popup's notes no longer look like tip pills, and their text no longer gets cut off.

## For developers
- `cardReader/sidebar/page.html` adds `ONE_DECK_HINT` and `oneDeckGame()`.
- The popup leaves out D and adds the note when the game has one deck.
- `read.py`'s `mark_card` refuses a double count in a 1-deck game, with the same message.
- `cardReader/gameSummary.py` adds `kind_value()`, which gives "–" for that case.
- The tiles and the bar labels use it.
- Problem: the popup's note used the class `hint`, which also styles the tip pills.
- Fix: the popup's notes use a new `note` class.

## Checks
- Ruff, the linter, reports no problems. All 1124 tests pass.
- Five tests are new: the refusal, the summary values, and the page.
- A live run started a 1-deck and a 2-deck game on a test video.
- The 1-deck popup offered W and N, D logged nothing, and the tally showed "–".
- The 2-deck popup offered D, and it logged a double count.
- The browser console showed no errors.
