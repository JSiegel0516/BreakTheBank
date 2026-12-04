# Patch notes: Reorganise the page controls

## For users
- The KEYS section is gone. Each control now sits next to what it changes.
- The Hands panel has Players and Decks buttons beside its heading.
- Under the heading are New round, Rescan, Undo, Merge, and New shoe.
- A View row under the Stream bar holds Grey boxes, Numbers, Prep, Raw, and Save frame.
- The toggles light up yellow when they are on.
- A gear in the GAME heading opens Settings: model, counting system, camera, and Quit.
- Buttons show plain labels, and hovering one shows its key.
- The ? button, or the ? key, opens a sheet of every key.
- Decks are now chosen directly as 1, 2, or 3.
- The K key no longer folds anything.
- Cards Left suits are twice as big, on the tiles and the row and column labels.

## For developers
- `cardReader/sidebar/page.html` drops the keys renderers and adds `renderPlayersDecks`, `renderRound`, and `renderView`.
- It also adds `renderSettings` and `renderSheet`, plus the Settings and sheet dialogs.
- The snapshot gains `view`, saying whether grey boxes and placement numbers are on.
- `BUTTONS` gains `save_frame` for S.
- `read.py` handles a new `set_decks` action. A bad deck count flashes a message.
- `cycle_decks` stays for older pages.
- Tile suits use `.pip` at 2em. Portrait tiles widen to 3 by 3.5 so the bigger suit fits.

## Checks
- Ruff, the linter, reports no problems. All 900 tests pass.
- A live run in headless Chrome clicked the Grey boxes toggle, a Decks button, and Merge.
- It also opened Settings and the key sheet, and closed each with Esc.
- Screenshots at 1920 by 1080, in portrait, and at 800 by 1200 looked right.
- The browser console showed no errors.
