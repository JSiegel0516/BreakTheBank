# Patch notes: Tighter True Count, shoe figures in Shoe

## For users
- True Count shows the true count large, with the running count beside it in smaller type.
- Under them come the words saying who has the edge, then the "Tips followed" lines from Shoe.
- Hovering the true count shows how it is worked out, such as "Running +5 ÷ 1.4 decks left".
- Shoe gains a row under its bar: "Left 39 of 52", "Tens 15 of 16", and "Aces 4 of 4".
- Each figure is one size. Tens count 10, J, Q, and K; aces stand alone.
- The page no longer shows face-down counts. Face-down cards still count as left in the shoe.
- Cards Left tiles grow a little into the freed space.

## For developers
- `cardReader/sidebar/snapshot.py` moves the left, tens, and aces figures from `count` into `shoe`.
- It drops `high_left`, `high_total`, and the top-level `unrevealed` field.
- Richness still compares tens and aces together.
- `cardReader/sidebar/page.html` rewrites `renderCount`, which now takes the tips, and adds `figure()`.
- It removes `fraction()`, `unrevealedNote()`, and their styles.
- The Cards Left height math drops the face-down line.
- `cardReader/hud.py` loses the unused `HIGH_RANKS`.
- The branch merges TASK-033 (player results and tip adherence), since its tips lines move.

## Checks
- Ruff, the linter, reports no problems in the changed files. All 1110 tests pass.
- Ruff still flags a repeated key in a committed notebook.
- Headless Chrome checked four window sizes, in landscape and portrait.
- Cards Left never scrolls, tiles never overflow, and no face-down text remains.
- The browser console showed no errors.

## Known gaps
- In portrait, the left column scrolls about 34 pixels. This was already so before this change.
