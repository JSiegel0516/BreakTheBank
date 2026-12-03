# Patch notes: Page layout, poker chips, and rotate buttons

## For users
- Cards Left moves next to the video on a wide screen.
- With a landscape camera, Cards Left lies across under the video, one column per rank.
- With a portrait camera, Cards Left stands beside the video.
- Two circular-arrow buttons on the Stream bar turn the view, as the angle keys do.
- Decorative poker chips in casino colours lie in the gaps around the page.
- The chips never cover text.

## For developers
- The snapshot gains a `portrait` flag, true when the turned frame is taller than wide.
- `cardReader/sidebar/page.html` groups the video, Stream bar, and Cards Left into a left column.
- On a narrow screen, both columns flatten into one grid with `display: contents`.
- `renderDeckAcross()` draws the horizontal Cards Left.
- `deckTile()` now builds each tile for both Cards Left layouts.
- The rotate buttons post the existing `turn_left` and `turn_right` actions.
- `drawChips()` draws the chips in a fixed layer behind the page.
- The chips reuse the gradient design of react-pokerchip, rewritten without React (a web interface library).
- `cardReader/sidebar/PokerChip-LICENSE.txt` holds its MIT licence and credits.
- Cards Left and the status line no longer stretch to their column's height, so felt shows below them.

## Checks
- Ruff, the linter, reports no problems. All 941 tests pass.
- A test reader ran on a 16:9 video in headless Chrome.
- Screenshots at 1920 by 1080, 1440 by 900, and 800 by 1200 showed the expected layouts.
- The clockwise button switched the page to portrait, and the anticlockwise button switched it back.

## Known gaps
- Safari, a phone, and a live camera are not tested yet.
- With a landscape camera, Cards Left fills most gaps, so few chips show there.
