# Patch notes: Cards Left fits the window height

## For users
- On a wide screen, Cards Left now resizes to fit the window's height.
- It fills the space under a landscape video, or the full height beside a portrait one.
- Its tiles now look like playing cards, with the rank above the suit.
- Under a landscape video, the tiles and labels stretch to fill the whole panel.
- Beside a portrait video, the tiles keep a real card's shape.
- In portrait, the Stream bar now runs under both the video and Cards Left.
- In a very short window, the rows stop at a readable size and the column scrolls.

## For developers
- `cardReader/sidebar/page.html` gives Cards Left the last row of the left column, `minmax(var(--deck-min), 1fr)`.
- `#deck` becomes a size container on wide screens.
- Its card height is the smaller of what fits its height and what fits its width.
- Down the page, tiles keep a 2.5 by 3.5 shape through `--card-w` and `--card-h`.
- Across, the thirteen columns and four tile rows share the panel through `1fr` tracks.
- Problem: the empty zone-preview layer sat below the video at 300 by 150 pixels.
- Fix: the layer now starts at zero size, so the column no longer scrolls for nothing.

## Checks
- Ruff, the linter, reports no problems. All 899 tests pass.
- Headless Chrome measured Cards Left at three window sizes, both ways round.
- At 1920 by 1080 and 1440 by 900, it fit with no scrolling either way.
- At 1280 by 720, portrait fit.
- Landscape at that size reached the smallest tile and scrolled by about 23 pixels.
- Landscape tiles filled the panel, for example 78 by 44 pixels at 1920 by 1080.

## Known gaps
- Under a landscape video, the tiles are wider than a real card.
