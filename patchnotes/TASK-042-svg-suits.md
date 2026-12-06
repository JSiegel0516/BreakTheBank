# Patch notes: Suits drawn as shapes

## For users
- The suits on the page now look the same on Windows and Mac.
- Before, three suits came from whatever font the computer had, so their shapes changed between systems.
- The hearts also never matched the other three suits.
- Suits now use classic playing-card shapes in all three places: Cards Left tiles, Cards Left suit labels, and Hands card names.
- Colours and sizes stay as they were.

## For developers
- `cardReader/sidebar/page.html` replaces the suit characters with inline SVG (Scalable Vector Graphics) shapes.
- `SUIT_SHAPES` holds one shape per suit, and `suitIcon()` wraps it in an `<svg class="suit">`.
- `SUIT` keeps its keys, so its three callers are unchanged.
- Each shape fills with the text colour, so red and black suits still follow the tile's colour.
- Each SVG has a spoken name, such as "spades", for screen readers.
- A `.suit` rule sizes the shape like a capital letter, and a tile rule sizes it to fit under the rank.
- Problem: shapes touching their box edge were clipped at some pixel positions.
- Fix: the SVG lets its drawing spill past its box.

## Checks
- Ruff, the linter, reports no problems in the changed files. All 968 tests pass.
- Ruff flags a repeated key in an unrelated, uncommitted notebook.
- Headless Chrome measured and zoomed the suits at 1920 by 1080 and 1280 by 720, both ways round.
- No suit characters remain on the page, and tiles no longer overflow.
- The browser console showed no errors.

## Known gaps
- Windows was not tested directly. The shapes no longer depend on any font, so they should match.
