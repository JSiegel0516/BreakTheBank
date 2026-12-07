# Patch notes: Results dashboard

## For users
- End game now also saves a results dashboard as a second image, named like the summary with "_results" added.
- The page shows it under the game summary.
- It shows each seat's wins, pushes, and losses for this game and for every saved game.
- Each seat is one bar of shares, labelled like "50% (4)", with its hands and W-P-L at the end.
- Blackjacks are a darker slice of the wins, and busts a darker slice of the losses.
- The dealer mirrors the players: their losses are its wins, and their wins its losses.
- A small line per seat shows its win share game by game.
- Seats are matched by position, Dealer and P1 to P5, whatever their names.
- Games saved before results were kept count as games but add no hands.

## For developers
- `cardReader/resultsDashboard.py` is a new module that draws the dashboard with matplotlib.
- `seat_tallies()` builds each seat's tally and the dealer's mirror.
- `read_saved_games()` reads the results-by-seat table back from each saved CSV.
- `save_game()` in `read.py` saves the dashboard and records its file name in the summary.
- The page's game snapshot gains `results`, the image's address.
- `cardReader/sidebar/page.html` adds a second image to the summary panel.

## Checks
- Ruff, the linter, reports no problems. All 1116 tests pass.
- Sample games, including an old CSV and an unreadable one, rendered as expected.
- A live game on a test video saved the dashboard and showed it in the End-game panel.
- The browser console showed no errors.

## Known gaps
- The dashboard is 16 inches wide, so its text is smaller than the summary's when shown at the panel's width.
