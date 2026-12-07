# Patch notes: The Double mark follows its hand

## For users
- The Double button by a player hand no longer stays lit on the seat's next hand.
- Before, it stayed lit whenever the reader missed the end of the round.
- That happened when the next hand came out within 3 seconds, or a card stayed in view.
- The mark now goes off once the marked hand's cards are collected.
- A hit on the next hand now counts as a hit, not a double.
- A doubled hand that was collected still counts twice in the results.
- End game now turns off every Double mark.
- End game still saves only closed rounds: press New round first to include the last.

## For developers
- `cardReader/shoeLog.py` stores each Double mark with the card numbers it was set on.
- `ShoeLog.doubled()` is true only while one of those cards is still on the table.
- `double_hand()` sets a stale mark afresh on the hand's current cards.
- Scoring a drawn card as a double now uses that live state.
- A new `ShoeLog.clear_doubled()` turns every mark off.
- `read.py` calls `clear_doubled()` at End game.
- Problem: a draft had End game press New round, which saved leftover cards as an extra round.
- Fix: End game only clears the marks.

## Checks
- Ruff, the linter, reports no problems. All 1119 tests pass.
- New tests cover a collected hand, the seat's next hand, a fresh mark, and End game.
- A script with the real timings now shows the button off in each case that left it lit.

## Known gaps
- A missed round end still merges two hands at a seat into one result. Pressing New round avoids it.
