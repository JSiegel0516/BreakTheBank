# Patch notes: Shoe indicators and round history
Task TASK-030 · branch orch/task-030 · 2026-12-03

## For users

The Shoe section shows how much of the shoe is dealt, with a warning at the cut card.
It shows high-card richness and round and hand totals.
The true-count headline shows the running count and divisor in decks or half-decks.
Hover over a closed round to see both counts.
Saved game images chart both counts across shoes.
The comma-separated values export lists closed rounds after the existing figures.

## For developers

`cardReader/shoeLog.py` records each closed round's counts, counting system, and player hands.
`settings.py` validates the cut-card share and defaults it to 75%.
A pending drag move can change a round's hand total.
`cardReader/sidebar/page.html` queues that move ahead of the next key or button action.
Consecutive drag events can delay later controls.
`read.py` processes those events together when they reach the front of the queue.
A save can follow changes made after the last frame.
The reader supplies current cards and closed rounds at save time.

## Checks

Ruff and 433 focused tests pass independently.
The page script passes a syntax check, and replay confirms the drag order and recorded hand total.
In-memory checks confirm both exports for a two-shoe game.
The full test suite passes in the validation run.

## Known gaps

Many short shoes can suppress round labels and crowd captions in saved charts.
Validation with the pending count-panel changes remains open.
