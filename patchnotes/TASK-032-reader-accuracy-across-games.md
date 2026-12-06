# Patch notes: Reader accuracy across games
Task TASK-032 · branch orch/task-032 · 2026-12-06

## For users
Run `python evaluate.py --games` to compare saved games by model, lighting label, and deck count.
Add `--games-dir DIR` to read another folder.
The report numbers every valid game and explains why it skips each unreadable or invalid file.
On macOS and Linux, the command saves a trend chart with a key for every plotted game.
For large archives, the chart shows the latest games that fit and identifies the earlier games it leaves out.
On Windows, the command prints the report and exits with code 1 when valid games are available to chart.

## For developers
`cardReader/gameLog.py` shares the figure header with the report reader.
`evaluate.py` pools scores by card count and keeps replaced charts for recovery.
Uneven key columns crowded out games that fit.
`evaluate.py` balances columns by rendered lines and keeps each entry whole.
Grouping slowed as the number of distinct models grew.
`evaluate.py` uses set membership to assign games to the shared series in linear time.
`docs/reading.md` explains that legend tags identify the model’s first game shown on the chart.
`cardReader/sidebar/server.py` keeps the trend chart off the game summary route.
`.github/workflows/tests.yml` adds automated Windows scan tests.

## Checks
Ruff and staged whitespace checks pass.
Seven focused tests pass, and in-memory checks confirm chart layout and model grouping.
The supplied full suite reports 1,155 passed and three skipped.
The operator reports that the Windows scan tests pass.

## Known gaps
The independent full test run requires writable temporary storage.
