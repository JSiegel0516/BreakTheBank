# Patch notes: Player results and tip adherence
Task TASK-033 · branch orch/task-033 · 2026-12-05

## For users

Hands shows each seat’s wins, pushes, losses, and net units for the shoe. Marking Double doubles that hand’s units. Shoe shows how often players follow tips and how many units each group earns. Saved games include these figures in the summary image and comma-separated values file.

## For developers

`cardReader/shoeLog.py` freezes results on tracker removals and scores decisions against displayed tips. A removed draw could count the surviving split hand twice after Rescan. The log now keeps an extra unsettled entry only when the starting card leaves. `read.py` receives displayed tips and routes Double actions. `cardReader/sidebar/snapshot.py` supplies the seat chips and shoe tip figures. `cardReader/gameLog.py` appends these figures after the rounds table. `cardReader/gameSummary.py` adds them below the count chart.

## Checks

Ruff, 44 shoe tests, and 76 added reader cases pass. Four page script cases and eight snapshot cases pass. Both in-memory exports pass. The supplied full suite passes. The independent full run stops at the first fixture that needs writable temporary storage.

## Known gaps

Rescan can combine cards from different split parts into a false bust or an extra winning hand. A mandatory stop after doubling can count as ignoring a Hit tip. The guide misstates how a returned card affects a frozen hand. The shoe log exceeds the approved size guideline.
