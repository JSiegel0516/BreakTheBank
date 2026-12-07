# Patch notes: Phase 04 follow-up, timing metrics and an assignment test

## For users
Reading and counting are unchanged. The scene benchmark now also reports how long a card takes to be recognised. It reports how often a covered card comes back as itself, and how long that takes. It also gives a combined identity score, HOTA (higher order tracking accuracy).

## For developers
- `score_run` adds `hota`, `det_a`, `ass_a`, `occlusions`, `recovered`, `bind_latency` and `rebind_latency`. The replay table prints them.
- An optimal box-to-track assignment was built and measured against the existing greedy matching.
- It left the live recording's events unchanged. It traded one noisy-scene failure for another and added a new one, so it is not deployed.
- The tracker's matching docstring records the result.
- `docs/vision/PHASE_04.md` lists the gaps closed and those left, with the reason for each.

## Checks
Ruff passes. 1283 tests pass. The two occlusion scenes recover 2 of 2 occlusions, rejoining in 0.47 seconds. Cards are recognised in about half a second. With optimal assignment, failing noisy runs rose from 10 to 11 of 540.

## Known gaps
Orientation and angular velocity are not tracked: no reliable orientation source exists yet.
