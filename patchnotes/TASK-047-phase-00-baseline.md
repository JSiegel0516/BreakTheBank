# Patch notes: Phase 00, investigation and replay baseline

## For users
The reader can now save what the detector saw. Run it with `--record` to write a JSONL file (one JSON line per frame). A new command, `replay.py`, reruns the tracker on that file without the model. It prints the events, the count, and timings. It can show what each box became, frame by frame. It can also shuffle, drop, or copy boxes to test the tracker. `replay.py --scenarios` scores the tracker on scripted table scenes with known cards. Reading, counting, and the page behave as before.

## For developers
- `read.py --record` writes a header, every processed frame's boxes, and every key or page action. `do_pending` and `page_keys` take an optional recorder for this.
- `cardReader/detectionLog.py` defines the file format and the trace types.
- `cardReader/scenarios.py` holds 15 scripted scenes and `score_run`.
- `replay.py` drives a headless `Reader` and replays keys and tracking actions.
- `CardTracker.matched` now lists each detection's track id. It changes no behaviour.
- `docs/vision/` holds the master plan, the Phase 00 findings, the benchmark results, and the technical debt.
- The findings name four defects. Tags of identical cards stack on one box. A copy dealt during a one-frame miss is absorbed. A large card splits in two with two decks. Fanned copies share a corner.

## Checks
Ruff passes. 1154 tests pass. Five tests are expected failures, one for each defect case. A live run and its replay gave identical event logs.

## Known gaps
No gameplay footage exists yet, so the baseline uses scripted scenes and one still photo. A shot list for real clips is in the Phase 00 findings.
