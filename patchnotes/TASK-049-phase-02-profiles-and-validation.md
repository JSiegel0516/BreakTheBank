# Patch notes: Phase 02, deck profiles and corner-pair checks

## For users
With two or three decks, each card now stays one card whatever the deck's corner-index size. On the previous release, a deck with larger corner indices could count each card twice. A new file, `cardProfiles.yaml`, describes each deck's geometry. `CARD_PROFILE` in settings picks one. A new command, `calibrate.py`, measures a profile from card art or a recording. A card whose corner lies a card length from another card of its name no longer steals that corner.

## For developers
- `cardReader/cardGeometry.py` holds profiles, transforms, two-corner and one-corner reconstruction, and `pair_fit`.
- The tracker trusts a span only when measured or calibrated. A table that disagrees overrules a wrong calibration.
- Spans are also measured from lone pairs: one name with exactly two boxes.
- Two new corners seen within 0.3 seconds pair with each other first.
- `Detection` gains an optional glyph angle. Recordings store it, and pair checks and virtual seeds use it.
- `TrackerConfig.from_settings` takes the profile. `settings.card_profile()` loads it.
- Scenes gain a deck ratio, calibration flag and angles, plus five new scenes.
- `docs/vision/PHASE_02.md` records the findings.

## Checks
Ruff passes. 1231 tests pass and 7 are skipped. All 37 scene runs score perfectly, also under shuffled, dropped and noisy boxes. On the previous release, a deck with 4-length indices counted 6 cards for 3. The real photo counts 16 cards at one, two and three decks.

## Known gaps
Corner angles do not yet come from the camera image; that is the next task. The team deck profile is not calibrated yet.
