# BreakTheBank

> **New: one-page view.** `python read.py` now opens a single browser page with the live video,
> the count, Cards Left, and every hand, and the separate OpenCV window is gone. Drag the player zones on the
> video (pencil button or `E`), turn the view with the circular arrows, and choose the video size
> (Full, Half, Quarter) to save processing. `--web` is removed; `--no-display` runs headless. See
> [Browser dashboard](docs/reading.md#browser-dashboard).
>
> **New: game logging.** The page's `GAME` bar scores a live game. Click a card the reader got wrong and
> press `W` (wrong card, then type its real name), `D` (double count), or `N` (not a card); click empty felt
> for a missed card. `End game` saves a summary PNG and CSV in `results/games/`, handy for comparing
> lighting, plus a results dashboard: each seat's wins, pushes, and losses in this game and over every
> saved game. See [Logging a game](docs/reading.md#logging-a-game).
>
> **Report data:** model results for the final report are tables in
> [docs/reportData/](docs/reportData/README.md): `accuracyByModel.csv` (real-photo scores for models 1-5),
> `trainingCurves.csv` (per-epoch scores, models 3-5), and `errorsModel3vs5.csv` (missed and misnamed
> corners by angle).

A camera looks down at a blackjack table. The card reader, the component in this
repository, recognises every card and reports them in the order they are placed,
with each seat's hand and the card count (Hi-Lo, Hi-Opt II, or Uston APC).

```
python train.py     # teach the detector what cards look like, using everything in data/raw
python read.py      # read cards off the table, in placement order
python evaluate.py --log round1.csv --expected round1Expected.csv   # score a logged run against the real cards
python replay.py round1.jsonl --frames 120-180   # rerun a read.py --record run without the model, frame by frame
python replay.py --scenarios     # score the tracker on scripted scenes with known cards
python replay.py --motion        # a synthetic moving camera, with and without motion compensation
python replay.py --suite         # every scene under 5 perturbations and 2 seeds: which runs fail?
python replay.py --suite --ablate motion_filter   # the same with one component switched off
python replay.py --calibration   # the calibration template snapped on one card, checked on the others
python replay.py RECORD.jsonl --phases   # the same inputs replayed on every phase of the vision plan, scored alike
python read.py --source clip.mp4 --no-display --profile profile.json   # time every stage of every frame
python train.py --orientation    # fit and compare learned corner-orientation models (measured, not used live)
python calibrate.py --list       # deck profiles (cardProfiles.yaml); --from-recording calibrates one
python benchmark.py --limit 20   # does preprocessing help the model in dim or bright light?
python benchmark.py --confusions # which names does the model get wrong, and on what boxes?
python benchmark.py --confusions --focus AD,9S   # and what were these cards read as?
python benchmark.py --orientation   # how well can each method tell which way a corner index faces?
python benchmark.py --calibration   # is the model's confidence a probability, and does fusing reads help?
python benchmark.py --nms           # which non-maximum suppression keeps one box per corner?
python train.py --class-counts   # which cards have the fewest training examples?
```

## Quick start

A trained model is included (`models/cards/weights/best.pt`), so the reader
works straight after setup. Training is only needed to improve it, and needs
the labelled photos from the team's shared folder (see [data/README.md](data/README.md)).

1. Set up the environment (see [Setup](#setup)).
2. Point a camera straight down at the table (see [Setting up the camera](docs/reading.md#setting-up-the-camera)).
3. Activate the environment (`source .venv/bin/activate`), then run `python read.py`.
   It opens the reader's page in your browser (`http://127.0.0.1:8765/`): the video beside
   the count, the Cards Left grid, every hand with a tip, and the status. Type the
   keys below on the page; `?` there lists them all. Place cards one at a time. Each gets a number in the order placed.
4. Press `1` to `5` for the number of players. Rounds end on their own when the table is cleared.
   The tags on the video show each card's name; press `N` to add its placement number.
   When a player splits a pair, press `Shift+1` to `Shift+5` for that seat to track two hands.
   If a card is misread, press `X` before the round ends to read the round again; earlier
   rounds stay counted. Press `Shift+R` after a reshuffle to reset the count, `Q` to quit. If the video says
   `no signal`, reconnect the camera's cable or wake the phone and press `C` to reopen it.
   Press `Shift+C` to switch to the next camera; a new round starts and the count is kept.
   In a dim room or under uneven light, press `P` to cycle the preprocess modes (off, gamma,
   clahe, auto) and `Shift+V` to compare with the raw camera frame. See
   [Dim or washed-out tables](docs/reading.md#dim-or-washed-out-tables); glare that turns a
   card's index pure white cannot be fixed in software. If the camera is mounted sideways or
   upside down, press `<` or `>` to turn the view a quarter turn, and set `CAMERA_ROTATION`
   in `settings.py` to the value the message names so it starts that way.
5. Cards Left is a rank by suit grid that crosses off each card dealt this shoe. It lies
   under a landscape video and beside a portrait one. The page's `Stream` buttons send the
   video at full, half, or quarter size, and the circular arrows turn it. Press `E`, or the
   pencil button, to drag the player zones on the video. All keys are in
   [docs/reading.md](docs/reading.md#keys).
6. A tip names the play the unseen cards favour (`STAND.` when it is well ahead, `Close: hit`
   when it is nearly level) with its lead in hundredths of a bet; an empty seat gets
   `Bet more`, `Bet less`, or `Bet flat` from the true count. See [Tips](docs/reading.md#tips).
   The page's buttons do what the keys do. Click a seat's name under Hands to give it the
   player's name; names are kept between runs. The `Model` dropdown in Settings, the gear
   beside `GAME`, switches to any trained run in `models/` without restarting. The `GAME` bar scores a live game: start it, click a card
   the reader got wrong (`W` wrong card, `D` double count, `N` not a card; empty felt for a missed
   card), and `End game` saves a summary PNG, a CSV, and a results dashboard in `results/games/` (see
   [Logging a game](docs/reading.md#logging-a-game)). `python read.py --source round1.mp4 --log round1.csv
   --no-display` runs headless, with no page. See
   [Browser dashboard](docs/reading.md#browser-dashboard), which also covers opening it on a phone.
7. A covered card turns grey and stays in its hand. After 5 seconds out of sight
   (`HIDDEN_SECONDS` in `settings.py`) it counts as picked up: it leaves its hand but stays
   in the count. Every time in `settings.py` is in seconds of real time, at any frame
   rate (see [Tuning the reader](docs/reading.md#tuning-the-reader)).

## How it works

```
camera frame
   |
   v
preprocess    contrast help: by default "auto" brightens a     cardReader/preprocess.py
   |          dim frame and leaves a well-lit one alone
   v
detector      finds every corner index in the frame and names it ("KH", "10S", "BACK")
   |          a YOLO model trained by train.py            cardReader/detector.py
   v
tracker       waits until a card is seen several frames in a row, ignores
   |          misses while a hand covers it, votes on the label, and gives
   |          each new card the next placement number     cardReader/tracker.py
   v
table         which seat each card is in, each seat's hand   cardReader/table.py
   |          and total, the card count                     cardReader/blackjack.py
   v
1:KH  2:7D  3:BACK  4:AS
```

The detector is the only learned part. Everything else is plain rules and is
covered by `pytest`, including the pipeline that builds the training set.

A dealer's hole card turned face up keeps its number and is renamed from `BACK`
to its face. Cards left is the unseen copies, the same figure in the page's
Shoe section (`Left 99 of 104`) and in its Cards Left grid. Face-down cards
never turned up stay in it, since each could be any unseen card. The true count
leaves those face-down cards out and divides by at least a quarter deck, so it stays
sensible near the end of the deck. Details are in
[docs/reading.md](docs/reading.md#seats-hands-and-the-count).

## Repository structure

```
BreakTheBank/                 (the folder git clone creates)
├── train.py                  build the training set from data/raw, then train the detector
├── read.py                   the live reader: camera -> detector -> tracker -> ordered cards
├── evaluate.py               scores a read.py --log against the cards really dealt
├── replay.py                 reruns the reader on a read.py --record file, or on scripted scenes: trace, perturb, score
├── calibrate.py              measures a deck profile from card art or a recording into cardProfiles.yaml
├── cardProfiles.yaml         deck profiles: corner-index geometry per deck (CARD_PROFILE in settings.py picks one)
├── benchmark.py              accuracy and speed of each preprocess mode on darkened, brightened, overexposed and hazy photos; --confusions lists wrong names and what each focus card was read as
├── settings.py               every tunable number and path, with comments
├── pyproject.toml            dependencies, pytest and ruff config; uv.lock pins the exact versions
├── CONTRIBUTING.md           branch, test, PR: how changes get in
├── .github/workflows/        CI: ruff and pytest on every push and pull request
├── docs/                     reading.md, training.md, results.md, vision/ (see Documentation below)
├── cardReader/               the library
│   ├── camera.py             frames from a camera, capture card, or video file
│   ├── preprocess.py         contrast help before detection: gamma, CLAHE, auto
│   ├── detector.py           YOLO wrapper: frame -> list of detections
│   ├── cards.py              the Detection, Card and Event types
│   ├── hud.py                the overlay read.py draws on the live feed
│   ├── seats.py              seat layout by number of players, and the zone editor
│   ├── blackjack.py          hand totals and the counting systems
│   ├── strategy.py           basic strategy: hit, stand, double, or split for a hand
│   ├── tips.py               the page's tips: each play's value against the unseen cards, and bet tips
│   ├── sidebar/              read.py's browser page: snapshot, server, page.html
│   ├── tracker.py            detections -> cards in placement order (thresholds: TrackerConfig)
│   ├── detectionLog.py       the read.py --record format, and replay.py's trace types
│   ├── scenarios.py          scripted scenes with known physical cards, and their scoring
│   ├── cardGeometry.py       deck profiles, coordinate transforms, and cards rebuilt from their corner indices
│   ├── spanModel.py          the cards' corner span on the table: median, MAD, validated samples first, tilt plane
│   ├── motion.py             a constant-velocity Kalman filter per track, so a card slid across the table keeps its tracks
│   ├── cameraModel.py        table space: similarity, affine and homography fits, the calibration, camera profiles
│   ├── calibrationTemplate.py  the calibration template on a paused frame, and snapping it to a card's corners
│   ├── sceneRegistration.py  camera motion compensation: each frame against the keyframe, from the table's texture
│   ├── sceneVideo.py         synthetic table video with a known moving camera, for replay.py --motion
│   ├── learnedOrientation.py  learned corner orientation (HOG + SVR, a small CNN): data, training, comparison
│   ├── seedOrientation.py    which way a corner index faces, from the image (measured by benchmark.py --orientation)
│   ├── table.py              cards -> the hand at every seat
│   ├── reader.py             per frame and per key: what read.py does between camera and page
│   ├── gameLog.py            the Game bar's marks and score: accuracy, each mistake, the corrected count
│   ├── gameSummary.py        a logged game's summary drawn as a PNG
│   ├── resultsDashboard.py   wins, pushes, and losses by seat: this game and every saved game
│   ├── deck.py               the 53 class labels (52 faces + BACK)
│   ├── dataset.py            combines data/raw into data/dataset          (used by train.py)
│   ├── synthetic.py          renders card art onto tables as extra data    (used by train.py)
│   ├── cardArt.py            crops photos of your deck into card art       (train.py --extract-art)
│   ├── autolabel.py          fills in corners an export left unlabelled    (train.py --complete-corners)
│   ├── phaseReplay.py        replays exported inputs with one phase's code, in its git worktree (replay.py --phases)
│   ├── profiling.py          per-stage latency statistics, memory, and the run's environment (read.py --profile)
│   └── provenance.py         data manifest and live-model promotion        (train.py --manifest, --check-data, --promote)
├── tests/
│   ├── test_tracker.py       placement order, hidden cards, rounds, shoes, renaming
│   ├── test_table.py         hands per seat
│   ├── test_reader.py        events, logging, keys
│   ├── test_read.py          stage timings, no signal, reconnect, camera switching, page buttons, and a logged game in the main loop
│   ├── test_camera.py        stale detection, reopening, and switching cameras with a faked capture
│   ├── test_preprocess.py    the preprocess modes: shape, auto's branches, colour kept
│   ├── test_evaluate.py      scoring a log: missed, extra, wrong names, the count
│   ├── test_replay.py        recordings, replay, perturbations, and every scripted scene scored as one card per physical card
│   ├── test_geometry.py      deck profiles, reconstruction from one or two corners, and calibrate.py
│   ├── test_orientation.py   orientation methods on turned card art, crops at the frame edge, the report
│   ├── test_span_model.py    robust span: median and MAD, validated samples first, the RANSAC plane
│   ├── test_motion.py        the motion filter: steady slides, still cards, unseen cards, turned frames
│   ├── test_camera_model.py  transform fits, model choice, round trips, the calibration and camera profiles
│   ├── test_calibration_template.py  snapping (with a decoy card), tools, perspective corners, automatic refinement
│   ├── test_scene_registration.py  nudges, tilt, knocks, glitches, ORB recovery, a covered lens, seats kept
│   ├── test_learned_orientation.py  directed truth, burst splits, crop turning, both models, angle errors in replays
│   ├── test_benchmark.py     benchmark scoring, the level x mode loop, and the confusion listing with a faked detector
│   ├── test_hud.py           the overlay draws
│   ├── test_game.py          game logging: card names, the score and corrected count, the PNG and CSV
│   ├── test_results.py       the results dashboard: the dealer mirror, saved games, win shares
│   ├── test_dataset.py       combining exports: class remap, splits, skips
│   ├── test_synthetic.py     card art, geometry, composed images
│   ├── test_autolabel.py     corner completion with a faked model
│   ├── test_blackjack.py     hand totals, counting systems, seat layout
│   ├── test_strategy.py      every row of the basic strategy tables
│   ├── test_tips.py          play values checked by hand, tones, the fallback, and bet tips
│   ├── test_sidebar.py       the dashboard's snapshot, server, and button actions
│   ├── test_seats.py         zone editing, saving and loading
│   ├── test_profiling.py     stage statistics and the environment record
│   └── test_provenance.py    manifest checks, promotion
├── data/
│   ├── README.md             where the training data comes from and how to check it
│   ├── manifest.json         what data/raw must hold, with fingerprints (train.py --check-data)
│   ├── seats.json            zones edited with the mouse (key E), if any (not in git)
│   ├── raw/                  everything you provide
│   │   ├── labeled/          YOLO-format exports, one subfolder each
│   │   │   ├── playingCards/       353 table photos   (Roboflow)
│   │   │   ├── blackjackCorners/   650 table photos   (Roboflow, relabelled to corners)
│   │   │   └── cardsComplete/      852 composited photos (Roboflow, missing corners filled by the model)
│   │   ├── unused/           exports kept but never trained on
│   │   ├── cardArt/          AS.png ... KC.png and indexRect.json, used for synthetic images
│   │   ├── backgrounds/      photos of the empty table, used for synthetic images
│   │   └── frames/           frames saved from read.py, to label and add to labeled/
│   └── dataset/              built by train.py, safe to delete
│       ├── data.yaml         train + val lists used by training
│       ├── realVal.yaml      the same val set without synthetic images
│       ├── images/{train,val}/
│       └── labels/{train,val}/
└── models/
    ├── cards/                the live model: what read.py uses (put here by train.py --promote)
    │   ├── LIVE.txt          which run this is
    │   ├── weights/best.pt   the epoch with the best validation score (in git)
    │   ├── weights/last.pt   the latest epoch, for resuming
    │   ├── results.csv       one row of scores per epoch
    │   └── *.png, *.jpg      charts and example predictions
    ├── model_1_2026-09-17/   one folder per trained model, numbered and dated. notes.txt,
    ├── model_2_2026-10-13/   args.yaml and results.csv are in git; weights and charts are not
    ├── model_3_2026-10-14_n150/
    ├── model_4_2026-10-15_s150/  YOLO11s, tied with model 3, not live
    ├── model_5_2026-10-31_n150rot/  real photos also turned 90 and 270 degrees (live, copied to cards/)
    ├── yolo11n.pt            pretrained starting weights
    └── yolo11s.pt            pretrained starting weights for the larger model
```

## Setup

```bash
uv sync                      # creates .venv with the exact versions in uv.lock
source .venv/bin/activate
ruff check .                 # style and lint rules, configured in pyproject.toml
pytest
```

[uv](https://docs.astral.sh/uv/) installs Python 3.12 itself if needed. The
dependencies are listed in `pyproject.toml` and pinned in `uv.lock`; `uv sync`
after pulling keeps everyone on the same versions. The commands above are for
macOS and Linux. On Windows, activate with `.venv\Scripts\activate`; `uv sync`
there installs a PyTorch build that uses NVIDIA cards, see
[Training on a Windows PC](docs/training.md#training-on-a-windows-pc-with-an-nvidia-gpu).

Every command in this README and in `docs/` assumes this project's virtual
environment is active (`source .venv/bin/activate`, run from the project folder).
Activation lasts until the terminal closes, so run it again in each new terminal.
To skip activation, put `uv run` in front instead, for example `uv run python read.py`.

If you see `zsh: command not found: python`, the environment is not active.
macOS has no `python` outside it, only `python3`, and the system `python3`
does not have this project's packages.

If you see `ModuleNotFoundError: No module named 'cv2'`, a different
environment is active, for example one in a parent folder that is also named
`.venv` (the prompt looks the same). Run `deactivate`, activate this one again,
and check that `which python` ends in `BreakTheBank/.venv/bin/python`.

## Documentation

- [docs/reading.md](docs/reading.md): running the reader, keys, camera setup, seats and the count, scoring a recorded run, tuning, troubleshooting, known limitations
- [docs/training.md](docs/training.md): how training works, the step-by-step guide, improving the model, [targeting the most misread cards](docs/training.md#targeting-misread-cards-model-6) for model 6, Colab, glossary
- [docs/results.md](docs/results.md): every trained model's scores and the comparisons between them, and the preprocessing benchmark
- [docs/vision/](docs/vision/MASTER_PLAN.md): the physical-card tracking plan, phase findings, benchmark results, and technical debt; [ARCHITECTURE.md](docs/vision/ARCHITECTURE.md) maps the pipeline and why each algorithm was chosen

Every tunable number is in `settings.py`, with a comment on each. `read.py` and
`train.py` check them at start-up and stop with a list of any value out of range,
for example `PLAYERS = 9: must be a whole number from 1 to 5`.
To change the code, read [CONTRIBUTING.md](CONTRIBUTING.md) first.

## Conventions

- Files and folders are camelCase. Python identifiers are snake_case.
- Source files are plain ASCII.
- Boxes go around the corner index of a face-up card and around the whole card for BACK.
