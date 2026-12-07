import random

import pytest

import replay
import settings
from cardReader.cards import Detection
from cardReader.detectionLog import RecordedFrame, Recording, make_header, read_recording, write_recording
from cardReader.scenarios import SCENARIOS, PhysicalCard, Scenario, score_run
from cardReader.seats import SeatLayout

SCENARIO = {scenario.name: scenario for scenario in SCENARIOS}


def box(label, x, y, conf=0.9):
    return Detection(label, conf, x, y, (x - 10, y - 10, x + 10, y + 10))


def still_recording(dets, frames, actions=None, decks=1, width=640, height=360):
    """A recording of the same boxes for `frames` frames at 12 fps; actions maps a frame number to the
    keys or page actions taken after it."""
    layout = SeatLayout(3, width, height)
    header = make_header("test", None, 1280, 0.6, decks, width, height, 0, [seat.polygon for seat in layout.seats])
    recording = Recording(header)
    for number in range(1, frames + 1):
        recording.items.append(RecordedFrame(number, (number - 1) / 12, width, height, list(dets), detect_ms=50.0))
        recording.items += (actions or {}).get(number, [])
    return recording


def run_scenario(name, decks):
    scenario = SCENARIO[name]
    result = replay.replay(scenario.recording(settings.CONFIDENCE), decks)
    return score_run(scenario, decks, result.traces, result.reader.counted_cards())


def test_a_recording_reads_back_as_written(tmp_path):
    recording = still_recording([box("KH", 100, 200), box("5C", 300, 50, 0.45)], 3, {2: [ord("r"),
                                {"action": "merge", "from": "2", "to": "1"}]})
    recording.items[0].truth = [1, 2]
    write_recording(tmp_path / "r.jsonl", recording)
    again = read_recording(tmp_path / "r.jsonl")
    assert again.header == recording.header
    assert [type(item) for item in again.items] == [type(item) for item in recording.items]
    assert again.items[0] == recording.items[0]
    assert again.items[2:4] == [ord("r"), {"action": "merge", "from": "2", "to": "1"}]


@pytest.mark.parametrize(("text", "message"), [('{"type":"frame"}\n', "not a recording header"),
                                                ('{"type":"header"}\nnot json\n', ":2: not JSON"),
                                                ('{"type":"header"}\n{"type":"note"}\n', ":2: unknown line type")])
def test_a_bad_recording_names_its_problem(tmp_path, text, message):
    (tmp_path / "bad.jsonl").write_text(text)
    with pytest.raises(ValueError, match=message):
        read_recording(tmp_path / "bad.jsonl")


def test_a_replay_counts_the_card_and_replays_keys():
    recording = still_recording([box("KH", 100, 200)], 12, {12: [ord("u"), ord("s")]})
    result = replay.replay(recording)
    assert result.reader.counted_cards() == []  # U took the card back
    assert result.skipped == {"key s": 1}
    assert result.detect_ms == [50.0] * 12
    placed = [event for trace in result.traces for event in trace.events if event.startswith("placed")]
    assert len(placed) == 1


def test_decks_override_the_recorded_decks():
    recording = still_recording([box("KH", 100, 200), box("KH", 500, 200)], 12)
    assert replay.replay(recording).reader.counted_cards() == ["KH"]
    assert replay.replay(recording, decks=2).reader.counted_cards() == ["KH", "KH"]


def test_the_trace_links_each_box_to_its_track_card_seat_and_tag():
    result = replay.replay(still_recording([box("KH", 100, 200)], 12))
    last = result.traces[-1]
    assert [(b.label, b.track, b.card) for b in last.boxes] == [("KH", 1, 1)]
    card = last.cards[0]
    assert (card.order, card.label, card.tag_box) == (1, "KH", 0)
    assert card.seat == result.reader.table.seat_of(result.reader.tracker.round[0])


def test_perturbations_repeat_with_the_same_seed_and_keep_truth_with_each_box():
    frame = RecordedFrame(1, 0.0, 640, 360, [box("KH", 100, 200), box("5C", 300, 50), box("2D", 400, 300)],
                          truth=[1, 2, 3])
    perturbation = replay.Perturbation(shuffle=True, jitter=0.5, drop=0.3, copies=[("KH", 50, 0)])
    first = perturbation.apply(frame, random.Random(4))
    assert first == perturbation.apply(frame, random.Random(4))
    for det, truth in zip(*first, strict=True):
        assert 0.0 <= det.conf <= 1.0
        assert truth == {"KH": 1, "5C": 2, "2D": 3}[det.label] + (replay.COPY_TRUTH_OFFSET if det.cx == 150 else 0)


def test_a_copy_moves_the_box_and_is_a_physical_card_of_its_own():
    frame = RecordedFrame(1, 0.0, 640, 360, [box("KH", 100, 200)], truth=[1])
    dets, truth = replay.Perturbation(copies=[("KH", 50, -20)]).apply(frame, random.Random(0))
    assert [(d.cx, d.cy, d.box) for d in dets] == [(100, 200, (90, 190, 110, 210)), (150, 180, (140, 170, 160, 190))]
    assert truth == [1, 1 + replay.COPY_TRUTH_OFFSET]


def test_a_scenario_places_each_seed_on_its_3_4_5_diagonal():
    scenario = Scenario("one", "", [PhysicalCard(1, "KH", "P3", diag=100, angle=90)])
    first = scenario.recording(0.6).frames[0]
    (x0, y0), (x1, y1) = [(det.cx, det.cy) for det in first.detections]
    assert (round(x1 - x0, 6), round(y1 - y0, 6)) == (-80.0, 60.0)  # (60, 80) turned a quarter clockwise
    assert first.truth == [1, 1]


@pytest.mark.parametrize("name", ["one_seed", "two_seeds", "distinct_cards", "overlapping_distinct", "rotated",
                                  "scale_small", "occlusion", "camera_shift", "camera_zoom"])
@pytest.mark.parametrize("decks", [1, 2])
def test_the_baseline_reads_these_scenarios_perfectly(name, decks):
    score = run_scenario(name, decks)
    assert (score.recall, score.precision) == (1.0, 1.0)
    assert (score.false_merges, score.false_splits, score.id_switches) == (0, 0, 0)
    assert (score.duplicate_counts, score.missed_counts, score.wrong_seats, score.tag_errors) == (0, 0, 0, 0)


def test_a_card_slid_into_another_zone_ends_in_that_zone():
    score = run_scenario("zone_change", 1)
    assert (score.recall, score.wrong_seats, score.seat_changes) == (1.0, 0, 1)


# The defects Phase 00 reproduced (docs/vision/PHASE_00.md). Each fails today; Phase 01 fixes them.

@pytest.mark.xfail(strict=True, reason="Hud._card_box tags every card of a name on that name's topmost box")
@pytest.mark.parametrize("name", ["identical_two_zones", "stationary_noisy"])
def test_each_tag_sits_on_its_own_card(name):
    assert run_scenario(name, 2).tag_errors == 0


@pytest.mark.xfail(strict=True, reason="a card out of sight for one frame takes a new track of its name at any "
                                       "distance, so a copy confirmed then joins it")
def test_a_copy_dealt_while_the_first_is_covered_is_a_card_of_its_own():
    score = run_scenario("copy_while_covered", 2)
    assert (score.recall, score.missed_counts, score.false_merges) == (1.0, 0, 0)


@pytest.mark.xfail(strict=True, reason="with decks > 1 the same-card distance is a fixed 12% of the frame width "
                                       "until a face-down card is measured")
def test_a_large_card_is_one_card_with_two_decks():
    score = run_scenario("scale_large", 2)
    assert (score.cards, score.duplicate_counts, score.false_splits) == (1, 0, 0)


@pytest.mark.xfail(strict=True, reason="a fanned copy's near seed is taken as the first card's covered corner "
                                       "before any corner span is measured")
def test_two_fanned_copies_keep_their_own_seeds():
    score = run_scenario("identical_same_zone", 2)
    assert (score.false_merges, score.false_splits) == (0, 0)
