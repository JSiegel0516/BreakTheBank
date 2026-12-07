import random

import pytest

import replay
import settings
from cardReader.cards import Detection
from cardReader.deck import RANKS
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
    result = replay.replay(scenario.recording(settings.CONFIDENCE), decks, profile=scenario.profile())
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


def assert_perfect(score):
    assert (score.cards, score.recall, score.precision) == (score.physical, 1.0, 1.0)
    assert (score.false_merges, score.false_splits, score.id_switches) == (0, 0, 0)
    assert (score.duplicate_counts, score.missed_counts, score.wrong_seats, score.tag_errors) == (0, 0, 0, 0)


MOVING_SCENES = {"zone_change", "sliding_pair", "crossing_paths", "fast_slide", "hand_slide", "covered_corner_slide"}
ONE_CORNER_SCENES = {"hand_slide", "covered_corner_slide"}  # cards that never show both corners: seated by one
SCORED_SCENES = [scenario.name for scenario in SCENARIOS if scenario.name != "stacked_twins"]


@pytest.mark.parametrize("name", SCORED_SCENES)
@pytest.mark.parametrize("decks", [1, 2, 3])
def test_every_scene_resolves_each_physical_card_to_one_instance(name, decks):
    if decks < SCENARIO[name].min_decks:
        pytest.skip("copies of a name need as many decks")
    if decks == 3 and SCENARIO[name].min_decks < 3:
        pytest.skip("scored at 1 and 2 decks")
    score = run_scenario(name, decks)
    assert_perfect(score)
    assert (score.false_creations, score.false_retirements) == (0, 0)
    assert score.idf1 >= 0.9   # a card back from a full occlusion is confirmed again (0.5 s) before it is bound
    if name not in MOVING_SCENES:
        assert score.seat_changes == 0
    if name not in ONE_CORNER_SCENES:
        assert score.ownership_errors == 0


def test_a_card_slid_into_another_zone_ends_in_that_zone():
    score = run_scenario("zone_change", 1)
    assert (score.recall, score.wrong_seats, score.ownership_errors) == (1.0, 0, 0)
    assert score.seat_changes >= 1


def test_a_card_laid_exactly_on_its_twin_is_one_card_and_no_second_is_invented():
    score = run_scenario("stacked_twins", 2)
    assert score.cards == 1 and score.false_creations == 0   # the hidden twin is never seen again: one card


# Phase 01: the four defects Phase 00 reproduced (docs/vision/PHASE_00.md), now fixed.

@pytest.mark.parametrize("name", ["identical_two_zones", "identical_adjacent", "stationary_noisy"])
def test_each_tag_sits_on_its_own_card(name):
    assert run_scenario(name, 2).tag_errors == 0


def test_a_copy_dealt_while_the_first_is_covered_is_a_card_of_its_own():
    score = run_scenario("copy_while_covered", 2)
    assert (score.recall, score.missed_counts, score.false_merges) == (1.0, 0, 0)


def test_a_large_card_is_one_card_with_two_decks():
    score = run_scenario("scale_large", 2)
    assert (score.cards, score.duplicate_counts, score.false_splits) == (1, 0, 0)


def test_two_fanned_copies_keep_their_own_seeds():
    score = run_scenario("identical_same_zone", 2)
    assert (score.false_merges, score.false_splits) == (0, 0)


def test_a_card_is_seated_by_its_centre_not_its_first_corner():
    score = run_scenario("straddling_edge", 1)
    assert score.wrong_seats == 0


def resolved(result):
    """The cards a replay ends with, by what they are and where, not by box order."""
    return [(card.instance, card.order, card.label, round(card.x), round(card.y), card.centre, card.held)
            for card in result.reader.tracker.round], result.reader.counted_cards()


@pytest.mark.parametrize("name", ["identical_adjacent", "identical_same_zone", "stationary_noisy", "distinct_cards",
                                  "competing_pairs", "conflicting_class"])
def test_shuffled_boxes_resolve_to_the_same_cards(name):
    scenario = SCENARIO[name]
    recording = scenario.recording(settings.CONFIDENCE)
    plain = replay.replay(recording, 2, profile=scenario.profile())
    for seed in range(3):
        shuffled = replay.replay(recording, 2, replay.Perturbation(shuffle=True), seed, profile=scenario.profile())
        assert resolved(shuffled) == resolved(plain)


def test_large_cards_count_once_with_two_decks_from_the_index_box_size_alone():
    # As on the real photo (PHASE_00.md, D3): corners 290 px apart, index boxes 40 px long, no face-down card
    labels = [rank + "H" for rank in RANKS] + ["AS", "2S", "3S"]
    dets = []
    for i, label in enumerate(labels):
        x, y = 200 + (i % 4) * 400, 150 + (i // 4) * 420
        dets += [Detection(label, 0.85, x, y, (x - 15, y - 20, x + 15, y + 20)),
                 Detection(label, 0.85, x + 174, y + 232, (x + 159, y + 212, x + 189, y + 252))]
    result = replay.replay(still_recording(dets, 30, width=1920, height=1920, decks=2))
    assert len(result.reader.tracker.round) == 16
    assert sorted(result.reader.counted_cards()) == sorted(labels)


def test_a_card_placed_again_after_r_gets_a_new_number_and_a_new_instance():
    recording = still_recording([box("KH", 100, 200)], 12, {12: [ord("r")]})
    recording.items += [RecordedFrame(n, (n - 1) / 12, 640, 360, [box("KH", 100, 200)]) for n in range(13, 25)]
    result = replay.replay(recording)
    first, again = result.traces[11].cards[0], result.traces[-1].cards[0]
    assert (first.order, first.instance) == (1, 1)
    assert (again.order, again.instance) == (1, 2)  # placed again after R: a new number and a new instance


def test_round_and_shoe_keys_keep_two_identical_cards_two_dealt_events_and_one_card_one():
    scenario = SCENARIO["identical_two_zones"]
    recording = scenario.recording(settings.CONFIDENCE)
    frames = recording.frames
    recording.items = [*frames[:45], ord("r"), *frames[45:50], ord("R"), *frames[50:]]
    result = replay.replay(recording, 2, profile=scenario.profile())
    placed = [event for trace in result.traces for event in trace.events if event.startswith("placed")]
    assert len([event for event in placed if "KH" in event]) == 2 + 2 + 2   # dealt; again after R; again after R
    assert result.reader.counted_cards() == ["KH", "KH"]                      # the new shoe counts them once more


def test_an_occluded_card_counts_as_recovered_when_it_comes_back_on_its_own_card():
    score = run_scenario("occlusion", 1)
    assert (score.occlusions, score.recovered) == (2, 2)
    assert 0.4 <= score.rebind_latency <= 0.7      # confirmed again before it is bound
    assert 0.4 <= score.bind_latency <= 0.7        # CONFIRM_SECONDS, about


def test_hota_counts_the_confirmation_wait_and_falls_when_two_cards_share_an_instance():
    still = run_scenario("two_seeds", 1)
    assert 0.8 < still.hota < 1.0 and still.det_a == pytest.approx(still.ass_a, abs=0.01)
    stacked = run_scenario("stacked_twins", 2)     # two physical cards read as one instance
    assert stacked.ass_a < 0.6 < stacked.det_a
