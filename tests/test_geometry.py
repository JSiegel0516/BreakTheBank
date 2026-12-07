import json
import math
import sys
from dataclasses import replace

import cv2
import numpy as np
import pytest

import calibrate
import settings
from cardReader.cardGeometry import (
    STANDARD_345,
    CardProfile,
    Similarity,
    index_length,
    load_profile,
    load_profiles,
    lone_pairs,
    pair_fit,
    poses_from_two_seeds,
    predict_opposite_seed,
    save_profiles,
)
from cardReader.cards import Detection
from cardReader.detectionLog import RecordedFrame, Recording, make_header, write_recording

TEAM = CardProfile("team", 0.6317 / math.hypot(0.6317, 0.7752), 0.7752 / math.hypot(0.6317, 0.7752), 0.7908, 1.1071)


def turned(angle, x, y):
    return x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle)


def card_seeds(profile, centre, span, angle):
    """Image centres of the top-left and bottom-right seeds of a card turned angle radians."""
    return [(centre[0] + span * dx, centre[1] + span * dy)
            for dx, dy in (turned(angle, x, y) for x, y in profile.anchors)]


def test_the_profiles_file_loads_and_both_shipped_profiles_are_valid():
    profiles = load_profiles(settings.PROJECT_ROOT / settings.CARD_PROFILES_FILE)
    assert {"standard_345", "team_deck"} <= set(profiles)
    assert profiles["standard_345"].locked and profiles["standard_345"].seed_angle == pytest.approx(math.atan2(4, 3))
    assert settings.card_profile().name == settings.CARD_PROFILE


@pytest.mark.parametrize(("values", "message"), [
    ({"seed_width": 0.6, "seed_height": 0.6, "card_width": 1, "card_height": 1}, "hypotenuse of 1"),
    ({"seed_width": 0.6, "seed_height": 0.8, "card_width": 0.5, "card_height": 1.2}, "at least as big"),
    ({"seed_width": 0.6, "seed_height": 0.8, "card_width": 0.8, "card_height": 1.2, "span_per_index": 0.5},
     "span_per_index"),
    ({"seed_width": 0.6, "seed_height": 0.8, "card_width": 0.8}, "missing card_height"),
    ({"seed_width": 0.6, "seed_height": 0.8, "card_width": 0.8, "card_height": 1.2, "colour": "red"},
     "unknown value 'colour'"),
])
def test_a_bad_profile_is_named_with_its_problem(tmp_path, values, message):
    import yaml
    (tmp_path / "p.yaml").write_text(yaml.safe_dump({"deck": values}))
    with pytest.raises(ValueError, match=message):
        load_profiles(tmp_path / "p.yaml")


def test_profiles_save_and_load_back(tmp_path):
    save_profiles(tmp_path / "p.yaml", {"team": TEAM, "standard_345": STANDARD_345})
    loaded = load_profile(tmp_path / "p.yaml", "team")
    assert loaded == replace(TEAM, seed_width=round(TEAM.seed_width, 4), seed_height=round(TEAM.seed_height, 4))
    with pytest.raises(ValueError, match="no profile 'other'"):
        load_profile(tmp_path / "p.yaml", "other")


def test_a_missing_profile_in_settings_is_reported(monkeypatch):
    monkeypatch.setattr(settings, "CARD_PROFILE", "nope")
    with pytest.raises(ValueError, match="CARD_PROFILE = 'nope'"):
        settings.validate(settings)


def test_a_similarity_maps_back_with_its_inverse():
    transform = Similarity(scale=2.5, rotation=0.7, tx=100, ty=-40)
    x, y = transform.forward(3.0, -1.5)
    assert transform.inverse(x, y) == pytest.approx((3.0, -1.5))


@pytest.mark.parametrize("profile", [STANDARD_345, TEAM])
@pytest.mark.parametrize("degrees", [0, 15, 37, 90, 128, 180, 233, 300])
def test_two_seeds_rebuild_their_card_at_any_rotation_scale_and_place(profile, degrees):
    angle = math.radians(degrees)
    a, b = card_seeds(profile, (640, 360), 210.0, angle)
    pose = poses_from_two_seeds(a, b, profile)[0]
    assert (pose.x, pose.y, pose.span) == pytest.approx((640, 360, 210.0))
    assert math.cos(pose.rotation - angle) == pytest.approx(1.0)
    assert np.allclose(pose.seeds(profile), [a, b])
    swapped = poses_from_two_seeds(b, a, profile)[0]   # either seed first: the card turned half round
    assert math.cos(swapped.rotation - angle) == pytest.approx(-1.0)
    assert np.allclose(sorted(swapped.outline(profile)), sorted(pose.outline(profile)))


def test_the_mirrored_reading_puts_the_same_seeds_on_a_card_flipped_over_its_diagonal():
    a, b = card_seeds(STANDARD_345, (0, 0), 100.0, 0.0)
    card, mirror = poses_from_two_seeds(a, b, STANDARD_345)
    assert not card.mirrored and mirror.mirrored
    assert np.allclose(mirror.seeds(STANDARD_345), [a, b])
    assert not np.allclose(sorted(mirror.outline(STANDARD_345)), sorted(card.outline(STANDARD_345)))


@pytest.mark.parametrize("degrees", [0, 40, 90, 200])
def test_one_seed_with_a_directed_angle_predicts_the_other_from_either_corner(degrees):
    angle = math.radians(degrees)
    top_left, bottom_right = card_seeds(TEAM, (500, 500), 180.0, angle)
    from_top = predict_opposite_seed(top_left, TEAM, 180.0, angle, directed=True)
    from_bottom = predict_opposite_seed(bottom_right, TEAM, 180.0, angle + math.pi, directed=True)  # glyph upside down
    assert [(v.x, v.y) for v in from_top] == [pytest.approx(bottom_right)]
    assert [(v.x, v.y) for v in from_bottom] == [pytest.approx(top_left)]
    assert from_top[0].radius == pytest.approx(math.hypot(0.35 * 180, math.radians(8) * 180))


def test_an_axis_only_angle_keeps_both_places_the_other_seed_could_be():
    top_left, bottom_right = card_seeds(TEAM, (500, 500), 180.0, 0.3)
    guesses = predict_opposite_seed(top_left, TEAM, 180.0, 0.3, directed=False)
    assert len(guesses) == 2 and (guesses[0].x, guesses[0].y) == pytest.approx(bottom_right)
    assert math.dist((guesses[1].x, guesses[1].y), top_left) == pytest.approx(180.0)


def test_a_pair_fits_only_against_an_independent_span():
    assert pair_fit((0, 0), (0, 200), STANDARD_345, None).fits is None   # any two points fit some card
    assert pair_fit((0, 0), (0, 200), STANDARD_345, 190).fits is True
    assert pair_fit((0, 0), (0, 300), STANDARD_345, 190).fits is False
    assert pair_fit((0, 0), (0, 100), STANDARD_345, 190).fits is False


def test_lone_pairs_are_names_with_exactly_two_strong_boxes():
    boxes = [Detection("KH", 0.9, 0, 0, (0, 0, 10, 30)), Detection("KH", 0.9, 50, 50, (45, 40, 55, 60)),
             Detection("5C", 0.9, 0, 0), Detection("5C", 0.9, 1, 1), Detection("5C", 0.9, 2, 2),
             Detection("2D", 0.9, 0, 0), Detection("2D", 0.3, 9, 9), Detection("BACK", 0.9, 0, 0),
             Detection("BACK", 0.9, 5, 5)]
    assert [(a.label, b.label) for a, b in lone_pairs(boxes, 0.6)] == [("KH", "KH")]
    assert index_length(boxes[0]) == 30


def test_calibrating_from_card_art_measures_the_seed_and_card_shape(tmp_path):
    (tmp_path / "indexRect.json").write_text(json.dumps({"x": 0.03, "y": 0.02, "w": 0.14, "h": 0.25}))
    cv2.imwrite(str(tmp_path / "KH.png"), np.zeros((700, 500, 4), np.uint8))
    profile = calibrate.profile_from_art(tmp_path, replace(STANDARD_345, name="mine", locked=False))
    seed_x, seed_y = 0.1 * 500, (0.02 + 0.56 * 0.25 / 2) * 700   # the rank's centre: its top 56% of the index
    span = math.hypot(500 - 2 * seed_x, 700 - 2 * seed_y)
    assert (profile.seed_width, profile.seed_height) == pytest.approx(((500 - 2 * seed_x) / span,
                                                                       (700 - 2 * seed_y) / span))
    assert (profile.card_width, profile.card_height) == pytest.approx((500 / span, 700 / span))
    assert profile.problems() == [] and profile.span_per_index is None


def recording_of_pairs(path, ratio, frames=40):
    header = make_header("test", None, 0, 0.6, 1, 1920, 1080, 0, [])
    recording = Recording(header)
    for n in range(1, frames + 1):
        dets = [Detection("KH", 0.9, 100, 100, (90, 85, 110, 115)),
                Detection("KH", 0.9, 100, 100 + 30 * ratio, (90, 85 + 30 * ratio, 110, 115 + 30 * ratio))]
        recording.items.append(RecordedFrame(n, n / 15, 1920, 1080, dets))
    write_recording(path, recording)


def test_calibrating_from_a_recording_measures_span_per_index_and_respects_locks(tmp_path, monkeypatch, capsys):
    save_profiles(tmp_path / "p.yaml", {"standard_345": STANDARD_345, "team": TEAM})
    recording_of_pairs(tmp_path / "r.jsonl", 6.5)
    run = ["calibrate.py", "--file", str(tmp_path / "p.yaml"), "--from-recording", str(tmp_path / "r.jsonl")]
    monkeypatch.setattr(sys, "argv", [*run, "--name", "team"])
    calibrate.main()
    assert load_profile(tmp_path / "p.yaml", "team").span_per_index == pytest.approx(6.5)
    monkeypatch.setattr(sys, "argv", [*run, "--name", "standard_345"])
    with pytest.raises(SystemExit, match="locked"):
        calibrate.main()
    monkeypatch.setattr(sys, "argv", [*run, "--name", "standard_345", "--unlock"])
    calibrate.main()
    assert load_profile(tmp_path / "p.yaml", "standard_345").span_per_index == pytest.approx(6.5)


def test_calibrating_from_too_few_pairs_says_so(tmp_path, monkeypatch):
    save_profiles(tmp_path / "p.yaml", {"team": TEAM})
    recording_of_pairs(tmp_path / "r.jsonl", 6.5, frames=5)
    monkeypatch.setattr(sys, "argv", ["calibrate.py", "--file", str(tmp_path / "p.yaml"), "--from-recording",
                                      str(tmp_path / "r.jsonl"), "--name", "team"])
    with pytest.raises(SystemExit, match="5 lone pairs, need 30"):
        calibrate.main()
