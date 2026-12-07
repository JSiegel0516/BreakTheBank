import numpy as np
import pytest

from cardReader.cameraModel import IDENTITY
from cardReader.scenarios import HEIGHT, WIDTH, Scenario
from cardReader.sceneRegistration import SceneRegistration
from cardReader.sceneVideo import MOTION_SCENES, MotionScene, camera_motion, render, true_registration
from replay import MOTION_COLUMNS, run_motion_scenes

GRID = [(x, y) for x in np.linspace(100, WIDTH - 100, 4) for y in np.linspace(100, HEIGHT - 100, 4)]


def error(registration, scene, t):
    truth = true_registration(scene, t)
    return max(float(np.hypot(*np.subtract(registration.forward(x, y), truth.forward(x, y)))) for x, y in GRID)


def follow(scene, times, seed=0):
    """Feed the scene's frames at `times` to a new registration; returns it and its states."""
    rng = np.random.default_rng(seed)
    motion, states = SceneRegistration(), []
    for t in times:
        motion.update(render(scene, t, rng))
        states.append(motion.stats.state)
    return motion, states


def test_a_still_camera_keeps_exactly_the_identity_even_under_a_passing_hand():
    scene = next(s for s in MOTION_SCENES if s.name == "still_hand")
    motion, states = follow(scene, [0.0, 1.6, 2.0, 2.4, 3.0])
    assert motion.registration == IDENTITY and set(states) == {"tracking"}


@pytest.mark.parametrize(("motion_kind", "model"), [
    ({"shift": (-60, 40)}, "similarity"),
    ({"degrees": 2.5}, "similarity"),
    ({"zoom": 1.08}, "similarity"),
    ({"shift": (-25, 15), "tilt": 0.06}, "homography"),
])
def test_a_nudged_camera_is_followed_to_within_half_a_pixel_with_the_model_the_motion_needs(motion_kind, model):
    scene = MotionScene("nudge", "", camera_motion(start=0.1, seconds=0.2, **motion_kind))
    motion, states = follow(scene, [0.0, 0.2, 0.3, 0.5])
    assert states[-1] == "tracking" and error(motion.registration, scene, 0.5) < 0.5
    assert motion.stats.model == model


def test_a_knock_is_taken_only_once_it_lasts_and_a_one_frame_glitch_never():
    knock = MotionScene("knock", "", camera_motion(start=0.1, seconds=0, shift=(-80, -45), degrees=1.5))
    motion, states = follow(knock, [0.0, 0.2, 0.3, 0.4])
    assert states == ["tracking", "held", "held", "tracking"] and error(motion.registration, knock, 0.4) < 0.5
    still = MotionScene("still", "", camera_motion())
    rng = np.random.default_rng(0)
    motion = SceneRegistration()
    for scene, t in ((still, 0.0), (knock, 0.2), (still, 0.3), (still, 0.4)):
        motion.update(render(scene, t, rng))
    assert motion.registration == IDENTITY and motion.stats.state == "tracking"


def test_a_jump_too_big_for_optical_flow_is_recovered_by_orb_matching():
    scene = MotionScene("shove", "", camera_motion(start=0.1, seconds=0, shift=(-260, 150), degrees=4))
    motion, states = follow(scene, [0.0, 0.2, 0.3, 0.4])
    assert states[-1] == "tracking" and motion.stats.method == "orb"
    assert error(motion.registration, scene, 0.4) < 1.5


def test_a_covered_lens_holds_the_last_good_registration_and_recovers():
    scene = MotionScene("nudge", "", camera_motion(start=0.1, seconds=0.2, shift=(-30, 20)))
    rng = np.random.default_rng(0)
    motion = SceneRegistration()
    for t in (0.0, 0.4):
        motion.update(render(scene, t, rng))
    good = motion.registration
    motion.update(np.zeros((HEIGHT, WIDTH, 3), np.uint8))
    assert motion.stats.state == "held" and motion.registration == good
    motion.update(render(scene, 0.5, rng))
    assert motion.stats.state == "tracking" and error(motion.registration, scene, 0.5) < 0.5


def test_no_keyframe_is_taken_from_a_featureless_frame():
    motion = SceneRegistration()
    assert motion.update(np.zeros((HEIGHT, WIDTH, 3), np.uint8)) == IDENTITY and motion.stats.state == "off"
    motion.update(render(MOTION_SCENES[0], 0.0))
    assert motion.stats.state == "tracking" and motion.stats.inliers >= 40


def test_the_scene_cards_follow_the_camera_that_draws_the_frames():
    scene = next(s for s in MOTION_SCENES if s.name == "nudge_tilt")
    scenario = scene.scenario()
    truth = true_registration(scene, 3.0)
    for card in scenario.cards:
        still = Scenario("still", "", [card]).centre(card, 0.0)
        assert truth.forward(*scenario.centre(card, 3.0)) == pytest.approx(still, abs=1e-6)


def test_compensation_keeps_a_card_near_a_zone_edge_in_its_seat_when_the_camera_is_nudged():
    rows = [dict(zip(MOTION_COLUMNS, row, strict=True)) for row in run_motion_scenes(["nudge_shift"])]
    without, with_motion = rows
    assert without["wrong_seats"] == 1 and with_motion["wrong_seats"] == 0
    assert with_motion["recall"] == 1.0 and with_motion["error_max"] < 0.5 and with_motion["held"] == 0
