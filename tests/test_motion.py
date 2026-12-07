import pytest

from cardReader.motion import MAX_EXTRAPOLATION, MIN_UPDATES, Motion

FRAME = 1 / 15


def slid(speed, frames):
    """A Motion fed a box moving speed px/s to the right for `frames` frames; returns it and the last x."""
    motion = Motion(0.0, 100.0, 0.0)
    x = 0.0
    for n in range(1, frames + 1):
        x = speed * n * FRAME
        motion.update(x, 100.0, n * FRAME)
    return motion, x


def test_a_card_slid_at_a_steady_speed_is_predicted_where_it_is_going():
    motion, x = slid(480.0, 12)
    assert motion.velocity[0] == pytest.approx(480.0, rel=0.05)
    px, py = motion.predict(13 * FRAME)
    assert px == pytest.approx(x + 480.0 * FRAME, abs=3) and py == pytest.approx(100.0, abs=1)


def test_a_card_lying_still_is_predicted_where_it_lies():
    motion = Motion(500.0, 300.0, 0.0)
    for n in range(1, 30):
        motion.update(500.0 + (1 if n % 2 else -1), 300.0, n * FRAME)   # a pixel of jitter
    px, py = motion.predict(30 * FRAME)
    # within a few pixels: the filter answers quickly, so jitter gives it a little velocity, far below the
    # speed at which the tracker uses a prediction at all (tracker.MOVING_MATCH_DISTS)
    assert (px, py) == pytest.approx((500.0, 300.0), abs=6)
    assert abs(motion.velocity[0]) < 100


def test_the_velocity_waits_for_enough_sightings_and_the_prediction_for_an_unseen_card_stops():
    early, x = slid(480.0, MIN_UPDATES - 1)
    assert early.predict(MIN_UPDATES * FRAME)[0] == pytest.approx(early.position[0])   # two boxes are not a slide
    motion, x = slid(480.0, 12)
    far = motion.predict(12 * FRAME + 5.0)[0]                                           # five seconds unseen
    assert far == pytest.approx(motion.position[0] + motion.velocity[0] * MAX_EXTRAPOLATION)


def test_turning_the_frame_turns_the_position_and_the_velocity():
    motion, _ = slid(480.0, 12)
    x, y = motion.position
    motion.turn(lambda px, py: (1079 - py, px), lambda vx, vy: (-vy, vx))
    assert motion.position == pytest.approx((1079 - y, x))
    assert motion.velocity[1] == pytest.approx(480.0, rel=0.05)
