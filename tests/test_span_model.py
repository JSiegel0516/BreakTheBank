import math

import pytest

from cardReader.spanModel import SIGMA_FLOOR, SPAN_SAMPLES, SpanModel


class Owner:  # stands for a Card: owners are compared by identity
    pass


def fill(model, owner, span, x, y, n=SPAN_SAMPLES, validated=True):
    for _ in range(n):
        model.add(owner, span, x, y, validated)


def test_no_estimate_before_enough_samples():
    model = SpanModel()
    fill(model, Owner(), 200, 100, 100, n=SPAN_SAMPLES - 1)
    assert model.estimate() is None


def test_the_span_is_the_median_and_sigma_the_scaled_mad_with_a_floor():
    model = SpanModel()
    for span in (190, 195, 200, 205, 210, 200, 200, 200, 200, 200, 200, 200):
        model.add(Owner(), span, 100, 100, True)
    estimate = model.estimate()
    assert estimate.median == 200
    assert estimate.sigma == pytest.approx(SIGMA_FLOOR * 200)   # MAD 0 here: the floor holds it
    spread = SpanModel()
    for span in [150, 250] * 6 + [200]:
        spread.add(Owner(), span, 100, 100, True)
    assert spread.estimate().sigma == pytest.approx(1.4826 * 50)


def test_validated_samples_outvote_lone_pairs_once_there_are_enough():
    model = SpanModel()
    fill(model, ("lone pair", "KH"), 310, 500, 500, n=40, validated=False)
    assert model.estimate().median == 310 and not model.estimate().validated
    fill(model, Owner(), 200, 100, 100)
    assert model.estimate().median == 200 and model.estimate().validated


def test_a_tilted_camera_gets_a_plane_that_resists_an_outlier_card():
    model = SpanModel()
    for x, y in ((200, 100), (1700, 100), (960, 500), (300, 900), (1600, 900)):
        fill(model, Owner(), 120 + 0.15 * y, x, y)
    fill(model, Owner(), 400, 960, 300)   # a wrong pair: far off the plane
    estimate = model.estimate()
    assert estimate.plane is not None
    assert estimate.at(960, 1000) == pytest.approx(270, rel=0.02)
    assert estimate.at(960, 0) == pytest.approx(120, rel=0.02)


def test_a_flat_table_keeps_the_median_and_a_plane_never_predicts_beyond_its_clamp():
    model = SpanModel()
    for x, y in ((200, 100), (1700, 100), (960, 900)):
        fill(model, Owner(), 200, x, y)
    assert model.estimate().plane is None
    tilted = SpanModel()
    for x, y in ((200, 100), (1700, 100), (960, 900), (500, 500)):
        fill(tilted, Owner(), 100 + 0.2 * y, x, y)
    estimate = tilted.estimate()
    assert estimate.at(960, 100000) == pytest.approx(estimate.clamp[1])


def test_forgetting_an_owner_and_turning_the_frame_move_its_samples():
    model = SpanModel()
    pip_card, card = Owner(), Owner()
    fill(model, pip_card, 90, 10, 20)
    fill(model, card, 200, 10, 20)
    model.forget(pip_card)
    assert set(model.all_spans()) == {200}
    model.turn(lambda x, y: (100 - y, x))
    assert {(x, y) for _, _, x, y, _ in model.samples} == {(80, 10)}
    assert math.isclose(model.estimate().median, 200)


def test_one_card_measured_twice_in_one_place_is_one_place_for_the_plane():
    model = SpanModel()
    fill(model, Owner(), 182.1, 226, 359, n=4)                                # a card's own span, just confirmed
    fill(model, ("lone pair", "KH"), 179.0, 228, 361, n=4, validated=False)   # the same card as a lone pair
    fill(model, ("lone pair", "9D"), 183.5, 960, 167, n=4, validated=False)   # another card across the table
    estimate = model.estimate()
    assert estimate.plane is None and estimate.at(1422, 709) == pytest.approx(182.1, abs=2)
