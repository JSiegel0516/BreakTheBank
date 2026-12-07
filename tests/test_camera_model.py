import math

import numpy as np
import pytest

from cardReader.cameraModel import (
    IDENTITY,
    Affine,
    Calibration,
    Homography,
    as_matrix,
    choose_model,
    compose,
    fit_affine,
    fit_homography,
    fit_similarity,
    incompatibilities,
    load_camera_profile,
    quality_word,
    residuals,
    save_camera_profile,
    transform_from_dict,
    transform_to_dict,
)
from cardReader.cardGeometry import Similarity
from cardReader.cards import Detection

GRID = np.array([(x, y) for x in (100, 700, 1300, 1900) for y in (100, 500, 1000)], float)
TRUE_HOMOGRAPHY = Homography(((1.02, 0.05, 30.0), (-0.03, 0.98, 12.0), (2e-5, -1e-5, 1.0)))


def mapped(transform, points):
    return np.array([transform.forward(x, y) for x, y in points])


def test_a_similarity_is_fitted_exactly_from_two_points_and_robustly_from_many():
    truth = Similarity(1.3, 0.4, 25.0, -12.0)
    fit = fit_similarity(GRID[:2], mapped(truth, GRID[:2]))
    assert (fit.scale, fit.rotation, fit.tx, fit.ty) == pytest.approx((1.3, 0.4, 25.0, -12.0))
    noisy = mapped(truth, GRID) + np.random.default_rng(0).normal(0, 1.0, GRID.shape)
    fit = fit_similarity(GRID, noisy)
    assert fit.scale == pytest.approx(1.3, rel=0.01) and fit.rotation == pytest.approx(0.4, abs=0.01)


def test_weights_pull_a_similarity_towards_the_reliable_points():
    truth = Similarity(1.0, 0.0, 10.0, 0.0)
    dst = mapped(truth, GRID)
    dst[0] += (80, 0)                                     # one bad correspondence
    weights = np.ones(len(GRID))
    weights[0] = 1e-6
    assert residuals(fit_similarity(GRID, dst, weights), GRID[1:], dst[1:]).max() < 0.01


def test_an_affine_needs_three_points_not_in_a_line_and_recovers_shear():
    truth = Affine(((1.1, 0.2, 5.0), (0.05, 0.9, -7.0)))
    assert np.array(fit_affine(GRID, mapped(truth, GRID)).matrix) == pytest.approx(np.array(truth.matrix))
    with pytest.raises(ValueError, match="in a line"):
        fit_affine([(0, 0), (1, 1), (2, 2)], [(0, 0), (1, 1), (2, 2)])


def test_a_homography_is_recovered_by_dlt_and_by_ransac_despite_an_outlier():
    dst = mapped(TRUE_HOMOGRAPHY, GRID)
    assert residuals(fit_homography(GRID, dst), GRID, dst).max() < 1e-6
    bad = dst.copy()
    bad[3] += (150, -90)
    good = np.ones(len(GRID), bool)
    good[3] = False
    assert residuals(fit_homography(GRID, bad, ransac_px=2.0), GRID[good], dst[good]).max() < 0.5
    with pytest.raises(ValueError, match="degenerate"):
        fit_homography([(0, 0), (1, 0), (2, 0), (0, 1)], [(0, 0), (1, 0), (2, 0), (0, 1)])


def test_too_few_or_coinciding_points_say_so():
    with pytest.raises(ValueError, match="needs 2 points"):
        fit_similarity([(0, 0)], [(1, 1)])
    with pytest.raises(ValueError, match="coincide"):
        fit_similarity([(5, 5), (5, 5)], [(1, 1), (2, 2)])


@pytest.mark.parametrize(("truth", "expected"), [
    (Similarity(1.2, 0.3, 40.0, 10.0), "similarity"),
    (Affine(((1.1, 0.25, 5.0), (0.0, 0.85, -7.0))), "affine"),
    (TRUE_HOMOGRAPHY, "homography"),
])
def test_the_simplest_model_the_points_support_is_chosen(truth, expected):
    dst = mapped(truth, GRID) + np.random.default_rng(1).normal(0, 0.3, GRID.shape)
    assert choose_model(GRID, dst).model == expected


def test_a_general_model_needs_spare_points_beyond_its_minimum():
    four = GRID[:4]
    fit = choose_model(four, mapped(TRUE_HOMOGRAPHY, four))   # four points fit any homography exactly
    assert fit.model != "homography"


def test_transforms_round_trip_compose_and_serialise():
    for transform in (Similarity(0.8, -1.1, 3.0, 4.0), Affine(((1.1, 0.2, 5.0), (0.05, 0.9, -7.0))), TRUE_HOMOGRAPHY):
        x, y = transform.forward(321.0, 654.0)
        assert transform.inverse(x, y) == pytest.approx((321.0, 654.0), abs=1e-6)
        again = transform_from_dict(transform_to_dict(transform))
        assert as_matrix(again) == pytest.approx(as_matrix(transform))
    both = compose(Similarity(2.0, 0.0, 1.0, 0.0), Similarity(1.0, math.pi / 2, 0.0, 0.0))
    assert both.forward(1.0, 0.0) == pytest.approx((0.0, 3.0))


def test_an_uncalibrated_session_maps_nothing():
    calibration = Calibration()
    det = Detection("KH", 0.9, 10.0, 20.0, (5, 15, 15, 25))
    assert not calibration.registered and calibration.to_reference_detection(det) is det
    assert calibration.registration == IDENTITY


def test_a_registered_detection_lands_in_the_reference_view_with_its_box_bounds():
    calibration = Calibration(registration=Similarity(1.0, 0.0, -40.0, -20.0))   # the camera moved by (40, 20)
    det = calibration.to_reference_detection(Detection("KH", 0.9, 140.0, 120.0, (130, 110, 150, 130)))
    assert (det.cx, det.cy, *det.box) == pytest.approx((100.0, 100.0, 90, 90, 110, 110))
    assert calibration.to_image(100.0, 100.0) == pytest.approx((140.0, 120.0))


def test_camera_profiles_save_load_and_report_what_no_longer_fits(tmp_path):
    calibration = Calibration(mode="manual", locked=True, card_profile="team_deck", reference_size=(1920, 1080),
                              perspective=Similarity(0.3, 0.1, 5.0, 6.0), quality={"rms": 1.4})
    save_camera_profile(tmp_path / "cameras.json", "home table", calibration, measured_span=210.0)
    loaded, span = load_camera_profile(tmp_path / "cameras.json", "home table")
    assert (loaded.mode, loaded.locked, loaded.card_profile, loaded.reference_size) == ("manual", True, "team_deck",
                                                                                     (1920, 1080))
    assert as_matrix(loaded.perspective) == pytest.approx(as_matrix(calibration.perspective)) and span == 210.0
    assert incompatibilities(loaded, (1920, 1080), span, 215.0) == []
    problems = incompatibilities(loaded, (3840, 2160), span, 290.0)
    assert len(problems) == 2 and "3840x2160" in problems[0] and "290 px" in problems[1]
    with pytest.raises(ValueError, match="no camera profile 'club'"):
        load_camera_profile(tmp_path / "cameras.json", "club")


def test_quality_words_follow_the_documented_thresholds():
    assert [quality_word(v) for v in (1.0, 3.0, 5.0, 12.0)] == ["good", "good", "check", "poor"]
