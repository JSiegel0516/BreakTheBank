import math

import numpy as np
import pytest

import benchmark
import settings
from cardReader.cards import Detection
from cardReader.seedOrientation import METHODS, TemplateBank, index_crop, orientation

ART = settings.PROJECT_ROOT / settings.CARD_ART_DIR
needs_art = pytest.mark.skipif(not (ART / "indexRect.json").exists(), reason="no card art")


@pytest.fixture(scope="module")
def samples():
    return list(benchmark.synthetic_index_samples(ART, 12, seed=3))


@pytest.fixture(scope="module")
def bank():
    return TemplateBank.from_card_art(ART)


@needs_art
@pytest.mark.parametrize("method", ["pca", "moments", "min_area_rect"])
def test_the_axis_methods_find_a_turned_index_axis_either_way_round(samples, method):
    errors = []
    for sample in samples:
        estimate = orientation(sample.frame, sample.det, method)
        assert estimate is not None and not estimate.directed and 0 <= estimate.angle < math.pi
        errors.append(benchmark._axis_error(estimate.angle, sample.angle))
    assert np.median(errors) < 5


@needs_art
def test_the_template_finds_which_way_a_turned_index_faces(samples, bank):
    for sample in samples[:6]:
        estimate = orientation(sample.frame, sample.det, "template", bank)
        assert estimate.directed
        assert math.cos(estimate.angle - sample.angle) > math.cos(math.radians(15))


def test_a_crop_past_the_frame_edge_repeats_the_edge_and_keeps_its_size():
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[:, :10] = 255
    crop = index_crop(frame, Detection("KH", 0.9, 5, 50, (0, 40, 10, 60)))
    assert crop.shape == (44, 44) and crop[:, 0].min() == 255


def test_a_face_down_box_a_box_without_size_or_an_unknown_method_gives_no_orientation():
    frame = np.full((60, 60, 3), 255, np.uint8)
    assert orientation(frame, Detection("BACK", 0.9, 30, 30, (20, 20, 40, 40)), "pca") is None
    assert orientation(frame, Detection("KH", 0.9, 30, 30), "pca") is None
    with pytest.raises(ValueError, match="unknown orientation method"):
        orientation(frame, Detection("KH", 0.9, 30, 30, (20, 20, 40, 40)), "hough")


def test_blank_paper_holds_too_little_ink_to_estimate():
    frame = np.full((60, 60, 3), 255, np.uint8)
    assert orientation(frame, Detection("KH", 0.9, 30, 30, (24, 22, 36, 38)), "pca") is None


@needs_art
def test_the_orientation_report_has_a_row_per_method_with_shares_for_directed_ones(samples, bank):
    rows = benchmark.orientation_rows(samples[:4], "synthetic", bank, settings.card_profile())
    assert [row[1] for row in rows] == list(METHODS)
    assert [row[6] for row in rows] == ["-", "-", "-", "100%"]


def test_real_samples_pair_a_name_labelled_twice_and_give_its_axis(tmp_path):
    import cv2
    (tmp_path / "data.yaml").write_text("names: ['KH', 'QS']\n")
    (tmp_path / "train" / "images").mkdir(parents=True)
    (tmp_path / "train" / "labels").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "train" / "images" / "a.jpg"), np.zeros((100, 200, 3), np.uint8))
    (tmp_path / "train" / "labels" / "a.txt").write_text("0 0.1 0.1 0.05 0.1\n0 0.4 0.9 0.05 0.1\n1 0.5 0.5 0.05 0.1\n")
    profile = settings.card_profile()
    found = list(benchmark.real_index_samples(tmp_path, profile))
    assert [sample.det.label for sample in found] == ["KH", "KH"]
    line = math.atan2(90 - 10, 80 - 20)
    assert found[0].axis == pytest.approx((line - profile.seed_angle) % math.pi)
    assert found[0].partner == pytest.approx((80, 90))
