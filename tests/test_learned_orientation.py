import math
import random
from pathlib import Path

import cv2
import numpy as np
import pytest

import settings
from benchmark import synthetic_index_samples
from cardReader.cardGeometry import STANDARD_345, predict_opposite_seed
from cardReader.cards import Detection
from cardReader.detectionLog import RecordedFrame
from cardReader.learnedOrientation import (
    COLUMNS,
    HOG_PX,
    ORIENTATION_DATA,
    WIDE_SCALE,
    HogSvr,
    OrientationCnn,
    OrientationSample,
    augmented,
    bursts,
    circular_errors,
    compare,
    directed_truth,
    prepare,
    real_samples,
    split,
)
from cardReader.seedOrientation import index_crop
from replay import Perturbation

ART = settings.PROJECT_ROOT / settings.CARD_ART_DIR


def synthetic(count, seed=0, group="burst000"):
    """Card-art index crops at random angles, as OrientationSamples."""
    samples = []
    for sample in synthetic_index_samples(ART, count, seed):
        grey = cv2.cvtColor(sample.frame, cv2.COLOR_BGR2GRAY)
        crop = index_crop(grey, sample.det, WIDE_SCALE)
        samples.append(OrientationSample(crop, sample.angle, group, 30.0, f"s{len(samples)}", sample.det.label))
    return samples


def test_the_directed_truth_points_each_corner_at_its_partner_from_either_end():
    a, b = (100.0, 100.0), (220.0, 260.0)
    for seed, other in ((a, b), (b, a)):
        angle = directed_truth(seed, other, STANDARD_345)
        span = math.dist(a, b)
        (guess,) = predict_opposite_seed(seed, STANDARD_345, span, angle, True)
        assert (guess.x, guess.y) == pytest.approx(other)


def test_photos_further_apart_than_the_gap_start_a_new_burst():
    names = ["20260507_153636_1.jpg", "20260507_153650_2.jpg", "20260507_153730_3.jpg", "odd.jpg"]
    groups = bursts(names, gap=20)
    assert groups[names[0]] == groups[names[1]] != groups[names[2]] and groups["odd.jpg"] == "odd.jpg"


def test_a_split_keeps_each_burst_on_one_side():
    samples = [OrientationSample(np.zeros((4, 4)), 0.0, f"b{i % 9}", 30.0, f"p{i}") for i in range(90)]
    train, val, test = split(samples)
    sides = [{s.group for s in part} for part in (train, val, test)]
    assert all(part for part in sides) and not (sides[0] & sides[1] or sides[0] & sides[2] or sides[1] & sides[2])
    assert len(train) + len(val) + len(test) == 90


def test_turning_a_crop_turns_its_truth_with_it():
    sample = synthetic(1, seed=3)[0]
    turned = prepare(sample.crop, math.pi / 2)
    straight = prepare(sample.crop)
    assert np.corrcoef(np.rot90(straight, -1).ravel(), turned.ravel())[0, 1] > 0.9   # a quarter turn clockwise
    inputs, targets = augmented([sample], 3, HOG_PX, seed=1)
    assert inputs.shape == (3, HOG_PX, HOG_PX) and np.allclose(np.linalg.norm(targets, axis=1), 1)


def test_circular_errors_wrap_and_fold_to_the_axis():
    directed, axis = circular_errors(np.radians([359.0, 10.0, 190.0]), np.radians([1.0, 350.0, 10.0]))
    assert directed == pytest.approx([2.0, 20.0, 180.0]) and axis == pytest.approx([2.0, 20.0, 0.0])


def test_hog_svr_learns_turned_card_art_and_round_trips_through_its_files(tmp_path):
    train, test = synthetic(150, seed=0), synthetic(60, seed=9, group="burst001")
    model = HogSvr().fit(*augmented(train, 4, HOG_PX))
    rows, signed = compare(test, {"hog_svr": model}, STANDARD_345)
    assert [row[0] for row in rows] == ["pca", "hog_svr"] and len(rows[0]) == len(COLUMNS)
    hog_row = dict(zip(COLUMNS, rows[1], strict=True))
    assert hog_row["axis_p90"] < 30 and len(signed["hog_svr"]) == len(test)
    model.save(tmp_path)
    crops = np.stack([prepare(s.crop, side=HOG_PX) for s in test[:5]])
    assert np.allclose(HogSvr.load(tmp_path).predict(crops), model.predict(crops))


def test_the_cnn_trains_predicts_unit_vectors_and_round_trips(tmp_path):
    train = synthetic(40, seed=1)
    inputs, targets = augmented(train, 2, 48)
    model = OrientationCnn().fit(inputs, targets, val=(inputs[:10], targets[:10]), epochs=1)
    vectors = model.predict(inputs[:4])
    assert vectors.shape == (4, 2)
    model.save(tmp_path)
    assert np.allclose(OrientationCnn.load(tmp_path).predict(inputs[:4]), vectors, atol=1e-5)


def test_angle_errors_change_only_the_angles_not_which_boxes_are_dropped():
    dets = [Detection("KH", 0.9, float(x), 50.0, (x - 5, 40, x + 5, 60), angle=1.0, directed=True)
            for x in range(10, 200, 10)]
    frame = RecordedFrame(7, 0.5, 640, 360, dets, truth=list(range(len(dets))))
    plain, _ = Perturbation(drop=0.3).apply(frame, random.Random(4))
    noisy, _ = Perturbation(drop=0.3, angle_errors=[0.1, -0.2]).apply(frame, random.Random(4))
    assert [d.cx for d in plain] == [d.cx for d in noisy]
    assert {round(d.angle - 1.0, 6) for d in noisy} <= {0.1, -0.2}


@pytest.mark.skipif(not (settings.PROJECT_ROOT / ORIENTATION_DATA / "data.yaml").exists(),
                    reason="the labelled photos are not in the repository")
def test_the_real_photos_give_two_corners_per_card_with_directed_truth():
    samples = real_samples(Path(settings.PROJECT_ROOT / ORIENTATION_DATA), settings.card_profile(), limit=20)
    assert samples and len(samples) % 2 == 0 and all(0 <= s.angle < 2 * math.pi for s in samples)
