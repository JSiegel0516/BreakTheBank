"""benchmark.py: scoring, the level x mode loop, and the confusion listing, with the detector faked."""
import argparse
import csv
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pytest

import benchmark
import settings
from benchmark import (
    CONFUSION_COLUMNS,
    Corner,
    Label,
    Tally,
    aspect_bucket,
    confusion_summary,
    default_confusions_csv,
    focus_arg,
    focus_table,
    list_confusions,
    parse_level,
    rank_swaps,
    read_corners,
    relight,
    run,
    score,
    table,
    val_images,
    val_samples,
    wrong_name_rows,
)
from cardReader.cards import Detection
from cardReader.preprocess import PreprocessConfig

CONFIG = PreprocessConfig.from_settings(settings)


def det(label, cx, cy):
    return Detection(label, 0.9, cx, cy, (cx - 10, cy - 15, cx + 10, cy + 15))


def test_score_counts_found_right_wrong_name_missed_and_extra():
    labels = [Label("KH", 100, 100, 20, 30), Label("QS", 300, 100, 20, 30), Label("2C", 500, 500, 20, 30)]
    dets = [det("KH", 104, 97),        # found, right name
            det("QD", 298, 105),       # found, wrong name
            det("9D", 50, 400)]        # nothing labelled there: extra
    # 2C has no box near it: missed
    assert score(labels, dets) == (2, 1, 1)


def test_one_box_counts_for_one_labelled_corner_only():
    labels = [Label("KH", 100, 100, 20, 30), Label("KH", 112, 100, 20, 30)]
    assert score(labels, [det("KH", 106, 100)]) == (1, 1, 0)
    assert score([], [det("KH", 106, 100)]) == (0, 0, 1)
    assert score(labels, []) == (0, 0, 0)


def test_a_box_too_far_from_the_corner_is_not_a_match():
    assert score([Label("KH", 100, 100, 20, 30)], [det("KH", 100, 120)]) == (0, 0, 1)


def test_relight_darkens_above_1_and_brightens_below():
    grey = np.full((4, 4, 3), 128, np.uint8)
    assert relight(grey, "1") is grey
    assert relight(grey, "2.5").max() < 128 < relight(grey, "0.6").min()


def ramp_image():
    ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
    return np.dstack([ramp, ramp, ramp])


def test_relight_gain_multiplies_and_clips_the_highlights():
    out = relight(ramp_image(), "gain1.6")[0, :, 0].astype(int)
    assert out[100] == 160 and out[50] == 80
    assert (out[160:] == 255).all()                       # everything from 255 / 1.6 up is saturated
    assert (out[:159] < 255).all()


def test_relight_flat_compresses_contrast_towards_white():
    out = relight(ramp_image(), "flat0.55")[0, :, 0].astype(int)
    assert out[0] == 115 and out[255] == 255              # black becomes grey, white stays white
    assert out[200] == round(200 * 0.55 + 255 * 0.45)
    assert np.ptp(out) == 140                             # 255 levels squeezed into 140


def test_parse_level_names_gamma_gain_and_flat_levels():
    assert parse_level("2.5") == ("gamma", 2.5)
    assert parse_level("1") == ("gamma", 1.0)
    assert parse_level("gain2.2") == ("gain", 2.2)
    assert parse_level("flat0.55") == ("flat", 0.55)
    for bad in ("0", "-1", "gain0", "gainx", "flat1", "flat0", "bright"):
        with pytest.raises(ValueError, match="level"):
            parse_level(bad)


def test_run_scores_every_level_and_mode_with_a_faked_detector():
    image = np.full((200, 300, 3), 120, np.uint8)
    labels = [Label("KH", 100, 100, 20, 30)]

    def detector(frame):   # reads the corner only when the frame is bright enough, and always sees a ghost
        found = [det("KH", 100, 100)] if frame.mean() >= 80 else []
        return found + [det("BACK", 250, 150)]

    tallies = run([(image, labels)] * 2, detector, levels=("2.5", "1"), modes=("off", "gamma"), config=CONFIG)
    assert list(tallies) == [("2.5", "off"), ("2.5", "gamma"), ("1", "off"), ("1", "gamma")]
    dark_off, dark_gamma = tallies["2.5", "off"], tallies["2.5", "gamma"]
    assert (dark_off.images, dark_off.labelled, dark_off.found, dark_off.right, dark_off.extra) == (2, 2, 0, 0, 2)
    assert (dark_gamma.found, dark_gamma.right) == (2, 2)          # brightening brings the corner back
    assert tallies["1", "off"].found == 2
    assert all(t.detect_ms >= 0 and t.preprocess_ms >= 0 for t in tallies.values())


def test_table_has_a_row_per_level_and_mode_with_shares():
    tallies = {("1.8", "off"): Tally(images=2, labelled=40, found=30, right=27, extra=3,
                                   preprocess_total=0.0, detect_total=40.0),
               ("gain2.2", "clahe"): Tally(images=2, labelled=40, found=36, right=35, extra=1,
                                     preprocess_total=4.0, detect_total=42.0)}
    lines = table(tallies).splitlines()
    assert len(lines) == 3
    assert lines[1].split() == ["1.8", "off", "40", "30", "75.0%", "27", "67.5%", "3", "0.0", "20.0"]
    assert lines[2].split() == ["gain2.2", "clahe", "40", "36", "90.0%", "35", "87.5%", "1", "2.0", "21.0"]


def test_val_images_reads_a_yolo_list_and_its_labels_in_pixels(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    for name in ("a", "b", "c"):
        cv2.imwrite(str(tmp_path / "images" / "val" / f"{name}.jpg"), np.zeros((100, 200, 3), np.uint8))
    (tmp_path / "labels" / "val" / "a.txt").write_text("1 0.5 0.25 0.1 0.2\n")
    listing = tmp_path / "realVal.txt"
    listing.write_text("".join(f"{tmp_path / 'images' / 'val' / n}.jpg\n" for n in ("a", "b", "c")))
    data = tmp_path / "realVal.yaml"
    data.write_text(f"path: {tmp_path}\ntrain: images/train\nval: realVal.txt\nnames:\n  0: AS\n  1: 2S\n")

    samples = list(val_images(data, limit=2))
    assert len(samples) == 2
    image, labels = samples[0]
    assert image.shape == (100, 200, 3)
    assert labels == [Label("2S", 100, 25, 20, 20)]
    assert samples[1][1] == []                                       # an image with no label file has no corners
    assert [path.name for path, _, _ in val_samples(data)] == ["a.jpg", "b.jpg", "c.jpg"]


def test_val_images_says_where_to_get_the_dataset_when_it_is_missing(tmp_path):
    with pytest.raises(SystemExit, match="train.py --rebuild"):
        list(val_images(tmp_path / "realVal.yaml"))


def test_aspect_bucket_splits_upright_diagonal_and_sideways():
    assert aspect_bucket(Label("6H", 0, 0, 20, 30)) == "upright"       # 0.67
    assert aspect_bucket(Label("6H", 0, 0, 24, 30)) == "diagonal"      # 0.8 is the edge, still diagonal
    assert aspect_bucket(Label("6H", 0, 0, 30, 24)) == "diagonal"      # 1.25 likewise
    assert aspect_bucket(Label("6H", 0, 0, 30, 20)) == "sideways"      # 1.5


def test_read_corners_records_a_wrong_name_a_missed_corner_and_ignores_extras():
    image = np.zeros((200, 600, 3), np.uint8)
    labels = [Label("6H", 100, 100, 20, 30), Label("9S", 300, 100, 30, 20), Label("KD", 500, 100, 20, 30)]

    def detector(frame):
        assert frame is image                                  # the photo goes in unchanged
        return [Detection("6H", 0.95, 102, 98), Detection("6S", 0.7, 301, 101), Detection("BACK", 0.8, 50, 180)]

    corners = read_corners([("photos/e1_a.jpg", image, labels)], detector)
    assert [(c.label.name, c.predicted, c.conf) for c in corners] == [
        ("6H", "6H", 0.95), ("9S", "6S", 0.7), ("KD", None, None)]
    assert all(c.image == "photos/e1_a.jpg" for c in corners)
    assert wrong_name_rows(corners) == [["e1_a.jpg", "e1", "9S", "6S", "0.700", "30.0", "20.0", "1.50"]]


def corner(name, predicted, w=20.0, h=30.0):
    return Corner("e0_x.jpg", Label(name, 0, 0, w, h), predicted, None if predicted is None else 0.9)


def test_rank_swaps_count_each_pair_both_ways_and_skip_suit_only_mistakes():
    corners = [corner("6H", "9H"), corner("9S", "6C"), corner("7D", "9D"), corner("6H", "6S"),
               corner("6H", "6H"), corner("QH", None)]
    assert rank_swaps(corners) == [("6/9", 2), ("7/9", 1)]


def test_summary_gives_totals_swaps_and_wrong_name_rates_by_aspect_and_width():
    corners = [corner("6H", "9H", 20, 30), corner("6H", "6H", 20, 30),      # upright, one wrong of two found
               corner("9S", "9S", 30, 20), corner("9S", None, 30, 20),      # sideways, one found, one missed
               corner("KD", "KD", 40, 40), corner("KD", "KD", 60, 60)]      # diagonal
    text = confusion_summary(corners)
    assert "6 labelled, 5 found, 1 wrong names, 1 missed" in text
    assert "6/9  1" in text
    lines = {line.split()[0]: line.split()[1:] for line in text.splitlines() if line.strip()}
    assert lines["upright"] == ["2", "2", "1", "50.0%", "0"]               # labelled found wrong wrong% missed
    assert lines["sideways"] == ["2", "1", "0", "0.0%", "1"]
    assert lines["diagonal"] == ["2", "2", "0", "0.0%", "0"]
    assert lines["narrow"][0] == "20-20"                                    # widths 20 20 | 30 30 | 40 60
    assert lines["narrow"][1:] == ["2", "2", "1", "50.0%", "0"]
    assert lines["wide"][0] == "40-60"


def test_focus_table_gives_each_focus_card_its_counts_and_what_it_was_read_as():
    corners = [corner("AD", "AD"), corner("AD", "AH"), corner("AD", None),
               corner("9S", "6S"), corner("9S", "9C"), corner("9S", "6S"), corner("KH", "QH")]
    lines = [line.split() for line in focus_table(corners, ["AD", "9S", "4C"]).splitlines()]
    assert lines[0] == ["class", "labelled", "found", "wrong", "missed", "read", "as"]
    assert lines[1] == ["AD", "3", "2", "1", "1", "AH", "1"]
    assert lines[2] == ["9S", "3", "3", "3", "0", "6S", "2,", "9C", "1"]   # most often first
    assert lines[3] == ["4C", "0", "0", "0", "0", "-"]                      # a row even with none labelled
    assert len(lines) == 4                                                   # KH is not a focus card


def labelled_val_set(root):
    """A realVal.yaml listing two 200 x 100 photos: a.jpg with an AD and a 9S corner, b.jpg with a 9S."""
    (root / "images" / "val").mkdir(parents=True)
    (root / "labels" / "val").mkdir(parents=True)
    for name in ("a", "b"):
        cv2.imwrite(str(root / "images" / "val" / f"{name}.jpg"), np.zeros((100, 200, 3), np.uint8))
    (root / "labels" / "val" / "a.txt").write_text("0 0.25 0.5 0.1 0.2\n1 0.75 0.5 0.1 0.2\n")
    (root / "labels" / "val" / "b.txt").write_text("1 0.5 0.5 0.1 0.2\n")
    (root / "realVal.txt").write_text("".join(f"{root / 'images' / 'val' / n}.jpg\n" for n in ("a", "b")))
    data = root / "realVal.yaml"
    data.write_text(f"path: {root}\ntrain: images/train\nval: realVal.txt\nnames:\n  0: AD\n  1: 9S\n")
    return data


def test_listing_confusions_prints_the_focus_table_after_the_summary_with_a_faked_detector(tmp_path, capsys):
    data = labelled_val_set(tmp_path)
    reads = iter([[det("AD", 50, 50), det("6S", 150, 50)], [det("9S", 100, 50)]])   # a.jpg, then b.jpg
    args = Namespace(model="models/run/weights/best.pt", imgsz=640, data=str(data), limit=None,
                     csv=str(tmp_path / "wrong.csv"), focus=["9S", "AD"])
    list_confusions(args, lambda image: next(reads))
    printed = capsys.readouterr().out
    assert printed.index("rank swaps") < printed.index("class  labelled")
    rows = {line.split()[0]: line.split()[1:] for line in printed.splitlines() if line.split()[:1] in (["9S"], ["AD"])}
    assert rows["9S"] == ["2", "2", "1", "0", "6S", "1"] and rows["AD"] == ["1", "1", "0", "0", "-"]
    with open(tmp_path / "wrong.csv") as f:
        assert next(csv.reader(f)) == CONFUSION_COLUMNS                     # the CSV is unchanged


def test_the_focus_option_takes_comma_separated_card_names():
    assert focus_arg("AD,9s, back") == ["AD", "9S", "BACK"]
    with pytest.raises(argparse.ArgumentTypeError, match="ZZ"):
        focus_arg("AD,ZZ")


def test_confusions_csv_defaults_to_the_models_run_folder():
    assert default_confusions_csv("models/cards/weights/best.pt") == Path("models/cards/confusions.csv")
    assert default_confusions_csv("yolo11n.pt") == Path("confusions.csv")


def test_platt_and_isotonic_calibrate_an_underconfident_score_on_held_out_data():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.6, 0.9, 4000)
    right = (rng.uniform(size=4000) < 0.95).astype(float)   # right 95% of the time whatever the score says
    fit, test = slice(0, 2000), slice(2000, 4000)
    raw = benchmark.calibration_metrics(conf[test], right[test])
    for fitter in (benchmark.fit_platt, benchmark.fit_isotonic):
        calibrated = benchmark.calibration_metrics(fitter(conf[fit], right[fit])(conf[test]), right[test])
        assert calibrated["ECE"] < 0.03 < 0.1 < raw["ECE"]
        assert calibrated["Brier"] < raw["Brier"]


def test_fusing_reads_votes_or_sums_log_scores_and_tempering_softens_the_posterior():
    def read(label, scores):
        row = np.full(len(benchmark.CLASSES), 1e-3)
        for name, value in scores.items():
            row[benchmark.CLASSES.index(name)] = value
        return benchmark.Read(0, 0, "6H", "1", label, max(scores.values()), row)
    reads = [read("6H", {"6H": 0.6, "9H": 0.3}), read("6H", {"6H": 0.55, "9H": 0.4}),
             read("9H", {"9H": 0.95, "6H": 0.02})]
    assert benchmark.fuse(reads, "vote")[0] == "6H"
    assert benchmark.fuse(reads, "log")[0] == "9H"          # one confident read outweighs two weak ones
    full, half = benchmark.fuse(reads, "log", 1.0)[1], benchmark.fuse(reads, "log", 0.5)[1]
    assert half.max() < full.max()                          # tempered: less sure


def test_soft_nms_lowers_overlapping_boxes_instead_of_dropping_them_all():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [30, 30, 40, 40]], float)
    scores = np.array([0.9, 0.85, 0.7])
    assert benchmark.soft_nms(boxes, scores, sigma=0.5, floor=0.4) == [0, 2]   # the near copy falls below 0.4
    assert benchmark.soft_nms(boxes, scores, sigma=5.0, floor=0.4) == [0, 1, 2]   # a gentle decay keeps it
