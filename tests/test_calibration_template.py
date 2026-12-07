import math
from dataclasses import replace

import pytest

from cardReader.calibrationTemplate import CalibrationSession, default_pose, match_anchors
from cardReader.cameraModel import (
    Calibration,
    Homography,
    as_matrix,
    auto_perspective,
    invert,
    refine,
    scaled,
    units_per_pixel,
)
from cardReader.cardGeometry import STANDARD_345, CardPose, Similarity
from cardReader.cards import Detection
from cardReader.spanModel import SpanEstimate

PROFILE = STANDARD_345
CARD = CardPose(500.0, 400.0, 200.0, 0.3)
FRAME = (1280, 720)


def corner_boxes(pose, label="KH", length=30.0, conf=0.9):
    """The two corner-index boxes of a card at pose."""
    return [Detection(label, conf, x, y, (x - length / 3, y - length / 2, x + length / 3, y + length / 2))
            for x, y in pose.seeds(PROFILE)]


def near(pose, dx=12.0, dy=-9.0, rotation=0.08, span=1.1):
    """A template laid roughly over pose by hand."""
    return CardPose(pose.x + dx, pose.y + dy, pose.span * span, pose.rotation + rotation)


def test_the_default_template_is_upright_mid_frame_at_the_measured_span():
    assert default_pose(FRAME, 240.0) == CardPose(640.0, 360.0, 240.0, 0.0)
    assert default_pose(FRAME).span == pytest.approx(0.12 * 1280)


def test_a_snap_fits_the_template_to_the_cards_corners_and_ignores_an_identical_card_elsewhere():
    decoy = corner_boxes(CardPose(1000.0, 300.0, 200.0, -0.4))          # another KH, outside the search circles
    session = CalibrationSession(PROFILE, FRAME, corner_boxes(CARD) + decoy, pose=near(CARD))
    snapped = session.snap()
    assert snapped.fits and snapped.label == "KH"
    assert (session.pose.x, session.pose.y, session.pose.span) == pytest.approx((CARD.x, CARD.y, CARD.span))
    assert session.pose.rotation == pytest.approx(CARD.rotation)
    assert session.measured == {"seeds": True, "outline": False}
    assert snapped.checks["size_ratio"] == 1.0 and snapped.checks["span_ratio"] is None
    assert session.quality()["rms"] == pytest.approx(0.0, abs=1e-6) and session.quality()["anchors"] == 2


def test_a_snap_needs_one_name_at_both_anchors_and_boxes_of_one_size():
    one, other = corner_boxes(CARD)
    session = CalibrationSession(PROFILE, FRAME, [one, replace(other, label="QS")], pose=near(CARD))
    assert session.snap().pose is None and "no card of one name" in session.snapped.reason
    small = corner_boxes(CARD)
    small[1] = replace(small[1], box=(small[1].cx - 3, small[1].cy - 5, small[1].cx + 3, small[1].cy + 5))
    session = CalibrationSession(PROFILE, FRAME, small, pose=near(CARD))
    template = session.pose
    assert not session.snap().fits and session.pose == template and not session.measured["seeds"]


def test_a_calibrated_span_per_index_rejects_boxes_too_far_apart_for_their_size():
    calibrated = replace(PROFILE, span_per_index=6.7)                  # 30 px boxes: a 201 px span
    assert match_anchors(CARD.seeds(PROFILE), CARD.span, corner_boxes(CARD), calibrated) is not None
    assert match_anchors(CARD.seeds(PROFILE), CARD.span, corner_boxes(CARD, length=20.0), calibrated) is None


def test_the_tools_decide_what_can_move():
    session = CalibrationSession(PROFILE, FRAME, corner_boxes(CARD))
    assert session.move(near(CARD)) and session.pose == near(CARD)
    session.set_tool("locked")
    assert not session.move(CARD) and session.pose == near(CARD)
    assert not session.set_corners(near(CARD).outline(PROFILE))      # corners only in Perspective
    assert not session.set_tool("zoom")


def test_perspective_corners_make_a_homography_measured_against_the_seed_boxes():
    session = CalibrationSession(PROFILE, FRAME, corner_boxes(CARD), pose=CARD)
    session.set_tool("perspective")
    assert session.corners == pytest.approx(CARD.outline(PROFILE)) and not session.measured["outline"]
    tilted = [(x + (8 if i in (1, 2) else -8), y) for i, (x, y) in enumerate(CARD.outline(PROFILE))]
    assert session.set_corners(tilted) and session.measured["outline"]
    quality = session.quality()
    assert quality["model"] == "homography" and quality["anchors"] == 2 and 0 < quality["rms"] < 15
    folded = [tilted[0], tilted[2], tilted[1], tilted[3]]
    assert not session.set_corners(folded) and session.corners == [tuple(c) for c in tilted]


def test_the_result_is_the_reference_to_table_map_with_the_template_to_restore():
    session = CalibrationSession(PROFILE, FRAME, corner_boxes(CARD), pose=CARD)
    perspective, template, quality = session.result()
    for (x, y), local in zip(CARD.seeds(PROFILE), PROFILE.anchors, strict=True):
        assert perspective.forward(x, y) == pytest.approx(local)
    assert template == {"pose": [CARD.x, CARD.y, CARD.span, CARD.rotation], "corners": None}
    assert quality["rms"] == pytest.approx(0.0, abs=1e-6)


def test_inverse_and_scaled_transforms_keep_their_kind():
    similarity = Similarity(2.0, 0.5, 10.0, -4.0)
    back = invert(similarity)
    assert isinstance(back, Similarity) and back.forward(*similarity.forward(3.0, 7.0)) == pytest.approx((3.0, 7.0))
    homography = Homography(((1.0, 0.1, 5.0), (0.0, 1.0, 2.0), (1e-4, 0.0, 1.0)))
    assert as_matrix(invert(invert(homography))) == pytest.approx(as_matrix(homography))
    halved = tuple(v / 2 for v in similarity.forward(1.0, 2.0))
    assert scaled(similarity, 0.5).forward(1.0, 2.0) == pytest.approx(halved)
    assert units_per_pixel(Similarity(1 / 250), 100.0, 100.0) == pytest.approx(1 / 250)


def test_auto_perspective_follows_the_span_and_its_tilt_plane():
    flat = SpanEstimate(250.0, 10.0, True)
    assert units_per_pixel(auto_perspective(flat, (640, 360)), 640, 360) == pytest.approx(1 / 250)
    tilted = SpanEstimate(285.0, 10.0, True, plane=(277.0, 18.0 / 3840, 0.0))   # 277 px left to 295 px right
    perspective = auto_perspective(tilted, (1920, 1080))
    assert perspective.forward(1920, 1080) == pytest.approx((0.0, 0.0))
    left, right = (1 / units_per_pixel(perspective, x, 1080) for x in (200, 3640))
    assert right / left == pytest.approx(tilted.at(3640, 0) / tilted.at(200, 0), rel=0.02)


def test_refining_follows_the_mode_the_lock_and_the_gate():
    validated, unvalidated = SpanEstimate(260.0, 10.0, True), SpanEstimate(260.0, 10.0, False)
    centre = (640.0, 360.0)
    calibration = Calibration(mode="auto")
    assert refine(calibration, unvalidated, centre) is None and calibration.perspective is None
    assert refine(calibration, validated, centre) == "auto"
    assert 1 / units_per_pixel(calibration.perspective, *centre) == pytest.approx(260.0)
    base = Similarity(1 / 250, 0.0, -640 / 250, -360 / 250)
    hybrid = Calibration(mode="hybrid", perspective=base, base=base)
    assert refine(hybrid, validated, centre) == "refined"                  # 4% off: within the gate
    assert 1 / units_per_pixel(hybrid.perspective, *centre) == pytest.approx(260.0) and hybrid.base == base
    assert refine(hybrid, SpanEstimate(300.0, 10.0, True), centre) == "held" and hybrid.held
    assert 1 / units_per_pixel(hybrid.perspective, *centre) == pytest.approx(260.0)
    for frozen in (Calibration(mode="manual", perspective=base, base=base),
                   Calibration(mode="hybrid", locked=True, perspective=base, base=base)):
        assert refine(frozen, validated, centre) is None and frozen.perspective == base


def test_a_calibration_round_trips_with_its_base_and_template():
    base = Similarity(1 / 250, 0.1, -2.0, -1.0)
    calibration = Calibration(perspective=base, base=base, template={"pose": [1.0, 2.0, 3.0, 0.5], "corners": None})
    again = Calibration.from_dict(calibration.to_dict())
    assert as_matrix(again.base) == pytest.approx(as_matrix(base)) and again.template == calibration.template
    assert again.calibrated and not Calibration().calibrated
    assert math.isclose(again.perspective.scale, base.scale)
