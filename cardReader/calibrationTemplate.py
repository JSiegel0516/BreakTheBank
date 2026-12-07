"""The calibration template: the active card profile's outline, laid over a reference card on the paused frame.

The page draws the template (outline, seed rectangle, diagonal, anchors) from the profile and a pose, and sends
the pose back as it is dragged. Snap fits the pose to the detector's boxes near the two anchors; Apply turns the
template into the camera perspective (cameraModel.Calibration).

    session = CalibrationSession(profile, (1920, 1080), detections, span=285.0)
    snapped = session.snap()            # moves the template onto the card's two corner boxes, when they fit
    perspective, template, quality = session.result()

Tools: locked (the template stays put, for review), editable (move, rotate and scale it) and perspective (move
the four outline corners one by one: a homography, which changes the camera transform, not the card).

Two anchors fix a similarity exactly, so a snap's own error is 0. Its independent checks are the two boxes'
size ratio, the span against the profile's span_per_index (when calibrated), and how far the snap moved the
template. The template's reprojection error is measured against the boxes found where it puts the anchors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .cameraModel import IDENTITY, Transform, compose, fit_homography, fit_similarity, invert
from .cardGeometry import CardPose, CardProfile, index_length
from .cards import Detection
from .deck import BACK

TOOLS = ("locked", "editable", "perspective")
SEARCH_SHARE = 0.25         # an anchor's search radius, as a share of the template's span
DEFAULT_SPAN_SHARE = 0.12   # the template's span as a share of the frame width when no span is measured


@dataclass(frozen=True)
class Snap:
    """A snap's outcome. pose: the fitted pose, or None when no card fits. centres: the two boxes' centres in
    anchor order. checks: size_ratio, span_ratio (None with no span_per_index) and moved_px."""
    pose: CardPose | None
    label: str | None
    centres: list[tuple[float, float]]
    checks: dict
    fits: bool
    reason: str


@dataclass(frozen=True)
class _Match:
    label: str
    boxes: tuple[Detection, Detection]

    @property
    def centres(self) -> list[tuple[float, float]]:
        return [(box.cx, box.cy) for box in self.boxes]


def default_pose(frame_size: tuple[int, int], span: float | None = None) -> CardPose:
    """An upright template in the middle of the frame, as big as the cards measured, else DEFAULT_SPAN_SHARE."""
    width, height = frame_size
    return CardPose(width / 2, height / 2, span or DEFAULT_SPAN_SHARE * width, 0.0)


def search_regions(anchors: list[tuple[float, float]], span: float) -> list[tuple[float, float, float]]:
    """(x, y, radius) around each anchor: the only places a snap looks for boxes."""
    return [(x, y, SEARCH_SHARE * span) for x, y in anchors]


def match_anchors(anchors: list[tuple[float, float]], span: float, detections: list[Detection],
                  profile: CardProfile) -> _Match | None:
    """The two boxes, one per search region, of one card name that fit the profile, or None.

    A name counts only with a box in each region; the nearest box of it in each is taken. With a calibrated
    span_per_index the boxes' distance must be within the profile's tolerance of their size times it; without
    one, the index boxes must be smaller than their distance. Among the names that fit, the most confident
    pair wins. Boxes outside the regions, such as a second card of the same name, are never used."""
    regions = search_regions(anchors, span)
    best: tuple[float, _Match] | None = None
    names = {det.label for det in detections if det.label != BACK}
    for name in sorted(names):
        picked = []
        for x, y, radius in regions:
            near = [det for det in detections if det.label == name and math.dist((det.cx, det.cy), (x, y)) <= radius]
            picked.append(min(near, key=lambda det, x=x, y=y: math.dist((det.cx, det.cy), (x, y)), default=None))
        if None in picked or picked[0] is picked[1]:
            continue
        a, b = picked
        if not _fits_profile(a, b, profile):
            continue
        confidence = min(a.conf, b.conf)
        if best is None or confidence > best[0]:
            best = (confidence, _Match(name, (a, b)))
    return best[1] if best else None


def size_ratio(a: Detection, b: Detection) -> float:
    """The smaller index box's length over the larger's: near 1 for one card's two corners."""
    lengths = sorted((index_length(a), index_length(b)))
    return lengths[0] / lengths[1] if lengths[1] > 0 else 0.0


def span_ratio(a: Detection, b: Detection, profile: CardProfile) -> float | None:
    """The boxes' distance over the span their size predicts (span_per_index), or None when not calibrated."""
    if profile.span_per_index is None:
        return None
    expected = profile.span_per_index * (index_length(a) + index_length(b)) / 2
    return math.dist((a.cx, a.cy), (b.cx, b.cy)) / expected if expected > 0 else None


def _fits_profile(a: Detection, b: Detection, profile: CardProfile) -> bool:
    ratio = span_ratio(a, b, profile)
    if ratio is not None:
        return abs(ratio - 1) <= profile.tolerance
    return max(index_length(a), index_length(b)) < math.dist((a.cx, a.cy), (b.cx, b.cy))


@dataclass
class CalibrationSession:
    """One calibration in progress, on the frame paused when it started (read.py sets `frame`).

    pose: the template (card-local -> image). corners: the outline's four image corners once Perspective mode
    moved one, else None. measured: which parts something on this table measured, drawn solid on the page
    (the seed rectangle after a snap that fits, the outline once its corners are placed), else dashed.
    registration: image -> reference when the frame was paused (cameraModel.Calibration.registration)."""
    profile: CardProfile
    frame_size: tuple[int, int]
    detections: list[Detection]
    span: float | None = None
    pose: CardPose | None = None
    corners: list[tuple[float, float]] | None = None
    tool: str = "editable"
    snapped: Snap | None = None
    measured: dict = field(default_factory=lambda: {"seeds": False, "outline": False})
    frame: np.ndarray | None = None
    registration: Transform = IDENTITY

    def __post_init__(self):
        if self.pose is None:
            self.pose = default_pose(self.frame_size, self.span)

    def move(self, pose: CardPose) -> bool:
        """Put the template at pose (editable only). Returns whether it moved."""
        if self.tool != "editable" or pose.span <= 0:
            return False
        self.pose, self.snapped = pose, None
        self.measured["seeds"] = False
        return True

    def set_corners(self, corners: list[tuple[float, float]]) -> bool:
        """Put the outline's corners (perspective only), clockwise from the template's top-left. Returns False,
        changing nothing, when they make no homography (three in a line, or folded over)."""
        if self.tool != "perspective" or len(corners) != 4:
            return False
        try:
            fit_homography(self.profile.outline, corners)
        except ValueError:
            return False
        if not _convex(corners):
            return False
        self.corners = [tuple(map(float, corner)) for corner in corners]
        self.measured["outline"] = True
        return True

    def set_tool(self, tool: str) -> bool:
        if tool not in TOOLS:
            return False
        if tool == "perspective" and self.corners is None:
            self.corners = [tuple(point) for point in self.pose.outline(self.profile)]
        self.tool = tool
        return True

    def snap(self) -> Snap:
        """Fit the template to one card's two corner boxes near its anchors (match_anchors) by weighted Umeyama,
        and move it there when they fit. Perspective corners are left as they are."""
        anchors = self.pose.seeds(self.profile)
        match = match_anchors(anchors, self.pose.span, self.detections, self.profile)
        if match is None:
            self.snapped = Snap(None, None, [], {}, False, "no card of one name at both anchors")
            return self.snapped
        a, b = match.boxes
        fitted = fit_similarity(self.profile.anchors, match.centres, weights=[a.conf, b.conf])
        pose = CardPose(fitted.tx, fitted.ty, fitted.scale, fitted.rotation)
        moved = max(math.dist(p, q) for p, q in zip(anchors, pose.seeds(self.profile), strict=True))
        checks = {"size_ratio": round(size_ratio(a, b), 3), "span_ratio": span_ratio(a, b, self.profile),
                  "moved_px": round(moved, 1)}
        fits = checks["size_ratio"] >= 1 - self.profile.tolerance
        self.snapped = Snap(pose, match.label, match.centres, checks, fits,
                            "fits" if fits else "the two boxes differ in size: two different cards?")
        if fits:
            self.pose = pose
            self.measured["seeds"] = True
        return self.snapped

    def reset(self):
        """Back to the default template: upright, mid-frame, as big as the cards measured."""
        self.pose, self.corners, self.snapped = default_pose(self.frame_size, self.span), None, None
        self.measured = {"seeds": False, "outline": False}
        if self.tool == "perspective":
            self.set_tool("perspective")

    def card_to_image(self) -> Transform:
        """Card-local -> image: the pose's similarity, or the homography through the Perspective corners."""
        if self.corners is not None and self.measured["outline"]:
            return fit_homography(self.profile.outline, self.corners)
        return self.pose.to_image()

    def quality(self) -> dict:
        """The template's error against the boxes where it puts the anchors: "rms" pixels (None when not both
        are found), "anchors" found "of" 2, the "model", and the snap's "checks"."""
        transform = self.card_to_image()
        anchors = [transform.forward(x, y) for x, y in self.profile.anchors]
        span = math.dist(*anchors)
        match = match_anchors(anchors, span, self.detections, self.profile)
        found = 2 if match else 0
        rms = None
        if match:
            errors = [math.dist(p, q) for p, q in zip(anchors, match.centres, strict=True)]
            rms = round(math.sqrt(sum(e * e for e in errors) / len(errors)), 2)
        model = "homography" if self.corners is not None and self.measured["outline"] else "similarity"
        return {"rms": rms, "anchors": found, "of": 2, "model": model,
                "checks": self.snapped.checks if self.snapped and self.snapped.pose else {}}

    def result(self) -> tuple[Transform, dict, dict]:
        """What Apply stores: the perspective (reference -> table card units), the template (in pixels of the
        paused frame), and the quality. The paused frame's pixels reach the reference through the registration,
        so the perspective is the template's inverse after the registration's inverse."""
        template = {"pose": [self.pose.x, self.pose.y, self.pose.span, self.pose.rotation],
                    "corners": [list(corner) for corner in self.corners] if self.measured["outline"] else None}
        image_to_table = invert(self.card_to_image())
        if self.registration != IDENTITY:
            image_to_table = compose(invert(self.registration), image_to_table)
        return image_to_table, template, self.quality()


def _convex(corners: list[tuple[float, float]]) -> bool:
    """Whether the four corners, in order, make a convex quadrilateral (no fold or bow tie)."""
    signs = []
    for i in range(4):
        (ax, ay), (bx, by), (cx, cy) = corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4]
        signs.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx) > 0)
    return all(signs) or not any(signs)
