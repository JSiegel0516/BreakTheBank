"""Which way a corner index faces, estimated from the camera image.

The detector boxes the rank glyph (K, 10, Q ...). Its suit sits just past it, on the glyph's +y side,
so an index crop is a square CROP_SCALE box lengths wide, centred on the box: rank and suit both.

    bank = TemplateBank.from_card_art("data/raw/cardArt")
    estimate = orientation(frame, detection, "template", bank)   # Orientation(angle, directed, score)

Methods, as the plan lists them:

    pca            the major axis of the ink pixels' covariance: the rank-over-suit stack is taller than wide
    moments        the same axis from the ink mask's central moments, 0.5 * atan2(2 mu11, mu20 - mu02)
    min_area_rect  the long side of the ink's minimum-area rectangle
    template       the card art's rank-and-suit index for the detected name, turned in steps (coarse then
                   fine) and matched by normalised correlation; the best turn is the angle, with direction

The first three find an axis only: the glyph could face either way (directed is False). The template's
rank above its suit tells which way it faces. Angles follow cardGeometry: radians, atan2 in image pixels,
the direction of the glyph's x axis, so an upright index is 0 and one printed upside down is pi.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .cardGeometry import index_length
from .cards import Detection
from .deck import BACK, rank_of

CROP_SCALE = 2.2          # the crop's side in index-box lengths: the rank box and its suit
TEMPLATE_CROP_SCALE = 3.2  # the template's crop: room for the turned index to slide over
RANK_SHARE = 0.56         # the rank's share of the card art's index rectangle height, measured over 36 faces
COARSE_STEP = 15          # degrees between the template's first turns, all the way round
FINE_STEPS = (-10, -5, -2.5, 0, 2.5, 5, 10)  # degrees tried around the best coarse turn
METHODS = ("pca", "moments", "min_area_rect", "template")
MIN_INK = 12              # ink pixels an estimate needs


@dataclass(frozen=True)
class Orientation:
    angle: float      # radians: the glyph's x axis (see the module docstring)
    directed: bool    # False: the glyph could face angle or angle + pi
    score: float = 0.0  # the template's correlation, 0 for the axis methods


def index_crop(frame: np.ndarray, det: Detection, scale: float = CROP_SCALE) -> np.ndarray:
    """A grey square of `scale` box lengths centred on the box; the frame's edge is repeated past it."""
    side = max(int(round(scale * index_length(det))), 8)
    x0, y0 = int(round(det.cx - side / 2)), int(round(det.cy - side / 2))
    height, width = frame.shape[:2]
    pad = max(0, -x0, -y0, x0 + side - width, y0 + side - height)
    source = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else frame
    crop = source[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop


def ink_mask(crop: np.ndarray) -> np.ndarray:
    """The index's ink: pixels well darker than the card's paper (the crop's bright 90th percentile), in
    connected pieces that do not touch the crop's edge, where the felt or a neighbouring card begins."""
    paper = float(np.percentile(crop, 90))
    ink = (crop < 0.65 * paper).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    side = crop.shape[0]
    keep = np.zeros_like(ink, dtype=bool)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        touches_edge = x == 0 or y == 0 or x + w >= side or y + h >= side
        if not touches_edge and area >= 3:
            keep |= labels == label
    return keep


def _axis(major: float) -> Orientation:
    """The glyph's x axis from the direction of its long (y) axis, folded into [0, pi)."""
    return Orientation((major - math.pi / 2) % math.pi, directed=False)


def orientation_pca(crop: np.ndarray) -> Orientation | None:
    ys, xs = np.nonzero(ink_mask(crop))
    if len(xs) < MIN_INK:
        return None
    values, vectors = np.linalg.eigh(np.cov(np.vstack([xs, ys]).astype(float)))
    major = vectors[:, int(np.argmax(values))]
    return _axis(math.atan2(major[1], major[0]))


def orientation_moments(crop: np.ndarray) -> Orientation | None:
    mask = ink_mask(crop)
    if mask.sum() < MIN_INK:
        return None
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    return _axis(0.5 * math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"]))


def orientation_min_area_rect(crop: np.ndarray) -> Orientation | None:
    ys, xs = np.nonzero(ink_mask(crop))
    if len(xs) < MIN_INK:
        return None
    (_, _), (w, h), degrees = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    long_side = math.radians(degrees) if w >= h else math.radians(degrees + 90)
    return _axis(long_side)


class TemplateBank:
    """Upright rank-and-suit index images per rank, cut from the card art (train.py --extract-art)."""

    def __init__(self, templates: dict[str, np.ndarray]):
        self.templates = templates  # rank -> grey index image, rank on top

    @classmethod
    def from_card_art(cls, art_dir: str | Path) -> TemplateBank:
        art_dir = Path(art_dir)
        rect = json.loads((art_dir / "indexRect.json").read_text())
        templates = {}
        for path in sorted(art_dir.glob("*.png")):
            label = path.stem
            if label.startswith(BACK) or rank_of(label) in templates:
                continue
            art = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            h, w = art.shape
            x1, y1 = int(rect["x"] * w), int(rect["y"] * h)
            x2, y2 = int((rect["x"] + rect["w"]) * w), int((rect["y"] + rect["h"]) * h)
            templates[rank_of(label)] = art[y1:y2, x1:x2]
        return cls(templates)

    def estimate(self, crop: np.ndarray, label: str, box_length: float) -> Orientation | None:
        """The template turn that best matches the crop: every COARSE_STEP degrees, then FINE_STEPS
        around the best. The template is sized so its rank's upright box, turned, is box_length long."""
        template = self.templates.get(rank_of(label))
        if template is None or label == BACK:
            return None
        best = max(((self._score(crop, template, box_length, degrees), degrees)
                    for degrees in range(0, 360, COARSE_STEP)), default=None)
        if best is None:
            return None
        best = max((self._score(crop, template, box_length, best[1] + step), best[1] + step) for step in FINE_STEPS)
        return Orientation(math.radians(best[1]) % (2 * math.pi), directed=True, score=best[0])

    @staticmethod
    def _score(crop: np.ndarray, template: np.ndarray, box_length: float, degrees: float) -> float:
        h, w = template.shape
        rank_h, rank_w = RANK_SHARE * h, w
        turn = math.radians(degrees)
        upright_long = max(abs(rank_w * math.cos(turn)) + abs(rank_h * math.sin(turn)),
                           abs(rank_w * math.sin(turn)) + abs(rank_h * math.cos(turn)))
        scale = box_length / upright_long
        # turned about the index's centre, clockwise on screen by `degrees`; only the index itself is
        # compared (the mask), so the felt or a neighbouring card around it does not count
        size = int(math.ceil(math.hypot(w, h) * scale)) + 2
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -degrees, scale)
        matrix[:, 2] += (size / 2 - w / 2, size / 2 - h / 2)
        turned = cv2.warpAffine(template, matrix, (size, size), borderValue=255)
        mask = cv2.warpAffine(np.full_like(template, 255), matrix, (size, size), borderValue=0)
        if turned.shape[0] >= crop.shape[0] or turned.shape[1] >= crop.shape[1]:
            return -1.0
        scores = cv2.matchTemplate(crop, turned, cv2.TM_CCOEFF_NORMED, mask=mask)
        return float(np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0).max())


def orientation(frame: np.ndarray, det: Detection, method: str, bank: TemplateBank | None = None,
                crop_scale: float = CROP_SCALE) -> Orientation | None:
    """One detection's orientation by one of METHODS; None when the crop holds too little ink, the method
    is template and there is no template for its rank, or the box is a face-down card."""
    if det.label == BACK or not any(det.box):
        return None
    crop = index_crop(frame, det, crop_scale)
    if method == "pca":
        return orientation_pca(crop)
    if method == "moments":
        return orientation_moments(crop)
    if method == "min_area_rect":
        return orientation_min_area_rect(crop)
    if method == "template":
        wide = index_crop(frame, det, TEMPLATE_CROP_SCALE)
        return None if bank is None else bank.estimate(wide, det.label, index_length(det))
    raise ValueError(f"unknown orientation method {method!r}; choose from {', '.join(METHODS)}")
