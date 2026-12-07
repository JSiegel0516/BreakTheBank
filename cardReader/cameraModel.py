"""Camera transforms, how to fit them to matched points, and the calibration they make up.

Three coordinate spaces (cardGeometry has card-local space):

    image      pixels of the frame as it arrives (after read.py's turn)
    reference  pixels of the frame as it was when calibration was applied: the tracker, the seat zones and
               every pixel threshold work here, so a nudged camera does not move the table under them
    table      the table plane in card units (seed diagonals of the card profile, which holds no physical size),
               centred on the reference card, when a perspective calibration exists

and two transforms between them, each a Similarity, Affine or Homography:

    registration  image -> reference (identity until camera motion is measured, see sceneRegistration.py)
    perspective   reference -> table (from the template on a reference card, see calibrationTemplate.py, or
                  automatically from the cards' validated spans, see refine)

    fit = choose_model(src, dst)            # the simplest model the points support (see choose_model)
    calibration = Calibration()             # uncalibrated: identity registration, no perspective
    det = calibration.to_reference_detection(det)
    x, y = calibration.to_image(x, y)

Fitting: fit_similarity is Umeyama's weighted least squares (no reflection); fit_affine is least squares; fit_homography
is the normalised direct linear transformation (DLT), or cv2.findHomography with RANSAC (random sample
consensus) for contaminated points. Each needs distinct, non-degenerate points: 2 for a similarity, 3 not in a
line for an affine, 4 with no 3 in a line for a homography; fewer raise ValueError.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from .cardGeometry import Similarity
from .cards import Detection

MODELS = ("similarity", "affine", "homography")
MIN_POINTS = {"similarity": 2, "affine": 3, "homography": 4}
MODEL_GAIN = 0.7      # a more general model is chosen only if its RMS error is under this share of the simpler one's
MODEL_GAIN_PX = 0.5   # ... and lower by at least this many pixels
SPARE_POINTS = 2      # points beyond a model's minimum before choose_model may pick it: an exact fit proves nothing
QUALITY_PX = {"good": 3.0, "check": 8.0}  # RMS reprojection error at or under these is good, else check, else poor
CALIBRATION_MODES = ("auto", "hybrid", "manual")
REFINE_LIMIT = 0.10   # hybrid: how far the measured span may differ from the manual base's before refining is held


@dataclass(frozen=True)
class Affine:
    """q = A p + t, as a 2x3 matrix [A | t]."""
    matrix: tuple[tuple[float, float, float], tuple[float, float, float]]

    def forward(self, x: float, y: float) -> tuple[float, float]:
        (a, b, tx), (c, d, ty) = self.matrix
        return a * x + b * y + tx, c * x + d * y + ty

    def inverse(self, x: float, y: float) -> tuple[float, float]:
        inverse = np.linalg.inv(as_matrix(self))
        return _apply(inverse, x, y)


@dataclass(frozen=True)
class Homography:
    """lambda [x', y', 1]' = H [x, y, 1]', H a 3x3 matrix."""
    matrix: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]

    def forward(self, x: float, y: float) -> tuple[float, float]:
        return _apply(np.array(self.matrix), x, y)

    def inverse(self, x: float, y: float) -> tuple[float, float]:
        return _apply(np.linalg.inv(np.array(self.matrix)), x, y)


Transform = Similarity | Affine | Homography
IDENTITY = Similarity()


def as_matrix(transform: Transform) -> np.ndarray:
    """The transform as a 3x3 matrix acting on [x, y, 1]."""
    if isinstance(transform, Homography):
        return np.array(transform.matrix, float)
    if isinstance(transform, Affine):
        return np.vstack([np.array(transform.matrix, float), [0.0, 0.0, 1.0]])
    c, s = math.cos(transform.rotation), math.sin(transform.rotation)
    k = transform.scale
    return np.array([[k * c, -k * s, transform.tx], [k * s, k * c, transform.ty], [0.0, 0.0, 1.0]])


def invert(transform: Transform) -> Transform:
    """The inverse transform, of the same kind."""
    if isinstance(transform, Similarity):
        scale, rotation = 1 / transform.scale, -transform.rotation
        c, s = math.cos(rotation), math.sin(rotation)
        tx, ty = transform.tx, transform.ty
        return Similarity(scale, rotation, -scale * (c * tx - s * ty), -scale * (s * tx + c * ty))
    return _of_kind(transform, np.linalg.inv(as_matrix(transform)))


def scaled(transform: Transform, factor: float) -> Transform:
    """The transform followed by a uniform scale about the origin, of the same kind."""
    matrix = as_matrix(transform)
    matrix[:2] *= factor
    return _of_kind(transform, matrix)


def units_per_pixel(transform: Transform, x: float, y: float) -> float:
    """The transform's local scale at (x, y): the mean length one pixel along x and along y maps to."""
    origin = np.array(transform.forward(x, y))
    along_x = np.linalg.norm(np.array(transform.forward(x + 1, y)) - origin)
    along_y = np.linalg.norm(np.array(transform.forward(x, y + 1)) - origin)
    return float((along_x + along_y) / 2)


def model_of(transform: Transform) -> str:
    return "homography" if isinstance(transform, Homography) else "affine" if isinstance(transform, Affine) \
        else "similarity"


def compose(first: Transform, then: Transform) -> Homography:
    """`then` after `first`, as one matrix."""
    matrix = as_matrix(then) @ as_matrix(first)
    return Homography(tuple(tuple(float(v) for v in row) for row in matrix / matrix[2, 2]))


def fit_similarity(src, dst, weights=None) -> Similarity:
    """The similarity minimising sum(w_i ||s R p_i + t - q_i||^2) (Umeyama, 1991), reflection excluded."""
    p, q, w = _points(src, dst, weights, "similarity")
    mean_p, mean_q = w @ p, w @ q
    pc, qc = p - mean_p, q - mean_q
    covariance = (qc * w[:, None]).T @ pc
    u, d, vt = np.linalg.svd(covariance)
    sign = np.diag([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    rotation = u @ sign @ vt
    variance = float(np.sum(w * np.sum(pc ** 2, axis=1)))
    if variance <= 0:
        raise ValueError("the points coincide: no scale or rotation can be fitted")
    scale = float(np.trace(np.diag(d) @ sign)) / variance
    t = mean_q - scale * rotation @ mean_p
    return Similarity(scale, math.atan2(rotation[1, 0], rotation[0, 0]), float(t[0]), float(t[1]))


def fit_affine(src, dst, weights=None) -> Affine:
    """The affine minimising the weighted squared error; needs 3 points not in a line."""
    p, q, w = _points(src, dst, weights, "affine")
    design = np.column_stack([p, np.ones(len(p))])
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("the points lie in a line: an affine needs 3 not in a line")
    root = np.sqrt(w)[:, None]
    solution, *_ = np.linalg.lstsq(design * root, q * root, rcond=None)
    return Affine(tuple(tuple(float(v) for v in row) for row in solution.T))


def fit_homography(src, dst, ransac_px: float | None = None) -> Homography:
    """The homography by normalised DLT; with ransac_px, cv2.findHomography's RANSAC at that inlier threshold."""
    p, q, _ = _points(src, dst, None, "homography")
    if ransac_px is not None:
        matrix, _ = cv2.findHomography(p, q, cv2.RANSAC, ransac_px)
        if matrix is None:
            raise ValueError("RANSAC found no homography")
    else:
        matrix = _dlt(p, q)
    return Homography(tuple(tuple(float(v) for v in row) for row in matrix / matrix[2, 2]))


def residuals(transform: Transform, src, dst) -> np.ndarray:
    """Pixels between each mapped source point and its destination."""
    mapped = np.array([transform.forward(x, y) for x, y in np.asarray(src, float)])
    return np.linalg.norm(mapped - np.asarray(dst, float), axis=1)


@dataclass(frozen=True)
class Fit:
    model: str
    transform: Transform
    rms: float          # pixels, root mean square reprojection error
    worst: float        # pixels
    points: int


def fit_model(model: str, src, dst, weights=None) -> Fit:
    if model == "similarity":
        transform = fit_similarity(src, dst, weights)
    elif model == "affine":
        transform = fit_affine(src, dst, weights)
    else:
        transform = fit_homography(src, dst)
    errors = residuals(transform, src, dst)
    return Fit(model, transform, float(np.sqrt(np.mean(errors ** 2))), float(errors.max()), len(errors))


def choose_model(src, dst, weights=None, allowed: tuple[str, ...] = MODELS) -> Fit:
    """The simplest allowed model the points support: a more general one is taken only with SPARE_POINTS points
    beyond its minimum (an exact fit through its minimum proves nothing) and when its RMS error is under
    MODEL_GAIN of the simpler one's and MODEL_GAIN_PX lower. Raises ValueError when no model can be fitted."""
    count = len(np.asarray(src))
    best: Fit | None = None
    for model in allowed:
        if count < MIN_POINTS[model] + (SPARE_POINTS if best is not None else 0):
            continue
        try:
            fit = fit_model(model, src, dst, weights)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or (fit.rms < MODEL_GAIN * best.rms and best.rms - fit.rms >= MODEL_GAIN_PX):
            best = fit
    if best is None:
        raise ValueError(f"{count} points fit none of {', '.join(allowed)}")
    return best


def quality_word(rms_px: float) -> str:
    """good, check or poor, from QUALITY_PX (documented in docs/reading.md)."""
    return "good" if rms_px <= QUALITY_PX["good"] else "check" if rms_px <= QUALITY_PX["check"] else "poor"


@dataclass
class Calibration:
    """The camera layers of a session (card geometry stays in cardProfiles.yaml, named here).

    mode: auto, hybrid or manual (CALIBRATION_MODES). locked: no automatic change. registration: image -> reference.
    perspective: reference -> table card units, or None. base: the manual perspective hybrid refines from,
    or None. template: the template's pose ([x, y, span, rotation]) and Perspective corners when applied.
    quality: the applied template's measured error (see calibrationTemplate.CalibrationSession.quality).
    held: hybrid refinement was refused by its gate (REFINE_LIMIT). last_good: the last applied state, as
    to_dict gives it, for recovery."""
    mode: str = "hybrid"
    locked: bool = False
    card_profile: str = ""
    reference_size: tuple[int, int] | None = None
    registration: Transform = IDENTITY
    perspective: Transform | None = None
    base: Transform | None = None
    template: dict | None = None
    quality: dict = field(default_factory=dict)
    held: bool = False
    last_good: dict | None = None

    @property
    def registered(self) -> bool:
        """Whether frames are mapped at all: false while the registration is the identity."""
        return self.registration != IDENTITY

    def to_reference(self, x: float, y: float) -> tuple[float, float]:
        return self.registration.forward(x, y)

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        return self.registration.inverse(x, y)

    def to_reference_detection(self, det: Detection) -> Detection:
        """The detection in the reference view: its centre mapped, its box the upright bounds of its mapped corners."""
        if not self.registered:
            return det
        x1, y1, x2, y2 = det.box
        corners = [self.to_reference(x, y) for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        cx, cy = self.to_reference(det.cx, det.cy)
        box = (min(xs), min(ys), max(xs), max(ys)) if any(det.box) else det.box
        return replace(det, cx=cx, cy=cy, box=box)

    @property
    def calibrated(self) -> bool:
        return self.perspective is not None

    def to_dict(self) -> dict:
        return {"mode": self.mode, "locked": self.locked, "card_profile": self.card_profile,
                "reference_size": list(self.reference_size) if self.reference_size else None,
                "perspective": transform_to_dict(self.perspective), "base": transform_to_dict(self.base),
                "template": self.template, "quality": self.quality}

    @classmethod
    def from_dict(cls, data: dict) -> Calibration:
        size = data.get("reference_size")
        return cls(mode=data.get("mode", "hybrid"), locked=bool(data.get("locked", False)),
                   card_profile=data.get("card_profile", ""), reference_size=tuple(size) if size else None,
                   perspective=transform_from_dict(data.get("perspective")), base=transform_from_dict(data.get("base")),
                   template=data.get("template"), quality=dict(data.get("quality", {})))


def refine(calibration: Calibration, estimate, centre: tuple[float, float]) -> str | None:
    """Update the perspective from the cards' span on the table (a spanModel.SpanEstimate), by mode.

    Only validated spans (from the tracker's own cards, never unvalidated same-name pairs) count, and a locked
    or manual calibration never changes. auto, or hybrid with no manual base: the perspective becomes
    auto_perspective. hybrid with a manual base: the base is rescaled to the span measured at `centre` when
    that is within REFINE_LIMIT of the base's, else the calibration is held (unchanged, `held` set).
    Returns "auto", "refined", "held", or None when nothing was done."""
    if calibration.locked or calibration.mode == "manual" or estimate is None or not estimate.validated:
        return None
    if calibration.mode == "auto" or calibration.base is None:
        calibration.perspective, calibration.held = auto_perspective(estimate, centre), False
        return "auto"
    expected = 1 / units_per_pixel(calibration.base, *centre)
    ratio = estimate.at(*centre) / expected
    if abs(ratio - 1) > REFINE_LIMIT:
        calibration.held = True
        return "held"
    calibration.perspective, calibration.held = scaled(calibration.base, 1 / ratio), False
    return "refined"


def auto_perspective(estimate, centre: tuple[float, float]) -> Transform:
    """Reference -> table from the measured span alone, centred on `centre`, where 1 table unit is the span there.

    With the span model's tilt plane (span = a + b x + c y) it is the homography q = k (p - centre) / w,
    w = 1 + g . (p - centre). Its linear scale is k / w^1.5 (the Jacobian's determinant is k^2 / w^3), so
    span(p) = w^1.5 / k: k = 1 / span(centre) and, to first order, g = (2/3) (b, c) / span(centre). Without a
    plane it is a similarity of scale 1 / median. Rotation is unknown, so the table axes follow the image's."""
    cx, cy = centre
    if estimate.plane is None:
        k = 1 / estimate.median
        return Similarity(k, 0.0, -k * cx, -k * cy)
    _, b, c = estimate.plane
    span = estimate.at(cx, cy)
    k, g1, g2 = 1 / span, 2 * b / (3 * span), 2 * c / (3 * span)
    return Homography(((k, 0.0, -k * cx), (0.0, k, -k * cy), (g1, g2, 1 - g1 * cx - g2 * cy)))


def transform_to_dict(transform: Transform | None) -> dict | None:
    if transform is None:
        return None
    return {"model": model_of(transform), "matrix": as_matrix(transform).tolist()}


def transform_from_dict(data: dict | None) -> Transform | None:
    if not data:
        return None
    matrix = np.array(data["matrix"], float)
    if data["model"] == "homography":
        return Homography(tuple(tuple(float(v) for v in row) for row in matrix))
    if data["model"] == "affine":
        return Affine(tuple(tuple(float(v) for v in row) for row in matrix[:2]))
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    return Similarity(scale, math.atan2(matrix[1, 0], matrix[0, 0]), float(matrix[0, 2]), float(matrix[1, 2]))


def save_camera_profile(path: str | Path, name: str, calibration: Calibration, measured_span: float | None):
    """Store a named camera and table profile in a JSON file (data/cameras.json), keeping the others.
    measured_span: the corner span on the table when saved, for incompatibility checks on load."""
    path = Path(path)
    profiles = json.loads(path.read_text()) if path.exists() else {}
    profiles[name] = {**calibration.to_dict(), "measured_span": measured_span}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profiles, indent=2))


def load_camera_profile(path: str | Path, name: str) -> tuple[Calibration, float | None]:
    """A saved profile and its saved corner span. Raises ValueError when there is no such profile."""
    path = Path(path)
    profiles = json.loads(path.read_text()) if path.exists() else {}
    if name not in profiles:
        raise ValueError(f"no camera profile {name!r}; saved: {', '.join(sorted(profiles)) or 'none'}")
    data = profiles[name]
    return Calibration.from_dict(data), data.get("measured_span")


def incompatibilities(calibration: Calibration, frame_size: tuple[int, int], saved_span: float | None,
                      measured_span: float | None, tolerance: float = 0.15) -> list[str]:
    """Why a loaded profile may not fit this camera: another frame size, or cards a different size on the table
    (the camera moved closer or farther) by more than tolerance. Empty when nothing contradicts it."""
    problems = []
    if calibration.reference_size and tuple(calibration.reference_size) != tuple(frame_size):
        problems.append(f"saved for {calibration.reference_size[0]}x{calibration.reference_size[1]} frames, "
                        f"now {frame_size[0]}x{frame_size[1]}")
    if saved_span and measured_span and abs(measured_span - saved_span) > tolerance * saved_span:
        problems.append(f"cards measure {measured_span:.0f} px corner to corner, {saved_span:.0f} px when saved")
    return problems


def _points(src, dst, weights, model: str):
    p, q = np.asarray(src, float), np.asarray(dst, float)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("expected two equal lists of (x, y) points")
    if len(p) < MIN_POINTS[model]:
        raise ValueError(f"a {model} needs {MIN_POINTS[model]} points, got {len(p)}")
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be 0 or more, and not all 0")
    return p, q, w / w.sum()


def _dlt(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Normalised direct linear transformation (Hartley): each point set moved to its centroid and scaled to a
    mean distance of sqrt(2), H solved by SVD, then denormalised. Raises ValueError for a degenerate set."""
    tp, tq = _normaliser(p), _normaliser(q)
    hp = (tp @ np.column_stack([p, np.ones(len(p))]).T).T
    hq = (tq @ np.column_stack([q, np.ones(len(q))]).T).T
    rows = []
    for (x, y, _), (u, v, _) in zip(hp, hq, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, singular, vt = np.linalg.svd(np.array(rows))
    singular = np.pad(singular, (0, 9 - len(singular)))   # four points give 8 rows: the 9th value is 0
    if singular[-2] < 1e-9 * singular[0]:
        raise ValueError("the points are degenerate (three or more in a line): no unique homography")
    h = vt[-1].reshape(3, 3)
    return np.linalg.inv(tq) @ h @ tp


def _normaliser(points: np.ndarray) -> np.ndarray:
    centre = points.mean(axis=0)
    spread = np.mean(np.linalg.norm(points - centre, axis=1))
    if spread == 0:
        raise ValueError("the points coincide")
    k = math.sqrt(2) / spread
    return np.array([[k, 0, -k * centre[0]], [0, k, -k * centre[1]], [0, 0, 1]])


def _of_kind(transform: Transform, matrix: np.ndarray) -> Transform:
    """matrix as a transform of the same kind as `transform`."""
    if isinstance(transform, Homography):
        return Homography(tuple(tuple(float(v) for v in row) for row in matrix / matrix[2, 2]))
    if isinstance(transform, Affine):
        return Affine(tuple(tuple(float(v) for v in row) for row in matrix[:2]))
    return transform_from_dict({"model": "similarity", "matrix": matrix.tolist()})


def _apply(matrix: np.ndarray, x: float, y: float) -> tuple[float, float]:
    u, v, w = matrix @ np.array([x, y, 1.0])
    return float(u / w), float(v / w)
