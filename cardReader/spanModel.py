"""The cards' corner span on this table, from measured samples: robust to wrong pairs and to a tilted camera.

A sample is one frame's distance between two corner indices taken to be one card's, with where it was
measured. Its owner is the card whose two corners the tracker joined (validated: the tracker's own
association backs it), or a lone pair's key (a name showing exactly two boxes, which two copies can fake).

    model = SpanModel()
    model.add(card, 212.0, x, y, validated=True)
    estimate = model.estimate()          # SpanEstimate or None
    span, sigma = estimate.at(x, y), estimate.sigma

estimate():
  * Validated samples alone are used once there are SPAN_SAMPLES of them, so lone pairs faked by two
    copies cannot outvote the cards themselves; before that, every sample.
  * The span is their median, and sigma = 1.4826 * MAD (median absolute deviation, a standard deviation
    for normal noise), at least SIGMA_FLOOR of the median so one still card's identical samples do not make
    every other card a misfit.
  * A tilted camera shows near cards bigger. With samples from PLANE_OWNERS owners or more in as many places
    (owners within PLACE_SHARE of a span are one place), spread over at least PLANE_SPREAD spans, a plane
    span = a + b x + c y is fitted by RANSAC (random sample consensus, here exhaustive over owner triples, as
    owners are few) to each owner's median, refitted by least squares on its inliers. It is used only when
    its mean absolute residual over the owners is under PLANE_GAIN of the median's (each owner counted once),
    and never predicts outside PLANE_CLAMP of the owners' spans, so a flat table keeps the median.
"""
from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

SPAN_SAMPLES = 12      # samples before a span is trusted
SIGMA_FLOOR = 0.10     # sigma is at least this share of the span
MAD_TO_SIGMA = 1.4826  # MAD times this is the standard deviation of normal noise
PLANE_OWNERS = 3       # owners (cards or lone pairs) a plane needs
PLANE_SPREAD = 2.0     # spans the owners must lie apart, across the table, for a plane
PLANE_INLIER = 0.10    # an owner within this share of the plane's span is an inlier
PLANE_GAIN = 0.7       # the plane must leave residuals under this share of the median's
PLANE_CLAMP = (0.6, 1.6)  # the plane may predict from this share of the smallest owner span to this of the biggest
PLACE_SHARE = 0.5      # owners measured closer than this share of the span are one place (one card read two ways)
MAX_TRIPLES = 220      # owner triples tried at most (all of them for up to 12 owners)


@dataclass(frozen=True)
class SpanEstimate:
    median: float
    sigma: float
    validated: bool                                # from the tracker's own cards only
    plane: tuple[float, float, float] | None = None  # (a, b, c): span = a + b x + c y
    clamp: tuple[float, float] = (0.0, math.inf)

    def at(self, x: float, y: float) -> float:
        """The span expected at (x, y): the plane's when there is one, else the median."""
        if self.plane is None:
            return self.median
        a, b, c = self.plane
        return min(max(a + b * x + c * y, self.clamp[0]), self.clamp[1])


class SpanModel:
    def __init__(self, maxlen: int = 600):
        self.samples: deque = deque(maxlen=maxlen)  # (owner, span, x, y, validated), oldest first
        self._cache: dict = {}  # id of the owner left out (or None) -> its estimate, until the samples change

    def __len__(self) -> int:
        return len(self.samples)

    def add(self, owner, span: float, x: float, y: float, validated: bool):
        self.samples.append((owner, span, x, y, validated))
        self._cache.clear()

    def forget(self, owner):
        """Drop every sample of one owner (a card whose second corner turned out to be a pip)."""
        self.samples = deque((s for s in self.samples if s[0] is not owner), maxlen=self.samples.maxlen)
        self._cache.clear()

    def turn(self, point):
        """Move every sample's position by point(x, y) -> (x, y), as the frame turns."""
        self.samples = deque(((o, span, *point(x, y), v) for o, span, x, y, v in self.samples),
                             maxlen=self.samples.maxlen)
        self._cache.clear()

    def all_spans(self) -> list[float]:
        return [span for _, span, _, _, _ in self.samples]

    def estimate(self, exclude=None) -> SpanEstimate | None:
        """The span from every sample but `exclude`'s (see the module docstring); None before SPAN_SAMPLES.
        Kept until a sample is added, forgotten or turned, so a frame asks for it as often as it likes."""
        key = None if exclude is None else id(exclude)
        if key not in self._cache:
            self._cache[key] = self._estimate(exclude)
        return self._cache[key]

    def _estimate(self, exclude) -> SpanEstimate | None:
        pool = [s for s in self.samples if s[0] is not exclude]
        validated = [s for s in pool if s[4]]
        trusted = len(validated) >= SPAN_SAMPLES
        if trusted:
            pool = validated
        if len(pool) < SPAN_SAMPLES:
            return None
        spans = np.array([s[1] for s in pool])
        median = float(np.median(spans))
        mad = float(np.median(np.abs(spans - median)))
        floor = SIGMA_FLOOR * median
        plane = _plane(pool, median)
        if plane is None:
            return SpanEstimate(median, max(MAD_TO_SIGMA * mad, floor), trusted)
        (a, b, c), residual_mad, clamp = plane
        return SpanEstimate(median, max(MAD_TO_SIGMA * residual_mad, floor), trusted, (a, b, c), clamp)


def _plane(pool: list, median: float):
    """The RANSAC plane over the pool's owners, its samples' residual MAD and its clamp; None when it is not
    warranted (see the module docstring)."""
    owners: dict = {}
    for owner, span, x, y, _ in pool:
        owners.setdefault(id(owner) if not isinstance(owner, tuple | str) else owner, []).append((span, x, y))
    points = np.array([[np.median([s[1] for s in v]), np.median([s[2] for s in v]), np.median([s[0] for s in v])]
                       for v in owners.values()])  # x, y, span per owner
    points = _places(points, PLACE_SHARE * median)
    if len(points) < PLANE_OWNERS:
        return None
    spread = max(np.ptp(points[:, 0]), np.ptp(points[:, 1]))
    if spread < PLANE_SPREAD * median:
        return None
    triples = np.array(list(itertools.islice(itertools.combinations(range(len(points)), 3), MAX_TRIPLES)))
    design = np.concatenate([np.ones((len(triples), 3, 1)), points[triples][:, :, :2]], axis=2)
    solvable = np.abs(np.linalg.det(design)) > 1e-9 * median ** 2  # three owners in a line fit no plane
    if not solvable.any():
        return None
    fits = np.linalg.solve(design[solvable], points[triples[solvable]][:, :, 2:])[:, :, 0]  # (a, b, c) each
    predicted = fits[:, :1] + fits[:, 1:2] * points[:, 0] + fits[:, 2:3] * points[:, 1]
    inliers = np.abs(points[:, 2] - predicted) <= PLANE_INLIER * predicted
    best = inliers[int(np.argmax(inliers.sum(axis=1)))]
    if best.sum() < PLANE_OWNERS:
        return None
    fit = _solve(points[best])
    if fit is None:
        return None
    # judged per owner, each counting once: a tie among most samples cannot hide a card the plane explains
    owner_plane = np.abs(points[:, 2] - (fit[0] + fit[1] * points[:, 0] + fit[2] * points[:, 1])).mean()
    owner_median = np.abs(points[:, 2] - median).mean()
    if owner_plane >= PLANE_GAIN * owner_median:
        return None
    spans = np.array([s[1] for s in pool])
    predicted = np.array([fit[0] + fit[1] * s[2] + fit[2] * s[3] for s in pool])
    residual_mad = float(np.median(np.abs(spans - predicted)))
    clamp = (PLANE_CLAMP[0] * points[:, 2].min(), PLANE_CLAMP[1] * points[:, 2].max())
    return fit, residual_mad, clamp


def _places(points: np.ndarray, radius: float) -> np.ndarray:
    """The owners' (x, y, span) with each one within radius of an earlier one merged into it (their mean). A plane
    needs places across the table: one card measured both as a card and as a lone pair is one place, and two such
    points beside a third would fit a plane steep enough to reach PLANE_CLAMP elsewhere."""
    groups: list[list[np.ndarray]] = []
    for point in points:
        group = next((g for g in groups if math.dist(point[:2], g[0][:2]) <= radius), None)
        if group is None:
            groups.append([point])
        else:
            group.append(point)
    return np.array([np.mean(group, axis=0) for group in groups])


def _solve(points: np.ndarray) -> tuple[float, float, float] | None:
    """Least squares a + b x + c y = span through the points (x, y, span); None when they lie in a line."""
    design = np.column_stack([np.ones(len(points)), points[:, 0], points[:, 1]])
    if np.linalg.matrix_rank(design) < 3:
        return None
    (a, b, c), *_ = np.linalg.lstsq(design, points[:, 2], rcond=None)
    return float(a), float(b), float(c)
