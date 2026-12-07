"""Camera motion compensation: where each frame lies against the reference view, from the table's own texture.

The reference view is the session's keyframe: the first frame with enough table texture. Each frame, the
keyframe's corner features (Shi-Tomasi, with the card boxes masked out) are followed into it by Lucas-Kanade
optical flow, starting from where the last estimate puts them (the short-term prediction), and checked by
flowing back (forward-backward error). Measuring against the keyframe on every frame, not frame to frame,
means small errors never add up into drift. When too few features survive (a large bump), ORB features matched
against the keyframe give a rough position, and the flow is run again from there (ORB's matches cluster on
print and chips, so they would cover too little of the table to pass the guards on their own). A RANSAC
homography separates the table from what moved on it (hands, cards); the model is then chosen by evidence on
its inliers (cameraModel.choose_model).

    motion = SceneRegistration()
    registration = motion.update(frame, detections)   # image -> reference, a cameraModel transform

Guards, so a bad estimate never moves the table under the cards:

    MIN_INLIERS, MIN_INLIER_RATIO, MIN_COVERAGE   below any of them the estimate is held: the last good one
                                                  stays, and state is "held" (amber on the page) until it recovers
    MAX_STEP        a frame corner moving more than this share of the width in one frame is a jump: it is taken
                    only once CONFIRM_FRAMES estimates in a row agree on it (a real bump stays, a glitch does not)
    DEADBAND_PX     smaller changes are ignored, so a still camera keeps exactly the same registration
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .cameraModel import IDENTITY, Homography, Transform, choose_model, invert

WORK_WIDTH = 960          # frames are measured at this width: features and flow are cheaper, and steadier
MAX_FEATURES = 400
FEATURE_QUALITY = 0.01
FEATURE_SPACING = 12      # work pixels between features
MIN_KEYFRAME_FEATURES = 40
BOX_MARGIN = 0.5          # a card box is masked out of the keyframe grown by this share of its size
FLOW_WINDOW = (21, 21)
FLOW_LEVELS = 3
FB_PX = 1.0               # work pixels a feature may miss its start by when flowed back
RANSAC_PX = 2.0           # work pixels from the homography for an inlier
ORB_FEATURES = 1500
MIN_INLIERS = 30
MIN_INLIER_RATIO = 0.3
MIN_COVERAGE = 0.25       # share of a 4x4 grid over the reference that inliers must reach
GRID = 4
MAX_STEP = 0.05
CONFIRM_FRAMES = 3
CONFIRM_PX = 3.0          # full pixels within which successive jump estimates agree
DEADBAND_PX = 0.3         # full pixels


@dataclass
class MotionStats:
    """The last update: state ("off" before a keyframe, "tracking", "held"), the method ("flow" or "orb"), inliers,
    their ratio and grid coverage, the chosen model, the RMS residual in full pixels, and milliseconds taken."""
    state: str = "off"
    method: str = ""
    inliers: int = 0
    ratio: float = 0.0
    coverage: float = 0.0
    model: str = ""
    rms: float = 0.0
    ms: float = 0.0
    held_frames: int = 0


@dataclass
class SceneRegistration:
    registration: Transform = IDENTITY
    stats: MotionStats = field(default_factory=MotionStats)
    _scale: float = 1.0                       # full pixels per work pixel
    _size: tuple[int, int] = (0, 0)           # the full frame's width and height
    _keyframe: np.ndarray | None = None
    _points: np.ndarray | None = None         # keyframe features, work pixels, float32 (N, 1, 2)
    _orb: tuple | None = None                 # the keyframe's ORB keypoints and descriptors
    _pending: list[Transform] = field(default_factory=list)

    def reset(self):
        """Forget the keyframe: the next frame with enough texture becomes the reference."""
        self.registration, self.stats = IDENTITY, MotionStats()
        self._keyframe = self._points = self._orb = None
        self._pending = []

    def update(self, frame: np.ndarray, boxes=()) -> Transform:
        """The registration (image -> reference) for this frame. boxes: detections whose boxes are masked out of
        the keyframe. A new frame size starts again from a new keyframe."""
        start = time.perf_counter()
        grey, scale = _work_image(frame)
        size = (frame.shape[1], frame.shape[0])
        if self._keyframe is None or size != self._size:
            self.reset()
            self._set_keyframe(grey, scale, size, boxes)
        else:
            self._measure(grey)
        self.stats.ms = 1000 * (time.perf_counter() - start)
        return self.registration

    def _set_keyframe(self, grey: np.ndarray, scale: float, size: tuple[int, int], boxes):
        mask = np.full(grey.shape, 255, np.uint8)
        for det in boxes:
            x1, y1, x2, y2 = (v / scale for v in det.box)
            grow_x, grow_y = BOX_MARGIN * (x2 - x1), BOX_MARGIN * (y2 - y1)
            cv2.rectangle(mask, (int(x1 - grow_x), int(y1 - grow_y)), (int(x2 + grow_x), int(y2 + grow_y)), 0, -1)
        points = cv2.goodFeaturesToTrack(grey, MAX_FEATURES, FEATURE_QUALITY, FEATURE_SPACING, mask=mask)
        if points is None or len(points) < MIN_KEYFRAME_FEATURES:
            return                                    # a blank or featureless frame: stay off, try the next
        self._keyframe, self._points, self._scale, self._size = grey, points.astype(np.float32), scale, size
        self._orb = cv2.ORB_create(ORB_FEATURES).detectAndCompute(grey, mask)
        self.stats = MotionStats(state="tracking", method="keyframe", inliers=len(points), ratio=1.0,
                                 coverage=self._coverage(points.reshape(-1, 2)))

    def _measure(self, grey: np.ndarray):
        current, reference = self._flow(grey, self.registration)
        method = "flow"
        if len(reference) < MIN_INLIERS:
            rough = self._orb_estimate(grey)
            if rough is not None:
                current, reference = self._flow(grey, rough)
                method = "orb"
        estimate = self._fit(current, reference, method)
        if estimate is None:
            self._hold()
            return
        step = self._step(estimate)
        if step > MAX_STEP * self._size[0]:
            self._pending = [p for p in self._pending if self._distance(p, estimate) <= CONFIRM_PX] + [estimate]
            if len(self._pending) < CONFIRM_FRAMES:
                self._hold()
                return
        self._pending = []
        if step >= DEADBAND_PX:
            self.registration = estimate
        self.stats.state, self.stats.held_frames = "tracking", 0

    def _flow(self, grey: np.ndarray, registration: Transform):
        """Keyframe features followed into this frame from where `registration` puts them, kept when they flow
        back to within FB_PX of their start. Returns (current, reference) work points."""
        inverse = invert(registration)
        k = self._scale
        start = self._points.reshape(-1, 2)
        guess = np.array([inverse.forward(x * k, y * k) for x, y in start], np.float32) / k
        params = {"winSize": FLOW_WINDOW, "maxLevel": FLOW_LEVELS}
        moved, found, _ = cv2.calcOpticalFlowPyrLK(self._keyframe, grey, self._points, guess.reshape(-1, 1, 2).copy(),
                                                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **params)
        back, found_back, _ = cv2.calcOpticalFlowPyrLK(grey, self._keyframe, moved, self._points.copy(),
                                                       flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **params)
        error = np.linalg.norm(back.reshape(-1, 2) - start, axis=1)
        keep = (found.ravel() == 1) & (found_back.ravel() == 1) & (error < FB_PX)
        return moved.reshape(-1, 2)[keep], start[keep]

    def _orb_estimate(self, grey: np.ndarray) -> Homography | None:
        """A rough registration from ORB features matched against the keyframe's, in full pixels, or None."""
        keypoints, descriptors = cv2.ORB_create(ORB_FEATURES).detectAndCompute(grey, None)
        key_points, key_descriptors = self._orb
        if descriptors is None or key_descriptors is None:
            return None
        matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(descriptors, key_descriptors)
        if len(matches) < MIN_INLIERS:
            return None
        current = np.array([keypoints[m.queryIdx].pt for m in matches], np.float32)
        reference = np.array([key_points[m.trainIdx].pt for m in matches], np.float32)
        matrix, inliers = cv2.findHomography(current, reference, cv2.RANSAC, RANSAC_PX)
        if matrix is None or inliers.sum() < MIN_INLIERS:
            return None
        to_work = np.diag([1 / self._scale, 1 / self._scale, 1.0])
        full = np.linalg.inv(to_work) @ matrix @ to_work
        return Homography(tuple(tuple(float(v) for v in row) for row in full / full[2, 2]))

    def _fit(self, current: np.ndarray, reference: np.ndarray, method: str) -> Transform | None:
        """The model chosen by evidence on the RANSAC homography's inliers, in full pixels, when the guards pass."""
        self.stats.method = method
        if len(current) < MIN_INLIERS:
            self.stats.inliers, self.stats.ratio, self.stats.coverage = len(current), 0.0, 0.0
            return None
        _, inlier_mask = cv2.findHomography(current, reference, cv2.RANSAC, RANSAC_PX)
        if inlier_mask is None:
            return None
        inliers = inlier_mask.ravel().astype(bool)
        count, ratio = int(inliers.sum()), float(inliers.mean())
        coverage = self._coverage(reference[inliers])
        self.stats.inliers, self.stats.ratio, self.stats.coverage = count, round(ratio, 3), round(coverage, 3)
        if count < MIN_INLIERS or ratio < MIN_INLIER_RATIO or coverage < MIN_COVERAGE:
            return None
        k = self._scale
        fit = choose_model(current[inliers] * k, reference[inliers] * k)
        self.stats.model, self.stats.rms = fit.model, round(fit.rms, 2)
        return fit.transform

    def _coverage(self, points: np.ndarray) -> float:
        """The share of a GRID x GRID grid over the keyframe holding at least one of the points."""
        if not len(points):
            return 0.0
        height, width = (self._keyframe.shape if self._keyframe is not None else
                         (self._size[1] / self._scale, self._size[0] / self._scale))
        cells = {(min(int(x * GRID / width), GRID - 1), min(int(y * GRID / height), GRID - 1)) for x, y in points}
        return len(cells) / GRID ** 2

    def _corners(self) -> list[tuple[float, float]]:
        width, height = self._size
        return [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]

    def _distance(self, a: Transform, b: Transform) -> float:
        """The most a frame corner lands apart under a and b, in full pixels."""
        return max(float(np.hypot(*np.subtract(a.forward(x, y), b.forward(x, y)))) for x, y in self._corners())

    def _step(self, estimate: Transform) -> float:
        return self._distance(estimate, self.registration)

    def _hold(self):
        self.stats.state = "held"
        self.stats.held_frames += 1


def _work_image(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """The frame in grey at WORK_WIDTH (never enlarged), and full pixels per work pixel."""
    grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = max(grey.shape[1] / WORK_WIDTH, 1.0)
    if scale > 1.0:
        grey = cv2.resize(grey, (round(grey.shape[1] / scale), round(grey.shape[0] / scale)),
                          interpolation=cv2.INTER_AREA)
    return grey, scale
