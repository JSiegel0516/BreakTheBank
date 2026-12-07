"""Where a corner index will be on the next frame: a constant-velocity Kalman filter per track.

The state is x = [px, py, vx, vy], each axis filtered on its own (the axes do not couple for this model),
over the real time between frames. A card lying still keeps a velocity near 0, so it is barely smoothed
and never predicted away; a card being slid gets a velocity within a few frames, so its next box is looked
for where it is going, not where it was.

    motion = Motion(x, y, now)
    px, py = motion.predict(now)          # the predicted centre
    motion.update(x, y, now)              # a box seen: correct the state

Per axis: predict p += v dt, P = F P F' + Q with Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]] (white-noise
acceleration of spectral density q); update with gain K = P H' / (H P H' + r), H = [1, 0].

The tracker (tracker.py) uses the prediction only for a track that is clearly moving, as a second place to
look besides where the track is, and keeps its match distance as the gate. A Mahalanobis gate (D^2 =
(z - Hx)' S^-1 (z - Hx) within 3 sigmas) was tried: on the live recording, tracks that went unseen under a
hand grew gates wide enough to take other cards' boxes, so it was dropped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ACCELERATION = 5.0e6   # q, px^2/s^3: a card can start or stop a slide within a few frames
MEASUREMENT = 9.0      # r, px^2: a box centre's jitter (3 px)
MIN_UPDATES = 4           # sightings before the velocity is trusted for a prediction (two noisy boxes are not a slide)
MAX_EXTRAPOLATION = 0.2   # seconds a prediction runs on past the last sighting: an unseen card stays where it was


@dataclass
class _Axis:
    p: float
    v: float = 0.0
    pp: float = MEASUREMENT  # covariance [[pp, pv], [pv, vv]]
    pv: float = 0.0
    vv: float = 0.0

    def predicted(self, dt: float) -> tuple[float, float]:
        """Position and its variance dt seconds on, without changing the state."""
        q = ACCELERATION
        pp = self.pp + 2 * dt * self.pv + dt * dt * self.vv + q * dt ** 3 / 3
        return self.p + self.v * dt, pp

    def update(self, z: float, dt: float):
        q = ACCELERATION
        p, v = self.p + self.v * dt, self.v
        pp = self.pp + 2 * dt * self.pv + dt * dt * self.vv + q * dt ** 3 / 3
        pv = self.pv + dt * self.vv + q * dt * dt / 2
        vv = self.vv + q * dt
        s = pp + MEASUREMENT
        k_p, k_v = pp / s, pv / s
        residual = z - p
        self.p, self.v = p + k_p * residual, v + k_v * residual
        self.pp, self.pv, self.vv = (1 - k_p) * pp, (1 - k_p) * pv, vv - k_v * pv


@dataclass
class Motion:
    x: float
    y: float
    time: float
    axes: list[_Axis] = field(init=False)
    updates: int = 0

    def __post_init__(self):
        self.axes = [_Axis(self.x), _Axis(self.y)]

    @property
    def position(self) -> tuple[float, float]:
        return self.axes[0].p, self.axes[1].p

    @property
    def velocity(self) -> tuple[float, float]:
        return self.axes[0].v, self.axes[1].v

    def predict(self, now: float) -> tuple[float, float]:
        """The predicted centre at `now`. The velocity counts only after MIN_UPDATES sightings, and for at
        most MAX_EXTRAPOLATION seconds past the last one, so a still card's jitter or a card gone under a
        hand never drifts its prediction away."""
        dt = min(max(now - self.time, 0.0), MAX_EXTRAPOLATION) if self.updates >= MIN_UPDATES else 0.0
        (px, _), (py, _) = (axis.predicted(dt) for axis in self.axes)
        return px, py

    def update(self, x: float, y: float, now: float):
        dt = max(now - self.time, 0.0)
        self.axes[0].update(x, dt)
        self.axes[1].update(y, dt)
        self.time = now
        self.updates += 1

    def turn(self, point, vector):
        """Follow the frame turned: point(x, y) and vector(vx, vy) give the turned position and velocity.
        The covariance is kept (a quarter turn swaps the axes, whose variances are alike)."""
        (x, y), (vx, vy) = point(*self.position), vector(*self.velocity)
        self.axes[0].p, self.axes[1].p, self.axes[0].v, self.axes[1].v = x, y, vx, vy
