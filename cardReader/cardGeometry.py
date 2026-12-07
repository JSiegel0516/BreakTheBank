"""Card geometry: deck profiles, coordinate spaces, and cards rebuilt from their corner indices.

A seed is one corner index (rank above suit) the detector boxes. A two-index card has two, at
the top-left and bottom-right of the card, and the line between their centres is the seed
diagonal. Everything in a profile is measured in seed diagonals, so it holds at any camera height.

    profile = load_profile("cardProfiles.yaml", "team_deck")
    poses = poses_from_two_seeds((x1, y1), (x2, y2), profile)   # the card, and its mirror image
    seeds = predict_opposite_seed((x, y), profile, span, angle, directed=True)

Coordinate spaces:

    image       pixels of the turned camera frame: boxes, tracks, cards, seat zones
    table       the table plane. The identity of image space until camera calibration (Phase 05) gives
                a transform; anything converting goes through a Transform, so it can be swapped
    card-local  one card, centred on its centre, x along its short side and y along its long side, in
                seed diagonals; CardPose.to_image() maps it into the image

Angles are radians, measured as atan2(dy, dx) in image pixels: y points down, so a positive angle
turns clockwise on screen. A card's rotation is the direction of its card-local x axis. A seed's angle
is the direction its index glyph's x axis points: the card's rotation at the top-left index, and half
a turn more at the bottom-right one, which is printed upside down. So from either seed, with a directed
angle, the opposite seed lies at p + R(angle) (w, h) span.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import yaml

from .cards import Detection
from .deck import BACK

PROFILE_FIELDS = ("seed_width", "seed_height", "card_width", "card_height", "span_per_index", "tolerance",
                  "locked", "note")


@dataclass(frozen=True)
class CardProfile:
    """One deck's geometry, in seed diagonals (the distance between its two seed centres).

    seed_width, seed_height: the seed rectangle's sides (0.6 and 0.8 for 3:4:5); their hypotenuse is 1.
    card_width, card_height: the card's outer edge, centred on the same point as the seed rectangle.
    span_per_index: the seed diagonal in the detector's index-box lengths (the box's longer side), or None
    when not calibrated for this deck: the box size then only bounds a span from above (see tracker.py).
    tolerance: the share by which a measured distance may differ from the profile's and still fit.
    locked: calibrate.py overwrites it only with --unlock."""
    name: str
    seed_width: float
    seed_height: float
    card_width: float
    card_height: float
    span_per_index: float | None = None
    tolerance: float = 0.35
    locked: bool = False
    note: str = ""

    @property
    def seed_angle(self) -> float:
        """The seed diagonal's angle from the card's x axis: atan2(height, width), 53.13 degrees for 3:4:5."""
        return math.atan2(self.seed_height, self.seed_width)

    @property
    def anchors(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Card-local centres of the top-left and bottom-right seeds."""
        w, h = self.seed_width / 2, self.seed_height / 2
        return (-w, -h), (w, h)

    @property
    def outline(self) -> list[tuple[float, float]]:
        """Card-local corners of the card's outer edge, clockwise from the top-left."""
        w, h = self.card_width / 2, self.card_height / 2
        return [(-w, -h), (w, -h), (w, h), (-w, h)]

    def problems(self) -> list[str]:
        """What is wrong with the profile's values, as readable lines; empty when it is valid."""
        found = []
        for name in ("seed_width", "seed_height", "card_width", "card_height"):
            if not _is_number(getattr(self, name)) or getattr(self, name) <= 0:
                found.append(f"{name} must be a number above 0")
        if not found:
            if abs(math.hypot(self.seed_width, self.seed_height) - 1) > 0.01:
                found.append("seed_width and seed_height must have a hypotenuse of 1 (they are in seed diagonals)")
            if self.card_width < self.seed_width or self.card_height < self.seed_height:
                found.append("the card must be at least as big as its seed rectangle")
        if self.span_per_index is not None and (not _is_number(self.span_per_index) or self.span_per_index <= 1):
            found.append("span_per_index must be null or a number above 1")
        if not _is_number(self.tolerance) or not 0 < self.tolerance < 1:
            found.append("tolerance must be a number above 0 and below 1")
        if not isinstance(self.locked, bool):
            found.append("locked must be true or false")
        return found


STANDARD_345 = CardProfile("standard_345", 0.6, 0.8, 0.7592, 1.1318, None, 0.35, True,
                           "the plan's default 3:4:5 seed rectangle, not calibrated")  # code default, for tests


def load_profiles(path: str | Path) -> dict[str, CardProfile]:
    """Every profile in a profiles file, by name. Raises ValueError naming each bad profile and value."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected profile names, each with its values")
    profiles, problems = {}, []
    for name, values in data.items():
        if not isinstance(values, dict):
            problems.append(f"{name}: expected its values, such as seed_width: 0.6")
            continue
        unknown = set(values) - set(PROFILE_FIELDS)
        missing = {"seed_width", "seed_height", "card_width", "card_height"} - set(values)
        if unknown or missing:
            problems += [f"{name}: unknown value {key!r}" for key in sorted(unknown)]
            problems += [f"{name}: missing {key}" for key in sorted(missing)]
            continue
        profile = CardProfile(str(name), **values)
        problems += [f"{name}: {problem}" for problem in profile.problems()]
        profiles[str(name)] = profile
    if problems:
        raise ValueError(f"{path}:\n" + "\n".join(f"  {problem}" for problem in problems))
    return profiles


def load_profile(path: str | Path, name: str) -> CardProfile:
    """The profile called name. Raises ValueError when the file is bad or has no such profile."""
    profiles = load_profiles(path)
    if name not in profiles:
        raise ValueError(f"{path} has no profile {name!r}; it has {', '.join(sorted(profiles)) or 'none'}")
    return profiles[name]


def save_profiles(path: str | Path, profiles: dict[str, CardProfile]):
    """Write profiles to a profiles file, replacing it, in the order given."""
    data = {}
    for name, profile in profiles.items():
        values = {key: value for key, value in asdict(profile).items() if key != "name"}
        data[name] = {key: round(value, 4) if isinstance(value, float) else value for key, value in values.items()}
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


class Transform(Protocol):
    """A map between two coordinate spaces, with its inverse."""

    def forward(self, x: float, y: float) -> tuple[float, float]: ...

    def inverse(self, x: float, y: float) -> tuple[float, float]: ...


@dataclass(frozen=True)
class Similarity:
    """Scale, then rotate, then translate: card-local to image, or image to table for top-down footage."""
    scale: float = 1.0
    rotation: float = 0.0
    tx: float = 0.0
    ty: float = 0.0

    def forward(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        return self.scale * (c * x - s * y) + self.tx, self.scale * (s * x + c * y) + self.ty

    def inverse(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        dx, dy = (x - self.tx) / self.scale, (y - self.ty) / self.scale
        return c * dx + s * dy, -s * dx + c * dy


IMAGE_TO_TABLE: Transform = Similarity()  # top-down and uncalibrated: the table plane is the image


@dataclass(frozen=True)
class CardPose:
    """Where one card lies in the image: its centre, size (pixels per seed diagonal), and rotation."""
    x: float
    y: float
    span: float
    rotation: float
    mirrored: bool = False  # the second reading of two seeds: the card flipped over its diagonal

    def to_image(self) -> Similarity:
        return Similarity(self.span, self.rotation, self.x, self.y)

    def seeds(self, profile: CardProfile) -> list[tuple[float, float]]:
        """Image centres of its top-left and bottom-right seeds."""
        flip = -1 if self.mirrored else 1
        return [self.to_image().forward(x * flip, y) for x, y in profile.anchors]

    def outline(self, profile: CardProfile) -> list[tuple[float, float]]:
        """Image corners of its outer edge."""
        return [self.to_image().forward(x, y) for x, y in profile.outline]


def poses_from_two_seeds(a: tuple[float, float], b: tuple[float, float], profile: CardProfile) -> list[CardPose]:
    """The two cards two seed centres can belong to under the profile: the card itself, and its mirror image
    across the seed diagonal. A face-up two-index card is never mirrored, so the first is the one to use
    unless other evidence (a seed's angle) says otherwise. Which seed is the top-left one makes no
    difference: the card looks the same turned half round. Two points fit some such card at any distance,
    so this rebuilds a card but never shows that the seeds belong together (see pair_fit)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    span = math.hypot(dx, dy)
    phi = math.atan2(dy, dx)
    x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    return [CardPose(x, y, span, _wrap(phi - profile.seed_angle)),
            CardPose(x, y, span, _wrap(phi + profile.seed_angle - math.pi), mirrored=True)]


@dataclass(frozen=True)
class VirtualSeed:
    """A predicted, unseen seed: never a detection, a track, or a count. radius: pixels it may be off by."""
    x: float
    y: float
    radius: float


def predict_opposite_seed(p: tuple[float, float], profile: CardProfile, span: float, angle: float,
                          directed: bool, span_error: float | None = None, angle_error: float = math.radians(8),
                          box_error: float = 0.0) -> list[VirtualSeed]:
    """Where the opposite seed of the card the seed at p belongs to should be: t = p - sRa, q = sRb + t,
    which from either seed is p + R(angle) (w, h) span (see the module docstring).

    angle: the seed's glyph angle in radians. directed: whether it is known which way the glyph faces; if
    not, the glyph could be either seed, and both places half a turn apart are returned.
    span_error: pixels the span may be off by (default: the profile's tolerance of it); angle_error: radians
    the angle may be off by; box_error: pixels the seed's own centre may be off by. The radius adds them."""
    w, h = profile.seed_width * span, profile.seed_height * span
    span_error = profile.tolerance * span if span_error is None else span_error
    radius = math.hypot(span_error, angle_error * span) + box_error
    guesses = []
    for turn in ((0.0,) if directed else (0.0, math.pi)):
        c, s = math.cos(angle + turn), math.sin(angle + turn)
        guesses.append(VirtualSeed(p[0] + c * w - s * h, p[1] + s * w + c * h, radius))
    return guesses


@dataclass(frozen=True)
class PairFit:
    """How well two seeds fit one card: the distance against the span expected, as a share of it, and
    whether that is within the profile's tolerance. expected is None when nothing gives a span."""
    distance: float
    expected: float | None
    fits: bool | None = field(default=None)


def pair_fit(a: tuple[float, float], b: tuple[float, float], profile: CardProfile,
             span: float | None) -> PairFit:
    """Whether seeds at a and b are about one seed diagonal apart, against an independently known span
    (measured on the table, or the boxes' size times a calibrated span_per_index). With no span there is no
    evidence either way: fits is None."""
    distance = math.dist(a, b)
    if span is None:
        return PairFit(distance, None, None)
    return PairFit(distance, span, abs(distance - span) <= profile.tolerance * span)


def lone_pairs(detections: list[Detection], min_conf: float = 0.0) -> list[tuple[Detection, Detection]]:
    """The face names with exactly two boxes scoring at least min_conf on this frame, as box pairs: most
    often one card's two seeds, at any deck count, so their distance measures the cards' span before any
    card is known. Two copies each showing one seed also make a pair; take the median of many."""
    by_name: dict[str, list[Detection]] = {}
    for det in detections:
        if det.label != BACK and det.conf >= min_conf:
            by_name.setdefault(det.label, []).append(det)
    return [(boxes[0], boxes[1]) for boxes in by_name.values() if len(boxes) == 2]


def index_length(det: Detection) -> float:
    """A box's longer side in pixels: the index's length, whichever way the card is turned."""
    x1, y1, x2, y2 = det.box
    return max(x2 - x1, y2 - y1)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _is_number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
