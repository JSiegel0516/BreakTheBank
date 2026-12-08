"""Synthetic table video with a moving camera, for measuring motion compensation against known truth.

A table is drawn once in reference coordinates (felt texture, rail, printed text, betting circles, chips) with
the scene's cards on it from the card art, then each frame is the table seen through the camera at that time:
a 3x3 matrix from the reference view to the image. The boxes and truth come from the same scene as a
scenarios.Scenario, its camera the same matrix, so they line up with the pictures.

    scene = MOTION_SCENES[0]
    image = render(scene, t)                         # BGR, scenarios.WIDTH x HEIGHT
    truth = true_registration(scene, t)              # image -> reference, a cameraModel.Homography
    recording = scene.scenario().recording(0.6)      # boxes and truth ids, as replay.py takes

The table has no photographs (none are in the repository): its texture is generated, so it is texture-rich
in a way plain felt may not be. A hand is drawn over the frame in image space; the boxes under it are not
removed, so it tests the registration, not the tracker's occlusion handling.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np

import settings

from .cameraModel import Homography
from .scenarios import HEIGHT, WIDTH, PhysicalCard, Scenario

MARGIN = 240              # reference pixels drawn beyond each frame edge, so a moved camera still sees table
ART_SPAN = 694.0          # the card art's seed diagonal in art pixels (500 px wide = 0.7204 seed diagonals)
NOISE = 2.0               # the camera's sensor noise, grey levels
CARDS = [PhysicalCard(1, "KH", "P1"), PhysicalCard(2, "5C", "P3", offset=(-125, 0), appear=0.3),
         PhysicalCard(3, "9D", "dealer", angle=20, appear=0.6)]   # the 5C lies 36 px inside its zone's left edge


def _ramp(t: float, start: float, seconds: float) -> float:
    if seconds <= 0:
        return 1.0 if t >= start else 0.0
    return min(max((t - start) / seconds, 0.0), 1.0)


def _about_centre(matrix: np.ndarray) -> np.ndarray:
    to_centre = np.array([[1, 0, -WIDTH / 2], [0, 1, -HEIGHT / 2], [0, 0, 1]], float)
    return np.linalg.inv(to_centre) @ matrix @ to_centre


def camera_motion(start: float = 2.0, seconds: float = 0.3, shift=(0.0, 0.0), degrees: float = 0.0,
                  zoom: float = 1.0, tilt: float = 0.0) -> Callable[[float], np.ndarray]:
    """The camera from `start` for `seconds` (0: in one frame) to a shift, a turn and a zoom about the frame's
    centre and a tilt: cards `tilt` share bigger at the right edge than the left. Reference -> image."""
    def camera(t: float) -> np.ndarray:
        share = _ramp(t, start, seconds)
        turn = math.radians(degrees * share)
        scale = 1 + (zoom - 1) * share
        c, s = math.cos(turn) * scale, math.sin(turn) * scale
        g = -tilt * share / WIDTH
        matrix = np.array([[c, -s, shift[0] * share], [s, c, shift[1] * share], [g, 0.0, 1.0]])
        return _about_centre(matrix)
    return camera


@dataclass(frozen=True)
class MotionScene:
    name: str
    summary: str
    camera: Callable[[float], np.ndarray]
    hand: tuple[float, float] | None = None     # seconds a hand sweeps across the frame
    seconds: float = 4.0

    def scenario(self) -> Scenario:
        """The scene's cards and boxes, seen through its camera."""
        def point(t: float, x: float, y: float) -> tuple[float, float]:
            return _apply(self.camera(t), x, y)
        return Scenario(self.name, self.summary, list(CARDS), seconds=self.seconds, camera=point)


MOTION_SCENES = [
    MotionScene("still_hand", "a still camera; a hand sweeps across the table", camera_motion(), hand=(1.5, 2.8)),
    MotionScene("nudge_shift", "the camera nudged 72 px over 0.3 s", camera_motion(shift=(-60, 40))),
    MotionScene("nudge_rotate", "the camera turned 2.5 degrees", camera_motion(degrees=2.5)),
    MotionScene("nudge_zoom", "the camera moved 8% closer", camera_motion(zoom=1.08)),
    MotionScene("nudge_tilt", "the camera tilted (cards 6% bigger on the right) and shifted",
                camera_motion(shift=(-25, 15), tilt=0.06)),
    MotionScene("bump", "the camera knocked 92 px and 1.5 degrees in one frame",
                camera_motion(seconds=0, shift=(-80, -45), degrees=1.5)),
    MotionScene("bump_under_hand", "the same knock while a hand crosses the table",
                camera_motion(seconds=0, shift=(-80, -45), degrees=1.5), hand=(1.7, 2.6)),
    MotionScene("long_still", "a still camera for 30 s, a hand sweeping across at 10 s: drift", camera_motion(),
                hand=(10.0, 11.3), seconds=30.0),
]


def true_registration(scene: MotionScene, t: float) -> Homography:
    """What the registration should be at t: the camera's inverse, image -> reference."""
    matrix = np.linalg.inv(scene.camera(t))
    return Homography(tuple(tuple(float(v) for v in row) for row in matrix / matrix[2, 2]))


def render(scene: MotionScene, t: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """The frame at t seconds: the table with the cards dealt by then, through the camera, a hand while one
    passes, and sensor noise (from rng, else none)."""
    dealt = tuple(card.id for card in CARDS if card.appear <= t)
    world = _table_with_cards(dealt)
    to_canvas = np.array([[1, 0, -MARGIN], [0, 1, -MARGIN], [0, 0, 1]], float)
    image = cv2.warpPerspective(world, scene.camera(t) @ to_canvas, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    if scene.hand and scene.hand[0] <= t <= scene.hand[1]:
        _draw_hand(image, (t - scene.hand[0]) / (scene.hand[1] - scene.hand[0]))
    if rng is not None:
        image = np.clip(image + rng.normal(0, NOISE, image.shape), 0, 255).astype(np.uint8)
    return image


@cache
def _table() -> np.ndarray:
    """The table in reference pixels plus MARGIN on every side."""
    rng = np.random.default_rng(5)
    height, width = HEIGHT + 2 * MARGIN, WIDTH + 2 * MARGIN
    felt = np.zeros((height, width, 3), np.float32) + np.array((45, 110, 38), np.float32)
    for sigma, amount in ((40, 9.0), (6, 6.0), (1.2, 5.0)):      # blotches, weave and fibres
        noise = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), sigma)
        felt += (amount * noise / noise.std())[..., None]
    table = np.clip(felt, 0, 255).astype(np.uint8)
    m = MARGIN
    cv2.rectangle(table, (0, 0), (width, m + 18), (30, 55, 95), -1)       # the rail along the dealer's side
    for y in range(6, m + 18, 9):
        cv2.line(table, (0, y), (width, y + int(rng.integers(-6, 7))), (24, 45, 80), 1, cv2.LINE_AA)
    gold = (60, 190, 230)
    cv2.ellipse(table, (m + WIDTH // 2, m - 520), (1150, 1080), 0, 35, 145, gold, 3, cv2.LINE_AA)
    lines = (("BLACKJACK PAYS 3 TO 2", 400, 1.6), ("DEALER MUST DRAW TO 16 AND STAND ON ALL 17s", 455, 0.9),
             ("INSURANCE PAYS 2 TO 1", 505, 1.1))
    for text, y, size in lines:
        (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, size, 2)
        cv2.putText(table, text, (m + (WIDTH - w) // 2, m + y), cv2.FONT_HERSHEY_DUPLEX, size, gold, 2, cv2.LINE_AA)
    for x, y in ((380, 820), (640, 960), (960, 1040), (1280, 960), (1540, 820)):
        cv2.circle(table, (m + x, m + y), 70, gold, 2, cv2.LINE_AA)
    for x, y, colour in ((160, 110, (40, 40, 200)), (220, 140, (200, 200, 200)), (1760, 120, (40, 120, 40)),
                         (1700, 150, (60, 60, 60)), (1840, 980, (160, 40, 120))):
        cv2.circle(table, (m + x, m + y), 34, colour, -1, cv2.LINE_AA)
        for k in range(6):
            angle = k * math.pi / 3
            cv2.line(table, (m + x + int(22 * math.cos(angle)), m + y + int(22 * math.sin(angle))),
                     (m + x + int(33 * math.cos(angle)), m + y + int(33 * math.sin(angle))), (245, 245, 245), 5)
        cv2.circle(table, (m + x, m + y), 34, (20, 20, 20), 1, cv2.LINE_AA)
    return table


@cache
def _table_with_cards(dealt: tuple[int, ...]) -> np.ndarray:
    table = _table().copy()
    scenario = Scenario("render", "", list(CARDS))
    for card in CARDS:
        if card.id in dealt:
            x, y = scenario.centre(card, 0.0)
            _paste_card(table, card.label, x + MARGIN, y + MARGIN, card.diag / ART_SPAN, card.angle)
    return table


def _paste_card(canvas: np.ndarray, label: str, x: float, y: float, scale: float, degrees: float):
    art = cv2.imread(str(settings.PROJECT_ROOT / settings.CARD_ART_DIR / f"{label}.png"), cv2.IMREAD_UNCHANGED)
    if art is None:
        raise FileNotFoundError(f"no card art for {label} in {settings.CARD_ART_DIR}")
    h, w = art.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -degrees, scale)
    matrix[:, 2] += (x - w / 2, y - h / 2)
    warped = cv2.warpAffine(art, matrix, (canvas.shape[1], canvas.shape[0]))
    alpha = warped[..., 3:4].astype(np.float32) / 255
    canvas[:] = (canvas * (1 - alpha) + warped[..., :3] * alpha).astype(np.uint8)


def _draw_hand(image: np.ndarray, share: float):
    """A hand and forearm sweeping left to right across the middle of the table, `share` of the way."""
    x = int(-300 + share * (WIDTH + 600))
    y = int(HEIGHT * 0.62)
    layer, mask = image.copy(), np.zeros(image.shape[:2], np.uint8)
    shapes = [((x, y), (150, 115), 0, (120, 160, 215)), ((x - 330, y + 40), (260, 95), 8, (110, 150, 205))]
    for k, angle in enumerate((-35, -12, 8, 28)):
        finger = (x + int(170 * math.cos(math.radians(angle))), y + int(170 * math.sin(math.radians(angle))))
        shapes.append((finger, (75, 24), angle, (115 + 5 * k, 155, 210)))
    for centre, axes, angle, colour in shapes:
        cv2.ellipse(layer, centre, axes, angle, 0, 360, colour, -1, cv2.LINE_AA)
        cv2.ellipse(mask, centre, axes, angle, 0, 360, 255, -1, cv2.LINE_AA)
    alpha = cv2.GaussianBlur(mask, (0, 0), 2).astype(np.float32)[..., None] / 255
    image[:] = (image * (1 - alpha) + layer * alpha).astype(np.uint8)


def _apply(matrix: np.ndarray, x: float, y: float) -> tuple[float, float]:
    u, v, w = matrix @ np.array([x, y, 1.0])
    return float(u / w), float(v / w)
