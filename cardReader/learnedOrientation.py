"""Learned seed orientation: which way a corner index faces, from its crop, by HOG + SVR or a small CNN.

Measured, not used by the reader: the CNN passes the accuracy gates on real photos, but even perfect angles do
not lower the scripted scenes' failures (docs/vision/PHASE_06.md, B-012). train.py --orientation refits and
re-measures both models; replay.py --scenarios --angles learned replays the scenes with the CNN's errors.

Both predict the directed glyph angle as (cos t, sin t): the index (rank above suit) faces one way, so the
angle is directed, and the vector keeps 359 and 1 degrees close. Its length is the model's confidence.

    samples = real_samples(Path("data/raw/labeled/playingCards"), profile)   # crops with directed truth
    train, val, test = split(samples)                                          # by burst of photos
    models = train_models(train, val)                                         # HOG + SVR and the CNN
    rows, signed_errors = compare(test, models, profile)                       # against pca and templates

Truth: for one card's two labelled corners A and B, A's glyph faces atan2(B - A) - seed angle, whichever corner
A is, since the card looks the same turned half round (cardGeometry: the other seed lies at
p + R(angle) (w, h) span). Photos are grouped into bursts (BURST_SECONDS apart) and whole bursts go to one
split, so near-duplicate shots never sit on both sides of a test.

A crop is cut WIDE_SCALE index lengths wide around the box, so it can be turned for training without empty
corners, then the middle CROP_SCALE of it is resized to CROP_PX (prepare).
"""
from __future__ import annotations

import math
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from .cardGeometry import CardProfile, index_length
from .cards import Detection
from .seedOrientation import CROP_SCALE, TemplateBank, index_crop, orientation_pca

WIDE_SCALE = 3.2           # index lengths around the box in a stored crop: room to turn it
CROP_PX = 48               # the models' input side, pixels
HOG_PX = 32                # HOG's input side
BURST_SECONDS = 20         # photos further apart than this start a new burst
SPLIT_SHARES = (0.7, 0.15, 0.15)   # train, validation, test, by photos
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
ORIENTATION_DATA = Path("data/raw/labeled/playingCards")   # two-index photos whose boxes are the rank, as live
METHODS = ("hog_svr", "cnn")
TRAIN_COPIES = 8           # turned copies of each training crop
AXIS_GATE = 10.0           # degrees: the axis p90 a method must reach to be used (PHASE_02)
FACING_GATE = 0.95         # the share that must face the right way
COLUMNS = ["method", "boxes", "estimated", "axis_p50", "axis_p90", "directed_p90", "facing", "smallest_third_p90",
           "ms_per_box", "passes"]


@dataclass(frozen=True)
class OrientationSample:
    crop: np.ndarray     # grey, WIDE_SCALE index lengths square
    angle: float         # the glyph's directed angle, radians in [0, 2 pi)
    group: str           # the burst the photo belongs to
    box_px: float        # the index box's longer side in the photo, pixels
    source: str          # the photo's name
    label: str = ""      # the card's name


def directed_truth(a: tuple[float, float], b: tuple[float, float], profile: CardProfile) -> float:
    """The glyph angle of the seed at a, from the other seed of its card at b."""
    return (math.atan2(b[1] - a[1], b[0] - a[0]) - profile.seed_angle) % (2 * math.pi)


def bursts(names: list[str], gap: float = BURST_SECONDS) -> dict[str, str]:
    """Each photo's burst, from the time in its name (20260507_153636_794...); a photo without one is its own."""
    times = {}
    for name in names:
        found = re.match(r"(\d{8}_\d{6})", name)
        times[name] = datetime.strptime(found.group(1), "%Y%m%d_%H%M%S") if found else None
    groups, last, current = {}, None, ""
    for name in sorted((n for n in names if times[n]), key=lambda n: times[n]):
        if last is None or (times[name] - last).total_seconds() > gap:
            current = f"burst{len(set(groups.values())):03d}"
        groups[name], last = current, times[name]
    groups.update({name: name for name in names if times[name] is None})
    return groups


def real_samples(data_dir: Path, profile: CardProfile, limit: int | None = None) -> list[OrientationSample]:
    """Every corner of a card whose name is labelled exactly twice in a photo of data_dir (YOLO layout)."""
    names = yaml.safe_load((data_dir / "data.yaml").read_text())["names"]
    images = sorted(path for path in data_dir.glob("*/images/*") if path.suffix.lower() in IMAGE_SUFFIXES)[:limit]
    groups = bursts([path.name for path in images])
    samples = []
    for path in images:
        labels = path.parent.parent / "labels" / f"{path.stem}.txt"
        frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if frame is None or not labels.exists():
            continue
        height, width = frame.shape
        by_name: dict[str, list[Detection]] = {}
        for line in labels.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            x, y, w, h = (float(v) * s for v, s in zip(parts[1:], (width, height, width, height), strict=True))
            by_name.setdefault(names[int(parts[0])].upper(), []).append(
                Detection(names[int(parts[0])].upper(), 1.0, x, y, (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
        for boxes in by_name.values():
            if len(boxes) != 2:
                continue
            for seed, other in (boxes, boxes[::-1]):
                angle = directed_truth((seed.cx, seed.cy), (other.cx, other.cy), profile)
                samples.append(OrientationSample(index_crop(frame, seed, WIDE_SCALE), angle, groups[path.name],
                                                 index_length(seed), path.name, seed.label))
    return samples


def split(samples: list[OrientationSample], seed: int = 0) -> tuple[list, list, list]:
    """Train, validation and test samples, whole bursts to one split, about SPLIT_SHARES of the photos each."""
    photos: dict[str, set[str]] = {}
    for sample in samples:
        photos.setdefault(sample.group, set()).add(sample.source)
    order = sorted(photos)
    random.Random(seed).shuffle(order)
    total = sum(len(p) for p in photos.values())
    held: dict[str, set[str]] = {"test": set(), "val": set()}
    for name, share in (("test", SPLIT_SHARES[2]), ("val", SPLIT_SHARES[1])):
        for group in list(order):                      # a burst that would overshoot by over a third is skipped
            taken = sum(len(photos[g]) for g in held[name])
            if taken >= share * total:
                break
            if taken + len(photos[group]) <= 4 / 3 * share * total:
                held[name].add(group)
                order.remove(group)
    train = [s for s in samples if s.group in order]
    return train, [s for s in samples if s.group in held["val"]], [s for s in samples if s.group in held["test"]]


def prepare(crop: np.ndarray, turn: float = 0.0, side: int = CROP_PX) -> np.ndarray:
    """The middle CROP_SCALE / WIDE_SCALE of a wide crop, turned clockwise on screen by `turn` radians (so the
    glyph angle grows by it), as a float32 side x side image of zero mean and unit spread."""
    size = crop.shape[0]
    zoom = side / size * WIDE_SCALE / CROP_SCALE
    matrix = cv2.getRotationMatrix2D((size / 2, size / 2), -math.degrees(turn), zoom)
    matrix[:, 2] += (side / 2 - size / 2, side / 2 - size / 2)   # the crop's centre to the output's
    out = cv2.warpAffine(crop.astype(np.float32), matrix, (side, side), flags=cv2.INTER_AREA,
                         borderMode=cv2.BORDER_REPLICATE)
    return (out - out.mean()) / (out.std() + 1e-6)


def augmented(samples: list[OrientationSample], copies: int, side: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Each sample turned to `copies` random angles: inputs (N, side, side) and targets (N, 2) as (cos, sin)."""
    rng = np.random.default_rng(seed)
    inputs, targets = [], []
    for sample in samples:
        for _ in range(copies):
            turn = rng.uniform(0, 2 * math.pi) if copies > 1 else 0.0
            inputs.append(prepare(sample.crop, turn, side))
            angle = sample.angle + turn
            targets.append((math.cos(angle), math.sin(angle)))
    return np.array(inputs, np.float32), np.array(targets, np.float32)


def to_angles(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Directed angles in [0, 2 pi) and confidences (vector lengths) from (cos, sin) predictions."""
    return np.arctan2(vectors[:, 1], vectors[:, 0]) % (2 * math.pi), np.linalg.norm(vectors, axis=1)


class HogSvr:
    """HOG features of a HOG_PX crop, and an RBF epsilon-SVR each for cos and sin."""
    side = HOG_PX

    def __init__(self, c: float = 2.0, gamma: float = 0.02):
        self.hog = cv2.HOGDescriptor((HOG_PX, HOG_PX), (16, 16), (8, 8), (8, 8), 12)
        self.c, self.gamma = c, gamma
        self.svrs: list = []

    def features(self, crops: np.ndarray) -> np.ndarray:
        images = [np.clip(crop * 48 + 128, 0, 255).astype(np.uint8) for crop in crops]
        return np.array([self.hog.compute(image).ravel() for image in images], np.float32)

    def fit(self, crops: np.ndarray, targets: np.ndarray) -> HogSvr:
        features = self.features(crops)
        self.svrs = []
        for column in range(2):
            svr = cv2.ml.SVM_create()
            svr.setType(cv2.ml.SVM_EPS_SVR)
            svr.setKernel(cv2.ml.SVM_RBF)
            svr.setC(self.c)
            svr.setGamma(self.gamma)
            svr.setP(0.05)
            svr.train(features, cv2.ml.ROW_SAMPLE, targets[:, column].copy())
            self.svrs.append(svr)
        return self

    def predict(self, crops: np.ndarray) -> np.ndarray:
        features = self.features(crops)
        return np.column_stack([svr.predict(features)[1].ravel() for svr in self.svrs])

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        for name, svr in zip(("cos", "sin"), self.svrs, strict=True):
            svr.save(str(folder / f"hog_svr_{name}.xml"))

    @classmethod
    def load(cls, folder: Path) -> HogSvr:
        model = cls()
        model.svrs = [cv2.ml.SVM_load(str(folder / f"hog_svr_{name}.xml")) for name in ("cos", "sin")]
        return model


def _cnn():
    import torch.nn as nn

    def block(into, out):
        return nn.Sequential(nn.Conv2d(into, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(1, 16), block(16, 32), block(32, 64), nn.Flatten(),
                         nn.Linear(64 * 6 * 6, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))


class OrientationCnn:
    """Three conv blocks on a CROP_PX grey crop to (cos, sin); 171k parameters, mostly the first linear layer."""
    side = CROP_PX

    def __init__(self):
        self.net = _cnn()

    def fit(self, crops: np.ndarray, targets: np.ndarray, val: tuple[np.ndarray, np.ndarray] | None = None,
            epochs: int = 30, seed: int = 0) -> OrientationCnn:
        """Adam on the cosine loss 1 - cos(error) plus a pull of the vector's length towards 1; keeps the epoch
        with the lowest validation loss."""
        import torch
        torch.manual_seed(seed)
        x, y = torch.from_numpy(crops[:, None]), torch.from_numpy(targets)
        optimiser = torch.optim.Adam(self.net.parameters(), 2e-3, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
        best, best_state = math.inf, None
        for _ in range(epochs):
            self.net.train()
            for batch in torch.randperm(len(x)).split(128):
                optimiser.zero_grad()
                loss = _loss(self.net(x[batch]), y[batch])
                loss.backward()
                optimiser.step()
            schedule.step()
            if val is not None:
                self.net.eval()
                with torch.no_grad():
                    loss = float(_loss(self.net(torch.from_numpy(val[0][:, None])), torch.from_numpy(val[1])))
                if loss < best:
                    best, best_state = loss, {k: v.clone() for k, v in self.net.state_dict().items()}
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict(self, crops: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            return self.net(torch.from_numpy(np.ascontiguousarray(crops[:, None], np.float32))).numpy()

    def save(self, folder: Path):
        import torch
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "cnn.pt")

    @classmethod
    def load(cls, folder: Path) -> OrientationCnn:
        import torch
        model = cls()
        model.net.load_state_dict(torch.load(folder / "cnn.pt", weights_only=True))
        model.net.eval()
        return model


def _loss(output, target):
    import torch
    length = torch.linalg.norm(output, dim=1).clamp_min(1e-6)
    cosine = (output * target).sum(dim=1) / length
    return (1 - cosine).mean() + 0.1 * ((length - 1) ** 2).mean()


def circular_errors(estimates: np.ndarray, truths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Directed errors (0 to 180 degrees) and axis errors (0 to 90 degrees) between angles in radians."""
    difference = np.abs((estimates - truths + math.pi) % (2 * math.pi) - math.pi)
    return np.degrees(difference), np.degrees(np.minimum(difference, math.pi - difference))


def facing_limit(profile: CardProfile) -> float:
    """Degrees of directed error within which the predicted other corner lands inside the profile's tolerance
    of the span (B-004's "faces the right way"): 2 asin(tolerance / 2)."""
    return math.degrees(2 * math.asin(profile.tolerance / 2))


def train_models(train: list[OrientationSample], val: list[OrientationSample], epochs: int = 25) -> dict:
    """Both learned models fitted on turned copies of the training crops (the CNN picks its epoch on val)."""
    hog = HogSvr().fit(*augmented(train, TRAIN_COPIES, HOG_PX))
    cnn = OrientationCnn().fit(*augmented(train, TRAIN_COPIES, CROP_PX), val=augmented(val, 1, CROP_PX), epochs=epochs)
    return {"hog_svr": hog, "cnn": cnn}


def compare(test: list[OrientationSample], models: dict, profile: CardProfile, bank: TemplateBank | None = None):
    """One COLUMNS row per method on the test crops (the classical pca too, and template with a bank), and each learned
    method's signed directed errors in radians (for replay.py --angles learned)."""
    truth = np.array([s.angle for s in test])
    sizes = np.array([s.box_px for s in test])
    smallest = sizes <= np.percentile(sizes, 100 / 3)
    rows, signed = [], {}
    classical = ("pca", "template") if bank is not None else ("pca",)
    for method in (*classical, *models):
        start = time.perf_counter()
        if method in models:
            model = models[method]
            angles, _ = to_angles(model.predict(np.stack([prepare(s.crop, side=model.side) for s in test])))
            found, directed = np.ones(len(test), bool), True
        else:
            angles, found, directed = _classical(test, method, bank)
        ms = 1000 * (time.perf_counter() - start) / len(test)
        directed_errors, axis_errors = circular_errors(angles[found], truth[found])
        facing = float(np.mean(directed_errors <= facing_limit(profile))) if directed else None
        axis_p90 = float(np.percentile(axis_errors, 90))
        passes = directed and axis_p90 <= AXIS_GATE and facing >= FACING_GATE
        rows.append([method, len(test), int(found.sum()), round(float(np.percentile(axis_errors, 50)), 1),
                     round(axis_p90, 1), round(float(np.percentile(directed_errors, 90)), 1) if directed else "-",
                     f"{100 * facing:.1f}%" if directed else "-",
                     round(float(np.percentile(circular_errors(angles[found & smallest], truth[found & smallest])[1],
                                               90)), 1), round(ms, 3), "yes" if passes else "no"])
        if method in models:
            signed[method] = ((angles - truth + math.pi) % (2 * math.pi) - math.pi).tolist()
    return rows, signed


def _classical(test: list[OrientationSample], method: str, bank: TemplateBank | None):
    angles, found = np.zeros(len(test)), np.zeros(len(test), bool)
    for i, sample in enumerate(test):
        size = sample.crop.shape[0]
        if method == "pca":
            side = round(size * CROP_SCALE / WIDE_SCALE)
            start = (size - side) // 2
            estimate = orientation_pca(sample.crop[start:start + side, start:start + side])
        else:
            estimate = bank.estimate(sample.crop, sample.label, sample.box_px) if bank else None
        if estimate is not None:
            angles[i], found[i] = estimate.angle, True
    return angles, found, method == "template"
