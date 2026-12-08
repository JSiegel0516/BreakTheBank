"""Does preprocessing help the detector in dim or bright light, and what does it cost?

    python benchmark.py                          # every real validation image, all levels and modes
    python benchmark.py --limit 20               # a quick run on the first 20 images
    python benchmark.py --levels 2.5 1 --modes off auto --csv bench.csv
    python benchmark.py --levels 1 gain1.6 gain2.2 flat0.55 flat0.35 --modes off auto
    python benchmark.py --data /path/to/data/dataset/realVal.yaml --imgsz 1024
    python benchmark.py --confusions             # which names does the live model get wrong, and on what boxes?
    python benchmark.py --confusions --model models/<run>/weights/best.pt --csv model5.csv
    python benchmark.py --confusions --focus AD,9S   # the focus table for these cards only
    python benchmark.py --orientation                # which way each corner index faces: every method scored
    python benchmark.py --orientation --limit 100 --synthetic 300
    python benchmark.py --calibration                # is the model's confidence a probability? does fusing reads help?
    python benchmark.py --nms                        # which non-maximum suppression keeps one box per corner?

Runs the live model (MODEL_PATH, at --imgsz and CONFIDENCE from settings.py) over
the real validation photos listed in data/dataset/realVal.yaml (written by
train.py --rebuild). Each photo is first relit to every brightness level, then
preprocessed by every mode (cardReader/preprocess.py) and passed to the detector.

A level names how each pixel level v (0 to 255) is changed:
    a number g    a gamma, 255 * (v / 255) ** g, the convention preprocess.py uses:
                  3.5 is very dark, 2.5 much darker, 1.8 darker, 1 unchanged, 0.6 brighter.
                  Brightening this way never clips, so it is a brighter picture, not an overlit one.
    gain<g>       an overexposed camera, min(255, v * g): gain1.6 and gain2.2 saturate every
                  level above 255 / g to pure white, as an overlit table does
    flat<c>       a hazy, low-contrast picture, v * c + 255 * (1 - c): flat0.55 squeezes the
                  levels into 115 to 255, so black ink turns light grey and white stays white;
                  flat0.35 is harsher, 166 to 255

Scoring follows docs/results.md: a labelled corner index is found when a box's
centre lies within half the labelled box's longer side of its centre (each box
matches one corner at most, nearest first), and right when the box also has the
corner's name. A box matching no labelled corner is extra. Times are the mean
milliseconds per image for preprocessing and for the detector.

Prints one row per level and mode; --csv also writes them to a file.

--confusions instead runs the model once on each photo, unchanged (level 1,
mode off), and writes one CSV row per wrong-name box: image, export prefix,
true name, predicted name, confidence, and the labelled box's width, height
and aspect (width / height). The CSV goes to --csv, or by default to
confusions.csv in the model's run folder. It prints the totals (labelled,
found, wrong names, missed), the rank swaps with counts, and the wrong-name
rate (wrong / found) by aspect: upright below 0.8, diagonal 0.8 to 1.25,
sideways above 1.25; and by box width tercile. Last comes the focus table:
one row per focus card (FOCUS_CLASSES in settings.py, or --focus) with its
labelled, found, wrong, and missed corners, and what it was read as, such as
"6S 2, 9C 1". The CSV is the same either way.

--orientation scores the seed orientation methods (cardReader/seedOrientation.py) instead, without
the detector, on two sets of index boxes:
    synthetic   the card art (CARD_ART_DIR) turned to random angles on felt, --synthetic of them; each box
                is the rank's upright box, as the detector draws it, and its true angle is known exactly
    real        the labelled photos (ORIENTATION_DATA, up to --limit images): each name labelled exactly
                twice in a photo is one card's two corners, so the line between them gives the card's axis,
                through the active deck profile's seed angle. Which way each glyph faces is not known
                there; a directed estimate instead counts as right when the card's other corner lies
                where it predicts (cardGeometry.predict_opposite_seed, within the profile's tolerance)
It prints per method and set: boxes, estimates made, the axis error at 50% and 90% (degrees, either
way round), the share facing the right way (synthetic) or predicting the other corner (real), and the
milliseconds per box.

--calibration runs the model on the validation photos at CALIBRATION_LEVELS (the photo itself and
relit copies, like the frames of a video in changing light), keeping every class score of each box
(Detector.scored). On the unchanged photos it reports whether the top score is a calibrated probability
of being right: accuracy, ECE (expected calibration error, 15 equal bins), Brier score and NLL (negative
log-likelihood), raw and after Platt scaling and isotonic regression fitted on the first half of the
photos and scored on the second. Then it fuses each labelled corner's reads across levels: the tracker's
count vote, the sum of the reads' log scores (naive Bayes), and the sum of scores, giving the fused
name's accuracy and, for the log-score fusion at full and half weight (tempered), its NLL.

--nms reruns the model's raw predictions through non-maximum suppression variants (NMS_VARIANTS: IoU
thresholds, class-agnostic or class-aware, Gaussian soft-NMS) and scores each like the brightness
table, adding the labelled corners holding two boxes or more and the corners left without one. The
detector keeps boxes down to SUSTAIN_CONFIDENCE, as read.py does.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

import settings
from cardReader.cards import Detection
from cardReader.dataset import IMG_EXT
from cardReader.deck import BACK, CLASSES, RANKS, rank_of
from cardReader.preprocess import MODES, PreprocessConfig, enhance

LEVELS = ("3.5", "2.5", "1.8", "1", "0.6", "gain1.6", "gain2.2", "flat0.55", "flat0.35")
MATCH_FRACTION = 0.5  # a box matches a corner when its centre is this share of the corner's longer side away, or less
COLUMNS = ["level", "mode", "labelled", "found", "found %", "right", "right %", "extra", "prep ms", "detect ms"]
CONFUSION_COLUMNS = ["image", "export", "true", "predicted", "confidence", "width", "height", "aspect"]
UPRIGHT_ASPECT = 0.8     # a labelled box narrower than this share of its height is an upright corner
SIDEWAYS_ASPECT = 1.25   # wider than this, a sideways one; between the two, diagonal


@dataclass(frozen=True)
class Label:
    """One labelled corner index, in pixels: its name, centre, width and height."""
    name: str
    cx: float
    cy: float
    w: float
    h: float


@dataclass
class Tally:
    """Totals for one level and mode over every image."""
    images: int = 0
    labelled: int = 0
    found: int = 0
    right: int = 0
    extra: int = 0
    preprocess_total: float = 0.0  # milliseconds
    detect_total: float = 0.0

    @property
    def preprocess_ms(self) -> float:
        return self.preprocess_total / max(self.images, 1)

    @property
    def detect_ms(self) -> float:
        return self.detect_total / max(self.images, 1)


def parse_level(level: str) -> tuple[str, float]:
    """("gamma", g), ("gain", g) or ("flat", c) for a level name (see the module docstring).

    Raises ValueError unless a gamma or gain is above 0 and a flat share is above 0 and below 1."""
    for kind in ("gain", "flat"):
        if level.startswith(kind):
            text = level[len(kind):]
            break
    else:
        kind, text = "gamma", level
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"level {level!r}: use a gamma such as 2.5, gain<g> such as gain1.6, "
                         "or flat<c> such as flat0.55") from None
    valid = 0 < value < 1 if kind == "flat" else value > 0
    if not valid:
        allowed = "above 0 and below 1" if kind == "flat" else "above 0"
        raise ValueError(f"level {level!r}: its number must be {allowed}")
    return kind, value


def relight(image: np.ndarray, level: str) -> np.ndarray:
    """The image under other light, by level name (see parse_level). Gamma 1 returns the image itself."""
    kind, value = parse_level(level)
    if kind == "gamma" and value == 1.0:
        return image
    levels = np.arange(256, dtype=float)
    if kind == "gamma":
        table = 255 * (levels / 255) ** value
    elif kind == "gain":
        table = np.minimum(255, levels * value)
    else:
        table = levels * value + 255 * (1 - value)
    return cv2.LUT(image, np.round(table).astype(np.uint8))


def match(labels: list[Label], dets: list[Detection]) -> list[tuple[int, int]]:
    """(label index, box index) pairs: each labelled corner with the box whose centre is nearest it and
    within reach. Closest pairs are matched first, one to one; unmatched corners and boxes are left out."""
    pairs = []
    for i, label in enumerate(labels):
        reach = MATCH_FRACTION * max(label.w, label.h)
        for j, d in enumerate(dets):
            distance = float(np.hypot(d.cx - label.cx, d.cy - label.cy))
            if distance <= reach:
                pairs.append((distance, i, j))
    matched_labels, matched_dets, matches = set(), set(), []
    for _, i, j in sorted(pairs):
        if i in matched_labels or j in matched_dets:
            continue
        matched_labels.add(i)
        matched_dets.add(j)
        matches.append((i, j))
    return matches


def score(labels: list[Label], dets: list[Detection]) -> tuple[int, int, int]:
    """(found, right, extra) for one image: corners with a box near their centre, those whose box
    has their name, and boxes near no corner."""
    matches = match(labels, dets)
    right = sum(dets[j].label == labels[i].name for i, j in matches)
    return len(matches), right, len(dets) - len(matches)


def run(samples: Iterable[tuple[np.ndarray, list[Label]]], detector: Callable[[np.ndarray], list[Detection]],
        levels=LEVELS, modes=MODES, config: PreprocessConfig | None = None) -> dict[tuple[str, str], Tally]:
    """Relight each image to every level, preprocess it with every mode, detect, and score.
    Returns a Tally per (level, mode), in the order levels then modes."""
    config = config or PreprocessConfig.from_settings(settings)
    tallies = {(level, mode): Tally() for level in levels for mode in modes}
    for image, labels in samples:
        for level in levels:
            lit = relight(image, level)
            for mode in modes:
                start = time.perf_counter()
                enhanced = enhance(lit, mode, config)
                prepared = time.perf_counter()
                dets = detector(enhanced)
                done = time.perf_counter()
                found, right, extra = score(labels, dets)
                tally = tallies[level, mode]
                tally.images += 1
                tally.labelled += len(labels)
                tally.found, tally.right, tally.extra = tally.found + found, tally.right + right, tally.extra + extra
                tally.preprocess_total += 1000 * (prepared - start)
                tally.detect_total += 1000 * (done - prepared)
    return tallies


def rows(tallies: dict[tuple[str, str], Tally]) -> list[list[str]]:
    out = []
    for (level, mode), t in tallies.items():
        labelled = max(t.labelled, 1)
        out.append([level, mode, str(t.labelled), str(t.found), f"{100 * t.found / labelled:.1f}%",
                    str(t.right), f"{100 * t.right / labelled:.1f}%", str(t.extra),
                    f"{t.preprocess_ms:.1f}", f"{t.detect_ms:.1f}"])
    return out


def table(tallies: dict[tuple[str, str], Tally]) -> str:
    """A plain text table: a header, then one row per level and mode."""
    return _aligned([COLUMNS, *rows(tallies)])


def _aligned(lines: list[list[str]]) -> str:
    widths = [max(len(line[i]) for line in lines) for i in range(len(lines[0]))]
    return "\n".join("  ".join(cell.rjust(width) for cell, width in zip(line, widths, strict=True))
                     for line in lines)


def _label_path(image: Path) -> Path:
    """YOLO's layout: .../images/<split>/x.jpg has its labels in .../labels/<split>/x.txt."""
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def val_images(data_yaml: Path, limit: int | None = None) -> Iterator[tuple[np.ndarray, list[Label]]]:
    """(image, labelled corners) for each validation image of a YOLO dataset yaml, read one at a time.
    See val_samples."""
    for _, image, labels in val_samples(data_yaml, limit):
        yield image, labels


def val_samples(data_yaml: Path, limit: int | None = None) -> Iterator[tuple[Path, np.ndarray, list[Label]]]:
    """(path, image, labelled corners) for each validation image of a YOLO dataset yaml, read one at a time.

    The yaml's `val` is a text file of image paths (as realVal.yaml has) or a folder.
    limit: only the first this many images. Raises SystemExit if the yaml is missing."""
    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        raise SystemExit(f"no {data_yaml}: build the dataset with python train.py --rebuild, or pass --data")
    spec = yaml.safe_load(data_yaml.read_text())
    names = spec["names"]
    val = Path(spec["path"]) / spec["val"]
    if val.is_dir():
        paths = sorted(p for p in val.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    else:
        paths = [Path(line) for line in val.read_text().split("\n") if line.strip()]
    for path in paths[:limit]:
        image = cv2.imread(str(path))
        H, W = image.shape[:2]
        labels = []
        label_file = _label_path(path)
        if label_file.exists():
            for line in label_file.read_text().splitlines():
                cls, cx, cy, w, h = line.split()[:5]
                labels.append(Label(names[int(cls)], float(cx) * W, float(cy) * H, float(w) * W, float(h) * H))
        yield path, image, labels


@dataclass(frozen=True)
class Corner:
    """One labelled corner on one image and what the model called it: predicted and conf are None when missed."""
    image: str
    label: Label
    predicted: str | None
    conf: float | None


def read_corners(samples: Iterable[tuple[Path | str, np.ndarray, list[Label]]],
                 detector: Callable[[np.ndarray], list[Detection]]) -> list[Corner]:
    """Run the detector once on each unchanged image and pair every labelled corner with its box (see match).
    Boxes near no corner are dropped."""
    corners = []
    for path, image, labels in samples:
        dets = detector(image)
        box_of = dict(match(labels, dets))
        for i, label in enumerate(labels):
            if i in box_of:
                box = dets[box_of[i]]
                corners.append(Corner(str(path), label, box.label, box.conf))
            else:
                corners.append(Corner(str(path), label, None, None))
    return corners


def aspect_bucket(label: Label) -> str:
    """"upright" when the box is tall (width / height below 0.8), "sideways" when wide (above 1.25),
    otherwise "diagonal": a corner index tilted near 45 degrees has a squarish box."""
    aspect = label.w / label.h
    if aspect < UPRIGHT_ASPECT:
        return "upright"
    if aspect > SIDEWAYS_ASPECT:
        return "sideways"
    return "diagonal"


def wrong_name_rows(corners: list[Corner]) -> list[list[str]]:
    """One CONFUSION_COLUMNS row per corner whose box has another name. The export prefix is the
    file name up to its first underscore (e0, e1, ... from dataset.py)."""
    out = []
    for c in corners:
        if c.predicted is None or c.predicted == c.label.name:
            continue
        name = Path(c.image).name
        out.append([name, name.split("_")[0], c.label.name, c.predicted, f"{c.conf:.3f}",
                    f"{c.label.w:.1f}", f"{c.label.h:.1f}", f"{c.label.w / c.label.h:.2f}"])
    return out


def rank_swaps(corners: list[Corner]) -> list[tuple[str, int]]:
    """("6/9", count) for each pair of ranks read as one another, either way, most common first.
    Mistakes of suit only, and those involving a face-down card, are left out."""
    swaps = Counter()
    for c in corners:
        if c.predicted is None or BACK in (c.predicted, c.label.name):
            continue
        ranks = (rank_of(c.label.name), rank_of(c.predicted))
        if ranks[0] != ranks[1]:
            swaps["/".join(sorted(ranks, key=RANKS.index))] += 1
    return sorted(swaps.items(), key=lambda item: (-item[1], item[0]))


def width_terciles(corners: list[Corner]) -> dict[str, list[Corner]]:
    """The corners split into thirds by labelled box width: "narrow", "middle", "wide"."""
    if not corners:
        return {}
    widths = sorted(c.label.w for c in corners)
    narrow_edge = widths[(len(widths) - 1) // 3]
    middle_edge = widths[(2 * len(widths) - 1) // 3]
    groups = {"narrow": [], "middle": [], "wide": []}
    for c in corners:
        if c.label.w <= narrow_edge:
            groups["narrow"].append(c)
        elif c.label.w <= middle_edge:
            groups["middle"].append(c)
        else:
            groups["wide"].append(c)
    return groups


def _group_row(name: str, corners: list[Corner]) -> list[str]:
    found = [c for c in corners if c.predicted is not None]
    wrong = sum(c.predicted != c.label.name for c in found)
    return [name, str(len(corners)), str(len(found)), str(wrong), f"{100 * wrong / max(len(found), 1):.1f}%",
            str(len(corners) - len(found))]


def confusion_summary(corners: list[Corner]) -> str:
    """Totals, rank swaps with counts, and the wrong-name rate (wrong / found) by box aspect and by width tercile."""
    found = [c for c in corners if c.predicted is not None]
    wrong = sum(c.predicted != c.label.name for c in found)
    parts = [f"{len(corners)} labelled, {len(found)} found, {wrong} wrong names, {len(corners) - len(found)} missed"]
    swaps = rank_swaps(corners)
    parts.append("rank swaps (either way):\n" + ("\n".join(f"  {pair}  {count}" for pair, count in swaps) or "  none"))

    by_aspect = {bucket: [c for c in corners if aspect_bucket(c.label) == bucket]
                 for bucket in ("upright", "diagonal", "sideways")}
    aspect_lines = [["aspect", "labelled", "found", "wrong", "wrong %", "missed"]]
    aspect_lines += [_group_row(bucket, group) for bucket, group in by_aspect.items()]
    parts.append(_aligned(aspect_lines))

    width_lines = [["width", "px", "labelled", "found", "wrong", "wrong %", "missed"]]
    for tercile, group in width_terciles(corners).items():
        span = f"{min(c.label.w for c in group):.0f}-{max(c.label.w for c in group):.0f}" if group else "-"
        row = _group_row(tercile, group)
        width_lines.append([row[0], span, *row[1:]])
    parts.append(_aligned(width_lines))
    return "\n\n".join(parts)


def focus_table(corners: list[Corner], focus: Iterable[str]) -> str:
    """One row per focus class, in the order given, even with none labelled: how many corners of it are
    labelled, found, given another name, and missed, and "read as": each other name with its count,
    most often first, such as "6S 2, 9C 1" ("-" for none)."""
    lines = [["class", "labelled", "found", "wrong", "missed", "read as"]]
    for name in focus:
        mine = [c for c in corners if c.label.name == name]
        found = [c for c in mine if c.predicted is not None]
        read_as = Counter(c.predicted for c in found if c.predicted != name)
        wrong = sum(read_as.values())
        listed = sorted(read_as.items(), key=lambda item: (-item[1], item[0]))
        lines.append([name, str(len(mine)), str(len(found)), str(wrong), str(len(mine) - len(found)),
                      ", ".join(f"{other} {count}" for other, count in listed) or "-"])
    return _aligned(lines)


def focus_arg(text: str) -> list[str]:
    """--focus: comma-separated card names such as "AD,9S", in any case. Raises ArgumentTypeError for
    a name not in deck.CLASSES."""
    names = [name.strip().upper() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in CLASSES]
    if unknown:
        raise argparse.ArgumentTypeError(f"not card names: {', '.join(unknown)} (names are like AD, 10H, BACK)")
    return names


def default_confusions_csv(model: str) -> Path:
    """confusions.csv in the model's run folder (the folder holding weights/), or beside the model."""
    folder = Path(model).parent
    return (folder.parent if folder.name == "weights" else folder) / "confusions.csv"


def list_confusions(args: argparse.Namespace, detector: Callable[[np.ndarray], list[Detection]]):
    """Read every validation photo once, print confusion_summary and then focus_table for args.focus,
    and write the wrong-name rows to a CSV."""
    print(f"model {args.model} at imgsz {args.imgsz}, unchanged photos")
    corners = read_corners(val_samples(Path(args.data), args.limit), detector)
    if not corners:
        raise SystemExit(f"no labelled corners in the validation images of {args.data}")
    print(f"{len({c.image for c in corners})} images")
    print(confusion_summary(corners))
    print("\nfocus cards:\n" + focus_table(corners, args.focus))
    path = Path(args.csv) if args.csv else default_confusions_csv(args.model)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CONFUSION_COLUMNS)
        writer.writerows(wrong_name_rows(corners))
    print(f"wrong-name boxes written to {path}")


ORIENTATION_DATA = "data/raw/labeled/playingCards"  # two-index photos whose boxes are the rank, like the model's
ORIENTATION_COLUMNS = ["set", "method", "boxes", "estimated", "axis p50", "axis p90", "facing right", "ms/box"]


@dataclass
class IndexSample:
    """One index box with what is known of its true orientation."""
    frame: np.ndarray
    det: Detection
    angle: float | None = None                   # synthetic: the glyph's true angle (radians)
    axis: float | None = None                    # real: the card's axis, either way round
    partner: tuple[float, float] | None = None   # real: the centre of the card's other corner


def synthetic_index_samples(art_dir: Path, count: int, seed: int = 0, span: float = 200.0):
    """count index boxes cut from the card art turned to random angles on a felt-green background. The box
    is the turned rank's upright box, as the detector would draw it; truth is the glyph's angle."""
    from cardReader.seedOrientation import RANK_SHARE
    rng = np.random.default_rng(seed)
    rect = json.loads((art_dir / "indexRect.json").read_text())
    faces = [path for path in sorted(art_dir.glob("*.png")) if not path.stem.startswith(BACK)]
    for _ in range(count):
        path = faces[rng.integers(len(faces))]
        art = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        height, width = art.shape[:2]
        rank = ((rect["x"] + rect["w"] / 2) * width, (rect["y"] + RANK_SHARE * rect["h"] / 2) * height)
        seeds = [rank, (width - rank[0], height - rank[1])]
        scale = span / math.dist(*seeds)
        turn = rng.uniform(0, 2 * math.pi)
        side = int(1.6 * span)
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), -math.degrees(turn), scale)
        matrix[:, 2] += (side / 2 - width / 2, side / 2 - height / 2)
        felt = np.clip(rng.normal((40, 90, 30), 8, (side, side, 3)), 0, 255).astype(np.uint8)
        card = cv2.warpAffine(art, matrix, (side, side), borderValue=(0, 0, 0, 0))
        alpha = card[..., 3:4] / 255.0
        frame = (card[..., :3] * alpha + felt * (1 - alpha)).astype(np.uint8)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.8)
        rank_w, rank_h = rect["w"] * width * scale, RANK_SHARE * rect["h"] * height * scale
        for which, (x, y) in enumerate(seeds):
            cx, cy = matrix @ np.array([x, y, 1.0])
            glyph = turn + math.pi * which
            hw = (abs(rank_w * math.cos(glyph)) + abs(rank_h * math.sin(glyph))) / 2
            hh = (abs(rank_w * math.sin(glyph)) + abs(rank_h * math.cos(glyph))) / 2
            det = Detection(path.stem, 0.9, float(cx), float(cy), (cx - hw, cy - hh, cx + hw, cy + hh))
            yield IndexSample(frame, det, angle=glyph % (2 * math.pi))


def real_index_samples(data_dir: Path, profile, limit: int | None = None):
    """Index boxes of the labelled photos whose name is labelled exactly twice (one card's two corners), with
    the card's axis from the line between them and the other corner's centre."""
    names = yaml.safe_load((data_dir / "data.yaml").read_text())["names"]
    images = sorted(path for path in data_dir.glob("*/images/*") if path.suffix.lower() in IMG_EXT)
    for path in images[:limit]:
        frame = cv2.imread(str(path))
        if frame is None or not _label_path(path).exists():
            continue
        height, width = frame.shape[:2]
        by_name: dict[str, list[Detection]] = {}
        for line in _label_path(path).read_text().split("\n"):
            parts = line.split()
            if len(parts) != 5:
                continue
            x, y, w, h = (float(v) * scale for v, scale in zip(parts[1:], (width, height, width, height), strict=True))
            name = names[int(parts[0])].upper()
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            by_name.setdefault(name, []).append(Detection(name, 1.0, x, y, box))
        for boxes in by_name.values():
            if len(boxes) != 2:
                continue
            a, b = boxes
            axis = (math.atan2(b.cy - a.cy, b.cx - a.cx) - profile.seed_angle) % math.pi
            yield IndexSample(frame, a, axis=axis, partner=(b.cx, b.cy))
            yield IndexSample(frame, b, axis=axis, partner=(a.cx, a.cy))


def _axis_error(estimate: float, truth: float) -> float:
    """Degrees between two axes, either way round: 0 to 90."""
    difference = (estimate - truth) % math.pi
    return math.degrees(min(difference, math.pi - difference))


def orientation_rows(samples: list[IndexSample], set_name: str, bank, profile) -> list[list[str]]:
    """One row per method: see ORIENTATION_COLUMNS."""
    from cardReader.cardGeometry import predict_opposite_seed
    from cardReader.seedOrientation import METHODS, orientation
    rows = []
    for method in METHODS:
        errors, facing, judged, seconds = [], 0, 0, 0.0
        for sample in samples:
            start = time.perf_counter()
            estimate = orientation(sample.frame, sample.det, method, bank)
            seconds += time.perf_counter() - start
            if estimate is None:
                continue
            truth = sample.angle if sample.angle is not None else sample.axis
            errors.append(_axis_error(estimate.angle, truth))
            if not estimate.directed:
                continue
            judged += 1
            if sample.angle is not None:
                facing += _axis_error(estimate.angle / 2, truth / 2) <= 15  # within 30 degrees, facing the same way
            else:
                span = math.dist((sample.det.cx, sample.det.cy), sample.partner)
                (guess,) = predict_opposite_seed((sample.det.cx, sample.det.cy), profile, span, estimate.angle, True)
                facing += math.dist((guess.x, guess.y), sample.partner) <= profile.tolerance * span
        p50, p90 = (np.percentile(errors, [50, 90]) if errors else (float("nan"), float("nan")))
        share = f"{100 * facing / judged:.0f}%" if judged else "-"
        ms = 1000 * seconds / max(len(samples), 1)
        rows.append([set_name, method, str(len(samples)), str(len(errors)), f"{p50:.1f}", f"{p90:.1f}", share,
                     f"{ms:.2f}"])
    return rows


def orientation_report(args: argparse.Namespace):
    from cardReader.seedOrientation import TemplateBank
    profile = settings.card_profile()
    art_dir = settings.PROJECT_ROOT / settings.CARD_ART_DIR
    bank = TemplateBank.from_card_art(art_dir)
    synthetic = list(synthetic_index_samples(art_dir, args.synthetic))
    real = list(real_index_samples(settings.PROJECT_ROOT / ORIENTATION_DATA, profile, args.limit))
    lines = [ORIENTATION_COLUMNS] + orientation_rows(synthetic, "synthetic", bank, profile) + \
        orientation_rows(real, "real", bank, profile)
    print(f"profile {profile.name}: seed angle {math.degrees(profile.seed_angle):.1f} degrees")
    print(_aligned(lines))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            csv.writer(f).writerows(lines)


CALIBRATION_LEVELS = ("1", "0.6", "1.8", "gain1.6", "flat0.55")
ECE_BINS = 15
SCORE_FLOOR = 1e-4  # a class score below this counts as this, so no read rules a name out for good


@dataclass
class Read:
    """One box matched to one labelled corner, at one level."""
    image: int
    corner: int        # the labelled corner's index in its image
    truth: str
    level: str
    label: str
    conf: float
    scores: np.ndarray  # every class score, in CLASSES order


def scored_reads(detector, data_yaml: Path, limit: int | None, levels=CALIBRATION_LEVELS) -> list[Read]:
    """Every validation box matched to a labelled corner, with its class scores, at each level."""
    reads = []
    for image_index, (_, image, labels) in enumerate(val_samples(data_yaml, limit)):
        for level in levels:
            boxes = detector.scored(relight(image, level))
            for label_index, box_index in match(labels, [det for det, _ in boxes]):
                det, scores = boxes[box_index]
                reads.append(Read(image_index, label_index, labels[label_index].name, level, det.label, det.conf,
                                  scores))
    return reads


def calibration_metrics(conf: np.ndarray, right: np.ndarray) -> dict[str, float]:
    """Accuracy, ECE over ECE_BINS equal bins, Brier score, and NLL of probabilities conf of being right."""
    conf = np.clip(conf, 1e-6, 1 - 1e-6)
    bins = np.minimum((conf * ECE_BINS).astype(int), ECE_BINS - 1)
    ece = sum(abs(conf[bins == b].mean() - right[bins == b].mean()) * (bins == b).mean()
              for b in range(ECE_BINS) if (bins == b).any())
    return {"accuracy": float(right.mean()), "ECE": float(ece), "Brier": float(np.mean((conf - right) ** 2)),
            "NLL": float(-np.mean(right * np.log(conf) + (1 - right) * np.log(1 - conf)))}


def _logit(conf: np.ndarray) -> np.ndarray:
    conf = np.clip(conf, 1e-6, 1 - 1e-6)
    return np.log(conf / (1 - conf))


def fit_platt(conf: np.ndarray, right: np.ndarray, steps: int = 50):
    """Platt scaling: sigmoid(a * logit(conf) + b), fitted by Newton's method. Returns the mapping."""
    x = _logit(conf)
    a, b = 1.0, 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(a * x + b)))
        gradient = np.array([np.sum((p - right) * x), np.sum(p - right)])
        w = p * (1 - p) + 1e-9
        hessian = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]]) + 1e-6 * np.eye(2)
        a, b = np.array([a, b]) - np.linalg.solve(hessian, gradient)
    return lambda c: 1 / (1 + np.exp(-(a * _logit(c) + b)))


def fit_isotonic(conf: np.ndarray, right: np.ndarray):
    """Isotonic regression by pooling adjacent violators: the non-decreasing step function of conf nearest
    the outcomes. Returns the mapping, interpolated between steps."""
    order = np.argsort(conf)
    blocks = []  # [mean, weight, first x]
    for x, y in zip(conf[order], right[order].astype(float), strict=True):
        blocks.append([y, 1.0, x])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, _ = blocks.pop()
            m1, w1, x1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, x1])
    knots, values = np.array([b[2] for b in blocks]), np.array([b[0] for b in blocks])
    return lambda c: np.interp(c, knots, values)


def fuse(reads: list[Read], method: str, weight: float = 1.0) -> tuple[str, np.ndarray | None]:
    """The fused name of reads of one corner, and for log-score fusion the fused distribution.
    vote: the most read name (the tracker's way), ties to the higher summed confidence. log: the sum of
    weight times each read's log score, normalised (naive Bayes from a flat prior). sum: the summed scores."""
    if method == "vote":
        counts = Counter(read.label for read in reads)
        best = max(counts, key=lambda name: (counts[name], sum(r.conf for r in reads if r.label == name)))
        return best, None
    stacked = np.vstack([read.scores for read in reads])
    if method == "sum":
        return CLASSES[int(np.argmax(stacked.sum(axis=0)))], None
    logs = weight * np.log(np.clip(stacked, SCORE_FLOOR, 1)).sum(axis=0)
    posterior = np.exp(logs - logs.max())
    posterior /= posterior.sum()
    return CLASSES[int(np.argmax(posterior))], posterior


def calibration_report(reads: list[Read]) -> str:
    """The calibration and fusion tables (see the module docstring)."""
    plain = [read for read in reads if read.level == "1"]
    lines = [f"{len(plain)} boxes on corners of {len({r.image for r in plain})} photos; mean sum of a box's "
             f"class scores {np.mean([r.scores.sum() for r in plain]):.3f}", ""]
    half = max(r.image for r in plain) // 2
    fit = [r for r in plain if r.image <= half]
    test = [r for r in plain if r.image > half]
    conf_fit, right_fit = np.array([r.conf for r in fit]), np.array([r.label == r.truth for r in fit], float)
    conf_test, right_test = np.array([r.conf for r in test]), np.array([r.label == r.truth for r in test], float)
    table = [["confidence, second half", "accuracy", "ECE", "Brier", "NLL"]]
    for name, mapping in (("raw", lambda c: c), ("Platt", fit_platt(conf_fit, right_fit)),
                          ("isotonic", fit_isotonic(conf_fit, right_fit))):
        m = calibration_metrics(mapping(conf_test), right_test)
        table.append([name, f"{m['accuracy']:.3f}", f"{m['ECE']:.4f}", f"{m['Brier']:.4f}", f"{m['NLL']:.4f}"])
    lines += [_aligned(table), ""]
    reliability = [["raw confidence", "boxes", "right"]]
    for low in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        inside = [r for r in plain if low <= r.conf < low + 0.1]
        if inside:
            reliability.append([f"{low:.1f}-{low + 0.1:.1f}", str(len(inside)),
                                f"{np.mean([r.label == r.truth for r in inside]):.3f}"])
    lines += [_aligned(reliability), ""]
    groups: dict = {}
    for read in reads:
        groups.setdefault((read.image, read.corner), []).append(read)
    fused = [["fusion over levels", "corners", "accuracy", "NLL"]]
    for name, method, weight in (("vote", "vote", 1.0), ("log scores", "log", 1.0),
                                 ("log scores, tempered 0.5", "log", 0.5), ("sum of scores", "sum", 1.0)):
        right, nll = [], []
        for group in groups.values():
            label, posterior = fuse(group, method, weight)
            right.append(label == group[0].truth)
            if posterior is not None:
                nll.append(-math.log(max(posterior[CLASSES.index(group[0].truth)], 1e-12)))
        fused.append([name, str(len(groups)), f"{np.mean(right):.4f}", f"{np.mean(nll):.3f}" if nll else "-"])
    lines.append(_aligned(fused))
    disagree = [g for g in groups.values() if len({r.label for r in g}) > 1]
    lines.append(f"corners whose reads disagree: {len(disagree)} of {len(groups)}")
    return "\n".join(lines)


NMS_VARIANTS = (("agnostic", 0.3), ("agnostic", 0.5), ("agnostic", 0.7), ("agnostic", 0.9), ("class-aware", 0.7),
                ("soft", 0.5))  # (kind, IoU threshold; for soft-NMS the Gaussian's sigma)


def soft_nms(boxes: np.ndarray, scores: np.ndarray, sigma: float, floor: float) -> list[int]:
    """Gaussian soft-NMS: take the best box, lower every other box's score by exp(-IoU^2 / sigma) with it,
    and repeat; boxes whose score falls below floor are dropped. Returns the kept indices, best first."""
    scores = scores.copy()
    alive = list(np.nonzero(scores >= floor)[0])
    kept = []
    while alive:
        best = max(alive, key=lambda i: scores[i])
        kept.append(best)
        alive.remove(best)
        for i in alive:
            scores[i] *= math.exp(-_iou(boxes[best], boxes[i]) ** 2 / sigma)
        alive = [i for i in alive if scores[i] >= floor]
    return kept


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms_variant(detector, raw, input_shape, frame_shape, kind: str, threshold: float) -> list[Detection]:
    """The boxes one suppression variant keeps from a frame's raw predictions, in frame pixels."""
    from ultralytics.utils import nms, ops
    if kind == "soft":
        rows = raw[0].T.float().cpu()
        scores, classes = rows[:, 4:].max(dim=1)
        boxes = ops.xywh2xyxy(rows[:, :4])
        candidates = np.nonzero((scores >= detector.conf).numpy())[0]
        kept = soft_nms(boxes[candidates].numpy(), scores[candidates].numpy(), threshold, detector.conf)
        picked = candidates[kept]
        xyxy, conf, cls = boxes[picked], scores[picked].numpy(), classes[picked].numpy()
    else:
        out = nms.non_max_suppression(raw, detector.conf, threshold, agnostic=kind == "agnostic", max_det=300)[0]
        xyxy, conf, cls = out[:, :4], out[:, 4].cpu().numpy(), out[:, 5].cpu().numpy()
    if len(conf) == 0:
        return []
    frame_boxes = detector.to_frame(xyxy, input_shape, frame_shape)
    return [Detection(detector.model.names[int(c)], float(p), (x1 + x2) / 2, (y1 + y2) / 2, (x1, y1, x2, y2))
            for (x1, y1, x2, y2), p, c in zip(frame_boxes, conf, cls, strict=True)]


def nms_report(detector, data_yaml: Path, limit: int | None) -> str:
    """Found, right, extra boxes, corners holding two boxes or more, and corners left without a box,
    per suppression variant, over the validation photos."""
    totals = {variant: Counter() for variant in NMS_VARIANTS}
    for _, image, labels in val_samples(data_yaml, limit):
        raw, input_shape = detector.raw_predictions(image)
        for variant in NMS_VARIANTS:
            dets = nms_variant(detector, raw, input_shape, image.shape, *variant)
            found, right, extra = score(labels, dets)
            doubled = sum(1 for label in labels
                          if sum(math.dist((d.cx, d.cy), (label.cx, label.cy)) <= MATCH_FRACTION * max(label.w, label.h)
                                 for d in dets) >= 2)
            totals[variant].update(labelled=len(labels), found=found, right=right, extra=extra, doubled=doubled)
    lines = [["NMS", "threshold", "labelled", "found %", "right %", "extra", "corners with 2+ boxes", "missed"]]
    for (kind, threshold), t in totals.items():
        lines.append([kind, f"{threshold:g}", str(t["labelled"]), f"{100 * t['found'] / t['labelled']:.2f}",
                      f"{100 * t['right'] / t['labelled']:.2f}", str(t["extra"]), str(t["doubled"]),
                      str(t["labelled"] - t["found"])])
    return _aligned(lines)


def _level_arg(text: str) -> str:
    try:
        parse_level(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(settings.PROJECT_ROOT / settings.DATASET_DIR / "realVal.yaml"),
                    help="dataset yaml whose val images are scored (default: the real validation photos)")
    ap.add_argument("--model", default=settings.MODEL_PATH)
    ap.add_argument("--imgsz", type=int, default=settings.INPUT_SIZE)
    ap.add_argument("--device", default=None, help="mps, cuda, or cpu (default: mps, else cuda, else cpu)")
    ap.add_argument("--levels", type=_level_arg, nargs="+", default=list(LEVELS),
                    help="gammas (above 1 darker, below 1 brighter), gain<g> (overexposed), flat<c> (hazy)")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--limit", type=int, default=None, help="only the first this many images, for a quick run")
    ap.add_argument("--csv", default=None, help="also write the rows to this CSV file")
    ap.add_argument("--confusions", action="store_true",
                    help="list every wrong-name box on the unchanged photos instead (CSV default: the run folder)")
    ap.add_argument("--focus", type=focus_arg, default=list(settings.FOCUS_CLASSES),
                    help="with --confusions: the cards the focus table covers, comma-separated, such as AD,9S "
                         "(default: FOCUS_CLASSES in settings.py)")
    ap.add_argument("--orientation", action="store_true",
                    help="score the seed orientation methods instead (no detector): synthetic and real index boxes")
    ap.add_argument("--synthetic", type=int, default=400, help="with --orientation: synthetic index boxes to make")
    ap.add_argument("--nms", action="store_true",
                    help="score non-maximum suppression variants on the validation photos")
    ap.add_argument("--calibration", action="store_true",
                    help="score the model's confidence as a probability, and fusing reads across relit copies")
    args = ap.parse_args()
    try:
        settings.validate(settings)
    except ValueError as error:
        raise SystemExit(error) from None
    if args.orientation:
        orientation_report(args)
        return

    from cardReader.detector import Detector
    detector = Detector(args.model, args.imgsz, settings.CONFIDENCE, args.device, iou=settings.NMS_IOU)
    if args.calibration:
        print(calibration_report(scored_reads(detector, Path(args.data), args.limit)))
        return
    if args.nms:
        live = Detector(args.model, args.imgsz, min(settings.SUSTAIN_CONFIDENCE, settings.CONFIDENCE), args.device,
                        iou=settings.NMS_IOU)
        print(nms_report(live, Path(args.data), args.limit))
        return
    if args.confusions:
        list_confusions(args, detector)
        return
    samples = val_images(Path(args.data), args.limit)
    first = next(samples, None)
    if first is None:
        raise SystemExit(f"no validation images listed in {args.data}")
    detector(first[0])  # the first call loads the model onto the device; keep it out of the times
    print(f"model {args.model} at imgsz {args.imgsz}, "
          f"levels {' '.join(args.levels)}, modes {' '.join(args.modes)}")
    tallies = run(itertools.chain([first], samples), detector, args.levels, args.modes)
    print(f"{next(iter(tallies.values())).images} images")
    print(table(tallies))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            writer.writerows(rows(tallies))
        print(f"rows written to {args.csv}")


if __name__ == "__main__":
    main()
