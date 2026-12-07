"""Measure a deck's geometry and save it as a profile in cardProfiles.yaml (settings.CARD_PROFILES_FILE).

    python calibrate.py --list                                        # every profile, the active one marked
    python calibrate.py --from-art data/raw/cardArt --name team_deck  # seed and card shape from the card art
    python calibrate.py --from-recording clip.jsonl --name team_deck  # span_per_index from a read.py --record run
    python calibrate.py --from-art data/raw/cardArt --name standard_345 --unlock   # overwrite a locked profile

--from-art reads indexRect.json and the size of the card art train.py --extract-art made. The detector
boxes the rank glyph, the top RANK_SHARE of the index rectangle, so the rank's centre is the seed's
centre; it gives the seed rectangle and the card's outer edge in seed diagonals. It cannot give
span_per_index: the detector's box covers the rank only, about half the art's index rectangle.

--from-recording measures span_per_index on what the detector really boxes: on every frame, each face
name with exactly two boxes is taken as one card's two seeds, and their distance is divided by the
boxes' longer side. The median of at least MIN_SAMPLES such pairs is saved. Record a clip with a few
cards lying still, both corners in view.

Both keep the profile's other values when it already exists. A locked profile is changed only with
--unlock. Set CARD_PROFILE in settings.py to use a profile.
"""
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

import cv2

import settings
from cardReader.cardGeometry import CardProfile, index_length, load_profiles, lone_pairs, save_profiles
from cardReader.detectionLog import read_recording
from cardReader.seedOrientation import RANK_SHARE

MIN_SAMPLES = 30


def profile_from_art(art_dir: Path, base: CardProfile) -> CardProfile:
    """base with its seed and card shape measured from the card art in art_dir."""
    rect = json.loads((art_dir / "indexRect.json").read_text())
    art = next(iter(sorted(art_dir.glob("*.png"))), None)
    if art is None:
        raise ValueError(f"{art_dir} holds no card art (.png)")
    height, width = cv2.imread(str(art), cv2.IMREAD_UNCHANGED).shape[:2]
    seed_x = (rect["x"] + rect["w"] / 2) * width                  # the top-left rank's centre, in art pixels
    seed_y = (rect["y"] + RANK_SHARE * rect["h"] / 2) * height
    seed_w, seed_h = width - 2 * seed_x, height - 2 * seed_y
    span = (seed_w ** 2 + seed_h ** 2) ** 0.5
    note = f"seed and card shape from {art_dir} ({width}x{height} art)"
    return replace(base, seed_width=seed_w / span, seed_height=seed_h / span, card_width=width / span,
                   card_height=height / span, note=_joined(base.note, note))


def span_per_index_samples(path: Path, min_conf: float) -> list[float]:
    """Seed distance over index length for every lone pair (one name, two boxes) in a recording."""
    samples = []
    for frame in read_recording(path).frames:
        for a, b in lone_pairs(frame.detections, min_conf):
            length = (index_length(a) + index_length(b)) / 2
            if length > 0:
                samples.append(((a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2) ** 0.5 / length)
    return samples


def _joined(old: str, new: str) -> str:
    kept = [part for part in old.split("; ") if part and part.split(" from ")[0] != new.split(" from ")[0]]
    return "; ".join([*kept, new])


def main():
    ap = argparse.ArgumentParser(description="Measure a deck profile and save it to the profiles file.")
    ap.add_argument("--list", action="store_true", help="list the profiles and stop")
    ap.add_argument("--from-art", type=Path,
                    help="card art folder (train.py --extract-art): the seed and card shape")
    ap.add_argument("--from-recording", type=Path, help="read.py --record file for span_per_index")
    ap.add_argument("--name", help="profile to create or update")
    ap.add_argument("--unlock", action="store_true", help="allow changing a locked profile")
    ap.add_argument("--file", type=Path, default=Path(settings.__file__).resolve().parent / settings.CARD_PROFILES_FILE,
                    help="profiles file (default: CARD_PROFILES_FILE in settings.py)")
    args = ap.parse_args()
    try:
        profiles = load_profiles(args.file) if args.file.exists() else {}
    except ValueError as error:
        raise SystemExit(error) from None
    if args.list:
        for name, profile in profiles.items():
            active = " (active)" if name == settings.CARD_PROFILE else ""
            locked = ", locked" if profile.locked else ""
            ratio = "not calibrated" if profile.span_per_index is None else f"{profile.span_per_index:g}"
            print(f"{name}{active}: seed {profile.seed_width:.3f} x {profile.seed_height:.3f}, "
                  f"card {profile.card_width:.3f} x {profile.card_height:.3f}, span_per_index {ratio}{locked}")
        return
    if not args.name or not (args.from_art or args.from_recording):
        ap.error("give --name and --from-art and/or --from-recording, or --list")
    base = profiles.get(args.name)
    if base is not None and base.locked and not args.unlock:
        raise SystemExit(f"{args.name} is locked; add --unlock to change it, or save under another --name")
    base = base or replace(profiles.get("standard_345") or CardProfile("standard_345", 0.6, 0.8, 0.76, 1.13),
                           name=args.name, locked=False, note="")
    try:
        profile = profile_from_art(args.from_art, base) if args.from_art else base
        if args.from_recording:
            samples = span_per_index_samples(args.from_recording, settings.CONFIDENCE)
            if len(samples) < MIN_SAMPLES:
                raise ValueError(f"{args.from_recording}: {len(samples)} lone pairs, need {MIN_SAMPLES}: record cards "
                                 "lying still with both corners in view")
            deciles = statistics.quantiles(samples, n=10)
            ratio = statistics.median(samples)
            print(f"span_per_index {ratio:.2f} from {len(samples)} pairs (10% {deciles[0]:.2f}, 90% {deciles[-1]:.2f})")
            profile = replace(profile, span_per_index=round(ratio, 2),
                              note=_joined(profile.note, f"span_per_index from {args.from_recording}"))
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(error) from None
    problems = profile.problems()
    if problems:
        raise SystemExit(f"{args.name}: " + "; ".join(problems))
    profiles[args.name] = profile
    save_profiles(args.file, profiles)
    print(f"saved {args.name} to {args.file}")


if __name__ == "__main__":
    main()
