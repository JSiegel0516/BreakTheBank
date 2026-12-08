"""Measuring a run: per-stage latency statistics, peak memory, and the environment it ran in.

    python read.py --source clip.mp4 --no-display --profile profile.json   # every stage of the live loop
    python replay.py clip.jsonl                                            # the reader alone, with peak memory

stage_statistics turns the milliseconds each stage took per frame into mean, median, p95 and worst, and
each stage's share of the whole frame. run_environment records what a benchmark needs to be repeated:
the repository revision, the hardware, and the library versions.
"""
from __future__ import annotations

import platform
import statistics
import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent


def stage_statistics(samples: dict[str, list[float]], whole: str = "frame") -> dict[str, dict[str, float]]:
    """For each stage's milliseconds: mean, median, p95, worst, and its mean's share of the `whole` stage's
    mean (None without that stage). Stages with no samples are left out."""
    whole_mean = statistics.fmean(samples[whole]) if samples.get(whole) else None
    table = {}
    for stage, values in samples.items():
        if not values:
            continue
        ordered = sorted(values)
        mean = statistics.fmean(ordered)
        table[stage] = {"mean": mean, "median": statistics.median(ordered),
                        "p95": ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))],
                        "max": ordered[-1], "share": mean / whole_mean if whole_mean else None}
    return table


def peak_memory_mb() -> float | None:
    """The process's peak resident memory in MB, or None where the resource module is missing (Windows)."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KiB on Linux


def cpu_seconds() -> float | None:
    """User plus system CPU seconds this process has used, on every core; None without the resource module."""
    try:
        import resource
    except ImportError:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def gpu_memory_mb() -> float | None:
    """Memory torch holds on the Apple GPU, in MB; None without one. (GPU utilisation needs root on macOS,
    through powermetrics, so it is not measured.)"""
    import torch
    if not torch.backends.mps.is_available():
        return None
    return torch.mps.driver_allocated_memory() / 2**20


def run_environment() -> dict[str, str]:
    """The repository revision (with "+changes" when the working tree differs from it), the machine, and
    the versions of Python and the libraries the pipeline uses."""
    import cv2
    import numpy
    import torch
    mac_version = platform.mac_ver()[0]
    system = f"macOS {mac_version}" if mac_version else f"{platform.system()} {platform.release()}"
    environment = {"revision": _git_revision(), "os": system, "machine": _machine(),
                   "python": platform.python_version(), "torch": torch.__version__, "opencv": cv2.__version__,
                   "numpy": numpy.__version__}
    try:
        import ultralytics
        environment["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    return environment


def _git_revision() -> str:
    try:
        revision = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY, capture_output=True,
                                  text=True, check=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPOSITORY,
                                 capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return revision + ("+changes" if changed else "")


def _machine() -> str:
    """The processor and memory: from sysctl on macOS, else platform's processor name."""
    if sys.platform == "darwin":
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  check=True).stdout.strip()
            memory = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                        check=True).stdout)
            return f"{chip}, {memory / 2**30:.0f} GB"
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()
