"""Replay exported recordings with the replay.py of one phase's code, for replay.py --phases.

replay.py --phases checks each phase's merge commit out in a temporary git worktree and runs this file there,
so `import replay` finds that phase's code, not today's:

    cd <worktree> && python -c "import runpy; runpy.run_path('<this file>', run_name='__main__')" IN OUT

It uses only what every phase since Phase 00 has: replay.replay(recording, decks), the reader's counted
cards and the trace's dataclasses. From Phase 02 on, replay() also takes the scene's deck profile; before it,
the tracker used a fixed span of 7.2 index lengths, which is what the scenes assume.

IN holds manifest.json ({"runs": [{"file", "decks", "span_per_index"}]}, span_per_index "settings" for a live
recording, and "plain_file" for a copy without glyph angles, read by phases from before angles) and the
recordings. OUT gets one JSONL file per recording: {"counted": [...]} first, then each
frame's trace as a dict.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import sys
from pathlib import Path


def main(inputs: Path, outputs: Path):
    import replay
    from cardReader.cards import Detection
    from cardReader.detectionLog import read_recording
    takes_profile = "profile" in inspect.signature(replay.replay).parameters
    reads_angles = "angle" in {item.name for item in dataclasses.fields(Detection)}
    outputs.mkdir(parents=True, exist_ok=True)
    for run in json.loads((inputs / "manifest.json").read_text())["runs"]:
        recording = read_recording(inputs / (run["file"] if reads_angles else run.get("plain_file", run["file"])))
        options = {}
        if takes_profile and run["span_per_index"] != "settings":
            from cardReader.cardGeometry import STANDARD_345
            options["profile"] = dataclasses.replace(STANDARD_345, span_per_index=run["span_per_index"])
        result = replay.replay(recording, run["decks"], **options)
        with open(outputs / run["file"], "w") as file:
            file.write(json.dumps({"counted": result.reader.counted_cards()}) + "\n")
            for trace in result.traces:
                file.write(json.dumps(dataclasses.asdict(trace), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
