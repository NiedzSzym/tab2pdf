"""The whole pipeline in one command: video -> PDF.

Usage: python src/main.py data/raw/rec01.mp4 ["Song title"] [--from STEP]
Steps, in order: stage2, tiles, detect, assemble, timing, model, pdf
--from STEP starts there and reuses earlier results from outputs/recXX/
(e.g. --from detect skips the slow video part).
If metadata/ground_truth/recXX.csv exists, the notes are also evaluated.
"""
import sys
import time
from pathlib import Path

import assemble
import detect
import evaluate
import make_tiles
import model
import pdf
import stage2
import timing
from config import GROUND_TRUTH, OUTPUTS

STEPS = ["stage2", "tiles", "detect", "assemble", "timing", "model", "pdf"]


def run(video, title="", start="stage2"):
    rec_dir = OUTPUTS / Path(video).stem  # e.g. outputs/rec01
    actions = {
        "stage2": lambda: stage2.main(video),
        "tiles": lambda: make_tiles.main(rec_dir / "strip.png"),
        "detect": lambda: detect.main(rec_dir),
        "assemble": lambda: assemble.main(rec_dir),
        "timing": lambda: timing.main(rec_dir),
        "model": lambda: model.main(rec_dir, title),
        "pdf": lambda: pdf.main(rec_dir, title),
    }
    for step in STEPS[STEPS.index(start):]:
        print(f"\n=== {step} ===")
        began = time.time()
        actions[step]()
        print(f"({time.time() - began:.1f} s)")

    truth = GROUND_TRUTH / f"{rec_dir.name}.csv"
    if truth.exists():
        print("\n=== evaluate ===")
        evaluate.main(truth, rec_dir / "notes.csv")


def main(args):
    start = "stage2"
    if "--from" in args:
        i = args.index("--from")
        start = args[i + 1]
        args = args[:i] + args[i + 2:]
        if start not in STEPS:
            print(f"unknown step {start}, choose one of: {', '.join(STEPS)}")
            return
    if not args:
        print(__doc__)
        return
    run(args[0], args[1] if len(args) > 1 else "", start)


if __name__ == "__main__":
    main(sys.argv[1:])
