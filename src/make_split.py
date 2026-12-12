"""Assign every recording to train / val / test, separately inside each style.

Usage: python src/make_split.py            show the split, change nothing
       python src/make_split.py --write    also save it to metadata/recordings.csv

Per style: 2 train, 1 val, 1 test (the rest of a larger style goes to train).
Recordings the model has already seen (ALWAYS_TRAIN) are fixed in train.
The others are shuffled with a fixed seed, so the split is random (not chosen
by how well the pipeline works on a recording) and the same on every run.
Once written, do not change it: the test recordings must stay unseen.
"""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

RECORDINGS = Path("metadata/recordings.csv")
SEED = 2026
ALWAYS_TRAIN = {"rec01", "rec02"}  # used to train the first model
PLAN = ["test", "val", "train", "train"]  # filled from the shuffled list


def make_split(rows):
    by_style = defaultdict(list)
    for row in rows:
        by_style[row["style"].strip()].append(row["id"].strip())
    rng = random.Random(SEED)
    split = {}
    for style in sorted(by_style):
        fixed = sorted(r for r in by_style[style] if r in ALWAYS_TRAIN)
        free = sorted(r for r in by_style[style] if r not in ALWAYS_TRAIN)
        rng.shuffle(free)
        slots = PLAN[:max(0, len(PLAN) - len(fixed))]  # fixed ones take train slots
        for i, rec in enumerate(free):
            split[rec] = slots[i] if i < len(slots) else "train"
        for rec in fixed:
            split[rec] = "train"
    return split


def main(args):
    with open(RECORDINGS, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [r for r in reader if r["id"].strip()]
    split = make_split(rows)
    for row in sorted(rows, key=lambda r: (r["style"], split[r["id"].strip()])):
        print(f"   {row['style']:8} {split[row['id'].strip()]:6} {row['id']}  "
              f"{(row.get('notes') or '').split(';')[0]}")
    if "--write" in args:
        for row in rows:
            row["split"] = split[row["id"].strip()]
        with open(RECORDINGS, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved to {RECORDINGS}")
    else:
        print("(preview only, add --write to save)")


if __name__ == "__main__":
    main(sys.argv[1:])
