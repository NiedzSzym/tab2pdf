"""Evaluate every recording that has a ground truth file, one table for the thesis.

Usage: python src/evaluate_all.py            test recordings only
       python src/evaluate_all.py --all      every recording with ground truth
Needs: metadata/ground_truth/recXX.csv and outputs/recXX/notes.csv
Result: outputs/eval/results.csv (one row per recording + one per style + total)
Scores are the aligned ones from evaluate.py (columns lined up in order first).
"""
import csv
import sys
from collections import defaultdict

from config import GROUND_TRUTH, OUTPUTS
from dataset import read_recordings, title_of
from evaluate import aligned_scores, load

OUT = OUTPUTS / "eval" / "results.csv"


def row_for(name, style, split, counts):
    """counts: (truth notes, system notes, hits, hits with technique)."""
    truth, system, hits, hits_t = counts
    precision = hits / max(1, system)
    recall = hits / max(1, truth)
    f1 = 2 * hits / max(1, truth + system)
    f1_t = 2 * hits_t / max(1, truth + system)
    return [name, style, split, truth, system, hits, round(precision, 3),
            round(recall, 3), round(f1, 3), round(f1_t, 3)]


def main(args):
    splits = None if "--all" in args else {"test"}
    rows, by_style = [], defaultdict(lambda: [0, 0, 0, 0])
    for rec in read_recordings():
        rec_id, style, split = rec["id"].strip(), rec["style"].strip(), rec["split"].strip()
        truth_path = GROUND_TRUTH / f"{rec_id}.csv"
        notes_path = OUTPUTS / rec_id / "notes.csv"
        if splits and split not in splits:
            continue
        if not truth_path.exists() or not notes_path.exists():
            print(f"   {rec_id}: no ground truth or no notes.csv, skipped")
            continue
        truth, predicted = load(truth_path), load(notes_path)
        hits = aligned_scores(truth, predicted)[0]
        hits_t = aligned_scores(truth, predicted, technique=True)[0]
        counts = (len(truth), len(predicted), hits, hits_t)
        for total in (by_style[style], by_style["all"]):
            for i, value in enumerate(counts):
                total[i] += value
        rows.append(row_for(rec_id, style, split, counts))
        print(f"   {rec_id} ({style}, {title_of(rec)}): F1 {rows[-1][8]}")

    for style in sorted(s for s in by_style if s != "all"):
        rows.append(row_for(f"{style} total", style, "", by_style[style]))
    if rows:
        rows.append(row_for("all", "", "", by_style["all"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["recording", "style", "split", "truth_notes", "system_notes",
                         "correct", "precision", "recall", "f1", "f1_technique"])
        writer.writerows(rows)
    print(f"done, see {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
