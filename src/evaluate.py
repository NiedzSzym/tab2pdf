"""Compare the system's notes with the hand-made ground truth.

Usage: python src/evaluate.py metadata/ground_truth/rec01.csv outputs/rec01/notes.csv
A note counts as correct (true positive) when measure, column, string and
fret all agree. Prints precision, recall, F1 and the measures that differ.
"""
import csv
import sys
from collections import Counter, defaultdict


def load(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("measure")]  # skip blank lines


def key(r, technique=False):
    k = (int(r["measure"]), int(r["column"]), int(r["string"]), r["fret"].upper())
    return k + (r["technique"],) if technique else k


def scores(truth, predicted, technique=False):
    t = Counter(key(r, technique) for r in truth)
    p = Counter(key(r, technique) for r in predicted)
    hits = sum((t & p).values())  # notes present in both
    precision = hits / max(1, len(predicted))
    recall = hits / max(1, len(truth))
    f1 = 2 * hits / max(1, len(truth) + len(predicted))
    return hits, precision, recall, f1


def main(truth_path, predicted_path):
    truth, predicted = load(truth_path), load(predicted_path)
    print(f"ground truth: {len(truth)} notes, system: {len(predicted)} notes")
    for label, with_technique in [("notes", False), ("notes + technique", True)]:
        hits, p, r, f1 = scores(truth, predicted, with_technique)
        print(f"{label:18s} correct {hits:4d}   P {p:.3f}  R {r:.3f}  F1 {f1:.3f}")

    by_measure = defaultdict(lambda: ([], []))
    for r in truth:
        by_measure[int(r["measure"])][0].append(key(r, True)[1:])
    for r in predicted:
        by_measure[int(r["measure"])][1].append(key(r, True)[1:])
    print("\nmeasures that differ (column, string, fret, technique):")
    for m in sorted(by_measure):
        t, p = by_measure[m]
        if sorted(t) != sorted(p):
            print(f"  measure {m}")
            print(f"    truth : {sorted(t)}")
            print(f"    system: {sorted(p)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
