"""Compare the system's notes with the hand-made ground truth.

Usage: python src/evaluate.py metadata/ground_truth/rec01.csv outputs/rec01/notes.csv
Two ways to count a note as correct (true positive):
  by position - measure, column, string and fret all agree. Strict: one lost
                or doubled measure makes every later note wrong.
  aligned     - the columns of the whole song are lined up in order first
                (like a text diff, see align_columns), then string and fret
                must agree inside matched columns. One lost measure then costs
                only its own notes. This is the main score.
Prints precision, recall, F1 and the measures that differ.
"""
import sys
from collections import Counter, defaultdict

from dataset import read_csv


def load(path):
    return [r for r in read_csv(path) if r.get("measure")]  # skip blank lines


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


def song_columns(rows, technique=False):
    """The song as a list of columns in playing order; a column is the
    sorted tuple of its notes (string, fret[, technique])."""
    columns = defaultdict(list)
    for r in rows:
        columns[(int(r["measure"]), int(r["column"]))].append(key(r, technique)[2:])
    return [tuple(sorted(columns[c])) for c in sorted(columns)]


def common_notes(a, b):
    return sum((Counter(a) & Counter(b)).values())


def align_columns(truth, predicted):
    """Pair truth and system columns in order so that the number of shared
    notes is as large as possible (dynamic programming, like a text diff:
    a column may also stay unpaired = missed or extra). Returns shared notes."""
    n, m = len(truth), len(predicted)
    best = [[0] * (m + 1) for _ in range(n + 1)]  # best[i][j]: first i vs first j
    for i in range(1, n + 1):
        row, above = best[i], best[i - 1]
        for j in range(1, m + 1):
            pair = above[j - 1] + common_notes(truth[i - 1], predicted[j - 1])
            row[j] = max(pair, above[j], row[j - 1])
    return best[n][m]


def aligned_scores(truth, predicted, technique=False):
    hits = align_columns(song_columns(truth, technique),
                         song_columns(predicted, technique))
    precision = hits / max(1, len(predicted))
    recall = hits / max(1, len(truth))
    f1 = 2 * hits / max(1, len(truth) + len(predicted))
    return hits, precision, recall, f1


def main(truth_path, predicted_path):
    truth, predicted = load(truth_path), load(predicted_path)
    print(f"ground truth: {len(truth)} notes, system: {len(predicted)} notes")
    for method, score in [("aligned", aligned_scores), ("by position", scores)]:
        for label, with_technique in [("notes", False), ("notes + technique", True)]:
            hits, p, r, f1 = score(truth, predicted, with_technique)
            print(f"{method:11s} {label:18s} correct {hits:4d}   "
                  f"P {p:.3f}  R {r:.3f}  F1 {f1:.3f}")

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
