"""Give every note a time: when was it played in the video?

Idea: every view sits at a known place on the strip (views.csv, offset_px),
so a playhead x seen in a view is also a place on the strip:
    strip x = view offset + playhead x in the view.
All playhead samples together give one rising curve "strip x -> time".
A note at strip x is played when the playhead passes x: we read the time
off that curve (linear interpolation between the two nearest samples).

Two versions, so we can compare them (ablation):
  time_s       - with the playhead (playhead.csv)
  time_views_s - without it: each view's new part is spread evenly over
                 the time the view was on screen (views.csv only)

Usage: python src/timing.py outputs/rec01
Needs: views.csv, playhead.csv (stage2.py), notes.csv and bars.csv (assemble.py)
Result: notes.csv with time_s and time_views_s filled in,
        measures.csv with the start and end time of every measure
"""
import csv
import statistics
import sys
from pathlib import Path

import numpy as np



def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def playhead_curve(views, playhead):
    """(strip xs, times) of every playhead sample, sorted by time."""
    offsets = {int(v["view"]): int(v["offset_px"]) for v in views}
    xs = [offsets[int(p["view"])] + float(p["x"]) for p in playhead]
    times = [float(p["time_s"]) for p in playhead]
    return xs, times


def views_curve(views):
    """(strip xs, times) without the playhead: the part of a view that the
    previous view did not show yet is played from start_s to end_s."""
    xs, times = [], []
    previous_right = None
    for v in views:
        left = int(v["offset_px"])
        right = left + int(v["width_px"])
        if previous_right is not None:
            left = max(left, previous_right)  # skip the overlap
        xs += [left, right]
        times += [float(v["start_s"]), float(v["end_s"])]
        previous_right = right
    return xs, times


def time_at(x, xs, times):
    """Time when the strip position x is reached (linear interpolation)."""
    return float(np.interp(x, xs, times))


def measure_lengths(notes, key):
    """Seconds from the first note of a measure to the first note of the next."""
    starts = {}
    for n in notes:
        m = int(n["measure"])
        starts[m] = min(starts.get(m, float("inf")), float(n[key]))
    ordered = [starts[m] for m in sorted(starts)]
    return [b - a for a, b in zip(ordered, ordered[1:])]


def main(rec_dir):
    rec_dir = Path(rec_dir)
    views = read_csv(rec_dir / "views.csv")
    playhead = read_csv(rec_dir / "playhead.csv")
    notes = read_csv(rec_dir / "notes.csv")
    if not notes or "x" not in notes[0]:
        print("notes.csv has no x column: run assemble.py again first")
        return

    curves = {"time_s": playhead_curve(views, playhead),
              "time_views_s": views_curve(views)}

    # Notes in one column are played together: give them one shared x.
    columns = {}
    for n in notes:
        columns.setdefault((n["measure"], n["column"]), []).append(float(n["x"]))
    for n in notes:
        x = statistics.mean(columns[(n["measure"], n["column"])])
        for key, (xs, times) in curves.items():
            n[key] = round(time_at(x, xs, times), 3)

    fields = list(notes[0].keys())
    with open(rec_dir / "notes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(notes)

    # Measure m lies between bar line m-1 and bar line m (bar 0 = staff start).
    # bars.csv comes from assemble.py, in original strip px like views.csv.
    bars = [float(r["x"]) for r in read_csv(rec_dir / "bars.csv")]
    xs, times = curves["time_s"]
    with open(rec_dir / "measures.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["measure", "start_s", "end_s", "x0", "x1"])
        for m, (x0, x1) in enumerate(zip(bars, bars[1:]), start=1):
            writer.writerow([m, round(time_at(x0, xs, times), 3),
                             round(time_at(x1, xs, times), 3),
                             round(x0, 1), round(x1, 1)])

    # A check that needs no ground truth: at a steady tempo every measure
    # lasts about the same time. Spread = how much the lengths differ.
    print(f"{len(notes)} notes, {len(playhead)} playhead samples")
    for key in curves:
        lengths = measure_lengths(notes, key)
        median = statistics.median(lengths)
        spread = statistics.pstdev(lengths) / median
        odd = sum(1 for d in lengths if abs(d - median) > 0.25 * median)
        print(f"{key:13s} measure length: median {median:.2f} s, "
              f"spread {spread:.1%}, {odd} of {len(lengths)} off by >25%")
    print(f"{len(bars) - 1} measures")
    print(f"done, see {rec_dir}/notes.csv and measures.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/rec01")
