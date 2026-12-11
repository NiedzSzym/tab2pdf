"""Turn raw YOLO detections into notes (the same format as the ground truth).
 
Step 1: assign each symbol to its string, drop what is not on the staff
        (e.g. measure numbers) and remove duplicate boxes  -> symbols.csv
Step 2: build notes: two-digit frets, brackets, slides, slurs (h/p),
        measures and columns                                -> notes.csv
 
Usage: python src/assemble.py outputs/rec01
Needs: outputs/recXX/detections.csv (detect.py), tiles/tiles.csv, strip.png
Result: outputs/recXX/symbols.csv, notes.csv, bars.csv and assemble_preview/
"""
import csv
import sys
from pathlib import Path
 
import cv2
 
from bars import find_bars
from detect import read_tiles
from imgio import load_image, save_image
from make_tiles import find_strip_strings
from normalize import normalize
 
MAX_DISTANCE = 0.5  # a symbol's centre may be at most half a gap from its string
MIN_OVERLAP = 0.5   # boxes sharing >50% of the smaller one are duplicates
ARC_CLASSES = {"slur"}  # arcs lie above/below the digits, not on a string
DIGITS = set("0123456789")
MERGE_GAP = 0.25    # digits closer than 1/4 gap form one fret, e.g. 1+2 -> 12
SAME_COLUMN = 0.5   # notes closer than half a gap in x are played together
 
 
def overlap(a, b):
    """Intersection area divided by the area of the smaller box."""
    width = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
    height = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((a["x1"] - a["x0"]) * (a["y1"] - a["y0"]),
                  (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]))
    return width * height / smaller
 
 
def assign_strings(detections, strings):
    """Set d['string'] (1..6, or 0 for arcs); return (kept, rejected)."""
    gap = (strings[-1] - strings[0]) / 5
    kept, rejected = [], []
    for d in detections:
        cy = (d["y0"] + d["y1"]) / 2
        d["y"] = cy
        if d["class"] in ARC_CLASSES:
            # Arcs: only check that they are near the staff at all.
            inside = strings[0] - 1.5 * gap <= cy <= strings[-1] + gap
            d["string"] = 0
            (kept if inside else rejected).append(d)
            continue
        distances = [abs(cy - y) for y in strings]
        nearest = distances.index(min(distances))
        d["string"] = nearest + 1  # string 1 = high e (top)
        if distances[nearest] <= MAX_DISTANCE * gap:
            kept.append(d)
        else:
            rejected.append(d)
    return kept, rejected
 
 
def remove_duplicates(symbols):
    """On one string, of two strongly overlapping boxes keep the surer one."""
    kept, dropped = [], []
    for d in sorted(symbols, key=lambda d: -d["conf"]):  # surest first
        same_place = [k for k in kept
                      if k["string"] == d["string"] and overlap(k, d) > MIN_OVERLAP]
        (dropped if same_place else kept).append(d)
    return kept, dropped
 
 
def make_notes(symbols, strings):
    """Digits and X -> notes; two neighbouring digits on a string -> one fret."""
    gap = (strings[-1] - strings[0]) / 5
    notes = []
    last_on_string = {}
    for d in sorted(symbols, key=lambda d: d["x0"]):
        if d["class"] not in DIGITS and d["class"] != "X":
            continue
        previous = last_on_string.get(d["string"])
        if (previous is not None and d["class"] in DIGITS
                and previous["fret"].isdigit() and len(previous["fret"]) == 1
                and d["x0"] - previous["x1"] < MERGE_GAP * gap):
            previous["fret"] += d["class"]  # "1" + "2" -> "12"
            previous["x1"] = d["x1"]
            previous["x"] = (previous["x0"] + previous["x1"]) / 2
            continue
        note = {"string": d["string"], "fret": d["class"], "technique": "",
                "x0": d["x0"], "x1": d["x1"], "x": (d["x0"] + d["x1"]) / 2}
        notes.append(note)
        last_on_string[d["string"]] = note
    return notes
 
 
def neighbours(notes, string, x):
    """The notes on a string just left and just right of position x."""
    left = [n for n in notes if n["string"] == string and n["x"] < x]
    right = [n for n in notes if n["string"] == string and n["x"] > x]
    return (max(left, key=lambda n: n["x"]) if left else None,
            min(right, key=lambda n: n["x"]) if right else None)
 
 
def add_techniques(notes, symbols, strings):
    """Brackets -> '()', slides -> '/' or '\\', slurs -> 'h', 'p' or '()'.
    As in the ground truth, the technique is stored on the target note."""
    gap = (strings[-1] - strings[0]) / 5
    for d in symbols:
        x = (d["x0"] + d["x1"]) / 2
        if "bracket" in d["class"]:
            # A note in brackets is held (tied) from before.
            on_string = [n for n in notes if n["string"] == d["string"]]
            if on_string:
                nearest = min(on_string, key=lambda n: abs(n["x"] - x))
                if abs(nearest["x"] - x) < gap:
                    nearest["technique"] = "()"
        elif d["class"] == "slide":
            left, right = neighbours(notes, d["string"], x)
            if left and right and left["fret"].isdigit() and right["fret"].isdigit():
                up = int(right["fret"]) > int(left["fret"])
                right["technique"] = right["technique"] or ("/" if up else "\\")
        elif d["class"] in ARC_CLASSES:
            # Notes under the arc: on the string closest to the arc.
            tolerance = 0.5 * gap
            best = None
            for number, y in enumerate(strings, start=1):
                under = sorted((n for n in notes if n["string"] == number
                                and d["x0"] - tolerance <= n["x"] <= d["x1"] + tolerance),
                               key=lambda n: n["x"])
                if len(under) >= 2 and (best is None or abs(y - d["y"]) < best[0]):
                    best = (abs(y - d["y"]), under)
            if best is None:
                continue
            for a, b in zip(best[1], best[1][1:]):
                if not (a["fret"].isdigit() and b["fret"].isdigit()) or b["technique"]:
                    continue
                fa, fb = int(a["fret"]), int(b["fret"])
                b["technique"] = "h" if fb > fa else "p" if fb < fa else "()"
 
 
def add_measures_and_columns(notes, bar_xs, strings):
    """measure = how many bar lines are left of the note; column = order in it."""
    gap = (strings[-1] - strings[0]) / 5
    notes.sort(key=lambda n: (n["x"], n["string"]))
    previous_measure = None
    for n in notes:
        n["measure"] = sum(1 for b in bar_xs if b < n["x"])
        if n["measure"] != previous_measure:
            column, column_x = 1, n["x"]
        elif n["x"] - column_x > SAME_COLUMN * gap:
            column, column_x = column + 1, n["x"]
        n["column"] = column
        previous_measure = n["measure"]
 
 
def add_edge_bars(bar_xs, notes, strings):
    """The start and end of the staff are not always drawn as bar lines
    (rec02 has none). If notes lie before the first or after the last bar
    line, add a bar line there, so these notes get a real measure."""
    gap = (strings[-1] - strings[0]) / 5
    bars = sorted(bar_xs)
    if notes:
        first = min(n["x0"] for n in notes)
        last = max(n["x1"] for n in notes)
        if not bars or first < bars[0]:
            bars.insert(0, max(0.0, first - gap))
        if last > bars[-1]:
            bars.append(last + gap)
    return bars


def strip_bars(rec_dir):
    """Bar line x positions on the normalized strip (as in make_tiles.py)."""
    strip = load_image(rec_dir / "strip.png")
    strings = find_strip_strings(strip)
    strip, strings, _ = normalize(strip, strings)
    return [x for x, _ in find_bars(strip, strings)]
 
 
def draw_preview(rec_dir, tiles, groups):
    """Draw kept (green), off-staff (red) and duplicate (orange) boxes on tiles."""
    offsets = {t["file"]: int(t["x0"]) for t in tiles}
    by_tile = {}
    for colour, items in groups:
        for d in items:
            by_tile.setdefault(d["tile"], []).append((colour, d))
    for tile in tiles:
        image = load_image(rec_dir / "tiles" / tile["file"])
        for colour, d in by_tile.get(tile["file"], []):
            x0 = round(d["x0"] - offsets[d["tile"]])
            x1 = round(d["x1"] - offsets[d["tile"]])
            cv2.rectangle(image, (x0, round(d["y0"])), (x1, round(d["y1"])), colour, 1)
        save_image(rec_dir / "assemble_preview" / tile["file"], image)
 
 
def main(rec_dir):
    rec_dir = Path(rec_dir)
    info, tiles = read_tiles(rec_dir / "tiles")
    with open(rec_dir / "detections.csv", newline="") as f:
        detections = list(csv.DictReader(f))
    for d in detections:
        for key in ("conf", "x0", "y0", "x1", "y1"):
            d[key] = float(d[key])
 
    on_staff, off_staff = assign_strings(detections, info["strings"])
    symbols, duplicates = remove_duplicates(on_staff)
    symbols.sort(key=lambda d: ((d["x0"] + d["x1"]) / 2, d["string"]))
 
    with open(rec_dir / "symbols.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "string", "class", "conf", "x0", "x1", "tile"])
        for d in symbols:
            writer.writerow([round((d["x0"] + d["x1"]) / 2, 1), round(d["y"], 1),
                             d["string"], d["class"],
                             d["conf"], d["x0"], d["x1"], d["tile"]])
 
    strings = info["strings"]
    notes = make_notes(symbols, strings)
    add_techniques(notes, symbols, strings)
    bars = add_edge_bars(strip_bars(rec_dir), notes, strings)
    add_measures_and_columns(notes, bars, strings)
    with open(rec_dir / "bars.csv", "w", newline="") as f:
        writer = csv.writer(f)  # bar line x on the original strip (for timing.py)
        writer.writerow(["x"])
        writer.writerows([[round(x / info["scale"], 1)] for x in bars])
    with open(rec_dir / "notes.csv", "w", newline="") as f:
        writer = csv.writer(f)
        # Same columns as metadata/ground_truth/recXX.csv; time_s comes later.
        writer.writerow(["measure", "column", "string", "fret", "technique", "time_s", "x"])
        for n in notes:
            writer.writerow([n["measure"], n["column"], n["string"], n["fret"],
                 n["technique"], "", round(n["x"] / info["scale"], 1)])
 
    draw_preview(rec_dir, tiles, [((0, 160, 0), symbols),
                                  ((0, 0, 255), off_staff),
                                  ((0, 140, 255), duplicates)])
    print(f"{len(detections)} detections: {len(symbols)} kept, "
          f"{len(off_staff)} off the staff, {len(duplicates)} duplicates")
    measures = len({n["measure"] for n in notes})
    print(f"{len(notes)} notes in {measures} measures")
    print(f"done, see {rec_dir}/notes.csv, symbols.csv and assemble_preview/")
 
 
if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/rec01")
 