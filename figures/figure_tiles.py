"""Figures for sections 6.4 and 6.5 (tiles, detection, reconstruction).
Uses outputs/rec03 and outputs/rec01 (run main.py on them first).

6.4: tiles_a_before.png / tiles_b_after.png - a piece of the rec03 strip
     (dark background) before and after the common look (normalize_look);
     tiles_c_detect.png - a rec01 tile with the detected symbols.
6.5: assemble_a.png - a rec01 tile after reconstruction: kept symbols green,
     rejected off the staff red, duplicates orange.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # pipeline modules

import cv2

from assemble import assign_strings, remove_duplicates
from dataset import read_tiles
from imgio import load_image, save_image
from make_tiles import normalize_look
from normalize import normalize
from strings import find_strip_strings

OUT = Path("outputs/figures")
SCALE = 2  # enlarge small tiles so boxes and labels are readable in print


def read_detections(rec):
    with open(rec / "detections.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for d in rows:
        for key in ("conf", "x0", "y0", "x1", "y1"):
            d[key] = float(d[key])
    return rows


def draw(image, boxes, offset):
    """boxes: list of (detection, BGR colour); label = class name."""
    big = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    for d, colour in boxes:
        x0, x1 = round((d["x0"] - offset) * SCALE), round((d["x1"] - offset) * SCALE)
        y0, y1 = round(d["y0"] * SCALE), round(d["y1"] * SCALE)
        cv2.rectangle(big, (x0, y0), (x1, y1), colour, 2)
        name = {"leftround bracket": "(", "rightround bracket": ")"}.get(d["class"], d["class"])
        cv2.putText(big, name, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, colour, 1, cv2.LINE_AA)
    return big


# --- 6.4 a/b: rec03 before and after the common look --------------------------
rec = Path("outputs/rec03")
strip = load_image(rec / "strip.png")
strip, strings, _ = normalize(strip, find_strip_strings(strip))
_, tiles = read_tiles(rec / "tiles")
x0, x1 = int(tiles[2]["x0"]), int(tiles[2]["x1"])  # one tile from the start of the song
save_image(OUT / "tiles_a_before.png", strip[:, x0:x1])
save_image(OUT / "tiles_b_after.png", normalize_look(strip[:, x0:x1]))

# --- 6.4 c and 6.5: rec01 -----------------------------------------------------
rec = Path("outputs/rec01")
info, tiles = read_tiles(rec / "tiles")
detections = read_detections(rec)
on_staff, off_staff = assign_strings(detections, info["strings"])
kept, duplicates = remove_duplicates(on_staff)

# The tile with the most rejected symbols shows the filter best.
by_tile = {}
for d in off_staff + duplicates:
    by_tile[d["tile"]] = by_tile.get(d["tile"], 0) + 1
name = max(by_tile, key=by_tile.get) if by_tile else tiles[5]["file"]
tile = next(t for t in tiles if t["file"] == name)
offset = int(tile["x0"])
image = load_image(rec / "tiles" / name)
print(f"6.4c/6.5 tile: {name} ({by_tile.get(name, 0)} rejected)")

red, green, orange = (0, 0, 220), (0, 150, 0), (0, 140, 255)
in_tile = lambda items: [d for d in items if d["tile"] == name]
save_image(OUT / "tiles_c_detect.png",
           draw(image, [(d, red) for d in in_tile(detections)], offset))
save_image(OUT / "assemble_a.png",
           draw(image, [(d, green) for d in in_tile(kept)]
                + [(d, red) for d in in_tile(off_staff)]
                + [(d, orange) for d in in_tile(duplicates)], offset))
print(f"done, see {OUT}/")
