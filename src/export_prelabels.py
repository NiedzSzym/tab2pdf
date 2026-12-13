"""Prepare tiles of the new train/val recordings for Roboflow, with the current
model's detections as ready-made labels ("pre-labels") to correct, not draw.

Usage: python src/export_prelabels.py [--per-rec 20] [models/best.pt]
       python src/export_prelabels.py --rare-only
         only tiles where the model now sees 6, 8, 9 or a slide and that are not
         in outputs/roboflow_v2/ yet -> outputs/roboflow_v2_rare/ (upload on top)
       python src/export_prelabels.py rec17 rec18 [--per-rec 40]
         only these (new, train) recordings -> outputs/roboflow_extra/
Needs: outputs/recXX/tiles/ and outputs/recXX/detections.csv (run_all.py made them)
       and the split column in metadata/recordings.csv (make_split.py --write).
Result: outputs/roboflow_v2/  in YOLO format, ready to drag into Roboflow:
          data.yaml, train/images, train/labels, valid/images, valid/labels
Test recordings are never exported. rec01 and rec02 are skipped: they are
already annotated in Roboflow.
"""
import shutil
import sys
from collections import defaultdict

from config import MODEL, OUTPUTS
from dataset import read_csv, read_recordings, read_tiles
from imgio import load_image

OUT = OUTPUTS / "roboflow_v2"
OUT_RARE = OUTPUTS / "roboflow_v2_rare"
OUT_EXTRA = OUTPUTS / "roboflow_extra"
VERY_RARE = {"6", "8", "9", "slide"}  # still under 20 examples each after v2
ALREADY_ANNOTATED = {"rec01", "rec02"}
# Classes the model rarely sees; tiles where it predicts them are picked first.
RARE = {"4", "6", "8", "9", "X", "slide", "leftround bracket", "rightround bracket"}
FOLDER = {"train": "train", "val": "valid"}  # Roboflow's names for the splits


def read_split():
    return {r["id"].strip(): r["split"].strip() for r in read_recordings()}


def tile_starts(rec_dir):
    """[(file, x0)] in strip order."""
    _, rows = read_tiles(rec_dir / "tiles")
    return [(r["file"], float(r["x0"])) for r in rows]


def read_detections(rec_dir):
    """tile file -> list of (class name, x0, y0, x1, y1) in strip coordinates."""
    found = defaultdict(list)
    for row in read_csv(rec_dir / "detections.csv"):
        found[row["tile"]].append((row["class"], *(float(row[k]) for k in
                                                   ("x0", "y0", "x1", "y1"))))
    return found


def pick_tiles(tiles, detections, count):
    """Up to half of `count`: tiles with the most rare predictions.
    The rest: spread evenly over the song, so every part is represented."""
    if len(tiles) <= count:
        return tiles
    rare_score = {f: sum(d[0] in RARE for d in detections[f]) for f, _ in tiles}
    by_rarity = sorted((t for t in tiles if rare_score[t[0]] > 0),
                       key=lambda t: -rare_score[t[0]])
    chosen = by_rarity[:count // 2]
    rest = [t for t in tiles if t not in chosen]
    need = count - len(chosen)
    step = len(rest) / need
    chosen += [rest[int(i * step)] for i in range(need)]
    return sorted(chosen, key=lambda t: t[1])


def already_exported():
    """File names of tiles that are already in the main export (and in Roboflow)."""
    return {p.name for p in OUT.glob("*/images/*")}


def yolo_lines(boxes, x_offset, width, height, class_ids):
    """Boxes in strip coordinates -> YOLO lines 'class cx cy w h' (0-1 of the tile)."""
    lines = []
    for name, x0, y0, x1, y1 in boxes:
        x0, x1 = x0 - x_offset, x1 - x_offset
        cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
        w, h = (x1 - x0) / width, (y1 - y0) / height
        lines.append(f"{class_ids[name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def main(args):
    per_rec = 20
    if "--per-rec" in args:
        i = args.index("--per-rec")
        per_rec = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    rare_only = "--rare-only" in args
    args = [a for a in args if a != "--rare-only"]
    wanted = {a for a in args if a.startswith("rec")}
    args = [a for a in args if a not in wanted]
    weights = args[0] if args else MODEL
    out = OUT_RARE if rare_only else OUT_EXTRA if wanted else OUT
    skip = already_exported() if (rare_only or wanted) else set()

    from ultralytics import YOLO
    names = YOLO(weights).names  # {0: '0', 1: '1', ...} - same order as training
    class_ids = {name: number for number, name in names.items()}

    if out.exists():
        shutil.rmtree(out)  # always a fresh export
    total = defaultdict(int)
    for rec_id, split in sorted(read_split().items()):
        if split not in FOLDER or rec_id in ALREADY_ANNOTATED:
            continue  # test recordings and old annotations stay out
        if wanted and rec_id not in wanted:
            continue
        rec_dir = OUTPUTS / rec_id
        tiles = tile_starts(rec_dir)
        detections = read_detections(rec_dir)
        if rare_only:
            chosen = [t for t in tiles if t[0] not in skip and
                      any(d[0] in VERY_RARE for d in detections[t[0]])]
        else:
            tiles = [t for t in tiles if t[0] not in skip]
            chosen = pick_tiles(tiles, detections, per_rec)
        if not chosen:
            continue
        images = out / FOLDER[split] / "images"
        labels = out / FOLDER[split] / "labels"
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for file, x0 in chosen:
            source = rec_dir / "tiles" / file
            height, width = load_image(source).shape[:2]
            shutil.copy(source, images / file)
            lines = yolo_lines(detections[file], x0, width, height, class_ids)
            (labels / file).with_suffix(".txt").write_text("\n".join(lines) + "\n")
        total[split] += len(chosen)
        print(f"   {rec_id} ({split}): {len(chosen)} of {len(tiles)} tiles")

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        f.write("train: train/images\nval: valid/images\n")
        f.write(f"nc: {len(names)}\n")
        f.write("names: [" + ", ".join(f"'{names[i]}'" for i in range(len(names))) + "]\n")
    print(f"done: {total['train']} train + {total['val']} valid tiles in {out}/")


if __name__ == "__main__":
    main(sys.argv[1:])
