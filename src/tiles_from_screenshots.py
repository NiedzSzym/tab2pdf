"""Turn screenshots of tablature videos into tiles with pre-labels for Roboflow.

Usage: python src/tiles_from_screenshots.py data/screens [models/best.pt]
Input:  PNG/JPG screenshots (full screen, 1080p, player controls hidden).
Output: outputs/roboflow_screens/  (YOLO format: data.yaml, train/images, train/labels)
        outputs/roboflow_screens/skipped.txt  (screenshots where no staff was found)

Each screenshot goes through exactly the same steps as a video in make_tiles.py:
find the tablature (ROI), find the 6 strings, scale to the same string gap,
cut the same band, grayscale look, cut at bar lines. So the tiles look like
the ones the model was trained on. All tiles go to train (extra training data).
"""
import shutil
import sys
from pathlib import Path

from bars import find_bars
from imgio import load_image, save_image
from make_tiles import normalize_look, tile_ranges
from normalize import normalize
from roi import find_roi
from strings import crop, find_strings

OUT = Path("outputs/roboflow_screens")
CONFIDENCE = 0.25  # same threshold as detect.py


def screenshot_tiles(image):
    """List of tile images cut from one screenshot (empty if no staff found)."""
    roi = find_roi(image)
    if roi is None:
        return []
    view = crop(image, roi)
    strings = find_strings(view)
    if strings is None:
        return []
    view, strings, _ = normalize(view, strings)
    gap = (strings[-1] - strings[0]) / 5
    top = max(0, round(strings[0] - 2 * gap))
    bottom = min(view.shape[0], round(strings[-1] + gap))
    band = normalize_look(view[top:bottom])
    bars = [round(x) for x, _ in find_bars(view, strings)]
    cuts = sorted(set([0] + bars + [band.shape[1]]))
    return [band[:, x0:x1] for x0, x1 in tile_ranges(cuts)]


def main(folder, weights="models/best.pt"):
    from ultralytics import YOLO
    model = YOLO(weights)
    names = model.names

    if OUT.exists():
        shutil.rmtree(OUT)
    images = OUT / "train" / "images"
    labels = OUT / "train" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)

    files = sorted(p for p in Path(folder).iterdir()
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    skipped, total = [], 0
    for path in files:
        tiles = screenshot_tiles(load_image(path))
        if not tiles:
            skipped.append(path.name)
            continue
        for number, tile in enumerate(tiles):
            name = f"scr_{path.stem}_t{number:02d}"
            save_image(images / f"{name}.png", tile)
            height, width = tile.shape[:2]
            result = model.predict(tile, conf=CONFIDENCE, verbose=False)[0]
            lines = []
            for (x0, y0, x1, y1), cls in zip(result.boxes.xyxy.tolist(),
                                             result.boxes.cls.tolist()):
                lines.append(f"{int(cls)} {(x0 + x1) / 2 / width:.6f} "
                             f"{(y0 + y1) / 2 / height:.6f} {(x1 - x0) / width:.6f} "
                             f"{(y1 - y0) / height:.6f}")
            (labels / f"{name}.txt").write_text("\n".join(lines) + "\n")
            total += 1
        print(f"   {path.name}: {len(tiles)} tiles")

    with open(OUT / "data.yaml", "w", encoding="utf-8") as f:
        f.write("train: train/images\n")
        f.write(f"nc: {len(names)}\n")
        f.write("names: [" + ", ".join(f"'{names[i]}'" for i in range(len(names))) + "]\n")
    (OUT / "skipped.txt").write_text("\n".join(skipped) + "\n")
    print(f"done: {total} tiles from {len(files) - len(skipped)} screenshots in {OUT}/")
    if skipped:
        print(f"no staff found in {len(skipped)} screenshots, see {OUT}/skipped.txt")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        main(*sys.argv[1:])
