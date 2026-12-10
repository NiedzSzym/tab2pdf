"""Run the trained YOLO model on the tiles of one recording.
 
Usage: python src/detect.py outputs/rec01 [models/best.pt]
Needs: outputs/recXX/tiles/ made by make_tiles.py (tiles are already
grayscale-normalized there, exactly like the images the model was trained on).
Result: outputs/recXX/detections.csv  (one row = one detected symbol)
        outputs/recXX/detect_preview/  (tiles with boxes drawn, to check by eye)
"""
import csv
import sys
from pathlib import Path
 
import cv2
from ultralytics import YOLO
 
from imgio import load_image, save_image
 
CONFIDENCE = 0.25  # ignore detections the model is less than 25% sure about
 
 
def read_tiles(tiles_dir):
    """Return (info, rows) from tiles.csv: info has scale/top/strings."""
    with open(tiles_dir / "tiles.csv", newline="") as f:
        lines = list(csv.reader(f))
    meta = lines[0]  # ['# scale', '0.905660', 'top', '0', 'strings', '48.0 72.0 ...']
    info = {
        "scale": float(meta[1]),
        "top": int(meta[3]),
        "strings": [float(y) for y in meta[5].split()],
    }
    header = lines[1]
    rows = [dict(zip(header, line)) for line in lines[2:]]
    return info, rows
 
 
def main(rec_dir, weights="models/best.pt"):
    rec_dir = Path(rec_dir)
    tiles_dir = rec_dir / "tiles"
    info, tiles = read_tiles(tiles_dir)
    model = YOLO(weights)
    names = model.names  # class number -> class name, e.g. {0: '0', ...}
 
    detections = []
    for tile in tiles:
        image = load_image(tiles_dir / tile["file"])
        result = model.predict(image, conf=CONFIDENCE, verbose=False)[0]
        preview = image.copy()
        boxes = zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                    result.boxes.conf.tolist())
        for (x0, y0, x1, y1), cls, conf in boxes:
            name = names[int(cls)]
            # Tile x -> x on the (normalized) strip: add where the tile starts.
            offset = int(tile["x0"])
            detections.append([tile["file"], name, round(conf, 3),
                               round(x0 + offset, 1), round(y0, 1),
                               round(x1 + offset, 1), round(y1, 1)])
            cv2.rectangle(preview, (round(x0), round(y0)), (round(x1), round(y1)),
                          (0, 0, 255), 1)
            cv2.putText(preview, name, (round(x0), round(y0) - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
        save_image(rec_dir / "detect_preview" / tile["file"], preview)
 
    with open(rec_dir / "detections.csv", "w", newline="") as f:
        writer = csv.writer(f)
        # x/y are in strip coordinates (after normalize, y inside the tile band).
        writer.writerow(["tile", "class", "conf", "x0", "y0", "x1", "y1"])
        writer.writerows(detections)
    print(f"{len(tiles)} tiles, {len(detections)} symbols detected")
    print(f"done, see {rec_dir}/detections.csv and {rec_dir}/detect_preview/")
 
 
if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) > 1 else main("outputs/rec01")
 