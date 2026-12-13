"""Reading and writing the CSV files that the scripts pass to each other."""
import csv

from config import RECORDINGS


def read_csv(path):
    """All rows of a CSV file as dicts (column name -> text)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_recordings():
    """Rows of metadata/recordings.csv (id, url, style, split, notes)."""
    return [row for row in read_csv(RECORDINGS) if row["id"].strip()]


def write_recordings(rows):
    with open(RECORDINGS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def title_of(row):
    """The song title is the first part of the notes column (before ';')."""
    return (row.get("notes") or "").split(";")[0].strip() or row["id"]


def write_tiles(tiles_dir, scale, top, strings, rows):
    """tiles.csv: a first line with what is needed to map a box in a tile back
    onto the strip (scale, top of the band, string ys), then file, x0, x1."""
    with open(tiles_dir / "tiles.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["# scale", f"{scale:.6f}", "top", top,
                         "strings", " ".join(f"{y:.1f}" for y in strings)])
        writer.writerow(["file", "x0", "x1"])
        writer.writerows(rows)


def read_tiles(tiles_dir):
    """Return (info, rows) from tiles.csv: info has scale/top/strings,
    rows are dicts with file, x0, x1 in strip order."""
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
