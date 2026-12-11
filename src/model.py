"""The song as plain data: measures -> columns -> notes, saved as JSON.

Everything after this step (the PDF, comparing with the ground truth)
reads song.json and does not need the video or the images any more.

Usage: python src/model.py outputs/rec01
Needs: notes.csv (assemble.py + timing.py) and measures.csv (timing.py)
Result: outputs/recXX/song.json
"""
import csv
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Note:
    string: int      # 1 = high e (top line), 6 = low E
    fret: str        # "0".."24" or "X" (muted)
    technique: str   # "", "h", "p", "/", "\\" or "()"


@dataclass
class Column:
    """Notes played at the same moment (one note or a chord)."""
    time: float      # seconds in the video
    position: float  # where in its measure: 0.0 = start, 1.0 = end
    notes: list[Note] = field(default_factory=list)


@dataclass
class Measure:
    number: int
    start: float     # seconds: playhead at the left bar line
    end: float       # seconds: playhead at the right bar line
    columns: list[Column] = field(default_factory=list)


@dataclass
class Song:
    title: str
    source: str      # link to the video
    measures: list[Measure] = field(default_factory=list)


def read_csv(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("measure")]


def build_song(rec_dir, title="", source=""):
    """Read notes.csv and measures.csv of one recording into a Song."""
    rec_dir = Path(rec_dir)
    song = Song(title or rec_dir.name, source)
    measures = {}
    for r in read_csv(rec_dir / "measures.csv"):
        m = Measure(int(r["measure"]), float(r["start_s"]), float(r["end_s"]))
        measures[m.number] = m
        song.measures.append(m)

    for r in read_csv(rec_dir / "notes.csv"):
        measure = measures.get(int(r["measure"]))
        if measure is None:  # a note outside all measures: should not happen
            print(f"skipped a note outside the measures: {r}")
            continue
        number = int(r["column"])
        # Columns come in order (1, 2, 3...), so a new number = a new column.
        if len(measure.columns) < number:
            time = float(r["time_s"])
            length = max(1e-6, measure.end - measure.start)
            position = min(1.0, max(0.0, (time - measure.start) / length))
            measure.columns.append(Column(time, round(position, 3)))
        measure.columns[number - 1].notes.append(
            Note(int(r["string"]), r["fret"], r["technique"]))
    return song


def save_song(song, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(song), f, indent=1, ensure_ascii=False)


def load_song(path):
    """JSON -> Song again (the PDF step starts from here)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    song = Song(data["title"], data["source"])
    for m in data["measures"]:
        measure = Measure(m["number"], m["start"], m["end"])
        for c in m["columns"]:
            measure.columns.append(
                Column(c["time"], c["position"], [Note(**n) for n in c["notes"]]))
        song.measures.append(measure)
    return song


def find_source(rec_id, recordings="metadata/recordings.csv"):
    """The video link from metadata/recordings.csv, or "" if not there."""
    try:
        with open(recordings, newline="") as f:
            for r in csv.DictReader(f):
                if r["id"] == rec_id:
                    return r["url"]
    except FileNotFoundError:
        pass
    return ""


def main(rec_dir, title=""):
    rec_dir = Path(rec_dir)
    song = build_song(rec_dir, title, find_source(rec_dir.name))
    save_song(song, rec_dir / "song.json")

    notes = sum(len(c.notes) for m in song.measures for c in m.columns)
    print(f"{song.title}: {len(song.measures)} measures, {notes} notes")
    first = song.measures[1]  # measure 2 (measure 1 is often a pickup)
    print(f"measure {first.number}: {first.start:.2f}-{first.end:.2f} s")
    for c in first.columns:
        frets = ", ".join(f"string {n.string} fret {n.fret}{n.technique}"
                          for n in c.notes)
        print(f"  at {c.time:6.2f} s (position {c.position:.2f}): {frets}")
    print(f"done, see {rec_dir}/song.json")


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) > 1 else main("outputs/rec01")
