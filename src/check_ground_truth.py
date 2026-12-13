"""Validate a ground-truth CSV and print it as an ASCII tab for visual checking."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

STRING_NAMES = ["e", "B", "G", "D", "A", "E"]  # string 1 (top) .. 6 (bottom)
TECHNIQUES = {"", "h", "p", "/", "\\", "()"}  # "()" = tied note, not struck again
MUTED = "x"  # dead (muted) note, written as X in the tab
MAX_FRET = 24


def load_notes(path: Path) -> list[dict]:
    """Read the CSV and check every row. Returns a list of valid notes."""
    notes = []
    errors = 0
    # utf-8-sig also accepts files saved by Excel (they start with a BOM)
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        # Row 1 is the header, so data starts at line 2.
        for line_no, row in enumerate(reader, start=2):
            try:
                fret_text = row["fret"].strip().lower()
                note = {
                    "measure": int(row["measure"]),
                    "column": int(row["column"]),
                    "string": int(row["string"]),
                    # A muted note has no fret number, so keep it as the text "x".
                    "fret": MUTED if fret_text == MUTED else int(fret_text),
                    "technique": (row["technique"] or "").strip(),
                }
            except (ValueError, TypeError, KeyError, AttributeError):
                print(f"line {line_no}: not a number or missing value: {row}")
                errors += 1
                continue

            problems = []
            if note["measure"] < 1 or note["column"] < 1:
                problems.append("measure/column must start at 1")
            if not 1 <= note["string"] <= 6:
                problems.append("string must be 1-6")
            if note["fret"] != MUTED and not 0 <= note["fret"] <= MAX_FRET:
                problems.append(f"fret must be 0-{MAX_FRET} or X")
            if note["technique"] not in TECHNIQUES:
                problems.append("technique must be empty, h, p, /, \\ or ()")
            if problems:
                print(f"line {line_no}: {'; '.join(problems)}: {row}")
                errors += 1
                continue
            notes.append(note)

    # The same string cannot sound twice in one column.
    seen = set()
    for n in notes:
        key = (n["measure"], n["column"], n["string"])
        if key in seen:
            print(f"duplicate: measure {key[0]}, column {key[1]}, string {key[2]}")
            errors += 1
        seen.add(key)

    print(f"{len(notes)} notes, {errors} problem(s)\n")
    return notes


def render_measure(measure_notes: list[dict]) -> list[str]:
    """Return 6 text lines (one per string) for one measure."""
    columns = defaultdict(dict)  # column -> {string: "h7"}
    for n in measure_notes:
        if n["technique"] == "()":
            token = f"({n['fret']})"
        else:
            token = n["technique"] + str(n["fret"])
        columns[n["column"]][n["string"]] = token

    lines = ["" for _ in range(6)]
    for col in sorted(columns):
        width = max(len(token) for token in columns[col].values())
        for s in range(1, 7):
            token = columns[col].get(s, "")
            lines[s - 1] += "-" + token.ljust(width, "-")
    return [line + "-|" for line in lines]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="e.g. metadata/ground_truth/rec01.csv")
    parser.add_argument("--per-row", type=int, default=4, help="measures per printed row")
    args = parser.parse_args()

    notes = load_notes(args.csv)
    by_measure = defaultdict(list)
    for n in notes:
        by_measure[n["measure"]].append(n)

    measures = sorted(by_measure)
    missing = sorted(set(range(1, measures[-1] + 1)) - set(measures)) if measures else []
    if missing:
        print(f"measures with no notes (ok if they are only rests): {missing}\n")

    for start in range(0, len(measures), args.per_row):
        chunk = measures[start:start + args.per_row]
        header = "  "
        rendered = [render_measure(by_measure[m]) for m in chunk]
        for m, r in zip(chunk, rendered):
            header += str(m).ljust(len(r[0]))
        print(header)
        for s in range(6):
            print(STRING_NAMES[s] + "|" + "".join(r[s] for r in rendered))
        print()


if __name__ == "__main__":
    main()
