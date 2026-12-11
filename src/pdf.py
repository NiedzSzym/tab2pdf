"""Draw the song (song.json) as a guitar tablature PDF with ReportLab.

Layout, from big to small:
  page (A4) -> rows (one staff of 6 lines each) -> measures -> columns -> notes
Measure width follows time: a longer measure gets more room (but every
column gets at least MIN_GAP, so digits never overlap). The scale is set per
song: the typical (median) time between two columns becomes COLUMN_SPACE pt,
so a slow song is not drawn wider than a fast one - only relative lengths count. Measures are put
into a row until it is full, then the row is stretched to the full width.

ReportLab measures in points (1 pt = 1/72 inch, ~0.35 mm) and its y axis
goes UP from the bottom of the page, unlike images (y goes down).

Usage: python src/pdf.py outputs/rec01
Needs: song.json (model.py)
Result: outputs/recXX/recXX.pdf
"""
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from model import load_song

PAGE_W, PAGE_H = A4
MARGIN = 15 * mm
GAP = 7             # pt between strings
ROW_SPACE = 9 * GAP  # pt from one row's top string to the next row's
COLUMN_SPACE = 22   # pt for the typical (median) time between two columns
MIN_GAP = 13        # pt: minimum distance between two columns
PAD = 8             # pt: empty space after a bar line and before the next
FONT, FONT_SIZE = "Helvetica", 8


def column_xs(measure, width):
    """x of every column inside a measure of this width (from its bar line).
    Start from the time-based position, then push columns apart if needed."""
    inner = width - 2 * PAD
    xs = []
    for c in measure.columns:
        x = PAD + c.position * inner
        if xs and x < xs[-1] + MIN_GAP:
            x = xs[-1] + MIN_GAP
        xs.append(x)
    return xs


def points_per_second(song):
    """Scale for this song: the median gap between neighbouring columns
    (in seconds) is drawn as COLUMN_SPACE points."""
    times = [c.time for m in song.measures for c in m.columns]
    gaps = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
    if not gaps:
        return 90.0  # no timing at all: some fixed scale
    return COLUMN_SPACE / gaps[len(gaps) // 2]


def measure_width(measure, pt_per_second):
    """Room the measure needs: from its duration, but enough for its columns."""
    by_time = (measure.end - measure.start) * pt_per_second
    width = max(by_time, len(measure.columns) * MIN_GAP + 2 * PAD)
    xs = column_xs(measure, width)
    if xs and xs[-1] > width - PAD:  # pushed columns ran past the end
        width = xs[-1] + PAD
    return width


def split_rows(measures, row_width, pt_per_second):
    """Greedy: put measures into a row while they fit."""
    rows, row, used = [], [], 0
    for m in measures:
        w = measure_width(m, pt_per_second)
        if row and used + w > row_width:
            rows.append(row)
            row, used = [], 0
        row.append((m, w))
        used += w
    if row:
        rows.append(row)
    return rows


def draw_note(pdf, note, x, y):
    """One fret number on a string, with a white box so the line does not
    cross it; muted notes as "x", held notes in brackets."""
    text = "x" if note.fret.upper() == "X" else note.fret
    if note.technique == "()":
        text = f"({text})"
    width = pdf.stringWidth(text, FONT, FONT_SIZE)
    pdf.setFillColorRGB(1, 1, 1)
    pdf.rect(x - width / 2 - 1, y - 3.5, width + 2, 7, stroke=0, fill=1)
    pdf.setFillColorRGB(0, 0, 0)
    pdf.drawCentredString(x, y - 2.8, text)


def draw_technique(pdf, technique, x0, x1, y):
    """h / p: an arc over the two notes with the letter; slides: a slash."""
    if technique in ("h", "p"):
        pdf.arc(x0, y + 3, x1, y + 9, startAng=0, extent=180)
        pdf.setFont(FONT, 6)
        pdf.drawCentredString((x0 + x1) / 2, y + 9.5, technique)
        pdf.setFont(FONT, FONT_SIZE)
    elif technique in ("/", "\\"):
        low, high = y - 2.5, y + 2.5
        a, b = x0 + 5, x1 - 5
        if technique == "/":
            pdf.line(a, low, b, high)
        else:
            pdf.line(a, high, b, low)


def draw_row(pdf, row, top, row_width, stretch):
    """One staff: 6 lines, bar lines, measure numbers, notes."""
    left = MARGIN
    total = sum(w for _, w in row)
    factor = row_width / total if stretch else 1.0
    string_y = [top - i * GAP for i in range(6)]  # string 1 at the top
    right = left + total * factor

    pdf.setLineWidth(0.4)
    for y in string_y:
        pdf.line(left, y, right, y)
    pdf.setFont("Helvetica-Bold", 7)  # "TAB" at the start of each row
    for i, letter in enumerate("TAB"):
        pdf.drawString(left + 2, top - 10 - i * 8, letter)
    pdf.setFont(FONT, FONT_SIZE)

    last = {}  # string -> x of the previous note, for h/p/slides
    x = left + 10  # leave room for "TAB"
    pdf.line(left, string_y[0], left, string_y[-1])
    for measure, width in row:
        width *= factor
        if x + width > right:  # the first measure lost 10 pt to "TAB"
            width = right - x
        pdf.setFont(FONT, 6)
        pdf.drawString(x + 1, top + 3, str(measure.number))
        pdf.setFont(FONT, FONT_SIZE)
        for column, cx in zip(measure.columns, column_xs(measure, width)):
            for note in column.notes:
                y = string_y[note.string - 1]
                if note.technique not in ("", "()") and note.string in last:
                    draw_technique(pdf, note.technique, last[note.string], x + cx, y)
                draw_note(pdf, note, x + cx, y)
                last[note.string] = x + cx
        x += width
        pdf.line(x, string_y[0], x, string_y[-1])  # bar line


def make_pdf(song, path):
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setTitle(song.title)
    row_width = PAGE_W - 2 * MARGIN
    scale = points_per_second(song)
    print(f"scale: {scale:.0f} pt per second")
    rows = split_rows(song.measures, row_width - 10, scale)
    page = 1
    top = PAGE_H - MARGIN

    # Title and the link to the video, only on page 1.
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawCentredString(PAGE_W / 2, top - 12, song.title)
    if song.source:
        pdf.setFont(FONT, 8)
        pdf.setFillColorRGB(0, 0, 0.7)
        pdf.drawCentredString(PAGE_W / 2, top - 26, song.source)
        w = pdf.stringWidth(song.source, FONT, 8)
        pdf.linkURL(song.source, (PAGE_W / 2 - w / 2, top - 29,
                                  PAGE_W / 2 + w / 2, top - 19), relative=0)
        pdf.setFillColorRGB(0, 0, 0)
    top -= 50

    for number, row in enumerate(rows):
        if top - 5 * GAP < MARGIN + 10:  # no room for another row: new page
            draw_footer(pdf, page)
            pdf.showPage()
            page += 1
            top = PAGE_H - MARGIN - 10
        last_row = number == len(rows) - 1
        draw_row(pdf, row, top, row_width, stretch=not last_row)
        top -= ROW_SPACE
    draw_footer(pdf, page)
    pdf.save()
    return page, len(rows)


def draw_footer(pdf, page):
    pdf.setFont(FONT, 7)
    pdf.drawCentredString(PAGE_W / 2, MARGIN / 2, f"page {page}  -  made by tab2pdf")


def main(rec_dir, title=""):
    rec_dir = Path(rec_dir)
    song = load_song(rec_dir / "song.json")
    if title:
        song.title = title
    path = rec_dir / f"{rec_dir.name}.pdf"
    pages, rows = make_pdf(song, path)
    print(f"{len(song.measures)} measures in {rows} rows on {pages} pages")
    print(f"done, see {path}")


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) > 1 else main("outputs/rec01")
