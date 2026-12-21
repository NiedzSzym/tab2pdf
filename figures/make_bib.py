"""Write BibLaTeX @online entries for all recordings (thesis bibliography).

Usage (from tab2pdf, .venv active):  py figures/make_bib.py
Reads metadata/recordings.csv and asks YouTube for each video's channel,
upload year and title with yt-dlp (no download).
Result: outputs/figures/nagrania.bib (UTF-8). Copy the entries you need into
bibliografia.bib and check the titles: characters pdfLaTeX cannot print
(emoji and other symbols) are dropped.
"""
import csv
import sys
from datetime import date
from pathlib import Path

import yt_dlp

ROOT = Path(__file__).resolve().parent.parent
RECORDINGS = ROOT / "metadata" / "recordings.csv"
OUT = ROOT / "outputs" / "figures" / "nagrania.bib"
KEEP = set("–—‘’“”„…")  # typographic punctuation pdfLaTeX prints fine
LATEX_SPECIAL = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def clean(text):
    """Escape LaTeX special characters and drop what pdfLaTeX cannot print."""
    out = []
    for ch in text or "":
        if ch in LATEX_SPECIAL:
            out.append(LATEX_SPECIAL[ch])
        elif ord(ch) < 0x250 or ch in KEEP:  # Latin letters with accents
            out.append(ch)
    return " ".join("".join(out).split())


def entry(rec, url, info):
    # Double braces keep a channel name as one name (BibLaTeX would split "Kenneth Acoustic").
    return (
        f"@online{{{rec},\n"
        f"  author  = {{{{{clean(info.get('uploader'))}}}}},\n"
        f"  title   = {{{clean(info.get('title'))}}},\n"
        f"  year    = {{{(info.get('upload_date') or '')[:4]}}},\n"
        f"  url     = {{{url}}},\n"
        f"  urldate = {{{date.today().isoformat()}}}\n"
        f"}}\n"
    )


def main():
    with open(RECORDINGS, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    entries = []
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
        for row in rows:
            rec, url = row["id"].strip(), row["url"].strip()
            try:
                info = ydl.extract_info(url, download=False, process=False)
            except yt_dlp.utils.DownloadError as error:
                print(f"{rec}: {error}", file=sys.stderr)
                continue
            entries.append(entry(rec, url, info))
            print(rec, "|", info.get("uploader"), "|", info.get("title"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(entries), encoding="utf-8")
    print(f"{len(entries)} entries -> {OUT}")


if __name__ == "__main__":
    main()
