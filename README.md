**# tab2pdf

Turns a YouTube video with a guitar tablature overlay into a PDF score.
Engineering thesis, Cracow University of Technology (WIiM), 2026.

## Quick start

```powershell
.venv\Scripts\activate
python src/main.py data/raw/rec01.mp4 "Le Festin"
```

Result: `outputs/rec01/rec01.pdf` (plus `song.json` and intermediate files).
If `metadata/ground_truth/rec01.csv` exists, the run ends with precision / recall / F1.

## Pipeline

| Step (`--from`) | Module | What it does |
|---|---|---|
| `stage2` | `stage2.py` | finds the tablature (ROI) and its 6 strings, splits the video into views, stitches them into one strip, tracks the playhead |
| `tiles` | `make_tiles.py` | normalizes scale and look, cuts the strip at bar lines into tiles (max 640 px) |
| `detect` | `detect.py` | YOLO26n finds digits, X, brackets, slides and slurs on each tile |
| `assemble` | `assemble.py` | assigns symbols to strings, columns and measures; builds frets and techniques (h, p, /, \\) |
| `timing` | `timing.py` | maps every column to a time using the playhead |
| `model` | `model.py` | writes the song structure to `song.json` |
| `pdf` | `pdf.py` | draws the PDF with ReportLab |

Helper modules used by the steps: `frames.py`, `roi.py`, `strings.py`, `views.py`, `stitch.py`,
`bars.py`, `normalize.py`, `playhead.py`, `imgio.py`.
Shared by all scripts: `config.py` (paths, model, confidence threshold) and
`dataset.py` (reading and writing the CSV files passed between steps).

## Folders

```
src/          pipeline and tools
metadata/     recordings.csv (id, url, style, split) and ground_truth/recXX.csv
models/       best.pt = model used by the pipeline (best_v1..v3 = earlier versions)
notebooks/    Colab notebooks used to train YOLO
data/raw/     downloaded videos (not in git)
outputs/      results per recording (not in git)
```

## Tools

| Script | Purpose |
|---|---|
| `run_all.py` | download missing videos and run the pipeline on every recording, summary in `outputs/run_all_summary.csv` |
| `evaluate.py` | compare `notes.csv` with the ground truth (columns aligned in order, then P / R / F1) |
| `evaluate_all.py` | the same for all test recordings, table per style in `outputs/eval/results.csv` |
| `check_ground_truth.py` | validate a ground truth file and print it as ASCII tab |
| `make_split.py` | train / val / test split by recording (fixed seed) |
| `export_prelabels.py` | export tiles with model predictions as labels for Roboflow |
| `tiles_from_screenshots.py` | same for manual screenshots |
| `video_info.py` | resolution, fps and length of a video |

## Data

16 recordings in 4 overlay styles (A-D), split by recording: 2 train, 1 val, 1 test per style.
Videos are downloaded with yt-dlp for research only and are not distributed.
**