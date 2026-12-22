# tab2pdf

Turns a video with a guitar tablature overlay (e.g. from YouTube) into a PDF score.
Engineering thesis, Cracow University of Technology, 2026.

The program finds the tablature in the video, joins the scrolling fragments into one
strip, reads the symbols with a small YOLO model and uses the moving playhead to
place the notes in time.

- [Which videos work](#which-videos-work)
- [1. Install (once)](#1-install-once)
- [2. Download a video](#2-download-a-video)
- [3. Run the program](#3-run-the-program)
- [4. Check the result](#4-check-the-result)
- [Troubleshooting](#troubleshooting)
- [How it works](#how-it-works)

All commands are for Windows PowerShell and are run **from the project folder**
(the one with this README).

## Which videos work

Pick a video in which:

- the tablature has 6 horizontal lines and stays in the same place on the screen,
- only one row of tablature is visible at a time,
- the tablature scrolls sideways or changes page by page,
- a playhead (a moving line, bar or highlighted number) shows the current note,
  and only moves forward (no repeats).

## 1. Install (once)

You need Python (tested with 3.15). No graphics card is needed.

```powershell
cd C:\path\to\tab2pdf
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The prompt now starts with `(.venv)`. The installation takes a while, because it
includes PyTorch.

The trained model is not stored in git. Make sure that this file exists, and copy it
there if it does not:

```
models/best.pt
```

## 2. Download a video

Activate the environment in every new PowerShell window:

```powershell
.venv\Scripts\activate
```

Then download the video. Replace the link, and `my_song` with a short name
without spaces:

```powershell
python -m yt_dlp -f "bv*[height<=1080][ext=mp4]" -o "data/raw/my_song.mp4" "https://www.youtube.com/watch?v=VIDEO_ID"
```

This saves only the picture, without sound, because the program does not use the sound.
The folder `data/raw` is created automatically. If you already have an MP4 file,
just copy it to `data/raw`.

Optional check that the file opens (prints resolution, fps and length):

```powershell
python src/video_info.py data/raw/my_song.mp4
```

## 3. Run the program

```powershell
python src/main.py data/raw/my_song.mp4 "Song title"
```

The title is printed at the top of the PDF. The program prints the name of each step
as it goes. The first step (`stage2`) reads the whole video and takes most of the time:
in the tests a run took about 3 to 6 minutes for videos of 1 to 4 minutes.

## 4. Check the result

Open the PDF:

```powershell
start outputs/my_song/my_song.pdf
```

Everything is saved in `outputs/my_song/`:

| File | Content |
|---|---|
| `my_song.pdf` | the finished tablature |
| `song.json` | the same song as data: measures, columns, notes, times |
| `strip_bars.png` | the whole song as one long image, with the detected bar lines |
| `detect_preview/` | tiles with the recognized symbols marked |
| `notes.csv`, `measures.csv` | notes and measures as tables |

If something is wrong in the PDF, look at `strip_bars.png` first (missing or repeated
measures), then at `detect_preview/` (misread symbols).

To repeat only a part of the work, start from a later step. This one skips the slow
video part:

```powershell
python src/main.py data/raw/my_song.mp4 "Song title" --from detect
```

## Troubleshooting

| Problem | What to do |
|---|---|
| `activate` is blocked ("running scripts is disabled") | run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `python` opens Microsoft Store or is not found | activate the environment first; to create it, use `py` |
| `No module named ...` | the environment is not active, or `pip install -r requirements.txt` was not run |
| yt-dlp: HTTP error 403 or no formats | update it with `pip install -U yt-dlp`; full YouTube support also needs a JavaScript runtime such as [Deno](https://deno.land) |
| yt-dlp: "Requested format is not available" | list the formats with `python -m yt_dlp -F "LINK"` and pass the number of an MP4 one, e.g. `-f 137` |
| `no tablature found, stopping`, then an error in the next step | the tablature was not detected; check [which videos work](#which-videos-work) |
| error in the `timing` step | no playhead was found in the video; such videos are not supported |
| warning that a view "has no staff at the expected place" | a part of the song may be missing, compare the PDF with the video at the given time |

## How it works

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

### Folders

```
src/          pipeline and tools
metadata/     recordings.csv (id, url, style, split) and ground_truth/recXX.csv
models/       best.pt = model used by the pipeline (not in git)
notebooks/    Colab notebooks used to train YOLO
figures/      scripts that make the figures for the thesis
data/raw/     downloaded videos (not in git)
outputs/      results per recording (not in git)
```

## Thesis recordings and evaluation

The thesis uses 18 recordings in 6 overlay styles (A-F), split by recording.
Styles A-D have 2 training, 1 validation and 1 test recording each; styles E and F
have one test recording each. Links are in `metadata/recordings.csv`.
Videos are downloaded for research only and are not distributed.

```powershell
python src/run_all.py                # download missing videos and process all recordings (long)
python src/run_all.py rec03 rec06    # only the chosen ones
python src/evaluate_all.py           # precision / recall / F1 of the test recordings
```

If `metadata/ground_truth/` has a CSV file with the same name as the video,
`main.py` also ends with precision, recall and F1.

| Tool | Purpose |
|---|---|
| `run_all.py` | download missing videos and run the pipeline on every recording, summary in `outputs/run_all_summary.csv` |
| `evaluate.py` | compare `notes.csv` with the ground truth (columns aligned in order, then P / R / F1) |
| `evaluate_all.py` | the same for all test recordings, table per style in `outputs/eval/results.csv` |
| `check_ground_truth.py` | validate a ground truth file and print it as ASCII tab |
| `make_split.py` | train / val / test split by recording (fixed seed) |
| `export_prelabels.py` | export tiles with model predictions as labels for Roboflow |
| `tiles_from_screenshots.py` | same for manual screenshots |
| `video_info.py` | resolution, fps and length of a video |
