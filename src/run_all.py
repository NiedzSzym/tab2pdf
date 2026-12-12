"""Download (if missing) and process every recording listed in metadata/recordings.csv.

Usage: python src/run_all.py                 all recordings
       python src/run_all.py rec05 rec06     only these
Options:
  --skip-done    skip recordings that already have outputs/recXX/recXX.pdf
  --no-download  do not call yt-dlp, only process videos already in data/raw/
  --from STEP    passed to main.py, e.g. --from detect reuses the strip and
                 tiles and only reruns the model and later steps (fast)

One failing recording does not stop the others. The full console output of
each recording goes to outputs/recXX/log.txt, and a short table of all runs
to outputs/run_all_summary.csv - read that first.
"""
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

RECORDINGS = Path("metadata/recordings.csv")
RAW = Path("data/raw")
OUTPUTS = Path("outputs")


def read_recordings():
    with open(RECORDINGS, newline="", encoding="utf-8-sig") as f:
        return [row for row in csv.DictReader(f) if row["id"].strip()]


def title_of(row):
    """The song title is the first part of the notes column (before ';')."""
    return (row.get("notes") or "").split(";")[0].strip() or row["id"]


def run_and_log(command, log_file):
    """Run a command, show its output live and save it to log_file.
    Returns True if it finished without an error."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    with open(log_file, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(command)}\n")
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, env=env,
                                   text=True, encoding="utf-8", errors="replace")
        for line in process.stdout:
            print("   " + line, end="")
            log.write(line)
        return process.wait() == 0


def download(row, video, log_file):
    command = [sys.executable, "-m", "yt_dlp",
               "-f", "bv*[height<=1080][ext=mp4]",
               "-o", str(video), row["url"].strip()]
    return run_and_log(command, log_file)


def summarize(rec_id):
    """A few numbers from the outputs that show at a glance if a run looks sane."""
    out = OUTPUTS / rec_id
    info = {"views": "", "no_overlap_joins": "", "lost_views": "", "measures": "",
            "notes": "", "playhead_frames": ""}
    log = out / "log.txt"
    if log.exists():  # stage2 warns about views dropped in the middle of the song
        info["lost_views"] = log.read_text(encoding="utf-8").count("has no staff at")

    def rows(name):
        path = out / name
        if not path.exists():
            return None
        with open(path, newline="", encoding="utf-8") as f:
            return [r for r in csv.reader(f) if r and not r[0].startswith("#")][1:]

    views = rows("views.csv")
    if views:
        info["views"] = len(views)
        # a join without overlap: the next view starts exactly one width later
        info["no_overlap_joins"] = sum(
            1 for a, b in zip(views, views[1:])
            if int(b[3]) - int(a[3]) == int(a[4]))
    for key, name in [("measures", "measures.csv"), ("notes", "notes.csv"),
                      ("playhead_frames", "playhead.csv")]:
        data = rows(name)
        if data is not None:
            info[key] = len(data)
    return info


def main(args):
    skip_done = "--skip-done" in args
    no_download = "--no-download" in args
    start = None
    if "--from" in args:
        i = args.index("--from")
        start = args[i + 1]
        args = args[:i] + args[i + 2:]
    wanted = [a for a in args if not a.startswith("--")]

    recordings = read_recordings()
    if wanted:
        recordings = [r for r in recordings if r["id"] in wanted]
    print(f"{len(recordings)} recordings to process")

    summary = []
    for number, row in enumerate(recordings, 1):
        rec_id = row["id"].strip()
        video = RAW / f"{rec_id}.mp4"
        out = OUTPUTS / rec_id
        print(f"\n##### {number}/{len(recordings)} {rec_id} "
              f"({row['style']}, {title_of(row)}) #####")
        if skip_done and (out / f"{rec_id}.pdf").exists():
            print("   already done, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        log_file = out / "log.txt"
        log_file.write_text("", encoding="utf-8")  # fresh log for this run
        began = time.time()
        status = "ok"

        if not video.exists():
            if no_download:
                status = "no video"
            elif not download(row, video, log_file) or not video.exists():
                status = "download failed"
        if status == "ok":
            command = [sys.executable, "src/main.py", str(video), title_of(row)]
            if start:
                command += ["--from", start]
            if not run_and_log(command, log_file):
                status = "pipeline error (see log.txt)"
            elif not (out / f"{rec_id}.pdf").exists():
                status = "no PDF (see log.txt)"

        minutes = (time.time() - began) / 60
        print(f"   -> {status} in {minutes:.1f} min")
        summary.append({"id": rec_id, "style": row["style"], "status": status,
                        "minutes": round(minutes, 1), **summarize(rec_id)})

    if summary:
        path = OUTPUTS / "run_all_summary.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        print(f"\nsummary saved to {path}")
        for s in summary:
            print(f"   {s['id']}: {s['status']}, views {s['views']}, "
                  f"joins without overlap {s['no_overlap_joins']}, "
                  f"lost views {s['lost_views']}, "
                  f"measures {s['measures']}, notes {s['notes']}")


if __name__ == "__main__":
    main(sys.argv[1:])
