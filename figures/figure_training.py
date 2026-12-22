"""Figure for section 7.5: training curves of the final YOLO model.
Reads notebooks/results_v3.csv (runs/v3/results.csv downloaded from Colab).

training_curves.png - left: classification loss on train and val tiles,
                      right: mAP on val tiles; dashed line = the saved epoch
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "notebooks" / "results_v3.csv"
OUT = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, INK, GRAY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"

with open(RESULTS, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f, skipinitialspace=True))


def column(name):
    return [float(r[name]) for r in rows]


epochs = [int(r["epoch"]) for r in rows]
# Ultralytics saves best.pt at the epoch with the highest mAP50-95.
ap = column("metrics/mAP50-95(B)")
best = epochs[ap.index(max(ap))]

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": GRAY})
fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.2))

left.plot(epochs, column("train/cls_loss"), color=BLUE, linewidth=2, label="zbiór uczący")
left.plot(epochs, column("val/cls_loss"), color=ORANGE, linewidth=2, linestyle="--",
          label="zbiór walidacyjny")
left.set_ylabel("strata klasyfikacji")

right.plot(epochs, column("metrics/mAP50(B)"), color=BLUE, linewidth=2, label="mAP50")
right.plot(epochs, ap, color=ORANGE, linewidth=2, linestyle="--", label="mAP50–95")
right.set_ylabel("mAP na zbiorze walidacyjnym")
right.set_ylim(0, 1.05)

comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
for axes, place in ((left, "upper right"), (right, "lower right")):
    axes.axvline(best, color=GRAY, linewidth=1, linestyle=":", label=f"epoka {best}")
    axes.set_xlabel("epoka")
    axes.set_xlim(0, epochs[-1] + 1)
    axes.set_ylim(bottom=0)
    axes.yaxis.set_major_formatter(comma)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(loc=place, frameon=False)

fig.tight_layout()
fig.savefig(OUT / "training_curves.png", dpi=300)
print(f"{len(epochs)} epochs, best {best}, saved to {OUT / 'training_curves.png'}")
