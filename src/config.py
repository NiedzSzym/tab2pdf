"""Paths and settings shared by several scripts (run them from the project folder)."""
from pathlib import Path

RAW = Path("data/raw")                      # downloaded videos, recXX.mp4
OUTPUTS = Path("outputs")                   # one folder of results per recording
RECORDINGS = Path("metadata/recordings.csv")
GROUND_TRUTH = Path("metadata/ground_truth")
MODEL = "models/best.pt"                    # YOLO weights used by the pipeline
CONFIDENCE = 0.25  # ignore detections the model is less than 25% sure about
