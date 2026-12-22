# figures

Scripts that make the figures for the thesis. Run them from the project folder,
for example `python figures/figure_views.py`. Images go to `outputs/figures/`.

| Script | Thesis section | Output |
|---|---|---|
| `figure_roi_steps.py` | 6.1 ROI and strings | `roi_a_frame.png`, `roi_b_binary.png`, `roi_c_opened.png` |
| `figure_views.py` | 6.2 views | `views_changes.png`, `view_a_frame.png`, `view_b_median.png` |
| `figure_stitch.py` | 6.3 stitching | `stitch_a_view.png`, `stitch_b_content.png`, `stitch_c_overlap.png`, `stitch_d_strip.png` (needs `outputs/rec01` from main.py) |
| `figure_tiles.py` | 6.4 tiles, 6.5 reconstruction | `tiles_a_before.png`, `tiles_b_after.png`, `tiles_c_detect.png`, `assemble_a.png` (needs `outputs/rec01` and `outputs/rec03`) |
| `figure_timing.py` | 6.6 timing | `timing_a_frame.png`, `timing_b_diff.png`, `timing_c_curve.png` (needs `outputs/rec01` and the video) |
| `figure_training.py` | 7.5 training | `training_curves.png` (needs `notebooks/results_v3.csv`) |
