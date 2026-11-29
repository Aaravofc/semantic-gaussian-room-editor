# Mask evaluation: first reproducible baseline

The command below compares **already aligned 2D predicted masks** with manually curated
reference masks for the same object and camera views. It does not yet render semantic
IDs from Gaussians, solve multiview correspondence, or measure 3D segmentation.

## Inputs

Prepare a directory of predicted PNG masks and one of reference PNG masks:

```text
predicted/
  camera_0001.png
  camera_0002.png
reference/
  camera_0001.png
  camera_0002.png
```

Each pair must represent **the same instance at the same camera and image size**, with
foreground pixels nonzero and background black. Use one object per evaluation set.
Both directories must contain exactly the same filenames. Export a single-channel
binary mask if the source is a colored label image; do not evaluate color intensity
as though it were an object ID.

## Run

```bash
pip install Pillow
python -m pipelines.mask_evaluation \
  --pred-dir predicted \
  --reference-dir reference \
  --output-dir results/mask_eval
```

The default binary threshold is 127 (pixels > 127 are foreground). The command writes
`mask_metrics.csv` (per view) and `mask_metrics.json` (per-view results and summary).

- **IoU:** intersection divided by union, measured only when an object exists in the reference.
- **Precision:** intersection divided by predicted foreground.
- **Recall:** intersection divided by reference foreground.
- **Leakage:** predicted foreground outside the reference divided by predicted foreground.
- **Absent-view false positives:** reference has no object but prediction has foreground.

Undefined scores are reported as `null`, not silently treated as perfect. The
summary macro-averages present-reference views, and separately counts false
positives on absent-reference views. No training or test split is created by this
script; freeze camera splits and masks separately.

## Limitations

The masks must come from a reproducible render or model output, not manually adjusted
screenshots. This measures 2D overlap only. It cannot establish Gaussian geometry
quality, rendering fidelity, object editing quality, or an improvement over a baseline.
For a controlled experiment, run this independently on a baseline and modified
model with identical inputs and camera views, then register both results in
`research/experiment_registry.csv`.
