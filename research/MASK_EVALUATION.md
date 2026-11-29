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


## Integrated tracked-segmentation audit

The segmentation audit can also score its own accepted track masks against a
**manually curated** reference manifest. This is separate from the standalone
PNG directory scoring tool. Create a JSON file such as:

```json
{
  "schema": "segmentation_reference_manifest.v1",
  "entries": [
    {
      "frame_key": "frame_000010",
      "track_id": "chair_001",
      "mask_path": "references/chair_001/frame_000010.png"
    },
    {
      "frame_key": "frame_000011",
      "track_id": "chair_001",
      "mask_path": "references/chair_001/frame_000011.png"
    }
  ]
}
```

The identifiers above are illustrative: use the actual published `track_id` and
`frame_key` values from `accepted_mask_inventory.csv`. Paths to reference masks
are relative to the manifest location (or absolute). The images must be
single-channel PNG masks with 0 for background and nonzero for foreground and
must match the registered image dimensions.

Set `evaluation_reference_manifest` in
`configs/segmentation.json` (or `EVALUATION_REFERENCE_MANIFEST` in the Colab
segmentation notebook) to the manifest's absolute path, then run the `audit`
stage after successful detection, tracking, and layout. Leave the setting `null`
or `None` to retain the original audit behavior.

The new `audited_mask_evaluation.json` report appears in the segmentation
report directory. The audit matches masks on both frame key and persistent track
ID. If an annotated view has no accepted prediction, it is scored as empty,
rather than dropped. Include absent-object views (an all-black reference) to
measure false positives. **Do not infer that an object was absent merely because
the model omitted a detection.** A reference entry must explicitly state it.

This supervised evaluation is optional and requires human-verified annotations;
existing audit quality gates and normal training output are unchanged.

## Paired baseline-versus-experiment comparison

After evaluating the same annotated views with two model variants:

```bash
python -m pipelines.compare_mask_experiments \
  --baseline reports/baseline/audited_mask_evaluation.json \
  --experiment reports/constrained/audited_mask_evaluation.json \
  --output reports/comparison.json
```

This command refuses mismatched view/track identifiers, duplicate keys, and
different reference foreground counts. It reports paired changes in IoU,
precision, recall, and leakage. **Use the exact same frozen reference mask files,
camera poses and test split for both runs**; matching foreground counts alone
cannot prove that two reference masks are pixel-identical. Do not present these
descriptive deltas as statistically significant or as a demonstrated improvement
until actual baseline and experimental runs exist.

This also does not evaluate the 3D Gaussian training objective directly: it
compares 2D predicted masks. A further render-from-Gaussians step is required
for an honest end-to-end comparison of constrained Splatfacto variants.
