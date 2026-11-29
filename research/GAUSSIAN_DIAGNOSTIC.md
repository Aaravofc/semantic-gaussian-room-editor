# Gaussian semantic center-projection diagnostic

This is an **optional, class-level geometric diagnostic**, not a Gaussian
renderer and not a validated evaluation of object-isolation accuracy.

It projects the **centers** of Gaussian vertices labeled by `pipeline.ipynb`
into camera views, z-buffers their depths, and marks a pixel when the
closest visible center has the requested class label. Each center contributes
only one pixel. It does **not** model covariance ellipses, alpha compositing,
spherical harmonics, surface coverage, instance identities, or learned
semantic logits. Sparse coverage and poor IoU can be expected even with
visually acceptable full splat renders.

## Inputs

You need three matching artifacts from the **same** scene and coordinate system:

1. `semantic_recon/projection/splat_labeled.ply` from the semantic
   projection notebook, containing `x,y,z,semantic_label_id` per vertex.
   The notebook skips this PLY export when subsampling Gaussian points;
   run it without `MAX_POINTS_TO_LABEL` subsampling.
2. The exact `transforms.json` used to register that reconstruction, with
   `frames[].transform_matrix`, camera calibration and filenames.
3. A manually curated JSON list of **class-level** reference masks for
   held-out camera views. A 0/255 grayscale PNG mask must represent the
   complete visible area of the chosen semantic class in that view. Do not
   use a `track_id` as a `label_id`: this diagnostic evaluates semantic
   classes, not persistent object instances.

Create `gaussian_class_references.json` next to a `references/` folder:

```json
{
  "schema": "gaussian_class_reference_manifest.v1",
  "entries": [
    {
      "frame_key": "frame_000012",
      "label_id": 3,
      "mask_path": "references/frame_000012_class_3.png"
    },
    {
      "frame_key": "frame_000020",
      "label_id": 3,
      "mask_path": "references/frame_000020_class_3.png"
    }
  ]
}
```

The numbers above are examples. Use the `labels` list in
`splat_semantic_labels.json` to identify each semantic class ID. A reference
mask should have the exact view aspect ratio and calibration alignment.
If the mask is a resized version of the original image, the diagnostic
rescales `fx,fy,cx,cy` when source `w,h` are present in `transforms.json`.

Do not select test frames based on their final performance; freeze the view
selection and reference masks before comparing methods.

## Run from the repository

```bash
python -m pip install numpy Pillow plyfile
python -m pipelines.gaussian_center_diagnostic \
  --labeled-splat /path/to/splat_labeled.ply \
  --transforms /path/to/transforms.json \
  --references /path/to/gaussian_class_references.json \
  --output-dir /path/to/reports/gaussian_center_diagnostic
```

Use `--camera-convention opencv` only when the stored transforms actually
use OpenCV-style +Z-forward coordinates. The default is
`nerfstudio_opengl`, matching the semantic labeling notebook.

The command writes a diagnostic PNG for each referenced view and a
`gaussian_center_diagnostic.json` file containing per-view confusion
counts, IoU, precision, recall, leakage, and SHA-256 fingerprints of the
binarized reference mask. Mask hashes allow experiment comparisons to
reject changed ground truth; mask filenames alone are insufficient.

## Run from Colab

`pipeline.ipynb` includes a self-contained optional cell **immediately after**
the labeled splat export. It is disabled by default. Prepare the reference
manifest in the project Drive and change:

```python
RUN_GAUSSIAN_CENTER_DIAGNOSTIC = True
REFERENCE_MANIFEST = SCAN_DIR / 'evaluation' / 'gaussian_class_references.json'
```

The embedding is synchronized with the maintained Python implementations
using `python scripts/sync_projection_notebook.py`; CI checks that the
notebook and sources agree.

## Object-only splat exports and controlled ablation

The object-training notebook can now run a **matched stock versus constrained
experiment**. Set `RUN_CONTROLLED_ABLATION = True` in
`object_splat_batch_pipeline.ipynb`. This runs both the stock
`masked_baseline` and `ellipsoid_constrained` variants, using a distinct
batch ID from normal production-style runs. This option performs real training;
it is **not** executed by CI and requires your own configured GPU/room data.

An exported *single-object* splat may have `x,y,z` but no semantic label
field. For a qualitative center-projection check, run the same command as
above with `--object-splat`. Its reference manifest entries must use
`"label_id": 0` because every Gaussian belongs to that one object.

Run the stock and constrained exports independently with the same held-out
reference masks and their correct registered camera coordinate system. Then
compare the two JSON reports with
`python -m pipelines.compare_mask_experiments`. The comparison checks stable
view identifiers, reference foreground counts, and SHA-256 reference hashes.

**Coordinate warning:** use camera poses appropriate for each exported PLY.
Do not assume a Nerfstudio output is still in raw room coordinates if the
dataparser applied additional normalization. Verify the exported geometry
and transforms in a diagnostic view before interpreting any metric.

A lower or higher sparse-center IoU cannot establish that one Splatfacto
training method is visually better. Full Gaussian opacity-rendered masks and
held-out RGB fidelity are required for such a claim.

## Comparison and interpretation

You may compare two runs against identical references:

```bash
python -m pipelines.compare_mask_experiments \
  --baseline /path/to/baseline/gaussian_center_diagnostic.json \
  --experiment /path/to/experiment/gaussian_center_diagnostic.json \
  --output /path/to/paired_comparison.json
```

The comparison rejects mismatched camera/class keys, unequal reference
foreground counts, and differing reference hashes when present. It reports
descriptive score deltas, not statistical significance.

**Do not report this number as Gaussian-rendered segmentation IoU.** For
research claims about actual 3D Gaussian object isolation, export masks
from an opacity-composited semantic Gaussian renderer at held-out cameras
and compare those masks against the same annotations. Then measure rendered
appearance and object-background leakage under matched training settings.
The center-projection diagnostic is an earlier debugging gate, not that
final experiment.
