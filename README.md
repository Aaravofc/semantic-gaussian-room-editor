# Semantic 3D Room Reconstruction and Object Segmentation

**Research prototype exploring how to attach consistent object-level semantics to a reconstructed indoor 3D Gaussian scene.**

3D Gaussian Splatting can reconstruct the appearance of a room from registered images, but the representation does not automatically identify which Gaussians belong to a chair, table, wall, or other object. This project investigates a practical bridge between **scene reconstruction**, **multiview object segmentation**, and **Gaussian-level semantic evidence**.

The goal is object-aware 3D scene understanding, **not** a finished room editor.

## Research question

Can 2D masks tracked across multiple camera views be associated with a shared 3D Gaussian reconstruction to identify objects while preserving the quality of the underlying scene?

The prototype uses:
1. **Reconstruction:** register views, estimate camera poses, and train one full-room Gaussian Splat using Nerfstudio.
2. **Segmentation:** detect objects with Grounding DINO, propagate instances with SAM 2.1, and estimate structural masks.
3. **Multiview association:** project Gaussians into accepted masks, collect visibility- and overlap-aware evidence, and retain uncertain or unknown labels.
4. **Object-isolation experiments:** modify Splatfacto training with mask-aware foreground/background terms and geometric containment constraints. These are experiments, not proven improvements.

![Pipeline architecture](docs/architecture.svg)

## Where the project stands

| Component | Status | Relevant files |
| --- | --- | --- |
| Full-room Gaussian reconstruction and export | Implemented workflow; real-scene results depend on capture and training setup | `reconstruction.ipynb` |
| Grounding DINO detection and SAM 2.1 tracking | Implemented pipeline; quality depends on masks and occlusions | `segmentation.ipynb`, `pipelines/tracked_segmentation.py` |
| Multiview semantic evidence and scene metadata | Implemented workflow; not a validated accuracy claim | `pipeline.ipynb` |
| Constrained Gaussian training | Experimental implementation; controlled comparison outstanding | `object_splat_batch_pipeline.ipynb`, `pipelines/object_constrained_splatfacto.py` |
| Browser-based proxy editing | Experimental and currently unreliable; not a supported project result | `viewer/` |

**Evidence caveat:** The checked-in `research/experiment_registry.csv` has no experiment rows. This repository does **not** demonstrate a quantified improvement over a baseline or validated generalization across rooms.

## How to explore the pipeline

The primary workflow is split into Google Colab notebooks:

1. `reconstruction.ipynb` — register frames, train one coherent room splat, export `splat.ply`.
2. `segmentation.ipynb` — detect and track objects, generate structural masks, and audit segmentation.
3. `pipeline.ipynb` — associate masks with the room's Gaussians and export semantic metadata.
4. `object_splat_batch_pipeline.ipynb` — investigate constrained object-specific Gaussian training.

The maintained Python logic is in `pipelines/`; `scripts/` contains notebook builders, migration/compatibility utilities, and synthetic-data generation. This is a research workflow with GPU and checkpoint requirements, **not** a one-command turnkey pipeline.

For segmentation experiments, copy `configs/segmentation.example.json`, update the local absolute paths, then run:

```bash
python -m pipelines.tracked_segmentation --config configs/segmentation.json --stage validate
python -m pipelines.tracked_segmentation --config configs/segmentation.json --stage all
```

The larger environments are separated by task:

```bash
pip install -r requirements-segmentation.txt
pip install -r requirements-object-splat.txt
```

Install a compatible CUDA-enabled PyTorch build first. The object-splat environment targets Python 3.11/3.12, NumPy 1.26.4 and Nerfstudio 1.1.5; SAM 2.1 requires its upstream repository and weights. Exact compatibility depends on the GPU/runtime.

## First measurable evaluation step

A standalone mask-scoring command now compares **aligned predicted and reference PNG masks**
for the same object and camera views. It reports per-view IoU, precision, recall, leakage,
and false positives when an object is absent. This is a 2D evaluation utility, **not** a
validated result for the full 3D pipeline.

```bash
pip install Pillow
python -m pipelines.mask_evaluation \
  --pred-dir predicted \
  --reference-dir reference \
  --output-dir results/mask_eval
```

See [the input contract and caveats](research/MASK_EVALUATION.md). No evaluation
numbers should be reported until reference masks and actual predictions are supplied.

## Held-out Gaussian projection diagnostic

After the semantic-labeling notebook exports `splat_labeled.ply`, an optional
diagnostic projects the labeled Gaussian **centers** into registered camera
views and compares them with manually curated class-level reference masks.
It is a sparse center projection, **not** a full Gaussian alpha-rendered
segmentation benchmark. The optional cell in `pipeline.ipynb` runs this
check without a separate repository checkout in Colab.

See [the diagnostic instructions](research/GAUSSIAN_DIAGNOSTIC.md) for the
reference manifest, CLI and limitations. Do not claim quantitative
Gaussian object-isolation improvements from center-projection scores.

## Tests

Fast tests exercise contracts and selected behaviors without downloading the full GPU model stack:

```bash
python -m unittest discover -s tests -v
```

These tests do **not** establish end-to-end reconstruction quality, object segmentation accuracy, or improvements in background separation. See [research/EXPERIMENT_PROTOCOL.md](research/EXPERIMENT_PROTOCOL.md) and [research/OBJECT_SPLAT_EXPERIMENT_PROTOCOL.md](research/OBJECT_SPLAT_EXPERIMENT_PROTOCOL.md) for the proposed evaluation procedure.

## Outputs and examples

The `demo/scan_demo/` folder contains **synthetic** scene files created with `scripts/generate_synthetic_demo.py`. They are useful for checking output formats and visual inspection, **not** evidence of performance on a captured room.

The repository can export Gaussian scenes and semantic metadata; see [the architecture document](docs/GAUSSIAN_SEMANTIC_ARCHITECTURE.md) for details on confidence, view support, and unknown labels.

## Limitations and next experiments

- Masks can be inconsistent across viewpoints and under occlusion; votes can assign background Gaussians to foreground objects.
- Confidence, segmentation completeness, and leakage have not yet been systematically evaluated on held-out real-room views.
- The constrained Splatfacto implementation is a hypothesis under investigation, not a demonstrated performance gain.
- Stable Gaussian-level object membership and actual object transforms are future work.
- The browser [viewer](viewer/README.md) is retained as an **experimental prototype**. It performs proxy/scene-level operations, not reliable edits to individual Gaussian objects. It is **not** the central project deliverable.

**Suggested next milestone:** freeze a real-room test capture and camera split, curate reference masks, render semantic results from held-out viewpoints, and report IoU, completeness, and foreground/background leakage for a baseline and constrained method. Record completed runs and failures in the experiment registry.

See [research/RESEARCH_PLAN.md](research/RESEARCH_PLAN.md) and [docs/PRODUCT_ROADMAP.md](docs/PRODUCT_ROADMAP.md) for longer-term ideas, clearly separate from demonstrated results.

## Data, attribution, and license

Real room captures, scans, checkpoints, and training outputs should not be committed unless sharing is authorized. The bundled demo is synthetic. The implementation builds on Nerfstudio/Splatfacto, Grounding DINO, Meta SAM 2.1, SegFormer, and optional viewer dependencies; their respective licenses and model terms apply.

Original repository code is available under the [MIT License](LICENSE).
