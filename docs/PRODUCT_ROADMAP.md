# Research Roadmap: Semantic Gaussian Reconstruction

This is a **research plan**, not a list of delivered product features. The immediate objective is to evaluate whether multiview segmentation evidence can reliably label Gaussians in a shared room reconstruction and whether constrained training improves object/background separation.

## Current implementations (not necessarily validated)
- One full-room Gaussian reconstruction and PLY export workflow.
- Grounding DINO and SAM 2.1 object mask tracking plus structural masks.
- Multiview semantic evidence attached to Gaussian centers and scene metadata.
- Experimental Splatfacto training constraints for foreground/background separation and containment.
- An unreliable browser-based proxy viewer, retained as experimental code only.

## Milestone 1: Establish a reproducible baseline
1. Select a real, authorized indoor scene and freeze the registered input images and camera transforms.
2. Record the exact reconstruction, segmentation, and fusion configurations.
3. Generate semantic assignments and preserve uncertain/unknown groups.
4. Save qualitative failure cases, not only successful views.

## Milestone 2: Quantify object-level segmentation
1. Freeze train/validation/test camera splits.
2. Manually curate reference object masks on held-out views.
3. Render predicted semantic masks from corresponding Gaussian viewpoints.
4. Measure mask IoU, precision, recall, completeness, background leakage, and absent-object false positives.
5. Register every run, including failures, in `research/experiment_registry.csv`.

See [the experiment protocol](../research/EXPERIMENT_PROTOCOL.md). Do not claim improvement before producing a reproducible baseline and paired results.

## Milestone 3: Evaluate constrained Gaussian training
Compare a standard reconstruction/object-splat baseline against the custom foreground/background and containment objectives under matched inputs, camera splits, and evaluation settings. Assess both isolation and preservation of object appearance. Avoid selecting settings based on the final test cameras.

## Later research, not current deliverables
- Probabilistic semantic membership per Gaussian, with calibrated abstention.
- Stable instance groups and object-level Gaussian transforms.
- Background completion after removal.
- Robust multi-room evaluation and an interactive editing interface.

The browser viewer is **not** a release milestone until semantic membership and actual Gaussian-level edits are validated. A polished UI cannot compensate for incorrect underlying object associations.
