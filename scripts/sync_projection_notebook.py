"""Keep optional Gaussian diagnostic cells in pipeline.ipynb synchronized with source.

Run: python scripts/sync_projection_notebook.py
Check: python scripts/sync_projection_notebook.py --check
This does not execute the notebook or download model weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "pipeline.ipynb"
HEADING_ID = "gaussian-center-diagnostic-heading"
CELL_ID = "gaussian-center-diagnostic-code"


def source_cell() -> str:
    modules = [
        ("pipelines.mask_evaluation", ROOT / "pipelines" / "mask_evaluation.py"),
        ("pipelines.gaussian_center_diagnostic", ROOT / "pipelines" / "gaussian_center_diagnostic.py"),
    ]
    pieces = [
        "# Optional held-out diagnostic: no expensive rendering, does not modify training.",
        "import sys",
        "import types",
        "_package = sys.modules.setdefault('pipelines', types.ModuleType('pipelines'))",
        "_package.__path__ = []",
    ]
    for name, path in modules:
        source = path.read_text(encoding="utf-8")
        pieces.extend([
            f"_module = types.ModuleType({name!r})",
            "_module.__package__ = 'pipelines'",
            f"sys.modules[{name!r}] = _module",
            f"exec({json.dumps(source)}, _module.__dict__)",
        ])
    pieces.extend([
        "from pipelines.gaussian_center_diagnostic import evaluate_projection",
        "",
        "# Manually create reference masks and manifest before enabling.",
        "RUN_GAUSSIAN_CENTER_DIAGNOSTIC = False",
        "REFERENCE_MANIFEST = SCAN_DIR / 'evaluation' / 'gaussian_class_references.json'",
        "if RUN_GAUSSIAN_CENTER_DIAGNOSTIC:",
        "    if not augmented_splat_written:",
        "        raise RuntimeError('The labeled splat PLY was not written; projection diagnostic unavailable')",
        "    diagnostic_report = evaluate_projection(",
        "        OUTPUTS['labeled_splat_ply'], TRANSFORMS_PATH, REFERENCE_MANIFEST,",
        "        REPORT_DIR / 'gaussian_center_diagnostic', convention=CAMERA_CONVENTION,",
        "    )",
        "    print(diagnostic_report['summary'])",
    ])
    return "\n".join(pieces) + "\n"


def source_lines(value: str) -> list[str]:
    return value.splitlines(keepends=True)


def update_notebook(notebook: dict) -> dict:
    cells = notebook["cells"]
    heading = {
        "cell_type": "markdown",
        "id": HEADING_ID,
        "metadata": {},
        "source": source_lines(
            "## Optional: held-out Gaussian center projection diagnostic\n\n"
            "This approximates semantic visibility using a one-pixel-per-center depth buffer. "
            "It is **not** a Gaussian splat renderer, nor a substitute for full 3D "
            "segmentation quality evaluation. Set the flag in the following cell only "
            "after preparing explicit class-level reference masks.\n"
        ),
    }
    code = {
        "cell_type": "code",
        "execution_count": None,
        "id": CELL_ID,
        "metadata": {},
        "outputs": [],
        "source": source_lines(source_cell()),
    }
    # Existing cells are replaced, never duplicated; insert right after label export.
    cells[:] = [cell for cell in cells if cell.get("id") not in {HEADING_ID, CELL_ID}]
    export_idx = next(
        (i for i, cell in enumerate(cells)
         if "augmented_splat_written = write_augmented_gaussian_ply" in "".join(cell.get("source", []))),
        None,
    )
    if export_idx is None:
        raise RuntimeError("Could not locate labeled splat export cell in pipeline notebook")
    cells[export_idx + 1:export_idx + 1] = [heading, code]
    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    original = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    desired = update_notebook(original)
    rendered = json.dumps(desired, indent=1) + "\n"
    current = NOTEBOOK.read_text(encoding="utf-8")
    if args.check:
        if current != rendered:
            raise SystemExit("pipeline.ipynb differs from generated Gaussian evaluation cells")
        print("Projection notebook diagnostic cells are synchronized")
    else:
        NOTEBOOK.write_text(rendered, encoding="utf-8")
        print("Updated", NOTEBOOK)


if __name__ == "__main__":
    main()
