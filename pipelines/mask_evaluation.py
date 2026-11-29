"""Evaluate predicted binary segmentation masks against reference masks.

This measures *2D mask overlap*, not 3D Gaussian membership or reconstruction
quality. The CLI expects corresponding, already-aligned PNG masks from the same
camera view. Nonzero values are foreground; 0 is background.

Python's standard library handles the metrics and reports. Pillow is only
needed to read PNG images in the command-line workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import csv
import json
from pathlib import Path
from typing import Iterable


def score_binary_masks(predicted: Iterable, reference: Iterable) -> dict:
    """Calculate pixel-level overlap statistics for identically shaped 2D masks.

    Both masks must be nonempty rectangular sequences with identical dimensions.
    Empty-reference examples are reported separately to avoid concealing
    false positives by folding absent-object views into ordinary IoU averages.
    """
    pred_rows = [list(row) for row in predicted]
    ref_rows = [list(row) for row in reference]
    if not pred_rows or not ref_rows or not pred_rows[0] or not ref_rows[0]:
        raise ValueError("Masks must have nonempty dimensions")
    width = len(ref_rows[0])
    if (
        len(pred_rows) != len(ref_rows)
        or any(len(row) != width for row in pred_rows)
        or any(len(row) != width for row in ref_rows)
    ):
        raise ValueError("Mask dimensions must match and be rectangular")

    tp = fp = fn = 0
    for pred_row, ref_row in zip(pred_rows, ref_rows):
        for pred, actual in zip(pred_row, ref_row):
            p, r = bool(pred), bool(actual)
            tp += int(p and r)
            fp += int(p and not r)
            fn += int(not p and r)

    ref_present = tp + fn > 0
    predicted_present = tp + fp > 0
    # Scores undefined for an absent object are null, not a perfect 1.0.
    return {
        "pixels": len(ref_rows) * width,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "reference_present": ref_present,
        "predicted_present": predicted_present,
        "absent_view_false_positive": not ref_present and predicted_present,
        "iou": tp / (tp + fp + fn) if ref_present else None,
        "precision": tp / (tp + fp) if predicted_present else None,
        "recall": tp / (tp + fn) if ref_present else None,
        "leakage": fp / (tp + fp) if predicted_present else None,
    }


def _read_binary_png(path: Path, threshold: int) -> list[list[bool]]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("PNG evaluation requires Pillow: pip install Pillow") from exc
    with Image.open(path) as image:
        image = image.convert("L")
        width, height = image.size
        values = iter(image.getdata())
        return [[next(values) > threshold for _ in range(width)] for _ in range(height)]


def evaluate_directory(pred_dir: Path, reference_dir: Path, threshold: int = 127) -> dict:
    """Pair filenames exactly; do not silently skip unmatched camera views."""
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")
    if not pred_dir.is_dir() or not reference_dir.is_dir():
        raise ValueError("Both mask directories must exist")
    predictions = {p.name: p for p in pred_dir.glob("*.png")}
    references = {p.name: p for p in reference_dir.glob("*.png")}
    if not predictions or not references:
        raise ValueError("Both directories must contain PNG masks")
    if predictions.keys() != references.keys():
        missing = sorted(references.keys() - predictions.keys())
        extra = sorted(predictions.keys() - references.keys())
        raise ValueError(f"Mask files differ: missing predictions={missing}; extra predictions={extra}")

    rows = []
    for name in sorted(references):
        prediction = _read_binary_png(predictions[name], threshold)
        reference = _read_binary_png(references[name], threshold)
        result = score_binary_masks(prediction, reference)
        shape = f"{len(reference)}x{len(reference[0])}:".encode()
        reference_sha = hashlib.sha256(
            shape + bytes(int(bool(p)) for row in reference for p in row)
        ).hexdigest()
        rows.append({"view": name, "reference_sha256": reference_sha, **result})

    present = [row for row in rows if row["reference_present"]]
    def mean(key: str):
        values = [row[key] for row in present if row[key] is not None]
        return sum(values) / len(values) if values else None

    return {
        "summary": {
            "views": len(rows),
            "reference_present_views": len(present),
            "reference_absent_views": len(rows) - len(present),
            "absent_view_false_positives": sum(row["absent_view_false_positive"] for row in rows),
            "mean_iou_on_present_views": mean("iou"),
            "mean_recall_on_present_views": mean("recall"),
            "mean_precision_on_present_views": mean("precision"),
        },
        "per_view": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True, help="Predicted binary PNG masks")
    parser.add_argument("--reference-dir", type=Path, required=True, help="Reference binary PNG masks")
    parser.add_argument("--output-dir", type=Path, required=True, help="Report destination")
    parser.add_argument("--threshold", type=int, default=127, help="Pixels above threshold are foreground")
    args = parser.parse_args()
    report = evaluate_directory(args.pred_dir, args.reference_dir, args.threshold)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "mask_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    fieldnames = list(report["per_view"][0].keys())
    with (args.output_dir / "mask_metrics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report["per_view"])
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
