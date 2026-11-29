"""Optional supervised evaluation of accepted segmentation audit masks.

Reference manifest entries identify (frame_key, track_id) and a manually verified
binary reference mask. Predicted paths are discovered from the audit inventory, so
a missing accepted prediction is counted as an empty mask, not silently skipped.
This evaluates 2D tracking masks only, not projected Gaussian semantics.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from pipelines.mask_evaluation import score_binary_masks


def evaluate_audit_inventory(
    inventory_rows: list[dict],
    reference_entries: list[dict],
    read_mask: Callable[[Path], list[list[bool]]],
) -> dict:
    """Evaluate exactly one labeled track in each explicitly annotated frame.

    Reject duplicate inventory/annotation keys because otherwise one file could
    silently overwrite another. Reference entries must include frame_key, track_id,
    mask_path. Mask dimensions and validity are checked by score_binary_masks.
    """
    predictions: dict[tuple[str, str], Path] = {}
    for row in inventory_rows:
        if not row.get("track_id"):
            continue
        key = (str(row["frame_key"]), str(row["track_id"]))
        if key in predictions:
            raise ValueError(f"Duplicate audited prediction for {key}")
        predictions[key] = Path(row["mask_path"])

    seen: set[tuple[str, str]] = set()
    results: list[dict] = []
    for entry in reference_entries:
        key = (str(entry["frame_key"]), str(entry["track_id"]))
        if key in seen:
            raise ValueError(f"Duplicate reference entry for {key}")
        seen.add(key)
        reference = read_mask(Path(entry["mask_path"]))
        if not reference or not reference[0]:
            raise ValueError(f"Empty reference mask for {key}")
        predicted = (
            read_mask(predictions[key])
            if key in predictions
            else [[False] * len(reference[0]) for _ in range(len(reference))]
        )
        result = score_binary_masks(predicted, reference)
        height, width = len(reference), len(reference[0])
        digest = hashlib.sha256(
            f"{height}x{width}:".encode()
            + bytes(int(bool(value)) for row in reference for value in row)
        ).hexdigest()
        results.append({"frame_key": key[0], "track_id": key[1],
                        "reference_sha256": digest, **result})

    if not results:
        raise ValueError("Reference manifest must contain at least one entry")

    present = [r for r in results if r["reference_present"]]
    def mean(name: str):
        values = [r[name] for r in present if r[name] is not None]
        return sum(values) / len(values) if values else None

    return {
        "summary": {
            "evaluated_views": len(results),
            "reference_present_views": len(present),
            "reference_absent_views": len(results) - len(present),
            "absent_view_false_positives": sum(r["absent_view_false_positive"] for r in results),
            "missing_prediction_views": sum(
                (r["frame_key"], r["track_id"]) not in predictions for r in results
            ),
            "mean_iou_on_present_views": mean("iou"),
            "mean_precision_on_present_views": mean("precision"),
            "mean_recall_on_present_views": mean("recall"),
            "mean_leakage_on_present_views": mean("leakage"),
        },
        "per_view": results,
    }


def evaluate_from_manifest(inventory_rows: list[dict], manifest_path: Path) -> dict:
    """Load verified PNG masks via OpenCV, preserving audit binary convention (>0)."""
    import cv2

    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "segmentation_reference_manifest.v1":
        raise ValueError("Expected segmentation_reference_manifest.v1")
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Reference manifest entries must be a list")

    def read_mask(path: Path):
        if not path.is_absolute():
            path = manifest_path.parent / path
        array = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if array is None:
            raise ValueError(f"Unreadable reference or prediction mask: {path}")
        return (array > 0).tolist()

    return evaluate_audit_inventory(inventory_rows, entries, read_mask)
