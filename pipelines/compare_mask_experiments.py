"""Compare matched baseline and experimental segmentation evaluation reports.

This is a paired comparison of 2D mask results, not a performance claim by
itself. It refuses to compare different evaluation keys or reference presence.
Both inputs are JSON reports from mask_evaluation or segmentation_audit_evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _index(report: dict) -> dict[tuple[str, ...], dict]:
    rows = report.get("per_view")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Report requires a nonempty per_view list")
    result = {}
    for row in rows:
        if "frame_key" in row and "track_id" in row:
            key = (str(row["frame_key"]), str(row["track_id"]))
        elif "view" in row:
            key = (str(row["view"]),)
        else:
            raise ValueError("Unrecognized evaluation row; missing stable view identifiers")
        if key in result:
            raise ValueError(f"Duplicate evaluation key: {key}")
        result[key] = row
    return result


def paired_comparison(baseline: dict, experiment: dict) -> dict:
    a, b = _index(baseline), _index(experiment)
    if a.keys() != b.keys():
        raise ValueError(
            "Evaluation view keys differ; use the same instances and test cameras "
            f"(baseline_only={sorted(a.keys() - b.keys())}, "
            f"experiment_only={sorted(b.keys() - a.keys())})"
        )

    metrics = ("iou", "precision", "recall", "leakage")
    pairs = []
    deltas: dict[str, list[float]] = {m: [] for m in metrics}
    for key in sorted(a):
        old, new = a[key], b[key]
        if old["reference_present"] != new["reference_present"]:
            raise ValueError(f"Reference presence differs for {key}")
        # Matching areas alone do not prove the annotation is identical.
        if (old["tp"] + old["fn"]) != (new["tp"] + new["fn"]):
            raise ValueError(f"Reference foreground size differs for {key}")
        old_hash, new_hash = old.get("reference_sha256"), new.get("reference_sha256")
        if (old_hash is None) != (new_hash is None):
            raise ValueError(f"Reference fingerprint missing from one report for {key}")
        if old_hash is not None and old_hash != new_hash:
            raise ValueError(f"Reference mask fingerprint differs for {key}")

        changes = {}
        for metric in metrics:
            lhs, rhs = old.get(metric), new.get(metric)
            if lhs is None or rhs is None:
                changes[metric] = None
                continue
            if not (math.isfinite(float(lhs)) and math.isfinite(float(rhs))):
                raise ValueError(f"Non-finite {metric} for {key}")
            diff = float(rhs) - float(lhs)
            changes[metric] = diff
            if old["reference_present"]:
                deltas[metric].append(diff)
        pairs.append({
            "key": list(key),
            "reference_present": bool(old["reference_present"]),
            "baseline": {m: old.get(m) for m in metrics},
            "experiment": {m: new.get(m) for m in metrics},
            "delta_experiment_minus_baseline": changes,
        })

    summary = {
        "paired_views": len(pairs),
        "present_reference_views": sum(p["reference_present"] for p in pairs),
        "metric_mean_delta_on_present_views": {
            metric: (sum(values) / len(values) if values else None)
            for metric, values in deltas.items()
        },
        "note": "Positive IoU/precision/recall deltas are better; negative leakage deltas are better. This is descriptive, not a significance test.",
    }
    return {"summary": summary, "pairs": pairs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    comparison = paired_comparison(
        json.loads(args.baseline.read_text(encoding="utf-8")),
        json.loads(args.experiment.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparison["summary"], indent=2))


if __name__ == "__main__":
    main()
