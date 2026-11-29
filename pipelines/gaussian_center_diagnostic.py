"""Diagnostic projection of semantic Gaussian *centers* into held-out camera views.

This deliberately does NOT render Gaussian covariance, opacity or alpha compositing.
It is a sparse, z-buffered center-projection diagnostic useful for catching wrong
labels/camera coordinates. It must not be presented as a photorealistic Gaussian
semantic render or a measure of full surface segmentation quality.

Dependencies for the command-line interface: numpy, plyfile, Pillow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def normalized_frame_key(path: str) -> str:
    stem = Path(str(path)).stem.lower()
    match = re.search(r"(?:frame|image|img)[_\- ]*0*(\d+)$", stem)
    if match:
        return f"frame_{int(match.group(1)):06d}"
    if stem.isdigit():
        return f"frame_{int(stem):06d}"
    return stem


def camera_intrinsics(frame: dict, transforms: dict, width: int, height: int) -> tuple[float, ...]:
    """Use the same focal-length fallbacks as the semantic-labeling notebook."""
    fx = frame.get("fl_x", transforms.get("fl_x"))
    fy = frame.get("fl_y", transforms.get("fl_y", fx))
    # Intrinsics may be calibrated at the original image resolution.
    source_width = float(frame.get("w", transforms.get("w", width)))
    source_height = float(frame.get("h", transforms.get("h", height)))
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Invalid camera calibration dimensions")
    cx = frame.get("cx", transforms.get("cx", source_width / 2))
    cy = frame.get("cy", transforms.get("cy", source_height / 2))
    if fx is None or fy is None:
        angle = frame.get("camera_angle_x", transforms.get("camera_angle_x"))
        if angle is None:
            raise ValueError("Camera needs fl_x/fl_y or camera_angle_x")
        fx = (source_width / 2) / math.tan(float(angle) / 2)
        fy = fx
    sx, sy = width / source_width, height / source_height
    values = tuple(float(x) for x in (fx * sx, fy * sy, float(cx) * sx, float(cy) * sy))
    if not all(math.isfinite(x) for x in values) or values[0] <= 0 or values[1] <= 0:
        raise ValueError("Invalid camera intrinsics")
    return values


def center_projection_mask(
    xyz, label_ids, target_label_id: int, transform_matrix, intrinsics,
    width: int, height: int, *, convention: str = "nerfstudio_opengl",
    depth_tolerance: float = 1e-4,
):
    """Project every Gaussian center; nearest-depth labels claim each covered pixel.

    Accepts arrays or array-like values. Unknown and other-class centers can
    occlude the target. A center contributes only one pixel; no splat footprint
    or alpha is modeled. All geometry and labels must share one coordinate frame.
    """
    import numpy as np

    if width <= 0 or height <= 0 or depth_tolerance < 0:
        raise ValueError("Invalid image dimensions or depth tolerance")
    if convention not in ("nerfstudio_opengl", "opencv"):
        raise ValueError("Unsupported camera convention")
    pts = np.asarray(xyz, dtype=np.float64)
    labels = np.asarray(label_ids)
    camera = np.asarray(transform_matrix, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or labels.ndim != 1 or len(labels) != len(pts):
        raise ValueError("Points must be Nx3 with one label per point")
    if camera.shape != (4, 4) or not np.isfinite(camera).all():
        raise ValueError("Expected a finite 4x4 camera-to-world matrix")
    if not np.isfinite(pts).all():
        raise ValueError("Point positions must be finite")
    if len(intrinsics) != 4:
        raise ValueError("Expected fx, fy, cx, cy")
    fx, fy, cx, cy = [float(x) for x in intrinsics]
    if not all(math.isfinite(v) for v in (fx, fy, cx, cy)) or fx <= 0 or fy <= 0:
        raise ValueError("Invalid intrinsics")
    if not np.allclose(camera[3], [0, 0, 0, 1]):
        raise ValueError("Camera matrix must have homogeneous last row")

    hom = np.column_stack([pts, np.ones(len(pts))])
    # camera is camera-to-world; invert to project world-space scene points.
    camera_points = (np.linalg.inv(camera) @ hom.T).T[:, :3]
    if convention == "nerfstudio_opengl":
        z = -camera_points[:, 2]
        x, y = camera_points[:, 0], -camera_points[:, 1]
    else:
        z = camera_points[:, 2]
        x, y = camera_points[:, 0], camera_points[:, 1]

    infront = np.isfinite(z) & (z > 1e-6)
    idx = np.flatnonzero(infront)
    if not len(idx):
        return np.zeros((height, width), dtype=bool)
    u = fx * x[idx] / z[idx] + cx
    v = fy * y[idx] / z[idx] + cy
    valid = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    idx = idx[valid]
    u = np.floor(u[valid]).astype(np.int64)
    v = np.floor(v[valid]).astype(np.int64)
    if not len(idx):
        return np.zeros((height, width), dtype=bool)

    pixel = v * width + u
    zvalues = z[idx]
    nearest = np.full(height * width, np.inf, dtype=np.float64)
    np.minimum.at(nearest, pixel, zvalues)
    # Only nearest center(s) at each pixel count as visible, within tolerance.
    visible = zvalues <= nearest[pixel] + depth_tolerance
    predicted = np.zeros(height * width, dtype=bool)
    target = np.asarray(labels[idx] == target_label_id, dtype=bool)
    predicted[pixel[visible & target]] = True
    # If a non-target center is strictly nearer, the target never passes visible.
    return predicted.reshape(height, width)


def evaluate_projection(
    splat_path: Path, transforms_path: Path, reference_manifest_path: Path,
    output_dir: Path, *, convention: str = "nerfstudio_opengl",
    max_views: int | None = None, object_splat: bool = False,
) -> dict:
    """Score a class-level center projection against explicitly listed references."""
    import numpy as np
    from PIL import Image
    from plyfile import PlyData

    transforms = json.loads(Path(transforms_path).read_text(encoding="utf-8"))
    frames = transforms.get("frames", [])
    by_key: dict[str, dict] = {}
    for frame in frames:
        source = frame.get("file_path") or frame.get("filename") or frame.get("image_path")
        if not source:
            raise ValueError("Frame lacks image path")
        key = normalized_frame_key(source)
        if key in by_key:
            raise ValueError(f"Duplicate normalized camera frame key {key}")
        by_key[key] = frame

    manifest_path = Path(reference_manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "gaussian_class_reference_manifest.v1":
        raise ValueError("Expected gaussian_class_reference_manifest.v1")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Reference manifest needs nonempty entries")
    if max_views is not None and max_views <= 0:
        raise ValueError("max_views must be positive")
    if max_views is not None:
        entries = entries[:max_views]

    ply = PlyData.read(str(splat_path))
    vertex = ply["vertex"].data
    required = {"x", "y", "z"} | (set() if object_splat else {"semantic_label_id"})
    if not required.issubset(vertex.dtype.names or []):
        raise ValueError(f"PLY missing fields: {sorted(required - set(vertex.dtype.names or []))}")
    xyz = np.column_stack([vertex[k] for k in ("x", "y", "z")])
    # Object-specific splat exports have no semantic class field. Their entire
    # point set represents one target; use class ID 0 in the reference manifest.
    labels = (np.zeros(len(xyz), dtype=np.int64) if object_splat
              else np.asarray(vertex["semantic_label_id"], dtype=np.int64))
    if not len(xyz):
        raise ValueError("Labeled PLY has no Gaussian vertices")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_view = []
    seen = set()
    from pipelines.mask_evaluation import score_binary_masks
    for entry in entries:
        frame_key = str(entry["frame_key"])
        label = int(entry["label_id"])
        if object_splat and label != 0:
            raise ValueError("Object-only splats require reference label_id 0")
        key = (frame_key, label)
        if key in seen:
            raise ValueError(f"Repeated frame/label reference {key}")
        seen.add(key)
        if frame_key not in by_key:
            raise ValueError(f"No camera transform found for {frame_key}")
        mask_path = Path(entry["mask_path"])
        if not mask_path.is_absolute():
            mask_path = manifest_path.parent / mask_path
        with Image.open(mask_path) as image:
            # Require a single-channel ground-truth mask; RGB palettes can hide IDs.
            if image.mode not in ("1", "L"):
                raise ValueError(f"Reference mask must be grayscale: {mask_path}")
            ground_truth = np.asarray(image.convert("L")) > 0
        height, width = ground_truth.shape
        frame = by_key[frame_key]
        intrinsics = camera_intrinsics(frame, transforms, width, height)
        predicted = center_projection_mask(
            xyz, labels, label, frame["transform_matrix"], intrinsics,
            width, height, convention=convention,
        )
        # Class-level center projection, not an opacity-composited Gaussian render.
        score = score_binary_masks(predicted, ground_truth)
        reference_sha = hashlib.sha256(
            f"{height}x{width}:".encode() + np.asarray(ground_truth, dtype=np.uint8).tobytes()
        ).hexdigest()
        per_view.append({"view": f"{frame_key}:class_{label}", "frame_key": frame_key,
                         "label_id": label, "reference_sha256": reference_sha, **score})
        file_name = f"{frame_key}_class_{label}.png"
        Image.fromarray((predicted * 255).astype(np.uint8), "L").save(output_dir / file_name)

    present = [r for r in per_view if r["reference_present"]]
    def average(field):
        vals = [r[field] for r in present if r[field] is not None]
        return sum(vals) / len(vals) if vals else None
    report = {
        "schema": "gaussian_center_projection_diagnostic.v1",
        "method": "nearest-center z-buffer, one-pixel-per-center; not Gaussian rendering",
        "geometry_mode": "single_object_export" if object_splat else "class_labeled_scene",
        "inputs": {"splat": str(splat_path), "transforms": str(transforms_path),
                   "references": str(manifest_path), "camera_convention": convention},
        "summary": {"views": len(per_view),
                    "present_reference_views": len(present),
                    "absent_reference_views": len(per_view) - len(present),
                    "absent_view_false_positives": sum(r["absent_view_false_positive"] for r in per_view),
                    "mean_iou_on_present_views": average("iou")},
        "per_view": per_view,
    }
    (output_dir / "gaussian_center_diagnostic.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled-splat", type=Path, required=True)
    parser.add_argument("--transforms", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--object-splat", action="store_true",
                        help="Treat all points in an object-only PLY as target class ID 0")
    parser.add_argument("--camera-convention", choices=("nerfstudio_opengl", "opencv"),
                        default="nerfstudio_opengl")
    args = parser.parse_args()
    result = evaluate_projection(args.labeled_splat, args.transforms, args.references,
                                 args.output_dir, convention=args.camera_convention,
                                 object_splat=args.object_splat)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
