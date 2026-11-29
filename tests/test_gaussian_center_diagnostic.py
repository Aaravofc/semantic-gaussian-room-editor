"""Synthetic camera and PLY contract tests for Gaussian center diagnostics."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from pipelines.gaussian_center_diagnostic import (
    camera_intrinsics,
    center_projection_mask,
    evaluate_projection,
    normalized_frame_key,
)


class GaussianDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.identity = np.eye(4).tolist()

    def test_frame_keys(self):
        self.assertEqual(normalized_frame_key("images/frame_0012.jpg"), "frame_000012")
        self.assertEqual(normalized_frame_key("img-5.png"), "frame_000005")

    def test_projection_opengl_and_occlusion(self):
        # At the central pixel a near non-target point occludes the target.
        xyz = [[0, 0, -2], [0, 0, -1], [1, 0, -2]]
        ids = [3, 2, 3]
        mask = center_projection_mask(
            xyz, ids, 3, self.identity, (2, 2, 2, 2), 5, 5
        )
        self.assertFalse(bool(mask[2, 2]))
        self.assertTrue(bool(mask[2, 3]))
        self.assertEqual(int(mask.sum()), 1)

    def test_projection_opencv(self):
        mask = center_projection_mask(
            [[0, 0, 2]], [7], 7, self.identity, (1, 1, 1, 1),
            3, 3, convention="opencv"
        )
        self.assertTrue(bool(mask[1, 1]))

    def test_camera_translation(self):
        translated = np.eye(4)
        translated[0, 3] = 1.0
        mask = center_projection_mask(
            [[1, 0, -2]], [4], 4, translated, (2, 2, 2, 2), 5, 5
        )
        self.assertTrue(bool(mask[2, 2]))

    def test_calibration_rescaling(self):
        fx, fy, cx, cy = camera_intrinsics(
            {}, {"fl_x": 8, "fl_y": 6, "cx": 4, "cy": 3, "w": 8, "h": 6},
            4, 3,
        )
        self.assertEqual((fx, fy, cx, cy), (4.0, 3.0, 2.0, 1.5))

    def test_out_of_view_and_behind(self):
        mask = center_projection_mask(
            [[0, 0, 2], [100, 0, -1]], [3, 3], 3,
            self.identity, (2, 2, 2, 2), 5, 5,
        )
        self.assertEqual(int(mask.sum()), 0)

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            center_projection_mask([[0, 0, -1]], [], 1,
                                   self.identity, (1, 1, 1, 1), 3, 3)
        with self.assertRaises(ValueError):
            center_projection_mask([[0, 0, -1]], [1], 1,
                                   self.identity, (1, 1, 1, 1), 0, 3)

    def test_intrinsics_angle_fallback(self):
        fx, fy, cx, cy = camera_intrinsics(
            {}, {"camera_angle_x": np.pi / 2}, 8, 6
        )
        self.assertAlmostEqual(fx, 4.0)
        self.assertAlmostEqual(fy, 4.0)
        self.assertEqual((cx, cy), (4.0, 3.0))

    def test_end_to_end_synthetic_labeled_ply(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vertices = np.array(
                [(0.0, 0.0, -2.0, 3), (0.0, 0.0, -1.0, 2)],
                dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                       ("semantic_label_id", "i4")],
            )
            ply = root / "labeled.ply"
            PlyData([PlyElement.describe(vertices, "vertex")]).write(str(ply))
            (root / "transforms.json").write_text(json.dumps({
                "fl_x": 2, "fl_y": 2, "cx": 2, "cy": 2,
                "frames": [{"file_path": "frame_000001.png",
                            "transform_matrix": self.identity}],
            }), encoding="utf-8")
            ref = np.zeros((5, 5), dtype=np.uint8)
            Image.fromarray(ref, "L").save(root / "truth.png")
            (root / "refs.json").write_text(json.dumps({
                "schema": "gaussian_class_reference_manifest.v1",
                "entries": [{"frame_key": "frame_000001", "label_id": 3,
                             "mask_path": "truth.png"}],
            }), encoding="utf-8")
            output = root / "reports"
            result = evaluate_projection(ply, root / "transforms.json",
                                         root / "refs.json", output)
            self.assertEqual(result["summary"]["absent_view_false_positives"], 0)
            self.assertEqual(result["per_view"][0]["fp"], 0)
            self.assertTrue((output / "frame_000001_class_3.png").exists())
            self.assertTrue((output / "gaussian_center_diagnostic.json").exists())


    def test_object_only_unlabeled_ply(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vertices = np.array(
                [(0.0, 0.0, -2.0)],
                dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")],
            )
            ply = root / "object.ply"
            PlyData([PlyElement.describe(vertices, "vertex")]).write(str(ply))
            (root / "transforms.json").write_text(json.dumps({
                "fl_x": 2, "fl_y": 2, "cx": 2, "cy": 2,
                "frames": [{"file_path": "frame_000001.png",
                            "transform_matrix": self.identity}],
            }), encoding="utf-8")
            truth = np.zeros((5, 5), dtype=np.uint8)
            truth[2, 2] = 255
            Image.fromarray(truth, "L").save(root / "truth.png")
            (root / "refs.json").write_text(json.dumps({
                "schema": "gaussian_class_reference_manifest.v1",
                "entries": [{"frame_key": "frame_000001", "label_id": 0,
                             "mask_path": "truth.png"}],
            }), encoding="utf-8")
            result = evaluate_projection(
                ply, root / "transforms.json", root / "refs.json", root / "report",
                object_splat=True,
            )
            self.assertEqual(result["summary"]["mean_iou_on_present_views"], 1.0)
            self.assertEqual(result["geometry_mode"], "single_object_export")
            with self.assertRaisesRegex(ValueError, "missing fields"):
                evaluate_projection(ply, root / "transforms.json",
                                    root / "refs.json", root / "failed")


if __name__ == "__main__":
    unittest.main()
