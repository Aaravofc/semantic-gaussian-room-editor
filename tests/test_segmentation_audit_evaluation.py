import unittest
from pathlib import Path

from pipelines.segmentation_audit_evaluation import evaluate_audit_inventory


class AuditReferenceEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.masks = {
            "truth-present": [[1, 0], [0, 1]],
            "truth-absent": [[0, 0], [0, 0]],
            "prediction": [[1, 1], [0, 0]],
            "unexpected": [[1, 0], [0, 0]],
        }
        self.read = lambda path: self.masks[str(path)]

    def test_present_and_absent_views_with_missing_prediction(self):
        inventory = [
            {"frame_key": "f1", "track_id": "chair_1", "mask_path": "prediction"},
            {"frame_key": "f2", "track_id": "chair_1", "mask_path": "unexpected"},
        ]
        refs = [
            {"frame_key": "f1", "track_id": "chair_1", "mask_path": "truth-present"},
            {"frame_key": "f2", "track_id": "chair_1", "mask_path": "truth-absent"},
            {"frame_key": "f3", "track_id": "chair_1", "mask_path": "truth-present"},
        ]
        result = evaluate_audit_inventory(inventory, refs, self.read)
        summary = result["summary"]
        self.assertEqual(summary["evaluated_views"], 3)
        self.assertEqual(summary["missing_prediction_views"], 1)
        self.assertEqual(summary["absent_view_false_positives"], 1)
        self.assertEqual(summary["reference_present_views"], 2)
        self.assertAlmostEqual(summary["mean_iou_on_present_views"], (1 / 3 + 0) / 2)
        self.assertEqual(result["per_view"][2]["fn"], 2)

    def test_duplicate_reference_rejected(self):
        refs = [
            {"frame_key": "f1", "track_id": "a", "mask_path": "truth-absent"},
            {"frame_key": "f1", "track_id": "a", "mask_path": "truth-absent"},
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate reference"):
            evaluate_audit_inventory([], refs, self.read)

    def test_duplicate_prediction_rejected(self):
        inventory = [
            {"frame_key": "f1", "track_id": "a", "mask_path": "prediction"},
            {"frame_key": "f1", "track_id": "a", "mask_path": "prediction"},
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate audited prediction"):
            evaluate_audit_inventory(inventory, [
                {"frame_key": "f1", "track_id": "a", "mask_path": "truth-present"}
            ], self.read)

    def test_empty_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            evaluate_audit_inventory([], [], self.read)


if __name__ == "__main__":
    unittest.main()
