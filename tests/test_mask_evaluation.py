"""Fast evaluation-contract tests, no GPU and no image dependencies."""
import tempfile
import unittest
from pathlib import Path

from pipelines.mask_evaluation import evaluate_directory, score_binary_masks


class MaskEvaluationTests(unittest.TestCase):
    def test_perfect_overlap(self):
        result = score_binary_masks([[1, 0], [0, 1]], [[1, 0], [0, 1]])
        self.assertEqual(result["iou"], 1.0)
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["leakage"], 0.0)

    def test_false_positive_and_negative(self):
        result = score_binary_masks([[1, 1], [0, 0]], [[1, 0], [1, 0]])
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertAlmostEqual(result["iou"], 1 / 3)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["leakage"], 0.5)

    def test_absent_reference_with_hallucinated_object(self):
        result = score_binary_masks([[1, 0]], [[0, 0]])
        self.assertTrue(result["absent_view_false_positive"])
        self.assertIsNone(result["iou"])
        self.assertIsNone(result["recall"])
        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["leakage"], 1.0)

    def test_both_absent_is_not_misleading_perfect_iou(self):
        result = score_binary_masks([[0, 0]], [[0, 0]])
        self.assertFalse(result["absent_view_false_positive"])
        self.assertIsNone(result["iou"])
        self.assertIsNone(result["precision"])

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            score_binary_masks([[1, 0]], [[1]])
        with self.assertRaises(ValueError):
            score_binary_masks([[1], [1, 0]], [[1], [0]])

    def test_unmatched_files_are_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            pred = Path(directory) / "pred"
            ref = Path(directory) / "ref"
            pred.mkdir()
            ref.mkdir()
            (pred / "a.png").write_bytes(b"placeholder")
            (ref / "b.png").write_bytes(b"placeholder")
            with self.assertRaisesRegex(ValueError, "Mask files differ"):
                evaluate_directory(pred, ref)


if __name__ == "__main__":
    unittest.main()
