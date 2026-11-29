import copy
import unittest

from pipelines.compare_mask_experiments import paired_comparison


def report(iou=0.5, view="f1", present=True, reference_pixels=2):
    return {"per_view": [{
        "frame_key": view, "track_id": "chair_01",
        "reference_present": present,
        "tp": 1 if present else 0,
        "fn": reference_pixels - 1 if present else 0,
        "iou": iou if present else None,
        "precision": 0.5,
        "recall": 0.5 if present else None,
        "leakage": 0.5,
    }]}


class ComparisonTests(unittest.TestCase):
    def test_paired_delta(self):
        result = paired_comparison(report(0.5), report(0.75))
        self.assertEqual(result["summary"]["paired_views"], 1)
        self.assertAlmostEqual(
            result["summary"]["metric_mean_delta_on_present_views"]["iou"],
            0.25,
        )

    def test_mismatched_view_rejected(self):
        with self.assertRaisesRegex(ValueError, "view keys differ"):
            paired_comparison(report(view="f1"), report(view="f2"))

    def test_reference_presence_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "Reference presence differs"):
            paired_comparison(report(present=True), report(present=False))

    def test_reference_support_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "foreground size differs"):
            paired_comparison(report(reference_pixels=2), report(reference_pixels=3))

    def test_reference_fingerprint_mismatch_rejected(self):
        baseline, experiment = report(), report()
        baseline["per_view"][0]["reference_sha256"] = "a" * 64
        experiment["per_view"][0]["reference_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint differs"):
            paired_comparison(baseline, experiment)

    def test_missing_reference_fingerprint_rejected(self):
        baseline, experiment = report(), report()
        baseline["per_view"][0]["reference_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint missing"):
            paired_comparison(baseline, experiment)

    def test_empty_report_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            paired_comparison({"per_view": []}, report())

    def test_duplicate_keys_rejected(self):
        source = report()
        source["per_view"].append(copy.deepcopy(source["per_view"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            paired_comparison(source, report())


if __name__ == "__main__":
    unittest.main()
