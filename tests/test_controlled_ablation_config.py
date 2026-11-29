"""Protect the opt-in controlled-ablation notebook configuration."""
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ControlledAblationConfigTests(unittest.TestCase):
    def test_stock_vs_constrained_uses_distinct_batch_id(self):
        nb = json.loads((ROOT / "object_splat_batch_pipeline.ipynb").read_text())
        source = next(
            "".join(cell["source"]) for cell in nb["cells"]
            if "RUN_CONTROLLED_ABLATION = False" in "".join(cell.get("source", []))
        )
        part = source[source.index("RUN_CONTROLLED_ABLATION = False"):
                      source.index("MAX_OBJECTS_TO_RUN = None")]
        namespace = {}
        exec(part, namespace)
        self.assertEqual(namespace["PILOT_VARIANTS_TO_RUN"], ["ellipsoid_constrained"])
        self.assertEqual(namespace["BATCH_ID"], "all_volumetric_instances_ellipsoid_batch_v12")
        namespace = {}
        exec(part.replace("RUN_CONTROLLED_ABLATION = False",
                          "RUN_CONTROLLED_ABLATION = True", 1), namespace)
        self.assertEqual(namespace["PILOT_VARIANTS_TO_RUN"],
                         ["masked_baseline", "ellipsoid_constrained"])
        self.assertNotEqual(namespace["BATCH_ID"],
                            "all_volumetric_instances_ellipsoid_batch_v12")


if __name__ == "__main__":
    unittest.main()
