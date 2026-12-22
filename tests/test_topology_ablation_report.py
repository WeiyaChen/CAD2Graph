import unittest

from scripts.compare_topology_ablation import (
    metric_rows,
    per_class_rows,
    validate_manifests,
)


class TopologyAblationReportTests(unittest.TestCase):
    @staticmethod
    def manifest(mode):
        runs = {
            "type_LLMMultiStage": {
                "topology_context_mode": mode, "n_bench_covered": 39,
            }
        }
        if mode == "enriched":
            hashes = {str(index): "hash" for index in range(39)}
            for contour in ("CDT", "RGP", "VecFloorSeg"):
                runs[f"e2e_{contour}_LLMMultiStage"] = {
                    "topology_context_mode": mode,
                    "n_bench_covered": 39,
                    "canonical_raw_sha256": hashes,
                }
            for contour in ("CDT", "RGP"):
                runs[f"ablation_acd_off_{contour}_LLMMultiStage"] = {
                    "topology_context_mode": mode,
                    "n_bench_covered": 39,
                    "paired_pre_acd_sha256": hashes,
                }
        return {"runs": runs}

    def test_complete_paired_manifests_validate(self):
        validate_manifests(self.manifest("weak"), self.manifest("enriched"), 39)

    def test_weak_acd_manifest_is_rejected(self):
        enriched = self.manifest("enriched")
        enriched["runs"]["ablation_acd_off_CDT_LLMMultiStage"][
            "topology_context_mode"
        ] = "weak"
        with self.assertRaises(RuntimeError):
            validate_manifests(self.manifest("weak"), enriched, 39)

    def test_metric_rows_include_target_class_delta(self):
        def scores(macro, corridor):
            aggregate = {
                "accuracy": macro,
                "coverage": 1.0,
                "macro_f1": macro,
                "weighted_f1": macro,
                "f1_by_class": [corridor, 0.2, 0.3],
            }
            return {
                "label_space": {
                    "classes": ["Corridor", "ElevatorShaft", "Stairwell"]
                },
                "type_task": {"LLMMultiStage": {"aggregate": aggregate}},
            }

        rows = metric_rows(scores(0.4, 0.3), scores(0.5, 0.6))
        corridor = next(row for row in rows if row["metric"] == "f1:Corridor")
        self.assertAlmostEqual(corridor["delta"], 0.3)

    def test_per_class_precision_recall_include_abstentions(self):
        scores = {
            "label_space": {"classes": ["A", "B"]},
            "type_task": {"LLMMultiStage": {"confusion_matrix": [
                [2, 1, 1],
                [1, 3, 0],
            ]}},
        }
        rows = per_class_rows(scores)
        self.assertAlmostEqual(rows[0]["precision"], 2 / 3)
        self.assertAlmostEqual(rows[0]["recall"], 2 / 4)


if __name__ == "__main__":
    unittest.main()
