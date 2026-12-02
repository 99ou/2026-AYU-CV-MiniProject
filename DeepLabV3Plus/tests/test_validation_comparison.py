"""Synthetic mask comparisons only; no training, checkpoint loading or dataset inference."""
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "DeepLabV3Plus"))
from analyze_failures import describe, experiment_metadata
from compare_validation import compare, load_analysis, summarize
from core import write_csv


class ValidationComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.template = json.loads((REPO / "DeepLabV3Plus/experiments/baseline_failure_analysis/summary.json").read_text(encoding="utf-8"))
        small, large, other = [np.zeros((256, 256), dtype=bool) for _ in range(3)]
        small[:10, :10] = True
        large[:64, :64] = True
        other[:32] = True
        targets = (small, large, other)
        before = (np.zeros_like(small), large.copy(), other.copy())
        after = (small.copy(), np.ones_like(large), other.copy())
        self.before_rows = [{"image_id": f"synthetic_{i}", "split": "val", **describe(p, gt)}
                            for i, (p, gt) in enumerate(zip(before, targets))]
        self.after_rows = [{"image_id": f"synthetic_{i}", "split": "val", **describe(p, gt)}
                           for i, (p, gt) in enumerate(zip(after, targets))]
        self.before = self.write_analysis("before", self.before_rows, "bce")
        self.after = self.write_analysis("after", self.after_rows, "bce_dice")
        self.output = self.root / "comparison"

    def write_analysis(self, name, rows, loss):
        path = self.root / name
        path.mkdir(exist_ok=True)
        report = copy.deepcopy(self.template)
        _, report["purpose"], report["improvement_applied"] = experiment_metadata(loss)
        report["n"] = len(rows)
        report["checkpoint"].update(loss=loss, epoch=33 if loss == "bce" else 24,
                                    checkpoint_sha256=("a" if loss == "bce" else "b") * 64)
        report.update(summarize(rows))
        write_csv(path / "per_image.csv", rows)
        self.write_summary(path, report)
        return path

    def write_summary(self, path, report):
        (path / "summary.json").write_text(json.dumps(report), encoding="utf-8")

    def modify_summary(self, change):
        report = json.loads((self.after / "summary.json").read_text())
        change(report)
        self.write_summary(self.after, report)

    def test_resolved_and_new_failures_small_lesion_and_outputs(self):
        originals = {p: p.read_bytes() for directory in (self.before, self.after) for p in directory.iterdir()}
        result = compare(self.before, self.after, self.output)
        self.assertEqual((result["failures_resolved"], result["new_failures"], result["persistent_failures"]), (1, 1, 0))
        self.assertEqual(result["before"]["failure_area_directions"], {"under": 1, "over": 0, "equal": 0})
        self.assertEqual(result["after"]["failure_area_directions"], {"under": 0, "over": 1, "equal": 0})
        self.assertEqual(result["before"]["size_groups"]["small_lt_5_percent"]["dice_mean"], 0)
        self.assertEqual(result["after"]["size_groups"]["small_lt_5_percent"]["dice_mean"], 1)
        self.assertAlmostEqual(result["dice_mean_delta"], (2 / 17) / 3)
        self.assertEqual(result["before"]["prediction_to_target_area_median"], 1)
        self.assertEqual(result["after"]["prediction_to_target_area_median"], 1)
        self.assertEqual({p.name for p in self.output.iterdir()}, {"comparison.md", "comparison.json", "paired_comparison.csv"})
        with (self.output / "paired_comparison.csv").open(newline="", encoding="utf-8") as stream:
            self.assertEqual([r["failure_transition"] for r in csv.DictReader(stream)], ["resolved", "new", "neither"])
        for path, contents in originals.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_mismatched_data_missing_protocol_test_split_and_stale_aggregate_rejected(self):
        cases = (
            lambda r: r.update(data_hash="c" * 64),
            lambda r: r["protocol"].pop("operator"),
            lambda r: r["protocol"].update(operator=">"),
            lambda r: r.update(split="test"),
            lambda r: r["overall"].update(dice_mean=0),
            lambda r: r["source_sha256"].pop("evaluation/core.py"),
        )
        for change in cases:
            with self.subTest(change=change):
                self.write_analysis("after", self.after_rows, "bce_dice")
                self.modify_summary(change)
                with self.assertRaises(ValueError):
                    compare(self.before, self.after, self.output)
                self.assertFalse(self.output.exists())

    def test_duplicate_id_changed_target_and_invalid_scores_rejected(self):
        duplicates = copy.deepcopy(self.after_rows)
        duplicates[1]["image_id"] = duplicates[0]["image_id"]
        changed = copy.deepcopy(self.after_rows)
        target = np.zeros((256, 256), dtype=bool)
        target[:11, :11] = True
        changed[0] = {"image_id": "synthetic_0", "split": "val", **describe(target, target)}
        invalid = copy.deepcopy(self.after_rows)
        invalid[0]["iou"] = float("nan")
        for rows in (duplicates, changed, invalid):
            with self.subTest(rows=rows[0]["target_area"]):
                self.write_analysis("after", rows, "bce_dice")
                with self.assertRaises(ValueError):
                    compare(self.before, self.after, self.output)
                self.assertFalse(self.output.exists())

    def test_output_protection(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(ValueError):
            compare(self.before, self.after, self.output)
        self.assertEqual(sentinel.read_text(), "keep")
        with self.assertRaises(ValueError):
            compare(self.before, self.after, self.before / "new")

    def test_existing_baseline_analysis_remains_compatible(self):
        report, rows, stats = load_analysis(REPO / "DeepLabV3Plus/experiments/baseline_failure_analysis", "bce")
        self.assertEqual(len(rows), 300)
        self.assertEqual(stats["overall"]["failure_count"], 38)
        self.assertEqual(report["checkpoint"]["epoch"], 33)

    def test_experiment_identity_from_checkpoint_loss(self):
        self.assertEqual(experiment_metadata("bce"), ("baseline", "baseline_validation_failure_analysis", False))
        self.assertEqual(experiment_metadata("bce_dice"), ("BCE+Dice", "improved_validation_failure_analysis", True))
        with self.assertRaises(ValueError):
            experiment_metadata("dice")


if __name__ == "__main__":
    unittest.main()
