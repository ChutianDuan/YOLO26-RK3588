"""Rebuild the published PTQ figure and exercise safeguards against mixed experiments."""
import csv
from copy import deepcopy
import json
import unittest
from xml.etree import ElementTree

from edgevision import ROOT
from edgevision.scenarios import _models
from test.tools.ptq_report import NAMES, plot, summarize

RESULTS = ROOT / "handbook/results"


class PtqEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (RESULTS / "ptq.csv").open(encoding="utf-8", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))
        cls.scores = {key: json.loads((RESULTS / f"accuracy-{key}.json").read_text()) for key in NAMES}
        cls.models = _models()

    def test_regenerate_report_and_svg(self) -> None:
        report = summarize(self.rows, self.scores, self.models)
        self.assertEqual(report, json.loads((RESULTS / "ptq.json").read_text()))
        self.assertEqual(plot(report), (RESULTS / "ptq.svg").read_text())
        svg = ElementTree.fromstring(plot(report))
        self.assertEqual(len(svg.findall(".//{*}rect")), 19)
        for model in report["models"]:
            self.assertEqual(len(model["trials"]), 6)
            rows = self.scores[model["model"]]["per_class"].values()
            for source, dest in (("ap50", "map50"), ("ap50_95", "map50_95")):
                values = [r[source] for r in rows if r["ground_truth"]]
                self.assertAlmostEqual(sum(values) / len(values), model[dest])

    def test_reject_incomplete_or_unbalanced_campaign(self) -> None:
        for rows in (self.rows[:-1], self.rows[::-1], self.rows[:-1] + self.rows[:1]):
            with self.assertRaises(ValueError):
                summarize(rows, self.scores, self.models)
        skewed = deepcopy(self.rows)
        for i in range(3):
            skewed[i], skewed[i+3] = self.rows[i+3] | {"index": str(i+1)}, self.rows[i] | {"index": str(i+4)}
        # Changing the order of entire triples still preserves position balance.
        summarize(skewed, self.scores, self.models)
        row = skewed[0]
        for key in ("params", "assets_sha256"):
            row[key] = skewed[1][key]
        with self.assertRaisesRegex(ValueError, "six orders"):
            summarize(skewed, self.scores, self.models)

    def test_reject_mixed_inputs_and_core_counts(self) -> None:
        for key, value in (("inputs", '[{"sha256":"different"}]'), ("model_fps", "0"),
                           ("environment", "{}"), ("post_run_verified", "false"),
                           ("warning_count", "1"), ("exit_code", "1"), ("process_seconds", "20"),
                           ("started_at", self.rows[1]["started_at"]), ("planned_count", "21")):
            altered = [self.rows[0] | {key: value}, *self.rows[1:]]
            with self.subTest(field=key), self.assertRaises(ValueError):
                summarize(altered, self.scores, self.models)
        for key, value in (("model_sha256", "changed"), ("source_sha256", "changed"),
                           ("confidence", 1), ("truth_sha256", "changed")):
            scores = deepcopy(self.scores)
            scores[next(iter(NAMES))][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                summarize(self.rows, scores, self.models)
        scores = deepcopy(self.scores)
        scores[next(iter(NAMES))]["detection_inputs"]["use_letterbox"] = False
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            summarize(self.rows, scores, self.models)

    def test_execution_timeline_must_also_be_balanced(self) -> None:
        rows = deepcopy(self.rows)
        rows[0]["finished_at"] = rows[1]["finished_at"]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            summarize(rows, self.scores, self.models)
        rows = deepcopy(self.rows)
        for field in ("started_at", "finished_at"):
            rows[0][field], rows[1][field] = rows[1][field], rows[0][field]
        with self.assertRaisesRegex(ValueError, "six orders"):
            summarize(rows, self.scores, self.models)

    def test_reject_failed_or_reused_comparisons(self) -> None:
        first, second, _ = NAMES
        for key, value in (("changed_detection_arrays", 1), ("first_difference", 3),
                           ("candidate_counts", [12, 13]), ("candidate_counts", [363001, 363001]),
                           ("candidate_floor", None), ("run_id", self.scores[second]["run_id"]),
                           ("predictions_sha256", self.scores[second]["predictions_sha256"]),
                           ("map50", [0.1, 0.2]), ("map50_95", [0.3, 0.3])):
            scores = deepcopy(self.scores)
            scores[first][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                summarize(self.rows, scores, self.models)

    def test_accuracy_recomputed_from_classes_and_counts(self) -> None:
        first = next(iter(NAMES))
        for field in ("predictions", "true_positives", "f1"):
            scores = deepcopy(self.scores)
            for point in scores[first]["operating_point"]:
                point[field] += 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "counts or F1"):
                summarize(self.rows, scores, self.models)
        for cls in ("person", "train"):
            scores = deepcopy(self.scores)
            scores[first]["per_class"][cls]["ap50"] = .123
            with self.subTest(cls=cls), self.assertRaisesRegex(ValueError, "per-class"):
                summarize(self.rows, scores, self.models)
        scores = deepcopy(self.scores)
        for score in scores.values():
            score["detection_inputs"]["conf_threshold"] = .25
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            summarize(self.rows, scores, self.models)
