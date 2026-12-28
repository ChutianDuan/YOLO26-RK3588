"""Regenerate measured pipeline comparisons and reject partial or mixed runs."""
import csv
import json
import unittest

from edgevision import ROOT
from test.tools.matrix_evidence import EvidenceError
from test.tools.pipeline_report import _channels, _check_rates, _detection_latency, check_assets, render
from test.tools.reference import _dense_rows, build

RESULTS = ROOT / "handbook/results"


class PipelineChecks(unittest.TestCase):
    """Small contract examples independent of the archived board CSV."""

    def test_assets_must_match_the_registry_and_templates(self) -> None:
        from edgevision.models import sha256_file
        from edgevision.scenarios import _models

        models = _models()
        params = {"model": "yolo26s_coco_int8", "osnet_model": "osnet_x0_25_fp16", "reid": True}
        detector = models[params["model"]]
        assets = {key: sha256_file(ROOT / detector[key]) for key in ("config", "labels")}
        assets.update({key: models[params[key]]["sha256"] for key in ("model", "osnet_model")})
        check_assets(params, assets, models)
        for key in assets:
            with self.subTest(asset=key), self.assertRaisesRegex(EvidenceError, "hash"):
                check_assets(params, assets | {key: "0" * 64}, models)

    def test_idf1_requires_whole_identity_matches(self) -> None:
        score = {"mode": "global", "true_positives": 3, "false_positives": 0, "false_negatives": 2,
                 "ground_truth": 5, "predictions": 3, "recall": .6, "f1": .75, "idf1": .5}
        _check_rates(score)
        _check_rates(score | {"mode": "tracking", "idtp": 2, "idfp": 1, "idfn": 3})
        for bad in ({"idf1": 1.5}, {"idf1": 1.0}, {"idf1": .3}, {"idtp": 3}, {"idfp": 0}, {"idfn": 2}):
            with self.subTest(changed=bad), self.assertRaisesRegex(EvidenceError, "IDF1"):
                _check_rates(score | bad)

    def test_percentiles_are_bound_to_the_right_clock_and_sample_count(self) -> None:
        stage = {"count": 100, "p50": 20., "p95": 40., "p99": 45., "max": 46.}
        row = {f"detection_{k}_ms": str(stage[k]) for k in ("p50", "p95", "p99")}
        for dual, name in ((True, "capture_to_detection"), (False, "arrival_to_detection")):
            _detection_latency(row, {name: stage}, 100, dual=dual)
            for key in row:
                with self.subTest(key=key, clock=name), self.assertRaises(EvidenceError):
                    _detection_latency(row | {key: "0"}, {name: stage}, 100, dual=dual)
            for invalid in ({"count": 99}, {"max": 44.}, {"p95": 19.}):
                with self.assertRaisesRegex(EvidenceError, "distribution"):
                    _detection_latency(row, {name: stage | invalid}, 100, dual=dual)

    def test_scheduling_gate_is_per_camera(self) -> None:
        channel = {"valid_frames": 300, "detected_frames": 300, "corrected_frames": 300, "window_seconds": 10,
                   "detection_fps": 30., "detection_coverage": 1., "detection_p50_ms": 20.,
                   "detection_p95_ms": 110., "detection_p99_ms": 150.}
        data = {"params": {"benchmark_seconds": 10}, "inputs": [{"channel": i, "frames": 600} for i in range(2)],
                "channels": [channel | {"id": i} for i in range(2)]}
        row = {"stop_reason": "duration", "sync_scope": "run", "corrected_frames": "600", "thresholds_passed": "true"}
        _channels(row, data, 10.)
        data["channels"][0]["detection_p99_ms"] += .1
        with self.assertRaisesRegex(EvidenceError, "thresholds"):
            _channels(row, data, 10.)
        _channels(row | {"thresholds_passed": "false"}, data, 10.)


class PipelineEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (RESULTS / "matrices.csv").open(encoding="utf-8", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))

    def trials(self, name: str) -> list[dict]:
        # Adversarial edits must not corrupt the shared evidence for later tests.
        return [r.copy() for r in self.rows if r["matrix"] == name]

    def test_report_from_public_csv(self) -> None:
        self.assertEqual(render(self.rows), (RESULTS / "pipeline.md").read_text())
        self.assertEqual(len({r["run_id"] for r in self.rows}), len(self.rows))

    def test_published_workbench_comparison(self) -> None:
        data = json.loads((RESULTS / "reference.json").read_text())
        self.assertEqual(data, build(RESULTS))
        self.assertEqual([len(data["sections"][k]) for k in ("schedule", "input", "traffic", "dual")],
                         [4, 4, 3, 3])
        for groups in data["sections"].values():
            for group in groups:
                self.assertTrue(all(len(v) in (1, len(group["runs"])) for v in group["values"].values()))

    def test_reference_rejects_cross_model_or_unverified_dense_run(self) -> None:
        coverage = json.loads((RESULTS / "coverage.json").read_text())
        pairs = {m["model"]: m for m in coverage["models"]}
        a, b, _ = coverage["models"]
        for mismatch in (b["dense"], {**a["dense"], "run_id": b["dense"]["run_id"]},
                         {**a["dense"], "recall": a["dense"]["recall"] + .01}):
            changed = {**pairs, a["model"]: {**a, "dense": mismatch}}
            with self.assertRaises(EvidenceError):
                _dense_rows(self.rows, changed, coverage)
        with self.assertRaises(EvidenceError):
            _dense_rows(self.rows, pairs, {**coverage, "manifest_sha256": "f" * 64})

    def test_missing_and_mixed_camera_windows(self) -> None:
        rows = self.trials("dma-camera")
        for sample in [rows[:-1], rows[:1] + rows[:-1], rows[::-1]]:
            with self.assertRaises(EvidenceError):
                render(sample)
        modified = json.loads(rows[0]["stages"])
        modified["npu_input"]["count"] += 1
        for key, value in (("stages", json.dumps(modified)), ("warning_count", "1"),
                           ("post_run_verified", "false"), ("detection_coverage", "0")):
            with self.subTest(case=key), self.assertRaises(EvidenceError):
                render([rows[0] | {key: value}, *rows[1:]])

    def test_clock_overlap_and_log_reuse(self) -> None:
        rows = self.trials("dma-replay")
        for key, value in (("finished_at", rows[1]["finished_at"]), ("process_seconds", "0.1"),
                           ("prediction_sha256", rows[1]["prediction_sha256"]), ("executed_count", "5")):
            with self.subTest(case=key), self.assertRaises(EvidenceError):
                render([rows[0] | {key: value}, *rows[1:]])

    def test_different_scheduling_inputs_and_core_totals(self) -> None:
        rows = self.trials("dual-schedule")
        cores = json.loads(rows[0]["cores"])
        cores["core_detections"]["0"] += 1
        for key, value in (("cores", json.dumps(cores)), ("environment", "{}"), ("inputs", "[]"),
                           ("params", rows[1]["params"]), ("window_seconds", "1")):
            with self.subTest(case=key), self.assertRaises(EvidenceError):
                render([rows[0] | {key: value}, *rows[1:]])

    def test_reject_changed_background_settings(self) -> None:
        rows = self.trials("dual-schedule")
        for row in rows:
            row["params"] = json.dumps(json.loads(row["params"]) | {"preview": True})
        with self.assertRaises(EvidenceError):
            render(rows)

    def test_reject_scores_swapped_between_trials(self) -> None:
        rows = self.trials("dual-osnet-queue")
        rows[0]["quality"], rows[1]["quality"] = rows[1]["quality"], rows[0]["quality"]
        with self.assertRaisesRegex(EvidenceError, "bound identity"):
            render(rows)

    def test_mismatched_identity_score(self) -> None:
        rows = self.trials("dual-osnet-rate")
        for key, value in (("prediction_verified", False), ("missing_endpoints", {}),
                           ("truth_sha256", "changed"), ("confidence", 0.99)):
            scores = json.loads(rows[0]["quality"])
            global_score = next(s for s in scores if s["mode"] == "global")
            global_score[key] = value
            with self.subTest(case=key), self.assertRaises(EvidenceError):
                render([rows[0] | {"quality": json.dumps(scores)}, *rows[1:]])

    def test_quantized_detectors_require_matched_scores_and_windows(self) -> None:
        rows = self.trials("dual-ptq")
        for case in ("no_track", "source", "recall", "skipped"):
            scores = json.loads(rows[0]["quality"])
            det = next(q for q in scores if q["mode"] == "detection")
            if case == "no_track":
                scores = [q for q in scores if q["mode"] != "tracking"]
            elif case == "source":
                det["source_binding"]["1"]["manifest_sha256"] = ""
            elif case == "recall":
                det["recall"] = 2.0
            else:
                det["missing_scored_as_empty"] += 1
            with self.subTest(case=case), self.assertRaises(EvidenceError):
                render([rows[0] | {"quality": json.dumps(scores)}, *rows[1:]])

    def test_quantization_coverage_report_matches_public_trials(self) -> None:
        data = json.loads((RESULTS / "coverage.json").read_text())
        rows = {r["run_id"]: r for r in self.trials("dense-coco") + self.trials("dual-ptq")}
        self.assertEqual(len(data["models"]), 3)
        for group in data["models"]:
            dense = group["dense"]
            self.assertEqual(len(group["dual"]), 6)
            for trial in [dense, *group["dual"]]:
                row = rows.pop(trial["run_id"])
                self.assertEqual(json.loads(row["params"])["model"], group["model"])
                self.assertEqual(json.loads(row["assets_sha256"])["model"], group["model_sha256"])
                q = next(item for item in json.loads(row["quality"]) if item["mode"] == "detection")
                self.assertEqual(trial["prediction_sha256"], q["prediction_sha256"])
                for source in q["source_binding"].values():
                    for key in ("manifest_sha256", "jpeg_sequence_sha256", "source_sha256"):
                        self.assertEqual(source[key], data[key])
                point = trial.get("observed", trial)
                for key in ("true_positives", "ground_truth", "recall", "precision", "f1"):
                    self.assertEqual(point[key], q[key])
                if trial is dense:
                    self.assertEqual(q["truth_sha256"], data["single_truth_sha256"])
                    self.assertEqual(int(row["detected_frames"]), data["frames_per_input"])
                    self.assertEqual(int(row["valid_frames"]), data["frames_per_input"])
                    continue
                self.assertEqual(q["truth_sha256"], data["paired_truth_sha256"])
                self.assertEqual(trial["missing_labels"], q["missing_scored_as_empty"])
                self.assertEqual(trial["covered_labels"] + trial["missing_labels"], 2 * data["annotated_per_input"])
                self.assertEqual(trial["reference_tp_on_covered"] + trial["reference_tp_on_missing"],
                                 2 * dense["true_positives"])
                self.assertEqual(point["true_positives"], trial["reference_tp_on_covered"] + trial["tp_delta_on_covered"])
        self.assertFalse(rows)

    def test_published_identity_breakdown_uses_the_same_predictions(self) -> None:
        sample = json.loads((RESULTS / "identity-by-size.json").read_text())
        row, = [r for r in self.trials("dual-osnet-rate") if r["run_id"] == sample["run_id"]]
        global_score = next(q for q in json.loads(row["quality"]) if q["mode"] == "global")
        for key in ("truth_sha256", "prediction_sha256"):
            self.assertEqual(sample[key], global_score[key])
        total = sample["counts"]["all"]
        self.assertEqual(total["count"], global_score["ground_truth"])
        self.assertEqual(total["matched"], global_score["true_positives"])
        for key, value in total.items():
            self.assertEqual(value, sum(c[key] for group, c in sample["counts"].items() if group != "all"))
