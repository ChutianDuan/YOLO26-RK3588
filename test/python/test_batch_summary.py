"""Batch statistics must include all comparable trials or explicitly explain why they cannot."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from edgevision import experiment_reports as reports


class BatchSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.key = "a" * 32
        self.path = self.root / "_batches" / (self.key + ".json")
        self.path.parent.mkdir()
        self.trials = []
        for i, (name, fps) in enumerate(zip("ababa", [24, 11, 27, 16, 21])):
            run_id = f"trial-{i}"
            (self.root / run_id / "quality").mkdir(parents=True)
            self.trials.append({
                "run_id": run_id, "kind": "model-bench", "scenario": "model-bench", "origin": "native",
                "status": "completed", "post_run_verified": True, "exit_code": 0,
                "started_at": f"2026-01-01T01:0{i}:00+00:00", "finished_at": f"2026-01-01T01:0{i}:12+00:00",
                "params": {"model": name, "benchmark_seconds": 10},
                "metrics": {"clock": "prepared_rgb", "window_complete": True, "model_fps": fps},
                "fingerprint": {"inputs": [{"sha256": "f" * 64}],
                                "assets": {"model": name * 64, "binary": "1" * 64, "config": "2" * 64,
                                           "labels": "3" * 64},
                                "environment": {"arch": "test", "kernel": "test", "cpu_affinity": [0], "policies": {}}},
                "prediction_sha256": {"events.jsonl": "4" * 64}})
        self.save()

    def save(self) -> None:
        for t in self.trials:
            (self.root / t["run_id"] / "run.json").write_text(json.dumps(t))
        self.batch = {"version": 1, "batch": self.key, "name": "test", "matrix": {"scenario": "model-bench"},
                      "status": "completed", "planned_runs": [t["run_id"] for t in self.trials],
                      "results": [reports.compact(t) for t in self.trials]}
        self.path.write_text(json.dumps(self.batch))

    def read(self) -> dict:
        return reports.summarize_batch(self.key, self.root)

    def test_group_order_even_odd_and_checked_counts(self) -> None:
        for i, trial in enumerate(self.trials):
            trial["metrics"]["thresholds_passed"] = i != 2
        self.save()
        data = self.read()
        self.assertEqual(data["count"], 5)
        a, b = data["groups"]
        self.assertEqual(a["params"], {"model": "a"})
        self.assertEqual(a["runs"], ["trial-0", "trial-2", "trial-4"])
        self.assertEqual(a["metrics"]["model_fps"], {"median": 24, "min": 21, "max": 27})
        self.assertEqual(b["metrics"]["model_fps"], {"median": 13.5, "min": 11, "max": 16})
        self.assertEqual((a["passed"], b["passed"]), (2, 2))

    def test_refuse_missing_changed_or_incomparable_results(self) -> None:
        original = deepcopy(self.trials)
        for path, bad in (
                ("status", "failed"), ("exit_code", 1), ("post_run_verified", False),
                ("started_at", self.trials[0]["started_at"]), ("finished_at", "2026-01-01T01:02:12"),
                ("metrics.clock", "unpaced"), ("metrics.window_complete", False),
                ("params.benchmark_seconds", 20), ("fingerprint.inputs", [{"sha256": "5" * 64}]),
                ("fingerprint.environment.arch", "other"), ("fingerprint.assets.binary", "6" * 64),
                ("fingerprint.assets.model", "7" * 64)):
            with self.subTest(path=path):
                self.trials = deepcopy(original)
                target = self.trials[2]
                *levels, field = path.split(".")
                for level in levels:
                    target = target[level]
                target[field] = bad
                self.save()
                with self.assertRaises(ValueError):
                    self.read()

    def test_reject_bad_manifests_and_stale_measurements(self) -> None:
        keys = self.batch["planned_runs"]
        for field, value in (("planned_runs", keys[::-1]), ("results", []), ("results", [None, None]),
                             ("status", "running"), ("batch", "f" * 32), ("matrix", [])):
            with self.subTest(field=field):
                self.path.write_text(json.dumps({**self.batch, field: value}))
                with self.assertRaises(ValueError):
                    self.read()
        self.batch["results"][1]["metrics"]["model_fps"] = 999
        self.path.write_text(json.dumps(self.batch))
        with self.assertRaises(ValueError):
            self.read()
        self.trials.append(self.trials[0])
        self.save()
        with self.assertRaises(ValueError):
            self.read()

    def test_quality_is_unique_verified_and_common_to_every_run(self) -> None:
        def score(t: dict, threshold: float) -> None:
            row = {"mode": "global", "experiment_run_id": t["run_id"], "dataset": "unit", "confidence": threshold,
                   "truth_sha256": "d" * 64, "operating_point": {}, "idf1": .75,
                   "input": {"sha256": "4" * 64, "stretch": False, "labeled_frames": 1, "missing_scored_as_empty": 0}}
            (self.root / t["run_id"] / "quality" / reports.score_name(row)).write_text(json.dumps(row))
        for t in self.trials:
            score(t, .25)
        self.assertEqual(self.read()["groups"][0]["metrics"]["global.idf1"]["median"], .75)
        score(self.trials[-1], .5)
        self.assertNotIn("global.idf1", self.read()["groups"][0]["metrics"])
        self.trials[1]["prediction_sha256"] = {}
        self.save()
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.read()

    def test_reject_links_and_invalid_ids(self) -> None:
        for key in ("../" + self.key, "A" * 32, "1234"):
            with self.assertRaises(ValueError):
                reports.summarize_batch(key, self.root)
        other = self.path.with_suffix(".saved")
        self.path.rename(other)
        self.path.symlink_to(other)
        with self.assertRaises(ValueError):
            self.read()
