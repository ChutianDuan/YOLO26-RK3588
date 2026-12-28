"""CPU-only fixtures for the public evidence boundary. No cameras or model execution."""
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from test.tools.matrix_evidence import main, publish
from edgevision.experiment_reports import compact, score_name
from edgevision.metrics import SCALARS


def save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


class MatrixEvidenceTest(unittest.TestCase):
    private = "=HYPERLINK(/secret/serial-xyz.mov)"

    def setUp(self) -> None:
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.runs = Path(root.name)
        self.output = self.runs / "public.csv"
        self.path = self.runs / "matrix.json"
        self.batch = {"version": 1, "batch": "b" * 32, "name": None, "repeats": 1,
                      "matrix": {"scenario": "dual-handoff", "grid": {"web_fps": [0, 4, 8]},
                                 "inputs": [self.private]}, "status": "partial", "planned_runs": [], "results": []}
        self.records = []
        for i, status in enumerate(("completed", "partial", "failed")):
            key = f"20261228-020000-dual-handoff-{i:010x}"
            folder = self.runs / key
            folder.mkdir()
            params = {"model": "yolo26s_coco_int8", "warmup_seconds": 0., "benchmark_seconds": 0,
                      "preview": False, "schedule": "shared", "reid": True, "web_fps": 4*i,
                      "osnet_model": "osnet_x0_25_fp16", "sync_tolerance_ms": 20.}
            stage = {"count": 1, "mean": 0., "p50": 0., "p95": 0., "p99": 0., "file": self.private}
            metrics = {"clock": "source_timestamp", "warnings": [] if i == 0 else [self.private],
                       "stop_reason": "duration" if not i else "eof", "window_complete": not i,
                       "native_status": "stopped" if not i else "completed", "common_media_seconds": 2.98,
                       "window_seconds": 3, "detection_fps": 0, "stages": {"rknn": stage, self.private: stage},
                       "cores": [{"core": 0, "detections": 3, "thread_name": self.private}],
                       "channels": [{"id": 0, "stages": {"rknn": stage}, "source": {"path": self.private, "sequence_dropped": 0}, "source_span_seconds": 3,
                                     "drops": {"sync_dropped": 1, self.private: 2}, "valid_frames": 1}],
                       "surface_wait_run": {"timeouts": 0, "total_ms": 1, "device": self.private},
                       "stream": {"error": self.private}}
            env = {"kernel": "6.6.89-kdev", "arch": "aarch64", "cpu_affinity": [0, 1], "hostname": self.private,
                   "policies": {"/sys/devices/system/cpu/cpufreq/policy0/scaling_governor": "performance",
                                "/sys/kernel/debug/rknpu/version": "RKNPU driver: v0.9.8", self.private: "sensitive"}}
            record = {"run_id": key, "scenario": "dual-handoff", "kind": "dual-replay", "params": params,
                      "started_at": "2026-12-28T02:00:00.000+00:00", "finished_at": "2026-12-28T02:00:06.002+00:00",
                      "status": status, "origin": "native", "error": self.private, "inputs": [self.private],
                      "metrics": metrics if i < 2 else {}, "prediction_sha256": {"events.jsonl": "a"*64} if not i else {},
                      "fingerprint": {"assets": {"binary": "b"*64, "model": "c"*64, self.private: "d"*64},
                                      "environment": env, "inputs": [{"sha256": "e"*64, "device": self.private}]}}
            if not i:
                record.update(post_run_verified=True, post_run_seconds=.35)
            self.batch["planned_runs"].append(key)
            self.batch["results"].append(compact(record))
            self.records.append(record)
            save(folder / "run.json", record)
            if record["metrics"]:
                save(folder / "metrics.json", metrics)
        save(self.path, self.batch)

    def attach_score(self) -> Path:
        key = self.records[0]["run_id"]
        quality = self.runs / key / "quality"
        quality.mkdir()
        score = {"mode": "global", "experiment_run_id": key, "schema_version": 1, "dataset": self.private,
                 "truth_sha256": "f"*64, "confidence": .25, "iou": .5, "allow_missing": False, "idf1": .75,
                 "operating_point": {"f1": .5, self.private: self.private}, "cross_camera_pairs": {"recall": .5},
                 "link_groups": {"clear-same": {"correct": 2, "wrong": 0, "missing": 0},
                                 self.private: {"correct": 0, "wrong": 0, "missing": 1}},
                 "input": {"sha256": "a"*64, "labeled_frames": 7, "stretch": False, "missing_scored_as_empty": 0,
                           "source_binding": {"0": {"verified": True, "source_sha256": "e"*64,
                                                    "annotation_sha256": "e"*64, "serial": self.private}}}}
        path = quality / score_name(score)
        save(path, score)
        return path

    def read(self) -> list[dict]:
        with self.output.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_cli_compact_late_scores_and_privacy(self) -> None:
        self.attach_score()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(self.path), "--runs", str(self.runs), "--output", str(self.output)]), 0)
        contents = self.output.read_text(encoding="utf-8")
        for token in ("secret", "serial-xyz", "HYPERLINK", "sensitive", "/sys/", self.runs.name):
            self.assertNotIn(token, contents)
        rows = self.read()
        self.assertEqual([r["status"] for r in rows], ["completed", "partial", "failed"])
        a, b, c = rows
        self.assertTrue(set(SCALARS).issubset(a))
        self.assertEqual((a["detection_fps"], b["window_complete"], b["warning_count"]), ("0", "false", "1"))
        self.assertEqual((c["window_complete"], c["detection_fps"], c["quality"]), ("", "", ""))
        self.assertEqual(json.loads(a["params"]), self.records[0]["params"])
        self.assertEqual(json.loads(a["environment"])["governors"], {"cpu0": "performance"})
        self.assertEqual(json.loads(a["assets_sha256"])["binary"], "b"*64)
        self.assertEqual(json.loads(a["inputs"])[0]["sha256"], "e"*64)
        self.assertEqual(json.loads(a["prediction_sha256"])["events"], "a"*64)
        self.assertEqual(json.loads(a["surface_wait_run"])["timeouts"], 0)
        self.assertEqual(a["native_status"], "stopped")
        self.assertEqual(float(a["post_run_seconds"]), .35)
        self.assertTrue(a["post_run_verified"])
        self.assertEqual(rows[1]["post_run_verified"], "")
        self.assertEqual(json.loads(a["supplemental"])["common_media_seconds"], 2.98)
        self.assertEqual(json.loads(a["channels"])[0]["source"], {"sequence_dropped": 0})
        self.assertEqual(json.loads(a["channels"])[0]["source_span_seconds"], 3)
        self.assertEqual(json.loads(a["channels"])[0]["drops"], {"sync_dropped": 1})
        self.assertEqual(json.loads(a["stages"])["rknn"]["p99"], 0)
        self.assertEqual(json.loads(a["cores"])["summary"][0]["detections"], 3)
        score, = json.loads(a["quality"])
        self.assertEqual((score["truth_sha256"], score["idf1"], score["cross_recall"]), ("f"*64, .75, .5))
        self.assertTrue(score["prediction_verified"] and score["source_binding"]["0"]["verified"])
        self.assertEqual(score["link_groups"]["clear-same"]["correct"], 2)
        self.assertEqual(score["link_groups"]["other"]["missing"], 1)

    def test_incomplete_batch_and_multiple_inputs(self) -> None:
        self.batch["results"].pop()
        # Never output a fictitious row for unexecuted planned runs.
        save(self.path, self.batch)
        final = self.records[-1]
        second = {**self.batch, "batch": "c"*32, "status": "failed",
                  "planned_runs": [final["run_id"]], "results": [compact(final)],
                  "matrix": {"scenario": "dual-handoff", "cases": [{"web_fps": 8}]}}
        other = self.runs / "second.json"
        save(other, second)
        with self.assertRaises(ValueError):  # Duplicate planned ID, even if omitted from results.
            publish([self.path, other], self.output, self.runs)
        self.assertFalse(self.output.exists())
        self.batch["planned_runs"][-1] = "20261228-020000-dual-handoff-9999999999"
        save(self.path, self.batch)
        self.assertEqual(publish([self.path, other], self.output, self.runs), 3)
        self.assertEqual([row["index"] for row in self.read()], ["1", "2", "1"])

    def test_refuse_bad_snapshots_and_untrusted_text(self) -> None:
        for change in ("order", "status", "params", "name", "formula", "score", "grid"):
            with self.subTest(change=change):
                batch = json.loads(self.path.read_text(encoding="utf-8"))
                result = batch["results"][1]
                if change == "order":
                    batch["planned_runs"].reverse()
                elif change == "status":
                    result["status"] = "completed"
                elif change == "params":
                    result["params"]["web_fps"] = 1
                elif change == "name":
                    batch["name"] = "=CMD()"
                elif change == "formula":
                    result["metrics"]["detection_fps"] = "@SUM(1)"
                elif change == "score":
                    result["metrics"]["window_complete"] = True
                else:
                    batch["matrix"]["grid"]["web_fps"].reverse()
                bad = self.runs / "bad.json"
                save(bad, batch)
                with self.assertRaises(ValueError):
                    publish([bad], self.output, self.runs)
                self.assertFalse(self.output.exists())

    def test_bad_score_never_published(self) -> None:
        self.attach_score().write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            publish([self.path], self.output, self.runs)
        self.assertFalse(self.output.exists())

    def test_report_and_snapshot_cannot_inject_formulas_together(self) -> None:
        run = self.records[-1]
        run["metrics"] = {"clock": " +CMD()"}
        save(self.runs / run["run_id"] / "run.json", run)
        self.batch["results"][-1] = compact(run)
        save(self.path, self.batch)
        with self.assertRaises(ValueError):
            publish([self.path], self.output, self.runs)
        self.assertFalse(self.output.exists())

    def test_no_clobber(self) -> None:
        self.output.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            publish([self.path], self.output, self.runs)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "keep")
        link = self.runs / "link.csv"
        link.symlink_to("missing.csv")
        with self.assertRaises(FileExistsError):
            publish([self.path], link, self.runs)
        self.assertFalse(link.exists())
