"""Offline contract tests. Constructed records here are never benchmark evidence."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import ANY, patch

from test.tools.compare_detections import compare as compare_predictions
from edgevision import experiments as lab, scenarios as recipes
from edgevision.experiment_reports import _changes, csv_history, regressions
from edgevision.measurements import Distribution, parse_object, rows
from edgevision.metrics import analyze_output


def write_rows(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def write_json(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record), encoding="utf-8")


def evidence(*sources: str) -> dict:
    def digest(s: str) -> str:
        return hashlib.sha256(s.encode()).hexdigest()

    return {"inputs": [{"sha256": digest(s), "jpeg_sequence_sha256": digest(s)} for s in sources],
            "assets": {k: digest(k) for k in ("binary", "model", "config", "labels")},
            "environment": {"arch": "test", "kernel": "test", "cpu_affinity": [0], "policies": {}}}


class Folder(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.runs = self.folder / "runs"
        self.image = self.folder / "asset.jpg"
        # Only the manifest reader sees these bytes; no decoder is invoked.
        self.image.write_bytes(b"\xff\xd8\xff\xd9")
        self.manifest = self.folder / "manifest.jsonl"
        self.meta = {"type": "mjpeg_fixture", "width": 800, "height": 600}
        self.frames = [{"file": "asset.jpg", "sequence": i, "timestamp_ms": 33.3 * i} for i in range(3)]
        write_rows(self.manifest, [self.meta, *self.frames])
        self.clip = self.folder / "clip.mov"
        self.clip.write_bytes(b"not decoded")
        # Even the true/sleep fixture children take a launcher lease. Keep the
        # contract test independent of measurements running in this checkout.
        (self.folder / "yolo_run").mkdir()
        self.enterContext(patch("edgevision.locking.ROOT", self.folder))
        self.enterContext(patch.object(recipes, "_binary", return_value=Path("/usr/bin/true")))

    def job(self, kind: str = "image", params: dict | None = None) -> dict:
        inputs = [self.image]
        if kind in recipes.REPLAY or kind == "dual-handoff":
            inputs = [self.manifest] * (2 if kind.startswith("dual") else 1)
        elif kind in {"video", "multi-video"}:
            inputs = [self.clip]
        return lab.plan(kind, params, inputs=list(map(str, inputs)), runs=self.runs)


class Scenarios(Folder):
    def test_dual_ptq_rotates_only_coco_detectors(self) -> None:
        inputs = [str(self.manifest)] * 2
        jobs = lab.expand(lab.matrices()["dual-ptq"], repeats=2, inputs=inputs, runs=self.runs)
        models = [job["params"]["model"] for job in jobs]
        self.assertEqual(len(models), 18)
        orders = {tuple(models[i:i+3]) for i in range(0, len(models), 3)}
        self.assertEqual(len(orders), 6)
        self.assertTrue(all(set(group) == set(models) for group in orders))
        for job in jobs:
            settings = job["params"]
            self.assertTrue(settings["reid"])
            self.assertEqual(settings["osnet_model"], "osnet_x0_25_fp16")
            self.assertEqual(settings | {"model": ""}, jobs[0]["params"] | {"model": ""})

    def test_dense_coco_uses_same_weights_and_lossless_replay_settings(self) -> None:
        models = set(lab.matrices()["dense-coco"]["grid"]["model"])
        self.assertEqual(models, {r["model"] for r in lab.matrices()["dual-ptq"]["cases"]})
        jobs = lab.expand(lab.matrices()["dense-coco"], inputs=[str(self.manifest)], runs=self.runs)
        self.assertEqual(len(jobs), 3)
        for job in jobs:
            p = job["params"]
            self.assertEqual(p["packet_policy"], "fifo")
            self.assertEqual(p["queue_policy"], "fifo")
            self.assertTrue(p["ordered_results"])
            self.assertFalse(p["detect_fps"] or p["benchmark_seconds"] or p["replay_paced"] or p["stabilize"])

    def test_ptq_balances_run_order_and_checks_the_native_model(self) -> None:
        jobs = lab.expand(lab.matrices()["ptq"], repeats=2, inputs=[str(self.image)], runs=self.runs)
        models = [job["params"]["model"] for job in jobs]
        orders = {tuple(models[i:i+3]) for i in range(0, len(models), 3)}
        self.assertEqual(len(orders), 6)
        self.assertTrue(all(set(group) == set(models) for group in orders))
        job = jobs[0]
        report = {"type": "model_benchmark", "model": job["assets"]["model"], "image": str(self.image),
                  "cores": [{"core": i, "frames": 100, "fps": 5.0} for i in range(3)],
                  "total_fps": 15, "seconds": 20, "warmup_seconds": 2}
        lab._verify_benchmark(job, report)
        for invalid in ({"model": "unknown"}, {"image": "unknown"}, {"seconds": 10}, {"total_fps": 16},
                        {"cores": []}, {"cores": report["cores"][::-1]}):
            with self.assertRaisesRegex(ValueError, "模型基准"):
                lab._verify_benchmark(job, report | invalid)
        for key in ("osnet_x0_25_fp16", "yolo26s_coco_e2e_int8"):
            with self.assertRaises(ValueError):
                self.job("model-bench", {"model": key})

    def test_requested_preview_platform_omits_address(self) -> None:
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen:ignored"}):
            shown = lab.fingerprint(self.job("single-replay", {"preview": True}))
            self.assertEqual(shown["preview_platform"], "offscreen")
            self.assertNotIn("preview_platform", lab.fingerprint(self.job("single-replay")))

    def test_readiness_includes_disabled_sources(self) -> None:
        with patch.object(recipes, "camera_devices", return_value=[]):
            catalog = {r["id"]: r for r in lab.scenarios()}
        self.assertGreaterEqual(len(catalog), 10)
        self.assertFalse(catalog["dual-camera"]["ready"])
        self.assertFalse(catalog["single-camera"]["ready"])
        self.assertIn("web_fps", catalog["single-replay"]["controls"])

    def test_osnet_dispatch_interval_reaches_the_native_scheduler(self) -> None:
        for interval in (20, 33, 100, 500):
            job = self.job("dual-replay", {"osnet_interval_ms": interval})
            command = job["command"]
            self.assertEqual(command[command.index("--osnet-interval-ms")+1], str(interval))
        for invalid in (19, 501, True, 100.5):
            with self.assertRaisesRegex(ValueError, "osnet_interval_ms"):
                self.job("dual-replay", {"osnet_interval_ms": invalid})
        off = self.job("dual-handoff", {"reid": False})
        self.assertNotIn("--osnet-interval-ms", off["command"])
        self.assertNotIn("--osnet-queue-depth", off["command"])
        for depth in (1, 2, 4, 8):
            command = self.job("dual-replay", {"osnet_queue_depth": depth})["command"]
            self.assertEqual(command[command.index("--osnet-queue-depth")+1], str(depth))
        for invalid in (0, 9, True, 3.2):
            with self.assertRaisesRegex(ValueError, "osnet_queue_depth"):
                self.job("dual-replay", {"osnet_queue_depth": invalid})

    def test_model_and_configuration_match(self) -> None:
        job = self.job("single-replay", {"model": "yolo26s_800x608_int8", "core_masks": "1,2"})
        self.assertTrue(job["assets"]["config"].endswith("/yolo_run/config.yaml"))
        self.assertTrue(job["assets"]["labels"].endswith("/deploy/classes.json"))
        self.assertIn("--core-masks", job["command"])
        self.assertIn("1,2", job["command"])
        other = self.job("dual-handoff", {"model": "yolo26s_coco_fp16", "reid": False})
        self.assertEqual(other["command"].count("--replay"), 2)
        self.assertNotIn("--osnet-model", other["command"])
        self.assertNotIn("osnet_model", other["assets"])
        self.assertEqual(other["params"]["benchmark_seconds"], 0)
        for scenario in ("image", "video", "single-replay"):
            job = self.job(scenario, {"model": "yolo26s_coco_e2e_fp16"})
            self.assertTrue(job["assets"]["config"].endswith("configs/models/coco_e2e.yaml"))
        for scenario in ("dual-replay", "multi-video"):
            with self.assertRaises(ValueError):
                self.job(scenario, {"model": "yolo26s_coco_e2e_int8"})
        for scenario in ("image", "video"):
            with self.assertRaisesRegex(ValueError, "use_letterbox"):
                self.job(scenario, {"model": "yolo26s_coco_e2e_int8", "use_letterbox": False})

    def test_video_tracking_and_config_paths(self) -> None:
        with self.assertRaisesRegex(ValueError, "detect_fps"):
            self.job("video", {"video_tracking": False})
        yaml = recipes.resolved_yaml(self.job("video", {
            "video_tracking": False, "detect_fps": 0, "conf_threshold": 0.001}))
        self.assertEqual(yaml.count("video_tracking:"), 1)
        self.assertIn("video_tracking: false", yaml)
        self.assertIn("use_letterbox: true", yaml)
        self.assertIn("conf_threshold: 0.001", yaml)
        self.assertIn('labels_path: "/', yaml)
        self.assertIn('model_path: "/', yaml)
        with self.assertRaisesRegex(ValueError, "video_flow"):
            self.job("video", {"video_flow": False})
        job = self.job("video", {"video_flow": False, "detect_fps": 0})
        self.assertIn("video_flow: false", recipes.resolved_yaml(job))
        self.assertIn("video_tracking: true", recipes.resolved_yaml(job))
        del job["params"]["video_flow"]  # the YAML digest of pre-option runs must still verify
        self.assertNotIn("video_flow:", recipes.resolved_yaml(job))

    def test_native_commands_use_the_fingerprinted_config_and_weights(self) -> None:
        for kind in ("dual-replay", "dual-handoff", "model-bench"):
            with self.subTest(kind=kind):
                job = self.job(kind)
                command = job["command"]
                for key in ("config", "model"):
                    self.assertEqual(command.count("--" + key), 1)
                    self.assertEqual(command[command.index("--" + key) + 1], job["assets"][key])
                if kind == "model-bench":
                    self.assertEqual(command[1:4], [job["inputs"][0], str(job["params"]["benchmark_seconds"]),
                                                     str(Path(job["output"]) / "summary.json")])
                else:
                    self.assertEqual(command[command.index("--osnet-model") + 1], job["assets"]["osnet_model"])

    def test_typed_parameters_and_cli(self) -> None:
        for params in ({"shell": True}, {"trace": "off"}, {"core_masks": 1}, {"web_fps": -1},
                       {"web_fps": True}, {"web_fps": 1.5}, {"detect_fps": float("nan")},
                       {"warmup_seconds": 2, "benchmark_seconds": 0}, {"infer_depth": 2},
                       {"replay_paced": False, "packet_policy": "latest"},
                       {"model": "osnet_x0_25_fp16"}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.job("single-replay", params)
        self.assertEqual(lab._params(["core_masks=1", "web_fps=4", "trace=false"]),
                         {"core_masks": "1", "web_fps": 4, "trace": False})
        with self.assertRaises(ValueError):
            lab._params(["trace=false", "trace=true"])
        with self.assertRaises(ValueError):
            self.job("dual-replay", {"model": "yolo26s_800x608_fp16"})
        with self.assertRaises(ValueError):
            self.job("dual-replay", {"schedule": "shared; false"})
        for name in ("command", "program", "output", "run_id", "directory", "model", "osnet_model",
                     "inputs", "config", "stream_port", "device"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.job("dual-replay", {name: "/tmp/unauthorized"})
        with self.assertRaises(ValueError):
            lab.plan("../../not-a-scenario")

    def test_multi_file_decoders(self) -> None:
        cpu = self.job("multi-video", {"decode_threads": 2})["command"]
        self.assertEqual(cpu[cpu.index("--decode-threads") + 1], "2")
        mpp = self.job("multi-video", {"decoder": "mpp"})["command"]
        self.assertEqual(mpp[mpp.index("--decoder") + 1], "mpp")
        self.assertNotIn("--decode-threads", mpp)
        for params in ({"decoder": "mpp", "decode_threads": 2}, {"decode_threads": 0},
                       {"decoder": "unknown"}, {"decode_threads": 1.5}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.job("multi-video", params)
        avi = self.folder / "converted.avi"
        avi.write_bytes(b"transport fixture")
        with self.assertRaisesRegex(ValueError, "H.264"):
            lab.plan("multi-video", {"decoder": "mpp"}, inputs=[str(avi)], runs=self.runs)

    def test_inputs_and_arg_vector(self) -> None:
        for bad in ([], [str(self.clip)] * 5, ["https://example.invalid/x.mp4"], [str(self.manifest)]):
            with self.assertRaises(ValueError):
                lab.plan("multi-video", inputs=bad)
        path = self.folder / "name with spaces & $x.mov"
        path.write_bytes(b"not decoded")
        job = lab.plan("multi-video", inputs=[str(path)] * 4, runs=self.runs)
        self.assertEqual(job["command"].count(str(path)), 4)
        self.assertFalse(Path(job["directory"]).exists())

    def test_matrix_expands_before_execution(self) -> None:
        for name, matrix in lab.matrices().items():
            if matrix["scenario"] in recipes.CAMERAS:
                continue
            with self.subTest(matrix=name):
                inputs = self.job(matrix["scenario"])["inputs"]
                jobs = lab.expand(matrix, inputs=inputs, runs=self.runs)
                self.assertTrue(jobs)
        matrix = {"scenario": "single-replay", "grid": {"trace": [False, True]}}
        paths = [str(self.manifest)]
        jobs = lab.expand(matrix, 2, inputs=paths, runs=self.runs)
        self.assertEqual([j["params"]["trace"] for j in jobs], [False, True, True, False])
        self.assertEqual(len(set(j["run_id"] for j in jobs)), 4)
        self.assertFalse(self.runs.exists())
        with self.assertRaises(ValueError):
            lab.expand(matrix, 256, inputs=paths)
        with self.assertRaises(ValueError):
            lab.expand(matrix | {"extra": "--help"}, inputs=paths)
        with self.assertRaises(ValueError):
            lab.expand(matrix, inputs=paths, overrides={"trace": False})

    def test_manifest_content_and_source_times(self) -> None:
        before = lab._manifest(self.manifest, threading.Event())
        self.assertEqual(before["frames"], 3)
        self.image.write_bytes(b"\xff\xd8x\xff\xd9")
        after = lab._manifest(self.manifest, threading.Event())
        self.assertNotEqual(before["jpeg_sequence_sha256"], after["jpeg_sequence_sha256"])
        for change in ({"file": "../asset.jpg"}, {"file": "missing.jpg"}, {"sequence": 0},
                       {"sequence": 1.5}, {"timestamp_ms": 0}, {"timestamp_ms": float("inf")}):
            write_rows(self.manifest, [self.meta, self.frames[0], self.frames[1] | change])
            with self.subTest(change=change), self.assertRaises(ValueError):
                lab._manifest(self.manifest, threading.Event())
        write_rows(self.manifest, [self.meta])
        with self.assertRaises(ValueError):
            lab._manifest(self.manifest, threading.Event())

    def test_manifest_replaced_between_digest_and_jpeg_scan(self) -> None:
        job = self.job("single-replay")
        digest = lab._digest

        def swap(path: Path, *args: object) -> str:
            value = digest(path, *args)
            if path == self.manifest:
                other = path.with_suffix(".new")
                write_rows(other, [self.meta, *self.frames[:-1]])
                other.replace(path)
            return value

        with patch.object(lab, "_digest", side_effect=swap):
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                lab.fingerprint(job)

    def test_offline_reindex_only_reuses_unchanged_inputs(self) -> None:
        job = self.job("dual-replay")
        run_id = job["run_id"]
        folder = Path(job["directory"])
        folder.mkdir(parents=True)
        evidence = lab.fingerprint(job)
        record = dict(job, status="completed", origin="native", fingerprint=evidence, metrics={})
        write_json(folder / "run.json", record)
        index = folder / "source-0.sha256"
        self.assertTrue(lab.verify(run_id, self.runs)["matches"])
        self.assertFalse(index.exists())
        self.assertTrue(lab.verify(run_id, self.runs, index_frames=True)["matches"])
        self.assertEqual(index.read_bytes(), hashlib.sha256(self.image.read_bytes()).digest() * 3)
        self.assertFalse((folder / "source-1.sha256").exists())
        index.write_bytes(b"corrupt")
        self.assertEqual(lab.verify(run_id, self.runs, index_frames=True)["changed"], [index.name])
        self.assertEqual(index.read_bytes(), b"corrupt")
        self.image.write_bytes(b"\xff\xd8x\xff\xd9")
        with self.assertRaisesRegex(ValueError, "modified replay inputs"):
            lab.verify(run_id, self.runs, index_frames=True)

    def test_exclusive_execution_and_plan_integrity(self) -> None:
        job = self.job()
        with self.assertRaises(ValueError):
            lab.execute({**job, "command": ["/usr/bin/false"]})
        with lab._lock(self.runs):
            with self.assertRaises(RuntimeError):
                lab.execute(job)
        stop = threading.Event()
        stop.set()
        with patch.object(lab, "_monitor") as monitor:
            result = lab.execute(job, cancel=stop)
            monitor.assert_not_called()
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(lab.report(job["run_id"], self.runs)["status"], "cancelled")
        with self.assertRaises(FileExistsError):
            lab.execute(job)

    def test_completed_run_gets_atomic_metadata(self) -> None:
        job = self.job()

        def write_measurement(plan: dict, _cancel: threading.Event, **_kwargs: object) -> tuple[str, int]:
            log = Path(plan["output"]) / "events.jsonl"
            write_rows(log, [{"type": "frame"}, {"type": "summary", "frame_count": 1,
                        "inference_count": 1, "elapsed_ms": 6.2, "timing": {}}])
            return "completed", 0

        states = []
        with patch.object(lab, "_monitor", side_effect=write_measurement):
            result = lab.execute(job, on_start=lambda row: states.append(row["status"]))
        self.assertEqual(states, ["running"])
        self.assertEqual(result["status"], "completed")
        self.assertTrue((Path(job["directory"]) / "report.md").is_file())
        self.assertTrue((Path(job["output"]) / "summary.json").is_file())
        rows = lab.history(self.runs, include_legacy=False)
        self.assertEqual(rows[0]["run_id"], job["run_id"])
        self.assertEqual(rows[0]["metrics"]["processing_ms"], 6.2)
        self.assertIsNone(rows[0]["metrics"]["detection_fps"])
        self.assertTrue(lab.verify(job["run_id"], self.runs)["matches"])
        self.image.write_bytes(b"changed")
        self.assertEqual(lab.verify(job["run_id"], self.runs)["changed"], ["inputs"])
        (Path(job["directory"]) / "resolved.yaml").write_text("changed", encoding="utf-8")
        self.assertEqual(lab.verify(job["run_id"], self.runs)["changed"], ["inputs", "resolved.yaml"])

    def test_scores_attached_without_changing_measured_run(self) -> None:
        truth = self.folder / "truth.json"
        box = {"class_id": 0, "bbox": [10, 10, 30, 30]}
        write_json(truth, {"schema_version": 1, "name": "protocol", "classes": {"0": "person"},
                           "sources": [{"camera_id": 0, "width": 40, "height": 40}],
                           "frames": [{"camera_id": 0, "source_sequence": 0, "objects": [box]}]})

        def write_measurement(plan: dict, _cancel: threading.Event, **_kwargs: object) -> tuple[str, int]:
            log = Path(plan["output"]) / "events.jsonl"
            write_rows(log, [{"type": "frame", "frame_index": 0, "width": 40, "height": 40,
                              "detections": [box | {"score": .8}]},
                             {"type": "summary", "frame_count": 1, "inference_count": 1,
                              "conf_threshold": .25, "elapsed_ms": 7, "timing": {}}])
            return "completed", 0

        with patch.object(lab, "_monitor", side_effect=write_measurement):
            ids = [lab.execute(self.job())["run_id"] for _ in range(2)]
        for key in ids:
            run = self.runs / key / "run.json"
            before = run.read_bytes()
            for _ in range(2):
                lab.evaluate_run(key, truth, self.runs)
            self.assertEqual(len(lab.report(key, self.runs)["quality"]), 1)
            self.assertEqual(before, run.read_bytes())
            with self.assertRaisesRegex(ValueError, "floor"):
                lab.evaluate_run(key, truth, self.runs, candidate_floor=.001)
        lab.evaluate_run(ids[1], truth, self.runs, confidence=.9)
        diff = lab.compare(ids, self.runs)["deltas"][0]
        self.assertEqual(diff["quality"][0]["metrics"]["f1"]["delta"], 0)
        self.assertTrue(any("匹配" in w for w in diff["warnings"]))
        for fmt in ("csv", "md"):
            self.assertIn("truth_sha256", lab.export([lab.report(ids[0], self.runs)], fmt))
        events = self.runs / ids[1] / "output/events.jsonl"
        events.write_bytes(events.read_bytes().replace(b'"score": 0.8', b'"score": 0.7'))
        self.assertEqual(lab.verify(ids[1], self.runs)["changed"], ["prediction_sha256"])
        with self.assertRaisesRegex(ValueError, "prediction SHA-256"):
            lab.evaluate_run(ids[1], truth, self.runs)
        score = next((self.runs / ids[0] / "quality").glob("*.json"))
        write_json(score, json.loads(score.read_text()) | {"confidence": .5})
        with self.assertRaisesRegex(ValueError, "digest"):
            lab.report(ids[0], self.runs)

    def test_track_comparison_requires_matching_inputs_and_detector_contract(self) -> None:
        truth = self.folder / "labels.json"
        box = {"class_id": 0, "bbox": [10, 10, 30, 30]}
        labels = {"camera_id": 0, "width": 40, "height": 40,
                  "source_sha256": hashlib.sha256(self.clip.read_bytes()).hexdigest()}
        write_json(truth, {"schema_version": 1, "name": "unit", "classes": {"0": "person"}, "sources": [labels],
                           "frames": [{"camera_id": 0, "source_sequence": 0, "objects": [box | {"id": "A"}]}]})

        def run_clip(identity: int, legacy: bool = False, **opts: object) -> Path:
            job = self.job("video", {"detect_fps": 0, "video_model_async": False, **opts})
            def generate(plan: dict, *_args: object, **_kwargs: object) -> tuple[str, int]:
                footer = {"type": "summary", "status": "completed", "frame_count": 1, "advertised_frames": 1,
                          "source_fps": 30, "processing_fps": 20, "inference_count": 1, "elapsed_ms": 50,
                          "video_tracking": True, "video_model_async": False}
                if not legacy:
                    footer["video_flow"] = plan["params"]["video_flow"]
                write_rows(Path(plan["output"]) / "events.jsonl", [
                    {"type": "frame", "frame_index": 0, "width": 40, "height": 40, "is_detection_frame": True,
                     "detections": [box | {"score": .8}], "tracks": [box | {"score": .8, "track_id": identity}]},
                    footer])
                return "completed", 0

            with patch.object(lab, "_monitor", side_effect=generate):
                key = lab.execute(job)["run_id"]
            lab.evaluate_run(key, truth, self.runs, mode="tracking")
            if legacy:
                meta = self.runs / key / "run.json"
                original = json.loads(meta.read_text(encoding="utf-8"))
                del original["params"]["video_flow"]
                write_json(meta, original)
            return self.runs / key

        a, b, c = run_clip(7, True), run_clip(9), run_clip(9, video_flow=False)
        previous = (a / "output/events.jsonl", next((a / "quality").glob("*.json")))
        proof = next((b / "quality").glob("*.json"))
        compared = compare_predictions(*previous, b, proof)
        self.assertEqual((compared["changed_detection_arrays"], compared["changed_track_arrays"],
                          compared["first_track_difference"]), (0, 1, 0))
        with self.assertRaisesRegex(ValueError, "identical settings"):
            compare_predictions(*previous, c, next((c / "quality").glob("*.json")))
        with (b / "output/events.jsonl").open("a", encoding="utf-8") as events:
            events.write(" ")
        with self.assertRaisesRegex(ValueError, "predictions used for scoring"):
            compare_predictions(*previous, b, proof)

    def test_video_source_fingerprint_and_partial_eof(self) -> None:
        truth = self.folder / "truth.json"
        box = {"class_id": 0, "bbox": [1, 2, 3, 4]}
        source = {"camera_id": 0, "width": 40, "height": 40, "source_sha256": "b" * 64}
        annotations = {"schema_version": 1, "name": "unit", "classes": {"0": "person"}, "sources": [source],
                       "frames": [{"camera_id": 0, "source_sequence": 0, "objects": [box]}]}
        write_json(truth, annotations)
        footer = {"type": "summary", "status": "completed", "frame_count": 1, "advertised_frames": 1,
                  "source_fps": 30, "processing_fps": 20, "inference_count": 1, "elapsed_ms": 50,
                  "timing": {"detector": {"count": 1, "p99_ms": 18.4},
                             "tracker": {"count": 1, "p99_ms": .4, "limit_ms": 1000,
                                          "quantile_resolution_ms": .1, "overflow": 0}}}

        def run_file(plan: dict, *_args: object, **_kwargs: object) -> tuple[str, int]:
            write_rows(Path(plan["output"]) / "events.jsonl", [
                {"type": "frame", "frame_index": 0, "width": 40, "height": 40,
                 "detections": [box | {"score": .8}]}, footer])
            return "completed", 0

        with patch.object(lab, "_monitor", side_effect=run_file):
            key = lab.execute(self.job("video", {"detect_fps": 0}))["run_id"]
            metrics = lab.report(key, self.runs)["metrics"]
            self.assertEqual(metrics["detection_p99_ms"], 18.4)
            self.assertEqual(metrics["detection_percentile_source"], "file_detector")
            stage = metrics["stages"]["tracker"]
            self.assertEqual(stage, {"count": 1, "p99": .4, "quantile_resolution_ms": .1,
                                     "limit_ms": 1000, "overflow": 0})
            with self.assertRaisesRegex(ValueError, "source SHA-256"):
                lab.evaluate_run(key, truth, self.runs)
            source["source_sha256"] = hashlib.sha256(self.clip.read_bytes()).hexdigest()
            write_json(truth, annotations)
            result = lab.evaluate_run(key, truth, self.runs)
            self.assertTrue(result["input"]["source_binding"]["0"]["verified"])
            footer.update(status="partial", advertised_frames=2, stop_reason="frame_count_mismatch")
            failed = lab.execute(self.job("video", {"detect_fps": 0}))
        self.assertEqual(failed["status"], "partial")
        self.assertFalse(failed["metrics"]["window_complete"])
        with self.assertRaisesRegex(ValueError, "completed native run"):
            lab.evaluate_run(failed["run_id"], truth, self.runs)

    def test_missing_native_artifact_is_failure(self) -> None:
        # /usr/bin/true exits 0 but cannot produce evidence.
        result = lab.execute(self.job())
        self.assertEqual(result["status"], "failed")
        self.assertIn("missing JSONL", result["error"])

    def test_timeout_stops_only_own_process(self) -> None:
        result, code = lab._monitor({"command": ["/usr/bin/sleep", "10"],
                                     "directory": str(self.folder), "timeout_seconds": 0},
                                    threading.Event())
        self.assertEqual(result, "timeout")
        self.assertNotEqual(code, 0)

    def test_overall_runtime_rejects_bad_values_and_bounds_setup(self) -> None:
        job = self.job()
        for value in (True, 0, -1, float("inf"), float("nan"), "15"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_runtime"):
                lab.execute(job, max_runtime=value)
        self.assertFalse(self.runs.exists())
        with patch.object(lab, "_monitor") as monitor:
            result = lab.execute(job, max_runtime=.002, on_start=lambda _: time.sleep(.01))
            monitor.assert_not_called()
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["max_runtime"], .002)
        self.assertEqual(lab.report(job["run_id"], self.runs)["status"], "timeout")

    def test_overall_runtime_includes_reconnect_wait(self) -> None:
        clock, waits = [100.], []
        cancel = threading.Event()

        def backoff(seconds: float) -> bool:
            waits.append(seconds)
            clock[0] += seconds
            return False

        def disconnect(plan: dict, _cancel: threading.Event, *, deadline: float) -> tuple[str, int]:
            self.assertEqual(deadline, 101.5)
            (Path(plan["directory"]) / "native.log").write_text("Error: camera disconnected/poll error")
            return "failed", 1

        with patch.object(recipes, "_inputs", return_value=["/dev/video123"]), \
                patch.object(lab, "_monitor", side_effect=disconnect), \
                patch.object(lab, "fingerprint", return_value={}), \
                patch.object(cancel, "wait", side_effect=backoff), \
                patch.object(lab.time, "monotonic", side_effect=lambda: clock[0]):
            plan = lab.plan("single-camera", {"reconnect_attempts": 5}, runs=self.runs)
            result = lab.execute(plan, cancel=cancel, max_runtime=1.5)
        self.assertEqual(waits, [1, .5])
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["attempt"], 2)
        self.assertEqual(result["parent"], plan["run_id"])
        self.assertEqual(lab.report(plan["run_id"], self.runs)["status"], "failed")

    def test_reconnect_segment_is_a_new_run(self) -> None:
        attempts = []

        def attempt(job: dict, *_args: object) -> dict:
            attempts.append(job)
            if len(attempts) == 1:
                return {**job, "status": "failed", "retryable_capture_error": True}
            return {**job, "status": "completed"}

        stop = threading.Event()
        with patch.object(recipes, "_inputs", return_value=["/dev/video123"]), \
                patch.object(lab, "_attempt", side_effect=attempt), \
                patch.object(stop, "wait", return_value=False):
            job = lab.plan("single-camera", {"reconnect_attempts": 2}, runs=self.runs)
            result = lab.execute(job, cancel=stop)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(result["parent"], job["run_id"])
        self.assertNotEqual(result["run_id"], job["run_id"])
        self.assertEqual(result["inputs"], job["inputs"])

    def test_multi_failure_identifies_the_affected_recorder(self) -> None:
        job = self.job("multi-video")
        folder = Path(job["output"])
        folder.mkdir(parents=True)
        write_json(folder / "summary.json", {"channels": [{"channel_id": 2, "record_error": "lag limit"}]})
        self.assertEqual(lab._failure(job), ("通道 2 record_error · lag limit", False))

    def test_retry_classification(self) -> None:
        summary_dir = self.folder / "output"
        summary_dir.mkdir()
        job = {"directory": str(self.folder), "output": str(summary_dir), "kind": "dual-camera"}
        for retry in (False, True):
            write_json(summary_dir / "summary.json", {"retryable_capture_error": retry, "error": "capture"})
            self.assertEqual(lab._failure(job)[1], retry)
        log = self.folder / "native.log"
        job["kind"] = "single-camera"
        log.write_text(json.dumps({"error": "camera disconnected/poll error", "stream": {"error": ""}},
                                  indent=2) + "\n")
        self.assertEqual(lab._failure(job), ("camera disconnected/poll error", True))
        log.write_text(json.dumps({"error": "model failure", "stream": {"error": "camera disconnected"}},
                                  indent=2) + "\n")
        self.assertFalse(lab._failure(job)[1])
        log.write_text("Error: RKNN runtime\n")
        self.assertFalse(lab._failure(job)[1])
        stop_error = "MJPEG stop: VIDIOC_STREAMOFF: No such device"
        for message, retry in ((stop_error, False), ("camera QBUF failed: No such device", True)):
            log.write_text(json.dumps({"error": message, "shutdown_error": stop_error,
                                       "stream": {"error": "camera disconnected"}}, indent=2) + "\n")
            self.assertEqual(lab._failure(job), (message, retry))
        job["kind"] = "camera-yuyv"
        for msg in ("VIDIOC_QBUF release: I/O", "VIDIOC_STREAMOFF: I/O", "camera timed out three times"):
            log.write_text(f"Stopped with error: {msg}; 10 frames\n")
            self.assertTrue(lab._failure(job)[1])
        for retry in (True, False):
            write_rows(summary_dir / "events.jsonl", [{"type": "summary", "status": "error",
                       "error": "capture unavailable", "retryable_capture_error": retry}])
            self.assertEqual(lab._failure(job), ("capture unavailable", retry))
        for operation in ("VIDIOC_STREAMOFF", "VIDIOC_QBUF release"):
            message = f"YUYV stop: {operation}: No such device"
            log.write_text(f"Stopped with error: {message}; 10 frames\n")
            write_rows(summary_dir / "events.jsonl", [{"type": "summary", "status": "error",
                       "error": message, "shutdown_error": message, "error_kind": "capture_shutdown",
                       "retryable_capture_error": False}])
            self.assertEqual(lab._failure(job), (message, False))
            # If the writer failed to append a summary, the stderr fallback must agree.
            write_rows(summary_dir / "events.jsonl", [{"type": "camera"}])
            self.assertFalse(lab._failure(job)[1])
        write_rows(summary_dir / "events.jsonl", [{"type": "summary", "status": "error",
                   "error": "runtime model rejected: camera timed out"}])
        self.assertFalse(lab._failure(job)[1])

    def test_completed_capture_is_not_restarted_after_stop_failure(self) -> None:
        def shutdown_failure(job: dict, _cancel: threading.Event, **_kwargs: object) -> tuple[str, int]:
            output = Path(job["output"])
            message = ("YUYV" if job["kind"] == "camera-yuyv" else "MJPEG") + " stop: VIDIOC_STREAMOFF: I/O"
            row = {"type": "summary", "status": "error", "error": message, "shutdown_error": message,
                   "error_kind": "capture_shutdown", "retryable_capture_error": False}
            if job["kind"] == "dual-camera":
                output.mkdir()
                write_json(output / "summary.json", row)
            else:
                write_rows(output / "events.jsonl", [row])
            (Path(job["directory"]) / "native.log").write_text(json.dumps(row, indent=2) + "\n")
            return "failed", 1

        for kind in ("camera-yuyv", "single-camera", "dual-camera"):
            devices = ["/dev/video123", "/dev/video125"] if kind == "dual-camera" else ["/dev/video123"]
            cancel = threading.Event()
            with self.subTest(kind=kind), patch.object(recipes, "_inputs", return_value=devices), \
                    patch.object(lab, "fingerprint", return_value={}), \
                    patch.object(lab, "_monitor", side_effect=shutdown_failure) as monitor, \
                    patch.object(cancel, "wait", return_value=False) as backoff:
                job = lab.plan(kind, {"reconnect_attempts": 2}, inputs=devices, runs=self.runs)
                result = lab.execute(job, cancel=cancel)
                monitor.assert_called_once()
                backoff.assert_not_called()
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["retryable_capture_error"])
                self.assertIn("VIDIOC_STREAMOFF", result["error"])

    def test_stream_degradation_keeps_detections_and_marks_partial(self) -> None:
        def write_measurement(plan: dict, _cancel: threading.Event, **_kwargs: object) -> tuple[str, int]:
            write_rows(Path(plan["output"]) / "events.jsonl", [
                {"type": "camera_live", "source": "paced_replay"},
                {"type": "detection", "frame_id": 1, "sequence": 0, "arrival_ms": 100, "completed_ms": 145},
                {"type": "frame", "frame_id": 1, "sequence": 0, "arrival_ms": 100, "prediction_ms": None},
                {"type": "frame", "frame_id": 2, "sequence": 1, "arrival_ms": 200, "prediction_ms": 100,
                 "tracks": []},
                {"type": "summary", "status": "completed", "stream": stream, "window_inputs": 2,
                 "capture_origin_ms": 100, "capture_last_ms": 1100, "inference_count": 1,
                 "accepted_results": 1, "frame_count": 2, "elapsed_ms": 1200},
            ])
            return "completed", 0

        for stream, expected in (({"status": "error", "error": "encoder output timeout"}, "partial"),
                                 ({"status": "disabled"}, "partial"),
                                 ({"status": "stopped", "encoded": 2, "send_errors": 1}, "partial"),
                                 ({"status": "stopped", "encoded": 2}, "completed")):
            with self.subTest(stream=stream), patch.object(lab, "_monitor", side_effect=write_measurement):
                job = self.job("single-replay", {"stream": True, "trace": False, "benchmark_seconds": 1})
                result = lab.execute(job)
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["metrics"]["detection_fps"], 1)
                self.assertEqual(result["metrics"]["prediction_fps"], 0)
                self.assertEqual(result["metrics"]["snapshot_prediction_fps"], 1)
                self.assertEqual(bool(result["metrics"]["warnings"]), expected == "partial")

    def test_cancel_or_timeout_during_trace_analysis_after_native_exit(self) -> None:
        def finish(job, *args, **kwargs):
            output = Path(job["output"])
            (Path(job["directory"]) / "native.log").write_text("Error: capture failed")
            write_rows(output / "events.jsonl", [
                {"type": "camera_live", "source": "paced_replay"},
                {"type": "summary", "status": status, "window_inputs": 1, "inference_count": 0,
                 "capture_origin_ms": 0, "capture_last_ms": 1000, "elapsed_ms": 1000},
            ])
            trace = output / "trace"
            trace.mkdir()
            write_json(trace / "config.json", {"lanes": ["camera"], "stages": ["Thread"]})
            (trace / "trace.bin").touch()
            return status, int(status == "failed")

        for status in ("completed", "failed"):
            for reason in ("cancelled", "timeout"):
                clock = [100.]
                stop = threading.Event()

                def records(path):
                    for serial in range(1, 2050):
                        if serial == 2:  # Stop after the first successful checkpoint.
                            if reason == "cancelled":
                                stop.set()
                            else:
                                clock[0] += 2
                        yield serial, 0, 0, 0, 10, 0, serial, 0, 0
                    self.fail("Trace scan continued after cancellation or expiry")

                with self.subTest(status=status, reason=reason), \
                        patch.object(lab, "fingerprint", return_value=evidence("replay")), \
                        patch.object(lab, "_monitor", side_effect=finish), \
                        patch.object(lab.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch("edgevision.traces._ordered", side_effect=records) as scan:
                    job = self.job("single-replay", {"trace": True, "benchmark_seconds": 1})
                    result = lab.execute(job, cancel=stop, max_runtime=1)
                    scan.assert_called_once()
                    self.assertEqual(result["status"], reason)
                    self.assertEqual(result["exit_code"], int(status == "failed"))
                    if status == "failed":
                        self.assertIn("capture failed", result["error"])
                    self.assertEqual(result["fingerprint"], evidence("replay"))
                    self.assertEqual(lab.report(job["run_id"], self.runs)["status"], reason)
                    self.assertNotIn("measurement_error", result)
                    self.assertNotIn("trace_sha256", result)
                    self.assertNotIn("post_run_verified", result)

    def test_cli_plan_and_batch_dry_run(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = lab.main(["--runs", str(self.runs), "batch", "dual-schedule", "--dry-run",
                               "--input", str(self.manifest), "--input", str(self.manifest)])
        self.assertEqual(status, 0)
        self.assertEqual(len(json.loads(out.getvalue())), 4)
        self.assertFalse(self.runs.exists())

    def test_cli_library_media_without_default_test_directory(self) -> None:
        for scenario, count in (("dual-replay", 2), ("single-replay", 1)):
            clips = ["--clip", "abcdef0123456789"] * count
            output = io.StringIO()
            with patch("edgevision.media.sources", return_value=[str(self.manifest)] * count) as lookup, \
                    contextlib.redirect_stdout(output):
                status = lab.main(["--runs", str(self.runs), "plan", scenario, *clips])
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(output.getvalue())["inputs"], [str(self.manifest)] * count)
            lookup.assert_called_once_with(["abcdef0123456789"] * count, scenario=scenario, stop=ANY)


class PostRunVerification(Folder):
    """Small file fixtures exercise both hash passes without invoking a native program."""

    def setUp(self) -> None:
        super().setUp()
        self.assets = {key: self.folder / key for key in ("binary", "config", "labels", "model", "osnet_model")}
        for name, path in self.assets.items():
            path.write_text(name, encoding="utf-8")
        registry = [{"id": k, "sha256": hashlib.sha256(k.encode()).hexdigest()} for k in ("model", "osnet_model")]
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(lab, "list_models", return_value=registry))
        stack.enter_context(patch.object(lab, "_environment", return_value=evidence()["environment"]))
        stack.enter_context(patch.object(recipes, "_assets", side_effect=lambda kind, p, models: {
            k: str(v) for k, v in self.assets.items() if k != "osnet_model" or p.get("reid")}))
        self.monitor = stack.enter_context(patch.object(lab, "_monitor", side_effect=self.finish))
        self.measure = stack.enter_context(patch.object(lab, "_measure", side_effect=lambda job, **kw: {
            "native_status": "completed", "window_complete": True, "clock": "file_wall",
            "warnings": ["earlier diagnostic"], "valid_frames": 1}))

    @staticmethod
    def finish(job: dict, *_args: object, **_kwargs: object) -> tuple[str, int]:
        output = Path(job["output"])
        output.mkdir(exist_ok=True)
        if job["kind"] == "multi-video":
            for i in range(len(job["inputs"])):
                folder = output / f"stream_{i}"
                folder.mkdir()
                write_rows(folder / "results.jsonl", [{"type": "output_end", "channel_id": i}])
        else:
            write_rows(output / "events.jsonl", [{"type": "frame"}])
        return "completed", 0

    def test_telemetry_digest_follows_the_native_layout_and_verify_catches_changes(self) -> None:
        def finish(job, *args, **kwargs):
            status = self.finish(job, *args, **kwargs)
            path = lab.sample_path(Path(job["output"]), job["kind"])
            path.parent.mkdir(exist_ok=True)
            write_rows(path, [{"timestamp_ns": 100}])
            return status

        self.monitor.side_effect = finish
        for name in ("single-replay", "dual-replay"):
            with self.subTest(name=name):
                result = lab.execute(self.job(name))
                key = result["run_id"]
                path = lab.sample_path(Path(result["output"]), name)
                self.assertEqual(result["samples_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertTrue(lab.verify(key, self.runs)["matches"])
                write_rows(path, [{"timestamp_ns": 200}])
                self.assertEqual(lab.verify(key, self.runs)["changed"], ["samples_sha256"])

    def test_trace_binary_and_dictionary_are_bound_to_the_same_run(self) -> None:
        def finish(job, *args, **kwargs):
            status = self.finish(job, *args, **kwargs)
            trace = Path(job["output"]) / "trace"
            trace.mkdir()
            (trace / "config.json").write_text("{}")
            (trace / "trace.bin").write_bytes(b"test trace")
            return status

        self.monitor.side_effect = finish
        run = lab.execute(self.job("single-replay"))
        key = run["run_id"]
        self.assertTrue(lab.verify(key, self.runs)["matches"])
        for name in ("config.json", "trace.bin"):
            path = Path(run["output"]) / "trace" / name
            data = path.read_bytes()
            self.assertEqual(run["trace_sha256"][name], hashlib.sha256(data).hexdigest())
            path.write_bytes(data + b" ")
            self.assertEqual(lab.verify(key, self.runs)["changed"], ["trace_sha256"])
            path.write_bytes(data)

    def test_each_file_read_once_per_pass_even_on_shared_sources(self) -> None:
        for job, expected in (
                (self.job("dual-replay"), (self.manifest, self.image)),
                (lab.plan("multi-video", inputs=[str(self.clip)]*4, runs=self.runs), (self.clip,))):
            with self.subTest(kind=job["kind"]), patch.object(lab, "_digest", wraps=lab._digest) as digest:
                run = lab.execute(job)
                self.assertEqual(run["status"], "completed")
                self.assertTrue(run["post_run_verified"])
                self.assertGreaterEqual(run["post_run_seconds"], 0)
                self.assertTrue(run["prediction_sha256"])
                for path in (*expected, *map(Path, job["assets"].values())):
                    self.assertEqual(sum(call.args[0] == path for call in digest.call_args_list), 2)
                self.assertFalse((Path(job["directory"]) / "source-1.sha256").exists())

    def test_changes_block_comparison_and_scoring_without_losing_measurements(self) -> None:
        baseline = lab.execute(self.job())
        for scenario, target, message in (
                ("image", self.image, "input[0]"), ("video", self.clip, "input[0]"),
                ("multi-video", self.clip, "input[0]"), ("dual-replay", self.manifest, "input[0]"),
                ("dual-replay", self.image, "source sequence 0"),
                ("dual-replay", "source-0.sha256", "source sequence 2"),
                ("image", "resolved.yaml", "asset resolved"),
                *(("dual-replay", path, "asset " + name) for name, path in self.assets.items())):
            with self.subTest(scenario=scenario, target=target):
                job = self.job(scenario)
                path = target if isinstance(target, Path) else Path(job["directory"]) / target
                original = None

                def change(*args: object, **kwargs: object) -> tuple[str, int]:
                    nonlocal original
                    original = path.read_bytes()
                    # Same byte count, and even the JPEG SOI remains intact.
                    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                    return self.finish(*args, **kwargs)

                self.monitor.side_effect = change
                try:
                    run = lab.execute(job)
                finally:
                    if original is not None:
                        path.write_bytes(original)
                self.assertEqual(run["status"], "failed")
                self.assertFalse(run["post_run_verified"])
                self.assertIn(message, run["error"])
                self.assertNotIn("prediction_sha256", run)
                stored = lab.report(run["run_id"], self.runs)
                self.assertEqual(stored["metrics"]["warnings"], ["earlier diagnostic", run["error"]])
                self.assertTrue(stored["metrics"]["window_complete"])
                self.assertEqual(stored["metrics"]["native_status"], "completed")
                self.assertIn("post_run_verified", lab.verify(run["run_id"], self.runs)["changed"])
                with self.assertRaisesRegex(ValueError, "completed native"):
                    lab.evaluate_run(run["run_id"], self.folder / "unused", self.runs)
                diff = lab.compare([baseline["run_id"], run["run_id"]], self.runs)
                self.assertFalse(diff["deltas"][0]["comparable"])

    def test_missing_jpeg_and_incomplete_process(self) -> None:
        def remove(job: dict, *args: object, **kwargs: object) -> tuple[str, int]:
            self.image.rename(self.folder / "moved.jpg")
            return self.finish(job, *args, **kwargs)

        self.monitor.side_effect = remove
        run = lab.execute(self.job("single-replay"))
        self.assertEqual(run["status"], "failed")
        self.assertIn("input[0]", run["error"])
        self.assertIn("source sequence 0", run["error"])
        self.monitor.side_effect = self.finish
        self.measure.side_effect = lambda job, **kw: {"native_status": "partial", "window_complete": False,
                                                      "warnings": ["early EOF"]}
        with patch.object(lab, "_verify_after_run") as check:
            result = lab.execute(self.job("video"))
        check.assert_not_called()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["metrics"]["warnings"], ["early EOF"])

    def test_cancel_and_deadline_during_final_jpeg_pass(self) -> None:
        digest = lab._digest
        for reason in ("cancelled", "timeout"):
            clock = [100.]
            stop = threading.Event()
            reads = []

            def interrupt(path: Path, *args: object) -> str:
                if path == self.image:
                    reads.append(path)
                    if len(reads) == 2:
                        if reason == "cancelled":
                            stop.set()
                        else:
                            clock[0] += 2
                return digest(path, *args)

            with self.subTest(reason=reason), patch.object(lab, "_digest", side_effect=interrupt), \
                    patch.object(lab.time, "monotonic", side_effect=lambda: clock[0]):
                run = lab.execute(self.job("dual-replay"), cancel=stop, max_runtime=1)
                self.assertEqual(run["status"], reason)
                self.assertEqual(run["metrics"]["warnings"], ["earlier diagnostic"])
                self.assertNotIn("post_run_verified", run)
                self.assertNotIn("prediction_sha256", run)

    def test_recheck_is_segment_local_and_never_retries_changed_input(self) -> None:
        device = self.folder / "device"
        device.symlink_to(self.image)
        stop = threading.Event()

        def reconnect(job: dict, *args: object, **kwargs: object) -> tuple[str, int]:
            if not job.get("attempt"):
                (Path(job["directory"]) / "native.log").write_text("Error: camera disconnected")
                return "failed", 1
            alias = self.folder / "changed"
            alias.symlink_to(self.clip)
            alias.replace(device)
            return self.finish(job, *args, **kwargs)

        self.monitor.side_effect = reconnect
        with patch.object(recipes, "_inputs", return_value=[str(device)]), \
                patch.object(stop, "wait", return_value=False), patch.object(lab, "_digest", wraps=lab._digest) as digest:
            job = lab.plan("single-camera", {"reconnect_attempts": 3}, runs=self.runs)
            result = lab.execute(job, cancel=stop)
            self.assertFalse(any(call.args[0] == device for call in digest.call_args_list))
        first = lab.report(job["run_id"], self.runs)
        self.assertTrue(first["retryable_capture_error"])
        self.assertIn("camera disconnected", first["error"])
        self.assertNotIn("post_run_verified", first)
        self.assertEqual(result["status"], "failed")
        self.assertIn("input[0]", result["error"])
        self.assertEqual(result["attempt"], 2)
        self.assertEqual(self.monitor.call_count, 2)


class Metrics(Folder):
    def test_checkpoint_stops_dual_log_without_reading_the_tail(self) -> None:
        channels = [{"camera_id": i, "valid_source_frames": 1, "inferred": 0, "corrected": 0,
                     "detection_fps": 0, "window_seconds": 1} for i in (0, 1)]
        write_json(self.folder / "summary.json", {"channels": channels, "stop_reason": "duration"})
        write_rows(self.folder / "events.jsonl", [{"type": "meta"}] + [{"type": "other"}] * 255 + [{}])
        calls = 0

        def checkpoint() -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise InterruptedError("cancel requested")

        with self.assertRaisesRegex(InterruptedError, "cancel requested"):
            analyze_output(self.folder, "dual-replay", checkpoint=checkpoint)
        self.assertEqual(calls, 2)

    def test_distribution_nearest_rank_and_overflow(self) -> None:
        dist = Distribution()
        for i in range(1, 101):
            dist.add(i / 3)
        self.assertEqual(dist.summary()["p95"], 95 / 3)
        with self.assertRaises(ValueError):
            dist.add(-0.1)
        with patch.object(Distribution, "_EXACT", 2):
            quantized = Distribution()
            for i in [0.12, 0.22, 5000]:
                quantized.add(i)
            self.assertEqual(quantized.summary()["p50"], 0.3)
            self.assertEqual(quantized.summary()["overflow"], 1)
            self.assertIsNone(quantized.summary()["p99"])

    def test_jsonl_rejects_nonfinite_rows_and_overflow(self) -> None:
        for raw in ("[]", '{"x":1e999}', '{"x":NaN}', '{"x":Infinity}'):
            with self.assertRaises(ValueError):
                parse_object(raw, "test")
        with self.assertRaisesRegex(ValueError, "row too long"):
            list(rows(self.manifest, 10))

    def test_long_single_arrival_minutes_do_not_count_warmup_or_closing_frame(self) -> None:
        params = {"warmup_seconds": 1, "benchmark_seconds": 121}
        events = self.folder / "events.jsonl"
        write_rows(events, [
            {"type": "camera_live", **params},
            *[{"type": "detection", "arrival_ms": t, "completed_ms": t + 40} for t in
              (1999, 2000, 61999, 62000, 122999, 123000)],
            {"type": "summary", "window_inputs": 4, "inference_count": 6, "frame_count": 0,
             "capture_origin_ms": 1000, "capture_last_ms": 123000, "elapsed_ms": 122050},
        ])
        m = analyze_output(self.folder, "single-replay", params)
        self.assertEqual([i["detections_by_channel"] for i in m["minutes"]], [[2], [1], [1]])
        self.assertEqual(m["minutes"][-1]["seconds"], 1)
        self.assertEqual(m["minutes"][-1]["detection_fps"], 1)
        self.assertEqual(m["minutes"][-1]["latency_ms"]["p99"], 40)

    def test_long_dual_clock_matches_resource_samples_without_thread_metadata(self) -> None:
        channels = [{"camera_id": i, "valid_source_frames": 1, "inferred": 1, "corrected": 1,
                     "detection_fps": 1 / 120, "window_seconds": 120} for i in (0, 1)]
        write_json(self.folder / "summary.json", {"channels": channels, "stop_reason": "duration",
                   "benchmark_seconds": 120, "frame_sync": {"max_skew_ms": 0}})
        write_rows(self.folder / "samples.jsonl", [
            {"timestamp_ns": 61000_000_000, "values": {"NPU 0 %": 55, "RSS MiB": 71},
             "pipeline": {"threads": [{"tid": 12, "cpu_ms": 1, "name": "test", "last_cpu": 2}]}}])
        events = [{"type": "meta", "window_start_ms": 1000, "benchmark_seconds": 120}]
        events.extend({"type": "detection", "camera_id": i, "frame_id": 1, "counted": True,
                       "timestamp_ms": 1000 + 60000 * i, "capture_to_detection_ms": 8, "core": i} for i in (1, 0))
        write_rows(self.folder / "events.jsonl", events)
        m = analyze_output(self.folder, "dual-replay")
        self.assertEqual([i["detections_by_channel"] for i in m["minutes"]], [[1, 0], [0, 1]])
        resources = m["minutes"][1]["resources"]
        self.assertEqual(resources["npu0_percent"], 55)
        self.assertEqual(resources["rss_peak_mib"], 71)
        self.assertNotIn("sampled_threads", resources)

    def test_single_half_open_window_and_delayed_completion(self) -> None:
        events = self.folder / "events.jsonl"
        data = [
            {"type": "camera_live"}, {"type": "frame", "arrival_ms": 1000, "prediction_ms": 99},
            {"type": "detection", "arrival_ms": 2000, "completed_ms": 2030, "worker": 0},
            {"type": "frame", "arrival_ms": 2000, "prediction_ms": None, "output_monotonic_ms": 2020},
            {"type": "frame", "arrival_ms": 2050, "prediction_ms": 50,
             "output_monotonic_ms": 2060, "tracks": [{"track_id": 1}]},
            {"type": "late_detection", "arrival_ms": 2999, "completed_ms": 3100},
            {"type": "detection", "arrival_ms": 3000, "completed_ms": 3900},
            {"type": "summary", "window_inputs": 4, "inference_count": 3, "frame_count": 3,
             "capture_origin_ms": 1000, "capture_last_ms": 3000, "elapsed_ms": 2400},
        ]
        write_rows(events, data)
        params = {"warmup_seconds": 1, "benchmark_seconds": 1}
        m = analyze_output(self.folder, "single-replay", params)
        self.assertEqual((m["capture_fps"], m["detection_fps"], m["prediction_fps"], m["output_fps"]),
                         (4, 2, 1, 2))
        self.assertEqual(m["corrected_frames"], 1)
        self.assertEqual(m["detection_p99_ms"], 101)
        self.assertEqual(m["drop_rate"], .5)
        self.assertTrue(m["window_complete"])
        data[-1]["capture_last_ms"] = 2999
        write_rows(events, data)
        self.assertFalse(analyze_output(self.folder, "single-replay", params)["window_complete"])
        self.assertIsNone(analyze_output(self.folder, "single-replay", params)["capture_fps"])
        self.assertIsNone(analyze_output(self.folder, "single-replay", params | {"detect_fps": 10})["drop_rate"])

    def test_censored_late_detections_never_supply_a_regression_percentile(self) -> None:
        write_rows(self.folder / "events.jsonl", [
            {"type": "camera_live", "source": "paced_replay"},
            {"type": "detection", "arrival_ms": 100, "completed_ms": 110},
            {"type": "frame", "arrival_ms": 100, "prediction_ms": None},
            {"type": "summary", "frame_count": 1, "window_inputs": 2, "inference_count": 2,
             "accepted_results": 1, "late_results_dropped": 1, "elapsed_ms": 1000},
        ])
        m = analyze_output(self.folder, "single-replay")
        self.assertEqual(m["detection_fps"], 2)
        self.assertEqual(m["stages"]["arrival_to_detection"]["count"], 1)
        self.assertIsNone(m["detection_p99_ms"])
        self.assertTrue(m["warnings"])

    def test_standalone_single_log_retains_clock_and_rejects_unproven_totals(self) -> None:
        events = self.folder / "recording.jsonl"
        timing = {"warmup_seconds": 1, "benchmark_seconds": 2}
        header = {"type": "camera_live", "source": "paced_replay", "detect_fps": 1}
        # Both run totals fit inside window_inputs. Reusing all three detections
        # would silently triple coverage and include the boundary packet.
        data = [
            *[{"type": "detection", "arrival_ms": t, "completed_ms": t + 10} for t in (100, 1100, 3100)],
            {"type": "frame", "arrival_ms": 2200, "prediction_ms": None},
            {"type": "summary", "window_inputs": 4, "source": {"dequeued": 6},
             "capture_origin_ms": 100, "capture_last_ms": 3100, "frame_count": 1,
             "inference_count": 3, "accepted_results": 3, "elapsed_ms": 3200},
        ]
        write_rows(events, [header | timing, *data])
        imported = lab.import_output(events, "single-replay", runs=self.runs)
        metrics = imported["metrics"]
        self.assertEqual(imported["params"]["warmup_seconds"], 1)
        self.assertEqual((metrics["capture_fps"], metrics["detection_fps"], metrics["detection_coverage"]),
                         (2, .5, .25))
        self.assertEqual(analyze_output(self.folder, "single-replay", events=events)["detected_frames"], 1)
        for key in (*timing, "detect_fps"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                lab.import_output(events, "single-replay", {key: 0}, self.runs)
        write_rows(events, [header, *data])
        for missing in ({}, {"benchmark_seconds": 2}):
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, "benchmark_seconds"):
                lab.import_output(events, "single-replay", missing, self.runs)
        old = lab.import_output(events, "single-replay", timing, self.runs)
        self.assertEqual(metrics, old["metrics"])

    def test_single_trace_clock_requires_consistent_evidence(self) -> None:
        events = self.folder / "events.jsonl"
        summary = {"type": "summary", "window_inputs": 1, "source": {"dequeued": 2},
                   "inference_count": 0, "capture_origin_ms": 100, "capture_last_ms": 1100}
        header = {"type": "camera_live", "source": "paced_replay", "detect_fps": 10}
        args = {"--output": "/old/location/events.jsonl", "--benchmark-seconds": "1"}
        config = {"arguments": args, "benchmark": {"seconds": 1}, "pipeline": summary}
        write_rows(events, [header, summary])
        for update, key in (({"benchmark": {"seconds": 2}}, "benchmark_seconds"),
                            ({"arguments": args | {"--detect-fps": "30"}}, "detect_fps"),
                            ({"pipeline": {"window_inputs": 2}}, "window_inputs"),
                            ({"pipeline": {"capture_origin_ms": 200}}, "capture_origin_ms")):
            write_json(self.folder / "config.json", config | update)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                lab.import_output(events, "single-replay", runs=self.runs)
        write_json(self.folder / "config.json", config)
        self.assertEqual(lab.import_output(events, "single-replay", runs=self.runs)["metrics"]["window_seconds"], 1)

    def test_unbounded_single_log_subtracts_only_pre_capture_drops(self) -> None:
        source = {"dequeued": 5, "corrupt_dropped": 1, "packet_pool_dropped": 1,
                  "timestamp_dropped": 1, "driver_sequence_gaps": 3}
        write_rows(self.folder / "events.jsonl", [
            {"type": "camera_live", "source": "v4l2"},
            {"type": "summary", "window_inputs": 2, "source": source, "inference_count": 0,
             "elapsed_ms": 1000},
        ])
        imported = lab.import_output(self.folder, "single-camera", runs=self.runs)
        self.assertEqual(imported["metrics"]["capture_fps"], 2)

    def test_import_single_worker_masks_override_npu_mode(self) -> None:
        events = self.folder / "events.jsonl"
        header = {"type": "camera_live", "source": "paced_replay", "npu_mode": "split", "workers": 3}
        summary = {"type": "summary", "inference_count": 0, "window_inputs": 1, "elapsed_ms": 200}
        for extra, expected in (({}, None), ({"core_masks": []}, "split"), ({"core_masks": [1, 1, 1]}, "1,1,1")):
            write_rows(events, [header | extra, summary | extra])
            result = lab.import_output(events, "single-replay", runs=self.runs)
            self.assertEqual(result["params"].get("core_masks"), expected)
        write_rows(events, [header | {"core_masks": [1, 1, 1]}, summary | {"core_masks": []}])
        with self.assertRaisesRegex(ValueError, "core_masks"):
            lab.import_output(events, "single-replay", runs=self.runs)

    def test_trace_disabled_fallback_and_source_validation(self) -> None:
        events = self.folder / "events.jsonl"
        write_rows(events, [
            {"type": "camera_live", "source": "paced_replay"},
            {"type": "resource", "rss_mb": 115.2, "temperature_c": 40, "npu_load": "Core1: 77%"},
            {"type": "frame", "arrival_ms": 100, "output_monotonic_ms": 120},
            {"type": "summary", "window_inputs": 1, "inference_count": 0,
             "capture_origin_ms": 100, "capture_last_ms": 1100, "elapsed_ms": 1100},
        ])
        m = analyze_output(self.folder, "single-replay", {"benchmark_seconds": 1})
        self.assertEqual(m["resource_scope"], "run")
        self.assertEqual(m["rss_peak_mib"], 115.2)
        self.assertEqual(m["npu1_percent"], 77)
        self.assertIsNone(m["prediction_fps"])
        with self.assertRaisesRegex(ValueError, "source"):
            analyze_output(self.folder, "single-camera")
        write_json(self.folder / "config.json", {"arguments": {"--benchmark-seconds": "1"}})
        with self.assertRaises(ValueError):
            lab.import_output(self.folder, "single-replay", {"benchmark_seconds": 2}, self.runs)
        result = lab.import_output(self.folder, "single-replay", runs=self.runs)
        self.assertEqual(result["params"]["benchmark_seconds"], 1)
        self.assertTrue(result["params"]["replay_paced"])
        write_json(self.folder / "config.json", {"trace_enabled": False,
                   "benchmark": {"seconds": 1, "warmup": 0}})
        (self.folder / "trace.bin").write_bytes(bytes(24))
        result = lab.import_output(self.folder, "single-replay", runs=self.runs)
        self.assertEqual(result["metrics"]["window_seconds"], 1)
        self.assertIsNone(result["metrics"]["trace"])
        self.assertFalse(result["params"]["trace"])

    def test_incomplete_head_and_tail_are_not_full_windows(self) -> None:
        events = self.folder / "events.jsonl"
        frame = {"type": "frame", "arrival_ms": 200, "prediction_ms": None, "tracks": []}
        summary = {"type": "summary", "capture_origin_ms": 100, "capture_last_ms": 1100,
                   "window_inputs": 2, "frame_count": 1, "inference_count": 0}
        write_rows(events, [frame, summary])
        m = analyze_output(self.folder, "single-replay", {"benchmark_seconds": 1})
        self.assertFalse(m["window_complete"])
        self.assertIn("首行", m["warnings"][0])
        write_rows(events, [{"type": "camera_live"}, frame])
        with self.assertRaisesRegex(ValueError, "final summary"):
            analyze_output(self.folder, "single-replay", {"benchmark_seconds": 1})
        write_rows(events, [{"type": "frame", "frame_index": 1},
                            {"type": "summary", "source_fps": 30, "processing_fps": 20,
                             "inference_count": 2, "frame_count": 2, "elapsed_ms": 100}])
        self.assertFalse(analyze_output(self.folder, "video")["window_complete"])

    def test_dual_window_sync_aggregation_and_missing_samples(self) -> None:
        channels = [{"camera_id": i, "valid_source_frames": count, "inferred": 1, "corrected": 1,
                     "detection_fps": 1, "capture_fps": count, "window_seconds": 1,
                     "window_predicted_frames": i, "window_preview_frames": i,
                     "prediction_fps": i, "output_fps": i} for i, count in enumerate((2, 4))]
        write_json(self.folder / "summary.json", {"channels": channels, "stop_reason": "duration",
                   "frame_sync": {"max_skew_ms": 2.4, "skew_ms": {"p95": 2.4}},
                   "web": {"output_fps": 7}})
        write_rows(self.folder / "samples.jsonl", [
            {"timestamp_ns": 0, "values": {"NPU 0 %": 85}},
            {"timestamp_ns": 1100_000_000, "values": {"NPU 0 %": 50, "RSS MiB": 100}},
            {"timestamp_ns": 2000_000_000, "values": {"NPU 0 %": 90}},
        ])
        events = [{"type": "meta", "window_start_ms": 1000, "benchmark_seconds": 1}]
        events.extend({"type": "detection", "camera_id": i, "frame_id": 3, "counted": True,
                       "capture_to_detection_ms": 10 + i * 5, "core": i} for i in (1, 0))
        events.append({"type": "detection", "camera_id": 0, "frame_id": 4, "counted": False})
        write_rows(self.folder / "events.jsonl", events)
        m = analyze_output(self.folder, "dual-replay")
        self.assertEqual(m["detection_coverage"], 2/6)
        self.assertEqual(m["npu0_percent"], 50)
        self.assertIsNone(m["npu1_percent"])
        self.assertEqual(m["sync_p95_ms"], 2.4)
        self.assertEqual(m["detection_p99_ms"], 15)
        self.assertEqual(m["web_output_fps"], 7)
        self.assertEqual(m["output_fps"], 1)
        self.assertEqual(m["prediction_frames"], 1)
        write_rows(self.folder / "events.jsonl", events + [events[1]])
        with self.assertRaisesRegex(ValueError, "repeated"):
            analyze_output(self.folder, "dual-replay")

    def test_worker_totals_include_warmup_and_honor_effective_schedule(self) -> None:
        params = {"schedule": "shared", "reid": True, "benchmark_seconds": 1, "warmup_seconds": 1,
                  "preview": False, "web_fps": 0, "sync_tolerance_ms": 20, "model": "yolo", "osnet_model": "osnet",
                  "osnet_interval_ms": 50, "osnet_queue_depth": 4}
        meta = dict(params, type="meta", model="/models/yolo.rknn", osnet_model="/models/osnet.rknn",
                    window_start_ms=1000)
        channels = [{"camera_id": i, "valid_source_frames": 1, "inferred": 1, "corrected": 1, "osnet_runs": i,
                     "detection_fps": 1, "capture_fps": 1, "window_seconds": 1} for i in range(2)]
        cores = [{"core": i, "detections": 1, "osnet_runs": int(i == 2)} for i in range(3)]
        summary = {"channels": channels, "cores": cores, "stop_reason": "duration", "osnet_queue_depth": 4}
        log = [meta] + [{"type": "detection", "camera_id": cam, "frame_id": i, "core": core,
                         "timestamp_ms": ts, "capture_to_detection_ms": 1}
                        for i, (cam, core, ts) in enumerate([(0, 2, 10), (1, 1, 1000), (0, 0, 1200)])]
        write_json(self.folder / "summary.json", summary)
        write_rows(self.folder / "events.jsonl", log)
        out = analyze_output(self.folder, "dual-replay", params)
        self.assertTrue(out["window_complete"])
        self.assertEqual(out["detected_frames"], 2)
        self.assertEqual(out["core_detections"], {"0": 1, "1": 1})
        for changed in ({"osnet_queue_depth": 8}, {"osnet_model": "other"}, {"schedule": "dedicated"}):
            with self.assertRaisesRegex(ValueError, "match the plan"):
                analyze_output(self.folder, "dual-replay", params | changed)
        cores[2]["detections"] = 0
        write_json(self.folder / "summary.json", summary)
        self.assertFalse(analyze_output(self.folder, "dual-replay", params)["window_complete"])
        write_rows(self.folder / "events.jsonl", [meta | {"schedule": "dedicated"}, *log[1:]])
        with self.assertRaisesRegex(ValueError, "dedicated"):
            analyze_output(self.folder, "dual-replay")

    def test_multi_repeated_output_and_rate_skips(self) -> None:
        channel = {"channel_id": 0, "grabbed": 10, "inference_count": 2, "accepted_results": 2,
                   "output_frames": 10, "repeated_frames": 2, "detection_rate_skipped": 6,
                   "tracking": {"prediction_frames": 5}, "detection_fps": 1, "output_fps": 5,
                   "timing": {}}
        write_json(self.folder / "summary.json", {"channels": [channel], "elapsed_ms": 2000})
        (self.folder / "stream_0").mkdir()
        write_rows(self.folder / "stream_0/results.jsonl",
                   [{"type": "multi_video", "channel_id": 0},
                    *[{"type": "detection", "source_to_result_ms": dt} for dt in (5, 10)],
                    *[{"type": "frame"} for _ in range(10)],
                    {"type": "output_end", "channel_id": 0}])
        m = analyze_output(self.folder, "multi-video")
        self.assertEqual(m["prediction_fps"], 2.5)
        self.assertEqual(m["unique_output_frames"], 8)
        self.assertEqual(m["channels"][0]["unique_output_fps"], 4)
        self.assertEqual(m["repeated_frames"], 2)
        self.assertEqual(m["output_fps"], 5)
        self.assertEqual(m["detection_coverage"], .2)
        self.assertEqual(m["drop_rate"], .2)
        self.assertEqual(m["detection_p99_ms"], 10)
        channel["advertised_frames"] = 11
        summary = {"channels": [channel], "elapsed_ms": 2000, "stop_reason": "eof"}
        write_json(self.folder / "summary.json", summary)
        self.assertFalse(analyze_output(self.folder, "multi-video")["window_complete"])
        write_json(self.folder / "summary.json", summary | {"status": "stopped", "stop_reason": "duration"})
        self.assertTrue(analyze_output(self.folder, "multi-video")["window_complete"])
        write_json(self.folder / "summary.json", summary | {"status": "partial", "stop_reason": "frame_count_mismatch"})
        self.assertFalse(analyze_output(self.folder, "multi-video")["window_complete"])

    def test_short_channel_cannot_borrow_duration_from_longer_channel(self) -> None:
        channels = []
        for channel_id, grabbed in enumerate((10, 30)):
            channels.append({"channel_id": channel_id, "grabbed": grabbed, "inference_count": 1,
                             "output_frames": 1, "accepted_results": 1, "detection_fps": 1 / 3,
                             "output_fps": 1 / 3, "source_fps": 10, "timing": {}})
            stream = self.folder / f"stream_{channel_id}"
            stream.mkdir()
            write_rows(stream / "results.jsonl", [{"type": "multi_video", "channel_id": channel_id},
                                                  {"type": "detection", "source_to_result_ms": 12},
                                                  {"type": "frame"},
                                                  {"type": "output_end", "channel_id": channel_id}])
        write_json(self.folder / "summary.json", {"channels": channels, "elapsed_ms": 3010,
                                                   "status": "stopped", "stop_reason": "duration"})
        result = analyze_output(self.folder, "multi-video", {"duration_seconds": 3})
        self.assertFalse(result["window_complete"])
        self.assertEqual(result["common_media_seconds"], 1.0)
        self.assertIn("通道 0", result["warnings"][0])
        self.assertIsNotNone(result["detection_p99_ms"])

    def test_resource_comparison_preserves_values_and_only_like_deltas(self) -> None:
        sampled = {"system_cpu_percent", "npu0_percent", "npu1_percent", "npu2_percent",
                   "temperature_peak_c", "rss_peak_mib"}
        fields = sampled | {"cpu_percent", "detection_fps"}
        for index, (key, scope, sensor) in enumerate((
                ("base", "window", "soc"), ("same", "window", "soc"),
                ("trace-off", "run", "highest_readable_zone"),
                ("different-zone", "window", "highest_readable_zone"),
                ("old", None, None))):
            directory = self.runs / key
            directory.mkdir(parents=True)
            write_json(directory / "run.json", {
                "run_id": key, "origin": "native", "status": "completed", "kind": "single-replay",
                "params": {"trace": key != "trace-off"}, "fingerprint": evidence("replay"),
                "metrics": {"window_complete": True, "clock": "arrival", "resource_scope": scope,
                            "thermal_sensor": sensor, **dict.fromkeys(fields, 10 + index)}})
        result = lab.compare(["base", "same", "trace-off", "different-zone", "old"], self.runs)
        same, off, zone, old = result["deltas"]
        self.assertEqual(set(same["metrics"]), fields)
        self.assertFalse(same["omitted_resources"])
        for delta in (off, old):
            self.assertTrue(delta["comparable"])
            self.assertEqual(set(delta["omitted_resources"]), sampled)
            self.assertEqual(set(delta["metrics"]), {"cpu_percent", "detection_fps"})
            self.assertIn("采样窗口", "".join(delta["warnings"]))
        self.assertEqual(off["metrics"]["cpu_percent"]["percent"], 20)
        self.assertEqual(set(zone["metrics"]), fields - {"temperature_peak_c"})
        self.assertIn("温度传感器", "".join(zone["warnings"]))
        for i, row in enumerate(result["runs"]):
            self.assertTrue(all(row["metrics"][key] == 10 + i for key in fields))

    def test_dual_interval_process_cpu_depends_on_resource_window(self) -> None:
        for key, scope in (("base", "window"), ("old", "run")):
            directory = self.runs / key
            directory.mkdir(parents=True)
            write_json(directory / "run.json", {
                "run_id": key, "origin": "native", "status": "completed", "kind": "dual-replay",
                "params": {}, "fingerprint": evidence("a", "b"),
                "metrics": {"window_complete": True, "clock": "source_timestamp", "resource_scope": scope,
                            "cpu_percent": 180, "detection_fps": 50,
                            "channels": [{"id": i, "detection_fps": 25, "npu0_percent": 90} for i in (0, 1)]}})
        delta = lab.compare(["base", "old"], self.runs)["deltas"][0]
        self.assertEqual(set(delta["metrics"]), {"detection_fps"})
        self.assertIn("cpu_percent", delta["omitted_resources"])
        for channel in delta["channels"]:
            self.assertEqual(set(channel["metrics"]), {"detection_fps"})

    def test_channel_regression_hidden_by_aggregate(self) -> None:
        for key, rates in (("base", [25, 25]), ("candidate", [20, 30])):
            folder = self.runs / key
            folder.mkdir(parents=True)
            common = {"detection_coverage": .8, "detection_p99_ms": 70}
            channels = [{"id": i, "detection_fps": rate, **common} for i, rate in enumerate(rates)]
            write_json(folder / "run.json", {"run_id": key, "scenario": "dual-replay", "kind": "dual-replay",
                       "status": "completed", "origin": "native", "params": {},
                       "fingerprint": evidence("context-a", "context-b"),
                       "metrics": {**common, "clock": "source_timestamp", "window_complete": True,
                                   "detection_fps": sum(rates), "channels": channels}})
        result = lab.compare(["base", "candidate"], self.runs)
        self.assertEqual(result["deltas"][0]["metrics"]["detection_fps"]["delta"], 0)
        self.assertEqual(result["deltas"][0]["channels"][0]["metrics"]["detection_fps"]["percent"], -20)
        self.assertEqual(len(regressions(result)), 1)
        self.assertIn("channel-0", regressions(result)[0])

    def test_multi_channel_latency_uses_raw_samples_for_regression(self) -> None:
        for name, p99 in (("base", 8.01), ("candidate", 8.99)):
            run = self.runs / name
            channels = []
            for i, latency, rounded in ((0, p99, 9), (1, 16.9, 17)):
                stream = run / f"stream_{i}"
                stream.mkdir(parents=True)
                native = {"count": 2, "p99_ms": rounded, "quantile_resolution_ms": 1, "overflow_bin_ms": 4096}
                channels.append({"channel_id": i, "grabbed": 2, "inference_count": 2,
                                 "accepted_results": 2, "output_frames": 2, "detection_fps": 2,
                                 "output_fps": 2, "timing": {"source_to_result": native}})
                write_rows(stream / "results.jsonl", [
                    {"type": "multi_video", "channel_id": i},
                    {"type": "detection", "source_to_result_ms": 5.7}, {"type": "frame"},
                    {"type": "detection", "source_to_result_ms": latency}, {"type": "frame"},
                    {"type": "output_end", "channel_id": i, "output_frames": 2},
                ])
            write_json(run / "summary.json", {"channels": channels, "elapsed_ms": 1000})
            metrics = analyze_output(run, "multi-video")
            channel = metrics["channels"][0]
            self.assertEqual(metrics["detection_p99_ms"], 16.9)
            self.assertEqual(channel["detection_p99_ms"], p99)
            self.assertEqual(channel["stages"]["source_to_result"]["p99"], p99)
            write_json(run / "run.json", {"run_id": name, "scenario": "multi-video", "kind": "multi-video",
                       "status": "completed", "origin": "native", "params": {},
                       "fingerprint": evidence("stream-a", "stream-b"), "metrics": metrics})
        comparison = lab.compare(["base", "candidate"], self.runs)
        failures = regressions(comparison)
        self.assertEqual(len(failures), 1)
        self.assertIn("channel-0", failures[0])
        self.assertIn("P99", failures[0])
        previous = self.runs / "base" / "run.json"
        legacy = json.loads(previous.read_text())
        old = legacy["metrics"]["channels"][0]
        old.pop("detection_percentile_source")
        old["detection_p99_ms"] = 9
        old["stages"]["source_to_result"] = {"count": 2, "p99": 9, "quantile_resolution_ms": 1}
        write_json(previous, legacy)
        mixed = lab.compare(["base", "candidate"], self.runs)
        delta = mixed["deltas"][0]
        self.assertNotIn("detection_p99_ms", delta["channels"][0]["metrics"])
        self.assertIn("detection_p99_ms", delta["channels"][1]["metrics"])
        self.assertIn("detection_p99_ms", delta["metrics"])
        self.assertTrue(any("通道 0" in s and "直方图" in s for s in delta["warnings"]))
        self.assertTrue(regressions(mixed))
        channels[0]["event_dropped"] = 1
        write_json(run / "summary.json", {"channels": channels, "elapsed_ms": 1000})
        incomplete = analyze_output(run, "multi-video")
        self.assertFalse(incomplete["window_complete"])
        self.assertIsNone(incomplete["channels"][0]["detection_p99_ms"])

    def test_dual_resource_counters_and_dropped_events(self) -> None:
        channels = [{"camera_id": i, "valid_source_frames": 2, "inferred": 1, "corrected": 1,
                     "detection_fps": 1, "window_seconds": 1} for i in (0, 1)]
        write_json(self.folder / "summary.json", {"channels": channels, "stop_reason": "duration",
                   "event_log_dropped": 1, "benchmark_seconds": 1})
        write_rows(self.folder / "samples.jsonl", [
            {"timestamp_ns": n * 100_000_000, "values": {"cpu0 %": 25 + n, "RSS MiB": 20 + n, "process CPU %": 150 + n},
             "pipeline": {"channels": [{"camera_id": 0, "outstanding": n}],
                          "threads": [{"tid": 2, "name": "dual-npu0", "last_cpu": 5, "cpu_ms": 5*n}]}}
            for n in (1, 3)])
        m = analyze_output(self.folder, "dual-camera", details=False)
        self.assertFalse(m["window_complete"])
        self.assertEqual(m["sampled_queue_peaks"]["0"]["outstanding"], 3)
        self.assertEqual(m["sampled_threads"][0]["cpu_ms"], 10)
        self.assertEqual(m["cpu0_percent"], 27)
        self.assertEqual(m["cpu_percent"], 152)
        self.assertEqual(m["rss_change_mib"], 2)

    def test_dual_assignment_clocks_and_warmup_censoring(self) -> None:
        write_json(self.folder / "summary.json", {
            "channels": [{"camera_id": i, "valid_source_frames": 2, "inferred": 2,
                          "corrected": 2, "detection_fps": 2} for i in (0, 1)],
            "frame_sync": {"max_skew_ms": 0}, "stop_reason": "duration"})
        events = [{"type": "meta", "window_start_ms": 1000, "benchmark_seconds": 1}]
        for camera in (0, 1):
            for frame in range(0 if camera else 1, 3):
                events.append({"type": "detection", "camera_id": camera, "frame_id": frame + 1,
                               "timestamp_ms": 900 + 100*frame, "counted": frame > 0,
                               "core": camera, "capture_to_detection_ms": 40,
                               "detections": [{"class_id": 0, "det_id": 9, "local_id": 3}]})
            events.append({"type": "association", "camera_id": camera, "frame_id": 3,
                           "det_id": 9, "local_id": 3, "global_id": 4, "method": "peer",
                           "timestamp_ms": 1100, "association_age_ms": 300, "completed_ms": 1180})
        write_rows(self.folder / "events.jsonl", events)
        result = analyze_output(self.folder, "dual-replay")
        stages = result["stages"]
        self.assertEqual(stages["detection_to_association"]["p95"], 260)
        self.assertEqual(stages["feature_to_association"]["p50"], 220)
        self.assertEqual(stages["first_assignment"]["p99"], 400)
        self.assertEqual(stages["detection_to_first_assignment"]["p99"], 360)
        self.assertEqual(stages["first_assignment"]["count"], 1)
        self.assertEqual(result["censored_assignments"], 1)
        self.assertEqual(result["unmatched_associations"], 0)
        # Older writers could emit the association before the corresponding
        # detector row. Even when frame IDs coincide across the two cameras,
        # measurement windows and the first warm-up sighting must be unchanged.
        early = [events[0], *(r for r in events if r["type"] == "association"),
                 *(r for r in events if r["type"] == "detection")]
        write_rows(self.folder / "events.jsonl", early)
        self.assertEqual(analyze_output(self.folder, "dual-replay"), result)

    def test_dual_deferred_associations_keep_exact_box_and_settlement_checks(self) -> None:
        write_json(self.folder / "summary.json", {
            "channels": [{"camera_id": i, "valid_source_frames": 1, "inferred": 1,
                          "corrected": 1, "detection_fps": 1} for i in (0, 1)],
            "frame_sync": {"max_skew_ms": 0}, "stop_reason": "duration"})
        header = {"type": "meta", "window_start_ms": 1000, "benchmark_seconds": 1}
        detection = {"type": "detection", "camera_id": 0, "frame_id": 2, "timestamp_ms": 1050,
                     "capture_to_detection_ms": 20, "core": 1, "detections": [
                         {"class_id": 0, "local_id": 7, "det_id": 3},
                         {"class_id": 0, "local_id": 8, "det_id": 4}]}
        detections = [detection, detection | {"camera_id": 1, "detections": []}]
        association = {"type": "association", "camera_id": 0, "frame_id": 2, "timestamp_ms": 1050,
                       "local_id": 7, "det_id": 3, "global_id": 4, "association_age_ms": 100}
        links = [association, association | {"local_id": 8, "det_id": 4, "global_id": 5,
                                             "association_age_ms": 200, "method": "retained"},
                 association | {"local_id": 8}, association | {"det_id": 2},
                 association | {"timestamp_ms": 1051}, association | {"camera_id": 1},
                 association | {"frame_id": 3}, association | {"frame_id": 1, "timestamp_ms": 900},
                 association | {"association_age_ms": 15}]
        path = self.folder / "events.jsonl"
        write_rows(path, [header, *detections, *links])
        ordered = analyze_output(self.folder, "dual-replay")
        write_rows(path, [header, *links, *detections])
        result = analyze_output(self.folder, "dual-replay")
        self.assertEqual(result, ordered)
        self.assertTrue(result["window_complete"])
        self.assertEqual(result["unmatched_associations"], 5)
        self.assertEqual(result["censored_assignments"], 1)
        self.assertEqual(result["stages"]["first_assignment"]["count"], 1)
        self.assertEqual(result["stages"]["detection_to_association"]["mean"], 130)
        self.assertNotIn("feature_to_association", result["stages"])
        self.assertTrue(any("结算时间" in w for w in result["warnings"]))

    def test_dual_pending_limit_evicts_oldest_frame_without_changing_counts(self) -> None:
        write_json(self.folder / "summary.json", {
            "channels": [{"camera_id": i, "valid_source_frames": 1, "inferred": 1, "corrected": 1,
                          "association_events": 2 - i, "detection_fps": 1} for i in (0, 1)],
            "frame_sync": {"max_skew_ms": 0}, "stop_reason": "duration"})
        events = [{"type": "meta", "window_start_ms": 1000, "benchmark_seconds": 1}]
        link = {"type": "association", "camera_id": 0, "frame_id": 1, "timestamp_ms": 1000,
                "local_id": 5, "det_id": 1, "global_id": 3, "association_age_ms": 100}
        events.extend([link, link | {"det_id": 2, "local_id": 6, "global_id": 4},
                       link | {"camera_id": 1, "association_age_ms": 110}])
        for i in (0, 1):
            events.append({"type": "detection", "camera_id": i, "frame_id": 1, "timestamp_ms": 1000,
                           "core": i, "capture_to_detection_ms": 10, "detections": [
                               {"class_id": 0, "det_id": 1, "local_id": 5},
                               {"class_id": 0, "det_id": 2, "local_id": 6}]})
        write_rows(self.folder / "events.jsonl", events)
        full = analyze_output(self.folder, "dual-replay")
        with patch("edgevision.metrics._AssociationTimes._MAX_PENDING", 2):
            limited = analyze_output(self.folder, "dual-replay")
        self.assertEqual(full["unmatched_associations"], 0)
        self.assertEqual(limited["unmatched_associations"], 2)
        self.assertTrue(any("2 条在乱序关联缓存" in w for w in limited["warnings"]))
        self.assertEqual(limited["stages"]["detection_to_association"]["count"], 1)
        self.assertEqual(limited["stages"]["detection_to_association"]["mean"], 100)
        self.assertEqual(limited["stages"]["association_age"], full["stages"]["association_age"])
        self.assertEqual(limited["channels"], full["channels"])
        self.assertTrue(limited["window_complete"])

    def test_dual_integrity_counts_every_association_but_only_in_window_detections(self) -> None:
        channels = [{"camera_id": i, "valid_source_frames": 1, "inferred": 1,
                     "corrected": 1, "detection_fps": 1, "association_events": 1} for i in (0, 1)]
        summary = {"channels": channels, "stop_reason": "duration", "benchmark_seconds": 1,
                   "frame_sync": {"max_skew_ms": 0}, "full_window": True}
        write_json(self.folder / "summary.json", summary)
        events = [{"type": "meta", "window_start_ms": 1000, "benchmark_seconds": 1}]
        for i in (0, 1):
            for n, ts in enumerate((900, 1000, 2000), 1):
                events.append({"type": "detection", "camera_id": i, "frame_id": n, "timestamp_ms": ts,
                               "counted": n == 2, "core": i, "capture_to_detection_ms": 40})
            events.append({"type": "association", "camera_id": i, "timestamp_ms": 900})
        path = self.folder / "events.jsonl"
        write_rows(path, events)
        m = analyze_output(self.folder, "dual-replay")
        self.assertEqual(m["detected_frames"], 2)
        self.assertTrue(m["window_complete"])
        self.assertEqual(m["association_methods"], {})
        write_rows(path, events[:-1])
        m = analyze_output(self.folder, "dual-replay")
        self.assertFalse(m["window_complete"])
        self.assertTrue(any("相机 1 全程关联" in message for message in m["warnings"]))
        del channels[1]["association_events"]
        write_json(self.folder / "summary.json", summary)
        self.assertTrue(analyze_output(self.folder, "dual-replay")["window_complete"])
        events[1]["counted"] = True
        write_rows(path, events)
        with self.assertRaisesRegex(ValueError, "counted"):
            analyze_output(self.folder, "dual-replay")

    def test_model_benchmark_never_becomes_camera_fps(self) -> None:
        write_json(self.folder / "summary.json", {"total_fps": 60, "seconds": 1, "cores": []})
        m = analyze_output(self.folder, "model-bench")
        self.assertEqual(m["model_fps"], 60)
        self.assertIsNone(m["detection_fps"])
        self.assertIsNone(m["capture_fps"])

    def test_legacy_csv_units_and_csv_injection(self) -> None:
        path = self.folder / "camera.csv"
        path.write_text("configuration,rep,valid,detection,output,input_fps\nfoo,1,120,110,120,30\n")
        records = csv_history(path)
        self.assertEqual(records[0]["metrics"]["detection_fps"], 27.5)
        self.assertEqual(records[0]["status"], "historical")
        self.assertEqual(records[0]["source"]["line"], 2)
        records[0]["scenario"] = "=unsafe"
        self.assertIn("'=unsafe", lab.export(records, "csv"))
        self.assertIn("实验报告", lab.export(records, "md"))

    def test_one_pass_exports_enforce_utf8_budget(self) -> None:
        records = [{"run_id": key, "kind": "image", "scenario": "image", "status": "historical",
                    "params": {"输入": "测试"}, "metrics": {"warnings": []}} for key in ("a", "b")]
        for record in records:
            directory = self.runs / record["run_id"]
            directory.mkdir(parents=True)
            write_json(directory / "run.json", record)
        for fmt in ("json", "csv", "md"):
            expected = lab.export(records, fmt)
            size = len(expected.encode("utf-8"))
            self.assertGreater(size, len(expected))
            self.assertEqual(lab.export(iter(records), fmt, max_bytes=size), expected)
            self.assertIn("测试", lab.export_runs(["a", "b"], fmt, self.runs))
            with self.assertRaises(lab.ExportTooLarge):
                lab.export(iter(records), fmt, max_bytes=size - 1)
        self.assertEqual(json.loads(lab.export(iter(records))), records)
        self.assertEqual(json.loads(lab.export(iter(()))), [])
        with self.assertRaises(lab.ExportTooLarge):
            lab.export_runs(["a", "does-not-exist"], "json", self.runs, max_bytes=8)

    def test_regression_limit_includes_the_specified_boundary(self) -> None:
        base = dict(detection_fps=30, detection_coverage=1, detection_p99_ms=9.9)
        head = dict(detection_fps=28.5, detection_coverage=.99, detection_p99_ms=10.89)

        def gate() -> list[str]:
            delta = {"run_id": "b", "comparable": True, "changes": {},
                     "metrics": _changes(base, head, tuple(base))}
            return regressions({"runs": [{"kind": "dual-replay"}], "deltas": [delta]})

        self.assertEqual(gate(), [])
        head.update(detection_fps=28.499999, detection_coverage=.98999999, detection_p99_ms=10.890001)
        self.assertEqual(len(gate()), 3)
        head.update(base)
        base.update(detection_fps=0, detection_p99_ms=0)
        # Percentage change is undefined with a zero baseline.
        self.assertEqual(len(gate()), 2)

    def test_comparison_regression_guard(self) -> None:
        def save(key: str, fps: int, source: str = "a") -> None:
            directory = self.runs / key
            directory.mkdir(parents=True)
            record = {"run_id": key, "status": "completed", "kind": "single-replay",
                      "scenario": "single-replay", "params": {"benchmark_seconds": 3},
                      "origin": "native", "fingerprint": evidence(source),
                      "metrics": {"detection_fps": fps, "window_complete": True, "detection_coverage": 1,
                                  "detection_p99_ms": 20, "clock": "arrival"}}
            write_json(directory / "run.json", record)
        save("a", 60)
        save("b", 50)
        save("c", 60, "different")
        result = lab.compare(["a", "b", "c"], self.runs)
        self.assertTrue(result["deltas"][0]["comparable"])
        self.assertEqual(result["deltas"][0]["metrics"]["detection_fps"]["delta"], -10)
        self.assertFalse(result["deltas"][1]["comparable"])
        self.assertEqual(len(regressions(result)), 2)
        save("d", 60)
        for key, binary, model in (("a", "old", "weights"), ("d", "new", "weights"), ("d", "new", "other")):
            file = self.runs / key / "run.json"
            row = json.loads(file.read_text())
            row["fingerprint"]["assets"].update(model=hashlib.sha256(model.encode()).hexdigest(),
                                                  binary=hashlib.sha256(binary.encode()).hexdigest())
            write_json(file, row)
            if key == "d":
                self.assertEqual(bool(regressions(lab.compare(["a", "d"], self.runs))), model == "other")
        for key in ("a", "d"):
            file = self.runs / key / "run.json"
            row = json.loads(file.read_text())
            row["fingerprint"] = {"inputs": ["not-a-digest"]}
            write_json(file, row)
        self.assertFalse(lab.compare(["a", "d"], self.runs)["deltas"][0]["comparable"])
        with self.assertRaises(ValueError):
            lab.compare(["a", "a"], self.runs)
        with self.assertRaises(ValueError):
            lab.report("../a", self.runs)
        link = self.runs / "link"
        link.symlink_to(self.runs / "a", target_is_directory=True)
        with self.assertRaises(ValueError):
            lab.report("link", self.runs)

    def test_import_stays_read_only(self) -> None:
        log = self.folder / "source.jsonl"
        write_rows(log, [{"type": "summary", "frame_count": 1, "inference_count": 1,
                          "elapsed_ms": 15, "timing": {}}])
        original = log.read_bytes()
        result = lab.import_output(log, "image", runs=self.runs)
        self.assertEqual(log.read_bytes(), original)
        self.assertEqual(result["status"], "historical")
        self.assertIsNone(lab.report(result["run_id"], self.runs)["output"])


if __name__ == "__main__":
    unittest.main()
