"""Offline contract checks for per-interval timing, counts and sample provenance."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from edgevision.intervals import intervals


class IntervalTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "test" / "output"
        self.output.mkdir(parents=True)
        self.events = self.output / "events.jsonl"
        self.samples = self.output / "samples.jsonl"
        self.data = {"kind": "dual-replay", "status": "completed", "origin": "native",
                     "run_id": "test", "post_run_verified": True, "exit_code": 0,
                     "params": {"warmup_seconds": 1, "benchmark_seconds": 5},
                     "metrics": {"detected_frames": 3, "window_seconds": 5, "window_complete": True,
                                 "clock": "source_timestamp", "channels": [{"detected_frames": 2},
                                                                          {"detected_frames": 1}]}}
        self.rows = [{"type": "meta", "window_start_ms": 2000, **self.data["params"]},
                     *[{"type": "detection", "camera_id": camera, "timestamp_ms": ts,
                        "capture_to_detection_ms": delay, "counted": 2000 <= ts < 7000}
                       for camera, ts, delay in [(0, 1999, 10), (0, 2000, 21), (1, 4000, 7),
                                                  (0, 3999, 18), (1, 7000, 5)]]]
        self.save()

    def save(self, *, samples: bool = True) -> None:
        self.events.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        self.data["prediction_sha256"] = {"events.jsonl": hashlib.sha256(self.events.read_bytes()).hexdigest()}
        if samples:
            items = [{"timestamp_ns": ts * 1_000_000,
                      "values": {"RSS MiB": rss, "NPU 2 %": load, "soc-thermal mC": 41250}}
                     for ts, rss, load in [(1999, 999, 70), (2000, 42, 20), (3999, 44, 30), (4000, 40, 10)]]
            self.samples.write_text("".join(json.dumps(r) + "\n" for r in items))
            self.data["samples_sha256"] = hashlib.sha256(self.samples.read_bytes()).hexdigest()
        else:
            self.data.pop("samples_sha256", None)
        (self.output.parent / "run.json").write_text(json.dumps(self.data))

    def test_dual_partitions_by_source_not_event_order(self) -> None:
        items = intervals("test", self.root, seconds=2)["intervals"]
        self.assertEqual([i["seconds"] for i in items], [2, 2, 1])
        self.assertEqual([i["detections_by_channel"] for i in items], [[2, 0], [0, 1], [0, 0]])
        self.assertEqual([i["detection_fps"] for i in items], [1., .5, 0.])
        self.assertEqual(items[0]["latency_ms"]["p99"], 21)
        self.assertEqual(items[2]["latency_ms"], {})
        self.assertEqual(items[0]["resources"]["rss_peak_mib"], 44)
        self.assertEqual(items[0]["resources"]["npu2_percent"], 25)
        self.assertEqual(items[1]["resources"]["temperature_peak_c"], 41.25)
        self.assertNotIn("temperature_peak_c", items[2]["resources"])

    def test_single_arrival_includes_late_result_and_unsealed_resources_are_omitted(self) -> None:
        self.data["kind"] = "single-camera"
        self.data["metrics"].update(clock="arrival", detected_frames=2)
        self.rows = [{"type": "camera_live", **self.data["params"]},
                     {"type": "detection", "arrival_ms": 2000, "completed_ms": 2030},
                     {"type": "frame", "arrival_ms": 2000},
                     {"type": "late_detection", "arrival_ms": 6999, "completed_ms": 7019},
                     {"type": "summary", "capture_origin_ms": 1000}]
        self.save(samples=False)
        items = intervals("test", self.root, seconds=4)["intervals"]
        self.assertEqual(items[0]["latency_ms"]["p99"], 30)
        self.assertEqual(items[1]["latency_ms"]["p99"], 20)
        self.assertIsNone(items[0]["resources"])

    def test_reject_tampering_and_wrong_clocks(self) -> None:
        for path in (self.samples, self.events):
            self.save()
            with path.open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "摘要"):
                intervals("test", self.root)
        self.rows[1]["counted"] = True
        self.save()
        with self.assertRaisesRegex(ValueError, "源时间"):
            intervals("test", self.root)
        self.rows[1]["counted"] = False
        self.data["metrics"]["detected_frames"] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, "检测数"):
            intervals("test", self.root)

    def test_only_complete_and_bounded_windows(self) -> None:
        for seconds in (0, True, -1, 1.5):
            with self.assertRaises(ValueError):
                intervals("test", self.root, seconds=seconds)
        self.data["metrics"]["window_complete"] = False
        self.save()
        with self.assertRaises(ValueError):
            intervals("test", self.root)
