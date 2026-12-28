"""Small native log contracts. Fixtures exercise accounting only."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from edgevision.metrics import analyze_output
from edgevision.traces import _change, _gauge


class MultiVideoLog(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.summary = {"elapsed_ms": 1000, "inference_count": 4, "channels": []}
        self.logs = []
        for i in (0, 1):
            (self.folder / f"stream_{i}").mkdir()
            self.summary["channels"].append({
                "channel_id": i, "grabbed": 5, "inference_count": 2, "accepted_results": 2,
                "output_frames": 2, "repeated_frames": 1, "detection_fps": 2, "output_fps": 2, "timing": {},
            })
            # Output can reuse a drawing, skip ticks and precede the last completed detection.
            self.logs.append([
                {"type": "multi_video", "channel_id": i, "channels": 2},
                {"type": "detection", "channel_id": i, "source_frame_index": 0,
                 "accepted": True, "source_to_result_ms": 5},
                {"type": "frame", "channel_id": i, "output_index": 0, "source_frame_index": 0, "duplicate": False},
                {"type": "frame", "channel_id": i, "output_index": 2, "source_frame_index": 0, "duplicate": True},
                {"type": "detection", "channel_id": i, "source_frame_index": 4,
                 "accepted": True, "source_to_result_ms": 8 + i},
                {"type": "output_end", "channel_id": i, "output_frames": 2},
            ])

    def analyze(self) -> dict:
        (self.folder / "summary.json").write_text(json.dumps(self.summary))
        for i, records in enumerate(self.logs):
            path = self.folder / f"stream_{i}/results.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in records))
        return analyze_output(self.folder, "multi-video")

    def test_skipped_ticks_repeated_source_and_legacy_events(self) -> None:
        for legacy in (False, True):
            if legacy:
                for row in self.logs[0][1:-1]:
                    for field in ("channel_id", "accepted", "source_frame_index", "output_index", "duplicate"):
                        row.pop(field, None)
            result = self.analyze()
            self.assertTrue(result["window_complete"], result["warnings"])
            self.assertEqual(result["corrected_frames"], 4)
            self.assertEqual(result["unique_output_frames"], 2)
            self.assertEqual(result["unique_output_fps"], 2)
            self.assertEqual(result["output_fps"], 4)
            self.assertEqual(result["detection_p99_ms"], 9)

    def test_corrupt_stream_does_not_pollute_peer_or_aggregate(self) -> None:
        for index, update in ((0, {"channels": 1}), (1, {"channel_id": 1}), (2, {"channel_id": False}),
                              (3, {"output_index": 0}), (4, {"source_frame_index": 0}),
                              (4, {"source_frame_index": 5}), (4, {"accepted": False}),
                              (3, {"source_frame_index": 1}), (3, {"source_frame_index": -1}),
                              (1, {"accepted": 1}), (3, {"duplicate": False}), (5, {"output_frames": 3})):
            with self.subTest(index=index, update=update):
                old = self.logs[0][index]
                self.logs[0][index] = old | update
                result = self.analyze()
                self.logs[0][index] = old
                self.assertFalse(result["window_complete"])
                self.assertIn("通道 0", result["warnings"][0])
                self.assertIsNone(result["detection_p99_ms"])
                first, second = result["channels"]
                self.assertIsNone(first["detection_p99_ms"])
                self.assertEqual(second["detection_p99_ms"], 9)

    def test_confirmed_output_slots_and_real_decode_samples(self) -> None:
        self.summary.update(decode_timing_policy="post_start_reads_including_drops_v1", stop_reason="duration")
        for channel in self.summary["channels"]:
            channel.update(output_ticks_skipped=3, decoded=4, decode_late_dropped=1,
                           pool_dropped=0, timing={"decode": {"count": 4}})
        valid = self.analyze()
        self.assertTrue(valid["window_complete"], valid["warnings"])
        for update in ({"output_ticks_skipped": 2}, {"decoded": 5}, {"timing": {"decode": {"count": 5}}}):
            with self.subTest(update=update):
                old = self.summary["channels"][0]
                self.summary["channels"][0] = old | update
                self.assertFalse(self.analyze()["window_complete"])
                self.summary["channels"][0] = old
        for update in ({"output_index": 5}, {"duplicate": False, "source_frame_index": 3}):
            with self.subTest(update=update):
                old = self.logs[0][3]
                self.logs[0][3] = old | update
                self.assertFalse(self.analyze()["window_complete"])
                self.logs[0][3] = old

    def test_inference_total_must_match_channel_counts(self) -> None:
        self.summary["inference_count"] = 5
        result = self.analyze()
        self.assertFalse(result["window_complete"])
        self.assertIsNone(result["detection_p99_ms"])
        self.assertEqual([c["detection_p99_ms"] for c in result["channels"]], [8, 9])

    def test_legacy_overflow_is_not_an_observed_latency(self) -> None:
        self.summary["channels"][0]["timing"]["infer"] = {
            "count": 2, "mean_ms": 4010, "max_ms": 8000, "overflow_bin_ms": 4096,
            "p50_ms": 20, "p95_ms": 4096, "p99_ms": 4096,
        }
        stage = self.analyze()["channels"][0]["stages"]["infer"]
        self.assertIsNone(stage["p95"])
        self.assertIsNone(stage["p99"])
        self.assertEqual((stage["p50"], stage["mean"], stage["max"]), (20, 4010, 8000))


class TraceGauge(unittest.TestCase):
    def test_alternating_occupancy_keeps_both_states_and_endpoints(self) -> None:
        gauge = _gauge()
        for i in range(4096):
            at = float(i) if i % 2 == 0 else i - .999
            _change(gauge, at, 1 if i % 2 == 0 else -1)
            series = gauge["series"]
            self.assertLessEqual(len(series), 256)
            self.assertEqual(series[0], [0., 1])
            self.assertEqual(series[-1], [at, gauge["depth"]])
            if i < 256:
                self.assertEqual(len(series), i + 1)
        self.assertEqual(gauge["depth"], 0)
        self.assertEqual(gauge["peak"], 1)
        self.assertGreater(sum(d == 0 for _, d in series), 32)
        self.assertGreater(sum(d == 1 for _, d in series), 32)
        self.assertEqual(series, sorted(series))

    def test_unique_peak_survives_multiple_reductions(self) -> None:
        gauge = _gauge()
        events = [1, -1] * 13 + [1, 1, 1, -1, -1, -1] + [1, -1] * 1024
        for index, delta in enumerate(events):
            _change(gauge, index, delta)
        self.assertEqual(gauge["peak"], 3)
        self.assertIn([28, 3], gauge["series"])
        self.assertEqual(gauge["total"], len(events))


if __name__ == "__main__":
    unittest.main()
