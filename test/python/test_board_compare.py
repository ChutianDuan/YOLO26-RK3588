"""Small schema fixtures only. No devices or archived experiment folders required."""
from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test.tools import board_compare as board


class BoardCompareTests(unittest.TestCase):
    def test_overlap_uses_sequence_multisets_and_separates_stabilization(self) -> None:
        a = board.Observations(("fixture",))
        b = board.Observations(("fixture",))
        first = {"bbox": [1, 2, 3, 4], "score": .75, "class_id": 0, "track_id": 3}
        second = {"det_xyxy": [1, 2, 3, 4], "score": .5, "class_id": 2, "global_id": 7}
        roi = [0, 0, 32, 32]
        a.add(0, 4, [first, second], True, roi)
        b.add(0, 4, [dict(second, global_id=1), dict(first, track_id=9)], True, roi)
        a.add(0, 5, [first], False, roi)
        b.add(0, 5, [dict(first, score=.75000001)], True, [1, 0, 32, 32])
        a.add(0, 6, [first, first], True)
        b.add(0, 6, [first], True)
        a.add(0, 7, [], True)
        b.add(0, 8, [], True)
        summary = board.overlap(a, b)[0]
        self.assertEqual((summary["common"], summary["identical"], summary["different"]), (3, 1, 2))
        self.assertEqual((summary["window_common"], summary["window_identical"]), (2, 1))
        self.assertEqual((summary["before_only"], summary["after_only"]), (1, 1))
        self.assertEqual(summary["first_difference_sequence"], 5)
        self.assertEqual(summary["roi"]["same_and_identical"], 1)
        self.assertEqual(summary["roi"]["changed_and_different"], 1)
        with self.assertRaises(ValueError):
            a.add(0, 7, [], True)
        with self.assertRaises(ValueError):
            board.overlap(a, board.Observations(("different",)))

    def test_legacy_rates_do_not_move_whole_run_counts_into_window(self) -> None:
        raw = {"inferred": 90, "detection_fps": 18, "valid_source_frames": 100,
               "preview_frames": 1, "predicted_frames": 0}
        for window in (0, 5):
            result = board._dual_rates(raw, {}, window)
            self.assertEqual(result["capture_fps"], 20)
            self.assertEqual(result["prediction_fps"], 0)
            self.assertIsNone(result["output_fps"])
        raw.update(inferred=0, detection_fps=0)
        self.assertIsNone(board._dual_rates(raw, {}, 0)["capture_fps"])

    def test_dual_log_clocks_old_and_new_without_private_names(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            meta = {"type": "meta", "schedule": "shared", "reid": True, "coordinates": "original_xyxy",
                    "window_start_ms": 1000, "benchmark_seconds": 1,
                    "sources": [{"source": "paced_replay", "input": "/secret/source.mov"}] * 2}
            summary = {"status": "completed", "stop_reason": "duration", "channels": [
                {"camera_id": cam, "valid_source_frames": 1, "inferred": 1, "corrected": 1,
                 "detection_fps": 1, "preview_frames": 0, "predicted_frames": 0} for cam in (0, 1)]}
            (folder / "summary.json").write_text(json.dumps(summary))
            (folder / "samples.jsonl").write_text("")
            box = {"det_id": 0, "class_id": 0, "local_id": 1, "det_xyxy": [1, 2, 5, 8], "score": .9}
            frames = [{"type": "detection", "camera_id": cam, "source_sequence": 5, "frame_id": 1,
                       "timestamp_ms": 1010, "counted": True, "core": cam, "detections": [box],
                       "capture_to_detection_ms": 20 + cam, "reorder_ms": 3, "track_ms": 2} for cam in (0, 1)]
            assignment = {"type": "association", "camera_id": 0, "frame_id": 1, "timestamp_ms": 1010,
                          "source_sequence": 5, "association_age_ms": 100, "global_id": 8, **box}
            for newer in (False, True):
                if newer:
                    assignment.update(method="new", completed_ms=1075)
                    meta.update(association_batch_ms=100, association_max_wait_ms=500,
                                association_settlement="both_trackers_advanced_and_crops_released_or_timeout")
                raw = "".join(json.dumps(row) + "\n" for row in (meta, *frames, assignment))
                (folder / "events.jsonl").write_text(raw)
                report, _ = board._dual(folder)
                self.assertNotIn("secret", json.dumps(report))
                self.assertEqual(report["channels"][1]["source_to_track_ms"]["p99"], 26)
                times = report["association_window_ms"]
                self.assertEqual(times["first_assignment"]["p50"], 100)
                self.assertEqual(times["detection_to_first_assignment"]["p50"], 80)
                if newer:
                    self.assertEqual(times["feature_to_association"]["p50"], 35)
                    self.assertEqual(report["association_policy"]["association_batch_ms"], 100)
                else:
                    self.assertIsNone(times["feature_to_association"])
                    self.assertIsNone(report["association_policy"])
                self.assertEqual((folder / "events.jsonl").read_text(), raw)

    def test_median_and_delta_are_per_round_with_no_missing_value_substitution(self) -> None:
        def run(n: int) -> dict:
            return {"detection_fps": n, "channels": [{"detection_ms": {"p99": n}}] * 2,
                    "resources": {}, "association_window_ms": {}, "web_output_fps": None if n == 1 else 8}

        group = board._aggregate([run(1), run(90), run(2)])
        self.assertEqual(group["detection_fps"], 2)
        self.assertIsNone(group["web_output_fps"])
        delta = board._aggregate([group, run(5)], difference=True)
        self.assertEqual(delta["channels"][0]["detection_ms"]["p99"], 3)
        with self.assertRaises(ValueError):
            board._aggregate([run(1), run(2)])
        with self.assertRaises(ValueError):
            board._base({"window_complete": False, "native_status": "partial"}, {})

    def test_cli_writes_a_new_report_only(self) -> None:
        data = {k: {} for k in ("median", "before", "after", "method", "overlap", "web_overlap")}
        with tempfile.TemporaryDirectory() as name, patch.object(board, "compare", return_value=data) as fn:
            output = Path(name) / "summary.json"
            markdown = Path(name) / "summary.md"
            args = ["before", "after", "--output", str(output), "--markdown", str(markdown)]
            with redirect_stderr(io.StringIO()):
                self.assertEqual(board.main(args[:-1] + [str(output)]), 2)
            self.assertEqual(board.main(args), 0)
            self.assertEqual(json.loads(output.read_text()), data)
            self.assertIn("统计口径", markdown.read_text())
            with redirect_stderr(io.StringIO()):
                self.assertEqual(board.main(args), 2)
            fn.assert_called_once()
