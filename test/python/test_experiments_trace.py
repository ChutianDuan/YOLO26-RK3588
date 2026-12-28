"""Protocol fixtures for the native trace reader. No camera or NPU required."""

from pathlib import Path
import json
import tempfile
import unittest

from edgevision import ROOT
from edgevision.traces import analyze_trace, HEADER, RECORD, KINDS


class TraceContract(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.trace = self.folder / "trace.bin"
        self.stages = ["Thread", "Capture", "Valid", "Detection", "Snapshot", "Output",
                       "Packet queue", "Packet pool", "Pool capacity", "Core mask",
                       "Worker task", "NPU run", "Correction", "Worker wait"]
        self.events = [[], []]
        self.header = HEADER.pack(b"Y26TRACE", 1, 48, 0x01020304, 1)

    def event(self, lane: int, time: float, stage: str, kind: str = "instant", *,
              frame: int = 1, span: int = 0, value: int = 0, resource: int = 0) -> None:
        row = RECORD.pack(int(1e9 + time * 1e6), frame, span, value, 1000 + lane, resource,
                          len(self.events[lane]) + 1, KINDS.index(kind), self.stages.index(stage))
        self.events[lane].append(row)

    def write_trace(self, **kwargs: object) -> None:
        # Simulate collection of entire producer rings, not chronological record order.
        self.trace.write_bytes(self.header + b"".join(self.events[0] + self.events[1]))
        config = {"status": "completed", "lanes": ["camera", "worker"], "stages": self.stages,
                  "producers": [{"attempted": len(e), "lost": 0} for e in self.events]} | kwargs
        (self.folder / "config.json").write_text(json.dumps(config))

    def add_records(self) -> None:
        self.event(0, 0, "Thread", frame=0)
        self.event(1, 0.005, "Thread", frame=0, value=1)
        self.event(0, 0.01, "Pool capacity", "counter", frame=0, value=1, resource=7)
        self.event(0, 0.02, "Core mask", frame=0, value=4, resource=1)
        self.event(1, 0.03, "Worker wait", "begin", frame=0, span=1)
        self.event(0, 1, "Capture", value=4)
        self.event(0, 2, "Valid", value=4)
        self.event(0, 3, "Packet pool", "acquire", span=11)
        self.event(0, 4, "Packet queue", "enter")
        self.event(1, 5, "Packet queue", "leave")
        self.event(1, 6, "Worker wait", "end", frame=0, span=1)
        self.event(1, 7, "Worker task", "begin", span=2)
        self.event(1, 8, "Packet pool", "release", span=11)
        self.event(1, 9, "NPU run", "begin", span=3)
        self.event(0, 10, "Snapshot", value=0)
        self.event(0, 11, "Output")
        self.event(1, 15, "NPU run", "end", span=3)
        self.event(1, 16, "Detection")
        self.event(1, 17, "Worker task", "end", span=2)
        self.event(0, 18, "Correction")
        self.event(0, 19, "Capture", frame=2, value=5)
        self.event(0, 20, "Valid", frame=2, value=5)
        self.event(0, 21, "Detection", "drop", frame=2, value=5)
        self.event(0, 22, "Snapshot", frame=2, value=1)
        self.event(0, 23, "Output", frame=2)

    def test_thread_handoffs_leases_and_prediction(self) -> None:
        self.add_records()
        self.write_trace()
        data = analyze_trace(self.folder)
        self.assertEqual(data["diagnostics"], [])
        self.assertEqual(data["lost"], 0)
        self.assertEqual(data["counts"], {"capture": 2, "output": 2, "prediction": 1,
                                          "correction": 1, "detection": 1})
        self.assertEqual(data["dropped"], {"Detection: rate limit": 1})
        self.assertEqual(data["threads"][1]["core_mask"], 4)
        self.assertEqual(data["threads"][1]["tasks"], 1)
        self.assertEqual(data["queues"]["Packet queue"]["peak"], 1)
        self.assertEqual(data["pools"]["Packet pool"]["depth"], 0)
        self.assertEqual(data["latency"]["detection"]["p99"], 15)
        self.assertEqual(data["stages"]["Packet pool"]["mean"], 5)
        self.assertEqual(data["stages"]["NPU run"]["mean"], 6)
        self.assertEqual(data["frames"][0]["output_ms"], 10)
        self.assertEqual(data["frames"][0]["terminal_ms"], 17)
        self.assertEqual(data["unsettled"], 0)
        self.assertIsNone(data["frames"][0]["snapshot_id"])
        self.assertEqual(data["frames"][1]["snapshot_id"], 1)
        self.assertEqual(analyze_trace(self.folder, 2, limit=1)["frames"], data["frames"][1:])

    def test_streaming_index_preserves_frames_and_totals(self) -> None:
        from edgevision.workbench import _TraceIndex

        self.add_records()
        self.write_trace()
        index = _TraceIndex(("fixture",))
        self.addCleanup(index.close)
        index.summary = analyze_trace(self.folder, emit=index.append)
        self.assertEqual(index.summary["frames"], [])
        for fid in (2, 1, 9, 2):
            with self.subTest(frame=fid):
                page = index.page(fid)
                nav = page.pop("navigation")
                self.assertEqual(page, analyze_trace(self.folder, fid))
                self.assertEqual(nav["previous"], {1: None, 2: 1, 9: 2}[fid])
                self.assertEqual(nav["next"], 2 if fid == 1 else None)
                self.assertEqual(nav["first"], 1)
                self.assertEqual(nav["last"], 2)
                self.assertEqual(nav["drop_frames"], 1)
                self.assertEqual(nav["next_drop"], 2)
                self.assertEqual(nav["slowest"], {"frame_id": 1, "detection_ms": 15})
        with self.assertRaisesRegex(ValueError, "重复"):
            index.append({"frame_id": 1})

    def test_streaming_index_flushes_settled_clocks_before_eof(self) -> None:
        self.event(0, 0, "Thread", frame=0)
        for fid in range(1, 1031):
            self.event(0, fid, "Capture", frame=fid)
            self.event(0, fid + .25, "Valid", frame=fid)
            self.event(0, fid + .5, "Packet queue", "drop", frame=fid, value=3)
        self.write_trace()
        frames = []
        summary = analyze_trace(self.folder, emit=frames.append)
        self.assertEqual(summary["captured"], 1030)
        self.assertFalse(summary["diagnostics"])
        self.assertEqual([f["frame_id"] for f in frames], list(range(1, 1031)))
        self.assertTrue(all(f["terminal_ms"] == .5 for f in frames))

    def test_selection_follows_capture_time_not_completion_time(self) -> None:
        self.add_records()
        self.write_trace(benchmark={"warmup": 0, "seconds": .005})
        data = analyze_trace(self.folder)
        self.assertEqual(data["counts"], {"capture": 1, "output": 1, "detection": 1, "correction": 1})
        self.assertEqual(data["dropped"], {})

    def test_camera_dequeue_precedes_capture_and_window_starts_on_first_valid(self) -> None:
        self.stages.extend(["Dqbuf", "Buffer search", "Rejected capture"])
        # A failed attempt has no frame ID. The next DQBUF succeeds but its MJPEG is corrupt.
        self.event(0, 0, "Dqbuf", "begin", frame=0, span=1)
        self.event(0, 1, "Dqbuf", "end", frame=0, span=1, value=11)
        for fid in range(1, 5):
            t = fid * 10
            self.event(0, t - 2, "Dqbuf", "begin", frame=0, span=10*fid)
            self.event(0, t - 2 + fid*.25, "Dqbuf", "end", frame=fid, span=10*fid)
            self.event(0, t, "Capture", frame=fid)
            if fid == 1:
                self.event(0, t + .1, "Rejected capture", "drop", frame=fid, value=1)
                continue
            self.event(0, t + .1, "Buffer search", "begin", frame=fid, span=10*fid+1)
            self.event(0, t + .2, "Buffer search", "end", frame=fid, span=10*fid+1)
            self.event(0, t + .3, "Valid", frame=fid)
            self.event(0, t + .4, "Packet queue", "drop", frame=fid, value=3)
        for warmup, valid_fid in [(0, 2), (.01, 3)]:
            with self.subTest(warmup=warmup):
                self.write_trace(benchmark={"warmup": warmup, "seconds": .01})
                frames = []
                data = analyze_trace(self.folder, emit=frames.append)
                self.assertFalse(data["diagnostics"])
                self.assertEqual(data["stages"]["Dqbuf"]["count"], 1)
                self.assertEqual(data["stages"]["Dqbuf"]["mean"], valid_fid*.25)
                self.assertEqual(data["stages"]["Buffer search"]["count"], 1)
                self.assertEqual(len(frames), 4)
                for fid, row in enumerate(frames, 1):
                    attempts = [s for s in row["spans"] if s["stage"] == "Dqbuf"]
                    self.assertEqual(attempts, [{"stage": "Dqbuf", "tid": 1000, "resource": 0,
                                                 "start_ms": -2, "duration_ms": fid*.25}])
                self.assertEqual(analyze_trace(self.folder, limit=0)["stages"], data["stages"])

    def test_dequeue_without_capture_never_attaches_to_a_different_frame(self) -> None:
        self.stages.append("Dqbuf")
        self.event(0, 0, "Dqbuf", "begin", frame=0, span=1)
        self.event(0, 1, "Dqbuf", "end", frame=1, span=1)
        self.event(0, 2, "Capture", frame=2)
        self.event(0, 3, "Valid", frame=2)
        self.event(0, 4, "Packet queue", "drop", frame=2, value=3)
        self.write_trace()
        data = analyze_trace(self.folder)
        self.assertIn("Dqbuf", " ".join(data["diagnostics"]))
        self.assertFalse(data["frames"][0]["spans"])
        self.assertNotIn("Dqbuf", data["stages"])

    def test_loss_overlapping_lease_and_truncated_tail(self) -> None:
        self.add_records()
        self.event(0, 30, "Packet pool", "acquire", span=55)
        self.event(0, 31, "Packet pool", "acquire", span=56)
        self.write_trace(producers=[{"attempted": 2, "lost": 1}])
        self.trace.write_bytes(self.trace.read_bytes() + b"!" * 5)
        result = analyze_trace(self.folder)
        problems = " ".join(result["diagnostics"])
        for error in ("overlapping lease", "truncated", "lost trace", "footer", "open intervals"):
            self.assertIn(error, problems)
        self.assertEqual(result["lost"], 1)

    def test_unsettled_correction_and_missing_stream(self) -> None:
        self.stages.append("Stream submit")
        self.event(0, 0, "Capture")
        self.event(0, 1, "Valid")
        self.event(0, 2, "Detection")
        self.event(0, 3, "Output")
        self.event(0, 4, "Capture", frame=2)
        self.event(0, 5, "Valid", frame=2)
        self.event(0, 6, "Detection", "drop", frame=2, value=5)
        self.event(0, 7, "Stream submit", frame=2, value=1)
        self.event(0, 8, "Output", frame=2)
        self.write_trace()
        result = analyze_trace(self.folder)
        self.assertEqual(result["unsettled"], 2)
        self.assertIn("terminal outcome", result["diagnostics"][0])

    def test_old_inflight_clock_survives_newer_pool_drops(self) -> None:
        self.stages.append("Decode")
        self.event(0, 0, "Capture")
        self.event(0, .1, "Valid")
        self.event(0, .2, "Output")
        for i in range(2, 1211):
            self.event(0, i, "Capture", frame=i)
            self.event(0, i+.1, "Valid", frame=i)
            self.event(0, i+.2, "Decode", "drop", frame=i, value=3)
        self.event(1, 1211, "Detection")
        self.event(1, 1212, "Correction")
        self.write_trace()
        data = analyze_trace(self.folder, frame_id=1)
        self.assertEqual(data["diagnostics"], [])
        self.assertEqual(data["unsettled"], 0)
        self.assertEqual(data["counts"]["capture"], 1210)
        self.assertEqual(data["dropped"]["Decode: pool exhausted"], 1209)
        self.assertEqual(data["frames"][0]["terminal_ms"], 1212)

    def test_header_validation(self) -> None:
        self.write_trace()
        self.trace.write_bytes(self.header[:-2])
        with self.assertRaisesRegex(ValueError, "unsupported"):
            analyze_trace(self.folder)
        with self.assertRaisesRegex(ValueError, "invalid frame"):
            analyze_trace(self.folder, -1)

    def test_optional_legacy_fixture_matches_saved_report(self) -> None:
        archived = ROOT / "test/fixtures/trace"
        if not (archived / "trace.bin").exists():
            self.skipTest("board-local trace archive not present")
        saved = json.loads((archived / "summary.json").read_text())
        observed = analyze_trace(archived)
        self.assertEqual(observed["records"], saved["trace_records"])
        self.assertEqual(observed["counts"]["capture"], saved["valid"])
        for name in ("detection", "output"):
            self.assertEqual(observed["counts"][name], saved[name])
            for q in ("p50", "p95", "p99"):
                self.assertAlmostEqual(observed["latency"][name][q], saved[name + "_ms"][q], places=6)


if __name__ == "__main__":
    unittest.main()
