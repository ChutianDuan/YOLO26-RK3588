#!/usr/bin/env python3
"""Synthetic format tests, and optional production-entrypoint replay checks."""

import json
import csv
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test/tools/trace"))
from analyze import HEADER, RECORD, reconstruct, export
from kernel import merge
from benchmark import FIXTURE, fixture
from verify import verify_export


def synthetic():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        names = [
            "Thread",
            "Capture",
            "Valid",
            "Output",
            "Detection",
            "Correction",
            "Surface pool",
            "Inference queue",
            "Pool capacity",
        ]
        events = [
            (0, 0, 0, 0),
            (1, 1, 0, 0),
            (2, 1, 0, 0),
            (8, 0, 10, 1),
            (6, 1, 6, 0),
            (7, 1, 3, 0),
            (3, 1, 0, 0),
            (7, 1, 4, 0),
            (6, 1, 7, 0),
            (4, 1, 0, 0),
            (5, 1, 0, 0),
        ]
        raw = bytearray(HEADER.pack(b"Y26TRACE", 1, 48, 0x01020304, 1))
        for i, (s, f, k, v) in enumerate(events, 1):
            raw.extend(
                RECORD.pack(i * 1000, f, 5 if k == 7 else i, v, 22, 6 if s == 8 else 0, i, k, s)
            )
        (root / "trace.bin").write_bytes(raw)
        (root / "config.json").write_text(
            json.dumps(
                dict(
                    stages=names,
                    lanes=["Main"],
                    status="completed",
                    producers=[dict(attempted=len(events), lost=0)],
                )
            )
        )
        cfg, d = reconstruct(root)
        assert not d["diagnostics"], d["diagnostics"]
        assert (
            d["frames"][0]["terminal"] == 10
            and d["frames"][0]["output"] < d["frames"][0]["detection"]
        )
        assert sorted(s[1] - s[0] for s in d["spans"]) == [2, 4]
        cfg["arguments"] = {"--warmup-seconds": "0", "--benchmark-seconds": "60"}
        (root / "config.json").write_text(json.dumps(cfg))
        assert export(root)["detection_fps"] == 1 / 60
        assert len(json.loads((root / "trace.json").read_text())["traceEvents"]) > 5
        (root / "trace.bin").write_bytes(raw[:-5])
        (root / "samples.jsonl").write_text(
            '{"timestamp_ns":2000,"values":{"cpu %":25}}\n{"timestamp_ns":'
        )
        partial = reconstruct(root)[1]
        assert len(partial["samples"]) == 1 and any(
            "resource sampling incomplete" in d for d in partial["diagnostics"]
        )


def fixture_resume():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        image = root / "frame.jpg"
        image.write_bytes(b"fixture test")
        source = root / "original.jsonl"
        source.write_text('{"type":"mjpeg_fixture"}\n{"file":"frame.jpg"}\n')
        manifest = fixture(root, source, 3)
        assert fixture(root, source, 2) == manifest
        prepared = root / "prepared"
        result = subprocess.run([sys.executable, "-B", ROOT / "test/tools/trace/benchmark.py", prepared,
                                 "--prepare-only", "--fixture", source, "--groups", "E10", "--modes", "paced",
                                 "--warmup", "1", "--soak-seconds", "3", "--seconds", "3"],
                                check=True, text=True, capture_output=True)
        extended = Path(result.stdout.strip())
        assert extended == prepared / "input/manifest.jsonl" and not (prepared / "comparison.json").exists()
        items = [json.loads(line) for line in extended.read_text().splitlines()]
        assert items[0]["negotiated_fps"] == 30
        assert len(items) == 181 and items[-1]["sequence"] == 179
        assert abs(items[-1]["timestamp_ms"] - 179 * 1000 / 30) < 0.001
        image.write_bytes(b"modified")
        try:
            fixture(root, source, 3)
        except ValueError as e:
            assert "JPEG" in str(e)
        else:
            raise AssertionError("resume accepted changed JPEG content")
        image.write_bytes(b"fixture test")
        manifest.write_bytes(manifest.read_bytes()[:-1])
        try:
            fixture(root, source, 3)
        except ValueError as e:
            assert "manifest" in str(e)
        else:
            raise AssertionError("resume accepted truncated replay manifest")


def integration(binary, fault):
    source = FIXTURE
    if not source.exists():
        print("Missing real traffic fixture:", source)
        sys.exit(77)
    with tempfile.TemporaryDirectory() as td, socket.socket(
        socket.AF_INET, socket.SOCK_DGRAM
    ) as receiver:
        receiver.bind(("127.0.0.1", 0))
        root = Path(td)
        lines = source.read_text().splitlines()[:91]
        for name in dict.fromkeys(row["file"] for row in map(json.loads, lines[1:])):
            if Path(name).name != name or Path(name).suffix.lower() not in {".jpg", ".jpeg"}:
                raise ValueError("expected a JPEG filename in the traffic fixture")
            (root / name).symlink_to((source.parent / name).resolve(strict=True))
        manifest = root / "manifest.jsonl"
        manifest.write_text("\n".join(lines) + "\n")
        fixed = [
            "--replay",
            str(manifest),
            "--preview",
            "off",
            "--stabilize",
            "off",
            "--config",
            str(ROOT / "yolo_run/config/camera_coco640.yaml"),
            "--model",
            str(ROOT / "yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn"),
        ]
        outputs = {}
        for name, exe, opts in [
            ("normal", binary, []),
            ("copy", binary, ["--cpu-copy", "on"]),
            ("reorder", fault, ["--test-infer-delay-ms", "100", "--test-reorder", "on"]),
            (
                "ordered",
                fault,
                ["--test-infer-delay-ms", "100", "--test-reorder", "on", "--ordered-results", "on"],
            ),
            (
                "encoder_error",
                fault,
                [
                    "--stream",
                    "on",
                    "--stream-port",
                    str(receiver.getsockname()[1]),
                    "--test-fail-encode-after",
                    "2",
                ],
            ),
            ("overflow", binary, ["--trace-capacity", "2"]),
        ]:
            path = root / name
            business = root / (name + ".jsonl")
            result = subprocess.run(
                [str(exe), *fixed, *opts, "--trace-dir", str(path), "--output", str(business)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert result.returncode == 0, result.stderr[-1000:]
            cfg, d = reconstruct(path)
            stats = cfg["pipeline"]
            if name == "overflow":
                assert d["lost"] > 0 and d["diagnostics"]
                continue
            assert not d["diagnostics"], d["diagnostics"]
            assert len(d["frames"]) == 90 and all(f["terminal"] is not None for f in d["frames"])
            assert sum(f["detection"] is not None for f in d["frames"]) == stats["inference_count"]
            assert sum(f["output"] is not None for f in d["frames"]) == stats["frame_count"]
            if name == "encoder_error":
                assert stats["stream"]["status"] == "error"
                failed = [f for f in d["frames"] if "Encoded" in f["failed"] and f["stream"]]
                assert any(f["encoded"] is None and f["terminal"] is not None for f in failed)
            if name == "ordered":
                assert (
                    stats["late_results_dropped"] == 0
                    and stats["accepted_results"] == stats["inference_count"]
                )
            if name == "reorder":
                assert stats["late_results_dropped"] > 0
                export(path)
                assert verify_export(path, business) == 90
            outputs[name] = {
                r["sequence"]: r["detections"]
                for r in map(json.loads, business.read_text().splitlines())
                if r["type"] == "detection"
            }
        common = outputs["normal"].keys() & outputs["copy"].keys()
        assert len(common) >= 60 and all(outputs["normal"][i] == outputs["copy"][i] for i in common)
        print("CPU copy / DMA identical detections on", len(common), "common source frames")


def trace_disabled_export():
    with tempfile.TemporaryDirectory() as td:
        run = Path(td)
        # Frame 1 enters during warmup and supplies the snapshot shown with frame 2.
        # Frame 2 completes after the measurement deadline, under the tracker watermark.
        config = dict(trace_enabled=False, benchmark=dict(warmup=1, seconds=1))
        (run / "config.json").write_text(json.dumps(config))
        records = [
            dict(type="detection", frame_id=1, sequence=7, arrival_ms=100, completed_ms=140),
            dict(
                type="frame",
                frame_id=2,
                sequence=8,
                arrival_ms=2000,
                output_monotonic_ms=2010,
                corrected_from_sequence=7,
            ),
            dict(type="late_detection", frame_id=2, sequence=8, arrival_ms=2000, completed_ms=2110),
            dict(
                type="summary",
                status="completed",
                capture_origin_ms=100,
                window_inputs=1,
                cpu_percent=125,
                elapsed_ms=2010,
            ),
        ]
        (run / "business.jsonl").write_text("\n".join(map(json.dumps, records)) + "\n")
        stats = export(run)
        assert (
            stats["valid"] == stats["detection"] == stats["output"] == 1
            and stats["correction"] == 0
        )
        assert stats["detection_ms"]["p99"] == 110 and stats["output_ms"]["p99"] == 10
        assert stats["correction_age_ms"]["p99"] == 1910 and not stats["trace_records"]
        with (run / "frame_metrics.csv").open() as f:
            frame = list(csv.DictReader(f))[1]
        assert frame["frame"] == "2" and frame["snapshot"] == "1"
        assert not json.loads((run / "trace.json").read_text())["traceEvents"]


def pmu_window():
    with tempfile.TemporaryDirectory() as td:
        run = Path(td)
        (run / "kernel.txt").write_text(
            "task-22 [000] d..2 0.000001: tracing_mark_write: yolo_sync_start\n"
            "task-22 [000] d..2 0.000010: tracing_mark_write: yolo_sync_end\n"
        )
        meta = dict(
            clock="mono", markers=[["start", 900, 1100], ["end", 9900, 10100]], stats={}, errors=[]
        )
        (run / "kernel.json").write_text(json.dumps(meta))
        samples = [
            [a, b, 22, "cycles", 5, 1]
            for a, b in ((100, 1000), (1000, 3000), (3000, 5000), (7000, 9000))
        ]
        (run / "pmu.json").write_text(json.dumps(dict(samples=samples, unavailable=[])))
        data = dict(
            threads={22: "Worker"},
            origin_ns=2000,
            duration=6,
            diagnostics=[],
            samples=[],
            spans=[],
            frames=[],
            counters=[],
        )
        merge(run, data)
        assert not data["diagnostics"] and [t for t, _ in data["samples"]] == [3.0]


if __name__ == "__main__":
    synthetic()
    fixture_resume()
    trace_disabled_export()
    pmu_window()
    if len(sys.argv) > 1:
        integration(*map(Path, sys.argv[1:]))
