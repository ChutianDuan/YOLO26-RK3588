"""Interrupt a paced MJPEG wait without dropping earlier RK3588 work."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(binary: str) -> int:
    path = os.environ.get("YOLO_TEST_MJPEG")
    if not path:
        print("set YOLO_TEST_MJPEG to a replay manifest with at least three 800x600 frames")
        return 77
    source = Path(path).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="vision-replay-gap-") as directory:
        root = Path(directory)
        replay = root / "gap.jsonl"
        with source.open(encoding="utf-8") as rows, replay.open("x", encoding="utf-8") as output:
            print(json.dumps(json.loads(next(rows))), file=output)
            # Only the temporary copy has a clock discontinuity. Image bytes stay unchanged.
            for index, ms in enumerate((0, 200, 3600000)):
                frame = json.loads(next(rows))
                name = frame["file"]
                if not name or Path(name).name != name:
                    raise ValueError("expected a fixture basename")
                copy = root / f"{index}.jpg"
                copy.symlink_to((source.parent / name).resolve(strict=True))
                frame.update(file=copy.name, timestamp_ms=ms)
                print(json.dumps(frame), file=output)
        events = root / "events.jsonl"
        subprocess.run(
            [binary, "--replay", str(replay), "--output", str(events), "--benchmark-seconds", "0.5",
             "--preview", "off", "--stabilize", "off", "--npu-mode", "default", "--queue-policy", "fifo",
             "--ordered-results", "on", "--packet-fifo", "on"],
            check=True, timeout=15,
        )
        with events.open(encoding="utf-8") as log:
            records = [json.loads(line) for line in log]
        summary = records[-1]
        expected = {"type": "summary", "status": "partial", "stop_reason": "capture_deadline",
                    "frame_count": 2, "accepted_results": 2, "window_inputs": 2,
                    "packet_shutdown_discarded": 0, "inference_shutdown_discarded": 0,
                    "output_shutdown_discarded": 0}
        for name, value in expected.items():
            if summary.get(name) != value:
                raise AssertionError(f"expected {name}={value}, got {summary.get(name)}")
        if summary["source"]["dequeued"] != 2 or summary["source"]["observed_source_fps"] != 5:
            raise AssertionError("pending packet distorted delivered source count or rate")
        if not 0 < summary["capture_last_ms"] - summary["capture_origin_ms"] < 500:
            raise AssertionError("capture timestamps no longer describe actual delivered packets")
        for kind in ("frame", "detection"):
            if [row["frame_id"] for row in records if row["type"] == kind] != [1, 2]:
                raise AssertionError(f"incomplete {kind} drain")
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
