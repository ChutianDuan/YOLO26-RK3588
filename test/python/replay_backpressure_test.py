"""An unpaced reader must not exhaust a fixture while NV12 readers hold every slot."""
from __future__ import annotations

from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


FRAMES = 48


def short_replay(source: Path, root: Path) -> Path:
    manifest = root / "input.jsonl"
    with source.open(encoding="utf-8") as data, manifest.open("x", encoding="utf-8") as output:
        print(next(data).strip(), file=output)
        for index, line in enumerate(islice(data, FRAMES)):
            frame = json.loads(line)
            name = frame["file"]
            if not name or Path(name).name != name:
                raise ValueError("expected a fixture basename")
            image = root / f"{index}.jpg"
            image.symlink_to((source.parent / name).resolve(strict=True))
            frame["file"] = image.name
            print(json.dumps(frame), file=output)
    return manifest


def check(binary: str, replay: Path, policy: str) -> None:
    events = replay.with_name(policy + ".jsonl")
    subprocess.run(
        [binary, "--replay", str(replay), "--output", str(events), "--replay-paced", "off",
         "--preview", "off", "--stabilize", "off", "--core-masks", "1",
         "--queue-policy", policy, "--infer-depth", "4", "--surface-count", "3",
         "--ordered-results", "on", "--packet-fifo", "on", "--web-fps", "30" if policy == "fifo" else "0"],
        check=True, timeout=15,
    )
    with events.open(encoding="utf-8") as data:
        records = [json.loads(line) for line in data]
    summary = records[-1]
    # Four pending images cannot fit in three surfaces, so even the eviction
    # policy cannot fill its queue before the decoder encounters a busy pool.
    with replay.open(encoding="utf-8") as data:
        count = sum(1 for _ in data) - 1
    if count < 3:
        raise ValueError("need at least three input frames")
    expected = {"type": "summary", "status": "completed", "frame_count": count,
                "decoded_count": count, "accepted_results": count, "decoded_pool_dropped": 0,
                "inference_pending_dropped": 0, "output_pending_dropped": 0}
    for name, value in expected.items():
        if summary.get(name) != value:
            raise AssertionError(f"{policy}: expected {name}={value}, got {summary.get(name)}")
    wait = summary["surface_wait"]
    if wait["timeouts"] or wait["frames"] > count or wait["total_ms"] < 0:
        raise AssertionError(f"{policy}: inconsistent wait accounting {wait}")
    for kind in ("frame", "detection"):
        if [row["frame_id"] for row in records if row["type"] == kind] != list(range(1, count + 1)):
            raise AssertionError(f"{policy}: missing or reordered {kind}")
    if policy == "fifo":
        web = summary["web"]
        if web["queue_cancelled"] or sum(web[k] for k in ("published_frames", "rate_skipped",
                                                         "queue_replaced", "queue_cancelled")) != count:
            raise AssertionError(f"unexpected web queue accounting at EOF: {web}")
        latest = json.loads((events.parent / "frames/latest.json").read_bytes())
        frame = next(row for row in records if row["type"] == "frame" and row["frame_id"] == latest["pair_id"])
        if (latest["frame_ids"] != [frame["frame_id"]] or latest["source_sequences"] != [frame["sequence"]]
                or latest["timestamp_ms"] != [frame["timestamp_ms"]]):
            raise AssertionError(f"JPEG metadata differs from output frame {latest}")
    print(f"{policy}: {count} frames, waits {wait}")


def main(binary: str) -> int:
    path = os.environ.get("YOLO_TEST_MJPEG")
    if not path:
        print("set YOLO_TEST_MJPEG to an 800x600 MJPEG manifest (ideally at least 48 frames)")
        return 77
    with tempfile.TemporaryDirectory(prefix="vision-replay-backpressure-") as directory:
        replay = short_replay(Path(path).resolve(strict=True), Path(directory))
        for policy in ("fifo", "oldest"):
            check(binary, replay, policy)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
