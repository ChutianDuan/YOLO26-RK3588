"""Check media clocks with real frames on the board. No second camera required."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from edgevision import experiments, media
from edgevision.measurements import read_object
from edgevision.models import sha256_file
from edgevision.scenarios import plan


def multi_counts(summary: dict) -> list[dict]:
    return [{**{key: channel[key] for key in (
        "source_fps", "grabbed", "decoded", "decode_late_dropped", "detection_rate_skipped",
        "pool_dropped", "inference_count", "output_frames", "detection_fps", "output_fps")},
        "decoded_minus_rate_skipped": channel["decoded"] - channel["detection_rate_skipped"]}
        for channel in summary["channels"]]


def run(source: Path, out: Path, before: Path | None, preview: bool) -> dict:
    """Use a new private working directory and leave the complete run records next to the inputs."""
    if not source.is_file() or (before and not before.is_file()):
        raise ValueError("provide a readable source and, if selected, the baseline executable")
    out.mkdir(mode=0o700, exist_ok=False, parents=True)
    runs, clips = out / "runs", out / "clips"
    report = {"source_sha256": sha256_file(source), "cases": [], "inputs": {}, "errors": []}
    cases = report["cases"]
    errors = report["errors"]

    def check(ok: bool, text: str) -> None:
        if not ok:
            errors.append(text)

    def prepare(name: str, fps: float, frames: int, offset: float = 0) -> str:
        item = media.prepare(source, source.name, frame_limit=frames, fixed_fps=fps,
                             offset_ms=offset, avi=True, directory=clips)
        if item["count"] != frames:
            raise ValueError("clock test requires at least 180 decodable source frames")
        folder = clips / item["id"]
        report["inputs"][name] = {"fps": fps, "count": frames, "offset_ms": offset,
                                  "manifest_sha256": sha256_file(folder / "manifest.jsonl"),
                                  "avi_sha256": sha256_file(folder / "clip.avi")}
        return item["id"]

    def measure(name: str, keys: list[str], kind: str, params: dict, expected: str = "completed") -> dict:
        inputs = media.sources(keys, clips, scenario=kind)
        job = plan(kind, params, inputs=inputs, runs=runs)
        print(name, job["run_id"], flush=True)
        if before and name in ("short-window", "near-rate"):
            command = job["command"].copy()
            baseline = out / (name + "-before")
            command[0] = str(before)
            command[command.index("--output-dir") + 1] = str(baseline)
            with (out / (name + "-before.log")).open("xb") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=40)
            old = read_object(baseline / "summary.json")
            cases.append({"name": name + "-before", "binary_sha256": sha256_file(before),
                          "channels": multi_counts(old), "params": job["params"], "clips": keys})
        record = experiments.execute(job)
        result = {"name": name, "run_id": job["run_id"], "status": record["status"],
                  "params": job["params"], "clips": keys, "post_run_verified": record.get("post_run_verified"),
                  "binary_sha256": sha256_file(Path(job["assets"]["binary"])), "model": job["params"]["model"]}
        cases.append(result)
        check(record["status"] == expected, f"{name} expected {expected}, got {record['status']}")
        if expected == "completed":
            check(record.get("post_run_verified") is True, f"{name} has no completed file check")
        metrics = record.get("metrics", {})
        result["window_complete"] = metrics.get("window_complete")
        if not metrics:
            raise RuntimeError(f"{record['run_id']}: {record.get('error', 'missing native metrics')}")
        if kind == "dual-replay":
            result.update(sync=metrics["frame_sync"],
                          channels=[{k: c.get(k) for k in ("valid_frames", "detected_frames", "output_frames",
                                    "drops", "sync_drop_reasons")} for c in metrics["channels"]])
        else:
            summary = read_object(Path(job["output"]) / "summary.json")
            result.update(channels=multi_counts(summary), common_media_seconds=metrics.get("common_media_seconds"),
                          stop_reason=summary["stop_reason"], policy=metrics["detect_rate_policy"])
        return result

    a = prepare("30fps", 30, 180)
    b = prepare("late", 30, 180, 8)
    few = prepare("short", 30, 9)
    slow = prepare("1fps", 1, 3)
    fractional = prepare("fractional", 30.106991789, 180)
    names = dict(zip((a, b, few, slow, fractional), report["inputs"], strict=True))
    for limit in (20, 5):
        result = measure(f"offset-{limit}", [a, b], "dual-replay",
                         {"benchmark_seconds": 0, "warmup_seconds": 0, "sync_tolerance_ms": limit,
                          "preview": preview and limit == 20})
        sync = result["sync"]
        for channel in result["channels"]:
            check(channel["valid_frames"] == 180, "incomplete camera replay")
            check(sync["matched_pairs"] + channel["drops"]["sync_dropped"] == channel["valid_frames"],
                  "source frame missing from pair/drop counters")
        if limit == 20:
            check(sync["matched_pairs"] > 0 and abs(sync["max_skew_ms"] - 8) < .001, "wrong skew")
            if preview:
                check(all(c["output_frames"] for c in result["channels"]), "no paired preview")
        else:
            check(not sync["matched_pairs"] and all(not c["detected_frames"] for c in result["channels"]),
                  "replay paired frames outside tolerance")

    short = measure("short-window", [slow], "multi-video", {"duration_seconds": .5})
    c = short["channels"][0]
    check(short["stop_reason"] == "duration" and c["grabbed"] == c["inference_count"] == 1,
          "counted an out-of-window frame")
    near = measure("near-rate", [fractional], "multi-video", {"duration_seconds": 0, "detect_fps": 30})
    c = near["channels"][0]
    check(c["grabbed"] == 180 and c["detection_rate_skipped"] <= 1 and c["decoded"] > 150,
          "near-rate sampling discarded multiple extra frames")
    for n in range(1, 5):
        item = measure(f"concurrent-{n}", [a] * n, "multi-video",
                       {"duration_seconds": 3, "preview": preview and n == 4})
        check(len(item["channels"]) == n and all(c["grabbed"] == 90 and c["inference_count"] > 0
              for c in item["channels"]), f"{n} channels did not run for the requested window")
    mixed = measure("early-eof", [few, a], "multi-video", {"duration_seconds": 3}, expected="partial")
    check(not mixed["window_complete"] and abs(mixed["common_media_seconds"] - .3) < .001,
          "short channel borrowed time from another decoder")
    for case in cases:
        case["clips"] = [names[k] for k in case["clips"]]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="local file with at least 180 frames")
    parser.add_argument("output", type=Path, help="new private directory")
    parser.add_argument("--before", type=Path, help="optional trusted original yolo_multi executable")
    parser.add_argument("--offscreen", action="store_true", help="exercise both preview paths using Qt offscreen")
    args = parser.parse_args()
    if args.offscreen:
        os.environ.update(QT_QPA_PLATFORM="offscreen", DISPLAY=":0")
    result = run(args.video.resolve(), args.output.resolve(), args.before.resolve() if args.before else None,
                 args.offscreen)
    (args.output / "timing.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                            encoding="utf-8")
    print("errors", result["errors"])
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
