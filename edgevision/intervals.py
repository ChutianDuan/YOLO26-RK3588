"""Offline interval reports for completed, fixed-duration MJPEG measurements."""
from __future__ import annotations

from pathlib import Path

from .experiment_reports import report
from .measurements import rows
from .metrics import IntervalStats, last_summary, sample_path
from .models import sha256_file
from .scenarios import DUAL, RUNS, SINGLE


def intervals(run_id: str, runs: Path = RUNS, *, seconds: int = 60) -> dict:
    """Partition by the same timestamps as the native measurement, never by log order."""
    run = report(run_id, runs)
    dual = run["kind"] in DUAL
    if (run["kind"] not in DUAL | SINGLE or run["status"] != "completed" or run.get("origin") != "native"
            or run.get("post_run_verified") is not True or run.get("exit_code") != 0):
        raise ValueError("需要完整的原生单路或双路 MJPEG 实验")
    metrics = run["metrics"]
    duration = run["params"]["benchmark_seconds"]
    if (not duration or not metrics.get("window_complete") or duration != metrics.get("window_seconds")
            or metrics.get("clock") != ("source_timestamp" if dual else "arrival")):
        raise ValueError("分段统计要求完整的定长计量窗口")
    output = Path(run["output"])
    events = output / "events.jsonl"
    if not events.is_file() or events.resolve() != events:
        raise ValueError("检测日志缺失或被重定向")
    stream = rows(events)
    header = next(stream, {})
    if (header.get("type") != ("meta" if dual else "camera_live") or header.get("benchmark_seconds") != duration
            or header.get("warmup_seconds") != run["params"]["warmup_seconds"]):
        raise ValueError("原生启动参数与实验记录不一致")
    start = (header["window_start_ms"] if dual else
             last_summary(events)["capture_origin_ms"] + 1000 * header["warmup_seconds"])
    groups = IntervalStats(dual, start, duration, seconds)
    for event in stream:
        if event["type"] == "detection" or (not dual and event["type"] == "late_detection"):
            groups.detection(event)

    expected = [c["detected_frames"] for c in metrics["channels"]] if dual else [metrics["detected_frames"]]
    if ([sum(c) for c in zip(*groups.channels)] != expected
            or sum(s.count for s in groups.delays) != metrics["detected_frames"]):
        raise ValueError("分段检测数或延迟样本数与报告不符")
    digest = sha256_file(events)
    if digest != run.get("prediction_sha256", {}).get("events.jsonl"):
        raise ValueError("检测日志摘要与完成时不符")
    path = sample_path(output, run["kind"])
    sample_hash = run.get("samples_sha256")
    if sample_hash:
        if not path.is_file() or path.resolve() != path:
            raise ValueError("采样日志缺失或被重定向")
        for row in rows(path):
            groups.sample(row)
        if sha256_file(path) != sample_hash:
            raise ValueError("采样日志摘要与完成时不符")

    result = groups.summary()
    if seconds == 60 and sample_hash and metrics.get("minutes", result) != result:
        raise ValueError("逐分钟复核与已保存统计不一致")
    return {"run_id": run_id, "kind": run["kind"], "clock": metrics["clock"], "window_seconds": duration,
            "prediction_sha256": digest, "samples_sha256": sample_hash, "intervals": result}
