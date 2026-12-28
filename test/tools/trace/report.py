"""Generate a portable local-file report. All user-controlled strings remain data."""

import collections
import json
from pathlib import Path


def render(run, config, data, stats):
    from analyze import quantiles

    times = collections.defaultdict(list)
    for a, b, _, _, stage, _ in data["spans"]:
        times[stage].append((b - a) / 1000)
    distributions = {k: quantiles(v) for k, v in times.items()}
    evidence = []
    for name in (
        "Surface wait",
        "Inference queue",
        "Result queue",
        "RGA",
        "NPU run",
        "NPU output",
        "Lock",
        "Reorder",
        "Ready batch / reorder",
        "Web MJPEG write",
        "Runnable",
    ):
        if name in distributions:
            e = distributions[name]
            evidence.append(
                f"{name} · 全程 {e['count']} 个区间，P99 {e['p99']:.3f} ms，最大 {e['max']:.3f} ms。"
            )
    for name, ratio in stats.get("worker_busy_ratio", {}).items():
        evidence.append(f"{name} 在可观测任务和取帧等待区间内，任务占比 {ratio:.1%}。")
    scheduled = [f for f in data["frames"] if f.get("run_scheduler_ms")]
    if scheduled:
        slow = max(scheduled, key=lambda f: f["run_scheduler_ms"].get("Runnable", 0))
        parts = "，".join(f"{k} {v:.3f} ms" for k, v in slow["run_scheduler_ms"].items())
        evidence.append(f"F{slow['frame']} 的 NPU run API 内，调度事件可解释的时长为 {parts}。")
    for reason, count in stats["dropped"].items():
        evidence.append(f"{reason} · {count} 帧。")
    evidence.append("DDR 带宽和 NPU 核的逐帧执行边界缺少可用计数。归因共享内存带宽需要独立对照。")
    benchmark = config.get("benchmark", {})
    payload = dict(
        **data,
        stats=stats,
        distributions=distributions,
        evidence=evidence,
        label=run.name,
        model=Path(config.get("model", "")).name,
        source=config.get("source", ""),
        kernel=config.get("kernel", ""),
        benchmark=benchmark,
    )
    assets = Path(__file__).resolve().parent / "report"
    template = (assets / "report.html").read_text()
    template = template.replace("/*REPORT_STYLE*/", (assets / "report.css").read_text()).replace(
        "/*REPORT_SCRIPT*/", (assets / "report.js").read_text()
    )

    def encode(value):
        return json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", "\\u003c")

    before, after = template.split("__TRACE_PAYLOAD__")
    with (run / "report.html").open("w") as out:
        out.write(before + "{")
        for index, (key, value) in enumerate(payload.items()):
            out.write(("," if index else "") + encode(key) + ":")
            if not isinstance(value, list):
                out.write(encode(value))
                continue
            # Long soak captures can contain millions of intervals and counters.
            out.write("[")
            for offset in range(0, len(value), 1024):
                if offset:
                    out.write(",")
                out.write(encode(value[offset : offset + 1024])[1:-1])
            out.write("]")
        out.write("}" + after)

    def number(x):
        return "Unavailable" if x is None else f"{x:.3f}"

    text = [
        "# " + run.name,
        "",
        f"模型 `{payload['model']}`，输入 `{payload['source']}`，内核 `{payload['kernel']}`。",
        "",
        f"运行状态 `{stats['status']}`。统计窗口内有效输入 {stats['valid']}，检测 {stats['detection']}，输出 {stats['output']}，完成结算 {stats['terminal']}。",
        f"输出 {number(stats['output_fps'])} FPS，检测 {number(stats['detection_fps'])} FPS。",
        "",
        f"采集到检测 P99 {number(stats['detection_ms'].get('p99'))} ms，采集到输出 P99 {number(stats['output_ms'].get('p99'))} ms。",
        f"Trace 记录 {stats['trace_records']}，丢失 {stats['trace_lost']}。",
        "",
        "## 阶段证据",
        "",
        *["- " + s for s in evidence],
        "",
        "## 完整性",
        "",
        *(stats["diagnostics"] or ["记录完整，队列与租约核对通过。"]),
    ]
    (run / "report.md").write_text("\n".join(text) + "\n")


def off_report(run, cfg, frames, detections, pipeline):
    from analyze import frame_row, quantiles, write_csv, write_json
    import struct

    origin = pipeline["capture_origin_ms"]
    start = origin + cfg["benchmark"]["warmup"] * 1000
    stop = start + cfg["benchmark"]["seconds"] * 1000
    f = [r for r in frames if start <= r["arrival_ms"] < stop]
    d = [r for r in detections if start <= r["arrival_ms"] < stop]
    corrected = {r["sequence"]: r for r in detections if r["type"] == "detection"}

    def snapshot_age(row):
        src = corrected.get(row["corrected_from_sequence"])
        return row["output_monotonic_ms"] - src["arrival_ms"] if src else None

    # The benchmark also records completed detections rejected by the tracker watermark.
    stats = dict(
        experiment=run.name,
        status=pipeline["status"],
        valid=pipeline["window_inputs"],
        output=len(f),
        correction=sum(r["type"] == "detection" for r in d),
        detection=len(d),
        terminal=None,
        detection_ms=quantiles(r["completed_ms"] - r["arrival_ms"] for r in d),
        output_ms=quantiles(r["output_monotonic_ms"] - r["arrival_ms"] for r in f),
        correction_age_ms=quantiles(snapshot_age(r) for r in f),
        cpu_percent=pipeline["cpu_percent"],
        detection_coverage=(
            len(d) / pipeline["window_inputs"] if pipeline["window_inputs"] else None
        ),
        output_coverage=len(f) / pipeline["window_inputs"] if pipeline["window_inputs"] else None,
        output_fps=len(f) / cfg["benchmark"]["seconds"],
        input_fps=pipeline["window_inputs"] / cfg["benchmark"]["seconds"],
        detection_fps=len(d) / cfg["benchmark"]["seconds"],
        trace_lost=0,
        trace_records=0,
        diagnostics=["Trace disabled"],
        dropped={},
        source_gaps=None,
    )
    outcomes = {}
    for items, field, stamp in (
        (frames, "output", "output_monotonic_ms"),
        (detections, "detection", "completed_ms"),
    ):
        for r in items:
            fid = r["frame_id"]
            if fid not in outcomes:
                outcomes[fid] = frame_row(fid)
                outcomes[fid].update(
                    valid=True, sequence=r["sequence"], capture=(r["arrival_ms"] - origin) * 1000
                )
            frame = outcomes[fid]
            frame[field] = (r[stamp] - origin) * 1000
            frame[field + "_ms"] = r[stamp] - r["arrival_ms"]
            if field == "output":
                src = corrected.get(r["corrected_from_sequence"])
                frame["snapshot"] = src["frame_id"] if src else None
                frame["snapshot_age_ms"] = snapshot_age(r)
            elif r["type"] == "late_detection":
                frame["reasons"].append("Correction: late")
    data = dict(
        frames=sorted(outcomes.values(), key=lambda row: row["frame"]),
        spans=[],
        samples=[],
        counters=[],
        threads={},
        capacities={},
        masks={},
        duration=pipeline["elapsed_ms"] * 1000,
        records=0,
        lost=0,
        diagnostics=["Trace disabled"],
        origin_ns=round(origin * 1e6),
    )
    write_csv(
        run / "frame_metrics.csv",
        data["frames"],
        [
            "frame",
            "sequence",
            "capture",
            "valid",
            "detection",
            "output",
            "detection_ms",
            "output_ms",
            "snapshot",
            "snapshot_age_ms",
            "reasons",
        ],
    )
    write_csv(
        run / "resource_metrics.csv", [{"cpu_percent": pipeline["cpu_percent"]}], ["cpu_percent"]
    )
    (run / "trace.bin").write_bytes(struct.pack("<8sIIII", b"Y26TRACE", 1, 48, 0x01020304, 1))
    write_json(run / "trace.json", {"traceEvents": [], "trace_enabled": False})
    render(run, cfg, data, stats)
    write_json(run / "summary.json", stats)
    return stats
