#!/usr/bin/env python3
"""Summarize independent repetitions and paired trace-overhead measurements."""

import argparse
import collections
import csv
import json
import statistics
from pathlib import Path

from analyze import quantiles, rows, write_csv


def steady_metrics(run, stats, cfg, minutes):
    """Read one acquisition cohort from the exported frame table, including late completions."""
    bench = cfg["benchmark"]
    summary = dict(
        experiment=run.name,
        valid=stats["valid"],
        detected=stats["detection"],
        output=stats["output"],
        detection_p95_ms=stats["detection_ms"].get("p95"),
        detection_p99_ms=stats["detection_ms"].get("p99"),
        output_p99_ms=stats["output_ms"].get("p99"),
        correction=stats["correction"],
        detection_fps=stats["detection_fps"],
        output_fps=stats["output_fps"],
        cpu_percent=stats["cpu_percent"],
        detection_missing=stats["valid"] - stats["detection"],
        output_missing=stats["valid"] - stats["output"],
        reasons=stats["dropped"],
    )
    if not cfg["trace_enabled"]:
        return summary
    by_stage = collections.defaultdict(list)
    first = None
    soak = "-soak-" in run.name
    buckets = collections.defaultdict(lambda: collections.defaultdict(list))
    n = 0
    with (run / "frame_metrics.csv").open(newline="") as stream:
        for f in csv.DictReader(stream):
            if f["valid"] != "True":
                continue
            capture = float(f["capture"])
            if first is None:
                first = capture
            t = (capture - first) / 1e6 - bench["warmup"]
            if not 0 <= t < bench["seconds"]:
                continue
            n += 1
            stages = json.loads(f["stage_ms"])
            for name in (
                "NPU run",
                "Inference queue",
                "Buffer search",
                "Surface wait",
                "Ready batch / reorder",
                "RGA",
                "Lock",
                "Postprocess",
            ):
                if name in stages:
                    by_stage[name].append(stages[name])
            if soak:
                bucket = buckets[int(t // 60)]
                for name in ("detection_ms", "output_ms"):
                    bucket[name].append(float(f[name]) if f[name] else None)
    if n != stats["valid"]:
        raise ValueError(
            f"{run.name}: frame table and steady window disagree ({n}, {stats['valid']})"
        )
    for stage, values in by_stage.items():
        summary[stage + " P99 ms"] = quantiles(values)["p99"]
    busy = stats["worker_busy_ratio"]
    summary["worker_busy_percent"] = 100 * statistics.mean(busy.values()) if busy else None
    hw = stats.get("hardware_samples", {})
    for core in range(3):
        name = f"NPU {core} %"
        summary[name] = hw.get(name, {}).get("mean")
    if soak:
        origin = cfg["pipeline"]["capture_origin_ms"] / 1000 + bench["warmup"]
        for sample in rows(run / "samples.jsonl"):
            sec = sample["timestamp_ns"] / 1e9 - origin
            if 0 <= sec < bench["seconds"]:
                bucket = buckets[int(sec // 60)]
                for key in ("soc-thermal mC", "NPU Hz", "RSS MiB"):
                    v = sample["values"].get(key)
                    if v is not None:
                        bucket[key].append(v)
        for i, bucket in sorted(buckets.items()):
            d, o = bucket["detection_ms"], bucket["output_ms"]
            seconds = min(60, bench["seconds"] - i * 60)
            minutes.append(
                dict(
                    experiment=run.name,
                    minute=i + 1,
                    seconds=seconds,
                    valid=len(d),
                    detected=sum(v is not None for v in d),
                    output=sum(v is not None for v in o),
                    detection_p99_ms=quantiles(d).get("p99"),
                    output_p99_ms=quantiles(o).get("p99"),
                    soc_peak_C=(
                        max(bucket["soc-thermal mC"]) / 1000 if bucket["soc-thermal mC"] else None
                    ),
                    npu_min_MHz=min(bucket["NPU Hz"]) / 1e6 if bucket["NPU Hz"] else None,
                    peak_rss_MiB=max(bucket["RSS MiB"], default=None),
                )
            )
    return summary


def generate(root, results):
    groups = collections.defaultdict(list)
    configs = {}
    metrics = collections.defaultdict(list)
    minutes = []
    for s in results:
        key, rep = s["experiment"].rsplit("-", 1)
        run = root / s["experiment"]
        cfg = json.loads((run / "config.json").read_text())
        configs[run.name] = cfg
        metrics[key].append(steady_metrics(run, s, cfg, minutes))
        groups[key].append(s)
    records = [m for group in metrics.values() for m in group]
    if records:
        fields = list(dict.fromkeys(k for r in records for k in r))
        write_csv(root / "comparison_metrics.csv", records, fields)
    if minutes:
        write_csv(root / "soak_minutes.csv", minutes, list(minutes[0]))

    def value(row, k):
        for part in k.split("."):
            if not isinstance(row, dict):
                return None
            row = row.get(part)
        return row

    def med(rows, k):
        vals = [v for s in rows if isinstance(v := value(s, k), (int, float))]
        return statistics.median(vals) if vals else None

    def fmt(x):
        return f"{x:.2f}" if x is not None else "—"

    text = [
        "# COCO 单路调度实验",
        "",
        "各行取独立重复的中位数。覆盖率以每轮稳态采集集合计算。进程 CPU 按整轮业务运行时间计算，100% 对应占满一个 CPU 核。分核负载使用稳态内的驱动样本。",
        "",
        "| 输入 / 配置 | 重复 | 检测 FPS | 输出 FPS | 检测 P99 ms | 输出 P99 ms | 进程 CPU % | 全覆盖轮次 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, values in sorted(groups.items()):
        fields = [
            med(values, k)
            for k in (
                "detection_fps",
                "output_fps",
                "detection_ms.p99",
                "output_ms.p99",
                "cpu_percent",
            )
        ]
        full = sum(s["valid"] == s["detection"] == s["output"] and s["valid"] > 0 for s in values)
        text.append("| " + " | ".join([key, str(len(values)), *map(fmt, fields), str(full)]) + " |")
    text.extend(
        [
            "",
            "## E01 同轮配对差值",
            "",
            "下表为 Trace ON 减 OFF。P99 按帧实际到达至分支完成计算。",
            "",
            "| 输入模式 | 重复 | 检测 FPS Δ | 输出 FPS Δ | 检测 P99 Δ ms | 输出 P99 Δ ms | CPU Δ 百分点 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    index = {s["experiment"]: s for s in results}
    for on in groups.get("paced-baseline", []) + groups.get("unlimited-baseline", []):
        mode, _, rep = on["experiment"].split("-")
        off = index.get(f"{mode}-trace-off-{rep}")
        if off:
            delta = []
            for k in (
                "detection_fps",
                "output_fps",
                "detection_ms.p99",
                "output_ms.p99",
                "cpu_percent",
            ):
                a, b = value(on, k), value(off, k)
                delta.append(fmt(a - b if a is not None and b is not None else None))
            text.append("| " + " | ".join([mode, rep, *delta]) + " |")

    def qualifies(row):
        cfg = configs[row["experiment"]]
        target = 30 * cfg["benchmark"]["seconds"]
        return (
            row["status"] == "completed"
            and row["valid"] == row["output"] == row["detection"] > 0
            and abs(row["valid"] - target) <= 1
            and not row["trace_lost"]
            and not row["diagnostics"]
        )

    eligible = {
        key: records
        for key, records in groups.items()
        if key.startswith("paced-") and len(records) >= 3 and all(qualifies(r) for r in records)
    }
    text.extend(["", "## 固定 30 FPS 逐帧覆盖", ""])
    candidates = []
    for name, records in eligible.items():
        if name in ("paced-trace-off", "paced-fp16", "paced-soak", "paced-latest"):
            continue
        candidates.append((name, med(records, "detection_ms.p99"), med(records, "output_ms.p99")))
    frontier = [
        p
        for p in candidates
        if not any(q[1] <= p[1] and q[2] <= p[2] and q[1:] != p[1:] for q in candidates)
    ]
    text.extend(
        [f"- {name}。检测 P99 {d:.2f} ms，输出 P99 {o:.2f} ms。" for name, d, o in frontier]
        or ["本组证据尚无三轮均逐帧检测和输出的候选配置。"]
    )
    base = eligible.get("paced-baseline", [])
    if base and candidates:
        base_d, base_o = med(base, "detection_ms.p99"), med(base, "output_ms.p99")
        improved = [
            p for p in candidates if p[0] != "paced-baseline" and p[1] < base_d and p[2] < base_o
        ]
        if improved:
            name, d, o = min(improved, key=lambda p: (p[1], p[2]))
            flags = configs[eligible[name][0]["experiment"]]["arguments"]
            cmd = " ".join(
                f"{k} {flags[k]}"
                for k in (
                    "--core-masks",
                    "--infer-depth",
                    "--surface-count",
                    "--queue-policy",
                    "--worker-affinity",
                    "--packet-fifo",
                    "--packet-spsc",
                    "--ordered-results",
                    "--cpu-copy",
                )
                if k in flags
            )
            same_rep = [
                (s, index.get("paced-baseline-" + s["experiment"].rsplit("-", 1)[1]))
                for s in eligible[name]
            ]
            pairs = [(s, b) for s, b in same_rep if b is not None]
            wins = sum(
                s["detection_ms"]["p99"] < b["detection_ms"]["p99"]
                and s["output_ms"]["p99"] < b["output_ms"]["p99"]
                for s, b in pairs
            )
            text.extend(
                [
                    "",
                    f"在每轮逐帧覆盖、两条分支的 P99 中位数均低于基线的候选中，"
                    f"检测 P99 最低的是 `{name}`。相对三 Context 基线，检测 P99 低 {base_d-d:.2f} ms，"
                    f"画面 P99 低 {base_o-o:.2f} ms。同轮两项同时下降 {wins}/{len(pairs)} 次。"
                    f"本次回放的可复现参数为 `{cmd}`。",
                ]
            )
        else:
            text.extend(["", "本轮没有观察到同时降低两条分支 P99、且三轮均逐帧覆盖的配置。"])
    text.extend(
        [
            "",
            "## 同一输入下的调度对照",
            "",
            "差值按每次重复的实验值减去同轮对照值，再取中位数。缺帧按匹配轮次的检测 / 画面分别累计。两种配置各自的绝对值与覆盖轮次见首表。",
            "",
            "| 实验 | 对照 → 变体 | 检测 P99 Δ ms | 画面 P99 Δ ms | CPU Δ 百分点 | 变体检测 / 输出缺帧 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for eid, left, right in [
        ("E02", "packet-mutex", "packet-spsc"),
        *[("E04", "fifo-1", f"fifo-{i}") for i in (2, 4, 8, 16)],
        *[("E05", "baseline", f"surfaces-{i}") for i in (3, 6, 9, 12)],
        ("E06", "baseline", "affinity"),
        ("E07", "baseline", "cpu-copy"),
        ("E08", "fifo-4", "oldest-4"),
        ("E08", "fifo-4", "latest"),
        ("E09", "baseline", "ordered"),
        ("FP16", "baseline", "fp16"),
    ]:
        variant = groups.get("paced-" + right, [])
        pairs = [
            (index.get("paced-" + left + "-" + s["experiment"].rsplit("-", 1)[1]), s)
            for s in variant
        ]
        pairs = [(a, b) for a, b in pairs if a is not None]
        if pairs:

            def diff(k):
                ds = [
                    value(b, k) - value(a, k)
                    for a, b in pairs
                    if value(a, k) is not None and value(b, k) is not None
                ]
                return fmt(statistics.median(ds) if ds else None)

            missing = [sum(b["valid"] - b[k] for a, b in pairs) for k in ("detection", "output")]
            text.append(
                "| "
                + " | ".join(
                    [
                        eid,
                        left + " → " + right,
                        diff("detection_ms.p99"),
                        diff("output_ms.p99"),
                        diff("cpu_percent"),
                        " / ".join(map(str, missing)),
                    ]
                )
                + " |"
            )
    text.extend(
        [
            "",
            "## E03 帧间并行与单 Context 多核",
            "",
            "时间采用稳态帧的阶段区间并集。分核负载来自驱动周期样本，Worker 忙占比来自应用区间。表中各项取重复轮次中位数。",
            "",
            "| 输入 / 核配置 | 检测 FPS | 真实检测 / 有效输入 | 检测 P95 ms | 检测 P99 ms | RKNN run P99 ms | 检测排队 P99 ms | Worker 忙 % | NPU 三核负载 % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for mode in ("paced", "unlimited"):
        for name, mask in (
            ("cores-A", "1"),
            ("cores-B", "3"),
            ("cores-C", "7"),
            ("cores-D", "1,2"),
            ("baseline", "1,2,4"),
        ):
            group = metrics.get(mode + "-" + name, [])
            if group:
                field = lambda k: fmt(med(group, k))
                cover = f"{sum(s['detected'] for s in group)}/{sum(s['valid'] for s in group)}"
                text.append(
                    "| "
                    + " | ".join(
                        [
                            mode + " / " + mask,
                            field("detection_fps"),
                            cover,
                            field("detection_p95_ms"),
                            field("detection_p99_ms"),
                            field("NPU run P99 ms"),
                            field("Inference queue P99 ms"),
                            field("worker_busy_percent"),
                            " / ".join(field(f"NPU {i} %") for i in range(3)),
                        ]
                    )
                    + " |"
                )
    if minutes:
        text.extend(
            [
                "",
                "## E10 长稳窗口",
                "",
                "每分钟按进入系统的有效帧划分。详细温度、频率、RSS、覆盖和尾延迟见 [每分钟数据](soak_minutes.csv)。",
                "",
                "| 实验 | 窗口数 | 检测缺帧 | 输出缺帧 | 首 / 末分钟检测 P99 ms | 最差分钟输出 P99 ms | SoC 峰值 °C | NPU 最低 MHz |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name in sorted({m["experiment"] for m in minutes}):
            bins = [m for m in minutes if m["experiment"] == name]

            def extreme(k, fn):
                return fmt(fn((r[k] for r in bins if r[k] is not None), default=None))

            text.append(
                "| "
                + " | ".join(
                    [
                        name,
                        str(len(bins)),
                        str(sum(r["valid"] - r["detected"] for r in bins)),
                        str(sum(r["valid"] - r["output"] for r in bins)),
                        fmt(bins[0]["detection_p99_ms"])
                        + " / "
                        + fmt(bins[-1]["detection_p99_ms"]),
                        extreme("output_p99_ms", max),
                        extreme("soc_peak_C", max),
                        extreme("npu_min_MHz", min),
                    ]
                )
                + " |"
            )
    text.extend(
        [
            "",
            "[各轮稳态阶段耗时、负载和覆盖率](comparison_metrics.csv) · [各轮汇总](comparison.json)",
        ]
    )
    (root / "comparison.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="directory generated by benchmark.py")
    root = parser.parse_args().matrix
    generate(root, json.loads((root / "comparison.json").read_text()))
