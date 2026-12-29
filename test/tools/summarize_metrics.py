#!/usr/bin/python3
"""从 matrix_evidence 的 CSV 生成可复核的批次汇总。只读原始记录，不启动实验。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median


CLOCKS = {
    "single-camera": "arrival", "single-replay": "arrival",
    "dual-camera": "source_timestamp", "dual-replay": "source_timestamp",
    "camera-yuyv": "source_timestamp", "image": "file_wall", "video": "file_wall",
    "multi-video": "scheduled_media", "model-bench": "prepared_rgb",
}
STATES = {"completed", "partial", "failed", "timeout", "cancelled"}
NPU = ("npu0_percent", "npu1_percent", "npu2_percent")
SCOPES = {"window": "计量窗", "run": "全程", "": "—"}
SENSORS = {"soc": "SoC", "highest_readable_zone": "所有可读温区", None: "—"}
FIELDS = """schema_version batch matrix batch_status planned_count executed_count repeat index run_id
started_at finished_at scenario kind params environment inputs assets_sha256 status exit_code
measurement_error warning_count clock window_seconds window_complete thresholds_passed
detected_frames valid_frames detection_coverage detection_fps detection_p50_ms detection_p95_ms
detection_p99_ms output_fps model_fps processing_ms cpu_percent rss_peak_mib supplemental resource_scope
npu0_percent npu1_percent npu2_percent temperature_peak_c
prediction_sha256 cores channels quality_count quality""".split()
# Two trials may share the same model name while using different weights or a
# different JPEG sequence. Never group by the displayed columns alone.
CONDITIONS = """params environment inputs assets_sha256 clock resource_scope thermal_sensor prediction_basis
detect_rate_policy decode_timing_policy warmup_seconds""".split()
KEY_PARAMS = """model osnet_model schedule reid core_masks replay_paced warmup_seconds
benchmark_seconds duration_seconds decoder decode_threads record web_fps stabilize video_tracking
video_flow detect_fps""".split()


def _require(condition: object, field: str) -> None:
    if not condition:
        raise ValueError(f"缺失或矛盾的 {field}")


def _number(row: dict, key: str) -> float:
    value = float(row[key])
    _require(math.isfinite(value) and (key == "temperature_peak_c" or value >= 0), key)
    return value


def _reason(row: dict) -> str:
    if row["status"] != "completed":
        return row["status"]
    if row["window_complete"] != "true":
        return "窗口不完整"
    if row["exit_code"] != "0" or row["measurement_error"] != "false" or row["warning_count"] != "0":
        return "退出码、测量错误或警告"
    if row.get("post_run_verified") == "false":
        return "运行后核验失败"
    if row.get("post_run_verified") != "true":
        return "缺少运行后核验"
    # EOF replays can have distinct per-camera durations. A blank aggregate
    # window is then valid, but no single denominator exists for pooled FPS.
    if row["kind"] == "dual-replay" and not row["window_seconds"] and not json.loads(row["params"]).get("benchmark_seconds"):
        return "缺少共同计量时长，查看各路记录"
    return ""


def _validate(row: dict) -> None:
    kind = row["kind"]
    _require(row["schema_version"] == "1" and kind in CLOCKS, "schema_version / kind")
    _require(row["status"] in STATES and row["batch_status"] in STATES, "status")
    _require(re.fullmatch("[0-9a-f]{32}", row["batch"]), "batch")
    for field in ("scenario", "matrix"):
        _require(re.fullmatch(r"[a-z0-9_-]+", row[field]) or (field == "matrix" and not row[field]), field)
    _require(re.fullmatch(r"\d{8}-\d{6}-" + re.escape(row["scenario"]) + "-[0-9a-f]{10}", row["run_id"]), "run_id")
    for field in ("thresholds_passed", "post_run_verified", "window_complete", "measurement_error"):
        _require(row.get(field, "") in ("", "true", "false"), field)
    details = json.loads(row["supplemental"] or "{}")
    _require(isinstance(details, dict) and details.get("thermal_sensor") in SENSORS, "supplemental / thermal_sensor")
    _require(row["resource_scope"] in SCOPES, "resource_scope")
    _require(0 < int(row["repeat"]) <= int(row["index"]), "repeat")
    params = json.loads(row["params"])
    _require(isinstance(params, dict) and isinstance(params.get("model"), str), "params")
    for key, value in params.items():
        _require(re.fullmatch("[a-z0-9_]+", key) and (
            type(value) is bool or type(value) in (int, float) and math.isfinite(value)
            or isinstance(value, str) and re.fullmatch("[a-zA-Z0-9_.,-]+", value)), "params")
    scores = json.loads(row["quality"] or "[]")
    _require(isinstance(scores, list) and len(scores) == int(row["quality_count"]), "quality_count")
    if scores:
        digests = json.loads(row["prediction_sha256"])
        for score in scores:
            stream = str(score["channel"]) if kind == "multi-video" else "events"
            _require(score["prediction_verified"] is True and score["prediction_sha256"] == digests[stream]
                     and re.fullmatch("[0-9a-f]{64}", digests[stream]), "quality / prediction_sha256")
    if _reason(row):
        return

    _require(row["clock"] == CLOCKS[kind], "clock")
    seconds = _number(row, "window_seconds")
    requested = params.get("benchmark_seconds")
    _require(seconds > 0 and (not requested or math.isclose(seconds, requested)), "window_seconds")
    environment = json.loads(row["environment"])
    _require(all(environment.get(key) for key in ("arch", "kernel", "cpu_affinity")), "environment")
    assets = json.loads(row["assets_sha256"])
    for key in ("binary", "config", "labels", "model"):
        _require(re.fullmatch("[0-9a-f]{64}", assets[key]), "assets_sha256")
    if params.get("reid"):
        _require(re.fullmatch("[0-9a-f]{64}", assets["osnet_model"]), "osnet_model")
    if kind not in ("single-camera", "dual-camera", "camera-yuyv"):
        inputs = json.loads(row["inputs"])
        n = 2 if kind == "dual-replay" else 1
        _require(1 <= len(inputs) <= 4 if kind == "multi-video" else len(inputs) == n, "inputs")
        for i, source in enumerate(inputs):
            _require(source["channel"] == i and re.fullmatch("[0-9a-f]{64}", source["sha256"]), "input hash")
            if kind.endswith("-replay"):
                _require(re.fullmatch("[0-9a-f]{64}", source["jpeg_sequence_sha256"]), "JPEG hash")
    for key in ("cpu_percent", "rss_peak_mib", "output_fps", "detection_p99_ms", "processing_ms", "temperature_peak_c"):
        if row[key]:
            _number(row, key)
    for key in NPU:
        if row[key]:
            _require(_number(row, key) <= 100, key)
    if kind == "model-bench":
        _require(type(details["warmup_seconds"]) in (int, float), "warmup_seconds")
        warmup = _number(details, "warmup_seconds")
        _require(params.get("warmup_seconds", warmup) == warmup, "warmup_seconds")
        fps = _number(row, "model_fps")
        cores = json.loads(row["cores"])["summary"]
        _require([c["core"] for c in cores] == [0, 1, 2] and all(type(c["frames"]) is int and c["frames"] > 0
                 for c in cores) and math.isclose(fps, sum(c["frames"] for c in cores) / seconds), "model_fps")
        return
    detected, valid = int(row["detected_frames"]), int(row["valid_frames"])
    _require(0 <= detected <= valid and valid > 0 and math.isclose(
        detected / valid, _number(row, "detection_coverage")), "detection_coverage")
    if kind != "image":
        _require(math.isclose(detected / seconds, _number(row, "detection_fps")), "detection_fps")
    if kind in ("dual-replay", "dual-camera", "multi-video"):
        channels = json.loads(row["channels"])
        count = len(json.loads(row["inputs"])) if kind == "multi-video" else 2
        _require([c["id"] for c in channels] == list(range(count))
                 and all(type(c[k]) is int for c in channels for k in ("detected_frames", "valid_frames"))
                 and all(0 <= c["detected_frames"] <= c["valid_frames"] for c in channels)
                 and sum(c["detected_frames"] for c in channels) == detected
                 and sum(c["valid_frames"] for c in channels) == valid, "channels")
    quantiles = [_number(row, key) if row[key] else math.inf
                 for key in ("detection_p50_ms", "detection_p95_ms", "detection_p99_ms")]
    _require(quantiles == sorted(quantiles), "detection percentiles")


def _batches(path: Path, seen: set[str]) -> dict[str, list[dict]]:
    batches = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        _require(set(FIELDS) <= set(header) and len(set(header)) == len(header), f"{path.name} 表头")
        for row in reader:
            try:
                _require(None not in row and None not in row.values(), "CSV 列数")
                _validate(row)
                _require(row["run_id"] not in seen, "run_id 重复")
                seen.add(row["run_id"])
                batches[row["batch"]].append(row)
            except (KeyError, ValueError, TypeError, AttributeError, OverflowError) as exc:
                raise ValueError(f"{path.name} 第 {reader.line_num} 行校验失败，{exc}") from exc
    _require(batches, f"{path.name} 数据")
    for uid, rows in batches.items():
        first = rows[0]
        meta = ("matrix", "batch_status", "planned_count", "executed_count", "scenario", "kind")
        complete = len(rows) == int(first["planned_count"]) and all(r["status"] == "completed" for r in rows)
        _require(all(all(row[k] == first[k] for k in meta) and int(row["index"]) == i
                     for i, row in enumerate(rows, 1))
                 and len(rows) == int(first["executed_count"]) <= int(first["planned_count"])
                 and complete == (first["batch_status"] == "completed"), f"{path.name} 批次 {uid} 次序、状态或数量")
        last, repeat = None, 0
        for row in rows:
            try:
                start, end = (datetime.fromisoformat(row[k]) for k in ("started_at", "finished_at"))
            except ValueError as exc:
                raise ValueError(f"{path.name} 批次 {uid} 第 {row['index']} 项时间格式有误") from exc
            _require(start.tzinfo and end.tzinfo and start <= end and (last is None or last <= start),
                     f"{path.name} 批次 {uid} 时间或重叠")
            _require(int(row["repeat"]) in (repeat, repeat + 1), f"{path.name} 批次 {uid} 重复序号")
            repeat = int(row["repeat"])
            last = end
    return batches


def _metric(group: list[dict], key: str, *, span: bool = False) -> str:
    if not group or not all(r[key] for r in group):
        return "—"
    values = [_number(r, key) for r in group]
    fmt = ".2%" if key == "detection_coverage" else ".3f" if key.endswith("_fps") else ".2f"
    result = format(median(values), fmt)
    if span and len(group) > 1:
        result += f"（{min(values):{fmt}}–{max(values):{fmt}}）"
    return result


def _batch_table(rows: list[dict]) -> list[str]:
    # Group by measurement scope, not by the measured CPU or sensor values.
    # Keep derived fields separate from the CSV used for raw log audits.
    rows = [row.copy() for row in rows]
    for row in rows:
        extra = json.loads(row["supplemental"] or "{}")
        row["thermal_sensor"] = extra.get("thermal_sensor")
        row["warmup_seconds"] = extra.get("warmup_seconds")
    first = rows[0]
    name = first["matrix"] or "custom"
    params = [json.loads(r["params"]) for r in rows]
    if first["kind"] == "model-bench":
        for config, row in zip(params, rows, strict=True):
            if row["warmup_seconds"] is not None:
                config["warmup_seconds"] = row["warmup_seconds"]
    varied = sorted(k for k in set().union(*params) if len({p.get(k) for p in params}) > 1)

    def parameters(keys: list[str], p: dict) -> str:
        return " ".join(f"{k}={str(p[k]).lower() if type(p[k]) is bool else p[k]}"
                        for k in keys if k in p) or "固定配置"

    main = [k for k in KEY_PARAMS if k not in varied and (k != "osnet_model" or any(p.get("reid") for p in params))]
    start = datetime.fromisoformat(first["started_at"]).astimezone(timezone.utc)
    # A matrix can be measured again and can appear in several CSVs. Anchor
    # citations to the immutable batch, independent of the input file order.
    lines = [f'<a id="batch-{first["batch"]}"></a>', "",
             f"### {name} · {start:%Y-%m-%d %H:%M:%S} UTC", "",
             f"`{first['scenario']}` · 批次 `{first['batch']}` · {first['batch_status']}"
             f"（执行 {len(rows)}/{first['planned_count']}） · 时钟 `{CLOCKS[first['kind']]}`",
             "", f"`{parameters(main, params[0])}`", ""]
    changes = [k for k in CONDITIONS[1:] if len({r.get(k) for r in rows}) > 1]
    if changes:
        lines += [f"批内还存在差异，见 `{'、'.join(changes)}`。", ""]
    if first["batch_status"] != "completed":
        lines += ["批次未完整通过。仅列各次观测，不合并重复。", ""]
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row.get(k) for k in CONDITIONS)
        # Partial batches, warnings and missing verification must remain visible.
        if first["batch_status"] != "completed" or _reason(row):
            key += (row["run_id"],)
        groups[key].append(row)
    columns = {"detection_fps": "检测 FPS", "detection_p99_ms": "检测 P99 ms",
               "detection_coverage": "覆盖率", "output_fps": "输出 FPS"}
    if first["kind"] == "model-bench":
        columns = {"model_fps": "模型 FPS"}
    elif first["kind"] == "image":
        columns = {"processing_ms": "处理 ms"}
    elif first["kind"].startswith("dual-"):
        columns["output_fps"] = "预览 FPS"
    lines += [f"| 批内序号 | 变化参数 | {' | '.join(columns.values())} | 达标轮数或排除原因 |",
              "|---|---|" + "---:|" * (len(columns) + 1)]
    resources = []
    for group in groups.values():
        ids = ", ".join(r["index"] for r in group)
        config = parameters(varied, params[int(group[0]["index"]) - 1])
        reason = _reason(group[0])
        included = [] if reason else group
        cells = [_metric(included, k, span=k in ("model_fps", "detection_fps", "detection_p99_ms", "processing_ms"))
                 for k in columns]
        checks = [r["thresholds_passed"] for r in included]
        passed = f"{checks.count('true')}/{len(checks)}" if checks and all(checks) else "—"
        lines.append(f"| {ids} | `{config}` | {' | '.join(cells)} | {reason or passed} |")
        if included and any(r[k] for r in included for k in (*NPU, "cpu_percent", "rss_peak_mib", "temperature_peak_c")):
            source = group[0]
            npu = " / ".join(_metric(group, k) for k in NPU)
            resources.append(f"| {ids} | {SCOPES[source['resource_scope']]} | {_metric(group, 'cpu_percent')} "
                             f"| {npu} | {_metric(group, 'rss_peak_mib')} | {SENSORS[source['thermal_sensor']]} "
                             f"| {_metric(group, 'temperature_peak_c')} |")
    if resources:
        lines += ["", "| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |",
                  "|---|---|---:|---:|---:|---|---:|", *resources]
    return lines + [""]


def render(paths: list[Path]) -> str:
    """Summarize complete observations per batch, retaining file and row provenance."""
    _require(paths and len({p.name for p in paths}) == len(paths), "CSV 文件名或重复输入")
    seen, batch_ids, matrix_names = set(), set(), set()
    totals = Counter()
    summary = ["# 实验矩阵逐项汇总", "",
               "由 `test.tools.summarize_metrics` 生成。按文件、批次、完整参数、输入与程序摘要、环境和计时口径分组。"
               "批内序号对应 CSV 的 `index`，与 `batch` 一起定位 `run_id`。表格只展开变化参数和部分固定参数。", "",
               "| CSV | 矩阵 | 批次 | 运行 | 完成 | 纳入读数 | partial | failed | 其他 | 评分份数 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    excluded, sections = [], []
    for path in sorted(paths, key=lambda p: p.name):
        _require(re.fullmatch(r"[\w.-]+\.csv", path.name), "CSV 文件名")
        batches = _batches(path, seen)
        _require(not batch_ids.intersection(batches), "重复批次")
        batch_ids.update(batches)
        rows = [r for group in batches.values() for r in group]
        names = {r["matrix"] for r in rows if r["matrix"]}
        matrix_names.update(names)
        counts = Counter(r["status"] for r in rows)
        counts["eligible"] = sum(not _reason(r) for r in rows)
        counts["scores"] = sum(int(r["quality_count"]) for r in rows)
        totals.update(counts)
        other = counts["cancelled"] + counts["timeout"]
        summary.append(f"| `{path.name}` | {len(names)} | {len(batches)} | {len(rows)} "
                       f"| {counts['completed']} | {counts['eligible']} | {counts['partial']} "
                       f"| {counts['failed']} | {other} | {counts['scores']} |")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        sections += [f"## {path.name}", "", f"SHA-256 `{digest}`", ""]
        for group in sorted(batches.values(), key=lambda g: (g[0]["scenario"], g[0]["matrix"])):
            sections += _batch_table(group)
            for row in group:
                if reason := _reason(row):
                    excluded.append(f"| `{path.name}` | {row['matrix'] or 'custom'} | {row['index']} "
                                    f"| `{row['run_id']}` | {reason} |")
    summary += [f"| 合计 | {len(matrix_names)} | {len(batch_ids)} | {len(seen)} | {totals['completed']} "
                f"| {totals['eligible']} | {totals['partial']} | {totals['failed']} "
                f"| {totals['cancelled'] + totals['timeout']} | {totals['scores']} |", "",
                "矩阵按非空名称去重。计入读数需运行完成、窗口完整、退出码为 0、无测量错误或警告且有运行后核验。"
                "达标轮数只看明确的性能判定，未达标的有效观测仍保留。其他状态包括取消和超时。评分份数只计条目。", "",
                "同组取各轮统计量的中位数，括号为最小至最大。覆盖率按每轮检测帧数除以有效帧数。"
                "双路和多路 FPS 为各路合计，双路输出指本地预览。实摄只能观察趋势，单轮与不同计时起点的结果不能推断稳定收益。", "",
                "资源表按批内序号对应上一表，只列有读数的组。进程 CPU 的 100% 对应一核。单路 MJPEG 的进程 CPU 取全程，"
                "双路按资源采样范围统计。NPU 各核取每轮采样均值，RSS 和温度取每轮峰值。"
                "SoC 与所有可读温区分列来源。缺项显示 —，不补零。", ""]
    if excluded:
        summary += ["## 不纳入读数的运行", "", "| CSV | 矩阵 | 序号 | 运行编号 | 原因 |",
                    "|---|---|---:|---|---|", *excluded, ""]
    return "\n".join(summary + sections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+", help="一份或多份不重复的 matrix_evidence CSV")
    out = parser.add_mutually_exclusive_group(required=True)
    out.add_argument("--output", type=Path, help="新 Markdown 文件，不覆盖已有文件")
    out.add_argument("--check", type=Path, help="只读核对已生成的 Markdown")
    args = parser.parse_args(argv)
    try:
        text = render(args.csv)
        if args.check:
            if args.check.read_bytes() != text.encode("utf-8"):
                parser.error(f"汇总已过期或内容不符，{args.check}")
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
