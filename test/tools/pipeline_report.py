"""Render matched scheduling, DMA input and OSNet comparisons from matrix_evidence CSV."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

from edgevision import ROOT
from edgevision.models import sha256_file
from edgevision.scenarios import _catalog, _controls, _models, _validate, matrices
from .matrix_evidence import _cases, _require

FIELDS = ("assets_sha256", "params", "channels", "cores", "quality", "stages", "inputs", "environment", "prediction_sha256")
SWEEPS = ("dual-osnet-rate", "dual-osnet-queue", "dual-osnet")
SECTIONS = ("dual-schedule", "dma-replay", "dma-camera", "dual-ptq", *SWEEPS)


def check_assets(params: dict, assets: dict, models: dict) -> None:
    """Check the actual deployment recipe even when every row shares the same wrong hash."""
    for key in ("model", "osnet_model"):
        if key == "model" or params.get("reid"):
            _require(assets[key] == models[params[key]]["sha256"], "model hash")
    detector = models[params["model"]]
    for key in ("config", "labels"):
        _require(assets[key] == sha256_file(ROOT / detector[key]), f"{key} hash")


def _quantiles(sample: dict, count: int) -> None:
    _require(sample["count"] == count and count > 0
             and 0 <= sample["p50"] <= sample["p95"] <= sample["p99"] <= sample["max"] < math.inf,
             "latency distribution")


def _detection_latency(row: dict, stages: dict, detections: int, *, dual: bool) -> None:
    sample = stages["capture_to_detection" if dual else "arrival_to_detection"]
    _quantiles(sample, detections)
    for key in ("p50", "p95", "p99"):
        _require(math.isclose(float(row[f"detection_{key}_ms"]), sample[key]), "detection percentiles")


def _channels(row: dict, data: dict, seconds: float) -> None:
    timed = bool(data["params"]["benchmark_seconds"])
    _require(row["stop_reason"] == ("duration" if timed else "eof") and row["sync_scope"] == "run",
             "dual timing scope")
    passed = True
    for source, c in zip(data["inputs"], data["channels"], strict=True):
        n, detections = c["valid_frames"], c["detected_frames"]
        _require(source["channel"] == c["id"] and 0 < detections <= n <= source["frames"]
                 and (timed or n == source["frames"]) and 0 <= c["corrected_frames"] <= detections
                 and math.isclose(c["window_seconds"], seconds)
                 and math.isclose(c["detection_fps"], detections / seconds)
                 and math.isclose(c["detection_coverage"], detections / n)
                 and 0 <= c["detection_p50_ms"] <= c["detection_p95_ms"] <= c["detection_p99_ms"] < math.inf,
                 "per-camera window or coverage")
        passed &= (c["detection_fps"] >= 29.5 and c["detection_coverage"] >= .99
                   and c["corrected_frames"] == detections and c["detection_p99_ms"] <= 150)
    # The native timed test checks each camera. Any lost events have already
    # invalidated the window. Full-file runs have no absolute speed requirement.
    _require(sum(c["corrected_frames"] for c in data["channels"]) == int(row["corrected_frames"])
             and row["thresholds_passed"] == (json.dumps(passed) if timed else ""), "timed thresholds")


def grouped(rows: list[dict], name: str) -> dict[tuple, list[dict]]:
    """Reject incomplete runs, changed background settings and unbalanced order."""
    spec = matrices()[name]
    models = _models()
    scenario = _catalog()[spec["scenario"]]
    controls, defaults = _controls(scenario["kind"], models)
    fixed_params = defaults | scenario["params"] | spec["params"]
    repeats = 2 if name == "dual-ptq" or name in SWEEPS else 4
    cases = _cases(spec, repeats)
    group = defaultdict(list)
    order = (cases + cases[::-1]) * (repeats // 2)
    _require(len(rows) == len(order) == len({r["run_id"] for r in rows}), "distinct trials")
    baseline = previous_end = None
    for i, (row, case) in enumerate(zip(rows, order), 1):
        _require(row["matrix"] == name and row["scenario"] == spec["scenario"] and int(row["index"]) == i
                 and int(row["planned_count"]) == int(row["executed_count"]) == len(order)
                 and row["batch_status"] == row["status"] == row["native_status"] == "completed"
                 and int(row["exit_code"]) == 0
                 and row["post_run_verified"] == row["window_complete"] == "true"
                 and row["measurement_error"] == "false" and int(row["warning_count"]) == 0,
                 "complete verified measurements")
        data = {key: json.loads(row[key]) if row[key] else None for key in FIELDS}
        params = data["params"]
        # The archived ReID comparison predates configurable queue depth,
        # post-inference expiration counters and per-endpoint diagnostics.
        legacy = (name in {"dual-osnet-rate", "dual-osnet"} and "osnet_queue_depth" not in params
                  and all("osnet_stale" not in c for c in data["channels"]))
        if legacy:
            params["osnet_queue_depth"] = 8
        data["legacy_crops"] = legacy
        _validate(params, controls, models)
        _require(params == fixed_params | case and row["kind"] == scenario["kind"]
                 and int(row["repeat"]) == 1 + (i - 1) // len(cases), "case parameters")
        assets = data["assets_sha256"]
        check_assets(params, assets, models)
        seconds = float(row["window_seconds"])
        _require(row["resource_scope"] == ("window" if params["benchmark_seconds"] else "run") and seconds > 0
                 and (not params["benchmark_seconds"] or math.isclose(seconds, params["benchmark_seconds"])),
                 "timing window")
        start, end = (datetime.fromisoformat(row[k]) for k in ("started_at", "finished_at"))
        required = params["warmup_seconds"] + seconds
        _require(start.tzinfo and end.tzinfo and (previous_end is None or previous_end <= start)
                 and required <= float(row["process_seconds"]) <= float(row["elapsed_seconds"]) < math.inf
                 and (end - start).total_seconds() + .001 >= required, "serial trial timing")
        previous_end = end
        fixed = (row["batch"], row["clock"], data["environment"], data["inputs"], round(seconds, 6), legacy,
                 {k: v for k, v in params.items() if k not in case},
                 {k: v for k, v in assets.items() if k not in case and not (k == "osnet_model" and "reid" in case)})
        _require(baseline is None or fixed == baseline, "fixed conditions")
        baseline = fixed
        n, detections = int(row["valid_frames"]), int(row["detected_frames"])
        _require(0 < detections <= n and math.isclose(detections / seconds, float(row["detection_fps"]))
                 and math.isclose(detections / n, float(row["detection_coverage"])), "detection totals")
        dual = scenario["kind"] == "dual-replay"
        _detection_latency(row, data["stages"], detections, dual=dual)
        if not dual:
            sample = data["stages"]["npu_input"]
            _quantiles(sample, detections)
            _require(row["clock"] == "arrival" and (name == "dma-camera" or len(data["inputs"]) == 1)
                     and 0 <= int(row["corrected_frames"]) <= detections,
                     "input submissions")
        else:
            cores = data["cores"]
            _require(row["clock"] == "source_timestamp" and len(data["inputs"]) == len(data["channels"]) == 2
                     and [c["id"] for c in data["channels"]] == [0, 1]
                     and sum(c["valid_frames"] for c in data["channels"]) == n
                     and [c["core"] for c in cores["summary"]] == [0, 1, 2]
                     and set(cores["core_detections"]) <= {"0", "1", "2"}
                     and all(0 <= cores["core_detections"].get(str(i), 0) <= core["detections"]
                             for i, core in enumerate(cores["summary"]))
                     and (params["reid"] or not cores["summary"][2]["osnet_runs"])
                     and (params["schedule"] == "shared" or not cores["summary"][2]["detections"])
                     and sum(cores["core_detections"].values()) == detections
                     and sum(c["detected_frames"] for c in data["channels"]) == detections
                     and all(c["osnet_runs"] == 0 for c in cores["summary"][:2])
                     and sum(c["osnet_runs"] for c in data["channels"]) == cores["summary"][2]["osnet_runs"],
                     "worker counts")
            _channels(row, data, seconds)
        group[tuple(case.values())].append(row | data)
    return group


def _mid(group: list[dict], field: str, digits: int = 2) -> str:
    def value(row: dict) -> float:
        for key in field.split("."):
            row = row[key]
        number = float(row)
        _require(math.isfinite(number), "finite measurement")
        return number

    return f"{median(map(value, group)):.{digits}f}"


def _range(values: list[float], digits: int = 0) -> str:
    return f"{min(values):.{digits}f}–{max(values):.{digits}f}"


def _schedule(groups: dict) -> list[str]:
    lines = ["## 双路调度", "",
             "每项预热 2 秒、测量 10 秒。每组 4 次，Web 和预览关闭。单值是 4 个窗口各自统计量的中位数。"
             "各核 YOLO 按窗口内帧计，OSNet 按全程调用计，包含预热。", "",
             "| 调度 | ReID | 总检测 FPS | 最小–最大 | 检测 P99 ms | 各核 YOLO 帧数中位数 | OSNet 次数 | 进程 CPU % |",
             "|---|---|---:|---:|---:|---|---:|---:|"]
    for (schedule, reid), group in groups.items():
        cores = " / ".join(f"{median(r['cores']['core_detections'].get(str(i), 0) for r in group):g}"
                           for i in range(3))
        runs = _range([r["cores"]["summary"][2]["osnet_runs"] for r in group])
        span = _range([float(r["detection_fps"]) for r in group], 2)
        lines.append(f"| {schedule} | {'开' if reid else '关'} | {_mid(group, 'detection_fps')} | {span} "
                     f"| {_mid(group, 'detection_p99_ms')} | {cores} | {runs} | {_mid(group, 'cpu_percent')} |")
    lines += ["", "检测帧数与有效帧数为 4 轮合计。性能达标按每路 FPS、覆盖率、校正数、检测 P99 和日志完整性判断。"
              "NPU 负载取各轮采样均值的中位数，RSS 取各轮峰值的中位数。采样缺失时留空。", "",
              "| 调度 | ReID | 检测帧 / 有效帧 | 达标轮次 | NPU 0 / 1 / 2 负载 % | RSS MiB |",
              "|---|---|---:|---:|---|---:|"]
    for (schedule, reid), group in groups.items():
        def resource(key: str) -> str:
            return _mid(group, key) if all(r[key] for r in group) else "—"

        total = sum(int(r["valid_frames"]) for r in group)
        done = sum(int(r["detected_frames"]) for r in group)
        passed = sum(r["thresholds_passed"] == "true" for r in group)
        loads = " / ".join(resource(f"npu{i}_percent") for i in range(3))
        lines.append(f"| {schedule} | {'开' if reid else '关'} | {done} / {total} | {passed} / {len(group)} "
                     f"| {loads} | {resource('rss_peak_mib')} |")
    return lines


def _dma(sections: dict) -> list[str]:
    lines = ["## RKNN 输入提交", "",
             "每项预热 3 秒、测量 20 秒，按 FD、CPU、CPU、FD 顺序跑两遍。单路输入使用两个单核 Context（掩码 1、2）。"
             "每行列出 4 个窗口的统计量中位数，括号为各窗口 P50 的最小值与最大值，样本数为 4 次 Trace 在计量窗口的合计。"
             "单路进程 CPU 按全程计，包含预热。实摄每次捕获的画面不同，回放才有逐帧相同的输入。", "",
             "| 来源 | 提交 | 样本 | 提交 P50 ms | 提交 P95 ms | 提交 P99 ms | 检测 FPS | 检测 P99 ms | 进程 CPU % |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, label in (("dma-replay", "回放"), ("dma-camera", "实摄")):
        for (copy,), group in sections.get(name, {}).items():
            samples = sum(r["stages"]["npu_input"]["count"] for r in group)
            low_high = _range([r["stages"]["npu_input"]["p50"] for r in group], 3)
            latency = (f"{_mid(group, 'stages.npu_input.p50', 3)}（{low_high}）"
                       f" | {_mid(group, 'stages.npu_input.p95', 3)} | {_mid(group, 'stages.npu_input.p99', 3)}")
            lines.append(f"| {label} | {'CPU 上传' if copy else 'FD 绑定'} | {samples} | {latency} "
                         f"| {_mid(group, 'detection_fps')} | {_mid(group, 'detection_p99_ms')} "
                         f"| {_mid(group, 'cpu_percent')} |")
    return lines


def _check_rates(q: dict) -> None:
    hits, gt, predictions = q["true_positives"], q["ground_truth"], q["predictions"]
    _require(all(type(n) is int for n in (hits, gt, predictions)) and gt > 0 and 0 <= hits <= min(gt, predictions)
             and hits + q["false_negatives"] == gt and hits + q["false_positives"] == predictions
             and math.isclose(hits / gt, q["recall"])
             and math.isclose(2 * hits / (gt + predictions), q["f1"]), "detection totals and rates")
    if q["mode"] in ("tracking", "global"):
        # Historical CSV stores full precision IDF1 but omits IDTP. Recover
        # the integer count, which is distinct from frame-level greedy matches.
        value = q["idf1"]
        _require(type(value) in (int, float) and 0 <= value <= 1, "IDF1 range")
        count = value * (gt + predictions) / 2
        idtp = q.get("idtp", round(count))
        _require(type(idtp) is int and 0 <= idtp <= min(gt, predictions)
                 and math.isclose(count, idtp, rel_tol=0, abs_tol=1e-8)
                 and q.get("idfp", predictions - idtp) == predictions - idtp
                 and q.get("idfn", gt - idtp) == gt - idtp, "IDF1 identity counts")


def _scores(row: dict) -> dict:
    """Join each observation to the input, predictions and one scoring protocol."""
    scores = {score["mode"]: score for score in row["quality"]}
    _require("global" in scores and len(scores) == len(row["quality"]), "one score per mode")
    protocol = ("truth_sha256", "source_binding", "confidence", "iou", "allow_missing", "stretch",
                "ground_truth", "labeled_frames", "missing_scored_as_empty")
    for q in scores.values():
        _require(q["prediction_verified"] is True and q["prediction_sha256"] == row["prediction_sha256"]["events"]
                 and set(q["source_binding"]) == {"0", "1"}, "bound identity scores")
        _require(all(q[k] == scores["global"][k] for k in protocol)
                 and q["allow_missing"] and not q["stretch"] and q["confidence"] == .25 and q["iou"] == .5,
                 "matching thresholds and labels")
        for i, source in enumerate(row["inputs"]):
            binding = q["source_binding"][str(i)]
            _require(source["channel"] == i and binding["verified"] is True
                     and binding["manifest_evidence"] == "experiment"
                     and binding["manifest_sha256"] == source["sha256"]
                     and binding["jpeg_sequence_sha256"] == source["jpeg_sequence_sha256"], "score input")
        _check_rates(q)
    return scores


def _detector(groups: dict) -> list[str]:
    lines = ["## 双路 COCO 检测器量化对照", "",
             "每个检测器 6 个完整回放窗口，轮换三种权重的全部排列。保持共享调度和 OSNet FP16，"
             "从首帧到 EOF，Web 上限 8 对/秒。检测统计以行人为目标，阈值 0.25，IoU 0.5。"
             "按全部标注时刻评分，未检测帧按空结果处理。这里测的是整条业务链。", "",
             "表中给出各窗口统计量的中位数。缺帧按两路缺少检测结果的标注帧总数计。"
             "局部与全局 IDF1 分别使用各路 ByteTrack 编号和 OSNet 关联后的全局编号。", "",
             "| COCO 640 | 双路检测 FPS | 检测 P99 ms | 帧覆盖率 | 缺帧 | 行人召回率 | 行人 F1 | 局部 IDF1 | 全局 IDF1（范围） |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    baseline = None
    for (model,), group in groups.items():
        _require(len(group) == 6, "six trials per detector")
        for r in group:
            scores = _scores(r)
            _require(set(scores) == {"detection", "tracking", "global"} and r["stop_reason"] == "eof",
                     "full annotated detector comparison")
            q = scores["global"]
            fixed = (q["truth_sha256"], q["labeled_frames"], q["ground_truth"], q["source_binding"])
            _require(baseline is None or fixed == baseline, "same detector labels")
            baseline = fixed
            r.update(scores)
        scope = _range([r["global"]["idf1"] for r in group], 4)
        coverage = median(float(r["detection_coverage"]) for r in group)
        lines.append(f"| {model.removeprefix('yolo26s_coco_')} | {_mid(group, 'detection_fps')} "
                     f"| {_mid(group, 'detection_p99_ms')} | {coverage:.2%} "
                     f"| {_mid(group, 'detection.missing_scored_as_empty', 1)} | {_mid(group, 'detection.recall', 4)} "
                     f"| {_mid(group, 'detection.f1', 4)} | {_mid(group, 'tracking.idf1', 4)} "
                     f"| {_mid(group, 'global.idf1', 4)}（{scope}） |")
    return lines


def _identity(sections: dict) -> list[str]:
    lines = ["## 双路行人身份压力检查", "",
             "每种配置正序、逆序各一次，按原始窗口分别列出。真实检测与 OSNet 调用计至文件末尾。"
             "首次分配 P50 只统计获得全局 ID 的局部轨迹，从首次带局部 ID 的源帧开始计时。"
             "队列列依次为已满被替换、排队过期和推理后过期的裁剪数。"
             "关联检查按标注中的关系条数计，同一帧或行人可多次参与。", "",
             "| 变量 | 轮次 | 检测帧 | OSNet 次数 | 队列替换 / 过期 / 推理后过期 | 首次分配 P50 ms | 全局 IDF1 | 正确 / 错误 / 缺失 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    baseline = None
    for name in SWEEPS:
        for (value,), group in sections.get(name, {}).items():
            label = (f"间隔 {value} ms" if name == "dual-osnet-rate" else
                     f"队列 {value} 槽" if name == "dual-osnet-queue" else value.removeprefix("osnet_x0_25_"))
            for row in group:
                q = _scores(row)["global"]
                fixed = (row["inputs"], row["environment"], row["assets_sha256"]["binary"],
                         row["assets_sha256"]["model"], q["truth_sha256"], q["confidence"], q["iou"],
                         q["labeled_frames"], q["ground_truth"], q["allow_missing"], q["stretch"],
                         {k: sum(counts.values()) for k, counts in q["link_groups"].items()})
                _require(baseline is None or fixed == baseline, "matched identity trials")
                baseline = fixed
                counts = [sum(x[field] for x in q["link_groups"].values()) for field in ("correct", "wrong", "missing")]
                channels = row["channels"]
                endpoints = q["missing_endpoints"]
                _require(sum(counts) > 0 and ((row["legacy_crops"] and not endpoints)
                         or counts[2] <= sum(endpoints.values()) <= 2 * counts[2]), "missing link endpoints")
                runs = sum(c["osnet_runs"] for c in channels)
                drops = [sum(c["drops"][key] for c in channels) for key in ("crop_queue_replaced", "crop_queue_expired")]
                stale = "—" if row["legacy_crops"] else sum(c["osnet_stale"] for c in channels)
                stage = row["stages"].get("first_assignment", {})
                if stage:
                    _quantiles(stage, stage["count"])
                first = stage.get("p50")
                delay = "—" if first is None else f"{first:.1f}"
                lines.append(f"| {label} | {int(row['repeat'])} | {int(row['detected_frames'])} | {runs} "
                             f"| {' / '.join(map(str, [*drops, stale]))} | {delay} | {q['idf1']:.4f} "
                             f"| {' / '.join(map(str, counts))} |")
    return lines


def render(rows: list[dict]) -> str:
    grouped_rows = {n: grouped([r for r in rows if r["matrix"] == n], n)
                    for n in SECTIONS if any(r["matrix"] == n for r in rows)}
    _require(grouped_rows, "known matrix")
    selected = [r for r in rows if r["matrix"] in SECTIONS]
    _require(len({r["run_id"] for r in selected}) == len(selected), "unique run IDs")
    _require(len({json.loads(r["prediction_sha256"])["events"] for r in selected}) == len(selected),
             "distinct prediction logs")
    parts = [["# RK3588 调度、输入绑定与身份关联", "",
              "各项从实验 CSV 独立核对参数、输入摘要、权重、执行顺序、计量窗口与样本数。"
              "P99 的跨次中位数只表示典型一次的尾延迟。每一轮的 P50、P95、P99 保存在 CSV 中。"]]
    if "dual-schedule" in grouped_rows:
        parts.append(_schedule(grouped_rows["dual-schedule"]))
    if any(n.startswith("dma-") for n in grouped_rows):
        parts.append(_dma(grouped_rows))
    if "dual-ptq" in grouped_rows:
        parts.append(_detector(grouped_rows["dual-ptq"]))
    if any(n in SWEEPS for n in grouped_rows):
        parts.append(_identity(grouped_rows))
    return "\n\n".join("\n".join(lines) for lines in parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8", newline="") as stream:
            result = render(list(csv.DictReader(stream)))
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result)
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
