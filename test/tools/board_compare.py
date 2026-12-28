"""Compare archived RK3588 captures without opening a camera, model, or source image."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
from typing import Any

from edgevision import metrics
from edgevision.measurements import Distribution, parse_object, ratio, read_object, rows
from edgevision.models import sha256_file


SHARED = tuple(f"shared-{n}" for n in range(1, 4))
WEB = tuple(f"web-{n}" for n in range(1, 4))
SINGLES = {"single": "trace", "camera": "camera-trace", "web-single": "webtrace"}
RATES = ("capture_fps", "detection_fps", "prediction_fps", "output_fps", "detection_coverage", "drop_rate")
COUNTS = ("valid_frames", "detected_frames", "corrected_frames", "prediction_frames", "output_frames")
SAMPLES = ("cpu_percent", "system_cpu_percent", "npu0_percent", "npu1_percent", "npu2_percent",
           "rss_peak_mib", "temperature_peak_c")
PERCENTILES = ("p50", "p95", "p99")
ASSOCIATION = ("first_assignment", "detection_to_first_assignment", "feature_to_association",
               "detection_to_association", "association_age", "osnet")
TIME_FIELDS = ("detection_ms", "track_ms", "source_to_track_ms")
DUAL_STAGES = ("decode_ms", "queue_ms", "rga_ms", "input_bind_ms", "rknn_run_ms",
               "output_get_ms", "rknn_ms", "postprocess_ms", "reorder_ms")


def _pick(data: dict, keys: tuple[str, ...]) -> dict:
    return {k: data.get(k) for k in keys}


def _latency(data: dict | None) -> dict | None:
    if not data or not data.get("count"):
        return None
    return _pick(data, ("count", *PERCENTILES))


def _first(path: Path) -> dict:
    with path.open("rb") as stream:
        return parse_object(stream.readline(2 << 20), path.name)


def _signature(detections: list[dict]) -> tuple:
    """Compare the exact decoded numbers as a multiset, including duplicate boxes."""
    if not isinstance(detections, list):
        raise ValueError("detections must be a list")
    boxes = []
    for item in detections:
        cls, score = item["class_id"], item["score"]
        box = item.get("det_xyxy", item.get("bbox"))
        if (type(cls) is not int or cls < 0 or not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in (*box, score))
                or not 0 <= score <= 1 or box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError("invalid decoded detection")
        boxes.append((cls, *box, score))
    return tuple(sorted(boxes))


@dataclass
class Observations:
    # These fields are transient. The report never embeds an input name, box or identity.
    sources: tuple[str | None, ...]
    boxes: dict[tuple[int, int], tuple] = field(default_factory=dict)
    window: set[tuple[int, int]] = field(default_factory=set)
    rois: dict[tuple[int, int], tuple] = field(default_factory=dict)

    def add(self, camera: int, sequence: int, detections: list[dict], counted: bool,
            roi: list[int] | None = None) -> None:
        key = camera, sequence
        if (type(camera) is not int or not 0 <= camera < len(self.sources)
                or type(sequence) is not int or sequence < 0 or type(counted) is not bool or key in self.boxes):
            raise ValueError("invalid or duplicate camera/source sequence")
        self.boxes[key] = _signature(detections)
        if roi is not None:
            if (not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi)
                    or min(roi[:2]) < 0 or min(roi[2:]) <= 0):
                raise ValueError("invalid stabilization ROI")
            self.rois[key] = tuple(roi)
        if counted:
            self.window.add(key)


def overlap(left: Observations, right: Observations) -> list[dict]:
    if len(left.sources) != len(right.sources):
        raise ValueError("different camera counts")
    result = []
    for camera, (a, b) in enumerate(zip(left.sources, right.sources)):
        if a and b and a != b:
            raise ValueError(f"camera {camera} replay input references differ")
        before = {k for k in left.boxes if k[0] == camera}
        after = {k for k in right.boxes if k[0] == camera}
        common = before & after
        window = common & left.window & right.window
        changed = {k for k in common if left.boxes[k] != right.boxes[k]}
        known = common & left.rois.keys() & right.rois.keys()
        same = {k for k in known if left.rois[k] == right.rois[k]}
        result.append({
            "camera_id": camera, "same_input_reference": True if a and b else None,
            "before": len(before), "after": len(after), "before_only": len(before - after),
            "after_only": len(after - before), "common": len(common), "identical": len(common - changed),
            "different": len(changed), "common_nonempty": sum(bool(left.boxes[k] or right.boxes[k]) for k in common),
            "window_common": len(window), "window_identical": len(window - changed),
            "roi": {"known": len(known), "same": len(same), "same_and_identical": len(same - changed),
                    "changed": len(known - same), "changed_and_different": len((known - same) & changed)}
                   if known else None,
            "first_difference_sequence": min((seq for _, seq in changed), default=None),
        })
    return result


def _base(data: dict, paths: dict[str, Path]) -> dict:
    if not data["window_complete"] or data["native_status"] not in (None, "completed"):
        raise ValueError("incomplete measurement or unusable trace")
    samples = data.get("sample_counts", {})
    return {
        "clock": data["clock"], "window_seconds": data["window_seconds"],
        "warning_count": len(data["warnings"]),
        "resource_scope": data.get("resource_scope", "run"),
        "resources": {**_pick(data, SAMPLES),
                      "process_cpu_percent_run": data["cpu_percent"] if data["clock"] == "arrival" else None,
                      "sample_counts": {k: samples[k] for k in SAMPLES if k in samples}},
        "sha256": {role: sha256_file(path) for role, path in paths.items()},
    }


def _dual_rates(raw: dict, channel: dict, benchmark: float) -> dict:
    """Early summaries logged duration only for fixed windows and full-run preview counts."""
    seconds = channel.get("window_seconds") or benchmark
    if not seconds:
        # For EOF the native denominator is the measured source span plus one
        # average source period, independently for each camera.
        seconds = ratio(raw["inferred"], raw.get("detection_fps"))
    result = {**_pick(channel, (*COUNTS, *RATES)), "window_seconds": seconds}
    if result["capture_fps"] is None:
        result["capture_fps"] = ratio(raw["valid_source_frames"], seconds)
    for name, source in (("prediction", "predicted_frames"), ("output", "preview_frames")):
        if result[f"{name}_frames"] is None and raw.get(source) == 0:
            result[f"{name}_frames"] = 0
            result[f"{name}_fps"] = ratio(0, seconds)
    return result


def _dual(folder: Path) -> tuple[dict, Observations]:
    events = folder / "events.jsonl"
    meta, native = _first(events), read_object(folder / "summary.json")
    if (len(meta["sources"]) != 2 or any(s["source"] != "paced_replay" for s in meta["sources"])
            or meta.get("coordinates") != "original_xyxy" or not meta["reid"] or meta["schedule"] != "shared"):
        raise ValueError("expected paired, paced, shared ReID replay in source pixels")
    data = metrics.analyze_output(folder, "dual-replay")
    result = _base(data, {"events": events, "summary": folder / "summary.json",
                          "samples": folder / "samples.jsonl"})
    policy = data.get("association_policy", {})
    settlement = policy.get("association_settlement")
    if settlement is not None and not re.fullmatch(r"[a-z_]{1,96}", settlement):
        raise ValueError("invalid association policy name")
    observations = Observations(tuple(s.get("input") for s in meta["sources"]))
    stages = [defaultdict(Distribution), defaultdict(Distribution)]
    # Reuse the normalizer's exact join, once more over the complete run.
    # First assignments often occur entirely in warmup and must stay separate.
    association = defaultdict(Distribution)
    all_times = metrics._AssociationTimes(association)
    methods_recorded = completion_recorded = False
    for row in rows(events):
        if row["type"] == "association":
            methods_recorded |= "method" in row
            completion_recorded |= "completed_ms" in row
            all_times.assign(row, True)
        if row["type"] != "detection":
            continue
        camera = row["camera_id"]
        observations.add(camera, row["source_sequence"], row["detections"], row["counted"])
        all_times.observe({**row, "counted": True})
        if row["counted"]:
            stage = stages[camera]
            age, track = row["capture_to_detection_ms"], row["track_ms"]
            stage["detection_ms"].add(age)
            stage["track_ms"].add(track)
            stage["source_to_track_ms"].add(age + row["reorder_ms"] + track)
            for key in DUAL_STAGES:
                stage[key].add(row.get(key))
    channels = []
    for index, (raw, channel) in enumerate(zip(native["channels"], data["channels"])):
        item = _dual_rates(raw, channel, meta["benchmark_seconds"])
        item.update(id=index, **{key: _latency(stages[index][key].summary()) for key in (*TIME_FIELDS, *DUAL_STAGES)})
        item["counters_run"] = _pick(raw, ("capture_queue_replaced", "sync_dropped", "decode_pool_dropped",
                                           "detection_queue_replaced", "osnet_runs", "osnet_stale",
                                           "crop_pool_dropped", "crop_queue_expired", "association_events"))
        channels.append(item)
    result.update({
        "channels": channels, "warmup_seconds": meta.get("warmup_seconds"),
        "detection_fps": data["detection_fps"], "detection_coverage": data["detection_coverage"],
        "thresholds_passed": data["thresholds_passed"], "web_output_fps": data["web_output_fps"],
        "web_requested_fps": meta.get("web_fps"),
        "core_detections": {str(i): data["core_detections"].get(str(i), 0) for i in range(3)},
        "sync_run": _pick(data, ("sync_p50_ms", "sync_p95_ms", "sync_p99_ms", "sync_max_ms")),
        "association_policy": policy or None,
        "association_window_ms": {k: _latency(data["stages"].get(k)) for k in ASSOCIATION},
        "association_run_ms": {k: _latency(association[k].summary()) for k in ASSOCIATION[:4]},
        "method_recorded": methods_recorded, "feature_completion_recorded": completion_recorded,
        "unmatched_associations_run": all_times.unmatched, "out_of_order_run": all_times.out_of_order,
        "censored_assignments_window": data["censored_assignments"],
    })
    if result["window_seconds"] is None and channels[0]["window_seconds"] == channels[1]["window_seconds"]:
        result["window_seconds"] = channels[0]["window_seconds"]
    return result, observations


def _single(root: Path, name: str) -> tuple[dict, Observations]:
    events, trace = root / f"{name}.jsonl", root / SINGLES[name]
    config = read_object(trace / "config.json")
    meta, native = _first(events), metrics.last_summary(events)
    live = name == "camera"
    if meta["source"] != ("v4l2" if live else "paced_replay"):
        raise ValueError("single source does not match capture mode")
    args, bench = config.get("arguments", {}), config.get("benchmark", {})
    warmup = float(bench.get("warmup", args.get("--warmup-seconds", 0)))
    seconds = float(bench.get("seconds", args.get("--benchmark-seconds", 0)))
    if not seconds > 0:
        raise ValueError("single run requires a recorded benchmark window")
    start = native["capture_origin_ms"] + 1000 * warmup
    params = {"trace": True, "warmup_seconds": warmup, "benchmark_seconds": seconds,
              "detect_fps": meta.get("detect_fps", 0)}
    data = metrics.analyze_output(trace, "single-camera" if live else "single-replay", params, events=events)
    result = _base(data, {"events": events, "config": trace / "config.json", "trace": trace / "trace.bin",
                          "samples": trace / "samples.jsonl"})
    observations = Observations((meta.get("input"),))
    source_output = Distribution()
    for row in rows(events):
        if row["type"] not in ("frame", "detection"):
            continue
        counted = start <= row["arrival_ms"] < start + seconds * 1000
        if row["type"] == "detection" and not live:
            stabilization = row.get("stabilization", {})
            observations.add(0, row["sequence"], row["detections"], counted,
                             stabilization.get("roi") if stabilization.get("enabled") else None)
        if row["type"] == "frame" and counted:
            source_output.add(row.get("output_latency_ms"))
    tr = data["trace"]
    result.update(_pick(data, (*RATES, *COUNTS, "snapshot_prediction_fps", "web_output_fps")))
    result.update({
        "warmup_seconds": warmup, "web_requested_fps": meta.get("web_fps"),
        "driver_sequence_gaps_run": native["source"].get("driver_sequence_gaps"),
        "detection_ms": _latency(data["stages"].get("arrival_to_detection")),
        "output_ms": _latency(data["stages"].get("arrival_to_output")),
        "source_to_output_ms": _latency(source_output.summary()),
        "track_ms": _latency(tr["stages"].get("Track")),
        "trace_capture_to_correction_ms": _latency(tr["latency"].get("correction")),
        "trace_counts": _pick(tr["counts"], ("capture", "detection", "correction", "output")),
        "trace_lost": tr["lost"], "trace_unsettled": tr["unsettled"],
    })
    return result, observations


def _image(path: Path) -> tuple[dict, Observations]:
    data = metrics.analyze_output(path.parent, "image", events=path)
    result = _base(data, {"events": path})
    result["processing_ms"] = data["processing_ms"]
    observations = Observations((None,))
    frame = _first(path)
    if frame["type"] != "frame" or frame["frame_index"] != 0:
        raise ValueError("expected a single image result")
    observations.add(0, 0, frame["detections"], True)
    result["boxes"] = len(frame["detections"])
    return result, observations


def _aggregate(runs: list[dict], *, difference: bool = False, rounds: int = 3) -> dict:
    """Reduce each scalar independently. Never pool frames or omit a missing round."""
    if rounds < 3 or len(runs) != (2 if difference else rounds):
        raise ValueError("need a pair of groups or the requested number of complete rounds")

    def combine(items: list[dict], keys: tuple[str, ...]) -> dict:
        result = {}
        for name in keys:
            values = [item.get(name) for item in items]
            if any(value is None for value in values):
                result[name] = None
            elif isinstance(values[0], dict):
                result[name] = combine(values, PERCENTILES)
            else:
                result[name] = values[1] - values[0] if difference else median(values)
        return result

    result = combine(runs, ("detection_fps", "detection_coverage", "web_output_fps"))
    result["resources"] = combine([r["resources"] for r in runs], SAMPLES)
    result["channels"] = [
        {"id": i, **combine([r["channels"][i] for r in runs], (*RATES, *TIME_FIELDS, *DUAL_STAGES))}
        for i in (0, 1)]
    result["association_window_ms"] = combine([r["association_window_ms"] for r in runs], ASSOCIATION)
    return result


def _campaign(root: Path, *, with_web: bool) -> tuple[dict, dict[str, Observations]]:
    runs = {}
    seen = {}
    runs["image"], seen["image"] = _image(root / "image.jsonl")
    for name in (*SHARED, "handoff", *WEB):
        if name in WEB and (not with_web or not (root / name).exists()):
            continue
        runs[name], seen[name] = _dual(root / name)
    for name in SINGLES:
        if name == "web-single" and (not with_web or not (root / f"{name}.jsonl").exists()):
            continue
        runs[name], observations = _single(root, name)
        if name != "camera":
            seen[name] = observations
    return runs, seen


def _binary_digests(root: Path) -> dict:
    """Use only known program names from the archived sha256sum list, never its paths."""
    path = root / "hashes.txt"
    result = {}
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                fields = line.split(maxsplit=1)
                if len(fields) != 2 or not re.fullmatch("[0-9a-f]{64}", fields[0]):
                    continue
                name = Path(fields[1].strip()).name
                if name in {"yolo_run", "camera_live", "camera_multi_live"}:
                    result[name] = fields[0]
    return result


def _rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


def compare(before: Path, after: Path) -> dict:
    """Summarize two archived campaigns. No frame pixels, host names or paths are exported."""
    if before.samefile(after):
        raise ValueError("choose distinct campaign directories")
    base, a = _campaign(before, with_web=False)
    candidate, b = _campaign(after, with_web=True)
    shared = [base[name] for name in SHARED] + [candidate[name] for name in SHARED]
    web = [candidate[name] for name in WEB if name in candidate]
    windows = {item["window_seconds"] for item in shared + web}
    warmups = {item["warmup_seconds"] for item in shared + web if item["warmup_seconds"] is not None}
    references = {o.sources for side in (a, b) for name, o in side.items() if name in SHARED + WEB}
    if (None in windows or len(windows) != 1 or len(warmups) > 1 or len(references) != 1
            or any(item["web_requested_fps"] for item in shared)
            or web and (not web[0]["web_requested_fps"] or len({r["web_requested_fps"] for r in web}) != 1)):
        raise ValueError("dual run settings or replay sources differ")
    for key in ("single", "camera"):
        for item in ([candidate[key], candidate["web-single"]] if key == "single" and "web-single" in candidate
                     else [candidate[key]]):
            if any(base[key][k] != item[k] for k in ("window_seconds", "warmup_seconds")):
                raise ValueError(f"{key} measurement windows differ")
    groups = {"before_shared": _aggregate(shared[:3]), "after_shared": _aggregate(shared[3:])}
    deltas = {"shared": _aggregate([groups["before_shared"], groups["after_shared"]], difference=True)}
    if len(web) == 3:
        groups["after_web"] = _aggregate(web)
        deltas["web"] = _aggregate([groups["after_shared"], groups["after_web"]], difference=True)
    return _rounded({
        "schema_version": 1,
        "method": {
            "units": "FPS 按帧每秒，覆盖率与丢帧率为 0–1，耗时为 ms。null 表示无可用证据。只纳入完整运行。",
            "dual": "按源帧时间计窗。检测帧率取原生摘要，输出与预测取本地预览，Web 另计发布帧对。"
                    "旧版固定窗由有效输入数除以计量秒数还原采集 FPS，EOF 由推理数与 FPS 还原时长。"
                    "旧版预览与预测全程计数为 0 时才补计量窗 0。同步误差为全程原生直方图。",
            "latency": "按各路校正帧日志取最近秩。detection_ms 为采集至检测，track_ms 为跟踪计算，"
                       "source_to_track_ms 为采集至检测加重排等待和跟踪。单路以到达代替采集。",
            "association": "window 按原检测源时间入窗，run 含预热。first_assignment 从首个可见局部行人框源时刻"
                           "算至首次关联，detection_to_first_assignment 从该框检测完成算起。老版未记录 method，"
                           "以首条关联为准。缺少特征完成时间时不计算 feature_to_association。",
            "single": "业务窗以 arrival_ms 为准。output_ms 从到达起算，source_to_output_ms 使用源时间。"
                      "预测指有非空轨迹的预测帧。Trace 以 Capture 打点计窗，可与业务窗相差边界帧。"
                      "单路 Web 以全程实际运行时长计。实摄内容不同，仅列观测，不能推断因果。",
            "resources": "进程 CPU 单路为全程，双路为采样均值，可超过 100%。系统 CPU 和各核 NPU 为采样均值，RSS、SoC 温度取峰值。"
                         "采样范围见 resource_scope。单图的处理时间和 RSS 为全程汇总。",
            "overlap": "按相机与源序号匹配实际记录的检测帧，单图用序号 0。按类别、四个坐标和得分严格比较多重集，"
                       "忽略顺序和跟踪 ID。common 含预热，window_common 要求双方入窗。ROI 分组仅用于防抖。"
                       "同名引用不证明像素相同。Web 对照以 after 同轮关闭 Web 为基准。",
            "summary": "median 为完整三轮各指标及各轮分位点的中位数。delta.shared 为 after 减 before，"
                       "delta.web 为 after 开启减关闭，均为绝对差。二进制摘要取自原实验的 hashes.txt。",
        },
        "binary_sha256": {"before": _binary_digests(before), "after": _binary_digests(after)},
        "median": groups, "delta": deltas,
        "overlap": {name: overlap(a[name], b[name]) for name in a},
        "web_overlap": {name: overlap(b[name.replace("web-", "shared-") if name in WEB else "single"], b[name])
                        for name in (*WEB, "web-single") if name in b},
        "before": base, "after": candidate,
    })


def markdown(report: dict) -> str:
    """Render only rounded public values from the JSON report."""
    def number(value: float | None) -> str:
        return "—" if value is None else f"{value:.2f}"

    def latency(stats: dict | None) -> str:
        return " / ".join(number(stats[k]) for k in PERCENTILES) if stats else "—"

    def rates(row: dict) -> str:
        return " | ".join(number(row[k]) for k in RATES[:4]) + f' | {row["detection_coverage"] * 100:.2f}%'

    lines = [
        "# RK3588 板端归档对照", "", "各组按输入顺序标记为前、后。耗时均按 P50 / P95 / P99 列出，单位 ms。", "",
        "## 双路回放三轮中位数", "",
        "| 组别 | 路 | 采集 FPS | 检测 FPS | 预测 FPS | 预览 FPS | 覆盖率 | 采集到检测 | 采集到跟踪完成 | Web 对/秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, title in (("before_shared", "前"), ("after_shared", "后"), ("after_web", "后 · Web")):
        if key in report["median"]:
            group = report["median"][key]
            for c in group["channels"]:
                lines.append(f'| {title} | {c["id"]} | {rates(c)} | {latency(c["detection_ms"])} | '
                             f'{latency(c["source_to_track_ms"])} | {number(group["web_output_fps"])} |')
    lines.extend(["", "## 单路", "",
                  "| 组别 | 来源 | 采集 FPS | 检测 FPS | 预测 FPS | 输出 FPS | 覆盖率 | 到达至检测 | 到达至输出 | RSS MiB 峰值 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for key, title in (("before", "前"), ("after", "后")):
        for scenario, source in (("single", "回放"), ("web-single", "回放 · Web"), ("camera", "实摄")):
            if scenario in report[key]:
                run = report[key][scenario]
                lines.append(f'| {title} | {source} | {rates(run)} | {latency(run["detection_ms"])} | '
                             f'{latency(run["output_ms"])} | {number(run["resources"]["rss_peak_mib"])} |')
    lines.extend(["", "## 检测一致性", "",
                  "| 场景 | 路 | 相同 / 重合 | 计量窗相同 / 重合 | 同 ROI 下相同 / 重合 |",
                  "|---|---:|---:|---:|---:|"])
    for group in ("overlap", "web_overlap"):
        for scenario, channels in report[group].items():
            for c in channels:
                roi = c["roi"]
                subset = f'{roi["same_and_identical"]} / {roi["same"]}' if roi else "—"
                lines.append(f'| {scenario} | {c["camera_id"]} | {c["identical"]} / {c["common"]} | '
                             f'{c["window_identical"]} / {c["window_common"]} | {subset} |')
    lines.extend(["", "## 统计口径", "", *("- " + note for note in report["method"].values())])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, help="new JSON file, defaults to stdout")
    parser.add_argument("--markdown", type=Path, help="also create a new Markdown summary")
    args = parser.parse_args(argv)
    try:
        targets = [p for p in (args.output, args.markdown) if p]
        if len({p.resolve() for p in targets}) != len(targets):
            raise ValueError("JSON and Markdown need different filenames")
        if any(p.exists() or p.is_symlink() for p in targets):
            raise FileExistsError("refusing to replace an existing report")
        report = compare(args.before, args.after)
        text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        table = markdown(report) if args.markdown else ""
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text)
        else:
            sys.stdout.write(text)
        if args.markdown:
            with args.markdown.open("x", encoding="utf-8") as stream:
                stream.write(table)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        print(f"board_compare: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
