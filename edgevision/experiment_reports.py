"""Read-only history, provenance checks and export for native benchmark results."""

from __future__ import annotations

import csv
from copy import deepcopy
from collections.abc import Iterable
from datetime import datetime
import fcntl
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import median

from .measurements import ratio, read_object
from .metrics import SCALARS, analyze_output
from .scenarios import CAMERAS, DUAL, ID, MAX_BATCH, REPLAY, ROOT, RUNS, SINGLE

# Explicit, optional imports live outside the generated runs tree.
DUAL_ARCHIVE = ROOT / "test/results/imports/dual"
CSV_ARCHIVE = ROOT / "test/results/imports/csv"
ARCHIVED_CSV = ("camera_stages.csv", "comparison_metrics.csv", "soak_minutes.csv")
QUALITY_OPTIONS = ("schema_version", "mode", "truth_sha256", "confidence", "iou", "channel",
                   "candidate_floor", "allow_missing", "ap_score_floor", "stretch")


def score_name(quality: dict) -> str:
    """A score includes the prediction digest, ground truth, settings and results."""
    digest = hashlib.sha256(json.dumps(quality, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return f"{quality['mode']}-{digest}.json"


def _score_file(path: Path) -> dict:
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("invalid quality file")
    result = read_object(path)
    if (result.get("mode") not in {"detection", "tracking", "global"}
            or score_name(result) != path.name or not result.get("truth_sha256")
            or result.get("experiment_run_id", path.parent.parent.name) != path.parent.parent.name):
        raise ValueError(f"invalid score or digest: {path.name}")
    return result


@lru_cache(maxsize=64)
def _score_summary(path: Path, version: tuple[int, ...]) -> dict:
    # Only cache summaries. Thousands of annotated links can make repeated
    # navigation through history expensive, even for very short recordings.
    result = _score_file(path)
    source = result["input"]
    options = {k: result.get(k) for k in QUALITY_OPTIONS}
    options["stretch"] = source["stretch"]
    return {"file": path.name, "dataset": result["dataset"], "options": options,
            "prediction_sha256": source["sha256"], "labeled_frames": source["labeled_frames"],
            "source_binding": source.get("source_binding", {}),
            "missing_scored_as_empty": source["missing_scored_as_empty"],
            "link_groups": result.get("link_groups", {}), "missing_endpoints": result.get("missing_endpoints", {}),
            "metrics": {**result["operating_point"], **{k: result[k] for k in (
                "map50", "map50_95", "idtp", "idfp", "idfn", "idf1", "mota", "id_switches", "fragments",
                "mean_matched_iou", "mean_jitter_px", "longest_miss_labels") if k in result},
                **{"cross_" + k: v for k, v in result.get("cross_camera_pairs", {}).items()}}}


def _scores(directory: Path, predictions: dict | None) -> list[dict]:
    """Keep per-class details and all per-link annotations in the original file."""
    folder = directory / "quality"
    if folder.is_symlink():
        raise ValueError("quality directory cannot be a symlink")
    scores = []
    for path in folder.glob("*.json"):
        if len(scores) == 64 or path.is_symlink():
            raise ValueError("too many scores or symlink in quality directory")
        stat = path.stat()
        score = _score_summary(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns))
        channel = score["options"]["channel"]
        stream = f"stream_{channel}/results.jsonl" if channel is not None else "events.jsonl"
        if predictions is not None and predictions.get(stream) != score["prediction_sha256"]:
            raise ValueError(f"prediction digest mismatch in {path.name}")
        scores.append({**deepcopy(score), "prediction_verified": predictions is not None})
    return sorted(scores, key=lambda row: row["file"])


def verified_links(record: dict, name: str) -> list[dict]:
    """Only join identity judgments tied to the original replay and event log."""
    if (not re.fullmatch(r"global-[0-9a-f]{64}\.json", name)
            or record["kind"] != "dual-replay" or record["status"] != "completed"
            or record["origin"] != "native"):
        raise ValueError("选择已完成双路回放的全局身份评分")
    score = _score_file(Path(record["directory"]) / "quality" / name)
    evidence = score["input"]
    if (score.get("experiment_run_id") != record["run_id"] or not score.get("link_groups")
            or not evidence.get("prediction_verified")
            or record.get("prediction_sha256", {}).get("events.jsonl") != evidence["sha256"]):
        raise ValueError("评分未绑定本次实验的预测事件")
    for camera in (0, 1):
        binding = evidence["source_binding"].get(str(camera), {})
        source = record["fingerprint"]["inputs"][camera]
        if (not binding.get("verified") or binding.get("manifest_evidence") != "experiment"
                or binding.get("manifest_sha256") != source["sha256"]
                or binding.get("jpeg_sequence_sha256") != source["jpeg_sequence_sha256"]):
            raise ValueError("标注和两路回放素材的指纹不匹配")
    return score["links"]


def compact(record: dict) -> dict:
    """Strip full trace timelines and raw samples from the history list."""
    data = {key: record[key] for key in (
        "run_id", "scenario", "title", "kind", "status", "started_at", "finished_at",
        "params", "elapsed_seconds", "parent", "attempt", "error", "origin", "exit_code", "quality", "imported_at", "review",
        "post_run_verified", "post_run_seconds",
    ) if key in record}
    metrics = record.get("metrics", {})
    fields = {*SCALARS, "clock", "warnings", "window_complete", "window_seconds",
              "thresholds_passed", "prediction_basis", "detection_percentile_source"}
    data["metrics"] = {k: v for k, v in metrics.items() if k in fields}
    if "channels" in metrics:
        data["metrics"]["channels"] = [{k: v for k, v in c.items() if k in fields or k == "id"}
                                       for c in metrics["channels"]]
    return data


@lru_cache(maxsize=24)
def _archive_metrics(path: Path, details: bool, version: tuple) -> dict:
    # Cache immutable historical captures only. Changing any source invalidates the key.
    return analyze_output(path, "dual-replay", details=details)


def _legacy_dual(run_id: str | None = None, details: bool = False) -> list[dict]:
    archive = []
    for file in sorted(DUAL_ARCHIVE.glob("*/summary.json")):
        name = file.parent.name
        key = f"legacy-dual-{name}"
        if (run_id is not None and key != run_id) or not ID.fullmatch(key):
            continue
        inputs = []
        if name == "handoff":
            inputs = [str(DUAL_ARCHIVE / "handoff-input" / side / "manifest.jsonl") for side in "ab"]
        try:
            summary = read_object(file)
            version = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in (
                file, file.parent / "samples.jsonl", file.parent / "events.jsonl") if p.is_file())
            metrics = _archive_metrics(file.parent, details, version)
            archive.append({"run_id": key, "status": "historical", "origin": "archive",
                            "title": "历史 · " + ("交接夹具" if name == "handoff" else name),
                            "kind": "dual-replay", "scenario": "dual-handoff" if name == "handoff" else "dual-replay",
                            "started_at": None, "finished_at": None, "inputs": inputs,
                            "output": str(file.parent), "directory": str(file.parent),
                            "params": {"schedule": summary.get("schedule"), "reid": summary.get("reid")},
                            "metrics": metrics})
        except (OSError, ValueError):
            if run_id is not None:
                raise
    return archive


def _number(row: dict, name: str) -> float | None:
    raw = row.get(name)
    if not raw:
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"invalid CSV number: {name}")
    return value


def csv_history(path: Path) -> list[dict]:
    """Read the three project CSV schemas; preserve unavailable fields as null."""
    records = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        keys = set(reader.fieldnames or ())
        if {"configuration", "rep", "valid", "detection", "input_fps"} <= keys:
            family = "camera"
        elif {"experiment", "minute", "valid", "detected", "seconds"} <= keys:
            family = "minute"
        elif {"experiment", "valid", "detected", "detection_fps"} <= keys:
            family = "replay"
        else:
            raise ValueError(f"unsupported CSV columns in {path}")
        for i, row in enumerate(reader, 1):
            if i > 10000:
                raise ValueError("CSV collection exceeds 10000 records")
            name = (f"{row['configuration']}-{row['rep']}" if family == "camera" else row["experiment"])
            if family == "minute":
                name += f"-minute-{row['minute']}"
            key = f"legacy-{family}-{name.lower()}"
            if not ID.fullmatch(key):
                raise ValueError(f"invalid experiment name at {path}:{i + 1}")
            valid = _number(row, "valid")
            detected = _number(row, "detection" if family == "camera" else "detected")
            emitted = _number(row, "output")
            capture = _number(row, "input_fps")
            seconds = _number(row, "seconds")
            dfps, ofps = _number(row, "detection_fps"), _number(row, "output_fps")
            if family == "camera":
                # The CSV directly reports valid/window seconds as input_fps.
                seconds = ratio(valid, capture)
            if family == "minute":
                capture = ratio(valid, seconds)
            if family != "replay":
                dfps, ofps = ratio(detected, seconds), ratio(emitted, seconds)
            metrics = {
                "clock": "archived_trace", "stages": {},
                "valid_frames": valid, "detected_frames": detected, "output_frames": emitted,
                "corrected_frames": _number(row, "correction"), "detection_coverage": ratio(detected, valid),
                "detection_fps": dfps, "capture_fps": capture, "output_fps": ofps,
                "detection_p95_ms": _number(row, "detection_p95_ms"),
                "detection_p99_ms": _number(row, "detection_p99_ms"),
                "output_p99_ms": _number(row, "output_p99_ms"),
                "cpu_percent": _number(row, "cpu_percent"), "window_seconds": seconds,
                "temperature_peak_c": _number(row, "soc_peak_C"),
                "rss_peak_mib": _number(row, "peak_rss_MiB"),
                **{f"npu{c}_percent": _number(row, f"NPU {c} %") for c in range(3)},
            }
            for column in row:
                if column and (column.endswith(" P99 ms") or column in {
                        "stabilize_p99_ms", "packet_queue_p99_ms", "inference_queue_p99_ms"}):
                    value = _number(row, column)
                    if value is not None:
                        stage = column.removesuffix(" P99 ms").removesuffix("_p99_ms")
                        metrics["stages"][stage] = {"p99": value}
            if family == "camera":
                metrics.update(driver_sequence_gaps=_number(row, "device_sequence_missing"),
                               packet_replaced=_number(row, "packet_replaced"),
                               trace_lost=_number(row, "trace_lost"))
            kind = "single-camera" if family == "camera" else "single-replay"
            records.append({"run_id": key, "scenario": kind, "title": f"历史 · {name}",
                            "kind": kind, "status": "historical", "origin": "csv",
                            "started_at": None, "finished_at": None, "params": {},
                            "inputs": [], "output": None, "metrics": metrics,
                            "source": {"file": str(path), "line": i + 1, "row": row}})
    return records


def _legacy_csv() -> list[dict]:
    return [row for name in ARCHIVED_CSV if (CSV_ARCHIVE / name).is_file()
            for row in csv_history(CSV_ARCHIVE / name)]


def _path(run_id: str, runs: Path) -> Path:
    if not isinstance(run_id, str) or not ID.fullmatch(run_id):
        raise ValueError("invalid run ID")
    directory = Path(runs).resolve() / run_id
    if directory.is_symlink() or (directory / "run.json").is_symlink():
        raise ValueError("symlinks are not allowed in run metadata")
    return directory


def _read_run(path: Path) -> dict:
    """Recognize an unfinalized run without rewriting evidence, killing processes or relying on wall time."""
    item = read_object(path)
    if item.get("status") != "running" or item.get("job_lock") is not True:
        return item
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return item
        # A concurrent final rename can occur between read_object and flock.
        current = read_object(path)
        if current.get("status") == "running":
            current.update(status="interrupted", error="运行进程已释放锁，未写入最终状态，无法确认测量完整性")
        return current
    finally:
        os.close(fd)


def report(run_id: str, runs: Path = RUNS) -> dict:
    """Read one result. Never accept a client-supplied filesystem path as a run ID."""
    directory = _path(run_id, runs)
    if run_id.startswith("legacy-"):
        rows = _legacy_dual(run_id, details=True) if run_id.startswith("legacy-dual-") else _legacy_csv()
        for row in rows:
            if row["run_id"] == run_id:
                return row
        raise FileNotFoundError(run_id)
    if not (directory / "run.json").is_file():
        raise FileNotFoundError(run_id)
    item = _read_run(directory / "run.json")
    if item.get("run_id") != run_id:
        raise ValueError(f"mismatched run ID: {run_id}")
    item["directory"] = str(directory)
    if item.get("kind") in ("image", "video"):
        item["review"] = (directory / "review/index.json").is_file()
    item["output"] = str(directory / "output") if item.get("origin") == "native" else None
    path = directory / "metrics.json"
    if path.is_file() and not path.is_symlink():
        item["metrics"] = read_object(path, limit=16 << 20)
    try:
        item["quality"] = _scores(directory, item.get("prediction_sha256"))
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"invalid score in {run_id}: {exc}") from exc
    return item


def _history_entry(path: Path) -> dict:
    item = _read_run(path)
    if item.get("run_id") != path.parent.name:
        raise ValueError("mismatched run ID")
    if not isinstance(item.get("params", {}), dict) or not isinstance(item.get("kind"), str):
        raise ValueError("invalid run metadata")
    return compact(item)


@lru_cache(maxsize=2048)
def _cached_entry(path: Path, version: tuple[int, ...]) -> dict:
    return _history_entry(path)


def _native_history(runs: Path, *, cached: bool = False) -> Iterable[dict]:
    """Yield unmodified summaries. CLI callers own fresh objects, Web pages may borrow cached entries."""
    root = Path(runs).resolve()
    if not root.is_dir():
        return
    for folder in root.iterdir():
        run_id = folder.name
        if not ID.fullmatch(run_id) or run_id.startswith("legacy-") or folder.is_symlink():
            continue
        path = folder / "run.json"
        if not path.is_file():
            continue
        try:
            if path.is_symlink():
                raise ValueError("symlinks are not allowed in run metadata")
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns)
            item = _cached_entry(path, key) if cached and stat.st_size <= 32768 else _history_entry(path)
            if cached and item.get("status") == "running":
                # Process termination releases the lock without changing run.json.
                item = _history_entry(path)
            if item.get("kind") in ("image", "video"):
                # Reviews can be added after completion without changing run.json.
                item = {**item, "review": (folder / "review/index.json").is_file()}
            yield item
        except (ValueError, OSError, TypeError, AttributeError) as exc:
            yield {"run_id": run_id, "scenario": "unknown", "kind": "unknown", "title": run_id,
                   "status": "invalid", "error": str(exc), "params": {}, "metrics": {}}


def _history_key(item: dict) -> tuple[str, str]:
    return str(item.get("started_at") or item.get("imported_at") or ""), item["run_id"]


def history(runs: Path = RUNS, *, include_legacy: bool = True, include_csv: bool = False,
            limit: int | None = None) -> list[dict]:
    """Return newest native runs first. Archives stay separate and explicitly labelled."""
    result = []
    for item in _native_history(runs):
        result.append(item)
        if limit is not None and len(result) > limit:
            raise ValueError("记录较多，请使用 /api/history?page=0&size=15 分页读取")
    result.sort(key=_history_key, reverse=True)
    if include_legacy:
        result.extend(compact(row) for row in _legacy_dual())
    if include_csv:
        result.extend(compact(row) for row in _legacy_csv())
    if limit is not None and len(result) > limit:
        raise ValueError("记录较多，请使用 /api/history?page=0&size=15 分页读取")
    return result


def _changes(a: dict, b: dict, keys: tuple | set) -> dict:
    metrics = {}
    for key in keys:
        x, y = a.get(key), b.get(key)
        if type(x) in (int, float) and type(y) in (int, float):
            metrics[key] = {"delta": y - x, "percent": (y - x) * 100 / abs(x) if x else None}
    return metrics


def _input_evidence(run: dict) -> bool:
    sources = run.get("fingerprint", {}).get("inputs")
    if not isinstance(sources, list) or not sources:
        return False
    kind = run["kind"]
    count = len(run["metrics"].get("channels", [])) if kind == "multi-video" else 2 if kind in DUAL else 1
    fields = ("sha256", "jpeg_sequence_sha256") if kind in REPLAY else ("sha256",)
    return len(sources) == count and all(
        isinstance(source, dict) and all(re.fullmatch("[0-9a-f]{64}", str(source.get(k))) for k in fields)
        for source in sources)


def _build_evidence(run: dict) -> bool:
    fp = run.get("fingerprint", {})
    environment, assets = fp.get("environment"), fp.get("assets")
    required = {"binary", "model", "config", "labels"}
    if run["params"].get("reid"):
        required.add("osnet_model")
    if run["kind"] in {"image", "video"}:
        required.add("resolved")
    return (isinstance(environment, dict) and all(environment.get(k) for k in ("arch", "kernel", "cpu_affinity"))
            and isinstance(environment.get("policies"), dict) and isinstance(assets, dict)
            and all(re.fullmatch("[0-9a-f]{64}", str(assets.get(k))) for k in required))


def _delta(base: dict, other: dict) -> dict:
    a, b = base["metrics"], other["metrics"]
    left, right = base["params"], other["params"]
    changes = {k: {"before": left.get(k), "after": right.get(k)}
               for k in sorted(left.keys() | right.keys()) if left.get(k) != right.get(k)}
    warnings, invalid = [], []
    if any(r["status"] != "completed" or r.get("origin") != "native" for r in (base, other)):
        invalid.append("历史、未完成或失败的运行仅供查阅。")
    if base["kind"] != other["kind"] or not a.get("clock") or a["clock"] != b.get("clock"):
        invalid.append("场景或计时起点不同。")
    if base["kind"] in CAMERAS or other["kind"] in CAMERAS:
        invalid.append("实摄输入不可逐帧复现，仅能观察相同设备上的趋势。")
    input_a = base.get("fingerprint", {}).get("inputs")
    input_b = other.get("fingerprint", {}).get("inputs")
    same_inputs = _input_evidence(base) and input_a == input_b and _input_evidence(other)
    if not same_inputs:
        invalid.append("输入内容不同，或缺少完整输入哈希。")
    if not _build_evidence(base) or not _build_evidence(other):
        invalid.append("缺少完整的环境、模型、配置或构建指纹。")
    if changes.keys() & {"warmup_seconds", "benchmark_seconds", "duration_seconds", "replay_paced"}:
        invalid.append("窗口长度、预热或回放时钟模式不同。")
    if not a.get("window_complete") or not b.get("window_complete"):
        invalid.append("至少一个计量窗口不完整或无法核对。")
    if (left.get("detect_fps") or right.get("detect_fps")) and a.get("detect_rate_policy") != b.get("detect_rate_policy"):
        invalid.append("检测限频策略不一致或缺少旧版策略记录。")
    if a.get("thresholds_passed") is False or b.get("thresholds_passed") is False:
        warnings.append("至少一个运行未通过原生双路绝对性能目标。")
    if (base["kind"] == other["kind"] == "multi-video"
            and a.get("decode_timing_policy") != b.get("decode_timing_policy")):
        warnings.append("两次运行对预读首帧、丢弃帧的解码耗时采样方式不同，请分开查看阶段分布。")
    if a.get("association_policy") != b.get("association_policy"):
        warnings.append("两组身份关联批次参数、结算策略或可追溯字段不同。")
    left_channels = {c["id"]: c for c in a.get("channels", [])}
    right_channels = {c["id"]: c for c in b.get("channels", [])}
    if left_channels.keys() != right_channels.keys():
        invalid.append("两次运行的通道集合不同。")
    if base["kind"] in DUAL and set(left_channels) != {0, 1}:
        invalid.append("缺少双路测量记录。")
    # Keep each raw value in the comparison table. Only measurements with
    # matching scopes may produce a change, percentage or ranked chart.
    omit = set()
    if a.get("resource_scope") != b.get("resource_scope"):
        omit.update(("system_cpu_percent", "npu0_percent", "npu1_percent", "npu2_percent",
                     "rss_peak_mib", "temperature_peak_c"))
        # Process CPU comes from interval samples only on the dual pipeline.
        # In particular, turning Trace off does not change single-camera getrusage.
        if base["kind"] in DUAL or other["kind"] in DUAL:
            omit.add("cpu_percent")
        warnings.append("资源采样窗口不同或缺少窗口记录，采样指标只列原值。")
    if a.get("thermal_sensor") != b.get("thermal_sensor"):
        omit.add("temperature_peak_c")
        warnings.append("温度传感器不同或缺少传感器记录，温度只列原值。")
    comparable_fields = tuple(key for key in SCALARS if key not in omit)
    channels = []
    for i in sorted(left_channels.keys() & right_channels.keys()):
        before, after = left_channels[i], right_channels[i]
        delta = _changes(before, after, comparable_fields)
        if (base["kind"] == other["kind"] == "multi-video"
                and before.get("detection_percentile_source") != after.get("detection_percentile_source")):
            for q in (50, 95, 99):
                delta.pop(f"detection_p{q}_ms", None)
            warnings.append(f"通道 {i} 检测延迟分位数的来源不同，省略原生直方图与逐帧统计间的分位数差值。")
        channels.append({"id": i, "metrics": delta})
    stage_a, stage_b = a.get("stages", {}), b.get("stages", {})
    stages = {name: _changes(stage_a[name], stage_b[name], ("count", "mean", "p50", "p95", "p99", "max"))
              for name in sorted(stage_a.keys() & stage_b.keys())}
    fa, fb = base.get("fingerprint", {}), other.get("fingerprint", {})
    if fa.get("environment") != fb.get("environment"):
        invalid.append("系统或处理器调度环境不同。")
    if left.get("preview") and right.get("preview") and fa.get("preview_platform") != fb.get("preview_platform"):
        invalid.append("请求的预览平台不同，或缺少预览环境记录。")
    if "offscreen" in (fa.get("preview_platform"), fb.get("preview_platform")):
        warnings.append("预览使用 Qt 离屏平台，不含物理屏幕显示开销。")
    assets_a, assets_b = fa.get("assets", {}), fb.get("assets", {})
    assets = sorted(k for k in assets_a.keys() | assets_b.keys() if assets_a.get(k) != assets_b.get(k))
    if assets:
        warnings.append("内容哈希变化包括 " + "、".join(assets) + "。")
    if changes:
        warnings.append("变动参数包括 " + "、".join(changes) + "。")
    if (a.get("detected_frames") or 0) < 100 or (b.get("detected_frames") or 0) < 100:
        warnings.append("样本不足 100 帧或未记录检测数，尾延迟不宜外推。")
    scores = []
    for left_score in base.get("quality", []):
        options = left_score["options"]
        before = [s for s in base["quality"] if s["options"] == options]
        after = [s for s in other.get("quality", []) if s["options"] == options]
        if (len(before) == len(after) == 1 and same_inputs and left_score["prediction_verified"]
                and after[0]["prediction_verified"]):
            x, y = left_score["metrics"], after[0]["metrics"]
            scores.append({"options": options, "metrics": _changes(x, y, tuple(sorted(x.keys() & y.keys())))})
    if len(scores) < max(len(r.get("quality", [])) for r in (base, other)):
        warnings.append("缺少同源输入、预测日志哈希或唯一匹配的真值及评估参数，省略相应精度差值。")
    metrics = _changes(a, b, comparable_fields)
    # Older reports exposed percentiles of accepted results as full inference
    # percentiles even when non-benchmark logs omitted late completions.
    if any(r["kind"] in SINGLE and m.get("detected_frames")
           and m.get("stages", {}).get("arrival_to_detection", {}).get("count") != m["detected_frames"]
           for r, m in ((base, a), (other, b))):
        for q in (50, 95, 99):
            metrics.pop(f"detection_p{q}_ms", None)
        warnings.append("到达至检测完成的样本不足，省略检测分位数差值。")
    if a.get("prediction_basis") != b.get("prediction_basis"):
        metrics.pop("prediction_frames", None)
        metrics.pop("prediction_fps", None)
        warnings.append("快照预测和非空目标预测统计口径不同，省略预测帧率差值。")
    return {"run_id": other["run_id"], "changes": changes, "comparable": not invalid,
            "asset_changes": assets, "quality": scores, "channels": channels, "stages": stages,
            "warnings": invalid + warnings, "metrics": metrics, "omitted_resources": sorted(omit)}


def compare(run_ids: list[str], runs: Path = RUNS) -> dict:
    """Compare like units; flag missing evidence or changed input before regression gates."""
    if not 2 <= len(run_ids) <= 16 or len(set(run_ids)) != len(run_ids):
        raise ValueError("choose 2..16 distinct run IDs")
    base = report(run_ids[0], runs)
    def comparison_row(record: dict) -> dict:
        # The history table stays small. Only selected records need stage
        # values for the absolute P50/P95/P99 comparisons.
        result = compact(record)
        result["metrics"]["stages"] = {
            stage: {k: values[k] for k in ("count", "mean", "p50", "p95", "p99") if k in values}
            for stage, values in record["metrics"].get("stages", {}).items()}
        return result

    records, deltas = [comparison_row(base)], []
    for key in run_ids[1:]:
        other = report(key, runs)
        records.append(comparison_row(other))
        deltas.append(_delta(base, other))
        del other  # Release raw Trace timelines before opening the next report.
    return {"runs": records, "deltas": deltas}


def _trial_values(row: dict, delta: dict) -> dict[str, float]:
    # The comparison policy already knows which scopes and score options match.
    values = {key: row["metrics"][key] for key in delta["metrics"]}
    for mode, fields in (("detection", ("precision", "recall", "f1", "map50", "map50_95")),
                         ("tracking", ("idf1", "mota")), ("global", ("idf1", "cross_f1"))):
        matches = [q for q in row.get("quality", []) if q["options"]["mode"] == mode]
        options = [q["options"] for q in delta["quality"] if q["options"]["mode"] == mode]
        if len(matches) == 1 and options == [matches[0]["options"]]:
            for key in fields:
                value = matches[0]["metrics"].get(key)
                if type(value) in (int, float):
                    values[f"{mode}.{key}"] = value
    return {k: v for k, v in values.items() if math.isfinite(v)}


def summarize_batch(batch_id: str, runs: Path = RUNS) -> dict:
    """Compute ranges of comparable per-run statistics, keeping the original trial IDs."""
    folder = runs / "_batches"
    if not isinstance(batch_id, str) or not re.fullmatch("[a-f0-9]{32}", batch_id) or folder.is_symlink():
        raise ValueError("批次编号无效")
    path = folder / (batch_id + ".json")
    if path.is_symlink():
        raise ValueError("批次文件不能重定向")
    batch = read_object(path, limit=16 << 20)
    snapshots = batch.get("results")
    if (batch.get("version") != 1 or batch.get("batch") != batch_id or batch.get("status") != "completed"
            or not isinstance(batch.get("matrix"), dict) or not isinstance(snapshots, list)
            or not 2 <= len(snapshots) <= MAX_BATCH or not all(isinstance(s, dict) for s in snapshots)):
        raise ValueError("需要一份已完整执行且包含至少两次独立运行的批次")
    ids = [s.get("run_id") for s in snapshots]
    if (not all(isinstance(key, str) and ID.fullmatch(key) and not key.startswith("legacy-") for key in ids)
            or ids != batch.get("planned_runs") or len(set(ids)) != len(ids)):
        raise ValueError("批次计划与实际运行编号不符，或包含重复记录")
    groups: dict[str, dict] = {}
    baseline = previous = None
    metrics: set[str] | None = None
    changed = set()
    signatures = {}
    for snapshot in snapshots:
        trial = report(snapshot["run_id"], runs)
        # A later evaluation can add quality scores, never alter the original measurements.
        if not all(isinstance(trial.get(k), dict) for k in ("params", "metrics", "fingerprint")):
            raise ValueError("实验缺少合法的条件、指标或指纹")
        current = compact(trial)
        if (trial.get("post_run_verified") is not True or trial.get("exit_code") != 0
                or trial["scenario"] != batch["matrix"].get("scenario")
                or any(snapshot.get(k) != current.get(k) for k in
                       ("scenario", "kind", "params", "status", "origin", "started_at", "finished_at",
                        "post_run_verified", "exit_code", "metrics"))):
            raise ValueError("实验与已保存的批次条件不一致，或缺少运行后校验")
        start, end = (datetime.fromisoformat(trial[k]) for k in ("started_at", "finished_at"))
        if not start.tzinfo or not end.tzinfo or end <= start or (previous and start < previous):
            raise ValueError("运行时间重叠、乱序或无效")
        previous = end
        if baseline is None:
            baseline = trial
        delta = _delta(baseline, trial)
        if not delta["comparable"]:
            raise ValueError(delta["warnings"][0])
        if "binary" in delta["asset_changes"]:
            raise ValueError("同一批次统计要求使用相同的原生程序")
        changed.update(delta["changes"])
        params = trial["params"]
        key = json.dumps(params, sort_keys=True, allow_nan=False)
        assets = trial["fingerprint"]["assets"]
        if signatures.setdefault(key, assets) != assets:
            raise ValueError("同一配置内的权重或配置文件摘要发生变化")
        values = _trial_values(trial, delta)
        metrics = set(values) if metrics is None else metrics.intersection(values)
        group = groups.setdefault(key, {"params": params, "runs": [], "samples": [], "checks": []})
        group["runs"].append(trial["run_id"])
        group["samples"].append(values)
        check = trial["metrics"].get("thresholds_passed")
        if type(check) is bool:
            group["checks"].append(check)
        del trial  # Keep one baseline and scalar observations, never all Trace timelines.
    if not metrics:
        raise ValueError("各次实验没有共同可比的数值指标")
    fields = sorted(changed)
    for group in groups.values():
        group["params"] = {k: group["params"].get(k) for k in fields}
        samples = group.pop("samples")
        checks = group.pop("checks")
        group["passed"] = sum(checks) if len(checks) == len(samples) else None
        group["metrics"] = {}
        for field in sorted(metrics):
            numbers = [sample[field] for sample in samples]
            group["metrics"][field] = {"median": median(numbers), "min": min(numbers), "max": max(numbers)}
    return {"batch": batch_id, "name": batch.get("name"), "scenario": baseline["scenario"],
            "clock": baseline["metrics"]["clock"], "count": len(ids), "groups": list(groups.values())}


def regressions(result: dict, *, fps_loss: float = 5, p99_rise: float = 10,
                coverage_loss: float = 1) -> list[str]:
    """Require the same parameters and measurement evidence for automated gates."""
    if any(not 0 <= value <= 100 for value in (fps_loss, p99_rise, coverage_loss)):
        raise ValueError("regression limits must be in [0, 100]")
    def exceeds(value: float | None, limit: float, *, loss: bool = False) -> bool:
        if value is None or not math.isfinite(value):
            return True
        # The allowed boundary is inclusive. A difference such as 1 - .99
        # can round a few ulps above .01 before the comparison.
        change = -value if loss else value
        return change > limit and not math.isclose(change, limit, rel_tol=1e-12, abs_tol=1e-12)

    failures = []
    for delta in result["deltas"]:
        current = delta["run_id"]
        if not delta["comparable"] or delta["changes"] or set(delta.get("asset_changes", ())) - {"binary"}:
            failures.append(f"{current}: conditions are not identical")
            continue
        model = result["runs"][0]["kind"] == "model-bench"
        # A faster camera must not hide starvation of its peer.
        for group in (delta, *delta.get("channels", [])):
            target = f"{current}/channel-{group['id']}" if "id" in group else current
            rows = group["metrics"]
            fps = rows.get("model_fps" if model else "detection_fps", {}).get("percent")
            if exceeds(fps, fps_loss, loss=True):
                failures.append(f"{target}: missing FPS or throughput loss exceeds {fps_loss}%")
            if model:
                continue
            p99 = rows.get("detection_p99_ms", {}).get("percent")
            loss = rows.get("detection_coverage", {}).get("delta")
            if exceeds(p99, p99_rise):
                failures.append(f"{target}: missing P99 or latency rise exceeds {p99_rise}%")
            if exceeds(loss, coverage_loss / 100, loss=True):
                failures.append(f"{target}: missing coverage or loss exceeds {coverage_loss} percentage points")
    return failures


class ExportTooLarge(ValueError):
    """The caller's UTF-8 response budget was exceeded."""


class _ExportBuffer(io.StringIO):
    def __init__(self, max_bytes: int | None) -> None:
        super().__init__(newline="")
        self.remaining = max_bytes

    def account(self, text: str) -> None:
        if self.remaining is not None:
            self.remaining -= len(text.encode("utf-8"))
            if self.remaining < 0:
                raise ExportTooLarge("export exceeds the UTF-8 response limit")

    def write(self, text: str) -> int:
        self.account(text)
        return super().write(text)


def export_runs(run_ids: list[str], fmt: str = "json", runs: Path = RUNS, *, max_bytes: int | None = None) -> str:
    """Load run records on demand, retaining only formatted output."""
    return export((report(key, runs) for key in run_ids), fmt, max_bytes=max_bytes)


def export(records: Iterable[dict], fmt: str = "json", *, max_bytes: int | None = None) -> str:
    """Export UTF-8 text. Null metrics have empty CSV fields and dashes in Markdown."""
    output = _ExportBuffer(max_bytes)
    if fmt == "json":
        output.write("[")
        for index, record in enumerate(records):
            output.write(",\n  " if index else "\n  ")
            output.write(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False).replace("\n", "\n  "))
            del record
        output.write("\n]\n" if output.tell() > 1 else "]\n")
        return output.getvalue()
    if fmt == "csv":
        keys = ("run_id", "kind", "scenario", "status", "started_at", "finished_at")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow([*keys, "params", *SCALARS, "quality"])
        for record in records:
            fields = [record.get(key) for key in keys]
            fields.append(json.dumps(record.get("params", {}), ensure_ascii=False, sort_keys=True))
            fields.extend(record["metrics"].get(key) for key in SCALARS)
            fields.append(json.dumps(record.get("quality", []), ensure_ascii=False, sort_keys=True))
            writer.writerow(["'" + v if isinstance(v, str) and v.startswith(("=", "-", "@", "+", "\t"))
                             else v for v in fields])
            del record
        return output.getvalue()
    if fmt != "md":
        raise ValueError("export format must be json, csv or md")

    def cells(values: list) -> str:
        return " | ".join(f"{v:.4f}" if v is not None else "—" for v in values)

    overview = ["# 实验报告", "", "FPS 按各路相加。覆盖率和丢帧率为 0–1 比例。缺测值保留为空。", "",
                "| 运行 | 来源 | 状态 | 采集 FPS | 检测 FPS | 预测 FPS | 输出 FPS | 模型 FPS | 覆盖率 | 检测 P99 ms |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        m = row["metrics"]
        values = [m.get(k) for k in ("capture_fps", "detection_fps", "prediction_fps", "output_fps",
                                     "model_fps", "detection_coverage", "detection_p99_ms")]
        fields = [row["run_id"], row["kind"], row["status"], cells(values)]
        overview.append("| " + " | ".join(fields) + " |")
        lines = ["", f"## {row['run_id']}", "", "```json",
                 json.dumps(row.get("params", {}), ensure_ascii=False, indent=2), "```", ""]
        lines.extend("- " + warning for warning in m.get("warnings", []))
        if m.get("thresholds_passed") is not None:
            lines.append("- 原生双路性能目标" + ("已通过。" if m["thresholds_passed"] else "未通过。"))
        if m.get("channels"):
            lines.extend(["", "| 通道 | 有效输入 | 推理 | 校正 | 采集 FPS | 检测 FPS | 预测 FPS | 输出 FPS | 覆盖率 | 检测 P99 ms |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for c in m["channels"]:
                values = [c.get(k) for k in ("capture_fps", "detection_fps", "prediction_fps",
                                              "output_fps", "detection_coverage", "detection_p99_ms")]
                lines.append(f'| {c["id"]} | {c.get("valid_frames")} | {c.get("detected_frames")} | '
                             f'{c.get("corrected_frames")} | {cells(values)} |')
        for captions, keys in (
            (["同步 P50 ms", "同步 P95 ms", "同步 P99 ms", "最大偏差 ms", "Web FPS", "编码 FPS"],
             ["sync_p50_ms", "sync_p95_ms", "sync_p99_ms", "sync_max_ms", "web_output_fps", "encoded_fps"]),
            (["进程 CPU %", "系统 CPU %", "NPU0 %", "NPU1 %", "NPU2 %", "峰值 RSS MiB", "峰值温度 °C"],
             ["cpu_percent", "system_cpu_percent", "npu0_percent", "npu1_percent", "npu2_percent",
              "rss_peak_mib", "temperature_peak_c"]),
        ):
            if any(m.get(k) is not None for k in keys):
                lines.extend(["", "| " + " | ".join(captions) + " |", "|---:" * len(keys) + "|",
                              "| " + cells([m.get(k) for k in keys]) + " |"])
        for score in row.get("quality", []):
            lines.extend(["", "### " + score["options"]["mode"], "", "```json",
                          json.dumps(score, ensure_ascii=False, indent=2), "```"])
        if m.get("stages"):
            lines.extend(["", "| 阶段 | 样本 | 均值 ms | P50 ms | P95 ms | P99 ms |",
                          "|---|---:|---:|---:|---:|---:|"])
            for stage, data in m["stages"].items():
                values = [data.get(k) for k in ("mean", "p50", "p95", "p99")]
                lines.append(f"| {stage} | {data.get('count', '—')} | {cells(values)} |")
        output.write("\n".join(lines) + "\n")
        del row, m
    header = "\n".join(overview) + "\n"
    output.account(header)
    return header + output.getvalue()
