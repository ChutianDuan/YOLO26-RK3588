"""Normalize actual native outputs without mixing clock domains or test types."""

from __future__ import annotations

import math
import re
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable
from itertools import chain
from pathlib import Path

from .measurements import Distribution, DualEventCounts, parse_object, ratio, read_object, rows
from .scenarios import CAMERAS, DUAL, REPLAY, SINGLE
from .traces import analyze_trace

Checkpoint = Callable[[], None] | None

SCALARS = (
    "valid_frames", "detected_frames", "corrected_frames", "prediction_frames", "output_frames",
    "snapshot_prediction_frames", "snapshot_prediction_fps",
    "unique_output_frames", "unique_output_fps", "recorded_frames", "decoded_frames",
    "capture_fps", "detection_fps", "prediction_fps", "output_fps", "web_output_fps", "encoded_fps",
    "model_fps", "detection_coverage", "drop_rate", "detection_p50_ms", "detection_p95_ms",
    "detection_p99_ms", "output_p99_ms", "sync_p50_ms", "sync_p95_ms", "sync_p99_ms",
    "sync_max_ms", "cpu_percent", "system_cpu_percent", "npu0_percent", "npu1_percent",
    "npu2_percent", "rss_peak_mib", "temperature_peak_c", "processing_ms",
)


def _quantiles(stats: dict, name: str = "detection") -> dict:
    return {f"{name}_p{q}_ms": stats.get(f"p{q}", stats.get(f"p{q}_ms")) for q in (50, 95, 99)}


def _native_stages(timing: dict) -> dict:
    preserved = ("quantile_resolution_ms", "overflow_bin_ms", "limit_ms", "overflow")
    keys = ("count", "mean_ms", "max_ms", "p50_ms", "p95_ms", "p99_ms", *preserved)
    stages = {}
    for name, values in timing.items():
        if not values.get("count"):
            continue
        stage = {k if k in preserved else k.removesuffix("_ms"): values[k] for k in keys if k in values}
        # Older native histograms returned the overflow bucket index as a
        # percentile. Their mean and maximum still use the original samples.
        overflow = values.get("overflow_bin_ms")
        if overflow is not None:
            for key in ("p50", "p95", "p99"):
                if stage.get(key) == overflow:
                    stage[key] = None
        stages[name] = stage
    return stages


def _stages(groups: dict[str, Distribution]) -> dict:
    return {k: d.summary() for k, d in groups.items() if d.count}


def _check_source(kind: str, source: dict, params: dict) -> None:
    media = source.get("source")
    if not media:
        return
    if (kind in CAMERAS and media != "v4l2") or (kind in REPLAY and media not in {"paced_replay", "unpaced_replay"}):
        raise ValueError(f"{kind} does not match recorded source {media}")
    if "replay_paced" in params and params["replay_paced"] != (media == "paced_replay"):
        raise ValueError("playback clock does not match the recorded source")


def _aggregate(channels: list[dict]) -> dict:
    """Sum concurrent rates and weight coverage by source frames, not channel count."""
    totals = {}
    for key in ("valid_frames", "detected_frames", "corrected_frames", "prediction_frames",
                "output_frames", "capture_fps", "detection_fps", "prediction_fps", "output_fps"):
        values = [c.get(key) for c in channels]
        totals[key] = sum(values) if values and None not in values else None
    totals["detection_coverage"] = ratio(totals["detected_frames"], totals["valid_frames"])
    if totals["valid_frames"] and all(c.get("drop_rate") is not None for c in channels):
        totals["drop_rate"] = sum(c["drop_rate"] * c["valid_frames"] for c in channels) / totals["valid_frames"]
    return {"channels": channels, **totals}


class _Resources:
    def __init__(self) -> None:
        self.count = Counter()
        self.sums = Counter()
        self.peak = {}
        self.first = {}
        self.last = {}
        self.thermal = None
        self.queues = {}
        self.threads = {}

    def _sample(self, key: str, value: float | None) -> None:
        if value is None:
            return
        self.count[key] += 1
        self.first.setdefault(key, value)
        self.last[key] = value
        self.sums[key] += value
        self.peak[key] = max(self.peak.get(key, value), value)

    def add(self, row: dict) -> None:
        if "values" in row:
            v = row["values"]
            self._sample("system_cpu_percent", v.get("cpu %"))
            # Only dual-camera metrics use process CPU sampled by interval.
            # Single MJPEG keeps the original whole-run getrusage field.
            if "pipeline" in row:
                self._sample("cpu_percent", v.get("process CPU %"))
            for i in range(8):
                self._sample(f"cpu{i}_percent", v.get(f"cpu{i} %"))
            self._sample("rss_peak_mib", v.get("RSS MiB"))
            if v.get("soc-thermal mC") is not None:
                self._sample("temperature_peak_c", v["soc-thermal mC"] / 1000)
                self.thermal = "soc"
            for i in range(3):
                self._sample(f"npu{i}_percent", v.get(f"NPU {i} %"))
            pipeline = row.get("pipeline", {})
            for channel in pipeline.get("channels", []):
                if channel.get("camera_id") not in (0, 1):
                    raise ValueError("invalid camera in pipeline sample")
                queue = self.queues.setdefault(str(channel["camera_id"]), {})
                for key in ("packet_waiting", "sync_waiting", "detection_waiting", "outstanding", "crop_waiting"):
                    if key in channel:
                        queue[key] = max(queue.get(key, 0), channel[key])
            for thread in pipeline.get("threads", []):
                record = self.threads.setdefault(thread["tid"], {
                    "tid": thread["tid"], "name": thread["name"], "start_cpu_ms": thread["cpu_ms"],
                    "samples": 0, "cpu_ms": None})
                if len(self.threads) > 128:
                    raise ValueError("too many thread IDs in resource samples")
                record["samples"] += 1
                record["last_cpu"] = thread["last_cpu"]
                if record["samples"] >= 2:
                    record["cpu_ms"] = thread["cpu_ms"] - record["start_cpu_ms"]
            return
        self._sample("rss_peak_mib", row.get("rss_mb"))
        self._sample("fd_peak", row.get("fd_count"))
        temperature = row.get("temperature_c")
        if isinstance(temperature, dict):
            self._sample("temperature_peak_c", temperature.get("soc-thermal"))
            self.thermal = "soc"
        elif temperature:  # Legacy camera stats use 0 as the unavailable sentinel.
            self._sample("temperature_peak_c", temperature)
            self.thermal = "highest_readable_zone"
        for i, v in enumerate(row.get("npu_load_percent") or []):
            self._sample(f"npu{i}_percent", v)
        for i, value in re.findall(r"Core([0-2]):\s*(\d+)%", row.get("npu_load", "")):
            self._sample(f"npu{i}_percent", int(value))

    def read(self, path: Path, low_ms: float = 0, high_ms: float = float("inf"),
             intervals: IntervalStats | None = None, checkpoint: Checkpoint = None) -> None:
        if path.is_file():
            for row in rows(path, checkpoint=checkpoint):
                if low_ms <= row.get("timestamp_ns", 0) / 1e6 < high_ms:
                    self.add(row)
                    if intervals:
                        intervals.sample(row)

    def summary(self) -> dict:
        values = {k: (self.sums[k] / n if k.endswith("percent") else self.peak[k])
                  for k, n in self.count.items()}
        summary = {"sample_counts": dict(self.count), "thermal_sensor": self.thermal, **values}
        for key, label in (("rss_peak_mib", "rss_change_mib"), ("fd_peak", "fd_change")):
            if self.count[key] > 1:
                summary[label] = self.last[key] - self.first[key]
        if self.queues:
            summary["sampled_queue_peaks"] = self.queues
        if self.threads:
            summary["sampled_threads"] = list(self.threads.values())
        return summary


class IntervalStats:
    """Aggregate long MJPEG runs while scanning their logs, before the Web UI reads a report."""

    def __init__(self, dual: bool, start_ms: float, duration: float, seconds: int = 60):
        if (type(start_ms) not in (float, int) or not math.isfinite(start_ms)
                or type(duration) not in (int, float) or not 0 < duration <= 86400):
            raise ValueError("需要有效的采样起点与计量窗口")
        if type(seconds) is not int or seconds < 1 or math.ceil(duration / seconds) > 1440:
            raise ValueError("请输入正整数秒，分段数不能超过 1440")
        self.start = start_ms
        self.duration = duration
        self.seconds = seconds
        self.end = start_ms + 1000 * duration
        self.dual = dual
        count = math.ceil(duration / seconds)
        self.delays = [Distribution() for _ in range(count)]
        self.samples = [_Resources() for _ in range(count)]
        self.channels = [[0] * (2 if dual else 1) for _ in range(count)]
        self.sampled = False

    def _index(self, stamp_ms: float) -> int | None:
        if self.start <= stamp_ms < self.end:
            # Boundaries are half-open. The final interval can be shorter.
            return min(int((stamp_ms - self.start) // (self.seconds * 1000)), len(self.delays) - 1)
        return None

    def detection(self, event: dict) -> None:
        stamp = event["timestamp_ms" if self.dual else "arrival_ms"]
        i = self._index(stamp)
        if self.dual and event.get("counted", i is not None) is not (i is not None):
            raise ValueError("双路检测计量标记与源时间不符")
        if i is None:
            return
        camera = event["camera_id"] if self.dual else 0
        if type(camera) is not int or camera not in (0, 1):
            raise ValueError("通道编号无效")
        delay = event["capture_to_detection_ms"] if self.dual else event["completed_ms"] - stamp
        self.delays[i].add(delay)
        self.channels[i][camera] += 1

    def sample(self, row: dict) -> None:
        i = self._index(row["timestamp_ns"] / 1e6)
        if i is not None:
            self.samples[i].add(row)
            self.sampled = True

    def summary(self) -> list[dict]:
        result = []
        for i, latency in enumerate(self.delays):
            span = min(self.seconds, self.duration - i * self.seconds)
            resources = self.samples[i].summary()
            # Thread IDs are local to the session. The full trace stays on the board.
            resources.pop("sampled_threads", None)
            if sum(self.channels[i]) != latency.count:
                raise ValueError("分段检测数与延迟样本数不符")
            result.append({"start_seconds": i * self.seconds, "seconds": span, "detected_frames": latency.count,
                           "detections_by_channel": self.channels[i], "detection_fps": latency.count / span,
                           "latency_ms": latency.summary(), "resources": resources if self.sampled else None})
        return result


def last_summary(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"missing JSONL file {path}")
    with path.open("rb") as source:
        source.seek(max(0, path.stat().st_size - (2 << 20)))
        lines = source.read().strip().splitlines()
    result = parse_object(lines[-1] if lines else b"", str(path))
    if result.get("type") != "summary":
        raise ValueError(f"missing final summary in {path}")
    return result


def sample_path(output: Path, kind: str) -> Path:
    """The two native pipelines publish telemetry in different locations."""
    return (output / "trace" if kind in SINGLE else output) / "samples.jsonl"


def _resource_window(output: Path, low: float, seconds: float, intervals: IntervalStats | None,
                     checkpoint: Checkpoint = None) -> dict:
    resources = _Resources()
    high = low + 1000 * seconds if seconds else float("inf")
    resources.read(output / "samples.jsonl", low, high, intervals, checkpoint)
    return resources.summary()


class _AssociationTimes:
    """Join a returned embedding to its exact person box and the local track's first observation."""
    _FRAME_LIMIT = 1024
    _MAX_PENDING = _FRAME_LIMIT * 4  # four native crop candidates per frame

    def __init__(self, stages: dict[str, Distribution]) -> None:
        self.stages = stages
        self.frames = {}
        self.first = OrderedDict()
        self.pending = OrderedDict()
        self.pending_count = self.evicted = 0
        self.unmatched = self.censored = self.out_of_order = 0

    def _defer(self, row: dict, counted: bool) -> None:
        # Older asynchronous logs can write a feature before the corresponding
        # tracker row. Keep only the numeric join fields, never an entire JSON line.
        fields = ("camera_id", "frame_id", "det_id", "local_id", "global_id",
                  "timestamp_ms", "association_age_ms")
        if row.get("completed_ms") is not None:
            fields += ("completed_ms",)
        if not all(type(row.get(k)) in (int, float) for k in fields):
            self.unmatched += counted
            return
        if self.pending_count >= self._MAX_PENDING:
            _, evicted = self.pending.popitem(last=False)
            self.pending_count -= len(evicted)
            expired = sum(in_window for _, in_window in evicted)
            self.unmatched += expired
            self.evicted += expired
        saved = {k: row[k] for k in fields}
        if row.get("method") == "retained":
            saved["method"] = "retained"
        key = row["camera_id"], row["frame_id"]
        self.pending.setdefault(key, []).append((saved, counted))
        self.pending_count += 1

    def finish(self) -> None:
        self.unmatched += sum(counted for group in self.pending.values() for _, counted in group)
        self.pending.clear()
        self.pending_count = 0

    def observe(self, row: dict) -> None:
        camera = row["camera_id"]
        pending = self.pending.pop((camera, row.get("frame_id")), ()) if self.pending else ()
        self.pending_count -= len(pending)
        local = {d["det_id"]: d["local_id"] for d in row.get("detections", [])
                 if d.get("class_id") == 0 and d.get("local_id") is not None and "det_id" in d}
        if not local:
            if pending:
                self.unmatched += sum(counted for _, counted in pending)
            return
        source = row["timestamp_ms"]
        finished = source + row["capture_to_detection_ms"]
        # Native batches finish in a fraction of a second. Bound both indexes
        # even if the source runs for a day and keeps introducing new people.
        if len(self.frames) >= self._FRAME_LIMIT:
            del self.frames[next(iter(self.frames))]
        self.frames[camera, row["frame_id"]] = source, finished, local
        for person in local.values():
            key = (camera, person)
            self.first.setdefault(key, (source, finished, row["counted"]))
            self.first.move_to_end(key)
            if len(self.first) > 4096:
                self.first.popitem(last=False)
        for association, counted in pending:
            self.assign(association, counted)

    def assign(self, row: dict, counted: bool) -> None:
        camera = row.get("camera_id")
        origin = self.frames.get((camera, row.get("frame_id")))
        if origin is None:
            self._defer(row, counted)
            return
        person = row.get("local_id")
        if (person is None or origin[2].get(row.get("det_id")) != person
                or row.get("global_id") is None or row.get("association_age_ms") is None
                or abs(origin[0] - row["timestamp_ms"]) > .001):
            self.unmatched += counted
            return
        decision = row["timestamp_ms"] + row["association_age_ms"]
        if decision < origin[1]:
            self.out_of_order += counted
            return
        if counted:
            self.stages["detection_to_association"].add(decision - origin[1])
            if row.get("completed_ms") is not None:
                if row["completed_ms"] <= decision:
                    self.stages["feature_to_association"].add(decision - row["completed_ms"])
                else:
                    self.out_of_order += 1
        key = (camera, person)
        initial = self.first.get(key)
        if initial is None:
            return
        self.first[key] = None
        if counted and initial[2] and row.get("method") != "retained":
            self.stages["first_assignment"].add(decision - initial[0])
            self.stages["detection_to_first_assignment"].add(decision - initial[1])
        elif counted:
            self.censored += 1


def _check_dispatch(meta: dict, summary: dict, params: dict) -> None:
    """Do not attribute work done by a different command to a requested dual setup."""
    for key in ("schedule", "reid", "osnet_interval_ms", "osnet_queue_depth", "association_batch_ms"):
        if key in summary and key in meta and meta[key] != summary[key]:
            raise ValueError(f"dual summary and header disagree on {key}")
    if meta.get("type") != "meta":
        return
    active = {"schedule", "reid", "benchmark_seconds", "warmup_seconds", "sync_tolerance_ms",
              "preview", "web_fps", "model"}
    if params.get("reid"):
        active.update({"osnet_model", "osnet_interval_ms", "osnet_queue_depth"})
    # Legacy imports can have only a model name, without a native job plan.
    if "osnet_queue_depth" in params:
        for key in sorted(active):
            value = meta.get(key)
            if key in ("model", "osnet_model") and isinstance(value, str):
                value = Path(value).stem
            if value != params.get(key):
                raise ValueError(f"dual run does not match the plan for {key}")


def _check_workers(meta: dict, summary: dict, all_cores: Counter) -> bool:
    """Per-core counters include warmup. Never compare them with window-only frame counts."""
    if "osnet_queue_depth" not in meta:
        return True
    totals = summary.get("cores")
    if not isinstance(totals, list) or len(totals) != 3 or not all(isinstance(c, dict) for c in totals):
        return False
    for core, values in enumerate(totals):
        if (values.get("core") != core or values.get("detections") != all_cores[core]
                or type(values.get("osnet_runs")) is not int or values["osnet_runs"] < 0
                or values["osnet_runs"] and (core != 2 or not meta["reid"])):
            return False
    counts = [c.get("osnet_runs") for c in summary["channels"]]
    return all(type(n) is int and n >= 0 for n in counts) and sum(counts) == totals[2]["osnet_runs"]


def _dual(output: Path, kind: str, summary: dict, details: bool, params: dict, checkpoint: Checkpoint = None) -> dict:
    channels = []
    warnings = []
    sync = summary.get("frame_sync", {})
    web = summary.get("web", {})
    if not sync:
        warnings.append("旧版记录缺少帧配对统计，不能据此判定两路同步。")
    for c in summary["channels"]:
        n, detected = c["valid_source_frames"], c["inferred"]
        coverage = ratio(detected, n)
        channel = {
            "id": c["camera_id"], "valid_frames": n, "detected_frames": detected,
            "corrected_frames": c["corrected"], "detection_fps": c["detection_fps"],
            "capture_fps": c.get("capture_fps"), "prediction_fps": c.get("prediction_fps"),
            "output_fps": c.get("output_fps"), "detection_coverage": coverage,
            "drop_rate": (n - detected) / n if n else None,
            "window_seconds": c.get("window_seconds"), "source": c.get("source"),
            "association_events": c.get("association_events"), "osnet_runs": c.get("osnet_runs"),
            "osnet_invalid": c.get("osnet_invalid"), "osnet_stale": c.get("osnet_stale"),
            "osnet_total_ms": c.get("osnet_total_ms"),
            "drops": {k: v for k, v in c.items() if k.endswith(("_dropped", "_replaced", "_expired"))},
            **_quantiles(c.get("capture_to_detection_ms", {})),
        }
        if "window_seconds" in c:
            channel.update(output_frames=c.get("window_preview_frames"),
                           prediction_frames=c.get("window_predicted_frames"),
                           stages=c.get("stage_ms"), sync_drop_reasons=c.get("sync_drop_reasons"))
        channels.append(channel)
    if len(channels) != 2 or [c["id"] for c in channels] != [0, 1]:
        raise ValueError("dual summary must include camera 0 and 1 in order")
    meta = {}
    path = output / "events.jsonl"
    if path.is_file():
        with path.open("rb") as f:
            meta = parse_object(f.readline(2 << 20), str(path))
        if meta.get("type") != "meta":
            raise ValueError(f"invalid dual-camera event metadata: {path}")
        for source in meta.get("sources", []):
            _check_source(kind, source, {})
    _check_dispatch(meta, summary, params)
    seconds = meta.get("benchmark_seconds", summary.get("benchmark_seconds", 0))
    if seconds != summary.get("benchmark_seconds", seconds):
        raise ValueError("dual metadata and summary disagree on benchmark_seconds")
    counts = DualEventCounts(meta, seconds)
    low = meta.get("window_start_ms", 0)
    minutes = IntervalStats(True, low, seconds) if details and 120 <= seconds <= 86400 else None
    durations = {c["window_seconds"] for c in channels}
    actual_seconds = durations.pop() if len(durations) == 1 else None
    complete = summary.get("stop_reason") in ({"duration"} if seconds else {"eof", "duration"})
    if seconds and summary.get("full_window") is False:
        complete = False
    if summary.get("event_log_dropped"):
        warnings.append(f'原生日志队列丢失 {summary["event_log_dropped"]} 条事件。')
        complete = False
    metrics = {
        **_aggregate(channels), "clock": "source_timestamp", "window_seconds": actual_seconds or seconds or None,
        "window_complete": complete, "resource_scope": "window" if seconds else "run",
        "cores": summary.get("cores"), "sync_scope": "run",
        "association_policy": {key: meta[key] for key in (
            "association_batch_ms", "association_max_wait_ms", "association_settlement") if key in meta},
        "sync_max_ms": sync.get("max_skew_ms"), **_quantiles(sync.get("skew_ms", {}), "sync"),
        "frame_sync": sync, "web_output_fps": web.get("output_fps"), "web": web,
        "thresholds_passed": summary.get("thresholds_passed") if seconds else None,
        "warnings": warnings, **_resource_window(output, low, seconds, minutes, checkpoint),
    }
    if not details:
        return metrics
    if not meta:
        warnings.append("缺少 events.jsonl，仅使用原生摘要。")
        metrics["window_complete"] = False
        return metrics
    stages, cores, methods = defaultdict(Distribution), Counter(), Counter()
    all_cores = Counter()
    association_times = _AssociationTimes(stages)
    ages = [Distribution(), Distribution()]
    last = [-1, -1]
    for row in rows(path, checkpoint=checkpoint):
        if row["type"] not in {"detection", "association"}:
            continue
        counted = counts.add(row)
        if "osnet_queue_depth" in meta:
            core = row.get("core")
            if type(core) is not int or core not in (0, 1, 2):
                raise ValueError("invalid dual core")
            if row["type"] == "association":
                if core != 2 or not meta["reid"]:
                    raise ValueError("unexpected OSNet dispatch")
            else:
                if meta["schedule"] == "dedicated" and core != row["camera_id"]:
                    raise ValueError("unexpected dedicated YOLO dispatch")
                all_cores[core] += 1
        if row["type"] == "association":
            association_times.assign(row, counted)
            if not counted:
                continue
            for key in ("osnet_queue_ms", "osnet_ms", "association_age_ms"):
                stages[key.removesuffix("_ms")].add(row.get(key))
            if "method" in row:
                methods[row["method"]] += 1
            continue
        row.setdefault("counted", counted)
        association_times.observe(row)
        if not counted:
            continue
        camera = row["camera_id"]
        if camera not in (0, 1) or row["frame_id"] <= last[camera]:
            raise ValueError(f"invalid or repeated dual frame {camera}/{row['frame_id']}")
        last[camera] = row["frame_id"]
        for key in ("decode_ms", "rga_ms", "queue_ms", "rknn_ms", "input_bind_ms", "rknn_run_ms",
                    "output_get_ms", "postprocess_ms", "track_ms", "reorder_ms", "capture_to_detection_ms"):
            stages[key.removesuffix("_ms")].add(row.get(key))
        if minutes:
            if "timestamp_ms" in row:
                minutes.detection(row)
            else:
                minutes = None  # Legacy logs can have counted flags but no absolute source clock.
        ages[camera].add(row["capture_to_detection_ms"])
        cores[str(row["core"])] += 1
    association_times.finish()
    if not _check_workers(meta, summary, all_cores):
        warnings.append("全程分核任务数与检测日志或两路特征调用计数不符。")
        metrics["window_complete"] = False
    for channel, age, native in zip(channels, ages, summary["channels"]):
        differences = counts.mismatches(native)
        if "association_events" in differences:
            camera = channel["id"]
            warnings.append(f"相机 {camera} 全程关联事件有 {counts.associations[camera]} 条，"
                            f"原生摘要记录 {channel['association_events']} 条。")
            metrics["window_complete"] = False
        if ("inferred" in differences or "corrected" in differences
                or age.count != counts.detections[channel["id"]]):
            warnings.append(f"相机 {channel['id']} 检测日志、推理与校正帧数不符。")
            metrics["window_complete"] = False
        if age.count:
            channel.update(_quantiles(age.summary()))
    if association_times.unmatched:
        warnings.append(f"有 {association_times.unmatched} 条关联未匹配到原始行人检测框，未计入框至关联耗时。")
    if association_times.evicted:
        warnings.append(f"其中 {association_times.evicted} 条在乱序关联缓存达到上限时被移出。")
    if association_times.out_of_order:
        warnings.append(f"有 {association_times.out_of_order} 条关联的结算时间早于检测或特征完成，省略负时间差。")
    metrics.update(stages=_stages(stages), core_detections=dict(cores), association_methods=dict(methods),
                   unmatched_associations=association_times.unmatched, censored_assignments=association_times.censored)
    metrics.update(_quantiles(metrics["stages"].get("capture_to_detection", {})))
    if minutes and metrics["window_complete"]:
        metrics["minutes"] = minutes.summary()
    return metrics


SINGLE_LIMITS = {"benchmark_seconds": 86400, "warmup_seconds": 86400, "detect_fps": 1000}


def single_timing(params: dict, header: dict, config: dict) -> dict[str, float]:
    """Reconcile requested settings, native JSONL and both formats of Trace metadata."""
    arguments, benchmark = config.get("arguments", {}), config.get("benchmark", {})
    if not isinstance(arguments, dict) or not isinstance(benchmark, dict):
        raise ValueError("invalid single-camera trace settings")
    result = {}
    for key, maximum in SINGLE_LIMITS.items():
        option = "--" + key.replace("_", "-")
        bench_key = {"warmup_seconds": "warmup", "benchmark_seconds": "seconds"}.get(key, key)
        for record, name in ((params, key), (header, key), (arguments, option), (benchmark, bench_key)):
            if name not in record:
                continue
            raw = record[name]
            if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
                raise ValueError(f"invalid measurement setting {key}")
            try:
                value = float(raw)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"invalid measurement setting {key}") from exc
            if not 0 <= value <= maximum or result.get(key, value) != value:
                raise ValueError(f"invalid or conflicting measurement setting {key}")
            result[key] = value
        result.setdefault(key, 0.)
    if result["warmup_seconds"] and not result["benchmark_seconds"]:
        raise ValueError("a measurement window is required with warmup")
    return result


def _single(trace_dir: Path, events: Path, kind: str, summary: dict, params: dict,
            checkpoint: Checkpoint = None) -> dict:
    warnings = []
    records = rows(events, checkpoint=checkpoint)
    header = next(records, {})
    settings = single_timing(params, header, {})
    if "core_masks" in header and header["core_masks"] != summary.get("core_masks", header["core_masks"]):
        raise ValueError("single-camera header and summary disagree on core_masks")
    seconds, warmup = settings["benchmark_seconds"], settings["warmup_seconds"]
    valid, source = summary.get("window_inputs"), summary.get("source", {})
    if valid is not None and not seconds:
        # Native totals count the entire run. A timed run also submits a
        # boundary frame and can have warmup frames outside window_inputs.
        discarded = sum(source.get(k, 0) for k in ("corrupt_dropped", "timestamp_dropped",
                                                       "sequence_dropped", "packet_pool_dropped"))
        full_count = source["dequeued"] - discarded if "dequeued" in source else None
        if ((full_count is not None and valid != full_count)
                or any(summary.get(k, 0) > valid for k in ("decoded_count", "inference_count", "frame_count"))):
            raise ValueError("window_inputs differs from the full run; supply its Trace directory or "
                             "the original benchmark_seconds and warmup_seconds")
    origin = summary.get("capture_origin_ms", 0)
    low = origin + 1000 * warmup
    high = low + 1000 * seconds if seconds else float("inf")
    window_complete = not seconds or summary.get("capture_last_ms", 0) >= high - 0.001
    if seconds and ("capture_origin_ms" not in summary or "window_inputs" not in summary):
        raise ValueError("single-camera JSONL lacks measurement window counters")
    if not window_complete:
        warnings.append("窗口不足或旧日志未记录最后采集时刻，无法核实完整时长。")
    minutes = IntervalStats(False, low, seconds) if 120 <= seconds <= 86400 else None
    duration = seconds or (summary["elapsed_ms"] / 1000)
    rate_seconds = duration if window_complete or "capture_last_ms" not in summary else None
    stages, workers = defaultdict(Distribution), Counter()
    totals = Counter()
    recent = {}
    detected = corrected = predicted = snapshot_predictions = emitted = 0
    prediction_recorded = tracks_recorded = True
    rate_policy = None
    samples = trace_dir / "samples.jsonl"
    trace_enabled = params.get("trace", True)
    sampled = trace_enabled and samples.is_file()
    resources = _Resources()
    for index, row in enumerate(chain((header,), records)):
        tag = row.get("type")
        if (index == 0) != (tag == "camera_live"):
            warnings.append("单路日志缺少首行元数据或包含重复头。")
            window_complete = False
        if tag == "camera_live":
            _check_source(kind, row, params)
            rate_policy = row.get("detect_rate_policy")
        totals["summary"] += tag == "summary"
        if tag == "resource" and not sampled:
            resources.add(row)
        if tag not in {"frame", "detection", "late_detection"}:
            continue
        totals[tag] += 1
        if "frame_id" in row:
            fid = row["frame_id"]
            if fid not in recent and len(recent) >= 1024:
                del recent[next(iter(recent))]
            identity = recent.setdefault(fid, {"sequence": row.get("sequence")})
            branch = "output" if tag == "frame" else "detection"
            if branch in identity or row.get("sequence") != identity["sequence"]:
                raise ValueError(f"inconsistent single-camera {branch} for frame {fid}")
            identity[branch] = True
        if seconds and not low <= row["arrival_ms"] < high:
            # Capture stops immediately after the first packet outside the
            # window. Completion of earlier jobs may occur later than that.
            if high + 0.001 < row["arrival_ms"] < summary.get("capture_last_ms", 0) - 0.001:
                raise ValueError("capture continued beyond the supplied benchmark_seconds and warmup_seconds")
            continue
        if tag == "frame":
            emitted += 1
            prediction_recorded &= "prediction_ms" in row
            if (row.get("prediction_ms") or 0) > 0:
                snapshot_predictions += 1
                tracks_recorded &= isinstance(row.get("tracks"), list)
                predicted += bool(row.get("tracks"))
            if "output_monotonic_ms" in row and "arrival_ms" in row:
                stages["arrival_to_output"].add(row["output_monotonic_ms"] - row["arrival_ms"])
            stages["stabilization"].add(row.get("stabilization", {}).get("total_ms")
                                        if row.get("stabilization", {}).get("enabled") else None)
            continue
        detected += 1
        corrected += tag == "detection"
        if "worker" in row:
            workers[str(row["worker"])] += 1
        for key in ("preprocess_ms", "infer_ms", "postprocess_ms"):
            stages[key.removesuffix("_ms")].add(row.get(key))
        if "completed_ms" in row and "arrival_ms" in row:
            if minutes:
                minutes.detection(row)
            stages["arrival_to_detection"].add(row["completed_ms"] - row["arrival_ms"])
    logged = totals["detection"] + totals["late_detection"]
    omitted = max(0, summary.get("late_results_dropped", 0) - totals["late_detection"]) if not seconds else 0
    if (totals["summary"] != 1 or summary.get("frame_count", totals["frame"]) != totals["frame"]
            or summary.get("accepted_results", totals["detection"]) != totals["detection"]
            or summary["inference_count"] != logged + omitted):
        warnings.append("逐帧日志和原生汇总的输出、检测或校正帧数不一致。")
        window_complete = False
    if not seconds:
        # Outside benchmark mode native JSONL omits late_detection rows.
        detected, corrected = summary["inference_count"], summary.get("accepted_results")
    skipped = None if settings["detect_fps"] else 0
    trace = None
    if trace_enabled and (trace_dir / "trace.bin").is_file():
        trace = analyze_trace(trace_dir, checkpoint=checkpoint)
        warnings.extend(trace["diagnostics"])
        if trace["diagnostics"]:
            window_complete = False
        else:
            skipped = trace["dropped"].get("Detection: rate limit", 0)
            counts = trace["counts"]
            if trace["captured"] != summary.get("source", {}).get("dequeued", trace["captured"]):
                warnings.append("Trace 采集帧总数与 JSONL 出队帧数不一致。")
                window_complete = False
            if (counts.get("capture", 0), counts.get("detection", 0), counts.get("output", 0)) != (
                    valid, detected, emitted):
                warnings.append("Trace 采集时刻与 JSONL 到达时刻的窗口计数不一致，采用业务日志口径。")
                skipped = None if settings["detect_fps"] else 0
    elif params.get("trace") is True:
        warnings.append("已请求 Trace，但没有生成 trace.bin。")
        window_complete = False
    if not seconds:
        skipped = summary.get("detect_rate_skipped", 0)
    if sampled:
        resources.read(samples, low if seconds else 0, high, minutes, checkpoint)
    values = _stages(stages)
    detection_latency = values.get("arrival_to_detection", {})
    if detection_latency.get("count", 0) != detected:
        warnings.append("部分推理缺少到达至完成耗时。仅保留已记录样本的阶段分布，检测分位数留空。")
        detection_latency = {}
    if trace and not trace["diagnostics"]:
        for stage in ("Decode", "Surface wait", "NPU input", "NPU run", "NPU output", "Track", "Render", "Encode"):
            if stage in trace["stages"]:
                values[stage.lower().replace(" ", "_")] = trace["stages"][stage]
    stream = summary.get("stream", {})
    web = summary.get("web", {})
    if stream.get("status") == "error" or (params.get("stream") and stream.get("status") != "stopped"):
        detail = stream.get("error") or stream.get("status") or "未记录结束状态"
        warnings.append(f"编码推流未正常完成，检测结果仍保留。原因是 {detail}。")
        window_complete = False
    if stream.get("send_errors"):
        warnings.append(f'本机 UDP 推流发送失败 {stream["send_errors"]} 次。')
        window_complete = False
    if params.get("stream") and emitted and not stream.get("encoded"):
        warnings.append("已有输出，但请求的本机码流没有成功编码帧。")
        window_complete = False
    if not prediction_recorded:
        snapshot_predictions = None
    if not tracks_recorded or not prediction_recorded:
        predicted = None
    return {
        **({"minutes": minutes.summary()} if minutes and window_complete and detection_latency else {}),
        "clock": "arrival", "window_seconds": duration, "window_complete": window_complete,
        "resource_scope": "window" if sampled and seconds else "run",
        "valid_frames": valid, "detected_frames": detected, "corrected_frames": corrected,
        "output_frames": emitted, "prediction_frames": predicted,
        "prediction_basis": "nonempty_tracks", "snapshot_prediction_frames": snapshot_predictions,
        "snapshot_prediction_fps": ratio(snapshot_predictions, rate_seconds),
        "capture_fps": ratio(valid, rate_seconds), "detection_fps": ratio(detected, rate_seconds),
        "output_fps": ratio(emitted, rate_seconds), "prediction_fps": ratio(predicted, rate_seconds),
        "detection_coverage": ratio(detected, valid), "rate_skipped": skipped,
        "drop_rate": ratio(valid - detected - skipped, valid) if valid is not None and skipped is not None else None,
        "source": summary.get("source"), "worker_detections": dict(workers),
        "detect_rate_policy": rate_policy, "surface_wait_run": summary.get("surface_wait"),
        "drops": {k: v for k, v in summary.items() if k.endswith(("_dropped", "_discarded"))},
        "stages": values, "trace": trace, "stream": stream, "encoded_fps": stream.get("encoded_fps"),
        "web": web, "web_output_fps": web.get("output_fps"),
        "cpu_percent": summary.get("cpu_percent"), "warnings": warnings,
        **resources.summary(), **_quantiles(detection_latency),
        **_quantiles(values.get("arrival_to_output", {}), "output"),
    }


def _multi_events(path: Path, channel: dict, channel_count: int,
                  stages: dict[str, Distribution], checkpoint: Checkpoint = None, *,
                  confirmed_ticks: bool = False) -> tuple[dict, str | None]:
    """Cross-check the event identities before attributing their latencies to one stream."""
    i = channel["channel_id"]
    found = outputs = accepted = accepted_flags = repeated = duplicate_flags = 0
    last = {"detection": -1, "frame": -1}
    displayed = -1
    latency = Distribution()
    footer = None
    for index, row in enumerate(rows(path, checkpoint=checkpoint)):
        tag = row.get("type")
        if "channel_id" in row and (type(row["channel_id"]) is not int or row["channel_id"] != i):
            return {}, f"通道 {i} 的第 {index + 1} 条事件与通道编号不符。"
        if index == 0:
            if tag != "multi_video" or row.get("channel_id") != i:
                return {}, f"通道 {i} 缺少元数据。"
            if row.get("channels", channel_count) != channel_count:
                return {}, f"通道 {i} 元数据中的通道数与汇总不符。"
            continue
        if footer is not None or tag == "multi_video":
            return {}, f"通道 {i} 元数据重复或结束记录后仍有事件。"
        if tag == "output_end":
            footer = row
            continue
        if tag not in last:
            continue
        # Old logs can lack these fields. A repeated output may display the
        # same source frame, but its output tick still advances.
        field = "output_index" if tag == "frame" else "source_frame_index"
        if field in row:
            sequence = row[field]
            if type(sequence) is not int or sequence <= last[tag]:
                return {}, f"通道 {i} 的 {field} 无效、重复或倒退。"
            if tag == "detection" and sequence >= channel["grabbed"]:
                return {}, f"通道 {i} 的检测源序号超出已抓取帧范围。"
            last[tag] = sequence
        if tag == "frame":
            outputs += 1
            if confirmed_ticks and (not {"source_frame_index", "output_index", "duplicate"} <= row.keys()
                                    or last[tag] >= channel["grabbed"]):
                return {}, f"通道 {i} 缺少画面序号或输出时隙超出了已确认的源帧。"
            if "source_frame_index" in row:
                source = row["source_frame_index"]
                if type(source) is not int or not 0 <= source < channel["grabbed"] or source < displayed:
                    return {}, f"通道 {i} 的画面源帧号无效。"
                if "output_index" in row and source > row["output_index"]:
                    return {}, f"通道 {i} 使用了晚于输出时隙的源帧。"
                if "duplicate" in row and row["duplicate"] != (source == displayed):
                    return {}, f"通道 {i} 重复帧标记与画面源帧号不符。"
                displayed = source
            if "duplicate" in row:
                if type(row["duplicate"]) is not bool:
                    return {}, f"通道 {i} 的重复帧标记无效。"
                duplicate_flags += 1
                repeated += row["duplicate"]
            continue
        found += 1
        if "accepted" in row:
            if type(row["accepted"]) is not bool:
                return {}, f"通道 {i} 的检测校正标记无效。"
            accepted_flags += 1
            accepted += row["accepted"]
        latency.add(row.get("source_to_result_ms"))
        for k in ("queue_wait_ms", "preprocess_ms", "infer_ms", "postprocess_ms", "source_to_result_ms"):
            stages[k.removesuffix("_ms")].add(row.get(k))
    if footer is None or footer.get("channel_id") != i:
        return {}, f"通道 {i} 缺少结束记录。"
    if (found != channel["inference_count"] or latency.count != found or outputs != channel["output_frames"]
            or footer.get("output_frames", outputs) != outputs
            or channel["accepted_results"] > found
            or (accepted_flags and (accepted_flags != found or accepted != channel["accepted_results"]))
            or (duplicate_flags and (duplicate_flags != outputs or channel.get("repeated_frames", repeated) != repeated))):
        return {}, f"通道 {i} 检测、校正、耗时或输出事件数与原生汇总不符。"
    return latency.summary(), None


def _multi(output: Path, summary: dict, params: dict, checkpoint: Checkpoint = None) -> dict:
    seconds = summary["elapsed_ms"] / 1000
    stages, resources, channels, warnings = defaultdict(Distribution), _Resources(), [], []
    resources.read(output / "resources.jsonl", checkpoint=checkpoint)
    confirmed = summary.get("decode_timing_policy") == "post_start_reads_including_drops_v1"
    for c in summary["channels"]:
        i, n, detected = c["channel_id"], c["grabbed"], c["inference_count"]
        if type(i) is not int or i not in range(4):
            raise ValueError("unexpected multi-video channel")
        advertised = c.get("advertised_frames")
        mismatch = c.get("frame_count_mismatch") or (
            summary.get("stop_reason") == "eof" and advertised and advertised > 0 and n != advertised)
        if mismatch:
            warnings.append(f"通道 {i} 在 EOF 时读到 {n} 帧，容器声明 {advertised} 帧。")
        if confirmed and summary.get("stop_reason") in {"eof", "duration"}:
            if (c["output_frames"] + c["output_ticks_skipped"] != n
                    or c["decoded"] + c["decode_late_dropped"] + c["pool_dropped"] != n
                    or c["timing"]["decode"]["count"] != max(0, n - 1)):
                warnings.append(f"通道 {i} 取帧、解码采样、丢弃或输出时隙的计数不一致。")
            if params.get("record") and (c["recorded_frames"] != n or c["output_ticks_skipped"]):
                warnings.append(f"通道 {i} 录制未覆盖已确认的全部时隙。")
        predicted = c.get("tracking", {}).get("prediction_frames")
        skipped = c.get("detection_rate_skipped", 0)
        repeated = c.get("repeated_frames")
        if repeated is not None and (type(repeated) is not int or not 0 <= repeated <= c["output_frames"]):
            raise ValueError("invalid repeated output count")
        unique = c["output_frames"] - repeated if repeated is not None else None
        channel = {
            "id": i, "valid_frames": n, "detected_frames": detected,
            "advertised_frames": advertised, "frame_count_mismatch": bool(mismatch),
            "corrected_frames": c["accepted_results"], "prediction_frames": predicted,
            "output_frames": c["output_frames"], "repeated_frames": repeated,
            "unique_output_frames": unique, "unique_output_fps": ratio(unique, seconds),
            "recorded_frames": c.get("recorded_frames"), "decoded_frames": c.get("decoded"),
            "capture_fps": ratio(n, seconds), "detection_fps": c["detection_fps"],
            "output_fps": c["output_fps"], "prediction_fps": ratio(predicted, seconds),
            "detection_coverage": ratio(detected, n), "drop_rate": ratio(n - detected - skipped, n),
            "source_fps": c.get("source_fps"), "core_results": c.get("core_results"),
            "stages": _native_stages(c["timing"]), "scheduler": c.get("scheduler"),
            "drops": {k: v for k, v in c.items() if k.endswith(("_dropped", "_skipped"))},
            **_quantiles({}),
        }
        channels.append(channel)
        events = output / f"stream_{i}/results.jsonl"
        if not events.is_file() or c.get("event_dropped"):
            warnings.append(f"通道 {i} 检测事件缺失，无法合并精确分位数。")
            continue
        measured, warning = _multi_events(events, c, len(summary["channels"]), stages, checkpoint,
                                          confirmed_ticks=confirmed)
        if warning:
            warnings.append(warning)
        elif measured:
            # Use the same samples as the aggregate, without native histogram rounding.
            channel["stages"]["source_to_result"] = measured
            channel["detection_percentile_source"] = "results.jsonl"
            channel.update(_quantiles(measured))
    if not channels or len(channels) != len({c["id"] for c in channels}):
        raise ValueError("missing or duplicated multi-video channel")
    if "inference_count" in summary and summary["inference_count"] != sum(c["detected_frames"] for c in channels):
        warnings.append("多路推理总数与各通道之和不符。")
    values = _stages(stages) if not warnings else {}
    # The longest decoder determines the wall clock. A shorter input may
    # already have drained at the requested deadline. Check source clocks
    # independently and allow one frame of scheduler boundary uncertainty.
    duration = params.get("duration_seconds", 0)
    if duration > seconds and summary.get("stop_reason") == "eof":
        warnings.append("文件先结束，未覆盖请求时长。")
    for channel in channels:
        fps = channel["source_fps"]
        if fps and fps > 0:
            span = channel["valid_frames"] / fps
            channel["source_span_seconds"] = span
            if duration and span + 1 / fps < duration:
                warnings.append(f"通道 {channel['id']} 仅取得 {span:.3f} 秒媒体帧，未覆盖请求时长。")
    spans = [c["source_span_seconds"] for c in channels if "source_span_seconds" in c]
    common = min([seconds, *spans]) if len(spans) == len(channels) else None
    video_totals = {key: sum(c[key] for c in channels)
                    for key in ("unique_output_frames", "unique_output_fps", "recorded_frames",
                                "decoded_frames", "repeated_frames")
                    if all(c[key] is not None for c in channels)}
    return {**_aggregate(channels), **video_totals, **resources.summary(), "clock": "scheduled_media",
            "resource_scope": "run", "common_media_seconds": common,
            "detect_rate_policy": summary.get("detect_rate_policy"),
            "decode_timing_policy": summary.get("decode_timing_policy"),
            "window_seconds": seconds, "window_complete": not warnings, "warnings": warnings,
            "cpu_percent": summary.get("cpu_percent"), "stages": values,
            **_quantiles(values.get("source_to_result", {}))}


def _file(kind: str, events: Path, summary: dict, checkpoint: Checkpoint = None) -> dict:
    duration = summary["elapsed_ms"] / 1000
    detected, frames = summary["inference_count"], summary["frame_count"]
    if kind in {"video", "image"} and ("dequeued_count" in summary or (
            kind == "image" and (frames != 1 or summary.get("source_fps", 0) > 0)) or (
            kind == "video" and summary["source_fps"] <= 0)):
        raise ValueError(f"recorded media does not match {kind}")
    metrics = {"clock": "file_wall", "window_seconds": duration, "window_complete": True,
               "cpu_percent": summary.get("cpu_percent"), "rss_peak_mib": summary.get("peak_rss_mb"),
               "stages": _native_stages(summary.get("timing", {})),
               "valid_frames": frames, "detected_frames": detected,
               "detection_coverage": ratio(detected, frames), "processing_ms": summary["elapsed_ms"]}
    if kind != "image":
        metrics["detection_fps"] = ratio(detected, duration)
    if kind in {"image", "video"}:
        sources = Counter()
        index = footers = 0
        for row in rows(events, checkpoint=checkpoint):
            footers += row.get("type") == "summary"
            if row.get("type") == "frame":
                if row.get("frame_index", index) != index:
                    metrics["window_complete"] = False
                index += 1
                sources[row.get("tracks_source")] += 1
        if footers != 1 or not metrics["window_complete"] or index != frames:
            metrics.update(window_complete=False, warnings=["源帧序号、帧数或文件汇总不一致。"])
        advertised = summary.get("advertised_frames")
        metrics["advertised_frames"] = advertised
        if kind == "video" and advertised is not None and advertised != frames:
            metrics["window_complete"] = False
            metrics.setdefault("warnings", []).append(f"解码 {frames} 帧，容器声明 {advertised} 帧。")
        if kind == "image":
            return metrics
        detector = metrics["stages"].get("detector", {})
        if detector:
            if detector["count"] != detected:
                raise ValueError("detector latency count does not match video inference_count")
            metrics.update(_quantiles(detector), detection_percentile_source="file_detector")
        metrics.update(source_fps=summary["source_fps"], output_fps=summary["processing_fps"],
                       output_frames=frames, prediction_frames=sources["lk"],
                       prediction_fps=ratio(sources["lk"], duration), track_sources=dict(sources))
    else:
        n = summary["dequeued_count"]
        latency, resources, stages = Distribution(), _Resources(), defaultdict(Distribution)
        for index, row in enumerate(rows(events, checkpoint=checkpoint)):
            if index == 0 and row.get("type") != "camera":
                metrics["window_complete"] = False
            if row["type"] == "frame":
                latency.add(row.get("latency_ms"))
                for key in ("preprocess_ms", "infer_ms", "postprocess_ms"):
                    stages[key.removesuffix("_ms")].add(row.get(key))
            elif row["type"] == "resource":
                resources.add(row)
        metrics.update(clock="source_timestamp", valid_frames=n, capture_fps=summary["dequeued_fps"],
                       detection_coverage=ratio(detected, n), drop_rate=ratio(n - detected, n),
                       observed_source_fps=summary["observed_source_fps"],
                       driver_sequence_gaps=summary["driver_sequence_gaps"],
                       drops={k: summary[k] for k in ("stale_dropped", "corrupt_dropped", "sequence_dropped",
                                                      "timestamp_dropped") if k in summary})
        metrics["stages"].update(_stages(stages))
        metrics.update(_quantiles(latency.summary()))
        metrics.update(resources.summary())
        if not metrics["window_complete"] or latency.count != frames:
            metrics.update(window_complete=False, warnings=["YUYV 采集元数据或帧延迟记录不完整。"])
    return metrics


def analyze_output(output: Path, kind: str, params: dict | None = None, *,
                   details: bool = True, events: Path | None = None, checkpoint: Checkpoint = None) -> dict:
    """Normalize native output. With an explicit events log, output is its trace directory."""
    output = Path(output)
    trace_dir = output / "trace" if events is None and (output / "trace/config.json").is_file() else output
    events = events or output / "events.jsonl"
    try:
        if kind in DUAL | {"multi-video", "model-bench"}:
            native = read_object(output / "summary.json")
            if kind in DUAL:
                metrics = _dual(output, kind, native, details, params or {}, checkpoint)
            elif kind == "multi-video":
                metrics = _multi(output, native, params or {}, checkpoint)
            else:
                if native["seconds"] <= 0 or native["total_fps"] < 0:
                    raise ValueError("invalid model benchmark duration or throughput")
                metrics = {"clock": "prepared_rgb", "model_fps": native["total_fps"],
                           "window_seconds": native["seconds"], "cores": native["cores"],
                           "warmup_seconds": native.get("warmup_seconds"), "runtime": native.get("runtime"),
                           "window_complete": True}
        elif kind in SINGLE | {"image", "video", "camera-yuyv"}:
            native = last_summary(events)
            metrics = (_single(trace_dir, events, kind, native, params or {}, checkpoint) if kind in SINGLE
                       else _file(kind, events, native, checkpoint))
        else:
            raise ValueError(f"unsupported measurement kind: {kind}")
        metrics.update(native_status=native.get("status"), stop_reason=native.get("stop_reason"))
        if (native.get("status") in {"failed", "error", "interrupted", "partial"}
                or native.get("stop_reason") in {"signal", "preview_closed", "frame_count_mismatch",
                                                 "capture_deadline", "error"}
                or native.get("error") or native.get("fatal_error")
                or metrics.get("valid_frames") == 0
                or any(c.get("valid_frames") == 0 for c in metrics.get("channels", []))):
            metrics["window_complete"] = False
        if not metrics["window_complete"] and not metrics.get("warnings"):
            metrics["warnings"] = ["未完成完整计量窗口，结果不可用于性能回归。"]
        for item in (metrics, *metrics.get("channels", [])):
            for key in SCALARS:
                value = item.get(key)
                if value is None:
                    continue
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or (key != "temperature_peak_c" and value < 0)
                        or (key in {"drop_rate", "detection_coverage"} and value > 1)):
                    raise ValueError(f"inconsistent {key}={value!r}")
        return {**dict.fromkeys(SCALARS), "stages": {}, "warnings": [], **metrics}
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"{output}: invalid {kind} measurement: {exc}") from exc
