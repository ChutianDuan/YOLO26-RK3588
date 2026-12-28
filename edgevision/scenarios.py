"""Typed, allow-listed adapters from experiment recipes to native programs."""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import ROOT
from .models import list_models, validate_config

RUNS = ROOT / "runs"
RECIPES = ROOT / "configs/scenarios"
NATIVE = ROOT / "yolo_run"
PROGRAMS = {
    "dual-replay": "camera_multi_live", "dual-camera": "camera_multi_live",
    "single-replay": "camera_live", "single-camera": "camera_live",
    "camera-yuyv": "camera_run", "image": "yolo_run", "video": "yolo_run",
    "multi-video": "yolo_multi", "model-bench": "dual_inference_bench",
}
DUAL = frozenset({"dual-replay", "dual-camera"})
SINGLE = frozenset({"single-replay", "single-camera"})
CAMERAS = frozenset({"camera-yuyv", "single-camera", "dual-camera"})
REPLAY = frozenset({"single-replay", "dual-replay"})
ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,95}")
IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
VIDEO = {".mov", ".mp4", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".mpg", ".mpeg"}
MAX_BATCH = 256
COCO = "yolo26s_coco_int8"
TRAFFIC = "yolo26s_800x608_int8"
OSNET = "osnet_x0_25_fp16"


def _catalog() -> dict[str, dict]:
    data = json.loads((RECIPES / "catalog.json").read_text(encoding="utf-8"))
    if data.get("version") != 1 or not isinstance(data.get("scenarios"), list):
        raise ValueError("unsupported scenario catalog")
    result = {}
    for row in data["scenarios"]:
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not ID.fullmatch(row["id"]) or row["id"] in result
                or row.get("kind") not in PROGRAMS
                or not isinstance(row.get("title"), str)
                or not isinstance(row.get("inputs"), list)
                or not isinstance(row.get("params"), dict)
                or row.keys() - {"id", "kind", "title", "inputs", "params", "description"}):
            raise ValueError(f"invalid scenario definition: {row!r}")
        result[row["id"]] = row
    return result


def _models() -> dict[str, dict]:
    return {m["id"]: m for m in list_models() if m["supported"]}


def _controls(kind: str, models: dict[str, dict]) -> tuple[dict, dict]:
    controls, defaults = {}, {}

    def option(name: str, default: Any, **rule: Any) -> None:
        choices = rule.get("choices")
        field = "choice" if choices is not None else (
            "boolean" if type(default) is bool else "integer" if type(default) is int else "number")
        controls[name] = {"type": field, **rule}
        defaults[name] = default

    families = {"coco"} if kind in DUAL else {"coco", "traffic"}
    if kind in SINGLE | {"image", "video"}:
        families.add("coco_e2e")
    default = COCO if kind in DUAL | SINGLE | {"model-bench"} else TRAFFIC
    if kind in {"image", "video"}:
        default = "yolo26s_800x608_fp16"
    option("model", default, choices=[k for k, m in models.items() if m["family"] in families])
    if kind in DUAL | SINGLE:
        option("warmup_seconds", 0., min=0, max=600)
        option("benchmark_seconds", 10., min=0 if kind in REPLAY else 0.1, max=86400)
        option("web_fps", 0, min=0, max=30)
    if kind in DUAL | SINGLE | {"multi-video"}:
        option("preview", False)
    if kind in CAMERAS:
        option("reconnect_attempts", 0, min=0, max=5)
    if kind in DUAL:
        option("schedule", "shared", choices=["shared", "dedicated"])
        option("reid", True)
        option("osnet_model", OSNET, choices=[k for k, m in models.items() if m["family"] == "osnet"])
        option("osnet_interval_ms", 100, min=20, max=500)
        option("osnet_queue_depth", 8, min=1, max=8)
        option("sync_tolerance_ms", 20., min=0, max=5000)
    elif kind in SINGLE:
        option("core_masks", "1,2,4", choices=[
            "default", "all", "split", "1", "2", "4", "3", "7", "1,2", "1,4", "2,4",
            "1,2,4", "1,1", "1,1,1"])
        option("detect_fps", 0., min=0, max=1000)
        option("max_predict_ms", 500., min=0, max=1000)
        option("stabilize", True)
        option("stabilize_alpha", 0.15, min=0.0001, max=1)
        option("queue_policy", "latest", choices=["latest", "fifo", "oldest"])
        option("infer_depth", 1, min=1, max=16)
        option("surface_count", 8, min=3, max=12)
        option("packet_policy", "auto", choices=["auto", "latest", "fifo", "spsc"])
        option("worker_affinity", False)
        option("a76", False)
        option("ordered_results", False)
        option("cpu_copy", False)
        option("stream", False)
        option("stream_bitrate", 2000000, min=64000, max=14000000)
        option("trace", True)
        option("trace_capacity", 8192, min=2, max=262144)
        option("sample_ms", 250, min=20, max=60000)
        if kind == "single-replay":
            option("replay_paced", True)
    elif kind == "camera-yuyv":
        option("max_frames", 150, min=1, max=1296000)
        option("snapshot", False)
    elif kind == "multi-video":
        option("duration_seconds", 10., min=0, max=86400)
        option("detect_fps", 0., min=0, max=240)
        option("track_max_age_ms", 500., min=1, max=1000)
        option("decoder", "opencv", choices=["opencv", "mpp"])
        option("decode_threads", 1, min=1, max=2)
        option("record", False)
    elif kind == "model-bench":
        option("benchmark_seconds", 5., min=0.1, max=600)
    elif kind in {"image", "video"}:
        option("annotated", kind == "image")
        option("use_letterbox", True)
        option("conf_threshold", 0.25, min=0, max=1)
        if kind == "video":
            option("detect_fps", 4., min=0, max=10000)
            option("video_tracking", True)
            option("video_flow", True)
            option("video_model_async", True)
            option("stride_mode", "dynamic", choices=["dynamic", "fixed"])
            option("lk_scale", 1., min=0.25, max=1)
    return controls, defaults


def _validate(params: dict, controls: dict, models: dict) -> None:
    unknown = params.keys() - controls.keys()
    if unknown:
        raise ValueError(f"unknown parameters: {', '.join(sorted(unknown))}")
    for key, value in params.items():
        rule = controls[key]
        field = rule["type"]
        if field == "choice":
            valid = value in rule["choices"]
        elif field == "boolean":
            valid = type(value) is bool
        else:
            valid = (type(value) in (int, float)
                     and (field == "number" or type(value) is int)
                     and rule["min"] <= value <= rule["max"] and math.isfinite(value))
        if not valid:
            raise ValueError(f"invalid {key}={value!r}, expected {rule}")
    if params.get("decoder") == "mpp" and params.get("decode_threads", 1) != 1:
        raise ValueError("decode_threads 只适用于 OpenCV 文件解码")
    if params.get("queue_policy") == "latest" and params["infer_depth"] != 1:
        raise ValueError("queue_policy=latest requires infer_depth=1")
    if params.get("packet_policy") == "latest" and not params.get("replay_paced", True):
        raise ValueError("unpaced input uses a FIFO packet channel, choose auto, fifo or spsc")
    if params.get("warmup_seconds") and not params["benchmark_seconds"]:
        raise ValueError("warmup_seconds requires a nonzero benchmark_seconds")
    if params.get("video_tracking") is False and params["detect_fps"] != 0:
        raise ValueError("video_tracking=false requires detect_fps=0")
    if params.get("video_flow") is False and params["detect_fps"] != 0:
        raise ValueError("video_flow=false requires detect_fps=0")
    if params.get("use_letterbox") is False and models[params["model"]]["interface"] == "e2e":
        raise ValueError("COCO E2E requires use_letterbox=true")


def camera_devices() -> list[str]:
    """Prefer stable USB by-path links, excluding UVC metadata and ISP endpoints."""
    found: dict[Path, str] = {}
    candidates = sorted(Path("/dev/v4l/by-path").glob("*-video-index0"))
    for node in [*candidates, *sorted(Path("/dev").glob("video[0-9]*"))]:
        try:
            dev = node.resolve(strict=True)
            info = Path("/sys/class/video4linux") / dev.name
            parent = (info / "device").resolve(strict=True)
            if ("usb" in str(parent) and node.is_char_device()
                    and (info / "index").read_text().strip() == "0"):
                found.setdefault(parent, str(node))
        except (OSError, RuntimeError):
            continue  # A hotplug can remove the node or its sysfs entry during enumeration.
    return list(found.values())


def _inputs(kind: str, paths: list[str]) -> list[str]:
    valid_counts = range(1, 5) if kind == "multi-video" else (2,) if kind in DUAL else (1,)
    if not isinstance(paths, list) or len(paths) not in valid_counts:
        if kind in CAMERAS:
            raise ValueError(f"需要 {valid_counts[0]} 台独立的 USB 摄像头")
        raise ValueError(f"{kind} expects {list(valid_counts)} input(s)")
    resolved, devices = [], set()
    for value in paths:
        if not isinstance(value, str) or not value or len(value) > 4096 or "\0" in value:
            raise ValueError("expected a nonempty input path")
        path = Path(os.path.abspath(ROOT / value))
        if kind in CAMERAS:
            dev = path.resolve(strict=True)
            mode = dev.stat()
            if (not re.fullmatch(r"/dev/video[0-9]+", str(dev))
                    or not stat.S_ISCHR(mode.st_mode) or os.major(mode.st_rdev) != 81):
                raise ValueError(f"expected a V4L2 capture device: {path}")
            parent = (Path("/sys/class/video4linux") / dev.name / "device").resolve(strict=True)
            if parent in devices:
                raise ValueError("provide two different cameras")
            devices.add(parent)
        else:
            suffixes = ({".jsonl"} if kind in REPLAY else
                        IMAGE if kind in {"image", "model-bench"} else VIDEO)
            if path.suffix.lower() not in suffixes or not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"缺少或不支持的输入文件 {path}")
        resolved.append(str(path))
    return resolved


def _binary(kind: str) -> Path:
    binary = NATIVE / "build-rk3588" / PROGRAMS[kind]
    if kind == "model-bench" and not binary.is_file():
        binary = ROOT / "test/build-rk3588/bin" / PROGRAMS[kind]
    return binary


def _assets(kind: str, params: dict, models: dict) -> dict[str, str]:
    model = models[params.get("model", COCO)]
    if model["status"] != "present":
        raise ValueError(f'模型、配置或标签校验不通过 {model["id"]}')
    config = ROOT / model["config"]
    if kind == "multi-video" and model["family"] == "traffic":
        config = validate_config(model, "yolo_run/config/video_multi.yaml")
    assets = {"binary": _binary(kind), "model": ROOT / model["path"],
              "config": config, "labels": ROOT / model["labels"]}
    if params.get("reid"):
        reid = models[params["osnet_model"]]
        if reid["status"] != "present":
            raise ValueError(f'模型校验不通过 {reid["id"]}')
        assets["osnet_model"] = ROOT / reid["path"]
    for key, path in assets.items():
        if not path.is_file() or (key == "binary" and not os.access(path, os.X_OK)):
            raise ValueError(f"缺少 {key} 文件 {path}")
    return {k: str(p) for k, p in assets.items()}


def scenarios() -> list[dict]:
    """List available profiles with their typed form fields, without opening cameras."""
    rows, models = [], _models()
    for definition in _catalog().values():
        kind = definition["kind"]
        controls, defaults = _controls(kind, models)
        params = defaults | definition["params"]
        _validate(params, controls, models)
        row = {**definition, "controls": controls, "params": params, "ready": True, "reason": ""}
        if kind in CAMERAS:
            row["inputs"] = camera_devices()[:2 if kind in DUAL else 1]
        try:
            row["inputs"] = _inputs(kind, row["inputs"])
            _assets(kind, params, models)
        except (ValueError, OSError) as exc:
            row.update(ready=False, reason=str(exc))
            if kind in REPLAY and any(not (ROOT / f).is_file() for f in definition["inputs"]):
                row["reason"] = "缺少默认回放清单，可导入本地素材或使用 --input 指定 manifest.jsonl"
        rows.append(row)
    return rows


def _options(keys: list[str], params: dict) -> list[str]:
    argv = []
    for key in keys:
        value = params[key]
        arg = ("on" if value else "off") if type(value) is bool else str(value)
        argv.extend(("--" + key.replace("_", "-"), arg))
    return argv


def _command(kind: str, inputs: list[str], p: dict, assets: dict, directory: Path) -> list[str]:
    out = directory / "output"
    log = str(out / "events.jsonl")
    argv = [assets["binary"]]
    if p.get("a76"):
        argv = ["/usr/bin/taskset", "-c", "4-7", *argv]
    if kind == "model-bench":
        return [*argv, inputs[0], str(p["benchmark_seconds"]), str(out / "summary.json"),
                "--config", assets["config"], "--model", assets["model"]]
    flag = "--device" if kind in CAMERAS else "--replay" if kind in REPLAY else "--input"
    for source in inputs:
        argv += [flag, source]
    if kind in DUAL | {"multi-video"}:
        argv += ["--output-dir", str(out)]
    else:
        argv += ["--output", log]
    config = str(directory / "resolved.yaml") if kind in {"image", "video"} else assets["config"]
    argv += ["--config", config, "--model", assets["model"]]
    if kind in DUAL | SINGLE:
        argv += _options(["warmup_seconds", "benchmark_seconds", "preview", "web_fps"], p)
    if kind in DUAL:
        argv += _options(["schedule", "reid", "sync_tolerance_ms"], p)
        if p["reid"]:
            argv += ["--osnet-model", assets["osnet_model"]]
            argv += _options(["osnet_interval_ms", "osnet_queue_depth"], p)
    elif kind in SINGLE:
        if p["core_masks"] in {"default", "all", "split"}:
            argv += ["--npu-mode", p["core_masks"]]
        else:
            argv += ["--core-masks", p["core_masks"]]
        argv += _options(["detect_fps", "max_predict_ms", "stabilize", "stabilize_alpha",
                          "queue_policy", "infer_depth", "surface_count", "worker_affinity",
                          "ordered_results", "cpu_copy", "stream", "stream_bitrate"], p)
        if p["packet_policy"] in {"spsc", "fifo"}:
            argv += ["--packet-" + p["packet_policy"], "on"]
        if kind == "single-replay":
            argv += _options(["replay_paced"], p)
        if p["trace"]:
            argv += ["--trace-dir", str(out / "trace"), *_options(["trace_capacity", "sample_ms"], p)]
    elif kind == "multi-video":
        argv += _options(["record", "preview", "duration_seconds", "track_max_age_ms", "detect_fps", "decoder"], p)
        if p["decoder"] == "opencv":
            argv += _options(["decode_threads"], p)
    elif kind == "camera-yuyv":
        argv += _options(["max_frames"], p)
        if p["snapshot"]:
            argv += ["--snapshot", str(out / "snapshot.jpg")]
    elif p["annotated"]:
        argv += ["--annotated", str(out / ("annotated.jpg" if kind == "image" else "annotated.avi"))]
    return argv


def resolved_yaml(job: dict) -> str:
    """Materialize only validated file-mode controls; preserve native defaults elsewhere."""
    assets, p = job["assets"], job["params"]
    updates = {"model_path": assets["model"], "labels_path": assets["labels"], "use_letterbox": p["use_letterbox"],
               "conf_threshold": p["conf_threshold"]}
    if job["kind"] == "video":
        updates.update(video_detect_fps=p["detect_fps"], video_model_async=p["video_model_async"],
                       video_stride_mode=p["stride_mode"], lk_scale=p["lk_scale"],
                       video_tracking=p["video_tracking"])
    lines = Path(assets["config"]).read_text(encoding="utf-8").splitlines()
    # LK was always on when tracking before video_flow existed. An implicit
    # default keeps identical settings byte-for-byte comparable across builds.
    if "video_flow" in p and (not p["video_flow"] or any(
            line.partition(":")[0].strip() == "video_flow" for line in lines)):
        updates["video_flow"] = p["video_flow"]
    keep = [line for line in lines if line.partition(":")[0].strip() not in updates]
    return "\n".join(keep + [f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in updates.items()]) + "\n"


def plan(scenario: str, overrides: dict | None = None, *, inputs: list[str] | None = None,
         runs: Path = RUNS, run_id: str | None = None) -> dict:
    """Resolve a recipe without creating a run, starting a process or hashing media."""
    catalog = _catalog()
    if not isinstance(scenario, str) or scenario not in catalog:
        raise ValueError(f"unknown scenario: {scenario!r}")
    if overrides is not None and (not isinstance(overrides, dict)
                                  or any(not isinstance(k, str) for k in overrides)):
        raise ValueError("parameters must be a JSON object")
    definition = catalog[scenario]
    kind, models = definition["kind"], _models()
    controls, defaults = _controls(kind, models)
    p = defaults | definition["params"] | (overrides or {})
    _validate(p, controls, models)
    if inputs is None:
        inputs = (camera_devices()[:2 if kind in DUAL else 1]
                  if kind in CAMERAS else definition["inputs"])
    inputs = _inputs(kind, inputs)
    if p.get("decoder") == "mpp" and any(Path(src).suffix.lower() not in {".mp4", ".mov"} for src in inputs):
        raise ValueError("MPP 文件解码需要 H.264 MOV 或 MP4，其他格式请选 OpenCV")
    assets = _assets(kind, p, models)
    if run_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}-{scenario}-{uuid4().hex[:10]}"
    if not isinstance(run_id, str) or not ID.fullmatch(run_id) or run_id.startswith("legacy-"):
        raise ValueError("invalid run ID")
    directory = Path(runs).resolve() / run_id
    budget = p.get("benchmark_seconds", p.get("duration_seconds", 0)) + p.get("warmup_seconds", 0)
    if kind == "camera-yuyv":
        budget = p["max_frames"] / 10
    timeout = math.ceil(budget * 1.2 + 30) if budget else (60 if kind == "image" else 3600)
    return {"version": 1, "run_id": run_id, "scenario": scenario, "title": definition["title"],
            "kind": kind, "inputs": inputs, "assets": assets, "params": p, "timeout_seconds": timeout,
            "directory": str(directory), "output": str(directory / "output"),
            "command": _command(kind, inputs, p, assets, directory)}


def matrices() -> dict[str, dict]:
    """Return the named experiment grids."""
    data = json.loads((RECIPES / "matrices.json").read_text(encoding="utf-8"))
    if data.get("version") != 1 or not isinstance(data.get("matrices"), dict):
        raise ValueError("unsupported experiment matrix catalog")
    return data["matrices"]


def expand(matrix: dict, repeats: int = 1, *, overrides: dict | None = None,
           inputs: list[str] | None = None, runs: Path = RUNS) -> list[dict]:
    """Validate the entire grid before starting any process; alternate repeat order."""
    fields = {"scenario", "params", "inputs", "grid", "cases"}
    if (not isinstance(matrix, dict) or matrix.keys() - fields or not matrix.get("scenario")
            or not isinstance(matrix.get("params", {}), dict)
            or ("grid" in matrix) == ("cases" in matrix)
            or type(repeats) is not int or not 1 <= repeats <= MAX_BATCH):
        raise ValueError("expected scenario and exactly one of grid or cases")
    if "grid" in matrix:
        grid = matrix["grid"]
        if (not isinstance(grid, dict) or not grid
                or any(not isinstance(values, list) or not values for values in grid.values())
                or repeats * math.prod(map(len, grid.values())) > MAX_BATCH):
            raise ValueError(f"grid must have 1..{MAX_BATCH} jobs including repeats")
        cases = [dict(zip(grid, row)) for row in itertools.product(*grid.values())]
    else:
        cases = matrix["cases"]
        if (not isinstance(cases, list) or not cases or len(cases) * repeats > MAX_BATCH
                or any(not isinstance(case, dict) for case in cases)):
            raise ValueError(f"cases must have 1..{MAX_BATCH} jobs including repeats")
    jobs = []
    for index in range(repeats):
        for case in reversed(cases) if index % 2 else cases:
            if case.keys() & (overrides or {}).keys():
                raise ValueError("overrides must not replace a varied matrix parameter")
            params = matrix.get("params", {}) | case | (overrides or {})
            jobs.append(plan(matrix["scenario"], params, runs=runs,
                             inputs=inputs if inputs is not None else matrix.get("inputs")))
    return jobs
