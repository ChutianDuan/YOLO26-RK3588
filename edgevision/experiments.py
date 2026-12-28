"""Run and audit reproducible RK3588 experiments. No shell or external services."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import BinaryIO
from uuid import uuid4

from .experiment_reports import (ExportTooLarge, compact, compare, csv_history, export, export_runs,
                                 history, regressions, report, score_name, summarize_batch)
from .locking import native_lock, result_lock as _lock
from .measurements import read_object, rows
from .metrics import SINGLE_LIMITS, analyze_output, last_summary, sample_path, single_timing
from .models import list_models
from .scenarios import (CAMERAS, DUAL, PROGRAMS, REPLAY, ROOT, RUNS, SINGLE, expand,
                        matrices, plan, resolved_yaml, scenarios)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class _RuntimeExpired(RuntimeError):
    """The caller's budget covers setup and every retry of the same operation."""


def _remaining(deadline: float | None) -> float:
    return float("inf") if deadline is None else max(0., deadline - time.monotonic())


def _checkpoint(cancel: threading.Event, deadline: float | None) -> None:
    if cancel.is_set():
        raise InterruptedError("cancelled")
    if not _remaining(deadline):
        raise _RuntimeExpired("overall experiment runtime limit reached")


def _write(path: Path, data: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _save(record: dict) -> None:
    directory = Path(record["directory"])
    if record.get("metrics"):
        _write(directory / "metrics.json", record["metrics"])
        (directory / "report.md").write_text(export([record], "md"), encoding="utf-8")
    # The lightweight list never parses a long trace, raw JSONL, or camera media.
    _write(directory / "run.json", {**record, "metrics": compact(record)["metrics"]})


def _digest(path: Path, cancel: threading.Event, deadline: float | None = None,
            jpeg_capacity: int | None = None) -> str:
    _checkpoint(cancel, deadline)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"expected a regular file: {path}")
    if jpeg_capacity is not None and not 4 <= before.st_size <= jpeg_capacity:
        raise ValueError(f"{path}: invalid JPEG size")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise ValueError(f"file replaced before verification: {path}")
        if jpeg_capacity is not None:
            header = stream.read(2)
            if header != b"\xff\xd8":
                raise ValueError(f"{path}: invalid JPEG header")
            digest.update(header)
        while block := stream.read(1024 * 1024):
            _checkpoint(cancel, deadline)
            digest.update(block)
    after = path.stat()
    if (not os.path.samestat(before, after) or before.st_size != after.st_size
            or before.st_ctime_ns != after.st_ctime_ns):
        raise ValueError(f"file changed during verification: {path}")
    _checkpoint(cancel, deadline)
    return digest.hexdigest()


def _manifest(path: Path, cancel: threading.Event, deadline: float | None = None, *,
              index: BinaryIO | None = None, reference: BinaryIO | None = None) -> dict:
    """Bind a manifest to JPEG contents, including files referenced by multiple frames."""
    iterator = rows(path, limit=65536)
    meta = next(iterator, {})
    capacity = meta.get("max_packet_bytes", 960000)
    if (meta.get("type") != "mjpeg_fixture" or (meta.get("width"), meta.get("height")) != (800, 600)
            or type(capacity) is not int or not 4 <= capacity <= 64 * 1024**2):
        raise ValueError(f"{path}: expected an 800x600 MJPEG fixture")
    combined, digests = hashlib.sha256(), {}
    prior_sequence, prior_time, frames = -1, -1, 0
    for frame in iterator:
        _checkpoint(cancel, deadline)
        name, sequence, stamp = frame.get("file"), frame.get("sequence"), frame.get("timestamp_ms")
        frames += 1
        if (type(sequence) is not int or not prior_sequence < sequence < 2**63
                or type(stamp) not in (int, float) or not 0 <= stamp < 1e16 or stamp <= prior_time
                or not isinstance(name, str) or not name or Path(name).name != name
                or Path(name).suffix.lower() not in {".jpg", ".jpeg"}):
            raise ValueError(f"{path}:{frames + 1}: invalid JPEG name, sequence or timestamp")
        prior_sequence, prior_time = sequence, stamp
        if frames == 1:
            first_time = stamp
        if name not in digests:
            image = path.parent / name
            if len(digests) >= 8192:
                digests.clear()
            try:
                # Check SOI and hash through the same file descriptor.
                digests[name] = bytes.fromhex(_digest(image, cancel, deadline, capacity))
            except InterruptedError:
                raise
            except (OSError, ValueError) as exc:
                raise ValueError(f"JPEG at source sequence {sequence}: {exc}") from exc
        if "sha256" in frame and frame["sha256"] != digests[name].hex():
            raise ValueError(f"{path}:{frames + 1}: JPEG SHA-256 mismatch at sequence {sequence}")
        if reference is not None and reference.read(32) != digests[name]:
            raise ValueError(f"JPEG or frame index differs at source sequence {sequence}")
        combined.update(digests[name])
        if index is not None:
            index.write(digests[name])
    if not frames:
        raise ValueError(f"{path}: replay has no frames")
    if reference is not None and reference.read(1):
        raise ValueError("unexpected extra entries in the frame index")
    return {"frames": frames, "first_ms": first_time, "last_ms": prior_time,
            "jpeg_sequence_sha256": combined.hexdigest()}


def _environment() -> dict:
    governors = {}
    paths = [*Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_governor"),
             *Path("/sys/class/devfreq").glob("*npu*/governor"), Path("/sys/kernel/debug/rknpu/version")]
    for path in paths:
        try:
            governors[str(path)] = path.read_text().strip()
        except OSError:
            governors[str(path)] = None
    return {"arch": platform.machine(), "kernel": platform.release(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "policies": governors}


def _source_fingerprints(job: dict, cancel: threading.Event, deadline: float | None,
                         frame_indexes: Path | None, *, expected: list[dict] | None = None) -> list[dict]:
    """Hash each distinct input once per pass. A camera node is never read as a file."""
    sources = {}
    for camera, path in enumerate(map(Path, job["inputs"])):
        if path in sources:
            continue
        _checkpoint(cancel, deadline)
        try:
            if job["kind"] in CAMERAS:
                source = {"device": str(path), "node": str(path.resolve(strict=True))}
            else:
                version = path.stat()
                source = {"sha256": _digest(path, cancel, deadline)}
                if expected is not None and source["sha256"] != expected[camera]["sha256"]:
                    raise ValueError("input file SHA-256 differs from startup")
                if job["kind"] in REPLAY:
                    # Compare each JPEG with the original 32-byte digest in source
                    # order, including old manifests without per-frame SHA fields.
                    dest = frame_indexes / f"source-{camera}.sha256" if frame_indexes else None
                    if expected is not None and (not dest or dest.is_symlink() or not dest.is_file()):
                        raise ValueError("missing or redirected frame index")
                    mode = "xb" if expected is None else "rb"
                    with dest.open(mode) if dest else nullcontext() as index:
                        source.update(_manifest(path, cancel, deadline, index=index if expected is None else None,
                                                reference=index if expected is not None else None))
                    end = path.stat()
                    if not os.path.samestat(version, end) or version.st_ctime_ns != end.st_ctime_ns:
                        raise ValueError(f"replay manifest changed during verification: {path}")
            if expected is not None and source != expected[camera]:
                raise ValueError("source fingerprint differs from startup")
            sources[path] = source
        except InterruptedError:
            raise
        except (OSError, ValueError) as exc:
            raise ValueError(f"input[{camera}]: {exc}") from exc
    return [sources[Path(path)] for path in job["inputs"]]


def fingerprint(job: dict, cancel: threading.Event | None = None, *, deadline: float | None = None,
                frame_indexes: Path | None = None) -> dict:
    """Identify the exact binary, weights, config, source bytes and hardware policy."""
    cancel = cancel or threading.Event()
    digests = {k: _digest(Path(v), cancel, deadline) for k, v in job["assets"].items()}
    registry = {model["id"]: model for model in list_models()}
    for key in ("model", "osnet_model"):
        if key in digests:
            asset = registry[Path(job["assets"][key]).stem]
            if digests[key] != asset["sha256"]:
                raise ValueError(f"{asset['id']}: model SHA256 mismatch")
    if job["kind"] in {"image", "video"}:
        digests["resolved"] = hashlib.sha256(resolved_yaml(job).encode()).hexdigest()
    inputs = _source_fingerprints(job, cancel, deadline, frame_indexes)
    result = {"assets": digests, "environment": _environment(), "inputs": inputs}
    if job["params"].get("preview"):
        # Record the requested HighGUI platform without logging display endpoints.
        platform_name = os.environ.get("QT_QPA_PLATFORM", "").split(":", 1)[0] or "auto"
        result["preview_platform"] = (platform_name if platform_name in
                                      {"auto", "offscreen", "xcb", "wayland", "minimal", "eglfs"} else "other")
    return result


def _verify_after_run(job: dict, expected: dict, cancel: threading.Event, deadline: float | None) -> None:
    """Re-read the actual planned files after the child exits, outside native timing."""
    directory = Path(job["directory"])
    for key, digest in expected["assets"].items():
        path = directory / "resolved.yaml" if key == "resolved" else Path(job["assets"][key])
        if key == "resolved" and path.is_symlink():
            raise ValueError("redirected resolved.yaml")
        try:
            if _digest(path, cancel, deadline) != digest:
                raise ValueError("SHA-256 differs from startup")
        except InterruptedError:
            raise
        except (OSError, ValueError) as exc:
            raise ValueError(f"asset {key}: {exc}") from exc
    _source_fingerprints(job, cancel, deadline, directory, expected=expected["inputs"])
    _checkpoint(cancel, deadline)


def _stop(child: subprocess.Popen) -> None:
    # Only signal the foreground executable started here. Allow C++ to drain
    # submitted hardware work and close the DMA-BUF leases before escalation.
    for sig, grace in ((signal.SIGINT, 8), (signal.SIGTERM, 3)):
        if child.poll() is not None:
            return
        child.send_signal(sig)
        try:
            child.wait(grace)
            return
        except subprocess.TimeoutExpired:
            continue
    child.kill()
    child.wait()


def _monitor(job: dict, cancel: threading.Event, *, deadline: float | None = None) -> tuple[str, int | None]:
    directory = Path(job["directory"])
    _checkpoint(cancel, deadline)
    deadline = time.monotonic() + min(job["timeout_seconds"], _remaining(deadline))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LD_", "CONDA_", "PYTHON"))}
    env.update(PATH="/usr/bin:/bin")
    with native_lock() as lease, (directory / "native.log").open("xb") as log:
        child = subprocess.Popen(job["command"], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lease,))
        try:
            next_disk_check = 0.
            while child.poll() is None:
                now = time.monotonic()
                if cancel.is_set() or now >= deadline:
                    _stop(child)
                    return ("cancelled" if cancel.is_set() else "timeout"), child.returncode
                if now >= next_disk_check:
                    next_disk_check = now + 2
                    if shutil.disk_usage(directory).free < 128 << 20:
                        raise OSError("less than 128 MiB of free storage; stopping capture")
                cancel.wait(min(0.1, _remaining(deadline)))
            return ("completed" if child.returncode == 0 else "failed"), child.returncode
        finally:
            if child.poll() is None:
                _stop(child)


def _failure(job: dict) -> tuple[str, bool]:
    """Retry only capture failures. Never conceal bad models or downstream errors."""
    output, directory = Path(job["output"]), Path(job["directory"])
    summary = output / "summary.json"
    if job["kind"] == "multi-video" and summary.is_file():
        native = read_object(summary)
        errors = [str(native["fatal_error"])] if native.get("fatal_error") else []
        for channel in native.get("channels", []):
            for key in ("source_error", "record_error", "output_error"):
                if channel.get(key):
                    errors.append(f"通道 {channel['channel_id']} {key} · {channel[key]}")
        if errors:
            return " / ".join(errors)[:1024], False
    if job["kind"] == "dual-camera" and summary.is_file():
        native = read_object(summary)
        return native.get("error", "capture failed"), native.get("retryable_capture_error") is True
    message = ""
    if job["kind"] == "camera-yuyv" and (output / "events.jsonl").is_file():
        try:
            native = last_summary(output / "events.jsonl")
        except ValueError:
            native = {}  # Initialization or writer failure; inspect stderr instead.
        message = native.get("error", "")
        if "retryable_capture_error" in native:
            return message or "capture failed", native["retryable_capture_error"] is True
    if not message:
        with (directory / "native.log").open("rb") as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END) - 32768))
            lines = stream.read().decode(errors="replace").splitlines()
        # camera_live prints its summary with two-space indentation. A nested
        # stream.error may follow the actual capture error, including an empty one.
        message = next((line.strip() for line in reversed(lines)
                        if line.startswith(("Error:", "Stopped with error:", '  "error":'))), "")
        if message.startswith('"error":'):
            try:
                decoded = json.loads(message.partition(":")[2].strip().removesuffix(","))
                if isinstance(decoded, str):
                    message = decoded
            except json.JSONDecodeError:
                pass
        if not message:
            message = lines[-1] if lines else f"native exit code {job['exit_code']}"
    reason = message.removeprefix("Error:").removeprefix("Stopped with error:").removeprefix('"error":')
    reason = reason.strip().lstrip('"')
    patterns = ("camera disconnected", "camera timed out", "camera three one-second timeouts",
                "camera poll failed", "camera DQBUF failed", "camera QBUF failed",
                "12 consecutive corrupt MJPEG frames", "poll camera:", "VIDIOC_DQBUF:",
                "VIDIOC_STREAMOFF:", "VIDIOC_QBUF release:", "too many incomplete/corrupt camera frames")
    return message[:1024], job["kind"] in CAMERAS and reason.startswith(patterns)


def _verify_benchmark(job: dict, native: dict) -> None:
    """Reject a stale report even when a copied executable still has working build-tree defaults."""
    seconds = job["params"]["benchmark_seconds"]
    if (native.get("type") != "model_benchmark" or native.get("model") != job["assets"]["model"]
            or native.get("image") != job["inputs"][0] or native.get("seconds") != seconds
            or native.get("warmup_seconds") != 2):
        raise ValueError("模型基准与计划的模型、图片或时长不一致")
    cores = native.get("cores")
    if not isinstance(cores, list) or len(cores) != 3:
        raise ValueError("模型基准缺少三核记录")
    frames = 0
    for index, core in enumerate(cores):
        if (not isinstance(core, dict) or core.get("core") != index
                or type(core.get("frames")) is not int or core["frames"] <= 0
                or type(core.get("fps")) not in (int, float)
                or not math.isclose(core["fps"], core["frames"] / seconds)):
            raise ValueError(f"模型基准 Core {index} 帧数或吞吐不一致")
        frames += core["frames"]
    if (type(native.get("total_fps")) not in (int, float)
            or not math.isclose(native["total_fps"], frames / seconds)):
        raise ValueError("模型基准总吞吐与逐核计数不一致")


def _measure(job: dict, *, checkpoint: Callable[[], None] | None = None) -> dict:
    output = Path(job["output"])
    if job["kind"] == "model-bench":
        _verify_benchmark(job, read_object(output / "summary.json"))
    if job["kind"] in SINGLE | {"camera-yuyv", "image", "video"}:
        _write(output / "summary.json", last_summary(output / "events.jsonl"))
    return analyze_output(output, job["kind"], job["params"], checkpoint=checkpoint)


def trace_digests(folder: Path, cancel: threading.Event, deadline: float | None = None) -> dict[str, str]:
    """Bind binary events to their own stage, clock and lane dictionary."""
    result = {}
    for name in ("config.json", "trace.bin"):
        path = folder / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"missing or redirected Trace file: {name}")
        result[name] = _digest(path, cancel, deadline)
    return result


def _prediction_digests(job: dict, cancel: threading.Event, deadline: float | None = None) -> dict[str, str]:
    """Seal the exact result streams available for subsequent accuracy evaluation."""
    if job["kind"] == "model-bench":
        return {}
    output = Path(job["output"])
    count = len(job["inputs"]) if job["kind"] == "multi-video" else 1
    names = ([f"stream_{i}/results.jsonl" for i in range(count)] if job["kind"] == "multi-video"
             else ["events.jsonl"])
    result = {}
    for name in names:
        path = output / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"missing or redirected prediction log: {name}")
        result[name] = _digest(path, cancel, deadline)
    return result


def _attempt(job: dict, cancel: threading.Event, on_start: Callable[[dict], None] | None,
             deadline: float | None = None) -> dict:
    directory = Path(job["directory"])
    directory.mkdir(mode=0o700)
    # The top-level lock serializes launches. This separate per-attempt lock
    # lets a reader distinguish a crashed runner from another active job.
    with _lock(directory):
        return _run_locked(job, cancel, on_start, deadline)


def _run_locked(job: dict, cancel: threading.Event, on_start: Callable[[dict], None] | None,
                deadline: float | None) -> dict:
    def checkpoint() -> None:
        _checkpoint(cancel, deadline)

    directory, output = Path(job["directory"]), Path(job["output"])
    start = time.monotonic()
    record = {**job, "origin": "native", "status": "running", "job_lock": True, "started_at": _now(),
              "finished_at": None, "exit_code": None, "metrics": {}, "error": ""}
    _save(record)
    try:
        if on_start:
            on_start(deepcopy(record))
        checkpoint()
        if shutil.disk_usage(directory).free < 128 << 20:
            raise OSError("less than 128 MiB of free storage")
        record["fingerprint"] = fingerprint(job, cancel, deadline=deadline, frame_indexes=directory)
        if job["kind"] in REPLAY:
            record["frame_indexes"] = True
        if job["kind"] not in DUAL | {"multi-video"}:
            output.mkdir(mode=0o700)
        if job["kind"] in {"image", "video"}:
            (directory / "resolved.yaml").write_text(resolved_yaml(job), encoding="utf-8")
        _save(record)
        begin = time.monotonic()
        status, code = _monitor(job, cancel, deadline=deadline)
        record.update(status=status, exit_code=code, process_seconds=time.monotonic() - begin)
        checkpoint()
        if status == "failed":
            record["error"], record["retryable_capture_error"] = _failure(record)
        elif status == "completed":
            metrics = _measure(job, checkpoint=checkpoint)
            record["metrics"] = metrics
            checkpoint()
            if metrics["native_status"] in {"failed", "error"}:
                record.update(status="failed", error="native summary indicates failure")
            elif not metrics["window_complete"]:
                record["status"] = "partial"
            else:
                # Preserve successful native measurements for diagnosis even
                # when the content they measured is no longer reproducible.
                check_start = time.monotonic()
                try:
                    _verify_after_run(job, record["fingerprint"], cancel, deadline)
                except InterruptedError:
                    raise
                except (OSError, ValueError) as exc:
                    message = f"运行后文件复核失败，不能比较或评分。{exc}"
                    record.update(status="failed", post_run_verified=False, error=message)
                    metrics.setdefault("warnings", []).append(message)
                else:
                    record["post_run_verified"] = True
                finally:
                    record["post_run_seconds"] = time.monotonic() - check_start
                if record.get("post_run_verified"):
                    record["prediction_sha256"] = _prediction_digests(job, cancel, deadline)
                    if job["kind"] in SINGLE | DUAL:
                        samples = sample_path(output, job["kind"])
                        if samples.exists() or samples.is_symlink():
                            if samples.resolve() != samples:
                                raise ValueError("redirected resource samples")
                            record["samples_sha256"] = _digest(samples, cancel, deadline)
                    if job["kind"] in SINGLE and (output / "trace/trace.bin").exists():
                        record["trace_sha256"] = trace_digests(output / "trace", cancel, deadline)
                    checkpoint()
        elif status == "timeout":
            record["error"] = f"native process exceeded {job['timeout_seconds']} s"
        if status == "failed" and ((output / "summary.json").is_file() or (output / "events.jsonl").is_file()):
            # A failed capture may have cleanly drained earlier frames. Preserve
            # their evidence without converting that segment into a completed run.
            try:
                record["metrics"] = {**_measure(job, checkpoint=checkpoint), "window_complete": False}
            except InterruptedError:
                raise  # InterruptedError also derives from OSError.
            except (OSError, ValueError) as exc:
                record["measurement_error"] = str(exc)
            checkpoint()
    except (KeyboardInterrupt, InterruptedError):
        cancel.set()
        record["status"] = "cancelled"
    except _RuntimeExpired as exc:
        record.update(status="timeout", error=f"{exc}: {record['error']}" if record["error"] else str(exc))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        record.update(status="failed", error=str(exc))
    record.pop("job_lock")
    record.update(finished_at=_now(), elapsed_seconds=time.monotonic() - start)
    _save(record)
    return record


def execute(job: dict, *, cancel: threading.Event | None = None,
            on_start: Callable[[dict], None] | None = None, max_runtime: float | None = None) -> dict:
    """Execute one plan. max_runtime bounds all attempts in seconds, plus safe shutdown."""
    started = time.monotonic()
    if max_runtime is not None and (type(max_runtime) not in (int, float)
                                    or not 0 < max_runtime <= threading.TIMEOUT_MAX):
        raise ValueError("max_runtime must be a finite positive number of seconds")
    deadline = started + max_runtime if max_runtime is not None else None
    cancel = cancel or threading.Event()
    root = Path(job["directory"]).parent.resolve()
    first = plan(job["scenario"], job["params"], inputs=job["inputs"], runs=root, run_id=job["run_id"])
    if job != first:
        raise ValueError("experiment changed after planning; resolve the scenario again")
    with _lock(root):
        if max_runtime is not None:
            first["max_runtime"] = max_runtime
        result = _attempt(first, cancel, on_start, deadline)
        for retry in range(first["params"].get("reconnect_attempts", 0)):
            if result["status"] != "failed" or not result.get("retryable_capture_error"):
                break
            if cancel.wait(min(2 ** retry, 8, _remaining(deadline))) or not _remaining(deadline):
                break
            try:
                segment = plan(first["scenario"], first["params"], inputs=first["inputs"], runs=root)
            except (OSError, ValueError):
                # Wait for the original device paths. Never auto-select a replacement camera.
                continue
            segment.update(parent=first["run_id"], attempt=retry + 2)
            if max_runtime is not None:
                segment["max_runtime"] = max_runtime
            result = _attempt(segment, cancel, on_start, deadline)
        if result["status"] == "failed" and (cancel.is_set() or not _remaining(deadline)):
            reason = "cancelled" if cancel.is_set() else "timeout"
            result.update(status=reason, finished_at=_now(), error=f'{reason}: {result.get("error", "")}')
            _save(result)
        return result


def verify(run_id: str, runs: Path = RUNS, *, index_frames: bool = False) -> dict:
    """Revalidate the current inputs and build against a completed run."""
    prior = report(run_id, runs)
    if prior.get("origin") != "native" or "fingerprint" not in prior:
        raise ValueError("a native experiment fingerprint is required")
    current = plan(prior["scenario"], prior["params"], inputs=prior["inputs"], runs=runs)
    if index_frames and (prior["kind"] not in REPLAY or prior["status"] != "completed"):
        raise ValueError("only completed MJPEG replays can be indexed")
    folder = Path(prior["directory"])
    expected = prior["fingerprint"]
    if index_frames:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            actual = fingerprint(current, frame_indexes=Path(tmp))
            if expected["inputs"] != actual["inputs"]:
                raise ValueError("refusing to index modified replay inputs")
            for path in Path(tmp).glob("source-*.sha256"):
                target = folder / path.name
                if not target.exists():
                    os.link(path, target)
    else:
        actual = fingerprint(current)
    changed = [key for key in expected if expected[key] != actual.get(key)]
    if prior.get("post_run_verified") is False:
        # Restoring the original bytes later cannot validate what the process read.
        changed.append("post_run_verified")
    elif prior.get("post_run_verified") and "resolved" in expected["assets"]:
        # fingerprint() regenerates the plan. Also check the copy passed to the child.
        saved = folder / "resolved.yaml"
        if (saved.is_symlink() or not saved.is_file()
                or _digest(saved, threading.Event()) != expected["assets"]["resolved"]):
            changed.append(saved.name)
    if prior["kind"] in REPLAY:
        for camera, name in enumerate(prior["inputs"]):
            if name in prior["inputs"][:camera]:
                continue
            path = folder / f"source-{camera}.sha256"
            if prior.get("frame_indexes") or path.exists() or path.is_symlink():
                if (path.is_symlink() or not path.is_file()
                        or _digest(path, threading.Event()) != expected["inputs"][camera]["jpeg_sequence_sha256"]):
                    changed.append(path.name)
    if prior.get("samples_sha256"):
        samples = sample_path(Path(prior["output"]), prior["kind"])
        try:
            if samples.resolve() != samples or _digest(samples, threading.Event()) != prior["samples_sha256"]:
                changed.append("samples_sha256")
        except (OSError, ValueError):
            changed.append("samples_sha256")
    if "trace_sha256" in prior:
        try:
            if trace_digests(Path(prior["output"]) / "trace", threading.Event()) != prior["trace_sha256"]:
                changed.append("trace_sha256")
        except (OSError, ValueError):
            changed.append("trace_sha256")
    if prior.get("prediction_sha256"):
        try:
            matches = _prediction_digests(prior, threading.Event()) == prior["prediction_sha256"]
        except (OSError, ValueError):
            matches = False
        if not matches:
            changed.append("prediction_sha256")
    return {"run_id": run_id, "matches": not changed, "changed": changed}


def _single_import(directory: Path, events: Path | None) -> tuple[Path, Path, dict]:
    """Locate paired artifacts within a run or directly alongside its trace.

    Archived commands may contain foreign absolute paths. Never follow one to
    locate an input. A matching local basename can identify a neighboring log.
    """
    folders = [directory / "trace", directory]
    if events:
        stem = events.stem.removesuffix("-business")
        folders = [directory / stem, directory / (stem + "-trace"), *folders]
    for folder in folders:
        config_file = folder / "config.json"
        if not config_file.is_file():
            continue
        config = read_object(config_file)
        options = config.get("arguments", {})
        if not isinstance(options, dict) or not isinstance(options.get("--output", ""), str):
            raise ValueError("invalid trace arguments")
        expected = Path(options.get("--output", "")).name
        if events is not None:
            if expected and expected != events.name and events != folder / "business.jsonl":
                continue
            return folder, events, config
        candidates = [folder / "business.jsonl", directory / "events.jsonl"]
        if expected.endswith(".jsonl"):
            candidates.extend([folder / expected, folder.parent / expected])
        candidates.extend([folder.parent / (folder.name + suffix) for suffix in (".jsonl", "-business.jsonl")])
        for candidate in candidates:
            if candidate.is_file() and (not expected or candidate.name in {"business.jsonl", expected}):
                return folder, candidate, config
    return directory, events or directory / "events.jsonl", {}


def import_output(path: Path, kind: str, params: dict | None = None, runs: Path = RUNS) -> dict:
    """Import metrics only. Do not copy recordings or grant the server arbitrary media access."""
    path = path.resolve(strict=True)
    params = dict(params or {})
    if params and (kind not in SINGLE or params.keys() - SINGLE_LIMITS.keys()):
        raise ValueError("import accepts only single-camera benchmark_seconds, warmup_seconds and detect_fps")
    if any(type(v) not in (float, int) for v in params.values()):
        raise ValueError("numeric import settings are required")
    directory = path.parent if path.is_file() else path
    events = path if path.is_file() else None
    if events and (kind in DUAL | {"multi-video", "model-bench"} or path.suffix.lower() != ".jsonl"):
        raise ValueError("expected a result directory or single-camera/file .jsonl")
    if kind in SINGLE:
        directory, events, config = _single_import(directory, events)
        header = next(rows(events), {})
        params.update(single_timing(params, header, config))
        if "pipeline" in config:
            native, trace = last_summary(events), config["pipeline"]
            if not isinstance(trace, dict):
                raise ValueError("invalid trace pipeline")
            for key in ("capture_origin_ms", "capture_last_ms", "window_inputs", "core_masks"):
                if key in trace and key in native and trace[key] != native[key]:
                    raise ValueError(f"Trace and JSONL disagree on {key}")
        # Older logs reported npu_mode even when --core-masks overrode it.
        if "core_masks" in header:
            masks = header["core_masks"]
            if (not isinstance(masks, list) or len(masks) > 3
                    or any(type(m) is not int or m not in (1, 2, 3, 4, 7) for m in masks)
                    or (masks and header.get("workers", len(masks)) != len(masks))):
                raise ValueError("invalid core_masks in camera_live metadata")
            if masks:
                params["core_masks"] = ",".join(map(str, masks))
            elif header.get("npu_mode") in ("default", "all", "split"):
                params["core_masks"] = header["npu_mode"]
        if kind == "single-replay" and header.get("source") in {"paced_replay", "unpaced_replay"}:
            params["replay_paced"] = header["source"] == "paced_replay"
        if config.get("trace_enabled") is False or (not config and (directory / "config.json").is_file()):
            # A neighboring Trace with a different --output must not contribute samples.
            params["trace"] = False
        if isinstance(header.get("stream"), dict):
            params["stream"] = header["stream"].get("enabled") is True
        if isinstance(header.get("model"), str):
            params["model"] = Path(header["model"]).stem
    metrics = analyze_output(directory, kind, params, events=events)
    key = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-import-" + uuid4().hex[:10]
    target = Path(runs).resolve() / key
    target.mkdir(mode=0o700, parents=True)
    result = {"version": 1, "run_id": key, "status": "historical", "origin": "import",
              "scenario": kind, "kind": kind, "params": params, "inputs": [], "output": None,
              "source": str(path), "title": f"导入 · {kind}", "started_at": None, "finished_at": None,
              "imported_at": _now(), "directory": str(target), "metrics": metrics}
    _save(result)
    return result


def evaluate_run(run_id: str, truth: Path, runs: Path = RUNS, *, mode: str = "detection",
                 confidence: float = 0.25, iou: float = 0.5, candidate_floor: float | None = None,
                 allow_missing: bool = False, stretch: bool = False,
                 channel: int | None = None) -> dict:
    """Append an independently identifiable score without changing the measured run."""
    from .quality import evaluate

    record = report(run_id, runs)
    if (record.get("origin") != "native" or record["status"] != "completed"
            or record.get("post_run_verified") is False):
        raise ValueError("quality evaluation requires a completed native run")
    output = Path(record["output"])
    if record["kind"] == "multi-video":
        if channel not in range(len(record["inputs"])):
            raise ValueError("specify a valid --channel for multi-video")
        events = output / f"stream_{channel}/results.jsonl"
    else:
        if channel is not None:
            raise ValueError("--channel only applies to multi-video experiments")
        events = output / "events.jsonl"
    if not events.is_file() or not events.resolve().is_relative_to(Path(record["directory"])):
        raise ValueError("no native detection events available")
    if mode == "detection" and record["kind"] == "video" and record["params"]["detect_fps"] != 0:
        raise ValueError("use video detect_fps=0 to evaluate detection on the actual source frames")
    floor = confidence if candidate_floor is None else candidate_floor
    if record["params"].get("conf_threshold", 0.25) > floor + 1e-7:
        raise ValueError("the recorded confidence threshold exceeds the requested evaluation floor")
    sources = {}
    replay = None
    expected = record.get("prediction_sha256")
    if record["kind"] in {"video", "image", "multi-video"}:
        i = channel if channel is not None else 0
        sources[i] = record["fingerprint"]["inputs"][i]["sha256"]
    elif record["kind"] in REPLAY and expected:
        replay = {i: (item["sha256"], item["jpeg_sequence_sha256"])
                  for i, item in enumerate(record.get("fingerprint", {}).get("inputs", []))
                  if "sha256" in item and "jpeg_sequence_sha256" in item}
    quality = evaluate(truth, events, mode=mode, confidence=confidence, iou=iou,
                       candidate_floor=candidate_floor, allow_missing=allow_missing,
                       stretch=stretch, channel=channel, source_hashes=sources, replay=replay)
    if expected is not None and expected.get(str(events.relative_to(output))) != quality["input"]["sha256"]:
        raise ValueError("prediction SHA-256 differs from the completed run")
    if replay:
        for binding in quality["input"]["source_binding"].values():
            if "manifest_evidence" in binding:
                binding["manifest_evidence"] = "experiment"
    quality["input"]["prediction_verified"] = expected is not None
    quality["experiment_run_id"] = run_id
    directory = Path(record["directory"]) / "quality"
    if directory.is_symlink():
        raise ValueError("quality directory cannot be a symlink")
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / score_name(quality)
    if not path.exists():
        if len(record.get("quality", [])) >= 64:
            raise ValueError("a run may contain up to 64 scores")
        _write(path, quality)
    return quality


def _params(settings: list[str]) -> dict:
    controls = {}
    for pair in settings:
        key, sep, text = pair.partition("=")
        if not sep or not key or not text or key in controls:
            raise ValueError("provide each setting once as --set name=value")
        # A one-core mask is a string just like 1,2,4.
        if key == "core_masks":
            value = text
        else:
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                value = text
        if type(value) not in {int, float, bool, str}:
            raise ValueError(f"invalid parameter value: {pair!r}")
        controls[key] = value
    return controls


def _batch(args: argparse.Namespace, stop: threading.Event) -> tuple[dict | list, int]:
    definitions = matrices()
    matrix = definitions.get(args.matrix)
    if matrix is None:
        matrix = read_object(Path(args.matrix))
    if args.clip:
        from .media import sources
        args.input = sources(args.clip, scenario=matrix["scenario"], stop=stop)
    jobs = expand(matrix, args.repeat, runs=args.runs, overrides=_params(args.settings), inputs=args.input)
    if args.dry_run:
        return jobs, 0
    result = execute_batch(matrix, jobs, args.runs, stop, name=args.matrix if args.matrix in definitions else None,
                           repeats=args.repeat, keep_going=args.keep_going)
    return result, int(result["status"] != "completed")


def execute_batch(matrix: dict, jobs: list[dict], runs: Path, stop: threading.Event, *,
                  name: str | None = None, repeats: int = 1, keep_going: bool = False,
                  on_start: Callable[[dict], None] | None = None, max_runtime: float | None = None) -> dict:
    """Run the same validated grid from CLI or HTTP, checkpointing each result."""
    directory = runs / "_batches"
    if directory.is_symlink():
        raise ValueError("batch directory cannot be a symlink")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"{uuid4().hex}.json"
    result = {"version": 1, "batch": path.stem, "matrix": matrix, "name": name, "repeats": repeats,
              "started_at": _now(), "status": "running",
              "planned_runs": [j["run_id"] for j in jobs], "results": []}
    _write(path, result)
    deadline = None if max_runtime is None else time.monotonic()+max_runtime
    try:
        for job in jobs:
            if stop.is_set() or (deadline is not None and not _remaining(deadline)):
                break
            record = execute(job, cancel=stop, on_start=on_start,
                             max_runtime=_remaining(deadline) if deadline is not None else None)
            result["results"].append(compact(record))
            _write(path, result)
            if on_start is None:
                print(f"{record['run_id']} {record['status']}", file=sys.stderr, flush=True)
            if record["status"] != "completed" and not keep_going:
                break
        if len(result["results"]) == len(jobs) and all(r["status"] == "completed" for r in result["results"]):
            result["status"] = "completed"
        elif stop.is_set():
            result["status"] = "cancelled"
        elif deadline is not None and not _remaining(deadline):
            result["status"] = "timeout"
        else:
            result["status"] = "partial"
    finally:
        if result["status"] == "running":
            result["status"] = "failed"
        result["finished_at"] = _now()
        _write(path, result)
    return result


def _parser() -> argparse.ArgumentParser:
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("--runs", type=Path, default=RUNS, help="root for run records (default: runs/)")
    sub = app.add_subparsers(dest="action", required=True)
    sub.add_parser("list", aliases=["scenarios"], help="list controls and input readiness")
    sub.add_parser("matrices", help="list built-in experiment grids")
    for action in ("plan", "run", "batch"):
        p = sub.add_parser(action)
        source = p.add_mutually_exclusive_group()
        source.add_argument("--input", action="append", help="local source, repeated for each channel")
        source.add_argument("--clip", action="append", help="local media library ID, repeated per input")
        p.add_argument("--set", action="append", dest="settings", default=[], metavar="NAME=VALUE")
        if action == "batch":
            p.add_argument("matrix", help="named matrix or local JSON file")
            p.add_argument("--repeat", type=int, default=1)
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--keep-going", action="store_true")
        else:
            p.add_argument("scenario")
    search = sub.add_parser("history")
    search.add_argument("--include-csv", action="store_true")
    search.add_argument("--native-only", action="store_true")
    search.add_argument("--kind", choices=sorted(PROGRAMS))
    search.add_argument("--scenario")
    search.add_argument("--status")
    search.add_argument("--limit", type=int)
    search.add_argument("--set", action="append", dest="settings", default=[], metavar="NAME=VALUE")
    sub.add_parser("report").add_argument("run_id")
    sub.add_parser("summarize", help="group comparable trials by settings and summarize ranges").add_argument("batch_id")
    p = sub.add_parser("intervals", help="report FPS, latency and verified samples per timed interval")
    p.add_argument("run_id")
    p.add_argument("--seconds", type=int, default=60)
    p = sub.add_parser("verify")
    p.add_argument("run_id")
    p.add_argument("--index-frames", action="store_true", help="also create missing JPEG indexes for matching inputs")
    p = sub.add_parser("compare")
    p.add_argument("run_ids", nargs="+")
    p.add_argument("--fail-on-regression", action="store_true")
    p.add_argument("--fps-loss", type=float, default=5, help="maximum throughput loss in percent")
    p.add_argument("--p99-rise", type=float, default=10, help="maximum P99 rise in percent")
    p.add_argument("--coverage-loss", type=float, default=1, help="maximum loss in percentage points")
    p = sub.add_parser("export")
    p.add_argument("run_ids", nargs="+")
    p.add_argument("--format", choices=["json", "csv", "md"], default="json")
    p.add_argument("--output", type=Path)
    p = sub.add_parser("import", help="index native output metrics without copying source recordings")
    p.add_argument("path", type=Path, help="output directory or camera/file JSONL")
    p.add_argument("--kind", choices=sorted(PROGRAMS), required=True)
    p.add_argument("--set", action="append", dest="settings", default=[], metavar="NAME=VALUE")
    sub.add_parser("csv", help="read an archive CSV in its original schema").add_argument("path", type=Path)
    p = sub.add_parser("trace", help="read native trace.bin and config.json")
    p.add_argument("path", type=Path)
    p.add_argument("--frame-id", type=int)
    p = sub.add_parser("evaluate", help="score detections or identity predictions against a supplied truth set")
    p.add_argument("run_id")
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--mode", choices=["detection", "tracking", "global"], default="detection")
    p.add_argument("--confidence", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--candidate-floor", type=float)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--stretch", action="store_true")
    p.add_argument("--channel", type=int)
    return app


def _dispatch(args: argparse.Namespace, stop: threading.Event) -> tuple[dict | list | str, int]:
    action, runs = args.action, args.runs
    if action in {"plan", "run"} and args.clip:
        from .media import sources
        args.input = sources(args.clip, scenario=args.scenario, stop=stop)
    if action in {"list", "scenarios"}:
        return scenarios(), 0
    if action == "matrices":
        return matrices(), 0
    if action in {"run", "plan"}:
        job = plan(args.scenario, _params(args.settings), inputs=args.input, runs=runs)
        if action == "plan":
            return job, 0
        record = execute(job, cancel=stop)
        return compact(record), int(record["status"] != "completed")
    if action == "batch":
        return _batch(args, stop)
    if action == "history":
        if args.limit is not None and args.limit <= 0:
            raise ValueError("--limit must be positive")
        records = history(runs, include_legacy=not args.native_only, include_csv=args.include_csv)
        params = _params(args.settings)
        return [r for r in records if (not args.native_only or r.get("origin") == "native")
                and (not args.kind or r["kind"] == args.kind)
                and (not args.status or r["status"] == args.status)
                and (not args.scenario or r["scenario"] == args.scenario)
                and all(r["params"].get(k) == v for k, v in params.items())][:args.limit], 0
    if action == "report":
        return report(args.run_id, runs), 0
    if action == "verify":
        result = verify(args.run_id, runs, index_frames=args.index_frames)
        return result, int(not result["matches"])
    if action == "summarize":
        return summarize_batch(args.batch_id, runs), 0
    if action == "intervals":
        from .intervals import intervals
        return intervals(args.run_id, runs, seconds=args.seconds), 0
    if action == "compare":
        result = compare(args.run_ids, runs)
        if args.fail_on_regression:
            result["failures"] = regressions(result, fps_loss=args.fps_loss, p99_rise=args.p99_rise,
                                              coverage_loss=args.coverage_loss)
        return result, int(bool(result.get("failures")))
    if action == "export":
        text = export_runs(args.run_ids, args.format, runs)
        if not args.output:
            return text, 0
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            stream.write(text)
        return {"output": str(args.output)}, 0
    if action == "csv":
        return csv_history(args.path), 0
    if action == "import":
        return compact(import_output(args.path, args.kind, _params(args.settings), runs)), 0
    if action == "trace":
        from .traces import analyze_trace
        trace = analyze_trace(args.path, frame_id=args.frame_id)
        if args.frame_id is not None and not trace["frames"]:
            raise ValueError("requested frame ID not present")
        return trace, int(bool(trace["diagnostics"]))
    if action == "evaluate":
        return evaluate_run(args.run_id, args.truth, runs, mode=args.mode, confidence=args.confidence,
                            iou=args.iou, candidate_floor=args.candidate_floor, channel=args.channel,
                            allow_missing=args.allow_missing, stretch=args.stretch), 0
    raise ValueError(f"unknown action {action!r}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stop = threading.Event()
    previous = {}
    if args.action in {"run", "batch"}:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: stop.set())
    try:
        result, code = _dispatch(args, stop)
        if isinstance(result, str):
            sys.stdout.write(result)
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 130 if stop.is_set() else code
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError, csv.Error) as exc:
        print(f"lab: {exc}", file=sys.stderr)
        return 2
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
