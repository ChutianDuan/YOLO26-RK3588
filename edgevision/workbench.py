"""Bounded experiment control and replay state shared by the HTTP endpoints."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from . import ROOT, experiments, media
from .device import Device, sample_tail
from .experiment_reports import _path as _run_path
from .experiment_reports import compact, verified_links
from .ground import GroundMap
from .measurements import read_object, rows
from .metrics import sample_path
from .replay import PagePending, Replay
from .review import prepare_review
from .scenarios import DUAL, ID, REPLAY, RUNS, SINGLE
from .traces import analyze_trace


class Busy(RuntimeError):
    pass


class Indexing(Busy):
    """A bounded index pass completed, but the requested data may still be in the tail."""


def _version(s: os.stat_result) -> tuple[int, ...]:
    return s.st_dev, s.st_ino, s.st_ctime_ns, s.st_size


class _TraceIndex:
    """One bounded, anonymous frame file. Only the summary and offsets stay in RAM."""

    def __init__(self, key: tuple) -> None:
        self.key = key
        self.offsets: dict[int, tuple[int, int]] = {}
        self.ids: list[int] = []
        self.drops: list[int] = []
        self.slowest: dict | None = None
        self.summary: dict = {}
        self.file = tempfile.TemporaryFile()

    def append(self, frame: dict) -> None:
        fid = frame["frame_id"]
        if fid in self.offsets:
            raise ValueError("Trace 含重复源帧号，无法唯一定位")
        data = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode()
        offset = self.file.tell()
        if len(self.offsets) >= 65536 or offset + len(data) > (96 << 20):
            raise ValueError("Trace 帧索引超出 Web 上限，请使用 lab trace 离线分析")
        self.file.write(data)
        self.offsets[fid] = offset, len(data)
        if frame.get("drops"):
            self.drops.append(fid)
        delay = frame.get("detection_ms")
        if delay is not None and (not self.slowest or delay > self.slowest["detection_ms"]):
            self.slowest = {"frame_id": fid, "detection_ms": delay}

    def page(self, frame_id: int) -> dict:
        # A stalled frame can be finalized after newer frames. Navigate in source order.
        if len(self.ids) != len(self.offsets):
            self.ids = sorted(self.offsets)
            self.drops.sort()
        left = bisect_left(self.ids, frame_id)
        right = bisect_right(self.ids, frame_id)
        drop = bisect_right(self.drops, frame_id)
        navigation = {
            "previous": self.ids[left - 1] if left else None,
            "next": self.ids[right] if right < len(self.ids) else None,
            "first": self.ids[0] if self.ids else None,
            "last": self.ids[-1] if self.ids else None,
            "slowest": self.slowest,
            "drop_frames": len(self.drops),
            "next_drop": self.drops[drop % len(self.drops)] if self.drops else None,
        }
        result = []
        if frame_id in self.offsets:
            offset, size = self.offsets[frame_id]
            self.file.seek(offset)
            result.append(json.loads(self.file.read(size)))
        return self.summary | {"frames": result, "navigation": navigation}

    def close(self) -> None:
        self.file.close()


class Workbench:
    def __init__(self, runs: Path = RUNS, *, read_only: bool = False, ground: GroundMap | None = None,
                 sources: tuple[Path, ...] = (), media_dir: Path = media.MEDIA) -> None:
        self.runs = runs.resolve()
        self.media_dir = media_dir.resolve()
        self.roots = (ROOT / "test", self.media_dir, self.runs, *sources)
        self.read_only = read_only
        self.ground = ground
        self.device = Device()
        self._readers: OrderedDict[str, tuple[tuple[int, ...], Replay]] = OrderedDict()
        self._reader_lock = threading.Condition()
        self._reading: set[str] = set()
        self._trace_lock = threading.Lock()
        self._trace: _TraceIndex | None = None
        self._sample_lock = threading.Lock()
        self._sample_hashes: OrderedDict[tuple, str] = OrderedDict()
        self._control = threading.Lock()
        self._worker: threading.Thread | None = None
        self._cancel = threading.Event()
        self._current: dict | None = None
        self._batch: dict | None = None
        self._importing = False
        # A cancelled experiment must not cancel the next upload or file review.
        self._closing = threading.Event()

    def status(self) -> dict:
        with self._control:
            return {"read_only": self.read_only, "importing": self._importing,
                    "active": self._worker is not None, "job": self._current, "batch": self._batch}

    def _state(self, report: dict) -> None:
        with self._control:
            self._current = compact(report)
            if self._batch and report["run_id"] in self._batch["ids"]:
                self._batch = {**self._batch, "index": self._batch["ids"].index(report["run_id"])+1}

    def _run(self, jobs: list[dict], matrix: dict | None) -> None:
        job = jobs[0]
        try:
            if matrix is None:
                self._state(experiments.execute(job, cancel=self._cancel, on_start=self._state, max_runtime=720))
                return
            batch = experiments.execute_batch(matrix, jobs, self.runs, self._cancel, name=self._batch["name"],
                                                on_start=self._state, max_runtime=720)
            with self._control:
                self._batch = {**self._batch, "status": batch["status"]}
                # A stop between two jobs only changes the batch. The last
                # completed job must still agree with its individual report.
                self._current = (batch["results"][-1] if batch["results"] else
                                 {**self._current, "status": batch["status"]})
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            with self._control:
                self._current = {**self._current, "status": "failed", "error": str(exc)}
                if self._batch:
                    self._batch = {**self._batch, "status": "failed"}
        finally:
            with self._control:
                self._worker = None

    def _check_available(self) -> None:
        if self.read_only:
            raise PermissionError("服务处于只读模式")
        if self._closing.is_set() or self._worker or self._importing:
            raise Busy("设备正在运行实验或导入视频")

    @staticmethod
    def matrices() -> dict[str, dict]:
        # The desktop preview, long soak and arbitrary host paths are CLI-only.
        return {name: matrix for name, matrix in experiments.matrices().items()
                if "inputs" not in matrix and name not in {"preview", "dual-soak"}
                and matrix.get("scenario") in REPLAY | {"dual-handoff", "video", "multi-video", "model-bench"}}

    def batches(self) -> dict:
        definitions = self.matrices()
        groups = []
        folder = self.runs / "_batches"
        if folder.is_dir() and not folder.is_symlink():
            files = [p for p in folder.glob("*.json") if not p.is_symlink() and re.fullmatch("[a-f0-9]{32}", p.stem)]
            for path in sorted(files, key=lambda p:p.stat().st_mtime_ns, reverse=True)[:48]:
                try:
                    data = read_object(path)
                    ids = [r["run_id"] for r in data["results"]]
                    if not all(isinstance(k, str) and ID.fullmatch(k) for k in ids):
                        continue
                    groups.append({"name": data.get("name"), "status": data.get("status"),
                                   "started_at": data.get("started_at"), "id": path.stem,
                                   "total": len(data["planned_runs"]), "ids": ids})
                except (OSError, ValueError, TypeError, KeyError):
                    continue
        return {"matrices": definitions, "history": groups}

    def start(self, data: dict) -> dict:
        with self._control:
            self._check_available()
        group = "matrix" in data
        if data.keys() - ({"matrix", "clips"} if group else {"scenario", "params", "clips"}):
            raise ValueError("只接受已登记的场景、参数与回放素材")
        matrix = None
        if group:
            name = data["matrix"]
            matrix = self.matrices().get(name) if isinstance(name, str) else None
            if not matrix:
                raise ValueError("请使用 Web 提供的实验矩阵")
        scenario = matrix["scenario"] if matrix else data.get("scenario")
        clips = data.get("clips")
        if not isinstance(scenario, str) or not isinstance(data.get("params", {}), dict):
            raise ValueError("请选择场景并提供参数对象")
        inputs = (media.sources(clips, self.media_dir, scenario=scenario, stop=self._closing)
                  if clips is not None else None)
        jobs = (experiments.expand(matrix, inputs=inputs, runs=self.runs) if matrix else
                [experiments.plan(scenario, data.get("params"), inputs=inputs, runs=self.runs)])
        if len(jobs) > 16:
            raise ValueError("较大的批次请使用板端 CLI")
        checked = set()
        for job in jobs:
            self._validate_job(job, checked)
        with self._control:
            self._check_available()
            self._cancel.clear()
            self._batch = ({"name": name, "ids": [j["run_id"] for j in jobs], "index": 1,
                            "status": "running"} if group else None)
            self._current = compact({**jobs[0], "status": "starting"})
            self._worker = threading.Thread(target=self._run, args=(jobs, matrix), name="visiontrack-runner")
            try:
                self._worker.start()
            except RuntimeError:
                self._worker = self._current = self._batch = None
                raise
            return {**self._current, "batch": self._batch}

    def _validate_job(self, job: dict, checked: set[tuple[str,...]]) -> None:
        params = job["params"]
        if params.get("preview"):
            raise ValueError("Web 启动仅使用无窗口模式，桌面预览请用本机 CLI")
        if (params.get("benchmark_seconds", 0) > 600 or params.get("duration_seconds", 0) > 600
                or params.get("max_frames", 0) > 6000 or params.get("warmup_seconds", 0) > 60
                or params.get("duration_seconds") == 0 or params.get("trace_capacity", 0) > 65536):
            raise ValueError("长测、大容量 Trace 和无限期任务请使用板端 CLI")
        # The Web interface cannot select arbitrary paths, devices or programs.
        if job["kind"] in REPLAY and tuple(job["inputs"]) not in checked:
            first, last = math.inf, -math.inf
            for item in set(job["inputs"]):
                path = Path(item)
                if not any(path.resolve().is_relative_to(root.resolve()) for root in self.roots):
                    raise ValueError("未授权的回放目录")
                previous = -1.
                for index, row in enumerate(rows(path, limit=65536)):
                    media._check_stop(self._closing)
                    if not index:
                        if row.get("type") != "mjpeg_fixture":
                            raise ValueError("回放清单缺少 MJPEG 元信息")
                        continue
                    if index > 72000:
                        raise ValueError("大容量回放请使用板端 CLI")
                    ts = row["timestamp_ms"]
                    if type(ts) not in (int, float) or not math.isfinite(ts) or ts <= previous or ts < 0:
                        raise ValueError("时间戳必须非负且严格递增")
                    first, last, previous = min(ts, first), max(ts, last), ts
                    name = row["file"]
                    if (not isinstance(name, str) or Path(name).name != name
                            or not name.lower().endswith((".jpg", ".jpeg"))):
                        raise ValueError("回放源需要 JPEG 文件名")
                    image = (path.parent / name).resolve(strict=True)
                    if not any(image.is_relative_to(root.resolve()) for root in self.roots):
                        raise ValueError("回放图像越界")
                if previous < 0:
                    raise ValueError("回放清单没有帧")
            if last - first > 600_000:
                raise ValueError("Web 回放时间线含偏移最多 600 秒，长测请使用板端 CLI")
            checked.add(tuple(job["inputs"]))

    def cancel(self, run_id: str) -> None:
        if self.read_only:
            raise PermissionError("服务处于只读模式")
        with self._control:
            if (not self._worker or not self._current or
                    (run_id != self._current["run_id"] and not (self._batch and run_id in self._batch["ids"]))):
                raise Busy("该任务已结束或不属于本服务")
            self._cancel.set()

    def upload(self, name: str, stream: BinaryIO, length: int, fps: float | None, offset: float,
               *, avi: bool = False) -> dict:
        if not 0 < length <= media.MAX_UPLOAD or Path(name).suffix.lower() not in (*media.FORMATS, *media.PICTURES):
            raise ValueError("请选择不超过 64 MiB 的图片或视频")
        if not re.fullmatch(r"[^/\\\x00-\x1f]{1,160}", name):
            raise ValueError("文件名含非法字符或过长")
        with self._control:
            self._check_available()
            self._importing = True
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / ("input" + Path(name).suffix)
                deadline = time.monotonic() + 90
                with path.open("xb") as output:
                    while length:
                        if self._closing.is_set() or time.monotonic() >= deadline:
                            raise ValueError("媒体上传中止或超时")
                        chunk = getattr(stream, "read1", stream.read)(min(length, 65536))
                        if not chunk:
                            raise ValueError("媒体上传不完整")
                        output.write(chunk)
                        length -= len(chunk)
                return media.prepare(path, name, directory=self.media_dir, offset_ms=offset, fixed_fps=fps,
                                     stop=self._closing, avi=avi)
        finally:
            with self._control:
                self._importing = False

    def output(self, run_id: str) -> tuple[dict, Path]:
        report = experiments.report(run_id, self.runs)
        folder = report.get("output")
        if not folder:
            raise FileNotFoundError("该记录仅包含汇总指标")
        path = Path(folder).resolve()
        if (path != Path(folder) or
                not any(path.is_relative_to(root.resolve()) for root in (self.runs, ROOT / "test/results"))):
            raise ValueError("不可访问的实验目录")
        return report, path

    def prepare_review(self, run_id: str) -> dict:
        with self._control:
            self._check_available()
            self._importing = True
        try:
            record, _ = self.output(run_id)
            return prepare_review(record, self.roots, stop=self._closing)
        finally:
            with self._control:
                self._importing = False

    def samples(self, run_id: str) -> list[dict]:
        record, output = self.output(run_id)
        kind = record.get("kind")
        if kind not in SINGLE | DUAL:
            return []
        path = sample_path(output, kind)
        live = record.get("status") == "running"
        expected = None if live else record.get("samples_sha256")
        if path.resolve() != path:
            raise ValueError("采样日志被重定向")
        if not path.is_file():
            if expected is not None:
                raise ValueError("已封存的采样日志缺失")
            return []
        snapshot = path.stat()
        version = _version(snapshot)
        if expected is not None:
            # Hash sealed files once per version. Live reads never wait on this
            # lock or hash an append-only file while its producer is running.
            if not self._sample_lock.acquire(blocking=False):
                raise Indexing("正在核验采样日志，请稍后重试")
            try:
                key = run_id, path, version
                if key not in self._sample_hashes:
                    digest = experiments._digest(path, self._closing)
                    if _version(path.stat()) != version:
                        raise ValueError("核验期间采样日志发生变化")
                    self._sample_hashes[key] = digest
                    if len(self._sample_hashes) > 8:
                        self._sample_hashes.popitem(last=False)
                self._sample_hashes.move_to_end(key)
                if self._sample_hashes[key] != expected:
                    raise ValueError("采样日志与运行结束时记录的 SHA-256 不符")
            finally:
                self._sample_lock.release()
        data = sample_tail(output, kind=kind, snapshot=snapshot)
        if expected is not None and _version(path.stat()) != version:
            raise ValueError("读取期间采样日志发生变化")
        for row in data:
            row["verified"] = None if live else expected is not None
        return data

    def trace(self, run_id: str, frame_id: int) -> dict:
        record, path = self.output(run_id)
        folder = path / "trace"
        if not folder.is_dir() or folder.is_symlink() or any((folder / file).is_symlink()
                                                               for file in ("config.json", "trace.bin")):
            raise FileNotFoundError("该实验没有 Trace")
        paths = (folder / "config.json", folder / "trace.bin")
        if not all(file.is_file() for file in paths):
            raise FileNotFoundError("尚无完整 Trace")

        def version() -> tuple:
            return tuple(_version(p.stat()) for p in paths)

        if frame_id < 1:
            raise ValueError("请选择有效的源帧号")
        config, binary = version()
        expected = record.get("trace_sha256")
        key = run_id, config, binary, expected
        if config[-1] > (4 << 20):
            raise ValueError("Trace 配置文件超过 4 MiB")
        if binary[-1] > (96 << 20):
            raise ValueError("Trace 超出 Web 单次 96 MiB 的解析上限，请使用 lab trace 离线分析")
        # A disconnected HTTP client cannot cancel an in-progress full scan.
        # Other readers can retry the finished index without occupying a worker.
        if not self._trace_lock.acquire(blocking=False):
            raise Indexing("正在建立 Trace 帧索引，请稍后重试")
        try:
            if self._closing.is_set():
                raise Busy("服务正在退出")
            if self._trace and self._trace.key == key:
                return self._trace.page(frame_id)
            if self._trace:
                self._trace.close()
                self._trace = None
            if expected is not None and experiments.trace_digests(folder, self._closing) != expected:
                raise ValueError("Trace 文件与运行结束时记录的 SHA-256 不符")
            index = _TraceIndex(key)
            try:
                index.summary = analyze_trace(folder, stop=self._closing, emit=index.append)
                index.summary["verified"] = expected is not None
                result = index.page(frame_id)
                # A live collector may have written new records during the scan.
                if (config, binary) == version():
                    self._trace = index
                elif expected is not None:
                    raise ValueError("Trace 文件在建立索引期间发生变化")
                return result
            finally:
                if self._trace is not index:
                    index.close()
        finally:
            self._trace_lock.release()

    def _reader_version(self, run_id: str) -> tuple[int, ...]:
        # run.json is atomically replaced on finalization, including for CLI
        # jobs. Stat before reading metadata so a concurrent change expires the
        # reader at its next request, without loading metrics on every JPEG.
        directory = _run_path(run_id, self.runs)
        if run_id.startswith("legacy-"):
            return ()
        return _version((directory / "run.json").stat())

    @contextmanager
    def _reader(self, run_id: str) -> Iterator[Replay]:
        """Keep at most two SQLite readers. Each active request owns one exclusively."""
        with self._reader_lock:
            # Two image requests for the same pair normally arrive together.
            # Serialize that short read but do not block on a long event scan.
            if not self._reader_lock.wait_for(lambda: self._closing.is_set() or (
                    run_id not in self._reading and len(self._reading) < 2), timeout=.1):
                raise Indexing("正在读取画面，稍后重试")
            if self._closing.is_set():
                raise Busy("服务正在退出")
            version = self._reader_version(run_id)
            cached = self._readers.pop(run_id, None)
            reader = None
            if cached is not None:
                if cached[0] == version:
                    reader = cached[1]
                else:
                    cached[1].close()
            if reader is None and len(self._readers) + len(self._reading) >= 2:
                _, (_, evicted) = self._readers.popitem(last=False)
                evicted.close()
            self._reading.add(run_id)
        try:
            if reader is None:
                meta, directory = self.output(run_id)
                kind = meta.get("kind")
                review = kind in {"image", "video"} and meta.get("review", False)
                if (not review and kind not in DUAL | SINGLE) or not (directory / "events.jsonl").exists():
                    raise FileNotFoundError("尚无相机帧记录")
                calibration = self.ground if self.ground and self.ground.run_id == run_id and kind in DUAL else None
                reader = Replay(directory, [Path(p) for p in meta["inputs"]] if kind in REPLAY else [],
                                self.roots, calibration, single=kind in SINGLE or review,
                                review_id=run_id if review else None, stop=self._closing,
                                sources=meta.get("fingerprint", {}).get("inputs"),
                                frame_indexes=meta.get("frame_indexes", False),
                                prediction=meta.get("prediction_sha256", {}).get("events.jsonl"))
            yield reader
        except FileNotFoundError:
            # An evicted JPEG is a normal live-view miss. Keep the event index.
            raise
        except (KeyError, TypeError, ValueError, OSError, sqlite3.Error):
            if reader is not None:
                reader.close()
                reader = None
            raise
        finally:
            with self._reader_lock:
                self._reading.remove(run_id)
                if reader is not None:
                    self._readers[run_id] = version, reader
                self._reader_lock.notify_all()

    def inspect(self, run_id: str, action: str, **options: object) -> dict | bytes:
        with self._reader(run_id) as reader:
            if action == "page":
                try:
                    return reader.page(**options)
                except PagePending as exc:
                    raise Indexing("正在索引历史记录，请稍后重试") from exc
            # An LRU eviction may leave the original pair outside the first page.
            pending = reader.refresh()
            if pending and action != "picture":
                raise Indexing("正在索引历史记录，请稍后重试")
            if action == "picture":
                try:
                    return reader.picture(**options)
                except FileNotFoundError as exc:
                    if pending:
                        raise Indexing("正在索引画面，请稍后重试") from exc
                    raise
            if action == "dispatch":
                return reader.dispatch(**options)
            if action == "track":
                return reader.trajectory(**options)
            if action == "checks":
                record = experiments.report(run_id, self.runs)
                links = verified_links(record, options.pop("score", ""))
                return reader.scored_links(links, record["prediction_sha256"]["events.jsonl"], **options)
            if action == "events":
                return reader.events(**options)
            raise ValueError("unknown reader action")

    def begin_close(self) -> None:
        with self._control:
            self._closing.set()
            self._cancel.set()

    def close(self) -> None:
        self.begin_close()
        with self._control:
            worker = self._worker
        if worker:
            worker.join()
        with self._reader_lock:
            self._reader_lock.wait_for(lambda: not self._reading)
            for _, reader in self._readers.values():
                reader.close()
            self._readers.clear()
        with self._trace_lock:
            if self._trace:
                self._trace.close()
                self._trace = None
