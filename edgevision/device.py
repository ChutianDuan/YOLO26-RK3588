"""Read-only system observations, independent of the process being measured."""
from __future__ import annotations

import os
import platform
import re
import time
from collections import deque
from pathlib import Path
from threading import Lock

from .measurements import parse_object
from .metrics import sample_path
from .scenarios import camera_devices


def _text(path: str | Path) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def _int(value: str) -> int | None:
    return int(value) if value.isdecimal() else None


class Device:
    def __init__(self) -> None:
        self.previous: dict[str, tuple[int, int]] = {}
        self.samples: deque[dict] = deque(maxlen=120)
        self.lock = Lock()

    def observe(self) -> dict:
        with self.lock:
            if not self.samples or time.monotonic()-self.samples[-1]["time"] >= .8:
                self.samples.append(self._sample())
            return {"arch": platform.machine(), "kernel": platform.release(),
                    "npu_driver": _text("/sys/kernel/debug/rknpu/version") or None,
                    "cameras": [str(Path(p).resolve()) for p in camera_devices()],
                    "devices": {p: Path(p).exists() for p in (
                        "/dev/dri", "/dev/rga", "/dev/mpp_service", "/dev/dma_heap/system-uncached")},
                    "samples": list(self.samples)}

    def _sample(self) -> dict:
        cpus: dict[str, float | None] = {}
        for line in _text("/proc/stat").splitlines():
            if not line.startswith("cpu"):
                continue
            key, *parts = line.split()
            values = list(map(int, parts[:8]))
            idle, total = sum(values[3:5]), sum(values)
            prev_idle, prev_total = self.previous.get(key, (idle, total))
            self.previous[key] = idle, total
            if total > prev_total:
                cpus[key] = round(max(0, min(100, 100 * (1 - (idle-prev_idle)/(total-prev_total)))), 1)
            else:
                cpus[key] = None
        mem = {k: int(v) for k, v in re.findall(r"^(MemTotal|MemAvailable):\s*(\d+)", _text("/proc/meminfo"), re.M)}
        npu = {int(k): int(v) for k, v in re.findall(r"Core([0-2]):\s*(\d+)%",
                                                       _text("/sys/kernel/debug/rknpu/load"))}
        thermals = {}
        for p in Path("/sys/class/thermal").glob("thermal_zone*"):
            name, value = _text(p/"type"), _int(_text(p/"temp"))
            if name and value is not None:
                thermals[name] = value / 1000
        freq = _int(_text("/sys/kernel/debug/rknpu/freq"))
        return {"time": time.monotonic(), "wall": time.time(), "cpu": cpus,
                "memory_mib": {k: v / 1024 for k, v in mem.items()}, "temperature_c": thermals,
                "npu_mhz": freq / 1e6 if freq else None, "npu": [npu.get(i) for i in range(3)]}


def sample_tail(output: Path, limit: int = 120, *, kind: str | None = None,
                snapshot: os.stat_result | None = None) -> list[dict]:
    """Tail complete samples only. Never scan an entire soak log on UI refresh."""
    path = sample_path(output, kind or "")
    if kind is None and not path.is_file():  # Legacy callers without a run descriptor.
        path = output / "trace/samples.jsonl"
    if not path.is_file() or not path.resolve().is_relative_to(output.resolve()):
        if snapshot is not None:
            raise ValueError("采样日志已移除或被重定向")
        return []
    with path.open("rb") as stream:
        current = os.fstat(stream.fileno())
        if snapshot is not None and not os.path.samestat(snapshot, current):
            raise ValueError("读取期间采样文件被替换")
        offset = max(0, current.st_size - (2 << 20))
        stream.seek(offset)
        data = stream.read(2 << 20)
    if offset:
        data = data.partition(b"\n")[2]  # The first row can begin outside the tail.
    lines = data.rsplit(b"\n", limit + 1)[-(limit + 1):-1]
    result = []
    for line in lines:
        sample = parse_object(line, "resource samples")
        values = sample["values"]
        result.append({"ms": sample["timestamp_ns"]/1e6, "cpu": values.get("cpu %"),
                       "process_cpu": values.get("process CPU %"),
                       "rss": values.get("RSS MiB"), "temperature": values.get("soc-thermal mC"),
                       "npu": [values.get(f"NPU {i} %") for i in range(3)], "pipeline": sample.get("pipeline")})
    return result
