"""Common bounded readers and nearest-rank latency distributions."""

from __future__ import annotations

import json
import math
from array import array
from collections.abc import Callable, Iterator
from pathlib import Path


def _reject(value: str) -> None:
    raise ValueError(f"nonfinite JSON number {value}")


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


def parse_object(raw: str | bytes, source: str) -> dict:
    """Parse one finite JSON object and identify the offending file or line."""
    try:
        row = json.loads(raw, parse_constant=_reject, parse_float=_finite)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{source}: {exc}") from exc
    if not isinstance(row, dict):
        raise ValueError(f"{source}: expected JSON object")
    return row


def read_object(path: Path, limit: int = 4 << 20) -> dict:
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"missing or oversized JSON file: {path}")
    return parse_object(path.read_bytes(), str(path))


def rows(path: Path, limit: int = 2 << 20, *, checkpoint: Callable[[], None] | None = None) -> Iterator[dict]:
    """Stream JSONL without loading whole camera logs into memory."""
    with path.open("rb") as source:
        number = 0
        while raw := source.readline(limit + 1):
            if checkpoint is not None and number % 256 == 0:
                checkpoint()
            number += 1
            if len(raw) > limit:
                raise ValueError(f"{path}:{number}: JSONL row too long")
            if raw.strip():
                yield parse_object(raw, f"{path}:{number}")


def ratio(count: float | None, duration: float | None) -> float | None:
    return count / duration if count is not None and duration and duration > 0 else None


class DualEventCounts:
    """Match DualLiveStats, which counts all associations but only in-window detections."""

    def __init__(self, metadata: dict, seconds: float = 0) -> None:
        self.start = metadata.get("window_start_ms")
        duration = metadata.get("benchmark_seconds", seconds)
        if ((self.start is not None and type(self.start) not in (int, float))
                or type(duration) not in (int, float) or duration < 0):
            raise ValueError("invalid dual measurement window")
        self.end = ((self.start or 0) + 1000 * duration) if duration else math.inf
        self.detections = [0, 0]
        self.associations = [0, 0]

    def add(self, row: dict) -> bool:
        """Accumulate a native event and return its membership in the source-time window."""
        camera = row.get("camera_id")
        if type(camera) is not int or camera not in (0, 1):
            raise ValueError("invalid dual camera ID")
        counted = row.get("counted")
        if self.start is not None and "timestamp_ms" in row:
            expected = self.start <= row["timestamp_ms"] < self.end
            if "counted" in row and counted is not expected:
                raise ValueError("dual event counted flag conflicts with source timestamp")
            counted = expected
        elif "counted" not in row:
            counted = True
        if type(counted) is not bool:
            raise ValueError("invalid dual event counted flag")
        if row["type"] == "association":
            self.associations[camera] += 1
        elif counted:
            self.detections[camera] += 1
        return counted

    def mismatches(self, channel: dict) -> list[str]:
        """Only compare fields provided by the native producer, including explicit zeros."""
        camera = channel.get("camera_id") if isinstance(channel, dict) else None
        if type(camera) is not int or camera not in (0, 1):
            raise ValueError("invalid dual channel summary")
        expected = {"inferred": self.detections[camera], "corrected": self.detections[camera],
                    "association_events": self.associations[camera]}
        return [k for k, count in expected.items()
                if k in channel and (type(channel[k]) is not int or channel[k] != count)]


def visible_track(bbox: list[float], width: int, height: int) -> list[float] | None:
    """Intersect a predicted track with the frame. Raw detections and labels remain strict."""
    if (not isinstance(bbox, list) or len(bbox) != 4 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox)):
        raise ValueError("invalid track coordinates")
    left, top, right, bottom = bbox
    if left >= right or top >= bottom:
        raise ValueError("invalid track rectangle")
    if right <= 0 or bottom <= 0 or left >= width or top >= height:
        return None
    return [max(0, left), max(0, top), min(width, right), min(height, bottom)]


class Distribution:
    """Exact for short runs, then bounded 0.1 ms upward bins with explicit overflow."""

    _EXACT = 65536
    _OVERFLOW = 40961

    def __init__(self) -> None:
        self.values = array("d")
        self.bins: array | None = None
        self.count = 0
        self.total = 0.
        self.maximum = 0.

    def add(self, ms: float | None) -> None:
        if ms is None:
            return
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0 or ms > 1e12:
            raise ValueError(f"invalid latency in milliseconds: {ms!r}")
        self.count += 1
        self.total += ms
        self.maximum = max(self.maximum, ms)
        if self.bins is None and self.count <= self._EXACT:
            self.values.append(ms)
            return
        if self.bins is None:
            self.bins = array("Q", [0]) * (self._OVERFLOW + 1)
            for sample in self.values:
                self.bins[min(self._OVERFLOW, math.ceil(sample * 10))] += 1
            self.values = array("d")
        self.bins[min(self._OVERFLOW, math.ceil(ms * 10))] += 1

    def summary(self) -> dict:
        if not self.count:
            return {}
        stats = {"count": self.count, "mean": self.total / self.count, "max": self.maximum}
        ranks = {f"p{q}": (self.count * q + 99) // 100 for q in (50, 95, 99)}
        if self.bins is None:
            ordered = sorted(self.values)
            return stats | {key: ordered[rank - 1] for key, rank in ranks.items()}
        stats.update(resolution_ms=0.1, overflow=self.bins[-1])
        seen, index = 0, 0
        for key, rank in ranks.items():
            while seen < rank:
                seen += self.bins[index]
                index += 1
            stats[key] = (index - 1) / 10 if index - 1 < self._OVERFLOW else None
        return stats
