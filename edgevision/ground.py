"""Validated, opt-in map from an original camera frame to a surveyed floor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .measurements import read_object
from .scenarios import ID


def numbers(values: object, n: int) -> list[float]:
    if not isinstance(values, list) or len(values) != n or any(type(v) not in (int, float) for v in values):
        raise ValueError(f"expected {n} finite calibration values")
    try:
        result = [float(v) for v in values]
    except OverflowError as exc:
        raise ValueError("calibration value outside numeric range") from exc
    if not all(map(math.isfinite, result)):
        raise ValueError(f"expected {n} finite calibration values")
    return result


def geometry(data: dict) -> tuple[str, list[float]]:
    run_id = data.get("run_id")
    if (data.get("image_size") != [800, 600] or data.get("unit") != "m"
            or not isinstance(run_id, str) or not ID.fullmatch(run_id)):
        raise ValueError("calibration must be in metres and bound to one 800x600 run")
    bounds = numbers(data.get("bounds"), 4)
    if not all(0 < bounds[i+2] - bounds[i] < math.inf for i in range(2)):
        raise ValueError("invalid floor bounds")
    return run_id, bounds


def homography(values: object) -> list[float]:
    # H and any non-zero multiple of H are the same projective map.
    h = numbers(values, 9)
    scale = max(map(abs, h))
    if not scale:
        raise ValueError("singular floor calibration")
    h = [v / scale for v in h]
    a, b, c, d, e, f, g, i, j = h
    det = a * (e * j - f * i) - b * (d * j - f * g) + c * (d * i - e * g)
    if abs(det) <= 1e-12:
        raise ValueError("singular floor calibration")
    return h


def transform(h: list[float], x: float, y: float) -> tuple[float, float] | None:
    """Project a pixel with a normalized homography. Keep full precision for survey checks."""
    if not (0 <= x <= 800 and 0 <= y <= 600):
        return None
    w = h[6] * x + h[7] * y + h[8]
    if abs(w) < 1e-9:
        return None
    return (h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w


@dataclass(frozen=True)
class GroundMap:
    run_id: str
    bounds: list[float]
    matrices: list[list[float]]

    @classmethod
    def read(cls, path: Path) -> GroundMap:
        data = read_object(path)
        if data.get("verified") is not True:
            raise ValueError("calibration must be verified")
        run_id, bounds = geometry(data)
        matrices = data.get("image_to_floor")
        if not isinstance(matrices, list) or len(matrices) != 2:
            raise ValueError("one homography per camera required")
        return cls(run_id, bounds, [homography(h) for h in matrices])

    def project(self, camera: int, x: float, y: float) -> tuple[float, float] | None:
        """Use a box's bottom centre. Reject horizon points and out-of-survey estimates."""
        if type(camera) is not int or camera not in (0, 1):
            raise ValueError("expected camera 0 or 1")
        point = transform(self.matrices[camera], x, y)
        if point is None:
            return None
        u, v = point
        left, bottom, right, top = self.bounds
        if left <= u <= right and bottom <= v <= top:
            return round(u, 3), round(v, 3)
        return None
