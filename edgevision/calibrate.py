"""Fit a floor map from measured points. Requires the existing vision Python environment."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from .experiment_reports import report
from .ground import geometry, homography, numbers, transform
from .measurements import parse_object
from .scenarios import DUAL, RUNS


def _correspondences(camera: dict, bounds: list[float]) -> tuple[list, list]:
    if not isinstance(camera, dict):
        raise ValueError("camera requires fit and check point lists")
    seen_pixels, seen_world = set(), set()
    sets = []
    left, bottom, right, top = bounds
    for key, minimum in (("fit", 4), ("check", 1)):
        values = camera.get(key)
        if not isinstance(values, list) or not minimum <= len(values) <= 1024:
            raise ValueError(f"{key} requires {minimum}..1024 measured points")
        group = []
        for pos, coords in enumerate(values):
            x, y, u, v = numbers(coords, 4)
            if not (0 <= x <= 800 and 0 <= y <= 600 and left <= u <= right and bottom <= v <= top):
                raise ValueError(f"{key}[{pos}] outside image or measured floor")
            if (x, y) in seen_pixels or (u, v) in seen_world:
                raise ValueError(f"{key}[{pos}] reuses a pixel or survey point")
            seen_pixels.add((x, y))
            seen_world.add((u, v))
            group.append((x, y, u, v))
        sets.append(group)
    return sets[0], sets[1]


def _errors(points: list, h: list[float]) -> dict:
    distances = []
    for x, y, u, v in points:
        xy = transform(h, x, y)
        if xy is None:
            raise ValueError("control point on the projective horizon")
        distances.append(math.hypot(u - xy[0], v - xy[1]))
    return {"count": len(points), "max_m": max(distances),
            "rmse_m": math.sqrt(math.fsum(v*v for v in distances) / len(distances)),
            "distances_m": distances}


def fit(data: dict) -> dict:
    """Fit without discarding outliers or silently trusting the measured control points."""
    import cv2
    import numpy as np

    run_id, bounds = geometry(data)
    cameras = data.get("cameras")
    if not isinstance(cameras, list) or len(cameras) != 2:
        raise ValueError("two camera surveys required, in capture order")
    matrices, errors = [], []
    for i, camera in enumerate(cameras):
        try:
            controls, checks = _correspondences(camera, bounds)
            samples = np.asarray(controls, dtype=np.float64)
            for plane in (samples[:, :2], samples[:, 2:]):
                if np.linalg.matrix_rank(plane - plane.mean(axis=0)) < 2:
                    raise ValueError("collinear fit points")
            matrix, _ = cv2.findHomography(samples[:, :2], samples[:, 2:], method=0)
            if matrix is None:
                raise ValueError("control points do not define a homography")
            h = homography(matrix.reshape(-1).tolist())
            matrices.append(h)
            errors.append({"fit": _errors(controls, h), "check": _errors(checks, h)})
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            raise ValueError(f"camera {i}: {exc}") from exc
    return {"run_id": run_id, "image_size": [800, 600], "unit": "m", "bounds": bounds,
            "verified": False, "image_to_floor": matrices, "errors": errors, "opencv": cv2.__version__}


def calibrate(survey: Path, output: Path, *, accept_max_error_m: float | None = None, runs: Path = RUNS) -> dict:
    """Only publish a verified map after explicit acceptance for an existing complete dual run."""
    if not survey.is_file() or survey.stat().st_size > 1 << 20:
        raise ValueError("survey must be a local JSON file of at most 1 MiB")
    raw = survey.read_bytes()
    result = fit(parse_object(raw, str(survey)))
    result["survey_sha256"] = hashlib.sha256(raw).hexdigest()
    if accept_max_error_m is not None:
        if type(accept_max_error_m) not in (int, float) or not 0 < accept_max_error_m < math.inf:
            raise ValueError("acceptance requires a positive finite tolerance in metres")
        for i, camera in enumerate(result["errors"]):
            for name, stats in camera.items():
                if stats["max_m"] > accept_max_error_m:
                    raise ValueError(f"camera {i} {name} maximum error {stats['max_m']:.6g} m exceeds tolerance")
        record = report(result["run_id"], runs)
        if record.get("kind") not in DUAL or record.get("status") != "completed" or record.get("origin") != "native":
            raise ValueError("accept only for a completed native dual run")
        result.update(verified=True, accepted_max_error_m=accept_max_error_m)
    document = json.dumps(result, allow_nan=False, indent=2, ensure_ascii=False)
    with os.fdopen(os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as file:
        file.write(document + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path, help="800x600 control and independent check points in camera order")
    parser.add_argument("output", type=Path, help="new map file, unverified unless explicitly accepted")
    parser.add_argument("--accept-max-error-m", type=float, help="accept surveyed map if all errors meet this limit")
    parser.add_argument("--runs", type=Path, default=RUNS)
    args = parser.parse_args()
    try:
        result = calibrate(args.survey, args.output, accept_max_error_m=args.accept_max_error_m, runs=args.runs)
    except (ValueError, OSError, OverflowError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
