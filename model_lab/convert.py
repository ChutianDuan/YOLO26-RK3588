"""Compile a verified FP32 source in a separate Linux Toolkit2 2.5.0 environment."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean
import tempfile
from typing import Any

from edgevision.models import sha256_file
from .common import check_onnx, environment, images, input_rgb, profile, reference_session, sample_info, write_json


def plan(args: argparse.Namespace) -> tuple[dict, dict[str, Path], dict[str, Path]]:
    """Check provenance and calibration/evaluation disjointness before opening the SDK."""
    report = json.loads((args.source / "export.json").read_text(encoding="utf-8"))
    spec = profile(report["spec"]["family"])
    if spec != report["spec"] or sha256_file(args.source / "model.onnx") != report["onnx"]["sha256"]:
        raise ValueError("the exported model or profile changed")
    if (args.precision != "fp16") != bool(args.calibration):
        raise ValueError("only INT8 and auto-hybrid require --calibration")
    samples = images(args.samples)
    calibration = images(args.calibration) if args.calibration else {}
    if sample_info(samples) != report["samples"] or set(calibration).intersection(samples):
        raise ValueError("use the export validation images and disjoint calibration images")
    return spec, samples, calibration


def _calibration_file(images_by_digest: dict[str, Path], spec: dict, folder: Path) -> str:
    import cv2

    if any(ch.isspace() for ch in str(folder)):
        raise ValueError("choose a conversion output path without whitespace for Toolkit2's sample list")
    dataset = folder / "dataset.txt"
    with dataset.open("x", encoding="utf-8") as stream:
        for i, image in enumerate(images_by_digest.values()):
            rgb = input_rgb(image, spec)
            # The SDK loads the lossless file in RGB order. Keep letterbox or
            # crop resize identical to the float reference, without a second /255.
            path = folder / f"{i:06d}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"cannot write calibration input {i}")
            stream.write(f"{path}\n")
    return str(dataset)


def _simulation(rknn: Any, source: Path, samples: dict[str, Path], spec: dict) -> dict:
    import numpy as np
    from yolo_model_rknn.yolo26s_coco.yolo26s_coco_postprocess import float_input, split_outputs

    reference = reference_session(source)
    errors = defaultdict(list)
    for path in samples.values():
        rgb = input_rgb(path, spec)
        expected = reference.run(list(spec["outputs"]), {reference.get_inputs()[0].name: float_input(rgb)})
        actual = rknn.inference(inputs=[rgb[None]], data_format=["nhwc"], inputs_pass_through=[0])
        if actual is None or len(actual) != len(expected):
            raise ValueError("simulator output count mismatch")
        if spec["interface"] == "split":
            actual = split_outputs(actual)
        for name, prediction, baseline in zip(spec["outputs"], actual, expected):
            if prediction.shape != baseline.shape or not np.isfinite(prediction).all() or not np.isfinite(baseline).all():
                raise ValueError(f"invalid simulator output: {name}")
            a, b = prediction.ravel().astype(np.float64), baseline.ravel().astype(np.float64)
            if name == "embedding":
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                if norm <= 0:
                    raise ValueError("zero-norm simulator embedding")
                errors["embedding_cosine"].append(float(a @ b / norm))
            else:
                errors[f"{name}_mae"].append(float(np.abs(a - b).mean()))
    return {key: {"mean": fmean(values), "min": min(values), "max": max(values)} for key, values in errors.items()}


def convert(args: argparse.Namespace) -> None:
    spec, samples, calibration = plan(args)
    source = (args.source / "model.onnx").resolve()
    onnx = check_onnx(source, spec)
    packages = environment()
    if packages.get("rknn-toolkit2") != spec["runtime"]:
        raise ValueError(f"expected RKNN-Toolkit2 {spec['runtime']} in the conversion host environment")
    from rknn.api import RKNN

    def check(status: int, stage: str) -> None:
        if status != 0:
            raise RuntimeError(f"Toolkit2 {stage} failed with status {status}")

    args.out.mkdir(parents=True, exist_ok=False)
    target = (args.out / f"{spec['family']}_{args.precision}.rknn").resolve()
    rknn = RKNN(verbose=False)
    try:
        with tempfile.TemporaryDirectory(prefix="edge-calibration-", dir=target.parent) as name:
            dataset = _calibration_file(calibration, spec, Path(name)) if calibration else None
            check(rknn.config(target_platform=spec["target"], mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                              quant_img_RGB2BGR=False, quantized_dtype="w8a8",
                              quantized_algorithm=args.algorithm), "config")
            check(rknn.load_onnx(model=str(source)), "load_onnx")
            check(rknn.build(do_quantization=bool(calibration), dataset=dataset,
                             auto_hybrid=args.precision == "auto-hybrid"), "build")
            candidate = Path(name) / "candidate.rknn"
            check(rknn.export_rknn(str(candidate)), "export_rknn")
            if candidate.stat().st_size == 0:
                raise ValueError("empty Toolkit2 artifact")
            check(rknn.init_runtime(), "init_runtime")
            metrics = _simulation(rknn, source, samples, spec)
            candidate.replace(target)
    finally:
        rknn.release()
    write_json(args.out / "conversion.json", {
        "environment": packages, "spec": spec, "onnx": onnx, "requested_precision": args.precision,
        "algorithm": args.algorithm if calibration else None, "calibration": sample_info(calibration),
        "samples": sample_info(samples), "host_simulator": metrics, "model": target.name,
        "bytes": target.stat().st_size, "sha256": sha256_file(target),
    })
