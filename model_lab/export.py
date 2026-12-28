"""Export a trusted local checkpoint and check a real sample set before conversion."""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import shutil
import tempfile
from typing import Any

from edgevision.models import sha256_file
from .common import (check_onnx, environment, images, input_rgb, local_osnet, local_yolo,
                     profile, reference_session, sample_info, write_json)
from .train import MEAN, STD


def _export_osnet(weights: Path, target: Path, first: Any) -> Any:
    import torch

    class Embedding(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.network = local_osnet(weights)
            self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

        def forward(self, image: Any) -> Any:
            return self.network((image - self.mean) / self.std)

    model = Embedding().cpu().eval()
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    with torch.no_grad():
        torch.onnx.export(model, torch.from_numpy(first), str(target), input_names=["images"],
                          output_names=["embedding"], opset_version=17, **options)
    return model


def _export_detector(weights: Path, target: Path, spec: dict) -> Any:
    from yolo_model_rknn.yolo26s_coco.yolo26s_coco_postprocess import extract_split_onnx

    if weights.suffix.lower() != ".pt":
        raise ValueError("expected trained YOLO26 .pt weights")
    # Ultralytics writes ONNX next to the checkpoint. Never export over a user's
    # existing ONNX and never alter the original training directory.
    with tempfile.TemporaryDirectory(prefix="edge-export-", dir=target.parent) as tmp:
        local = Path(tmp) / "checkpoint.pt"
        shutil.copyfile(weights, local)
        model = local_yolo(local)
        if [model.names[i] for i in range(len(model.names))] != spec["classes"]:
            raise ValueError("checkpoint class order differs from target profile")
        graph = Path(model.export(format="onnx", imgsz=(spec["height"], spec["width"]), dynamic=False,
                                  batch=1, simplify=False, nms=False, device="cpu", opset=17))
        source = target.parent / "one2one.onnx"
        shutil.copyfile(graph, source)
    session = reference_session(source)
    if len(session.get_outputs()) != 1 or session.get_outputs()[0].shape != [1, 300, 6]:
        raise ValueError("expected an integrated YOLO26 one-to-one output [1,300,6]")
    extract_split_onnx(source, target, len(spec["classes"]))
    return session


def export(args: argparse.Namespace) -> None:
    import numpy as np
    from yolo_model_rknn.yolo26s_coco.yolo26s_coco_postprocess import float_input, topk_detections

    spec = profile(args.family)
    samples = images(args.samples)
    target = args.out / "model.onnx"
    args.out.mkdir(parents=True, exist_ok=False)
    if args.family == "osnet":
        first = float_input(input_rgb(next(iter(samples.values())), spec))
        original = _export_osnet(args.weights, target, first)
    else:
        original = _export_detector(args.weights, target, spec)
    stamp = check_onnx(target, spec)
    session = reference_session(target)
    positives = 0
    for path in samples.values():
        value = float_input(input_rgb(path, spec))
        outputs = session.run(list(spec["outputs"]), {session.get_inputs()[0].name: value})
        if not all(np.isfinite(output).all() for output in outputs):
            raise ValueError("nonfinite ONNX prediction")
        if args.family == "osnet":
            import torch

            with torch.no_grad():
                expected = original(torch.from_numpy(value)).cpu().numpy()
            if np.linalg.norm(outputs[0]) <= 0:
                raise ValueError("degenerate ONNX embedding")
            np.testing.assert_allclose(outputs[0], expected, rtol=1e-4, atol=1e-4)
        else:
            expected = original.run(None, {original.get_inputs()[0].name: value})[0][0]
            split = topk_detections(outputs)
            if not np.isfinite(expected).all() or outputs[1].min() < 0 or outputs[1].max() > 1:
                raise ValueError("invalid one-to-one probabilities or coordinates")
            selected = expected[expected[:, 4] >= .25]
            np.testing.assert_allclose(split[split[:, 4] >= .25], selected, rtol=1e-4, atol=1e-4)
            positives += len(selected)
    if args.family != "osnet" and not positives:
        raise ValueError("no detections at confidence >= 0.25, provide representative validation images")
    write_json(args.out / "export.json", {
        "spec": spec, "environment": environment(), "onnx": stamp, "weights_sha256": sha256_file(args.weights),
        "samples": sample_info(samples), "reference": "PyTorch" if args.family == "osnet" else "one2one.onnx",
        "checked_detections": positives if args.family != "osnet" else None,
    })
