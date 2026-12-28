"""Shared, dependency-free validation for conversion-host commands."""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from typing import Any

from edgevision.models import ROOT, list_models, sha256_file


def profile(family: str) -> dict[str, Any]:
    """Read the same dimensions, output names and class order as the board."""
    row = next((m for m in list_models() if m["family"] == family), None)
    if not row or row["interface"] not in {"embedding", "split"} or row["status"] == "invalid":
        raise ValueError(f"invalid deployment profile or class table: {family}")
    spec = {k: row[k] for k in ("family", "interface", "width", "height", "outputs", "target", "runtime")}
    if row["labels"]:
        table = json.loads((ROOT / row["labels"]).read_text(encoding="utf-8"))
        spec["classes"] = [table[str(i)] for i in range(row["classes"])]
    return spec


def environment() -> dict[str, str]:
    """Save actual package versions without reading host credentials or the full environment."""
    versions = {"python": sys.version.split()[0]}
    for package in ("ultralytics", "torch", "torchreid", "numpy", "onnx", "onnxruntime",
                    "opencv-python", "opencv-python-headless", "rknn-toolkit2"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def write_json(path: Path, report: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def local_yolo(weights: Path) -> Any:
    """Only instantiate trusted, local detection checkpoints or architecture YAML."""
    if not weights.is_file() or weights.suffix.lower() not in {".pt", ".yaml", ".yml"}:
        raise ValueError("expected a local YOLO26 checkpoint or model YAML")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO

    model = YOLO(str(weights.resolve()), task="detect")
    head = model.model.model[-1]
    if (model.task != "detect" or type(head).__name__ != "Detect" or not getattr(head, "end2end", False)
            or not hasattr(head, "one2one_cv2") or getattr(head, "reg_max", None) != 1):
        raise ValueError("expected a YOLO26 one-to-one detection head without DFL")
    return model


def local_osnet(weights: Path | None, classes: int | None = None) -> Any:
    """Load a strict OSNet x0.25 state_dict. Reset only the classifier for a new training set."""
    import torch
    from torchreid.models.osnet import osnet_x0_25

    if weights is None:
        if not classes:
            raise ValueError("a checkpoint is required for export")
        return osnet_x0_25(num_classes=classes, pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.get("state_dict", state).items()}
    model = osnet_x0_25(num_classes=state["classifier.weight"].shape[0], pretrained=False)
    model.load_state_dict(state, strict=True)
    if classes:
        model.classifier = torch.nn.Linear(model.classifier.in_features, classes)
    return model


def images(file: Path) -> dict[str, Path]:
    """Resolve one image path per line and reject duplicate content."""
    paths = {}
    with file.open(encoding="utf-8") as stream:
        for line, entry in enumerate(stream, 1):
            if not entry.strip():
                continue
            path = (file.parent / entry.strip()).resolve()
            if not path.is_file():
                raise ValueError(f"{file.name}:{line}: missing image")
            digest = sha256_file(path)
            if digest in paths:
                raise ValueError(f"{file.name}:{line}: duplicate image content")
            paths[digest] = path
    if not paths:
        raise ValueError(f"{file.name}: expected at least one image")
    return paths


def sample_info(paths: dict[str, Path]) -> dict[str, Any]:
    """Fingerprint both image bytes and order independently of their location."""
    return {"count": len(paths), "sha256": hashlib.sha256("".join(paths).encode("ascii")).hexdigest()}


def input_rgb(path: Path, spec: dict) -> Any:
    """Return the application's contiguous UINT8 RGB input, before normalization."""
    import cv2
    from yolo_model_rknn.yolo26s_coco.yolo26s_coco_postprocess import image_input

    if spec["interface"] == "split":
        return image_input(path, (spec["height"], spec["width"]))[0]
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode {path}")
    resized = cv2.resize(image, (spec["width"], spec["height"]), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def check_onnx(path: Path, spec: dict) -> dict[str, Any]:
    """Validate a static FP32 graph before a new, native Toolkit2 conversion."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError("provide a self-contained ONNX with embedded weights")
    onnx.checker.check_model(model)
    counts = Counter(n.op_type for n in model.graph.node)
    forbidden = {"QuantizeLinear", "DequantizeLinear", "QLinearConv", "NonMaxSuppression", "TopK"}
    if forbidden.intersection(counts) or any(t.data_type == onnx.TensorProto.FLOAT16 for t in model.graph.initializer):
        raise ValueError("expected FP32 source without QDQ, graph TopK or NMS")

    def shape(tensor: Any) -> list[int]:
        type_ = tensor.type.tensor_type
        if type_.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError("expected FP32 ONNX I/O")
        return [dim.dim_value for dim in type_.shape.dim]

    if len(model.graph.input) != 1 or shape(model.graph.input[0]) != [1, 3, spec["height"], spec["width"]]:
        raise ValueError("expected one static NCHW input matching the deployment profile")
    outputs = {t.name: shape(t) for t in model.graph.output}
    if outputs != spec["outputs"]:
        raise ValueError(f"ONNX output contract mismatch: {outputs}")
    return {"sha256": sha256_file(path), "opsets": {v.domain: v.version for v in model.opset_import},
            "nodes": len(model.graph.node)}


def reference_session(path: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
