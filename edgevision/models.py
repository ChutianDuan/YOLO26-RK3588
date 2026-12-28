"""Board-side model inventory. Listing never initializes RKNN."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from threading import Event
from typing import Any

from . import ROOT
from .locking import native_lock

REGISTRY = ROOT / "configs/models/registry.json"


def sha256_file(path: Path, *, stop: Event | None = None) -> str:
    """Hash an artifact incrementally, without mapping the model into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError("文件校验已中止")
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _version(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns


@lru_cache(maxsize=64)
def _digest(path: Path, version: tuple[int, ...]) -> str:
    value = sha256_file(path)
    if _version(path) != version:
        raise ValueError(f"{path.name} changed during verification")
    return value


def _inside_project(relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("a project-relative model metadata path is required")
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or Path(relative).is_absolute():
        raise ValueError("model metadata path must be relative to the project")
    return path


def validate_config(spec: dict[str, Any], relative: str) -> Path:
    """Check the flat deployment template's model contract. C++ validates run-time options."""
    config = _inside_project(relative)
    if not config.is_file() or config.stat().st_size > 65536:
        raise ValueError(f"missing or oversized model config: {relative}")
    # The native parser resolves relative paths against the YAML file's parent.
    # Read only the fields that identify the graph and its class order.
    keys = {"model_path", "labels_path", "input_width", "input_height", "num_classes",
            "output_interface", "use_letterbox"}
    fields = {}
    for line in config.read_text(encoding="utf-8").splitlines():
        name, _, raw = line.partition(":")
        name = name.strip()
        if name not in keys:
            continue
        value = raw.strip()
        if value.startswith('"'):
            value, end = json.JSONDecoder().raw_decode(value)
            tail = raw.strip()[end:]
        elif value.startswith("'"):
            value, sep, tail = value[1:].partition("'")
            if not sep:
                raise ValueError(f"{relative}: unterminated {name}")
        else:
            value, tail = value.split("#", 1)[0].strip(), ""
        if (name in fields or not isinstance(value, str) or not value
                or (tail.strip() and not tail.lstrip().startswith("#"))):
            raise ValueError(f"{relative}: invalid or duplicate {name}")
        fields[name] = value
    if ((fields.get("input_width"), fields.get("input_height"), fields.get("num_classes"))
            != tuple(str(spec[k]) for k in ("width", "height", "classes"))
            or fields.get("output_interface", "split") != spec["interface"]
            or fields.get("use_letterbox", "true") != "true"):
        raise ValueError(f"{relative}: dimensions, class count, interface or letterbox mismatch")
    base = (ROOT / relative).parent
    if (base / fields.get("labels_path", "")).resolve() != _inside_project(spec["labels"]):
        raise ValueError(f"{relative}: label path mismatch")
    model = (base / fields.get("model_path", "")).resolve()
    directory = (ROOT / "yolo_model_rknn" / spec["directory"] if "directory" in spec
                 else (ROOT / spec["path"]).parent)
    if (not model.is_relative_to(ROOT) or model.suffix != ".rknn" or model.parent != directory.resolve()
            or ("artifacts" in spec and model.stem not in spec["artifacts"])):
        raise ValueError(f"{relative}: default model is outside its registered family")
    return ROOT / relative


def _check_family(spec: dict[str, Any]) -> None:
    width, height, classes = spec["width"], spec["height"], spec["classes"]
    if not all(type(v) is int and v > 0 for v in (width, height)) or type(classes) is not int:
        raise ValueError("invalid model dimensions or class count")
    if spec["interface"] == "embedding":
        if (width, height, classes) != (128, 256, 0) or spec["outputs"] != {"embedding": [1, 512]}:
            raise ValueError("unexpected OSNet interface")
        return
    if width % 32 or height % 32 or not 0 < classes <= 1000:
        raise ValueError("invalid YOLO26 shape")
    if spec["interface"] == "split":
        anchors = sum((width // stride) * (height // stride) for stride in (8, 16, 32))
        expected = {"boxes": [1, 4, anchors], "scores": [1, classes, anchors]}
    elif spec["interface"] == "e2e":
        if (width, height, classes) != (640, 640, 80):
            raise ValueError("expected YOLO26 COCO640 e2e dimensions and classes")
        expected = {"detections": [1, 300, 6]}
    else:
        raise ValueError("unknown model interface")
    if spec["outputs"] != expected:
        raise ValueError("YOLO26 output dimensions do not match input and class count")
    labels = _inside_project(spec["labels"])
    if _digest(labels, _version(labels)) != spec["labels_sha256"]:
        raise ValueError("class table hash mismatch")
    names = json.loads(labels.read_text(encoding="utf-8"))
    if (not isinstance(names, dict) or set(names) != {str(i) for i in range(classes)}
            or names["0"] != "person" or any(not isinstance(v, str) or not v for v in names.values())):
        raise ValueError("expected contiguous class IDs with person=0")
    validate_config(spec, spec.get("config"))


def list_models(verify: bool = False) -> list[dict[str, Any]]:
    """Return JSON-safe model records. supported reflects the application interface only."""
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if (registry["schema_version"], registry["target"], registry["runtime"]) != (1, "rk3588", "2.5.0"):
        raise ValueError("unexpected model registry schema or RKNN target")
    records = []
    ids = set()
    for family, spec in registry["families"].items():
        error = ""
        try:
            _check_family(spec)
            # These two executables select the template at build time and have no --config.
            if family == "coco" and (spec["config"] != "yolo_run/config/camera_coco640.yaml"
                                     or spec["directory"] != "yolo26s_coco"):
                raise ValueError("COCO config or model directory differs from the dual runner and benchmark")
        except (ValueError, OSError) as exc:
            error = str(exc)
        for model_id, artifact in spec["artifacts"].items():
            if (not re.fullmatch(r"[A-Za-z0-9_-]+", model_id) or model_id in ids
                    or artifact["precision"] not in {"FP16", "INT8", "HYBRID"}
                    or not re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])):
                raise ValueError(f"invalid or duplicate model record: {model_id}")
            ids.add(model_id)
            relative = f"yolo_model_rknn/{spec['directory']}/{model_id}.rknn"
            record = {k: spec[k] for k in ("name", "interface", "width", "height", "classes", "outputs", "details")}
            record.update(id=model_id, path=relative, family=family, config=spec.get("config"),
                          task="reid" if spec["interface"] == "embedding" else "detection",
                          labels=spec.get("labels"), precision=artifact["precision"], sha256=artifact["sha256"],
                          target=registry["target"], runtime=registry["runtime"], expected_bytes=artifact["bytes"],
                          supported=spec["interface"] in {"split", "embedding", "e2e"}, bytes=None, status="invalid")
            try:
                path = _inside_project(relative)
                if error:
                    record["error"] = error
                elif not path.is_file():
                    record["status"] = "missing"
                else:
                    version = _version(path)
                    record["bytes"] = version[2]
                    if version[2] != artifact["bytes"]:
                        record["status"] = "mismatch"
                    elif verify:
                        record["status"] = "verified" if _digest(path, version) == artifact["sha256"] else "mismatch"
                    else:
                        record["status"] = "present"
            except (OSError, ValueError) as exc:
                record["error"] = str(exc)
            records.append(record)
    if not records:
        raise ValueError("empty model registry")
    return records


def validate_probe(spec: dict[str, Any], probe: dict[str, Any]) -> None:
    """Compare the board's queried attributes to the declared logical interface."""
    if (probe["model"] != Path(spec["path"]).name or probe["bytes"] != spec["expected_bytes"]
            or not re.fullmatch(re.escape(spec["runtime"]) + r"(?:\s+\([^()]+\))?", probe["runtime"])):
        raise ValueError("unexpected model file or runtime")
    for tensor in (probe["input"], probe["native_input"], *probe["outputs"]):
        if (not tensor["shape"] or any(type(n) is not int or n <= 0 for n in tensor["shape"])
                or math.prod(tensor["shape"]) != tensor["elements"]):
            raise ValueError("inconsistent tensor shape and element count")
        if tensor["type"] == "INT8":
            if (tensor["quantization"] != "AFFINE" or type(tensor["zp"]) is not int or not -128 <= tensor["zp"] <= 127
                    or not math.isfinite(tensor["scale"]) or tensor["scale"] <= 0):
                raise ValueError("invalid INT8 affine quantization")
        elif tensor["type"] not in {"FP16", "FP32"}:
            raise ValueError(f"unsupported tensor type: {tensor['type']}")
        element_bytes = {"FP16": 2, "FP32": 4, "INT8": 1}[tensor["type"]]
        if tensor["bytes"] != tensor["elements"] * element_bytes or tensor["bytes_with_stride"] < tensor["bytes"]:
            raise ValueError("invalid tensor byte count")
    width, height = spec["width"], spec["height"]
    for tensor in (probe["input"], probe["native_input"]):
        if tensor["format"] != "NHWC" or tensor["shape"] != [1, height, width, 3]:
            raise ValueError("input must be RGB-sized NHWC")
        stride = tensor["width_stride"] or width
        if stride < width or tensor["bytes_with_stride"] < tensor["bytes"] * stride // width:
            raise ValueError("invalid input stride or capacity")
    if sorted(t["shape"] for t in probe["outputs"]) != sorted(spec["outputs"].values()):
        raise ValueError("output shape mismatch")
    if spec["interface"] == "e2e":
        output = probe["outputs"][0]
        if (output["name"], output["type"], output["format"]) != ("output0", "FP16", "UNDEFINED"):
            raise ValueError("expected one integrated output0 FP16 tensor")
    elif spec["interface"] == "split" and any(t["format"] not in {"NCHW", "UNDEFINED"} for t in probe["outputs"]):
        raise ValueError("unexpected split tensor layout")


def probe_models(binary: Path) -> list[dict[str, Any]]:
    """Explicit board-only query. Never invoke CLI tools from an HTTP model-list request."""
    results = []
    with native_lock() as lease:
        for spec in list_models(verify=True):
            if spec["status"] != "verified":
                raise ValueError(f"refusing to load {spec['id']}: {spec['status']}")
            process = subprocess.run([binary.resolve(), "inspect", ROOT / spec["path"]],
                                     timeout=30, stdout=subprocess.PIPE, text=True, check=True, pass_fds=(lease,))
            probe = json.loads(process.stdout)
            try:
                validate_probe(spec, probe)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{spec['id']}: {exc}") from exc
            results.append({**probe, "sha256": spec["sha256"], "supported": spec["supported"]})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Check declared layout, labels, files and size")
    sub.add_parser("verify", help="Also compute and compare weight SHA256 digests")
    probe = sub.add_parser("probe", help="Verify and query actual RKNN tensor metadata on the board")
    probe.add_argument("--binary", type=Path, default=ROOT / "yolo_run/build-rk3588/edge_model_probe")
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            results = probe_models(args.binary)
        else:
            results = list_models(verify=args.command == "verify")
        print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
        return int(any(r.get("status", "verified") not in {"present", "verified"} for r in results))
    except (KeyError, OSError, TypeError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
