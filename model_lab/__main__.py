"""Linux model-development host tools. Use edgevision.models for board queries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .common import check_onnx, profile
from .convert import convert
from .export import export
from .train import train


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m model_lab", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    training = sub.add_parser("train", help="train or fine-tune from trusted local data")
    training.add_argument("--data", type=Path, required=True, help="YOLO YAML or OSNet crop JSONL")
    training.add_argument("--initial", type=Path, help="local YOLO26 YAML/.pt or OSNet state_dict")
    training.add_argument("--device", default="cpu")
    training.add_argument("--epochs", type=int, default=5)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--batch", type=int, default=8)
    training.add_argument("--osnet-lr", dest="lr", type=float, default=.0003)
    exporting = sub.add_parser("export", help="export and check ONNX with actual images")
    exporting.add_argument("--weights", required=True, type=Path)
    checking = sub.add_parser("check", help="validate ONNX structure only")
    checking.add_argument("--onnx", required=True, type=Path)
    conversion = sub.add_parser("convert", help="compile an export directory for RK3588")
    conversion.add_argument("--source", required=True, type=Path)
    conversion.add_argument("--precision", required=True, choices=["fp16", "int8", "auto-hybrid"])
    conversion.add_argument("--calibration", type=Path, help="one local image path per line (quantized builds)")
    conversion.add_argument("--algorithm", choices=["normal", "mmse", "kl_divergence"], default="normal")
    for command in (training, exporting, checking):
        command.add_argument("--family", required=True, choices=["traffic", "coco", "osnet"])
    for command in (training, exporting, conversion):
        command.add_argument("--out", type=Path, required=True, help="new directory")
    for command in (exporting, conversion):
        command.add_argument("--samples", type=Path, required=True, help="one validation image path per line")
    args = parser.parse_args(argv)
    try:
        if args.action == "check":
            print(json.dumps(check_onnx(args.onnx, profile(args.family))))
        else:
            {"train": train, "export": export, "convert": convert}[args.action](args)
        return 0
    except (AssertionError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"model_lab {args.action}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
