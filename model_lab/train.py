"""Conversion host only. Training from local data, with no board SDK imports."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean
from typing import Any, Sequence

from edgevision.models import sha256_file
from .common import environment, input_rgb, local_osnet, local_yolo, profile, write_json

MEAN = (.485, .456, .406)
STD = (.229, .224, .225)


@dataclass(frozen=True)
class Crop:
    path: Path
    identity: str
    camera: int
    sha256: str = ""


def _queries(splits: dict[str, list[Crop]]) -> tuple[list[Crop], int, int]:
    """Exclude queries whose cross-camera gallery has only positives or only negatives."""
    gallery = splits["gallery"]
    identities = Counter(r.identity for r in gallery)
    cameras = Counter(r.camera for r in gallery)
    groups = Counter((r.identity, r.camera) for r in gallery)
    usable = []
    no_positive = no_negative = 0
    for q in splits["query"]:
        positives = identities[q.identity] - groups[q.identity, q.camera]
        if not positives:
            no_positive += 1
        elif positives == len(gallery) - cameras[q.camera]:
            no_negative += 1
        else:
            usable.append(q)
    return usable, no_positive, no_negative


def read_crops(path: Path) -> dict[str, list[Crop]]:
    """Verify local ReID splits before initializing a training framework."""
    splits: dict[str, list[Crop]] = {"train": [], "query": [], "gallery": []}
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line, item in enumerate(stream, 1):
            row = json.loads(item)
            split, identity, camera = row["split"], row["identity"], row["camera_id"]
            if (split not in splits or type(camera) is not int or camera < 0
                    or type(identity) not in (str, int) or not str(identity).strip()):
                raise ValueError(f"{path.name}:{line}: invalid crop metadata")
            image = (path.parent / row["image"]).resolve()
            digest = sha256_file(image)
            if digest in seen:
                raise ValueError(f"{path.name}:{line}: duplicate crop content")
            seen.add(digest)
            splits[split].append(Crop(image, str(identity), camera, digest))
    train = {r.identity for r in splits["train"]}
    validation = {r.identity for r in splits["query"] + splits["gallery"]}
    if train & validation or len(train) < 2 or not all(splits.values()):
        raise ValueError("need >=2 training IDs and nonempty, identity-disjoint query/gallery validation")
    if not _queries(splits)[0]:
        raise ValueError("need a validation query with both cross-camera positives and negatives")
    return splits


def retrieval(query: Crop, gallery: list[Crop], scores: Sequence[float]) -> tuple[int, float] | None:
    """One query's rank-1 hit and non-interpolated AP, excluding its own camera."""
    if len(scores) != len(gallery) or any(not math.isfinite(score) for score in scores):
        raise ValueError("invalid similarity vector")
    ranked = sorted((i for i, r in enumerate(gallery) if r.camera != query.camera), key=lambda i: -scores[i])
    matches = [k for k, i in enumerate(ranked, 1) if gallery[i].identity == query.identity]
    if not matches or len(matches) == len(ranked):
        return None
    return int(matches[0] == 1), fmean(correct / rank for correct, rank in enumerate(matches, 1))


def _osnet(args: argparse.Namespace, spec: dict[str, Any]) -> dict[str, Any]:
    splits = read_crops(args.data)
    import torch

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    train = splits["train"]
    queries, no_positive, no_negative = _queries(splits)
    split_summary = {name: {"count": len(rows),
                            "content_sha256": hashlib.sha256("".join(r.sha256 for r in rows).encode()).hexdigest()}
                     for name, rows in splits.items()}
    labels = {name: index for index, name in enumerate(sorted({r.identity for r in train}))}
    model = local_osnet(args.initial, len(labels)).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    mean = torch.tensor(MEAN).reshape(3, 1, 1)
    std = torch.tensor(STD).reshape(3, 1, 1)

    def tensor(crop: Crop) -> Any:
        rgb = torch.from_numpy(input_rgb(crop.path, spec)).permute(2, 0, 1)
        return (rgb.float() / 255 - mean) / std

    def features(records: list[Crop]) -> Any:
        pieces = []
        for start in range(0, len(records), args.batch):
            batch = torch.stack([tensor(r) for r in records[start:start + args.batch]])
            pieces.append(model(batch.to(args.device)).cpu())
        values = torch.cat(pieces)
        if not torch.isfinite(values).all() or (values.norm(dim=1) <= 0).any():
            raise ValueError("invalid validation embedding")
        return torch.nn.functional.normalize(values, dim=1)

    best, best_epoch, history = -1., None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        loss_total = 0.
        start = 0
        while start < len(train):
            # Merge a final singleton into this batch for OSNet's BatchNorm1d.
            end = min(start + args.batch, len(train))
            if len(train) - end == 1:
                end += 1
            rows = train[start:end]
            start = end
            x = torch.stack([tensor(r) for r in rows]).to(args.device)
            y = torch.tensor([labels[r.identity] for r in rows], device=args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach()) * len(rows)
        model.eval()
        with torch.no_grad():
            gallery = features(splits["gallery"])
            results = [retrieval(query, splits["gallery"], (gallery @ vector).tolist())
                       for query, vector in zip(queries, features(queries))]
        valid = [r for r in results if r is not None]
        if len(valid) != len(queries):
            raise ValueError("invalid cross-camera gallery for a selected validation query")
        score = fmean(ap for _, ap in valid)
        history.append({"epoch": epoch, "loss": loss_total / len(train), "map": score,
                        "rank1": fmean(hit for hit, _ in valid), "queries": len(valid),
                        "skipped_queries": no_positive + no_negative,
                        "queries_without_positive": no_positive, "queries_without_negative": no_negative})
        if score > best:
            best, best_epoch = score, epoch
            candidate = args.out / "candidate.pth"
            torch.save({"state_dict": model.state_dict(), "epoch": epoch}, candidate)
            candidate.replace(args.out / "best.pth")
    return {"history": history, "best_epoch": best_epoch, "learning_rate": args.lr,
            "splits": split_summary, "best_sha256": sha256_file(args.out / "best.pth")}


def _resolve_yolo_sources(data: dict[str, Any], manifest: Path) -> dict[str, Any]:
    """Resolve local split entries once, without traversing their image and label trees."""
    if not isinstance(data, dict) or "download" in data:
        raise ValueError("expected a local YOLO data mapping without a download directive")
    resolved = dict(data)
    if "validation" in resolved:
        if "val" in resolved:
            raise ValueError("specify only one of val and validation")
        resolved["val"] = resolved.pop("validation")

    def local(base: Path, value: Any, field: str) -> Path:
        if not isinstance(value, str) or not value.strip() or "://" in value:
            raise ValueError(f"expected a nonempty local YOLO path in {field}")
        return (base / value).resolve()

    root = local(manifest.resolve().parent, data.get("path", "."), "path")
    if not root.is_dir():
        raise ValueError(f"missing YOLO dataset root: {root}")
    resolved["path"] = str(root)
    seen: dict[tuple[int, int], str] = {}
    for split in ("train", "val"):
        entries = resolved.get(split)
        items = entries if isinstance(entries, list) else [entries]
        if not items:
            raise ValueError(f"empty YOLO split: {split}")
        paths = []
        for index, item in enumerate(items):
            field = f"{split}[{index}]"
            path = local(root, item, field)
            if not (path.is_dir() or path.is_file()):
                raise ValueError(f"{field}: missing YOLO directory or file: {path}")
            info = path.stat()
            key = info.st_dev, info.st_ino
            if key in seen:
                raise ValueError(f"duplicate YOLO source in {seen[key]} and {field}: {path}")
            seen[key] = field
            paths.append(str(path))
        resolved[split] = paths if isinstance(entries, list) else paths[0]
    return resolved


def _yolo(args: argparse.Namespace, spec: dict[str, Any]) -> dict[str, Any]:
    import yaml

    data = _resolve_yolo_sources(yaml.safe_load(args.data.read_text(encoding="utf-8")), args.data)
    names = data["names"]
    if isinstance(names, dict):
        ordered = sorted((int(i), name) for i, name in names.items())
        if [i for i, _ in ordered] != list(range(len(ordered))):
            raise ValueError("class IDs must be contiguous starting at zero")
        names = [name for _, name in ordered]
    if names != spec["classes"]:
        raise ValueError("expected local YOLO data with the exact profile class order")
    if args.initial is None:
        raise ValueError("YOLO requires --initial with a local architecture YAML or .pt checkpoint")
    # Hand the trainer exactly the paths checked above, independent of its
    # dataset-directory defaults or the caller's working directory.
    resolved = args.out / "data.resolved.yaml"
    with resolved.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(data, stream, allow_unicode=True, sort_keys=False)
    resolved_digest = sha256_file(resolved)
    model = local_yolo(args.initial)
    model.train(data=str(resolved.resolve()), epochs=args.epochs, batch=args.batch, workers=0,
                device=args.device, seed=args.seed, imgsz=max(spec["width"], spec["height"]),
                project=str(args.out.resolve()), name="training", amp=False, plots=False,
                pretrained=args.initial.suffix.lower() == ".pt")
    return {"best_sha256": sha256_file(Path(model.trainer.best)), "training_size": max(spec["width"], spec["height"]),
            "resolved_data_sha256": resolved_digest}


def train(args: argparse.Namespace) -> None:
    if args.batch < 2 or args.epochs < 1 or not 0 <= args.seed < 2**32 or not 0 < args.lr <= 1:
        raise ValueError("invalid epochs, batch size (minimum 2), seed or OSNet learning rate")
    spec = profile(args.family)
    report = {"spec": spec, "batch": args.batch, "epochs": args.epochs, "seed": args.seed,
              "device": args.device, "environment": environment(), "data_manifest_sha256": sha256_file(args.data),
              "initial_sha256": sha256_file(args.initial) if args.initial else None}
    args.out.mkdir(parents=True, exist_ok=False)
    results = _osnet(args, spec) if args.family == "osnet" else _yolo(args, spec)
    write_json(args.out / "training.json", {**report, **results})
