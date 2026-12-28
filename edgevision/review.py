"""Prepare a file experiment for frame-accurate inspection, outside its measurement window."""
from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path
from threading import Event

from .measurements import read_object, rows
from .media import _check_stop, _decode, _stored_bytes
from .models import sha256_file

MAX_FRAMES = 1800
MAX_BYTES = 2 << 30


def _validate_log(events: Path, count: int, *, stop: Event | None = None) -> tuple[int, int]:
    dimensions = None
    seen = 0
    last = -1.0
    ended = False
    for row in rows(events):
        _check_stop(stop)
        if ended:
            raise ValueError("实验汇总后出现多余记录")
        if row.get("type") == "summary":
            ended = True
            if row.get("frame_count") != seen or row.get("status", "completed") != "completed":
                raise ValueError("文件实验未完整结束")
            continue
        if row.get("type") != "frame" or row.get("frame_index") != seen:
            raise ValueError("文件帧号不连续")
        ts = row.get("timestamp_ms")
        if type(ts) not in (int, float) or not math.isfinite(ts) or ts < 0 or ts <= last:
            raise ValueError("帧记录时间戳无效")
        wh = row.get("width"), row.get("height")
        if any(type(v) is not int or not 1 <= v <= 16384 for v in wh):
            raise ValueError("图像尺寸无效")
        if dimensions and wh != dimensions:
            raise ValueError("不支持中途改变分辨率的文件")
        dimensions, last = wh, ts
        seen += 1
    if not ended or not dimensions or seen != count:
        raise ValueError("文件实验的帧数不一致")
    return dimensions


def prepare_review(record: dict, roots: tuple[Path, ...] | None = None, *, stop: Event | None = None) -> dict:
    """Use only the run's own verified input. Never replace native output or another review."""
    _check_stop(stop)
    if (record.get("origin") != "native" or record.get("status") != "completed"
            or record.get("kind") not in {"video", "image"} or len(record.get("inputs", ())) != 1):
        raise ValueError("请选择已完成的图片或文件视频实验")
    run = Path(record["directory"]).resolve(strict=True)
    output = run / "output"
    events = output / "events.jsonl"
    summary_path = output / "summary.json"
    if any(p.is_symlink() for p in (output, events, summary_path)) or not events.is_file():
        raise ValueError("缺失原生帧记录或记录路径无效")
    summary = read_object(summary_path)
    count = summary.get("frame_count")
    if type(count) is not int or not 1 <= count <= MAX_FRAMES:
        raise ValueError(f"文件逐帧复核最多 {MAX_FRAMES} 帧，较长素材请先分段")
    source = Path(record["inputs"][0]).resolve(strict=True)
    if roots is not None and not any(source.is_relative_to(root.resolve()) for root in roots):
        raise PermissionError("原文件位于未授权目录，请在板端使用 media review 或配置 --source-root")
    if not source.is_file() or source.stat().st_size > (2 << 30):
        raise ValueError("原文件应为 2 GiB 以内的本地图片或视频")
    expected = record["fingerprint"]["inputs"][0]["sha256"]
    if sha256_file(source, stop=stop) != expected:
        raise ValueError("原文件与本次实验的输入摘要不符")
    digest = sha256_file(events, stop=stop)
    if digest != record.get("prediction_sha256", {}).get("events.jsonl", digest):
        raise ValueError("原生帧记录已被修改")
    dimensions = _validate_log(events, count, stop=stop)
    review = run / "review"
    if review.exists() or review.is_symlink():
        raise ValueError("此实验已有复核目录，请直接打开回放")
    if shutil.disk_usage(run).free < (512 << 20) + (2 << 20) * (count+1):
        raise ValueError("磁盘空间不足，请先缩短素材")
    used = _stored_bytes(run.parent, "*/review/*.jpg", stop)
    if used >= MAX_BYTES:
        raise ValueError("复核缓存容量不足")
    with tempfile.TemporaryDirectory(dir=run) as folder:
        path = Path(folder) / "review"
        path.mkdir(mode=0o700)
        # Ask for an extra frame. A decoder disagreeing about EOF invalidates alignment.
        result = _decode(source, path, count+1, review=True, stop=stop)
        _check_stop(stop)
        if result["count"] != count or result["source"] != dimensions:
            raise ValueError("解码帧数或分辨率与原生记录不一致，无法对齐")
        if used + result["bytes"] > MAX_BYTES:
            raise ValueError("复核缓存将超过 2 GiB 上限")
        if sha256_file(source, stop=stop) != expected or sha256_file(events, stop=stop) != digest:
            raise ValueError("复核期间文件发生变化")
        index = path / "frames.sha256"
        with index.open("xb") as stream:
            for i in range(count):
                stream.write(bytes.fromhex(sha256_file(path / f"{i}.jpg", stop=stop)))
        data = {"run_id": record["run_id"], "frames": count, "bytes": result["bytes"],
                "jpeg_sequence_sha256": sha256_file(index, stop=stop),
                "source_sha256": expected, "events_sha256": digest,
                "dimensions": list(dimensions), "jpeg_dimensions": list(result["scaled"])}
        (path / "index.json").write_text(json.dumps(data)+"\n", encoding="utf-8")
        _check_stop(stop)
        path.rename(review)
        return data
