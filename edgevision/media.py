"""Register images and prepare short, local MJPEG clips for the board."""

from __future__ import annotations

import argparse
import json
import math
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from threading import Event
from uuid import uuid4

from . import ROOT
from .models import sha256_file

MEDIA = ROOT / "media"
MAX_UPLOAD = 64 * 1024**2
MAX_STORAGE = 2 * 1024**3
FORMATS = {".mov": "mov", ".mp4": "mov", ".avi": "avi", ".mkv": "matroska", ".webm": "matroska"}
PICTURES = {".jpg", ".jpeg", ".png"}
REVIEW_FORMATS = {**FORMATS, ".m4v": "mov", ".ts": "mpegts", ".mpg": "mpeg", ".mpeg": "mpeg",
                  **dict.fromkeys((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"), "image2")}
KEY = re.compile(r"[a-f0-9]{16}")
PTS = re.compile(r"\bn:\s*([0-9]+)\s+pts:\s*(-?\d+)\s+pts_time:\s*([-+.\deE]+)")


def _check_stop(stop: Event | None) -> None:
    if stop is not None and stop.is_set():
        raise InterruptedError("服务正在关闭，已中止媒体处理")


def _stored_bytes(directory: Path, pattern: str, stop: Event | None) -> int:
    total = 0
    for path in directory.glob(pattern):
        _check_stop(stop)
        if path.is_file():
            total += path.stat().st_size
    return total


def library(directory: Path = MEDIA, *, stop: Event | None = None) -> list[dict]:
    entries = []
    for item in directory.glob("*/clip.json"):
        _check_stop(stop)
        if not KEY.fullmatch(item.parent.name) or item.is_symlink() or item.parent.is_symlink():
            continue
        try:
            if item.stat().st_size > 4096:
                continue
            clip = json.loads(item.read_text(encoding="utf-8"))
            if isinstance(clip, dict) and clip.get("id") == item.parent.name:
                entries.append(clip)
        except (OSError, ValueError):
            continue
    return sorted(entries, key=lambda row: str(row.get("name", "")))


def sources(keys: list[str], directory: Path = MEDIA, *, count: int = 2, stop: Event | None = None,
            scenario: str | None = None) -> list[str]:
    """Resolve opaque clip IDs to known paths. Never trust a filename from a client."""
    if not isinstance(keys, list):
        raise ValueError("需要素材编号列表")
    if scenario == "multi-video":
        if not 1 <= len(keys) <= 4:
            raise ValueError("多路视频需要 1 至 4 份文件素材")
    elif scenario == "dual-replay":
        count = 2
    elif scenario in {"single-replay", "image", "video", "model-bench"}:
        count = 1
    elif scenario is not None:
        raise ValueError("此场景不能自选素材")
    if scenario != "multi-video" and (count not in (1, 2) or len(keys) != count):
        raise ValueError(f"请选择 {count} 份素材")
    allowed = {item["id"]: item for item in library(directory, stop=stop)}
    paths = []
    for key in keys:
        if not isinstance(key, str) or key not in allowed:
            raise ValueError("未登记的媒体编号")
        folder = directory / key
        clip = allowed[key]
        if scenario in {"image", "model-bench"}:
            if clip.get("kind") != "image" or clip.get("suffix") not in PICTURES:
                raise ValueError("需要已导入的图片")
            item = folder / ("source" + clip["suffix"])
        elif scenario in {"video", "multi-video"}:
            if not clip.get("avi"):
                raise ValueError("请导入时勾选生成文件视频")
            item = folder / "clip.avi"
        else:
            item = folder / "manifest.jsonl"
        if item.is_symlink() or folder.is_symlink() or not item.is_file():
            raise ValueError("回放清单或文件不可用")
        paths.append(str(item.resolve()))
    return paths


def _ffmpeg(args: list[str], seconds: float, *, stop: Event | None = None) -> str:
    """Drain the encoder's status pipe with both a byte limit and a wall deadline."""
    _check_stop(stop)
    end = time.monotonic() + seconds

    def remaining() -> float:
        _check_stop(stop)
        wait = end - time.monotonic()
        if wait <= 0:
            raise subprocess.TimeoutExpired("ffmpeg", seconds)
        return min(wait, .2) if stop is not None else wait

    output = bytearray()
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, bufsize=0) as process:
        assert process.stderr
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stderr, selectors.EVENT_READ)
                while True:
                    if not selector.select(remaining()):
                        continue
                    block = process.stderr.read(64 * 1024)
                    if not block:
                        break
                    output.extend(block)
                    if len(output) > (12 << 20):
                        raise ValueError("视频的解码诊断超出上限")
            # Closing stderr and exiting need not happen at the same time.
            while process.poll() is None:
                wait = remaining()
                try:
                    process.wait(timeout=wait)
                except subprocess.TimeoutExpired:
                    continue
            _check_stop(stop)
            if process.returncode:
                raise ValueError("视频解码失败，请检查容器、画面尺寸和编码")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    return output.decode(errors="replace")


def _decode(source: Path, target: Path, frame_limit: int, *, review: bool = False,
            stop: Event | None = None) -> dict:
    suffix = source.suffix.lower()
    fmt = (REVIEW_FORMATS if review else FORMATS).get(suffix)
    if not fmt or not source.is_file():
        raise ValueError("文件不存在或容器不受支持")
    # Select an explicit demuxer. Imports do not follow playlists or network URLs.
    args = ["/usr/bin/ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info",
            "-xerror", "-threads", "2", "-filter_threads", "1", "-max_pixels", "16777216",
            "-protocol_whitelist", "file", "-f", fmt]
    if fmt == "mov":
        args += ["-enable_drefs", "0", "-use_absolute_path", "0"]
    if fmt == "image2":
        args += ["-pattern_type", "none"]
    # A review retains the file's own aspect ratio. An MPP replay needs an 800x600
    # canvas with even offsets, recorded exactly so scoring can remove its padding.
    scale = "scale='min(1280,iw)':'min(720,ih)'" if review else "scale=800:600"
    scale += ":force_original_aspect_ratio=decrease:force_divisible_by=2"
    filters = ["showinfo@source=checksum=0", scale, "showinfo@scaled=checksum=0"]
    if not review:
        filters += ["pad=800:600:trunc((ow-iw)/4)*2:trunc((oh-ih)/4)*2"]
    filters += ["settb=1/30", "setpts=N"]
    args += ["-i", str(source.resolve()), "-map", "0:v:0", "-an", "-sn", "-dn",
             "-vf", ",".join(filters), "-enc_time_base", "1/30", "-fps_mode", "passthrough",
             "-frames:v", str(frame_limit), "-threads", "1", "-q:v", "3", "-pix_fmt", "yuvj420p",
             "-start_number", "0", str(target / "%d.jpg")]
    log = _ffmpeg(args, max(60, frame_limit * .25), stop=stop)
    sizes: dict[str, tuple[int, int]] = {}
    stamps: dict[int, float] = {}
    for line in log.splitlines():
        _check_stop(stop)
        tag = re.match(r"^\[showinfo@(source|scaled) @ [^]]+\] n:\s*(\d+)\s", line)
        if not tag:
            continue
        size = re.search(r"\bs:(\d+)x(\d+)\b", line)
        if not size:
            raise ValueError("无法读取解码画面的尺寸")
        wh = int(size[1]), int(size[2])
        if sizes.setdefault(tag[1], wh) != wh:
            raise ValueError("不支持中途改变分辨率的视频")
        if tag[1] == "source" and (found := PTS.search(line)):
            i = int(found[1])
            if i in stamps:
                raise ValueError("视频源中存在重复的帧序号")
            stamps[i] = float(found[3]) * 1000
    count = sum(1 for _ in target.glob("*.jpg"))
    if not 1 <= count <= frame_limit or len(sizes) != 2:
        raise ValueError("未读取到有效画面")
    total = 0
    for i in range(count):
        _check_stop(stop)
        size = (target / f"{i}.jpg").stat().st_size
        if not 4 <= size <= (2 << 20 if review else 960000):
            raise ValueError("JPEG 超出画面容量")
        total += size
    return {"stamps": stamps, "count": count, "bytes": total, **sizes}


def _encode(video: Path, target: Path, frame_limit: int, offset_ms: float,
            fixed_fps: float | None, *, stop: Event | None = None) -> tuple[int, float, float]:
    identity = video.stat()
    if not video.is_file():
        raise ValueError("只能导入本地视频文件")
    digest = sha256_file(video, stop=stop)
    result = _decode(video, target, frame_limit, stop=stop)
    _check_stop(stop)
    checked = video.stat()
    if (identity.st_ino, identity.st_ctime_ns) != (checked.st_ino, checked.st_ctime_ns):
        raise ValueError("导入时源文件发生变化")
    stamps, count = result["stamps"], result["count"]
    if count < 2 or (not fixed_fps and any(i not in stamps for i in range(count))):
        raise ValueError("至少需要两帧和有效的 PTS，缺少 PTS 可显式指定定速回放")
    times = [(1000*i/fixed_fps if fixed_fps else stamps[i]-stamps[0])+offset_ms for i in range(count)]
    if any(not math.isfinite(t) or (i > 0 and t <= times[i-1]) for i, t in enumerate(times)):
        raise ValueError("原视频 PTS 非严格递增，请检查源文件或显式指定定速回放帧率")
    duration = times[-1]-times[0]
    fps = (count-1)*1000/duration
    w, h = result["scaled"]
    with (target / "manifest.jsonl").open("x", encoding="utf-8") as stream:
        print(json.dumps({"type": "mjpeg_fixture", "width": 800, "height": 600,
                          "negotiated_fps": fps, "max_packet_bytes": 960000,
                          "source_sha256": digest, "original_width": result["source"][0],
                          "original_height": result["source"][1],
                          "content_xywh": [(800-w)//4*2, (600-h)//4*2, w, h],
                          "resize": "letterbox_800x600", "offset_ms": offset_ms,
                          "timeline": "fixed" if fixed_fps else "pts"}), file=stream)
        for i, t in enumerate(times):
            _check_stop(stop)
            # Bind the importer output before exposing the clip to experiments.
            image = target / f"{i}.jpg"
            print(json.dumps({"file": image.name, "sequence": i, "timestamp_ms": t,
                              "sha256": sha256_file(image, stop=stop)}), file=stream)
    return count, fps, duration


def _picture(source: Path, output: Path, stop: Event | None) -> dict:
    suffix = source.suffix.lower()
    if not source.is_file() or source.stat().st_size > MAX_UPLOAD:
        raise ValueError("图片大小上限 64 MiB")
    target = output / ("source" + suffix)
    shutil.copyfile(source, target)
    with target.open("rb") as f:
        magic = b"\x89PNG\r\n\x1a\n" if suffix == ".png" else b"\xff\xd8\xff"
        if not f.read(8).startswith(magic):
            raise ValueError("图片名称与格式不符")
    # Verify decode and dimensions, keeping the original bytes for inference.
    probe = _decode(target, output.parent, 2, review=True, stop=stop)
    if probe["count"] != 1:
        raise ValueError("请选择一张静态图片")
    return {"kind": "image", "suffix": suffix, "dimensions": list(probe["source"]),
            "count": 1, "sha256": sha256_file(target, stop=stop)}


def _pack_avi(output: Path, fps: float, count: int, stop: Event | None) -> None:
    # File backends receive our own fixed-rate AVI. The uploaded container never
    # reaches VideoCapture and the replay's per-frame timestamps remain intact.
    if not 1 <= fps <= 120:
        raise ValueError("文件视频的帧率限 1..120，请指定导入帧率")
    _ffmpeg(["/usr/bin/ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-protocol_whitelist",
             "file", "-f", "image2", "-framerate", f"{fps:.8f}", "-start_number", "0",
             "-i", str(output / "%d.jpg"), "-frames:v", str(count), "-c:v", "copy", "-f", "avi",
             str(output / "clip.avi")], max(30, count * .05), stop=stop)


def prepare(video: Path, name: str, frame_limit: int = 300, offset_ms: float = 0,
            directory: Path = MEDIA, fixed_fps: float | None = None, *, stop: Event | None = None,
            avi: bool = False) -> dict:
    _check_stop(stop)
    if not 2 <= frame_limit <= 3600 or not 0 <= offset_ms <= 86400000:
        raise ValueError("帧数限制 2..3600，起始偏移 0..86400000 ms")
    if fixed_fps is not None and not 1 <= fixed_fps <= 120:
        raise ValueError("定速回放帧率限 1..120")
    picture = video.suffix.lower() in PICTURES
    if picture and (fixed_fps is not None or offset_ms or avi):
        raise ValueError("图片不支持视频参数")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    expected = MAX_UPLOAD if picture else 960000 * frame_limit * (2 if avi else 1)
    if shutil.disk_usage(directory).free < (512 << 20) + expected:
        raise ValueError("可用空间不足，请缩短输入")
    used = _stored_bytes(directory, "*/*", stop)
    if used >= MAX_STORAGE:
        raise ValueError("本地回放库容量不足")
    key = uuid4().hex[:16]
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        output = Path(temporary) / "frames"
        output.mkdir(mode=0o700)
        info = {"id": key, "name": Path(name).name[:100]}
        if picture:
            info.update(_picture(video, output, stop))
        else:
            count, fps, duration = _encode(video, output, frame_limit, offset_ms, fixed_fps, stop=stop)
            if avi:
                _pack_avi(output, fps, count, stop)
            info.update(kind="replay", count=count, fps=fps, duration_ms=duration, avi=avi,
                        offset_ms=offset_ms, limit=frame_limit, timeline="fixed" if fixed_fps else "pts")
        (output / "clip.json").write_text(json.dumps(info, ensure_ascii=False) + "\n", encoding="utf-8")
        if used + _stored_bytes(output, "*", stop) > MAX_STORAGE:
            raise ValueError("导入将超过回放库 2 GiB 上限")
        _check_stop(stop)
        output.rename(directory / key)
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    review = sub.add_parser("review", help="index originals after an image/video experiment completes")
    review.add_argument("run_id")
    review.add_argument("--runs", type=Path, default=ROOT / "runs")
    add = sub.add_parser("import")
    add.add_argument("file", type=Path)
    add.add_argument("--frames", type=int, default=300)
    add.add_argument("--offset-ms", type=float, default=0)
    add.add_argument("--fps", type=float, help="use a fixed-rate timeline instead of original PTS")
    add.add_argument("--avi", action="store_true", help="also package the 800x600 JPEGs as a fixed-rate file")
    args = parser.parse_args()
    try:
        if args.action == "review":
            from .experiment_reports import report
            from .review import prepare_review
            result = prepare_review(report(args.run_id, args.runs))
        elif args.action == "list":
            result = library()
        else:
            result = prepare(args.file, args.file.name, args.frames, args.offset_ms, fixed_fps=args.fps, avi=args.avi)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        print(f"media: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
