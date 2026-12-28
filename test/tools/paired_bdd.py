"""Bind BDD MOT person labels to two replays of one fixed-rate media import."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import struct
import sys

from edgevision.measurements import parse_object, read_object
from edgevision.models import sha256_file
from edgevision.quality_io import Box, Object, Truth, load_truth, replay_hashes


def _baseline_jpeg(data: bytes) -> bool:
    """Check SOI, baseline 800x600 SOF, start of scan and EOI, without decoding."""
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        return False
    pos, end, baseline = 2, len(data) - 2, False
    while pos < end and data[pos] == 0xff:
        while pos < end and data[pos] == 0xff:
            pos += 1
        if pos + 3 > end:
            return False
        marker, length = struct.unpack_from(">BH", data, pos)
        pos += 1
        if length < 2 or pos + length > end:
            return False
        if marker == 0xc0:
            if baseline or length < 8:
                return False
            depth, height, width, channels = struct.unpack_from(">BHHB", data, pos + 2)
            if ((depth, width, height) != (8, 800, 600) or channels not in (1, 3)
                    or length != 8 + 3 * channels):
                return False
            baseline = True
        elif 0xc0 < marker <= 0xcf and marker != 0xc4:
            return False
        elif marker == 0xda:
            return (baseline and length >= 8 and data[pos + 2] in (1, 3)
                    and length == 6 + 2 * data[pos + 2] and pos + length < end)
        pos += length
    return False


def _number(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite timestamp or frame rate")
    return float(value)


def _verify_replay(manifest: Path, truth: Truth, fps: float) -> tuple[dict, list[float]]:
    """Validate every source index, including the unannotated end of the video."""
    width, height = truth.sizes[0]
    count = truth.decoded_frames
    if count is None or count <= 0:
        raise ValueError("missing decoded BDD frame count")
    # Same letterbox as media._decode: fit inside 800x600, even dimensions
    # and even top/left offsets. 1280x720 yields [0,74,800,450].
    w = min(800, (600 * width + height // 2) // height) & ~1
    h = min(600, (800 * height + width // 2) // width) & ~1
    content = [(800 - w) // 4 * 2, (600 - h) // 4 * 2, w, h]
    expected = {"type": "mjpeg_fixture", "width": 800, "height": 600,
                "original_width": width, "original_height": height, "resize": "letterbox_800x600",
                "content_xywh": content, "timeline": "fixed", "source_sha256": truth.source_sha256[0]}
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError("expected a media import manifest")
    initial = sha256_file(manifest)
    ordered = hashlib.sha256()
    timestamps = []
    with manifest.open("rb") as stream:
        header = parse_object(stream.readline(65537), "replay header")
        if (not w or not h or any(header.get(k) != v for k, v in expected.items())
                or any(type(header[k]) is not int for k in ("width", "height", "original_width", "original_height"))
                or any(type(n) is not int for n in header["content_xywh"])
                or not math.isclose(_number(header.get("negotiated_fps")), fps, rel_tol=1e-9)):
            raise ValueError("replay source, geometry or fixed frame rate differs from BDD")
        offset = _number(header.get("offset_ms"))
        if not 0 <= offset <= 86400000:
            raise ValueError("invalid media import offset")
        for i, raw in enumerate(iter(lambda: stream.readline(65537), b"")):
            row = parse_object(raw, f"replay line {i + 2}")
            stamp = _number(row.get("timestamp_ms"))
            if (i >= count or type(row.get("sequence")) is not int or row["sequence"] != i
                    or row.get("file") != f"{i}.jpg"
                    or abs(stamp - (1000 * i / fps + offset)) > 1e-6):
                raise ValueError(f"expected contiguous fixed-rate media import at source frame {i}")
            image = manifest.parent / row["file"]
            if image.is_symlink() or not image.is_file() or not 4 <= image.stat().st_size <= 960000:
                raise ValueError(f"missing or oversized JPEG at source frame {i}")
            data = image.read_bytes()
            if not _baseline_jpeg(data):
                raise ValueError(f"expected baseline 800x600 JPEG at source frame {i}")
            digest = hashlib.sha256(data)
            if "sha256" in row and row["sha256"] != digest.hexdigest():
                raise ValueError(f"JPEG SHA-256 mismatch at source frame {i}")
            ordered.update(digest.digest())
            timestamps.append(stamp)
    if len(timestamps) != count:
        raise ValueError("the replay must cover the entire decoded BDD video")
    # Re-read with the experiment verifier. Bind exactly the JPEGs whose
    # dimensions were checked, even if files changed during preparation.
    if replay_hashes(manifest) != (initial, ordered.hexdigest()):
        raise ValueError("replay manifest or JPEGs changed during verification")
    source = {"width": width, "height": height, "source_sha256": truth.source_sha256[0],
              "manifest_sha256": initial, "jpeg_sequence_sha256": ordered.hexdigest()}
    return source, timestamps


def _overlap(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _horizontal_order(a: Box, b: Box) -> float:
    return (a[0] + a[2]) - (b[0] + b[2])


def _paired_labels(truth: Truth, timestamps: list[float]) -> tuple[list[dict], list[dict]]:
    """Choose all links from GT only. Gaps count missing annotations, not video frames."""
    frames, links = [], []
    previous: dict[str, Object] = {}
    last_seen: dict[str, int] = {}
    previous_seq = -1

    def link(group: str, start: int, left: str, end: int, right: str) -> None:
        links.append({"class_id": 0, "group": group, "a": [0, start, left], "b": [1, end, right]})

    for key in sorted(truth.frames):
        seq = key[1]
        people: dict[str, Object] = {}
        objects = []
        for item in truth.frames[key]:
            if item.cls != 0:
                continue
            identity = item.identity
            if identity is None or identity in people or type(item.occluded) is not bool:
                raise ValueError(f"expected distinct person IDs and BDD Occluded flags at frame {seq}")
            people[identity] = item
            objects.append({"class_id": 0, "bbox": item.box, "id": identity, "occluded": item.occluded})
            link("occluded-same" if item.occluded else "clear-same", seq, identity, seq, identity)
            if identity in last_seen and identity not in previous:
                link("reappeared-same", last_seen[identity], identity, seq, identity)
            last_seen[identity] = seq
        for item in truth.ignored[key]:
            if item.cls == 0 or item.category == "other person":
                objects.append({"class_id": 0, "bbox": item.box, "ignore": True})
        for camera in (0, 1):
            frames.append({"camera_id": camera, "source_sequence": seq, "timestamp_ms": timestamps[seq],
                           "objects": objects})

        crossed = set()
        for left, right in combinations(sorted(people), 2):
            a, b = people[left].box, people[right].box
            overlap = _overlap(a, b)
            if overlap:
                # Test both directed assignments, independent of annotation order.
                link("overlap-different", seq, left, seq, right)
                link("overlap-different", seq, right, seq, left)
            if left in previous and right in previous:
                c, d = previous[left].box, previous[right].box
                if (overlap or _overlap(c, d)) and _horizontal_order(a, b) * _horizontal_order(c, d) < 0:
                    crossed.update((left, right))
        # A person crossing multiple neighbours counts once per transition.
        for identity in sorted(crossed):
            link("crossing-same", previous_seq, identity, seq, identity)
        previous, previous_seq = people, seq
    if not links:
        raise ValueError("no non-crowd BDD person labels")
    return frames, links


def prepare(package: Path, manifest: Path, output: Path, *, single: bool = False) -> dict:
    """Write new version-1 annotations. Never copy images, decode video or run inference."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    if not package.is_dir():
        raise ValueError("expected a BDD MOT evaluation package directory")
    info = read_object(package / "manifest.json")
    truth = load_truth(package)
    video = info["video"]
    fps = _number(video["fps"])
    stride = info["ground_truth"]["label_index_to_source_frame_stride"]
    if (truth.classes.get(0) != "person" or not 0 < fps <= 120 or not truth.decoded_frames
            or len(truth.frames) != (truth.decoded_frames + stride - 1) // stride):
        raise ValueError("expected person class 0 and complete BDD label stride coverage")
    original = (package / video["path"]).resolve()
    if (not original.is_relative_to(package.resolve()) or not original.is_file()
            or sha256_file(original) != truth.source_sha256[0]):
        raise ValueError("BDD source video path or SHA-256 mismatch")
    source, timestamps = _verify_replay(manifest, truth, fps)
    frames, links = _paired_labels(truth, timestamps)
    if single:
        # Use precisely one side of the paired reference, including all ignored people.
        frames = [frame for frame in frames if frame["camera_id"] == 0]
        links = []
    label = "single replay" if single else "paired same-source replay"
    data = {"schema_version": 1, "name": f"{truth.name} / {label}",
            "classes": {"0": "person"}, "sources": [dict(source, camera_id=i) for i in range(1 if single else 2)],
            "provenance": {"bdd_sha256": truth.sha256, "decoded_frames": truth.decoded_frames,
                           "label_stride": stride, "fps": fps, "same_source": True},
            "frames": frames, "links": links}
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with output.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")
    return {"labeled_frames": len(frames), "links": len(links),
            "group_sizes": dict(Counter(link["group"] for link in links))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="BDD100K MOT evaluation package including original video")
    parser.add_argument("manifest", type=Path, help="one full, fixed-rate media import manifest.jsonl")
    parser.add_argument("output", type=Path, help="new truth.json file")
    parser.add_argument("--single", action="store_true", help="one copy of the same person labels without links")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prepare(args.package, args.manifest, args.output, single=args.single)))
        return 0
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, OverflowError) as exc:
        print(f"paired_bdd: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
