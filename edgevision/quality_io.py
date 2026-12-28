"""Normalize annotations and the native result streams to source-frame pixels."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from threading import Event
from typing import Any

from .measurements import DualEventCounts, parse_object, read_object, visible_track
from .models import sha256_file

Key = tuple[int, int]  # camera, source sequence (not output index, local frame ID or pair ID)
Box = tuple[float, float, float, float]
Size = tuple[int, int]
ReplayHashes = tuple[str, str]  # manifest bytes, ordered per-frame JPEG digests


@dataclass(slots=True)
class Object:
    cls: int
    box: Box
    identity: str | None = None
    score: float = 1.0
    # The BDD-to-paired converter needs the original class of generic distractors
    # and must distinguish an unknown occlusion flag from an unobstructed person.
    category: str | None = None
    occluded: bool | None = None
    has_local_id: bool = False


@dataclass
class Truth:
    name: str
    sha256: str
    classes: dict[int, str]
    sizes: dict[int, Size]
    frames: dict[Key, list[Object]]
    ignored: dict[Key, list[Object]]
    class_names: list[str] | None = None
    links: list[dict] = field(default_factory=list)
    source_sha256: dict[int, str] = field(default_factory=dict)
    decoded_frames: int | None = None
    replay_sha256: dict[int, ReplayHashes] = field(default_factory=dict)


def replay_hashes(manifest: Path) -> ReplayHashes:
    """Use the same validation and sequence fingerprint as a managed replay."""
    from .experiments import _manifest

    if not manifest.is_file():
        raise ValueError(f"missing replay manifest: {manifest}")
    digest = sha256_file(manifest)
    data = _manifest(manifest, Event())
    if digest != sha256_file(manifest):
        raise ValueError("replay manifest changed during verification")
    return digest, data["jpeg_sequence_sha256"]


def _sha256(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("invalid source SHA-256")
    return value.lower()


def _integer(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"expected nonnegative integer, got {value!r}")
    return value


def _float(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"expected finite number, got {value!r}")
    return float(value)


def _identity(value: Any) -> str:
    if type(value) is int and value >= 0:
        return str(value)
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"invalid identity {value!r}")


def _size(row: dict) -> Size:
    size = _integer(row["width"]), _integer(row["height"])
    if not all(size):
        raise ValueError("positive image dimensions required")
    return size


def _box(values: list, size: Size) -> Box:
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError("bbox must contain four xyxy coordinates")
    x1, y1, x2, y2 = map(_float, values)
    if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
        raise ValueError(f"degenerate or out-of-image box {values} for {size}")
    return x1, y1, x2, y2


def _bdd(path: Path) -> Truth:
    """Read the original evaluation package as data. Never execute bundled scripts."""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    gt = manifest["ground_truth"]
    labels = (path / gt["path"]).resolve()
    if not labels.is_relative_to(path.resolve()) or sha256_file(labels) != gt["sha256"]:
        raise ValueError("BDD label path or hash mismatch")
    mapping = path / "frame_map.json"
    frames = json.loads(mapping.read_text(encoding="utf-8"))
    stride = _integer(gt["label_index_to_source_frame_stride"])
    size = _size(manifest["video"])
    names = manifest["classes"]
    classes = {_integer(i): names[i] for i in manifest["annotated_class_ids"]}
    aliases = {"pedestrian": "person", "bicycle": "bike", "motorcycle": "motor"}
    fingerprint = hashlib.sha256()
    for file in (path / "manifest.json", labels, mapping):
        fingerprint.update(bytes.fromhex(sha256_file(file)))
    result = Truth(f"BDD100K {manifest['dataset']['split']} / {manifest['dataset']['video_name']}",
                   fingerprint.hexdigest(), classes, {0: size}, {}, {}, names,
                   source_sha256={0: _sha256(manifest["video"]["sha256"])},
                   decoded_frames=_integer(manifest["video"]["decoded_frame_count"]))
    annotations = json.loads(labels.read_text(encoding="utf-8"))
    if not (len(annotations) == len(frames) == gt["labeled_frames"]) or not stride:
        raise ValueError("BDD label count or stride mismatch")
    for i, (frame, row) in enumerate(zip(annotations, frames)):
        seq = _integer(row["frame_index"])
        if (i != row["label_index"] or i != frame["index"] or seq != i * stride
                or seq >= manifest["video"]["decoded_frame_count"]):
            raise ValueError(f"BDD frame_map.json mismatch at annotation {i}")
        key = 0, seq
        result.frames[key], result.ignored[key] = [], []
        for item in frame["labels"]:
            category = item["category"]
            distractor = category in {"other person", "other vehicle", "trailer"}
            cls = -1 if distractor else names.index(aliases.get(category, category))
            if not distractor and cls not in classes:
                continue
            box = _box([item["box2d"][name] for name in ("x1", "y1", "x2", "y2")], size)
            attributes = item.get("attributes", {}) if distractor else item["attributes"]
            if type(attributes.get("Crowd", False)) is not bool:
                raise ValueError(f"invalid BDD Crowd flag at {key}")
            target = result.ignored if distractor or attributes.get("Crowd") else result.frames
            target[key].append(Object(cls, box, _identity(item["id"]), category=category,
                                      occluded=attributes.get("Occluded")))
    return result


def load_truth(path: Path) -> Truth:
    """Load versioned JSON annotations or a BDD100K comparison directory."""
    if path.is_dir():
        return _bdd(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if (type(data["schema_version"]) is not int or data["schema_version"] != 1 or
            not isinstance(data["name"], str) or not data["name"].strip() or
            not data["classes"] or not data["frames"]):
        raise ValueError("expected version 1 annotations with classes and frames")
    names = {_integer(int(k)): value for k, value in data["classes"].items()}
    if (len(names) != len(data["classes"]) or any(not isinstance(n, str) or not n for n in names.values())
            or len(set(names.values())) != len(names)):
        raise ValueError("invalid or duplicate annotated classes")
    sizes = {_integer(row["camera_id"]): _size(row) for row in data["sources"]}
    if len(sizes) != len(data["sources"]):
        raise ValueError("duplicate annotated camera")
    result = Truth(data["name"], sha256_file(path), names, sizes, {}, {})
    result.source_sha256 = {row["camera_id"]: _sha256(row["source_sha256"])
                            for row in data["sources"] if "source_sha256" in row}
    for row in data["sources"]:
        if "manifest_sha256" in row or "jpeg_sequence_sha256" in row:
            result.replay_sha256[row["camera_id"]] = (
                _sha256(row.get("manifest_sha256")), _sha256(row.get("jpeg_sequence_sha256")))
    for frame in data["frames"]:
        camera = _integer(frame["camera_id"])
        key = camera, _integer(frame["source_sequence"])
        if camera not in sizes or key in result.frames:
            raise ValueError(f"unknown camera or duplicate annotation at {key}")
        result.frames[key], result.ignored[key] = [], []
        for item in frame["objects"]:
            cls = _integer(item["class_id"])
            if cls not in names or type(item.get("ignore", False)) is not bool:
                raise ValueError(f"invalid annotation at {key}")
            target = result.ignored if item.get("ignore") else result.frames
            identity = _identity(item["id"]) if "id" in item else None
            target[key].append(Object(cls, _box(item["bbox"], sizes[camera]), identity,
                                      occluded=item.get("occluded")))
    # Dense person sequences can have thousands of links to the same frames.
    # Index regular annotations only. Crowds are never valid link endpoints.
    links = data.get("links", [])
    if not isinstance(links, list):
        raise ValueError("links must be an array")
    endpoints = {(key, obj.cls, obj.identity) for key, items in result.frames.items()
                 for obj in items if obj.identity is not None} if links else set()
    for link in links:
        if not isinstance(link, dict):
            raise ValueError("expected a link object")
        if "group" in link:
            group = link["group"]
            if (not isinstance(group, str) or len(group) > 32
                    or not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", group)):
                raise ValueError("link group must be a lowercase ASCII slug of 1..32 characters")
        cls = _integer(link["class_id"])
        for side in ("a", "b"):
            if not isinstance(link.get(side), list) or len(link[side]) != 3:
                raise ValueError("expected link endpoint [camera_id, source_sequence, identity]")
            camera, seq, identity = link[side]
            key = _integer(camera), _integer(seq)
            if (key, cls, _identity(identity)) not in endpoints:
                raise ValueError(f"link references absent identity at {key}")
        if link["a"][0] == link["b"][0]:
            raise ValueError("expected link endpoints from different cameras")
        result.links.append(link)
    return result


def _event_key(row: dict, metadata: dict) -> Key:
    """A native stream's output counter is never a fallback for its source key."""
    source = metadata.get("type")
    if source == "meta":
        if row["type"] not in ("detection", "association"):
            raise ValueError("expected dual detection or association")
        return _integer(row["camera_id"]), _integer(row["source_sequence"])
    if source == "multi_video":
        channel = _integer(row["channel_id"])
        if channel != _integer(metadata["channel_id"]) or row["type"] not in ("detection", "frame"):
            raise ValueError("unexpected multi-video event or channel")
        return channel, _integer(row["source_frame_index"])
    if source in ("camera", "camera_live"):
        # YUYV emits a detection per frame. MJPEG additionally emits separate
        # async detections. Both use frame_index for the *output* ordinal.
        if row["type"] != "frame" and not (source == "camera_live" and row["type"] in ("detection", "late_detection")):
            raise ValueError("unexpected single-camera event")
        return 0, _integer(row["sequence"])
    # Headerless historical streams, including file frames and sparse BDD
    # references, have no declared producer. Preserve their original precedence.
    camera = row.get("camera_id", row.get("channel_id", 0))
    for field in ("source_sequence", "source_frame_index", "sequence", "frame_index"):
        if field in row:
            return _integer(camera), _integer(row[field])
    raise ValueError("missing source frame sequence")


def _source(metadata: dict, camera: int) -> dict:
    if metadata.get("type") == "meta" and "sources" in metadata:
        return metadata["sources"][camera]
    return metadata


def _bindings(truth: Truth, metadata: dict, source_hashes: dict[int, str] | None,
              replay: dict[int, ReplayHashes] | None = None) -> dict:
    """Use recorded bytes for direct inputs and the importer's source digest for replays."""
    result = {}
    for camera in truth.sizes:
        expected = truth.source_sha256.get(camera)
        source = _source(metadata, camera)
        recorded = source.get("source_sha256")
        digest = (source_hashes or {}).get(camera)
        actual = _sha256(digest) if digest is not None else None
        if recorded is not None:
            if actual and _sha256(recorded) != actual:
                raise ValueError(f"camera {camera}: contradictory source SHA-256")
            actual = _sha256(recorded)
        if expected and actual and expected != actual:
            raise ValueError(f"camera {camera}: source SHA-256 does not match annotations")
        if expected and not actual and (source_hashes is not None or camera in truth.replay_sha256):
            raise ValueError(f"camera {camera}: missing original source SHA-256 for labeled experiment")
        binding = {"annotation_sha256": expected, "source_sha256": actual, "verified": bool(expected and actual)}
        if camera in truth.replay_sha256:
            if source.get("source") not in ("paced_replay", "unpaced_replay"):
                raise ValueError(f"camera {camera}: replay-bound annotations require a replay log")
            if not replay or camera not in replay:
                raise ValueError(f"camera {camera}: missing replay evidence, supply --manifest in camera order "
                                 "or a completed run with input and prediction fingerprints")
            manifest, sequence = replay[camera]
            if (_sha256(manifest), _sha256(sequence)) != truth.replay_sha256[camera]:
                raise ValueError(f"camera {camera}: replay manifest or JPEG sequence SHA-256 mismatch")
            binding.update(manifest_sha256=manifest, jpeg_sequence_sha256=sequence,
                           manifest_evidence="provided", verified=True)
        result[str(camera)] = binding
    return result


def _coordinates(row: dict, metadata: dict, size: Size, stretch: bool) -> tuple[Size, Box, Box]:
    source = _source(metadata, _integer(row.get("camera_id", 0)))
    resolution = _size(row) if "width" in row else _size(source)
    width, height = resolution
    content = (0, 0, width, height)
    if source.get("resize") == "letterbox_800x600" and resolution != size:
        if stretch:
            raise ValueError("letterbox replay cannot be inverted using --stretch")
        if (resolution != (800, 600) or not isinstance(source.get("content_xywh"), list)
                or (source.get("original_width"), source.get("original_height")) != size):
            raise ValueError("letterbox replay requires exact content_xywh and matching original dimensions")
        x, y, w, h = map(_integer, source["content_xywh"])
        if w <= 0 or h <= 0 or x + w > width or y + h > height:
            raise ValueError("invalid letterbox content_xywh")
        content = (x, y, x + w, y + h)
    elif resolution != size and not stretch:
        raise ValueError(f"source {resolution} and ground truth {size} differ; verify orientation and resize")
    x, y, w, h = 0, 0, width, height
    if row.get("stabilization", {}).get("enabled"):
        x, y, w, h = map(_integer, row["stabilization"]["roi"])
        if w <= 0 or h <= 0 or x + w > width or y + h > height:
            raise ValueError("invalid stabilization ROI")
    elif metadata.get("stabilization", {}).get("enabled"):
        raise ValueError("missing matching stabilization ROI")
    return resolution, (x, y, x + w, y + h), content


def _normalize(item: dict, truth: Truth, camera: int, resolution: Size, roi: Box, content: Box,
               *, frame_track: bool) -> tuple[Object | None, bool]:
    cls = _integer(item["class_id"])
    if truth.class_names and cls >= len(truth.class_names):
        raise ValueError("class ID outside label table")
    if cls in truth.classes and item.get("class_name", truth.classes[cls]) != truth.classes[cls]:
        raise ValueError("class name/ID mismatch")
    score = _float(item["score"])
    if not 0 <= score <= 1:
        raise ValueError("score outside [0,1]")
    identity = _identity(item["track_id"]) if frame_track and item["track_id"] is not None else None
    pixels = item.get("det_xyxy", item.get("bbox"))
    clipped = False
    if identity is not None and "det_xyxy" not in item:
        # Legacy LK and async correction extrapolated beyond the frame. Clip
        # before inverting stabilization and resize, only for emitted tracks.
        visible = visible_track(pixels, *resolution)
        if visible is None:
            return None, False
        clipped = pixels != visible
        pixels = visible
    bbox = _box(pixels, resolution)
    width, height = resolution
    raw_width, raw_height = truth.sizes[camera]
    left, top, right, bottom = roi
    # Undo per-frame stabilization first, then the importer's padding/scale.
    # A box entirely inside padding retains zero overlap and still counts as a prediction.
    if roi != (0, 0, width, height) or resolution != truth.sizes[camera]:
        x0, y0, x1, y1 = content

        def x(value: float) -> float:
            pos = left + value * (right - left) / width
            return (max(x0, min(x1, pos)) - x0) * raw_width / (x1 - x0)

        def y(value: float) -> float:
            pos = top + value * (bottom - top) / height
            return (max(y0, min(y1, pos)) - y0) * raw_height / (y1 - y0)

        bbox = (x(bbox[0]), y(bbox[1]), x(bbox[2]), y(bbox[3]))
    return Object(cls, bbox, identity=identity, score=score), clipped


def _objects(row: dict, mode: str, source: str | None) -> list[dict] | None:
    kind = row["type"]
    if source == "camera" and kind == "frame" and (
            "detections" not in row or row.get("is_detection_frame", True) is not True):
        raise ValueError("YUYV frame must contain a detector result")
    if source in ("camera_live", "multi_video"):
        if mode == "detection":
            return row["detections"] if kind == "detection" else None
        return row["tracks"] if kind == "frame" and not row.get("duplicate") else None
    if mode == "global" or (mode == "tracking" and "camera_id" in row):
        if kind != "detection" or "camera_id" not in row:
            return None
        return row["detections"]
    if mode == "tracking":
        if kind != "frame" or row.get("duplicate"):
            return None
        return row["tracks"]
    if kind == "detection":
        return row["detections"]
    if kind == "frame" and "detections" in row and row.get("is_detection_frame", True) is True:
        if (row.get("tracks_source") in ("async_corrected", "lk", "kalman")
                or row.get("corrected_from_frame_index") not in (None, -1)):
            raise ValueError("motion-compensated boxes cannot measure raw detection accuracy; use video_detect_fps=0")
        return row["detections"]
    return None


def _check_metadata(row: dict, truth: Truth, mode: str) -> float | None:
    """Validate headers or the file runner's trailing summary, including empty frames."""
    if (row.get("status", "completed") != "completed" or row.get("error")
            or row.get("stop_reason") in {"error", "signal", "preview", "preview_closed", "frame_count_mismatch",
                                          "capture_deadline"}):
        raise ValueError("input reports an incomplete or failed run")
    if mode == "tracking" and row.get("video_tracking") is False:
        raise ValueError("video tracking was disabled")
    labels = row.get("labels")
    classes = _integer(row["num_classes"]) if "num_classes" in row else None
    if labels is not None:
        if (not isinstance(labels, list) or any(labels[cls] != name for cls, name in truth.classes.items())
                or (classes is not None and len(labels) != classes)):
            raise ValueError("metadata class table does not match annotation classes")
        classes = len(labels)
    if classes is not None and (max(truth.classes) >= classes
                                or (truth.class_names and classes != len(truth.class_names))):
        raise ValueError("model class count does not match annotation classes")
    threshold, floor = row.get("conf_threshold"), row.get("candidate_score_floor")
    if threshold is None and floor is None:
        return None
    candidate = _float(floor) if floor is not None else 0.
    default = _float(threshold) if threshold is not None else candidate
    overrides = [_float(x) for x in row.get("class_conf_thresholds", [])]
    if (not 0 <= candidate <= 1 or not 0 <= default <= 1 or any(x != -1 and not 0 <= x <= 1 for x in overrides)
            or (overrides and classes is not None and len(overrides) != classes)):
        raise ValueError("invalid logged score thresholds")
    # A class override replaces the detector's default, but cannot recover
    # candidates already removed by an independent score floor.
    effective = max(overrides[c] if overrides and overrides[c] >= 0 else default for c in truth.classes)
    return max(candidate, effective)


def _check_live_summary(header: dict, summary: dict, detections: int) -> None:
    # Some old untimed runs omit late_detection rows but include their count.
    if "inference_count" in summary and "late_results_dropped" in summary:
        if _integer(summary["inference_count"]) != detections + _integer(summary["late_results_dropped"]):
            raise ValueError("MJPEG inference_count does not match accepted and late results")
    seconds = _float(header.get("benchmark_seconds", 0))
    warmup = _float(header.get("warmup_seconds", 0))
    if seconds < 0 or warmup < 0 or (warmup and not seconds):
        raise ValueError("invalid single-camera measurement window")
    if seconds:
        # Natural replay EOF can leave a completed process short of the
        # boundary packet. Use the same arrival clock and tolerance as metrics.
        start = _float(summary["capture_origin_ms"]) + 1000 * warmup
        if (not _integer(summary["window_inputs"])
                or _float(summary["capture_last_ms"]) < start + 1000 * seconds - .001):
            raise ValueError("incomplete single-camera measurement window")


def _check_sidecar(path: Path, metadata: dict, frames: int, detections: int,
                   dual: DualEventCounts | None) -> bool:
    """A native dual or multi-video run stores process status outside the event log."""
    multi = metadata.get("type") == "multi_video"
    if metadata.get("type") == "meta" and path.name == "events.jsonl":
        file = path.parent / "summary.json"
    elif multi and path.name == "results.jsonl" and path.parent.name == f"stream_{metadata.get('channel_id')}":
        file = path.parent.parent / "summary.json"
    else:
        return False
    if file.is_symlink():
        raise ValueError("symlink not allowed for native summary")
    if not file.exists():
        return False
    summary = read_object(file)
    status, reason = summary.get("status"), summary.get("stop_reason")
    complete = status == "completed" or (multi and status == "stopped" and reason == "duration")
    if (not complete or summary.get("error") or summary.get("fatal_error") or summary.get("event_log_dropped")
            or reason in {"error", "signal", "preview", "preview_closed", "frame_count_mismatch", "capture_deadline"}):
        raise ValueError(f"{file}: incomplete run or missing events")
    if multi:
        channels = [c for c in summary.get("channels", []) if c.get("channel_id") == metadata["channel_id"]]
        if (len(channels) != 1 or channels[0].get("frame_count_mismatch") or channels[0].get("event_dropped")
                or channels[0].get("output_frames") != frames or channels[0].get("inference_count") != detections):
            raise ValueError(f"{file}: inconsistent channel summary")
    elif dual is not None:
        seconds = metadata.get("benchmark_seconds", summary.get("benchmark_seconds", 0))
        if seconds != summary.get("benchmark_seconds", seconds):
            raise ValueError(f"{file}: inconsistent benchmark_seconds")
        if seconds and (summary.get("full_window") is False or reason == "eof"):
            raise ValueError(f"{file}: incomplete dual-camera measurement window")
        channels = summary.get("channels")
        if (not isinstance(channels, list) or len(channels) != 2
                or any(not isinstance(c, dict) or "inferred" not in c for c in channels)
                or {_integer(c.get("camera_id")) for c in channels} != {0, 1}):
            raise ValueError(f"{file}: expected two distinct camera summaries with inference counts")
        for channel in channels:
            differences = dual.mismatches(channel)
            if differences:
                raise ValueError(f"{file}: camera {channel['camera_id']} event counts disagree on "
                                 f"{', '.join(differences)}")
    return True


def load_predictions(path: Path, truth: Truth, mode: str, *, stretch: bool, allow_missing: bool,
                     source_hashes: dict[int, str] | None = None,
                     replay: dict[int, ReplayHashes] | None = None) -> tuple[dict[Key, list[Object]], dict[str, Any]]:
    """Read only annotated source frames. Resolve delayed associations by exact detection key."""
    digest = hashlib.sha256()
    metadata: dict = {}
    frames: dict[Key, list[Object]] = {}
    references: dict[tuple[int, int, int], tuple[Key, Object, str | None, list[float], float | None]] = {}
    associations: dict[tuple[int, int, int], tuple[Key, dict]] = {}
    excluded = 0
    unassigned = 0
    revised = 0
    cropped = 0
    letterboxed = 0
    clipped_tracks = invisible_tracks = 0
    frame_count = detection_count = 0
    dual = None
    terminal = None
    source_floor = None
    with path.open("rb") as stream:
        limit = 2 << 20
        for number, line in enumerate(iter(lambda: stream.readline(limit + 1), b""), 1):
            digest.update(line)
            try:
                if len(line) > limit:
                    raise ValueError("JSONL row too long")
                if terminal:
                    raise ValueError(f"record after final {terminal}")
                row = parse_object(line, "prediction")
                kind = row["type"]
                if kind == "error":
                    raise ValueError("error event in prediction stream")
                frame_count += kind == "frame"
                detection_count += kind == "detection"
                if kind in ("meta", "camera_live", "camera", "multi_video"):
                    if number != 1:
                        raise ValueError("misplaced or multiple result headers")
                    metadata = row
                    if kind == "camera" and mode != "detection":
                        raise ValueError("YUYV camera records support detection only")
                    if kind != "meta" and mode == "global":
                        raise ValueError("global identity scoring requires a dual-camera stream")
                    if kind == "meta" and row.get("coordinates") != "original_xyxy":
                        raise ValueError("dual-camera coordinates must be original_xyxy")
                    if kind == "meta" and mode == "global" and row.get("reid") is False:
                        raise ValueError("ReID disabled in this run")
                    if kind == "meta":
                        dual = DualEventCounts(metadata)
                source = metadata.get("type")
                key = None
                if source and kind in ("frame", "detection", "association", "late_detection"):
                    key = _event_key(row, metadata)
                if dual is not None and kind in ("detection", "association"):
                    # Include unannotated frames and all cameras before filtering for scoring.
                    dual.add(row)
                if kind in ("meta", "camera_live", "camera", "multi_video", "summary", "output_end"):
                    floor = _check_metadata(row, truth, mode)
                    if floor is not None:
                        source_floor = max(floor, source_floor) if source_floor is not None else floor
                if kind in ("summary", "output_end"):
                    terminal = kind
                    multi = metadata.get("type") == "multi_video"
                    if (kind == "output_end") != multi or (multi and row.get("channel_id") != metadata.get("channel_id")):
                        raise ValueError("unexpected result footer or channel")
                    if "video_sha256" in row:
                        digest_value = _sha256(row["video_sha256"])
                        if "source_sha256" in metadata and _sha256(metadata["source_sha256"]) != digest_value:
                            raise ValueError("contradictory header and footer source SHA-256")
                        metadata["source_sha256"] = digest_value
                    # The archived FP32 reference decoded every frame but wrote
                    # predictions only at labeled timestamps, one per inference.
                    field = "output_frames" if multi else "frame_count"
                    if row.get("inference_subset") == "annotated_frames_only":
                        if (not truth.decoded_frames or _integer(row["frame_count"]) != truth.decoded_frames
                                or _integer(row["inference_count"]) != len(truth.frames)):
                            raise ValueError("annotated subset does not match the BDD frame map")
                        field = "inference_count"
                    if (source in ("camera", "camera_live", "multi_video") or field in row) and (
                            _integer(row[field]) != frame_count):
                        raise ValueError(f"{field} does not match recorded frames")
                    if row.get("advertised_frames") is not None and _integer(row["advertised_frames"]) != frame_count:
                        raise ValueError("advertised frame count differs from recorded frames")
                    if "accepted_results" in row and _integer(row["accepted_results"]) != detection_count:
                        raise ValueError("accepted_results does not match detections")
                    if source == "camera" and "inference_count" in row and _integer(row["inference_count"]) != frame_count:
                        raise ValueError("YUYV inference_count does not match frames")
                    if source == "camera_live":
                        _check_live_summary(metadata, row, detection_count)
                if kind == "association" and mode == "global":
                    key = key or _event_key(row, metadata)
                    if key not in truth.frames:
                        continue
                    ref = key[0], _integer(row["frame_id"]), _integer(row["det_id"])
                    if ref in associations:
                        raise ValueError(f"duplicate association {ref}")
                    associations[ref] = key, row
                    continue
                items = _objects(row, mode, source)
                if items is None:
                    continue
                key = key or _event_key(row, metadata)
                if key not in truth.frames:
                    continue
                if key in frames:
                    raise ValueError(f"duplicate source frame {key}")
                resolution, roi, content = _coordinates(row, metadata, truth.sizes[key[0]], stretch)
                cropped += int(roi != (0, 0, *resolution))
                letterboxed += int(content != (0, 0, *resolution))
                frames[key] = []
                for item in items:
                    obj, clipped = _normalize(item, truth, key[0], resolution, roi, content,
                                              frame_track=mode == "tracking" and kind == "frame")
                    if obj is None:
                        invisible_tracks += 1
                        continue
                    clipped_tracks += clipped
                    if obj.cls not in truth.classes:
                        excluded += 1
                        continue
                    if mode == "tracking" and kind == "detection" and item.get("local_id") is not None:
                        obj.identity = _identity(item["local_id"])
                    elif mode == "global":
                        ref = key[0], _integer(row["frame_id"]), _integer(item["det_id"])
                        if ref in references:
                            raise ValueError(f"duplicate detection reference {ref}")
                        local = _identity(item["local_id"]) if item.get("local_id") is not None else None
                        obj.has_local_id = local is not None
                        if item.get("global_id") is not None:
                            if local is None:
                                raise ValueError("global ID on an untracked detection")
                            obj.identity = _identity(item["global_id"])
                        # Associations carry exact source pixels. Compare before
                        # inverting a replay resize or stabilization ROI for GT.
                        references[ref] = key, obj, local, item["det_xyxy"], row.get("timestamp_ms")
                    frames[key].append(obj)
            except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{path.name}:{number}: {exc}") from exc
    if not terminal and metadata.get("type") in {"camera", "camera_live", "multi_video"}:
        raise ValueError(f"{path.name}: missing final summary or output_end")
    sidecar = _check_sidecar(path, metadata, frame_count, detection_count, dual)
    if not frames:
        raise ValueError("no matching source-frame records for the requested mode")
    for ref, (key, row) in associations.items():
        if ref not in references:
            raise ValueError(f"association without original detection {ref}")
        original_key, obj, local, raw_box, timestamp = references[ref]
        if timestamp is not None and row.get("timestamp_ms") is not None:
            # Both stamps describe the source frame. Completion and assignment
            # clocks can legitimately be much later. Allow one microsecond.
            a, b = _float(timestamp), _float(row["timestamp_ms"])
            if abs(a - b) > .001 + max(math.ulp(a), math.ulp(b)):
                raise ValueError(f"association timestamp_ms differs from source detection {ref}")
        if (key != original_key or _identity(row["local_id"]) != local
                or not isinstance(row["det_xyxy"], list) or list(map(_float, row["det_xyxy"])) != raw_box
                or _float(row["score"]) != obj.score):
            raise ValueError(f"association source, track, box or confidence mismatch {ref}")
        identity = _identity(row["global_id"])
        revised += int(obj.identity is not None and obj.identity != identity)
        obj.identity = identity
    missing = truth.frames.keys() - frames.keys()
    if missing and not allow_missing:
        raise ValueError(f"missing {len(missing)} annotated source frames, first: {sorted(missing)[:5]}")
    if mode != "detection":
        unassigned = sum(obj.identity is None for items in frames.values() for obj in items)
    return frames, {"sha256": digest.hexdigest(), "labeled_frames": len(truth.frames),
                    "terminal": terminal, "sidecar_checked": sidecar,
                    "source_binding": _bindings(truth, metadata, source_hashes, replay),
                    "letterbox_inverted_frames": letterboxed,
                    "clipped_track_boxes": clipped_tracks, "invisible_track_boxes": invisible_tracks,
                    "output_labeled_frames": len(frames), "missing_scored_as_empty": len(missing),
                    "excluded_unannotated_predictions": excluded, "unassigned_before_threshold": unassigned,
                    "associations_joined": len(associations), "associations_revised": revised,
                    "roi_inverted_frames": cropped, "stretch": stretch, "source_floor_max": source_floor}
