"""Incrementally index actual dual-camera outputs, with no dependency on a UI.

The SQLite temporary database is private to the viewer. Offset reads leave logs,
capture buffers and recorder lifetimes independent of slow HTTP clients.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import BinaryIO

from . import ROOT
from .ground import GroundMap
from .measurements import parse_object, read_object, visible_track
from .models import sha256_file

LABELS = json.loads((ROOT / "yolo_model_rknn/yolo26s_coco/yolo26s_coco_classes.json").read_text())
TRAFFIC = json.loads((ROOT / "yolo_run/deploy/classes.json").read_text())
MAX_LINE = 1 << 20
MAX_IMAGE = 2 << 20
GAP_MS = 500
FIELDS = ("core", "decode_ms", "queue_ms", "rga_ms", "rknn_ms", "postprocess_ms",
          "capture_to_detection_ms", "track_ms", "reorder_ms", "rknn_run_ms",
          "arrival_ms", "paired_ms", "queued_ms", "dispatched_ms", "detected_ms",
          "track_end_ms", "source_sequence", "counted", "roi", "prediction_ms",
          "output_latency_ms", "stabilize_ms", "corrected_from_sequence", "tracks_source",
          "is_detection_frame", "corrected_from_frame_index", "detection_count", "track_count",
          "clipped_tracks", "invisible_tracks")
SCHEMA = """
PRAGMA cache_size=-4096;
PRAGMA journal_mode=MEMORY;
PRAGMA synchronous=OFF;
CREATE TABLE pairs(k INTEGER PRIMARY KEY, ts REAL, f0 INTEGER, f1 INTEGER,
                   t0 REAL, t1 REAL, s0 INTEGER, s1 INTEGER,
                   n0 INTEGER, n1 INTEGER, m0 TEXT, m1 TEXT);
CREATE INDEX clock_order ON pairs(ts);
CREATE TABLE boxes(cam INTEGER, frame INTEGER, det INTEGER, p INTEGER, ts REAL,
                   cls INTEGER, score REAL, x1 REAL, y1 REAL, x2 REAL, y2 REAL,
                   lid INTEGER, gid INTEGER, seq INTEGER, PRIMARY KEY(cam,frame,det)) WITHOUT ROWID;
CREATE INDEX by_pair ON boxes(p,cam);
CREATE INDEX by_track ON boxes(cam,lid,p);
CREATE INDEX by_global ON boxes(gid,p) WHERE gid IS NOT NULL;
CREATE INDEX cross_view ON boxes(gid,cam,ts) WHERE gid IS NOT NULL;
CREATE TABLE links(cam INTEGER, frame INTEGER, det INTEGER, lid INTEGER, gid INTEGER,
                   method TEXT, similarity REAL, osnet REAL, age REAL, ts REAL,
                   seq INTEGER, score REAL, x1 REAL, y1 REAL, x2 REAL, y2 REAL,
                   PRIMARY KEY(cam,frame,det)) WITHOUT ROWID;
CREATE TABLE media(cam INTEGER, frame INTEGER, name TEXT, seq INTEGER, PRIMARY KEY(cam,frame)) WITHOUT ROWID;
CREATE TABLE single_stats(frame INTEGER PRIMARY KEY, stats TEXT);
CREATE TABLE jobs(core INTEGER, t REAL, finished REAL, cam INTEGER, frame INTEGER, pair_id INTEGER,
                  det INTEGER, waited REAL, counted INTEGER, run_ms REAL);
CREATE INDEX by_worker ON jobs(core,t);
CREATE INDEX job_start ON jobs(t);
CREATE INDEX job_end ON jobs(finished);
CREATE INDEX features ON jobs(t) WHERE det IS NOT NULL AND counted=1;
"""


def _identifier(value: object) -> int:
    if type(value) is not int or not 0 <= value <= 2**53 - 1:
        raise ValueError("invalid frame or track identifier")
    return value


def _sequence(value: object) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("invalid source sequence")
    return value


def _web_sequence(value: int | None) -> int | str | None:
    # SQLite stores this losslessly. JavaScript Number cannot represent
    # consecutive source counters above its safe integer range.
    return str(value) if value is not None and value >= 2**53 else value


def _number(value: object) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("invalid timestamp, score or coordinate")
    return value


def _line(stream: BinaryIO, *, static: bool = False,
          consume: Callable[[bytes], None] | None = None) -> dict | None:
    row = stream.readline(MAX_LINE + 1)
    if len(row) > MAX_LINE:
        raise ValueError("oversized log line")
    if not row or (not static and not row.endswith(b"\n")):
        return None  # Writer may still be appending this row.
    if consume:
        consume(row)
    return parse_object(row, "replay")


def _within(path: Path, roots: tuple[Path, ...]) -> bool:
    resolved = path.resolve()
    return any(resolved.is_relative_to(root) for root in roots)


def _labels(row: dict) -> dict[str, str]:
    names = row.get("labels")
    if names is None:
        if row.get("num_classes") == 10 or "800x608" in str(row.get("model", "")):
            return TRAFFIC
        if (row.get("type") == "meta" or row.get("num_classes") == 80
                or "coco" in str(row.get("model", ""))):
            return LABELS
        return {str(i): str(i) for i in range(1000)}
    if (not isinstance(names, list) or not 1 <= len(names) <= 1000
            or len(names) != row.get("num_classes", len(names))
            or not all(isinstance(v, str) and 0 < len(v) <= 256 for v in names)):
        raise ValueError("invalid class table in recording")
    return {str(i): name for i, name in enumerate(names)}


class PagePending(RuntimeError):
    """A requested page or stable key is beyond this bounded indexing pass."""


class Replay:
    """One run. Access is serialized by the service's bounded reader cache."""

    def __init__(self, directory: Path, manifests: list[Path], roots: tuple[Path, ...],
                 ground: GroundMap | None = None, single: bool = False,
                 review_id: str | None = None, *, stop: Event | None = None,
                 sources: list[dict] | None = None, prediction: str | None = None,
                 frame_indexes: bool = False) -> None:
        self.stop = stop
        self.roots = tuple(p.resolve() for p in roots)
        self.directory = directory.resolve()
        if not _within(self.directory, self.roots):
            raise ValueError("output directory is outside permitted roots")
        self.single = single
        self.labels = LABELS
        self.manifests = manifests if len(manifests) == (1 if single else 2) and all(
            m.suffix == ".jsonl" and _within(m, self.roots) and m.is_file() for m in manifests
        ) else []
        self.same_source = bool(len(self.manifests) == 2 and self.manifests[0] == self.manifests[1])
        if not single and sources and len(sources) == 2:
            # Reimporting one clip with a different timestamp offset changes
            # the manifest hash while the sequence of JPEGs stays identical.
            self.same_source |= self._same_digest(sources, "jpeg_sequence_sha256")
        self.ground = ground
        self.manifest_versions = {}
        self.frame_indexes: dict[int, tuple[Path, os.stat_result]] = {}
        if sources and self.manifests:
            if len(sources) != len(self.manifests):
                raise ValueError("回放源数量与实验指纹不符")
            verified = {}
            for camera, (source, path) in enumerate(zip(sources, self.manifests)):
                if path not in verified:
                    self.manifest_versions[path] = path.stat()
                    verified[path] = sha256_file(path, stop=stop)
                if verified[path] != source.get("sha256"):
                    raise ValueError("回放清单与实验指纹不符")
                index = self.directory.parent / f"source-{self.manifests.index(path)}.sha256"
                if frame_indexes or index.exists() or index.is_symlink():
                    self._index(camera, index, source)
        self.files = {"events": self.directory / "events.jsonl",
                      "pairs": self.directory / "frames/pairs.jsonl"}
        self.positions = dict.fromkeys(self.files, 0)
        self.prediction = prediction
        self.indexed_events = hashlib.sha256()
        self.completed_events: os.stat_result | None = None
        self._caught_up = False
        self.source_offsets = [(0, 0), (0, 0)]
        self.meta: dict = {}
        self.dimensions = self.jpeg_dimensions = (800, 600)
        self.review = None
        if review_id:
            folder = self.directory.parent / "review"
            for item in (folder, folder / "index.json", self.directory / "summary.json"):
                if item.is_symlink() or not _within(item, self.roots):
                    raise ValueError("invalid file review path")
            info = read_object(folder / "index.json", limit=8192)
            summary = read_object(self.directory / "summary.json")
            if (info["run_id"] != review_id or info["frames"] != summary["frame_count"]
                    or not single or manifests or ground):
                raise ValueError("mismatched file review index")
            events = self.files["events"]
            if events.is_symlink() or not events.is_file():
                raise ValueError("invalid file review log")
            self.review_stat = events.stat()
            if (sha256_file(events, stop=stop) != info["events_sha256"]
                    or (prediction and prediction != info["events_sha256"])
                    or (sources and info["source_sha256"] != sources[0]["sha256"])):
                raise ValueError("原生帧记录与复核索引不符")
            # Reviewed files are complete. A camera pair sidecar is never valid here.
            self.files.pop("pairs")
            self.dimensions, self.jpeg_dimensions = tuple(info["dimensions"]), tuple(info["jpeg_dimensions"])
            for wh, limit in ((self.dimensions, 16384), (self.jpeg_dimensions, 1280)):
                if len(wh) != 2 or any(type(v) is not int or v < 1 or v > limit for v in wh):
                    raise ValueError("invalid file dimensions")
            self.review = folder
            if "jpeg_sequence_sha256" in info:
                self._index(0, folder / "frames.sha256", info)
            self.labels = _labels(summary)
            self.meta = {"sources": [{"negotiated_fps": summary.get("source_fps")}],
                         "tracking": summary.get("video_tracking", False), "reid": False}
        self.legacy = False
        self.bins: list[float | None] = []
        self.bin_positions: dict[str, int] = {}
        self.bin_width = 0
        self.bin_updated = 0.0
        self.db = sqlite3.connect("", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        if stop is not None:
            self.db.set_progress_handler(stop.is_set, 10000)

    def close(self) -> None:
        self.db.close()

    def _index(self, camera: int, path: Path, source: dict) -> None:
        # Verify the index against the manifest fingerprint once. Keep only its
        # file identity; a day-long replay can have millions of SHA entries.
        if (path.is_symlink() or not path.is_file() or not _within(path, self.roots)
                or type(source.get("frames")) is not int or path.stat().st_size != source["frames"] * 32):
            raise ValueError("逐帧校验文件缺失或长度错误")
        version = path.stat()
        if sha256_file(path, stop=self.stop) != source.get("jpeg_sequence_sha256"):
            raise ValueError("逐帧校验文件与素材指纹不符")
        self.frame_indexes[camera] = path, version

    @staticmethod
    def _same_digest(sources: list[dict], key: str) -> bool:
        if len(sources) != 2:
            return False
        digest = sources[0].get(key)
        return bool(isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest)
                    and digest == sources[1].get(key))

    def _pair(self, row: dict) -> None:
        key = _identifier(row["pair_id"])
        a, b = map(_identifier, row["frame_ids"])
        ta, tb = map(_number, row["timestamp_ms"])
        # Pairing happens before inference. An evicted detection can still have
        # a source sequence, a displayable JPEG and an annotated endpoint.
        sa = sb = None
        if "source_sequences" in row:
            if not isinstance(row["source_sequences"], list) or len(row["source_sequences"]) != 2:
                raise ValueError("invalid pair source sequences")
            sa, sb = map(_sequence, row["source_sequences"])
        result = self.db.execute("""INSERT INTO pairs(k,ts,f0,f1,t0,t1,s0,s1) VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(k) DO UPDATE SET ts=excluded.ts,f0=excluded.f0,f1=excluded.f1,
            t0=excluded.t0,t1=excluded.t1,
            s0=coalesce(s0,excluded.s0),s1=coalesce(s1,excluded.s1) WHERE
            (f0 IS NULL OR (f0=excluded.f0 AND t0=excluded.t0)) AND
            (f1 IS NULL OR (f1=excluded.f1 AND t1=excluded.t1)) AND
            (s0 IS NULL OR excluded.s0 IS NULL OR s0=excluded.s0) AND
            (s1 IS NULL OR excluded.s1 IS NULL OR s1=excluded.s1)""",
            (key, min(ta, tb), a, b, ta, tb, sa, sb))
        if not result.rowcount:
            raise ValueError("conflicting pair manifest")

    def _snapshot(self, row: dict, tracking: bool) -> dict:
        # Older LK snapshots can cross the image boundary even when detections are valid.
        boxes = []
        clipped = hidden = 0
        for i, obj in enumerate(row["tracks"] if tracking else row["detections"]):
            bbox = obj["bbox"]
            if tracking:
                _identifier(obj["track_id"])
                bbox = visible_track(bbox, *self.dimensions)
                if bbox is None:
                    hidden += 1
                    continue
                clipped += bbox != obj["bbox"]
            boxes.append({"det_id": i, "local_id": obj.get("track_id"), "class_id": obj["class_id"],
                          "score": obj["score"], "det_xyxy": bbox})
        return {"detections": boxes, "clipped_tracks": clipped, "invisible_tracks": hidden}

    def _single(self, row: dict) -> None:
        if self.review:
            if row["type"] == "frame":
                if (row["width"], row["height"]) != self.dimensions:
                    raise ValueError("file frame does not match review")
                frame = _identifier(row["frame_index"])
                self._event({**row, "type": "detection", "camera_id": 0, "frame_id": frame,
                             "pair_id": frame, "source_sequence": frame, **self._snapshot(row, self.meta["tracking"]),
                             "detection_count": len(row["detections"]), "track_count": len(row["tracks"])})
            return
        if row["type"] == "camera_live":
            # Explicit masks override the mode, which remains in native headers.
            masks = row.get("core_masks", [])
            schedule = row.get("npu_mode")
            if masks != []:
                valid = (isinstance(masks, list) and len(masks) <= 3
                         and row.get("workers", len(masks)) == len(masks)
                         and all(type(m) is int and m in (1, 2, 3, 4, 7) for m in masks))
                schedule = "masks=" + ",".join(map(str, masks)) if valid else None
            self.meta = {"schedule": schedule, "sources": [row], "reid": False}
            self.labels = _labels(row)
        elif row["type"] == "detection":
            info = {"rga_ms": row.get("preprocess_ms"), "rknn_ms": row.get("infer_ms"),
                    "postprocess_ms": row.get("postprocess_ms"), "worker": row.get("worker"),
                    "capture_to_detection_ms": row["completed_ms"] - row["arrival_ms"]}
            self.db.execute("INSERT INTO single_stats VALUES(?,?)", (row["frame_id"], json.dumps(info)))
        elif row["type"] == "frame":
            # Single-camera output is the track snapshot available at display time,
            # not necessarily the detector result that arrived for this source frame.
            stab = row.get("stabilization", {})
            self._event({**row, "type": "detection", "camera_id": 0, "pair_id": row["frame_id"],
                         "source_sequence": row["sequence"], **self._snapshot(row, True),
                         "roi": stab.get("roi") if stab.get("enabled") else None,
                         "stabilize_ms": stab.get("total_ms")})

    def _event(self, row: dict) -> None:
        kind = row["type"]
        if kind == "meta":
            self.meta = row
            self.labels = _labels(row)
            return
        if kind not in ("detection", "association"):
            return
        cam, frame, ts = _identifier(row["camera_id"]), _identifier(row["frame_id"]), _number(row["timestamp_ms"])
        if cam > 1:
            raise ValueError("expected camera 0 or 1")
        seq = _sequence(row["source_sequence"]) if "source_sequence" in row else None
        if kind == "association":
            det, lid, gid = (_identifier(row[k]) for k in ("det_id", "local_id", "global_id"))
            x1, y1, x2, y2 = map(_number, row["det_xyxy"])
            self.db.execute("INSERT INTO links VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (cam, frame, det, lid, gid, row.get("method"), row.get("similarity"),
                             row.get("osnet_ms"), row.get("association_age_ms"), ts,
                             seq, _number(row["score"]), x1, y1, x2, y2))
            self._job(row, cam, frame, det=det)
            self._link(cam, frame)
            return
        key = row.get("pair_id")
        if key is None:
            # Old recordings lack the pairer. Only coincide on equal microsecond timestamps.
            self.legacy = True
            key = round(ts * 1000)
        key = _identifier(key)
        detections = row["detections"]
        if not isinstance(detections, list) or len(detections) > 300:
            raise ValueError("invalid YOLO26 detection count")
        self._job(row, cam, frame, pair=key)
        stats = {k: row[k] for k in FIELDS if k in row}
        if seq is not None:
            stats["source_sequence"] = _web_sequence(seq)
        corrected = stats.get("corrected_from_sequence")
        if corrected is not None and corrected != -1:  # -1 until the first tracker snapshot
            stats["corrected_from_sequence"] = _web_sequence(_sequence(corrected))
        metrics = json.dumps(stats, allow_nan=False)
        cur = self.db.execute(f"""INSERT INTO pairs(k,ts,f{cam},t{cam},s{cam},n{cam},m{cam})
            VALUES(?,?,?,?,?,?,?) ON CONFLICT(k) DO UPDATE SET
            ts=min(ts,excluded.ts),f{cam}=excluded.f{cam},t{cam}=excluded.t{cam},
            s{cam}=coalesce(s{cam},excluded.s{cam}),
            n{cam}=excluded.n{cam},m{cam}=excluded.m{cam}
            WHERE n{cam} IS NULL AND (s{cam} IS NULL OR excluded.s{cam} IS NULL OR s{cam}=excluded.s{cam})
            AND (f{cam} IS NULL OR
            (f{cam}=excluded.f{cam} AND t{cam}=excluded.t{cam}))""",
            (key, ts, frame, ts, seq, len(detections), metrics))
        if cur.rowcount != 1:
            raise ValueError("conflicting camera frame and pair id")
        for box in detections:
            det, cls = _identifier(box["det_id"]), _identifier(box["class_id"])
            lid, gid = box.get("local_id"), box.get("global_id")
            if lid is not None:
                _identifier(lid)
            if gid is not None:
                _identifier(gid)
                if not gid or not lid or cls != 0:
                    raise ValueError("global ID requires a tracked person")
            x1, y1, x2, y2 = map(_number, box["det_xyxy"])
            score = _number(box["score"])
            width, height = self.dimensions
            if cls >= len(self.labels) or not 0 <= score <= 1 or not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
                raise ValueError("invalid detection in source coordinates")
            self.db.execute("INSERT INTO boxes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (cam, frame, det, key, ts, cls, score, x1, y1, x2, y2, lid, gid, seq))
        if not self.single:
            self._link(cam, frame)

    def _job(self, row: dict, cam: int, frame: int, *, pair: int | None = None, det: int | None = None) -> None:
        """Index only recorded worker intervals. Older logs can lack both endpoints."""
        if self.single or "core" not in row:
            return
        core = _identifier(row["core"])
        if det is None:
            if not {"dispatched_ms", "detected_ms"} <= row.keys():
                return
            start, end = _number(row["dispatched_ms"]), _number(row["detected_ms"])
            wait, run = row.get("queue_ms"), row.get("rknn_run_ms")
        else:
            if not {"completed_ms", "osnet_ms"} <= row.keys():
                return
            end = _number(row["completed_ms"])
            start = end - _number(row["osnet_ms"])
            wait, run = row.get("osnet_queue_ms"), None
        if (core > 2 or det is not None and core != 2 or not 0 <= start <= end <= 2**53-1
                or wait is not None and _number(wait) < 0 or run is not None and _number(run) < 0):
            raise ValueError("invalid dual worker timing")
        counted = row.get("counted")
        self.db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (core, start, end, cam, frame, pair, det, wait,
                         counted if isinstance(counted, bool) else None, run))

    def dispatch(self, start: int | None, width: int) -> dict:
        """A bounded slice of application wall time. Each worker executes one job at a time."""
        if self.single or width not in (200, 500, 1000) or (start is not None and start < -1):
            raise ValueError("仅支持双路任务，窗口为 200、500 或 1000 ms")
        origin, last = self.db.execute("SELECT (SELECT min(t) FROM jobs), (SELECT max(finished) FROM jobs)").fetchone()
        if origin is None:
            return {"jobs": [], "total_ms": 0}
        total = math.ceil(last - origin)
        if start is None:
            # Show an actual counted ReID job first if possible. A start of -1 follows the tail.
            anchor = self.db.execute("SELECT min(t) FROM jobs WHERE det IS NOT NULL AND counted=1").fetchone()[0]
            start = max(0, int(anchor - origin - width / 3)) if anchor is not None else 0
        limit = max(0, total - width)
        start = min(start, limit) if start >= 0 else limit
        left = origin + start
        # Only one earlier job per core can straddle the left edge. Bound the
        # range scan even when a malformed log claims thousands of tasks per ms.
        tasks = self.db.execute("""
            WITH visible AS (
                SELECT * FROM jobs WHERE t>=:left AND t<:right ORDER BY t LIMIT 257
            ), prior AS (
                SELECT * FROM jobs WHERE finished>:left AND rowid IN (
                    SELECT (SELECT rowid FROM jobs WHERE core=c AND t<:left ORDER BY t DESC LIMIT 1)
                    FROM (SELECT 0 AS c UNION ALL SELECT 1 UNION ALL SELECT 2)
                )
            )
            SELECT j.core, j.cam, j.frame, coalesce(j.pair_id,b.p) AS pair, j.det,
                   j.t-:origin AS start_ms, j.finished-j.t AS duration_ms,
                   j.waited AS queue_ms, j.run_ms, j.counted
            FROM (SELECT * FROM prior UNION ALL SELECT * FROM visible) AS j
            LEFT JOIN boxes b ON b.cam=j.cam AND b.frame=j.frame AND b.det=j.det
            ORDER BY j.t,j.core LIMIT 257""", {"origin": origin, "left": left, "right": left + width}).fetchall()
        return {"start_ms": start, "width_ms": width, "total_ms": total, "truncated": len(tasks) > 256,
                "jobs": [dict(task) for task in tasks[:256]]}

    def _link(self, cam: int, frame: int) -> None:
        # The association writer may run first. A stale result must never
        # recolor a different observation whose local ID happens to match.
        links = self.db.execute("""SELECT l.*, b.cls, b.seq AS source, b.lid AS track, b.ts AS stamp,
            b.score AS confidence,b.x1 AS left,b.y1 AS top,b.x2 AS right,b.y2 AS bottom
            FROM links l JOIN boxes b USING(cam,frame,det) WHERE l.cam=? AND l.frame=?""", (cam, frame))
        for link in links:
            if (link["cls"] != 0 or not link["gid"] or not link["lid"] or any(
                link[x] != link[y] for x, y in (("seq", "source"), ("ts", "stamp"), ("lid", "track"),
                ("score", "confidence"), ("x1", "left"), ("y1", "top"), ("x2", "right"), ("y2", "bottom")))):
                raise ValueError("association and source observation disagree")
            self.db.execute("UPDATE boxes SET gid=? WHERE cam=? AND frame=? AND det=?",
                            (link["gid"], cam, frame, link["det"]))

    def refresh(self, budget: int = 1800) -> bool:
        """Index a bounded chunk per poll. Return True if more bytes remain."""
        pending = False
        positions = self.positions.copy()
        digest = self.indexed_events.copy()
        with self.db:
            for kind, path in self.files.items():
                if self.review:
                    stat = path.stat()
                    if (stat.st_ino, stat.st_ctime_ns) != (self.review_stat.st_ino, self.review_stat.st_ctime_ns):
                        raise ValueError("复核期间原生帧记录已被修改")
                if not path.exists():
                    if positions[kind] or (kind == "events" and self.prediction):
                        raise ValueError("已索引的帧记录已被移除")
                    continue
                if (not path.resolve().is_relative_to(self.directory) or
                        path.is_symlink() or not path.is_file()):
                    raise ValueError("unavailable event log")
                with path.open("rb") as stream:
                    stat = os.fstat(stream.fileno())
                    if kind == "events" and self.prediction:
                        # The digest includes bytes from earlier requests. Pin the
                        # file from the first chunk, including an indexed prefix
                        # that was edited in place while the tail was pending.
                        if self.completed_events is None:
                            self.completed_events = stat
                        elif (not os.path.samestat(stat, self.completed_events)
                              or stat.st_ctime_ns != self.completed_events.st_ctime_ns):
                            raise ValueError("已完结的帧记录发生变化")
                    if stat.st_size < positions[kind]:
                        raise ValueError("event log truncated during replay")
                    stream.seek(positions[kind])
                    for _ in range(budget):
                        if self.stop and self.stop.is_set():
                            raise InterruptedError("回放索引已中止")
                        row = _line(stream, consume=digest.update if kind == "events" else None,
                                    static=kind == "events" and self.prediction is not None)
                        if row is None:
                            break
                        if kind == "events":
                            if self.single:
                                self._single(row)
                            else:
                                self._event(row)
                        else:
                            self._pair(row)
                        positions[kind] = stream.tell()
                    else:
                        pending |= bool(stream.peek(1))
                    if kind == "events" and self.prediction:
                        if stat.st_ctime_ns != os.fstat(stream.fileno()).st_ctime_ns:
                            raise ValueError("已完结的帧记录发生变化")
                        if positions[kind] == stat.st_size and digest.hexdigest() != self.prediction:
                            raise ValueError("帧记录与实验预测摘要不符")
        self.indexed_events = digest
        self.positions = positions
        self._caught_up = not pending
        return pending

    def _ring(self) -> list[int]:
        frames = self.directory / "frames"
        latest = frames / "latest.json"
        if not latest.is_file() or not _within(latest, self.roots):
            return []
        # The native writer commits latest.json after both JPEGs are visible.
        with latest.open("rb") as stream:
            committed = _identifier(parse_object(stream.read(65536), "latest")["pair_id"])
        ids = []
        for path in frames.glob("*-0.jpg"):
            name = path.stem[:-2]
            if (name.isdecimal() and int(name) <= committed
                    and (self.single or (frames / f"{name}-1.jpg").is_file())):
                ids.append(int(name))
        # JPEG publication may precede the log writer. A frame dropped further
        # downstream has no output snapshot to display or step through.
        if not ids:
            return []
        if len(ids) > 122:
            raise ValueError("unexpectedly large Web frame cache")
        keys = ",".join("?" * len(ids))
        return [r[0] for r in self.db.execute(f"SELECT k FROM pairs WHERE k IN ({keys}) ORDER BY k", ids)]

    def picture(self, pair: int, camera: int) -> bytes:
        if camera not in (0, 1) or (camera == 1 and self.single):
            raise ValueError("invalid camera")
        record = self.db.execute(f"SELECT f{camera},s{camera} FROM pairs WHERE k=?", (pair,)).fetchone()
        if not record or record[0] is None:
            raise FileNotFoundError("no original frame for this camera")
        frame = record[0]
        if self.review:
            path = self.review / f"{frame}.jpg"
            if path.is_symlink() or not path.resolve().is_relative_to(self.review):
                raise FileNotFoundError("file frame outside review")
        elif self.manifests:
            manifest = self.manifests[camera]
            if not _within(manifest, self.roots) or not manifest.is_file():
                raise FileNotFoundError("source manifest no longer available")
            previous = self.manifest_versions.get(manifest)
            if previous is not None:
                stat = manifest.stat()
                if (stat.st_ino, stat.st_ctime_ns) != (previous.st_ino, previous.st_ctime_ns):
                    raise ValueError("回放期间清单已被修改")
            current, offset = self.source_offsets[camera]
            if frame > current:
                with manifest.open("rb") as stream, self.db:
                    stream.seek(offset)
                    if offset == 0:
                        meta = _line(stream, static=True)
                        if not meta or meta.get("type") != "mjpeg_fixture" or (meta.get("width"), meta.get("height")) != (800, 600):
                            raise ValueError("unsupported source manifest")
                    while current < frame:
                        if self.stop and self.stop.is_set():
                            raise InterruptedError("读取回放清单已中止")
                        data = _line(stream, static=True)
                        if data is None:
                            raise FileNotFoundError("source frame not retained")
                        name = data["file"]
                        if not isinstance(name, str) or Path(name).name != name or not name.lower().endswith((".jpg", ".jpeg")):
                            raise ValueError("invalid source frame path")
                        current += 1
                        self.db.execute("INSERT INTO media VALUES (?,?,?,?)",
                                        (camera, current, name, _sequence(data["sequence"])))
                    self.source_offsets[camera] = (current, stream.tell())
            row = self.db.execute("SELECT name,seq FROM media WHERE cam=? AND frame=?", (camera, frame)).fetchone()
            if not row:
                raise FileNotFoundError("source frame unavailable")
            if record[1] is not None and record[1] != row["seq"]:
                raise ValueError("清单源帧号与检测记录不一致")
            path = manifest.parent / row[0]
        else:
            if pair not in self._ring():
                raise FileNotFoundError("frame not committed or evicted")
            path = self.directory / "frames" / f"{pair}-{camera}.jpg"
            if path.is_symlink() or not path.resolve().is_relative_to(self.directory):
                raise FileNotFoundError("camera frame outside selected run")
        if not _within(path, self.roots) or not path.is_file() or path.stat().st_size > MAX_IMAGE:
            raise FileNotFoundError("JPEG outside replay window")
        with path.open("rb") as stream:
            image = stream.read(MAX_IMAGE + 1)
        if not image.startswith(b"\xff\xd8") or len(image) > MAX_IMAGE:
            raise ValueError("not a valid MJPEG packet")
        if camera in self.frame_indexes:
            index, version = self.frame_indexes[camera]
            # File reviews use zero-based indices, native MJPEG uses one-based
            # capture frame IDs even when the V4L2 source sequence has gaps.
            ordinal = frame if self.review else frame - 1
            with index.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                if (ordinal < 0 or ordinal >= version.st_size // 32 or not os.path.samestat(stat, version)
                        or stat.st_ctime_ns != version.st_ctime_ns):
                    raise ValueError("逐帧校验文件已改变或帧号越界")
                stream.seek(ordinal * 32)
                if stream.read(32) != hashlib.sha256(image).digest():
                    raise ValueError("当前 JPEG 与本次实验不符，已停止叠加")
        return image

    def _page(self, records: list[sqlite3.Row], origin: float, ring: set[int]) -> list[dict]:
        frames = {}
        for row in records:
            key = row["k"]
            channels = []
            for i in range(1 if self.single else 2):
                ts = row[f"t{i}"]
                channels.append({"frame": row[f"f{i}"], "timestamp": ts,
                                 "source_sequence": _web_sequence(row[f"s{i}"]),
                                 "image": ts is not None and (bool(self.manifests or self.review) or key in ring),
                                 "stats": json.loads(row[f"m{i}"] or "null"), "boxes": []})
                if self.single:
                    stats = self.db.execute("SELECT stats FROM single_stats WHERE frame=?", (key,)).fetchone()
                    if stats:
                        channels[0]["stats"].update(json.loads(stats[0]))
            frames[key] = {"key": key, "ms": round(row["ts"]-origin, 3), "channels": channels}
        if frames:
            args = ",".join("?" * len(frames))
            for b in self.db.execute(f"SELECT * FROM boxes WHERE p IN ({args}) ORDER BY p,cam,det", tuple(frames)):
                boxes = frames[b["p"]]["channels"][b["cam"]]["boxes"]
                boxes.append({"det": b["det"], "class": self.labels[str(b["cls"])], "score": round(b["score"], 4),
                              "xyxy": [round(b[k], 2) for k in ("x1","y1","x2","y2")],
                              "lid": b["lid"], "gid": b["gid"]})
        return list(frames.values())

    def page(self, start: int, size: int, seek: int | None = None, live: bool = False) -> dict:
        """Paging uses ordinal offsets. Stable keys, not offsets, address images and events."""
        pending = self.refresh()
        n, origin, end = self.db.execute("""SELECT (SELECT count(*) FROM pairs),
             (SELECT min(ts) FROM pairs),(SELECT max(ts) FROM pairs)""").fetchone()
        # The LRU can evict a recording between two user actions. A partially
        # rebuilt index is not a new end-of-file or the current live frame.
        outside = seek is None and (start < 0 or (start > 0 and start + size > n))
        # A valid JPEG does not establish that the overlaid predictions are
        # authentic. Only serve a sealed log after checking its entire digest.
        if pending and (self.prediction or live or outside or (seek is not None and not n)):
            raise PagePending()
        if not n:
            return {"frames": [], "total": 0, "indexing": pending, "bins": []}
        originals = bool(self.manifests or self.review)
        ring = [] if self.review or (self.manifests and not live) else self._ring()
        if live and ring:
            # A pair may be published before either asynchronous detection is ready.
            row = self.db.execute("""SELECT k FROM pairs WHERE k<=? AND n0 IS NOT NULL
                AND (? OR n1 IS NOT NULL) AND k IN (""" + ",".join("?" * len(ring)) + ") ORDER BY k DESC LIMIT 1",
                (ring[-1], self.single, *ring)).fetchone()
            seek = row[0] if row and row[0] >= ring[-min(4, len(ring))] else ring[-1]
        if start < 0 and ring and seek is None:
            seek = ring[0]
        if seek is not None:
            if not self.db.execute("SELECT 1 FROM pairs WHERE k=?", (seek,)).fetchone():
                if pending:
                    raise PagePending()
                raise FileNotFoundError("frame not indexed")
            start = self.db.execute("SELECT count(*) FROM pairs WHERE k<?", (seek,)).fetchone()[0]
        elif start < 0 or live:
            start = max(n - size, 0)
        start = min(start, n - 1)
        records = self.db.execute("SELECT * FROM pairs ORDER BY k LIMIT ? OFFSET ?", (size, start)).fetchall()
        width = max(1, math.ceil(n / 110))
        now = time.monotonic()
        if self.bin_width != width or (self.positions != self.bin_positions and
                                       (not live or now - self.bin_updated >= .75)):
            self.bins = [round(row[0], 1) if row[0] is not None else None for row in self.db.execute("""
                SELECT avg(amount) FROM (
                    SELECT (row_number() OVER(ORDER BY k)-1)/? AS bucket,
                    CASE WHEN n0 IS NOT NULL OR n1 IS NOT NULL THEN coalesce(n0,0)+coalesce(n1,0) END AS amount
                    FROM pairs) GROUP BY bucket ORDER BY bucket""", (width,))]
            self.bin_width, self.bin_positions, self.bin_updated = width, self.positions, now
        return {"total": n, "start": start, "origin": origin, "duration_ms": end-origin,
                "frames": self._page(records, origin, set(ring)), "bins": self.bins, "bin_size": width,
                "indexing": pending, "legacy": self.legacy, "originals": originals,
                "dimensions": self.dimensions, "jpeg_dimensions": self.jpeg_dimensions,
                "retained": len(ring) if not originals else None,
                "frame_integrity": len(self.frame_indexes) == (1 if self.single else 2) if originals else None,
                "same_source": self.same_source or self._same_digest(self.meta.get("sources", []), "source_sha256"),
                "single": self.single, "available": ring if not originals else [],
                "calibrated": self.ground is not None, "reid": self.meta.get("reid"),
                "schedule": self.meta.get("schedule"), "tolerance_ms": self.meta.get("sync_tolerance_ms"),
                "fps": [s.get("negotiated_fps") for s in self.meta.get("sources", [])]}

    def trajectory(self, camera: int | None, lid: int | None, gid: int | None, *,
                   pair: int | None = None, det: int | None = None) -> dict:
        exact = pair is not None or det is not None
        resolved_gid = None
        if gid is not None:
            if camera is not None or lid is not None or exact:
                raise ValueError("global track queries accept gid only")
            predicate, values = "gid=?", (_identifier(gid),)
        elif type(camera) is int and camera in (0, 1) and lid is not None:
            predicate, values = "cam=? AND lid=?", (camera, _identifier(lid))
            if exact:
                if pair is None or det is None:
                    raise ValueError("an observation requires camera, lid, pair and det")
                # Resolve only the selected detection. An OSNet result may arrive
                # after the person has already left the originating camera.
                selected = self.db.execute("""SELECT gid FROM boxes
                    WHERE cam=? AND lid=? AND p=? AND det=?""",
                    (*values, _identifier(pair), _identifier(det))).fetchone()
                if selected is None:
                    raise FileNotFoundError("selected observation not found")
                resolved_gid = selected[0]
        else:
            raise ValueError("specify global identity or both camera and local track")
        stats = self.db.execute(f"""SELECT min(p),max(p),min(ts),max(ts),avg(score),count(*)
            FROM boxes WHERE {predicate}""", values).fetchone()
        if not stats[5]:
            raise FileNotFoundError("no observations")
        stride = max(1, math.ceil(stats[5]/1600))
        # Find gaps before decimation. Multiplying the gap threshold by the
        # stride can otherwise draw a path through an interval with no evidence.
        query = f"""WITH observations AS (
            SELECT p,cam,ts,(x1+x2)/2 AS x,y2 AS y,
              lag(ts) OVER (PARTITION BY cam ORDER BY p) AS prev,
              row_number() OVER (PARTITION BY cam ORDER BY p) AS rn,
              count(*) OVER (PARTITION BY cam) AS num FROM boxes WHERE {predicate}
        ), paths AS (
            SELECT *,sum(CASE WHEN ts-prev>? THEN 1 ELSE 0 END)
              OVER (PARTITION BY cam ORDER BY p) AS segment FROM observations
        ) SELECT p,cam,ts,x,y,segment FROM paths
            WHERE (rn-1)%?=0 OR rn=num ORDER BY p,cam"""
        points = []
        for p, cam, ts, x, y, segment in self.db.execute(query, (*values, GAP_MS, stride)):
            ground = self.ground.project(cam, x, y) if self.ground else None
            points.append([p, cam, ts, round(x, 2), round(y, 2), ground, segment])
        result = {"first": stats[0], "last": stats[1], "duration_ms": stats[3]-stats[2],
                  "score": stats[4], "count": stats[5], "stride": stride, "points": points,
                  "dimensions": self.dimensions, "bounds": self.ground.bounds if self.ground else None}
        if exact:
            result["resolved_gid"] = resolved_gid
        return result

    def scored_links(self, links: list[dict], prediction: str, *, group: str = "", outcome: str = "",
                     offset: int = 0, limit: int = 40) -> dict:
        """Resolve the two annotated source sequences independently of pair order."""
        if self.single or not self.manifests or self.indexed_events.hexdigest() != prediction:
            raise ValueError("评分未匹配当前回放记录")
        if outcome not in ("", "correct", "wrong", "missing") or not 0 <= offset <= 2**53-1:
            raise ValueError("invalid identity check filter")
        if group and not re.fullmatch(r"[a-z0-9_-]{1,48}", group):
            raise ValueError("invalid identity check group")
        filtered = [link for link in links if (not group or link["group"] == group)
                    and (not outcome or link["status"] == outcome)]
        # Only annotated replays need this index. Keep the regular live path
        # independent of the additional per-source lookup.
        for cam in range(2):
            self.db.execute(f"CREATE INDEX IF NOT EXISTS by_seq_{cam} ON pairs(s{cam})")
        origin = self.db.execute("SELECT min(ts) FROM pairs").fetchone()[0]

        def endpoint(link: dict, side: str) -> dict:
            camera, sequence = link[side]
            cam, seq = _identifier(camera), _sequence(sequence)
            if cam > 1:
                raise ValueError("invalid camera in identity check")
            gid = link.get("gid_" + side)
            if gid is not None:
                _identifier(gid)
            rows = self.db.execute(f"SELECT k,t{cam} FROM pairs WHERE s{cam}=? LIMIT 2", (seq,)).fetchall()
            if len(rows) > 1:
                raise ValueError("标注帧序号对应了多个观测")
            result = {"cam": cam, "seq": _web_sequence(seq), "gid": gid, "p": None, "ms": None}
            reason = link.get("missing_" + side)
            if reason in ("no_frame", "no_box", "no_local_id", "no_global_id", "assignment_conflict"):
                result["missing"] = reason
            if rows:
                result.update(p=rows[0][0], ms=round(rows[0][1]-origin, 3))
            return result

        items = [{"a": endpoint(link, "a"), "b": endpoint(link, "b"), "status": link["status"],
                  "group": link["group"], "expect_same": link["expect_same"]}
                 for link in filtered[offset:offset+limit]]
        return {"items": items, "total": len(filtered), "offset": offset, "limit": limit}

    def events(self, gid: int | None = None, offset: int = 0, limit: int = 80,
               event_type: str = "all") -> dict:
        """Association evidence and explicitly derived visibility intervals.

        A gap indicates missing *observations*. It does not prove physical disappearance.
        The first observation in another camera is only called a handoff candidate
        if the other view was measured through the end of the matching window
        and had no observation of this identity within GAP_MS of this timestamp.
        """
        if event_type not in ("all", "association", "cross", "gap", "anomaly"):
            raise ValueError("invalid event filter")
        origin, end, last_a, last_b = self.db.execute("""
            SELECT min(ts), max(ts), max(CASE WHEN n0 IS NOT NULL THEN t0 END),
                   max(CASE WHEN n1 IS NOT NULL THEN t1 END) FROM pairs
        """).fetchone()
        if origin is None:
            return {"items": [], "total": 0}
        # During capture a detection may still be in flight. Once the complete
        # prediction log is verified, a missing result at the tail is final too.
        settled = (not self.legacy and self._caught_up and self.prediction is not None
                   and self.indexed_events.hexdigest() == self.prediction)
        query = """
        WITH observations AS (
            SELECT cam,frame,det,lid,gid,p,ts,
              lag(ts) OVER (PARTITION BY cam,lid ORDER BY ts) previous,
              lead(ts) OVER (PARTITION BY cam,lid ORDER BY ts) following
            FROM boxes WHERE lid IS NOT NULL
        ), linked AS (
            SELECT l.cam, l.lid, l.gid, l.ts, b.p, l.method, l.similarity, l.age, l.osnet,
              row_number() OVER(PARTITION BY l.cam,l.gid,l.lid ORDER BY l.ts) AS sample,
              (SELECT max(o.ts) FROM boxes o WHERE o.gid=l.gid AND o.cam=1-l.cam AND o.ts<=l.ts
               AND (o.ts<l.ts OR o.cam<l.cam)) AS other
            FROM links l JOIN boxes b USING(cam,frame,det,lid,gid)
        ), events AS (
            SELECT CASE WHEN sample=1 AND other IS NOT NULL THEN
                    CASE WHEN ts-other>:gap AND
                        (CASE cam WHEN 0 THEN :last_b ELSE :last_a END)>=ts+:gap AND NOT EXISTS (
                        SELECT 1 FROM boxes later WHERE later.gid=linked.gid
                        AND later.cam=1-linked.cam AND later.ts BETWEEN linked.ts AND linked.ts+:gap
                    ) THEN 'handoff' ELSE 'cross' END
                    WHEN sample=1 THEN 'identity' ELSE 'association' END AS kind,
                   cam,lid,gid,p,ts,method,similarity,age,osnet FROM linked
            UNION ALL
            SELECT 'lost',cam,lid,gid,p,ts,NULL,NULL,NULL,NULL FROM observations
              WHERE coalesce(following,:end)-ts>:gap
            UNION ALL
            SELECT 'return',cam,lid,gid,p,ts,NULL,NULL,NULL,NULL FROM observations WHERE ts-previous>:gap
            UNION ALL
            SELECT 'missing',0,NULL,NULL,k,coalesce(t0,ts),NULL,NULL,NULL,NULL
              FROM pairs WHERE NOT :single AND n0 IS NULL AND (:settled OR coalesce(t0,ts)<:end-:gap)
            UNION ALL
            SELECT 'missing',1,NULL,NULL,k,coalesce(t1,ts),NULL,NULL,NULL,NULL
              FROM pairs WHERE NOT :single AND n1 IS NULL AND (:settled OR coalesce(t1,ts)<:end-:gap)
        )
        SELECT *,count(*) OVER() total FROM events
        WHERE (:gid IS NULL OR gid=:gid) AND
          (:filter='all' OR (:filter='cross' AND kind IN ('cross','handoff')) OR
           (:filter='gap' AND kind IN ('lost','return')) OR
           (:filter='anomaly' AND kind IN ('lost','missing')) OR
           (:filter='association' AND kind IN ('identity','cross','handoff','association')))
        ORDER BY ts,cam,p LIMIT :limit OFFSET :offset
        """
        rows = self.db.execute(query, {"gap": GAP_MS, "end": end, "gid": gid, "filter": event_type, "single": self.single,
                                       "limit": limit, "offset": offset, "settled": settled,
                                       "last_a": last_a, "last_b": last_b}).fetchall()
        items = []
        for row in rows:
            event = {**dict(row), "ms": round(row["ts"] - origin, 3)}
            if row["kind"] in {"cross", "handoff"}:
                # The threshold and the similarity concern the gallery, which may
                # contain several crops. This is the last observation, not the embedding.
                other = self.db.execute("""SELECT p,cam,lid,ts,x1,y1,x2,y2 FROM boxes
                    WHERE gid=? AND cam=? AND ts<=? AND (ts<? OR cam<?)
                    ORDER BY ts DESC,p DESC LIMIT 1""", (row["gid"], 1-row["cam"], row["ts"],
                                                        row["ts"], row["cam"])).fetchone()
                if other:
                    event["previous_view"] = {"p": other["p"], "cam": other["cam"], "lid": other["lid"],
                                              "ms": round(other["ts"]-origin, 3),
                                              "xyxy": [other[k] for k in ("x1", "y1", "x2", "y2")]}
            items.append(event)
        return {"total": rows[0]["total"] if rows else 0, "gap_ms": GAP_MS, "offset": offset,
                "items": items}
