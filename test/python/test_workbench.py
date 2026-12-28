"""Protocol fixtures only. These tests measure no camera or model performance."""
from __future__ import annotations

import io
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from edgevision import experiments, media
from edgevision.device import sample_tail
from edgevision.experiment_reports import score_name
from edgevision.ground import GroundMap
from edgevision.replay import Replay
from edgevision.workbench import Busy, Indexing, Workbench


def emit(path: Path, *events: dict) -> None:
    with path.open("a", encoding="utf-8") as output:
        for event in events:
            print(json.dumps(event), file=output)


def frame(cam: int, key: int, ts: float, *, label: int = 7, gid: int | None = None) -> dict:
    return {"type": "detection", "camera_id": cam, "frame_id": key, "source_sequence": 10+key,
            "pair_id": key, "timestamp_ms": ts, "detections": [
                {"det_id": 0, "local_id": label, "global_id": gid,
                 "det_xyxy": [10, 20, 30, 80], "class_id": 0, "score": .88}]}


def association(detection: dict) -> dict:
    result = dict(detection)
    result.update(result.pop("detections")[0])
    result.update(type="association", global_id=41, method="gallery", similarity=.91)
    return result


class TestData(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.runs = self.root / "runs"
        self.record = self.run_directory("first")
        self.output = self.record / "output"
        self.events = self.output / "events.jsonl"
        self.images = self.output / "frames"
        self.images.mkdir()
        self.jpeg = b"\xff\xd8\x00\x00\xff\xd9"  # transport test only
        self.file = self.root / "frame.jpg"
        self.file.write_bytes(self.jpeg)
        self.manifest = self.root / "manifest.jsonl"
        emit(self.manifest, {"type": "mjpeg_fixture", "width": 800, "height": 600, "negotiated_fps": 30},
             {"file": "frame.jpg", "sequence": 11, "timestamp_ms": 0.})
        self.manifest.write_bytes(self.manifest.read_bytes().rstrip())

    def run_directory(self, name: str) -> Path:
        run = self.runs / name
        (run / "output").mkdir(parents=True)
        record = {"run_id": name, "status": "completed", "origin": "native", "kind": "dual-replay",
                  "inputs": [str(self.root / "manifest.jsonl")]*2, "metrics": {}}
        (run / "run.json").write_text(json.dumps(record))
        return run

    def reader(self, *, single: bool = False, manifests: bool = False) -> Replay:
        db = Replay(self.output, [self.manifest]*(1 if single else 2) if manifests else [],
                    (self.root,), single=single)
        self.addCleanup(db.close)
        return db

    def studio(self) -> Workbench:
        workbench = Workbench(self.runs, sources=(self.root,))
        self.addCleanup(workbench.close)
        return workbench


class ReplayTest(TestData):
    def test_dispatch_uses_worker_wall_time_even_when_links_arrive_first(self) -> None:
        first = dict(frame(0, 1, 100), core=0, dispatched_ms=125, detected_ms=172, queue_ms=12,
                     rknn_run_ms=32, counted=True)
        job = dict(association(first), core=2, completed_ms=235, osnet_ms=9, osnet_queue_ms=50, counted=True)
        later = dict(frame(1, 2, 500), core=1, dispatched_ms=540, detected_ms=582, counted=True)
        emit(self.events, job, later, first)
        studio = self.studio()
        view = studio.inspect("first", "dispatch", start=40, width=200)
        self.assertEqual((view["start_ms"], view["total_ms"]), (40, 457))
        self.assertEqual([j["core"] for j in view["jobs"]], [0, 2])
        a, b = view["jobs"]
        self.assertEqual((a["duration_ms"], a["start_ms"], a["run_ms"], a["counted"]), (47, 0, 32, 1))
        self.assertEqual(a["counted"], b["counted"])
        self.assertEqual((b["start_ms"], b["duration_ms"], b["queue_ms"], b["pair"]), (101, 9, 50, 1))
        self.assertEqual(studio.inspect("first", "dispatch", start=-1, width=200)["jobs"][0]["cam"], 1)
        self.assertEqual(studio.inspect("first", "dispatch", start=47, width=200)["jobs"][0]["core"], 2)
        self.assertEqual(studio.inspect("first", "dispatch", start=None, width=200)["start_ms"], 34)

    def test_dispatch_has_bounded_windows_and_never_invents_duration(self) -> None:
        data = self.reader()
        data._event(frame(0, 1, 2))
        self.assertFalse(data.dispatch(None, 500)["jobs"])
        for i in range(2, 273):
            data._event(dict(frame(0, i, i), core=0, dispatched_ms=i, detected_ms=i+.5))
        result = data.dispatch(0, 500)
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["jobs"]), 256)
        with self.assertRaises(ValueError):
            data.dispatch(0, 0)
        with self.assertRaises(ValueError):
            data._event(dict(frame(1, 7, 6), core=1, dispatched_ms=7, detected_ms=5))

    def test_frame_hashes_check_bytes_after_first_display(self) -> None:
        emit(self.events, frame(0, 1, 0), frame(1, 1, 0))
        meta = json.loads((self.record / "run.json").read_text())
        index = self.record / "source-0.sha256"
        index.write_bytes(hashlib.sha256(self.jpeg).digest())
        source = {"sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(), "frames": 1,
                  "jpeg_sequence_sha256": hashlib.sha256(index.read_bytes()).hexdigest()}
        meta.update(fingerprint={"inputs": [source, source]}, frame_indexes=True)
        (self.record / "run.json").write_text(json.dumps(meta))
        studio = self.studio()
        self.assertTrue(studio.inspect("first", "page", start=0, size=1)["frame_integrity"])
        self.assertEqual(studio.inspect("first", "picture", pair=1, camera=1), self.jpeg)
        self.file.write_bytes(self.jpeg[:2] + b"xy" + self.jpeg[4:])
        with self.assertRaisesRegex(ValueError, "JPEG"):
            studio.inspect("first", "picture", pair=1, camera=0)
        index.write_bytes(hashlib.sha256(self.file.read_bytes()).digest())
        with self.assertRaisesRegex(ValueError, "逐帧校验文件"):
            studio.inspect("first", "picture", pair=1, camera=0)
        with self.assertRaisesRegex(ValueError, "素材指纹"):
            self.studio().inspect("first", "page", start=0, size=1)
        index.unlink()
        with self.assertRaisesRegex(ValueError, "逐帧校验文件缺失"):
            self.studio().inspect("first", "page", start=0, size=1)

    def test_same_source_kept_for_different_replay_offsets(self) -> None:
        other = self.root / "shifted.jsonl"
        other.write_text(self.manifest.read_text().replace('"timestamp_ms": 0.0', '"timestamp_ms": 8.0'))
        sources = [{"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    "jpeg_sequence_sha256": hashlib.sha256(self.jpeg).hexdigest()}
                   for p in (self.manifest, other)]
        self.assertNotEqual(sources[0]["sha256"], sources[1]["sha256"])
        emit(self.events, frame(0, 1, 0), frame(1, 1, 8))
        for equal in (True, False):
            if not equal:
                sources[1]["jpeg_sequence_sha256"] = "d" * 64
            reader = Replay(self.output, [self.manifest, other], (self.root,), sources=sources)
            self.addCleanup(reader.close)
            self.assertEqual(reader.page(0, 1)["same_source"], equal)

    def test_trace_cache_observes_versions_and_bounds(self) -> None:
        studio = self.studio()
        trace = self.output / "trace"
        trace.mkdir()
        (trace / "config.json").write_text("{}")
        path = trace / "trace.bin"
        path.write_bytes(b"fixture")
        with patch("edgevision.workbench.analyze_trace", return_value={}) as analyze:
            studio.trace("first", 1)
            cache = studio._trace
            studio.trace("first", 2)
            self.assertEqual(analyze.call_count, 1)
            path.write_bytes(b"updated fixture")
            studio.trace("first", 1)
            self.assertEqual(analyze.call_count, 2)
            self.assertTrue(cache.file.closed)
            with studio._trace_lock, self.assertRaises(Indexing):
                studio.trace("first", 2)
            with path.open("r+b") as stream:
                stream.truncate((96 << 20)+1)
            with self.assertRaisesRegex(ValueError, "96 MiB"):
                studio.trace("first", 2)
            cache = studio._trace
            studio.close()
            self.assertTrue(cache.file.closed)
            self.assertIsNone(studio._trace)

    def test_trace_concurrent_seek_can_retry_the_same_index(self) -> None:
        studio = self.studio()
        trace = self.output / "trace"
        trace.mkdir()
        (trace / "config.json").write_text("{}")
        (trace / "trace.bin").write_bytes(b"fixture")

        def scan(folder, *, stop, emit):
            emit({"frame_id": 1})
            with self.assertRaises(Indexing):
                studio.trace("first", 42)
            emit({"frame_id": 42})
            return {}

        with patch("edgevision.workbench.analyze_trace", side_effect=scan) as analyze:
            self.assertEqual(studio.trace("first", 1)["frames"], [{"frame_id": 1}])
            self.assertEqual(studio.trace("first", 42)["frames"], [{"frame_id": 42}])
            self.assertEqual(analyze.call_count, 1)

    def test_trace_hash_checked_even_if_it_appears_after_first_read(self) -> None:
        studio = self.studio()
        trace = self.output / "trace"
        trace.mkdir()
        files = ("config.json", "trace.bin")
        for name in files:
            (trace / name).write_bytes(b"data")
        with patch("edgevision.workbench.analyze_trace", return_value={}):
            self.assertFalse(studio.trace("first", 1)["verified"])
            path = self.record / "run.json"
            record = json.loads(path.read_text())
            record["trace_sha256"] = {name: hashlib.sha256(b"data").hexdigest() for name in files}
            path.write_text(json.dumps(record))
            self.assertTrue(studio.trace("first", 1)["verified"])
            (trace / "trace.bin").write_bytes(b"edit")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                studio.trace("first", 1)
            self.assertIsNone(studio._trace)

    def test_trace_in_progress_and_failed_scan_are_not_cached(self) -> None:
        studio = self.studio()
        trace = self.output / "trace"
        trace.mkdir()
        (trace / "config.json").write_text("{}")
        path = trace / "trace.bin"
        path.write_bytes(b"fixture")

        def grow(folder, *, stop, emit):
            emit({"frame_id": 42, "terminal_ms": 17})
            path.write_bytes(b"updated fixture")
            return {"diagnostics": ["missing footer"]}

        with patch("edgevision.workbench.analyze_trace", side_effect=grow):
            self.assertEqual(studio.trace("first", 42)["frames"][0]["terminal_ms"], 17)
            self.assertIsNone(studio._trace)
        with self.assertRaises(ValueError):
            studio.trace("first", 1)
        self.assertIsNone(studio._trace)

    def test_replay_rejects_mismatched_sequence_and_stale_manifest(self) -> None:
        emit(self.events, {**frame(0, 1, 10), "source_sequence": 2})
        record = json.loads((self.record / "run.json").read_text())
        digest = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        record["fingerprint"] = {"inputs": [{"sha256": digest}]*2}
        (self.record / "run.json").write_text(json.dumps(record))
        studio = self.studio()
        with self.assertRaisesRegex(ValueError, "源帧号"):
            studio.inspect("first", "picture", pair=1, camera=0)
        # An inconsistent source evicts the failed reader. Establish a new
        # verified snapshot before exercising the mid-playback version guard.
        self.assertEqual(studio.inspect("first", "page", start=0, size=1)["total"], 1)
        self.manifest.write_bytes(self.manifest.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError, "清单已被修改"):
            studio.inspect("first", "picture", pair=1, camera=0)
        with self.assertRaisesRegex(ValueError, "实验指纹"):
            self.studio().inspect("first", "page", start=0, size=1)

    def test_cold_start_and_eviction(self) -> None:
        first = frame(0, 1, 1000)
        emit(self.events, association(first), first)
        service = self.studio()
        for name in ("second", "third"):
            emit(self.run_directory(name) / "output/events.jsonl", first, association(first))
        for name in ("first", "second", "third", "first"):
            events = service.inspect(name, "events")
            self.assertEqual(events["total"], 1)
            self.assertEqual(events["items"][0]["gid"], 41)
            self.assertEqual(service.inspect(name, "picture", pair=1, camera=0), self.jpeg)
            self.assertEqual(service.inspect(name, "track", camera=None, lid=None, gid=41)["count"], 1)
        self.assertEqual(len(service._readers), 2)

    def test_running_reader_observes_atomic_completion_once(self) -> None:
        record = self.record / "run.json"
        meta = json.loads(record.read_text())
        record.write_text(json.dumps(meta | {"status": "running"}))
        first = frame(0, 1, 20)
        emit(self.events, first)
        studio = self.studio()
        with patch.object(studio, "output", wraps=studio.output) as load:
            self.assertEqual(studio.inspect("first", "page", start=0, size=1)["total"], 1)
            emit(self.events, association(first))
            self.assertEqual(studio.inspect("first", "events")["total"], 1)
            self.assertEqual(load.call_count, 1)
            meta["prediction_sha256"] = {"events.jsonl": hashlib.sha256(self.events.read_bytes()).hexdigest()}
            temporary = self.record / "new.json"
            temporary.write_text(json.dumps(meta))
            temporary.replace(record)
            self.assertEqual(studio.inspect("first", "picture", pair=1, camera=0), self.jpeg)
            self.assertEqual(studio.inspect("first", "events")["items"][0]["gid"], 41)
            self.assertEqual(load.call_count, 2)
            temporary.write_bytes(self.events.read_bytes().replace(b"0.88", b"0.22"))
            temporary.replace(self.events)
            with self.assertRaisesRegex(ValueError, "发生变化"):
                studio.inspect("first", "page", start=0, size=1)

    def test_reindex_never_redirects_seek_or_live_to_partial_tail(self) -> None:
        emit(self.events, *(frame(0, i, i*10) for i in range(1, 5)))
        studio = self.studio()
        refresh = Replay.refresh
        with patch.object(Replay, "refresh", lambda reader: refresh(reader, budget=1)):
            for count, options in enumerate(({"seek": 4}, {"start": 3}, {"live": True}), 1):
                with self.assertRaises(Indexing):
                    studio.inspect("first", "page", **({"start": 0, "size": 1} | options))
                with studio._reader("first") as reader:
                    self.assertEqual(reader.db.execute("SELECT count(*) FROM pairs").fetchone()[0], count)
            page = studio.inspect("first", "page", start=0, size=1, seek=4)
            self.assertEqual(page["frames"][0]["key"], 4)
            with self.assertRaises(FileNotFoundError):
                studio.inspect("first", "page", start=0, size=1, seek=5)

    def test_busy_scan_does_not_lock_another_recording(self) -> None:
        service = self.studio()
        for directory in (self.record, self.run_directory("second"), self.run_directory("third")):
            emit(directory / "output/events.jsonl", frame(0, 1, 0))
        entered, release = threading.Event(), threading.Event()

        def hold_reader() -> None:
            with service._reader("first"):
                entered.set()
                release.wait(4)

        worker = threading.Thread(target=hold_reader)
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertEqual(service.inspect("second", "picture", pair=1, camera=0), self.jpeg)
            with self.assertRaises(Indexing):
                service.inspect("first", "page", start=0, size=1)
            with service._reader("second"):
                with self.assertRaises(Indexing):
                    service.inspect("third", "page", start=0, size=1)
            self.assertTrue(worker.is_alive())
        finally:
            release.set()
            worker.join(2)
        self.assertEqual(len(service._readers), 2)
        self.assertFalse(service._reading)
        self.assertEqual(service.inspect("first", "page", start=0, size=1)["total"], 1)

    def test_tail_visibility_and_association_arriving_late(self) -> None:
        obs = frame(0, 1, 40)
        emit(self.events, {"type": "meta", "labels": ["行人"]}, obs)
        with self.events.open("ab") as output:
            output.write(json.dumps(association(obs)).encode())
        player = self.reader()
        first = player.page(0, 8)
        box = first["frames"][0]["channels"][0]["boxes"][0]
        self.assertEqual(box["class"], "行人")
        self.assertIsNone(box["gid"])
        with self.events.open("ab") as output:
            output.write(b"\n")
        self.assertEqual(player.page(0, 8)["frames"][0]["channels"][0]["boxes"][0]["gid"], 41)
        self.assertEqual(player.events(41)["items"][0]["similarity"], .91)
        self.assertEqual(player.events(99)["total"], 0)
        self.assertEqual(player.events(41, event_type="cross")["total"], 0)
        self.events.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "truncated"):
            player.refresh()

    def test_selected_observation_resolves_only_its_own_late_association(self) -> None:
        first = frame(0, 1, 10)
        emit(self.events, first, frame(0, 2, 50, gid=9), frame(1, 3, 100, gid=41))
        studio = self.studio()
        local = {"camera": 0, "lid": 7, "gid": None}
        selected = local | {"pair": 1, "det": 0}
        self.assertNotIn("resolved_gid", studio.inspect("first", "track", **local))
        self.assertIsNone(studio.inspect("first", "track", **selected)["resolved_gid"])
        emit(self.events, association(first))
        current = studio.inspect("first", "track", **selected)
        self.assertEqual((current["count"], current["resolved_gid"]), (2, 41))
        other = studio.inspect("first", "track", **(selected | {"pair": 2}))
        self.assertEqual(other["resolved_gid"], 9)
        track = studio.inspect("first", "track", camera=None, lid=None, gid=41)
        self.assertEqual([p[:2] for p in track["points"]], [[1, 0], [3, 1]])
        with self.assertRaises(FileNotFoundError):
            studio.inspect("first", "track", **(selected | {"det": 1}))
        for query in (local | {"pair": 1}, local | {"det": 0}, selected | {"gid": 41},
                      selected | {"camera": 1, "lid": None}, selected | {"pair": -1}):
            with self.assertRaises(ValueError):
                studio.inspect("first", "track", **query)

    def test_invalid_labels_and_inconsistent_association_never_recolor(self) -> None:
        data = frame(0, 1, 40)
        for key, bad in (("timestamp_ms", 2), ("local_id", 5), ("source_sequence", 8), ("score", .77),
                         ("det_xyxy", [1, 2, 3, 4])):
            self.events.write_text("")
            emit(self.events, association(data) | {key: bad}, data)
            reader = self.reader()
            with self.assertRaisesRegex(ValueError, "disagree"):
                reader.refresh()
            self.assertEqual(reader.positions["events"], 0)
            self.assertEqual(reader.db.execute("select count(*) from pairs").fetchone()[0], 0)
        self.events.write_text("")
        emit(self.events, {"type": "meta", "labels": [None]})
        with self.assertRaises(ValueError):
            self.reader().page(0, 1)

    def test_ring_only_emits_committed_images_with_visible_logs(self) -> None:
        for i in [1, 4, 5, 7]:
            for camera in (0, 1):
                (self.images / f"{i}-{camera}.jpg").write_bytes(self.jpeg)
        (self.images / "latest.json").write_text('{"pair_id":5}')
        for i in (1, 5, 7):
            emit(self.events, frame(0, i, i*33), frame(1, i, i*33+2))
        reader = self.reader()
        page = reader.page(0, 1, live=True)
        self.assertEqual(page["available"], [1, 5])
        self.assertEqual(page["frames"][0]["key"], 5)
        self.assertEqual(reader.picture(5, 0), self.jpeg)
        with self.assertRaises(FileNotFoundError):
            reader.page(0, 1, seek=4)
        with self.assertRaises(FileNotFoundError):
            reader.picture(7, 1)
        (self.images / "5-1.jpg").unlink()
        self.assertEqual(reader.page(0, 1)["available"], [1])
        with self.assertRaises(FileNotFoundError):
            reader.picture(5, 0)

    def test_single_schedule_prefers_explicit_worker_masks_over_default_mode(self) -> None:
        for masks, expected in (([1], "masks=1"), ([2, 1, 1], "masks=2,1,1"),
                                ([], "split"), (None, "split"), ([True], None)):
            with self.subTest(masks=masks):
                header = {"type": "camera_live", "num_classes": 10, "npu_mode": "split"}
                if masks is not None:
                    header["core_masks"] = masks
                self.events.write_text(json.dumps(header) + "\n")
                emit(self.events, {"type": "frame", "frame_id": 1, "sequence": 11,
                                   "timestamp_ms": 0, "tracks": []})
                page = self.reader(single=True, manifests=True).page(0, 1)
                self.assertEqual(page["schedule"], expected)

    def test_single_tracks_and_actual_detection_have_independent_clocks(self) -> None:
        emit(self.events, {"type": "camera_live", "num_classes": 10},
             {"type": "frame", "frame_id": 1, "sequence": 12, "timestamp_ms": 10, "prediction_ms": 3.5, "corrected_from_sequence": -1,
              "tracks": [{"track_id": 4, "class_id": 1, "bbox": [0, 0, 70, 100], "score": .8}],
              "stabilization": {"enabled": True, "roi": [40, 30, 720, 540], "total_ms": 7}},
             {"type": "detection", "frame_id": 1, "completed_ms": 55, "arrival_ms": 12, "worker": 2})
        reader = self.reader(single=True, manifests=True)
        obs = reader.page(0, 1)["frames"][0]["channels"][0]
        self.assertEqual(obs["stats"]["roi"], [40, 30, 720, 540])
        self.assertEqual(obs["stats"]["capture_to_detection_ms"], 43)
        self.assertEqual(obs["boxes"][0]["class"], "rider")
        self.assertEqual(obs["boxes"][0]["lid"], 4)
        with self.assertRaises(ValueError):
            reader.picture(1, 1)

    def test_verified_scored_links_follow_source_sequences_not_pair_ids(self) -> None:
        emit(self.events, frame(0, 8, 0, gid=4), frame(1, 8, 2, gid=2),
             frame(0, 21, 340, gid=5), frame(1, 21, 342, gid=9))
        meta = json.loads((self.record / "run.json").read_text())
        prediction = hashlib.sha256(self.events.read_bytes()).hexdigest()
        source = {"sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
                  "jpeg_sequence_sha256": hashlib.sha256(hashlib.sha256(self.jpeg).digest()).hexdigest()}
        meta.update(fingerprint={"inputs": [source, source]}, prediction_sha256={"events.jsonl": prediction})
        (self.record / "run.json").write_text(json.dumps(meta))
        binding = {"manifest_sha256": source["sha256"], "verified": True, "manifest_evidence": "experiment",
                   "jpeg_sequence_sha256": source["jpeg_sequence_sha256"]}
        score = {"mode": "global", "experiment_run_id": "first", "dataset": "protocol test",
                 "truth_sha256": "f"*64, "operating_point": {},
                 "input": {"sha256": prediction, "prediction_verified": True, "stretch": False,
                           "labeled_frames": 6, "missing_scored_as_empty": 2,
                           "source_binding": {"0": binding, "1": dict(binding)}},
                 "link_groups": {"occluded-same": {"correct": 0, "wrong": 1, "missing": 1}},
                 "links": [{"a": [0, 18], "b": [1, 31], "gid_a": 4, "gid_b": 9,
                            "group": "occluded-same", "expect_same": True, "status": "wrong"},
                           {"a": [1, 19], "b": [0, 18], "gid_a": None, "gid_b": 4,
                            "group": "occluded-same", "expect_same": True, "status": "missing"}]}
        folder = self.record / "quality"
        folder.mkdir()
        name = score_name(score)
        (folder / name).write_text(json.dumps(score))
        studio = self.studio()
        query = {"score": name, "group": "occluded-same", "outcome": "wrong"}
        page = studio.inspect("first", "checks", **query)
        self.assertEqual(page["total"], 1)
        self.assertEqual(page["items"][0]["a"], {"cam": 0, "seq": 18, "gid": 4, "p": 8, "ms": 0})
        self.assertEqual(page["items"][0]["b"], {"cam": 1, "seq": 31, "gid": 9, "p": 21, "ms": 342})
        missing = studio.inspect("first", "checks", score=name, outcome="missing")
        self.assertIsNone(missing["items"][0]["a"]["p"])
        for change in ({"score": "../" + name}, {"group": "<>"}, {"outcome": "bad"}):
            with self.assertRaises(ValueError):
                studio.inspect("first", "checks", **(query | change))
        score["input"]["source_binding"]["1"]["manifest_sha256"] = "b"*64
        changed = score_name(score)
        (folder / changed).write_text(json.dumps(score))
        with self.assertRaisesRegex(ValueError, "指纹"):
            studio.inspect("first", "checks", score=changed)
        # A score cannot authorize an event log edited after the native run.
        emit(self.events, frame(0, 22, 380))
        with self.assertRaisesRegex(ValueError, "摘要"):
            studio.inspect("first", "checks", **query)

    def test_index_checks_prediction_hash_incrementally(self) -> None:
        emit(self.events, frame(0, 1, 0), frame(1, 1, 0))
        digest = hashlib.sha256(self.events.read_bytes()).hexdigest()
        reader = Replay(self.output, [], (self.root,), prediction=digest)
        self.addCleanup(reader.close)
        self.assertTrue(reader.refresh(budget=1))
        self.assertFalse(reader.refresh(budget=1))
        self.assertEqual(reader.indexed_events.hexdigest(), digest)
        self.events.write_bytes(self.events.read_bytes().replace(b'"score": 0.88', b'"score": 0.22'))
        with self.assertRaisesRegex(ValueError, "发生变化"):
            reader.refresh()

    def test_sealed_pages_wait_for_the_complete_digest_even_for_indexed_keys(self) -> None:
        emit(self.events, *(frame(0, i, i*33) for i in range(1, 4)))
        record = self.record / "run.json"
        digest = hashlib.sha256(self.events.read_bytes()).hexdigest()
        record.write_text(json.dumps(json.loads(record.read_text()) |
                                     {"prediction_sha256": {"events.jsonl": digest}}))
        self.events.write_bytes(self.events.read_bytes().replace(b"0.88", b"0.22", 1))
        studio = self.studio()
        refresh = Replay.refresh
        with patch.object(Replay, "refresh", lambda reader: refresh(reader, budget=1)):
            for options in ({}, {"seek": 1}):
                with self.assertRaises(Indexing):
                    studio.inspect("first", "page", start=0, size=1, **options)
            with self.assertRaisesRegex(ValueError, "预测摘要不符"):
                studio.inspect("first", "page", start=0, size=1)

    def test_index_pins_completed_log_before_last_chunk(self) -> None:
        emit(self.events, frame(0, 1, 0), frame(1, 1, 0))
        digest = hashlib.sha256(self.events.read_bytes()).hexdigest()
        reader = Replay(self.output, [], (self.root,), prediction=digest)
        self.addCleanup(reader.close)
        self.assertTrue(reader.refresh(budget=1))
        # Change only the prefix, leaving the unread tail byte-for-byte identical.
        path = self.output / "new.jsonl"
        path.write_bytes(self.events.read_bytes().replace(b"0.88", b"0.22", 1))
        path.replace(self.events)
        with self.assertRaisesRegex(ValueError, "发生变化"):
            reader.refresh(budget=1)

    def test_global_decimation_preserves_both_views(self) -> None:
        r = self.reader()
        with r.db:
            for i in range(1, 1001):
                for camera in range(2):
                    # The gap starts at a sample discarded by the stride.
                    delay = 600 if camera == 1 and i >= 400 else 0
                    r._event(frame(camera, i, 33 * i + delay, gid=5))
        track = r.trajectory(None, None, 5)
        self.assertEqual(track["count"], 2000)
        for cam in range(2):
            keys = [p[0] for p in track["points"] if p[1] == cam]
            self.assertEqual((keys[0], keys[-1]), (1, 1000))
            self.assertEqual(len(keys), 501)
            for point in track["points"]:
                if point[1] == cam:
                    self.assertEqual(point[6], int(cam == 1 and point[0] >= 400))

    def test_pair_manifest_conflicts_and_double_missing(self) -> None:
        pair = {"type": "pair", "pair_id": 1, "frame_ids": [1, 1], "timestamp_ms": [0, 3]}
        emit(self.images / "pairs.jsonl", pair)
        emit(self.events, frame(0, 2, 750), frame(1, 2, 751))
        reader = self.reader()
        reader.refresh()
        missing = reader.events(event_type="anomaly")["items"]
        self.assertEqual([(x["cam"], x["p"]) for x in missing], [(0, 1), (1, 1)])
        emit(self.events, frame(0, 1, 1))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            reader.refresh()

    def test_missing_detection_still_has_an_annotated_frame(self) -> None:
        emit(self.events, frame(0, 1, 100, gid=7) | {"pair_id": 5})
        pair = {"type": "pair", "pair_id": 5, "frame_ids": [1, 1], "timestamp_ms": [100, 102],
                "source_sequences": [11, 11]}
        emit(self.images / "pairs.jsonl", pair)
        reader = self.reader(manifests=True)
        missing = reader.page(0, 1)["frames"][0]["channels"][1]
        self.assertTrue(missing["image"])
        self.assertEqual(missing["source_sequence"], 11)
        self.assertIsNone(missing["stats"])
        self.assertEqual(missing["boxes"], [])
        self.assertEqual(reader.picture(5, 1), self.jpeg)
        link = {"a": [0, 11], "b": [1, 11], "gid_a": 7, "gid_b": None, "group": "same",
                "expect_same": True, "status": "missing"}
        score = reader.scored_links([link], hashlib.sha256(self.events.read_bytes()).hexdigest())
        self.assertEqual(score["items"][0]["b"], {"cam": 1, "seq": 11, "gid": None, "p": 5, "ms": 2})
        emit(self.events, frame(1, 1, 102) | {"pair_id": 5, "source_sequence": 12})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            reader.refresh()

    def test_source_counter_keeps_its_low_bits_through_the_web_boundary(self) -> None:
        high = 2**63 - 1
        emit(self.events, frame(0, 1, 50) | {"source_sequence": high})
        emit(self.images / "pairs.jsonl", {"pair_id": 1, "frame_ids": [1, 1],
             "source_sequences": [high, high-1], "timestamp_ms": [50, 51]})
        reader = self.reader(manifests=True)
        channels = reader.page(0, 1)["frames"][0]["channels"]
        self.assertEqual([c["source_sequence"] for c in channels], [str(high), str(high-1)])
        self.assertEqual(channels[0]["stats"]["source_sequence"], str(high))
        link = {"a": [0, high], "b": [1, high-1], "gid_a": None, "gid_b": None,
                "group": "same", "expect_same": True, "status": "missing"}
        checks = reader.scored_links([link], hashlib.sha256(self.events.read_bytes()).hexdigest())
        self.assertEqual(checks["items"][0]["a"]["seq"], str(high))
        emit(self.events, frame(0, 2, 100) | {"source_sequence": high+1})
        with self.assertRaisesRegex(ValueError, "source sequence"):
            reader.refresh()

    def test_pair_source_must_match_manifest_and_earlier_detection(self) -> None:
        pair = {"type": "pair", "pair_id": 1, "frame_ids": [1, 1], "timestamp_ms": [0, 2],
                "source_sequences": [11, 12]}
        emit(self.images / "pairs.jsonl", pair)
        reader = self.reader(manifests=True)
        reader.refresh()
        with self.assertRaisesRegex(ValueError, "源帧号"):
            reader.picture(1, 1)
        emit(self.events, frame(1, 1, 2))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.reader(manifests=True).refresh()

    def test_verified_tail_reports_missing_at_each_camera_time(self) -> None:
        # A completed detection with no boxes is distinct from a missing result.
        emit(self.events, frame(0, 1, 100) | {"detections": []}, frame(1, 2, 230))
        emit(self.images / "pairs.jsonl",
             {"pair_id": 1, "frame_ids": [1, 1], "timestamp_ms": [100, 118]},
             {"pair_id": 2, "frame_ids": [2, 2], "timestamp_ms": [237, 230]})
        live = self.reader()
        live.refresh()
        self.assertEqual(live.events(event_type="anomaly")["total"], 0)
        digest = hashlib.sha256(self.events.read_bytes()).hexdigest()
        replay = Replay(self.output, [], (self.root,), prediction=digest)
        self.addCleanup(replay.close)
        self.assertTrue(replay.refresh(budget=1))
        self.assertEqual(replay.events(event_type="anomaly")["total"], 0)
        self.assertFalse(replay.refresh(budget=1))
        missing = replay.events(event_type="anomaly")["items"]
        self.assertEqual([(x["kind"], x["cam"], x["p"], x["ms"]) for x in missing],
                         [("missing", 1, 1, 18), ("missing", 0, 2, 137)])
        self.assertEqual(replay.events(event_type="gap")["total"], 0)

    def test_handoff_excludes_overlap_after_first_cross_view_observation(self) -> None:
        a, b = frame(0, 1, 100), frame(1, 2, 1200)
        emit(self.events, a, association(a), b, association(b))
        reader = self.reader()
        reader.refresh()
        event = reader.events(event_type="cross")["items"][0]
        self.assertEqual(event["kind"], "cross")
        self.assertEqual(event["previous_view"], {"p": 1, "cam": 0, "lid": 7, "ms": 0,
                                                  "xyxy": a["detections"][0]["det_xyxy"]})
        emit(self.events, frame(0, 3, 1210, gid=41))
        reader.refresh()
        self.assertEqual(reader.events(event_type="cross")["items"][0]["kind"], "cross")
        self.assertEqual({r["kind"] for r in reader.events(event_type="gap")["items"]}, {"lost", "return"})

    def test_handoff_waits_for_a_measurement_from_the_other_view(self) -> None:
        a, b = frame(0, 1, 100), frame(1, 2, 1200)
        emit(self.events, a, association(a), b, association(b), frame(1, 3, 1800, gid=41))
        emit(self.images / "pairs.jsonl",
             {"pair_id": 3, "frame_ids": [3, 3], "timestamp_ms": [1801, 1800]})
        reader = self.reader()
        reader.refresh()
        # Pair publication does not mean camera A finished detection.
        self.assertEqual(reader.events(event_type="cross")["items"][0]["kind"], "cross")
        emit(self.events, frame(0, 3, 1801) | {"detections": []})
        reader.refresh()
        self.assertEqual(reader.events(event_type="cross")["items"][0]["kind"], "handoff")

    def test_manifest_traversal_and_symlink(self) -> None:
        emit(self.events, frame(0, 1, 40))
        self.manifest.write_text(self.manifest.read_text().replace("frame.jpg", "../frame.jpg"))
        reader = self.reader(manifests=True)
        reader.refresh()
        with self.assertRaises(ValueError):
            reader.picture(1, 0)
        other = self.run_directory("sibling") / "output/events.jsonl"
        other.symlink_to(self.events)
        with self.assertRaises(ValueError):
            self.studio().inspect("sibling", "page", start=0, size=2)


class ControllerTest(TestData):
    def test_web_matrix_has_no_arbitrary_inputs_and_stops_remaining_jobs(self) -> None:
        studio = self.studio()
        self.assertNotIn("dual-soak", studio.matrices())
        self.assertNotIn("dma-camera", studio.matrices())
        self.assertIn("dma-replay", studio.matrices())
        for params in ({"matrix":"preview"}, {"matrix":"dual-soak"}, {"matrix":"local.json"},
                       {"matrix":"dual-web", "inputs":["./input"]}, {"matrix":"handoff", "params":{}}):
            with self.assertRaises(ValueError):
                studio.start(params)
        entered = threading.Event()
        finished = threading.Event()
        jobs = [{"run_id":"trial-"+str(i), "status":"running", "params":{},
                 "inputs":[str(self.manifest)]*2, "kind":"dual-replay"} for i in range(3)]

        def execute(job, *, cancel, on_start, max_runtime):
            on_start(job)
            self.assertTrue(0 < max_runtime <= 720)
            entered.set()
            self.assertTrue(cancel.wait(4))
            finished.set()
            return dict(job, status="cancelled")

        with patch("edgevision.experiments.expand", return_value=jobs), \
                patch("edgevision.experiments.execute", side_effect=execute) as runner:
            start = studio.start({"matrix":"dual-web"})
            self.assertTrue(entered.wait(4))
            self.assertEqual(start["batch"]["ids"], [j["run_id"] for j in jobs])
            with self.assertRaises(Busy):
                studio.start({"matrix":"handoff"})
            studio.cancel(start["run_id"])
            self.assertTrue(finished.wait(4))
            studio.close()
            self.assertEqual(runner.call_count, 1)
        self.assertEqual(studio.status()["batch"]["status"], "cancelled")
        group = studio.batches()["history"][0]
        self.assertEqual((group["status"], group["ids"], group["total"]), ("cancelled", ["trial-0"], 3))
        self.assertNotIn("inputs", str(studio.batches()["matrices"]))

    def test_stopped_batch_keeps_last_completed_result(self) -> None:
        studio = self.studio()
        jobs = [{"run_id": "trial-0"}, {"run_id": "trial-1"}]
        for status in ("cancelled", "timeout"):
            for completed in (True, False):
                with self.subTest(status=status, completed=completed):
                    studio._batch = {"name": "dual-web", "status": "running"}
                    studio._current = {**jobs[0], "status": "starting"}
                    results = [{**jobs[0], "status": "completed"}] if completed else []
                    with patch("edgevision.experiments.execute_batch",
                               return_value={"status": status, "results": results}):
                        studio._run(jobs, {})
                    state = studio.status()
                    self.assertEqual(state["batch"]["status"], status)
                    self.assertEqual(state["job"]["status"], "completed" if completed else status)

    def test_run_parameters_validation_and_shutdown(self) -> None:
        service = self.studio()
        for invalid in ({"scenario": []}, {"scenario": "image", "params": []},
                        {"scenario": "video", "inputs": ["local-file"]},
                        {"scenario": "dual-handoff", "clips": ["a", "b"]}):
            with self.assertRaises(ValueError):
                service.start(invalid)
        with self.assertRaises(Busy):
            service.cancel("wrong")
        service.begin_close()
        with self.assertRaises(Busy):
            service.start({"scenario": "image"})
        with self.assertRaises(Busy):
            service.upload("local.mp4", io.BytesIO(b"1234"), 4, None, 0)

    def test_replay_offset_limit_and_upload_limits(self) -> None:
        service = self.studio()
        for name, length in (("../frame.mp4", 4), ("clip.m3u8", 4), ("film.avi", 0),
                             ("film.avi", media.MAX_UPLOAD + 1), ("", 4), ("film.mp4", 8)):
            with self.assertRaises(ValueError):
                service.upload(name, io.BytesIO(b"1234"), length, None, 0)
        self.assertFalse(service.status()["importing"])
        with self.manifest.open("ab") as f:
            f.write(b"\n")
        emit(self.manifest, {"file": "frame.jpg", "sequence": 12, "timestamp_ms": 600001})
        with patch("edgevision.experiments.plan", return_value={"params": {}, "kind": "dual-replay",
                                                                 "inputs": [str(self.manifest)]*2}):
            with self.assertRaisesRegex(ValueError, "600"):
                service.start({"scenario": "dual-replay"})

    def test_device_samples_only_consume_complete_json(self) -> None:
        path = self.output / "samples.jsonl"
        emit(path, {"timestamp_ns": 3000000, "values": {"NPU 2 %": 11, "RSS MiB": 81}},
             {"timestamp_ns": 4000000, "values": {"NPU 0 %": 27, "RSS MiB": 82, "process CPU %": 121}})
        with path.open("ab") as f:
            f.write(b'{"timestamp_ns":')
        data = sample_tail(self.output, limit=1)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["npu"], [27, None, None])
        self.assertEqual(data[0]["process_cpu"], 121)

    def test_samples_follow_the_run_kind_and_verify_once_per_file_version(self) -> None:
        studio = self.studio()
        meta = self.record / "run.json"
        record = json.loads(meta.read_text())
        path = self.output / "trace/samples.jsonl"
        path.parent.mkdir()
        emit(path, {"timestamp_ns": 1, "values": {"NPU 0 %": 17}})
        root = self.output / "samples.jsonl"
        emit(root, {"timestamp_ns": 2, "values": {"NPU 0 %": 27}})
        with patch.object(experiments, "_digest", wraps=experiments._digest) as digest:
            dual = studio.samples("first")
            self.assertEqual(dual[0]["npu"][0], 27)
            self.assertIs(dual[0]["verified"], False)
            record["kind"] = "single-replay"
            meta.write_text(json.dumps(record))
            self.assertEqual(studio.samples("first")[0]["npu"][0], 17)
            digest.assert_not_called()
            record["samples_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            meta.write_text(json.dumps(record))
            for _ in range(2):
                single = studio.samples("first")
                self.assertIs(single[0]["verified"], True)
                self.assertEqual(single[0]["npu"][0], 17)
            digest.assert_called_once_with(path, studio._closing)
            # A new expected digest must be compared even when the file did not change.
            meta.write_text(json.dumps(record | {"samples_sha256": "0"*64}))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                studio.samples("first")
            meta.write_text(json.dumps(record))
            replacement = self.output / "replacement"
            replacement.write_bytes(path.read_bytes().replace(b"17", b"18"))
            replacement.replace(path)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                studio.samples("first")
            self.assertEqual(digest.call_count, 2)
            path.rename(replacement)
            with self.assertRaisesRegex(ValueError, "缺失"):
                studio.samples("first")
            path.symlink_to(root)
            with self.assertRaisesRegex(ValueError, "重定向"):
                studio.samples("first")

    def test_live_samples_read_only_complete_tail_without_hash_or_waiting(self) -> None:
        studio = self.studio()
        meta = self.record / "run.json"
        record = json.loads(meta.read_text())
        meta.write_text(json.dumps(record | {"status": "running"}))
        path = self.output / "samples.jsonl"
        path.write_bytes(b"outside the sample tail\n")
        emit(path, *({"timestamp_ns": i*1_000_000, "values": {"RSS MiB": i}} for i in range(121)))
        with path.open("ab") as stream:
            stream.write(b'{"timestamp_ns":')
        with studio._sample_lock, patch.object(experiments, "_digest") as digest:
            samples = studio.samples("first")
            digest.assert_not_called()
            self.assertEqual([s["rss"] for s in samples], list(range(1, 121)))
            self.assertTrue(all(s["verified"] is None for s in samples))
            meta.write_text(json.dumps(record | {"samples_sha256": "0"*64}))
            with self.assertRaises(Indexing):
                studio.samples("first")

    def test_sealed_samples_reject_an_edit_during_tail_read(self) -> None:
        studio = self.studio()
        meta = self.record / "run.json"
        path = self.output / "samples.jsonl"
        emit(path, {"timestamp_ns": 1, "values": {}})
        meta.write_text(json.dumps(json.loads(meta.read_text()) | {
            "samples_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))

        def edit(*args, **kwargs):
            data = sample_tail(*args, **kwargs)
            emit(path, {"timestamp_ns": 2, "values": {}})
            return data

        with patch("edgevision.workbench.sample_tail", side_effect=edit), self.assertRaisesRegex(ValueError, "变化"):
            studio.samples("first")

    def test_redirected_native_output_cannot_borrow_another_run(self) -> None:
        studio = self.studio()
        self.output.rename(self.record / "original")
        self.output.symlink_to(self.run_directory("other") / "output")
        with self.assertRaisesRegex(ValueError, "不可访问"):
            studio.samples("first")

    def test_ground_projection_needs_two_verified_matrices_for_this_run(self) -> None:
        h = [.01, 0, 0, 0, -.01, 6, 0, 0, 1]
        path = self.root / "test-floor.json"
        data = {"run_id": "first", "verified": True, "image_size": [800, 600], "unit": "m",
                "bounds": [0, 0, 8, 6], "image_to_floor": [h, h]}
        for invalid in ({"verified": False}, {"unit": "px"}, {"image_to_floor": [h]},
                        {"image_to_floor": [[0]*9, h]}, {"bounds": [4, 4, 1, 1]}):
            path.write_text(json.dumps(data | invalid))
            with self.assertRaises(ValueError):
                GroundMap.read(path)
        path.write_text(json.dumps(data))
        ground = GroundMap.read(path)
        self.assertIsNone(ground.project(0, -3, -4))
        self.assertEqual(ground.project(1, 200, 100), (2, 5))
        with self.assertRaises(ValueError):
            ground.project(-1, 100, 100)
        for scale in (1e-25, -1e220):
            path.write_text(json.dumps(data | {"image_to_floor": [[v * scale for v in h], h]}))
            self.assertEqual(GroundMap.read(path).project(0, 200, 100), (2, 5))
        emit(self.events, frame(0, 1, 100, gid=41))
        emit(self.run_directory("other") / "output/events.jsonl", frame(1, 1, 105, gid=41))
        studio = self.studio()
        studio.ground = ground
        args = {"camera": None, "lid": None, "gid": 41}
        self.assertEqual(studio.inspect("first", "track", **args)["points"][0][5], (.2, 5.2))
        self.assertIsNone(studio.inspect("other", "track", **args)["bounds"])


if __name__ == "__main__":
    unittest.main()
