"""Boundaries and alignment tests. These fixtures do not measure detection accuracy."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from edgevision import media
from edgevision.quality_io import replay_hashes
from edgevision.measurements import visible_track
from edgevision.experiment_reports import history
from edgevision.workbench import Workbench


class MediaTest(unittest.TestCase):
    def setUp(self) -> None:
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is needed to test the media codec")
    def test_pts_and_fixed_timeline(self) -> None:
        # Small codec fixture with no recognisable objects. No inference is involved.
        video = self.root / "rate.avi"
        subprocess.run(["/usr/bin/ffmpeg", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i",
                        "color=c=black:s=320x180:r=25", "-frames:v", "3", "-threads", "1",
                        "-c:v", "mjpeg", str(video)], timeout=20, check=True)
        for fps, step in ((None, 40.), (10, 100.)):
            item = media.prepare(video, "rate.avi", 10, 8, self.root, fps, avi=bool(fps))
            path = Path(media.sources([item["id"]], self.root, count=1)[0])
            meta, *images = map(json.loads, path.read_text().splitlines())
            self.assertEqual(meta["source_sha256"], hashlib.sha256(video.read_bytes()).hexdigest())
            self.assertEqual(meta["content_xywh"], [0, 74, 800, 450])
            self.assertEqual((meta["original_width"], meta["original_height"]), (320, 180))
            self.assertEqual([r["timestamp_ms"] for r in images], [8, 8+step, 8+2*step])
            self.assertEqual(item["timeline"], "fixed" if fps else "pts")
            frame = path.parent / images[1]["file"]
            self.assertEqual(images[1]["sha256"], hashlib.sha256(frame.read_bytes()).hexdigest())
            replay_hashes(path)
            with frame.open("ab") as data:
                data.write(b"modified")
            with self.assertRaisesRegex(ValueError, "JPEG SHA-256 mismatch at sequence 1"):
                replay_hashes(path)
            if fps:
                file = Path(media.sources([item["id"]], self.root, scenario="video")[0])
                with tempfile.TemporaryDirectory() as folder:
                    decoded = media._decode(file, Path(folder), 5, review=True)
                    self.assertEqual(decoded["source"], (800, 600))
                    self.assertEqual(list(decoded["stamps"].values()), [0, 100, 200])
                self.assertEqual(media.sources([item["id"]]*4, self.root, scenario="multi-video"),
                                 [str(file)]*4)
                with self.assertRaises(ValueError):
                    media.sources([item["id"]]*5, self.root, scenario="multi-video")
            else:
                with self.assertRaisesRegex(ValueError, "生成文件"):
                    media.sources([item["id"]], self.root, scenario="video")
        self.assertEqual(len(media.library(self.root)), 2)

        image = path.parent / "0.jpg"
        imported = media.prepare(image, "image.jpg", directory=self.root)
        self.assertEqual(imported["dimensions"], [800, 600])
        self.assertEqual(imported["kind"], "image")
        for scenario in ("image", "model-bench"):
            saved = Path(media.sources([imported["id"]], self.root, scenario=scenario)[0])
            self.assertEqual(saved.read_bytes(), image.read_bytes())
        with self.assertRaises(ValueError):
            media.sources([imported["id"]], self.root, scenario="single-replay")
        bad = self.root / "bad.png"
        bad.write_bytes(image.read_bytes())
        with self.assertRaisesRegex(ValueError, "格式不符"):
            media.prepare(bad, bad.name, directory=self.root)
        self.assertEqual(len(media.library(self.root)), 3)

    def test_bad_pts_fail_atomically(self) -> None:
        video = self.root / "pts.mov"
        video.write_bytes(b"fixture input")
        with patch("edgevision.media._decode",
                   return_value={"count": 3, "stamps": {0: 0., 1: 40., 2: 18.}}):
            with self.assertRaisesRegex(ValueError, "PTS"):
                media.prepare(video, video.name, directory=self.root)
        self.assertEqual(list(self.root.iterdir()), [video])
        for fps in (0, 121, float("nan")):
            with self.assertRaises(ValueError):
                media.prepare(video, video.name, fixed_fps=fps, directory=self.root)

    def test_visible_prediction(self) -> None:
        self.assertIsNone(visible_track([25, 5, 30, 7], 25, 9))
        self.assertEqual(visible_track([-2, 2, 17, 10], 25, 9), [0, 2, 17, 9])
        for invalid in ([1, 2, True, 3], [1, 2, 0, 3], [1, 2, float("nan"), 3], [1, 2]):
            with self.assertRaises(ValueError):
                visible_track(invalid, 25, 9)

    def test_log_and_decode_must_agree(self) -> None:
        runs = self.root / "runs"
        run = runs / "review-1"
        output = run / "output"
        output.mkdir(parents=True)
        video = self.root / "source.mov"
        video.write_bytes(b"review test")
        summary = {"type": "summary", "labels": ["car"], "source_fps": 30,
                   "frame_count": 2, "video_tracking": True}
        events = output / "events.jsonl"
        with events.open("w") as stream:
            for i in range(2):
                print(json.dumps({"type": "frame", "width": 1280, "height": 720, "frame_index": i,
                                  "tracks": [{"track_id": 6, "class_id": 0, "score": .8,
                                              "bbox": [900, 6, 1215 if i else 1340, 719]}], "detections": [],
                                  "timestamp_ms": 33.33*i, "tracks_source": "lk"}), file=stream)
            print(json.dumps(summary), file=stream)
        (output / "summary.json").write_text(json.dumps(summary))
        record = {"kind": "video", "status": "completed", "origin": "native", "run_id": run.name,
                  "inputs": [str(video)], "metrics": {},
                  "fingerprint": {"inputs": [{"sha256": hashlib.sha256(video.read_bytes()).hexdigest()}]},
                  "prediction_sha256": {"events.jsonl": hashlib.sha256(events.read_bytes()).hexdigest()}}
        (run / "run.json").write_text(json.dumps(record))
        studio = Workbench(runs, sources=(self.root,))
        self.addCleanup(studio.close)
        with self.assertRaises(PermissionError):
            Workbench(runs).prepare_review(run.name)
        with patch("edgevision.review._decode", return_value={"count": 3, "source": (1280, 720)}):
            with self.assertRaisesRegex(ValueError, "无法对齐"):
                studio.prepare_review(run.name)
        self.assertFalse(history(runs, include_legacy=False)[0]["review"])

        def decode(source, path, count, *, review, stop=None):
            self.assertEqual((source, count, review), (video, 3, True))
            for i in range(2):
                (path / f"{i}.jpg").write_bytes(b"\xff\xd8" + bytes([i]) + b"\xff\xd9")
            return {"count": 2, "source": (1280, 720), "scaled": (1280, 720), "bytes": 10}

        with patch("edgevision.review._decode", side_effect=decode):
            studio.prepare_review(run.name)
        self.assertTrue(history(runs, include_legacy=False)[0]["review"])
        page = studio.inspect(run.name, "page", start=0, size=2)
        self.assertTrue(page["originals"])
        self.assertEqual(page["dimensions"], (1280, 720))
        first = page["frames"][0]["channels"][0]
        self.assertEqual(first["boxes"][0]["xyxy"], [900, 6, 1280, 719])
        self.assertEqual(first["stats"]["clipped_tracks"], 1)
        self.assertEqual(page["frames"][1]["channels"][0]["boxes"][0]["xyxy"], [900, 6, 1215, 719])
        self.assertEqual(studio.inspect(run.name, "picture", pair=0, camera=0)[2], 0)
        self.assertEqual(studio.inspect(run.name, "picture", pair=1, camera=0)[2], 1)
        self.assertTrue(page["frame_integrity"])
        (run / "review/1.jpg").write_bytes((run / "review/0.jpg").read_bytes())
        with self.assertRaisesRegex(ValueError, "JPEG"):
            studio.inspect(run.name, "picture", pair=1, camera=0)
        self.assertEqual(studio.inspect(run.name, "track", camera=0, lid=6, gid=None)["count"], 2)
        with self.assertRaisesRegex(ValueError, "已有复核目录"):
            studio.prepare_review(run.name)
        events.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "修改"):
            studio.inspect(run.name, "page", start=0, size=2)
        with self.assertRaisesRegex(ValueError, "复核索引不符"):
            studio.inspect(run.name, "page", start=0, size=2)
        with self.assertRaisesRegex(ValueError, "修改"):
            studio.prepare_review(run.name)
        video.write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "摘要不符"):
            studio.prepare_review(run.name)
