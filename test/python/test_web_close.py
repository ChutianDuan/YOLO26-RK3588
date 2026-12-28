"""Cancellation tests for local media jobs. No HTTP listener or hardware required."""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from edgevision import media, scenarios
from edgevision.models import sha256_file
from edgevision.workbench import Busy, Workbench


class ShutdownTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.studio = Workbench(self.root, media_dir=self.root / "library")
        self.addCleanup(self.studio.close)

    def test_quiet_decoder_is_reaped_on_close(self) -> None:
        # Exercise the real child cleanup without relying on timing or a codec.
        # The first idle selector poll coincides with the service's shutdown.
        children = []
        launch = subprocess.Popen

        def start(*args, **kwargs):
            child = launch(*args, **kwargs)
            children.append(child)
            return child

        def idle(timeout: float) -> list:
            self.assertTrue(0 < timeout <= .2)
            self.studio.begin_close()
            return []

        with patch("edgevision.media.selectors.DefaultSelector") as selector, \
                patch("edgevision.media.subprocess.Popen", side_effect=start):
            selector.return_value.__enter__.return_value.select.side_effect = idle
            with self.assertRaises(InterruptedError):
                media._ffmpeg([sys.executable, "-B", "-c", "import time; time.sleep(3)"], 2,
                              stop=self.studio._closing)
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].returncode)
        self.assertTrue(children[0].stderr.closed)

    def test_child_still_running_after_stderr_eof(self) -> None:
        child = MagicMock()
        child.stderr = io.BytesIO()
        child.poll.return_value = None

        def wait(timeout=None):
            if timeout is not None:
                self.assertTrue(0 < timeout <= .2)
                self.studio.begin_close()
                raise subprocess.TimeoutExpired("fixture", timeout)
            return -9

        child.wait.side_effect = wait
        with patch("edgevision.media.selectors.DefaultSelector"), patch("edgevision.media.subprocess.Popen") as popen:
            popen.return_value.__enter__.return_value = child
            with self.assertRaises(InterruptedError):
                media._ffmpeg(["fixture"], 60, stop=self.studio._closing)
            with self.assertRaises(InterruptedError):
                media._ffmpeg(["fixture"], 60, stop=self.studio._closing)
            popen.assert_called_once()
        child.kill.assert_called_once()
        self.assertEqual(child.wait.call_count, 2)
        child.wait.assert_called_with()

    def test_upload_is_not_published_and_is_independent_of_previous_experiment(self) -> None:
        directory = self.root / "library"
        self.studio._cancel.set()  # Prior job cancelled, service itself still open.
        inputs = []

        def decode(source, target, frames, *, stop):
            self.assertFalse(stop.is_set())
            inputs.append(source)
            (target / "0.jpg").write_bytes(b"partial")
            self.studio.begin_close()
            return {}

        with patch("edgevision.media._decode", side_effect=decode):
            with self.assertRaises(InterruptedError):
                self.studio.upload("clip.mp4", io.BytesIO(b"test"), 4, None, 0)
        self.assertFalse(inputs[0].exists())
        self.assertEqual(list(directory.iterdir()), [])
        self.assertFalse(self.studio.status()["importing"])
        with self.assertRaises(Busy):
            self.studio.prepare_review("other")

    def test_review_does_not_publish_after_stop(self) -> None:
        run = self.root / "one"
        output = run / "output"
        output.mkdir(parents=True)
        source = self.root / "sample.tif"
        source.write_bytes(b"image fixture")
        summary = {"type": "summary", "frame_count": 1}
        frame = {"type": "frame", "frame_index": 0, "timestamp_ms": 0, "width": 16, "height": 16}
        (output / "summary.json").write_text(json.dumps(summary))
        (output / "events.jsonl").write_text(json.dumps(frame) + "\n" + json.dumps(summary) + "\n")
        record = {"run_id": run.name, "origin": "native", "status": "completed", "kind": "image",
                  "inputs": [str(source)], "fingerprint": {"inputs": [{"sha256": sha256_file(source)}]}}
        (run / "run.json").write_text(json.dumps(record))

        def decode(_source, target, frames, *, review, stop):
            self.assertTrue(review)
            self.assertIs(stop, self.studio._closing)
            (target / "0.jpg").write_bytes(b"partial")
            self.studio.begin_close()
            return {}

        before = set(run.iterdir())
        with patch("edgevision.review._decode", side_effect=decode), self.assertRaises(InterruptedError):
            self.studio.prepare_review(run.name)
        self.assertEqual(set(run.iterdir()), before)
        self.assertFalse(self.studio.status()["importing"])

    def test_hash_stops_between_blocks(self) -> None:
        stop = threading.Event()

        class Reader(io.BytesIO):
            def read(self, size: int) -> bytes:
                if self.tell():
                    raise AssertionError("read after cancellation")
                stop.set()
                return super().read(size)

        stream = Reader(b"sample")
        with patch.object(Path, "open", return_value=stream), self.assertRaises(InterruptedError):
            sha256_file(self.root / "sample", stop=stop)
        self.assertTrue(stream.closed)

    def test_manifest_validation_stops_before_hardware_launch(self) -> None:
        def manifest(*args, **kwargs):
            yield {"type": "mjpeg_fixture"}
            self.studio.begin_close()
            yield {"timestamp_ms": 1, "file": "missing.jpg"}

        job = {"kind": "single-replay", "params": {}, "inputs": [str(self.root / "manifest.jsonl")]}
        with patch("edgevision.experiments.plan", return_value=job), patch("edgevision.workbench.rows", manifest):
            with self.assertRaises(InterruptedError):
                self.studio.start({"scenario": "single-replay"})
        self.assertFalse(self.studio.status()["active"])

    def test_review_extensions_do_not_enable_new_upload_types(self) -> None:
        self.assertEqual(set(media.REVIEW_FORMATS), scenarios.IMAGE | scenarios.VIDEO)
        self.assertEqual(set(media.FORMATS), {".mp4", ".mov", ".mkv", ".avi", ".webm"})
