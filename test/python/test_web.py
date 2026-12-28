"""Exercise VisionTrack HTTP framing in memory, without sockets, hardware or a browser."""
from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from edgevision import web


class _Input(io.BytesIO):
    """Deliver headers and body in separate reads, like a deferred file upload."""

    def readinto(self, target: bytearray) -> int:
        if not self.tell():
            target = memoryview(target)[:self.getvalue().index(b"\r\n\r\n") + 4]
        return super().readinto(target)


class _Socket:
    def __init__(self, request: bytes) -> None:
        self.request = _Input(request)
        self.output = io.BytesIO()

    def makefile(self, mode: str, buffering: int) -> _Input:
        return self.request

    def settimeout(self, seconds: float) -> None:
        assert 0 < seconds <= web.IDLE_SECONDS

    def sendall(self, data: bytes) -> None:
        self.output.write(data)


class HttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.studio = Mock(spec=web.Workbench)
        self.studio.read_only = False
        self.studio.runs = Path("runs")
        self.server = SimpleNamespace(studio=self.studio, token="local-test-token")

    def request(self, path: str, code: int = 200, *, auth: bool = True, post: bool = False,
                headers: tuple[str, ...] = (), body: bytes = b"") -> bytes:
        method = "POST" if post else "GET"
        lines = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1", *headers]
        if auth:
            lines.append("Authorization: Bearer " + self.server.token)
        conn = _Socket(("\r\n".join(lines) + "\r\n\r\n").encode() + body)
        web.Handler(conn, ("127.0.0.1", 80), self.server)
        self.assertTrue(conn.request.closed)
        head, separator, result = conn.output.getvalue().partition(b"\r\n\r\n")
        self.assertTrue(separator)
        self.assertEqual(int(head.split()[1]), code, result[:200])
        self.assertIn(b"Cache-Control: no-store", head)
        self.assertIn(b"X-Content-Type-Options: nosniff", head)
        self.assertIn(f"Content-Length: {len(result)}".encode(), head)
        if code >= 400:
            self.assertTrue(json.loads(result)["error"])
        if path.startswith("/api/export") and code == 200:
            self.assertIn(b"Content-Disposition: attachment;", head)
        return result

    def test_auth_static_and_ambiguous_requests(self) -> None:
        self.assertIn(b"VisionTrack", self.request("/", auth=False))
        self.request("/../README.md", 404, auth=False)
        self.request("/api/status", 401, auth=False)
        self.request("/api/status", 401, headers=("Authorization: Bearer second-token",))
        self.request("/api/status?x=1&x=2", 400)
        self.request("/api/status?" + "x" * 4096, 400)
        self.request("/api/status", 400, headers=("Content-Length: 1",))
        self.request("/api/status", 400, headers=("Transfer-Encoding: chunked",))
        self.request("/api/page?id=x&size=91", 400)
        self.studio.status.assert_not_called()
        self.studio.inspect.assert_not_called()

    def test_public_reference_is_separate_from_active_runs(self) -> None:
        self.studio.read_only = True
        self.request("/api/reference", 401, auth=False)
        self.request("/api/reference?path=../../runs", 400)
        measured = json.loads((web.ROOT / "handbook/results/reference.json").read_text())
        self.assertEqual(json.loads(self.request("/api/reference")), measured)
        with tempfile.TemporaryDirectory() as folder, patch.object(web, "ROOT", Path(folder)):
            self.request("/api/reference", 400)
            d = Path(folder) / "handbook/results"
            d.mkdir(parents=True)
            report = d / "reference.json"
            report.write_text('{"version":1,"sections":{}}')
            self.request("/api/reference", 400)
            other = Path(folder) / "other.json"
            report.rename(other)
            report.symlink_to(other)
            self.request("/api/reference", 400)
        self.studio.status.assert_not_called()

    def test_batch_summary_requires_auth_and_masks_paths_even_in_read_only_mode(self) -> None:
        key = "3" * 32
        path = "/api/summary?batch=" + key
        self.request(path, 401, auth=False)
        self.request("/api/summary", 400)
        self.request("/api/summary?batch=../notes", 400)
        self.studio.read_only = True
        with patch.object(web.experiments, "summarize_batch", return_value={
                "count": 4, "groups": [{"params": {"model": "/private/model.rknn"}}]}) as read:
            data = self.request(path)
            self.assertNotIn(b"/private", data)
            self.assertEqual(json.loads(data)["count"], 4)
            read.assert_called_once_with(key, self.studio.runs)

    def test_history_paginates_after_search_and_respects_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp, patch("edgevision.history._legacy_dual", return_value=[]):
            self.studio.runs = Path(temp)
            for i in range(104):
                key = f"item-{i:03}"
                folder = self.studio.runs / key
                folder.mkdir()
                kind = ("single-replay", "dual-camera", "video", "multi-video")[i % 4]
                row = {"run_id": key, "kind": kind, "title": f"测试 {i}", "origin": "native",
                       "status": "completed", "params": {"model": "fp16", "trace": i == 4, "detect_fps": i},
                       "started_at": f"{i:03}", "inputs": ["/local/private"], "metrics": {"detection_fps": i}}
                (folder / "run.json").write_text(json.dumps(row))
            page = json.loads(self.request("/api/history?page=1&size=100"))
            self.assertEqual(page["total"], 104)
            self.assertEqual([r["run_id"] for r in page["items"]], [f"item-00{i}" for i in (3, 2, 1, 0)])
            self.assertNotIn("inputs", page["items"][0])
            self.assertEqual(json.loads(self.request("/api/history?page=0&size=2&kind=video&search=FP16"))["total"], 26)
            records = "/api/history?scope=records&page=0"
            self.assertEqual(json.loads(self.request(records))["total"], 52)
            self.assertEqual(json.loads(self.request(records + "&kind=camera"))["total"], 26)
            self.assertEqual(json.loads(self.request(records + "&kind=file"))["total"], 0)
            review = self.studio.runs / "item-002/review"
            review.mkdir()
            (review / "index.json").write_text("{}")
            self.assertEqual(json.loads(self.request(records + "&kind=file"))["total"], 1)
            trace = json.loads(self.request("/api/history?scope=trace&page=0"))
            self.assertEqual([r["run_id"] for r in trace["items"]], ["item-004"])
            samples = json.loads(self.request("/api/history?scope=samples&page=0&size=10&focus=item-000"))
            self.assertEqual(samples["page"], 5)
            self.assertEqual(samples["items"][-1]["run_id"], "item-000")
            group = ["item-001", "item-103", "item-005"]
            self.studio.batches.return_value = {"history": [{"id": "first", "ids": group}]}
            batch = json.loads(self.request("/api/history?page=0&batch=first"))
            self.assertEqual([r["run_id"] for r in batch["items"]], group)
            (self.studio.runs / "item-004/run.json").write_text("invalid")
            self.assertEqual(json.loads(self.request("/api/history?scope=trace&page=0"))["total"], 0)
            for invalid in ("size=101", "size=0", "scope=no", "batch=unknown", "focus=../etc", "search=" + "a"*129):
                self.request("/api/history?page=0&" + invalid, 400)

    def test_runner_lock_release_is_visible_even_when_metadata_does_not_change(self) -> None:
        with tempfile.TemporaryDirectory() as temp, patch("edgevision.history._legacy_dual", return_value=[]):
            self.studio.runs = Path(temp)
            folder = self.studio.runs / "trial"
            old = {"status": "running", "run_id": "trial", "kind": "dual-replay", "origin": "native",
                   "job_lock": True, "params": {}, "metrics": {}}
            listing = "/api/history?page=0&scope=records"
            with web.experiments._lock(folder):
                (folder / "run.json").write_text(json.dumps(old))
                self.assertEqual(json.loads(self.request(listing))["items"][0]["status"], "running")
                self.assertEqual(json.loads(self.request("/api/report?id=trial"))["status"], "running")
            # Same inode, timestamp, size and path, but the owner terminated.
            self.assertEqual(json.loads(self.request(listing))["total"], 0)
            self.assertEqual(json.loads(self.request("/api/history?page=0"))["items"][0]["status"], "interrupted")
            self.assertEqual(json.loads(self.request("/api/report?id=trial"))["status"], "interrupted")
            self.assertEqual(json.loads((folder / "run.json").read_text()), old)

    def test_late_identity_resolution_preserves_the_clicked_observation(self) -> None:
        self.studio.inspect.return_value = {"resolved_gid": 41}
        path = "/api/track?id=run&camera=0&lid=7&pair=129&det=0"
        self.assertEqual(json.loads(self.request(path)), {"resolved_gid": 41})
        self.studio.inspect.assert_called_once_with("run", "track", camera=0, lid=7, gid=None, pair=129, det=0)
        self.request(path + "&pair=8", 400)
        self.request("/api/track?id=run&camera=1&lid=8&pair=-1&det=0", 400)
        self.request("/api/track?id=run&camera=1&lid=8&pair=2&det=9007199254740992", 400)
        self.assertEqual(self.studio.inspect.call_count, 1)

    def test_json_framing_and_deadline(self) -> None:
        field = "Content-Length: 2"
        mime = "Content-Type: application/json"
        for other in ((), (field, field), ("Content-Length: -2",), ("Content-Length: +2",),
                      ("Content-Length: 2,2",), ("Content-Length: 3",), (field, mime),
                      (field, "Content-Encoding: gzip"), (field, "Transfer-Encoding: chunked")):
            with self.subTest(headers=other):
                self.request("/api/run", 400, post=True, headers=(mime, *other), body=b"{}")
        self.request("/api/run", 413, post=True, headers=(mime, "Content-Length: 16385"))
        with patch.object(web.time, "monotonic", side_effect=[0, 0, 0, 11]):
            self.request("/api/run", 408, post=True, headers=(mime, field), body=b"{}")
        self.studio.start.assert_not_called()
        self.studio.start.return_value = {"run_id": "job"}
        self.request("/api/run", 202, post=True, headers=(mime, field), body=b"{}")
        self.studio.start.assert_called_once_with({})
        self.studio.read_only = True
        self.request("/api/cancel", 403, post=True, headers=(mime, field), body=b"{}")
        self.studio.cancel.assert_not_called()

    def test_upload_is_streamed_and_has_a_byte_budget(self) -> None:
        path = "/api/media?name=sample.mp4&offset=1.5"
        mime = "Content-Type: application/octet-stream"
        self.request(path, 413, post=True, headers=(mime, f"Content-Length: {web.media.MAX_UPLOAD + 1}"))
        self.request(path, 400, post=True, headers=("Content-Type: application/json", "Content-Length: 1"))
        self.studio.upload.assert_not_called()

        def upload(name: str, stream: io.BufferedReader, length: int, fps: float | None, offset: float,
                   *, avi: bool) -> dict:
            self.assertFalse(avi)
            self.assertEqual((name, length, fps, offset), ("sample.mp4", 4, None, 1.5))
            self.assertEqual(stream.read1(length), b"data")
            return {"name": name}

        self.studio.upload.side_effect = upload
        self.request(path, 201, post=True, headers=(mime, "Content-Length: 4"), body=b"data")

    def test_public_report_and_exports_preserve_metrics_and_hide_local_paths(self) -> None:
        private = "/tmp/private folder/input.jpg"
        device = "/dev/v4l/by-path/platform-1:video-index0"
        record = {
            "run_id": "job", "kind": "image", "status": "completed", "params": {"weight": "model"},
            "inputs": [private, device], "command": ["/tmp/private/yolo_run", "--input", private, device,
                                                    "--output", "/tmp/private folder/output/events.jsonl"],
            "directory": "/tmp/private folder", "output": "/tmp/private folder/output",
            "source": {"file": private, "row": {"key": "raw-metadata"}},
            "assets": {"binary": "/tmp/private/yolo_run"},
            "fingerprint": {"inputs": [{"sha256": "abcd", "raw": "raw-metadata"}], "assets": {"binary": "efgh"},
                            "environment": {"policies": {"/sys/cpufreq/policy6/governor": "schedutil"}}},
            "metrics": {"detection_fps": 32.5, "warnings": ["bad file: " + private]},
        }
        original = deepcopy(record)
        with patch.object(web.experiments, "report", return_value=record):
            data = json.loads(self.request("/api/report?id=job"))
            self.assertEqual(data["inputs"], ["<input-1>", device])
            self.assertEqual(data["command"], ["yolo_run", "--input", "<input-1>", device,
                                                "--output", "<events.jsonl>"])
            self.assertEqual(data["fingerprint"]["inputs"], [{"sha256": "abcd"}])
            self.assertEqual(data["fingerprint"]["environment"]["policies"], {"policy6/governor": "schedutil"})
            for fmt in ("json", "md", "csv"):
                raw = self.request(f"/api/export?ids=job&format={fmt}")
                self.assertIn(b"32.5", raw)
                self.assertNotIn(b"private", raw)
                self.assertNotIn(b"raw-metadata", raw)
                if fmt == "json":
                    self.assertEqual(json.loads(raw), [data])
            with patch.object(web, "MAX_REPLY", 160):
                self.request("/api/report?id=job", 413)
                self.request("/api/export?ids=job&format=json", 413)
        self.assertEqual(record, original)

    def test_other_metadata_and_errors_never_echo_local_paths(self) -> None:
        problem = "cannot open '/tmp/private folder/secret.mp4'"
        self.studio.status.return_value = {"job": {"error": problem, "params": {"model": "coco"}}}
        self.assertNotIn(b"private", self.request("/api/status"))
        for code, failure in ((400, ValueError), (403, PermissionError), (500, RuntimeError), (500, OSError)):
            self.studio.status.side_effect = failure(problem)
            self.assertNotIn(b"private", self.request("/api/status", code))
        with patch.object(web.experiments, "history", return_value=[{"error": problem}]):
            self.assertNotIn(b"private", self.request("/api/history?csv=1"))
        with patch.object(web, "list_models", return_value=[{"path": "assets/model.rknn", "error": problem}]):
            models = self.request("/api/models")
            self.assertIn(b"assets/model.rknn", models)
            self.assertNotIn(b"private", models)

    def test_telemetry_and_replay_hide_local_paths_without_editing_cached_results(self) -> None:
        private = "/tmp/private folder/camera.mp4"
        diagnostic = {"name": private, "tid": 32, "stage": "preview: " + private}
        original = deepcopy(diagnostic)
        self.studio.samples.return_value = [{"verified": False, "pipeline": {"threads": [diagnostic]}}]
        self.studio.trace.return_value = {"threads": [diagnostic], "queues": {private: {"depth": 1}}}
        self.studio.inspect.return_value = {"rows": [diagnostic]}
        self.studio.device = SimpleNamespace(observe=lambda: {"info": diagnostic, "cameras": ["/dev/video2"]})
        for endpoint in ("samples", "trace", "dispatch", "page", "track", "events", "checks", "device"):
            with self.subTest(endpoint=endpoint):
                data = self.request("/api/" + endpoint + "?id=run")
                self.assertIn(b'"tid":32', data)
                self.assertNotIn(b"private", data)
                if endpoint == "device":
                    self.assertIn(b"/dev/video2", data)
        self.assertEqual(diagnostic, original)
        self.assertIn(private, self.studio.trace.return_value["queues"])
        self.studio.trace.side_effect = web.Indexing("index in progress")
        self.request("/api/trace?id=run&frame=2", 503)

    def test_stop_cancels_work_before_joining_http_workers(self) -> None:
        calls = []
        studio = SimpleNamespace(begin_close=lambda: calls.append("cancel"), close=lambda: calls.append("release"))
        client = Mock()
        client.shutdown.side_effect = lambda *_: calls.append("wake")
        pool = SimpleNamespace(shutdown=lambda wait: calls.append("join") if wait else None)
        server = web.Server.__new__(web.Server)
        server.studio, server.pool = studio, pool
        server._clients, server._lock = {client}, threading.Lock()
        with patch.object(web.HTTPServer, "server_close", side_effect=lambda: calls.append("stop")):
            server.server_close()
        self.assertEqual(calls, ["cancel", "stop", "wake", "join", "release"])
