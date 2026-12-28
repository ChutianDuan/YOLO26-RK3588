"""VisionTrack: token-protected local HTTP viewer, reachable through an SSH tunnel."""
from __future__ import annotations

import argparse
import hmac
import io
import json
import os
import re
import secrets
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import parse_qs, urlsplit

from . import ROOT, experiments, media
from .ground import GroundMap
from .history import history_page
from .measurements import parse_object, read_object
from .models import list_models
from .scenarios import PROGRAMS, RUNS
from .workbench import Busy, Indexing, Workbench

STATIC = ROOT / "visiontrack"
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml"}
MAX_REPLY = 16 << 20
MAX_JSON = 16 << 10
IDLE_SECONDS = 10


class TooLarge(ValueError):
    pass


class _TimedReader(io.RawIOBase):
    """Bound total time, even when the peer sends one byte per socket timeout."""

    def __init__(self, source: BinaryIO, connection: socket.socket) -> None:
        self.source = source
        self.connection = connection
        self.deadline = time.monotonic() + IDLE_SECONDS

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray) -> int:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("request deadline exceeded")
        self.connection.settimeout(min(remaining, IDLE_SECONDS))
        return self.source.readinto(buffer)

    def close(self) -> None:
        self.source.close()
        super().close()


class Server(HTTPServer):
    """Limit both idle sockets and queued work; never allocate a thread per frame."""
    request_queue_size = 16

    def __init__(self, port: int, studio: Workbench, token: str) -> None:
        self.studio = studio
        self.token = token
        self.pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="visiontrack-http")
        self.slots = threading.BoundedSemaphore(12)
        self._clients: set[socket.socket] = set()
        self._lock = threading.Lock()
        super().__init__(("127.0.0.1", port), Handler)

    def process_request(self, request, client_address) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        with self._lock:
            self._clients.add(request)
            try:
                self.pool.submit(self._serve, request, client_address)
            except RuntimeError:
                self._clients.discard(request)
                self.slots.release()
                self.shutdown_request(request)

    def _serve(self, request, address) -> None:
        try:
            self.finish_request(request, address)
        except (TimeoutError, ConnectionError):
            pass
        finally:
            with self._lock:
                self._clients.discard(request)
            self.shutdown_request(request)
            self.slots.release()

    def server_close(self) -> None:
        self.studio.begin_close()
        super().server_close()
        # Wake pending reads/writes before joining workers. Readers close only
        # after the final HTTP handler has released its workbench references.
        with self._lock:
            for request in self._clients:
                try:
                    request.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        self.pool.shutdown(wait=True)
        self.studio.close()


def _integer(query: dict, name: str, default: int | None = None,
             low: int = 0, high: int = 2**53-1) -> int | None:
    if name not in query:
        return default
    value = int(query[name])
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


_PATH = re.compile(r"(?<![\w.-])(?:\.{1,2})?/\S", re.ASCII)
_DEVICE = re.compile(r"/dev/[\w.+:=/-]+", re.ASCII)
_REPORT_FIELDS = (
    "version", "run_id", "scenario", "title", "kind", "origin", "status", "params",
    "started_at", "finished_at", "imported_at", "elapsed_seconds", "process_seconds",
    "timeout_seconds", "parent", "attempt", "exit_code", "retryable_capture_error",
    "post_run_verified", "post_run_seconds",
    "error", "measurement_error", "metrics", "quality", "review",
)


def _device(value: str) -> bool:
    return bool(_DEVICE.fullmatch(value)) and ".." not in Path(value).parts


def _public_text(value: str) -> str:
    # Diagnostics can quote names containing spaces. Do not expose the rest
    # of the diagnostic after a local path starts.
    if "/" not in value or _device(value):
        return value
    match = _PATH.search(value)
    return value[:match.start()] + "[本地路径已隐藏]" if match else value


def _public(value: Any) -> Any:
    """Copy only the HTTP representation. Never mutate cached or CLI data."""
    if isinstance(value, str):
        return _public_text(value)
    if isinstance(value, dict):
        return {(_public_text(k) if isinstance(k, str) else k): _public(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_public(item) for item in value]
    return value


def _report(record: dict) -> dict:
    """Expose reproducibility metadata and argument roles without private input names."""
    result = {k: record[k] for k in _REPORT_FIELDS if k in record}
    aliases = {"/usr/bin/taskset": "taskset"}
    inputs = []
    for index, source in enumerate(record.get("inputs", []), 1):
        inputs.append(aliases.setdefault(source, source if _device(source) else f"<input-{index}>"))
    result["inputs"] = inputs
    for name, path in record.get("assets", {}).items():
        if name in ("binary", "model", "osnet_model", "config", "labels"):
            binary = PROGRAMS.get(record.get("kind")) if name == "binary" else None
            aliases[path] = binary or f"<{name}>"
    if "command" in record:
        if record.get("output"):
            aliases[record["output"]] = "<output-dir>"
            for name in ("events.jsonl", "summary.json", "trace", "snapshot.jpg", "annotated.jpg", "annotated.avi"):
                aliases[str(Path(record["output"]) / name)] = f"<{name}>"
        if record.get("directory"):
            aliases[str(Path(record["directory"]) / "resolved.yaml")] = "<resolved.yaml>"
        result["command"] = [aliases.get(arg, arg) for arg in record["command"]]
    if "fingerprint" in record:
        fp = record["fingerprint"]
        environment = fp.get("environment", {})
        # Policy names preserve CPU/NPU differences without disclosing sysfs paths.
        policies = {"/".join(Path(k).parts[-2:]): v for k, v in environment.get("policies", {}).items()
                    if k.startswith("/sys/")}
        input_keys = ("sha256", "frames", "jpeg_sequence_sha256", "first_ms", "last_ms", "device", "node")
        result["fingerprint"] = {
            "assets": {k: v for k, v in fp.get("assets", {}).items()
                       if k in ("binary", "model", "osnet_model", "config", "labels", "resolved")},
            "inputs": [{k: item[k] for k in input_keys if k in item} for item in fp.get("inputs", [])],
            "environment": {**{k: environment[k] for k in ("arch", "kernel", "cpu_affinity") if k in environment},
                            "policies": policies},
        }
        if "preview_platform" in fp:
            result["fingerprint"]["preview_platform"] = fp["preview_platform"]
    return _public(result)


def _message(exc: Exception) -> str:
    return _public_text(str(exc)[:360]).encode("utf-8", "replace").decode()


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = "VisionTrack"
    sys_version = ""
    rbufsize = 0

    def setup(self) -> None:
        super().setup()
        self._source = _TimedReader(self.rfile, self.connection)
        self.rfile = io.BufferedReader(self._source)

    def log_message(self, format: str, *args: object) -> None:
        # No URLs, input filenames, queries or Authorization headers in access logs.
        return

    def _reply(self, data: object, status: int = 200, mime: str = "application/json",
               download: str | None = None) -> None:
        body = data if isinstance(data, bytes) else json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        if status < 400 and len(body) > MAX_REPLY:
            raise TooLarge("返回数据超过限制，请缩小查询范围或使用板端 CLI")
        self.connection.settimeout(IDLE_SECONDS)
        self.send_response(status)
        self.send_header("Content-Type", mime if mime.startswith("image/") else mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; "
                         "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._handle(False)

    def do_POST(self) -> None:
        self._handle(True)

    def _handle(self, write: bool) -> None:
        try:
            if len(self.path) > 4096:
                raise ValueError("URL 过长")
            url = urlsplit(self.path)
            if url.scheme or url.netloc or url.fragment or not url.path.startswith("/"):
                raise ValueError("请求地址无效")
            api = write or url.path.startswith("/api/")
            if api:
                auth = self.headers.get_all("Authorization", [])
                if len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), ("Bearer " + self.server.token).encode()):
                    self._reply({"error": "请输入服务启动时提供的访问令牌"}, 401)
                    return
            lengths = self.headers.get_all("Content-Length", [])
            if ("Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers
                    or len(lengths) > 1 or (write and not lengths)
                    or (lengths and not re.fullmatch(r"[0-9]{1,12}", lengths[0]))):
                raise ValueError("请求体编码或长度无效")
            length = int(lengths[0]) if lengths else 0
            if not write and length:
                raise ValueError("GET 请求不得带正文")
            if not api:
                name = url.path[1:] or "index.html"
                path = STATIC / name
                if (Path(name).name != name or path.suffix not in TYPES or
                        not path.is_file() or path.is_symlink()):
                    raise FileNotFoundError()
                if path.stat().st_size > MAX_REPLY:
                    raise TooLarge("静态文件过大")
                self._reply(path.read_bytes(), mime=TYPES[path.suffix])
                return
            query = parse_qs(url.query, max_num_fields=24, keep_blank_values=True)
            if any(len(v) != 1 for v in query.values()):
                raise ValueError("duplicate query field")
            params = {k: v[0] for k, v in query.items()}
            if write:
                self._write(url.path, params, length)
            else:
                self._read(url.path, params)
        except FileNotFoundError:
            self._reply({"error": "记录暂不可用，或画面已超出保留窗口"}, 404)
        except PermissionError as exc:
            self._reply({"error": _message(exc)}, 403)
        except Indexing as exc:
            self._reply({"error": _message(exc)}, 503)
        except Busy as exc:
            self._reply({"error": _message(exc)}, 409)
        except (TooLarge, experiments.ExportTooLarge) as exc:
            self._reply({"error": _message(exc)}, 413)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self._reply({"error": _message(exc)}, 400)
        except (ConnectionError, TimeoutError):
            return
        except (OSError, RuntimeError, AttributeError, sqlite3.Error, subprocess.SubprocessError):
            self._reply({"error": "读取或处理失败，请在板端检查原始记录与日志"}, 500)

    def _write(self, path: str, q: dict, length: int) -> None:
        studio = self.server.studio
        if studio.read_only:
            raise PermissionError("服务处于只读模式")
        if path not in ("/api/run", "/api/cancel", "/api/media", "/api/review"):
            raise FileNotFoundError()
        upload = path == "/api/media"
        if length > (media.MAX_UPLOAD if upload else MAX_JSON):
            raise TooLarge("媒体文件最多 64 MiB，JSON 请求最多 16 KiB")
        mime = self.headers.get_content_type()
        if (not length or len(self.headers.get_all("Content-Type", [])) != 1
                or (upload and mime not in {"application/octet-stream", "image/jpeg", "image/png"}
                    and not mime.startswith("video/"))
                or (not upload and mime != "application/json")):
            raise ValueError("请求类型无效或正文为空")
        self._source.deadline = time.monotonic() + (90 if upload else IDLE_SECONDS)
        try:
            if upload:
                fps = float(q["fps"]) if q.get("fps") else None
                avi = _integer(q, "avi", 0, 0, 1)
                clip = studio.upload(q["name"], self.rfile, length, fps, float(q.get("offset", 0)), avi=bool(avi))
            else:
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("请求正文不完整")
        except TimeoutError:
            self._reply({"error": "请求正文读取超时"}, 408)
            return
        if upload:
            self._reply(_public(clip), 201)
            return
        row = parse_object(body, "request")
        if path == "/api/run":
            self._reply(_public(studio.start(row)), 202)
        elif path == "/api/review":
            if set(row) != {"id"} or not isinstance(row["id"], str):
                raise ValueError("只接受实验编号")
            self._reply(_public(studio.prepare_review(row["id"])), 201)
        else:
            studio.cancel(row["id"])
            self._reply({"status": "stopping"}, 202)

    def _read(self, path: str, q: dict) -> None:
        studio = self.server.studio
        runs = studio.runs
        key = q.get("id", "")
        if path == "/api/status":
            self._reply(_public(studio.status()))
        elif path == "/api/scenarios":
            self._reply(_public(experiments.scenarios()))
        elif path == "/api/batches":
            self._reply(_public(studio.batches()))
        elif path == "/api/media":
            self._reply(_public(media.library(studio.media_dir)))
        elif path == "/api/history":
            csv = q.get("csv") == "1"
            if "page" not in q:
                # Compatibility for existing small clients. The built-in UI always requests a page.
                self._reply(_public(experiments.history(runs, include_csv=csv, limit=512)))
                return
            ids = None
            if q.get("batch"):
                groups = studio.batches()["history"]
                ids = next((g["ids"] for g in groups if g["id"] == q["batch"]), None)
                if ids is None:
                    raise ValueError("批次不可用，请刷新后重试")
            self._reply(_public(history_page(
                runs, page=_integer(q, "page"), size=_integer(q, "size", 15, 1, 100),
                scope=q.get("scope", "lab"), search=q.get("search", ""), kind=q.get("kind", ""),
                include_csv=csv, ids=ids, focus=q.get("focus", ""))))
        elif path == "/api/report":
            self._reply(_report(experiments.report(key, runs)))
        elif path == "/api/summary":
            self._reply(_public(experiments.summarize_batch(q["batch"], runs)))
        elif path == "/api/compare":
            result = experiments.compare(q["ids"].split(","), runs)
            for delta in result["deltas"]:
                # Only apply the CLI's default limits to identical experiments.
                if (delta["comparable"] and not delta["changes"]
                        and not (set(delta["asset_changes"]) - {"binary"})):
                    delta["gate_failures"] = experiments.regressions({"runs": result["runs"], "deltas": [delta]})
            self._reply(_public(result))
        elif path == "/api/export":
            fmt = q["format"]
            ids = q["ids"].split(",")
            if len(ids) > 16 or len(set(ids)) != len(ids) or fmt not in ("csv", "json", "md"):
                raise ValueError("choose up to 16 distinct runs and one format")
            data = experiments.export((_report(experiments.report(k, runs)) for k in ids), fmt,
                                      max_bytes=MAX_REPLY)
            self._reply(data.encode(), mime={"csv":"text/csv","md":"text/markdown","json":"application/json"}[fmt],
                        download=f"visiontrack.{fmt}")
        elif path == "/api/reference":
            # Precomputed public results, independent of this user's runs and hardware.
            if q:
                raise ValueError("实板对照只提供发布版本")
            directory = ROOT / "handbook/results"
            source = directory / "reference.json"
            if source.resolve() != source or not source.is_file():
                raise ValueError("缺少随仓库发布的实测对照")
            reference = read_object(source, limit=128 << 10)
            if reference.get("version") != 1 or set(reference.get("sections", {})) != {
                    "schedule", "input", "traffic", "dual"}:
                raise ValueError("实测对照格式不受支持")
            self._reply(_public(reference))
        elif path == "/api/models":
            self._reply(_public(list_models(verify=q.get("verify") == "1")))
        elif path == "/api/device":
            self._reply(_public(studio.device.observe()))
        elif path == "/api/samples":
            self._reply(_public(studio.samples(key)))
        elif path == "/api/dispatch":
            self._reply(_public(studio.inspect(key, "dispatch", start=_integer(q, "start", low=-1),
                                               width=_integer(q, "width", 500, 200, 1000))))
        elif path == "/api/trace":
            self._reply(_public(studio.trace(key, _integer(q, "frame", 1, 1))))
        elif path == "/api/page":
            self._reply(_public(studio.inspect(key, "page", start=_integer(q, "start", 0, -1),
                                               size=_integer(q, "size", 30, 1, 90), seek=_integer(q, "seek"),
                                               live=q.get("live") == "1")))
        elif path == "/api/picture":
            if "pair" not in q or "camera" not in q:
                raise ValueError("missing pair or camera")
            self._reply(studio.inspect(key, "picture", pair=_integer(q, "pair"),
                                       camera=_integer(q, "camera", high=1)), mime="image/jpeg")
        elif path == "/api/track":
            self._reply(_public(studio.inspect(key, "track", camera=_integer(q, "camera", high=1),
                                               lid=_integer(q, "lid"), gid=_integer(q, "gid"),
                                               pair=_integer(q, "pair"), det=_integer(q, "det"))))
        elif path == "/api/checks":
            self._reply(_public(studio.inspect(key, "checks", score=q.get("score", ""), group=q.get("group", ""),
                                               outcome=q.get("outcome", ""), offset=_integer(q, "offset", 0))))
        elif path == "/api/events":
            self._reply(_public(studio.inspect(key, "events", gid=_integer(q, "gid"), offset=_integer(q, "offset", 0),
                                               event_type=q.get("filter", "all"))))
        else:
            raise FileNotFoundError()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--source-root", action="append", type=Path, default=[],
                        help="allow original replay manifests and their JPEGs below this folder")
    parser.add_argument("--calibration", type=Path, help="verified per-run floor calibration JSON")
    parser.add_argument("--read-only", action="store_true", help="disable upload, launch and cancellation")
    args = parser.parse_args()
    # Keep the key out of the native child's environment and access logs.
    token = os.environ.pop("VISIONTRACK_TOKEN", None)
    if not token and not sys.stdout.isatty():
        parser.error("set VISIONTRACK_TOKEN for non-interactive use")
    token = token or secrets.token_urlsafe(24)
    if len(token) < 20 or not token.isascii() or not token.isprintable() or " " in token:
        parser.error("VISIONTRACK_TOKEN must contain at least 20 printable non-space ASCII characters")
    if not 0 <= args.port <= 65535:
        parser.error("port out of range")
    try:
        calibration = GroundMap.read(args.calibration) if args.calibration else None
        studio = Workbench(args.runs, read_only=args.read_only, ground=calibration,
                           sources=tuple(p.resolve(strict=True) for p in args.source_root))
        with Server(args.port, studio, token) as server:
            address = f"http://127.0.0.1:{server.server_port}/"
            if sys.stdout.isatty():
                from urllib.parse import quote
                print("VisionTrack", address + "#token=" + quote(token, safe=""), flush=True)
            else:
                print("VisionTrack", address, flush=True)
            stop = threading.Event()
            for signum in (signal.SIGTERM, signal.SIGINT):
                signal.signal(signum, lambda *_: stop.set())
            server.timeout = .25
            while not stop.is_set():
                server.handle_request()
        return 0
    except (OSError, ValueError) as exc:
        print(f"VisionTrack: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
