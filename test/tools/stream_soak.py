#!/usr/bin/python3
"""Manually started real-camera stream soak. No services or unrelated PIDs touched."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

if __package__:
    from .paths import WORKSPACE, build_directory
else:
    from paths import WORKSPACE, build_directory


def loopback_config(config: str, port: int) -> str:
    """Apply only to the temporary test server. Fail closed if the template drifts."""
    lines = config.splitlines()
    required = ["rtspTransports: [tcp]", *(f"{name}: false" for name in
                ("api", "metrics", "pprof", "playback", "rtmp", "hls", "srt", "moq"))]
    replacements = {"rtspAddress: :8554": f"rtspAddress: 127.0.0.1:{port}",
                    "webrtc: true": "webrtc: false", "    ips: []": "    ips: [127.0.0.1]"}
    for expected in [*required, *replacements]:
        if lines.count(expected) != 1:
            raise ValueError(f"review MediaMTX test isolation before launch: expected {expected!r}")
    return "\n".join(replacements.get(line, line) for line in lines) + "\n"


def local_port(kind: int) -> int:
    with socket.socket(socket.AF_INET, kind) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=build_directory("camera_live"))
    parser.add_argument("--device", type=Path, default=os.getenv("YOLO_TEST_CAMERA") or None)
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.device:
        parser.error("specify --device or set YOLO_TEST_CAMERA")
    if not math.isfinite(args.seconds) or args.seconds < 1:
        parser.error("seconds must be finite and at least 1")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    project = WORKSPACE
    children, files = [], []
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("MTX_", "RTSP_"))
           and k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME")}
    interrupted = False

    def signal_stop(*_):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal_stop)

    def start(name, command):
        log = (root/(name+".log")).open("wb"); files.append(log)
        p = subprocess.Popen(list(map(str,command)),stdin=subprocess.DEVNULL,stdout=log,stderr=log,env=env)
        children.append(p)
        return p

    def stop(p, sig=signal.SIGTERM):
        if p.poll() is None:
            p.send_signal(sig)
            try:
                p.wait(timeout=7)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait(timeout=3)

    rtsp_port = local_port(socket.SOCK_STREAM)
    input_port = local_port(socket.SOCK_DGRAM)
    url = f"rtsp://127.0.0.1:{rtsp_port}/camera1"
    config = root / "mediamtx.yml"
    config.write_text(loopback_config((project / "yolo_run/deploy/mediamtx.yml").read_text(), rtsp_port))
    started = time.monotonic()
    previous = {}

    def process_sample(pid):
        base = Path(f"/proc/{pid}")
        try:
            stat = (base/"stat").read_text().rsplit(") ",1)[1].split()
            cpu = (int(stat[11])+int(stat[12]))/os.sysconf("SC_CLK_TCK")
            rss = int((base/"statm").read_text().split()[1])*os.sysconf("SC_PAGESIZE")/1048576
            now = time.monotonic()
            old = previous.get(pid)
            previous[pid] = (now,cpu)
            return dict(pid=pid,rss_mb=rss,fd_count=len(list((base/"fd").iterdir())),
                        cpu_percent=(cpu-old[1])*100/(now-old[0]) if old else None)
        except (OSError,ValueError):
            return dict(pid=pid,unavailable=True)

    def child_pids(parent):
        found = []
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                if int(stat.read_text().rsplit(") ",1)[1].split()[1]) == parent:
                    found.append(int(stat.parent.name))
            except (OSError,ValueError,IndexError):
                pass
        return found

    report = {"rtsp_url": url, "udp_port": input_port}
    try:
        server = start("mediamtx", [project/"tools/mediamtx/v1.21.2/mediamtx", config])
        pub = start("publisher", ["/usr/bin/python3", project/"yolo_run/deploy/publish_rtsp.py",
                                  "--input-port", input_port, "--url", url])
        camera = start("camera", [args.build_dir.resolve()/"camera_live", "--device", args.device, "--preview", "off",
                                  "--stream", "on", "--stream-port", input_port, "--output", root/"camera.jsonl"])
        deadline = time.monotonic()+40
        while time.monotonic() < deadline:
            if interrupted or any(child.poll() is not None for child in children):
                raise RuntimeError("stream startup interrupted or a child exited")
            try:
                probe = subprocess.run(["/usr/bin/ffprobe","-v","error","-rtsp_transport","tcp","-analyzeduration","300000",
                                        "-probesize","65536","-show_streams","-of","json",url],capture_output=True,timeout=8,env=env)
            except subprocess.TimeoutExpired:
                continue
            if probe.returncode == 0 and json.loads(probe.stdout).get("streams"):
                (root/"ffprobe.json").write_bytes(probe.stdout)
                break
            time.sleep(.25)
        else:
            raise RuntimeError("stream not available")
        reader = start("reader", ["/usr/bin/ffmpeg","-nostdin","-v","warning","-rtsp_transport","tcp","-i",url,
                                  "-map","0:v:0","-c:v","copy","-f","null","-"])
        report["startup_s"] = time.monotonic()-started
        started = time.monotonic()  # Measure the complete requested duration after publication is ready.
        last_notice = -60
        with (root/"resources.jsonl").open("w") as samples:
            while not interrupted and time.monotonic()-started < args.seconds:
                elapsed = time.monotonic()-started
                if any(child.poll() is not None for child in children):
                    raise RuntimeError("soak process exited")
                row = dict(elapsed_s=elapsed,camera=process_sample(camera.pid),mediamtx=process_sample(server.pid),
                           publisher=process_sample(pub.pid),reader=process_sample(reader.pid))
                publisher_children = child_pids(pub.pid)
                if len(publisher_children) > 1:
                    raise RuntimeError("unbounded publisher children")
                row["ffmpeg"] = [process_sample(p) for p in publisher_children]
                try:
                    row["npu_load"] = Path("/sys/kernel/debug/rknpu/load").read_text().strip()
                except OSError as exc:
                    row["npu_load_error"] = str(exc)
                temperatures = []
                for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
                    try:
                        temperatures.append(int(path.read_text()) / 1000)
                    except (OSError, ValueError):
                        continue
                row["temperature_c"] = max(temperatures, default=None)
                samples.write(json.dumps(row)+"\n"); samples.flush()
                if elapsed-last_notice >= 60:
                    print(json.dumps(dict(elapsed_s=round(elapsed,1),camera=row["camera"],temperature_c=row["temperature_c"])),flush=True)
                    last_notice = elapsed
                time.sleep(min(2,max(0,args.seconds-(time.monotonic()-started))))
        report["wall_duration_s"] = time.monotonic()-started
        if not interrupted and any(child.poll() is not None for child in children):
            raise RuntimeError("soak process exited during the last interval")
        stop(camera,signal.SIGINT)
        summary = None
        with (root/"camera.jsonl").open() as source:
            for line in source:
                row=json.loads(line)
                if row["type"] == "summary":
                    summary=row
        if camera.returncode or not summary or summary.get("status") != "interrupted":
            raise RuntimeError("camera did not shut down cleanly")
        stream = summary.get("stream", {})
        if stream.get("status") != "stopped" or stream.get("encoded", 0) <= 0 or stream.get("send_errors") != 0:
            raise RuntimeError("stream validation failed, see camera.jsonl")
        data = [json.loads(line) for line in (root/"resources.jsonl").read_text().splitlines()]
        available = [r for r in data if not r["camera"].get("unavailable")]
        stable = [r for r in available if r["elapsed_s"] >= 30] or available
        report.update(status="interrupted" if interrupted else "completed",requested_duration_s=args.seconds,summary=summary,
            stable_camera_fd_min=min((r["camera"]["fd_count"] for r in stable), default=None),
            stable_camera_fd_max=max((r["camera"]["fd_count"] for r in stable), default=None),
            stable_camera_rss_first_mb=stable[0]["camera"]["rss_mb"] if stable else None,
            stable_camera_rss_last_mb=stable[-1]["camera"]["rss_mb"] if stable else None,
            max_temperature_c=max((r["temperature_c"] for r in data if r["temperature_c"] is not None), default=None),
            mac_rtsp="not verified on a real Mac",browser_playback="not verified in a real browser")
        (root/"report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)
        if interrupted:
            raise SystemExit(130)
    finally:
        for child in reversed(children):
            stop(child)
        for file in files:
            file.close()


if __name__ == "__main__":
    main()
