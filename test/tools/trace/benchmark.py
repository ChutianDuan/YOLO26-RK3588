#!/usr/bin/env python3
"""Serial, resumable single-input COCO RK3588 experiment runner."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from compare import generate
from analyze import export, rows, write_json

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "test/fixtures/traffic/manifest.jsonl"
BASE = {"core-masks": "1,2,4", "infer-depth": 1, "surface-count": 8, "queue-policy": "latest"}


def cases():
    all_cases = {}

    def add(group, name, **flags):
        all_cases.setdefault(group, []).append((name, flags))

    add("E01", "trace-off", trace=False)
    add("E01", "baseline")
    add("E02", "packet-mutex", **{"packet-fifo": "on"})
    add("E02", "packet-spsc", **{"packet-spsc": "on"})
    for name, mask in zip("ABCDE", ["1", "3", "7", "1,2", "1,2,4"]):
        add("E03", "baseline" if name == "E" else "cores-" + name, **{"core-masks": mask})
    for n in (1, 2, 4, 8, 16):
        add("E04", "fifo-" + str(n), **{"queue-policy": "fifo", "infer-depth": n})
    for n in (3, 6, 8, 9, 12):
        add("E05", "baseline" if n == 8 else "surfaces-" + str(n), **{"surface-count": n})
    add("E06", "baseline")
    add("E06", "affinity", **{"worker-affinity": "on"})
    add("E07", "baseline")
    add("E07", "cpu-copy", **{"cpu-copy": "on"})
    add("E08", "latest", **{"queue-policy": "latest"})
    add("E08", "fifo-4", **{"queue-policy": "fifo", "infer-depth": 4})
    add("E08", "oldest-4", **{"queue-policy": "oldest", "infer-depth": 4})
    add("E09", "baseline")
    add("E09", "ordered", **{"ordered-results": "on"})
    add("E10", "soak")
    add("FP16", "fp16", fp16=True)
    return all_cases


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def revision() -> str | None:
    """Extract a revision when available, including on boards deployed from archives."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def fixture(run_dir: Path, original: Path, length: int) -> Path:
    source = list(rows(original))
    if len(source) < 2 or source[0].get("type") != "mjpeg_fixture" or length <= 0:
        raise ValueError("expected a nonempty MJPEG fixture and a positive length")
    names = [frame.get("file") for frame in source[1:]]
    if any(not isinstance(name, str) or Path(name).name != name or
           Path(name).suffix.lower() not in {".jpg", ".jpeg"} for name in names):
        raise ValueError("fixture filename must be a JPEG basename")
    capacity = source[0].get("max_packet_bytes", 960000)
    if type(capacity) is not int or not 4 <= capacity <= 64 * 1024**2:
        raise ValueError("invalid fixture JPEG capacity")
    assets = {}
    for name in dict.fromkeys(names):
        image = (original.parent / name).resolve(strict=True)
        if not image.is_file() or not 0 < image.stat().st_size <= capacity:
            raise ValueError("missing, empty or oversized fixture JPEG")
        assets[name] = image
    checksums = {name: sha(path) for name, path in assets.items()}
    source_sha = sha(original)

    def manifest_lines(count):
        yield json.dumps(dict(source[0], negotiated_fps=30)) + "\n"
        for i in range(count):
            frame = dict(file=names[i % len(names)], sequence=i, timestamp_ms=i * 1000 / 30)
            yield json.dumps(frame) + "\n"

    folder = run_dir / "input"
    manifest = folder / "manifest.jsonl"
    if folder.exists():
        settings = json.loads((folder / "source.json").read_text())
        count = settings["length"]
        if settings["source"] != source_sha or count < length:
            raise ValueError("existing fixture has different source or insufficient duration")
        if json.loads((folder / "checksums.json").read_text()) != checksums:
            raise ValueError("source JPEG content changed since fixture creation")
        for name, path in assets.items():
            linked = (folder / name).resolve(strict=True)
            if linked != path and sha(linked) != checksums[name]:
                raise ValueError(f"fixture JPEG mismatch: {name}")
        with manifest.open("rb") as stream:
            if any(
                stream.readline() != line.encode() for line in manifest_lines(count)
            ) or stream.read(1):
                raise ValueError("existing replay manifest is incomplete or changed")
        return manifest

    # 元数据和链接全部就绪后一次发布 input，中断后可重新生成。
    with tempfile.TemporaryDirectory(dir=run_dir, prefix=".fixture-") as temp:
        staged = Path(temp) / "input"
        staged.mkdir()
        for name, path in assets.items():
            (staged / name).symlink_to(path)
        write_json(staged / "source.json", dict(source=source_sha, length=length))
        write_json(staged / "checksums.json", checksums)
        with (staged / manifest.name).open("x") as stream:
            stream.writelines(manifest_lines(length))
        staged.rename(folder)
    return manifest


def execute(root, args, manifest, name, flags, mode, rep, seconds):
    run = root / f"{mode}-{name}-{rep}"
    bench = dict(warmup=args.warmup, seconds=seconds, mode=mode, rep=rep)
    prior = run / "summary.json"
    model = (
        ROOT
        / "yolo_model_rknn"
        / "yolo26s_coco"
        / ("yolo26s_coco_fp16.rknn" if flags.get("fp16") else "yolo26s_coco_int8.rknn")
    )
    camera_config = ROOT / "yolo_run/config/camera_coco640.yaml"
    cfgfile = run / "config.json"
    business = root / (run.name + ".jsonl")
    enabled = flags.get("trace", True)
    cmd = [
        str(args.binary),
        "--config",
        str(camera_config),
        "--model",
        str(model),
        "--replay",
        str(manifest),
        "--replay-paced",
        "on" if mode == "paced" else "off",
        "--preview",
        "off",
        "--stream",
        "off",
        "--stabilize",
        "on",
        "--output",
        str(business),
        "--warmup-seconds",
        str(args.warmup),
        "--benchmark-seconds",
        str(seconds),
    ]
    options = dict(BASE, **{k: v for k, v in flags.items() if k not in ("trace", "fp16")})
    # A full FIFO backpressures its producer. In unpaced mode the decoder
    # also waits for an output surface up to the native inference timeout.
    if mode == "unlimited" and "queue-policy" not in flags:
        options["queue-policy"] = "fifo"
    for k, v in options.items():
        cmd.extend(["--" + k, str(v)])
    if enabled:
        cmd += ["--trace-dir", str(run)]
    if cfgfile.exists():
        try:
            last = json.loads(cfgfile.read_text())
        except json.JSONDecodeError:
            last = {}  # Interrupted writes from older recorders are archived below.
        if last.get("status") == "completed" and "benchmark" in last:
            paths = {"--config", "--model", "--replay", "--output", "--trace-dir"}

            def controls(command):
                return {k: v for k, v in zip(command[1::2], command[2::2]) if k not in paths}

            if controls(last["command"]) != controls(cmd) or last["trace_enabled"] != enabled:
                raise ValueError(f"{run.name}: resume mismatch in pipeline options")
            if "config_sha256" in last and last["config_sha256"] != sha(camera_config):
                raise ValueError(f"{run.name}: camera configuration content changed")
            for key, current in (
                ("benchmark", bench),
                ("binary_sha256", sha(args.binary)),
                ("model_sha256", sha(model)),
                ("fixture_sha256", sha(manifest)),
                ("image_checksums_sha256", sha(manifest.parent / "checksums.json")),
            ):
                if last.get(key) != current:
                    raise ValueError(f"{run.name}: resume mismatch in {key}")
            if not (run / "business.jsonl").exists() and business.is_file():
                (run / "business.jsonl").hardlink_to(business)
            outputs = (
                "summary.json",
                "report.html",
                "report.md",
                "trace.json",
                "trace.bin",
                "frame_metrics.csv",
                "resource_metrics.csv",
            )
            if all((run / path).is_file() and (run / path).stat().st_size for path in outputs):
                try:
                    cached = json.loads(prior.read_text())
                    if cached.get("experiment") == run.name:
                        return cached
                except json.JSONDecodeError:
                    pass
            return export(run)
    if run.exists():
        cfg = run / "config.json"
        log = root / (run.name + ".log")
        if not log.is_file() or (
            any(run.iterdir())
            and not (cfg.exists() or business.exists() or (run / "trace.bin").exists())
        ):
            raise ValueError(f"unrecognized output directory {run}")
        archive = root / "interrupted" / f"{run.name}-{time.time_ns()}"
        archive.mkdir(parents=True)
        for artifact in (run, log, business):
            if artifact.exists():
                artifact.rename(archive / artifact.name)
        print("Preserved incomplete run in", archive, flush=True)
    if not enabled:
        run.mkdir()
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    print("RUN", run.name, flush=True)
    with (root / (run.name + ".log")).open("w") as log:
        subprocess.run(
            cmd, env=env, stdout=log, stderr=log, check=True, timeout=seconds + args.warmup + 120
        )
    cfg = json.loads(cfgfile.read_text()) if enabled else {}
    # A copied experiment directory also carries the independent business log.
    (run / "business.jsonl").hardlink_to(business)
    summary = None
    for row in rows(business):
        if row.get("type") == "summary":
            summary = row
    if summary is None or summary.get("status") != "completed":
        raise RuntimeError(f"{run.name}: missing successful pipeline summary")
    if (
        summary.get("capture_last_ms", summary["capture_origin_ms"] + summary["elapsed_ms"])
        - summary["capture_origin_ms"]
        + 1
        < (args.warmup + seconds) * 1000
    ):
        raise RuntimeError("input exhausted before the measurement window completed")
    cfg.update(
        trace_enabled=enabled,
        benchmark=bench,
        model=str(model),
        precision="fp16" if flags.get("fp16") else "int8",
        model_sha256=sha(model),
        config_sha256=sha(camera_config),
        binary_sha256=sha(args.binary),
        fixture_sha256=sha(manifest),
        image_checksums_sha256=sha(manifest.parent / "checksums.json"),
        command=cmd,
        source=mode + " replay",
        status=summary["status"],
        kernel=platform.release(),
        pipeline=summary,
        git=revision(),
    )
    cfg["policies"] = {
        str(p): p.read_text().strip()
        for p in [
            *Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_governor"),
            *Path("/sys/class/devfreq").glob("*npu*/governor"),
        ]
        if p.is_file()
    }
    write_json(cfgfile, cfg)
    return export(run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--groups", default=",".join(cases()))
    p.add_argument("--modes", default="paced,unlimited")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=float, default=10)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--soak-seconds", type=float, default=600)
    p.add_argument("--fixture", type=Path, default=FIXTURE)
    p.add_argument("--prepare-only", action="store_true",
                   help="prepare the continuous 30 FPS MJPEG manifest and exit without inference")
    p.add_argument("--binary", type=Path, default=ROOT / "yolo_run/build-rk3588/camera_live")
    a = p.parse_args()
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".benchmark.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error("another benchmark is using this output directory")
    groups = a.groups.split(",")
    modes = a.modes.split(",")
    if (
        not set(groups) <= cases().keys()
        or not set(modes) <= {"paced", "unlimited"}
        or not all(map(math.isfinite, (a.seconds, a.soak_seconds, a.warmup)))
        or min(a.seconds, a.soak_seconds, a.repeats) <= 0
        or a.warmup < 0
    ):
        p.error("invalid experiment settings")
    length = math.ceil(
        (a.warmup + max(a.seconds, a.soak_seconds if "E10" in groups else 0) + 2)
        * (300 if "unlimited" in modes else 30)
    )
    manifest = fixture(root, a.fixture, length)
    if a.prepare_only:
        print(manifest)
        return
    comparison = root / "comparison.json"
    previous = json.loads(comparison.read_text()) if comparison.exists() else []
    results = {row["experiment"]: row for row in previous}
    seen = set()
    for rep in range(1, a.repeats + 1):
        for group in groups:
            items = cases()[group]
            for name, flags in (reversed(items) if rep % 2 == 0 else items):
                for mode in modes:
                    key = (mode, name, rep)
                    if key in seen:
                        continue
                    seen.add(key)
                    stats = execute(
                        root,
                        a,
                        manifest,
                        name,
                        flags,
                        mode,
                        rep,
                        a.soak_seconds if group == "E10" else a.seconds,
                    )
                    results[stats["experiment"]] = stats
                    write_json(comparison, list(results.values()))
    generate(root, list(results.values()))
    print("Completed", len(seen), "requested runs;", len(results), "in comparison", flush=True)


if __name__ == "__main__":
    main()
