"""Run a balanced comparison of two camera_multi_live builds and JPEG publishing."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
from threading import Event

from test.tools import board_compare as board
from edgevision import experiments as lab
from edgevision.measurements import read_object
from edgevision.models import sha256_file

# Six permutations. Every treatment occupies each position twice and each
# ordered pair is consecutive twice within a round.
ORDER = ("BAW", "WBA", "AWB", "BWA", "ABW", "WAB")
GROUPS = {"B": "before", "A": "after", "W": "web"}
PARAMS = {"warmup_seconds": 10, "benchmark_seconds": 60, "sync_tolerance_ms": 20.0,
          "schedule": "shared", "reid": True, "preview": False, "web_fps": 0,
          "model": "yolo26s_coco_int8", "osnet_model": "osnet_x0_25_fp16", "osnet_interval_ms": 100,
          "osnet_queue_depth": 8}


def _write(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, allow_nan=False, indent=2)
        output.write("\n")


def _command(job: dict, program: Path, treatment: str, directory: Path) -> list[str]:
    command = [str(program), *job["command"][1:]]
    command[command.index("--output-dir") + 1] = str(directory / "output")
    if treatment == "B":
        # Original CLI uses the same hard-wired detector and has no publisher.
        for option in ("--config", "--model", "--web-fps", "--osnet-interval-ms", "--osnet-queue-depth"):
            offset = command.index(option)
            del command[offset:offset+2]
    elif treatment == "W":
        command[command.index("--web-fps") + 1] = "8"
    return command


def collect(folder: Path, before: Path, manifest: Path, cancel: Event) -> None:
    job = lab.plan("dual-replay", PARAMS, inputs=[str(manifest)] * 2, runs=folder)
    after = Path(job["command"][0])
    if not before.is_file() or before.samefile(after) or not os.access(before, os.X_OK):
        raise ValueError("expected an executable copy of the old camera_multi_live")
    with lab._lock(lab.RUNS):
        folder.mkdir(mode=0o700)
        fingerprint = lab.fingerprint(job, cancel)
        if fingerprint["inputs"][0]["last_ms"] - fingerprint["inputs"][0]["first_ms"] < 70_000:
            raise ValueError("provide a paced replay longer than 70 s")
        programs = {}
        for key, src in (("before", before), ("after", after)):
            programs[key] = Path(shutil.copy(src, folder / key))
        hashes = {key: sha256_file(path) for key, path in programs.items()}
        if hashes["before"] == hashes["after"] or hashes["after"] != fingerprint["assets"]["binary"]:
            raise ValueError("identical or unstable executable snapshots")
        _write(folder / "setup.json", {"order": list(ORDER), "params": PARAMS, "fingerprint": fingerprint,
                                       "binary_sha256": hashes})
        with (folder / "records.jsonl").open("x", encoding="utf-8") as log:
            for i, order in enumerate(ORDER, 1):
                for code in order:
                    name = f"{i}-{GROUPS[code]}"
                    path = folder / name
                    path.mkdir(mode=0o700)
                    program = programs["before" if code == "B" else "after"]
                    command = _command(job, program, code, path)
                    now = datetime.now(timezone.utc).isoformat()
                    print(now, name, flush=True)
                    status, exit_code = lab._monitor(dict(job, command=command, directory=path), cancel)
                    if status != "completed":
                        raise RuntimeError(f"failed {name}, {status}, exit={exit_code}, see native.log")
                    files = {s: sha256_file(path / "output" / s)
                             for s in ("events.jsonl", "summary.json", "samples.jsonl")}
                    print(json.dumps({"name": name, "started": now, "sha256": files}), file=log, flush=True)
        if (fingerprint != lab.fingerprint(job, cancel)
                or hashes != {key: sha256_file(path) for key, path in programs.items()}):
            raise ValueError("build, inputs or policy changed during series")
        _write(folder / "complete.json", {"setup": sha256_file(folder / "setup.json"),
                                         "records": sha256_file(folder / "records.jsonl")})


def analyze(folder: Path) -> dict:
    seal = read_object(folder / "complete.json")
    if seal != {"setup": sha256_file(folder / "setup.json"), "records": sha256_file(folder / "records.jsonl")}:
        raise ValueError("campaign metadata changed")
    setup = read_object(folder / "setup.json")
    for key in ("before", "after"):
        if setup["binary_sha256"][key] != sha256_file(folder / key):
            raise ValueError("executable changed")
    records = list(board.rows(folder / "records.jsonl"))
    expected = [f"{i}-{GROUPS[t]}" for i, order in enumerate(ORDER, 1) for t in order]
    if (setup["order"] != list(ORDER) or setup["params"] != PARAMS
            or [r["name"] for r in records] != expected):
        raise ValueError("incomplete campaign or invalid experiment order")
    runs, checks = {}, []
    for i, row in enumerate(records):
        name = row["name"]
        path = folder / name / "output"
        if i % 3 == 0:
            seen = {}
        group = name.split("-", 1)[1]
        meta = board._first(path / "events.jsonl")
        if (meta.get("web_fps", 0) != (8 if group == "web" else 0)
                or meta.get("warmup_seconds", 10) != 10 or meta["benchmark_seconds"] != 60
                or meta["sync_tolerance_ms"] != 20 or meta.get("preview", False)
                or meta.get("osnet_interval_ms", 100 if group == "before" else None) != PARAMS["osnet_interval_ms"]
                or meta.get("osnet_queue_depth", 8 if group == "before" else None) != PARAMS["osnet_queue_depth"]
                or any(Path(meta[k]).stem != PARAMS[k] for k in ("model", "osnet_model"))):
            raise ValueError(f"configuration mismatch for {name}")
        result, seen[group] = board._dual(path)
        if result["sha256"] != {k.split(".")[0]: v for k, v in row["sha256"].items()}:
            raise ValueError(f"changed output for {name}")
        runs[name] = {"started": row["started"], **result}
        if i % 3 == 2:
            checks.append({"shared": board.overlap(seen["before"], seen["after"]),
                           "web": board.overlap(seen["after"], seen["web"])})
    medians = {g: board._aggregate([runs[f"{i}-{g}"] for i in range(1, len(ORDER)+1)], rounds=len(ORDER))
               for g in GROUPS.values()}
    deltas = {tag: board._aggregate([medians[a], medians[b]], difference=True)
              for tag, a, b in (("shared", "before", "after"), ("web", "after", "web"))}
    return board._rounded({"schema_version": 1, **setup, "median": medians, "delta": deltas,
                           "overlap": checks, "runs": runs})


def plot(data: dict) -> str:
    """Frame p99 per treatment, not stacked or averaged sub-stage percentiles."""
    colors = ("#717d91", "#00796d", "#3566cb")
    groups = list(GROUPS.values())
    rounds = len(ORDER)
    points = {(c, g): [data["runs"][f"{i}-{g}"]["channels"][c]["detection_ms"]["p99"]
                        for i in range(1, rounds+1)] for c in (0, 1) for g in groups}
    maximum = max(max(row) for row in points.values())
    top = max(20, math.ceil(maximum/20) * 20)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="404" viewBox="0 0 1040 404">',
           '<title>双路定速回放，逐轮采集到检测完成 P99，单位为毫秒，越低越好</title>',
           '<rect width="1040" height="404" rx="14" fill="#f7f9fb"/>',
           '<g font-family="Noto Sans CJK SC, sans-serif" font-size="14" fill="#172233">',
           '<text x="32" y="38" font-weight="bold" font-size="21">采集至检测完成 · P99（ms）</text>']
    for index, label in enumerate(("改造前", "改造后", "改造后 + Web 8")):
        x = 620 + index*115
        svg.append(f'<circle cx="{x}" cy="32" r="5" fill="{colors[index]}"/><text x="{x+12}" y="37">{label}</text>')
    for c in (0, 1):
        left = 72 + 508*c
        svg.append(f'<text x="{left}" y="81" font-size="17" font-weight="600">通道 {"AB"[c]}</text>')
        for i in range(5):
            y = 304-50*i
            svg.append(f'<path stroke="#d5e0e6" d="M{left} {y}h415"/>'
                       f'<text x="{left-13}" y="{y+5}" fill="#52657c" text-anchor="end">{i*top//4}</text>')
        for i in range(rounds):
            svg.append(f'<text x="{left+83*i}" y="332" text-anchor="middle">{i+1}</text>')
        for g, color in zip(groups, colors):
            line = [(left+83*i, 304-200*v/top) for i, v in enumerate(points[c, g])]
            pairs = " ".join(f"{x},{y:.2f}" for x, y in line)
            svg.append(f'<polyline stroke="{color}" fill="none" stroke-width="2.5" points="{pairs}"/>')
            for (x, y), v in zip(line, points[c, g]):
                svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="4.6" fill="{color}" stroke="#fff">'
                           f'<title>{v:.2f} ms</title></circle>')
    svg.append('<text x="32" y="379" fill="#52657c">每轮各运行三种配置，轮换先后顺序。预热 10 秒，计量 60 秒。Web 仅发布帧对，未连接浏览器。</text></g></svg>')
    return "\n".join(svg)+"\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    run = commands.add_parser("collect")
    run.add_argument("folder", type=Path)
    run.add_argument("--before", type=Path, required=True)
    run.add_argument("--manifest", type=Path, required=True)
    read = commands.add_parser("report")
    read.add_argument("folder", type=Path)
    read.add_argument("--output", type=Path, required=True)
    read.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.mode == "collect":
            stop = Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: stop.set())
            collect(args.folder.resolve(), args.before, args.manifest.resolve(strict=True), stop)
        else:
            if args.output.resolve() == args.plot.resolve() or any(p.exists() or p.is_symlink()
                                                                   for p in (args.output, args.plot)):
                raise ValueError("two distinct new report filenames required")
            result = analyze(args.folder)
            chart = plot(result)
            _write(args.output, result)
            with args.plot.open("x", encoding="utf-8") as stream:
                stream.write(chart)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        print(f"dual_series: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
