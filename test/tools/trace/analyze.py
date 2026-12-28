#!/usr/bin/env python3
"""Offline reader for the versioned RK3588 camera trace. Python standard library."""

import argparse
import collections
import csv
import json
import math
import struct
from pathlib import Path

RECORD = struct.Struct("<QQQQIIIHH")
HEADER = struct.Struct("<8sIIII")
KINDS = "instant begin end enter leave evict acquire release drop error counter".split()
REASONS = {1: "replaced", 2: "shutdown", 3: "pool exhausted", 4: "late", 5: "rate limit"}


def write_json(path, data):
    from uuid import uuid4

    temporary = path.with_name(f".{path.name}.{uuid4().hex}")
    try:
        with temporary.open("x") as out:
            if path.exists():
                temporary.chmod(path.stat().st_mode & 0o777)
            json.dump(data, out, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def quantiles(values):
    data = sorted(x for x in values if x is not None)
    if not data:
        return {}
    return {
        **{f"p{p}": data[math.ceil(len(data) * p / 100) - 1] for p in (50, 95, 99)},
        "max": data[-1],
        "count": len(data),
    }


def write_csv(path, data, fields):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                    for k, v in row.items()
                }
            )


def read_trace(path):
    with path.open("rb") as f:
        if f.read(HEADER.size) != HEADER.pack(b"Y26TRACE", 1, 48, 0x01020304, 1):
            raise ValueError("Unsupported binary format or clock")
        raw = f.read()
    end = len(raw) - len(raw) % RECORD.size
    events = sorted(RECORD.iter_unpack(memoryview(raw)[:end]), key=lambda e: (e[0], e[4], e[6]))
    return events, end != len(raw)


def frame_row(fid):
    return dict(
        frame=fid,
        sequence=None,
        capture=None,
        valid=False,
        detection=None,
        output=None,
        correction=None,
        encoded=None,
        snapshot=None,
        terminal=None,
        reasons=[],
        failed=[],
        stream=False,
    )


def load_config(run):
    config = json.loads((run / "config.json").read_text())
    args = config.get("arguments", {})
    seconds = float(args.get("--benchmark-seconds", 0))
    if "benchmark" not in config and seconds > 0:
        config["benchmark"] = dict(seconds=seconds, warmup=float(args.get("--warmup-seconds", 0)))
    return config


def reconstruct(run):
    config = load_config(run)
    events, truncated = read_trace(run / "trace.bin")
    stages = config["stages"]
    origin = events[0][0] if events else 0
    threads = {e[4]: config["lanes"][e[3]] for e in events if stages[e[8]] == "Thread"}
    last_poll = {}
    ready_at = {}
    queued_at = {}
    handoffs = []
    published = {}
    snapshots = []
    frames = {}
    spans = []
    pending = {}
    counters = []
    capacities = {}
    samples = []
    diagnostics = []
    outstanding = collections.defaultdict(set)
    leases = {}
    depth = collections.Counter()
    serials = collections.Counter()
    gaps = 0

    def problem(message):
        if len(diagnostics) < 100:
            diagnostics.append(message)

    def interval(key, t, lane, fid, stage, res, begin):
        if begin:
            if key in pending:
                problem("duplicate begin: " + str(key))
            pending[key] = (t, lane, fid, stage, res)
        else:
            start = pending.pop(key, None)
            if start is None:
                problem("missing begin: " + str(key))
                return
            a, owner, first, kind, r = start
            spans.append([a, t, owner, fid or first, kind, r])

    def fail(row, branch, reason):
        row["reasons"].append(branch + ": " + reason)
        row["failed"].append(branch)

    totals = collections.Counter()
    for count, (ts, fid, span, value, tid, res, serial, kind, stage) in enumerate(events, 1):
        t = (ts - origin) / 1000
        if count % 1024 == 0 or count == len(events):
            counters.append([t, "Trace records", count, 0, "collector"])
        s = stages[stage]
        k = KINDS[kind]
        lane = threads.get(tid, str(tid))
        if serial != serials[tid] + 1:
            gaps += max(0, serial - serials[tid] - 1)
        serials[tid] = serial
        if fid and fid not in frames:
            frames[fid] = frame_row(fid)
        row = frames.get(fid)
        if (
            (k == "begin" and s == "Track") or (k == "drop" and s == "Correction")
        ) and fid in ready_at:
            begin, owner = ready_at.pop(fid)
            spans.append([begin, t, owner, fid, "Ready batch / reorder", 0])
        if k in ("begin", "end"):
            interval(("span", span), t, lane, fid, s, res, k == "begin")
            if s == "Poll" and k == "end" and spans and spans[-1][4] == "Poll":
                last_poll[tid] = spans[-1] if value else None
            if s == "Dqbuf" and k == "end":
                poll = last_poll.pop(tid, None)
                if fid and poll:
                    poll[3] = fid
        elif k in ("enter", "leave", "evict"):
            key = (s, fid)
            wait = outstanding[s]
            if k == "enter":
                queued_at[key] = (t, lane)
                wait.add(fid)
                interval(key, t, s, fid, s, res, True)
            elif fid in wait:
                ts0, source = queued_at.pop(key)
                if k == "leave":
                    handoffs.append([ts0, t, source, lane, fid, s])
                    if s == "Result queue":
                        ready_at[fid] = (t, lane)
                wait.remove(fid)
                interval(key, t, s, fid, s, res, False)
            elif k == "leave":
                problem("queue leave without enter: " + str(key))
            counters.append([t, s, len(wait), fid, k])
            totals[s, k] += 1
            counters.append([t, s + " " + k, totals[s, k], fid, "total"])
            if k == "evict":
                fail(row, s, REASONS.get(value, str(value)))
        elif k in ("acquire", "release"):
            key = (s, res)
            generation = ("lease", span)
            if k == "acquire":
                if key in leases:
                    problem("overlapping pool slot: " + str(key))
                leases[key] = span
                depth[s] += 1
            else:
                if leases.pop(key, None) != span:
                    problem("unexpected buffer generation: " + str(key))
                depth[s] -= 1
            if depth[s] < 0 or depth[s] > capacities.get(s, float("inf")):
                problem("invalid pool occupancy: " + s)
            interval(generation, t, f"{s} {res}", fid, s, f"{res}/{span}", k == "acquire")
            counters.append([t, s, depth[s], fid, k])
        elif k == "instant" and s == "Packet pool" and (s, res) in leases:
            # Device owned this slot before DQBUF. Split its residency at each
            # ownership handoff so earlier driver time has no invented frame ID.
            key = ("lease", leases[s, res])
            previous = pending.get(key)
            if previous:
                a, owner, old, kind, r = previous
                spans.append([a, t, owner, old, kind, r])
                pending[key] = (t, owner, fid, kind, r)
        elif k == "counter" and s == "Pool capacity":
            capacities[stages[res]] = value
        elif k in ("drop", "error") and row:
            reason = (
                {1: "corrupt packet", 2: "nonmonotonic timestamp"}.get(value)
                if s == "Rejected capture"
                else REASONS.get(value)
            )
            fail(row, s, reason or "error")
        elif k == "instant" and row:
            if s == "Correction":
                published[fid] = (t, lane)
            if s == "Capture":
                row.update(capture=t, sequence=value)
            elif s == "Valid":
                row.update(valid=True, sequence=value)
            elif s in ("Detection", "Output", "Correction", "Encoded"):
                row[s.lower()] = t
            elif s == "Snapshot":
                row["snapshot"] = value or None
                if value:
                    snapshots.append((t, lane, fid, value))
            elif s == "Stream submit":
                row["stream"] = bool(value)
            elif s in ("SourceTime", "SourceFlags", "Raw sequence", "Capture slot"):
                row[s] = value
        if row and (
            k in ("evict", "drop", "error") or s in ("Detection", "Output", "Correction", "Encoded")
        ):
            row["last_outcome"] = t
    if pending:
        problem(f"{len(pending)} open spans")
    if any(outstanding.values()) or leases:
        problem("queue or pool still occupied at recording end")
    producers = config.get("producers", [])
    lost = max(gaps, sum(r["lost"] for r in producers))
    if truncated or config.get("status") != "completed":
        problem("incomplete recording or interrupted pipeline")
    if producers and sum(r["attempted"] - r["lost"] for r in producers) != len(events):
        problem("footer record count mismatch")
    if lost:
        problem(f"{lost} trace records lost")
    for producer in producers:
        if producer.get("last_loss_ns"):
            counters.append(
                [
                    (producer["last_loss_ns"] - origin) / 1000,
                    "Trace events dropped",
                    producer["lost"],
                    0,
                    "producer total",
                ]
            )
    for f in frames.values():
        dropped = set(f["failed"])
        pre = bool(dropped & {"Packet queue", "Decode", "Rejected capture"})
        det = pre or f["detection"] is not None or bool(dropped & {"Inference queue", "Detection"})
        out = pre or f["output"] is not None or "Output queue" in dropped
        correction = (
            f["detection"] is None or f["correction"] is not None or "Correction" in dropped
        )
        stream = (
            not f["stream"]
            or f["encoded"] is not None
            or bool(dropped & {"Encode queue", "Encoded"})
        )
        if f["capture"] is not None and det and out and correction and stream:
            f["terminal"] = f.get("last_outcome")
        for field in ("detection", "output", "terminal"):
            f[field + "_ms"] = (
                (f[field] - f["capture"]) / 1000
                if f[field] is not None and f["capture"] is not None
                else None
            )
        source = frames.get(f["snapshot"])
        f["snapshot_age_ms"] = (
            (f["output"] - source["capture"]) / 1000
            if source and source["capture"] is not None and f["output"] is not None
            else None
        )
    try:
        for sample in rows(run / "samples.jsonl"):
            samples.append([(sample["timestamp_ns"] - origin) / 1000, sample["values"]])
    except (json.JSONDecodeError, KeyError, TypeError) as err:
        problem(f"resource sampling incomplete after {len(samples)} rows: {err}")
    if config.get("sample_error"):
        problem("resource sampler reported an error")
    changes = []
    for f in frames.values():
        if f["capture"] is not None:
            changes.append((f["capture"], 1, f["frame"]))
            flags = f.get("SourceFlags")
            f["source_domain"] = (
                "media PTS" if "replay" in config.get("source", "") else "unverified"
            )
            if flags is not None and flags & 0xE000 == 0x2000 and "SourceTime" in f:
                delay = (origin + f["capture"] * 1000 - f["SourceTime"]) / 1e6
                if delay >= 0:
                    f.update(source_domain="V4L2 CLOCK_MONOTONIC", device_to_capture_ms=delay)
        if f["terminal"] is not None:
            changes.append((f["terminal"], -1, f["frame"]))
    in_flight = 0
    for t, change, fid in sorted(changes, key=lambda v: (v[0], -v[1])):
        in_flight += change
        counters.append([t, "In-flight frames", in_flight, fid, "lifecycle"])
    for field in ("capture", "output", "detection"):
        ticks = collections.deque()
        first = None
        for t in sorted(f[field] for f in frames.values() if f[field] is not None):
            if first is None:
                first = t
            while ticks and ticks[0] <= t - 1e6:
                ticks.popleft()
            ticks.append(t)
            if t - first >= 1e6:
                counters.append([t, field + " FPS (1 s)", len(ticks), 0, "rolling"])
    counters.sort(key=lambda row: row[0])
    unresolved = sum(f["capture"] is not None and f["terminal"] is None for f in frames.values())
    if unresolved:
        problem(f"{unresolved} captured frames lack a terminal outcome")
    masks = {
        config["lanes"][e[5]]: e[3] if e[3] != 0xFFFFFFFF else "auto"
        for e in events
        if stages[e[8]] == "Core mask"
    }
    for when, lane, fid, source in snapshots:
        if source in published:
            timestamp, producer = published[source]
            if timestamp <= when:
                handoffs.append(
                    [timestamp, when, producer, lane, fid, "Snapshot from F" + str(source)]
                )
    data = dict(
        handoffs=handoffs,
        frames=list(frames.values()),
        spans=sorted(spans),
        counters=counters,
        samples=samples,
        capacities=capacities,
        diagnostics=diagnostics,
        lost=lost,
        records=len(events),
        threads=threads,
        masks=masks,
        origin_ns=origin,
        duration=(events[-1][0] - origin) / 1000 if events else 0,
    )
    return config, data


def enrich(data):
    import bisect

    intervals = collections.defaultdict(list)
    by_stage = collections.defaultdict(list)
    schedules = collections.defaultdict(list)
    for a, b, lane, fid, stage, res in data["spans"]:
        if fid:
            intervals[fid].append((a, b, stage, lane))
            by_stage[stage].append((b - a) / 1000)
        if lane.endswith(" / scheduler"):
            schedules[lane.removesuffix(" / scheduler")].append((a, b, stage, res))
    thresholds = {s: quantiles(v)["p99"] for s, v in by_stage.items()}
    endpoints = {k: [p[1] for p in v] for k, v in schedules.items()}
    for f in data["frames"]:
        segments = intervals[f["frame"]]
        last = None
        covered = 0
        abnormal = []
        cpu = collections.Counter()
        for a, b, stage, lane in segments:
            covered += max(0, b - max(a, last if last is not None else a))
            last = max(b, last if last is not None else b)
            if (b - a) / 1000 > thresholds[stage]:
                abnormal.append(stage)
            if stage != "NPU run" or lane not in schedules:
                continue
            states = schedules[lane]
            n = bisect.bisect_right(endpoints[lane], a)
            observed = 0
            while n < len(states) and states[n][0] < b:
                l, r, kind, core = states[n]
                dt = max(0, min(b, r) - max(a, l))
                cpu[kind] += dt / 1000
                observed += dt
                n += 1
            cpu["Unknown"] += (b - a - observed) / 1000
        stage_end = {}
        stage_ms = collections.Counter()
        for a, b, stage, lane in segments:
            stage_ms[stage] += max(0, b - max(a, stage_end.get(stage, a))) / 1000
            stage_end[stage] = max(b, stage_end.get(stage, b))
        f["stage_ms"] = dict(stage_ms)
        f["migrations"] = [
            (src, dst)
            for t, owner, src, dst in data.get("migrations", [])
            if any(
                stage == "Worker task" and lane == owner and a <= t < b
                for a, b, stage, lane in segments
            )
        ]
        f["span_union_ms"] = covered / 1000
        f["above_stage_p99"] = sorted(set(abnormal))
        f["run_scheduler_ms"] = dict(cpu)


def summary(config, data):
    frames = [f for f in data["frames"] if f["valid"]]
    controls = config.get("benchmark", {})
    first = min((f["capture"] for f in frames), default=0)
    low = first + controls.get("warmup", 0) * 1e6
    high = low + controls.get("seconds", float("inf")) * 1e6
    # 按采集时间选帧，允许这些帧在窗口结束后完成检测、校正或输出。
    cohort = [f for f in frames if low <= f["capture"] < high]
    span = (
        max((f["capture"] for f in cohort), default=0)
        - min((f["capture"] for f in cohort), default=0)
    ) / 1e6
    counts = {
        field: sum(f[field] is not None for f in cohort)
        for field in ("detection", "output", "correction", "terminal")
    }

    def fps(field):
        times = [f[field] for f in cohort if f[field] is not None]
        if controls.get("seconds"):
            return len(times) / controls["seconds"]
        return (
            (len(times) - 1) * 1e6 / (max(times) - min(times))
            if len(times) > 1 and max(times) > min(times)
            else None
        )

    busy = collections.defaultdict(collections.Counter)
    for begin, end, lane, _, stage, _ in data["spans"]:
        if stage in ("Worker task", "Worker wait"):
            busy[lane][stage] += max(0, min(end, high) - max(low, begin))
    sample_values = collections.defaultdict(list)
    for t, vs in data["samples"]:
        if low <= t < high:
            for name, value in vs.items():
                if value is not None:
                    sample_values[name].append(value)
    return dict(
        status=config["status"],
        valid=len(cohort),
        **counts,
        worker_busy_ratio={
            k: v["Worker task"] / sum(v.values()) for k, v in busy.items() if sum(v.values())
        },
        hardware_samples={
            k: {"mean": sum(v) / len(v), "min": min(v), "max": max(v), "samples": len(v)}
            for k, v in sample_values.items()
        },
        detection_coverage=counts["detection"] / len(cohort) if cohort else None,
        output_coverage=counts["output"] / len(cohort) if cohort else None,
        input_fps=(
            len(cohort) / controls["seconds"]
            if controls.get("seconds")
            else (len(cohort) - 1) / span if span > 0 else None
        ),
        output_fps=fps("output"),
        detection_fps=fps("detection"),
        detection_ms=quantiles(f["detection_ms"] for f in cohort),
        output_ms=quantiles(f["output_ms"] for f in cohort),
        correction_age_ms=quantiles(f["snapshot_age_ms"] for f in cohort),
        trace_lost=data["lost"],
        trace_records=data["records"],
        diagnostics=data["diagnostics"],
        source_gaps=config.get("pipeline", {}).get("source", {}).get("driver_sequence_gaps"),
        dropped=collections.Counter(reason for f in cohort for reason in f["reasons"]),
        cpu_percent=config.get("pipeline", {}).get("cpu_percent"),
        unavailable=["DDR bandwidth", "NPU core execution intervals"],
    )


def chrome_events(data):
    lanes = {}
    flows = 0
    endings = {}

    native = {name: int(tid) for tid, name in data["threads"].items()}
    app_pid = native.get("Main / output", 1)
    virtual_pid = 1 << 30

    def event(name, phase, t, lane, **fields):
        address = lanes.get(lane)
        if address is None:
            address = (app_pid, native[lane]) if lane in native else (virtual_pid, len(lanes) + 1)
            lanes[lane] = address
        return dict(name=name, ph=phase, ts=t, pid=address[0], tid=address[1], **fields)

    # Concurrent queue residents must occupy separate tracks for Chrome X slices.
    for start, end, lane, fid, stage, res in data["spans"]:
        track = lane
        if stage.endswith("queue"):
            tracks = endings.setdefault(lane, [])
            idx = next((i for i, v in enumerate(tracks) if v <= start), len(tracks))
            if idx == len(tracks):
                tracks.append(end)
            else:
                tracks[idx] = end
            track = f"{lane} [{idx}]"
        yield event(
            stage,
            "X",
            start,
            track,
            dur=end - start,
            cat=stage,
            args={"frame_id": fid, "resource": res},
        )
    for t, name, value, _, _ in data["counters"]:
        yield event(name, "C", t, "Counters", args={"value": value})
    for t, values in data["samples"]:
        for k, v in values.items():
            if v is not None:
                yield event(k, "C", t, "Samples", args={"value": v})

    def flow(a, b, fid):
        nonlocal flows
        flows += 1
        return [
            event("frame transfer", "s", a[0], a[1], id=flows, cat="flow", args={"frame_id": fid}),
            event(
                "frame transfer",
                "f",
                b[0],
                b[1],
                id=flows,
                bp="e",
                cat="flow",
                args={"frame_id": fid},
            ),
        ]

    for a, b, source, destination, fid, queue in data.get("handoffs", []):
        yield event(queue + " publish", "i", a, source, s="t", args={"frame_id": fid})
        yield event(queue + " receive", "i", b, destination, s="t", args={"frame_id": fid})
        yield from flow((a, source), (b, destination), fid)
    for f in data["frames"]:
        fid = f["frame"]
        for key in ("capture", "detection", "output", "terminal"):
            if f[key] is not None:
                yield event(
                    ("FrameDrop" if f["reasons"] else "FrameDone") if key == "terminal" else key,
                    "i",
                    f[key],
                    "Frames",
                    s="t",
                    args={"frame_id": fid},
                )
    for label, pid in [("camera_live", app_pid), ("Pipeline resources", virtual_pid)]:
        yield dict(ph="M", name="process_name", pid=pid, tid=0, args={"name": label})
    for lane, (pid, tid) in lanes.items():
        yield dict(ph="M", name="thread_name", pid=pid, tid=tid, args={"name": lane})


def export(run):
    config = load_config(run)
    if config.get("trace_enabled") is False:
        from report import off_report

        log = run / "business.jsonl"
        if not log.exists():
            log = run.parent / (run.name + ".jsonl")
        business = list(rows(log))
        if not business:
            raise ValueError("trace-disabled report requires the independent business.jsonl")
        return off_report(
            run,
            config,
            [r for r in business if r["type"] == "frame"],
            [r for r in business if r["type"] in ("detection", "late_detection")],
            business[-1],
        )
    config, data = reconstruct(run)
    if (run / "kernel.txt").exists():
        from kernel import merge

        merge(run, data)
    enrich(data)
    stats = summary(config, data)
    if config.get("benchmark"):
        stats["experiment"] = run.name
    with (run / "trace.json").open("w") as out:
        out.write('{"displayTimeUnit":"ms","traceEvents":[')
        for i, event in enumerate(chrome_events(data)):
            if i:
                out.write(",")
            out.write(json.dumps(event, separators=(",", ":")))
        out.write("]}")
    write_csv(
        run / "frame_metrics.csv",
        data["frames"],
        list(frame_row(0))
        + [
            "detection_ms",
            "output_ms",
            "terminal_ms",
            "snapshot_age_ms",
            "SourceTime",
            "SourceFlags",
            "Raw sequence",
            "span_union_ms",
            "above_stage_p99",
            "run_scheduler_ms",
            "stage_ms",
            "migrations",
            "source_domain",
            "device_to_capture_ms",
        ],
    )
    with (run / "resource_metrics.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["monotonic_ns", "resource", "value", "frame_id", "event"])
        for t, n, v, f, k in data["counters"]:
            w.writerow([data["origin_ns"] + round(t * 1000), n, v, f, k])
        for t, values in data["samples"]:
            for n, v in values.items():
                w.writerow([data["origin_ns"] + round(t * 1000), n, v, "", "sample"])
    from report import render

    render(run, config, data, stats)
    write_json(run / "summary.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.run), ensure_ascii=False))
