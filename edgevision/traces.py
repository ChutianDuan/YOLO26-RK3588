"""Read native Y26TRACE v1 files, including queue handoffs and DMA lease generations."""

from __future__ import annotations

import heapq
import os
import struct
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event

from .measurements import Distribution, ratio, read_object

HEADER = struct.Struct("<8sIIII")
RECORD = struct.Struct("<QQQQIIIHH")
KINDS = "instant begin end enter leave evict acquire release drop error counter".split()
REASONS = {1: "replaced", 2: "shutdown", 3: "pool exhausted", 4: "late", 5: "rate limit"}


def _ordered(path: Path) -> Iterator[tuple]:
    """Collector drains ring by ring. Merge a bounded lookahead, checking order below."""
    with path.open("rb") as source:
        # A live collector can keep appending. Work on one snapshot of its length.
        remaining = os.fstat(source.fileno()).st_size - HEADER.size
        if source.read(HEADER.size) != HEADER.pack(b"Y26TRACE", 1, 48, 0x01020304, 1):
            raise ValueError(f"{path}: unsupported Y26TRACE format or clock")
        heap = []
        while remaining > 0:
            block = source.read(min(RECORD.size * 2048, remaining))
            if not block:
                raise ValueError("Trace was truncated while reading")
            remaining -= len(block)
            size = len(block) // RECORD.size * RECORD.size
            for row in RECORD.iter_unpack(memoryview(block)[:size]):
                item = (row[0], row[4], row[6], row)
                if len(heap) >= 4096:
                    yield heapq.heappushpop(heap, item)[3]
                else:
                    heapq.heappush(heap, item)
        while heap:
            yield heapq.heappop(heap)[3]


def _gauge() -> dict:
    return {"peak": 0, "depth": 0, "total": 0, "evicted": 0, "series": [], "stride": 1}


def _extremes(points: list) -> list:
    """Keep the low and high observations in original event order, including equal timestamps."""
    low = high = 0
    for i in range(1, len(points)):
        if points[i][1] < points[low][1]:
            low = i
        if points[i][1] > points[high][1]:
            high = i
    if low == high:
        return [points[0], points[-1]]
    return [points[low], points[high]] if low < high else [points[high], points[low]]


def _change(gauge: dict, time_ms: float, delta: int) -> None:
    gauge["depth"] += delta
    gauge["peak"] = max(gauge["peak"], gauge["depth"])
    gauge["total"] += 1
    series = gauge["series"]
    # Reserve both endpoints. Sampling every other transition would make a
    # single-slot queue that always drains appear permanently occupied.
    if len(series) >= 2:
        previous = series.pop()
        index = gauge["total"] - 3  # Zero-based position in the interior.
        if index == 254 * gauge["stride"]:
            # Each pair represents 2*stride changes. Merge neighboring pairs
            # in place, keeping the last half-bucket open for new samples.
            series[1:] = [p for i in range(1, len(series), 4) for p in _extremes(series[i:i + 4])]
            gauge["stride"] *= 2
        if index % (2 * gauge["stride"]) < 2:
            series.append(previous)
        else:
            series[-2:] = _extremes([*series[-2:], previous])
    series.append([time_ms, gauge["depth"]])


def _complete(branches: set[str]) -> bool:
    """A dropped input settles both branches. An accepted stream needs its own outcome."""
    if branches.intersection({"Packet queue", "Decode", "Rejected capture"}):
        return True
    detection = "Detection" in branches or "Inference queue" in branches
    correction = "inferred" not in branches or "Correction" in branches
    output = "Output" in branches or "Output queue" in branches
    stream = "submitted" not in branches or "Encoded" in branches or "Encode queue" in branches
    return detection and correction and output and stream


def analyze_trace(directory: Path, frame_id: int | None = None, *, limit: int = 32,
                  stop: Event | None = None, emit: Callable[[dict], None] | None = None,
                  checkpoint: Callable[[], None] | None = None) -> dict:
    """Retain a small frame selection, or stream finalized frames to an external index."""
    if not 0 <= limit <= 128 or (frame_id is not None and frame_id < 1):
        raise ValueError("invalid frame limit or frame ID")
    path = directory / "trace.bin"
    cfg = read_object(directory / "config.json")
    if cfg.get("trace_enabled") is False:
        raise ValueError("native trace disabled for this run; import the business log instead")
    names, lanes = cfg.get("stages"), cfg.get("lanes")
    if (not isinstance(names, list) or not isinstance(lanes, list)
            or not 1 <= len(names) <= 256 or not 1 <= len(lanes) <= 64
            or not all(isinstance(s, str) and len(s) <= 128 for s in names + lanes)):
        raise ValueError("missing or invalid trace stage/lane dictionary")
    args = cfg.get("arguments", {})
    bench = cfg.get("benchmark", {})
    warmup = float(bench.get("warmup", args.get("--warmup-seconds", 0)))
    seconds = float(bench.get("seconds", args.get("--benchmark-seconds", 0)))
    if not (0 <= seconds <= 86400 and 0 <= warmup <= 86400):
        raise ValueError("invalid trace window")
    diagnostics: list[str] = []

    def warn(message: str) -> None:
        if len(diagnostics) < 40 and message not in diagnostics:
            diagnostics.append(message)

    queues, pools = defaultdict(_gauge), defaultdict(_gauge)
    masks, threads, last_serial = {}, {}, {}
    pending, leases, captured, selected = {}, {}, {}, {}
    branches, outcomes = {}, {}
    dequeued, before_valid = {}, defaultdict(list)
    timing, age = defaultdict(Distribution), defaultdict(Distribution)
    counts, dropped = Counter(), Counter()
    origin, start, end = None, None, None
    records = serial_gaps = previous = unsettled = total_captures = 0

    def interval(fid: int, stage: str, begin: int, elapsed: float, owner: int, resource: int) -> None:
        clock = captured.get(fid)
        if clock is None:
            return
        if start is None:
            # The first Valid sets the benchmark origin retroactively to Capture.
            # Keep pre-validation timings under the same frame and span bounds.
            if len(before_valid[fid]) < 128:
                before_valid[fid].append((stage, elapsed))
            else:
                warn("too many intervals before frame validation")
        elif start <= clock < end:
            timing[stage].add(elapsed)
        if fid in selected:
            spans = selected[fid]["spans"]
            if len(spans) >= 128:
                warn("too many intervals for one frame")
            else:
                spans.append({"stage": stage, "tid": owner, "resource": resource,
                              "start_ms": (begin - clock) / 1e6, "duration_ms": elapsed})

    def finalize(fid: int) -> None:
        nonlocal unsettled
        begin, finish = captured.pop(fid), outcomes.pop(fid, None)
        before_valid.pop(fid, None)
        resolved = _complete(branches.pop(fid))
        if not resolved or finish is None:
            unsettled += 1
        elif fid in selected:
            selected[fid]["terminal_ms"] = (finish - begin) / 1e6
        if emit is not None:
            emit(selected.pop(fid))

    for ts, fid, span, value, tid, resource, serial, kind, stage in _ordered(path):
        if records % 2048 == 0:
            if stop is not None and stop.is_set():
                raise InterruptedError("Trace 解析已中止")
            if checkpoint is not None:
                checkpoint()
        records += 1
        if origin is None:
            origin = ts
        if ts < previous:
            warn("collector reordering exceeds 4096 records")
        previous = ts
        if kind >= len(KINDS) or stage >= len(names):
            raise ValueError(f"{path}: invalid record kind/stage at {records}")
        action, name = KINDS[kind], names[stage]
        last = last_serial.get(tid, 0)
        if serial <= last:
            warn("non-increasing thread serial")
        serial_gaps += max(0, serial - last - 1)
        last_serial[tid] = serial
        if len(last_serial) > len(lanes):
            raise ValueError("too many trace producers")
        if name == "Thread":
            if value >= len(lanes):
                raise ValueError("invalid thread lane index")
            threads[tid] = {"tid": tid, "name": lanes[value], "events": 0,
                            "tasks": 0, "task_ms": 0., "wait_ms": 0.}
        if name == "Core mask":
            if resource >= len(lanes):
                raise ValueError("invalid core mask lane")
            masks[lanes[resource]] = value if value != 0xffffffff else "auto"
        if name == "Pool capacity":
            if resource >= len(names):
                raise ValueError("invalid pool capacity resource")
            pools[names[resource]]["capacity"] = value
        thread = threads.get(tid)
        if thread is not None:
            thread["events"] += 1
        t = (ts - origin) / 1e6
        if action == "instant" and name == "Capture":
            # A slow worker can still own an early capture when thousands of
            # later inputs have already been discarded by a saturated pool.
            # Evict settled clocks first and bound malformed unfinished traces too.
            total_captures += 1
            if fid in captured:
                warn("duplicate frame capture")
                finalize(fid)
            if len(captured) >= 1024:
                victim = next((key for key, state in branches.items() if _complete(state)), None)
                finalize(victim if victim is not None else next(iter(captured)))
            captured[fid] = ts
            branches[fid] = set()
            if emit is not None or frame_id == fid or (frame_id is None and len(selected) < limit):
                selected[fid] = {"frame_id": fid, "sequence": value, "start_ms": t,
                                 "spans": [], "drops": [], "valid": False, "terminal_ms": None}
            attempt = dequeued.pop(tid, None)
            if attempt is not None:
                if attempt[0] == fid:
                    interval(fid, "Dqbuf", attempt[1], attempt[2], tid, attempt[3])
                else:
                    warn("Dqbuf and Capture frame IDs differ")
        if action == "instant" and name == "Valid":
            if start is None:
                start = captured.get(fid, ts) + round(warmup * 1e9)
                end = start + round(seconds * 1e9) if seconds else float("inf")
                for key, spans in before_valid.items():
                    if start <= captured[key] < end:
                        for stage_name, elapsed_ms in spans:
                            timing[stage_name].add(elapsed_ms)
                before_valid.clear()
            if fid in selected:
                selected[fid].update(sequence=value, valid=True)
        clock = captured.get(fid)
        in_window = start is not None and clock is not None and start <= clock < end
        if action == "instant" and name == "Valid" and in_window:
            counts["capture"] += 1
        if action == "instant" and name == "Stream submit" and value and fid in branches:
            branches[fid].add("submitted")
        if action == "instant" and name in {"Detection", "Output", "Correction", "Encoded"}:
            if clock is None or ts < clock:
                warn("frame completion lacks a valid capture clock")
                continue
            if name in branches[fid]:
                warn(f"duplicate frame outcome: {name}")
            branches[fid].add(name)
            if name == "Detection":
                branches[fid].add("inferred")
            outcomes[fid] = ts
            latency = (ts - clock) / 1e6
            if in_window:
                counts[name.lower()] += 1
                age[name.lower()].add(latency)
            if fid in selected:
                selected[fid][name.lower() + "_ms"] = latency
        if action == "instant" and name == "Snapshot":
            if fid in selected:
                selected[fid]["snapshot_id"] = value or None
            if in_window and value and value != fid:
                counts["prediction"] += 1
        if action in {"drop", "error", "evict"} and fid:
            if fid in branches:
                branches[fid].add(name)
                outcomes[fid] = ts
            reason = REASONS.get(value, "error")
            if name == "Rejected capture":
                reason = {1: "corrupt", 2: "nonmonotonic", 3: "invalid sequence"}.get(value, "error")
            if in_window:
                dropped[f"{name}: {reason}"] += 1
            if fid in selected:
                drops = selected[fid]["drops"]
                if len(drops) < 128:
                    drops.append(f"{name}: {reason}")
                else:
                    warn("too many drop events for one frame")

        if action == "instant" and name == "Packet pool":
            # The camera driver held this lease before DQBUF, without a known
            # frame. Assign only its subsequent CPU residency to that frame.
            key = ("lease", leases.get((name, resource)))
            if key in pending:
                pending[key] = (ts, tid, fid, name)
        if action in {"instant", "counter", "drop", "error"}:
            continue
        if action in {"enter", "leave", "evict"}:
            key = ("queue", name, fid)
            current = queues[name]
            if action == "evict":
                current["evicted"] += 1
                if key not in pending and value == 2:
                    continue  # A closed queue rejects a new frame without entering it.
            _change(current, t, 1 if action == "enter" else -1)
        elif action in {"acquire", "release"}:
            key, slot = ("lease", span), (name, resource)
            current = pools[name]
            if action == "acquire":
                if slot in leases:
                    warn(f"overlapping lease at {slot}")
                leases[slot] = span
            elif leases.pop(slot, None) != span:
                warn(f"unexpected lease generation at {slot}")
            _change(current, t, 1 if action == "acquire" else -1)
            if current["depth"] < 0 or current["depth"] > current.get("capacity", float("inf")):
                warn(f"invalid occupancy for {name}")
        else:
            key = ("span", span)
        if action in {"begin", "acquire", "enter"}:
            if key in pending:
                warn(f"duplicate begin at {name}")
            if len(pending) >= 8192:
                raise ValueError("too many unmatched trace intervals")
            pending[key] = (ts, tid, fid, name)
            continue
        prior = pending.pop(key, None)
        if prior is None or prior[0] > ts or prior[3] != name:
            warn(f"unmatched interval at {name}")
            continue
        begin, owner, initial, _ = prior
        elapsed = (ts - begin) / 1e6
        fid = fid or initial
        if name == "Dqbuf" and action == "end" and fid and fid not in captured:
            # Successful V4L2 DQBUF ends just before this producer emits Capture.
            # Failed attempts have no frame ID. Never carry them to the next frame.
            if owner in dequeued:
                warn("Dqbuf lacks a matching Capture")
            dequeued[owner] = (fid, begin, elapsed, resource)
        elif fid:
            interval(fid, name, begin, elapsed, owner, resource)
        if thread and name in {"Worker task", "Worker wait"}:
            thread["tasks"] += name == "Worker task"
            thread["task_ms" if name == "Worker task" else "wait_ms"] += elapsed

    for fid in list(captured):
        finalize(fid)
    if dequeued:
        warn("Dqbuf lacks a matching Capture")
    if unsettled:
        warn(f"{unsettled} captured frames lack a terminal outcome")
    if pending or leases or any(g["depth"] for g in (*queues.values(), *pools.values())):
        warn(f"{len(pending)} open intervals or unreleased resources")
    if not records or (path.stat().st_size - HEADER.size) % RECORD.size:
        warn("empty or truncated trace")
    producers = cfg.get("producers")
    lost = serial_gaps
    if not producers or cfg.get("status") != "completed":
        warn("missing footer or incomplete pipeline")
    if producers:
        lost = max(lost, sum(p["lost"] for p in producers))
        if sum(p["attempted"] - p["lost"] for p in producers) != records:
            warn("footer record count mismatch")
    if lost:
        warn(f"{lost} lost trace records")
    if cfg.get("sample_error"):
        warn("resource sampler failed")
    for thread in threads.values():
        thread["core_mask"] = masks.get(thread["name"])
        thread["busy_ratio"] = ratio(thread["task_ms"], thread["task_ms"] + thread["wait_ms"])
    return {"records": records, "lost": lost, "diagnostics": diagnostics,
            "captured": total_captures, "unsettled": unsettled,
            "origin_ns": origin, "duration_ms": (previous - origin) / 1e6 if origin else None,
            "threads": list(threads.values()), "queues": dict(queues), "pools": dict(pools),
            "frames": list(selected.values()), "counts": dict(counts), "dropped": dict(dropped),
            "latency": {k: d.summary() for k, d in age.items()},
            "stages": {k: d.summary() for k, d in timing.items()}}
