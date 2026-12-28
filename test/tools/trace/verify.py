#!/usr/bin/env python3
"""Cross-check capture identities and branch outcomes against the independent business JSONL."""

import argparse
import csv
import io
from pathlib import Path
import subprocess
from analyze import load_config, reconstruct, rows


def verify_export(run, business):
    """Check large benchmark exports against the business log without expanding the binary trace."""
    cfg = load_config(run)
    if not cfg.get("trace_enabled", True):
        raise ValueError("CSV identity validation requires an enabled trace")
    seen = {"frame": set(), "detection": set(), "late_detection": set()}
    snapshots = {}
    sequences = {}
    footer = None
    for r in rows(business):
        branch = r.get("type")
        if branch == "summary":
            footer = r
        if branch not in seen:
            continue
        fid = r["frame_id"]
        if fid in seen[branch] or sequences.setdefault(fid, r["sequence"]) != r["sequence"]:
            raise ValueError(f"{run.name}: duplicate or inconsistent business identity F{fid}")
        seen[branch].add(fid)
        if branch == "frame":
            snapshots[fid] = r["corrected_from_sequence"]
    if footer is None or footer["status"] != "completed":
        raise ValueError(f"{run.name}: missing business footer")
    expected = {
        "output": seen["frame"],
        "correction": seen["detection"],
    }
    # 普通运行只逐帧写入被跟踪器接受的检测，迟到结果在末尾按总数核对。
    if cfg.get("benchmark"):
        expected["detection"] = seen["detection"] | seen["late_detection"]
    detected = set()
    captured = set()
    with (run / "frame_metrics.csv").open(newline="") as f:
        for record in csv.DictReader(f):
            fid = int(record["frame"])
            if fid in captured or not record["terminal"] or not record["capture"]:
                raise ValueError(f"{run.name}: duplicate or unsettled F{fid}")
            captured.add(fid)
            if record["detection"]:
                detected.add(fid)
            if fid in sequences and int(record["sequence"]) != sequences[fid]:
                raise ValueError(f"{run.name}: source sequence mismatch F{fid}")
            for field, frames in expected.items():
                if bool(record[field]) != (fid in frames):
                    raise ValueError(f"{run.name}: {field} mismatch F{fid}")
            if fid in snapshots:
                source = int(record["snapshot"]) if record["snapshot"] else None
                if snapshots[fid] != (sequences[source] if source else -1):
                    raise ValueError(f"{run.name}: snapshot mismatch F{fid}")
    if (
        len(captured) != footer["source"]["dequeued"]
        or any(not ids.issubset(captured) for ids in expected.values())
        or not seen["detection"].issubset(detected)
        or len(detected) != footer["inference_count"]
    ):
        raise ValueError(f"{run.name}: capture or completion totals disagree")
    return len(captured)


def verify(run, business, processor=None):
    config, trace = reconstruct(run)
    records = list(rows(business))
    summary = records[-1]
    if trace["diagnostics"]:
        raise ValueError("incomplete trace: " + str(trace["diagnostics"]))
    frames = {row["frame"]: row for row in trace["frames"]}
    outputs = [r for r in records if r.get("type") == "frame"]
    detections = [r for r in records if r.get("type") == "detection"]
    expected = {"output": outputs, "correction": detections}
    if config.get("benchmark"):
        expected["detection"] = detections + [
            r for r in records if r.get("type") == "late_detection"
        ]
    for branch, items in expected.items():
        ids = [r["frame_id"] for r in items]
        observed = {f for f, r in frames.items() if r[branch] is not None}
        if observed != set(ids) or len(observed) != len(ids):
            raise ValueError(f"{branch}: trace and JSONL frame identities disagree")
        for r in items:
            if frames[r["frame_id"]]["sequence"] != r["sequence"]:
                raise ValueError("source sequence mismatch")
    for r in outputs:
        source = frames[r["frame_id"]]["snapshot"]
        seq = frames[source]["sequence"] if source else -1
        if seq != r["corrected_from_sequence"]:
            raise ValueError("snapshot origin mismatch")
    if sum(f["detection"] is not None for f in frames.values()) != summary["inference_count"]:
        raise ValueError("inference count mismatch")
    if len(frames) != summary["source"]["dequeued"] or any(
        f["terminal"] is None for f in frames.values()
    ):
        raise ValueError("source or terminal count mismatch")
    print(
        f"{run.name}: {len(frames)} captures, {len(outputs)} output, {len(detections)} accepted, {len(trace['spans'])} paired spans"
    )
    if processor:
        sql = """SELECT (SELECT count(*) FROM slice) AS slices,
            (SELECT count(*) FROM flow) AS task_flows,
            (SELECT count(*) FROM counter) AS counter_samples,
            (SELECT count(*) FROM slice a JOIN slice b ON a.track_id < b.track_id
               AND b.name='Worker task' AND b.ts < a.ts+a.dur AND a.ts < b.ts+b.dur
               WHERE a.name='Worker task') AS overlapping_worker_intervals,
            (SELECT coalesce(sum(value),0) FROM stats WHERE severity='error' AND value>0) AS import_errors"""
        proc = subprocess.run(
            [str(processor), str(run / "trace.json"), "-Q", sql],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        print(proc.stdout.strip())
        result = next(csv.DictReader(io.StringIO(proc.stdout)))
        if int(result["import_errors"]) or int(result["slices"]) == 0:
            raise ValueError(f"Perfetto import failed integrity checks: {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("business_jsonl", type=Path)
    parser.add_argument("--trace-processor", type=Path)
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="check an exported benchmark against its independent JSONL",
    )
    args = parser.parse_args()
    if args.from_csv:
        print(
            args.run.name, verify_export(args.run, args.business_jsonl), "frame identities checked"
        )
    else:
        verify(args.run, args.business_jsonl, args.trace_processor)
