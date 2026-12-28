"""Compare the Web Trace index against uncached, per-frame laboratory scans."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from statistics import median

from edgevision.scenarios import RUNS
from edgevision.traces import analyze_trace
from edgevision.workbench import Workbench


def check(runs: Path, run_id: str) -> dict:
    studio = Workbench(runs, read_only=True)
    try:
        record, output = studio.output(run_id)
        if record["status"] != "completed":
            raise ValueError("choose a completed single-camera or single-replay Trace")
        folder = output / "trace"
        start = time.perf_counter()
        report = studio.trace(run_id, 1)
        cold = time.perf_counter() - start
        index = studio._trace
        if not index or not index.ids or report["diagnostics"] or not report["captured"] == len(index.ids):
            raise ValueError("missing frames, incomplete or changing trace")
        # Source frame IDs may have gaps. Pick recorded positions, not interpolated IDs.
        peak = report["navigation"]["slowest"]
        targets = [index.ids[i] for i in (0, len(index.ids) // 2, -1)]
        if peak:
            targets.append(peak["frame_id"])
        checked = []
        for fid in dict.fromkeys(targets):
            page = studio.trace(run_id, fid)
            if page.pop("verified") != ("trace_sha256" in record):
                raise ValueError("trace hash status mismatch")
            page.pop("navigation")
            start = time.perf_counter()
            direct = analyze_trace(folder, fid)
            seconds = time.perf_counter() - start
            if page != direct or len(page["frames"]) != 1:
                raise ValueError(f"indexed page differs at frame {fid}")
            frame = page["frames"][0]
            checked.append({"frame_id": fid, "spans": len(frame["spans"]), "terminal_ms": frame["terminal_ms"],
                            "detection_ms": frame.get("detection_ms"), "direct_seconds": seconds})
        samples = []
        for i in range(101):
            fid = index.ids[round(i * (len(index.ids) - 1) / 100)]
            start = time.perf_counter()
            page = studio.trace(run_id, fid)
            samples.append((time.perf_counter() - start) * 1000)
            if studio._trace is not index or page["frames"][0]["frame_id"] != fid:
                raise ValueError(f"stale page or unexpected rescan at frame {fid}")
        result = {"run_id": run_id, "trace_sha256": record.get("trace_sha256"),
                  "binary_bytes": (folder / "trace.bin").stat().st_size,
                  "index_bytes": index.file.seek(0, 2),
                  "frames": report["captured"], "events": report["records"],
                  "initial_seconds": cold, "matched_full_scans": checked,
                  "indexed_requests": len(samples), "indexed_p50_ms": median(samples),
                  "indexed_p95_ms": sorted(samples)[math.ceil(.95 * len(samples)) - 1]}
    finally:
        studio.close()
    if not index.file.closed:
        raise RuntimeError("temporary trace file still open after Workbench.close()")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--runs", type=Path, default=RUNS)
    args = parser.parse_args()
    print(json.dumps(check(args.runs, args.run_id), indent=2, allow_nan=False))
