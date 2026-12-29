"""Reconcile matrix CSVs with saved batches and native outputs, without launching a job."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import threading

from edgevision.experiment_reports import report
from edgevision.experiments import _prediction_digests, trace_digests
from edgevision.metrics import analyze_output, sample_path
from edgevision.models import sha256_file
from test.tools.matrix_evidence import _cell, _metrics, _rows
from test.tools.summarize_metrics import _batches, _reason


# Older ReID tables predate these projected fields. An absent field is never
# filled in, and a recorded value must still agree, including a recorded zero.
ADDITIONS = {
    "quality": {"idtp", "idfp", "idfn"},
    "channels": {"osnet_total_ms", "osnet_invalid", "osnet_stale"},
}


def _compare(row: dict, actual: dict, *, native: bool = False) -> set[str]:
    additions = set()
    keys = actual.keys() & row.keys() if native else row.keys()
    for key in keys:
        value = _cell(actual[key]) if native else actual[key]
        projected = "" if value is None else str(value)
        if row[key] == projected:
            continue
        if key in ADDITIONS and row["kind"] == "dual-replay" and "osnet_queue_depth" not in json.loads(row["params"]):
            old, new = json.loads(row[key] or "[]"), json.loads(projected or "[]")
            if len(new) == len(old):
                for before, after in zip(old, new):
                    if not isinstance(after, dict) or not isinstance(before, dict):
                        break
                    extra = after.keys() - before.keys()
                    if not extra <= ADDITIONS[key] or before != {k: v for k, v in after.items() if k not in extra}:
                        break
                    additions.update(extra)
                else:
                    continue
        raise ValueError(f"{row['run_id']} 的 {key} 与留存记录不一致")
    return additions


def _verify_file(path: Path, expected: str) -> None:
    if path.resolve() != path or not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"缺少原件、路径重定向或摘要不一致，{path.name}")


def _native(row: dict, runs: Path) -> dict:
    key = row["run_id"]
    item = report(key, runs)
    directory = runs / key
    output = directory / "output"
    if output.resolve() != output or not output.is_dir():
        raise ValueError("原生输出目录缺失或重定向")
    # Use the local copy even if its parent directory has moved since capture.
    predictions = _prediction_digests(item | {"output": str(output)}, threading.Event())
    if predictions != item.get("prediction_sha256", {}):
        raise ValueError("预测日志摘要不一致")
    if item.get("samples_sha256"):
        _verify_file(sample_path(output, item["kind"]), item["samples_sha256"])
    if "trace_sha256" in item and trace_digests(output / "trace", threading.Event()) != item["trace_sha256"]:
        raise ValueError("Trace 摘要不一致")
    fp = item["fingerprint"]
    if "resolved" in fp["assets"]:
        _verify_file(directory / "resolved.yaml", fp["assets"]["resolved"])
    if item.get("frame_indexes"):
        for i, source in enumerate(item["inputs"]):
            if source not in item["inputs"][:i]:
                _verify_file(directory / f"source-{i}.sha256", fp["inputs"][i]["jpeg_sequence_sha256"])
    return _metrics(analyze_output(output, item["kind"], item["params"]))


def audit(paths: list[Path], runs: Path) -> dict:
    """Verify all rows against the snapshot, recomputing eligible measurements only."""
    counts = Counter(batches=0, rows=0, reanalyzed=0, excluded=0, rows_with_new_fields=0)
    runs = runs.resolve(strict=True)
    seen, additions = set(), set()
    for path in paths:
        for uid, rows in _batches(path, seen).items():
            snapshot = runs / "_batches" / f"{uid}.json"
            if snapshot.resolve() != snapshot or not snapshot.is_file():
                raise ValueError(f"{path.name} 批次 {uid} 缺少原始批次记录或路径重定向")
            counts["batches"] += 1
            projected = _rows([snapshot], runs)
            for row, original in zip(rows, projected, strict=True):
                try:
                    extra = _compare(row, original)
                    if _reason(row):
                        counts["excluded"] += 1
                    else:
                        extra.update(_compare(row, _native(row, runs), native=True))
                        counts["reanalyzed"] += 1
                    counts["rows"] += 1
                    if extra:
                        counts["rows_with_new_fields"] += 1
                        additions.update(extra)
                except (OSError, KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{path.name} 第 {row['index']} 项 {row['run_id']}，{exc}") from exc
    return dict(counts, new_fields=sorted(additions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.csv, args.runs), sort_keys=True, ensure_ascii=False))
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
