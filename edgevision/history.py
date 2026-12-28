"""Paginated history for the workbench. Full per-frame data stays behind report/trace endpoints."""
from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

from .experiment_reports import _history_key, _legacy_csv, _legacy_dual, _native_history
from .scenarios import DUAL, ID, MAX_BATCH, SINGLE

_ROW = ("run_id", "kind", "scenario", "title", "started_at", "imported_at", "status", "origin", "review")
_PARAMS = ("model", "reid", "schedule", "trace", "core_masks", "osnet_model", "osnet_interval_ms", "osnet_queue_depth")
_METRICS = ("capture_fps", "model_fps", "detection_fps", "detection_p99_ms", "detection_coverage",
            "sync_p95_ms", "thresholds_passed", "window_seconds", "detected_frames")


def _visible(row: dict, scope: str) -> bool:
    kind, status, origin = row["kind"], row.get("status"), row.get("origin")
    if scope == "records":
        if origin == "archive":
            return row["run_id"] == "legacy-dual-handoff" and status == "historical"
        media = kind in DUAL | SINGLE or (kind in {"video", "image"} and row.get("review"))
        return bool(media and origin == "native" and status in {"completed", "partial", "running", "cancelled"})
    if scope in ("samples", "trace"):
        if scope == "trace" and (kind not in SINGLE or not row.get("params", {}).get("trace")):
            return False
        return kind in DUAL | SINGLE and origin in {"native", "archive"} and status not in {"failed", "invalid"}
    return True


def history_page(runs: Path, *, page: int, size: int, scope: str = "lab", kind: str = "",
                 search: str = "", include_csv: bool = False, ids: list[str] | None = None,
                 focus: str = "") -> dict:
    """Filter the whole history before slicing. A matrix retains planned run order across pages."""
    if scope not in {"lab", "records", "trace", "samples"} or not 0 <= page or not 1 <= size <= 100:
        raise ValueError("无效的历史查询范围或分页")
    if len(search) > 128 or len(kind) > 96 or (focus and not ID.fullmatch(focus)):
        raise ValueError("检索条件过长或编号无效")
    if ids is not None and (len(ids) > MAX_BATCH or not all(ID.fullmatch(i) for i in ids)):
        raise ValueError("批次编号无效")
    search = search.strip().casefold()
    order = {k: i for i, k in enumerate(ids)} if ids is not None else None
    rows, kinds = [], set()
    filters = {"camera": {"dual-camera", "single-camera"}, "file": {"image", "video"},
               "single": SINGLE, "dual": DUAL}
    allowed = filters.get(kind, {kind}) if scope in ("records", "samples") else {kind}
    for row in chain(_native_history(runs, cached=True), _legacy_dual() if order is None else (),
                     _legacy_csv() if include_csv and order is None else ()):
        if (order is not None and row["run_id"] not in order) or not _visible(row, scope):
            continue
        kinds.add(row["kind"])
        if kind and row["kind"] not in allowed:
            continue
        params, metrics = row.get("params", {}), row.get("metrics", {})
        if search:
            terms = [str(row.get(k, "")) for k in ("title", "run_id", "scenario")]
            terms.append(json.dumps(params, ensure_ascii=False, separators=(",", ":")))
            if search not in " ".join(terms).casefold():
                continue
        # Never send paths, scores, per-channel distributions or the search index over the wire.
        item = {k: row[k] for k in _ROW if k in row}
        item["params"] = {k: params[k] for k in _PARAMS if k in params}
        item["metrics"] = {k: metrics[k] for k in _METRICS if k in metrics}
        rows.append(item)
    if order is not None:
        rows.sort(key=lambda row: order[row["run_id"]])
    else:
        rows.sort(key=lambda row: (not row["run_id"].startswith("legacy-"), *_history_key(row)), reverse=True)
    if focus:
        page = next((i // size for i, row in enumerate(rows) if row["run_id"] == focus), page)
    page = min(page, max(0, (len(rows) - 1) // size))
    return {"page": page, "size": size, "total": len(rows), "kinds": sorted(kinds),
            "items": rows[page * size:(page + 1) * size]}
