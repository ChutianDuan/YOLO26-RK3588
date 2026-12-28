"""Publish a narrow, reproducible CSV projection of completed experiment batches.

The batch freezes the plan and the original result snapshot. report() supplies
the detailed measurements and verifies any scores attached afterwards. Never
copy a raw record, a path, an exception, a device identifier or an arbitrary
JSON key into a public cell.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path

from edgevision.experiment_reports import compact, report
from edgevision.measurements import read_object
from edgevision.metrics import SCALARS
from edgevision.scenarios import (CAMERAS, MAX_BATCH, RUNS, _catalog, _controls,
                                  _models, _validate, matrices)


TERMINAL = {"completed", "partial", "failed", "timeout", "cancelled"}
ASSETS = ("binary", "model", "osnet_model", "config", "labels", "resolved")
STAGES = """
decode rga queue rknn input_bind rknn_run output_get postprocess track reorder
capture_to_detection detection_to_association feature_to_association first_assignment
detection_to_first_assignment osnet_queue osnet association_age stabilization preprocess
infer arrival_to_detection arrival_to_output surface_wait npu_input npu_run npu_output
render encode queue_wait source_to_result flow tracker detector capture_wait capture_to_result
snapshot output_latency result_age record tracking track_detection_age
""".split()
STATS = "count mean p50 p95 p99 max resolution_ms limit_ms overflow overflow_bin_ms quantile_resolution_ms"
DROPS = """
late_results_dropped decoded_pool_dropped packet_pending_dropped inference_pending_dropped
output_pending_dropped packet_shutdown_discarded inference_shutdown_discarded output_shutdown_discarded
capture_queue_replaced sync_dropped decode_pool_dropped detection_queue_replaced preview_queue_replaced
crop_frame_replaced crop_queue_replaced crop_queue_expired crop_before_resize_expired crop_pool_dropped
decode_late_dropped pool_dropped event_dropped output_ticks_skipped detection_rate_skipped
stale_dropped corrupt_dropped sequence_dropped timestamp_dropped
"""
SOURCE = """dequeued corrupt_dropped packet_pool_dropped timestamp_dropped sequence_dropped driver_sequence_gaps
            compressed_copy_bytes observed_source_fps"""
COUNTS = "ground_truth predictions true_positives false_positives false_negatives precision recall f1"
SCORES = (COUNTS + " map50 map50_95 idtp idfp idfn idf1 mota id_switches fragments mean_matched_iou mean_jitter_px "
          "longest_miss_labels " + " ".join("cross_" + k for k in COUNTS.split()))
LINK_GROUPS = {"ungrouped", "clear-same", "occluded-same", "overlap-different",
               "crossing-same", "reappeared-same"}
ENUMS = {
    "clock": "source_timestamp arrival prepared_rgb scheduled_media file_wall",
    "native_status": "completed stopped partial interrupted failed error",
    "stop_reason": "image eof duration error frame_count_mismatch capture_deadline signal preview preview_closed",
    "resource_scope": "run window", "sync_scope": "run window",
    "decode_timing_policy": "post_start_reads_including_drops_v1",
    "prediction_basis": "nonempty_tracks", "detect_rate_policy": "unlimited source_time_bins_1us_v1 source_time_bins_jitter_v2 media_time_bins_1us_eof_v1",
}


class EvidenceError(ValueError):
    """Only names of known fields, never untrusted values, are safe to print."""


def _require(condition: object, field: str) -> None:
    if not condition:
        raise EvidenceError(f"missing, inconsistent or unsafe {field}")


def _json(value: object) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _present(values: dict) -> dict:
    """Omit unavailable nested fields but retain observed zeroes and false flags."""
    return {k: v for k, v in values.items() if v is not None and v != [] and v != {}}


def _cell(value: object) -> object:
    if isinstance(value, (list, dict)):
        return _json(value) if value else ""
    if isinstance(value, str):
        _require(not value.lstrip().startswith(("=", "+", "-", "@")) and value.isprintable(), "CSV cell")
    if isinstance(value, bool):
        return _json(value)
    return value


def _number(value: object) -> int | float | None:
    _require(value is None or type(value) in (int, float) and math.isfinite(value), "number")
    return value


def _numbers(values: dict, fields: str) -> dict:
    return {k: _number(values[k]) for k in fields.split() if values.get(k) is not None}


def _flag(value: object) -> bool | None:
    _require(value is None or type(value) is bool, "boolean")
    return value


def _enum(value: str | None, allowed: str) -> str | None:
    _require(value is None or value in allowed.split(), "enumeration")
    return value


def _sha(value: str | None) -> str | None:
    _require(value is None or re.fullmatch("[0-9a-f]{64}", value), "SHA-256")
    return value


def _time(value: str) -> str:
    _require(re.fullmatch(r"[0-9-]+T[0-9:.]+(?:Z|[+]00:00)", value), "UTC time")
    datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value


def _environment(fp: dict) -> dict:
    env = fp.get("environment", {})
    kernel = env.get("kernel")
    _require(kernel is None or re.fullmatch(r"[0-9]+(?:\.[0-9]+){2}(?:-kdev)?", kernel), "kernel release")
    row = {"arch": _enum(env.get("arch"), "aarch64 arm64"), "kernel": kernel,
           "cpu_affinity": [_number(i) for i in env.get("cpu_affinity", [])],
           "preview_platform": _enum(fp.get("preview_platform"), "auto offscreen xcb wayland minimal eglfs other")}
    policies = {}
    for key, value in env.get("policies", {}).items():
        if value is None:
            continue
        cpu = re.fullmatch(r"/sys/devices/system/cpu/cpufreq/policy([0-7])/scaling_governor", key)
        if cpu or re.fullmatch(r"/sys/class/devfreq/[a-zA-Z0-9._-]*npu[a-zA-Z0-9._-]*/governor", key):
            policies["cpu" + cpu[1] if cpu else "npu"] = _enum(
                value, "schedutil ondemand performance powersave userspace conservative simple_ondemand rknpu_ondemand")
        elif key == "/sys/kernel/debug/rknpu/version":
            version = re.fullmatch(r"RKNPU driver: v([0-9]+\.[0-9]+\.[0-9]+)", value)
            if version:
                row["rknpu_driver"] = version[1]
    return _present(dict(row, governors=policies))


def _fingerprint(run: dict) -> dict:
    fp = run.get("fingerprint", {})
    assets = {name: _sha(fp.get("assets", {}).get(name)) for name in ASSETS}
    inputs, predictions = [], {}
    for i, source in enumerate(fp.get("inputs", [])):
        _require(i < 4, "input count")
        if source.get("sha256"):
            inputs.append(_present({"channel": i, "sha256": _sha(source["sha256"]),
                          "jpeg_sequence_sha256": _sha(source.get("jpeg_sequence_sha256")),
                          **_numbers(source, "frames first_ms last_ms")}))
    for stream, digest in run.get("prediction_sha256", {}).items():
        match = re.fullmatch(r"stream_([0-3])/results\.jsonl", stream)
        _require(match or stream == "events.jsonl", "prediction stream")
        predictions[match[1] if match else "events"] = _sha(digest)
    return {"environment": _environment(fp), "assets_sha256": _present(assets),
            "inputs": inputs, "prediction_sha256": predictions,
            "samples_sha256": _sha(run.get("samples_sha256"))}


def _quality(score: dict, run: dict) -> dict:
    opts = score["options"]
    bindings = {}
    for channel, entry in score["source_binding"].items():
        _require(channel in ("0", "1", "2", "3"), "quality channel")
        binding = {k: _sha(entry[k]) for k in ("annotation_sha256", "source_sha256",
                   "manifest_sha256", "jpeg_sequence_sha256") if entry.get(k) is not None}
        binding["verified"] = _flag(entry.get("verified"))
        if binding.get("annotation_sha256") and binding.get("source_sha256"):
            _require(binding["annotation_sha256"] == binding["source_sha256"], "annotation binding")
        if "manifest_evidence" in entry:
            binding["manifest_evidence"] = _enum(entry["manifest_evidence"], "provided experiment")
        sources = run.get("fingerprint", {}).get("inputs", [])
        if binding.get("manifest_evidence") == "experiment":
            _require(int(channel) < len(sources) and binding.get("manifest_sha256") and
                     binding["manifest_sha256"] == sources[int(channel)].get("sha256") and
                     binding.get("jpeg_sequence_sha256") and binding["jpeg_sequence_sha256"] ==
                     sources[int(channel)].get("jpeg_sequence_sha256"), "replay binding")
        if run["kind"] in ("image", "video", "multi-video") and binding.get("source_sha256"):
            _require(int(channel) < len(sources) and
                     binding["source_sha256"] == sources[int(channel)].get("sha256"), "file binding")
        bindings[channel] = binding
    links = {}
    for group, counts in score.get("link_groups", {}).items():
        # Unrecognized user-defined labels are private. Retain only their totals.
        tally = links.setdefault(group if group in LINK_GROUPS else "other", {})
        for key in ("correct", "wrong", "missing"):
            _require(type(counts[key]) is int and counts[key] >= 0, "link counts")
            tally[key] = tally.get(key, 0) + counts[key]
    return {"mode": _enum(opts["mode"], "detection tracking global"), "truth_sha256": _sha(opts["truth_sha256"]),
            "prediction_sha256": _sha(score["prediction_sha256"]), "source_binding": bindings, "link_groups": links,
            "prediction_verified": _flag(score["prediction_verified"]),
            "missing_endpoints": _numbers(score.get("missing_endpoints", {}),
                                          "no_frame no_box no_local_id no_global_id assignment_conflict"),
            "allow_missing": _flag(opts["allow_missing"]), "stretch": _flag(opts["stretch"]),
            **_numbers(opts, "schema_version confidence iou channel candidate_floor ap_score_floor"),
            **_numbers(score, "labeled_frames missing_scored_as_empty"), **_numbers(score["metrics"], SCORES)}


def _stages(stages: dict) -> dict:
    return {k: _numbers(v, STATS) for k, v in stages.items() if k in STAGES}


def _channels(metrics: dict) -> list[dict]:
    rows = []
    for c in metrics.get("channels", []):
        i = c["id"]
        _require(type(i) is int and i in range(4) and all(prev["id"] != i for prev in rows), "channel id")
        data = _numbers(c, "id valid_frames detected_frames corrected_frames prediction_frames output_frames "
                        "capture_fps detection_fps prediction_fps output_fps detection_coverage drop_rate "
                        "detection_p50_ms detection_p95_ms detection_p99_ms window_seconds association_events "
                        "osnet_runs osnet_invalid osnet_stale osnet_total_ms repeated_frames source_fps advertised_frames source_span_seconds "
                        "unique_output_frames unique_output_fps recorded_frames decoded_frames")
        data.update(frame_count_mismatch=_flag(c.get("frame_count_mismatch")),
                    drops=_numbers(c.get("drops", {}), DROPS), source=_numbers(c.get("source") or {}, SOURCE),
                    sync_drop_reasons=_numbers(c.get("sync_drop_reasons") or {},
                                               "overflow timeout outside_tolerance superseded unpaired_eof cancelled"),
                    core_results=[_number(v) for v in c.get("core_results") or []],
                    scheduler=_numbers(c.get("scheduler") or {}, "dispatched replaced cancelled"),
                    stages=_stages(c.get("stages") or {}))
        rows.append(_present(data))
    return rows


def _metrics(m: dict) -> dict:
    row = {k: _enum(m.get(k), choices) for k, choices in ENUMS.items()}
    _require(isinstance(m.get("warnings", []), list), "measurement warnings")
    row.update(window_seconds=_number(m.get("window_seconds")), window_complete=_flag(m.get("window_complete")),
               thresholds_passed=_flag(m.get("thresholds_passed")),
               warning_count=len(m["warnings"]) if "warnings" in m else None)
    row.update({k: _number(m.get(k)) for k in SCALARS})
    row["supplemental"] = _numbers(m, "rate_skipped source_fps observed_source_fps driver_sequence_gaps common_media_seconds "
                                  "advertised_frames unmatched_associations censored_assignments rss_change_mib "
                                  "warmup_seconds cpu0_percent cpu1_percent cpu2_percent cpu3_percent "
                                  "cpu4_percent cpu5_percent cpu6_percent cpu7_percent")
    if m.get("sample_counts"):
        row["supplemental"]["sample_counts"] = _numbers(
            m["sample_counts"], " ".join(SCALARS) + " " + " ".join(f"cpu{i}_percent" for i in range(8)))
    if m.get("thermal_sensor"):
        row["supplemental"]["thermal_sensor"] = _enum(m["thermal_sensor"], "soc highest_readable_zone")
    row.update(channels=_channels(m), stages=_stages(m.get("stages", {})))
    cores = []
    for c in m.get("cores") or []:
        core = _numbers(c, "core detections osnet_runs frames fps mean_bind_ms mean_run_ms "
                       "mean_get_ms mean_postprocess_ms")
        if "run_ms" in c:
            core["run_ms"] = _numbers(c["run_ms"], STATS)
        cores.append(core)
    row["cores"] = _present({"summary": cores, "core_detections": _numbers(m.get("core_detections", {}), "0 1 2"),
                             "worker_detections": _numbers(m.get("worker_detections", {}), "0 1 2")})
    policy = m.get("association_policy", {})
    row.update(association_policy=_numbers(policy, "association_batch_ms association_max_wait_ms"),
               association_methods=_numbers(m.get("association_methods", {}), "new peer gallery retained"),
               drops=_numbers(m.get("drops", {}), DROPS), source=_numbers(m.get("source") or {}, SOURCE),
               frame_sync=_numbers(m.get("frame_sync", {}), "tolerance_ms matched_pairs max_skew_ms"),
               surface_wait_run=_numbers(m.get("surface_wait_run") or {}, "frames total_ms timeout_ms timeouts"),
               web=_numbers(m.get("web", {}), "requested_fps published_frames published_pairs counted_pairs "
                            "output_fps queue_replaced"),
               stream=_numbers(m.get("stream", {}), "submitted encoded keyframes pool_dropped pending_dropped "
                               "shutdown_discarded sent_bytes send_errors encoded_fps"))
    if "association_settlement" in policy:
        row["association_policy"]["association_settlement"] = _enum(
            policy["association_settlement"], "both_trackers_advanced_and_crops_released_or_timeout")
    if m.get("stream", {}).get("status") in ("disabled", "stopped", "error"):
        row["stream"]["status"] = m["stream"]["status"]
    return row


def _cases(matrix: dict, repeats: int) -> list[dict]:
    # Recreate only the ordered grid. Running plan() here would require original
    # cameras, videos and binaries, all irrelevant to an archived measurement.
    _require(type(repeats) is int and 1 <= repeats <= MAX_BATCH, "repeats")
    _require(("cases" in matrix) != ("grid" in matrix), "matrix")
    if "grid" in matrix:
        grid = matrix["grid"]
        _require(grid and all(type(v) is list and v for v in grid.values()) and
                 math.prod(map(len, grid.values())) * repeats <= MAX_BATCH, "grid")
        return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    cases = matrix["cases"]
    _require(type(cases) is list and 0 < len(cases) * repeats <= MAX_BATCH and
             all(type(c) is dict for c in cases), "cases")
    return cases


def _rows(files: Iterable[Path], runs: Path) -> Iterator[dict]:
    catalog, models, names = _catalog(), _models(), matrices()
    seen, batches = set(), set()
    for path in files:
        batch = read_object(path, limit=16 << 20)
        uid, matrix, name = batch["batch"], batch["matrix"], batch["name"]
        _require(batch["version"] == 1 and re.fullmatch("[0-9a-f]{32}", uid) and uid not in batches, "batch id")
        batches.add(uid)
        _require(name is None or name in names and matrix == names[name], "matrix name or definition")
        scenario = matrix["scenario"]
        _require(scenario in catalog, "scenario")
        kind = catalog[scenario]["kind"]
        controls, _ = _controls(kind, models)
        cases = _cases(matrix, batch["repeats"])
        planned, results = batch["planned_runs"], batch["results"]
        _require(len(planned) == len(cases) * batch["repeats"] and 0 < len(results) <= len(planned), "planned_runs")
        pattern = re.compile(r"[0-9]{8}-[0-9]{6}-" + re.escape(scenario) + r"-[a-f0-9]{10}")
        for key in planned:
            _require(pattern.fullmatch(key) and key not in seen, "planned run ID")
            seen.add(key)
        complete = len(results) == len(planned) and all(r["status"] == "completed" for r in results)
        _require(batch["status"] in TERMINAL and complete == (batch["status"] == "completed"), "batch status")
        for i, snap in enumerate(results):
            key = snap["run_id"]
            if key != planned[i]:
                _require(kind in CAMERAS and snap.get("parent") == planned[i] and pattern.fullmatch(key)
                         and key not in seen, "reconnect parent")
                parent = report(planned[i], runs)
                _require(parent["status"] == "failed" and parent.get("retryable_capture_error") is True and
                         parent["params"] == snap["params"] and 2 <= snap["attempt"] <= 1 + snap["params"]["reconnect_attempts"],
                         "capture retry")
                seen.add(key)
            else:
                _require(not snap.get("parent"), "planned run parent")
            run = report(key, runs)
            summary = compact(run)
            for field in ("scenario", "kind", "origin", "status", "started_at", "finished_at", "params",
                          "exit_code", "elapsed_seconds", "parent", "attempt", "metrics",
                          "post_run_verified", "post_run_seconds"):
                _require(_json(summary.get(field)) == _json(snap.get(field)), "snapshot " + field)
            _require(run["scenario"] == scenario and run["kind"] == kind and run["origin"] == "native"
                     and run["status"] in TERMINAL, "run metadata")
            params = run["params"]
            # Older video batches always ran LK with tracking enabled. Keep
            # the archived parameter set intact when publishing those batches.
            expected = controls.keys()
            if kind == "video" and "video_flow" not in params:
                expected = expected - {"video_flow"}
            if kind == "multi-video" and "decoder" not in params and "decode_threads" not in params:
                # Archived builds had only the single-threaded CPU file decoder.
                expected = expected - {"decoder", "decode_threads"}
            if kind in ("dual-replay", "dual-camera"):
                # Older binaries fixed dispatch at 100 ms and capacity at 8 per camera.
                expected = expected - ({"osnet_interval_ms", "osnet_queue_depth"} - params.keys())
            _require(params.keys() == expected, "resolved parameters")
            _validate(params, controls, models)
            repeat, pos = divmod(i, len(cases))
            case = cases[-1-pos if repeat % 2 else pos]
            _require(all(k in params and _json(params[k]) == _json(v) for k, v in case.items()), "matrix order")
            m = run["metrics"]
            if run["status"] in {"completed", "partial"}:
                _require(m.get("window_complete") is (run["status"] == "completed"), "measurement window")
            scores = [_quality(q, run) for q in run.get("quality", [])]
            row = {"schema_version": 1, "batch": uid, "matrix": name, "batch_status": batch["status"],
                   "planned_count": len(planned), "executed_count": len(results), "repeat": repeat + 1,
                   "index": i + 1, "planned_run_id": planned[i], "run_id": key,
                   "started_at": _time(run["started_at"]), "finished_at": _time(run["finished_at"]),
                   "status": run["status"], "scenario": scenario, "kind": kind, "params": params,
                   "measurement_error": bool(run.get("measurement_error")),
                   "post_run_verified": _flag(run.get("post_run_verified")),
                   "post_run_seconds": _number(run.get("post_run_seconds")),
                   **{k: _number(run.get(k)) for k in ("attempt", "exit_code", "elapsed_seconds",
                                                       "process_seconds", "timeout_seconds", "max_runtime")},
                   **_fingerprint(run), **_metrics(m), "quality_count": len(scores), "quality": scores}
            yield {k: _cell(v) for k, v in row.items()}


def publish(files: Iterable[Path], output: Path, runs: Path = RUNS) -> int:
    """Publish all rows together with exclusive creation. Return the number of tests."""
    if output.exists() or output.is_symlink():
        raise FileExistsError("output already exists")
    # Stream projected rows to a private inode, linking only after all inputs
    # validate. A racing creator or a dangling output symlink cannot be replaced.
    count = 0
    with tempfile.NamedTemporaryFile("w", dir=output.parent, encoding="utf-8", newline="") as stream:
        for count, row in enumerate(_rows(files, runs), 1):
            if count == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        _require(count, "batch results")
        stream.flush()
        os.link(stream.name, output)
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+", type=Path)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        count = publish(args.batches, args.output, args.runs)
    except EvidenceError as exc:
        parser.error(str(exc))
    except FileExistsError:
        parser.error("output already exists")
    except (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError, RecursionError, csv.Error):
        parser.error("cannot publish evidence: check batch snapshots, metadata, scores and output directory")
    print(f"{count} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
