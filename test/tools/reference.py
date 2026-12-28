"""Build a small, read-only workbench comparison from the public board reports."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from edgevision.measurements import read_object
from edgevision.models import sha256_file
from edgevision.scenarios import _models, matrices
from . import ptq_report
from .matrix_evidence import COUNTS, _require
from .pipeline_report import _scores, check_assets, grouped


def _csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _observations(name: str, trials: list[dict], *fields: str) -> dict:
    values = {key: [float(t[key]) for t in trials] for key in fields}
    _require(all(math.isfinite(x) and x >= 0 for vector in values.values() for x in vector),
             "finite observations")
    return {"name": name, "runs": [t["run_id"] for t in trials], "values": values}


def _match_point(data: dict, row: dict, trial: dict, paired: bool) -> dict:
    point = trial["observed"] if paired else trial
    count = 2 if paired else 1
    scores = [q for q in row["quality"] if q["mode"] == "detection"]
    _require(len(scores) == 1, "one person detection score")
    q = scores[0]
    _require(q["prediction_verified"] is True and trial["run_id"] == row["run_id"]
             and row["prediction_sha256"]["events"] == q["prediction_sha256"] == trial["prediction_sha256"]
             and q["truth_sha256"] == data["paired_truth_sha256" if paired else "single_truth_sha256"]
             and q["confidence"] == data["confidence"] == .25 and q["iou"] == data["iou"] == .5
             and not q["stretch"] and q["allow_missing"] is paired
             and q["labeled_frames"] == count * data["annotated_per_input"]
             and int(row["valid_frames"]) == count * data["frames_per_input"]
             and all(q[k] == point[k] for k in COUNTS.split()), "bound detection measurement")
    _require(len(row["inputs"]) == len(q["source_binding"]) == count, "source count")
    for i, source in enumerate(row["inputs"]):
        binding = q["source_binding"][str(i)]
        _require(source["channel"] == i and binding["verified"] is True
                 and binding["manifest_evidence"] == "experiment"
                 and source["frames"] == data["frames_per_input"]
                 and source["sha256"] == binding["manifest_sha256"] == data["manifest_sha256"]
                 and source["jpeg_sequence_sha256"] == binding["jpeg_sequence_sha256"] == data["jpeg_sequence_sha256"]
                 and binding["source_sha256"] == binding["annotation_sha256"] == data["source_sha256"],
                 "same annotated replay")
    _require(q["ground_truth"] > 0 and 0 <= q["true_positives"] <= min(q["predictions"], q["ground_truth"])
             and q["true_positives"] + q["false_negatives"] == q["ground_truth"]
             and q["true_positives"] + q["false_positives"] == q["predictions"]
             and math.isclose(q["true_positives"] / q["ground_truth"], q["recall"]),
             "person recall counts")
    if paired:
        _require(q["missing_scored_as_empty"] == trial["missing_labels"]
                 and trial["missing_labels"] + trial["covered_labels"] == q["labeled_frames"]
                 and trial["reference_tp_on_covered"] + trial["tp_delta_on_covered"] == q["true_positives"],
                 "paired detection counts")
    return q


def _dense_rows(rows: list[dict], groups: dict, coverage: dict) -> dict:
    sources = {}
    spec = matrices()["dense-coco"]
    models = _models()
    for raw in rows:
        if raw["matrix"] != "dense-coco":
            continue
        row = raw | {k: json.loads(raw[k]) for k in
                     ("params", "assets_sha256", "quality", "inputs", "prediction_sha256")}
        p = row["params"]
        name = p["model"]
        _require(name in groups and name not in sources and row["kind"] == spec["scenario"]
                 and row["status"] == row["batch_status"] == "completed"
                 and row["post_run_verified"] == row["window_complete"] == "true"
                 and row["measurement_error"] == "false" and int(row["warning_count"]) == 0
                 and int(row["detected_frames"]) == int(row["valid_frames"]) > 0
                 and all(p[k] == v for k, v in spec["params"].items())
                 and not p["detect_fps"] and not p["cpu_copy"]
                 and row["assets_sha256"]["model"] == groups[name]["model_sha256"],
                 "full single-replay reference")
        check_assets(p, row["assets_sha256"], models)
        _match_point(coverage, row, groups[name]["dense"], False)
        sources[name] = row
    _require(sources.keys() == groups.keys(), "three full-coverage COCO detectors")
    return sources


def build(directory: Path) -> dict:
    """Keep measured repetitions and separate one-off accuracy observations."""
    files = ("matrices.csv", "ptq.csv", "ptq.json", "coverage.json")
    hashes = {name: sha256_file(directory / name) for name in files}
    rows = _csv(directory / "matrices.csv")
    sections = {}
    stamps = set()
    for name in ("dual-schedule", "dma-replay", "dma-camera", "dual-ptq"):
        matches = [r for r in rows if r["matrix"] == name]
        sections[name] = grouped(matches, name)
        stamps.update(r["started_at"][:10] for r in matches)
    models = _models()
    summary = ptq_report.summarize(
        [r for r in _csv(directory / "ptq.csv") if r["matrix"] == "ptq"],
        {key: read_object(directory / f"accuracy-{key}.json") for key in ptq_report.NAMES}, models)
    _require(summary == read_object(directory / "ptq.json"), "published PTQ summary")
    _require(summary["benchmark"]["seconds"] == 20 and summary["benchmark"]["warmup"] == 2
             and summary["accuracy"]["labeled_frames"] == 202 and summary["accuracy"]["confidence"] == .25
             and summary["accuracy"]["iou"] == .5 and len(summary["models"]) == 3
             and all(len(item["trials"]) == 6 for item in summary["models"]), "traffic PTQ protocol")
    coverage = read_object(directory / "coverage.json")
    paired = {m["model"]: m for m in coverage["models"]}
    _require(len(paired) == len(coverage["models"]) == 3 and coverage["class"] == "person"
             and summary["accuracy"]["source_sha256"] == coverage["source_sha256"],
             "same original video")
    dense = _dense_rows(rows, paired, coverage)
    schedule, inputs, traffic, detectors = [], [], [], []
    for (policy, reid), trials in sections["dual-schedule"].items():
        for t in trials:
            first, second = t["inputs"]
            _require(first.get("sha256") and first.get("jpeg_sequence_sha256")
                     and first["sha256"] == second.get("sha256")
                     and first["jpeg_sequence_sha256"] == second.get("jpeg_sequence_sha256")
                     and t["params"]["model"] == "yolo26s_coco_int8"
                     and t["params"]["warmup_seconds"] == 2 and float(t["window_seconds"]) == 10,
                     "matching schedule sources and measurement window")
        label = ("共享" if policy == "shared" else "独占") + (" · OSNet 开" if reid else " · OSNet 关")
        schedule.append(_observations(label, trials, "detection_fps", "detection_p99_ms", "detection_coverage",
                                      "cpu_percent", "npu0_percent", "npu1_percent", "npu2_percent"))
    for key, source in (("dma-replay", "回放"), ("dma-camera", "实摄")):
        for (copy,), trials in sections[key].items():
            _require(len(trials) == 4 and all(t["params"]["warmup_seconds"] == 3
                     and float(t["window_seconds"]) == 20 and t["params"]["core_masks"] == "1,2"
                     for t in trials), "single-camera measurement window and core masks")
            item = _observations(source + (" · CPU 上传" if copy else " · FD 绑定"), trials,
                                 "detection_fps", "detection_p99_ms", "cpu_percent")
            for q in ("p50", "p95", "p99"):
                item["values"]["input_" + q] = [r["stages"]["npu_input"][q] for r in trials]
            inputs.append(item)
    for model in summary["models"]:
        item = _observations(ptq_report.NAMES[model["model"]], model["trials"], "fps")
        item["values"].update(map50=[model["map50"]], map50_95=[model["map50_95"]],
                              f1=[model["f1"]], size_mib=[model["bytes"] / 2**20])
        traffic.append(item | {"accuracy_run": model["accuracy_run"], "model": model["model"],
                               "model_sha256": model["model_sha256"]})
    for (name,), trials in sections["dual-ptq"].items():
        matched = paired[name]
        _require(matched["model_sha256"] == models[name]["sha256"], "COCO weights")
        by_id = {entry["run_id"]: entry for entry in matched["dual"]}
        _require(len(by_id) == len(matched["dual"]) == len(trials) == 6, "complete paired comparison")
        for r in trials:
            scores = _scores(r)
            bound = by_id[r["run_id"]]
            q = _match_point(coverage, r, bound, True)
            _require(all(dense[name]["assets_sha256"][key] == r["assets_sha256"][key]
                         for key in ("model", "labels", "config"))
                     and q["ground_truth"] == 2 * matched["dense"]["ground_truth"]
                     and bound["reference_tp_on_covered"] + bound["reference_tp_on_missing"]
                     == 2 * matched["dense"]["true_positives"], "same detector and replay coverage")
            r.update(recall=scores["detection"]["recall"], local_idf1=scores["tracking"]["idf1"],
                     global_idf1=scores["global"]["idf1"])
        label = {"yolo26s_coco_fp16": "FP16", "yolo26s_coco_fp16_int8": "混合量化",
                 "yolo26s_coco_int8": "INT8"}[name]
        item = _observations(label, trials, "detection_fps", "detection_p99_ms", "detection_coverage",
                             "recall", "local_idf1", "global_idf1")
        item["values"]["dense_recall"] = [matched["dense"]["recall"]]
        detectors.append(item | {"model": name, "model_sha256": matched["model_sha256"],
                                 "dense_run": matched["dense"]["run_id"]})
    sections = {"schedule": schedule, "input": inputs, "traffic": traffic, "dual": detectors}
    runs = [run for group in sections.values() for item in group
            for run in item["runs"] + [item[k] for k in ("accuracy_run", "dense_run") if k in item]]
    _require(len(runs) == len(set(runs)) and len(stamps) == 1 and
             all(run[:8] == next(iter(stamps)).replace("-", "") for run in runs), "same day, distinct runs")
    return {"version": 1, "date_utc": stamps.pop(), "sources_sha256": hashes, "sections": sections}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    content = json.dumps(build(args.directory), ensure_ascii=False, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")


if __name__ == "__main__":
    main()
