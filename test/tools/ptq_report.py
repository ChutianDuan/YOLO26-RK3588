"""Bind the 18 measured PTQ throughput rows to the three BDD accuracy reports by weight hash."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from itertools import permutations
import json
import math
from pathlib import Path
import re
from statistics import fmean, median

from edgevision.measurements import read_object
from edgevision.quality import _counts
from edgevision.scenarios import _models

NAMES = {"yolo26s_800x608_fp16": "FP16", "rk_kl_divergence_hybrid_13": "混合量化",
         "yolo26s_800x608_int8": "INT8"}
ACCURACY_KEYS = ("source_sha256", "truth_sha256", "binary_sha256", "frames", "labeled_frames",
                 "candidate_floor", "confidence", "iou", "detection_inputs")


def _require(valid: bool, reason: str) -> None:
    if not valid:
        raise ValueError(reason)


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _trials(rows: list[dict], models: dict) -> tuple[dict, dict]:
    _require(len(rows) == 18 and len({r["run_id"] for r in rows}) == 18, "need 18 distinct PTQ runs")
    trials = {key: [] for key in NAMES}
    shared, order, times = {}, [], []
    for index, row in enumerate(rows, 1):
        _require(row["batch_status"] == row["status"] == "completed" and row["matrix"] == "ptq"
                 and row["scenario"] == row["kind"] == "model-bench"
                 and row["planned_count"] == row["executed_count"] == "18"
                 and row["run_id"] == row["planned_run_id"] and row["warning_count"] == row["exit_code"] == "0"
                 and int(row["index"]) == index and row["clock"] == "prepared_rgb"
                 and row["post_run_verified"] == row["window_complete"] == "true"
                 and row["measurement_error"] == "false", "incomplete or out-of-order PTQ run")
        params = json.loads(row["params"])
        key = params.pop("model")
        order.append(key)
        assets = json.loads(row["assets_sha256"])
        _require(key in NAMES and assets["model"] == models[key]["sha256"], "benchmark weight mismatch")
        inputs = json.loads(row["inputs"])
        _require(len(inputs) == 1 and inputs[0].get("channel") == 0 and _digest(inputs[0]["sha256"]),
                 "missing input image")
        condition = {"batch": row["batch"], "image_sha256": inputs[0]["sha256"],
                     "assets_sha256": {k: assets[k] for k in ("binary", "config", "labels")},
                     "environment": json.loads(row["environment"]),
                     "seconds": float(row["window_seconds"]),
                     "warmup": json.loads(row["supplemental"])["warmup_seconds"]}
        _require(params == {"benchmark_seconds": condition["seconds"]} and condition["seconds"] > 0
                 and condition["warmup"] == 2 and condition["batch"] and condition["environment"]
                 and all(_digest(v) for v in condition["assets_sha256"].values())
                 and (index == 1 or shared == condition), "mixed benchmark conditions")
        shared = condition
        start, end = (datetime.fromisoformat(row[k]) for k in ("started_at", "finished_at"))
        process = float(row["process_seconds"])
        required = condition["seconds"] + condition["warmup"]
        _require((end - start).total_seconds() + .001 >= required
                 and required <= process <= float(row["elapsed_seconds"]) < math.inf, "incomplete benchmark timing")
        times.append((start, end, key))
        cores = json.loads(row["cores"])["summary"]
        fps = float(row["model_fps"])
        _require([c["core"] for c in cores] == [0, 1, 2] and all(
            type(c["frames"]) is int and c["run_ms"]["count"] == c["frames"] > 0 and
            0 < c["mean_run_ms"] * c["frames"] <= 1000 * process and
            math.isclose(c["fps"], c["frames"] / condition["seconds"]) for c in cores)
            and math.isclose(fps, sum(c["fps"] for c in cores)), "inconsistent core totals")
        trials[key].append({"run_id": row["run_id"], "fps": fps, "cores": cores})
    # Editing CSV positions cannot compensate for concurrent or unbalanced runs.
    times.sort()
    _require(all(left[1] <= right[0] for left, right in zip(times, times[1:])), "overlapping benchmark runs")
    for sequence in (order, [t[2] for t in times]):
        groups = {tuple(sequence[i:i + 3]) for i in range(0, len(sequence), 3)}
        _require(groups == set(permutations(NAMES)), "need all six orders of the three weights")
    return shared, trials


def _accuracy(score: dict, assets: dict) -> dict:
    """A failed before/after comparison also writes JSON. Never present it as a passed regression."""
    condition = {k: score[k] for k in ACCURACY_KEYS}
    _require(all(_digest(condition[k]) for k in ("source_sha256", "truth_sha256", "binary_sha256"))
             and type(score["labeled_frames"]) is int and type(score["frames"]) is int
             and 0 < score["labeled_frames"] <= score["frames"]
             and all(type(score[k]) in (int, float) for k in ("candidate_floor", "confidence", "iou"))
             and 0 <= score["candidate_floor"] <= min(.001, score["confidence"])
             and score["confidence"] <= 1 and 0 < score["iou"] <= 1, "invalid accuracy evidence")
    inputs = condition["detection_inputs"]
    _require(inputs["preprocess"] == "rga" and inputs["use_letterbox"] is True
             and [inputs["input_width"], inputs["input_height"], inputs["num_classes"]] == [800, 608, 10]
             and inputs["output_interface"] == "split" and inputs["class_conf_thresholds"] == []
             and 0 <= inputs["conf_threshold"] <= score["candidate_floor"] + 1e-7
             and inputs["config_sha256"] == assets["config"] and inputs["labels_sha256"] == assets["labels"],
             "accuracy preprocessing or label mismatch")
    _require(score["changed_detection_arrays"] == 0 and score["first_difference"] is None and all(
        len(score[k]) == 2 and score[k][0] == score[k][1]
        for k in ("candidate_counts", "map50", "map50_95", "operating_point")), "failed detection comparison")

    categories = score["per_class"]
    counts = {name: row["ground_truth"] for name, row in categories.items()}
    point = score["operating_point"][-1]
    tp, predictions = point["true_positives"], point["predictions"]
    total = sum(counts.values())
    # The deployed traffic decoder selects at most 300 candidates per frame.
    candidates = score["candidate_counts"][-1]
    _require(all(type(n) is int and n >= 0 for n in (*counts.values(), tp, predictions, candidates))
             and total > 0 and tp <= min(predictions, total) and predictions <= candidates <= 300 * score["frames"]
             and point == _counts(tp, predictions, total), "inconsistent detection counts or F1")
    for key in ("ap50", "ap50_95"):
        values = [row[key] for row in categories.values() if row["ground_truth"]]
        _require(all(row[key] is None for row in categories.values() if not row["ground_truth"])
                 and all(type(x) in (int, float) and 0 <= x <= 1 for x in values)
                 and math.isclose(fmean(values), score["m" + key][-1]), "inconsistent per-class " + key)
    condition.update(category_counts=counts, ground_truth=total)
    return condition


def summarize(rows: list[dict], scores: dict, models: dict) -> dict:
    """Keep each timed window distinct. Pool only sample-weighted means, never quantiles."""
    setup, trials = _trials(rows, models)
    output, accuracy = [], {}
    _require(len({scores[k]["run_id"] for k in NAMES}) == len(NAMES), "reused accuracy run")
    digests = [digest for k in NAMES for digest in scores[k]["predictions_sha256"]]
    _require(all(len(scores[k]["predictions_sha256"]) == 2 for k in NAMES)
             and all(map(_digest, digests)) and len(set(digests)) == len(digests), "reused prediction stream")
    for key, entries in trials.items():
        model, score = models[key], scores[key]
        _require(score["model"] == key and score["model_sha256"] == model["sha256"], "accuracy weight mismatch")
        condition = _accuracy(score, setup["assets_sha256"])
        _require(not accuracy or condition == accuracy, "mixed accuracy inputs or thresholds")
        accuracy = condition
        throughput = [e["fps"] for e in entries]
        core_ms = []
        for i in range(3):
            core = [e["cores"][i] for e in entries]
            core_ms.append(sum(c["mean_run_ms"] * c["frames"] for c in core) / sum(c["frames"] for c in core))
        output.append({"model": key, "model_sha256": model["sha256"], "bytes": model["expected_bytes"],
                       "accuracy_run": score["run_id"], "map50": score["map50"][-1], "map50_95": score["map50_95"][-1],
                       "f1": score["operating_point"][-1]["f1"], "fps_min": min(throughput),
                       "fps_median": median(throughput), "fps_max": max(throughput),
                       "mean_run_ms_by_core": core_ms,
                       "trials": [{"run_id": e["run_id"], "fps": e["fps"]} for e in entries]})
    return {"accuracy": accuracy, "benchmark": setup, "models": output}


def plot(data: dict) -> str:
    """Independent zero-based scales, with min–max whiskers for the measured windows."""
    rows, setup = data["models"], data["benchmark"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 312" role="img">',
             '<title>YOLO26s · 800 × 608 · RK3588</title>',
             '<desc>精度来自带标注视频。吞吐来自三个独立 Context，须分开解读。</desc>',
             '<rect x="1" y="1" width="1078" height="310" rx="12" fill="#fff" stroke="#cfdbdf"/>',
             '<g font-family="Inter,Arial,Microsoft YaHei,sans-serif" font-size="18" fill="#182833">']
    fps_max = max(r["fps_max"] for r in rows)
    columns = ((162, "map50", "mAP50", 1, ".4f"), (490, "fps_median", "模型吞吐 · FPS", fps_max, ".3f"),
               (822, "bytes", "权重 · MiB", max(r["bytes"] for r in rows), ".2f"))
    parts.append('<text x="28" y="42" font-weight="600">YOLO26s</text>')
    for x, key, label, limit, digits in columns:
        parts.append(f'<text x="{x}" y="42" font-weight="600">{label}</text>')
        width = 132 if key == "bytes" else 206
        for index, entry in enumerate(rows):
            y = 90 + index * 56
            if x == 162:
                name = NAMES[entry["model"]]
                parts.append(f'<text x="28" y="{y + 6}">{name}</text>')
            value = entry[key]
            bar = width * value / limit
            shown = value / 2**20 if key == "bytes" else value
            color = "#00776f" if index == 1 else "#537684"
            parts += [f'<rect x="{x}" y="{y-7}" width="{width}" height="14" rx="3" fill="#eaf0f2"/>',
                      f'<rect x="{x}" y="{y-7}" width="{bar:.2f}" height="14" rx="3" fill="{color}"/>',
                      f'<text x="{x+width+80}" y="{y+6}" text-anchor="end">{shown:{digits}}</text>']
            if key == "fps_median":
                lo, hi = (x + width * entry[k] / limit for k in ("fps_min", "fps_max"))
                parts.append(f'<path d="M{lo:.2f} {y}H{hi:.2f}m0 -11v22M{lo:.2f} {y-11}v22" stroke="#152e3b" stroke-width="2"/>')
    parts += ['<path d="M28 240H1052" stroke="#dbe4e7"/>',
              '<text x="28" y="280" font-size="16" fill="#415965">'
              f'三核并行 · 预热 {setup["warmup"]:g} s · 每种权重 6 × {setup["seconds"]:g} s · 吞吐取中位数，细线标出最小和最大值 · 不计预处理</text>',
              '</g></svg>']
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--accuracy", type=Path, required=True, help="directory with accuracy-MODEL.json files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["matrix"] == "ptq"]
        scores = {key: read_object(args.accuracy / f"accuracy-{key}.json") for key in NAMES}
        data = summarize(rows, scores, _models())
        report, svg = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), plot(data)
        if args.output.resolve() == args.plot.resolve() or args.plot.exists():
            parser.error("choose two new output files")
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
        with args.plot.open("x", encoding="utf-8") as stream:
            stream.write(svg)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
