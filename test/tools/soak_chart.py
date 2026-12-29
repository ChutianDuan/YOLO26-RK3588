"""Cross-check two public 600-second reports against the matrix and draw their minute trends."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re

from edgevision.measurements import parse_object, read_object


SCENARIOS = {
    "single-soak": ("single-camera", "arrival", "arrival_to_detection"),
    "dual-soak": ("dual-replay", "source_timestamp", "capture_to_detection"),
}
TEMP = "temperature_peak_c"


def _require(valid: bool, message: str) -> None:
    if not valid:
        raise ValueError(message)


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _check_run(name: str, report: dict, row: dict) -> None:
    kind, clock, stage = SCENARIOS[name]
    dual = kind == "dual-replay"
    _require(row["matrix"] == name and report["run_id"] == row["run_id"] == row["planned_run_id"]
             and re.fullmatch(r"\d{8}-\d{6}-" + kind + r"-[0-9a-f]{10}", row["run_id"]) is not None
             and report["kind"] == row["scenario"] == row["kind"] == kind
             and report["clock"] == row["clock"] == clock, "run ID, scenario or clock mismatch")
    _require(row["batch_status"] == row["status"] == row["native_status"] == "completed"
             and row["planned_count"] == row["executed_count"] == "1"
             and row["exit_code"] == row["warning_count"] == "0" and row["measurement_error"] == "false"
             and row["window_complete"] == row["post_run_verified"] == "true"
             and row["resource_scope"] == "window", "incomplete or unverified run")
    params = parse_object(row["params"], "params")
    _require(params["benchmark_seconds"] == report["window_seconds"] == float(row["window_seconds"]) == 600
             and params["warmup_seconds"] == 10 and params["model"] == "yolo26s_coco_int8"
             and 610 <= float(row["process_seconds"]) <= float(row["elapsed_seconds"]) < math.inf,
             "unexpected measurement window or model")
    _require(_digest(report["samples_sha256"]) and report["samples_sha256"] == row["samples_sha256"]
             and _digest(report["prediction_sha256"])
             and report["prediction_sha256"] == parse_object(row["prediction_sha256"], "prediction")["events"],
             "event or resource SHA-256 mismatch")

    minutes = report["intervals"]
    _require(isinstance(minutes, list) and len(minutes) == 10, "expected ten minutes")
    for i, minute in enumerate(minutes):
        counts, delay, sensors = minute["detections_by_channel"], minute["latency_ms"], minute["resources"]
        frames = minute["detected_frames"]
        _require(type(minute["start_seconds"]) in (int, float) and minute["start_seconds"] == 60 * i
                 and minute["seconds"] == 60, f"minute {i+1}: invalid interval")
        _require(isinstance(counts, list) and len(counts) == (2 if dual else 1)
                 and all(type(n) is int and n >= 0 for n in counts)
                 and type(frames) is int and type(delay["count"]) is int and sum(counts) == frames == delay["count"] > 0
                 and type(minute["detection_fps"]) in (int, float) and math.isclose(minute["detection_fps"], frames / 60),
                 f"minute {i+1}: inconsistent detection counts or FPS")
        _require(all(type(delay[k]) in (int, float) for k in ("mean", "p50", "p95", "p99", "max"))
                 and 0 <= delay["p50"] <= delay["p95"] <= delay["p99"] <= delay["max"]
                 and 0 <= delay["mean"] <= delay["max"], f"minute {i+1}: invalid latency")
        _require(sensors["thermal_sensor"] == "soc" and type(sensors[TEMP]) in (int, float)
                 and type(sensors["sample_counts"][TEMP]) is int and sensors["sample_counts"][TEMP] > 0,
                 f"minute {i+1}: missing SoC temperature samples")

    total = sum(m["detected_frames"] for m in minutes)
    valid = int(row["valid_frames"])
    _require(0 <= int(row["corrected_frames"]) <= total == int(row["detected_frames"]) <= valid
             and math.isclose(float(row["detection_fps"]), total / 600)
             and math.isclose(float(row["detection_coverage"]), total / valid), "window detection totals disagree")
    if dual:
        inputs, channels = json.loads(row["inputs"]), json.loads(row["channels"])
        _require([item["channel"] for item in inputs] == [0, 1]
                 and all(_digest(inputs[0][k]) and inputs[0][k] == inputs[1][k]
                         for k in ("sha256", "jpeg_sequence_sha256")), "expected two identical replay inputs")
        _require([c["id"] for c in channels] == [0, 1] and sum(c["valid_frames"] for c in channels) == valid
                 and all(all(type(c[k]) is int for k in ("id", "detected_frames", "valid_frames"))
                         and c["window_seconds"] == 600 and c["detected_frames"] <= c["valid_frames"]
                         and math.isclose(c["detection_fps"], c["detected_frames"] / 600)
                         and c["detected_frames"] == sum(m["detections_by_channel"][i] for m in minutes)
                         for i, c in enumerate(channels)), "channel counts disagree")

    # Means and maxima compose across intervals. Percentiles only give bounds on the pooled statistic.
    delays = [m["latency_ms"] for m in minutes]
    combined = parse_object(row["stages"], "stages")[stage]
    _require(combined["count"] == total and combined["max"] == max(d["max"] for d in delays)
             and math.isclose(combined["mean"], sum(d["mean"] * d["count"] for d in delays) / total)
             and all(min(d[q] for d in delays) <= combined[q] == float(row[f"detection_{q}_ms"])
                     <= max(d[q] for d in delays) for q in ("p50", "p95", "p99")), "window latency mismatch")
    resources = parse_object(row["supplemental"], "supplemental")
    _require(resources["thermal_sensor"] == "soc" and float(row[TEMP]) == max(m["resources"][TEMP] for m in minutes)
             and resources["sample_counts"][TEMP] == sum(m["resources"]["sample_counts"][TEMP] for m in minutes),
             "window temperature or sample count mismatch")


def _series(values: list[float], label: str, summary: str, color: str, step: float) -> list[str]:
    """Leave a little clearance at the ends of each local vertical scale."""
    low = math.floor(min(values) / step - .05) * step
    high = math.ceil(max(values) / step + .05) * step
    _require(0 < high - low < math.inf, "invalid chart scale")
    parts = [f'<text font-size="17" font-weight="bold">{label}</text>',
             f'<text x="552" text-anchor="end" fill="{color}">{summary}</text>']
    for y, tick in ((24, high), (65, (low + high) / 2), (106, low)):
        parts += [f'<path d="M60 {y}H552" stroke="#d9e3e8"/>',
                  f'<text x="47" y="{y+5}" fill="#526975" text-anchor="end">{tick:g}</text>']
    points = [(84 + i * 49, 24 + 82 * (high - v) / (high - low)) for i, v in enumerate(values)]
    coords = " ".join(f"{x},{y:.2f}" for x, y in points)
    parts.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2.5" fill="none"/>')
    for i, ((x, y), value) in enumerate(zip(points, values), 1):
        parts += [f'<circle cx="{x}" cy="{y:.2f}" r="4.5" fill="{color}" stroke="white" data-value="{value}">'
                  f'<title>第 {i} 分钟 · {label} · {value}</title></circle>',
                  f'<text x="{x}" y="132" text-anchor="middle">{value:.2f}</text>']
    return parts


def _panel(report: dict, row: dict) -> list[str]:
    dual = report["kind"] == "dual-replay"
    x, color = (658, "#3459a3") if dual else (48, "#00776f")
    title = "双路同源回放" if dual else "单路相机实采"
    clock = "源时间戳（source_timestamp）" if dual else "帧到达时间（arrival）"
    minutes = report["intervals"]
    samples = sum(m["resources"]["sample_counts"][TEMP] for m in minutes)
    series = (
        ([m["detection_fps"] for m in minutes], "双路合计检测 FPS" if dual else "单路检测 FPS",
         f'共 {int(row["detected_frames"]):,} 帧 · {float(row["detection_fps"]):.3f} FPS', .1),
        ([m["latency_ms"]["p99"] for m in minutes], "双路合并检测 P99（ms）" if dual else "单路检测 P99（ms）",
         f'整段 P99  {float(row["detection_p99_ms"]):.2f} ms', 2),
        ([m["resources"][TEMP] for m in minutes], "SoC 温度峰值（°C）",
         f'共 {samples} 次采样 · 最高 {float(row[TEMP]):.2f} °C', 2),
    )
    parts = [f'<g transform="translate({x} 0)">',
             '<rect x="-20" y="92" width="590" height="658" rx="14" fill="white" stroke="#ccdbe0"/>',
             f'<text y="127" font-size="22" fill="{color}" font-weight="bold">{title}</text>',
             f'<text x="552" y="127" text-anchor="end">有效 {int(row["valid_frames"]):,} 帧'
             f' · 检测覆盖率 {float(row["detection_coverage"]):.2%}</text>',
             f'<text y="154" font-size="16">{clock} → 检测完成</text>',
             '<text y="188" fill="#526975">分钟</text>']
    for i in range(10):
        parts.append(f'<text x="{84+49*i}" y="188" fill="#526975" text-anchor="middle">{i+1}</text>')
    for i, (values, label, summary, step) in enumerate(series):
        parts.append(f'<g transform="translate(0 {222 + 168*i})">')
        parts.extend(_series(values, label, summary, color, step))
        parts.append('</g>')
    parts += ['<path d="M0 707H552" stroke="#d9e3e8"/>',
              f'<text y="733" fill="#526975" font-family="monospace">{report["run_id"]}</text>', '</g>']
    return parts


def render(directory: Path) -> str:
    """Match each report by run ID before drawing. Raw log verification belongs to edgevision.intervals."""
    reports = {name: read_object(directory / f"{name}.json") for name in SCENARIOS}
    identifiers = {report["run_id"] for report in reports.values()}
    with (directory / "matrices.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["run_id"] in identifiers]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1256 806" role="img">',
             '<title>YOLO26s COCO640 INT8 · 每分钟检测与温度</title>',
             '<desc>单路相机按帧到达时间计量。双路回放按源时间戳计量，两路检测数相加，延迟样本合并。</desc>',
             '<rect width="1256" height="806" fill="#f3f7f9"/>',
             '<g font-family="Arial,Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="15" fill="#182f3c">',
             '<text x="30" y="40" font-size="26" font-weight="bold">600 秒连续检测 · 每分钟趋势</text>',
             '<text x="1226" y="40" text-anchor="end" font-size="19">YOLO26s · COCO640 INT8</text>',
             '<text x="30" y="70" font-size="17">预热 10 秒后，每 60 秒统计一次。两次实验的输入、路数和计时起点不同，请分别读图。</text>']
    for name, report in reports.items():
        matched = [row for row in rows if row["run_id"] == report["run_id"]]
        _require(len(matched) == 1, f"{name}: missing or ambiguous matrix run ID")
        _check_run(name, report, matched[0])
        parts.extend(_panel(report, matched[0]))
    parts += ['<text x="30" y="784" font-size="16">各纵轴局部放大。每分钟检测 FPS 为该分钟检测帧数除以 60。整段 P99 取自实验矩阵中的 600 秒统计。</text>',
              '</g></svg>']
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        svg = render(args.directory)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(svg)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
