"""Attribute COCO person recall changes to uncovered frames and changed predictions.

Compare the single-source FIFO and paired real-time runs only on the very same
source sequences, using the same ignored regions, coordinates and IoU rule.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from edgevision.experiment_reports import report, summarize_batch
from edgevision.quality import _detection
from edgevision.quality_io import Key, Object, Truth, load_predictions, load_truth
from edgevision.scenarios import RUNS, _models, matrices
from .matrix_evidence import _require
from .pipeline_report import check_assets

Predictions = dict[Key, list[Object]]


def validate_truth(single: Truth, pair: Truth) -> None:
    """Both sides must be identical copies of one annotated replay, including negative frames."""
    _require(single.classes == pair.classes == {0: "person"} and set(single.sizes) == {0}
             and set(pair.sizes) == {0, 1} and set(single.replay_sha256) == set(single.source_sha256) == {0},
             "person labels and replay evidence")
    for side in ("sizes", "source_sha256", "replay_sha256"):
        value = getattr(single, side)[0]
        _require(getattr(pair, side) == {0: value, 1: value}, "equal replay sources")
    for field in ("frames", "ignored"):
        expected = {(camera, seq): objects for (_, seq), objects in getattr(single, field).items()
                    for camera in (0, 1)}
        _require(getattr(pair, field) == expected, "duplicated labels and ignore regions")


def _point(truth: Truth, results: Predictions) -> dict:
    return _detection(truth, results, confidence=.25, iou=.5, ap=False)["operating_point"]


def attribute(pair: Truth, dense: Predictions, live: Predictions) -> dict:
    """Substitute dense detections at covered timestamps only. Missing and empty are distinct."""
    _require(set(live) <= set(pair.frames) and set(dense) == {(0, s) for _, s in pair.frames},
             "complete reference and annotated keys")
    common = {(c, s): dense[0, s] for c, s in live}
    absent = {key: dense[0, key[1]] for key in pair.frames.keys() - live.keys()}
    actual = _point(pair, live)
    covered_tp = _point(pair, common)["true_positives"]
    missed_tp = _point(pair, absent)["true_positives"]
    return {"covered_labels": len(common), "missing_labels": len(absent),
            "people_in_missing_frames": sum(len(pair.frames[k]) for k in absent),
            "changed_person_arrays": sum(common[key] != live[key] for key in live),
            "reference_tp_on_covered": covered_tp, "reference_tp_on_missing": missed_tp,
            "tp_delta_on_covered": actual["true_positives"] - covered_tp, "observed": actual}


def _read(row: dict, truth: Truth, paired: bool) -> tuple[Predictions, dict]:
    digests = {i: (s["sha256"], s["jpeg_sequence_sha256"])
               for i, s in enumerate(row["fingerprint"]["inputs"])}
    _require(digests == truth.replay_sha256, "input media")
    frames, evidence = load_predictions(Path(row["output"]) / "events.jsonl", truth, "detection",
                                        stretch=False, allow_missing=paired, replay=digests)
    scores = [q for q in row["quality"] if q["options"]["mode"] == "detection"]
    _require(len(scores) == 1 and scores[0]["prediction_verified"] is True
             and scores[0]["prediction_sha256"] == evidence["sha256"] == row["prediction_sha256"]["events.jsonl"]
             and scores[0]["labeled_frames"] == len(truth.frames)
             and scores[0]["missing_scored_as_empty"] == evidence["missing_scored_as_empty"],
             "unique and verified score")
    opts = scores[0]["options"]
    _require(opts["truth_sha256"] == truth.sha256 and opts["allow_missing"] == paired and not opts["stretch"]
             and opts["confidence"] == .25 and opts["iou"] == .5 and not evidence["roi_inverted_frames"]
             and evidence["letterbox_inverted_frames"] == len(frames)
             and evidence["source_floor_max"] == .25, "same detection protocol")
    return frames, {"run_id": row["run_id"], "prediction_sha256": evidence["sha256"]}


def _check(row: dict, point: dict) -> None:
    score = next(q for q in row["quality"] if q["options"]["mode"] == "detection")
    _require(all(score["metrics"][k] == value for k, value in point.items()), "published detection counts")


def _trials(key: str, name: str, runs: Path) -> dict[str, list[str]]:
    summary = summarize_batch(key, runs)
    _require(summary["name"] == name and len(summary["groups"]) == 3, "matched PTQ batch")
    _require(all(g["params"].keys() == {"model"} for g in summary["groups"]), "only model varies")
    groups = {g["params"]["model"]: g["runs"] for g in summary["groups"]}
    _require(set(groups) == set(matrices()["dense-coco"]["grid"]["model"]), "three COCO split models")
    return groups


def _check_frames(metrics: dict, inputs: list[dict], *, paired: bool) -> int:
    """The last source frame may be unannotated. Count it from the bound manifest."""
    _require(len(inputs) == (2 if paired else 1), "number of replay inputs")
    total = inputs[0]["frames"]
    _require(type(total) is int and total > 0 and all(s["frames"] == total for s in inputs)
             and metrics["valid_frames"] == total * len(inputs) and metrics["window_complete"] is True
             and metrics["native_status"] == "completed" and metrics["resource_scope"] == "run",
             "complete replay manifests")
    if paired:
        channels = metrics["channels"]
        _require(metrics["clock"] == "source_timestamp" and metrics["stop_reason"] == "eof"
                 and [c["id"] for c in channels] == [0, 1]
                 and all(c["valid_frames"] == total and 0 <= c["detected_frames"] == c["corrected_frames"] <= total
                         for c in channels)
                 and sum(c["detected_frames"] for c in channels)
                 == metrics["detected_frames"] == metrics["corrected_frames"], "full paired replay")
    else:
        # Single-replay logs normally omit the stop reason on natural completion.
        _require(metrics["clock"] == "arrival" and metrics.get("stop_reason") in (None, "eof")
                 and metrics["detected_frames"] == metrics["corrected_frames"] == total,
                 "full detection coverage with FIFO")
    return total


def coverage(dense_batch: str, dual_batch: str, single: Truth, pair: Truth, runs: Path) -> dict:
    validate_truth(single, pair)
    dense = _trials(dense_batch, "dense-coco", runs)
    dual = _trials(dual_batch, "dual-ptq", runs)
    groups = []
    settings = matrices()
    models = _models()
    total = None
    for model, ids in dense.items():
        _require(len(ids) == 1 and len(dual[model]) == 6, "one dense and six paced trials")
        base = report(ids[0], runs)
        check_assets(base["params"], base["fingerprint"]["assets"], models)
        frames = _check_frames(base["metrics"], base["fingerprint"]["inputs"], paired=False)
        if total is None:
            total = frames
        _require(frames == total and base["params"]["model"] == model
                 and not base["params"]["detect_fps"] and base["params"]["cpu_copy"] is False
                 and all(base["params"][k] == v for k, v in settings["dense-coco"]["params"].items()),
                 "full detection coverage with FIFO")
        reference, meta = _read(base, single, False)
        point = _point(single, reference)
        _check(base, point)
        assets = base["fingerprint"]["assets"]
        trials = []
        for run in dual[model]:
            current = report(run, runs)
            check_assets(current["params"], current["fingerprint"]["assets"], models)
            frames = _check_frames(current["metrics"], current["fingerprint"]["inputs"], paired=True)
            _require(frames == total and current["params"]["model"] == model
                     and all(current["params"][k] == v for k, v in settings["dual-ptq"]["params"].items())
                     and all(assets[k] == current["fingerprint"]["assets"][k] for k in ("model", "config", "labels")),
                     "paired COCO deployment")
            observed, binding = _read(current, pair, True)
            result = attribute(pair, reference, observed)
            _check(current, result["observed"])
            _require(result["reference_tp_on_covered"] + result["reference_tp_on_missing"]
                     == 2 * point["true_positives"], "exhaustive split of reference detections")
            trials.append(binding | result)
        groups.append({"model": model, "model_sha256": assets["model"], "dense": meta | point, "dual": trials})
    return {"version": 1, "confidence": .25, "iou": .5, "class": "person", "frames_per_input": total,
            "annotated_per_input": len(single.frames), "single_truth_sha256": single.sha256,
            "paired_truth_sha256": pair.sha256, "source_sha256": single.source_sha256[0],
            "manifest_sha256": single.replay_sha256[0][0], "jpeg_sequence_sha256": single.replay_sha256[0][1],
            "models": groups}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", required=True, help="dense-coco batch ID")
    parser.add_argument("--dual", required=True, help="dual-ptq batch ID (two repetitions)")
    parser.add_argument("--single-truth", type=Path, required=True)
    parser.add_argument("--dual-truth", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = coverage(args.dense, args.dual, load_truth(args.single_truth), load_truth(args.dual_truth), args.runs)
        text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
