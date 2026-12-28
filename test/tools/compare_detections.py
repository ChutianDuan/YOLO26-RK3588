"""Compare a frozen all-frame JSONL and a new native file run, including scored inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from edgevision.experiment_reports import score_name
from edgevision.measurements import read_object, rows
from edgevision.models import sha256_file


def _tracking_contract(old_log: Path, record: dict, files: tuple[Path, Path],
                       scores: tuple[dict, dict]) -> dict:
    prior = read_object(old_log.parent.parent / "run.json")
    # LK was implicit in the original tracking path. Compare the effective
    # switch as well as the original YAML, model and content fingerprints.
    old_params = {"video_flow": True, **prior["params"]}
    new_params = {"video_flow": True, **record["params"]}
    if (old_log.name != "events.jsonl" or old_log.parent.name != "output"
            or old_log.parent.parent.name != prior["run_id"] or prior["status"] != "completed"
            or prior["kind"] != "video" or prior["run_id"] == record["run_id"]
            or old_params != new_params or not record["params"]["video_tracking"]
            or record["params"]["video_model_async"] or record["params"]["detect_fps"]):
        raise ValueError("expected two distinct synchronous all-frame tracking runs with identical settings")

    def inputs(run: dict) -> tuple:
        fp = run["fingerprint"]
        return fp["inputs"], {key: v for key, v in fp["assets"].items() if key != "binary"}

    if inputs(prior) != inputs(record):
        raise ValueError("tracking inputs, model or configuration changed")
    for run, path, score in zip((prior, record), files, scores):
        if (run["run_id"] != score["experiment_run_id"] or path.name != score_name(score)
                or run["prediction_sha256"]["events.jsonl"] != score["input"]["sha256"]
                or not score["input"]["prediction_verified"] or score["input"]["stretch"]
                or score["input"]["source_binding"]["0"]["source_sha256"] != run["fingerprint"]["inputs"][0]["sha256"]
                or not score["input"]["source_binding"]["0"]["verified"]):
            raise ValueError("tracking score is not bound to this run and annotated input")
    return {"previous_run_id": prior["run_id"], "parameters": new_params,
            "previous_binary_sha256": prior["fingerprint"]["assets"]["binary"]}


def _detection_contract(run: Path, record: dict, score: dict, old: dict, new: dict) -> dict:
    """Seal the current operating point without inferring fields absent in the legacy log."""
    settings = record["params"]
    assets = record["fingerprint"]["assets"]
    source = score["input"]
    binding = source["source_binding"]["0"]
    evidence = run / "quality" / score_name(score)
    if (not record.get("post_run_verified") or not source["prediction_verified"] or source["stretch"]
            or not binding["verified"] or binding["source_sha256"] != record["fingerprint"]["inputs"][0]["sha256"]
            or evidence.is_symlink() or evidence.parent.is_symlink() or read_object(evidence) != score):
        raise ValueError("detection score is not bound to this run and annotated input")
    if (new["use_letterbox"] != settings["use_letterbox"] or new["video_model_async"]
            or new["video_tracking"] or settings["detect_fps"] or settings["video_tracking"]
            or settings["video_model_async"] or abs(new["conf_threshold"] - settings["conf_threshold"]) > 1e-7
            or Path(new["model_path"]).stem != settings["model"]
            or Path(old.get("model_path", new["model_path"])).stem != settings["model"]):
        raise ValueError("unexpected detection preprocessing, model or inference settings")
    contract = {k: new[k] for k in ("preprocess", "input_width", "input_height", "num_classes", "output_interface",
                                   "use_letterbox", "conf_threshold", "class_conf_thresholds")}
    contract.update(config_sha256=assets["config"], labels_sha256=assets["labels"])
    categories = {name: {"ground_truth": row["operating_point"]["ground_truth"],
                         "ap50": row["ap50"], "ap50_95": row["ap50_95"]}
                  for name, row in score["per_class"].items()}
    return {"detection_inputs": contract, "per_class": categories}


def _check_summaries(old: dict, new: dict, count: int, source: str) -> None:
    """Older logs omitted parts of the contract. Reject contradictions wherever fields exist."""
    for row in (old, new):
        if (not count or row["frame_count"] != count or row.get("inference_count", count) != count
                or row.get("advertised_frames") not in (None, count)
                or row.get("status", "completed") != "completed" or row.get("stop_reason", "eof") != "eof"
                or row.get("video_sha256", source) != source):
            raise ValueError("incorrect frame count, source or incomplete summary")
    for key in ("preprocess", "use_letterbox", "input_width", "input_height", "num_classes",
                "output_interface", "labels", "class_conf_thresholds"):
        if key in old and key in new and old[key] != new[key]:
            raise ValueError(f"mismatched detector setting: {key}")
    # Native thresholds use float32; archived configurations may retain decimal text precision.
    if ("conf_threshold" in old and "conf_threshold" in new
            and abs(old["conf_threshold"] - new["conf_threshold"]) > 1e-7):
        raise ValueError("mismatched detector setting: conf_threshold")


def compare(old_log: Path, old_score: Path, run: Path, score: Path) -> dict:
    before, after = read_object(old_score), read_object(score)
    record = read_object(run / "run.json")
    if (record["kind"] != "video" or record["status"] != "completed" or record["run_id"] != run.name
            or after["experiment_run_id"] != run.name or after["mode"] not in {"detection", "tracking"}):
        raise ValueError("expected a completed file run and corresponding score")
    settings = ("schema_version", "mode", "channel", "truth_sha256", "candidate_floor", "ap_score_floor",
                "confidence", "iou", "allow_missing")
    if any(before[k] != after[k] for k in settings):
        raise ValueError("different evaluation settings")
    # The compact comparison carries the candidate threshold. Version 1 fixes
    # the AP cutoff independently, even if the native detector keeps lower scores.
    cutoff = .001 if after["candidate_floor"] is not None else None
    if after["schema_version"] != 1 or after["ap_score_floor"] != cutoff:
        raise ValueError("unexpected evaluation schema or AP cutoff")
    source = record["fingerprint"]["inputs"][0]["sha256"]
    for result in (before, after):
        inputs = result["input"]
        if (inputs["missing_scored_as_empty"] or inputs.get("stretch", False)
                or inputs["labeled_frames"] != after["input"]["labeled_frames"]):
            raise ValueError("incomplete or differently mapped labeled input")
        binding = inputs.get("source_binding", {}).get("0", {})
        if any(binding.get(key) not in (None, source) for key in ("annotation_sha256", "source_sha256")):
            raise ValueError("source digest differs from annotation or score")
    new_log = run / "output/events.jsonl"
    if old_log.samefile(new_log) or old_score.samefile(score) or before.get("experiment_run_id") == run.name:
        raise ValueError("expected distinct predictions and scores")
    hashes = [sha256_file(path) for path in (old_log, new_log)]
    if (hashes != [before["input"]["sha256"], after["input"]["sha256"]]
            or hashes[1] != record["prediction_sha256"]["events.jsonl"]):
        raise ValueError("the predictions used for scoring have changed")
    tracking = after["mode"] == "tracking"
    extra = _tracking_contract(old_log, record, (old_score, score), (before, after)) if tracking else {}
    keys = ("operating_point", "idf1", "mota", "id_switches", "fragments", "longest_miss_labels",
            "mean_matched_iou", "mean_jitter_px") if tracking else ("map50", "map50_95", "operating_point")
    count = changed = track_changes = 0
    first_track = None
    totals = [0, 0]
    first = None
    done = False
    for old, new in zip(rows(old_log), rows(new_log), strict=True):
        if done or old["type"] != new["type"]:
            raise ValueError("unaligned prediction streams")
        if old["type"] == "summary":
            _check_summaries(old, new, count, source)
            if tracking and any(not r["video_tracking"] or r.get("video_flow", True) != extra["parameters"]["video_flow"]
                                or r["video_model_async"] for r in (old, new)):
                raise ValueError("native tracker settings disagree with experiment parameters")
            if not tracking:
                extra = _detection_contract(run, record, after, old, new)
            done = True
            continue
        if old["type"] != "frame" or any(r["frame_index"] != count or not r["is_detection_frame"]
                                         for r in (old, new)):
            raise ValueError("this comparison requires inference on every frame")
        if (old["width"], old["height"]) != (new["width"], new["height"]):
            raise ValueError("input resolution changed")
        for i, item in enumerate((old, new)):
            totals[i] += len(item["detections"])
        if tracking and old["tracks"] != new["tracks"]:
            if first_track is None:
                first_track = count
            track_changes += 1
        if old["detections"] != new["detections"]:
            if first is None:
                first = count
            changed += 1
        count += 1
    if not done:
        raise ValueError("missing final summary")
    if tracking:
        extra.update(changed_track_arrays=track_changes, first_track_difference=first_track)
    elif not changed and any(before[k] != after[k] for k in keys):
        raise ValueError("identical detections produced different accuracy scores")
    return {
        "model": record["params"]["model"], "run_id": run.name, "frames": count, "candidate_counts": totals,
        "changed_detection_arrays": changed, "first_difference": first,
        "predictions_sha256": hashes, "truth_sha256": after["truth_sha256"],
        "source_sha256": source,
        "model_sha256": record["fingerprint"]["assets"]["model"],
        "binary_sha256": record["fingerprint"]["assets"]["binary"],
        "labeled_frames": after["input"]["labeled_frames"], "candidate_floor": after["candidate_floor"],
        "confidence": after["confidence"], "iou": after["iou"],
        **extra, **{k: [before[k], after[k]] for k in keys},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old_log", "old_score", "run", "new_score"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.old_log, args.old_score, args.run, args.new_score)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(bool(result["changed_detection_arrays"]))


if __name__ == "__main__":
    raise SystemExit(main())
