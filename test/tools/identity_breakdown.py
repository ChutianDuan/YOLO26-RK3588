"""Count each labeled pedestrian once per camera, independently of how many link tests use it."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from edgevision.experiment_reports import report, verified_links
from edgevision.measurements import parse_object, read_object
from edgevision.models import sha256_file
from edgevision.scenarios import RUNS

STAGES = ("no_frame", "no_box", "no_local_id", "no_global_id", "assignment_conflict", "matched")


def breakdown(truth: dict, links: list[dict], content: list[int]) -> dict:
    """Group by projected GT size, never by the prediction (which may be missing)."""
    if not truth.get("provenance", {}).get("same_source") or len(truth["sources"]) != 2:
        raise ValueError("expected annotations from test.tools.paired_bdd")
    size = {(s["width"], s["height"]) for s in truth["sources"]}
    if len(size) != 1 or len(content) != 4 or any(type(k) is not int or k < 0 for k in content):
        raise ValueError("need one source geometry and the replay content rectangle")
    width, height = size.pop()
    x, y, w, h = content
    if min(width, height, w, h) <= 0 or x + w > 800 or y + h > 600:
        raise ValueError("invalid source geometry")
    objects = {}
    for frame in truth["frames"]:
        for obj in frame["objects"]:
            if obj.get("ignore"):
                continue
            key = frame["camera_id"], frame["source_sequence"], obj["id"]
            if key in objects or obj["class_id"] != 0 or type(obj["occluded"]) is not bool:
                raise ValueError("invalid person annotation")
            objects[key] = obj

    by_size, all_counts = defaultdict(Counter), Counter()
    # Each same-time link covers two labels. Ignore intersections and temporal
    # checks, which can refer to exactly the same labels many more times.
    for expected, actual in zip(truth["links"], links, strict=True):
        if expected["group"] not in ("clear-same", "occluded-same"):
            continue
        if (expected["group"] != actual["group"] or expected["a"][1:] != expected["b"][1:]
                or not actual["expect_same"]):
            raise ValueError("wrong link group or identity")
        for i, side in enumerate(("a", "b")):
            endpoint = expected[side]
            if endpoint[:2] != actual[side] or endpoint[0] != i:
                raise ValueError("wrong link endpoint")
            obj = objects.pop(tuple(endpoint))
            if obj["occluded"] != (actual["group"] == "occluded-same"):
                raise ValueError("wrong occlusion label")
            left, top, right, bottom = obj["bbox"]
            bw, bh = (right-left)*w/width, (bottom-top)*h/height
            if not all(math.isfinite(v) and v > 0 for v in (bw, bh)):
                raise ValueError("invalid labeled size")
            size_band = "below_16x32" if bw < 16 or bh < 32 else "at_least_16x32"
            label = size_band + ("_occluded" if obj["occluded"] else "_clear")
            reason = actual.get("missing_" + side, "matched")
            if reason not in STAGES or (actual.get("gid_" + side) is not None) != (reason == "matched"):
                raise ValueError("invalid endpoint status")
            by_size[label][reason] += 1
            all_counts[reason] += 1
    if objects or not all_counts:
        raise ValueError("incomplete annotation coverage")
    return {label: {"count": sum(counts.values()), **{k: counts[k] for k in STAGES}}
            for label, counts in [("all", all_counts), *sorted(by_size.items())]}


def summarize(run_id: str, runs: Path, truth: Path) -> dict:
    run = report(run_id, runs)
    digest = sha256_file(truth)
    score, = [q for q in run["quality"] if q["options"]["mode"] == "global"
              and q["options"]["truth_sha256"] == digest and q["options"]["confidence"] == .25
              and q["options"]["iou"] == .5 and not q["options"]["stretch"]]
    links = verified_links(run, score["file"])
    if sha256_file(Path(run["output"]) / "events.jsonl") != score["prediction_sha256"]:
        raise ValueError("event log changed after scoring")
    data = read_object(truth, limit=64 << 20)
    if sha256_file(truth) != digest:
        raise ValueError("truth changed during review")
    manifest = Path(run["inputs"][0])
    with manifest.open("rb") as stream:
        header = parse_object(stream.readline(65536), "MJPEG header")
    manifest_sha = sha256_file(manifest)
    if (not all(s["manifest_sha256"] == manifest_sha for s in data["sources"])
            or header["resize"] != "letterbox_800x600"):
        raise ValueError("unexpected manifest or preprocessing")
    counts = breakdown(data, links, header["content_xywh"])
    if (counts["all"]["count"] != score["metrics"]["ground_truth"]
            or counts["all"]["matched"] != score["metrics"]["true_positives"]):
        raise ValueError("per-label counts disagree with frame matches")
    return {"run_id": run_id, "truth_sha256": digest, "prediction_sha256": score["prediction_sha256"],
            "score": score["file"], "content_xywh": header["content_xywh"], "counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--truth", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.run_id, args.runs, args.truth), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, IndexError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
