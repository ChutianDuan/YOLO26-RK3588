"""Evaluate source-aligned YOLO26 results, local tracks and cross-camera identities."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import sys
from typing import Any

from .quality_io import Box, Key, Object, ReplayHashes, Truth, load_predictions, load_truth, replay_hashes

Identity = tuple[int, int, str]  # camera or -1 for global, class, ID


def _iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area - intersection)


def _counts(matches: int, predictions: int, labels: int) -> dict[str, Any]:
    return {"ground_truth": labels, "predictions": predictions, "true_positives": matches,
            "false_positives": predictions - matches, "false_negatives": labels - matches,
            "precision": matches / predictions if predictions else None,
            "recall": matches / labels if labels else None,
            "f1": 2 * matches / (predictions + labels) if predictions + labels else None}


def _ap101(flags: list[bool], total: int) -> float:
    # Precision envelope at recall 0, .01, ..., 1. Integer comparison avoids
    # rounding errors at exact recall boundaries.
    levels = [0.0] * 101
    tp = 0
    for rank, flag in enumerate(flags, 1):
        tp += flag
        recall_index = 100 * tp // total
        levels[recall_index] = max(levels[recall_index], tp / rank)
    for i in range(99, -1, -1):
        levels[i] = max(levels[i], levels[i + 1])
    return fmean(levels)


def _crowd_iou(obj: Object, ignored: list[Object]) -> float:
    return max((_iou(obj.box, item.box) for item in ignored if item.cls in (-1, obj.cls)), default=0.0)


def _detection(truth: Truth, preds: dict[Key, list[Object]], confidence: float,
               iou: float, ap: bool) -> dict[str, Any]:
    # Preserve stable source-frame and detector order for tied INT8 scores.
    # Compute overlaps once for the operating point and all ten AP thresholds.
    ranked = defaultdict(list)
    gt = Counter()
    for key in sorted(truth.frames):
        labels = truth.frames[key]
        gt.update(obj.cls for obj in labels)
        for obj in preds.get(key, []):
            if obj.score < confidence and (not ap or obj.score < .001):
                continue
            matches = [(_iou(obj.box, label.box), i) for i, label in enumerate(labels) if label.cls == obj.cls]
            matches.sort(key=lambda x: -x[0])
            ranked[obj.cls].append((obj.score, key, matches, _crowd_iou(obj, truth.ignored[key])))
    totals = Counter()
    per_class = {}
    for cls, name in truth.classes.items():
        candidates = sorted(ranked[cls], key=lambda item: -item[0])

        def classify(min_score: float, threshold: float) -> tuple[list[bool], int]:
            flags = []
            ignored = 0
            used = set()
            for score, key, matches, crowd in candidates:
                if score < min_score:
                    break
                match = next((index for overlap, index in matches
                              if overlap >= threshold and (key, index) not in used), None)
                if match is not None:
                    used.add((key, match))
                    flags.append(True)
                elif crowd >= threshold:
                    ignored += 1
                else:
                    flags.append(False)
            return flags, ignored

        flags, ignored = classify(confidence, iou)
        point = _counts(sum(flags), len(flags), gt[cls])
        totals.update(tp=sum(flags), predictions=len(flags), labels=gt[cls], ignored=ignored)
        aps = [_ap101(classify(.001, p / 100)[0], gt[cls]) for p in range(50, 100, 5)] if ap and gt[cls] else []
        per_class[name] = {"operating_point": point, "ignored": ignored,
                           "ap50": aps[0] if aps else None, "ap50_95": fmean(aps) if aps else None}
    included = [row for row in per_class.values() if row["ap50"] is not None]
    return {"operating_point": _counts(totals["tp"], totals["predictions"], totals["labels"]),
            "ignored": totals["ignored"], "per_class": per_class,
            "map50": fmean(r["ap50"] for r in included) if included else None,
            "map50_95": fmean(r["ap50_95"] for r in included) if included else None}


def _max_weight(matrix: list[list[int]]) -> int:
    """Rectangular Hungarian method from the project's BDD tracking evaluator."""
    if len(matrix) > len(matrix[0]):
        matrix = [list(row) for row in zip(*matrix)]
    rows, cols = len(matrix), len(matrix[0])
    u, v = [0] * (rows + 1), [0] * (cols + 1)
    assignment, previous = [0] * (cols + 1), [0] * (cols + 1)
    for row in range(1, rows + 1):
        assignment[0] = row
        column = 0
        minimum = [math.inf] * (cols + 1)
        used = set()
        while assignment[column]:
            used.add(column)
            current = assignment[column]
            delta = math.inf
            for j in range(1, cols + 1):
                if j in used:
                    continue
                cost = -matrix[current - 1][j - 1] - u[current] - v[j]
                if cost < minimum[j]:
                    minimum[j], previous[j] = cost, column
                if minimum[j] < delta:
                    delta, next_column = minimum[j], j
            for j in range(cols + 1):
                if j in used:
                    u[assignment[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            column = next_column
        while column:
            assignment[column] = assignment[previous[column]]
            column = previous[column]
    return sum(matrix[i - 1][j - 1] for j, i in enumerate(assignment) if j and i)


def _idtp(edges: Counter[tuple[Identity, Identity]]) -> int:
    # Unrelated trajectories cannot compete for the same assignment. Keep
    # memory proportional to the largest connected group, not all video IDs.
    left, right = defaultdict(set), defaultdict(set)
    for a, b in edges:
        left[a].add(b)
        right[b].add(a)
    remaining = set(left)
    total = 0
    while remaining:
        todo = [remaining.pop()]
        rows, cols = set(), set()
        while todo:
            a = todo.pop()
            rows.add(a)
            for b in left[a] - cols:
                cols.add(b)
                children = right[b] & remaining
                remaining.difference_update(children)
                todo.extend(children)
        total += _max_weight([[edges[a, b] for b in cols] for a in rows])
    return total


def _cross_count(counts: dict[Any, Counter[int]]) -> int:
    """Number of unordered observation pairs from different cameras per ID."""
    total = 0
    for cameras in counts.values():
        n = sum(cameras.values())
        total += (n * n - sum(v * v for v in cameras.values())) // 2
    return total


def _identity_keys(items: list[Object], scope: int, key: Key) -> list[Identity]:
    if any(item.identity is None for item in items):
        raise ValueError(f"tracking requires labeled identities at {key}")
    ids = [(scope, obj.cls, str(obj.identity)) for obj in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate identity in one camera frame {key}")
    return ids


def _numeric_gid(identity: Identity | None) -> int | None:
    """Expose only canonical nonnegative IDs that remain exact in the browser."""
    if identity is None:
        return None
    value = identity[2]
    if len(value) > 16 or not value.isascii() or not value.isdecimal():
        return None
    gid = int(value)
    return gid if str(gid) == value and gid < 2**53 else None


def _tracking(truth: Truth, preds: dict[Key, list[Object]], confidence: float,
              iou: float, global_ids: bool) -> dict[str, Any]:
    gt_counts, pred_counts, matched_counts = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    matching = Counter()
    last_seen, last_id, last_offset = {}, {}, {}
    matched_in_run = set()
    miss_runs = Counter()
    ordinals = Counter()
    offsets, jitter, overlaps = [], [], []
    checked, missed = {}, {}
    frames_with_links = {(link[s][0], link[s][1]) for link in truth.links for s in ("a", "b")} if global_ids else set()
    n_gt = n_pred = skipped = ignored = switches = fragments = longest_miss = 0
    for key in sorted(truth.frames):
        camera = key[0]
        scope = -1 if global_ids else camera
        # Consecutive means adjacent *annotations*. Source steps may be 0,6,12,...,
        # and a missing output still occupies its labeled time on this timeline.
        ordinals[camera] += 1
        labels = truth.frames[key]
        gt_ids = _identity_keys(labels, scope, key)
        for gid in gt_ids:
            gt_counts[gid][camera] += 1
        n_gt += len(labels)
        predicted = []
        pairs = []
        # Diagnose missed link endpoints independently of IDF1 assignment. At
        # most one cause per endpoint, based on the furthest eligible stage.
        eligible_stage = [0] * len(labels) if key in frames_with_links else []
        for item in preds.get(key, []):
            if item.score < confidence:
                continue
            if item.identity is None:
                skipped += 1
                if not eligible_stage:
                    continue
            eligible = [(overlap, i, len(predicted)) for i, label in enumerate(labels)
                        if label.cls == item.cls and (overlap := _iou(label.box, item.box)) >= iou]
            if eligible_stage:
                stage = 3 if item.identity is not None else 2 if item.has_local_id else 1
                for _, i, _ in eligible:
                    eligible_stage[i] = max(eligible_stage[i], stage)
            if item.identity is None:
                continue
            if not eligible and _crowd_iou(item, truth.ignored[key]) >= iou:
                ignored += 1
                continue
            predicted.append(item)
            pairs.extend(eligible)
        pred_ids = _identity_keys(predicted, scope, key)
        for pid in pred_ids:
            pred_counts[pid][camera] += 1
        n_pred += len(predicted)
        matched, used = {}, set()
        for overlap, i, j in sorted(pairs, key=lambda v: -v[0]):
            # IDF1 assigns entire trajectories based on all admissible matches.
            # Frame-level metrics follow the legacy descending-IoU greedy rule.
            matching[gt_ids[i], pred_ids[j]] += 1
            if i not in matched and j not in used:
                matched[i] = j
                used.add(j)
                overlaps.append(overlap)
                matched_counts[gt_ids[i], pred_ids[j]][camera] += 1
        for i, gid in enumerate(gt_ids):
            local = camera, gid
            adjacent = last_seen.get(local) == ordinals[camera] - 1
            last_seen[local] = ordinals[camera]
            if not adjacent:
                last_offset.pop(local, None)
                matched_in_run.discard(local)
                miss_runs[local] = 0
            if i not in matched:
                if eligible_stage:
                    reasons = ("no_box", "no_local_id", "no_global_id", "assignment_conflict")
                    missed[key, gid[1], gid[2]] = reasons[eligible_stage[i]] if key in preds else "no_frame"
                miss_runs[local] += 1
                longest_miss = max(longest_miss, miss_runs[local])
                last_offset.pop(local, None)
                continue
            j = matched[i]
            pid = pred_ids[j]
            if key in frames_with_links:
                checked[key, gid[1], gid[2]] = pid
            if local in last_id:
                if last_id[local] != pid:
                    switches += 1
                if local in matched_in_run and miss_runs[local]:
                    fragments += 1
            matched_in_run.add(local)
            a, b = labels[i].box, predicted[j].box
            offset = ((b[0] + b[2] - a[0] - a[2]) / 2, (b[1] + b[3] - a[1] - a[3]) / 2)
            offsets.append(math.hypot(*offset))
            if local in last_offset and last_id[local] == pid:
                jitter.append(math.dist(offset, last_offset[local]))
            last_id[local], last_offset[local], miss_runs[local] = pid, offset, 0
    op = _counts(len(overlaps), n_pred, n_gt)
    id_counts = _counts(_idtp(matching), n_pred, n_gt)
    result = {
        "operating_point": op, "ignored": ignored, "unassigned": skipped,
        "idtp": id_counts["true_positives"], "idfp": id_counts["false_positives"],
        "idfn": id_counts["false_negatives"], "idf1": id_counts["f1"],
        "id_switches": switches, "fragments": fragments, "longest_miss_labels": longest_miss,
        "mota": 1 - (op["false_negatives"] + op["false_positives"] + switches) / n_gt if n_gt else None,
        "mean_matched_iou": fmean(overlaps) if overlaps else None,
        "mean_center_error_px": fmean(offsets) if offsets else None,
        "jitter_samples": len(jitter), "mean_jitter_px": fmean(jitter) if jitter else None,
    }
    if global_ids:
        result["cross_camera_pairs"] = _counts(
            _cross_count(matched_counts), _cross_count(pred_counts), _cross_count(gt_counts))
        links, groups = [], {}
        missing_endpoints = Counter()
        for link in truth.links:
            a, b = link["a"], link["b"]
            left = checked.get(((a[0], a[1]), link["class_id"], str(a[2])))
            right = checked.get(((b[0], b[1]), link["class_id"], str(b[2])))
            same = str(a[2]) == str(b[2])
            status = "missing" if left is None or right is None else ("correct" if (left == right) == same else "wrong")
            group = link.get("group", "ungrouped")
            groups.setdefault(group, {"correct": 0, "wrong": 0, "missing": 0})[status] += 1
            record = {"a": a[:2], "b": b[:2], "group": group, "expect_same": same, "status": status,
                      "gid_a": _numeric_gid(left), "gid_b": _numeric_gid(right)}
            for side, endpoint, identity in (("a", a, left), ("b", b, right)):
                if identity is None:
                    reason = missed[(endpoint[0], endpoint[1]), link["class_id"], str(endpoint[2])]
                    record["missing_" + side] = reason
                    missing_endpoints[reason] += 1
            links.append(record)
        if missing_endpoints:
            result["missing_endpoints"] = dict(missing_endpoints)
        result["links"] = links
        result["link_groups"] = groups
    return result


def evaluate(truth: Path, predictions: Path, *, mode: str = "detection", confidence: float = .25,
             iou: float = .5, candidate_floor: float | None = None, allow_missing: bool = False,
             stretch: bool = False, channel: int | None = None,
             source_hashes: dict[int, str] | None = None,
             replay: dict[int, ReplayHashes] | None = None,
             manifests: list[Path] | None = None) -> dict[str, Any]:
    """Return a single reproducible report. AP requires a declared low candidate threshold."""
    if mode not in {"detection", "tracking", "global"} or not 0 <= confidence <= 1 or not 0 < iou <= 1:
        raise ValueError("invalid mode, confidence or IoU")
    if candidate_floor is not None and (mode != "detection" or not 0 <= candidate_floor <= min(.001, confidence)):
        raise ValueError("AP requires detection mode and 0 <= candidate floor <= min(confidence, 0.001)")
    data = load_truth(truth)
    if manifests is not None:
        if replay is not None or not data.replay_sha256 or len(manifests) != len(data.replay_sha256):
            raise ValueError("provide one --manifest for each replay-bound camera in camera ID order")
        replay = {i: replay_hashes(path) for i, path in zip(sorted(data.replay_sha256), manifests)}
    if channel is not None:
        if len(data.sizes) != 1 or channel < 0 or data.replay_sha256:
            raise ValueError("--channel requires a single labeled camera and nonnegative channel")
        data.sizes = {channel: next(iter(data.sizes.values()))}
        if data.source_sha256:
            data.source_sha256 = {channel: next(iter(data.source_sha256.values()))}
        data.frames = {(channel, k[1]): value for k, value in data.frames.items()}
        data.ignored = {(channel, k[1]): value for k, value in data.ignored.items()}
    if mode == "global" and (len({key[0] for key in data.frames}) < 2 or data.classes != {0: "person"}):
        raise ValueError("global mode requires person-only labels (class_id=0) for multiple cameras")
    outputs, source = load_predictions(predictions, data, mode, stretch=stretch, allow_missing=allow_missing,
                                       source_hashes=source_hashes, replay=replay)
    required = confidence if candidate_floor is None else candidate_floor
    if source["source_floor_max"] is not None and source["source_floor_max"] > required + 1e-7:
        raise ValueError("logged confidence threshold exceeds requested evaluation floor")
    if mode == "detection":
        scores = _detection(data, outputs, confidence, iou, candidate_floor is not None)
    else:
        scores = _tracking(data, outputs, confidence, iou, mode == "global")
    return {"schema_version": 1, "mode": mode, "dataset": data.name, "truth_sha256": data.sha256,
            "confidence": confidence, "iou": iou, "candidate_floor": candidate_floor, "channel": channel,
            "ap_score_floor": .001 if candidate_floor is not None else None,
            "allow_missing": allow_missing, "input": source, **scores}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True).add_parser("evaluate")
    cmd.add_argument("--truth", required=True, type=Path, help="GT JSON or a BDD100K evaluation package")
    cmd.add_argument("--predictions", required=True, type=Path, help="native JSONL output")
    cmd.add_argument("--manifest", action="append", type=Path, help="replay manifest, repeat in camera ID order")
    cmd.add_argument("--mode", choices=["detection", "tracking", "global"], default="detection")
    cmd.add_argument("--confidence", type=float, default=.25)
    cmd.add_argument("--iou", type=float, default=.5)
    cmd.add_argument("--candidate-floor", type=float, help="declare recorded score floor <=0.001 to compute AP")
    cmd.add_argument("--allow-missing", action="store_true", help="score missing annotated frames as empty")
    cmd.add_argument("--stretch", action="store_true", help="explicitly invert full-field resize to GT dimensions")
    cmd.add_argument("--channel", type=int, help="align a single-camera GT to one multi-video channel")
    cmd.add_argument("--output", type=Path, help="new JSON file (defaults to stdout)")
    args = parser.parse_args(argv)
    try:
        result = evaluate(args.truth, args.predictions, mode=args.mode, confidence=args.confidence, iou=args.iou,
                          candidate_floor=args.candidate_floor, allow_missing=args.allow_missing, stretch=args.stretch,
                          channel=args.channel, manifests=args.manifest)
        report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(report + "\n")
        else:
            print(report)
        return 0
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
        print(f"quality: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
