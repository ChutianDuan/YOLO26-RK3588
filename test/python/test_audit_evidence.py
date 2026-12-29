"""Verify that a saved snapshot, projection and native data must all agree."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from edgevision import ROOT
from edgevision.quality import evaluate
from test.tools import validate_camera_live
from test.tools.audit_evidence import _compare, _native, audit
from test.tools.paths import DEFAULT_DATASET


class EvidenceAudit(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name).resolve()

    def test_replays_a_model_summary_and_rejects_changed_native_totals(self) -> None:
        # Reuse the first real prepared-RGB measurement. No board or models needed.
        with (ROOT / "handbook/results/ptq.csv").open(encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        row.update(planned_count="1", executed_count="1")
        source = self.runs / "test.csv"
        with source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, row.keys())
            writer.writeheader()
            writer.writerow(row)
        with self.assertRaisesRegex(ValueError, "批次记录"):
            audit([source], self.runs)
        batches = self.runs / "_batches"
        batches.mkdir()
        (batches / (row["batch"] + ".json")).write_text("{}")
        folder = self.runs / row["run_id"]
        (folder / "output").mkdir(parents=True)
        run = dict(run_id=row["run_id"], origin="native", kind="model-bench",
                   fingerprint=dict(assets={}), params=json.loads(row["params"]))
        (folder / "run.json").write_text(json.dumps(run))
        summary = dict(seconds=float(row["window_seconds"]), total_fps=float(row["model_fps"]),
                       cores=json.loads(row["cores"])["summary"], warmup_seconds=2)
        output = folder / "output/summary.json"
        output.write_text(json.dumps(summary))
        with patch("test.tools.audit_evidence._rows", return_value=[row]):
            self.assertEqual(audit([source], self.runs)["reanalyzed"], 1)
            output.write_text(json.dumps(summary | {"total_fps": 0}))
            with self.assertRaisesRegex(ValueError, "model_fps"):
                audit([source], self.runs)

    def test_old_reid_projection_only_accepts_known_extra_fields(self) -> None:
        with (ROOT / "handbook/results/reid-before.csv").open(encoding="utf-8") as stream:
            old = next(csv.DictReader(stream))
        channels = json.loads(old["channels"])
        channels[0]["osnet_invalid"] = 0
        self.assertEqual(_compare(old, old | {"channels": json.dumps(channels)}), {"osnet_invalid"})
        for key in ("osnet_invalid", "osnet_runs", "new_field"):
            original = old | {"channels": json.dumps(channels)}
            modified = [channels[0] | {key: -1}, channels[1]]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "channels"):
                _compare(original, old | {"channels": json.dumps(modified)})

    def test_bad_prediction_hash_stops_before_metric_parsing(self) -> None:
        key = "20261228-071712-dual-handoff-bd6e7c1a21"
        folder = self.runs / key
        (folder / "output").mkdir(parents=True)
        run = dict(run_id=key, origin="native", kind="dual-replay",
                   prediction_sha256={"events.jsonl": "0" * 64})
        (folder / "run.json").write_text(json.dumps(run))
        (folder / "output/events.jsonl").write_text("truncated")
        with self.assertRaisesRegex(ValueError, "预测日志"):
            _native({"run_id": key}, self.runs)


class TrackingConventions(unittest.TestCase):
    def test_same_predictions_with_native_and_reference_scoring(self) -> None:
        report = json.loads((ROOT / "handbook/results/tracking.json").read_text())
        events = (ROOT / "test/results/visiontrack_20261228/runs" / report["run_id"] / "output/events.jsonl")
        if not events.is_file() or not DEFAULT_DATASET.is_dir():
            self.skipTest("requires the local BDD evaluation package and the retained tracking run")
        current = evaluate(DEFAULT_DATASET, events, mode="tracking")
        self.assertEqual(current["input"]["sha256"], report["predictions_sha256"][1])
        self.assertEqual(current["truth_sha256"], report["truth_sha256"])

        def stretched_tracks():
            # Adapt only the coordinates and sequence field for the live
            # scorer. No JPEG encoding, inference or rewriting of the log.
            with events.open(encoding="utf-8") as stream:
                for frame in map(json.loads, stream):
                    if frame["type"] != "frame":
                        continue
                    self.assertEqual((frame["width"], frame["height"]), (1280, 720))
                    for track in frame["tracks"]:
                        scale = (800 / 1280, 600 / 720) * 2
                        track["bbox"] = [v * factor for v, factor in zip(track["bbox"], scale, strict=True)]
                    frame["sequence"] = frame["frame_index"]
                    yield frame

        with patch.object(validate_camera_live, "read", return_value=stretched_tracks()):
            reference = validate_camera_live.quality(events, DEFAULT_DATASET)
        self.assertEqual(reference["output_labeled_frames"], report["labeled_frames"])
        self.assertEqual(current["operating_point"], report["operating_point"][1])
        for field in ("ground_truth", "predictions", "false_positives", "false_negatives"):
            self.assertEqual(reference[field], current["operating_point"][field])
        self.assertEqual(reference["matches"], current["operating_point"]["true_positives"])
        self.assertEqual(reference["id_switches"], current["id_switches"])
        self.assertEqual(reference["localization_jitter"]["sample_count"], current["jitter_samples"])
        self.assertEqual(reference["miss_duration"]["max_frames"], current["longest_miss_labels"])
        self.assertEqual((current["fragments"], reference["fragments"]), (235, 297))
        self.assertEqual((current["idtp"], reference["idtp"]), (1484, 1464))
