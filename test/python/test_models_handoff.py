"""Small identity and provenance contracts. No camera, decoder or inference runs here."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from edgevision import experiments, quality
from edgevision.models import sha256_file
from test.tools import handoff


class Handoff(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = []
        expected = {}
        sources, detections = [], []
        for camera, (name, frames) in enumerate((("a", [(35, "person.jpg")]),
                                                 ("b", [(104, "person.jpg"), (179, "other.jpg")]))):
            folder = self.root / name
            folder.mkdir()
            path = folder / "manifest.jsonl"
            self.paths.append(path)
            meta = {"type": "mjpeg_fixture", "width": 800, "height": 600}
            sources.append(meta | {"source": "paced_replay"})
            rows = [meta]
            for frame, filename in frames:
                asset = folder / filename
                # Only the content fingerprint is tested, never decode these bytes.
                asset.write_bytes(b"\xff\xd8" + bytes([frame]) + b"\xff\xd9")
                expected[f"{name}/{filename}"] = sha256_file(asset)
                rows.append({"sequence": frame, "timestamp_ms": frame * 20, "file": filename})
                identity, box = handoff.ANNOTATIONS[f"{name}/{filename}"]
                item = {"det_id": 0, "local_id": frame, "class_id": 0, "score": .8, "det_xyxy": box,
                        "global_id": (None if camera else 17) if identity == "A" else 29}
                timing = {"camera_id": camera, "frame_id": frame + 1, "source_sequence": frame}
                detections.append({"type": "detection", **timing, "detections": [item]})
                if item["global_id"] is None:
                    association = {"type": "association", **timing, **item, "global_id": 17}
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            expected[f"{name}/manifest.jsonl"] = sha256_file(path)
        with patch.object(handoff, "FILES", expected):
            handoff.prepare(self.root, self.root / "labels")
        self.truth = self.root / "labels/truth.json"
        self.predictions = self.root / "events.jsonl"
        self.events = [{"type": "meta", "coordinates": "original_xyxy", "sources": sources},
                       *detections, association]
        self.save_events()

    def save_events(self) -> None:
        self.predictions.write_text("".join(json.dumps(row) + "\n" for row in self.events))

    def command(self, paths: list[Path], name: str) -> tuple[int, str]:
        argv = ["evaluate", "--truth", str(self.truth), "--predictions", str(self.predictions),
                "--mode", "global", "--output", str(self.root / name)]
        for path in paths:
            argv.extend(["--manifest", str(path)])
        error = StringIO()
        with redirect_stderr(error):
            status = quality.main(argv)
        return status, error.getvalue()

    def test_checked_manifest_order_and_positive_negative_links(self) -> None:
        self.assertEqual(self.command(self.paths, "good.json"), (0, ""))
        result = json.loads((self.root / "good.json").read_text())
        self.assertEqual([(link["expect_same"], link["status"]) for link in result["links"]],
                         [(True, "correct"), (False, "correct")])
        self.assertEqual(result["input"]["associations_joined"], 1)
        for camera, binding in result["input"]["source_binding"].items():
            self.assertTrue(binding["verified"])
            self.assertEqual(binding["manifest_evidence"], "provided")
            self.assertEqual(binding["manifest_sha256"], sha256_file(self.paths[int(camera)]))
        self.events[3]["detections"][0]["global_id"] = 17
        self.save_events()
        self.assertEqual(self.command(self.paths, "merged.json"), (0, ""))
        merged = json.loads((self.root / "merged.json").read_text())
        self.assertEqual(merged["links"][1]["status"], "wrong")
        self.assertEqual(merged["cross_camera_pairs"]["false_positives"], 1)
        for paths in ([], self.paths[:1], self.paths[::-1]):
            with self.subTest(paths=paths):
                self.assertEqual(self.command(paths, "invalid.json")[0], 2)
        (self.root / "a/person.jpg").write_bytes(b"\xff\xd8changed\xff\xd9")
        self.assertIn("JPEG sequence SHA-256", self.command(self.paths, "invalid.json")[1])
        self.assertFalse((self.root / "invalid.json").exists())

    def test_experiment_requires_recorded_fingerprints_and_prediction_digest(self) -> None:
        directory = self.root / "tracked"
        (directory / "output").mkdir(parents=True)
        self.predictions.rename(directory / "output/events.jsonl")
        source = json.loads(self.truth.read_text())["sources"]
        inputs = [{"sha256": row["manifest_sha256"], "jpeg_sequence_sha256": row["jpeg_sequence_sha256"]}
                  for row in source]
        record = {"run_id": "tracked", "kind": "dual-replay", "status": "completed", "params": {},
                  "origin": "native", "fingerprint": {"inputs": inputs}}
        file = directory / "run.json"
        file.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "missing replay evidence"):
            experiments.evaluate_run("tracked", self.truth, self.root, mode="global")
        record["prediction_sha256"] = {"events.jsonl": sha256_file(directory / "output/events.jsonl")}
        file.write_text(json.dumps(record | {"fingerprint": {"inputs": inputs[::-1]}}))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            experiments.evaluate_run("tracked", self.truth, self.root, mode="global")
        file.write_text(json.dumps(record))
        result = experiments.evaluate_run("tracked", self.truth, self.root, mode="global")
        self.assertTrue(result["input"]["prediction_verified"])
        self.assertEqual(result["input"]["source_binding"]["1"]["manifest_evidence"], "experiment")

    def test_legacy_unbound_labels_remain_readable_but_partial_binding_is_rejected(self) -> None:
        labels = json.loads(self.truth.read_text())
        del labels["sources"][0]["manifest_sha256"]
        self.truth.write_text(json.dumps(labels))
        self.assertEqual(self.command(self.paths, "partial.json")[0], 2)
        for source in labels["sources"]:
            source.pop("manifest_sha256", None)
            source.pop("jpeg_sequence_sha256")
        self.truth.write_text(json.dumps(labels))
        self.assertEqual(self.command([], "legacy.json"), (0, ""))
        bindings = json.loads((self.root / "legacy.json").read_text())["input"]["source_binding"]
        self.assertTrue(all(not source["verified"] for source in bindings.values()))
