"""Exercise the archived/current score contract on one labeled frame, with no native runner."""
import json
from pathlib import Path
import tempfile
import unittest

from edgevision.experiment_reports import score_name
from edgevision.quality import evaluate
from test.tools.compare_detections import compare


class DetectionComparison(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.run = root / "current"
        (self.run / "output").mkdir(parents=True)
        (self.run / "quality").mkdir()
        self.old = root / "legacy.jsonl"
        self.before = root / "legacy.json"
        self.truth = root / "truth.json"
        source = "a" * 64
        box = {"class_id": 0, "bbox": [1, 2, 11, 12]}
        truth = {"schema_version": 1, "classes": {"0": "person"}, "name": "unit",
                 "sources": [{"camera_id": 0, "width": 40, "height": 40, "source_sha256": source}],
                 "frames": [{"camera_id": 0, "source_sequence": 0, "objects": [box | {"id": "A"}]}]}
        self.truth.write_text(json.dumps(truth))
        self.frame = {"type": "frame", "frame_index": 0, "width": 40, "height": 40,
                      "is_detection_frame": True, "detections": [box | {"score": .8}]}
        self.summary = {"type": "summary", "frame_count": 1, "preprocess": "rga", "model_path": "unit.rknn"}
        current = self.summary | {
            "video_tracking": False, "video_model_async": False, "inference_count": 1,
            "use_letterbox": True, "input_width": 800, "input_height": 608, "num_classes": 1,
            "output_interface": "split", "conf_threshold": 0.0010000000474974513, "class_conf_thresholds": []}
        events = self.run / "output/events.jsonl"
        self._log(events, self.frame, current)
        result = evaluate(self.truth, events, candidate_floor=.001, source_hashes={0: source})
        result["input"]["prediction_verified"] = True
        result["experiment_run_id"] = self.run.name
        self.score = self.run / "quality" / score_name(result)
        self.score.write_text(json.dumps(result))
        assets = {k: "b" * 64 for k in ("binary", "config", "labels", "model")}
        metadata = {"kind": "video", "status": "completed", "run_id": self.run.name, "post_run_verified": True,
                    "fingerprint": {"assets": assets, "inputs": [{"sha256": source}]},
                    "prediction_sha256": {"events.jsonl": result["input"]["sha256"]},
                    "params": {"model": "unit", "detect_fps": 0, "video_tracking": False,
                               "video_model_async": False, "use_letterbox": True, "conf_threshold": .001}}
        (self.run / "run.json").write_text(json.dumps(metadata))

    @staticmethod
    def _log(path: Path, frame: dict, summary: dict) -> None:
        path.write_text(json.dumps(frame) + "\n" + json.dumps(summary) + "\n")

    def _legacy(self, frame: dict | None = None, **settings: object) -> dict:
        self._log(self.old, frame or self.frame, self.summary | settings)
        result = evaluate(self.truth, self.old, candidate_floor=.001)
        self.before.write_text(json.dumps(result))
        return result

    def test_legacy_metadata_can_be_absent_but_cannot_contradict_the_run(self) -> None:
        self._legacy(video_tracking=True, conf_threshold=.001)
        self.assertEqual(compare(self.old, self.before, self.run, self.score)["changed_detection_arrays"], 0)
        for key, value in (("use_letterbox", False), ("input_width", 640), ("output_interface", "e2e"),
                           ("conf_threshold", .0005), ("inference_count", 0)):
            self._legacy(**{key: value})
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare(self.old, self.before, self.run, self.score)

    def test_preserve_real_differences_but_refuse_self_comparison(self) -> None:
        self._legacy(self.frame | {"detections": []})
        result = compare(self.old, self.before, self.run, self.score)
        self.assertEqual((result["changed_detection_arrays"], result["first_difference"]), (1, 0))
        with self.assertRaisesRegex(ValueError, "distinct"):
            compare(self.run / "output/events.jsonl", self.score, self.run, self.score)

    def test_named_score_must_match_the_run_copy(self) -> None:
        self._legacy()
        copy = self.run / "score-copy.json"
        copy.write_bytes(self.score.read_bytes())
        self.score.write_text("{}")
        with self.assertRaisesRegex(ValueError, "bound"):
            compare(self.old, self.before, self.run, copy)

    def test_legacy_score_belongs_to_the_same_frames_and_source(self) -> None:
        for key, value in (("stretch", True), ("labeled_frames", 2),
                           ("source_binding", {"0": {"source_sha256": "c" * 64}})):
            result = self._legacy()
            result["input"][key] = value
            self.before.write_text(json.dumps(result))
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare(self.old, self.before, self.run, self.score)
        result = self._legacy()
        result["map50"] = 0
        self.before.write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, "different accuracy"):
            compare(self.old, self.before, self.run, self.score)
