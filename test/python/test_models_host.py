"""Host-side contract tests. Never import the training or conversion SDKs here."""
from argparse import Namespace
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from edgevision.models import sha256_file
from model_lab.__main__ import main
from model_lab.common import images, profile, sample_info
from model_lab.convert import plan
from model_lab.train import Crop, _queries, _resolve_yolo_sources, _yolo, read_crops, retrieval


class HostTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("one", "two", "three", "four", "five"):
            (self.root / name).write_bytes(name.encode())
        self.crops = self.root / "crops.jsonl"
        self.rows = [{"identity": identity, "image": path, "split": split, "camera_id": camera}
                     for identity, path, split, camera in [
                         ("A", "one", "train", 1), ("B", "two", "train", 2),
                         ("C", "three", "query", 0), ("C", "four", "gallery", 1),
                         ("D", "five", "gallery", 2)]]

    def test_registry_profiles(self) -> None:
        self.assertEqual(profile("traffic")["outputs"]["boxes"], [1, 4, 9975])
        self.assertEqual(profile("coco")["classes"][0], "person")
        self.assertEqual(profile("osnet")["outputs"]["embedding"], [1, 512])
        with self.assertRaises(ValueError):
            profile("coco_e2e")  # existing board export only

    def test_yolo_split_paths_are_local_nonempty_and_distinct(self) -> None:
        manifest = self.root / "data.yaml"
        inputs = self.root / "dataset"
        train, val = inputs / "images/train", inputs / "images/val"
        train.mkdir(parents=True)
        val.mkdir()
        (inputs / "by-link").symlink_to(train, target_is_directory=True)
        (inputs / "same-list").hardlink_to(self.root / "one")
        raw = {"path": "./dataset", "train": "images/train", "validation": ["images/val", "../one"]}
        valid = _resolve_yolo_sources(raw, manifest)
        self.assertIn("validation", raw)
        self.assertNotIn("validation", valid)
        self.assertEqual(valid["path"], str(inputs))
        self.assertEqual(valid["train"], str(train))
        self.assertEqual(valid["val"], [str(val), str(self.root / "one")])
        self.assertEqual(_resolve_yolo_sources({"train": "one", "val": "two"}, manifest)["path"],
                         str(self.root))
        for alias in ("images/train", "images/train/", "./images/val/../train", str(train), "by-link"):
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "duplicate YOLO"):
                _resolve_yolo_sources(raw | {"validation": ["images/val", alias]}, manifest)
        with self.assertRaisesRegex(ValueError, "duplicate YOLO"):
            _resolve_yolo_sources(raw | {"train": "same-list"}, manifest)
        with self.assertRaisesRegex(ValueError, "duplicate YOLO"):
            _resolve_yolo_sources(raw | {"train": ["images/train", "by-link"]}, manifest)
        for change in ({"train": ""}, {"train": " "}, {"train": []}, {"train": False}, {"validation": None},
                       {"validation": ["images/val", ""]}, {"validation": "absent"}, {"path": " "},
                       {"validation": "https://example.invalid/split"}, {"val": "images/val"},
                       {"download": "disabled"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                _resolve_yolo_sources(raw | change, manifest)
        for missing in ("train", "validation"):
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                _resolve_yolo_sources({k: v for k, v in raw.items() if k != missing}, manifest)

    @unittest.skipUnless(find_spec("yaml"), "the model host's PyYAML is unavailable")
    def test_yolo_trainer_consumes_the_checked_paths(self) -> None:
        import yaml

        source = self.root / "data.yaml"
        source.write_text(json.dumps({"names": ["person"], "train": "one", "val": ["two"]}))
        original = source.read_bytes()
        args = Namespace(data=source, out=self.root, initial=self.root / "checkpoint.pt",
                         device="cpu", epochs=1, batch=2, seed=0)
        with patch("model_lab.train.local_yolo") as initialize:
            model = initialize.return_value
            model.trainer.best = self.root / "three"
            report = _yolo(args, {"classes": ["person"], "width": 640, "height": 640})
        resolved = Path(model.train.call_args.kwargs["data"])
        self.assertNotEqual(resolved, source)
        self.assertEqual(sha256_file(resolved), report["resolved_data_sha256"])
        data = yaml.safe_load(resolved.read_text())
        self.assertEqual(data["train"], str(self.root / "one"))
        self.assertEqual(data["val"], [str(self.root / "two")])
        self.assertEqual(source.read_bytes(), original)

    def test_osnet_crop_identity_and_content_disjointness(self) -> None:
        def read(changes: dict) -> dict:
            rows = [*self.rows[:2], {**self.rows[2], **changes}, *self.rows[3:]]
            self.crops.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return read_crops(self.crops)

        self.assertEqual(len(read({})["train"]), 2)
        for change in ({"identity": "A"}, {"identity": ""}, {"camera_id": -1}, {"camera_id": 1},
                       {"image": "one"}, {"split": "test"}, {"identity": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read(change)

    def test_retrieval_ignores_same_camera_and_counts_only_cross_camera_positives(self) -> None:
        query = Crop(self.root, "A", 0)
        gallery = [Crop(self.root, "A", 0), Crop(self.root, "B", 1),
                   Crop(self.root, "A", 1), Crop(self.root, "A", 2)]
        hit, ap = retrieval(query, gallery, [1, .95, .9, .8])
        self.assertEqual(hit, 0)
        self.assertAlmostEqual(ap, (.5 + 2 / 3) / 2)
        self.assertEqual(retrieval(query, gallery, [1, .8, .9, .95]), (1, 1))
        self.assertIsNone(retrieval(query, gallery[:2], [1, .95]))
        self.assertIsNone(retrieval(query, [Crop(self.root, "A", 1)], [-.98]))
        for scores in ([1, .95], [1, float("nan"), .9, .8]):
            with self.assertRaises(ValueError):
                retrieval(query, gallery, scores)

    def test_validation_needs_both_cross_camera_examples_for_each_scored_query(self) -> None:
        # The only different ID in the gallery is from the query camera.
        self.rows[-1]["camera_id"] = 0
        self.crops.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        with self.assertRaisesRegex(ValueError, "positives and negatives"):
            read_crops(self.crops)
        queries = [Crop(self.root, "A", 0), Crop(self.root, "A", 2), Crop(self.root, "C", 0)]
        gallery = [Crop(self.root, "A", 1), Crop(self.root, "B", 0)]
        self.assertEqual(_queries({"query": queries, "gallery": gallery}), ([queries[1]], 1, 1))

    def test_letterbox_geometry_rounds_half_pixels_like_board(self) -> None:
        # No OpenCV or NumPy is required for this host-side geometry contract.
        helper = Path(__file__).resolve().parents[2] / "yolo_model_rknn/yolo26s_coco/yolo26s_coco_postprocess.py"
        cv = Mock()
        with patch.dict(sys.modules, {"cv2": cv, "numpy": Mock()}):
            image_input = runpy.run_path(str(helper))["image_input"]
        for shape, size, resized, padding in (((724, 1280), (608, 800), (800, 453), (0, 77)),
                                              ((721, 1280), (640, 640), (640, 361), (0, 139)),
                                              ((1280, 721), (640, 640), (361, 640), (139, 0))):
            with self.subTest(shape=shape):
                cv.imread.return_value.shape = (*shape, 3)
                _, transform = image_input(self.root / "shape-only", size)
                self.assertEqual(cv.resize.call_args.args[1], resized)
                self.assertEqual((transform["left"], transform["top"]), padding)
                self.assertEqual(transform["scale_x"], resized[0] / shape[1])
                self.assertEqual(transform["scale_y"], resized[1] / shape[0])

    def test_export_provenance_and_calibration(self) -> None:
        samples = self.root / "samples.txt"
        calibration = self.root / "calibration.txt"
        samples.write_text("one\ntwo\n")
        calibration.write_text("three\n")
        onnx = self.root / "model.onnx"
        onnx.write_bytes(b"provenance-test-only")
        report = {"spec": profile("osnet"), "onnx": {"sha256": sha256_file(onnx)},
                  "samples": sample_info(images(samples))}
        (self.root / "export.json").write_text(json.dumps(report))
        args = Namespace(source=self.root, samples=samples, calibration=calibration, precision="int8")
        self.assertEqual(len(plan(args)[2]), 1)
        args.precision = "fp16"
        with self.assertRaises(ValueError):
            plan(args)
        args.precision = "auto-hybrid"
        for content in ("one", "three\nthree", ""):
            calibration.write_text(content)
            with self.assertRaises(ValueError):
                plan(args)
        calibration.write_text("three\n")
        samples.write_text("two\none\n")
        with self.assertRaises(ValueError):
            plan(args)
        samples.write_text("one\ntwo\n")
        onnx.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            plan(args)
        errors = StringIO()
        with redirect_stderr(errors):
            self.assertEqual(main(["convert", "--precision", "fp16", "--samples", str(samples),
                                   "--source", str(self.root), "--out", str(self.root / "new")]), 2)
        self.assertIn("changed", errors.getvalue())
        self.assertFalse((self.root / "new").exists())


if __name__ == "__main__":
    unittest.main()
