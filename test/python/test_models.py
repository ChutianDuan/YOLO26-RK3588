"""Model registry, real probe metadata and offline quality regression tests."""
from collections import Counter
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from edgevision import models, quality

ROOT = Path(__file__).resolve().parents[2]
PROBES = ROOT / "handbook/results/rk3588-20261228.json"


class ModelTests(unittest.TestCase):
    def test_registry_and_recorded_tensors(self) -> None:
        records = {Path(row["path"]).name: row for row in models.list_models(verify=True)}
        self.assertEqual(set(records), {p.name for p in (ROOT / "yolo_model_rknn").glob("*/*.rknn")})
        self.assertEqual({r["status"] for r in records.values()}, {"verified"})
        probes = json.loads(PROBES.read_text(encoding="utf-8"))
        self.assertCountEqual((row["model"] for row in probes), records.keys())
        for recorded in probes:
            spec = records[recorded["model"]]
            self.assertEqual(spec["sha256"], recorded["sha256"])
            self.assertTrue(spec["supported"])
            if spec["task"] == "detection":
                self.assertTrue((ROOT / spec["config"]).is_file())
            models.validate_probe(spec, recorded)
        # Link the current registry and board probes to independently archived
        # conversion metadata wherever the original project supplied digests.
        directory = ROOT / "yolo_model_rknn"
        split = json.loads((directory / "yolo26s_coco/yolo26s_coco_rknn_report.json").read_text())
        e2e = json.loads((directory / "yolo26s_coco_e2e/yolo26s_coco_e2e_report.json").read_text())
        hashes = {k: v["sha256"] for k, v in split["artifacts"].items()}
        hashes.update({f"yolo26s_coco_e2e_{k}.rknn": v["sha256"] for k, v in e2e["models"].items()})
        for line in (directory / "osnet_x0_25/SHA256SUMS").read_text().splitlines():
            digest, name = line.split()
            if name.endswith(".rknn"):
                hashes[name] = digest
        self.assertEqual(hashes, {k: v["sha256"] for k, v in records.items()
                                  if v["family"] in ("coco", "coco_e2e", "osnet")})

    def test_bad_quantization_size_stride_or_shape_rejected(self) -> None:
        spec = next(r for r in models.list_models() if r["id"] == "osnet_x0_25_int8")
        actual = next(r for r in json.loads(PROBES.read_text()) if r["model"] == "osnet_x0_25_int8.rknn")
        models.validate_probe(spec, actual | {"runtime": "2.5.0"})
        for runtime in ("2.5.01", "2.5.0.1", "2.5.0beta", "2.5.1", "2.5.0 (unterminated"):
            with self.subTest(runtime=runtime), self.assertRaisesRegex(ValueError, "runtime"):
                models.validate_probe(spec, actual | {"runtime": runtime})
        for changes in ({"scale": float("nan")}, {"scale": 0}, {"zp": 128}, {"zp": -129},
                        {"shape": [1, 256]}, {"shape": [2, 256]}, {"type": "INT16"}, {"quantization": "DFP"}):
            probe = deepcopy(actual)
            probe["outputs"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                models.validate_probe(spec, probe)
        for changes in ({"width_stride": 1}, {"width_stride": 256}, {"bytes_with_stride": 1}, {"format": "NCHW"}):
            probe = deepcopy(actual)
            probe["native_input"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                models.validate_probe(spec, probe)

    def test_registry_config_must_be_local_and_match_native_reader(self) -> None:
        data = json.loads(models.REGISTRY.read_text())
        spec = data["families"]["traffic"]
        for invalid in (None, str(ROOT / spec["config"]), "../outside.yaml", "missing.yaml",
                        "yolo_run/config/camera_coco640.yaml"):
            with self.subTest(path=invalid), self.assertRaises(ValueError):
                models._check_family(spec | {"config": invalid})
        models.validate_config(spec, "yolo_run/config/video_multi.yaml")
        original = (ROOT / spec["config"]).read_text()
        with tempfile.TemporaryDirectory() as temp, patch.object(models, "ROOT", Path(temp)):
            target = Path(temp) / spec["config"]
            target.parent.mkdir()
            target.write_text(original.replace("labels_path: deploy/classes.json",
                                               'labels_path: "deploy/classes.json"  # local'))
            models.validate_config(spec, spec["config"])
            for before, after in (("labels_path: deploy/classes.json", "labels_path: other.json"),
                                  ("input_width: 800", "input_width: 640"),
                                  ("input_height: 608", "input_height: 640"),
                                  ("num_classes: 10", "num_classes: 80"),
                                  ("use_letterbox: true", "use_letterbox: false"),
                                  ("yolo26s_800x608_fp16.rknn", "other.rknn"),
                                  ("input_width: 800", "input_width: 800\ninput_width: 800")):
                target.write_text(original.replace(before, after))
                with self.subTest(after=after), self.assertRaises(ValueError):
                    models.validate_config(spec, spec["config"])
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp) / "registry.json"
            data["families"]["coco"]["config"] = "yolo_run/config/../config/camera_coco640.yaml"
            registry.write_text(json.dumps(data))
            with patch.object(models, "REGISTRY", registry):
                self.assertEqual({r["status"] for r in models.list_models() if r["family"] == "coco"},
                                 {"invalid"})

    def test_coco_bus_real_frame_regression(self) -> None:
        report = json.loads((PROBES.parent / "coco-bus-20261228.json").read_text())
        runs = {row["id"]: row for row in report["runs"]}
        actual = {m["id"]: m for m in models.list_models() if m["family"] in ("coco", "coco_e2e")}
        self.assertEqual(len(runs), 6)
        self.assertLessEqual(runs.keys(), actual.keys())
        for model_id, row in runs.items():
            self.assertEqual(row["sha256"], actual[model_id]["sha256"])
            self.assertEqual(Counter(v["class_name"] for v in row["frame"]["detections"]),
                             {"person": 4, "bus": 1})
        frame = runs["yolo26s_coco_fp16"]["frame"]
        self.assertEqual(frame, runs["yolo26s_coco_e2e_fp16"]["frame"])
        crops = json.loads((ROOT / "configs/models/bus_crops.json").read_text())
        self.assertEqual(crops, [{"image": report["input"], "xyxy": d["bbox"]}
                                 for d in frame["detections"] if d["class_id"] == 0])
        vectors = json.loads((PROBES.parent / "osnet-cosine-20261228.json").read_text())
        self.assertEqual(vectors["bus_crops_sha256"], models.sha256_file(ROOT / "configs/models/bus_crops.json"))
        for stat in vectors["bus"]:
            self.assertEqual(stat["reference"], vectors["reference"])
            self.assertEqual(stat["crops"], len(crops))
            self.assertTrue(-1 <= stat["cosine_min"] <= stat["cosine_mean"] <= 1)

    def test_missing_file_and_digest_cache_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(models, "ROOT", Path(directory)):
            record = next(r for r in models.list_models() if r["family"] == "osnet")
            self.assertEqual(record["status"], "missing")
            p = Path(directory) / record["path"]
            p.parent.mkdir(parents=True)
            p.write_bytes(b"0" * record["expected_bytes"])
            self.assertEqual(next(r for r in models.list_models(True) if r["id"] == record["id"])["status"], "mismatch")
            first = models._digest(p, models._version(p))
            with p.open("r+b") as f:
                f.write(b"1")
            self.assertNotEqual(first, models._digest(p, models._version(p)))


class QualityTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.truth = Path(temp.name) / "labels.json"
        self.pred = Path(temp.name) / "events.jsonl"
        self.obj = {"class_id": 0, "id": "A", "bbox": [10, 10, 50, 90]}
        self.detection = {"class_id": 0, "bbox": self.obj["bbox"], "score": .9}
        self.data = {"schema_version": 1, "name": "unit", "classes": {"0": "person"},
                     "sources": [{"camera_id": 0, "width": 100, "height": 100}],
                     "frames": [{"source_sequence": 0, "camera_id": 0, "objects": [self.obj]}]}
        self.row = {"type": "frame", "width": 100, "height": 100, "frame_index": 0,
                    "is_detection_frame": True, "detections": [self.detection]}

    def score(self, rows: list[dict], **options: object) -> dict:
        self.truth.write_text(json.dumps(self.data), encoding="utf-8")
        self.pred.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        result = quality.evaluate(self.truth, self.pred, **options)
        json.dumps(result, allow_nan=False)
        return result

    def test_ap_is_opt_in_and_does_not_count_ignored_or_duplicate_as_tp(self) -> None:
        self.data["frames"][0]["objects"].append({"class_id": 0, "ignore": True, "bbox": [60, 10, 90, 90]})
        self.row["detections"].extend([{**self.detection, "score": .6},
                                      {**self.detection, "bbox": [60, 10, 90, 90]}])
        self.assertIsNone(self.score([self.row])["map50"])
        result = self.score([self.row, {"type": "summary", "conf_threshold": .0010000000475}], candidate_floor=.001)
        self.assertEqual(result["operating_point"]["false_positives"], 1)
        self.assertEqual(result["ignored"], 1)
        self.assertEqual(result["map50_95"], 1.0)
        with self.assertRaises(ValueError):
            self.score([self.row, {"type": "summary", "conf_threshold": .25}], candidate_floor=.001)

    def test_reject_mixed_sources_and_invalid_input(self) -> None:
        for rows in ([self.row, self.row], [{**self.row, "width": 99}],
                     [{**self.row, "is_detection_frame": False}], [{**self.row, "frame_index": -1}],
                     [{**self.row, "tracks_source": "async_corrected"}],
                     [{**self.row, "tracks_source": "lk"}], [{**self.row, "tracks_source": "kalman"}],
                     [{**self.row, "corrected_from_frame_index": 0}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.score(rows)
        for change in ({"class_name": "other"}, {"score": float("nan")}, {"score": True},
                       {"bbox": [-1, 2, 3, 4]}, {"bbox": [1, 2, 3]}, {"bbox": [1, 2, 3, 2]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.score([{**self.row, "detections": [{**self.detection, **change}]}])

    def test_class_threshold_and_candidate_floor_are_independent(self) -> None:
        summary = {"type": "summary", "conf_threshold": .001, "candidate_score_floor": .25}
        # Both cutoffs preserve the requested operating point, but not AP.
        point = self.score([self.row, summary])
        self.assertEqual(point["input"]["source_floor_max"], .25)
        self.assertEqual(point["operating_point"]["true_positives"], 1)
        for change in ({}, {"class_conf_thresholds": [.0001]},
                       {"conf_threshold": .25, "candidate_score_floor": .001},
                       {"conf_threshold": .25, "candidate_score_floor": .001, "class_conf_thresholds": [-1]}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "evaluation floor"):
                self.score([self.row, summary | change], candidate_floor=.001)
        for metadata in ({"conf_threshold": .25, "candidate_score_floor": .0001,
                          "num_classes": 2, "class_conf_thresholds": [.001, .75]},
                         {"candidate_score_floor": .0010000000475}, {"conf_threshold": .001}):
            with self.subTest(metadata=metadata):
                result = self.score([self.row, {"type": "summary", **metadata}], candidate_floor=.001)
                self.assertEqual(result["map50"], 1)

    def test_roi_and_full_field_stretch(self) -> None:
        row = {"type": "detection", "sequence": 0, "width": 200, "height": 200,
               "detections": [{**self.detection, "bbox": [0, 0, 100, 200]}],
               "stabilization": {"enabled": True, "roi": [20, 20, 160, 160]}}
        with self.assertRaises(ValueError):
            self.score([row])
        result = self.score([row], stretch=True, iou=1)
        self.assertEqual(result["operating_point"]["true_positives"], 1)
        self.assertEqual(result["input"]["roi_inverted_frames"], 1)
        row["stabilization"]["roi"] = [60, 60, 160, 160]
        with self.assertRaises(ValueError):
            self.score([row], stretch=True)

    def test_legacy_frame_tracks_clip_only_visible_area(self) -> None:
        self.obj["bbox"] = [0, 10, 100, 90]
        tracks = [self.detection | {"track_id": 7, "bbox": [-5, 10, 110, 90]},
                  self.detection | {"track_id": 8, "bbox": [100, 5, 200, 50]},
                  self.detection | {"track_id": 9, "bbox": [2, -5, 10, 120], "score": .01}]
        row = self.row | {"tracks_source": "lk", "tracks": tracks}
        result = self.score([row, row | {"frame_index": 1}], mode="tracking", iou=1)
        self.assertEqual(result["input"]["clipped_track_boxes"], 2)
        self.assertEqual(result["input"]["invisible_track_boxes"], 1)
        self.assertEqual(result["operating_point"]["predictions"], 1)
        self.assertEqual(result["idf1"], 1)
        # An entirely off-screen track cannot match a visible label. The frame
        # was emitted and must count as a miss, even without --allow-missing.
        result = self.score([row | {"tracks_source": "async_corrected", "tracks": [tracks[1]]}],
                            mode="tracking")
        self.assertEqual(result["input"]["output_labeled_frames"], 1)
        self.assertEqual(result["input"]["invisible_track_boxes"], 1)
        self.assertEqual(result["operating_point"]["false_negatives"], 1)

    def test_track_clipping_never_relaxes_detector_truth_or_invalid_boxes(self) -> None:
        item = self.detection | {"track_id": 1, "bbox": [-5, 10, 50, 90]}
        for change in ({"bbox": [100, 0, 99, 50]}, {"bbox": [0, 1, 0, 9]},
                       {"bbox": [True, 0, 3, 5]}, {"bbox": [0, 1, 2, float("nan")]},
                       {"bbox": [-100, 5, -10, 50], "score": 1.2}, {"track_id": None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.score([self.row | {"tracks": [item | change]}], mode="tracking")
        with self.assertRaises(ValueError):
            self.score([self.row | {"detections": [item]}])
        with self.assertRaises(ValueError):
            self.score([self.row | {"type": "detection", "camera_id": 0, "detections": [
                item | {"local_id": 1, "det_xyxy": item["bbox"]}]}], mode="tracking")
        self.obj["bbox"] = item["bbox"]
        with self.assertRaises(ValueError):
            self.score([self.row | {"tracks": [item]}], mode="tracking")

    def test_reject_failed_and_inconsistent_results(self) -> None:
        footer = {"type": "summary", "frame_count": 1, "status": "completed"}
        for tail in ([footer, footer], [footer, self.row], [{"type": "error"}],
                     [footer | {"status": "partial"}], [footer | {"status": "interrupted"}],
                     [footer | {"status": "error", "error": "camera disconnected"}],
                     [footer | {"error": "failed"}], [footer | {"frame_count": 2}],
                     [footer | {"advertised_frames": 2}], [footer | {"stop_reason": "frame_count_mismatch"}]):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                self.score([self.row, *tail], allow_missing=True, candidate_floor=.001)
        for head, row in (({"type": "camera"}, self.row | {"sequence": 0}),
                          ({"type": "camera_live"}, self.row | {"type": "detection", "sequence": 0}),
                          ({"type": "multi_video", "channel_id": 0},
                           self.row | {"channel_id": 0, "source_frame_index": 0})):
            with self.subTest(kind=head["type"]), self.assertRaisesRegex(ValueError, "missing final"):
                self.score([head, row])
        self.assertEqual(self.score([self.row, footer])["input"]["terminal"], "summary")
        self.assertIsNone(self.score([self.row])["input"]["terminal"])

    def test_yuyv_and_mjpeg_require_sequence_and_use_distinct_outputs(self) -> None:
        yuyv, live = {"type": "camera"}, {"type": "camera_live"}
        frame = self.row | {"frame_index": 42, "sequence": 0}
        footer = {"type": "summary", "status": "completed", "frame_count": 1, "inference_count": 1}
        self.assertEqual(self.score([yuyv, frame, footer])["operating_point"]["true_positives"], 1)
        with self.assertRaisesRegex(ValueError, "YUYV inference_count"):
            self.score([yuyv, frame, footer | {"inference_count": 2}])
        with self.assertRaisesRegex(ValueError, "detection only"):
            self.score([yuyv, frame, footer], mode="tracking")
        # The output track can overlap perfectly even when the raw detector
        # returned no objects. Do not use this frame as a second detection.
        track = frame | {"tracks": [self.detection | {"track_id": 9}]}
        detection = {"type": "detection", "sequence": 0, "width": 100, "height": 100, "detections": []}
        live_end = footer | {"accepted_results": 1, "inference_count": 2, "late_results_dropped": 1}
        events = [live, track, detection, live_end]
        self.assertEqual(self.score(events)["operating_point"]["false_negatives"], 1)
        self.assertEqual(self.score(events, mode="tracking")["idf1"], 1.)
        with self.assertRaisesRegex(ValueError, "MJPEG inference_count"):
            self.score([*events[:-1], live_end | {"inference_count": 1}])
        for header, row, mode in ((yuyv, self.row, "detection"),
                                  (live, self.row | {"type": "detection"}, "detection"),
                                  (live, self.row | {"tracks": track["tracks"]}, "tracking")):
            with self.subTest(header=header, mode=mode), self.assertRaisesRegex(ValueError, "sequence"):
                self.score([header, row, footer], mode=mode, allow_missing=True)
        # With no header, the old file format really does use frame_index.
        self.assertEqual(self.score([self.row])["operating_point"]["true_positives"], 1)

    def test_paced_replay_requires_a_boundary_arrival_when_timed(self) -> None:
        head = {"type": "camera_live", "benchmark_seconds": 3, "warmup_seconds": 2}
        row = self.row | {"type": "detection", "sequence": 0}
        end = {"type": "summary", "status": "completed", "accepted_results": 1, "frame_count": 0,
               "capture_origin_ms": 4000, "capture_last_ms": 9000, "window_inputs": 1}
        self.assertEqual(self.score([head, row, end])["operating_point"]["true_positives"], 1)
        for change in ({"capture_last_ms": 8999.998}, {"window_inputs": 0}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "incomplete single-camera"):
                self.score([head, row, end | change], allow_missing=True)
        with self.assertRaisesRegex(ValueError, "capture_last_ms"):
            self.score([head, row, {k: v for k, v in end.items() if k != "capture_last_ms"}])

    def test_source_identity_and_channel_remap(self) -> None:
        digest = "a" * 64
        self.data["sources"][0]["source_sha256"] = digest
        self.assertFalse(self.score([self.row])["input"]["source_binding"]["0"]["verified"])
        for actual in ({}, {0: "b" * 64}, {0: "bad"}):
            with self.subTest(actual=actual), self.assertRaisesRegex(ValueError, "SHA-256"):
                self.score([self.row], source_hashes=actual)
        row = self.row | {"channel_id": 2}
        result = self.score([row], channel=2, source_hashes={2: digest})
        self.assertTrue(result["input"]["source_binding"]["2"]["verified"])

    def test_native_sidecar_failure_and_missing_channel_evidence(self) -> None:
        summary = self.pred.parent / "summary.json"
        dual = [{"type": "meta", "coordinates": "original_xyxy"},
                self.row | {"type": "detection", "camera_id": 0, "source_sequence": 0}]
        channels = [{"camera_id": 0, "inferred": 1}, {"camera_id": 1, "inferred": 0}]
        complete = {"status": "completed", "stop_reason": "eof", "channels": channels}
        summary.write_text(json.dumps(complete))
        self.assertTrue(self.score(dual)["input"]["sidecar_checked"])
        for invalid in (None, [], channels[:1], [channels[0]]*2, [channels[0], {"camera_id": 1}]):
            summary.write_text(json.dumps(complete | {"channels": invalid}))
            with self.subTest(channels=invalid), self.assertRaisesRegex(ValueError, "two distinct camera"):
                self.score(dual, allow_missing=True)
        for changes in ({"status": "error"}, {"status": "partial"}, {"event_log_dropped": 1},
                        {"stop_reason": "preview"}, {"stop_reason": "preview_closed"}):
            summary.write_text(json.dumps(complete | changes))
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "incomplete run"):
                self.score(dual, allow_missing=True)
        with self.assertRaisesRegex(ValueError, "source_sequence"):
            self.score([dual[0], self.row | {"type": "detection", "camera_id": 0}])
        self.pred = self.pred.parent / "stream_0/results.jsonl"
        self.pred.parent.mkdir()
        multi = [{"type": "multi_video", "channel_id": 0},
                 self.row | {"type": "detection", "channel_id": 0, "source_frame_index": 0},
                 {"type": "output_end", "channel_id": 0, "output_frames": 0}]
        channel = {"channel_id": 0, "inference_count": 1, "output_frames": 0}
        record = {"status": "stopped", "stop_reason": "duration", "channels": [channel]}
        summary.write_text(json.dumps(record))
        self.assertTrue(self.score(multi)["input"]["sidecar_checked"])
        channel["inference_count"] = 2
        summary.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "inconsistent channel"):
            self.score(multi)

    def test_dual_sidecar_checks_all_cameras_before_selecting_annotated_frames(self) -> None:
        sidecar = self.pred.parent / "summary.json"
        channels = [{"camera_id": i, "inferred": 1, "corrected": 1, "association_events": i} for i in (0, 1)]
        summary = {"status": "completed", "stop_reason": "duration", "channels": channels,
                   "benchmark_seconds": 1, "full_window": True}
        sidecar.write_text(json.dumps(summary))
        events = [{"type": "meta", "coordinates": "original_xyxy", "window_start_ms": 1000,
                   "benchmark_seconds": 1}]
        for camera in (0, 1):
            events.append(self.row | {"type": "detection", "camera_id": camera, "source_sequence": 0,
                                      "counted": True, "timestamp_ms": 1000})
        events.extend([self.row | {"type": "detection", "camera_id": 1, "source_sequence": 2,
                                   "counted": False, "timestamp_ms": 2000},
                       {"type": "association", "camera_id": 1, "source_sequence": 3, "timestamp_ms": 900}])
        self.assertTrue(self.score(events)["input"]["sidecar_checked"])
        with self.assertRaisesRegex(ValueError, "association_events"):
            self.score(events[:-1], allow_missing=True)
        with self.assertRaisesRegex(ValueError, "inferred"):
            self.score(events[:2] + events[3:], allow_missing=True)
        sidecar.write_text(json.dumps(summary | {"full_window": False}))
        with self.assertRaisesRegex(ValueError, "incomplete dual"):
            self.score(events)
        # An unbounded EOF run may legitimately report full_window=false.
        events[0]["benchmark_seconds"] = 0
        sidecar.write_text(json.dumps(summary | {"benchmark_seconds": 0, "full_window": False,
                                                 "stop_reason": "eof"}))
        self.assertTrue(self.score(events[:3] + events[4:])["input"]["sidecar_checked"])

    def test_bdd_sparse_reference_checks_video_digest_and_both_counts(self) -> None:
        package = self.truth.parent
        self.truth.write_text(json.dumps([{"index": 0, "labels": []}]))
        (package / "frame_map.json").write_text('[{"label_index": 0, "frame_index": 0}]')
        manifest = {"video": {"sha256": "a" * 64, "decoded_frame_count": 6, "width": 100, "height": 100},
                    "classes": ["person"], "annotated_class_ids": [0],
                    "dataset": {"split": "unit", "video_name": "unit"},
                    "ground_truth": {"path": self.truth.name, "sha256": models.sha256_file(self.truth),
                                     "label_index_to_source_frame_stride": 6, "labeled_frames": 1}}
        (package / "manifest.json").write_text(json.dumps(manifest))
        summary = {"type": "summary", "video_sha256": "a" * 64, "candidate_score_floor": .001,
                   "inference_subset": "annotated_frames_only", "inference_count": 1, "frame_count": 6}

        def check(overrides: dict) -> dict:
            self.pred.write_text(json.dumps(self.row) + "\n" + json.dumps(summary | overrides) + "\n")
            return quality.evaluate(package, self.pred, candidate_floor=.001)

        self.assertTrue(check({})["input"]["source_binding"]["0"]["verified"])
        for change in ({"video_sha256": "b" * 64}, {"candidate_score_floor": .01},
                       {"frame_count": 1}, {"inference_count": 2}, {"inference_subset": None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(change)

    def test_letterbox_after_stabilization_and_padding_false_positive(self) -> None:
        digest = "a" * 64
        self.data["sources"][0].update(width=1600, height=800, source_sha256=digest)
        self.obj["bbox"] = [200, 100, 600, 500]
        meta = {"type": "camera_live", "resize": "letterbox_800x600", "width": 800, "height": 600,
                "original_width": 1600, "original_height": 800, "source_sha256": digest,
                "content_xywh": [0, 100, 800, 400]}
        # Undo the left crop and 2x scale before removing the 100px top/bottom borders.
        row = {"type": "detection", "sequence": 0, "stabilization": {"enabled": True, "roi": [50, 0, 400, 600]},
               "detections": [self.detection | {"bbox": [100, 150, 500, 350]},
                              self.detection | {"bbox": [10, 0, 20, 50]}]}
        footer = {"type": "summary", "frame_count": 0, "accepted_results": 1}
        result = self.score([meta, row, footer], iou=1, source_hashes={})
        self.assertEqual(result["operating_point"]["true_positives"], 1)
        self.assertEqual(result["operating_point"]["false_positives"], 1)
        self.assertEqual(result["input"]["letterbox_inverted_frames"], 1)
        self.assertTrue(result["input"]["source_binding"]["0"]["verified"])
        for changes in ({"content_xywh": None}, {"content_xywh": [0, 100, 800, 501]},
                        {"original_height": 600}, {"source_sha256": "b" * 64}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.score([meta | changes, row, footer])
        with self.assertRaisesRegex(ValueError, "letterbox"):
            self.score([meta, row, footer], stretch=True)
        self.data["sources"][0].update(width=800, height=600)
        self.assertEqual(self.score([meta, row, footer])["input"]["letterbox_inverted_frames"], 0)

    def test_multi_channel_and_metadata_guards(self) -> None:
        header = {"type": "multi_video", "labels": ["person", "bicycle"], "num_classes": 2,
                  "conf_threshold": .5, "class_conf_thresholds": [.2, -1], "channel_id": 2}
        item = {**self.row, "type": "detection", "channel_id": 2, "source_frame_index": 0}
        end = {"type": "output_end", "channel_id": 2, "output_frames": 0}
        self.assertEqual(self.score([header, item, end], channel=2)["operating_point"]["recall"], 1)
        for invalid in (item | {"channel_id": 0}, {k: v for k, v in item.items() if k != "source_frame_index"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.score([header, invalid, end], channel=invalid["channel_id"], allow_missing=True)
        track = {**item, "type": "frame", "tracks": [{**self.detection, "track_id": 2}]}
        rows = [header, track, {**track, "duplicate": True}, end | {"output_frames": 2}]
        self.assertEqual(self.score(rows, mode="tracking", channel=2)["idf1"], 1)
        with self.assertRaisesRegex(ValueError, "output_frames"):
            self.score([header, track, end], mode="tracking", channel=2)
        for change in ({"labels": ["cat", "person"]}, {"num_classes": 3}, {"conf_threshold": 2},
                       {"class_conf_thresholds": [-.1, -1]}, {"class_conf_thresholds": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.score([{**header, **change}, item, end], channel=2)
        with self.assertRaises(ValueError):
            self.score([self.row, {"type": "summary", "labels": ["dog"]}])
        with self.assertRaises(ValueError):
            self.score([{**self.row, "tracks": []}, {"type": "summary", "video_tracking": False}], mode="tracking")

    def test_strided_missing_reacquisition_and_jitter(self) -> None:
        self.data["frames"] = [{"source_sequence": i, "camera_id": 0, "objects": [self.obj]}
                               for i in (0, 6, 12, 18, 24)]
        rows = [{**self.row, "frame_index": n, "sequence": i,
                 "tracks": [{**self.detection, "track_id": identity}]}
                for n, (i, identity) in enumerate(((0, 3), (6, 3), (24, 4)))]
        with self.assertRaises(ValueError):
            self.score(rows, mode="tracking")
        result = self.score(rows, mode="tracking", allow_missing=True)
        self.assertEqual(result["longest_miss_labels"], 2)
        self.assertEqual(result["fragments"], 1)
        self.assertEqual(result["id_switches"], 1)
        self.assertEqual(result["jitter_samples"], 1)
        self.assertEqual(result["idf1"], .5)
        self.assertAlmostEqual(result["mota"], .4)

    def test_global_exact_join_and_handoff(self) -> None:
        self.data["sources"].append({"camera_id": 1, "width": 100, "height": 100})
        self.data["frames"].append({"camera_id": 1, "source_sequence": 0, "objects": [self.obj]})
        self.data["links"] = [{"class_id": 0, "a": [0, 0, "A"], "b": [1, 0, "A"]}]
        item = {"det_id": 0, "local_id": 4, "det_xyxy": self.obj["bbox"], "score": .75}
        rows = [{"type": "detection", "camera_id": i, "source_sequence": 0, "frame_id": 1,
                 "width": 100, "height": 100,
                 "detections": [{**item, "class_id": 0, "global_id": None if i else 7}]} for i in (0, 1)]
        association = {"type": "association", **item, "camera_id": 1, "frame_id": 1,
                       "source_sequence": 0, "global_id": 7}
        output = self.score([association, *rows], mode="global")
        self.assertEqual(output["cross_camera_pairs"]["f1"], 1)
        self.assertEqual(output["idf1"], 1)
        self.assertEqual(output["links"][0]["status"], "correct")
        wrong = self.score([*rows, {**association, "global_id": 8}], mode="global")
        self.assertEqual(wrong["cross_camera_pairs"]["false_negatives"], 1)
        self.assertEqual(wrong["links"][0]["status"], "wrong")
        self.assertEqual(wrong["idf1"], .5)
        self.assertEqual(self.score(rows, mode="global")["links"][0]["status"], "missing")
        stamped = [rows[0], rows[1] | {"timestamp_ms": 101.}]
        delayed = association | {"timestamp_ms": 101.001, "completed_ms": 990., "association_age_ms": 900.}
        for events in ([*rows, delayed], [*stamped, association], [delayed, *stamped]):
            with self.subTest(events=events):
                self.assertEqual(self.score(events, mode="global")["input"]["associations_joined"], 1)
        with self.assertRaisesRegex(ValueError, "timestamp_ms"):
            self.score([*stamped, delayed | {"timestamp_ms": 990.}], mode="global", allow_missing=True)
        for mismatch in ({"score": .2}, {"det_id": 1}, {"frame_id": 2}, {"local_id": 3}):
            with self.subTest(mismatch=mismatch), self.assertRaises(ValueError):
                self.score([*rows, {**association, **mismatch}], mode="global")
        scaled = [n * 2 for n in item["det_xyxy"]]
        rows[1].update(width=200, height=200)
        rows[1]["detections"][0]["det_xyxy"] = scaled
        association["det_xyxy"] = scaled
        self.assertEqual(self.score([*rows, association], mode="global", stretch=True)["idf1"], 1)

    def test_hungarian_against_exhaustive_maximum(self) -> None:
        rng = random.Random(128)
        for m in range(1, 6):
            for n in range(1, 6):
                matrix = [[rng.randrange(4) for _ in range(n)] for _ in range(m)]
                edges = Counter({((0, 0, str(i)), (0, 0, str(j))): w
                                 for i, row in enumerate(matrix) for j, w in enumerate(row) if w})
                expected = max(sum(matrix[i][j] for i, j in enumerate(cols) if j < n)
                               for cols in permutations(range(max(n, m)), m))
                self.assertEqual(quality._idtp(edges), expected)


if __name__ == "__main__":
    unittest.main()
