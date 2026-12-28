"""CPU-only fixtures for BDD label pairing, evidence binding and group accounting."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from edgevision.models import sha256_file
from edgevision.quality import evaluate
from edgevision.quality_io import load_truth
from test.tools.paired_bdd import main, prepare


def _label(identity: str, x: int, *, occluded: bool = False, crowd: bool = False,
           category: str = "pedestrian") -> dict:
    return {"category": category, "id": identity, "attributes": {"Occluded": occluded, "Crowd": crowd},
            "box2d": {"x1": x, "x2": x + 200, "y1": 100, "y2": 500}}


def _header_fixture(n: int) -> bytes:
    # SOI/SOF0/SOS/EOI marker fixture, deliberately not an image decoder test.
    return bytes.fromhex("ffd8 ffe0 0004 0102 ffc0 000b 08 0258 0320 01 01 11 00 "
                         "ffda 0008 01 01 00 00 3f 00") + bytes([n]) + b"\xff\xd9"


class PairedBDD(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / "truth.json"
        self.events = self.root / "events.jsonl"
        self.manifest = self.root / "manifest.jsonl"
        self.source = self.root / "original.mov"
        self.source.write_bytes(b"fixture video identity only")
        self.fps = 30.10699178900224
        self.annotations = [
            [_label("A", 100), _label("B", 250, occluded=True), _label("U", 630, crowd=True),
             _label("C", 900, category="other person"), _label("V", 800, category="other vehicle"),
             _label("D", 750, category="car", crowd=True)],
            [_label("A", 280, occluded=True), _label("B", 180)],
            [_label("A", 230, crowd=True)],
            [_label("A", 120)],
        ]
        self._package()
        self.header = {"type": "mjpeg_fixture", "width": 800, "height": 600, "negotiated_fps": self.fps,
                       "max_packet_bytes": 960000, "timeline": "fixed", "offset_ms": 0,
                       "source_sha256": sha256_file(self.source), "original_width": 1280, "original_height": 720,
                       "resize": "letterbox_800x600", "content_xywh": [0, 74, 800, 450]}
        self.images = []
        for i in range(11):
            (self.root / f"{i}.jpg").write_bytes(_header_fixture(i))
            self.images.append({"sequence": i, "file": f"{i}.jpg", "timestamp_ms": 1000 * i / self.fps})
        self._replay()

    def _package(self) -> None:
        labels = self.root / "labels.json"
        labels.write_text(json.dumps([{"index": i, "labels": row} for i, row in enumerate(self.annotations)]))
        mapping = [{"label_index": i, "frame_index": 3 * i} for i in range(len(self.annotations))]
        (self.root / "frame_map.json").write_text(json.dumps(mapping))
        info = {"dataset": {"split": "unit", "video_name": "marker-fixture"},
                "classes": ["person", "car"], "annotated_class_ids": [0, 1],
                "video": {"path": self.source.name, "width": 1280, "height": 720, "decoded_frame_count": 11,
                          "fps": self.fps, "sha256": sha256_file(self.source)},
                "ground_truth": {"path": labels.name, "sha256": sha256_file(labels),
                                 "label_index_to_source_frame_stride": 3, "labeled_frames": len(mapping)}}
        (self.root / "manifest.json").write_text(json.dumps(info))

    def _replay(self, **changes: object) -> None:
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in [self.header | changes, *self.images]))

    def _events(self) -> list[dict]:
        source = self.header | {"source": "paced_replay"}
        events = [{"type": "meta", "coordinates": "original_xyxy", "sources": [source, source],
                   "reid": True, "labels": ["person"]}]
        for (camera, seq), items in load_truth(self.target).frames.items():
            detections = []
            for i, item in enumerate(items):
                pixels = [.625 * x + (74 if j % 2 else 0) for j, x in enumerate(item.box)]
                detections.append({"class_id": 0, "local_id": i + 1, "det_id": i,
                                   "global_id": {"A": 11, "B": 12}[item.identity], "score": .9,
                                   "det_xyxy": pixels})
            events.append({"type": "detection", "frame_id": seq + 1, "source_sequence": seq,
                           "camera_id": camera, "detections": detections})
        return events

    def _score(self, rows: list[dict]) -> dict:
        self.events.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return evaluate(self.target, self.events, mode="global", manifests=[self.manifest] * 2)

    def test_one_copy_matches_paired_people_ignored_regions_and_source_binding(self) -> None:
        single = self.root / "single.json"
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main([str(self.root), str(self.manifest), str(single), "--single"]), 0)
        self.assertEqual(json.loads(output.getvalue()), {"labeled_frames": 4, "links": 0, "group_sizes": {}})
        prepare(self.root, self.manifest, self.target)
        a, both = load_truth(single), load_truth(self.target)
        self.assertEqual(a.frames, {k: v for k, v in both.frames.items() if k[0] == 0})
        self.assertEqual(a.ignored, {k: v for k, v in both.ignored.items() if k[0] == 0})
        self.assertEqual(a.replay_sha256, {0: both.replay_sha256[0]})
        self.assertEqual(a.source_sha256, {0: both.source_sha256[0]})

    def test_cli_person_only_and_grouped_links(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main([str(self.root), str(self.manifest), str(self.target)]), 0)
        sizes = {"clear-same": 3, "occluded-same": 2, "overlap-different": 4,
                 "crossing-same": 2, "reappeared-same": 1}
        self.assertEqual(json.loads(output.getvalue())["group_sizes"], sizes)
        truth = load_truth(self.target)
        self.assertEqual(truth.classes, {0: "person"})
        self.assertEqual(len(truth.frames), 8)
        self.assertEqual([obj.occluded for obj in truth.frames[0, 0]], [False, True])
        self.assertEqual(len(truth.ignored[0, 0]), 2)
        self.assertEqual(truth.frames[1, 6], [])
        self.assertEqual(len(truth.ignored[1, 6]), 1)
        self.assertIn({"group": "reappeared-same", "class_id": 0, "a": [0, 3, "A"], "b": [1, 9, "A"]},
                      truth.links)
        sequence = hashlib.sha256(b"".join(hashlib.sha256(_header_fixture(i)).digest() for i in range(11)))
        self.assertEqual(truth.replay_sha256, dict.fromkeys((0, 1), (sha256_file(self.manifest), sequence.hexdigest())))
        report = self._score(self._events())
        self.assertEqual(report["input"]["letterbox_inverted_frames"], 8)
        self.assertEqual(report["link_groups"], {k: {"correct": n, "wrong": 0, "missing": 0}
                                                 for k, n in sizes.items()})
        self.assertEqual(report["links"][0], {"a": [0, 0], "b": [1, 0], "expect_same": True,
                                              "group": "clear-same", "status": "correct", "gid_a": 11, "gid_b": 11})
        with self.assertRaises(FileExistsError):
            prepare(self.root, self.manifest, self.target)

    def test_status_uses_identity_and_never_echoes_arbitrary_strings(self) -> None:
        prepare(self.root, self.manifest, self.target)
        events = self._events()
        a, b = [event["detections"] for event in events[1:3]]
        b[0]["global_id"] = 21
        b[1]["global_id"] = None
        result = self._score(events)
        self.assertEqual(result["link_groups"]["clear-same"]["wrong"], 1)
        self.assertEqual(result["link_groups"]["occluded-same"]["missing"], 1)
        self.assertEqual(result["links"][0]["gid_b"], 21)
        self.assertIsNone(result["links"][1]["gid_b"])
        self.assertEqual(result["links"][1]["missing_b"], "no_global_id")
        self.assertGreater(result["missing_endpoints"]["no_global_id"], 0)
        for value in ("not-an-id", "9" * 5000, "011", "５", str(2**53)):
            a[0]["global_id"] = b[0]["global_id"] = value
            first = self._score(events)["links"][0]
            self.assertEqual(first["status"], "correct")
            self.assertIsNone(first["gid_a"])
            self.assertIsNone(first["gid_b"])

    def test_link_endpoint_missing_reason_uses_confidence_and_local_id(self) -> None:
        prepare(self.root, self.manifest, self.target)
        rows = self._events()
        box = rows[2]["detections"][0]
        box.update(global_id=None, local_id=None)
        score = self._score(rows)
        self.assertEqual(score["links"][0]["missing_b"], "no_local_id")
        self.assertEqual(score["links"][0]["status"], "missing")
        box["score"] = .20
        self.assertEqual(self._score(rows)["links"][0]["missing_b"], "no_box")
        rows.pop(2)
        self.events.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = evaluate(self.target, self.events, mode="global", manifests=[self.manifest]*2, allow_missing=True)
        self.assertEqual(result["links"][0]["missing_b"], "no_frame")
        self.assertEqual(sum(result["missing_endpoints"].values()),
                         sum(("missing_a" in link) + ("missing_b" in link) for link in result["links"]))

    def test_missing_tail_or_changed_hash_geometry_and_clock(self) -> None:
        for change in ({"source_sha256": "0" * 64}, {"content_xywh": [0, 76, 800, 450]}, {"width": 800.0},
                       {"original_height": 600}, {"timeline": "pts"}, {"negotiated_fps": 30}):
            self._replay(**change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare(self.root, self.manifest, self.target)
        last = self.images[-1]
        for change in ({"sequence": 11}, {"file": "2.jpg"}, {"timestamp_ms": 333}, {"sha256": "0" * 64}):
            self.images[-1] = last | change
            self._replay()
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare(self.root, self.manifest, self.target)
        self.images.pop()
        self._replay()
        with self.assertRaisesRegex(ValueError, "entire decoded"):
            prepare(self.root, self.manifest, self.target)
        self.assertFalse(self.target.exists())

    def test_original_video_and_true_jpeg_dimensions_and_binding(self) -> None:
        self.source.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "source video"):
            prepare(self.root, self.manifest, self.target)
        self.source.write_bytes(b"fixture video identity only")
        last = self.root / "10.jpg"
        data = last.read_bytes()
        for bad in (data[:-2], data.replace(b"\x03\x20", b"\x04\x00"), data.replace(b"\xff\xc0", b"\xff\xc2")):
            last.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "800x600"):
                prepare(self.root, self.manifest, self.target)
        last.write_bytes(data)
        prepare(self.root, self.manifest, self.target)
        last.write_bytes(_header_fixture(3))
        with self.assertRaisesRegex(ValueError, "JPEG sequence"):
            self._score(self._events())

    def test_crossing_requires_overlap_consecutive_people_and_strict_order_change(self) -> None:
        self.annotations[0] = [_label("A", 100), _label("B", 300)]
        self.annotations[1] = [_label("A", 400), _label("B", 100)]
        self.annotations[2] = [_label("A", 200), _label("B", 200)]
        self._package()
        sizes = prepare(self.root, self.manifest, self.target)["group_sizes"]
        self.assertNotIn("crossing-same", sizes)
        self.assertNotIn("reappeared-same", sizes)
        self.assertEqual(sizes["overlap-different"], 2)

    def test_incomplete_bdd_and_ambiguous_annotations(self) -> None:
        for row in ([_label("A", 100)] * 2, [_label("A", 100) | {"attributes": {}}]):
            self.annotations[0] = row
            self._package()
            with self.assertRaisesRegex(ValueError, "person IDs"):
                prepare(self.root, self.manifest, self.target)
        self.annotations.pop()
        self._package()
        with self.assertRaisesRegex(ValueError, "stride coverage"):
            prepare(self.root, self.manifest, self.target)

    def test_legacy_links_and_group_input_validation(self) -> None:
        prepare(self.root, self.manifest, self.target)
        data = json.loads(self.target.read_text())
        link = data["links"][0]
        del link["group"]
        self.target.write_text(json.dumps(data))
        result = self._score(self._events())
        self.assertEqual(result["link_groups"]["ungrouped"], {"correct": 1, "wrong": 0, "missing": 0})
        data["frames"][0]["objects"][0]["ignore"] = True
        self.target.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "absent identity"):
            load_truth(self.target)
        del data["frames"][0]["objects"][0]["ignore"]
        for name in ("", "x" * 33, "A", "-a", "a--b", "a-", "a/b", "错误", None, True, []):
            link["group"] = name
            self.target.write_text(json.dumps(data))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "group"):
                load_truth(self.target)
