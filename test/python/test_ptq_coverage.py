"""Only exercise the matching and attribution rules. No hardware or measured data."""
from copy import deepcopy
import unittest

from edgevision.quality_io import Object, Truth
from test.tools.ptq_coverage import _check_frames, attribute, validate_truth


class ReplayCompleteness(unittest.TestCase):
    def setUp(self) -> None:
        self.source = {"frames": 17}
        self.single = {"valid_frames": 17, "detected_frames": 17, "corrected_frames": 17, "clock": "arrival",
                       "window_complete": True, "native_status": "completed", "resource_scope": "run"}
        self.pair = self.single | {"valid_frames": 34, "clock": "source_timestamp", "stop_reason": "eof",
                                   "channels": [{"id": i, "valid_frames": 17, "detected_frames": 8 + i,
                                                 "corrected_frames": 8 + i} for i in range(2)]}

    def test_dense_must_include_unlabeled_tail_and_accepted_detections(self) -> None:
        self.assertEqual(_check_frames(self.single, [self.source], paired=False), 17)
        with self.assertRaisesRegex(ValueError, "manifests"):
            _check_frames(self.single, [{"frames": 18}], paired=False)
        for field in ("corrected_frames", "detected_frames"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "FIFO"):
                _check_frames(self.single | {field: 16}, [self.source], paired=False)

    def test_paired_replay_checks_each_camera_at_eof(self) -> None:
        inputs = [self.source, self.source]
        self.assertEqual(_check_frames(self.pair, inputs, paired=True), 17)
        a, b = self.pair["channels"]
        for setting in ({"stop_reason": "duration"}, {"resource_scope": "window"}, {"detected_frames": 18},
                        {"channels": [a | {"valid_frames": 16}, b | {"valid_frames": 18}]},
                        {"channels": [a, b | {"corrected_frames": 8}]}):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                _check_frames(self.pair | setting, inputs, paired=True)
        with self.assertRaisesRegex(ValueError, "manifests"):
            _check_frames(self.pair, [self.source, {"frames": 18}], paired=True)


class CoverageAttribution(unittest.TestCase):
    def setUp(self) -> None:
        box = Object(0, (10., 12., 30., 50.), score=.9)
        crowd = Object(0, (55., 12., 75., 50.), score=.9)
        self.solo = Truth("fixture", "a" * 64, {0: "person"}, {0: (100, 100)},
                          {(0, 0): [box], (0, 8): [box], (0, 16): []},
                          {(0, 0): [], (0, 8): [crowd], (0, 16): []},
                          source_sha256={0: "b" * 64}, replay_sha256={0: ("c" * 64, "d" * 64)})
        self.both = deepcopy(self.solo)
        for field in ("sizes", "source_sha256", "replay_sha256"):
            values = getattr(self.both, field)
            values[1] = values[0]
        for field in ("frames", "ignored"):
            values = getattr(self.both, field)
            values.update({(1, seq): items for (_, seq), items in values.items()})
        self.ref = {(0, 0): [box], (0, 8): [box, crowd], (0, 16): []}
        self.paced = {(camera, seq): items for (_, seq), items in self.ref.items() for camera in (0, 1)}

    def test_covered_empty_is_not_missing(self) -> None:
        validate_truth(self.solo, self.both)
        del self.paced[0, 8]
        self.paced[1, 0] = []
        result = attribute(self.both, self.ref, self.paced)
        self.assertEqual(result["covered_labels"], 5)
        self.assertEqual(result["missing_labels"], 1)
        self.assertEqual(result["people_in_missing_frames"], 1)
        self.assertEqual(result["changed_person_arrays"], 1)
        self.assertEqual(result["reference_tp_on_covered"], 3)
        self.assertEqual(result["reference_tp_on_missing"], 1)
        self.assertEqual(result["tp_delta_on_covered"], -1)
        self.assertEqual(result["observed"]["true_positives"], 2)
        self.assertEqual(result["observed"]["false_positives"], 0)

    def test_difference_can_be_positive(self) -> None:
        self.ref[0, 0] = []
        del self.paced[0, 16]
        result = attribute(self.both, self.ref, self.paced)
        self.assertEqual(result["people_in_missing_frames"], 0)
        self.assertEqual(result["tp_delta_on_covered"], 2)

    def test_different_labels_source_or_ignore_regions_are_invalid(self) -> None:
        for field in ("sizes", "frames", "ignored", "source_sha256", "replay_sha256"):
            altered = deepcopy(self.both)
            getattr(altered, field).pop((1, 8) if field in {"frames", "ignored"} else 1)
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_truth(self.solo, altered)

    def test_incomplete_reference_or_extra_frame_is_invalid(self) -> None:
        with self.assertRaises(ValueError):
            attribute(self.both, self.ref, self.paced | {(0, 1): []})
        del self.ref[0, 16]
        with self.assertRaises(ValueError):
            attribute(self.both, self.ref, self.paced)
