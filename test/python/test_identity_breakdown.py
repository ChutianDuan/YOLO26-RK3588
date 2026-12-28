"""Unit tests for per-label grouping. Constructed inputs only exercise the accounting rules."""
from copy import deepcopy
import unittest

from test.tools.identity_breakdown import breakdown


class EndpointCounts(unittest.TestCase):
    def setUp(self) -> None:
        self.content = [0, 74, 800, 450]
        self.truth = {
            "provenance": {"same_source": True},
            "sources": [{"width": 1280, "height": 720}] * 2,
            "frames": [{"camera_id": i, "source_sequence": 0, "objects": [
                {"id": "a", "class_id": 0, "bbox": [0, 0, 25.6, 51.2], "occluded": False},
                {"id": "b", "class_id": 0, "bbox": [0, 0, 25, 100], "occluded": True},
                {"class_id": 0, "bbox": [0, 0, 25, 100], "ignore": True},
            ]} for i in (0, 1)],
            "links": [{"group": kind, "a": [0, 0, p], "b": [1, 0, q]}
                      for kind, p, q in (("clear-same", "a", "a"), ("overlap-different", "a", "b"),
                                         ("occluded-same", "b", "b"))]}
        both = {"a": [0, 0], "b": [1, 0], "expect_same": True}
        self.results = [both | {"group": "clear-same", "gid_a": 2, "gid_b": 6},
                        both | {"group": "overlap-different", "expect_same": False},
                        both | {"group": "occluded-same", "missing_a": "no_box", "missing_b": "no_local_id"}]

    def test_count_each_person_once_per_camera(self) -> None:
        counts = breakdown(self.truth, self.results, self.content)
        self.assertEqual(counts["all"]["count"], 4)
        # Different GIDs still mean both endpoints had admissible frame matches.
        self.assertEqual(counts["at_least_16x32_clear"]["matched"], 2)
        self.assertEqual(counts["below_16x32_occluded"]["no_box"], 1)
        self.assertEqual(counts["below_16x32_occluded"]["no_local_id"], 1)

    def test_missing_duplicate_and_unbound_results(self) -> None:
        for results in (self.results[:-1], self.results[::-1], self.results + self.results):
            with self.assertRaises(ValueError):
                breakdown(self.truth, results, self.content)
        for key, value in (("gid_a", None), ("a", [0, 1]), ("group", "another"), ("missing_b", "no_frame")):
            rows = deepcopy(self.results)
            rows[0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                breakdown(self.truth, rows, self.content)
