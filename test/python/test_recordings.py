"""Counter consistency tests, independent of devices and media files."""
import unittest

from test.tools.recordings import reconcile


class RecordingCounters(unittest.TestCase):
    def setUp(self) -> None:
        self.stats = dict(width=800, height=600, recorded_frames=300, output_frames=300,
                          source_fps=30000 / 1001, repeated_frames=20, record_error="", output_error="")
        self.stream = dict(codec_name="mjpeg", width=800, height=600, r_frame_rate="30000/1001",
                           nb_read_frames="300", nb_frames="300")
        self.probe = {"streams": [self.stream], "format": {"duration": "10.010000"}}

    def test_frame_count_includes_duplicates(self) -> None:
        result = reconcile(self.probe, self.stats)
        self.assertEqual(result["decoded"], 300)
        self.assertEqual(result["distinct_source_indices"], 280)
        self.assertEqual(result["fps"], "30000/1001")

    def test_bad_index_truncation_time_and_geometry_are_not_accepted(self) -> None:
        for key, value in (("nb_frames", "301"), ("nb_read_frames", "299"), ("r_frame_rate", "30/1"),
                           ("height", 602), ("codec_name", "h264")):
            with self.subTest(field=key), self.assertRaises(ValueError):
                reconcile({**self.probe, "streams": [{**self.stream, key: value}]}, self.stats)
        for key, value in (("output_frames", 301), ("record_error", "late"), ("repeated_frames", 300)):
            with self.subTest(field=key), self.assertRaises(ValueError):
                reconcile(self.probe, {**self.stats, key: value})
        with self.assertRaisesRegex(ValueError, "duration"):
            reconcile({**self.probe, "format": {"duration": "10.03"}}, self.stats)
