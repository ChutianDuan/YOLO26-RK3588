"""Offline tests for the balanced collection protocol. No representative timing data."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from test.tools import dual_series as series


class Series(unittest.TestCase):
    def test_positions_and_neighbours(self) -> None:
        self.assertEqual(set(series.ORDER), {"".join(pair) for pair in permutations(series.GROUPS)})
        for slot in range(3):
            self.assertEqual(set(Counter(row[slot] for row in series.ORDER).values()), {2})
        neighbours = Counter(pair for row in series.ORDER for pair in zip(row, row[1:]))
        self.assertEqual(len(neighbours), 6)
        self.assertEqual(set(neighbours.values()), {2})

    def test_cli_compatibility(self) -> None:
        args = ["camera_multi_live", "--output-dir", "original", "--config", "coco.yaml", "--model", "int8", "--web-fps", "0",
                "--osnet-interval-ms", "100", "--osnet-queue-depth", "8", "--osnet-model", "fp16", "--reid", "on"]
        for code in series.GROUPS:
            command = series._command({"command": args}, Path("snapshot"), code, Path("test"))
            self.assertEqual(command[:3], ["snapshot", "--output-dir", "test/output"])
            self.assertEqual(command[-4:], args[-4:])
            if code == "B":
                self.assertNotIn("--web-fps", command)
                self.assertNotIn("--model", command)
                self.assertNotIn("--config", command)
                self.assertNotIn("--osnet-interval-ms", command)
                self.assertNotIn("--osnet-queue-depth", command)
            else:
                self.assertEqual(command[command.index("--web-fps")+1], "8" if code == "W" else "0")
        self.assertEqual(args[2], "original")

    def test_refuses_unsealed_data(self) -> None:
        with tempfile.TemporaryDirectory() as path, self.assertRaises(ValueError):
            series.analyze(Path(path))

    def test_chart_contains_each_measurement(self) -> None:
        runs = {f"{i}-{g}": {"channels": [{"detection_ms": {"p99": i+j}} for j in range(2)]}
                for g in series.GROUPS.values() for i in range(1, 7)}
        root = ET.fromstring(series.plot({"runs": runs}))
        self.assertEqual(len(root.findall(".//{*}polyline")), 6)
        self.assertEqual(len(root.findall(".//{*}circle/{*}title")), 36)
