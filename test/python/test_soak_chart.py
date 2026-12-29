"""Verify the public minute chart and its input checks without using private camera logs."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from edgevision import ROOT
from test.tools.soak_chart import render


RESULTS = ROOT / "handbook/results"
CHART = ROOT / "test/analysis/soak.svg"


class SoakChart(unittest.TestCase):
    def test_published_svg_and_all_sixty_values(self) -> None:
        svg = render(RESULTS)
        self.assertEqual(svg, CHART.read_text(encoding="utf-8"))
        expected = []
        for name in ("single-soak", "dual-soak"):
            report = json.loads((RESULTS / f"{name}.json").read_bytes())
            self.assertIn(report["run_id"], svg)
            self.assertIn(report["clock"], svg)
            minutes = report["intervals"]
            expected.extend(sum(m["detections_by_channel"]) / 60 for m in minutes)
            expected.extend(m["latency_ms"]["p99"] for m in minutes)
            expected.extend(m["resources"]["temperature_peak_c"] for m in minutes)
        chart = ElementTree.fromstring(svg)
        self.assertEqual(len(chart.findall(".//{*}polyline")), 6)
        self.assertEqual([float(c.get("data-value")) for c in chart.findall(".//{*}circle")], expected)

    def test_reject_mismatched_reports_and_matrix(self) -> None:
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with (RESULTS / "matrices.csv").open(encoding="utf-8", newline="") as stream:
                rows = [row for row in csv.DictReader(stream) if row["matrix"] in ("single-soak", "dual-soak")]
            matrix = directory / "matrices.csv"
            with matrix.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            for name in ("single-soak.json", "dual-soak.json"):
                (directory / name).write_bytes((RESULTS / name).read_bytes())
            path = directory / "dual-soak.json"
            report = json.loads(path.read_bytes())
            first, *rest = report["intervals"]
            bad_minutes = [
                {"seconds": 59}, {"start_seconds": 60}, {"detection_fps": 60},
                {"detections_by_channel": first["detections_by_channel"][::-1]},
                {"latency_ms": first["latency_ms"] | {"count": 1}},
                {"latency_ms": first["latency_ms"] | {"p99": -1}},
                {"resources": first["resources"] | {"temperature_peak_c": 100}},
                {"resources": first["resources"] | {"sample_counts": {"temperature_peak_c": 1}}},
            ]
            bad_reports = [{"run_id": "unknown"}, {"clock": "arrival"}, {"window_seconds": 599},
                           {"prediction_sha256": "0" * 64}, {"samples_sha256": "0" * 64}, {"intervals": rest}]
            bad_reports.extend({"intervals": [first | change, *rest]} for change in bad_minutes)
            for i, change in enumerate(bad_reports):
                with self.subTest(case=i), self.assertRaises(ValueError):
                    path.write_text(json.dumps(report | change), encoding="utf-8")
                    render(directory)
            path.write_bytes((RESULTS / path.name).read_bytes())
            self.assertEqual(render(directory), CHART.read_text(encoding="utf-8"))
            with matrix.open("a", encoding="utf-8", newline="") as stream:
                csv.DictWriter(stream, fieldnames=list(rows[0])).writerow(rows[0])
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                render(directory)

    def test_cli_refuses_existing_output(self) -> None:
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "chart.svg"
            target.write_bytes(b"keep")
            cmd = [sys.executable, "-B", "-m", "test.tools.soak_chart", RESULTS, "--output", target]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(target.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
