"""Numerical unit tests for the optional vision-role calibration tool. No physical survey."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from edgevision.calibrate import calibrate, fit
from edgevision.ground import GroundMap


def survey() -> dict:
    # Analytic coordinates exercise the projection contract only.
    pixels = [(100, 60), (580, 50), (590, 490), (130, 510), (290, 395), (310, 230)]
    cameras = []
    for mirror in (False, True):
        points = []
        for x, y in pixels:
            u = ((800 - x) if mirror else x) / (100 + .1*y)
            v = (600 - y) / (100 + .1*y)
            points.append([x, y, u, v])
        cameras.append({"fit": points[:4], "check": points[4:]})
    return {"run_id": "unit", "unit": "m", "image_size": [800, 600], "bounds": [0, 0, 8, 6],
            "cameras": cameras}


class SurveyTests(unittest.TestCase):
    def test_two_known_projective_maps(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, proposal, accepted = root / "survey.json", root / "proposal.json", root / "accepted.json"
            source.write_text(json.dumps(survey()))
            candidate = calibrate(source, proposal)
            self.assertFalse(candidate["verified"])
            with self.assertRaisesRegex(ValueError, "verified"):
                GroundMap.read(proposal)
            with self.assertRaises(FileExistsError):
                calibrate(source, proposal)
            with self.assertRaises(FileNotFoundError):
                calibrate(source, accepted, accept_max_error_m=.001, runs=root)
            (root / "unit").mkdir()
            metadata = root / "unit/run.json"
            for kind, state in (("image", "completed"), ("dual-replay", "partial"), ("dual-replay", "completed")):
                metadata.write_text(json.dumps({"run_id": "unit", "origin": "native", "kind": kind, "status": state}))
                if kind == "image" or state == "partial":
                    with self.assertRaisesRegex(ValueError, "completed native dual"):
                        calibrate(source, accepted, accept_max_error_m=.001, runs=root)
                    self.assertFalse(accepted.exists())
            result = calibrate(source, accepted, accept_max_error_m=.001, runs=root)
            self.assertEqual([camera["check"]["count"] for camera in result["errors"]], [2, 2])
            self.assertTrue(all(camera["check"]["max_m"] < 1e-5 for camera in result["errors"]))
            model = GroundMap.read(accepted)
            self.assertEqual(model.project(0, 300, 200), (2.5, 3.333))
            self.assertEqual(model.project(1, 500, 200), (2.5, 3.333))
            self.assertEqual(accepted.stat().st_mode & 0o777, 0o600)

    def test_held_out_residual_is_never_used_for_fitting(self) -> None:
        data = survey()
        previous = fit(data)
        data["cameras"][1]["check"][0][2] += 1
        candidate = fit(data)
        self.assertEqual(previous["image_to_floor"], candidate["image_to_floor"])
        self.assertAlmostEqual(candidate["errors"][1]["check"]["max_m"], 1., places=5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "survey.json"
            out = Path(folder) / "rejected.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "camera 1 check maximum"):
                calibrate(path, out, accept_max_error_m=.01)
            self.assertFalse(out.exists())

    def test_disjoint_and_nondegenerate(self) -> None:
        for problem in ("repeated", "short", "out-of-bounds", "collinear", "no-check"):
            data = survey()
            plane = data["cameras"][0]
            if problem == "repeated":
                plane["check"].append(plane["fit"][0])
            if problem == "short":
                plane["fit"].pop()
            if problem == "out-of-bounds":
                plane["fit"][0][1] = 700
            if problem == "collinear":
                for point in plane["fit"]:
                    point[0] = 5
            if problem == "no-check":
                plane["check"].clear()
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, "camera 0"):
                fit(data)


if __name__ == "__main__":
    unittest.main()
