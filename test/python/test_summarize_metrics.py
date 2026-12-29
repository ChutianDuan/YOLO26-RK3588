"""Exercise the CSV reader, including projections from older board experiments."""
from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stderr
import csv
import io
import json
from pathlib import Path
import re
from statistics import median
import tempfile
import unittest

from edgevision import ROOT
from test.tools.pipeline_report import grouped
from test.tools.summarize_metrics import main, render


RESULTS = ROOT / "handbook/results"


def trials(matrix: str, source: str = "matrices.csv") -> list[dict]:
    with (RESULTS / source).open(encoding="utf-8", newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["matrix"] == matrix]


class MatrixSummary(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "experiment.csv"
        self.rows = trials("dma-replay")

    def write(self, rows: list[dict]) -> None:
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_public_report_is_reproducible_and_retains_exclusions(self) -> None:
        files = sorted(RESULTS.glob("*.csv"))
        content = render(files[::-1])
        self.assertEqual(content.encode(), (ROOT / "test/analysis/matrices.md").read_bytes())
        self.assertIn("| `matrices.csv` | 32 | 32 | 185 | 180 | 180 | 4 | 1 | 0 | 145 |", content)
        self.assertIn("| `overload-before.csv` | 1 | 1 | 3 | 1 | 0 | 2 | 0 | 0 | 0 |", content)
        self.assertIn("13.275（12.800–14.600）", content)
        for row in trials("multi-output"):
            self.assertIn(f"`{row['run_id']}` | {row['status']} |", content)
        self.assertIn("| 1, 4, 5, 8 | `cpu_copy=false`", content)
        self.assertIn("| 2, 7, 10, 15 | 计量窗 | 60.88 | 69.35 / 70.90 / 71.45 | 140.85 | SoC | 45.31 |", content)

        # A fresh generation could be internally consistent but still miss a
        # batch or double-count a repeat. Reconcile the displayed indices
        # directly with each CSV, including excluded observations.
        indices = defaultdict(list)
        for path in files:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    indices[row["batch"]].append(row["index"])
        parts = re.split(r'^<a id="batch-([0-9a-f]+)"></a>$', content, flags=re.MULTILINE)
        self.assertCountEqual(parts[1::2], indices.keys())
        for uid, section in zip(parts[1::2], parts[2::2], strict=True):
            groups = re.findall(r"^\| ([0-9, ]+) \| `", section, flags=re.MULTILINE)
            self.assertCountEqual([n for group in groups for n in group.split(", ")], indices[uid], uid)

    def test_published_deltas_compare_the_same_repeat(self) -> None:
        article = (ROOT / "test/analysis/README.md").read_text(encoding="utf-8")
        for name, base, candidate, stages in (
            ("dual-schedule", ("dedicated", True), ("shared", True), ("queue", "rknn_run")),
            ("dma-replay", (True,), (False,), ("npu_input", "npu_run"))
        ):
            groups = grouped(trials(name), name)
            for key in ("detection_fps", "detection_p99_ms", "cpu_percent", "rss_peak_mib", *stages):
                values = []
                for group in (base, candidate):
                    self.assertEqual([r["repeat"] for r in groups[group]], ["1", "2", "3", "4"])
                    values.append([r["stages"][key]["p50"] if key in stages else float(r[key])
                                   for r in groups[group]])
                a, b = values
                delta = [y - x for x, y in zip(a, b, strict=True)]
                line = (f"| {name} | `{key}` | {median(a):.3f} | {median(b):.3f} | "
                        f"{median(delta):+.3f} | {min(delta):+.3f} 至 {max(delta):+.3f} |")
                self.assertIn(line, article.splitlines())

    def test_batch_links_still_resolve_with_a_second_copy_of_the_matrix_definition(self) -> None:
        # Both real batches carry the name multi-avc but used different binaries.
        old = trials("multi-avc", "multi-initial.csv")
        new = trials("multi-avc")
        self.write(old)
        other = self.path.with_name("another.csv")
        self.path.rename(other)
        self.write(new)
        content = render([self.path, other])
        self.assertEqual(content, render([other, self.path]))
        for group in (old, new):
            uid = group[0]["batch"]
            anchor = f'<a id="batch-{uid}"></a>'
            self.assertEqual(content.count(anchor), 1)
            section = content.split(anchor)[1].split('<a id="batch-')[0]
            self.assertIn("### multi-avc", section)
            self.assertIn(f"批次 `{uid}`", section)

    def test_warmup_variation_is_visible_and_never_pooled(self) -> None:
        rows = trials("ptq", "ptq.csv")
        params = json.loads(rows[0]["params"])
        rows[0]["supplemental"] = json.dumps({"warmup_seconds": 3})
        self.write(rows)
        content = render([self.path])
        self.assertIn(f"| 1 | `model={params['model']} warmup_seconds=3`", content)
        rows[0]["params"] = json.dumps(params | {"warmup_seconds": 2})
        self.write(rows)
        with self.assertRaisesRegex(ValueError, "warmup_seconds"):
            render([self.path])

    def test_thermal_sensors_are_separate_and_missing_load_is_not_zero(self) -> None:
        details = json.loads(self.rows[0]["supplemental"])
        self.rows[0]["supplemental"] = json.dumps(details | {"thermal_sensor": "highest_readable_zone"})
        self.rows[0]["npu0_percent"] = ""
        self.write(self.rows)
        text = render([self.path])
        self.assertIn("| 4, 5, 8 | `cpu_copy=false`", text)
        self.assertNotIn("| 1, 4, 5, 8 |", text)
        sensor, = [line for line in text.splitlines() if "| 所有可读温区 |" in line]
        self.assertIn("| — / ", sensor)

    def test_grouping_keeps_different_inputs_binaries_and_settings_separate(self) -> None:
        for key, changes in (("params", {"sample_ms": 500}), ("environment", {"kernel": "different"}),
                             ("assets_sha256", {"binary": "a" * 64}), ("inputs", {"jpeg_sequence_sha256": "b" * 64})):
            rows = [dict(r) for r in self.rows]
            value = json.loads(rows[0][key])
            (value[0] if isinstance(value, list) else value).update(changes)
            rows[0][key] = json.dumps(value, separators=(",", ":"), sort_keys=True)
            self.write(rows)
            with self.subTest(field=key):
                text = render([self.path])
                self.assertIn("| 4, 5, 8 |", text)
                self.assertIn("| 2, 3, 6, 7 |", text)
                self.assertNotIn("| 1, 4, 5, 8 |", text)

    def test_incomplete_batches_and_unverified_results(self) -> None:
        partial = [r | {"batch_status": "partial", "executed_count": "7"} for r in self.rows[:-1]]
        self.write(partial)
        text = render([self.path])
        self.assertNotIn("2, 3, 6, 7", text)
        self.assertIn("执行 7/8", text)
        self.assertIn("30.100", text)  # Retain a complete observation in an interrupted batch.
        for row in self.rows:
            del row["post_run_verified"]
        self.write(self.rows)
        text = render([self.path])
        self.assertIn("缺少运行后核验", text)
        self.assertNotIn("30.100", text)
        self.assertIn("| `experiment.csv` | 1 | 1 | 8 | 8 | 0 |", text)

    def test_no_promotion_of_failed_checks_or_missing_quantiles(self) -> None:
        self.rows[0]["warning_count"] = "1"
        self.rows[1]["post_run_verified"] = "false"
        self.rows[2]["detection_p99_ms"] = ""
        self.write(self.rows)
        text = render([self.path])
        self.assertIn("退出码、测量错误或警告", text)
        self.assertIn("运行后核验失败", text)
        self.assertIn("| 3, 6, 7 | `cpu_copy=true` | 30.100（30.100–30.100） | — |", text)

    def test_malformed_or_inconsistent_rows_fail_with_context(self) -> None:
        for key, value in (
            ("schema_version", "2"), ("index", "2"), ("repeat", "5"),
            ("run_id", self.rows[1]["run_id"]), ("planned_count", "7"),
            ("finished_at", self.rows[1]["finished_at"]), ("started_at", "broken"),
            ("params", '{"model":"a|b"}'), ("environment", "{}"), ("inputs", "[]"),
            ("assets_sha256", "{}"), ("clock", "file_wall"), ("window_seconds", "19"),
            ("detection_fps", "0"), ("detection_coverage", "0"), ("quality_count", "1"),
            ("post_run_verified", "yes"), ("detection_p50_ms", "1000"),
            ("detection_p99_ms", "nan"), ("cpu_percent", "inf"), ("rss_peak_mib", "-1"),
            ("temperature_peak_c", "nan"), ("npu2_percent", "101"), ("npu0_percent", "-0.1"),
            ("resource_scope", "future"), ("supplemental", '{"thermal_sensor":"unknown"}')
        ):
            with self.subTest(field=key):
                self.write([self.rows[0] | {key: value}, *self.rows[1:]])
                with self.assertRaisesRegex(ValueError, "experiment.csv"):
                    render([self.path])
        self.write(self.rows)
        with self.assertRaisesRegex(ValueError, "重复输入"):
            render([self.path, self.path])
        with self.assertRaisesRegex(ValueError, "run_id"):
            render([self.path, RESULTS / "matrices.csv"])

    def test_inconsistent_core_counts_and_prediction_hashes(self) -> None:
        models = trials("ptq", "ptq.csv")
        details = json.loads(models[0]["cores"])
        details["summary"][0]["frames"] += 1
        models[0]["cores"] = json.dumps(details)
        self.write(models)
        with self.assertRaisesRegex(ValueError, "model_fps"):
            render([self.path])
        rows = trials("dual-ptq")
        rows[0]["prediction_sha256"] = json.dumps({"events": "0" * 64})
        self.write(rows)
        with self.assertRaisesRegex(ValueError, "prediction_sha256"):
            render([self.path])

    def test_replay_without_a_common_window_and_inconsistent_channels(self) -> None:
        rows = trials("dual-ptq")
        self.write([rows[0] | {"window_seconds": ""}, *rows[1:]])
        self.assertIn("缺少共同计量时长", render([self.path]))
        channels = json.loads(rows[0]["channels"])
        channels[0]["detected_frames"] -= 1
        self.write([rows[0] | {"channels": json.dumps(channels)}, *rows[1:]])
        with self.assertRaisesRegex(ValueError, "channels"):
            render([self.path])

    def test_cli_can_check_but_never_overwrite(self) -> None:
        self.write(self.rows)
        result = self.path.with_suffix(".md")
        new = [str(self.path), "--output", str(result)]
        check = [str(self.path), "--check", str(result)]
        self.assertEqual(main(new), 0)
        self.assertEqual(main(check), 0)
        result.write_bytes(b"stale")
        for args in (new, check):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(result.read_bytes(), b"stale")
