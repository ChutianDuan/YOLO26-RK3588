"""Cross-check published, rounded README values against the underlying board trials."""

import csv
import json
from statistics import median
import unittest

from edgevision import ROOT
from test.tools.pipeline_report import grouped

RESULTS = ROOT / "handbook/results"


class ReadmeEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (RESULTS / "matrices.csv").open(encoding="utf-8", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")
        cls.tables = [tuple(part.strip() for part in line.split("|")[1:-1])
                      for line in cls.readme.splitlines()
                      if line.startswith("|") and line.endswith("|")]

    def groups(self, matrix: str) -> dict[tuple, list[dict]]:
        return grouped([r for r in self.rows if r["matrix"] == matrix], matrix)

    def test_core_load_and_latency(self) -> None:
        for (schedule, reid), trials in self.groups("dual-schedule").items():
            def mid(key: str) -> str:
                return f"{median(float(r[key]) for r in trials):.2f}"

            loads = " / ".join(mid(f"npu{i}_percent") for i in range(3))
            self.assertIn(({"shared": "共享", "dedicated": "独占"}[schedule], "开" if reid else "关",
                           mid("detection_fps"), mid("detection_p99_ms"), loads, mid("cpu_percent") + "%"),
                          self.tables)

    def test_ten_minutes_count_frames_and_dispatches_in_the_right_window(self) -> None:
        row, = [r for r in self.rows if r["matrix"] == "dual-soak"]
        self.assertEqual((row["status"], row["window_complete"]), ("completed", "true"))
        self.assertEqual(float(row["window_seconds"]), 600)
        self.assertEqual(json.loads(row["params"])["warmup_seconds"], 10)
        actual, offered = int(row["detected_frames"]), int(row["valid_frames"])
        cores = json.loads(row["cores"])
        counts = [cores["core_detections"][str(i)] for i in range(3)]
        self.assertEqual(sum(counts), actual)
        self.assertIn(" / ".join(f"{count:,}" for count in counts) + " 次检测", self.readme)
        self.assertIn(f"{actual:,} / {offered:,} 帧", self.readme)
        self.assertIn(f"合计 {actual / 600:.2f} FPS", self.readme)
        self.assertIn(f"P99 为 {float(row['detection_p99_ms']):.2f} ms", self.readme)
        runs = [c["osnet_runs"] for c in cores["summary"]]
        self.assertEqual(runs[:2], [0, 0])
        self.assertGreater(runs[2], 0)
        self.assertIn(f"Core 2 还执行了 {runs[2]:,} 次 OSNet", self.readme)
        intervals = json.loads((RESULTS / "dual-soak.json").read_text(encoding="utf-8"))
        self.assertEqual(intervals["run_id"], row["run_id"])
        self.assertEqual(intervals["samples_sha256"], row["samples_sha256"])
        self.assertEqual(len(intervals["intervals"]), 10)
        self.assertEqual(sum(i["detected_frames"] for i in intervals["intervals"]), actual)
        for channel in json.loads(row["channels"]):
            self.assertEqual(sum(i["detections_by_channel"][channel["id"]] for i in intervals["intervals"]),
                             channel["detected_frames"])

    def test_dma_probes_observe_rga_submission_and_input_lifetime(self) -> None:
        data = json.loads((RESULTS / "hardware.json").read_text(encoding="utf-8"))
        probes = [trial for trial in data["dma_chain"] if trial["rga_observation"] == "improcess"]
        self.assertTrue(probes)
        for trial in probes:
            self.assertEqual(len({row["source"] for row in trial["results"]}), 2)
            for row in trial["results"]:
                frames = row["compared_frames"]
                self.assertEqual((row["direct_inputs_set_calls"], row["direct_pixel_cpu_read_windows"]), (0, 0))
                self.assertEqual((row["rknn_fd_imports"], row["rknn_fd_releases"]), (1, 1))
                self.assertEqual((row["rga_sync_nv12_rgb"], row["rknn_fd_bindings"]), (frames, frames))
                self.assertEqual(row["control_inputs_set_calls"], frames)
                self.assertEqual(row["control_rgb_bytes"], frames * 640 * 640 * 3)
                self.assertIn(f"{frames} 次 RGA 同步转换、1 次 RKNN 导入、{frames} 次绑定、1 次释放", self.readme)
                self.assertIn(f"{row['control_rgb_bytes'] / 2**20:.3f} MiB", self.readme)

    def test_rknn_input_timings(self) -> None:
        for source, matrix in (("交通回放", "dma-replay"), ("USB 实摄", "dma-camera")):
            for (copy,), trials in self.groups(matrix).items():
                latency = " / ".join(f"{median(r['stages']['npu_input'][p] for r in trials):.3f}"
                                     for p in ("p50", "p95"))
                p99, cpu, fps = [median(float(r[k]) for r in trials)
                                 for k in ("detection_p99_ms", "cpu_percent", "detection_fps")]
                self.assertIn((source, "CPU 上传" if copy else "FD 绑定", latency,
                               f"{p99:.2f}", f"{cpu:.2f}%", f"{fps:.2f}"), self.tables)

    def test_dual_ptq_quality_and_real_coverage(self) -> None:
        archive = json.loads((RESULTS / "reference.json").read_text())
        labels = {"FP16": "FP16", "混合量化": "混合 INT8 / FP16", "INT8": "INT8"}
        for detector in archive["sections"]["dual"]:
            values = {k: median(v) for k, v in detector["values"].items()}
            self.assertIn((labels[detector["name"]], f"{values['dense_recall']:.2%}",
                           f"{values['detection_fps']:.2f}", f"{values['detection_p99_ms']:.2f}",
                           f"{values['recall']:.2%}", f"{values['local_idf1']:.4f}",
                           f"{values['global_idf1']:.4f}"), self.tables)
        coverage = json.loads((RESULTS / "coverage.json").read_text())
        for model in coverage["models"]:
            self.assertTrue(all(t["changed_person_arrays"] == t["tp_delta_on_covered"] == 0
                                for t in model["dual"]))
            if model["model"] == "yolo26s_coco_fp16":
                loss = median(t["reference_tp_on_missing"] for t in model["dual"])
                self.assertIn(f"{loss:,.0f} 个", self.readme)
            else:
                self.assertTrue(all(t["missing_labels"] == 0 for t in model["dual"]))

    def test_ptq_model_sizes_accuracy_and_fps(self) -> None:
        models = json.loads((RESULTS / "ptq.json").read_text())["models"]
        self.assertEqual(len(models), 3)
        for m in models:
            row, = [r for r in self.tables if f"results/accuracy-{m['model']}.json)" in r[0]]
            self.assertEqual(row[1:], (
                f"{m['bytes'] / 1024 ** 2:.2f} MiB", f"{m['map50']:.4f}", f"{m['map50_95']:.4f}",
                f"{m['f1']:.4f}", f"{m['fps_median']:.3f}（{m['fps_min']:.2f}–{m['fps_max']:.2f}）",
            ))
