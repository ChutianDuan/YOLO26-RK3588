"""Exercise CLI preflight without opening camera, RKNN or DMA descriptors."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def rejected(command: list[str], message: str) -> None:
    result = subprocess.run(command, capture_output=True, text=True, timeout=6)
    if result.returncode != 1 or message not in result.stderr:
        raise AssertionError((command, result.returncode, message, result.stderr))


def main(binary: str, benchmark: str) -> None:
    with tempfile.TemporaryDirectory(prefix="vision-dual-cli-") as tmp:
        root = Path(tmp)
        project = Path(__file__).resolve().parents[2]
        config = str(project / "yolo_run/config/camera_coco640.yaml")
        model = str(project / "yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn")
        assets = ["--config", config, "--model", model]
        source = root / "manifest.jsonl"
        source.write_text("", encoding="utf-8")
        out = root / "output"
        common = [binary, "--replay", str(source), "--replay", str(source), "--output-dir", str(out)]
        # Both commands must resolve their explicit read-only assets before
        # rejecting the empty replay / missing image, without touching hardware.
        bench = [benchmark, str(root / "absent.jpg"), "1"]
        rejected([*common, *assets], "empty replay manifest")
        rejected([*bench, *assets], "cannot read benchmark image")
        rejected([*bench, str(root / "report.json"), *assets], "cannot read benchmark image")
        if (root / "report.json").exists():
            raise AssertionError("benchmark created a report during preflight")
        traffic = str(project / "yolo_run/config.yaml")
        weights = str(project / "yolo_model_rknn/yolo26s_800x608/yolo26s_800x608_int8.rknn")
        rejected([*bench, "--config", traffic, "--model", weights], "cannot read benchmark image")
        unusable = root / "traffic.yaml"
        unusable.write_text("\n".join(
            "model_path: missing.rknn" if line.startswith("model_path:") else
            "labels_path: " + str(project / "yolo_run/deploy/classes.json") if line.startswith("labels_path:") else line
            for line in Path(traffic).read_text().splitlines()) + "\n")
        rejected([*bench, "--config", str(unusable)], "model unavailable")
        rejected([*bench, "--config", str(unusable), "--model", weights], "cannot read benchmark image")
        rejected([*common, "--config", traffic, "--model", weights], "COCO640 split")
        for command in (common, bench):
            rejected([*command, "--config", str(root / "missing.yaml")], "config unavailable")
            rejected([*command, "--config", config, "--config", config], "duplicate option")
            rejected([*command, "--config", str(project / "configs/models/coco_e2e.yaml")], "COCO640 split")
            rejected([*command, "--model", str(root / "missing.rknn")], "YOLO model unavailable")
            rejected([*command, "--model"], "missing value")
        for value in ("-1", "31", "2.5", "NaN", "0junk", "4294967296"):
            rejected([*common, "--web-fps", value], "--web-fps")
        rejected([*common, "--web-fps", "1", "--web-fps", "2"], "duplicate option")
        for value in ("-1", "0", "19", "501", "20.0", "NaN", "47ms", "4294967296"):
            rejected([*common, "--osnet-interval-ms", value], "--osnet-interval-ms")
        rejected([*common, "--osnet-interval-ms", "20", "--osnet-interval-ms", "40"], "duplicate option")
        for value in ("20", "47", "500"):
            rejected([*common, "--osnet-interval-ms", value], "empty replay manifest")
        for value in ("-1", "0", "9", "1.0", "2x", "4294967296"):
            rejected([*common, "--osnet-queue-depth", value], "--osnet-queue-depth")
        rejected([*common, "--osnet-queue-depth", "2", "--osnet-queue-depth", "3"], "duplicate option")
        for value in ("1", "3", "8"):
            rejected([*common, "--osnet-queue-depth", value], "empty replay manifest")
        rejected([*common, "--sync-tolerance-ms", "-1"], "--sync-tolerance-ms")
        rejected([*common, "--sync-tolerance-ms", "nan"], "--sync-tolerance-ms")
        rejected([*common, "--schedule", "mixed"], "shared or dedicated")
        rejected([*common, "--osnet-model", str(root / "missing.rknn")], "OSNet model unavailable")
        rejected([*common, "--benchmark-seconds", "inf"], "duration")
        rejected([binary, "--device", "/dev/null", "--device", "/dev/null"], "different USB cameras")
        rejected([binary, "--device", "/dev/null", "--replay", str(source)], "exactly two")
        os.environ["DISPLAY"] = os.environ["WAYLAND_DISPLAY"] = ""
        rejected([*common, "--preview", "on"], "preview needs a graphical session")
        rejected([*common, "--web-fps", "30"], "empty replay manifest")
        info = {"type": "mjpeg_fixture", "width": 640, "height": 480}
        source.write_text(json.dumps(info) + "\n", encoding="utf-8")
        rejected(common, "800x600 MJPEG")
        info.update(width=800, height=600)
        source.write_text(json.dumps(info) + "\n", encoding="utf-8")
        rejected(common, "has no frames")
        source.write_text(json.dumps(info) + '\n{"timestamp_ms":-0.1}\n', encoding="utf-8")
        rejected(common, "invalid replay clock")
        if out.exists():
            raise AssertionError("preflight created an output directory")
        out.mkdir()
        rejected(common, "must name a new directory")
        for seconds in ("0", "nan", "601", "-1", "2secs"):
            rejected([benchmark, "image.jpg", seconds], "measurement duration")
        original = source.read_bytes()
        rejected([benchmark, "image.jpg", "1", str(source)], "report path must be new")
        rejected([*bench, str(source), *assets], "report path must be new")
        dangling = root / "dangling.json"
        dangling.symlink_to(root / "must-not-exist")
        rejected([*bench, str(dangling), *assets], "report path must be new")
        rejected([*bench, "--unknown", str(root / "other.json")], "unknown option")
        if source.read_bytes() != original:
            raise AssertionError("benchmark overwrote existing input")


if __name__ == "__main__":
    main(*sys.argv[1:])
