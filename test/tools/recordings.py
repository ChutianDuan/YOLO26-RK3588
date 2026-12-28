"""Decode final multi-video AVIs and reconcile their contents with native counters."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

from edgevision.experiment_reports import report
from edgevision.measurements import read_object
from edgevision.scenarios import RUNS


def reconcile(probe: dict, stats: dict) -> dict:
    """Check decoded frames as well as the AVI index, time base and geometry."""
    if len(probe["streams"]) != 1:
        raise ValueError("expected a single MJPEG stream")
    stream = probe["streams"][0]
    size = (stats["width"], stats["height"])
    if stream["codec_name"] != "mjpeg" or (stream["width"], stream["height"]) != size:
        raise ValueError("recording format or size differs from the source")
    count = int(stream["nb_read_frames"])
    if (count <= 0 or count != int(stream["nb_frames"]) or count != stats["recorded_frames"]
            or count != stats["output_frames"] or stats["record_error"] or stats["output_error"]):
        raise ValueError("recording incomplete or frame count mismatch")
    rate = Fraction(stream["r_frame_rate"])
    seconds = float(probe["format"]["duration"])
    if (rate <= 0 or not math.isclose(float(rate), stats["source_fps"], rel_tol=1e-6)
            or not math.isclose(seconds, count / float(rate), abs_tol=0.00001)):
        raise ValueError("recording cadence or duration differs from output timeline")
    repeated = stats["repeated_frames"]
    if type(repeated) is not int or not 0 <= repeated < count:
        raise ValueError("invalid count of repeated frames")
    return {"width": size[0], "height": size[1], "fps": str(rate), "seconds": seconds,
            "decoded": count, "repeated": repeated, "distinct_source_indices": count - repeated}


def decode(path: Path, stats: dict) -> dict:
    """ffprobe -count_frames decodes frames. A readable container header alone is insufficient."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a local AVI file")
    command = ["/usr/bin/ffprobe", "-v", "error", "-threads", "1", "-f", "avi",
               "-protocol_whitelist", "file", "-count_frames", "-show_entries",
               "stream=codec_name,width,height,nb_frames,nb_read_frames,r_frame_rate:format=duration",
               "-of", "json", str(path)]
    check = subprocess.run(command, text=True, capture_output=True, timeout=600, check=True)
    if check.stderr.strip():
        raise ValueError("decoder reported errors: " + check.stderr[:300])
    result = reconcile(json.loads(check.stdout), stats)
    with path.open("rb") as src:
        result["sha256"] = hashlib.file_digest(src, "sha256").hexdigest()
    return result


def verify(runs: Path, run_id: str) -> dict:
    record = report(run_id, runs)
    if (record["kind"] != "multi-video" or record["status"] != "completed"
            or not record["params"]["record"]):
        raise ValueError("select a completed multi-video run with recording enabled")
    directory = runs.resolve() / run_id / "output"
    if directory.is_symlink():
        raise ValueError("invalid output directory")
    summary = read_object(directory / "summary.json")
    meta = read_object(directory / "metadata.json")
    if (not meta["record_requested"] or not 1 <= meta["channels"] <= 4
            or len(summary["channels"]) != meta["channels"] or summary["status"] not in {"completed", "stopped"}):
        raise ValueError("unexpected channel count or incomplete run")
    rows = []
    for i, stats in enumerate(summary["channels"]):
        stream = directory / f"stream_{i}"
        if stream.is_symlink() or stats["channel_id"] != i:
            raise ValueError("incorrect channel directory or number")
        rows.append(decode(stream / "annotated.avi", stats))
    return {"run_id": run_id, "channels": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(set(args.ids)) != len(args.ids):
        parser.error("duplicate run IDs")
    data = [verify(args.runs, run_id) for run_id in args.ids]
    rendered = json.dumps(data, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            out.write(rendered + "\n")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
