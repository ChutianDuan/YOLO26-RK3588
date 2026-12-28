"""Attach a small, manually inspected annotation set to the legacy handoff fixture."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from edgevision.models import sha256_file
from edgevision.quality_io import replay_hashes


# The JPEGs and original manifests stay in their existing local directory.
# Annotations cover the main figure only. Camera B's first image is the
# mirror/resize of camera A's image, not another view from a physical camera.
FILES = {
    "a/manifest.jsonl": "2e0e57da61c87334255df78af1bcbff55496f8408570069972705e732bef2f16",
    "b/manifest.jsonl": "fe3d5d3f868f9c295d14290f758fab28cff37797ca13e877055bba158015e4a4",
    "a/blank.jpg": "8d8108a38818814a5aae20009fe8c601e0d5f103ca33fbeb310bf27d2744e8bb",
    "b/blank.jpg": "8d8108a38818814a5aae20009fe8c601e0d5f103ca33fbeb310bf27d2744e8bb",
    "a/person.jpg": "1ac6ba05fdf39a0c317cc4ef2e3a8b9020a0e32c19940d739d9fc75253018834",
    "b/person.jpg": "d4f291eb39be7c86e1a24210475dd575dd0ea1928bc2bb2ab41de2c7ef8abd7b",
    "b/other.jpg": "7b684a68e6a38cb484cd03091227e718967c5a54ea78c1e81736d0c4342da331",
}
ANNOTATIONS = {
    "a/person.jpg": ("A", [313, 145, 429, 442]),
    "b/person.jpg": ("A", [427, 151, 527, 410]),
    "b/other.jpg": ("B", [134, 168, 202, 435]),
}


def prepare(fixture: Path, output: Path) -> None:
    """Produce identity labels and crop coordinates, never modifying the fixture."""
    for name, expected in FILES.items():
        if sha256_file(fixture / name) != expected:
            raise ValueError(f"fixture mismatch for {name}")
    frames = []
    sources = []
    for camera, folder in enumerate(("a", "b")):
        manifest = fixture / folder / "manifest.jsonl"
        digest, sequence = replay_hashes(manifest)
        sources.append({"camera_id": camera, "width": 800, "height": 600,
                        "manifest_sha256": digest, "jpeg_sequence_sha256": sequence})
        with manifest.open(encoding="utf-8") as stream:
            next(stream)  # hash-checked metadata
            for line in stream:
                row = json.loads(line)
                key = f"{folder}/{row['file']}"
                objects = []
                if row["file"] != "blank.jpg":
                    identity, box = ANNOTATIONS[key]
                    objects.append({"id": identity, "class_id": 0, "bbox": box})
                frames.append({"camera_id": camera, "source_sequence": row["sequence"],
                               "timestamp_ms": row["timestamp_ms"], "objects": objects})
    # Check the last frame in each visibility interval to assess eventual
    # association. The full-frame metrics still penalize start-up delays.
    truth = {"schema_version": 1, "name": "fixed-crop handoff replay (two identities, three stills)",
             "classes": {"0": "person"}, "frames": frames,
             "links": [{"class_id": 0, "a": [0, 35, "A"], "b": [1, 104, "A"]},
                       {"class_id": 0, "a": [0, 35, "A"], "b": [1, 179, "B"]}],
             "sources": sources}
    crops = [{"image": str((fixture / name).resolve()), "xyxy": box}
             for name, (_, box) in ANNOTATIONS.items()]
    output.mkdir(exist_ok=False)
    for file, data in (("truth.json", truth), ("crops.json", crops)):
        with (output / file).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, allow_nan=False)
            stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        prepare(args.fixture, args.output_dir)
        return 0
    except (ValueError, OSError) as exc:
        print(f"handoff: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
