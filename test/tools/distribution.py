"""Rebuild the public working tree without local inputs, builds, caches or Git metadata."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from edgevision import ROOT


GUIDES = {"docs/README.md", "docs/camera.md", "docs/buffers.md", "docs/video.md"}


def snapshot(target: Path) -> None:
    # Include new, non-ignored sources while validating a working tree before commit.
    raw = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                                  cwd=ROOT)
    # A file moved in a working tree can still be tracked at its old path.
    deleted = subprocess.check_output(["git", "ls-files", "--deleted", "-z"], cwd=ROOT)
    paths = sorted(set(os.fsdecode(raw).split("\0")) - set(os.fsdecode(deleted).split("\0")) - {""})
    excluded = {"media", "runs", ".git", ".codex", ".agents", ".aws"}
    digest = hashlib.sha256()
    for name in paths:
        path = Path(name)
        source = ROOT / path
        if (not path.parts or path.is_absolute() or ".." in path.parts or path.parts[0] in excluded or
                (path.parts[0] == "docs" and name not in GUIDES) or
                (path.parts[0] == "test" and len(path.parts) > 1 and
                 (path.parts[1] in {"fixtures", "results", "reports", "archive", "local"}
                  or path.parts[1].startswith("rknn_video_compare_"))) or
                not source.is_file() or source.resolve() != source):
            raise ValueError(f"unexpected entry in public source list: {name}")
        dest = target / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(source, dest)
        digest.update(os.fsencode(name) + b"\0")
        with dest.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    print(f"Rebuilding {len(paths)} files. Source list and content SHA-256 {digest.hexdigest()}", flush=True)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="vision-source-") as work:
        source = Path(work)
        snapshot(source)
        for args in (("check",), ("models", "verify"), ("doctor",), ("lab", "list"), ("lab", "matrices")):
            print("+ bash scripts/dev.sh", *args, flush=True)
            output = subprocess.DEVNULL if args[0] in {"models", "lab"} else None
            subprocess.run(["/bin/bash", "scripts/dev.sh", *args], cwd=source, check=True, stdout=output)
        print("Clean build, public checks, weights, dependencies, scenarios and matrices OK")


if __name__ == "__main__":
    main()
