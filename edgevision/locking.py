"""Cooperative Linux locks for experiment records and native board processes."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
import fcntl
import os
from pathlib import Path

from . import ROOT


@contextmanager
def _exclusive(directory: Path, conflict: str) -> Iterator[int]:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(conflict) from exc
        yield fd
    finally:
        # Do not issue LOCK_UN. If the launcher disappears, the child still
        # owns the same open file description until it has stopped using DMA.
        os.close(fd)


def native_lock() -> AbstractContextManager[int]:
    """Serialize hardware processes in this checkout, independent of --runs."""
    return _exclusive(ROOT / "yolo_run", "another native task is using this project's RK3588 hardware")


def result_lock(root: Path) -> AbstractContextManager[int]:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return _exclusive(root, "another experiment owns this result directory")
