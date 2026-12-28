"""Task-local ARMv8 perf samples for the explicit joint kernel recording."""

import ctypes
import errno
import os
import platform
import struct
import subprocess
import time
from pathlib import Path


def observe(child):
    """Follow only this child process's threads; timestamp every group of reads."""
    if platform.machine() != "aarch64":
        child.wait()
        return [], ["PMU reader requires Linux aarch64"]
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    opened, previous, unavailable, samples = {}, {}, set(), []
    events = {"cycles": 0, "instructions": 1, "cache misses": 3}
    try:
        while child.poll() is None:
            tasks = Path("/proc") / str(child.pid) / "task"
            try:
                tids = {int(entry.name) for entry in tasks.iterdir()}
            except FileNotFoundError:
                break
            for key in list(opened):
                if key[0] not in tids:
                    os.close(opened.pop(key))
                    previous.pop(key, None)
            for tid in tids:
                for name, event in events.items():
                    if name in unavailable:
                        continue
                    key = (tid, name)
                    if key not in opened:
                        # PERF_ATTR_SIZE_VER0, PERF_FORMAT_TOTAL_TIME_ENABLED/RUNNING.
                        # User-space instructions only. ARM64 syscall number comes
                        # from asm-generic/unistd.h (__NR_perf_event_open).
                        attr = ctypes.create_string_buffer(
                            struct.pack(
                                "=IIQQQQQIIQ", 0, 64, event, 0, 0, 3, (1 << 5) | (1 << 6), 0, 0, 0
                            )
                        )
                        fd = libc.syscall(241, ctypes.byref(attr), tid, -1, -1, 8)
                        if fd < 0:
                            if ctypes.get_errno() != errno.ESRCH:
                                unavailable.add(name)
                            continue
                        opened[key] = fd
                    try:
                        counter, enabled, running = struct.unpack("=QQQ", os.read(opened[key], 24))
                    except (OSError, struct.error):
                        continue
                    now = time.monotonic_ns()
                    old = previous.get(key)
                    if old is not None and running > old[2]:
                        # The rate belongs to this sampling interval. Scale only for
                        # actual multiplexing, retaining its running/enabled ratio.
                        delta = (counter - old[0]) * (enabled - old[1]) / (running - old[2])
                        samples.append(
                            [old[3], now, tid, name, delta, (running - old[2]) / (enabled - old[1])]
                        )
                    previous[key] = (counter, enabled, running, now)
            try:
                child.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                pass
    finally:
        for fd in opened.values():
            os.close(fd)
    return samples, sorted(unavailable)
