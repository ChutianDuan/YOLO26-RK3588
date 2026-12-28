#!/usr/bin/env python3
"""Record one child in a private tracefs instance, then join sched events by Linux TID."""

import argparse
import collections
import json
import os
from pathlib import Path
import re
import select
import subprocess
import threading
import time
import uuid

ROOT = Path("/sys/kernel/tracing")
EVENTS = (
    "sched/sched_switch",
    "sched/sched_waking",
    "sched/sched_wakeup",
    "sched/sched_migrate_task",
    "irq/irq_handler_entry",
    "irq/irq_handler_exit",
    "irq/softirq_entry",
    "irq/softirq_exit",
    "power/cpu_frequency",
    "v4l2/v4l2_dqbuf",
    "v4l2/v4l2_qbuf",
    "vb2/vb2_buf_done",
)
LINE = re.compile(r"\[(\d+)\]\s+\S+\s+(\d+)\.(\d+):\s+(\w+):\s*(.*)")


def collect(run, command):
    instance = ROOT / "instances" / ("yolo-" + uuid.uuid4().hex)
    if run.exists():
        raise ValueError(
            "run directory must be new; pass the same directory to camera_live --trace-dir"
        )
    instance.mkdir()
    enabled = []
    markers = []
    reader = None
    done = threading.Event()
    errors = []
    stats = {}
    temporary = run.parent / (instance.name + ".txt")

    def marker(label):
        begin = time.monotonic_ns()
        (instance / "trace_marker").write_text("yolo_sync_" + label)
        markers.append([label, begin, time.monotonic_ns()])

    def drain():
        try:
            fd = os.open(instance / "trace_pipe", os.O_NONBLOCK | os.O_RDONLY)
            try:
                with temporary.open("xb") as out:
                    while True:
                        ready, _, _ = select.select([fd], [], [], 0.05)
                        if ready:
                            try:
                                block = os.read(fd, 65536)
                            except BlockingIOError:
                                continue
                            if block:
                                out.write(block)
                                continue
                        if done.is_set():
                            break
            finally:
                os.close(fd)
        except Exception as err:
            errors.append(str(err))

    try:
        (instance / "tracing_on").write_text("0")
        (instance / "trace_clock").write_text("mono")
        if "[mono]" not in (instance / "trace_clock").read_text():
            raise RuntimeError("mono clock unavailable")
        for name in EVENTS:
            flag = instance / "events" / name / "enable"
            if flag.exists():
                if name.startswith("sched/"):
                    comm = Path(command[0]).name[:15]
                    if not re.fullmatch(r"[A-Za-z0-9_.-]+", comm):
                        raise ValueError("invalid comm filter")
                    rule = (
                        f'prev_comm == "{comm}" || next_comm == "{comm}"'
                        if name == "sched/sched_switch"
                        else f'comm == "{comm}"'
                    )
                    (flag.parent / "filter").write_text(rule)
                flag.write_text("1")
                enabled.append(name)
        (instance / "tracing_on").write_text("1")
        reader = threading.Thread(target=drain)
        reader.start()
        marker("start")
        from pmu import observe

        with subprocess.Popen(command) as result:
            pmu_samples, unavailable = observe(result)
            result.wait()
        marker("end")
        (instance / "tracing_on").write_text("0")
        stats = {p.parent.name: p.read_text() for p in instance.glob("per_cpu/cpu*/stats")}
    finally:
        try:
            (instance / "tracing_on").write_text("0")
        finally:
            done.set()
            if reader:
                reader.join()
            instance.rmdir()
    if not run.is_dir():
        raise RuntimeError("child did not create its trace directory")
    temporary.rename(run / "kernel.txt")
    (run / "pmu.json").write_text(json.dumps({"samples": pmu_samples, "unavailable": unavailable}))
    (run / "kernel.json").write_text(
        json.dumps(
            dict(
                clock="mono",
                markers=markers,
                enabled=enabled,
                stats=stats,
                errors=errors,
                returncode=result.returncode,
            ),
            indent=2,
        )
    )
    return result.returncode


def merge(run, data):
    meta = json.loads((run / "kernel.json").read_text())
    errors = data["diagnostics"]
    sync = {}
    observed = []
    selected = {int(k): v for k, v in data["threads"].items()}
    lost = sum(
        int(v)
        for stats in meta["stats"].values()
        for v in re.findall(r"(?:^overrun|^dropped events):\s*(\d+)", stats, re.M)
    )
    if lost or meta["errors"]:
        errors.append(f"kernel trace incomplete: {lost} losses {meta['errors']}")
        return
    with (run / "kernel.txt").open() as stream:
        for line in stream:
            m = LINE.search(line)
            if not m:
                continue
            cpu, seconds, frac, event, body = m.groups()
            ns = int(seconds) * 10**9 + int(frac.ljust(9, "0"))
            if "yolo_sync_" in body:
                sync[body.split("yolo_sync_")[-1].strip()] = ns
            else:
                caller = re.search(r"-(\d+)\s*$", line[: m.start()])
                observed.append((ns, event, body, int(cpu), int(caller[1]) if caller else 0))
    aligned = all(
        label in sync and a - 1000 <= sync[label] <= b + 1000 for label, a, b in meta["markers"]
    )
    if meta["clock"] != "mono" or len(sync) < 2 or not aligned:
        errors.append("kernel clock alignment unverified")
        return
    pmu_file = run / "pmu.json"
    if pmu_file.exists():
        pmu = json.loads(pmu_file.read_text())
        data["pmu_unavailable"] = pmu["unavailable"]
        first = data["origin_ns"]
        last = first + round(data["duration"] * 1000)
        for begin, end, tid, name, delta, ratio in pmu["samples"]:
            # Whole PMU intervals only. Startup and shutdown counters remain in pmu.json.
            if tid in selected and first <= begin < end <= last:
                t = (end - data["origin_ns"]) / 1000
                data["samples"].append(
                    [
                        t,
                        {
                            selected[tid] + " " + name + "/s": delta * 1e9 / (end - begin),
                            selected[tid] + " " + name + " sampled fraction": ratio,
                        },
                    ]
                )
        data["samples"].sort(key=lambda row: row[0])
    states = {}
    irq = collections.defaultdict(list)
    extra = []
    migrations = []
    source_by_seq = {f.get("Raw sequence"): f for f in data["frames"] if "Raw sequence" in f}

    def state(pid, t, mode, cpu):
        if pid not in selected:
            return
        last = states.get(pid)
        if last and mode == last[1] and cpu == last[2]:
            return
        if last:
            extra.append([last[0], t, selected[pid] + " / scheduler", 0, last[1], last[2]])
        states[pid] = (t, mode, cpu)

    for ns, event, body, cpu, caller in sorted(observed, key=lambda r: r[0]):
        t = (ns - data["origin_ns"]) / 1000
        if not 0 <= t <= data["duration"]:
            continue
        fields = dict(re.findall(r"(\w+)=([^\s]+)", body))
        if event == "sched_switch":
            prev = int(fields["prev_pid"])
            nxt = int(fields["next_pid"])
            state(prev, t, "Runnable" if fields["prev_state"].startswith("R") else "Sleeping", cpu)
            state(nxt, t, "Running", cpu)
        elif event == "sched_waking" and int(fields["pid"]) in selected:
            extra.append([t, t, selected[int(fields["pid"])] + " / waking", 0, event, cpu])
        elif event.startswith(("v4l2_", "vb2_")):
            attrs = dict(re.findall(r"(\w+)\s*=\s*(\d+)", body))
            row = source_by_seq.get(int(attrs.get("sequence", -1)))
            fid = 0
            if (
                event == "v4l2_dqbuf"
                and selected.get(caller) == "V4L2 or replay"
                and row
                and row.get("Capture slot") == int(attrs.get("index", -1))
            ):
                fid = row["frame"]
            extra.append([t, t, "V4L2 / VB2 kernel", fid, event, cpu])
        elif event == "sched_wakeup":
            state(int(fields["pid"]), t, "Runnable", int(fields["target_cpu"]))
        elif event == "sched_migrate_task" and int(fields["pid"]) in selected:
            migrations.append(
                [t, selected[int(fields["pid"])], int(fields["orig_cpu"]), int(fields["dest_cpu"])]
            )
        elif event == "cpu_frequency":
            data["counters"].append(
                [
                    t,
                    "cpu " + fields.get("cpu_id", str(cpu)) + " kHz",
                    int(fields["state"]),
                    0,
                    "kernel",
                ]
            )
        elif event.startswith(("irq_handler_", "softirq_")):
            category = "IRQ" if event.startswith("irq_") else "softirq"
            key = (cpu, category)
            if event.endswith("entry"):
                irq[key].append(t)
            elif irq[key]:
                extra.append(
                    [irq[key].pop(), t, "CPU " + str(cpu) + " " + category, 0, category, cpu]
                )
    data["spans"] = sorted(data["spans"] + extra)
    data["counters"].sort()
    data["migrations"] = migrations
    data["clock_markers"] = meta["markers"]
    # Last state lacks an observed right boundary and is intentionally left unknown.


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        p.error("expected camera_live command")
    raise SystemExit(collect(a.run, cmd))
