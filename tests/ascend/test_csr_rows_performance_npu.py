"""Profile the 12 int32 CSR cases in section 3.1.3 with msprof.

After selecting the physical card and sourcing CANN, run from the repository root:

    PYTHONPATH=python:$PYTHONPATH DGL_LIBRARY_PATH=$PWD/build python3 \
        tests/ascend/test_csr_rows_performance_npu.py --device 0

--device is the visible logical ID. Each case has 10 warmups and 100 timed
calls. performance.csv reports mean device time in microseconds. The host
timestamps in calls.csv only associate device tasks with their API calls.
"""

import argparse
import csv
import statistics
import subprocess
import sys
import tempfile
import time
from bisect import bisect_right
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import numpy as np

from csr_rows_cases import (
    COLUMNS,
    DATA,
    NNZ,
    QUERIES,
    SLICE,
    SLICES,
    RowTest,
    select_device,
)

WARMUP = 10
REPEATS = 100
CASES = {(c.op, c.name): c for c in QUERIES + SLICES}
PERFORMANCE = (
    (DATA, "long_tail"),
    (DATA, "typical"),
    (DATA, "stress"),
    (NNZ, "all_rows"),
    (NNZ, "unordered"),
    (NNZ, "typical"),
    (COLUMNS, "long_tail"),
    (COLUMNS, "typical"),
    (COLUMNS, "sampled"),
    (SLICE, "full_range"),
    (SLICE, "typical"),
    (SLICE, "neighbor_sampling"),
)


def profile_workload(index, output_dir):
    device = select_device(index)
    import torch

    with (output_dir / "calls.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["operator", "case", "api", "call", "start_ns", "stop_ns"]
        )
        for key in PERFORMANCE:
            test = RowTest(CASES[key], np.int32)
            # in_degrees runs the NNZ kernel without the out_degrees ID check.
            incoming = key[0] == NNZ
            call = test.prepare(device, incoming)
            for step in range(1, WARMUP + REPEATS + 1):
                torch.npu.synchronize(device)
                start = time.time_ns()
                result = call()
                torch.npu.synchronize(device)
                stop = time.time_ns()
                writer.writerow([*key, test.api(incoming), step, start, stop])
                test.check(result, device)
                del result
            stream.flush()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def device_tasks(profile_dir):
    """Read target kernels and the full-range indptr copy on the DGL stream."""
    (summary,) = profile_dir.rglob("op_summary_*.csv")
    (timeline,) = profile_dir.rglob("task_time_*.csv")
    ops = read_csv(summary)
    streams = {r["Stream ID"] for r in ops if r["Op Name"] == "csr_slice_rows"}
    if len(streams) != 1:
        raise ValueError(f"Expected one DGL slice stream, got {streams}")
    targets = {
        "csr_get_row_bounds",
        "csr_get_row_nnz",
        "csr_slice_rows",
        "full_i32",
    }
    for row in ops:
        if row["Op Name"] in targets and row["Task Type"] == "AI_VECTOR_CORE":
            yield (
                int(Decimal(row["Task Start Time(us)"]) * 1000),
                row["Op Name"],
                Decimal(row["Task Duration(us)"]),
            )
    for row in read_csv(timeline):
        if row["kernel_type"] == "MEMCPY_ASYNC" and row["stream_id"] in streams:
            yield (
                int(Decimal(row["task_start(us)"]) * 1000),
                "MEMCPY_ASYNC",
                Decimal(row["task_time(us)"]),
            )


def elapsed_us(key, tasks):
    """Reject missing or extra launches before selecting the operator time."""
    bounds = "csr_get_row_bounds"
    expected = {
        DATA: [bounds, bounds, "full_i32"],
        COLUMNS: [bounds],
        NNZ: ["csr_get_row_nnz"],
        SLICE: ["csr_slice_rows"] * 3,
    }[key[0]]
    if key == (SLICE, "full_range"):
        # No compute kernel is needed for [0, 4096) with explicit data.
        expected = ["MEMCPY_ASYNC"]
    if [name for name, _ in tasks] != expected or any(
        us <= 0 for _, us in tasks
    ):
        raise ValueError(f"{key} expected {expected}, got {tasks}")
    if key[0] == DATA:
        # Scalar out_edges computes columns, edge IDs, then source IDs.
        return tasks[1][1]
    return sum(us for _, us in tasks)


def report(profile_dir, output_dir):
    calls = read_csv(output_dir / "calls.csv")
    expected = [
        (*key, i) for key in PERFORMANCE for i in range(1, WARMUP + REPEATS + 1)
    ]
    if [(r["operator"], r["case"], int(r["call"])) for r in calls] != expected:
        raise ValueError("Incomplete or out-of-order profiling run")
    starts = [int(r["start_ns"]) for r in calls]
    groups = [[] for _ in calls]
    for start, name, us in sorted(device_tasks(profile_dir)):
        i = bisect_right(starts, start) - 1
        if i < 0 or start > int(calls[i]["stop_ns"]):
            continue  # Setup and result validation are outside the API calls.
        if start + int(us * 1000) > int(calls[i]["stop_ns"]):
            raise ValueError(f"Device task crosses API boundary at {calls[i]}")
        groups[i].append((name, us))

    samples = {key: [] for key in PERFORMANCE}
    with (output_dir / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["operator", "case", "call", "phase", "device_us"])
        for (op, name, step), group in zip(expected, groups):
            us = elapsed_us((op, name), group)
            phase = "warmup" if step <= WARMUP else "formal"
            writer.writerow([op, name, step, phase, us])
            if step > WARMUP:
                samples[op, name].append(us)

    with (output_dir / "performance.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["operator", "case", "idtype", "warmup", "repeats", "mean_us"]
        )
        for key, times in samples.items():
            mean = statistics.mean(times)
            writer.writerow([*key, "int32", WARMUP, len(times), mean])
            print(*key, f"mean_us={mean:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", type=int, default=0, help="Logical NPU index"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build/csr_rows_reports")
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    parser.add_argument(
        "--profile-worker", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if args.profile_worker:
        profile_workload(args.device, output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    profile_dir = Path(tempfile.mkdtemp(dir=output_dir, prefix="msprof_"))
    subprocess.run(
        [
            "msprof",
            f"--output={profile_dir}",
            "--task-time=on",
            "--ai-core=off",
            sys.executable,
            str(Path(__file__).resolve()),
            "--profile-worker",
            "--device",
            str(args.device),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
    )
    report(profile_dir, output_dir)
    print(f"Completed {len(PERFORMANCE)} cases. Reports in {output_dir}")


if __name__ == "__main__":
    main()
