"""Measure NPU kernel time for the four int32/float32 SDDMMCsr cases.

After sourcing CANN's set_env.sh, run from the repository root:

    PYTHONPATH=python:$PYTHONPATH python3 tests/ascend/test_sddmm_csr_npu.py

Each operator is warmed up 10 times and measured 100 times. The report
contains the arithmetic mean in milliseconds for each case and operator.
"""

import argparse
import csv
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import torch
import torch_npu  # Register the NPU backend before importing DGL.

import dgl
from dgl._sparse_ops import _gsddmm


OPS = ("add", "sub", "mul", "div", "copy_lhs", "copy_rhs", "dot")
WARMUP = 10
REPEATS = 100


@dataclass(frozen=True)
class Case:
    targets: str
    graph: tuple
    feature: tuple
    seed_offset: int


CASES = (
    Case("ev", (4096, 2048, 65536), (64,), seed_offset=2),
    Case("vu", (10000, 5000, 200000), (128,), seed_offset=3),
    Case("ue", (10000, 10000, 500000), (64,), seed_offset=11),
    Case("uv", (50000, 5000, 500000), (8, 16), seed_offset=13),
)


def prepare_case(case, device, seed):
    # Keep the same seeded graphs and inputs as the prior performance runs.
    generator = torch.Generator().manual_seed(seed + case.seed_offset)
    num_src, num_dst, num_edges = case.graph
    entity_counts = {"u": num_src, "v": num_dst, "e": num_edges}
    idtype = torch.int32
    counts = torch.bincount(torch.randint(num_src, (num_edges,), generator=generator), minlength=num_src)
    indptr = torch.cat((torch.zeros(1, dtype=idtype), counts.cumsum(0, dtype=idtype)))
    indices = torch.randint(num_dst, (num_edges,), dtype=idtype, generator=generator)
    graph = dgl.heterograph(
        {("a", "r0", "b"): ("csr", (indptr, indices, torch.empty(0, dtype=idtype)))},
        num_nodes_dict={"a": num_src, "b": num_dst},
        idtype=idtype,
    ).formats("csr").to(device)
    lhs_target, rhs_target = case.targets
    lhs = torch.randn((entity_counts[lhs_target],) + case.feature, generator=generator, dtype=torch.float32)
    rhs = torch.rand((entity_counts[rhs_target],) + case.feature, generator=generator, dtype=torch.float32).add_(0.5)
    return graph, lhs.to(device), rhs.to(device)


@torch.inference_mode()
def profile_workload(args, device):
    for case in CASES:
        graph, lhs, rhs = prepare_case(case, device, args.seed)
        for op in args.ops:
            left = None if op == "copy_rhs" else lhs
            right = None if op == "copy_lhs" else rhs
            for _ in range(WARMUP + REPEATS):
                output = _gsddmm(graph._graph, op, left, right, *case.targets)
                torch.npu.synchronize(device)

            feature = case.feature[:-1] + (1,) if op == "dot" else case.feature
            expected = (case.graph[2],) + feature
            if tuple(output.shape) != expected:
                raise ValueError(
                    f"{case.targets} {case.graph} {op}: expected shape {expected}, got {tuple(output.shape)}")


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report_performance(profile_dir, output_dir, ops):
    tasks = []
    for path in profile_dir.rglob("mindstudio_profiler_output/op_summary*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                name = row["Op Name"].strip()
                if name.startswith("sddmm_csr_") and row["Task Type"].strip() == "AI_VECTOR_CORE":
                    tasks.append((Decimal(row["Task Start Time(us)"]), name, float(row["Task Duration(us)"])))
    tasks.sort()

    launches = WARMUP + REPEATS
    expected = len(CASES) * len(ops) * launches
    if len(tasks) != expected:
        raise ValueError(f"msprof recorded {len(tasks)} SDDMMCsr kernels, expected {expected} in {profile_dir}")

    cursor = 0
    rows, summaries = [], []
    settings = dict(idtype="int32", dtype="float32", warmup=WARMUP, repeats=REPEATS)
    for case in CASES:
        metadata = dict(operator="SDDMMCsr", targets=case.targets,
                        graphs=str((case.graph,)), feature=str(case.feature))
        summary = dict(**metadata, **settings)
        for op in ops:
            lhs_target, rhs_target = case.targets
            if op == "copy_lhs":
                rhs_target = lhs_target
            if op == "copy_rhs":
                lhs_target = rhs_target
            key = 4 * (3 * "uev".index(lhs_target) + "uev".index(rhs_target))
            symbol = f"sddmm_csr_f32_i32_{key}"

            batch = tasks[cursor:cursor + launches]
            cursor += launches
            if any(name != symbol or not duration > 0 for _, name, duration in batch):
                raise ValueError(
                    f"{case.targets} {case.graph} {op}: expected positive durations for {symbol} in {profile_dir}")
            samples = [duration / 1000 for _, _, duration in batch[WARMUP:]]
            mean_ms = statistics.mean(samples)
            rows.append(dict(**metadata, op=op, **settings,
                             median_ms=statistics.median(samples), mean_ms=mean_ms))
            summary[f"{op}_mean_ms"] = mean_ms
            print(f"{case.targets} {case.graph} {op:9} mean_ms={mean_ms:.6f}", flush=True)
        summaries.append(summary)

    write_rows(output_dir / "performance.csv", rows)
    write_rows(output_dir / "performance_by_case.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--output-dir", type=Path, default=Path("build/sddmm_csr_reports") / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--perf", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--profile-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if not torch.npu.is_available():
        raise RuntimeError("An Ascend NPU is required")

    device = torch.device(f"npu:{args.device}")
    if args.profile_worker:
        torch.set_num_threads(args.threads)
        dgl.utils.set_num_threads(args.threads)
        torch.npu.set_device(device)
        profile_workload(args, device)
        return

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(torch.npu.get_device_name(device), output_dir, flush=True)
    profile_dir = Path(tempfile.mkdtemp(dir=output_dir, prefix="msprof_"))
    subprocess.run(
        ["msprof", f"--output={profile_dir}", "--task-time=on", "--ai-core=on",
         sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--profile-worker"],
        check=True,
    )
    report_performance(profile_dir, output_dir, args.ops)


if __name__ == "__main__":
    main()
