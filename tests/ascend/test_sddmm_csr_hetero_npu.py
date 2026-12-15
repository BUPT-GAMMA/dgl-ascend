"""Measure NPU kernel time for the three int32/float32 SDDMMCsrHetero cases.

After sourcing CANN's set_env.sh, run from the repository root:

    PYTHONPATH=python:$PYTHONPATH python3 tests/ascend/test_sddmm_csr_hetero_npu.py

Each operator is warmed up 10 times and measured 100 times. Each sample
sums the kernel times for all relations in one call. The report contains
the arithmetic mean in milliseconds for each case and operator.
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
from dgl._sparse_ops import _gsddmm_hetero


OPS = ("add", "sub", "mul", "div", "copy_lhs", "copy_rhs", "dot")
WARMUP = 10
REPEATS = 100


@dataclass(frozen=True)
class Case:
    targets: str
    graphs: tuple
    feature: tuple
    node_pairs: tuple
    seed_offset: int


CASES = (
    Case("ev", ((4096, 2048, 65536), (2048, 1024, 32768)), (64,),
         (("a", "b"), ("c", "d")), seed_offset=21),
    Case("vu", ((10000, 5000, 200000), (5000, 2500, 100000)), (128,),
         (("a", "b"), ("c", "d")), seed_offset=22),
    Case("uv", ((50000, 5000, 500000), (30000, 5000, 300000), (20000, 2000, 100000)), (32,),
         (("a", "b"), ("c", "b"), ("d", "e")), seed_offset=31),
)


def prepare_case(case, device, seed):
    # Keep the same seeded graphs and inputs as the prior performance runs.
    generator = torch.Generator().manual_seed(seed + case.seed_offset)
    idtype = torch.int32
    relations, node_counts = {}, {}
    for i, ((src, dst), (num_src, num_dst, num_edges)) in enumerate(
            zip(case.node_pairs, case.graphs, strict=True)):
        for ntype, count in ((src, num_src), (dst, num_dst)):
            if node_counts.setdefault(ntype, count) != count:
                raise ValueError(f"{case.targets} {case.graphs}: inconsistent size for node type {ntype}")
        counts = torch.bincount(torch.randint(num_src, (num_edges,), generator=generator), minlength=num_src)
        indptr = torch.cat((torch.zeros(1, dtype=idtype), counts.cumsum(0, dtype=idtype)))
        indices = torch.randint(num_dst, (num_edges,), dtype=idtype, generator=generator)
        relations[src, f"r{i}", dst] = ("csr", (indptr, indices, torch.empty(0, dtype=idtype)))

    graph = dgl.heterograph(relations, num_nodes_dict=node_counts, idtype=idtype).formats("csr").to(device)
    operands = []
    for side, target in enumerate(case.targets):
        values = [None] * (len(graph.canonical_etypes) if target == "e" else len(graph.ntypes))
        for etype in graph.canonical_etypes:
            if target == "e":
                index = graph.get_etype_id(etype)
                count = graph.num_edges(etype)
            else:
                ntype = etype[0 if target == "u" else 2]
                index = graph.get_ntype_id(ntype)
                count = node_counts[ntype]
            if values[index] is not None:
                continue
            shape = (count,) + case.feature
            if side == 0:
                values[index] = torch.randn(shape, generator=generator, dtype=torch.float32)
            else:
                values[index] = torch.rand(shape, generator=generator, dtype=torch.float32).add_(0.5)
        operands.append(tuple(value.to(device) if value is not None else None for value in values))

    lhs, rhs = operands
    return graph, lhs, rhs


@torch.inference_mode()
def profile_workload(args, device):
    for case in CASES:
        graph, lhs, rhs = prepare_case(case, device, args.seed)
        for op in args.ops:
            left = () if op == "copy_rhs" else lhs
            right = () if op == "copy_lhs" else rhs
            for _ in range(WARMUP + REPEATS):
                outputs = _gsddmm_hetero(
                    graph._graph, op, len(left), *case.targets, lhs_and_rhs_tuple=left + right)
                torch.npu.synchronize(device)

            feature = case.feature[:-1] + (1,) if op == "dot" else case.feature
            expected = [(graph.num_edges(etype),) + feature for etype in graph.canonical_etypes]
            actual = [tuple(output.shape) for output in outputs]
            if actual != expected:
                raise ValueError(f"{case.targets} {case.graphs} {op}: expected shapes {expected}, got {actual}")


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

    calls = WARMUP + REPEATS
    expected = sum(len(case.graphs) for case in CASES) * len(ops) * calls
    if len(tasks) != expected:
        raise ValueError(f"msprof recorded {len(tasks)} SDDMMCsr kernels, expected {expected} in {profile_dir}")

    cursor = 0
    rows, summaries = [], []
    settings = dict(idtype="int32", dtype="float32", warmup=WARMUP, repeats=REPEATS)
    for case in CASES:
        metadata = dict(operator="SDDMMCsrHetero", targets=case.targets,
                        graphs=str(case.graphs), feature=str(case.feature))
        summary = dict(**metadata, **settings)
        relation_count = len(case.graphs)
        kernels_per_op = calls * relation_count
        for op in ops:
            lhs_target, rhs_target = case.targets
            if op == "copy_lhs":
                rhs_target = lhs_target
            if op == "copy_rhs":
                lhs_target = rhs_target
            key = 4 * (3 * "uev".index(lhs_target) + "uev".index(rhs_target))
            symbol = f"sddmm_csr_f32_i32_{key}"

            batch = tasks[cursor:cursor + kernels_per_op]
            cursor += kernels_per_op
            if any(name != symbol or not duration > 0 for _, name, duration in batch):
                raise ValueError(
                    f"{case.targets} {case.graphs} {op}: expected positive durations for {symbol} in {profile_dir}")

            # Keep one timing sample per call, including every relation in it.
            samples = []
            for start in range(WARMUP * relation_count, kernels_per_op, relation_count):
                relation_tasks = batch[start:start + relation_count]
                samples.append(sum(duration for _, _, duration in relation_tasks) / 1000)
            mean_ms = statistics.mean(samples)
            rows.append(dict(**metadata, op=op, **settings,
                             median_ms=statistics.median(samples), mean_ms=mean_ms))
            summary[f"{op}_mean_ms"] = mean_ms
            print(f"{case.targets} {case.graphs} {op:9} mean_ms={mean_ms:.6f}", flush=True)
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
