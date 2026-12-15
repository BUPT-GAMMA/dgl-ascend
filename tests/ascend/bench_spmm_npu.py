"""Shared CPU accuracy and msprof measurements for the two SpMM test scripts.

M counts source nodes, N destination nodes and E edges. Both paths use the
same edge IDs. DGL dispatches incoming CSC rows to the SpMMCsr kernel.

accuracy.csv compares the last output to DGL CPU and includes synchronized
call times. performance.csv adds msprof times for the SpMM vector kernel.
performance_by_case.csv groups kernel means by graph, dtype and reducer.
Times are in milliseconds. Sorting and FP64 conversion are part of the
synchronized call, outside the SpMM vector kernel.
"""

import argparse
import csv
import math
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import torch
import torch_npu  # Register the NPU backend before importing DGL.

import dgl
from dgl._sparse_ops import _gspmm


# Match the graph sizes, feature shapes and seed offsets of the SDDMM scripts.
CASES = {
    1: ((4096, 2048, 65536), (64,), 2),
    2: ((10000, 5000, 200000), (128,), 3),
    3: ((10000, 10000, 500000), (64,), 11),
    4: ((50000, 5000, 500000), (8, 16), 13),
}
OPS = ("add", "sub", "mul", "div", "copy_lhs", "copy_rhs")
REDUCERS = ("sum", "max", "min")
DTYPES = ("float16", "float32", "float64")
IDTYPES = ("int32", "int64")


def prepare_case(case, fmt, idtype, seed):
    (m, n, e), feature, offset = CASES[case]
    rng = torch.Generator().manual_seed(seed + offset)
    counts = torch.bincount(torch.randint(m, (e,), generator=rng), minlength=m)
    src = torch.repeat_interleave(torch.arange(m, dtype=idtype), counts, output_size=e)
    dst = torch.randint(n, (e,), generator=rng, dtype=torch.int32).to(idtype)
    degree = torch.bincount(dst, minlength=n)
    ptr = torch.cat((torch.zeros(1, dtype=idtype), degree.cumsum(0, dtype=idtype)))
    order = dst.argsort(stable=True)

    def graph(layout, data):
        return dgl.heterograph(
            {("a", "r0", "b"): (layout, data)},
            num_nodes_dict={"a": m, "b": n},
            idtype=idtype,
        ).formats(layout)

    # A stable CPU reference avoids order-dependent atomic sums on CPU COO.
    cpu = graph("csc", (ptr, src[order], order.to(idtype)))
    target = cpu if fmt == "csr" else graph("coo", (src, dst))
    # Generate once in double and round the same values for all input dtypes.
    nodes = torch.randn((m,) + feature, generator=rng, dtype=torch.float64)
    edges = torch.rand((e,) + feature, generator=rng, dtype=torch.float64).add_(0.5)
    return cpu, target, degree == 0, nodes, edges


def compare(reference, result, empty, reducer):
    expected, cpu_ids = reference
    actual, npu_ids = result
    if actual.shape != expected.shape or actual.device.type != "npu":
        raise ValueError(f"Unexpected output {actual.shape} on {actual.device}")
    if reducer != "sum":
        # CPU uses +/-inf for empty rows. The Ascend kernels return zero.
        expected[empty] = 0
    expected = expected.double()
    error = actual.cpu().double().sub_(expected).abs_()
    maximum = error.max().item()
    if not math.isfinite(maximum):
        raise ValueError("Non-finite SpMM error")
    norm = torch.linalg.vector_norm(error).item()
    ref_norm = torch.linalg.vector_norm(expected).item()
    metrics = dict(
        cpu_dtype=str(reference[0].dtype).split(".")[-1],
        elements=error.numel(),
        max_abs=maximum,
        mean_abs=error.mean().item(),
        rmse=norm / math.sqrt(error.numel()),
        rel_l2=norm / ref_norm if ref_norm else norm,
        exact_fraction=(error == 0).double().mean().item(),
    )
    for name, cpu, npu in zip(("arg_u", "arg_e"), cpu_ids, npu_ids):
        if cpu is None and npu is None:
            continue
        if cpu is None or npu is None or npu.dtype != cpu.dtype or npu.shape != cpu.shape:
            raise ValueError(f"Invalid {name} output")
        # Lower-precision messages can tie even when the CPU values differ.
        metrics[name + "_mismatches"] = (cpu[~empty] != npu.cpu()[~empty]).sum().item()
    return metrics


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def workload(args, device):
    rows = []
    for case in args.cases:
        (m, n, e), feature, offset = CASES[case]
        for idtype in args.idtypes:
            cpu, graph, empty, nodes, edges = prepare_case(
                case, args.format, getattr(torch, idtype), args.seed
            )
            graph = graph.to(device)
            for dtype in args.dtypes:
                dt = getattr(torch, dtype)
                u, v = nodes.to(dt), edges.to(dt)
                u_npu, e_npu = u.to(device), v.to(device)
                # DGL CPU SpMM has no FP16 path. Use the rounded inputs in FP32.
                if dt == torch.float16:
                    u, v = u.float(), v.float()
                for op in args.ops:
                    lhs = None if op == "copy_rhs" else u_npu
                    rhs = None if op == "copy_lhs" else e_npu
                    for reducer in args.reducers:
                        torch.npu.synchronize(device)
                        samples = []
                        for i in range(args.warmup + args.repeats):
                            start = time.perf_counter_ns()
                            output = _gspmm(graph._graph, op, reducer, lhs, rhs)
                            torch.npu.synchronize(device)
                            if i >= args.warmup:
                                samples.append((time.perf_counter_ns() - start) / 1e6)
                        if output[0].dtype != dt or output[0].shape != (n,) + feature:
                            raise ValueError(f"Wrong SpMM shape or dtype for {case} {dtype} {op} {reducer}")
                        reference = _gspmm(
                            cpu._graph, op, reducer,
                            None if lhs is None else u, None if rhs is None else v,
                        )
                        errors = compare(reference, output, empty, reducer)
                        row = dict(
                            operator="SpMM" + args.format.title(), case=case,
                            M=m, N=n, E=e, feature=str(feature), seed=args.seed + offset,
                            device=str(device), idtype=idtype, dtype=dtype, op=op, reducer=reducer,
                            warmup=args.warmup, repeats=args.repeats,
                            call_mean_ms=statistics.mean(samples),
                            call_median_ms=statistics.median(samples),
                        )
                        rows.append({**row, **errors})
                        print(f"{case} {idtype} {dtype} {op} {reducer} "
                              f"max_abs={errors['max_abs']:.5g} rel_l2={errors['rel_l2']:.5g} "
                              f"call_ms={row['call_mean_ms']:.4f}", flush=True)
                write_rows(args.output_dir / "accuracy.csv", rows)


def report_performance(profile_dir, output_dir, fmt, warmup, repeats):
    tasks = []
    for path in profile_dir.rglob("mindstudio_profiler_output/op_summary*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for task in csv.DictReader(stream):
                name = task["Op Name"].strip()
                if name.startswith(f"spmm_{fmt}_") and task["Task Type"].strip() == "AI_VECTOR_CORE":
                    tasks.append((Decimal(task["Task Start Time(us)"]), name,
                                  float(task["Task Duration(us)"]) / 1000))
    tasks.sort()
    with (output_dir / "accuracy.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    launches = warmup + repeats
    if not rows or len(tasks) != len(rows) * launches:
        raise ValueError(f"Expected {len(rows) * launches} SpMM tasks, found {len(tasks)} in {profile_dir}")
    summaries = {}
    for i, row in enumerate(rows):
        # FP64 is converted by the host wrapper. Only CSC uses an edge map.
        bits = 16 if row["dtype"] == "float16" else 32
        key = int(fmt == "csr" and row["op"] != "copy_lhs")
        symbol = f"spmm_{fmt}_f{bits}_i{row['idtype'][-2:]}_{key}"
        batch = tasks[i * launches:(i + 1) * launches]
        if any(name != symbol or not (0 < ms < math.inf) for _, name, ms in batch):
            raise ValueError(f"Expected {symbol} for row {i + 1}, got {batch[:2]}")
        samples = [ms for _, _, ms in batch[warmup:]]
        row.update(kernel=symbol, mean_ms=statistics.mean(samples), median_ms=statistics.median(samples))
        group = tuple(row[k] for k in ("case", "idtype", "dtype", "reducer"))
        if group not in summaries:
            summaries[group] = {k: row[k] for k in (
                "operator", "case", "M", "N", "E", "feature", "device", "idtype",
                "dtype", "reducer", "warmup", "repeats"
            )}
        summaries[group][row["op"] + "_mean_ms"] = row["mean_ms"]
    write_rows(output_dir / "performance.csv", rows)
    write_rows(output_dir / "performance_by_case.csv", list(summaries.values()))
    print(f"Verified {len(tasks)} kernels across {len(rows)} configurations in {output_dir}")
    print("mean_ms and median_ms measure the SpMM kernel. call_*_ms includes dispatch and synchronization.")


def main(fmt):
    parser = argparse.ArgumentParser(
        description=f"Compare Ascend SpMM {fmt.upper()} against DGL CPU and profile native kernels.",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--device", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cases", nargs="+", type=int, choices=tuple(CASES), default=tuple(CASES))
    parser.add_argument("--idtypes", nargs="+", choices=IDTYPES, default=IDTYPES)
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=DTYPES)
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--reducers", nargs="+", choices=REDUCERS, default=REDUCERS)
    parser.add_argument("--warmup", type=int, default=10, help="Excluded launches per configuration (10)")
    parser.add_argument("--repeats", type=int, default=100, help="Measured launches per configuration (100)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--perf", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--profile-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.threads < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("threads and repeats must be positive and warmup must be nonnegative")
    if not torch.npu.is_available():
        raise RuntimeError("An Ascend NPU is required")
    args.format = fmt
    device = torch.device(f"npu:{args.device}")
    if args.profile_worker:
        torch.set_num_threads(args.threads)
        dgl.utils.set_num_threads(args.threads)
        torch.npu.set_device(device)
        workload(args, device)
        return

    out = args.output_dir or Path(f"build/spmm_{fmt}_reports") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    profile_dir = Path(tempfile.mkdtemp(dir=out, prefix="msprof_"))
    print(torch.npu.get_device_name(device), out, flush=True)
    worker = [sys.executable, str(Path(sys.argv[0]).resolve()), *sys.argv[1:], "--profile-worker"]
    if args.output_dir is None:
        worker.extend(["--output-dir", str(out)])
    subprocess.run(
        ["msprof", f"--output={profile_dir}", "--task-time=on", "--ai-core=on", *worker],
        check=True,
    )
    report_performance(profile_dir, out, fmt, args.warmup, args.repeats)
