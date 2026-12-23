"""Report full-output SDDMMCsr accuracy against an independent CPU FP64 golden.

Run from the repository root after sourcing CANN's set_env.sh::

    PYTHONPATH=python:$PYTHONPATH DGL_LIBRARY_PATH=$PWD/build python3 \
        tests/ascend/test_sddmm_csr_accuracy_npu.py --device 4

Defaults cover every CASE, seven operations, int32/int64, and float32/float64.
accuracy.csv contains one row per CASE/dtype/idtype/op; accuracy_by_relation.csv
also reports each relation separately. All output elements are checked, in
CPU chunks to bound reference/metric memory. Golden arithmetic and error
accumulation use float64, starting from the original (unmodified) CPU inputs.
No accuracy threshold is assumed: finite results have status=ok, while shape,
dtype, execution errors and nonfinite values produce a nonzero exit status.

The other three accuracy entry points share the runner defined in this file.
"""

import argparse
import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
import torch_npu  # Register the NPU backend before importing DGL.

import dgl
from dgl._sparse_ops import _gsddmm, _gsddmm_hetero


OPS = ("add", "sub", "mul", "div", "copy_lhs", "copy_rhs", "dot")
EPSILON = 1e-7


@dataclass(frozen=True)
class Case:
    targets: str
    graphs: tuple
    feature: tuple
    node_pairs: tuple = ()

    @property
    def graph_sizes(self):
        return (self.graphs,) if isinstance(self.graphs[0], int) else self.graphs


# Preserve table order, including repeated scenarios, as distinct CASE IDs.
CASES = (
    Case("eu", (128, 96, 511), (32,)),
    Case("ee", (1024, 1024, 8192), (64,)),
    Case("ev", (4096, 2048, 65536), (64,)),
    Case("vu", (10000, 5000, 200000), (128,)),
    Case("ve", (50000, 20000, 800000), (64,)),
    Case("vv", (100000, 100000, 2000000), (64,)),
    Case("uv", (4096, 4096, 65536), (8, 32)),
    Case("uv", (50000, 50000, 800000), (8, 16)),
    Case("uv", (10000, 20000, 200000), (128,)),
    Case("uv", (100000, 100000, 1000000), (64,)),
    Case("uv", (8192, 8192, 65536), (128,)),
    Case("ue", (10000, 10000, 500000), (64,)),
    Case("uv", (12000, 2000, 60000), (4, 32)),
    Case("uv", (50000, 5000, 500000), (8, 16)),
    Case("uv", (200000, 200000, 1000000), (64,)),
    Case("uv", (8192, 8192, 131072), (4, 64)),
    Case("uv", (4096, 4096, 65536), (8, 32)),
    Case("uv", (50000, 50000, 1000000), (4, 32)),
    Case("uv", (20000, 20000, 250000), (96,)),
)


def prepare_case(case, sparse_format, idtype, dtype, device, seed):
    generator = torch.Generator().manual_seed(seed)
    pairs = case.node_pairs or (("a", "b"),)
    if len(pairs) != len(case.graph_sizes):
        raise ValueError("Each relation must have a source/destination node pair")
    relations, node_counts, records = {}, {}, {}
    for i, ((src, dst), (num_src, num_dst, num_edges)) in enumerate(
        zip(pairs, case.graph_sizes)
    ):
        for ntype, count in ((src, num_src), (dst, num_dst)):
            if node_counts.setdefault(ntype, count) != count:
                raise ValueError(f"Inconsistent size for node type {ntype}")
        counts = torch.bincount(
            torch.randint(num_src, (num_edges,), generator=generator),
            minlength=num_src,
        )
        rows = torch.repeat_interleave(
            torch.arange(num_src, dtype=idtype), counts, output_size=num_edges
        )
        cols = torch.randint(num_dst, (num_edges,), dtype=idtype, generator=generator)
        etype = (src, f"r{i}", dst)
        if sparse_format == "csr":
            indptr = torch.cat((torch.zeros(1, dtype=idtype), counts.cumsum(0, dtype=idtype)))
            data = ("csr", (indptr, cols, torch.empty(0, dtype=idtype)))
        else:
            data = ("coo", (rows, cols))
        relations[etype] = data
        # With an empty CSR edge map, EIDs are exactly CSR storage order.
        records[etype] = (rows.long(), cols.long(), (num_src, num_dst, num_edges))

    graph = dgl.heterograph(
        relations, num_nodes_dict=node_counts, idtype=idtype
    ).formats(sparse_format).to(device)
    if graph.formats()["created"] != [sparse_format] or graph.idtype != idtype:
        raise ValueError("Unexpected sparse format or graph ID dtype")

    operands = []
    for side, target in enumerate(case.targets):
        values = [None] * (len(graph.canonical_etypes) if target == "e" else len(graph.ntypes))
        for etype in graph.canonical_etypes:
            if target == "e":
                index = graph.get_etype_id(etype)
                count = records[etype][2][2]
            else:
                ntype = etype[0 if target == "u" else 2]
                index = graph.get_ntype_id(ntype)
                count = node_counts[ntype]
            if values[index] is None:
                shape = (count,) + case.feature
                if side == 0:
                    values[index] = torch.randn(shape, generator=generator, dtype=dtype)
                    values[index][0].zero_()  # Include exact-zero golden values.
                else:
                    # Match the performance script and avoid unstable div inputs.
                    values[index] = torch.rand(shape, generator=generator, dtype=dtype).add_(0.5)
        operands.append(tuple(values))
    cpu_lhs, cpu_rhs = operands
    lhs = tuple(value.to(device) if value is not None else None for value in cpu_lhs)
    rhs = tuple(value.to(device) if value is not None else None for value in cpu_rhs)
    torch.npu.synchronize(device)
    return graph, records, cpu_lhs, cpu_rhs, lhs, rhs


def relation_operand(graph, values, etype, target):
    if target == "e":
        return values[graph.get_etype_id(etype)]
    return values[graph.get_ntype_id(etype[0 if target == "u" else 2])]


def gather_operand(value, target, rows, cols, start, end):
    if target == "e":
        return value[start:end].to(torch.float64)
    index = rows[start:end] if target == "u" else cols[start:end]
    return value[index].to(torch.float64)


@dataclass
class Errors:
    elements: int = 0
    nonfinite: int = 0
    max_relative: float = 0.0
    relative_sum: float = 0.0
    squared_sum: float = 0.0

    def merge(self, other):
        self.elements += other.elements
        self.nonfinite += other.nonfinite
        self.max_relative = max(self.max_relative, other.max_relative)
        self.relative_sum += other.relative_sum
        self.squared_sum += other.squared_sum

    def fields(self):
        invalid = self.nonfinite > 0
        return dict(
            elements=self.elements,
            nonfinite=self.nonfinite,
            MARE=math.inf if invalid else self.max_relative,
            MERE=math.inf if invalid else self.relative_sum / self.elements,
            RMSE=math.inf if invalid else math.sqrt(self.squared_sum / self.elements),
            status="nonfinite" if invalid else "ok",
        )


def measure_errors(actual, lhs, rhs, targets, rows, cols, op, chunk_edges):
    stats = Errors()
    # Transfer once; all metric arithmetic, including subtraction, is FP64 CPU.
    actual = actual.cpu()
    for start in range(0, actual.shape[0], chunk_edges):
        end = min(start + chunk_edges, actual.shape[0])
        left = None if op == "copy_rhs" else gather_operand(lhs, targets[0], rows, cols, start, end)
        right = None if op == "copy_lhs" else gather_operand(rhs, targets[1], rows, cols, start, end)
        if op == "copy_lhs":
            golden = left
        elif op == "copy_rhs":
            golden = right
        elif op == "dot":
            golden = (left * right).sum(dim=-1, keepdim=True)
        else:
            golden = getattr(torch, op)(left, right)
        value = actual[start:end].to(torch.float64)
        stats.elements += golden.numel()
        bad = (~(torch.isfinite(value) & torch.isfinite(golden))).sum().item()
        stats.nonfinite += bad
        if bad:
            continue
        difference = value - golden
        relative = difference.abs() / (golden.abs() + EPSILON)
        stats.max_relative = max(stats.max_relative, relative.max().item())
        stats.relative_sum += relative.sum().item()
        stats.squared_sum += difference.square().sum().item()
    return stats


def metadata(operator, case_id, case, idtype, dtype, seed, op):
    features = case.feature[:-1] + (1,) if op == "dot" else case.feature
    shapes = []
    for target in case.targets:
        shapes.append(tuple(({"u": m, "v": n, "e": e}[target],) + case.feature
                            for m, n, e in case.graph_sizes))
    return dict(
        operator=operator, case=case_id, targets=case.targets,
        graphs=str(case.graph_sizes), feature=str(case.feature),
        idtype=idtype, dtype=dtype, seed=seed, op=op,
        lhs_shapes=str(shapes[0]), rhs_shapes=str(shapes[1]),
        out_shapes=str(tuple((e,) + features for _, _, e in case.graph_sizes)),
    )


@torch.inference_mode()
def run_accuracy(operator, sparse_format, cases, hetero=False):
    parser = argparse.ArgumentParser(description=f"{operator}: MARE/MERE/RMSE vs CPU float64")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--chunk-edges", type=int, default=16384)
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--idtypes", nargs="+", choices=("int32", "int64"), default=("int32", "int64"))
    parser.add_argument("--dtypes", nargs="+", choices=("float32", "float64"), default=("float32", "float64"))
    parser.add_argument("--cases", nargs="+", type=int, choices=range(1, len(cases) + 1),
                        help="1-based CASE IDs; default: all, in table order")
    parser.add_argument("--output-dir", type=Path, default=Path("build") / f"{operator.lower()}_accuracy_reports" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args = parser.parse_args()
    if args.threads < 1 or args.chunk_edges < 1:
        parser.error("threads and chunk-edges must be positive")
    if not torch.npu.is_available():
        raise RuntimeError("An Ascend NPU is required")
    torch.set_num_threads(args.threads)
    dgl.utils.set_num_threads(args.threads)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(metadata(operator, 1, cases[0], "int32", "float32", args.seed, OPS[0]))
    fields += ["relation", "elements", "nonfinite", "MARE", "MERE", "RMSE", "status", "message"]
    failures, completed = 0, 0
    print(f"{operator} device={torch.npu.get_device_name(device)} golden=CPU_float64 "
          f"epsilon={EPSILON} reports={output_dir}", flush=True)
    with (output_dir / "accuracy.csv").open("w", newline="") as summary_file, \
         (output_dir / "accuracy_by_relation.csv").open("w", newline="") as relation_file:
        summary_writer = csv.DictWriter(summary_file, fieldnames=fields)
        relation_writer = csv.DictWriter(relation_file, fieldnames=fields)
        summary_writer.writeheader()
        relation_writer.writeheader()
        for case_id, case in enumerate(cases, 1):
            if args.cases and case_id not in args.cases:
                continue
            for idtype in args.idtypes:
                for dtype in args.dtypes:
                    seed = args.seed + case_id - 1
                    prepared, preparation_error = None, None
                    try:
                        prepared = prepare_case(case, sparse_format, getattr(torch, idtype),
                                                getattr(torch, dtype), device, seed)
                    except Exception as exc:
                        preparation_error = f"{type(exc).__name__}: {exc}"
                    for op in args.ops:
                        row = metadata(operator, case_id, case, idtype, dtype, seed, op)
                        row.update(relation="all", message="")
                        outputs = None
                        try:
                            if preparation_error:
                                raise RuntimeError(preparation_error)
                            graph, records, cpu_lhs, cpu_rhs, lhs, rhs = prepared
                            if hetero:
                                left = () if op == "copy_rhs" else lhs
                                right = () if op == "copy_lhs" else rhs
                                outputs = _gsddmm_hetero(
                                    graph._graph, op, len(left), *case.targets,
                                    lhs_and_rhs_tuple=left + right,
                                )
                            else:
                                etype = graph.canonical_etypes[0]
                                left = None if op == "copy_rhs" else relation_operand(graph, lhs, etype, case.targets[0])
                                right = None if op == "copy_lhs" else relation_operand(graph, rhs, etype, case.targets[1])
                                outputs = (_gsddmm(graph._graph, op, left, right, *case.targets),)
                            torch.npu.synchronize(device)
                            if len(outputs) != len(graph.canonical_etypes):
                                raise ValueError("Unexpected output relation count")
                            total = Errors()
                            feature = case.feature[:-1] + (1,) if op == "dot" else case.feature
                            for etype, actual in zip(graph.canonical_etypes, outputs):
                                rows, cols, sizes = records[etype]
                                expected = (sizes[2],) + feature
                                if tuple(actual.shape) != expected or actual.dtype != getattr(torch, dtype):
                                    raise ValueError(f"{etype}: expected {expected}/{dtype}, got {tuple(actual.shape)}/{actual.dtype}")
                                stats = measure_errors(
                                    actual,
                                    relation_operand(graph, cpu_lhs, etype, case.targets[0]),
                                    relation_operand(graph, cpu_rhs, etype, case.targets[1]),
                                    case.targets, rows, cols, op, args.chunk_edges,
                                )
                                relation_writer.writerow(dict(row, relation=str(etype), **stats.fields()))
                                total.merge(stats)
                            row.update(total.fields())
                        except Exception as exc:
                            row.update(status="error", message=f"{type(exc).__name__}: {exc}")
                        finally:
                            outputs = None
                        summary_writer.writerow(row)
                        summary_file.flush()
                        relation_file.flush()
                        completed += 1
                        failures += row["status"] != "ok"
                        metrics = " ".join(f"{key}={row[key]:.10e}" for key in ("MARE", "MERE", "RMSE") if key in row)
                        print(f"{operator} CASE={case_id:02d} targets={case.targets} "
                              f"{idtype}/{dtype} {op:9s} {metrics} status={row['status']} "
                              f"{row['message']}", flush=True)
                    # Drop CPU and NPU operands between dtype/CASE combinations.
                    prepared = None
                    graph = records = cpu_lhs = cpu_rhs = lhs = rhs = left = right = actual = None
    print(f"Completed {completed} combinations; execution/nonfinite failures={failures}; "
          f"reports={output_dir}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run_accuracy("SDDMMCsr", "csr", CASES)
