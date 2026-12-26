"""Deterministic CSR inputs shared by the Ascend row accuracy and timing tests.

Keep the order of the four tables in section 3.1.2. The seed of each case
depends on its table position, never on index width or on the tests selected.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix

DATA = "CSRGetRowData"
NNZ = "CSRGetRowNNZ"
COLUMNS = "CSRGetRowColumnIndices"
SLICE = "CSRSliceRows"

SMALL = (33, 65, 127)
MEDIUM = (128, 256, 511)
TAIL = (1024, 1024, 8192)
REGULAR = (4096, 4096, 65536)
TYPICAL = (10000, 10000, 500000)
STRESS = (100000, 100000, 2000000)
SAMPLED = (12000, 2000, 60000)


@dataclass(frozen=True)
class Case:
    op: str
    name: str
    shape: Tuple[int, int, int]
    # A row ID, a batch length or a half-open interval.
    selection: Union[int, Tuple[int, int]]
    # Batch degree queries return one count per row, with no fixed total.
    output_nnz: Optional[int] = None


QUERIES = (
    Case(DATA, "last", MEDIUM, 127, 2),
    Case(DATA, "long_tail", TAIL, 0, 256),
    Case(DATA, "typical", TYPICAL, 0, 512),
    Case(DATA, "stress", STRESS, 0, 2048),
    Case(DATA, "ascending", SMALL, 16, 31),
    Case(DATA, "descending", SMALL, 16, 31),
    Case(DATA, "random", MEDIUM, 64, 17),
    Case(DATA, "sampled", SAMPLED, 0, 512),
    Case(DATA, "implicit_empty", SMALL, 16, 0),
    Case(DATA, "length33", (1, 65, 33), 0, 33),
    Case(NNZ, "all_rows", TAIL, 1024),
    Case(NNZ, "typical", TYPICAL, 65536),
    Case(NNZ, "stress", STRESS, 1000000),
    Case(NNZ, "first", SMALL, 0, 4),
    Case(NNZ, "last", MEDIUM, 127, 2),
    Case(NNZ, "long_tail", REGULAR, 0, 8192),
    Case(NNZ, "unordered", REGULAR, 4096),
    Case(NNZ, "sampled", SAMPLED, 2000),
    Case(NNZ, "empty_batch", SMALL, 0),
    Case(NNZ, "length31", MEDIUM, 31),
    Case(NNZ, "length32", MEDIUM, 32),
    Case(NNZ, "length33", MEDIUM, 33),
    Case(NNZ, "empty_degrees", REGULAR, 4096),
    Case(NNZ, "giant_degree", REGULAR, 4096),
    Case(COLUMNS, "empty", (7, 5, 11), 6, 0),
    Case(COLUMNS, "single", (7, 5, 11), 3, 1),
    Case(COLUMNS, "first", SMALL, 0, 4),
    Case(COLUMNS, "last", MEDIUM, 127, 2),
    Case(COLUMNS, "long_tail", TAIL, 0, 256),
    Case(COLUMNS, "typical", TYPICAL, 0, 512),
    Case(COLUMNS, "stress", STRESS, 0, 2048),
    Case(COLUMNS, "sorted", SMALL, 16, 31),
    Case(COLUMNS, "reverse", SMALL, 16, 31),
    Case(COLUMNS, "duplicates", (1, 65, 129), 0, 129),
    Case(COLUMNS, "middle", REGULAR, 2048, 16),
    Case(COLUMNS, "sampled", SAMPLED, 0, 512),
    Case(COLUMNS, "edgeless", (33, 65, 0), 16, 0),
    Case(COLUMNS, "length31", (1, 65, 31), 0, 31),
    Case(COLUMNS, "length33", (1, 65, 33), 0, 33),
    Case(COLUMNS, "constant", (1, 65, 129), 0, 129),
    Case(COLUMNS, "dense", (1, 4096, 4096), 0, 4096),
)

SLICES = (
    Case(SLICE, "empty_range", (7, 5, 11), (0, 0), 0),
    Case(SLICE, "single_range", (7, 5, 11), (3, 4), 2),
    Case(SLICE, "unaligned_range", SMALL, (3, 29), 100),
    Case(SLICE, "discrete", MEDIUM, 31, 123),
    Case(SLICE, "unordered_repeated", TAIL, 127, 1024),
    Case(SLICE, "typical", TYPICAL, 4096, 200000),
    Case(SLICE, "stress", STRESS, 50000, 1000000),
    Case(SLICE, "last_range", SMALL, (32, 33), 4),
    Case(SLICE, "full_range", REGULAR, (0, 4096), 65536),
    Case(SLICE, "empty_rows", REGULAR, 0, 0),
    Case(SLICE, "repeat_one", REGULAR, 1024, 16384),
    Case(SLICE, "neighbor_sampling", SAMPLED, 2000, 30000),
    Case(SLICE, "first_half", REGULAR, (0, 2048), 32768),
    Case(SLICE, "second_half", REGULAR, (2048, 4096), 32768),
    Case(SLICE, "ascending", REGULAR, 1024, 16384),
    Case(SLICE, "descending", REGULAR, 1024, 16384),
    Case(SLICE, "random_rows", TYPICAL, 4096, 200000),
    Case(SLICE, "no_data", REGULAR, 1024, 16384),
    Case(SLICE, "ordered_data", REGULAR, 1024, 16384),
    Case(SLICE, "long_tail", TYPICAL, 4096, 250000),
)


def _distribute(count, total, rng, long_tail=False):
    if count == 0:
        if total:
            raise ValueError("Nonzero edge count for an empty row set")
        return np.empty(0, dtype=np.int64)
    weights = np.ones(count)
    if long_tail:
        weights = np.minimum(40.0, (count / np.arange(1, count + 1)) ** 0.85)
        rng.shuffle(weights)
    return rng.multinomial(total, weights / weights.sum())


def _slice_rows(case, rng):
    nr, _, nnz = case.shape
    size = case.selection
    if isinstance(size, tuple):
        rows = np.arange(*size)
    elif case.name == "repeat_one":
        rows = np.full(size, rng.integers(nr))
    else:
        rows = rng.choice(nr, size=size, replace=False)
        if case.name == "unordered_repeated":
            rows[-1] = rows[0]
        elif case.name == "ascending":
            rows.sort()
        elif case.name == "descending":
            rows = np.sort(rows)[::-1]

    # Repeated rows contribute once to the input and once per occurrence
    # to the output. Distribute the remaining edges in the two sets separately.
    unique, counts = np.unique(rows, return_counts=True)
    repeated = unique[counts > 1]
    single = unique[counts == 1]
    other = np.setdiff1d(np.arange(nr), unique, assume_unique=True)
    degrees = np.zeros(nr, dtype=np.int64)
    if repeated.size:
        degrees[repeated] = case.output_nnz // len(rows)
    copies = degrees[repeated] @ counts[counts > 1]
    tail = case.name == "long_tail"
    degrees[single] = _distribute(
        len(single), case.output_nnz - copies, rng, tail
    )
    degrees[other] = _distribute(len(other), nnz - degrees.sum(), rng, tail)
    return degrees, rows


def _query_degrees(case, rng):
    nr, _, nnz = case.shape
    degrees = np.zeros(nr, dtype=np.int64)
    free = np.ones(nr, dtype=bool)
    if case.output_nnz is not None:
        degrees[case.selection] = case.output_nnz
        free[case.selection] = False
    elif case.name == "empty_degrees":
        free[::2] = False
    elif case.name == "giant_degree":
        degrees[0] = 8192
        free[0] = False
    remaining = nnz - degrees.sum()
    if remaining:
        weights = rng.uniform(0.25, 1.75, free.sum())
        if case.name == "long_tail":
            weights = 1.0 / np.sqrt(1 + rng.permutation(free.sum()))
        degrees[free] = rng.multinomial(remaining, weights / weights.sum())
    return degrees


def _batch_ids(case, degrees, rng):
    size = case.selection
    if case.name == "all_rows":
        return np.arange(size)
    if case.name == "unordered":
        return rng.permutation(size)
    if case.name == "empty_degrees":
        return rng.choice(np.flatnonzero(degrees == 0), size=size)
    rows = rng.integers(len(degrees), size=size)
    if case.name == "giant_degree":
        rows[::4] = 0
    return rows


def make_input(case, dtype):
    """Return CSR arrays and a scalar, vector or slice for the public API."""
    _, nc, nnz = case.shape
    if case.op == SLICE:
        rng = np.random.default_rng([2026, SLICES.index(case) + 1])
        degrees, rows = _slice_rows(case, rng)
        if isinstance(case.selection, tuple):
            rows = slice(*case.selection)
        else:
            rows = rows.astype(dtype)
    else:
        rng = np.random.default_rng([2026, QUERIES.index(case)])
        degrees = _query_degrees(case, rng)
        rows = case.selection

    ptr = np.r_[0, degrees.cumsum()].astype(dtype)
    cols = rng.integers(nc, size=nnz).astype(dtype)
    if case.op == COLUMNS:
        if case.name in ("sorted", "reverse"):
            values = np.sort(
                rng.choice(nc, size=case.output_nnz, replace=False)
            )
            cols[ptr[rows] : ptr[rows + 1]] = (
                values if case.name == "sorted" else values[::-1]
            )
        elif case.name == "duplicates":
            cols[:] = np.arange(nnz) % 7
        elif case.name == "constant":
            cols.fill(nc // 2)
        elif case.name == "dense":
            cols[:] = np.arange(nc)
    elif case.op == NNZ and case.output_nnz is None:
        rows = _batch_ids(case, degrees, rng).astype(dtype)

    ids = None
    if case.op in (DATA, SLICE) and case.name not in (
        "implicit_empty",
        "no_data",
    ):
        if (case.op, case.name) in (
            (DATA, "ascending"),
            (SLICE, "ordered_data"),
        ):
            ids = np.arange(nnz, dtype=dtype)
        elif case.op == DATA and case.name == "descending":
            ids = np.arange(nnz - 1, -1, -1, dtype=dtype)
        else:
            ids = rng.permutation(nnz).astype(dtype)
    return ptr, cols, ids, rows


def select_device(index):
    """The device index is logical after setting ASCEND_RT_VISIBLE_DEVICES."""
    import torch
    import torch_npu  # noqa: F401  Register the NPU backend before importing DGL.

    if not 0 <= index < torch.npu.device_count():
        raise ValueError(f"Logical NPU {index} is unavailable")
    device = torch.device(f"npu:{index}")
    torch.npu.set_device(device)
    import dgl

    print("DGL", dgl.__file__, torch.npu.get_device_name(device), flush=True)
    return device


class RowTest:
    """Build DGL inputs and an independent SciPy result before any timing."""

    def __init__(self, case, dtype):
        self.case = case
        self.dtype = np.dtype(dtype)
        self.ptr, self.cols, self.ids, self.rows = make_input(case, dtype)
        nr, nc, nnz = case.shape
        values = self.ids
        if values is None:
            # from_csr(val=None) supplies unit values. Graph CSR without
            # edge IDs uses the positions in the original CSR instead.
            if case.op == SLICE:
                values = np.ones(nnz, dtype=np.float32)
            else:
                values = np.arange(nnz, dtype=dtype)
        csr = csr_matrix((values, self.cols, self.ptr), shape=(nr, nc))
        if csr.nnz != nnz:
            raise ValueError(f"{case} has {csr.nnz} input entries")
        if case.op == SLICE:
            self.expected = csr[self.rows]
            count = (
                self.rows.stop - self.rows.start
                if isinstance(self.rows, slice)
                else len(self.rows)
            )
            if (*self.expected.shape, self.expected.nnz) != (
                count,
                nc,
                case.output_nnz,
            ):
                raise ValueError(f"Incorrect slice shape for {case}")
        elif case.output_nnz is None:
            self.expected = csr.getnnz(axis=1)[self.rows]
        else:
            row = csr.getrow(self.rows)
            if row.nnz != case.output_nnz:
                raise ValueError(f"Incorrect row length for {case}")
            self.expected = {
                DATA: row.data,
                COLUMNS: row.indices,
                NNZ: row.nnz,
            }[case.op]

    def api(self, incoming=False):
        if self.case.op == SLICE:
            return (
                "range_select"
                if isinstance(self.rows, slice)
                else "index_select"
            )
        if self.case.op == NNZ:
            return "in_degrees" if incoming else "out_degrees"
        return "out_edges" if self.case.op == DATA else "successors"

    def prepare(self, device, incoming=False):
        """Return a callable doing only the selected public DGL operation."""
        import dgl
        import torch

        nr, nc, _ = self.case.shape
        ptr = torch.from_numpy(self.ptr)
        cols = torch.from_numpy(self.cols)
        ids = None if self.ids is None else torch.from_numpy(self.ids)
        rows = self.rows
        if isinstance(rows, np.ndarray):
            rows = torch.from_numpy(rows).to(device)
        if self.case.op == SLICE:
            import dgl.sparse as sp

            matrix = sp.from_csr(
                ptr.to(device),
                cols.to(device),
                None if ids is None else ids.to(device),
                shape=(nr, nc),
            )
            if isinstance(rows, slice):
                return lambda: matrix.range_select(0, rows)
            return lambda: matrix.index_select(0, rows)

        # For in_degrees the same compressed arrays represent the CSC of
        # the transpose. Keep the requested format so no COO path is tested.
        fmt = "csc" if incoming else "csr"
        src, dst = ("col", "row") if incoming else ("row", "col")
        if ids is None:
            ids = torch.empty(0, dtype=ptr.dtype)
        graph = dgl.heterograph(
            {(src, "edge", dst): (fmt, (ptr, cols, ids))},
            num_nodes_dict={"row": nr, "col": nc},
            idtype=ptr.dtype,
        ).to(device)
        if graph.formats()["created"] != [fmt]:
            raise AssertionError(f"Expected graph in {fmt} format")
        if self.case.op == DATA:
            return lambda: graph.out_edges(rows, form="eid")
        if self.case.op == COLUMNS:
            return lambda: graph.successors(rows)
        degree = graph.in_degrees if incoming else graph.out_degrees
        return lambda: degree(rows)

    def check(self, result, device):
        def check_tensor(tensor, expected, name, dtype):
            if tensor.device != device or tuple(tensor.shape) != expected.shape:
                raise AssertionError(
                    f"{name} on {tensor.device} with shape {tensor.shape}"
                )
            array = tensor.cpu().numpy()
            if array.dtype != dtype:
                raise AssertionError(
                    f"{name} has dtype {array.dtype}, expected {dtype}"
                )
            np.testing.assert_array_equal(array, expected, err_msg=name)

        if self.case.op == SLICE:
            ref = self.expected
            if tuple(result.shape) != ref.shape or result.nnz != ref.nnz:
                raise AssertionError(
                    f"Unexpected CSR shape {result.shape}, nnz={result.nnz}"
                )
            ptr, cols, perm = result.csr()
            if perm is not None:
                raise AssertionError(
                    "Slice values must already be in CSR order"
                )
            check_tensor(ptr, ref.indptr, "indptr", self.dtype)
            check_tensor(cols, ref.indices, "indices", self.dtype)
            check_tensor(result.val, ref.data, "values", ref.data.dtype)
        elif self.case.op == NNZ and isinstance(self.rows, int):
            if type(result) is not int or result != self.expected:
                raise AssertionError(
                    f"Expected integer {self.expected}, got {result!r}"
                )
        else:
            check_tensor(result, self.expected, self.case.op, self.dtype)
