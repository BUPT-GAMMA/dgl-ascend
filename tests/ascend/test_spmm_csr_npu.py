"""Ascend SpMM CSR tests and CPU accuracy / NPU timing benchmark.

Run with pytest for unit tests, or source CANN's set_env.sh and run:

    PYTHONPATH=python:$PYTHONPATH python3 tests/ascend/test_spmm_csr_npu.py --device 4

Use --help to select graphs, data types, operations or repeat counts.
"""

import dgl
import pytest
import torch
from dgl._sparse_ops import (
    _CAPI_DGLKernelSpMM,
    _gspmm,
    to_dgl_nd,
    to_dgl_nd_for_write,
)

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an Ascend NPU"
)


def make_csc(idtype, mapped=True):
    # Row 1 spans several edge tiles, row 2 is empty, and source IDs repeat.
    ptr = torch.tensor([0, 2, 39, 39, 43, 44], dtype=idtype)
    cols = (torch.arange(44, dtype=idtype) * 3 + 1) % 5
    eids = (
        torch.arange(43, -1, -1, dtype=idtype)
        if mapped
        else torch.empty(0, dtype=idtype)
    )
    return dgl.graph(("csc", (ptr, cols, eids)), num_nodes=5, idtype=idtype)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(5,), (2, 513), (2, 3, 171), (4097,)])
@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
@pytest.mark.parametrize("op", ["copy_lhs", "copy_rhs"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_copy_reduce_full_rows(idtype, shape, reduce, op, dtype):
    graph = make_csc(idtype)
    n = graph.num_nodes() if op == "copy_lhs" else graph.num_edges()
    # Repeated values exercise tie-breaking for min/max.
    gen = torch.Generator().manual_seed(17)
    features = torch.randint(-4, 5, (n, *shape), generator=gen).float()

    def run(g, x):
        lhs, rhs = (x, None) if op == "copy_lhs" else (None, x)
        return _gspmm(g._graph, op, reduce, lhs, rhs)

    expected, args = run(graph, features)
    value, winners = run(graph.to("npu:0"), features.to("npu:0", dtype=dtype))
    expected[2] = 0  # Ascend returns zero for destinations without messages.
    torch.testing.assert_close(value.cpu(), expected.to(dtype), rtol=0, atol=0)
    if reduce != "sum":
        index = 0 if op == "copy_lhs" else 1
        torch.testing.assert_close(winners[index].cpu(), args[index], rtol=0, atol=0)


@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
def test_copy_rhs_implicit_edge_ids(reduce):
    graph = make_csc(torch.int64, mapped=False)
    edges = torch.arange(graph.num_edges(), dtype=torch.float32)
    expected, args = _gspmm(graph._graph, "copy_rhs", reduce, None, edges)
    value, winners = _gspmm(
        graph.to("npu:0")._graph, "copy_rhs", reduce, None, edges.to("npu:0")
    )
    expected[2] = 0
    torch.testing.assert_close(value.cpu(), expected)
    if reduce != "sum":
        torch.testing.assert_close(winners[1].cpu(), args[1])


@pytest.mark.parametrize("mapped", [False, True])
def test_copy_rhs_sum_csc_backward(mapped):
    graph = make_csc(torch.int64, mapped)
    _, dst = graph.edges(order="eid")
    # CSC for SpMM, COO for the SDDMM used by DGL's edge gradient.
    graph = graph.formats(["csc", "coo"]).to("npu:0")
    edges = torch.ones(graph.num_edges(), 3, device="npu:0", requires_grad=True)
    weights = torch.arange(graph.num_nodes() * 3).float().reshape(-1, 3)
    value = dgl.ops.gspmm(graph, "copy_rhs", "sum", None, edges)
    value.backward(weights.to("npu:0"))
    torch.testing.assert_close(edges.grad.cpu(), weights[dst])


@pytest.mark.parametrize("op", ["copy_lhs", "copy_rhs"])
@pytest.mark.parametrize("reduce", ["min", "max"])
def test_copy_extrema_backward(op, reduce):
    graph = dgl.graph(([2, 1, 0, 2, 1, 0], [1, 2, 1, 0, 0, 2])).formats("csc")
    n = graph.num_nodes() if op == "copy_lhs" else graph.num_edges()
    x = torch.arange(n * 3).reshape(n, 3).float() % 5
    weights = torch.arange(1, 10).reshape(3, 3).float()

    def grad(device):
        features = x.to(device).requires_grad_()
        lhs, rhs = (features, None) if op == "copy_lhs" else (None, features)
        value = dgl.ops.gspmm(graph.to(device), op, reduce, lhs, rhs)
        value.backward(weights.to(device))
        return features.grad.cpu()

    torch.testing.assert_close(grad("npu:0"), grad("cpu"))


@pytest.mark.parametrize("op", ["copy_lhs", "copy_rhs"])
@pytest.mark.parametrize("reduce", ["min", "max"])
@pytest.mark.parametrize("edgeless", [False, True])
def test_extrema_empty_rows(op, reduce, edgeless):
    endpoints = ([], []) if edgeless else ([3, 0], [1, 2])
    graph = dgl.graph(endpoints, num_nodes=4).formats("csc").to("npu:0")
    n = graph.num_nodes() if op == "copy_lhs" else graph.num_edges()
    x = torch.ones(n, 2, 3, device="npu:0")
    lhs, rhs = (x, None) if op == "copy_lhs" else (None, x)
    out, args = _gspmm(graph._graph, op, reduce, lhs, rhs)
    torch.testing.assert_close(out.cpu()[[0, 3]], torch.zeros(2, 2, 3))
    arg = args[0] if op == "copy_lhs" else args[1]
    assert not arg.cpu()[[0, 3]].any()


@pytest.mark.parametrize("op", ["copy_lhs", "copy_rhs"])
@pytest.mark.parametrize("reduce", ["min", "max"])
def test_extrema_empty_row_backward_matches_dgl(op, reduce):
    graph = dgl.graph(([3, 0], [1, 2]), num_nodes=4).formats("csc")
    n = graph.num_nodes() if op == "copy_lhs" else graph.num_edges()

    def grad(device):
        x = torch.ones(n, 2, 3, device=device, requires_grad=True)
        lhs, rhs = (x, None) if op == "copy_lhs" else (None, x)
        out = dgl.ops.gspmm(graph.to(device), op, reduce, lhs, rhs)
        # Backpropagate through the empty destinations using DGL's saved IDs.
        (out[0].sum() + out[3].sum()).backward()
        return x.grad.cpu()

    torch.testing.assert_close(grad("npu:0"), grad("cpu"))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("op", ["add", "mul"])
@pytest.mark.parametrize("reduce", ["sum", "min", "max"])
@pytest.mark.parametrize(
    "node_shape,edge_shape,mapped",
    [
        # Exercise both edge ID paths for direct loads and scalar broadcasts.
        ((65,), (65,), False),
        ((1025,), (1025,), True),
        ((1,), (65,), False),
        ((65,), (1,), True),
        ((2, 1), (1, 3), True),
        ((3, 1), (3, 17), True),
        ((2, 5, 3), (2, 1, 3), False),
        ((2, 1, 3, 1), (1, 4, 1, 5), True),
        # Wide inputs with one or both broadcast offset tables.
        ((3, 1025), (3, 1), True),
        ((1, 1031), (3, 1), True),
        ((3, 1), (1, 1031), False),
        # Keep the full row and both int64 winner arrays within the UB budget.
        ((2, 1, 641), (1, 3, 1), False),
        ((4, 1), (1, 961), True),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_binary_messages_and_winners(
    idtype, op, reduce, node_shape, edge_shape, mapped, dtype
):
    graph = make_csc(idtype, mapped)
    gen = torch.Generator().manual_seed(17)
    u = torch.randint(-3, 4, (graph.num_nodes(), *node_shape), generator=gen).float()
    e = torch.randint(-3, 4, (graph.num_edges(), *edge_shape), generator=gen).float()
    expected, args = _gspmm(graph._graph, op, reduce, u, e)
    expected[2] = 0  # CPU max/min return infinities for this empty row.
    value, winners = _gspmm(
        graph.to("npu:0")._graph, op, reduce, u.to("npu:0", dtype), e.to("npu:0", dtype)
    )
    torch.testing.assert_close(value.cpu(), expected.to(dtype), rtol=0, atol=0)
    if reduce != "sum":
        for actual, reference in zip(winners, args):
            torch.testing.assert_close(actual.cpu(), reference)


@pytest.mark.parametrize("reduce", ["sum", "min", "max"])
@pytest.mark.parametrize("op", ["copy_lhs", "mul"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_full_feature_row_must_fit_in_ub(op, reduce, dtype):
    graph = dgl.graph(([0], [0])).formats("csc").to("npu:0")
    if op == "copy_lhs":
        nodes = torch.ones(1, 65536, device="npu:0", dtype=dtype)
        edges = None
    else:
        # Both inputs are small, but broadcasting expands the output to 65536.
        nodes = torch.ones(1, 128, 1, device="npu:0", dtype=dtype)
        edges = torch.ones(1, 1, 512, device="npu:0", dtype=dtype)
    with pytest.raises(
        dgl.DGLError,
        match=r"SpMMCsr cannot fit one complete feature row in UB .*feature length 65536",
    ):
        _gspmm(graph._graph, op, reduce, nodes, edges)


@pytest.mark.parametrize("node_size,edge_size", [(0, 1), (1, 0)])
def test_broadcast_rejects_empty_input_for_nonempty_output(node_size, edge_size):
    # A single row keeps the zero-width tensor contiguous in DGL and PyTorch.
    graph = dgl.graph(([0], [0])).formats("csc").to("npu:0")
    nodes = torch.empty(1, node_size, device="npu:0")
    edges = torch.empty(1, edge_size, device="npu:0")
    with pytest.raises(dgl.DGLError, match="cannot broadcast empty features"):
        _gspmm(graph._graph, "mul", "sum", nodes, edges)


@pytest.mark.parametrize("op", ["add", "mul"])
@pytest.mark.parametrize("reduce", ["sum", "min", "max"])
@pytest.mark.parametrize("formats", ["coo", ["csc", "coo"]])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_binary_broadcast_backward(op, reduce, formats, dtype):
    # Restrict the loss to the three destinations with incoming messages.
    src = torch.tensor([2, 1, 3, 0, 3, 0])
    dst = torch.tensor([1, 2, 0, 1, 2, 0])
    graph = dgl.graph((src, dst)).formats(formats).to("npu:0")
    u = torch.arange(1, 9).float().reshape(4, 2, 1).requires_grad_()
    e = torch.arange(1, 19).float().reshape(6, 1, 3).requires_grad_()
    messages = u[src] + e if op == "add" else u[src] * e
    outputs = []
    for row in range(3):
        incoming = messages[dst == row]
        if reduce == "sum":
            outputs.append(incoming.sum(dim=0))
        else:
            outputs.append(getattr(incoming, reduce)(dim=0).values)
    weights = torch.arange(1, 19).float().reshape(3, 2, 3)
    torch.stack(outputs).backward(weights)
    nodes = u.detach().to("npu:0", dtype).requires_grad_()
    edges = e.detach().to("npu:0", dtype).requires_grad_()
    result = dgl.ops.gspmm(graph, op, reduce, nodes, edges)
    torch.testing.assert_close(result[3].cpu(), torch.zeros(2, 3, dtype=dtype))
    result[:3].backward(weights.to("npu:0", dtype))
    torch.testing.assert_close(nodes.grad.cpu(), u.grad.to(dtype))
    torch.testing.assert_close(edges.grad.cpu(), e.grad.to(dtype))


@pytest.mark.parametrize("op", ["add", "mul"])
@pytest.mark.parametrize("reduce", ["sum", "min", "max"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_binary_edgeless(op, reduce, dtype):
    graph = dgl.graph(([], []), num_nodes=3).to("npu:0")
    nodes = torch.ones(3, 2, device="npu:0", dtype=dtype, requires_grad=True)
    edges = torch.empty(0, 1, device="npu:0", dtype=dtype, requires_grad=True)
    result = dgl.ops.gspmm(graph, op, reduce, nodes, edges)
    torch.testing.assert_close(result.cpu(), torch.zeros(3, 2, dtype=dtype))
    # Native min/max backward indexes the winning edge, which requires an edge.
    if reduce == "sum":
        result.sum().backward()
        torch.testing.assert_close(nodes.grad.cpu(), torch.zeros(3, 2, dtype=dtype))
        torch.testing.assert_close(edges.grad.cpu(), torch.empty(0, 1, dtype=dtype))


def test_copy_rhs_max_gradients():
    graph = dgl.graph(([0, 1, 2], [1, 1, 2])).formats("csc").to("npu:0")
    edges = torch.tensor([[1.], [3.], [2.]], device="npu:0", requires_grad=True)
    result = dgl.ops.gspmm(graph, "copy_rhs", "max", None, edges)
    result[1:].sum().backward()
    torch.testing.assert_close(result.cpu(), torch.tensor([[0.], [3.], [2.]]))
    torch.testing.assert_close(edges.grad.cpu(), torch.tensor([[0.], [1.], [1.]]))


def empty_features(num_rows, dtype):
    if dtype is None:
        return None
    return torch.empty(num_rows, 3, dtype=dtype, device="npu:0")


@pytest.mark.parametrize("edgeless", [False, True])
@pytest.mark.parametrize("node_dtype,edge_dtype", [
    (torch.float64, torch.float32),
    (torch.float16, torch.float32),
    (torch.float32, torch.float16),
])
def test_mixed_features(edgeless, node_dtype, edge_dtype):
    endpoints = ([], []) if edgeless else ([0], [1])
    graph = dgl.graph(endpoints, num_nodes=2).formats("csc").to("npu:0")
    u = empty_features(graph.num_nodes(), node_dtype)
    e = empty_features(graph.num_edges(), edge_dtype)
    with pytest.raises(dgl.DGLError, match="doesn't match edge features"):
        dgl.ops.gspmm(graph, "mul", "sum", u, e)


@pytest.mark.parametrize("op,dtype", [
    ("copy_lhs", torch.bfloat16),
    ("copy_rhs", torch.int64),
])
def test_unsupported_kernel_dtype(op, dtype):
    graph = dgl.graph(([0], [1])).formats("csc").to("npu:0")
    u = empty_features(2, dtype) if op == "copy_lhs" else None
    e = empty_features(1, dtype) if op == "copy_rhs" else None
    with pytest.raises(dgl.DGLError, match="Feature data"):
        dgl.ops.gspmm(graph, op, "sum", u, e)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
def test_edgeless_copy_skips_kernel(dtype):
    graph = dgl.graph(([], []), num_nodes=2).formats("csc").to("npu:0")
    out = dgl.ops.copy_e_sum(graph, empty_features(0, dtype))
    torch.testing.assert_close(out.cpu(), torch.zeros(2, 3, dtype=dtype))


@pytest.mark.parametrize("edgeless", [False, True])
def test_div_promotes_integer_edge_features(edgeless):
    endpoints = ([], []) if edgeless else ([0], [1])
    graph = dgl.graph(endpoints, num_nodes=2).formats("csc").to("npu:0")
    nodes = torch.ones(2, 1, device="npu:0")
    edges = torch.full((graph.num_edges(), 1), 2, device="npu:0", dtype=torch.int32)
    out = dgl.ops.gspmm(graph, "div", "sum", nodes, edges)
    expected = torch.tensor([[0.0], [0.0 if edgeless else 0.5]])
    torch.testing.assert_close(out.cpu(), expected)


@pytest.mark.parametrize("op", ["copy_rhs", "div"])
def test_edgeless_heterograph_dtype(op):
    graph = dgl.heterograph(
        {("n", "a", "n"): ([], []), ("n", "b", "n"): ([], [])},
        num_nodes_dict={"n": 2},
    ).to("npu:0")
    nodes = [torch.ones(2, 3, device="npu:0")] if op == "div" else None
    edges = [torch.empty(0, 3, device="npu:0") for _ in graph.etypes]
    with torch.autocast("npu", dtype=torch.float16):
        (out,) = dgl.ops.gspmm(graph, op, "sum", nodes, edges)
        torch.testing.assert_close(out.cpu(), torch.zeros(2, 3, dtype=torch.float16))
        edges = [edge.int() for edge in edges]
        (out,) = dgl.ops.gspmm(graph, op, "sum", nodes, edges)
        dtype = torch.float16 if op == "div" else torch.int32
        torch.testing.assert_close(out.cpu(), torch.zeros(2, 3, dtype=dtype))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("fmt", ["csc", "coo"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("op", ["copy_lhs", "copy_rhs", "add", "mul"])
def test_native_dtype_dispatch(idtype, fmt, dtype, op):
    graph = dgl.graph(([0, 1], [1, 0]), idtype=idtype).formats(fmt).to("npu:0")
    u = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    e = torch.tensor([[2, 1, -1], [0, -2, 3]], dtype=dtype)
    messages = {"copy_lhs": u, "copy_rhs": e, "add": u + e, "mul": u * e}
    out = torch.empty_like(u, device="npu:0")
    _CAPI_DGLKernelSpMM(
        graph._graph,
        op,
        "sum",
        to_dgl_nd(None if op == "copy_rhs" else u.to(out.device)),
        to_dgl_nd(None if op == "copy_lhs" else e.to(out.device)),
        to_dgl_nd_for_write(out),
        to_dgl_nd_for_write(None),
        to_dgl_nd_for_write(None),
    )
    torch.testing.assert_close(out.cpu(), messages[op].flip(0), rtol=0, atol=0)


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_fp16_sum_accumulates_across_tiles(idtype):
    # A running FP16 sum of ones stops changing at 2048.
    src = torch.zeros(4096, dtype=idtype)
    graph = dgl.graph((src, src), num_nodes=2).formats("csc").to("npu:0")
    nodes = torch.ones(2, 3, device="npu:0", dtype=torch.float16)
    result = dgl.ops.copy_u_sum(graph, nodes)
    expected = torch.tensor([[4096] * 3, [0] * 3], dtype=torch.float16)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
@pytest.mark.parametrize("op", ["sub", "div"])
@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
def test_native_binary(op, reduce, dtype):
    # Direct entry bypasses the public sub/div rewrites.
    graph = make_csc(torch.int32)
    nodes = torch.arange(15).reshape(5, 3, 1).float() / 8
    edges = 2.0 ** (torch.arange(44 * 17).reshape(44, 1, 17).float() % 4)
    expected, ids = _gspmm(graph._graph, op, reduce, nodes, edges)
    expected[2] = 0
    result, args = _gspmm(
        graph.to("npu:0")._graph,
        op,
        reduce,
        nodes.to("npu:0", dtype),
        edges.to("npu:0", dtype),
    )
    torch.testing.assert_close(result.cpu(), expected.to(dtype), rtol=0, atol=0)
    if reduce != "sum":
        for actual, reference in zip(args, ids):
            torch.testing.assert_close(actual.cpu(), reference)


@pytest.mark.parametrize("reduce,width", [("sum", 100), ("max", 70), ("min", 70)])
def test_fp16_wide_broadcast(reduce, width):
    # On 910B2 these layouts leave room for just one edge per tile. Converting
    # the offsets still needs a full row of int32 scratch space.
    graph = dgl.graph(([1, 0], [0, 0]), num_nodes=2, idtype=torch.int64).formats("csc")
    gen = torch.Generator().manual_seed(124)
    nodes = torch.randn(2, 64, 1, generator=gen).half()
    edges = torch.randn(2, 1, width, generator=gen).half()
    messages = nodes[[1, 0]] * edges
    result, (arg_u, arg_e) = _gspmm(
        graph.to("npu:0")._graph, "mul", reduce, nodes.to("npu:0"), edges.to("npu:0")
    )
    if reduce == "sum":
        expected = messages.float().sum(0).half()
    else:
        expected, positions = getattr(messages, reduce)(dim=0)
        torch.testing.assert_close(arg_e[0].cpu(), positions)
        torch.testing.assert_close(arg_u[0].cpu(), 1 - positions)
    torch.testing.assert_close(result[0].cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(result[1].cpu(), torch.zeros_like(expected))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
def test_fp64_computes_in_fp32(idtype, reduce):
    # CSC visits source 0 and edge 1 first. The first two columns become
    # ties after the input casts, and the last column sums to zero in FP32.
    ptr = torch.tensor([0, 2, 2], dtype=idtype)
    src = torch.tensor([0, 1], dtype=idtype)
    eids = torch.tensor([1, 0], dtype=idtype)
    graph = dgl.graph(("csc", (ptr, src, eids)), num_nodes=2, idtype=idtype)
    eps = 2.0**-30
    nodes = torch.tensor(
        [[1, 0, 2**24 + 1], [1 + eps, 0, -(2**24)]], dtype=torch.float64
    )
    edges = torch.tensor([[0, 1 - eps, 0], [0, 1, 0]], dtype=torch.float64)
    expected, ids = _gspmm(graph._graph, "add", reduce, nodes.float(), edges.float())
    expected[1] = 0
    result, args = _gspmm(
        graph.to("npu:0")._graph, "add", reduce, nodes.to("npu:0"), edges.to("npu:0")
    )
    torch.testing.assert_close(result.cpu(), expected.double(), rtol=0, atol=0)
    if reduce != "sum":
        for actual, reference in zip(args, ids):
            torch.testing.assert_close(actual.cpu(), reference)


@pytest.mark.parametrize("fmt", [["csc", "coo"], "coo"])
@pytest.mark.parametrize("reduce", ["sum", "mean", "max", "min"])
def test_fp64_div_forward_backward(fmt, reduce):
    # Both the reciprocal and the division by degree take place outside SpMM.
    graph = dgl.graph(([2, 0, 1, 0], [1, 1, 1, 2])).formats(fmt).to("npu:0")
    gen = torch.Generator().manual_seed(73)
    u = torch.rand(3, 2, 1, generator=gen, dtype=torch.float64)
    e = torch.rand(4, 1, 3, generator=gen, dtype=torch.float64) + 0.1
    weights = torch.rand(3, 2, 3, generator=gen, dtype=torch.float64)

    def run(explicit):
        nodes = u.to("npu:0").requires_grad_()
        edges = e.to("npu:0").requires_grad_()
        if explicit:
            reducer = "sum" if reduce == "mean" else reduce
            out = dgl.ops.gspmm(graph, "mul", reducer, nodes, 1.0 / edges)
            if reduce == "mean":
                degree = torch.tensor([1, 3, 1], dtype=u.dtype, device=out.device)
                out = out / degree.view(-1, 1, 1)
        else:
            out = dgl.ops.gspmm(graph, "div", reduce, nodes, edges)
        out.backward(weights.to("npu:0"))
        return out.detach().cpu(), nodes.grad.cpu(), edges.grad.cpu()

    for actual, expected in zip(run(explicit=False), run(explicit=True)):
        assert actual.dtype == torch.float64
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["csc", "coo"])
def test_spmm_nondefault_stream(monkeypatch, fmt):
    src = torch.tensor([2, 0, 1, 0])
    dst = torch.tensor([1, 1, 1, 2])
    graph = dgl.graph((src, dst)).formats(fmt).to("npu:0")
    torch.npu.synchronize()
    # Isolate the kernel's input synchronization from DGL's global FFI barrier.
    monkeypatch.setenv("DGL_ASCEND_STREAM_BRIDGE", "0")
    nodes = torch.arange(3 * 17 * 2).float().reshape(3, 17, 2)
    edges = torch.arange(4 * 17).float().reshape(4, 1, 17)
    with torch.npu.stream(torch.npu.Stream(device="npu:0")):
        u = (nodes.to("npu:0") + 1).transpose(1, 2)
        e = edges.to("npu:0") * 2
        result = dgl.ops.u_mul_e_sum(graph, u, e).cpu()
    messages = (nodes[src] + 1).transpose(1, 2) * (edges * 2)
    expected = torch.zeros(3, 2, 17).index_add(0, dst, messages)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize("fmt", [["csc", "coo"], "coo"])
@pytest.mark.parametrize("op", ["copy_lhs", "copy_rhs", "mul"])
def test_spmm_noncontiguous_features(fmt, op):
    src = torch.arange(16)
    graph = dgl.graph((src, src.roll(1))).formats(fmt).to("npu:0")
    values = torch.arange(16 * 32).float().reshape(32, 16).t()
    x = values.t().to("npu:0").t().requires_grad_()
    assert not x.is_contiguous()
    u = None if op == "copy_rhs" else x
    e = x if op == "copy_rhs" else None
    if op == "mul":
        e = torch.full_like(x, 2)
    result = dgl.ops.gspmm(graph, op, "sum", u, e)
    result.backward(values.to("npu:0"))
    scale = 2 if op == "mul" else 1
    torch.testing.assert_close(result.cpu(), values.roll(-1, 0) * scale)
    torch.testing.assert_close(x.grad.cpu(), values.roll(1, 0) * scale)


if __name__ == "__main__":
    from bench_spmm_npu import main

    main("csr")
