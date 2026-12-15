"""Ascend SpMM COO tests and CPU accuracy / NPU timing benchmark.

Run with pytest for unit tests, or source CANN's set_env.sh and run:

    PYTHONPATH=python:$PYTHONPATH python3 tests/ascend/test_spmm_coo_npu.py --device 4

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


def make_graph(src, dst, num_src, num_dst):
    return (
        dgl.heterograph(
            {("u", "r", "v"): (src, dst)},
            num_nodes_dict={"u": num_src, "v": num_dst},
            idtype=src.dtype,
        )
        .formats("coo")
        .to("npu:0")
    )


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("op", ["copy_lhs", "copy_rhs", "add", "sub", "mul", "div"])
@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
@pytest.mark.parametrize("dst_sorted", [False, True])
def test_coo_reductions(idtype, dtype, op, reduce, dst_sorted):
    # Destination 6 spans several tiles and many
    # destinations, including the first and last, have no incoming edges.
    src = (torch.arange(145, dtype=idtype) * 7 + 1) % 13
    dst = torch.tensor([6, 41, 6, 2, 6, 65, 9, 6, 41], dtype=idtype).repeat(17)[:145]
    if dst_sorted:
        order = dst.argsort(stable=True)
        src, dst = src[order], dst[order]
    graph = make_graph(src, dst, 13, 71)
    u = (torch.arange(13 * 3).reshape(13, 3, 1) % 7 - 3).float()
    e = 2.0 ** (torch.arange(145 * 17).reshape(145, 1, 17).float() % 4)
    nodes = u.to("npu:0", dtype) if op != "copy_rhs" else None
    edges = e.to("npu:0", dtype) if op != "copy_lhs" else None
    out, (arg_u, arg_e) = _gspmm(graph._graph, op, reduce, nodes, edges)

    messages = {
        "copy_lhs": u[src],
        "copy_rhs": e,
        "add": u[src] + e,
        "sub": u[src] - e,
        "mul": u[src] * e,
        "div": u[src] / e,
    }[op]
    expected = torch.zeros(71, *messages.shape[1:])
    winners = torch.zeros_like(expected, dtype=idtype)
    sources = torch.zeros_like(winners)
    for v in dst.unique():
        ids = (dst == v).nonzero().flatten()
        if reduce == "sum":
            expected[v] = messages[ids].sum(0)
        else:
            # min/max return the first matching index in original edge order.
            expected[v], pos = getattr(messages[ids], reduce)(dim=0)
            winners[v] = ids[pos].to(idtype)
            sources[v] = src[ids[pos]]
    torch.testing.assert_close(out.cpu(), expected.to(dtype), rtol=0, atol=0)
    if reduce != "sum" and nodes is not None:
        torch.testing.assert_close(arg_u.cpu(), sources)
    if reduce != "sum" and edges is not None:
        torch.testing.assert_close(arg_e.cpu(), winners)
    assert graph.formats()["created"] == ["coo"]


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_coo_columns_sorted_only_within_rows(idtype):
    # Both DGL flags are valid, but the destination ID drops at the row boundary.
    src = torch.arange(2, dtype=idtype).repeat_interleave(96)
    dst = torch.arange(96, dtype=idtype).repeat(2)
    graph = dgl.graph((src, dst), row_sorted=True, col_sorted=True)
    graph = graph.formats("coo").to("npu:0")
    edges = torch.arange(192, dtype=torch.float32)
    out = dgl.ops.copy_e_sum(graph, edges.to("npu:0"))
    torch.testing.assert_close(out.cpu(), edges[:96] + edges[96:])


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("reduce", ["sum", "min", "max", "mean"])
def test_coo_broadcast_backward(dtype, reduce):
    src = torch.tensor([1, 0, 2, 1, 0, 1])
    dst = torch.tensor([2, 1, 2, 1, 2, 2])
    graph = make_graph(src, dst, 3, 4)
    u = torch.tensor([[7.0, 2], [3, 8], [1, 4]], requires_grad=True)
    e = torch.tensor([[2.0], [3], [1], [2], [1], [2]], requires_grad=True)
    messages = u[src] * e
    rows = [getattr(messages[dst == v], reduce)(dim=0) for v in (1, 2)]
    if reduce in ("max", "min"):
        rows = [row.values for row in rows]
    weights = torch.arange(1, 9).float().reshape(4, 2)
    torch.stack(rows).backward(weights[1:3])

    nodes = u.detach().to("npu:0", dtype).requires_grad_()
    edges = e.detach().to("npu:0", dtype).requires_grad_()
    out = dgl.ops.gspmm(graph, "mul", reduce, nodes, edges)
    out[1:3].backward(weights[1:3].to("npu:0", dtype))
    torch.testing.assert_close(out.cpu()[[0, 3]], torch.zeros(2, 2, dtype=dtype))
    torch.testing.assert_close(out.cpu()[1:3], torch.stack(rows).to(dtype))
    torch.testing.assert_close(nodes.grad.cpu(), u.grad.to(dtype))
    torch.testing.assert_close(edges.grad.cpu(), e.grad.to(dtype))
    assert graph.formats()["created"] == ["coo"]


def test_coo_accumulation_order():
    # FP32 addition is order dependent. FP64 inputs also use FP32 arithmetic.
    src = torch.zeros(6, dtype=torch.int32)
    dst = torch.tensor([1, 0, 1, 0, 1, 0], dtype=src.dtype)
    graph = make_graph(src, dst, 1, 2)
    edges = torch.tensor([2**24, 2**24, 1, -(2**24), -(2**24), 1], dtype=torch.float64)
    out = dgl.ops.copy_e_sum(graph, edges.to("npu:0"))
    torch.testing.assert_close(out.cpu(), torch.tensor([1.0, 0], dtype=torch.float64))


def test_coo_fp16_accumulation_across_tiles():
    src = torch.zeros(4096, dtype=torch.int64)
    graph = make_graph(src, src, 1, 1)
    out = dgl.ops.copy_u_sum(graph, torch.ones(1, 3, device="npu:0", dtype=torch.float16))
    torch.testing.assert_close(out.cpu(), torch.full((1, 3), 4096, dtype=torch.float16))


@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
def test_coo_single_edge_scalar_broadcast(idtype):
    # One edge and more destinations than cores exercise empty partitions.
    graph = make_graph(
        torch.tensor([2], dtype=idtype), torch.tensor([95], dtype=idtype), 3, 97
    )
    nodes = torch.arange(3 * 65).float().reshape(3, 65)
    edges = torch.tensor([[-2.0]])
    out, (arg_u, arg_e) = _gspmm(
        graph._graph, "mul", "max", nodes.to("npu:0"), edges.to("npu:0")
    )
    expected = torch.zeros(97, 65)
    expected[95] = nodes[2] * -2
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(arg_u[95].cpu(), torch.full((65,), 2, dtype=idtype))
    assert not torch.count_nonzero(arg_e.cpu())


def test_coo_empty_native_outputs():
    # Bypass the Python early return to verify that the launcher clears outputs.
    ids = torch.empty(0, dtype=torch.int32)
    graph = make_graph(ids, ids, 2, 3)
    nodes = torch.ones(2, 3, device="npu:0", dtype=torch.float64)
    edges = torch.empty(0, 3, device="npu:0", dtype=torch.float64)
    out = torch.ones(3, 3, device="npu:0", dtype=nodes.dtype)
    arg_u = torch.ones_like(out, dtype=ids.dtype)
    arg_e = torch.ones_like(arg_u)
    torch.npu.synchronize()
    _CAPI_DGLKernelSpMM(
        graph._graph, "mul", "max", to_dgl_nd(nodes), to_dgl_nd(edges),
        to_dgl_nd_for_write(out), to_dgl_nd_for_write(arg_u), to_dgl_nd_for_write(arg_e),
    )
    for tensor in (out, arg_u, arg_e):
        assert not torch.count_nonzero(tensor.cpu())


def test_coo_ub_limit():
    src = torch.tensor([0])
    graph = make_graph(src, src, 1, 1)
    nodes = torch.ones(1, 65536, device="npu:0")
    with pytest.raises(dgl.DGLError, match="SpMMCoo cannot fit one complete feature row"):
        dgl.ops.copy_u_sum(graph, nodes)


if __name__ == "__main__":
    from bench_spmm_npu import main

    main("coo")
