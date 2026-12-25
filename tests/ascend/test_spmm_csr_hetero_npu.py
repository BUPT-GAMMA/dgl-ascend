"""Multi-relation SpMM on Ascend, including shared destination types."""

import dgl
import dgl.function as fn
import pytest
import torch
from dgl._sparse_ops import _gspmm_hetero

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an Ascend NPU"
)


def make_graph(idtype):
    # Row 0 is shared, rows 1 and 2 each have one relation, and row 3 is empty.
    return dgl.heterograph(
        {
            ("a", "r", "z"): ([0, 1, 2], [1, 0, 1]),
            ("b", "s", "z"): ([1, 0], [2, 0]),
        },
        num_nodes_dict={"a": 3, "b": 2, "z": 4},
        idtype=idtype,
    )


def to_npu(graph, fmt):
    # The native heterograph dispatcher requires CSC. A default graph can
    # materialize it from the original COO when SpMM first runs.
    if fmt == "csc":
        graph = graph.formats("csc")
    return graph.to("npu:0")


@pytest.mark.parametrize("fmt", ["csc", "auto"])
@pytest.mark.parametrize("idtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("op", ["copy_lhs", "copy_rhs", "add", "sub", "mul", "div"])
@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
def test_hetero_reductions(fmt, idtype, dtype, op, reduce):
    graph = make_graph(idtype)
    # Use exactly representable values, including a tie across relations.
    u = (
        torch.tensor([[3.0, -7], [1, 2], [5, -9]]),
        torch.tensor([[6.0, 2], [7, 4]]),
        None,
    )
    e = (torch.tensor([[1.0], [2], [4]]), torch.tensor([[4.0], [2]]))
    features = (u if op != "copy_rhs" else (None,) * 3) + (
        e if op != "copy_lhs" else (None,) * 2
    )
    npu_graph = to_npu(graph, fmt)
    if fmt == "auto":
        assert npu_graph.formats()["created"] == ["coo"]
    expected, expected_aux = _gspmm_hetero(
        graph.formats("csc")._graph, op, reduce, len(u), features
    )
    actual, aux = _gspmm_hetero(
        npu_graph._graph,
        op,
        reduce,
        len(u),
        tuple(t.to("npu:0", dtype) if t is not None else None for t in features),
    )
    dst = graph.get_ntype_id("z")
    torch.testing.assert_close(actual[dst].cpu(), expected[dst].to(dtype))
    if reduce != "sum":
        # Check local node and edge IDs and the corresponding type IDs.
        for slot in range(2):
            if expected_aux[slot][dst] is not None:
                for index in (slot, slot + 2):
                    torch.testing.assert_close(
                        aux[index][dst].cpu(), expected_aux[index][dst]
                    )
    assert "csc" in npu_graph.formats()["created"]


def test_coo_only_graph_requires_csc():
    graph = make_graph(torch.int64).formats("coo").to("npu:0")
    u = (torch.ones(3, 2, device="npu:0"), torch.ones(2, 2, device="npu:0"), None)
    with pytest.raises(dgl.DGLError, match="cannot create CSC matrix"):
        dgl.ops.gspmm(graph, "copy_lhs", "sum", u, None)


@pytest.mark.parametrize("operand", ["node", "edge"])
def test_native_width_check(operand):
    graph = to_npu(make_graph(torch.int64), "csc")
    u = (
        torch.ones(3, 2, device="npu:0"),
        torch.ones(2, 1 if operand == "node" else 2, device="npu:0"),
        None,
    )
    e = (
        torch.ones(3, 2, device="npu:0"),
        torch.ones(2, 1 if operand == "edge" else 2, device="npu:0"),
    )
    with pytest.raises(dgl.DGLError, match=f"Column width of the input {operand}"):
        dgl.ops.gspmm(graph, "mul", "sum", u, e)


@pytest.mark.parametrize("fmt", ["csc", "auto"])
def test_relation_specific_broadcast(fmt):
    # All relations share shape[1]. Broadcasting differs on the last axis.
    graph = dgl.heterograph(
        {
            ("a", "r", "z"): ([0], [0]),
            ("a", "s", "z"): ([0], [0]),
            ("b", "t", "z"): ([0], [0]),
        }
    )
    graph = to_npu(graph, fmt)
    u = (torch.tensor([[[1.0, 2]]]), torch.tensor([[[3.0]]]), None)
    e = (
        torch.tensor([[[2.0]]]),
        torch.tensor([[[3.0, 0]]]),
        torch.tensor([[[0.0, 2]]]),
    )
    out, (_, _, node_types, edge_types) = _gspmm_hetero(
        graph._graph,
        "mul",
        "max",
        len(u),
        tuple(t.to("npu:0") if t is not None else None for t in u + e),
    )
    dst = graph.get_ntype_id("z")
    torch.testing.assert_close(out[dst].cpu(), torch.tensor([[[3.0, 6]]]))
    torch.testing.assert_close(node_types[dst].cpu(), torch.tensor([[[0, 1]]]))
    torch.testing.assert_close(edge_types[dst].cpu(), torch.tensor([[[1, 2]]]))


@pytest.mark.parametrize("fmt", ["csc", "auto"])
@pytest.mark.parametrize("reduce", ["sum", "max", "min"])
def test_update_all_empty_first_relation(fmt, reduce):
    graph = dgl.heterograph(
        {
            ("a", "r", "z"): ([], []),
            ("b", "s", "z"): ([1, 0], [2, 0]),
            ("b", "t", "y"): ([1, 0], [0, 0]),
        },
        num_nodes_dict={"a": 1, "b": 2, "y": 2, "z": 4},
    )
    graph = to_npu(graph, fmt)
    graph.nodes["a"].data["x"] = torch.ones(1, 2, device="npu:0")
    graph.nodes["b"].data["x"] = torch.tensor(
        [[6.0, -1], [7, -4]], device="npu:0"
    )
    graph.update_all(fn.copy_u("x", "m"), getattr(fn, reduce)("m", "out"))
    row = {"sum": [13, -5], "max": [7, -1], "min": [6, -4]}[reduce]
    torch.testing.assert_close(
        graph.nodes["y"].data["out"].cpu(), torch.tensor([row, [0.0, 0]])
    )
    torch.testing.assert_close(
        graph.nodes["z"].data["out"].cpu(),
        torch.tensor([[6.0, -1], [0, 0], [7, -4], [0, 0]]),
    )


@pytest.mark.parametrize("device", ["cpu", "npu:0"])
@pytest.mark.parametrize(
    "formats",
    [None, ["coo", "csc"], ["csr", "csc"], ["csc"]],
    ids=["default", "coo_csc", "csr_csc", "csc_only"],
)
def test_hetero_mul_sum_backward(device, formats):
    graph = make_graph(torch.int64)
    if formats is not None:
        graph = graph.formats(formats)
    graph = graph.to(device)
    u = (
        torch.tensor([[3.0, -7], [1, 2], [5, -9]], device=device, requires_grad=True),
        torch.tensor([[6.0, 2], [7, 4]], device=device, requires_grad=True),
        None,
    )
    e = (
        torch.tensor([[1.0], [2], [4]], device=device, requires_grad=True),
        torch.tensor([[4.0], [2]], device=device, requires_grad=True),
    )
    out = dgl.ops.gspmm(graph, "mul", "sum", u, e)[graph.get_ntype_id("z")]
    torch.testing.assert_close(
        out.cpu(), torch.tensor([[14.0, 8], [23, -43], [28, 16], [0, 0]])
    )
    weights = torch.tensor([[1.0, 2], [3, 4], [5, 6], [7, 8]], device=device)
    loss = (out * weights).sum()
    if formats is not None and "coo" not in formats:
        # SpMM materializes CSC. Without COO, DecodeFormat selects this CSC
        # even when CSR is also present, so SDDMM rejects the edge gradient.
        with pytest.raises(
            dgl.DGLError, match="SDDMM only supports CSR and COO formats"
        ):
            loss.backward()
        return
    loss.backward()
    torch.testing.assert_close(
        u[0].grad.cpu(), torch.tensor([[3.0, 4], [2, 4], [12, 16]])
    )
    torch.testing.assert_close(u[1].grad.cpu(), torch.tensor([[2.0, 4], [20, 24]]))
    torch.testing.assert_close(e[0].grad.cpu(), torch.tensor([[-19.0], [5], [-21]]))
    torch.testing.assert_close(e[1].grad.cpu(), torch.tensor([[59.0], [10]]))


@pytest.mark.parametrize("fmt", ["csc", "auto"])
def test_hetero_max_backward_only_second_relation_needs_grad(fmt):
    graph = to_npu(make_graph(torch.int64), fmt)
    a = torch.ones(3, 2, device="npu:0")
    b = torch.tensor([[3.0, -2], [-1, 4]], device="npu:0", requires_grad=True)
    out = dgl.ops.gspmm(graph, "copy_lhs", "max", (a, b, None), None)
    out[graph.get_ntype_id("z")].sum().backward()
    torch.testing.assert_close(b.grad.cpu(), torch.tensor([[1.0, 0], [1, 1]]))
