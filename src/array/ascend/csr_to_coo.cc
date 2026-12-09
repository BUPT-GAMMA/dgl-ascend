#include "../array_op.h"
#include "csr_host.h"

#ifdef DGL_USE_ASCEND
#include "aclrtlaunch_csr_to_coo_int32.h"
#include "aclrtlaunch_csr_to_coo_int64.h"
#include "aclrtlaunch_csr_to_coo_order_int32.h"
#include "aclrtlaunch_csr_to_coo_order_int64.h"
#endif
#ifdef DGL_USE_PYTORCH_NPU_STREAM
#include <ATen/record_function.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#endif

namespace dgl::aten::impl {
namespace {
#ifdef DGL_USE_ASCEND
// With an output column the kernel writes both coordinates in edge-ID order.
// Otherwise it expands only the rows and the caller can reuse the CSR columns.
void Launch(const CSRMatrix& csr, void* row, void* col, aclrtStream stream) {
  const auto n = csr.indices->shape[0], rows = csr.indptr->shape[0] - 1;
  if (!n || !rows) return;
  CHECK_LE(rows, static_cast<int64_t>(UINT32_MAX));
  const bool id32 = csr.indices->dtype.bits == 32;
  auto run = id32 ? aclrtlaunch_csr_to_coo_int32 : aclrtlaunch_csr_to_coo_int64;
  if (col) run = id32 ? aclrtlaunch_csr_to_coo_order_int32 : aclrtlaunch_csr_to_coo_order_int64;
  CHECK_EQ(run(csr_host::BlockCount(csr.indptr->ctx, n, 256), stream,
               csr.indptr->data, csr.indices->data, col ? csr.data->data : csr.indices->data,
               row, col ? col : row, rows, n), ACL_SUCCESS);
}
#endif

COOMatrix Convert(const CSRMatrix& csr, bool ordered) {
#ifdef DGL_USE_ASCEND
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  RECORD_FUNCTION(ordered ? "dgl::CSRToCOODataAsOrder[Ascend]" : "dgl::CSRToCOO[Ascend]",
                  std::vector<c10::IValue>());
#endif
  const auto ctx = csr.indptr->ctx;
  CHECK_EQ(ctx.device_type, kDGLAscend);
  const int64_t n = csr.indi ces->shape[0];
  const auto dtype = csr.indices->dtype;
  const bool permute = ordered && n && CSRHasData(csr);
  NDArray row, col = csr.indices;
  if (permute) {
    // Keep both output vectors aligned in one allocation.
    const int64_t align = csr_host::kPrefixBytes / (dtype.bits / 8);
    CHECK_LE(n, (std::numeric_limits<int64_t>::max() - 1023) / (2 * (dtype.bits / 8)));
    const int64_t stride = (n + align - 1) / align * align;
    auto storage = csr_host::NewArray(2 * stride, dtype, ctx);
    row = storage.CreateView({n}, dtype);
    col = storage.CreateView({n}, dtype, stride * (dtype.bits / 8));
  } else {
    row = csr_host::NewArray(n, dtype, ctx);
  }
  if (n) {
    auto stream = csr_host::CurrentStream(ctx);
    Launch(csr, row->data, permute ? col->data : nullptr, stream);
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  }
  if (ordered) return COOMatrix(csr.num_rows, csr.num_cols, row, col);
  return COOMatrix(csr.num_rows, csr.num_cols, row, col, csr.data, true, csr.sorted);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}
}  // namespace

template <DGLDeviceType XPU, typename IdType>
COOMatrix CSRToCOO(CSRMatrix csr) { return Convert(csr, false); }
template <DGLDeviceType XPU, typename IdType>
COOMatrix CSRToCOODataAsOrder(CSRMatrix csr) { return Convert(csr, true); }
template COOMatrix CSRToCOO<kDGLAscend, int32_t>(CSRMatrix);
template COOMatrix CSRToCOO<kDGLAscend, int64_t>(CSRMatrix);
template COOMatrix CSRToCOODataAsOrder<kDGLAscend, int32_t>(CSRMatrix);
template COOMatrix CSRToCOODataAsOrder<kDGLAscend, int64_t>(CSRMatrix);

#ifdef DGL_USE_PYTORCH_NPU_STREAM
namespace {
at::Tensor ExportBuffer(const NDArray& src) {
  const auto options = at::TensorOptions().dtype(src->dtype.bits == 32 ? at::kInt : at::kLong);
  if (src->ctx.device_type == kDGLCPU && !src->shape[0]) return at::empty({0}, options);
  auto device = c10::Device(c10::DeviceType::PrivateUse1, src->ctx.device_id);
  return csr_host::NewTensor(src->shape[0], options.device(device), src->dtype.bits / 8, "CSR");
}
}  // namespace

using GraphResult = std::tuple<std::vector<at::Tensor>, int64_t, int64_t>;
GraphResult GraphCsrToCOO(int64_t handle, int64_t etype, bool materialize, bool transpose) {
  TORCH_CHECK(handle, "Null DGL graph handle");
  auto graph = csr_host::GraphOwner(handle);
  TORCH_CHECK(graph, "Expected a DGL heterograph handle");
  if (graph->Context().device_type != kDGLAscend) return {};
  auto unit = csr_host::Relation(graph, etype);
  if (!unit) return {};
  const auto formats = unit->GetCreatedFormats();
  if (!(formats & CSR_CODE) || (formats & COO_CODE) ||
      (materialize && ((formats & CSC_CODE) || !(unit->GetAllowedFormats() & COO_CODE))) ||
      (!materialize && unit->SelectFormat(0, ALL_CODE) != SparseFormat::kCSR)) return {};
  auto csr = unit->GetCSRMatrix(0);
  if (csr.indptr->dtype.code != kDGLInt ||
      (csr.indptr->dtype.bits != 32 && csr.indptr->dtype.bits != 64) ||
      csr.indptr->byte_offset || csr.indices->byte_offset ||
      (csr.data.defined() && csr.data->byte_offset)) return {};
  const c10_npu::NPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, csr.indptr->ctx.device_id));
  TORCH_CHECK(c10_npu::npuSynchronizeDevice(true), "CSRToCOO graph producer synchronization failed");
  int64_t rows = csr.num_rows, cols = csr.num_cols;
  std::vector<NDArray> arrays;
  if (materialize) {
    auto coo = unit->GetCOOMatrix(0);  // Preserve DGL's lazy COO cache.
    arrays = {coo.row, coo.col};
    if (transpose) {
      std::swap(arrays[0], arrays[1]);
      std::swap(rows, cols);
    }
  } else {
    arrays = {csr.indices, csr.indices, csr.data};  // First output is filled by Launch.
  }
  std::vector<at::Tensor> output;
  output.reserve(arrays.size());
  for (const auto& array : arrays) output.push_back(ExportBuffer(array));
  auto stream = csr_host::CurrentStream(csr.indptr->ctx);
  csr_host::StreamFence fence(stream);
  if (!materialize) Launch(csr, output[0].data_ptr(), nullptr, stream);
  for (size_t i = materialize ? 0 : 1; i < arrays.size(); ++i) {
    const auto& src = arrays[i];
    const size_t bytes = src->shape[0] * (src->dtype.bits / 8);
    if (bytes) {
      CHECK_EQ(aclrtMemcpyAsync(output[i].data_ptr(), bytes, csr_host::Data(src), bytes,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, stream), ACL_SUCCESS);
    }
  }
  fence.Wait();
  return {std::move(output), rows, cols};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> NativeCsrToCOO(
    const at::Tensor& ptr, const at::Tensor& idx, const at::Tensor& ids,
    int64_t num_cols, bool ordered) {
  TORCH_CHECK(ptr.device().type() == c10::DeviceType::PrivateUse1, "CSRToCOO requires NPU tensors");
  TORCH_CHECK(ptr.scalar_type() == at::kInt || ptr.scalar_type() == at::kLong, "CSR IDs must be int32 or int64");
  for (const auto* t : {&ptr, &idx, &ids}) {
    TORCH_CHECK(t->device() == ptr.device(), "CSR tensors must be on the same NPU");
    TORCH_CHECK(t->scalar_type() == ptr.scalar_type(), "CSR tensors must have identical ID types");
    TORCH_CHECK(t->dim() == 1 && t->is_contiguous(), "CSR tensors must be contiguous vectors");
  }
  const int64_t n = idx.numel(), rows = ptr.numel() - 1;
  TORCH_CHECK(rows >= 0 && num_cols >= 0 && (rows || !n) && (!ids.numel() || ids.numel() == n),
              "Invalid CSR metadata");
  TORCH_CHECK(rows <= UINT32_MAX, "CSR row count exceeds the kernel's uint32 range");
  const c10_npu::NPUGuard guard(ptr.device());
  TORCH_CHECK(c10_npu::npuSynchronizeDevice(true), "CSRToCOO producer synchronization failed");
  const bool permute = ordered && ids.numel();
  auto row = csr_host::NewTensor(n, idx.options(), idx.element_size(), "CSR");
  auto col = permute ? csr_host::NewTensor(n, idx.options(), idx.element_size(), "CSR") : idx;
  if (n) {
    CSRMatrix csr(rows, num_cols, csr_host::BorrowVector(ptr), csr_host::BorrowVector(idx),
                  csr_host::BorrowVector(ids));
    auto stream = csr_host::CurrentStream(csr.indptr->ctx);
    Launch(csr, row.data_ptr(), permute ? col.data_ptr() : nullptr, stream);
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  }
  return {row, col, ordered ? at::empty({0}, ids.options()) : ids};
}
#endif
}  // namespace dgl::aten::impl

#ifdef DGL_USE_PYTORCH_NPU_STREAM
TORCH_LIBRARY_FRAGMENT(dgl_ascend, m) {
  m.def("csr_to_coo(Tensor indptr, Tensor(a) indices, Tensor(b) data, "
        "int num_cols, bool data_as_order=False) -> (Tensor, Tensor(a), Tensor(b))");
  m.def(torch::schema("_csr_to_coo_graph(int graph_handle, int etype, bool materialize, "
                      "bool transpose=False) -> (Tensor[], int, int)",
                      c10::AliasAnalysisKind::CONSERVATIVE),
        TORCH_FN(dgl::aten::impl::GraphCsrToCOO));
}
TORCH_LIBRARY_IMPL(dgl_ascend, PrivateUse1, m) {
  m.impl("csr_to_coo", TORCH_FN(dgl::aten::impl::NativeCsrToCOO));
}
#endif
