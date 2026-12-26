#include <dgl/array.h>

#include "../array_op.h"

#ifdef DGL_USE_ASCEND
#include <acl/acl.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "aclrtlaunch_csr_slice_rows.h"
#include "csr_row_bounds.h"
#include "csr_slice_rows_tiling.h"
#endif

namespace dgl {
namespace aten {
namespace impl {

#ifdef DGL_USE_ASCEND
namespace {

#define ASCEND_CALL(func)                                       \
  {                                                             \
    aclError e = (func);                                        \
    CHECK(e == ACL_SUCCESS) << "Ascend Error, code: " << e;       \
  }

// Apply the DLPack byte offset to get the address of the first element.
void* TensorData(const IdArray& tensor) {
  return tensor->byte_offset == 0
             ? tensor->data
             : static_cast<char*>(tensor->data) + tensor->byte_offset;
}

// Same-device aclrtMemcpyAsync requires both effective addresses to be aligned.
bool IsD2DAligned(const void* ptr) {
  constexpr size_t kAlignment = 64;
  return reinterpret_cast<std::uintptr_t>(ptr) % kAlignment == 0;
}

// Use one AIV if the core count is unavailable.
uint32_t VectorCores(DGLContext ctx) {
  int64_t count = 0;
  if (aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &count) !=
          ACL_SUCCESS || count <= 0)
    return 1;
  return static_cast<uint32_t>(count);
}

// For items > 0, request one AIV per group of up to kItemsPerCore elements,
// capped by the available AIVs. Scan and AddOffsets must use the same grid.
uint32_t BlockDim(uint64_t items, uint32_t cores) {
  constexpr uint64_t kItemsPerCore = 256;
  return static_cast<uint32_t>(
      std::min<uint64_t>(cores, (items - 1) / kItemsPerCore + 1));
}

}  // namespace
#endif

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceRows(CSRMatrix csr, int64_t start, int64_t end) {
#ifdef DGL_USE_ASCEND
  const auto ctx = csr.indptr->ctx;
  ASCEND_CALL(aclrtSetDevice(ctx.device_id));
  auto stream = runtime::getCurrentAscendStream();
  const int64_t n = end - start;
  auto* indptr = CheckedIndptr<IdType>(csr) + start * sizeof(IdType);

  // A full CSR starts at zero and spans all indices. Only partial slices
  // need to read the two device offsets to determine the output views.
  const bool full = start == 0 && end == csr.num_rows;
  IdType base = 0;
  int64_t nnz = csr.indices->shape[0];
  if (!full) {
    IdType limit;
    ASCEND_CALL(aclrtSynchronizeStream(stream));
    ASCEND_CALL(aclrtMemcpy(
        &base, sizeof(base), indptr, sizeof(base), ACL_MEMCPY_DEVICE_TO_HOST));
    ASCEND_CALL(aclrtMemcpy(
        &limit, sizeof(limit), indptr + n * sizeof(IdType), sizeof(limit),
        ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(base >= 0 && base <= limit && limit <= nnz)
        << "Invalid CSR slice boundaries";
    nnz = static_cast<int64_t>(limit) - base;
  }
  const int64_t byte_offset = base * sizeof(IdType);
  IdArray out_ptr = IdArray::Empty({n + 1}, csr.indptr->dtype, ctx);
  IdArray out_idx =
      csr.indices.CreateView({nnz}, csr.indices->dtype, byte_offset);
  const bool has_data = CSRHasData(csr);
  IdArray out_data = has_data
      ? csr.data.CreateView({nnz}, csr.data->dtype, byte_offset)
      : IdArray::Empty({nnz}, csr.indptr->dtype, ctx);

  // Keep indptr independent even when the shift is zero. Offset views may
  // lack the alignment required by the asynchronous device copy.
  void* dst = TensorData(out_ptr);
  const bool copy_ptr = full && IsD2DAligned(indptr) && IsD2DAligned(dst);
  const bool need_range = !has_data && nnz > 0;
  const uint32_t cores = copy_ptr && !need_range ? 0 : VectorCores(ctx);
  if (copy_ptr) {
    const size_t bytes = out_ptr.GetSize();
    ASCEND_CALL(aclrtMemcpyAsync(
        dst, bytes, indptr, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
  } else {
    ASCEND_CALL(aclrtlaunch_csr_slice_rows(
        BlockDim(n + 1, cores), stream, indptr, nullptr, nullptr, nullptr,
        dst, nullptr, nullptr, nullptr, n, n + 1, base, sizeof(IdType),
        static_cast<uint32_t>(CsrSlicePhase::Shift), 0));
  }
  if (need_range) {
    ASCEND_CALL(aclrtlaunch_csr_slice_rows(
        BlockDim(nnz, cores), stream, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, out_data->data, nullptr, n, nnz, base, sizeof(IdType),
        static_cast<uint32_t>(CsrSlicePhase::Range), 0));
  }
  ASCEND_CALL(aclrtSynchronizeStream(stream));
  return CSRMatrix(n, csr.num_cols, out_ptr, out_idx, out_data, csr.sorted);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceRows(CSRMatrix csr, NDArray rows) {
#ifdef DGL_USE_ASCEND
  auto* indptr = CheckedIndptr<IdType>(csr);
  CHECK_SAME_CONTEXT(csr.indptr, rows);
  CHECK_SAME_DTYPE(csr.indptr, rows);
  CHECK_EQ(rows->ndim, 1);
  const auto ctx = csr.indptr->ctx;
  const int64_t n = rows->shape[0];
  CHECK_GE(n, 0);
  CHECK(n == 0 || rows.IsContiguous());
  CHECK_NO_OVERFLOW(csr.indptr->dtype, n);
  ASCEND_CALL(aclrtSetDevice(ctx.device_id));
  const uint32_t cores = VectorCores(ctx);
  const uint32_t row_blocks = BlockDim(n + 1, cores);
  auto stream = runtime::getCurrentAscendStream();
  IdArray out_ptr = IdArray::Empty({n + 1}, csr.indptr->dtype, ctx);
  IdArray offsets = NewIdArray(row_blocks * kCsrOffsetStride, ctx, 64);
  const bool has_data = CSRHasData(csr);
  void* data = has_data ? TensorData(csr.data) : nullptr;

  // Scan checks IDs against the input row count. Copy uses the selected
  // row count to map output edge positions back to input rows.
  auto launch = [&](CsrSlicePhase phase, uint32_t blocks, int64_t num_rows,
                    int64_t items, void* out_idx, void* out_data) {
    ASCEND_CALL(aclrtlaunch_csr_slice_rows(
        blocks, stream, indptr, TensorData(csr.indices), data,
        TensorData(rows), out_ptr->data, out_idx, out_data, offsets->data,
        num_rows, items, 0,
        sizeof(IdType), static_cast<uint32_t>(phase), has_data));
  };
  launch(CsrSlicePhase::Scan, row_blocks, csr.num_rows, n + 1, nullptr,
         nullptr);
  ASCEND_CALL(aclrtSynchronizeStream(stream));

  // Read one subtotal per AIV. Repeated rows can make the output larger than
  // the entire input, so allocate edge arrays after summing the subtotals.
  std::vector<int64_t> block_offsets(offsets->shape[0]);
  const size_t bytes = block_offsets.size() * sizeof(int64_t);
  ASCEND_CALL(aclrtMemcpy(
      block_offsets.data(), bytes, offsets->data, bytes,
      ACL_MEMCPY_DEVICE_TO_HOST));
  int64_t nnz = 0;
  for (uint32_t i = 0; i < row_blocks; ++i) {
    int64_t& slot = block_offsets[i * kCsrOffsetStride];
    const int64_t count = slot;
    CHECK_GE(count, 0) << "Invalid row ID or prefix overflow in CSRSliceRows";
    CHECK_LE(count, std::numeric_limits<IdType>::max() - nnz)
        << "CSRSliceRows output nnz exceeds the CSR index type";
    slot = nnz;
    nnz += count;
  }

  IdArray out_idx = IdArray::Empty({nnz}, csr.indices->dtype, ctx);
  IdArray out_data = IdArray::Empty({nnz}, csr.indptr->dtype, ctx);
  if (nnz > 0) {
    if (row_blocks > 1) {
      ASCEND_CALL(aclrtMemcpy(
          offsets->data, bytes, block_offsets.data(), bytes,
          ACL_MEMCPY_HOST_TO_DEVICE));
      launch(CsrSlicePhase::AddOffsets, row_blocks, csr.num_rows, n + 1,
             nullptr, nullptr);
    }
    launch(CsrSlicePhase::Copy, BlockDim(nnz, cores), n, nnz, out_idx->data,
           out_data->data);
    ASCEND_CALL(aclrtSynchronizeStream(stream));
  }
  return CSRMatrix(n, csr.num_cols, out_ptr, out_idx, out_data, csr.sorted);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}

template CSRMatrix CSRSliceRows<kDGLAscend, int32_t>(
    CSRMatrix, int64_t, int64_t);
template CSRMatrix CSRSliceRows<kDGLAscend, int64_t>(
    CSRMatrix, int64_t, int64_t);
template CSRMatrix CSRSliceRows<kDGLAscend, int32_t>(CSRMatrix, NDArray);
template CSRMatrix CSRSliceRows<kDGLAscend, int64_t>(CSRMatrix, NDArray);

}  // namespace impl
}  // namespace aten
}  // namespace dgl
