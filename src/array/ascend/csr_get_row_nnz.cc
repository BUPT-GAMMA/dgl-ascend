#include <dgl/array.h>

#include "../array_op.h"

#ifdef DGL_USE_ASCEND
#include <acl/acl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "aclrtlaunch_check_degree_ids.h"
#include "aclrtlaunch_csr_get_row_nnz.h"
#include "csr_get_row_nnz_tiling.h"
#include "csr_row_bounds.h"
#endif

namespace dgl {
namespace aten {
namespace impl {

#ifdef DGL_USE_ASCEND
namespace {

// Cache only successful queries, and refresh when the thread switches devices.
uint32_t VectorCores(int device_id) {
  static thread_local int cached_device = -1;
  static thread_local uint32_t cores = 0;
  if (cached_device != device_id) {
    int64_t count = 0;
    if (aclrtGetDeviceInfo(device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &count) !=
            ACL_SUCCESS || count <= 0)
      return 1;
    cores = static_cast<uint32_t>(count);
    cached_device = device_id;
  }
  return cores;
}

// Each cached block reloads the entire indptr. Limit that traffic before launch.
uint32_t QueryBlocks(int device_id, uint64_t n, bool cached) {
  const uint64_t grain = cached ? 512 : 128;
  const uint64_t blocks = (n - 1) / grain + 1;
  if (blocks == 1) return 1;
  uint32_t cores = VectorCores(device_id);
  if (cached) cores = std::min(cores, 24u);
  return std::min<uint64_t>(blocks, cores);
}

}  // namespace

// Keep ID validation on the NPU and reduce just one status word per core.
void CheckAscendDegreeIds(const IdArray& ids, int64_t num_rows) {
  CHECK_EQ(ids->ndim, 1);
  CHECK(ids->dtype == DGLDataTypeTraits<int32_t>::dtype ||
        ids->dtype == DGLDataTypeTraits<int64_t>::dtype);
  const int64_t n = ids->shape[0];
  CHECK_GE(n, 0);
  if (n == 0) return;
  CHECK(ids.IsContiguous());
  const auto ctx = ids->ctx;
  const uint32_t blocks = QueryBlocks(ctx.device_id, n, false);
  constexpr uint32_t stride = kCsrNnzDmaBytes / sizeof(uint32_t);
  std::vector<uint32_t> status(blocks * stride);
  runtime::Workspace<uint32_t> device_status(
      runtime::DeviceAPI::Get(ctx), ctx, status.size());
  const auto stream = runtime::getCurrentAscendStream();
  auto* data = static_cast<char*>(ids->data) + ids->byte_offset;
  CHECK_EQ(aclrtlaunch_check_degree_ids(
               blocks, stream, data, device_status.get(), num_rows, n,
               ids->dtype.bits / 8),
           ACL_SUCCESS);
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  const auto bytes = status.size() * sizeof(uint32_t);
  CHECK_EQ(aclrtMemcpy(status.data(), bytes, device_status.get(), bytes,
                       ACL_MEMCPY_DEVICE_TO_HOST),
           ACL_SUCCESS);
  uint32_t invalid = 0;
  for (uint32_t i = 0; i < blocks; ++i) invalid |= status[i * stride];
  CHECK_EQ(invalid & 1U, 0U) << "All IDs must be non-negative integers.";
  CHECK_EQ(invalid, 0U) << "u contains invalid node IDs";
}
#endif

template <DGLDeviceType XPU, typename IdType>
int64_t CSRGetRowNNZ(CSRMatrix csr, int64_t row) {
#ifdef DGL_USE_ASCEND
  if (row < 0 || row >= csr.num_rows) return 0;
  const auto* indptr = CheckedIndptr<IdType>(csr);
  const int64_t capacity = CsrVectorLength(csr.indices);
  // The scalar must reach the host. Read both adjacent offsets in one copy.
  std::array<IdType, 2> bounds;
  CHECK_EQ(aclrtSetDevice(csr.indptr->ctx.device_id), ACL_SUCCESS);
  const auto stream = runtime::getCurrentAscendStream();
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  CHECK_EQ(aclrtMemcpy(
               bounds.data(), sizeof(bounds), indptr + row * sizeof(IdType),
               sizeof(bounds), ACL_MEMCPY_DEVICE_TO_HOST),
           ACL_SUCCESS);
  const auto [begin, end] = bounds;
  CHECK(begin >= 0 && begin <= end && end <= capacity)
      << "Invalid CSR row boundaries at row " << row;
  return static_cast<int64_t>(end) - begin;
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return 0;
#endif
}

template <DGLDeviceType XPU, typename IdType>
NDArray CSRGetRowNNZ(CSRMatrix csr, NDArray rows) {
#ifdef DGL_USE_ASCEND
  auto* indptr = CheckedIndptr<IdType>(csr);
  CHECK_SAME_CONTEXT(csr.indptr, rows);
  CHECK_SAME_DTYPE(csr.indptr, rows);
  CHECK_EQ(rows->ndim, 1);
  const int64_t n = rows->shape[0];
  CHECK_GE(n, 0);
  CHECK(n == 0 || rows.IsContiguous());
  const auto ctx = rows->ctx;
  auto out = NDArray::Empty({n}, rows->dtype, ctx);
  if (n == 0) return out;

  // AllocDataSpace selects the device for the nonempty output.
  const bool cached = sizeof(IdType) == sizeof(int32_t) &&
                      csr.num_rows <= kCsrNnzCachedRows;
  const uint32_t blocks = QueryBlocks(ctx.device_id, n, cached);
  const auto stream = runtime::getCurrentAscendStream();
  auto* ids = static_cast<char*>(rows->data) + rows->byte_offset;
  CHECK_EQ(aclrtlaunch_csr_get_row_nnz(
               blocks, stream, indptr, ids, out->data, csr.num_rows, n,
               sizeof(IdType)),
           ACL_SUCCESS);
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  return out;
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}

template int64_t CSRGetRowNNZ<kDGLAscend, int32_t>(CSRMatrix, int64_t);
template int64_t CSRGetRowNNZ<kDGLAscend, int64_t>(CSRMatrix, int64_t);
template NDArray CSRGetRowNNZ<kDGLAscend, int32_t>(CSRMatrix, NDArray);
template NDArray CSRGetRowNNZ<kDGLAscend, int64_t>(CSRMatrix, NDArray);

}  // namespace impl
}  // namespace aten
}  // namespace dgl
