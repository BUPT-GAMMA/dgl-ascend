#include <dgl/array.h>

#include "../array_op.h"

#ifdef DGL_USE_ASCEND
#include <acl/acl.h>

#include <algorithm>
#include <limits>

#include "aclrtlaunch_csr_slice_rows.h"
#include "csr_row_bounds.h"
#include "csr_slice_rows_tiling.h"
#endif

namespace dgl {
namespace aten {
namespace impl {

#ifdef DGL_USE_ASCEND
namespace {

// Return a zero-copy view of the row. Convert the starting edge
// position to a byte offset for CreateView after checking for overflow.
template <typename IdType>
IdArray RowView(IdArray values, const CsrRowBounds<IdType>& bounds) {
  CHECK_LE(
      static_cast<uint64_t>(bounds.begin),
      std::numeric_limits<int64_t>::max() / sizeof(IdType));
  return values.CreateView(
      {bounds.length}, values->dtype,
      static_cast<int64_t>(bounds.begin) * static_cast<int64_t>(sizeof(IdType)));
}

// Reuse the CSRSliceRows Range phase to generate edge positions in
// [begin, begin + length). Empty rows need no kernel launch.
template <typename IdType>
IdArray ImplicitEdgeIds(const CSRMatrix& csr, const CsrRowBounds<IdType>& bounds) {
  const auto ctx = csr.indptr->ctx;
  const int64_t count = bounds.length;
  auto result = IdArray::Empty({count}, csr.indptr->dtype, ctx);
  if (count == 0) return result;
  constexpr int64_t kItemsPerCore = 256;
  int64_t cores = 0;
  if (aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) !=
          ACL_SUCCESS || cores < 1)
    cores = 1;
  const uint32_t blocks = static_cast<uint32_t>(
      std::min(cores, (count - 1) / kItemsPerCore + 1));
  auto stream = runtime::getCurrentAscendStream();
  CHECK_EQ(
      aclrtlaunch_csr_slice_rows(
          blocks, stream, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          result->data, nullptr, 0, count, bounds.begin, sizeof(IdType),
          static_cast<uint32_t>(CsrSlicePhase::Range), 0),
      ACL_SUCCESS);
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  return result;
}

}  // namespace
#endif  // DGL_USE_ASCEND

template <DGLDeviceType XPU, typename IdType>
NDArray CSRGetRowColumnIndices(CSRMatrix csr, int64_t row) {
#ifdef DGL_USE_ASCEND
  const auto bounds =
      ReadCsrRowBounds<IdType>(csr, row, CsrVectorLength(csr.indices));
  return RowView(csr.indices, bounds);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}

template <DGLDeviceType XPU, typename IdType>
NDArray CSRGetRowData(CSRMatrix csr, int64_t row) {
#ifdef DGL_USE_ASCEND
  const bool has_data = CSRHasData(csr);
  const int64_t capacity = has_data
      ? std::min(CsrVectorLength(csr.data), CsrVectorLength(csr.indices))
      : CsrVectorLength(csr.indices);
  const auto bounds = ReadCsrRowBounds<IdType>(csr, row, capacity);
  if (has_data) return RowView(csr.data, bounds);
  return ImplicitEdgeIds(csr, bounds);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}

template NDArray CSRGetRowColumnIndices<kDGLAscend, int32_t>(CSRMatrix, int64_t);
template NDArray CSRGetRowColumnIndices<kDGLAscend, int64_t>(CSRMatrix, int64_t);
template NDArray CSRGetRowData<kDGLAscend, int32_t>(CSRMatrix, int64_t);
template NDArray CSRGetRowData<kDGLAscend, int64_t>(CSRMatrix, int64_t);

}  // namespace impl
}  // namespace aten
}  // namespace dgl
