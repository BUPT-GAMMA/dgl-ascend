#ifndef DGL_ARRAY_ASCEND_CSR_ROW_BOUNDS_H_
#define DGL_ARRAY_ASCEND_CSR_ROW_BOUNDS_H_

#include <acl/acl.h>
#include <dgl/aten/csr.h>

#include <array>
#include <cstdint>
#include <limits>

#include "../../runtime/workspace.h"
#include "aclrtlaunch_csr_get_row_bounds.h"

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}  // namespace runtime

namespace aten {
namespace impl {

template <typename IdType>
struct CsrRowBounds {
  IdType begin;
  IdType length;
};

// Some graph operators call these implementations without the public dispatcher.
template <typename IdType>
inline char* CheckedIndptr(const CSRMatrix& csr) {
  const auto& ptr = csr.indptr;
  CHECK_EQ(ptr->ctx.device_type, kDGLAscend);
  CHECK(ptr->dtype == DGLDataTypeTraits<IdType>::dtype);
  CHECK_EQ(ptr->ndim, 1) << "CSR indptr must be one-dimensional";
  CHECK(ptr.IsContiguous()) << "CSR indptr must be contiguous";
  CHECK_GT(ptr->shape[0], 0);
  CHECK_EQ(ptr->shape[0] - 1, csr.num_rows);
  const auto base = reinterpret_cast<uintptr_t>(ptr->data);
  const auto available = std::numeric_limits<uintptr_t>::max() - base;
  CHECK_LE(ptr->byte_offset, available);
  CHECK_LE(static_cast<uint64_t>(ptr->shape[0]),
           (available - ptr->byte_offset) / sizeof(IdType));
  return static_cast<char*>(ptr->data) + ptr->byte_offset;
}

// Check the edge array rank and return its capacity in elements.
inline int64_t CsrVectorLength(const IdArray& values) {
  CHECK_EQ(values->ndim, 1) << "CSR edge array must be one-dimensional";
  return values->shape[0];
}

// One AIV checks two adjacent indptr entries
// against the edge capacity and returns {begin, length} in elements.
// Synchronize before the host uses the pair for a scalar result or a view.
template <typename IdType>
inline CsrRowBounds<IdType> ReadCsrRowBounds(
    const CSRMatrix& csr, int64_t row, int64_t capacity) {
  CHECK(row >= 0 && row < csr.num_rows) << "Invalid row index: " << row;
  auto* pair = CheckedIndptr<IdType>(csr) + row * sizeof(IdType);
  const auto ctx = csr.indptr->ctx;
  auto* device = runtime::DeviceAPI::Get(ctx);
  runtime::Workspace<IdType> result(device, ctx, 2);
  const auto stream = runtime::getCurrentAscendStream();
  CHECK_EQ(aclrtlaunch_csr_get_row_bounds(
               1, stream, pair, result.get(), capacity, sizeof(IdType)),
           ACL_SUCCESS);
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  std::array<IdType, 2> bounds;
  CHECK_EQ(aclrtMemcpy(bounds.data(), sizeof(bounds), result.get(),
                       sizeof(bounds), ACL_MEMCPY_DEVICE_TO_HOST),
           ACL_SUCCESS);
  CHECK_GE(bounds[0], 0) << "Invalid CSR row boundaries at row " << row;
  return {bounds[0], bounds[1]};
}

}  // namespace impl
}  // namespace aten
}  // namespace dgl

#endif  // DGL_ARRAY_ASCEND_CSR_ROW_BOUNDS_H_
