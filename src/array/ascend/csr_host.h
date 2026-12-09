#ifndef DGL_ARRAY_ASCEND_CSR_HOST_H_
#define DGL_ARRAY_ASCEND_CSR_HOST_H_

#include <dgl/array.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#ifdef DGL_USE_PYTORCH_NPU_STREAM
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include "../../graph/heterograph.h"
#endif

#ifdef DGL_USE_ASCEND
#include <acl/acl.h>
// Some torch_npu installations supply an older ACL header.
extern "C" aclError aclrtGetDeviceInfo(uint32_t, aclrtDevAttr, int64_t*);
namespace dgl::runtime {
aclrtStream getCurrentAscendStream();
}
#endif

namespace dgl::aten::impl::csr_host {
// Match AscendDeviceAPI's data offset. CSRGetData uses the prefix for status.
constexpr int64_t kPrefixBytes = 512;

#ifdef DGL_USE_PYTORCH_NPU_STREAM
inline std::unique_ptr<NDArray::Container> VectorContainer(
    void* data, int64_t size, DGLDataType dtype, DGLContext ctx) {
  auto c = std::make_unique<NDArray::Container>();
  c->dl_tensor.data = data;
  c->dl_tensor.ctx = ctx;
  c->dl_tensor.dtype = dtype;
  c->dl_tensor.ndim = 1;
  c->dl_tensor.shape = new int64_t[1]{size};
  return c;
}

// The caller owns the tensor and waits for the NPU before releasing it.
inline NDArray BorrowVector(const at::Tensor& tensor, uint8_t code = kDGLInt) {
  auto c = VectorContainer(tensor.data_ptr(), tensor.numel(),
                           {code, static_cast<uint8_t>(8 * tensor.element_size()), 1},
                           {kDGLAscend, tensor.device().index()});
  c->deleter = [](NDArray::Container* self) {
    delete[] self->dl_tensor.shape;
    delete self;
  };
  return NDArray(c.release());
}

inline at::Tensor NewTensor(int64_t size, const at::TensorOptions& options,
                            int64_t element_bytes, const char* op) {
  const int64_t offset = kPrefixBytes / element_bytes;
  TORCH_CHECK(size <= std::numeric_limits<int64_t>::max() - offset,
              op, " output size overflow");
  auto tensor = at::empty({size + offset}, options);
  // Keep the original Storage owner and expose only the payload as a vector.
  tensor.unsafeGetTensorImpl()->set_sizes_and_strides(c10::IntArrayRef{size}, {1}, offset);
  return tensor;
}

inline bool IsQueryPair(const at::Tensor& rows, const at::Tensor& cols) {
  return rows.device().type() == c10::DeviceType::PrivateUse1 && cols.device() == rows.device() &&
         rows.dim() == 1 && cols.dim() == 1 && rows.is_contiguous() && cols.is_contiguous() &&
         (rows.scalar_type() == at::kInt || rows.scalar_type() == at::kLong) &&
         cols.scalar_type() == rows.scalar_type();
}

inline HeteroGraphPtr GraphOwner(int64_t handle) {
  if (!handle) return {};
  const auto* holder = reinterpret_cast<const std::shared_ptr<runtime::Object>*>(
      static_cast<uintptr_t>(handle));
  return std::dynamic_pointer_cast<BaseHeteroGraph>(*holder);
}

inline std::shared_ptr<UnitGraph> Relation(const HeteroGraphPtr& graph,
                                           int64_t etype) {
  if (!graph || etype < 0 || static_cast<uint64_t>(etype) >= graph->NumEdgeTypes()) return {};
  if (auto unit = std::dynamic_pointer_cast<UnitGraph>(graph)) return unit;
  if (auto hetero = std::dynamic_pointer_cast<HeteroGraph>(graph)) {
    return std::dynamic_pointer_cast<UnitGraph>(
        hetero->GetRelationGraph(static_cast<dgl_type_t>(etype)));
  }
  return {};
}
#endif

inline NDArray NewArray(int64_t size, DGLDataType dtype, DGLContext ctx) {
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  const c10::Device device(c10::DeviceType::PrivateUse1, ctx.device_id);
  auto* allocator = c10_npu::NPUCachingAllocator::get();
  if (!allocator->initialized()) {
    at::empty({0}, at::TensorOptions().device(device).dtype(at::kByte));
  }
  const c10_npu::NPUGuard guard(device);
  auto owner = std::make_unique<c10::DataPtr>(
      allocator->allocate(static_cast<size_t>(size) * (dtype.bits / 8) + kPrefixBytes));
  auto c = VectorContainer(static_cast<char*>(owner->get()) + kPrefixBytes,
                           size, dtype, ctx);
  c->manager_ctx = owner.release();
  c->deleter = [](NDArray::Container* self) {
    delete static_cast<c10::DataPtr*>(self->manager_ctx);
    delete[] self->dl_tensor.shape;
    delete self;
  };
  return NDArray(c.release());
#else
  return NDArray::Empty({size}, dtype, ctx);
#endif
}

#ifdef DGL_USE_ASCEND
inline void* Data(const NDArray& array) {
  return array->byte_offset ? static_cast<char*>(array->data) + array->byte_offset : array->data;
}

inline DGLContext QueryContext(const CSRMatrix& csr, const NDArray& rows, const NDArray& cols) {
  const auto ctx = rows->ctx;
  CHECK_EQ(ctx.device_type, kDGLAscend);
  CHECK_EQ(csr.indptr->ctx, ctx);
  CHECK_EQ(csr.indices->ctx, ctx);
  CHECK_EQ(cols->ctx, ctx);
  CHECK_EQ(rows->ndim, 1);
  CHECK_EQ(cols->ndim, 1);
  return ctx;
}

// Kernels encode the first invalid position as 2*q+1 (row) or 2*q+2 (column).
template <typename Id>
inline void CheckQueryError(uint64_t error, const NDArray& rows, const NDArray& cols) {
  if (!error) return;
  const NDArray& ids = (error & 1) ? rows : cols;
  const auto index = ids->shape[0] == 1 ? 0 : (error - 1) / 2;
  const auto* data = static_cast<const Id*>(Data(ids));
  Id value;
  CHECK_EQ(aclrtMemcpy(&value, sizeof(Id), data + index,
                       sizeof(Id), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
  LOG(FATAL) << ((error & 1) ? "Invalid row index: " : "Invalid col index: ") << value;
}

inline aclrtStream CurrentStream(DGLContext ctx) {
  int32_t device = -1;
  CHECK_EQ(aclrtGetDevice(&device), ACL_SUCCESS);
  if (device != ctx.device_id) {
    CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  }
  return runtime::getCurrentAscendStream();
}

// Declare after the buffers used by asynchronous work so unwinding waits first.
struct StreamFence {
  aclrtStream stream;
  bool pending;
  explicit StreamFence(aclrtStream s, bool active = true) : stream(s), pending(active) {}
  ~StreamFence() { if (pending) aclrtSynchronizeStream(stream); }
  void Wait() {
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    pending = false;
  }
};

// Query once per device on each thread. Operators choose their own work per core.
inline int64_t VectorCores(DGLContext ctx) {
  static thread_local int device = -1;
  static thread_local int64_t cores = 40;
  if (device != ctx.device_id) {
    if (aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) !=
            ACL_SUCCESS || cores <= 0) {
      cores = 40;
    }
    device = ctx.device_id;
  }
  return cores;
}

inline uint32_t BlockCount(DGLContext ctx, uint64_t work, uint32_t grain,
                           uint32_t limit = 4096) {
  const int64_t reported = VectorCores(ctx);
  const uint32_t cores = std::min<int64_t>(limit, reported > 4096 ? 40 : reported);
  return static_cast<uint32_t>(std::min<uint64_t>(cores, (work + grain - 1) / grain));
}
#endif
}  // namespace dgl::aten::impl::csr_host
#endif  // DGL_ARRAY_ASCEND_CSR_HOST_H_
