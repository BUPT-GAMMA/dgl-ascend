// DGL入口负责取得CSR和分配输出，设备端负责展开行号及按边编号写回。
#include "../array_op.h"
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
extern "C" aclError aclrtGetDeviceInfo(uint32_t, aclrtDevAttr, int64_t*);
namespace dgl::runtime {
aclrtStream getCurrentAscendStream();
}
#endif
namespace dgl::aten::impl::csr_host {
constexpr int64_t kPrefixBytes = 512;
#ifdef DGL_USE_PYTORCH_NPU_STREAM
// 把外部内存描述为一维 DGL 数组，实际内存所有权在调用方。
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
// 借用 Torch 张量的数据指针，销毁视图时只释放数组描述。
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
// 为输出张量预留对齐前缀，供设备端按对齐单元写回。
inline at::Tensor NewTensor(int64_t size, const at::TensorOptions& options,
                            int64_t element_bytes, const char* op) {
  const int64_t offset = kPrefixBytes / element_bytes;
  TORCH_CHECK(size <= std::numeric_limits<int64_t>::max() - offset,
              op, " output size overflow");
  auto tensor = at::empty({size + offset}, options);
  tensor.unsafeGetTensorImpl()->set_sizes_and_strides(c10::IntArrayRef{size}, {1}, offset);
  return tensor;
}
// 从图句柄取得 DGL 图对象。
inline HeteroGraphPtr GraphOwner(int64_t handle) {
  if (!handle) return {};
  const auto* holder = reinterpret_cast<const std::shared_ptr<runtime::Object>*>(
      static_cast<uintptr_t>(handle));
  return std::dynamic_pointer_cast<BaseHeteroGraph>(*holder);
}
// 取得指定边类型的关系图，非法类型返回空。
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
// 在目标 NPU 分配带对齐前缀的 DGL 数组。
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
// 计算 DGL 数组考虑字节偏移后的设备地址。
inline void* Data(const NDArray& array) {
  return array->byte_offset ? static_cast<char*>(array->data) + array->byte_offset : array->data;
}
// 切换到数据所在设备并使用当前 NPU 流。
inline aclrtStream CurrentStream(DGLContext ctx) {
  int32_t device = -1;
  CHECK_EQ(aclrtGetDevice(&device), ACL_SUCCESS);
  if (device != ctx.device_id) {
    CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  }
  return runtime::getCurrentAscendStream();
}
// 异常退出时等待未完成的设备工作。
struct StreamFence {
  aclrtStream stream;
  bool pending;
  explicit StreamFence(aclrtStream s, bool active = true) : stream(s), pending(active) {}
  ~StreamFence() { if (pending) aclrtSynchronizeStream(stream); }
  // 成功同步后解除析构时的兜底同步。
  void Wait() {
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    pending = false;
  }
};
// 缓存设备向量核数，设备查询失败时采用保守值。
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
// 按工作量和可用向量核数决定启动核数。
inline uint32_t BlockCount(DGLContext ctx, uint64_t work, uint32_t grain,
                           uint32_t limit = 4096) {
  const int64_t reported = VectorCores(ctx);
  const uint32_t cores = std::min<int64_t>(limit, reported > 4096 ? 40 : reported);
  return static_cast<uint32_t>(std::min<uint64_t>(cores, (work + grain - 1) / grain));
}
#endif
}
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
// 选择数据类型对应的设备 Kernel，并按 UB 容量限制单核分块。
void Launch(const CSRMatrix& csr, void* row, void* col, aclrtStream stream) {
  const auto n = csr.indices->shape[0], rows = csr.indptr->shape[0] - 1;
  if (!n || !rows) return;
  const bool id32 = csr.indices->dtype.bits == 32;
  int64_t ub_bytes = 0;
  // 204 是 CANN 的每个 Vector Core 可用 UB 容量属性，兼容旧版 ACL 头文件。
  aclrtGetDeviceInfo(csr.indptr->ctx.device_id, static_cast<aclrtDevAttr>(204),
                     &ub_bytes);
  const uint32_t bytes_per_edge = !col ? (id32 ? 4 : 8) : (id32 ? 108 : 88);
  uint32_t tile = ub_bytes > 32768 ?
      static_cast<uint32_t>(((ub_bytes * 3 / 4 - 8192) / bytes_per_edge) / 8 * 8) : 128;
  const uint32_t limit = col ? 1024 : 2048;
  tile = std::max<uint32_t>(128, std::min(tile, limit));
  auto run = id32 ? aclrtlaunch_csr_to_coo_int32 : aclrtlaunch_csr_to_coo_int64;
  if (col) run = id32 ? aclrtlaunch_csr_to_coo_order_int32 : aclrtlaunch_csr_to_coo_order_int64;
  CHECK_EQ(run(csr_host::BlockCount(csr.indptr->ctx, n, 256), stream,
               csr.indptr->data, csr.indices->data, col ? csr.data->data : csr.indices->data,
               row, col ? col : row, rows, n, tile), ACL_SUCCESS);
}
#endif
// 按是否需要 EID 重排分配输出，再启动 CSR 展开。
COOMatrix Convert(const CSRMatrix& csr, bool ordered) {
#ifdef DGL_USE_ASCEND
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  RECORD_FUNCTION(ordered ? "dgl::CSRToCOODataAsOrder[Ascend]" : "dgl::CSRToCOO[Ascend]",
                  std::vector<c10::IValue>());
#endif
  const auto ctx = csr.indptr->ctx;
  const int64_t n = csr.indices->shape[0];
  const auto dtype = csr.indices->dtype;
  const bool permute = ordered && n && CSRHasData(csr);
  NDArray row, col = csr.indices;
  // 重排时两组输出连续分配，但保留各自的对齐起点。
  if (permute) {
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
    // 等待一次完整转换结束，计时和返回值均包含设备写回。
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
}
// 对应的标准或包装入口调用同一转换过程。
template <DGLDeviceType XPU, typename IdType>
COOMatrix CSRToCOO(CSRMatrix csr) { return Convert(csr, false); }
// 将 CSR 的 data 作为输出位置进行重排。
template <DGLDeviceType XPU, typename IdType>
COOMatrix CSRToCOODataAsOrder(CSRMatrix csr) { return Convert(csr, true); }
template COOMatrix CSRToCOO<kDGLAscend, int32_t>(CSRMatrix);
template COOMatrix CSRToCOO<kDGLAscend, int64_t>(CSRMatrix);
template COOMatrix CSRToCOODataAsOrder<kDGLAscend, int32_t>(CSRMatrix);
template COOMatrix CSRToCOODataAsOrder<kDGLAscend, int64_t>(CSRMatrix);
#ifdef DGL_USE_PYTORCH_NPU_STREAM
namespace {
// 把 DGL 输出包装为 Torch 张量交给图接口。
at::Tensor ExportBuffer(const NDArray& src) {
  const auto options = at::TensorOptions().dtype(src->dtype.bits == 32 ? at::kInt : at::kLong);
  if (src->ctx.device_type == kDGLCPU && !src->shape[0]) return at::empty({0}, options);
  auto device = c10::Device(c10::DeviceType::PrivateUse1, src->ctx.device_id);
  return csr_host::NewTensor(src->shape[0], options.device(device), src->dtype.bits / 8, "CSR");
}
}
using GraphResult = std::tuple<std::vector<at::Tensor>, int64_t, int64_t>;
namespace graph_entry {
// 对应的标准或包装入口调用同一转换过程。
GraphResult CSRToCOO(int64_t handle, int64_t etype, bool materialize, bool transpose) {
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
    auto coo = unit->GetCOOMatrix(0);
    arrays = {coo.row, coo.col};
    if (transpose) {
      std::swap(arrays[0], arrays[1]);
      std::swap(rows, cols);
    }
  } else {
    arrays = {csr.indices, csr.indices, csr.data};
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
}
namespace tensor_entry {
// 对应的标准或包装入口调用同一转换过程。
std::tuple<at::Tensor, at::Tensor, at::Tensor> CSRToCOO(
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
}
#endif
}
#ifdef DGL_USE_PYTORCH_NPU_STREAM
TORCH_LIBRARY_FRAGMENT(dgl_ascend, m) {
  m.def("csr_to_coo(Tensor indptr, Tensor(a) indices, Tensor(b) data, "
        "int num_cols, bool data_as_order=False) -> (Tensor, Tensor(a), Tensor(b))");
  m.def(torch::schema("_csr_to_coo_graph(int graph_handle, int etype, bool materialize, "
                      "bool transpose=False) -> (Tensor[], int, int)",
                      c10::AliasAnalysisKind::CONSERVATIVE),
        TORCH_FN(dgl::aten::impl::graph_entry::CSRToCOO));
}
TORCH_LIBRARY_IMPL(dgl_ascend, PrivateUse1, m) {
  m.impl("csr_to_coo", TORCH_FN(dgl::aten::impl::tensor_entry::CSRToCOO));
}
#endif
