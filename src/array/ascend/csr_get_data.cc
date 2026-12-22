// Host按查询类型分配输出，调用设备端查询并保留DGL接口语义。
#ifdef DGL_USE_PYTORCH_NPU_STREAM
#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "../../graph/heterograph.h"
#endif
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <limits>
#include <optional>
#include <dgl/array.h>
#include <dgl/runtime/registry.h>
#include "../array_op.h"
#ifdef DGL_USE_PYTORCH_NPU_STREAM
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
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
// 判断两组查询能否直接作为同类型的一维 NPU 张量使用。
inline bool IsQueryPair(const at::Tensor& rows, const at::Tensor& cols) {
  return rows.device().type() == c10::DeviceType::PrivateUse1 && cols.device() == rows.device() &&
         rows.dim() == 1 && cols.dim() == 1 && rows.is_contiguous() && cols.is_contiguous() &&
         (rows.scalar_type() == at::kInt || rows.scalar_type() == at::kLong) &&
         cols.scalar_type() == rows.scalar_type();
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
// 确认 CSR 与查询数组处于同一设备。
inline DGLContext QueryContext(const CSRMatrix& csr, const NDArray& rows, const NDArray& cols) {
  const auto ctx = rows->ctx;
  CHECK_EQ(csr.indptr->ctx, ctx);
  CHECK_EQ(csr.indices->ctx, ctx);
  CHECK_EQ(cols->ctx, ctx);
  return ctx;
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
#include <dmlc/logging.h>
#define GET_DATA_ACL(call) CHECK_EQ((call), ACL_SUCCESS)
#include "aclrtlaunch_csr_get_data_int32.h"
#include "aclrtlaunch_csr_get_data_int64.h"
#include "aclrtlaunch_csr_get_data_weighted_int32.h"
#include "aclrtlaunch_csr_get_data_weighted_int64.h"
#include "aclrtlaunch_csr_get_data_weighted_f64_int32.h"
#include "aclrtlaunch_csr_get_data_weighted_f64_int64.h"
#endif
namespace dgl {
namespace aten {
namespace impl {
namespace {
// 按查询类型选择 EID 或权重 Kernel，并分配结果。
template <typename IdType, typename DType>
NDArray Lookup(
    CSRMatrix csr,
    NDArray rows,
    NDArray cols,
    bool return_eids,
    NDArray weights,
    DType filler,
    NDArray out = NDArray()
) {
#ifdef DGL_USE_ASCEND
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  RECORD_FUNCTION("dgl::CSRGetData[Ascend]", std::vector<c10::IValue>());
#endif
  const auto ctx = csr_host::QueryContext(csr, rows, cols);
  CHECK_LE(csr.num_rows, static_cast<int64_t>(UINT32_MAX) - 1);
  const int64_t rowlen = rows->shape[0], collen = cols->shape[0];
  CHECK(rowlen == collen || rowlen == 1 || collen == 1)
      << "Invalid row and col id array.";
  const int64_t n = std::max(rowlen, collen);
  CHECK(n == 0 || (rowlen > 0 && collen > 0));
  if (!return_eids) {
    CHECK_EQ(weights->ctx, ctx);
  }
  if (!out.defined()) {
    // 输出长度取广播后查询数，未命中由 Kernel 写入 EID 或权重填充值。
    out = csr_host::NewArray(n, return_eids ? csr.indices->dtype : weights->dtype, ctx);
  }
  if (!n) return out;
  const auto stream = csr_host::CurrentStream(ctx);
  uint64_t filler_bits = 0;
  if (return_eids) {
    filler_bits = ~uint64_t(0);
  } else {
    std::memcpy(&filler_bits, &filler, sizeof(DType));
  }
  const uint32_t cores = csr_host::BlockCount(ctx, n, 64, 64);
  using csr_host::Data;
  void* data = CSRHasData(csr) ? Data(csr.data) : Data(csr.indices);
  void* weight_data = return_eids ? Data(csr.indices) : Data(weights);
  constexpr bool id32 = sizeof(IdType) == 4;
  const auto eid_kernel = id32 ? aclrtlaunch_csr_get_data_int32 : aclrtlaunch_csr_get_data_int64;
  const auto weight32 = id32 ? aclrtlaunch_csr_get_data_weighted_int32
                             : aclrtlaunch_csr_get_data_weighted_int64;
  const auto weight64 = id32 ? aclrtlaunch_csr_get_data_weighted_f64_int32
                             : aclrtlaunch_csr_get_data_weighted_f64_int64;
  const auto kernel = return_eids ? eid_kernel : (sizeof(DType) == 8 ? weight64 : weight32);
  // 同一批 Kernel 同时支持标量广播和逐项查询。
  GET_DATA_ACL(
    kernel(
        cores,
        stream,
        Data(csr.indptr),
        Data(csr.indices),
        data,
        Data(rows),
        Data(cols),
        weight_data,
        out->data,
        csr.num_rows,
        csr.num_cols,
        n,
        rowlen != 1,
        collen != 1,
        CSRHasData(csr),
        csr.sorted,
        filler_bits
      )
  );
  CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  return out;
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}
}
// 提供 DGL 标准入口或图对象查询入口。
template <DGLDeviceType XPU, typename IdType, typename DType>
NDArray CSRGetData(CSRMatrix csr, NDArray rows, NDArray cols, bool return_eids,
                  NDArray weights, DType filler) {
  return Lookup<IdType, DType>(csr, rows, cols, return_eids, weights, filler);
}
#define INSTANTIATE_GET_DATA(ID, DTYPE)                                      \
template NDArray CSRGetData<kDGLAscend, ID, DTYPE>(                           \
    CSRMatrix, NDArray, NDArray, bool, NDArray, DTYPE)
INSTANTIATE_GET_DATA(int32_t, int32_t);
INSTANTIATE_GET_DATA(int64_t, int64_t);
INSTANTIATE_GET_DATA(int32_t, float);
INSTANTIATE_GET_DATA(int64_t, float);
INSTANTIATE_GET_DATA(int32_t, double);
INSTANTIATE_GET_DATA(int64_t, double);
#undef INSTANTIATE_GET_DATA
#ifdef DGL_USE_PYTORCH_NPU_STREAM
namespace {
// 复用图中的 CSR 数组执行张量查询。
at::Tensor LookupTensorResult(const CSRMatrix& csr, NDArray r, NDArray c,
                             const at::Tensor& weights, bool eids, double filler) {
  TORCH_CHECK(r->ndim == 1 && c->ndim == 1 &&
                  r->dtype.code == kDGLInt && c->dtype.code == kDGLInt &&
                  r->dtype.bits == csr.indptr->dtype.bits &&
                  c->dtype.bits == csr.indptr->dtype.bits,
              "CSR and queries require identical ID types");
  const int64_t nr = r->shape[0], nc = c->shape[0];
  TORCH_CHECK(nr == nc || nr == 1 || nc == 1, "Invalid row and col id array.");
  const int64_t n = std::max(nr, nc);
  TORCH_CHECK(n == 0 || (nr > 0 && nc > 0), "Invalid empty query broadcasting");
  const auto device = c10::Device(c10::DeviceType::PrivateUse1,
                                   csr.indptr->ctx.device_id);
  const c10_npu::NPUGuard guard(device);
  TORCH_CHECK(!n || c10_npu::npuSynchronizeDevice(true),
              "CSRGetData producer synchronization failed");
  const auto options = eids
      ? at::TensorOptions().device(device).dtype(csr.indices->dtype.bits == 32 ? at::kInt : at::kLong)
      : weights.options();
  const int64_t bytes = eids ? csr.indices->dtype.bits / 8 : weights.element_size();
  auto out = csr_host::NewTensor(n, options.requires_grad(false), bytes, "CSRGetData");
  auto w = eids ? NDArray() : csr_host::BorrowVector(weights, kDGLFloat);
  auto target = csr_host::BorrowVector(out, eids ? kDGLInt : kDGLFloat);
  auto lookup = [&](auto id) {
    using Id = decltype(id);
    if (eids) {
      Lookup<Id, Id>(csr, r, c, true, w, -1, target);
    } else if (weights.scalar_type() == at::kDouble) {
      Lookup<Id, double>(csr, r, c, false, w, filler, target);
    } else {
      Lookup<Id, float>(csr, r, c, false, w, static_cast<float>(filler), target);
    }
  };
  if (csr.indptr->dtype.bits == 32) lookup(int32_t{});
  else lookup(int64_t{});
  return out;
}
}
namespace graph_entry {
// 提供 DGL 标准入口或图对象查询入口。
at::Tensor CSRGetData(int64_t graph_handle, int64_t etype,
                          const at::Tensor& rows, const at::Tensor& cols,
                          const at::Tensor& weights, bool return_eids,
                          double filler) {
  TORCH_CHECK(graph_handle != 0, "Null DGL graph handle");
  auto graph = csr_host::GraphOwner(graph_handle);
  TORCH_CHECK(graph && etype >= 0 && static_cast<uint64_t>(etype) < graph->NumEdgeTypes(),
              "Invalid DGL graph or edge type");
  auto unit = csr_host::Relation(graph, etype);
  TORCH_CHECK(unit || std::dynamic_pointer_cast<HeteroGraph>(graph), "Expected a DGL heterograph");
  TORCH_CHECK(unit && (unit->GetCreatedFormats() & CSR_CODE),
              "CSRGetData requires an already materialized CSR");
  auto csr = unit->GetCSRMatrix(0);
  TORCH_CHECK(rows.device().type() == c10::DeviceType::PrivateUse1 &&
                  cols.device() == rows.device() &&
                  csr.indptr->ctx.device_type == kDGLAscend &&
                  csr.indptr->ctx.device_id == rows.device().index(),
              "CSR and queries must be on the same NPU");
  TORCH_CHECK(rows.dim() == 1 && cols.dim() == 1 && rows.is_contiguous() &&
                  cols.is_contiguous(), "Queries must be contiguous vectors");
  TORCH_CHECK((rows.scalar_type() == at::kInt || rows.scalar_type() == at::kLong) &&
                  cols.scalar_type() == rows.scalar_type() &&
                  csr.indptr->dtype.bits == rows.element_size() * 8,
              "CSR and queries require the same int32/int64 ID type");
  if (!return_eids) {
    TORCH_CHECK(weights.device() == rows.device() && weights.dim() == 1 &&
                    weights.is_contiguous() &&
                    (weights.scalar_type() == at::kFloat || weights.scalar_type() == at::kDouble),
                "Weights must be a contiguous float32/float64 NPU vector");
    TORCH_CHECK(!weights.requires_grad(),
                "This entry is a forward primitive; use DGL CSRMask for autograd");
  }
  return LookupTensorResult(csr, csr_host::BorrowVector(rows), csr_host::BorrowVector(cols),
                            weights, return_eids, filler);
}
}
namespace try_graph_entry {
// 提供 DGL 标准入口或图对象查询入口。
std::optional<at::Tensor> CSRGetData(
    int64_t handle, int64_t etype, const at::Tensor& rows,
    const at::Tensor& cols, const at::Tensor& weights, bool eids, double filler) {
  if (!csr_host::IsQueryPair(rows, cols)) return {};
  auto owner = csr_host::GraphOwner(handle);
  auto unit = csr_host::Relation(owner, etype);
  if (!unit || owner->Context().device_type != kDGLAscend ||
      !(unit->GetCreatedFormats() & CSR_CODE) ||
      !(unit->GetAllowedFormats() & CSR_CODE)) return {};
  auto csr = unit->GetCSRMatrix(0);
  if (csr.indptr->dtype.bits != rows.element_size() * 8) return {};
  if (eids) {
    TORCH_CHECK(csr.indptr->ctx.device_id == rows.device().index(),
                "CSR and queries must be on the same NPU");
    return LookupTensorResult(csr, csr_host::BorrowVector(rows), csr_host::BorrowVector(cols),
                              weights, true, filler);
  }
  return graph_entry::CSRGetData(handle, etype, rows, cols, weights, eids, filler);
}
}
// 复用 CSR 查询实现图掩码计算。
std::optional<at::Tensor> TryGraphCSRMask(
    int64_t a_handle, const at::Tensor& weights, int64_t b_handle) {
  if (weights.device().type() != c10::DeviceType::PrivateUse1 ||
      weights.dim() != 1 || !weights.is_contiguous() ||
      (weights.scalar_type() != at::kFloat && weights.scalar_type() != at::kDouble) ||
      (weights.requires_grad() && at::GradMode::is_enabled())) return {};
  auto a = csr_host::GraphOwner(a_handle), b = csr_host::GraphOwner(b_handle);
  if (!a || !b || a->NumEdgeTypes() != 1 || b->NumEdgeTypes() != 1 ||
      a->Context().device_type != kDGLAscend ||
      b->Context().device_type != kDGLAscend) return {};
  auto au = csr_host::Relation(a, 0), bu = csr_host::Relation(b, 0);
  if (!au || !bu || !(au->GetCreatedFormats() & CSR_CODE) ||
      !(bu->GetCreatedFormats() & COO_CODE) ||
      !(au->GetAllowedFormats() & CSR_CODE) ||
      !(bu->GetAllowedFormats() & COO_CODE)) return {};
  auto csr = au->GetCSRMatrix(0);
  auto coo = bu->GetCOOMatrix(0);
  if (csr.num_rows != coo.num_rows || csr.num_cols != coo.num_cols ||
      csr.indptr->dtype.bits != coo.row->dtype.bits) return {};
  return LookupTensorResult(csr, coo.row, coo.col, weights, false, 0.);
}
#endif
}
DGL_REGISTER_GLOBAL("ascend._CAPI_DGLCSRGetData")
    .set_body([](runtime::DGLArgs args, runtime::DGLRetValue* rv) {
      SparseMatrixRef matrix = args[0];
      CHECK_EQ(matrix->format, static_cast<int32_t>(SparseFormat::kCSR));
      const CSRMatrix csr(matrix->num_rows, matrix->num_cols,
                          matrix->indices[0], matrix->indices[1],
                          matrix->indices[2], matrix->flags[0]);
      NDArray rows = args[1], cols = args[2], weights = args[4];
      const bool eids = args[3];
      const double filler = args[5];
      if (eids) *rv = aten::CSRGetData(csr, rows, cols);
      else *rv = aten::CSRGetFloatingData(csr, rows, cols, weights, filler);
    });
}
}
#ifdef DGL_USE_PYTORCH_NPU_STREAM
TORCH_LIBRARY_FRAGMENT(dgl_ascend, m) {
  m.def(torch::schema(
      "_csr_get_data_graph(int graph_handle, int etype, Tensor rows, Tensor cols, "
      "Tensor weights, bool return_eids, float filler=0.) -> Tensor",
      c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::graph_entry::CSRGetData));
  m.def(torch::schema(
      "_try_csr_get_data_graph(int graph_handle, int etype, Tensor rows, Tensor cols, "
      "Tensor weights, bool return_eids, float filler=0.) -> Tensor?",
      c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::try_graph_entry::CSRGetData));
  m.def(torch::schema(
      "_try_csr_get_data_mask(int a_handle, Tensor weights, int b_handle) -> Tensor?",
      c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::TryGraphCSRMask));
}
#endif
