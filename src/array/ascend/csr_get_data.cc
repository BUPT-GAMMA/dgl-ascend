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
#include "csr_host.h"

#ifdef DGL_USE_ASCEND
#include <acl/acl.h>
#include "csr_lookup_status.h"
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
template <typename IdType, typename DType>
// 核心Host实现
NDArray Lookup(
    CSRMatrix csr,       // 被查询的 CSR 矩阵
    NDArray rows,        // 待查询的行号数组
    NDArray cols,        // 待查询的列号数组
    bool return_eids,    // true 返回边 ID，false 返回权重
    NDArray weights,     // 边权重数组
    DType filler,        // 未找到边时使用的填充值
    NDArray out = NDArray() // 可选的外部输出空间
) {
#ifdef DGL_USE_ASCEND
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  RECORD_FUNCTION("dgl::CSRGetData[Ascend]", std::vector<c10::IValue>());
#endif
  const auto ctx = csr_host::QueryContext(csr, rows, cols);
  CHECK_GE(csr.num_rows, 0);
  CHECK_LE(csr.num_rows, static_cast<int64_t>(UINT32_MAX) - 1);
  // 获取行号和列号数组的长度
  const int64_t rowlen = rows->shape[0], collen = cols->shape[0];
  // 支持等长查询或者单元素广播
  CHECK(rowlen == collen || rowlen == 1 || collen == 1)
      << "Invalid row and col id array.";
  // 最终需要执行的查询数量
  const int64_t n = std::max(rowlen, collen);
  CHECK(n == 0 || (rowlen > 0 && collen > 0));
  if (!return_eids) {
    CHECK_EQ(weights->ctx, ctx);
    // 当前实现只支持一维权重数组
    CHECK_EQ(weights->ndim, 1);
    // CSR data may reference a larger feature vector (e.g. a CSR slice).
    // As on CPU, callers must provide weights covering the referenced EIDs.
  }
  // 如果调用者没有指定输出空间
  if (!out.defined()) {
    out = csr_host::NewArray(n, return_eids ? csr.indices->dtype : weights->dtype, ctx);
  }
  if (!n) return out;
  // filler 的位模式处理
  const auto stream = csr_host::CurrentStream(ctx);
  uint64_t filler_bits = 0;
  if (return_eids) {
    // 边不存在时必须返回 -1
    // 将 uint64_t 的所有 64 个 bit 都设置为 1
    filler_bits = ~uint64_t(0);
  } else {
    // 复制filler的原始二进制位，防止float转int
    std::memcpy(&filler_bits, &filler, sizeof(DType));
  }
  // 启动核数（每64个查询启动一个核心，直到核上限）
  const uint32_t cores = csr_host::BlockCount(ctx, n, 64, 64);
  // 输出数组有效数据之前有 512 字节预留空间
  // 处理非法输出，记录错误状态
  void* status = static_cast<char*>(out->data) - csr_host::kPrefixBytes;
  auto& host_status = CSRLookupStatus::Get();
  const uint32_t status_stride = host_status.mapped ? 8 : 1;
  // 如果存在映射的状态缓冲区
  // 则改为使用该缓冲区
  if (host_status.mapped) status = host_status.mapped;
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
  GET_DATA_ACL(
    kernel(
        cores,                       // 启动核心数
        stream,                      // NPU Stream
        Data(csr.indptr),            // CSR 行指针
        Data(csr.indices),           // CSR 列索引
        data,                        // CSR 实际边 ID
        Data(rows),                  // 查询行号
        Data(cols),                  // 查询列号
        weight_data,                 // 权重地址
        out->data,                   // 输出地址
        status,                      // 各核心错误状态地址
        csr.num_rows,                // 矩阵行数
        csr.num_cols,                // 矩阵列数
        n,                           // 查询数量
        rowlen != 1,                 // 行号是否需要广播
        collen != 1,                 // 列号是否需要广播
        CSRHasData(csr),             // 是否有显式边 ID
        csr.sorted,                  // CSR 每行是否已按列排序
        status_stride,               // 状态写入间隔
        filler_bits                  // 填充值的原始二进制位
      )
  );
  // 从状态缓冲区回收错误状态并返回结果
  host_status.Read(stream, status, cores * sizeof(uint64_t));
  uint64_t error = 0;
  for (uint32_t i = 0; i < cores; ++i) {
    const uint64_t code = host_status.data[i * status_stride];
    if (code && (!error || code < error)) error = code;
  }
  csr_host::CheckQueryError<IdType>(error, rows, cols);
  return out;
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}
}  // namespace

// DGL标准实现入口
// 接受 DGL 的 NDArray 和 CSRMatrix，然后调用 Lookup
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

// Pytorch接口与标准DGL算法之间的连接层
#ifdef DGL_USE_PYTORCH_NPU_STREAM
namespace {
at::Tensor LookupTensorResult(const CSRMatrix& csr, NDArray r, NDArray c,
                             const at::Tensor& weights, bool eids, double filler) {
  // 检查维度、索引类型、广播条件等
  TORCH_CHECK(r->ndim == 1 && c->ndim == 1 &&
                  r->dtype.code == kDGLInt && c->dtype.code == kDGLInt &&
                  r->dtype.bits == csr.indptr->dtype.bits &&
                  c->dtype.bits == csr.indptr->dtype.bits,
              "CSR and queries require identical ID types");
  const int64_t nr = r->shape[0], nc = c->shape[0];
  TORCH_CHECK(nr == nc || nr == 1 || nc == 1, "Invalid row and col id array.");
  const int64_t n = std::max(nr, nc);
  TORCH_CHECK(n == 0 || (nr > 0 && nc > 0), "Invalid empty query broadcasting");
  // 切换到对应的NPU
  const auto device = c10::Device(c10::DeviceType::PrivateUse1,
                                   csr.indptr->ctx.device_id);
  const c10_npu::NPUGuard guard(device);
  // 有查询时等待源数据准备完成
  TORCH_CHECK(!n || c10_npu::npuSynchronizeDevice(true),
              "CSRGetData producer synchronization failed");
  // 根据返回内容确定输出类型
  const auto options = eids
      ? at::TensorOptions().device(device).dtype(csr.indices->dtype.bits == 32 ? at::kInt : at::kLong)
      : weights.options();
  const int64_t bytes = eids ? csr.indices->dtype.bits / 8 : weights.element_size();
  // 申请Pytorch Tensor输出
  auto out = csr_host::NewTensor(n, options.requires_grad(false), bytes, "CSRGetData");
  // 将Tensor包装为NDArray
  auto w = eids ? NDArray() : csr_host::BorrowVector(weights, kDGLFloat);
  auto target = csr_host::BorrowVector(out, eids ? kDGLInt : kDGLFloat);
  // 根据索引类型和权重类型调用Host Lookup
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
  // 返回开始创建的Pytorch Tensor
  return out;
}
}

// Pytorch注册的严格图接口
// Operator-scoped graph entry. The caller retains the DGL graph handle; this
// call also takes a shared owner. Existing Python graph/CSRMask APIs remain
// unchanged. A materialized CSR is required; no format conversion is hidden.
at::Tensor GraphCSRGetData(int64_t graph_handle, int64_t etype,
                          const at::Tensor& rows, const at::Tensor& cols,
                          const at::Tensor& weights, bool return_eids,
                          double filler) {
  TORCH_CHECK(graph_handle != 0, "Null DGL graph handle");
  // 获取DGL图中的CSR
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

// 可尝试的快速接口
// 让满足条件的 DGL 图和 PyTorch Tensor 能够直接进入已有的高性能 Ascend 查询实现，并复用已有 CSR 和 Tensor 内存
std::optional<at::Tensor> TryGraphCSRGetData(
    int64_t handle, int64_t etype, const at::Tensor& rows,
    const at::Tensor& cols, const at::Tensor& weights, bool eids, double filler) {
  // PyTorch 查询数组不满足条件则退出
  if (!csr_host::IsQueryPair(rows, cols)) return {};
  // 获取图对象及其关系图
  auto owner = csr_host::GraphOwner(handle);
  auto unit = csr_host::Relation(owner, etype);
  // 第三步：检查图对象是否满足快速查询条件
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
  return GraphCSRGetData(handle, etype, rows, cols, weights, eids, filler);
}

// CSRMask实际上就是把另一个图的COO当作查询列表，直接提取原图对应位置的权重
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
  // // 两个矩阵的形状和索引类型必须一致
  if (csr.num_rows != coo.num_rows || csr.num_cols != coo.num_cols ||
      csr.indptr->dtype.bits != coo.row->dtype.bits) return {};
  // 用图 B 的 COO 行列号，在图 A 中查询权重
  return LookupTensorResult(csr, coo.row, coo.col, weights, false, 0.);
}
#endif
}  // namespace impl

// A scoped packed entry for directly using CSRGetData with a SparseMatrix,
// including sorted metadata, broadcasting and a custom weighted filler.
// Graph EID/CSRMask paths above use the same implementation unchanged.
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
}  // namespace aten
}  // namespace dgl

#ifdef DGL_USE_PYTORCH_NPU_STREAM
TORCH_LIBRARY_FRAGMENT(dgl_ascend, m) {
  m.def(torch::schema(
      "_csr_get_data_graph(int graph_handle, int etype, Tensor rows, Tensor cols, "
      "Tensor weights, bool return_eids, float filler=0.) -> Tensor",
      c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::GraphCSRGetData));
  m.def(torch::schema(
      "_try_csr_get_data_graph(int graph_handle, int etype, Tensor rows, Tensor cols, "
      "Tensor weights, bool return_eids, float filler=0.) -> Tensor?",
      c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::TryGraphCSRGetData));
  m.def(torch::schema(
      "_try_csr_get_data_mask(int a_handle, Tensor weights, int b_handle) -> Tensor?",
      c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::TryGraphCSRMask));
}
#endif
