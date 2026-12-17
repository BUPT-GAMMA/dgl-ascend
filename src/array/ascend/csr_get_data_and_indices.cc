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
#include <functional>
#include <limits>
#include <memory>
#include <vector>
#include <dgl/array.h>
#include <dgl/runtime/registry.h>
#include "../array_op.h"
#include "csr_host.h"

#ifdef DGL_USE_ASCEND
#include <acl/acl.h>
#include "csr_lookup_status.h"
#define ALL_ACL(call) CHECK_EQ((call), ACL_SUCCESS)
#include "aclrtlaunch_csr_all_count_int32.h"
#include "aclrtlaunch_csr_all_count_int64.h"
#include "aclrtlaunch_csr_all_emit_int32.h"
#include "aclrtlaunch_csr_all_emit_int64.h"
#include "aclrtlaunch_csr_all_prefix.h"
#endif

namespace dgl {
namespace aten {
namespace impl {
namespace {
// 分配普通的NDArray
NDArray NewAllArray(int64_t n, DGLDataType dtype, DGLContext ctx) {
  // 元素数量非负
  CHECK_GE(n, 0);
  CHECK_LE(static_cast<uint64_t>(n),
           (std::numeric_limits<size_t>::max() - csr_host::kPrefixBytes) / (dtype.bits / 8))
      << "CSRGetDataAndIndices allocation size overflow";
  // 使用公共Host辅助函数申请NDArray
  return csr_host::NewArray(n, dtype, ctx);
}
#ifdef DGL_USE_ASCEND
using csr_host::Data;
// 确定核数
uint32_t AllCores(DGLContext ctx, uint64_t queries) {
  // 硬件核心数，最多限制为64
  const auto cores = std::min<int64_t>(csr_host::VectorCores(ctx), 64);
  return static_cast<uint32_t>(std::min<uint64_t>(cores, (queries + 63) / 64));
}
#endif

using AllAllocator = std::function<NDArray(int64_t, DGLDataType, DGLContext)>;

// Both DGL's packed entry and the tensor graph entry use this implementation.
// Only the output allocator differs; matching and compaction stay on the NPU.
// AllMatches 不需要知道返回结果最终由 DGL 还是 PyTorch 管理内存
// 在得知输出长度后调用allocate可得到输出NDArray
// Host的算法执行者
template <typename IdType>
std::vector<NDArray> AllMatches(CSRMatrix csr, NDArray rows, NDArray cols,
                              const AllAllocator& allocate = NewAllArray) {
#ifdef DGL_USE_ASCEND
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  RECORD_FUNCTION("dgl::CSRGetDataAndIndices[Ascend]", std::vector<c10::IValue>());
#endif
  // 检查CSR与查询数组的设备等信息
  const auto ctx = csr_host::QueryContext(csr, rows, cols);
  const int64_t nr = rows->shape[0], nc = cols->shape[0];
  CHECK(nr == nc || nr == 1 || nc == 1) << "Invalid row and col id array.";
  // The CPU loop also produces no queries when one broadcast operand is empty.
  // 任意一个合法广播操作数为空，
  // 都不会产生查询
  const int64_t queries = nr == 0 || nc == 0 ? 0 : std::max(nr, nc);
  auto empty = [&]() {
    // 即使没有任何查询或匹配结果，
    // 也应该返回三个长度为0的数组
    return std::vector<NDArray>{allocate(0, rows->dtype, ctx),
                               allocate(0, rows->dtype, ctx),
                               allocate(0, rows->dtype, ctx)};
  };
  if (!queries) return empty();
  // 分配records和stats
  const auto stream = csr_host::CurrentStream(ctx);
  const uint32_t cores = AllCores(ctx, queries);
  // 每个查询需要多少个64位记录元素
  constexpr uint32_t record_words = 2 + 2 * (sizeof(IdType) / 4);
  CHECK_LE(queries, std::numeric_limits<int64_t>::max() / record_words)
      << "CSRGetDataAndIndices workspace size overflow";
  // 用64位整型NDArray保存中间记录
  const DGLDataType u64{kDGLInt, 64, 1};
  // 所有查询的中间记录
  auto records = NewAllArray(queries * record_words, u64, ctx);
  // 每个核心的统计信息，加上一份全局统计
  auto stats = NewAllArray((cores + 1) * 4, u64, ctx);
  // 启动Count Kernel
  std::vector<NDArray> result;
  // 用于确保异步设备任务结束前不释放相关缓冲区
  csr_host::StreamFence completion(stream, false);
  auto& host = CSRLookupStatus::Get();
  completion.pending = true;
  // First count every match. The prefix kernel computes disjoint output ranges
  // and returns the total needed to allocate the three result vectors.
  const auto count = sizeof(IdType) == 4 ? aclrtlaunch_csr_all_count_int32
                                         : aclrtlaunch_csr_all_count_int64;
  // 启动Count阶段
  ALL_ACL(count(cores, stream, Data(csr.indptr), Data(csr.indices), Data(rows),
                Data(cols), Data(records), Data(stats), csr.num_rows, csr.num_cols,
                queries, nr != 1, nc != 1, csr.sorted));
  // 启动Prefix Kernel
  void* summary = static_cast<uint64_t*>(Data(stats)) + cores * 4;
  ALL_ACL(aclrtlaunch_csr_all_prefix(1, stream, Data(stats),
      host.mapped ? host.mapped : summary, cores)); // // 优先直接写入映射Host内存，不支持映射时写入GM中的summary
  // 读取全局summary并等待Stream执行完成
  host.Read(stream, summary, 4 * sizeof(uint64_t));
  // 已经没有未完成的前两个Kernel
  completion.pending = false;
  // 获取最终输出数量与错误状态
  const uint64_t total = host.data[0], error = host.data[1];
  csr_host::CheckQueryError<IdType>(error, rows, cols);
  CHECK_LE(total, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
      << "CSRGetDataAndIndices output size overflow";
  // 没有任何匹配边
  if (!total) return empty();
  for (int i = 0; i < 3; ++i) result.push_back(allocate(total, rows->dtype, ctx));
  completion.pending = true;
  const auto emit = sizeof(IdType) == 4 ? aclrtlaunch_csr_all_emit_int32
                                        : aclrtlaunch_csr_all_emit_int64;
  const bool has_data = CSRHasData(csr);
  // 启动 Emit Kernel
  ALL_ACL(emit(cores, stream, Data(csr.indices), Data(has_data ? csr.data : csr.indices),
               Data(rows), Data(cols), Data(records), Data(stats), Data(result[0]),
               Data(result[1]), Data(result[2]), queries, nr != 1, nc != 1,
               has_data, csr.sorted));
  completion.Wait();
  return result;
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}
}  // namespace

// DGL标准接口与packed C API
template <DGLDeviceType XPU, typename IdType>
std::vector<NDArray> CSRGetDataAndIndices(CSRMatrix csr, NDArray rows, NDArray cols) {
  return AllMatches<IdType>(csr, rows, cols);
}
template std::vector<NDArray> CSRGetDataAndIndices<kDGLAscend, int32_t>(CSRMatrix, NDArray, NDArray);
template std::vector<NDArray> CSRGetDataAndIndices<kDGLAscend, int64_t>(CSRMatrix, NDArray, NDArray);

#ifdef DGL_USE_PYTORCH_NPU_STREAM
// Empty vector means unsupported: preserve the ordinary DGL format-selection
// path without materializing formats or modifying the graph. A supported empty
// query returns three empty tensors, which is distinct from this sentinel.
// Pytorch快速接口
std::vector<at::Tensor> TryGraphCSRGetDataAndIndices(
    int64_t handle, int64_t etype, const at::Tensor& rows,
    const at::Tensor& cols) {
  if (!csr_host::IsQueryPair(rows, cols)) return {};
  // 获取并保留DGL图对象
  auto owner = csr_host::GraphOwner(handle);
  if (!owner || owner->Context().device_type != kDGLAscend) return {};
  // 根据边类型获取关系图
  auto unit = csr_host::Relation(owner, etype);
  if (!unit || !(unit->GetCreatedFormats() & CSR_CODE) ||
      !(unit->GetAllowedFormats() & CSR_CODE) ||
      unit->SelectFormat(0, CSR_CODE) != SparseFormat::kCSR) return {};
  // 获取已经存在的CSR
  const auto csr = unit->GetCSRMatrix(0);
  if (csr.indptr->ctx.device_id != rows.device().index() ||
      csr.indptr->dtype.bits != rows.element_size() * 8) return {};
  const c10_npu::NPUGuard guard(rows.device());
  TORCH_CHECK(!rows.numel() || !cols.numel() || c10_npu::npuSynchronizeDevice(true),
              "CSRGetDataAndIndices producer synchronization failed");
  // 保存最终需要返回给Pytorch的三个Tensor
  std::vector<at::Tensor> tensors;
  tensors.reserve(3);
  // 定义自定义分配函数，供AllMatches调用
  const AllAllocator allocate = [&](int64_t n, DGLDataType, DGLContext) {
    // 申请一个Pytorch Tensor
    tensors.push_back(csr_host::NewTensor(n, rows.options().requires_grad(false),
                                          rows.element_size(), "CSRGetDataAndIndices"));
    // 将Tensor包装成NDArray，共享底层NPU内存
    return csr_host::BorrowVector(tensors.back());
  };
  // 输入Tensor也通过BorrowVector进行零拷贝包装
  auto r = csr_host::BorrowVector(rows), c = csr_host::BorrowVector(cols);
  // 根据数据类型调用统一Host实现
  if (rows.scalar_type() == at::kInt) AllMatches<int32_t>(csr, r, c, allocate);
  else AllMatches<int64_t>(csr, r, c, allocate);
  // 直接返回由Lambda创建的三个Tensor
  return tensors;
}
#endif
}  // namespace impl

// 用于排序后的元数据和独立 CSR 数组的操作符作用域诊断入口。公共图 API 仍会调用上述正常的 DGL 分发。
DGL_REGISTER_GLOBAL("ascend._CAPI_DGLCSRGetDataAndIndices")
.set_body([](runtime::DGLArgs args, runtime::DGLRetValue* rv) {
  SparseMatrixRef matrix = args[0];
  CHECK_EQ(matrix->format, static_cast<int32_t>(SparseFormat::kCSR));
  CSRMatrix csr(matrix->num_rows, matrix->num_cols, matrix->indices[0],
                matrix->indices[1], matrix->indices[2], matrix->flags[0]);
  auto result = aten::CSRGetDataAndIndices(csr, args[1], args[2]);
  *rv = runtime::PackedFunc([result](runtime::DGLArgs item, runtime::DGLRetValue* out) {
    const int index = item[0];
    CHECK_GE(index, 0);
    CHECK_LT(index, 3);
    *out = result[index];
  });
});
}  // namespace aten
}  // namespace dgl

#ifdef DGL_USE_PYTORCH_NPU_STREAM
TORCH_LIBRARY_FRAGMENT(dgl_ascend, m) {
  m.def(torch::schema(
      "_try_csr_get_data_and_indices_graph(int graph_handle, int etype, "
      "Tensor rows, Tensor cols) -> Tensor[]",
      c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::TryGraphCSRGetDataAndIndices));
}
#endif
