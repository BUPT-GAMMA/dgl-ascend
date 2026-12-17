// Stable CSR transpose: private histograms, device prefix, device scatter.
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
#include <limits>
#include <memory>
#include <tuple>
#include <dgl/array.h>
#include "../array_op.h"
#include "csr_host.h"

#ifdef DGL_USE_ASCEND
#include <acl/acl.h>
#define TRANSPOSE_ACL(call) CHECK_EQ((call), ACL_SUCCESS)
#include "aclrtlaunch_csr_transpose_count_int32.h"
#include "aclrtlaunch_csr_transpose_count_int64.h"
#include "aclrtlaunch_csr_transpose_count_int64_wide.h"
#include "aclrtlaunch_csr_transpose_prefix_int32.h"
#include "aclrtlaunch_csr_transpose_prefix_int64.h"
#include "aclrtlaunch_csr_transpose_prefix_int64_wide.h"
#include "aclrtlaunch_csr_transpose_reduce_int32.h"
#include "aclrtlaunch_csr_transpose_reduce_int64.h"
#include "aclrtlaunch_csr_transpose_reduce_int64_wide.h"
#include "aclrtlaunch_csr_transpose_scatter_int32.h"
#include "aclrtlaunch_csr_transpose_scatter_int64.h"
#include "aclrtlaunch_csr_transpose_scatter_int64_wide.h"
#include "aclrtlaunch_csr_transpose_zero_int32.h"
#include "aclrtlaunch_csr_transpose_zero_int64.h"
#endif

namespace dgl {
namespace aten {
namespace impl {
namespace {
#ifdef DGL_USE_ASCEND
struct TransposeKernels {
  decltype(&aclrtlaunch_csr_transpose_count_int32) count;
  decltype(&aclrtlaunch_csr_transpose_reduce_int32) reduce;
  decltype(&aclrtlaunch_csr_transpose_prefix_int32) prefix;
  decltype(&aclrtlaunch_csr_transpose_scatter_int32) scatter;
};
constexpr TransposeKernels kInt32{
    aclrtlaunch_csr_transpose_count_int32, aclrtlaunch_csr_transpose_reduce_int32,
    aclrtlaunch_csr_transpose_prefix_int32, aclrtlaunch_csr_transpose_scatter_int32};
constexpr TransposeKernels kInt64{
    aclrtlaunch_csr_transpose_count_int64, aclrtlaunch_csr_transpose_reduce_int64,
    aclrtlaunch_csr_transpose_prefix_int64, aclrtlaunch_csr_transpose_scatter_int64};
constexpr TransposeKernels kInt64Wide{
    aclrtlaunch_csr_transpose_count_int64_wide, aclrtlaunch_csr_transpose_reduce_int64_wide,
    aclrtlaunch_csr_transpose_prefix_int64_wide, aclrtlaunch_csr_transpose_scatter_int64_wide};
#endif

#ifdef DGL_USE_PYTORCH_NPU_STREAM
void DeleteTransposeTensor(NDArray::Container* container) {
  delete static_cast<at::Tensor*>(container->manager_ctx);
  delete[] container->dl_tensor.shape;
  delete container;
}

const at::Tensor* TransposeTensorOwner(const NDArray& array) {
  if (!array.defined()) return nullptr;
  // DGLArray is the leading field of the documented NDArray container layout.
  const auto* container = reinterpret_cast<const NDArray::Container*>(array.operator->());
  if (container->deleter != DeleteTransposeTensor) return nullptr;
  return static_cast<const at::Tensor*>(container->manager_ctx);
}
#endif

// Retain the caching allocator owner across DGL/PyTorch views, following the
// existing Ascend allocation convention. Converted results are never cached.
NDArray NewTransposeArray(int64_t size, DGLDataType dtype, DGLContext ctx,
                          bool output = false) {
  CHECK_GE(size, 0);
  CHECK_LE(static_cast<uint64_t>(size),
           (std::numeric_limits<size_t>::max() - csr_host::kPrefixBytes) / (dtype.bits / 8))
      << "CSRTranspose allocation size overflow";
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  const c10::Device device(c10::DeviceType::PrivateUse1, ctx.device_id);
  if (output) {
    const auto options = at::TensorOptions().device(device).dtype(
        dtype.bits == 32 ? at::kInt : at::kLong);
    // 直接创建Pytorch Tensor
    auto tensor = std::make_unique<at::Tensor>(
        csr_host::NewTensor(size, options, dtype.bits / 8, "CSRTranspose"));
    // 用Tensor的数据地址建立DGL数组描述对象。
    auto container = csr_host::VectorContainer(tensor->data_ptr(), size, dtype, ctx);
    // 保存Tensor的所有者，使得设备内存不会提前释放
    container->manager_ctx = tensor.release();
    container->deleter = DeleteTransposeTensor;
    // 对DGL表现为NDArray
    return NDArray(container.release());
  }
#endif
  return csr_host::NewArray(size, dtype, ctx);
}

template <typename IdType>
CSRMatrix Transpose(CSRMatrix csr) {
#ifdef DGL_USE_ASCEND
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  RECORD_FUNCTION("dgl::CSRTranspose[Ascend]", std::vector<c10::IValue>());
#endif
  // 获取CSR所在的设备。
  const auto ctx = csr.indptr->ctx;
  CHECK_EQ(ctx.device_type, kDGLAscend);
  // 获取边数
  const int64_t nnz = csr.indices->shape[0];
  CHECK_GE(nnz, 0);
  CHECK_LE(nnz, std::numeric_limits<IdType>::max());
  CHECK_GE(csr.num_rows, 0);
  CHECK_GE(csr.num_cols, 0);
  CHECK_LE(csr.num_rows, std::numeric_limits<IdType>::max());
  CHECK_LE(csr.num_cols, std::numeric_limits<IdType>::max());
  CHECK_LT(csr.num_cols, std::numeric_limits<int64_t>::max())
      << "CSRTranspose indptr length overflow";
  // 新行指针长度为原列数+1
  auto ptr = NewTransposeArray(csr.num_cols + 1, csr.indptr->dtype, ctx, true);
  // 新列号数组长度为nnz
  auto idx = NewTransposeArray(nnz, csr.indices->dtype, ctx, true);
  // 新边编号数组长度也为nnz
  auto data = NewTransposeArray(nnz, csr.indices->dtype, ctx, true);
  // 获取当前Ascend执行流
  auto stream = csr_host::CurrentStream(ctx);
  // 没有边的特殊情况
  if (nnz == 0) {
    const uint32_t cores = csr_host::BlockCount(ctx, csr.num_cols + 1, 2048);
    const auto zero = sizeof(IdType) == 4 ? aclrtlaunch_csr_transpose_zero_int32
                                          : aclrtlaunch_csr_transpose_zero_int64;
    TRANSPOSE_ACL(zero(cores, stream, ptr->data, csr.num_cols + 1));
    TRANSPOSE_ACL(aclrtSynchronizeStream(stream));
    return CSRMatrix(csr.num_cols, csr.num_rows, ptr, idx, data, true);
  }
  CHECK_GT(csr.num_rows, 0);
  CHECK_GT(csr.num_cols, 0);
  const uint32_t cores = csr_host::BlockCount(ctx, nnz, 2048);
  // Band 这一轮一起处理哪些原列，控制直方图等缓冲大小
  // Bands bound UB usage for wide matrices. All inter-band prefix state is
  // device-resident; only shape metadata controls the host launch loop.
  // Counts and absolute offsets must represent E, independently of the ID
  // payload width. Keep the faster 32-bit stages when their range suffices.
  const bool wide = nnz > INT32_MAX;
  const uint32_t band = wide ? 8192 : 16384;
  const uint32_t max_cols = std::min<int64_t>(csr.num_cols, band);
  const uint32_t max_stride = (max_cols + 7) / 8 * 8;
  DGLDataType count_type{kDGLInt, static_cast<uint8_t>(wide ? 64 : 32), 1};
  // kPrefixColums: 启用并行前缀时，每个列块最多负责多少列
  constexpr uint32_t kPrefixColumns = 512;
  auto counts = NewTransposeArray((cores + 1) * max_stride, count_type, ctx);
  auto offsets = NewTransposeArray(cores * max_stride, count_type, ctx);
  const uint32_t max_tiles = (max_cols + kPrefixColumns - 1) / kPrefixColumns;
  auto carry = NewTransposeArray(8 * (1 + max_tiles), count_type, ctx);
  // 根据索引类型和计数类型选择一整套Kernel
  const auto& kernels = sizeof(IdType) == 4 ? kInt32 : (wide ? kInt64Wide : kInt64);
  // 判断原CSR是否拥有显式边编号
  const bool has_data = CSRHasData(csr);
  void* input_data = has_data ? csr.data->data : csr.indices->data;
  // 每轮处理原矩阵的一段列
  for (uint64_t first = 0; first < static_cast<uint64_t>(csr.num_cols);
       first += band) {
    // 当前band的实际列数
    const uint32_t cols = std::min<uint64_t>(band, csr.num_cols - first);
    // 多个Count核时，可以按512列划分Prefix核。
    // 如果只有一个Count核，则只启动一个Prefix核。
    const uint32_t tiles = cores > 1 ? (cols + kPrefixColumns - 1) / kPrefixColumns : 1;
    TRANSPOSE_ACL(kernels.count(cores, stream, csr.indices->data, counts->data,
                                nnz, first, cols));
    if (tiles > 1) {
      TRANSPOSE_ACL(kernels.reduce(tiles, stream, counts->data, carry->data,
                                   cores, first, cols));
    }
    // 计算全局行指针和各核的写入起点。
    TRANSPOSE_ACL(kernels.prefix(tiles, stream, counts->data, offsets->data,
                                 ptr->data, carry->data, cores, first, cols));
    // 每个核遍历自己负责的源边，
    // 生成转置后的列号与边编号
    TRANSPOSE_ACL(kernels.scatter(cores, stream, csr.indptr->data, csr.indices->data,
                                  input_data, offsets->data, idx->data, data->data,
                                  csr.num_rows, nnz, first, cols, has_data));
  }
  // 所有Kernel都提交到同一个stream。
  // 最后统一等待完成。
  TRANSPOSE_ACL(aclrtSynchronizeStream(stream));
  // true表示输出CSR具有行内列号有序标记
  return CSRMatrix(csr.num_cols, csr.num_rows, ptr, idx, data, true);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}
}  // namespace

template <>
CSRMatrix CSRTranspose<kDGLAscend, int32_t>(CSRMatrix csr) {
  return Transpose<int32_t>(csr);
}
template <>
CSRMatrix CSRTranspose<kDGLAscend, int64_t>(CSRMatrix csr) {
  return Transpose<int64_t>(csr);
}
// PyTorch 注册的图对象访问接口
// 输入 DGL 图 handle，返回 PyTorch Tensor
#ifdef DGL_USE_PYTORCH_NPU_STREAM
std::tuple<std::vector<at::Tensor>, int64_t, int64_t> TryTransposeGraph(
    int64_t handle, int64_t etype, bool transpose) {
  using Result = std::tuple<std::vector<at::Tensor>, int64_t, int64_t>;
  auto graph = csr_host::GraphOwner(handle);
  if (!graph || graph->Context().device_type != kDGLAscend) return {};
  auto unit = csr_host::Relation(graph, etype);
  // 根据transpose决定目标稀疏格式。
  const auto target = transpose ? CSC_CODE : CSR_CODE;
  // 确定可以通过哪种源格式进行转置。
  const auto source = transpose ? CSR_CODE : CSC_CODE;
  if (!unit || !(unit->GetAllowedFormats() & target)) return {};
  // 获取或创建目标格式
  const auto formats = unit->GetCreatedFormats();
  const bool materialize = !(formats & target);
  if (materialize && (!(formats & source) || (formats & COO_CODE)))
    return {};
  const c10_npu::NPUGuard guard(
      c10::Device(c10::DeviceType::PrivateUse1, graph->Context().device_id));
  // Keep the graph's normal lazy materialization and producer ordering.
  if (materialize) {
    TORCH_CHECK(c10_npu::npuSynchronizeDevice(true),
                "CSRTranspose producer synchronization failed");
  }
  // 让DGL使用正常的格式缓存机制
  const auto csr = transpose ? unit->GetCSCMatrix(0) : unit->GetCSRMatrix(0);
  std::vector<at::Tensor> result;
  for (const auto& array : {csr.indptr, csr.indices, csr.data}) {
    const auto* tensor = TransposeTensorOwner(array);
    if (!tensor) return {};
    // 创建共享Storage的Tensor别名，
    // 不进行设备内数据复制
    result.push_back(tensor->alias());
  }
  if (!materialize) {
    TORCH_CHECK(c10_npu::npuSynchronizeDevice(true),
                "CSRTranspose producer synchronization failed");
  }
  return Result(std::move(result), csr.num_rows, csr.num_cols);
}
#endif
}  // namespace impl
}  // namespace aten
}  // namespace dgl

#ifdef DGL_USE_PYTORCH_NPU_STREAM
TORCH_LIBRARY_FRAGMENT(dgl_ascend, m) {
  m.def(torch::schema(
      "_try_csr_transpose_graph(int graph_handle, int etype, bool transpose) "
      "-> (Tensor[], int, int)", c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::TryTransposeGraph));
}
#endif
