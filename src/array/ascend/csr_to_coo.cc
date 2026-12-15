// CSRToCOO 的主机端。CSR 位置 p 的列号已经在 indices[p] 中，行号由 NPU 展开 indptr 得到。
// 保留 CSR 顺序时，输出位置就是 p；按边编号重排时，输出位置是 csr.data[p]。
#include "../array_op.h"
#include "csr_host.h"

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
// row 和 col 都是设备上的输出地址。col 为空表示只展开行号，调用方可以直接使用输入列号。
// 传入 col 表示要把行、列一起写到边编号指定的位置；显式边编号应是 0 到 n-1 的一个排列。
void Launch(const CSRMatrix& csr, void* row, void* col, aclrtStream stream) {
  const auto n = csr.indices->shape[0], rows = csr.indptr->shape[0] - 1;
  if (!n || !rows) return;
  // 索引可以是 int64，但设备入口的行数参数是 uint32_t；传参前先核对范围。
  CHECK_LE(rows, static_cast<int64_t>(UINT32_MAX));
  const bool id32 = csr.indices->dtype.bits == 32;
  // 默认选择普通展开的Kernel启动函数
  auto run = id32 ? aclrtlaunch_csr_to_coo_int32 : aclrtlaunch_csr_to_coo_int64;
  // 如果col不为空，说明需要重排
  // 改为选择重排Kernel的启动函数
  if (col) run = id32 ? aclrtlaunch_csr_to_coo_order_int32 : aclrtlaunch_csr_to_coo_order_int64;
  // 按每 256 条边估算启动核数，再受设备可用核数限制。每核内部的分块大小另由 Kernel 决定。
  // 四个入口的参数布局相同。普通展开用 indices 和 row 填入两个闲置地址参数。
  CHECK_EQ(run(csr_host::BlockCount(csr.indptr->ctx, n, 256), stream,
               csr.indptr->data, csr.indices->data, col ? csr.data->data : csr.indices->data,
               row, col ? col : row, rows, n), ACL_SUCCESS);
}
#endif

COOMatrix Convert(const CSRMatrix& csr, bool ordered) {
#ifdef DGL_USE_ASCEND
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  RECORD_FUNCTION(ordered ? "dgl::CSRToCOODataAsOrder[Ascend]" : "dgl::CSRToCOO[Ascend]",
                  std::vector<c10::IValue>());
#endif
  // 获取输入信息  
  const auto ctx = csr.indptr->ctx;
  CHECK_EQ(ctx.device_type, kDGLAscend);
  const int64_t n = csr.indices->shape[0];
  const auto dtype = csr.indices->dtype;
  // 判断是否需要重排
  const bool permute = ordered && n && CSRHasData(csr);
  NDArray row, col = csr.indices;
  // 准备输入GM内存
  if (permute) {
    // 一次分配容纳最终的行、列数组，两个视图共用这块内存。stride 的单位是元素；
    // 列视图的起点要换算成字节，并向上对齐到 512 字节。先检查补齐及双份分配的溢出风险。
    const int64_t align = csr_host::kPrefixBytes / (dtype.bits / 8);
    CHECK_LE(n, (std::numeric_limits<int64_t>::max() - 1023) / (2 * (dtype.bits / 8)));
    const int64_t stride = (n + align - 1) / align * align;
    auto storage = csr_host::NewArray(2 * stride, dtype, ctx);
    row = storage.CreateView({n}, dtype);
    col = storage.CreateView({n}, dtype, stride * (dtype.bits / 8));
  } else {
    row = csr_host::NewArray(n, dtype, ctx);
  }
  // 调用Launch等待结果返回
  if (n) {
    auto stream = csr_host::CurrentStream(ctx);
    Launch(csr, row->data, permute ? col->data : nullptr, stream);
    // DGL 同步接口返回时，调用方已经可以读取两个输出视图。
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  }
  // 有序 COO 的位置本身就是边编号。普通 COO 携带原边编号，且保留 CSR 的行内列排序标记。
  if (ordered) return COOMatrix(csr.num_rows, csr.num_cols, row, col);
  return COOMatrix(csr.num_rows, csr.num_cols, row, col, csr.data, true, csr.sorted);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}
}  // namespace

// DGL 的分发层用这两个入口区分普通转换和按边编号转换，二者共用上面的分配与启动逻辑。
template <DGLDeviceType XPU, typename IdType>
COOMatrix CSRToCOO(CSRMatrix csr) { return Convert(csr, false); }
template <DGLDeviceType XPU, typename IdType>
COOMatrix CSRToCOODataAsOrder(CSRMatrix csr) { return Convert(csr, true); }
template COOMatrix CSRToCOO<kDGLAscend, int32_t>(CSRMatrix);
template COOMatrix CSRToCOO<kDGLAscend, int64_t>(CSRMatrix);
template COOMatrix CSRToCOODataAsOrder<kDGLAscend, int32_t>(CSRMatrix);
template COOMatrix CSRToCOODataAsOrder<kDGLAscend, int64_t>(CSRMatrix);

#ifdef DGL_USE_PYTORCH_NPU_STREAM
namespace {
at::Tensor ExportBuffer(const NDArray& src) {
  const auto options = at::TensorOptions().dtype(src->dtype.bits == 32 ? at::kInt : at::kLong);
  // 此处只创建形状和类型匹配的目标张量。DGL 表示缺省数据的 CPU 空数组也原样保留设备类型。
  if (src->ctx.device_type == kDGLCPU && !src->shape[0]) return at::empty({0}, options);
  auto device = c10::Device(c10::DeviceType::PrivateUse1, src->ctx.device_id);
  return csr_host::NewTensor(src->shape[0], options.device(device), src->dtype.bits / 8, "CSR");
}
}  // namespace

using GraphResult = std::tuple<std::vector<at::Tensor>, int64_t, int64_t>;
// 图接口传入图句柄和边类型 etype。返回值依次是张量列表、行数、列数。
// 返回空列表时，Python 调用方继续走 DGL 原有的格式选择路径。
GraphResult GraphCsrToCOO(int64_t handle, int64_t etype, bool materialize, bool transpose) {
  TORCH_CHECK(handle, "Null DGL graph handle");
  // 将整数形式的句柄恢复为C++图对象的共享指针。
  auto graph = csr_host::GraphOwner(handle);
  TORCH_CHECK(graph, "Expected a DGL heterograph handle");
  // 如果图不在Ascend设备上，则不使用当前接口。
  if (graph->Context().device_type != kDGLAscend) return {};
  // 根据边类型etype，取得对应的关系图。
  auto unit = csr_host::Relation(graph, etype);
  if (!unit) return {};
  // 只接管当前关系已有 CSR 且尚无 COO 的请求；建缓存时还要遵守图允许的格式。
  const auto formats = unit->GetCreatedFormats();
  if (!(formats & CSR_CODE) || (formats & COO_CODE) ||
      (materialize && ((formats & CSC_CODE) || !(unit->GetAllowedFormats() & COO_CODE))) ||
      (!materialize && unit->SelectFormat(0, ALL_CODE) != SparseFormat::kCSR)) return {};
  // 从当前关系图取得已有的CSR矩阵。
  auto csr = unit->GetCSRMatrix(0);
  // Launch 直接传底层设备地址，因此这里只接收支持的整数索引和零字节偏移视图。
  if (csr.indptr->dtype.code != kDGLInt ||
      (csr.indptr->dtype.bits != 32 && csr.indptr->dtype.bits != 64) ||
      csr.indptr->byte_offset || csr.indices->byte_offset ||
      (csr.data.defined() && csr.data->byte_offset)) return {};
  // 确保后续操作在CSR所在的NPU设备上执行。
  const c10_npu::NPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, csr.indptr->ctx.device_id));
  // 输入可能由 PyTorch 的其他流生成，等数据就绪后再从 DGL 的流读取。
  TORCH_CHECK(c10_npu::npuSynchronizeDevice(true), "CSRToCOO graph producer synchronization failed");
  int64_t rows = csr.num_rows, cols = csr.num_cols;
  std::vector<NDArray> arrays;
  if (materialize) {
    // adj_tensors("coo") 由 DGL 创建并缓存 COO；按边编号转换也由 GetCOOMatrix 触发。
    auto coo = unit->GetCOOMatrix(0);
    arrays = {coo.row, coo.col};
    if (transpose) {
      // COO 每条边已经有两个坐标，交换行列及其维度即可导出转置。
      std::swap(arrays[0], arrays[1]);
      std::swap(rows, cols);
    }
  } else {
    // edges(order=None) 返回行、列、边编号。第一个 indices 只提供行张量的长度和类型，
    // 行号稍后由 Launch 直接写入；第二个 indices 才是要复制的列数据。
    arrays = {csr.indices, csr.indices, csr.data};
  }
  std::vector<at::Tensor> output;
  output.reserve(arrays.size());
  for (const auto& array : arrays) output.push_back(ExportBuffer(array));
  auto stream = csr_host::CurrentStream(csr.indptr->ctx);
  csr_host::StreamFence fence(stream);
  if (!materialize) Launch(csr, output[0].data_ptr(), nullptr, stream);
  // 导出缓存 COO 时复制行和列；直接展开时跳过刚写好的行，只复制列和边编号。
  // 这些复制均在设备内进行，最后统一等待这条流完成。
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

// 张量入口直接接收 CSR 三个数组，复用 Launch；无需构造或缓存一张 DGL 图。
std::tuple<at::Tensor, at::Tensor, at::Tensor> NativeCsrToCOO(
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
  // indptr 长度为行数加一，idx 长度为边数；显式 ids 必须与边一一对应，也可以为空。
  TORCH_CHECK(rows >= 0 && num_cols >= 0 && (rows || !n) && (!ids.numel() || ids.numel() == n),
              "Invalid CSR metadata");
  TORCH_CHECK(rows <= UINT32_MAX, "CSR row count exceeds the kernel's uint32 range");
  const c10_npu::NPUGuard guard(ptr.device());
  TORCH_CHECK(c10_npu::npuSynchronizeDevice(true), "CSRToCOO producer synchronization failed");
  const bool permute = ordered && ids.numel();
  // 行号总要新建；只有显式重排才需要新的列张量，普通展开直接返回输入 idx。
  auto row = csr_host::NewTensor(n, idx.options(), idx.element_size(), "CSR");
  auto col = permute ? csr_host::NewTensor(n, idx.options(), idx.element_size(), "CSR") : idx;
  if (n) {
    // BorrowVector 用 DGL 的数组描述符包装现有张量。输入仍由 PyTorch 持有，流同步后才返回。
    CSRMatrix csr(rows, num_cols, csr_host::BorrowVector(ptr), csr_host::BorrowVector(idx),
                  csr_host::BorrowVector(ids));
    auto stream = csr_host::CurrentStream(csr.indptr->ctx);
    Launch(csr, row.data_ptr(), permute ? col.data_ptr() : nullptr, stream);
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  }
  // 固定返回三个张量；按边编号输出时，第三个空张量表示编号已隐含在输出位置中。
  return {row, col, ordered ? at::empty({0}, ids.options()) : ids};
}
#endif
}  // namespace dgl::aten::impl

#ifdef DGL_USE_PYTORCH_NPU_STREAM
// 注册张量入口和图句柄入口；张量入口由 PyTorch 的 PrivateUse1（昇腾 NPU）分发。
TORCH_LIBRARY_FRAGMENT(dgl_ascend, m) {
  m.def("csr_to_coo(Tensor indptr, Tensor(a) indices, Tensor(b) data, "
        "int num_cols, bool data_as_order=False) -> (Tensor, Tensor(a), Tensor(b))");
  m.def(torch::schema("_csr_to_coo_graph(int graph_handle, int etype, bool materialize, "
                      "bool transpose=False) -> (Tensor[], int, int)",
                      c10::AliasAnalysisKind::CONSERVATIVE),
        TORCH_FN(dgl::aten::impl::GraphCsrToCOO));
}
TORCH_LIBRARY_IMPL(dgl_ascend, PrivateUse1, m) {
  m.impl("csr_to_coo", TORCH_FN(dgl::aten::impl::NativeCsrToCOO));
}
#endif
