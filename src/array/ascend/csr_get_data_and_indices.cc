// Host按查询结果数量分配三个输出数组。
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
// 将设备端记录的首个越界查询转为 DGL 异常。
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
#endif
}
#ifdef DGL_USE_ASCEND
#include <dmlc/logging.h>
#include <cstdlib>
#include <unordered_map>
extern "C" aclError aclrtHostRegister(void*, uint64_t, aclrtHostRegisterType,
                                      void**) __attribute__((weak));
extern "C" aclError aclrtHostUnregister(void*) __attribute__((weak));
namespace dgl {
namespace aten {
namespace impl {
// 用页锁定或映射内存读取命中数及越界状态。
struct CSRLookupStatus {
  uint64_t* data = nullptr;
  void* mapped = nullptr;
  aclrtContext context;
  // 优先注册映射内存，失败时退回页锁定主机内存。
  explicit CSRLookupStatus(aclrtContext ctx) : context(ctx) {
    void* page = nullptr;
    if (aclrtHostRegister && aclrtHostUnregister &&
        posix_memalign(&page, 4096, 4096) == 0) {
      if (aclrtHostRegister(page, 4096, ACL_HOST_REGISTER_MAPPED, &mapped) ==
          ACL_SUCCESS) {
        data = static_cast<uint64_t*>(page);
        return;
      }
      std::free(page);
      mapped = nullptr;
    }
    CHECK_EQ(aclrtMallocHost(reinterpret_cast<void**>(&data), 512), ACL_SUCCESS);
  }
  CSRLookupStatus(const CSRLookupStatus&) = delete;
  CSRLookupStatus& operator=(const CSRLookupStatus&) = delete;
  // 在创建它的设备上下文中释放主机缓冲区。
  ~CSRLookupStatus() {
    aclrtContext current = nullptr;
    if (aclrtGetCurrentContext(&current) != ACL_SUCCESS) return;
    if (current != context && aclrtSetCurrentContext(context) != ACL_SUCCESS) return;
    if (mapped) {
      if (aclrtHostUnregister(data) == ACL_SUCCESS) std::free(data);
    } else {
      aclrtFreeHost(data);
    }
    if (current && current != context) aclrtSetCurrentContext(current);
  }
  // 等待计数结束，并在必要时从设备复制汇总信息。
  void Read(aclrtStream stream, void* source, size_t bytes) {
    if (!mapped) {
      const auto err = aclrtMemcpyAsync(data, 512, source, bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
      if (err != ACL_SUCCESS) {
        aclrtSynchronizeStream(stream);
        CHECK_EQ(err, ACL_SUCCESS);
      }
    }
    CHECK_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
  }
  // 每个线程、每个设备上下文复用一份缓冲区。
  static CSRLookupStatus& Get() {
    aclrtContext context = nullptr;
    CHECK_EQ(aclrtGetCurrentContext(&context), ACL_SUCCESS);
    static thread_local std::unordered_map<aclrtContext, CSRLookupStatus> pages;
    return pages.try_emplace(context, context).first->second;
  }
};
}
}
}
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
// 按结果数量分配输出，并阻止大小计算溢出。
NDArray NewAllArray(int64_t n, DGLDataType dtype, DGLContext ctx) {
  CHECK_LE(static_cast<uint64_t>(n),
           (std::numeric_limits<size_t>::max() - csr_host::kPrefixBytes) / (dtype.bits / 8))
      << "CSRGetDataAndIndices allocation size overflow";
  return csr_host::NewArray(n, dtype, ctx);
}
#ifdef DGL_USE_ASCEND
using csr_host::Data;
#endif
using AllAllocator = std::function<NDArray(int64_t, DGLDataType, DGLContext)>;
// 先统计每个查询的命中数，再分配并写出三组结果。
template <typename IdType>
std::vector<NDArray> AllMatches(CSRMatrix csr, NDArray rows, NDArray cols,
                              const AllAllocator& allocate = NewAllArray) {
#ifdef DGL_USE_ASCEND
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  RECORD_FUNCTION("dgl::CSRGetDataAndIndices[Ascend]", std::vector<c10::IValue>());
#endif
  const auto ctx = csr_host::QueryContext(csr, rows, cols);
  const int64_t nr = rows->shape[0], nc = cols->shape[0];
  CHECK(nr == nc || nr == 1 || nc == 1) << "Invalid row and col id array.";
  const int64_t queries = nr == 0 || nc == 0 ? 0 : std::max(nr, nc);
  auto empty = [&]() {
    return std::vector<NDArray>{allocate(0, rows->dtype, ctx),
                               allocate(0, rows->dtype, ctx),
                               allocate(0, rows->dtype, ctx)};
  };
  if (!queries) return empty();
  const auto stream = csr_host::CurrentStream(ctx);
  // 查询量不足时减少启动核数，避免空核开销。
  const uint32_t cores = static_cast<uint32_t>(std::min<uint64_t>(
      std::min<int64_t>(csr_host::VectorCores(ctx), 64), (queries + 63) / 64));
  constexpr uint32_t record_words = 2 + 2 * (sizeof(IdType) / 4);
  CHECK_LE(queries, std::numeric_limits<int64_t>::max() / record_words)
      << "CSRGetDataAndIndices workspace size overflow";
  const DGLDataType u64{kDGLInt, 64, 1};
  auto records = NewAllArray(queries * record_words, u64, ctx);
  auto stats = NewAllArray((cores + 1) * 4, u64, ctx);
  std::vector<NDArray> result;
  csr_host::StreamFence completion(stream, false);
  auto& host = CSRLookupStatus::Get();
  completion.pending = true;
  // 第一阶段只统计命中数量及首段掩码，避免提前分配过大的结果数组。
  const auto count = sizeof(IdType) == 4 ? aclrtlaunch_csr_all_count_int32
                                         : aclrtlaunch_csr_all_count_int64;
  ALL_ACL(count(cores, stream, Data(csr.indptr), Data(csr.indices), Data(rows),
                Data(cols), Data(records), Data(stats), csr.num_rows, csr.num_cols,
                queries, nr != 1, nc != 1, csr.sorted));
  void* summary = static_cast<uint64_t*>(Data(stats)) + cores * 4;
  ALL_ACL(aclrtlaunch_csr_all_prefix(1, stream, Data(stats),
      host.mapped ? host.mapped : summary, cores));
  host.Read(stream, summary, 4 * sizeof(uint64_t));
  completion.pending = false;
  const uint64_t total = host.data[0], error = host.data[1];
  csr_host::CheckQueryError<IdType>(error, rows, cols);
  CHECK_LE(total, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
      << "CSRGetDataAndIndices output size overflow";
  if (!total) return empty();
  // 总命中数确定后，分别分配行、列和边编号数组。
  for (int i = 0; i < 3; ++i) result.push_back(allocate(total, rows->dtype, ctx));
  completion.pending = true;
  // 第二阶段依据前缀偏移写出全部匹配边，包括平行边。
  const auto emit = sizeof(IdType) == 4 ? aclrtlaunch_csr_all_emit_int32
                                        : aclrtlaunch_csr_all_emit_int64;
  const bool has_data = CSRHasData(csr);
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
}
// 提供 DGL 标准入口或图对象查询入口。
template <DGLDeviceType XPU, typename IdType>
std::vector<NDArray> CSRGetDataAndIndices(CSRMatrix csr, NDArray rows, NDArray cols) {
  return AllMatches<IdType>(csr, rows, cols);
}
template std::vector<NDArray> CSRGetDataAndIndices<kDGLAscend, int32_t>(CSRMatrix, NDArray, NDArray);
template std::vector<NDArray> CSRGetDataAndIndices<kDGLAscend, int64_t>(CSRMatrix, NDArray, NDArray);
#ifdef DGL_USE_PYTORCH_NPU_STREAM
namespace graph_entry {
// 提供 DGL 标准入口或图对象查询入口。
std::vector<at::Tensor> CSRGetDataAndIndices(
    int64_t handle, int64_t etype, const at::Tensor& rows,
    const at::Tensor& cols) {
  if (!csr_host::IsQueryPair(rows, cols)) return {};
  auto owner = csr_host::GraphOwner(handle);
  if (!owner || owner->Context().device_type != kDGLAscend) return {};
  auto unit = csr_host::Relation(owner, etype);
  if (!unit || !(unit->GetCreatedFormats() & CSR_CODE) ||
      !(unit->GetAllowedFormats() & CSR_CODE) ||
      unit->SelectFormat(0, CSR_CODE) != SparseFormat::kCSR) return {};
  const auto csr = unit->GetCSRMatrix(0);
  if (csr.indptr->ctx.device_id != rows.device().index() ||
      csr.indptr->dtype.bits != rows.element_size() * 8) return {};
  const c10_npu::NPUGuard guard(rows.device());
  TORCH_CHECK(!rows.numel() || !cols.numel() || c10_npu::npuSynchronizeDevice(true),
              "CSRGetDataAndIndices producer synchronization failed");
  std::vector<at::Tensor> tensors;
  tensors.reserve(3);
  const AllAllocator allocate = [&](int64_t n, DGLDataType, DGLContext) {
    tensors.push_back(csr_host::NewTensor(n, rows.options().requires_grad(false),
                                          rows.element_size(), "CSRGetDataAndIndices"));
    return csr_host::BorrowVector(tensors.back());
  };
  auto r = csr_host::BorrowVector(rows), c = csr_host::BorrowVector(cols);
  if (rows.scalar_type() == at::kInt) AllMatches<int32_t>(csr, r, c, allocate);
  else AllMatches<int64_t>(csr, r, c, allocate);
  return tensors;
}
}
#endif
}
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
}
}
#ifdef DGL_USE_PYTORCH_NPU_STREAM
TORCH_LIBRARY_FRAGMENT(dgl_ascend, m) {
  m.def(torch::schema(
      "_try_csr_get_data_and_indices_graph(int graph_handle, int etype, "
      "Tensor rows, Tensor cols) -> Tensor[]",
      c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::graph_entry::CSRGetDataAndIndices));
}
#endif
