#ifdef DGL_USE_ASCEND

#include "spmm_coo.h"

#include <acl/acl.h>
#include <aclnnop/aclnn_sort.h>

#include <algorithm>
#include <memory>
#include <optional>

#include "../../runtime/workspace.h"
#include "utils.h"

using SpMMCooLauncher = uint32_t(uint32_t block_count, aclrtStream stream, void* sortedDst, void* edgeOrder, void* src, void* edge_ids, void* ufeat, void* efeat, void* out, void* arg_u, void* arg_e, void* ufeatOffset, void* efeatOffset, void* tiling);
extern "C" {
uint32_t aclrtlaunch_check_spmm_coo_dst_order(
    uint32_t blockCount, aclrtStream stream, void* dst, void* flags, uint64_t edgeNum, uint32_t idBits);

#define SPMMCOO_DECLARE(Key, Broadcast, Map)          \
  SpMMCooLauncher aclrtlaunch_spmm_coo_f16_i32_##Key; \
  SpMMCooLauncher aclrtlaunch_spmm_coo_f16_i64_##Key; \
  SpMMCooLauncher aclrtlaunch_spmm_coo_f32_i32_##Key; \
  SpMMCooLauncher aclrtlaunch_spmm_coo_f32_i64_##Key;
SPMMCOO_FOR_EACH_KEY(SPMMCOO_DECLARE)
#undef SPMMCOO_DECLARE
}

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}  // namespace runtime
namespace aten {
namespace {

struct SpMMCooLaunchers {
  SpMMCooLauncher* fp16;
  SpMMCooLauncher* fp32;
};

#define SPMMCOO_LAUNCHERS(Key, Broadcast, Map)                                    \
  {{aclrtlaunch_spmm_coo_f16_i32_##Key, aclrtlaunch_spmm_coo_f32_i32_##Key},     \
   {aclrtlaunch_spmm_coo_f16_i64_##Key, aclrtlaunch_spmm_coo_f32_i64_##Key}},
const SpMMCooLaunchers spmmLaunchers[][2] = {SPMMCOO_FOR_EACH_KEY(SPMMCOO_LAUNCHERS)};
#undef SPMMCOO_LAUNCHERS

void* GetTensorDataAddress(const NDArray& tensor) {
  return static_cast<uint8_t*>(tensor->data) + tensor->byte_offset;
}

bool IsDestinationSorted(const COOMatrix& coo, uint32_t vectorCoreCount, aclrtStream stream) {
  const uint64_t edgeNum = coo.col.NumElements();
  if (edgeNum <= 1 || coo.num_cols == 1) return true;
  // col_sorted 只保证行内有序，仅有一个源节点时才能据此判断整列有序。
  if (coo.num_rows == 1 && coo.row_sorted && coo.col_sorted) return true;

  const uint32_t blockCount = std::min<uint64_t>(vectorCoreCount, edgeNum - 1);
  const auto ctx = coo.col->ctx;
  runtime::Workspace<uint32_t> flags(runtime::DeviceAPI::Get(ctx), ctx, blockCount);
  CheckAcl(aclrtlaunch_check_spmm_coo_dst_order(blockCount, stream, GetTensorDataAddress(coo.col), flags.get(), edgeNum, coo.col->dtype.bits));
  CheckAcl(aclrtSynchronizeStream(stream));
  std::vector<uint32_t> sorted(blockCount);
  const size_t bytes = blockCount * sizeof(uint32_t);
  CheckAcl(aclrtMemcpy(sorted.data(), bytes, flags.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST));
  return std::all_of(sorted.begin(), sorted.end(), [](uint32_t flag) { return flag != 0; });
}

// 稳定排序保留同一目标的原始入边顺序，保证求和顺序和极值相等时选中的第一条边不变。
void SortEdgesByDestination(const NDArray& dst, void* sortedDst, void* edgeOrder, aclrtStream stream) {
  const int64_t edgeNum = dst.NumElements();
  const auto idType = dst->dtype.bits == 64 ? ACL_INT64 : ACL_INT32;
  auto createTensor = [edgeNum](void* data, aclDataType type) {
    const int64_t stride = 1;
    auto* tensor = aclCreateTensor(&edgeNum, 1, type, &stride, 0, ACL_FORMAT_ND, &edgeNum, 1, data);
    CHECK(tensor) << "Ascend SpMMCoo failed to create sort tensor";
    return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(tensor, aclDestroyTensor);
  };
  auto input = createTensor(GetTensorDataAddress(dst), idType);
  auto values = createTensor(sortedDst, idType);
  auto indices = createTensor(edgeOrder, ACL_INT64);
  aclOpExecutor* executor = nullptr;
  uint64_t workspaceBytes = 0;
  CheckAcl(aclnnSortGetWorkspaceSize(input.get(), true, 0, false, values.get(), indices.get(), &workspaceBytes, &executor));
  runtime::Workspace<void> workspace(runtime::DeviceAPI::Get(dst->ctx), dst->ctx, workspaceBytes);
  CheckAcl(aclnnSort(workspace.get(), workspaceBytes, executor, stream));
  CheckAcl(aclrtSynchronizeStream(stream));
}

// max/min 的辅助输出中，slot 0 保存源节点 ID，slot 1 保存边 ID。
void* GetAuxOutputAddress(const std::vector<NDArray>& out_aux, size_t slot, SpMMCooReducer reducer, DGLDataType id_dtype, const NDArray& out) {
  if (reducer == SpMMCooReducer::Sum || slot >= out_aux.size()) return nullptr;
  const auto& aux = out_aux[slot];
  if (!aux.defined() || IsNullArray(aux)) return nullptr;
  CHECK_EQ(aux->dtype, id_dtype) << "Ascend SpMMCoo auxiliary output must use the graph ID type.";
  CHECK_EQ(aux.NumElements(), out.NumElements()) << "Ascend SpMMCoo auxiliary output size mismatch.";
  return GetTensorDataAddress(aux);
}

SpMMCooOp ParseMessageOp(const std::string& op) {
  if (op == "copy_lhs") return SpMMCooOp::CopyUfeat;
  if (op == "copy_rhs") return SpMMCooOp::CopyEfeat;
  if (op == "add") return SpMMCooOp::Add;
  if (op == "mul") return SpMMCooOp::Mul;
  if (op == "sub") return SpMMCooOp::Sub;
  if (op == "div") return SpMMCooOp::Div;
  LOG(FATAL) << "Unsupported Ascend SpMM message operation: " << op;
  return SpMMCooOp::CopyUfeat;
}

SpMMCooReducer ParseReducer(const std::string& reduce_op) {
  if (reduce_op == "sum") return SpMMCooReducer::Sum;
  if (reduce_op == "max") return SpMMCooReducer::Max;
  if (reduce_op == "min") return SpMMCooReducer::Min;
  LOG(FATAL) << "Unsupported Ascend SpMM reducer: " << reduce_op;
  return SpMMCooReducer::Sum;
}

size_t Align32(size_t bytes) { return (bytes + 31) / 32 * 32; }

// 以一整行特征为单位分配 UB，只调整一批并行处理的边数。
void SetBatchSize(SpMMCooTilingData& tiling, int deviceId, size_t idBytes, size_t featureBytes) {
  int64_t ubBytes = 0;
  if (aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE, &ubBytes) != ACL_SUCCESS || ubBytes <= 0) {
    ubBytes = 192 * 1024;
  }
  const uint64_t elementsPerRepeat = 256 / featureBytes;
  const uint64_t stride = (tiling.outFeatureSize + elementsPerRepeat - 1) / elementsPerRepeat * elementsPerRepeat;
  const bool binary = tiling.operation != SpMMCooOp::CopyUfeat && tiling.operation != SpMMCooOp::CopyEfeat;
  const bool isSum = tiling.reducer == SpMMCooReducer::Sum;
  const uint64_t maskBytes = isSum ? 0 : Align32(stride / 8);
  const uint32_t offsetNum = tiling.hasUfeatOffset + tiling.hasEfeatOffset;
  const uint32_t argNum = tiling.writeArgU + tiling.writeArgE;
  // outBuf 先用于转换 int32 广播偏移，FP16 求和时还用于暂存一行 FP32 消息。
  const uint64_t outBufBytes = stride * (isSum || offsetNum ? sizeof(float) : featureBytes);
  const uint64_t sumBytes = isSum && featureBytes == sizeof(uint16_t) ? stride * sizeof(float) : 0;
  // 与 SDDMM 一样为运行时和临时数据保留 8 KiB。
  const uint64_t fixedBytes = 8U * 1024U + outBufBytes + sumBytes + stride * (argNum * idBytes + offsetNum * sizeof(int64_t));
  uint64_t edgeBytes = stride * featureBytes * (binary ? 2 : 1) + maskBytes;
  if (tiling.hasUfeatOffset) edgeBytes += Align32(tiling.ufeatSize * featureBytes);
  if (tiling.hasEfeatOffset) edgeBytes += Align32(tiling.efeatSize * featureBytes);
  const uint64_t requiredBytes = fixedBytes + edgeBytes;
  CHECK_LE(requiredBytes, static_cast<uint64_t>(ubBytes))
      << "Ascend SpMMCoo cannot fit one complete feature row in UB"
      << " (feature length " << tiling.outFeatureSize << ", required "
      << requiredBytes << " bytes, available " << ubBytes << " bytes).";
  tiling.featureStride = stride;
  tiling.outBufBytes = outBufBytes;
  tiling.maskStrideBytes = maskBytes;
  tiling.tileEdgeNum = std::min<uint64_t>(spmmCooMaxTileEdgeNum, (ubBytes - fixedBytes) / edgeBytes);
}

}  // namespace

void SpMMCooAscend(const std::string& message_op, const std::string& reduce_op, const BcastOff& bcast, const COOMatrix& coo, NDArray ufeat, NDArray efeat, NDArray out, const std::vector<NDArray>& out_aux) {
  SpMMCooTilingData tilingData{};
  tilingData.operation = ParseMessageOp(message_op);
  tilingData.reducer = ParseReducer(reduce_op);
  if (coo.num_cols == 0 || bcast.out_len == 0) return;

  const bool useUfeat = tilingData.operation != SpMMCooOp::CopyEfeat;
  const bool useEfeat = tilingData.operation != SpMMCooOp::CopyUfeat;
  const bool useBroadcast = bcast.use_bcast;
  const bool hasEdgeMap = useEfeat && !IsNullArray(coo.data);
  tilingData.dstNum = coo.num_cols;
  tilingData.edgeNum = coo.row->shape[0];
  tilingData.ufeatSize = bcast.lhs_len;
  tilingData.efeatSize = bcast.rhs_len;
  tilingData.outFeatureSize = bcast.out_len;

  const auto id_dtype = coo.col->dtype;
  void* arg_u = useUfeat ? GetAuxOutputAddress(out_aux, 0, tilingData.reducer, id_dtype, out) : nullptr;
  void* arg_e = useEfeat ? GetAuxOutputAddress(out_aux, 1, tilingData.reducer, id_dtype, out) : nullptr;
  tilingData.writeArgU = arg_u != nullptr;
  tilingData.writeArgE = arg_e != nullptr;

  const auto device_ctx = out->ctx;
  CheckAcl(aclrtSetDevice(device_ctx.device_id));
  WaitForTorchNPUInputs(device_ctx);
  const auto stream = runtime::getCurrentAscendStream();
  // 当图中没有边时，输出应为 0，max/min 的辅助输出也应为 0。
  if (tilingData.edgeNum == 0) {
    CheckAcl(aclrtMemsetAsync(GetTensorDataAddress(out), out.GetSize(), 0, out.GetSize(), stream));
    for (void* ids : {arg_u, arg_e}) {
      if (ids) {
        const size_t bytes = out.NumElements() * (coo.col->dtype.bits / 8);
        CheckAcl(aclrtMemsetAsync(ids, bytes, 0, bytes, stream));
      }
    }
    CheckAcl(aclrtSynchronizeStream(stream));
    return;
  }

  if (useBroadcast) {
    CHECK_GT(bcast.lhs_len, 0) << "Ascend SpMM cannot broadcast empty features.";
    CHECK_GT(bcast.rhs_len, 0) << "Ascend SpMM cannot broadcast empty features.";
    tilingData.hasUfeatOffset = bcast.lhs_len > 1 && bcast.lhs_len != bcast.out_len;
    tilingData.hasEfeatOffset = bcast.rhs_len > 1 && bcast.rhs_len != bcast.out_len;
  }
  // FP64 输入在启动前转成 FP32，UB 占用和对齐均按实际计算类型计算。
  const bool useFp16 = out->dtype.bits == 16;
  const bool castFp64 = out->dtype.bits == 64;
  SetBatchSize(tilingData, device_ctx.device_id, id_dtype.bits / 8, useFp16 ? sizeof(uint16_t) : sizeof(float));
  int64_t vector_core_count = 0;
  if (aclrtGetDeviceInfo(device_ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_core_count) != ACL_SUCCESS || vector_core_count <= 0) {
    vector_core_count = 48;
  }
  const bool needSort = !IsDestinationSorted(coo, vector_core_count, stream);
  const size_t ufeatOffsetBytes = tilingData.hasUfeatOffset ? bcast.lhs_offset.size() * sizeof(int64_t) : 0;
  const size_t efeatOffsetBytes = tilingData.hasEfeatOffset ? bcast.rhs_offset.size() * sizeof(int64_t) : 0;
  const size_t tilingBytes = Align32(sizeof(tilingData));
  const size_t offsetBytes = Align32(ufeatOffsetBytes) + Align32(efeatOffsetBytes);
  const size_t sortedDstBytes = needSort ? Align32(coo.col.GetSize()) : 0;
  // aclnnSort 返回的排列始终为 int64，与图 ID 的位宽无关。
  const size_t orderBytes = needSort ? tilingData.edgeNum * sizeof(int64_t) : 0;
  auto* device = runtime::DeviceAPI::Get(device_ctx);
  runtime::Workspace<uint8_t> workspace(device, device_ctx, tilingBytes + offsetBytes + sortedDstBytes + orderBytes);
  void* ufeatOffset = ufeatOffsetBytes ? workspace.get() + tilingBytes : nullptr;
  void* efeatOffset = efeatOffsetBytes ? workspace.get() + tilingBytes + Align32(ufeatOffsetBytes) : nullptr;
  void* sortedDst = GetTensorDataAddress(coo.col);
  void* edgeOrder = nullptr;
  if (needSort) {
    auto* sortBuffer = workspace.get() + tilingBytes + offsetBytes;
    sortedDst = sortBuffer;
    edgeOrder = sortBuffer + sortedDstBytes;
    SortEdgesByDestination(coo.col, sortedDst, edgeOrder, stream);
  }
  CheckAcl(aclrtMemcpy(workspace.get(), sizeof(tilingData), &tilingData, sizeof(tilingData), ACL_MEMCPY_HOST_TO_DEVICE));
  if (ufeatOffsetBytes) {
    CheckAcl(aclrtMemcpy(ufeatOffset, ufeatOffsetBytes, bcast.lhs_offset.data(), ufeatOffsetBytes, ACL_MEMCPY_HOST_TO_DEVICE));
  }
  if (efeatOffsetBytes) {
    CheckAcl(aclrtMemcpy(efeatOffset, efeatOffsetBytes, bcast.rhs_offset.data(), efeatOffsetBytes, ACL_MEMCPY_HOST_TO_DEVICE));
  }

  const uint32_t block_count = std::min(vector_core_count, coo.num_cols);
  const uint32_t key = 2U * static_cast<uint32_t>(useBroadcast) + static_cast<uint32_t>(hasEdgeMap);
  const auto& launchers = spmmLaunchers[key][id_dtype.bits == 64];
  const auto launchKernel = useFp16 ? launchers.fp16 : launchers.fp32;

  std::optional<runtime::Workspace<float>> ufeat32, efeat32, out32;
  auto prepareInput = [&](const NDArray& features, std::optional<runtime::Workspace<float>>& buffer) -> void* {
    void* data = GetTensorDataAddress(features);
    if (!castFp64) return data;
    buffer.emplace(device, device_ctx, features.NumElements());
    CastFeatures(data, ACL_DOUBLE, buffer->get(), ACL_FLOAT, features.NumElements(), device_ctx, stream);
    return buffer->get();
  };
  void* nodeFeatures = useUfeat ? prepareInput(ufeat, ufeat32) : nullptr;
  void* edgeFeatures = useEfeat ? prepareInput(efeat, efeat32) : nullptr;
  void* result = GetTensorDataAddress(out);
  if (castFp64) out32.emplace(device, device_ctx, out.NumElements());
  CheckAcl(launchKernel(block_count, stream, sortedDst, edgeOrder, useUfeat ? GetTensorDataAddress(coo.row) : nullptr, hasEdgeMap ? GetTensorDataAddress(coo.data) : nullptr, nodeFeatures, edgeFeatures, out32 ? out32->get() : result, arg_u, arg_e, ufeatOffset, efeatOffset, workspace.get()));
  CheckAcl(aclrtSynchronizeStream(stream));
  if (out32) {
    ufeat32.reset();
    efeat32.reset();
    CastFeatures(out32->get(), ACL_FLOAT, result, ACL_DOUBLE, out.NumElements(), device_ctx, stream);
  }
}

}  // namespace aten
}  // namespace dgl
#endif  // DGL_USE_ASCEND
