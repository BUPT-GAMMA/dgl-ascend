#ifdef DGL_USE_ASCEND

#include "spmm_csr.h"

#include <acl/acl.h>

#include <algorithm>
#include <optional>

#include "../../runtime/workspace.h"
#include "utils.h"

using SpMMCsrLauncher = uint32_t(uint32_t block_count, aclrtStream stream, void* row_offsets, void* src_ids, void* edge_ids, void* ufeat, void* efeat, void* out, void* arg_u, void* arg_e, void* ufeatOffset, void* efeatOffset, void* tiling);
extern "C" {
#define SPMMCSR_DECLARE(Key, Broadcast, Map)          \
  SpMMCsrLauncher aclrtlaunch_spmm_csr_f16_i32_##Key; \
  SpMMCsrLauncher aclrtlaunch_spmm_csr_f16_i64_##Key; \
  SpMMCsrLauncher aclrtlaunch_spmm_csr_f32_i32_##Key; \
  SpMMCsrLauncher aclrtlaunch_spmm_csr_f32_i64_##Key;
SPMMCSR_FOR_EACH_KEY(SPMMCSR_DECLARE)
#undef SPMMCSR_DECLARE
}

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}  // namespace runtime
namespace aten {
namespace {

struct SpMMCsrLaunchers {
  SpMMCsrLauncher* fp16;
  SpMMCsrLauncher* fp32;
};

#define SPMMCSR_LAUNCHERS(Key, Broadcast, Map)                                    \
  {{aclrtlaunch_spmm_csr_f16_i32_##Key, aclrtlaunch_spmm_csr_f32_i32_##Key},     \
   {aclrtlaunch_spmm_csr_f16_i64_##Key, aclrtlaunch_spmm_csr_f32_i64_##Key}},
const SpMMCsrLaunchers spmmLaunchers[][2] = {SPMMCSR_FOR_EACH_KEY(SPMMCSR_LAUNCHERS)};
#undef SPMMCSR_LAUNCHERS

void* GetTensorDataAddress(const NDArray& tensor) {
  return static_cast<uint8_t*>(tensor->data) + tensor->byte_offset;
}

// max/min 的辅助输出中，slot 0 保存源节点 ID，slot 1 保存边 ID。
void* GetAuxOutputAddress(const std::vector<NDArray>& out_aux, size_t slot, SpMMCsrReducer reducer, DGLDataType id_dtype, const NDArray& out) {
  if (reducer == SpMMCsrReducer::Sum || slot >= out_aux.size()) return nullptr;
  const auto& aux = out_aux[slot];
  if (!aux.defined() || IsNullArray(aux)) return nullptr;
  return GetTensorDataAddress(aux);
}

SpMMCsrOp ParseMessageOp(const std::string& op) {
  if (op == "copy_lhs") return SpMMCsrOp::CopyUfeat;
  if (op == "copy_rhs") return SpMMCsrOp::CopyEfeat;
  if (op == "add") return SpMMCsrOp::Add;
  if (op == "mul") return SpMMCsrOp::Mul;
  if (op == "sub") return SpMMCsrOp::Sub;
  if (op == "div") return SpMMCsrOp::Div;
  LOG(FATAL) << "Unsupported Ascend SpMM message operation: " << op;
  return SpMMCsrOp::CopyUfeat;
}

SpMMCsrReducer ParseReducer(const std::string& reduce_op) {
  if (reduce_op == "sum") return SpMMCsrReducer::Sum;
  if (reduce_op == "max") return SpMMCsrReducer::Max;
  if (reduce_op == "min") return SpMMCsrReducer::Min;
  LOG(FATAL) << "Unsupported Ascend SpMM reducer: " << reduce_op;
  return SpMMCsrReducer::Sum;
}

size_t Align32(size_t bytes) { return (bytes + 31) / 32 * 32; }

// 以一整行特征为单位分配 UB，只调整一批并行处理的边数。
void SetBatchSize(SpMMCsrTilingData& tiling, int deviceId, size_t idBytes, size_t featureBytes) {
  int64_t ubBytes = 0;
  if (aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE, &ubBytes) != ACL_SUCCESS || ubBytes <= 0) {
    ubBytes = 192 * 1024;
  }
  const uint64_t elementsPerRepeat = 256 / featureBytes;
  const uint64_t stride = (tiling.outFeatureSize + elementsPerRepeat - 1) / elementsPerRepeat * elementsPerRepeat;
  const bool binary = tiling.operation != SpMMCsrOp::CopyUfeat && tiling.operation != SpMMCsrOp::CopyEfeat;
  const bool isSum = tiling.reducer == SpMMCsrReducer::Sum;
  const uint64_t maskBytes = isSum ? 0 : Align32(stride / 8);
  const uint32_t offsetNum = tiling.hasUfeatOffset + tiling.hasEfeatOffset;
  const uint32_t argNum = tiling.writeArgU + tiling.writeArgE;
  // outBuf 先用于转换 int32 广播偏移，FP16 求和时还用于暂存一行 FP32 消息。
  const uint64_t outBufBytes = stride * (isSum || offsetNum ? sizeof(float) : featureBytes);
  const uint64_t sumBytes = isSum && featureBytes == sizeof(uint16_t) ? stride * sizeof(float) : 0;
  // 与 SDDMM 一样为运行时和临时数据保留 8 KiB。
  const uint64_t fixedBytes = 8U * 1024U + outBufBytes + sumBytes +
                              stride * (argNum * idBytes + offsetNum * sizeof(int64_t));
  uint64_t edgeBytes = stride * featureBytes * (binary ? 2 : 1) + maskBytes;
  if (tiling.hasUfeatOffset) edgeBytes += Align32(tiling.ufeatSize * featureBytes);
  if (tiling.hasEfeatOffset) edgeBytes += Align32(tiling.efeatSize * featureBytes);
  const uint64_t requiredBytes = fixedBytes + edgeBytes;
  CHECK_LE(requiredBytes, static_cast<uint64_t>(ubBytes))
      << "Ascend SpMMCsr cannot fit one complete feature row in UB"
      << " (feature length " << tiling.outFeatureSize << ", required "
      << requiredBytes << " bytes, available " << ubBytes << " bytes).";
  tiling.featureStride = stride;
  tiling.outBufBytes = outBufBytes;
  tiling.maskStrideBytes = maskBytes;
  tiling.tileEdgeNum = std::min<uint64_t>(spmmMaxtileEdgeNum, (ubBytes - fixedBytes) / edgeBytes);
}

}  // namespace

void SpMMCsrAscend(const std::string& message_op, const std::string& reduce_op, const BcastOff& bcast, const CSRMatrix& csr, NDArray ufeat, NDArray efeat, NDArray out, const std::vector<NDArray>& out_aux) {
  SpMMCsrTilingData tilingData{};
  tilingData.operation = ParseMessageOp(message_op);
  tilingData.reducer = ParseReducer(reduce_op);
  if (csr.num_rows == 0 || bcast.out_len == 0) return;

  const bool useUfeat = tilingData.operation != SpMMCsrOp::CopyEfeat;
  const bool useEfeat = tilingData.operation != SpMMCsrOp::CopyUfeat;
  const bool useBroadcast = bcast.use_bcast;
  const bool hasEdgeMap = useEfeat && !IsNullArray(csr.data);
  tilingData.rowNum = csr.num_rows;
  tilingData.edgeNum = csr.indices->shape[0];
  tilingData.ufeatSize = bcast.lhs_len;
  tilingData.efeatSize = bcast.rhs_len;
  tilingData.outFeatureSize = bcast.out_len;

  const auto id_dtype = csr.indptr->dtype;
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
        const size_t bytes = out.NumElements() * (csr.indptr->dtype.bits / 8);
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
  const size_t ufeatOffsetBytes = tilingData.hasUfeatOffset ? bcast.lhs_offset.size() * sizeof(int64_t) : 0;
  const size_t efeatOffsetBytes = tilingData.hasEfeatOffset ? bcast.rhs_offset.size() * sizeof(int64_t) : 0;
  const size_t tiling_bytes = Align32(sizeof(tilingData));
  auto* device = runtime::DeviceAPI::Get(device_ctx);
  runtime::Workspace<uint8_t> workspace(device, device_ctx, tiling_bytes + Align32(ufeatOffsetBytes) + efeatOffsetBytes);
  void* ufeatOffset = ufeatOffsetBytes ? workspace.get() + tiling_bytes : nullptr;
  void* efeatOffset = efeatOffsetBytes ? workspace.get() + tiling_bytes + Align32(ufeatOffsetBytes) : nullptr;
  CheckAcl(aclrtMemcpy(workspace.get(), sizeof(tilingData), &tilingData, sizeof(tilingData), ACL_MEMCPY_HOST_TO_DEVICE));
  if (ufeatOffsetBytes) {
    CheckAcl(aclrtMemcpy(ufeatOffset, ufeatOffsetBytes, bcast.lhs_offset.data(), ufeatOffsetBytes, ACL_MEMCPY_HOST_TO_DEVICE));
  }
  if (efeatOffsetBytes) {
    CheckAcl(aclrtMemcpy(efeatOffset, efeatOffsetBytes, bcast.rhs_offset.data(), efeatOffsetBytes, ACL_MEMCPY_HOST_TO_DEVICE));
  }

  int64_t vector_core_count = 0;
  if (aclrtGetDeviceInfo(device_ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_core_count) != ACL_SUCCESS ||vector_core_count <= 0) {
    vector_core_count = 48;
  }
  const uint32_t block_count = std::min(vector_core_count, csr.num_rows);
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
  CheckAcl(launchKernel(block_count, stream, GetTensorDataAddress(csr.indptr), useUfeat ? GetTensorDataAddress(csr.indices) : nullptr, hasEdgeMap ? GetTensorDataAddress(csr.data) : nullptr, nodeFeatures, edgeFeatures, out32 ? out32->get() : result, arg_u, arg_e, ufeatOffset, efeatOffset, workspace.get()));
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
