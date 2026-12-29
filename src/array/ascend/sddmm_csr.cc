#ifdef DGL_USE_ASCEND

#include <acl/acl.h>
#include <acl/acl_rt.h>

#ifdef DGL_USE_PYTORCH_NPU_STREAM
#include <torch_npu/csrc/core/npu/NPUStream.h>
#endif

#include <algorithm>
#include <cstdint>
#include <optional>

#include "../../runtime/workspace.h"
#include "sddmm_csr.h"
#include "utils.h"

#define SDDMMCSR_DECLARE_ENTRY(Name) extern "C" uint32_t aclrtlaunch_##Name(uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, void*, void*);
#define SDDMMCSR_DECLARE_F32(Key, Lhs, Rhs, Bcast, Map) \
  SDDMMCSR_DECLARE_ENTRY(sddmm_csr_f32_i32_##Key) \
  SDDMMCSR_DECLARE_ENTRY(sddmm_csr_f32_i64_##Key)
SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_DECLARE_F32)
#undef SDDMMCSR_DECLARE_F32
#undef SDDMMCSR_DECLARE_ENTRY

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}  // namespace runtime
namespace aten {
namespace {

using Launch = uint32_t (*)(uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, void*, void*);

#define SDDMMCSR_F32_I32(Key, Lhs, Rhs, Bcast, Map) aclrtlaunch_sddmm_csr_f32_i32_##Key,
#define SDDMMCSR_F32_I64(Key, Lhs, Rhs, Bcast, Map) aclrtlaunch_sddmm_csr_f32_i64_##Key,
const Launch Fp32Launchers[2][36] = {
    {SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_F32_I32)},
    {SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_F32_I64)}};
#undef SDDMMCSR_F32_I32
#undef SDDMMCSR_F32_I64

bool IsCopy(SDDMMCsrOp op) {
  return op == SDDMMCsrOp::CopyLhs || op == SDDMMCsrOp::CopyRhs;
}

// 长向量相消时，分开归约乘积的高位和余量，减少求和中的舍入误差。
constexpr uint32_t dotSplitMinLength = 32;

// CompareScalar 按 64 个 FP32 元素生成掩码，掩码空间随后复用为余量和。
uint32_t DotSplitElements(uint32_t count) {
  return (count + 63) / 64 * 64;
}

uint32_t DotSplitBytes(uint32_t count, uint32_t outputElements) {
  const uint32_t maskBytes = (count + 255) / 256 * 32;
  const uint32_t outputBytes = outputElements * sizeof(float);
  return DotSplitElements(count) * sizeof(float) + (maskBytes > outputBytes ? maskBytes : outputBytes);
}

uint64_t Align32(uint64_t bytes) { return (bytes + 31) / 32 * 32; }

uint64_t CalcRequiredBytes(const SDDMMCsrTilingData& tiling, uint64_t features, uint64_t edges, uint64_t element_bytes, uint64_t index_bytes) {
  const uint32_t source_count = (tiling.lhsTarget == 0) + (tiling.rhsTarget == 0);
  const bool has_source = source_count != 0;
  const bool is_dot = static_cast<SDDMMCsrOp>(tiling.operation) == SDDMMCsrOp::Dot;
  const uint64_t source_rows = std::min<uint64_t>(CSRUbSourceRowNumMax, edges);
  const uint64_t max_input = std::max(tiling.lhsFeatureSize, tiling.rhsFeatureSize);
  const uint64_t elements_per_block = CSRBlockBytes / element_bytes;
  const uint32_t reduce_size = tiling.reduceSize;
  const uint64_t buffer_num = CSRBufferNum;
  const uint64_t buffered_rows = has_source ? buffer_num * (source_count * source_rows + edges) : 2 * buffer_num * edges;
  uint64_t bytes = 8U * 1024U + index_bytes + buffered_rows * Align32(features * element_bytes);
  if (tiling.useBcast) {
    // 两侧各保留一张完整特征行的偏移表，共用输入行暂存区。
    bytes += edges * Align32(max_input * element_bytes) + 2 * Align32(features * sizeof(int64_t));
  }
  if (is_dot) {
    const uint64_t groups = tiling.outFeatureSize / reduce_size;
    bytes += buffer_num * edges * Align32(groups * element_bytes);
    const bool group_starts_aligned = groups == 1 || tiling.dotGroupStride % elements_per_block == 0;
    if (group_starts_aligned && features / elements_per_block <= 255) {
      if (reduce_size >= dotSplitMinLength) {
        // 高位乘积和余量的归约结果，跨双缓冲槽复用。
        bytes += DotSplitBytes(edges * features, edges * Align32(groups * element_bytes) / element_bytes);
      }
      if (reduce_size > CSRDotReduceRepeatFloats) {
        bytes += edges * Align32(features / elements_per_block * element_bytes);
      }
    }
  }
  return bytes;
}

SDDMMCsrTilingData MakeTiling(SDDMMCsrOp operation, const BcastOff& bcast, const CSRMatrix& csr, DGLContext ctx, int lhs_target, int rhs_target) {
  SDDMMCsrTilingData tiling{};
  tiling.rowNum = csr.num_rows;
  tiling.edgeNum = csr.indices->shape[0];
  tiling.lhsFeatureSize = bcast.lhs_len;
  tiling.rhsFeatureSize = bcast.rhs_len;
  tiling.outFeatureSize = bcast.out_len;
  const uint32_t reduce_size = bcast.reduce_size;
  tiling.lhsTarget = lhs_target;
  tiling.rhsTarget = rhs_target;
  tiling.hasEdgeMap = !IsNullArray(csr.data);
  tiling.hasLhsOffset = !bcast.lhs_offset.empty();
  tiling.hasRhsOffset = !bcast.rhs_offset.empty();
  tiling.useBcast = bcast.use_bcast;
  tiling.operation = static_cast<uint32_t>(operation);
  tiling.reduceSize = reduce_size;
  tiling.dotGroupStride = reduce_size;

  if (IsCopy(operation)) {
    tiling.lhsFeatureSize = tiling.rhsFeatureSize = tiling.outFeatureSize;
  } else if (operation == SDDMMCsrOp::Dot) {
    // Dot 计算规约前的输出特征长度。
    tiling.outFeatureSize = bcast.out_len * bcast.reduce_size;
  }

  int64_t core_count = 0;
  CheckAcl(aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &core_count), "SDDMMCsr");
  tiling.blockNum = std::min<uint64_t>(core_count, tiling.edgeNum);
  const uint64_t id_bytes = csr.indptr->dtype.bits / 8;
  const uint32_t source_count = (lhs_target == 0) + (rhs_target == 0);
  const bool has_source = source_count != 0;
  const bool has_destination = lhs_target == 2 || rhs_target == 2;
  const uint32_t index_count = has_destination + tiling.hasEdgeMap;
  const uint64_t edges_per_core = (tiling.edgeNum + tiling.blockNum - 1) / tiling.blockNum;
  // indices / edge_map 缓存一次最多覆盖的边数。
  tiling.ubEdgeIndexNum = index_count == 0 ? 0 : std::max<uint64_t>(1, std::min<uint64_t>(edges_per_core, CSREdgeIndexMaxBytes / (index_count * id_bytes)));
  uint64_t max_tile_edges = std::min<uint64_t>(CSRTileEdgeNumMax, edges_per_core);
  if (index_count != 0) max_tile_edges = std::min<uint64_t>(max_tile_edges, tiling.ubEdgeIndexNum);
  int64_t device_ub_bytes = 0;
  const auto ub_status = aclrtGetDeviceInfo(ctx.device_id, static_cast<aclrtDevAttr>(204), &device_ub_bytes);
  const uint64_t ub_bytes = ub_status == ACL_SUCCESS && device_ub_bytes > 0 ? device_ub_bytes : 192U * 1024U;
  // 所有输入类型都复用 FP32 kernel，UB 也统一按 float 大小估算。
  constexpr uint64_t element_bytes = sizeof(float);
  const uint64_t index_bytes = index_count * Align32(tiling.ubEdgeIndexNum * id_bytes) + (has_source ? CSRUbIndptrElementNum * id_bytes : 0);
  uint64_t row_stride = Align32(uint64_t{tiling.outFeatureSize} * element_bytes) / element_bytes;
  if (operation == SDDMMCsrOp::Dot && bcast.out_len > 1 && reduce_size % (CSRBlockBytes / element_bytes) != 0) {
    const uint64_t group_stride = Align32(uint64_t{reduce_size} * element_bytes) / element_bytes;
    const uint64_t padded_stride = bcast.out_len * group_stride;
    // 组间补齐后仍须满足向量 repeat 的行步长和 UB 容量限制。
    if (padded_stride * element_bytes / CSRBlockBytes <= 255) {
      tiling.dotGroupStride = group_stride;
      if (CalcRequiredBytes(tiling, padded_stride, 1, element_bytes, index_bytes) <= ub_bytes) {
        row_stride = padded_stride;
      } else {
        tiling.dotGroupStride = reduce_size;
      }
    }
  }
  CHECK_LE(CalcRequiredBytes(tiling, row_stride, 1, element_bytes, index_bytes), ub_bytes) << "Ascend SDDMMCsr cannot fit one complete feature row in UB" << " (feature length " << tiling.outFeatureSize << ").";
  tiling.featureStride = row_stride;
  // 完整特征行的宽度固定，只搜索一个 tile 可处理的边数。
  uint64_t low = 1;
  uint64_t high = max_tile_edges;
  while (low < high) {
    const uint64_t mid = (low + high + 1) / 2;
    if (CalcRequiredBytes(tiling, row_stride, mid, element_bytes, index_bytes) <= ub_bytes) low = mid;
    else high = mid - 1;
  }
  tiling.tileEdgeNum = low;
  tiling.tileSourceRowNum = std::min(CSRUbSourceRowNumMax, tiling.tileEdgeNum);

  return tiling;
}
}  // namespace

void SDDMMCsrAscend(const std::string& op, const BcastOff& bcast, const CSRMatrix& csr, NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target) {
  SDDMMCsrOp operation;
  if (op == "add") {
    operation = SDDMMCsrOp::Add;
  } else if (op == "sub") {
    operation = SDDMMCsrOp::Sub;
  } else if (op == "mul") {
    operation = SDDMMCsrOp::Mul;
  } else if (op == "div") {
    operation = SDDMMCsrOp::Div;
  } else if (op == "copy_lhs") {
    operation = SDDMMCsrOp::CopyLhs;
  } else if (op == "copy_rhs") {
    operation = SDDMMCsrOp::CopyRhs;
  } else {
    operation = SDDMMCsrOp::Dot;
  }
  const auto ctx = out->ctx;
  const int64_t num_edges = csr.indices->shape[0];
  const bool has_map = !IsNullArray(csr.data);
  if (num_edges == 0 || bcast.out_len == 0) return;

  // copy 的两个 kernel 参数都指向被选中的操作数。
  if (operation == SDDMMCsrOp::CopyLhs) {
    rhs = lhs;
    rhs_target = lhs_target;
  } else if (operation == SDDMMCsrOp::CopyRhs) {
    lhs = rhs;
    lhs_target = rhs_target;
  }

  CheckAcl(aclrtSetDevice(ctx.device_id));
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  c10_npu::getCurrentNPUStream(static_cast<c10::DeviceIndex>(ctx.device_id)).synchronize();
#endif
  const auto stream = runtime::getCurrentAscendStream();
  void* result = static_cast<uint8_t*>(out->data) + out->byte_offset;
  if (operation == SDDMMCsrOp::Dot && bcast.reduce_size == 0) {
    CheckAcl(aclrtMemsetAsync(result, out.GetSize(), 0, out.GetSize(), stream));
    CheckAcl(aclrtSynchronizeStream(stream));
    return;
  }
  const auto tiling = MakeTiling(operation, bcast, csr, ctx, lhs_target, rhs_target);
  const size_t lhs_offset_bytes = bcast.lhs_offset.size() * sizeof(int64_t);
  const size_t rhs_offset_bytes = bcast.rhs_offset.size() * sizeof(int64_t);
  auto* device = runtime::DeviceAPI::Get(ctx);
  runtime::Workspace<void> workspace(device, ctx, Align32(sizeof(tiling)) + Align32(lhs_offset_bytes) + rhs_offset_bytes);
  auto* tiling_dev = static_cast<uint8_t*>(workspace.get());
  void* lhs_offset = lhs_offset_bytes ? tiling_dev + Align32(sizeof(tiling)) : nullptr;
  void* rhs_offset = rhs_offset_bytes ? tiling_dev + Align32(sizeof(tiling)) + Align32(lhs_offset_bytes) : nullptr;
  CheckAcl(aclrtMemcpy(tiling_dev, sizeof(tiling), &tiling, sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE));
  if (lhs_offset_bytes) CheckAcl(aclrtMemcpy(lhs_offset, lhs_offset_bytes, bcast.lhs_offset.data(), lhs_offset_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  if (rhs_offset_bytes) CheckAcl(aclrtMemcpy(rhs_offset, rhs_offset_bytes, bcast.rhs_offset.data(), rhs_offset_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  const uint32_t key = ((lhs_target * 3U + rhs_target) * 2U + static_cast<uint32_t>(bcast.use_bcast)) * 2U + static_cast<uint32_t>(has_map);
  const bool index64 = csr.indptr->dtype.bits == 64;
  const auto launch = Fp32Launchers[index64][key];
  void* left = static_cast<uint8_t*>(lhs->data) + lhs->byte_offset;
  void* right = static_cast<uint8_t*>(rhs->data) + rhs->byte_offset;
  std::optional<runtime::Workspace<float>> lhs32, rhs32, out32;
  // Host 调度类型转换；FP16/Double 特征留在 NPU 上，经 FP32 计算后转回原类型。
  const auto feature_type = out->dtype.bits == 16 ? ACL_FLOAT16 : out->dtype.bits == 64 ? ACL_DOUBLE : ACL_FLOAT;
  if (feature_type != ACL_FLOAT) {
    lhs32.emplace(device, ctx, lhs.NumElements());
    out32.emplace(device, ctx, out.NumElements());
    CastFeatures(left, feature_type, lhs32->get(), ACL_FLOAT, lhs.NumElements(), ctx, stream);
    left = lhs32->get();
    if (IsCopy(operation)) {
      right = left;
    } else {
      rhs32.emplace(device, ctx, rhs.NumElements());
      CastFeatures(right, feature_type, rhs32->get(), ACL_FLOAT, rhs.NumElements(), ctx, stream);
      right = rhs32->get();
    }
  }

  CheckAcl(launch(tiling.blockNum, stream, csr.indptr->data, csr.indices->data, left, right, has_map ? csr.data->data : nullptr, lhs_offset, rhs_offset, out32 ? out32->get() : result, tiling_dev));
  CheckAcl(aclrtSynchronizeStream(stream));
  if (out32) {
    lhs32.reset();
    rhs32.reset();
    CastFeatures(out32->get(), ACL_FLOAT, result, feature_type, out.NumElements(), ctx, stream);
  }
}

}  // namespace aten
}  // namespace dgl
#endif  // DGL_USE_ASCEND
