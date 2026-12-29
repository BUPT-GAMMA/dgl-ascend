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
#include "sddmm_coo.h"
#include "utils.h"

#define SDDMMCOO_DECLARE_ENTRY(Name) \
  extern "C" uint32_t aclrtlaunch_##Name(uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, void*, void*);
#define SDDMMCOO_DECLARE_F32(Key, Lhs, Rhs, Bcast, Map) \
  SDDMMCOO_DECLARE_ENTRY(sddmm_coo_f32_i32_##Key) \
  SDDMMCOO_DECLARE_ENTRY(sddmm_coo_f32_i64_##Key)
SDDMMCOO_FOR_EACH_KEY(SDDMMCOO_DECLARE_F32)
#undef SDDMMCOO_DECLARE_F32
#undef SDDMMCOO_DECLARE_ENTRY

namespace dgl {
namespace runtime {
aclrtStream getCurrentAscendStream();
}  // namespace runtime
namespace aten {
namespace {

using Launch = uint32_t (*)(uint32_t, aclrtStream, void*, void*, void*, void*, void*, void*, void*, void*, void*);

#define SDDMMCOO_F32_I32(Key, Lhs, Rhs, Bcast, Map) aclrtlaunch_sddmm_coo_f32_i32_##Key,
#define SDDMMCOO_F32_I64(Key, Lhs, Rhs, Bcast, Map) aclrtlaunch_sddmm_coo_f32_i64_##Key,
const Launch Fp32Launchers[2][36] = {
    {SDDMMCOO_FOR_EACH_KEY(SDDMMCOO_F32_I32)},
    {SDDMMCOO_FOR_EACH_KEY(SDDMMCOO_F32_I64)}};
#undef SDDMMCOO_F32_I32
#undef SDDMMCOO_F32_I64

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

void* DataPtr(const NDArray& array) {
  return static_cast<uint8_t*>(array->data) + array->byte_offset;
}

uint64_t CalcRequiredBytes(const SDDMMCooTilingData& tiling, uint64_t features, uint64_t edges, uint64_t element_bytes, uint64_t index_bytes) {
  const uint32_t source_count = (tiling.lhsTarget == 0) + (tiling.rhsTarget == 0);
  const bool has_source = source_count != 0;
  const bool is_dot = static_cast<SDDMMCooOp>(tiling.operation) == SDDMMCooOp::Dot;
  const uint64_t source_rows = std::min<uint64_t>(COOUbSourceRowNumMax, edges);
  const uint64_t max_input = std::max(tiling.lhsFeatureSize, tiling.rhsFeatureSize);
  const uint64_t elements_per_block = COOBlockBytes / element_bytes;
  const uint32_t reduce_size = tiling.reduceSize;
  const uint64_t buffer_num = COOBufferNum;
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
      if (reduce_size > COODotReduceRepeatFloats) {
        bytes += edges * Align32(features / elements_per_block * element_bytes);
      }
    }
  }
  return bytes;
}

SDDMMCooTilingData MakeTiling(SDDMMCooOp operation, const BcastOff& bcast, const COOMatrix& coo, DGLContext ctx, int lhs_target, int rhs_target) {
  SDDMMCooTilingData tiling{};
  tiling.edgeNum = coo.col->shape[0];
  tiling.lhsFeatureSize = bcast.lhs_len;
  tiling.rhsFeatureSize = bcast.rhs_len;
  tiling.outFeatureSize = bcast.out_len;
  const uint32_t reduce_size = bcast.reduce_size;
  tiling.lhsTarget = lhs_target;
  tiling.rhsTarget = rhs_target;
  tiling.hasEdgeMap = !IsNullArray(coo.data);
  tiling.hasLhsOffset = !bcast.lhs_offset.empty();
  tiling.hasRhsOffset = !bcast.rhs_offset.empty();
  tiling.useBcast = bcast.use_bcast;
  tiling.operation = static_cast<uint32_t>(operation);
  tiling.reduceSize = reduce_size;
  tiling.dotGroupStride = reduce_size;

  if (operation == SDDMMCooOp::CopyLhs || operation == SDDMMCooOp::CopyRhs) {
    tiling.lhsFeatureSize = tiling.rhsFeatureSize = tiling.outFeatureSize;
  } else if (operation == SDDMMCooOp::Dot) {
    // Dot 计算规约前的输出特征长度。
    tiling.outFeatureSize = bcast.out_len * bcast.reduce_size;
  }

  int64_t core_count = 0;
  CheckAcl(aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &core_count), "SDDMMCoo");
  tiling.blockNum = std::min<uint64_t>(core_count, tiling.edgeNum);

  int64_t device_ub_bytes = 0;
  const auto ub_status = aclrtGetDeviceInfo(ctx.device_id, static_cast<aclrtDevAttr>(204), &device_ub_bytes);
  const uint64_t ub_bytes = ub_status == ACL_SUCCESS && device_ub_bytes > 0 ? device_ub_bytes : 192U * 1024U;
  constexpr uint64_t element_bytes = sizeof(float);
  const uint64_t id_bytes = coo.row->dtype.bits / 8;
  const bool has_source = lhs_target == 0 || rhs_target == 0;
  const bool has_destination = lhs_target == 2 || rhs_target == 2;
  const uint32_t index_count = has_source + has_destination + tiling.hasEdgeMap;
  const uint64_t edges_per_core = (tiling.edgeNum + tiling.blockNum - 1) / tiling.blockNum;
  // row、col 和 edge_map 共用按边划分的缓存窗口。
  tiling.ubEdgeIndexNum = index_count == 0 ? 0 : std::max<uint64_t>(1, std::min<uint64_t>(edges_per_core, COOEdgeIndexMaxBytes / (index_count * id_bytes)));
  const uint64_t index_bytes = index_count * Align32(tiling.ubEdgeIndexNum * id_bytes);
  uint64_t feature_stride = Align32(uint64_t{tiling.outFeatureSize} * element_bytes) / element_bytes;
  if (operation == SDDMMCooOp::Dot && bcast.out_len > 1 && reduce_size % (COOBlockBytes / element_bytes) != 0) {
    // Dot 规约组之间的 Stride 需要满足 32 字节对齐
    const uint64_t group_stride = Align32(uint64_t{reduce_size} * element_bytes) / element_bytes;
    const uint64_t dot_feature = bcast.out_len * group_stride;
    // 组间补齐后仍须满足向量 repeat 的行步长和 UB 容量限制。
    if (dot_feature * element_bytes / COOBlockBytes <= 255) {
      tiling.dotGroupStride = group_stride;
      if (CalcRequiredBytes(tiling, dot_feature, 1, element_bytes, index_bytes) <= ub_bytes) {
        feature_stride = dot_feature;
      } else {
        tiling.dotGroupStride = reduce_size;
      }
    }
  }
  CHECK_LE(CalcRequiredBytes(tiling, feature_stride, 1, element_bytes, index_bytes), ub_bytes) << "Ascend SDDMMCoo cannot fit one complete feature row in UB" << " (feature length " << tiling.outFeatureSize << ").";
  tiling.featureStride = feature_stride;
  // 完整特征行的宽度固定，只搜索一个 tile 可处理的边数。
  uint64_t low = 1;
  uint64_t high = std::min<uint64_t>(COOTileEdgeNumMax, edges_per_core);
  if (index_count != 0) high = std::min<uint64_t>(high, tiling.ubEdgeIndexNum);
  while (low < high) {
    const uint64_t mid = (low + high + 1) / 2;
    if (CalcRequiredBytes(tiling, feature_stride, mid, element_bytes, index_bytes) <= ub_bytes) low = mid;
    else high = mid - 1;
  }
  tiling.tileEdgeNum = low;
  tiling.tileSourceRowsNum = std::min(COOUbSourceRowNumMax, tiling.tileEdgeNum);

  return tiling;
}
}  // namespace

void SDDMMCooAscend(const std::string& op, const BcastOff& bcast, const COOMatrix& coo, NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target) {
  SDDMMCooOp operation;
  if (op == "add") {
    operation = SDDMMCooOp::Add;
  } else if (op == "sub") {
    operation = SDDMMCooOp::Sub;
  } else if (op == "mul") {
    operation = SDDMMCooOp::Mul;
  } else if (op == "div") {
    operation = SDDMMCooOp::Div;
  } else if (op == "copy_lhs") {
    operation = SDDMMCooOp::CopyLhs;
  } else if (op == "copy_rhs") {
    operation = SDDMMCooOp::CopyRhs;
  } else {
    operation = SDDMMCooOp::Dot;
  }
  const auto ctx = out->ctx;
  const int64_t num_edges = coo.col->shape[0];
  const bool has_map = !IsNullArray(coo.data);
  if (num_edges == 0 || bcast.out_len == 0) return;

  // copy 的两个 kernel 参数都指向被选中的操作数。
  if (operation == SDDMMCooOp::CopyLhs) {
    rhs = lhs;
    rhs_target = lhs_target;
  } else if (operation == SDDMMCooOp::CopyRhs) {
    lhs = rhs;
    lhs_target = rhs_target;
  }

  CheckAcl(aclrtSetDevice(ctx.device_id));
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  c10_npu::getCurrentNPUStream(static_cast<c10::DeviceIndex>(ctx.device_id)).synchronize();
#endif
  const auto stream = runtime::getCurrentAscendStream();
  const auto tiling = MakeTiling(operation, bcast, coo, ctx, lhs_target, rhs_target);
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
  const bool index64 = coo.row->dtype.bits == 64;
  const auto launch = Fp32Launchers[index64][key];
  void* left = DataPtr(lhs);
  void* right = DataPtr(rhs);
  void* result = DataPtr(out);
  std::optional<runtime::Workspace<float>> lhs32, out32, rhs32;
  // FP16 和 FP64 复用 FP32 kernel，写回时转为原始特征类型。
  const auto feature_type = out->dtype.bits == 16 ? ACL_FLOAT16 : out->dtype.bits == 64 ? ACL_DOUBLE : ACL_FLOAT;
  if (feature_type != ACL_FLOAT) {
    lhs32.emplace(device, ctx, lhs.NumElements());
    out32.emplace(device, ctx, out.NumElements());
    CastFeatures(left, feature_type, lhs32->get(), ACL_FLOAT, lhs.NumElements(), ctx, stream);
    left = lhs32->get();
    if (operation == SDDMMCooOp::CopyLhs || operation == SDDMMCooOp::CopyRhs) {
      right = left;
    } else {
      rhs32.emplace(device, ctx, rhs.NumElements());
      CastFeatures(right, feature_type, rhs32->get(), ACL_FLOAT, rhs.NumElements(), ctx, stream);
      right = rhs32->get();
    }
  }

  CheckAcl(launch(tiling.blockNum, stream, DataPtr(coo.row), DataPtr(coo.col), left, right, has_map ? DataPtr(coo.data) : nullptr, lhs_offset, rhs_offset, out32 ? out32->get() : result, tiling_dev));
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
