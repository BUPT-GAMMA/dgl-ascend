#ifndef DGL_ARRAY_ASCEND_SDDMM_COO_H_
#define DGL_ARRAY_ASCEND_SDDMM_COO_H_

#include <cstdint>

// 每个 Tile 最多加载多少个源节点
constexpr uint32_t COOUbSourceRowNumMax = 128;
// 每个计算 tile 的边数上限；部分向量路径使用 uint8_t 重复次数，需不超过 255。
constexpr uint32_t COOTileEdgeNumMax = 248;
// UB 数据块大小及缓冲区对齐单位，单位为字节。
constexpr uint32_t COOBlockBytes = 32;
constexpr uint32_t COODotReduceRepeatFloats = 64;
// 边索引和 edge_map 占用的最大空间
constexpr uint32_t COOEdgeIndexMaxBytes = 16 * 1024;
constexpr uint32_t COOBufferNum = 2;
enum class SDDMMCooOp : uint32_t {Add, Sub, Mul, Div, CopyLhs, CopyRhs, Dot};

struct SDDMMCooTilingData {
    uint64_t edgeNum;
    uint32_t lhsFeatureSize;
    uint32_t rhsFeatureSize;
    uint32_t outFeatureSize;      // 每条边的逐元素计算长度；dot 为 out_len * reduce_size。
    uint32_t tileEdgeNum;
    uint32_t tileSourceRowsNum;   // 一个 tile 最多可加载的源节点行数。
    uint32_t lhsTarget;
    uint32_t rhsTarget;
    uint32_t blockNum;
    uint32_t hasEdgeMap;
    uint32_t hasLhsOffset;
    uint32_t hasRhsOffset;
    uint32_t useBcast;
    uint32_t featureStride;    // 完整特征行在 UB 中的 32B 对齐步长，单位为元素。
    uint32_t dotGroupStride;   // dot 规约组在 UB 中的步长，单位为元素。
    uint32_t ubEdgeIndexNum;     // 边索引缓存一次最多覆盖的边数。
    uint32_t operation;
    uint32_t reduceSize;          // dot 沿最后一维归约，其余算子为 1。
};

// 根据不同参数 (key, lhsTarget, rhsTarget, useBroadcast, hasEdgeMap) 选择不同的Kernel
#define SDDMMCOO_FOR_EACH_KEY(APPLY) \
    APPLY(0, 0, 0, false, false) \
    APPLY(1, 0, 0, false, true) \
    APPLY(2, 0, 0, true, false) \
    APPLY(3, 0, 0, true, true) \
    APPLY(4, 0, 1, false, false) \
    APPLY(5, 0, 1, false, true) \
    APPLY(6, 0, 1, true, false) \
    APPLY(7, 0, 1, true, true) \
    APPLY(8, 0, 2, false, false) \
    APPLY(9, 0, 2, false, true) \
    APPLY(10, 0, 2, true, false) \
    APPLY(11, 0, 2, true, true) \
    APPLY(12, 1, 0, false, false) \
    APPLY(13, 1, 0, false, true) \
    APPLY(14, 1, 0, true, false) \
    APPLY(15, 1, 0, true, true) \
    APPLY(16, 1, 1, false, false) \
    APPLY(17, 1, 1, false, true) \
    APPLY(18, 1, 1, true, false) \
    APPLY(19, 1, 1, true, true) \
    APPLY(20, 1, 2, false, false) \
    APPLY(21, 1, 2, false, true) \
    APPLY(22, 1, 2, true, false) \
    APPLY(23, 1, 2, true, true) \
    APPLY(24, 2, 0, false, false) \
    APPLY(25, 2, 0, false, true) \
    APPLY(26, 2, 0, true, false) \
    APPLY(27, 2, 0, true, true) \
    APPLY(28, 2, 1, false, false) \
    APPLY(29, 2, 1, false, true) \
    APPLY(30, 2, 1, true, false) \
    APPLY(31, 2, 1, true, true) \
    APPLY(32, 2, 2, false, false) \
    APPLY(33, 2, 2, false, true) \
    APPLY(34, 2, 2, true, false) \
    APPLY(35, 2, 2, true, true)

// The device translation unit only needs the shared definitions above.
#ifndef DGL_SDDMM_COO_DEVICE
#include <dgl/array.h>
#include <dgl/bcast.h>

namespace dgl {
namespace aten {

void SDDMMCooAscend(const std::string& op, const BcastOff& bcast, const COOMatrix& coo, NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target);

}  // namespace aten
}  // namespace dgl
#endif  // DGL_SDDMM_COO_DEVICE

#endif  // DGL_ARRAY_ASCEND_SDDMM_COO_H_
