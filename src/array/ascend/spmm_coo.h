#ifndef DGL_ARRAY_ASCEND_SPMM_COO_H_
#define DGL_ARRAY_ASCEND_SPMM_COO_H_

#include <cstdint>

enum class SpMMCooOp : uint32_t { CopyUfeat, CopyEfeat, Add, Mul, Sub, Div };
enum class SpMMCooReducer : uint32_t { Sum, Max, Min };

constexpr uint32_t spmmCooMaxTileEdgeNum = 32;

struct SpMMCooTilingData {
  uint64_t dstNum;          // COO 中的目标节点数。
  uint64_t edgeNum;         // 边数。
  uint64_t ufeatSize;       // 每个源节点的特征元素数。
  uint64_t efeatSize;       // 每条边的特征元素数。
  uint64_t outFeatureSize;  // 每个目标节点的输出元素数。
  uint32_t featureStride;   // UB 中完整特征行的对齐步长，单位为特征元素。
  uint32_t outBufBytes;    // 行输出缓冲区，复用于偏移转换或 FP16 求和的临时数据。
  uint32_t tileEdgeNum;     // 每批处理的边数，至少为 1。
  uint32_t maskStrideBytes;  // 每条边的 max/min 比较掩码字节数。
  SpMMCooOp operation;
  SpMMCooReducer reducer;
  uint32_t hasUfeatOffset;  // 是否使用源节点特征广播偏移表。
  uint32_t hasEfeatOffset;  // 是否使用边特征广播偏移表。
  uint32_t writeArgU;       // max/min 是否写出源节点 ID。
  uint32_t writeArgE;       // max/min 是否写出原始边 ID。
};

// 主机端和设备端共用，按 key = 2 * useBroadcast + hasEdgeMap 排列。
#define SPMMCOO_FOR_EACH_KEY(APPLY) \
  APPLY(0, false, false)            \
  APPLY(1, false, true)             \
  APPLY(2, true, false)             \
  APPLY(3, true, true)

#ifndef DGL_SPMM_COO_DEVICE
#include <dgl/aten/coo.h>
#include <dgl/bcast.h>

#include <string>
#include <vector>

namespace dgl {
namespace aten {

void SpMMCooAscend(const std::string& message_op, const std::string& reduce_op, const BcastOff& bcast, const COOMatrix& coo, NDArray ufeat, NDArray efeat, NDArray out, const std::vector<NDArray>& out_aux);

}  // namespace aten
}  // namespace dgl
#endif  // DGL_SPMM_COO_DEVICE

#endif  // DGL_ARRAY_ASCEND_SPMM_COO_H_
