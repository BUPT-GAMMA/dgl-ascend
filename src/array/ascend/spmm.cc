#ifdef DGL_USE_ASCEND

#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <dgl/runtime/dlpack_convert.h>

#include <limits>

#include "../kernel_decl.h"
#include "spmm_coo.h"
#include "spmm_csr.h"

namespace dgl {
namespace aten {

// The shared dispatcher represents Ascend FP16 with uint16_t.
#define SPMM_DEFINE(IdType, DType)                                           \
  template <>                                                                \
  void SpMMCsr<kDGLAscend, IdType, DType>(const std::string& message_op, const std::string& reduce_op, const BcastOff& broadcast, const CSRMatrix& csr, NDArray ufeat, NDArray efeat, NDArray out, std::vector<NDArray> out_aux) { \
    SpMMCsrAscend(message_op, reduce_op, broadcast, csr, ufeat, efeat, out, out_aux); \
  }                                                                          \
  template <>                                                                \
  void SpMMCoo<kDGLAscend, IdType, DType>(const std::string& message_op, const std::string& reduce_op, const BcastOff& broadcast, const COOMatrix& coo, NDArray ufeat, NDArray efeat, NDArray out, std::vector<NDArray> out_aux) { \
    SpMMCooAscend(message_op, reduce_op, broadcast, coo, ufeat, efeat, out, out_aux); \
  }

SPMM_DEFINE(int32_t, uint16_t)
SPMM_DEFINE(int64_t, uint16_t)
SPMM_DEFINE(int32_t, float)
SPMM_DEFINE(int64_t, float)
SPMM_DEFINE(int32_t, double)
SPMM_DEFINE(int64_t, double)
#undef SPMM_DEFINE

namespace {

at::Tensor AsTensor(const NDArray& array) {
  return at::fromDLPack(runtime::DLPackConvert::ToDLPack(array));
}

NDArray AsArray(const at::Tensor& tensor) {
  return runtime::DLPackConvert::FromDLPack(at::toDLPack(tensor));
}

at::IntArrayRef FeatureShape(const NDArray& tensor) {
  return {tensor->shape + 1, static_cast<size_t>(tensor->ndim - 1)};
}

// 单关系 SpMM 会将空行置零，跨关系比较时只使用有入边的行。
at::Tensor HasIncomingEdges(const CSRMatrix& csr) {
  auto ptr = AsTensor(csr.indptr);
  return ptr.slice(0, 1).ne(ptr.slice(0, 0, -1));
}

template <typename IdType, typename DType>
void SpMMCsrHeteroAscend(const std::string& op, const std::string& reduce, const std::vector<CSRMatrix>& vec_csr, const std::vector<NDArray>& ufeat, const std::vector<NDArray>& efeat, const std::vector<NDArray>& out, const std::vector<std::vector<NDArray>>& out_aux, const std::vector<dgl_type_t>& ufeat_eid, const std::vector<dgl_type_t>& out_eid) {
  const bool isSum = reduce == "sum";
  const bool useNode = op != "copy_rhs";
  const bool useEdge = op != "copy_lhs";
  std::vector<at::Tensor> accumulated(out.size());
  for (size_t etype = 0; etype < vec_csr.size(); ++etype) {
    const auto& csr = vec_csr[etype];
    const auto src = ufeat_eid[etype];
    const auto dst = out_eid[etype];
    if (!out[dst].NumElements()) continue;
    auto output = AsTensor(out[dst]);
    auto& result = accumulated[dst];
    if (!isSum && !result.defined()) {
      const float infinity = std::numeric_limits<float>::infinity();
      const float initial = reduce == "max" ? -infinity : infinity;
      result = at::full_like(output, initial, output.options().dtype(at::kFloat));
      if (useNode) AsTensor(out_aux[2][dst]).fill_(-1);
      if (useEdge) AsTensor(out_aux[3][dst]).fill_(-1);
    }
    if (csr.indices.NumElements() == 0) continue;
    const auto u = useNode ? ufeat[src] : NullArray();
    const auto e = useEdge ? efeat[etype] : NullArray();
    if (useNode) CHECK_EQ(u->dtype, out[dst]->dtype);
    if (useEdge) CHECK_EQ(e->dtype, out[dst]->dtype);
    const auto shape = useNode && useEdge ? at::infer_size(FeatureShape(u), FeatureShape(e)) : FeatureShape(useNode ? u : e).vec();
    CHECK(output.sizes().slice(1).equals(shape)) << "Relations with a shared destination must have the same output shape.";

    const auto bcast = CalcBcastOff(op, u, e);
    // 第一个非空关系直接写入目标输出，后续关系在 FP32 下累加。
    if (isSum && !result.defined()) {
      SpMMCsr<kDGLAscend, IdType, DType>(op, reduce, bcast, csr, u, e, out[dst], {});
      result = output.to(at::kFloat);
      continue;
    }
    auto partial = at::empty_like(output);
    at::Tensor argU, argE;
    std::vector<NDArray> ids(2, NullArray());
    if (!isSum && useNode) {
      argU = at::empty_like(AsTensor(out_aux[0][dst]));
      ids[0] = AsArray(argU);
    }
    if (!isSum && useEdge) {
      argE = at::empty_like(AsTensor(out_aux[1][dst]));
      ids[1] = AsArray(argE);
    }
    SpMMCsr<kDGLAscend, IdType, DType>(op, reduce, bcast, csr, u, e, AsArray(partial), ids);
    auto values = partial.to(at::kFloat);
    if (isSum) {
      result.add_(values);
      continue;
    }
    // 严格比较保留最先胜出的关系。值、本地 ID 和类型 ID 使用同一个掩码。
    auto take = reduce == "max" ? values.gt(result) : values.lt(result);
    std::vector<int64_t> maskShape(output.dim(), 1);
    maskShape[0] = output.size(0);
    take.logical_and_(HasIncomingEdges(csr).view(maskShape));
    result = at::where(take, values, result);
    auto update = [&](int slot, const at::Tensor& localIds, dgl_type_t type) {
      auto selected = AsTensor(out_aux[slot][dst]);
      auto types = AsTensor(out_aux[slot + 2][dst]);
      selected.copy_(at::where(take, localIds, selected));
      types.masked_fill_(take, static_cast<int64_t>(type));
    };
    if (useNode) update(0, argU, src);
    if (useEdge) update(1, argE, etype);
  }
  for (size_t dst = 0; dst < out.size(); ++dst) {
    const auto& result = accumulated[dst];
    if (result.defined() && !(isSum && out[dst]->dtype.bits == 32)) {
      AsTensor(out[dst]).copy_(result);
    }
  }
}

}  // namespace

#define SPMMCSR_HETERO_DEFINE(IdType, DType)                                \
  template <>                                                               \
  void SpMMCsrHetero<kDGLAscend, IdType, DType>(const std::string& op, const std::string& reduce, const BcastOff&, const std::vector<CSRMatrix>& vec_csr, const std::vector<NDArray>& ufeat, const std::vector<NDArray>& efeat, std::vector<NDArray>* out, std::vector<std::vector<NDArray>>* out_aux, const std::vector<dgl_type_t>& ufeat_eid, const std::vector<dgl_type_t>& out_eid) {                            \
    SpMMCsrHeteroAscend<IdType, DType>(op, reduce, vec_csr, ufeat, efeat, *out, *out_aux, ufeat_eid, out_eid); \
  }

SPMMCSR_HETERO_DEFINE(int32_t, uint16_t)
SPMMCSR_HETERO_DEFINE(int64_t, uint16_t)
SPMMCSR_HETERO_DEFINE(int32_t, float)
SPMMCSR_HETERO_DEFINE(int64_t, float)
SPMMCSR_HETERO_DEFINE(int32_t, double)
SPMMCSR_HETERO_DEFINE(int64_t, double)
#undef SPMMCSR_HETERO_DEFINE

}  // namespace aten
}  // namespace dgl

#endif  // DGL_USE_ASCEND
