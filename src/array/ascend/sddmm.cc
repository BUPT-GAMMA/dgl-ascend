// Ascend SDDMM dispatch and heterogeneous entry points.
#include "../kernel_decl.h"

#ifdef DGL_USE_ASCEND
#include "sddmm_coo.h"
#include "sddmm_csr.h"

namespace dgl {
namespace aten {

#define SDDMMCSR_DEFINE(IdType, DType) \
  template <> \
  void SDDMMCsr<kDGLAscend, IdType, DType>(const std::string& op, const BcastOff& bcast, const CSRMatrix& csr, NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target) { \
    SDDMMCsrAscend(op, bcast, csr, lhs, rhs, out, lhs_target, rhs_target); \
  }
SDDMMCSR_DEFINE(int32_t, float)
SDDMMCSR_DEFINE(int32_t, double)
SDDMMCSR_DEFINE(int64_t, float)
SDDMMCSR_DEFINE(int64_t, double)
SDDMMCSR_DEFINE(int32_t, uint16_t)
SDDMMCSR_DEFINE(int64_t, uint16_t)
#undef SDDMMCSR_DEFINE

template <typename IdType, typename DType>
void SDDMMCsrHeteroAscend(const std::string& op, const std::vector<CSRMatrix>& vec_csr, const std::vector<NDArray>& vec_lhs, const std::vector<NDArray>& vec_rhs, const std::vector<NDArray>& vec_out, int lhs_target, int rhs_target, const std::vector<dgl_type_t>& lhs_eid, const std::vector<dgl_type_t>& rhs_eid) {
  const bool use_lhs = op != "copy_rhs";
  const bool use_rhs = op != "copy_lhs";
  for (size_t etype = 0; etype < vec_csr.size(); ++etype) {
    NDArray lhs = NullArray(), rhs = NullArray();
    if (use_lhs) {
      lhs = vec_lhs[lhs_eid[etype]];
    }
    if (use_rhs) {
      rhs = vec_rhs[rhs_eid[etype]];
    }
    const auto bcast = CalcBcastOff(op, lhs, rhs);
    SDDMMCsr<kDGLAscend, IdType, DType>(op, bcast, vec_csr[etype], lhs, rhs, vec_out[etype], lhs_target, rhs_target);
  }
}

#define SDDMMCSR_HETERO_DEFINE(IdType, DType) \
  template <> \
  void SDDMMCsrHetero<kDGLAscend, IdType, DType>(const std::string& op, const BcastOff&, const std::vector<CSRMatrix>& vec_csr, const std::vector<NDArray>& vec_lhs, const std::vector<NDArray>& vec_rhs, std::vector<NDArray> vec_out, int lhs_target, int rhs_target, const std::vector<dgl_type_t>& lhs_eid, const std::vector<dgl_type_t>& rhs_eid) { \
    SDDMMCsrHeteroAscend<IdType, DType>(op, vec_csr, vec_lhs, vec_rhs, vec_out, lhs_target, rhs_target, lhs_eid, rhs_eid); \
  }
SDDMMCSR_HETERO_DEFINE(int32_t, float)
SDDMMCSR_HETERO_DEFINE(int64_t, float)
SDDMMCSR_HETERO_DEFINE(int32_t, double)
SDDMMCSR_HETERO_DEFINE(int64_t, double)
SDDMMCSR_HETERO_DEFINE(int32_t, uint16_t)
SDDMMCSR_HETERO_DEFINE(int64_t, uint16_t)
#undef SDDMMCSR_HETERO_DEFINE

#define SDDMMCOO_DEFINE(IdType, DType) \
  template <> \
  void SDDMMCoo<kDGLAscend, IdType, DType>(const std::string& op, const BcastOff& bcast, const COOMatrix& coo, NDArray lhs, NDArray rhs, NDArray out, int lhs_target, int rhs_target) { \
    SDDMMCooAscend(op, bcast, coo, lhs, rhs, out, lhs_target, rhs_target); \
  }
SDDMMCOO_DEFINE(int32_t, float)
SDDMMCOO_DEFINE(int32_t, double)
SDDMMCOO_DEFINE(int32_t, uint16_t)
SDDMMCOO_DEFINE(int64_t, float)
SDDMMCOO_DEFINE(int64_t, double)
SDDMMCOO_DEFINE(int64_t, uint16_t)
#undef SDDMMCOO_DEFINE

template <typename IdType, typename DType>
void SDDMMCooHeteroAscend(const std::string& op, const std::vector<COOMatrix>& vec_coo, const std::vector<NDArray>& vec_lhs, const std::vector<NDArray>& vec_rhs, const std::vector<NDArray>& vec_out, int lhs_target, int rhs_target, const std::vector<dgl_type_t>& lhs_eid, const std::vector<dgl_type_t>& rhs_eid) {
  const bool use_lhs = op != "copy_rhs";
  const bool use_rhs = op != "copy_lhs";
  for (size_t etype = 0; etype < vec_coo.size(); ++etype) {
    NDArray lhs = NullArray(), rhs = NullArray();
    if (use_lhs) {
      lhs = vec_lhs[lhs_eid[etype]];
    }
    if (use_rhs) {
      rhs = vec_rhs[rhs_eid[etype]];
    }
    const auto bcast = CalcBcastOff(op, lhs, rhs);
    SDDMMCoo<kDGLAscend, IdType, DType>(op, bcast, vec_coo[etype], lhs, rhs, vec_out[etype], lhs_target, rhs_target);
  }
}

#define SDDMMCOO_HETERO_DEFINE(IdType, DType) \
  template <> \
  void SDDMMCooHetero<kDGLAscend, IdType, DType>(const std::string& op, const BcastOff&, const std::vector<COOMatrix>& vec_coo, const std::vector<NDArray>& vec_lhs, const std::vector<NDArray>& vec_rhs, std::vector<NDArray> vec_out, int lhs_target, int rhs_target, const std::vector<dgl_type_t>& lhs_eid, const std::vector<dgl_type_t>& rhs_eid) { \
    SDDMMCooHeteroAscend<IdType, DType>(op, vec_coo, vec_lhs, vec_rhs, vec_out, lhs_target, rhs_target, lhs_eid, rhs_eid); \
  }
SDDMMCOO_HETERO_DEFINE(int32_t, float)
SDDMMCOO_HETERO_DEFINE(int32_t, double)
SDDMMCOO_HETERO_DEFINE(int32_t, uint16_t)
SDDMMCOO_HETERO_DEFINE(int64_t, float)
SDDMMCOO_HETERO_DEFINE(int64_t, double)
SDDMMCOO_HETERO_DEFINE(int64_t, uint16_t)
#undef SDDMMCOO_HETERO_DEFINE

} // namespace aten
} // namespace dgl

#endif  // DGL_USE_ASCEND
