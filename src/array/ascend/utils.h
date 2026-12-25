#ifndef DGL_ARRAY_ASCEND_UTILS_H_
#define DGL_ARRAY_ASCEND_UTILS_H_

#include <acl/acl.h>
#include <aclnnop/aclnn_cast.h>
#ifdef DGL_USE_PYTORCH_NPU_STREAM
#include <torch_npu/csrc/core/npu/NPUStream.h>
#endif

#include <cstdint>
#include <memory>

#include "../../runtime/workspace.h"

namespace dgl {
namespace aten {

// dgl.sparse 可能在 PyTorch 流上异步拷贝特征和索引，ACL 读取前需等待。
inline void WaitForTorchNPUInputs(DGLContext ctx) {
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  c10_npu::getCurrentNPUStream(static_cast<c10::DeviceIndex>(ctx.device_id)).synchronize();
#endif
}

// 默认使用调用方的函数名，便于定位出错的算子。
inline void CheckAcl(aclError status, const char* operation = __builtin_FUNCTION()) {
  CHECK_EQ(status, ACL_SUCCESS) << operation << " failed, aclError=" << status << " " << aclGetRecentErrMsg();
}

// 在当前 NPU 流上转换连续特征，返回前确保转换所需的工作空间可以释放。
inline void CastFeatures(void* src, aclDataType srcType, void* dst, aclDataType dstType, int64_t count, DGLContext ctx, aclrtStream stream) {
  auto createTensor = [count](void* data, aclDataType type) {
    const int64_t stride = 1;
    auto* desc = aclCreateTensor(&count, 1, type, &stride, 0, ACL_FORMAT_ND, &count, 1, data);
    CHECK(desc) << "Failed to create Ascend cast tensor";
    return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(
        desc, aclDestroyTensor);
  };
  auto input = createTensor(src, srcType);
  auto output = createTensor(dst, dstType);
  aclOpExecutor* executor = nullptr;
  uint64_t workspaceBytes = 0;
  CheckAcl(aclnnCastGetWorkspaceSize(input.get(), dstType, output.get(), &workspaceBytes, &executor));
  runtime::Workspace<void> workspace(runtime::DeviceAPI::Get(ctx), ctx, workspaceBytes);
  CheckAcl(aclnnCast(workspace.get(), workspaceBytes, executor, stream));
  CheckAcl(aclrtSynchronizeStream(stream));
}

}  // namespace aten
}  // namespace dgl

#endif  // DGL_ARRAY_ASCEND_UTILS_H_
