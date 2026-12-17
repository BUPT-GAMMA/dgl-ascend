#ifndef DGL_ARRAY_ASCEND_CSR_LOOKUP_STATUS_H_
#define DGL_ARRAY_ASCEND_CSR_LOOKUP_STATUS_H_

#include <acl/acl.h>
#include <dmlc/logging.h>

#include <cstdlib>
#include <unordered_map>

// 将每个核的错误状态传回Host
// Some torch_npu headers expose an older subset of the ACL runtime API.
extern "C" aclError aclrtHostRegister(void*, uint64_t, aclrtHostRegisterType,
                                      void**) __attribute__((weak));
extern "C" aclError aclrtHostUnregister(void*) __attribute__((weak));

namespace dgl {
namespace aten {
namespace impl {

// These two synchronous CSR query operators return a small status to the host.
// A registered page lets the final AI Core DMA publish it directly. Other
// runtimes use pinned memory and an explicit stream-ordered D2H transfer.
struct CSRLookupStatus {
  uint64_t* data = nullptr;
  void* mapped = nullptr;
  aclrtContext context;

  explicit CSRLookupStatus(aclrtContext ctx) : context(ctx) {
    void* page = nullptr;
    // 首先尝试建立映射Host内存
    if (aclrtHostRegister && aclrtHostUnregister &&
        posix_memalign(&page, 4096, 4096) == 0) {
      // 注册一页Host内存，并获得NPU映射地址
      if (aclrtHostRegister(page, 4096, ACL_HOST_REGISTER_MAPPED, &mapped) ==
          ACL_SUCCESS) {
        // 保存CPU可以访问的原始Host地址
        data = static_cast<uint64_t*>(page);
        return;
      }
      std::free(page);
      mapped = nullptr;
    }
    // 映射方案不可用时，
    // 使用普通锁页Host内存
    CHECK_EQ(aclrtMallocHost(reinterpret_cast<void**>(&data), 512), ACL_SUCCESS);
  }
  CSRLookupStatus(const CSRLookupStatus&) = delete;
  CSRLookupStatus& operator=(const CSRLookupStatus&) = delete;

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

  static CSRLookupStatus& Get() {
    aclrtContext context = nullptr;
    CHECK_EQ(aclrtGetCurrentContext(&context), ACL_SUCCESS);
    static thread_local std::unordered_map<aclrtContext, CSRLookupStatus> pages;
    return pages.try_emplace(context, context).first->second;
  }
};
}  // namespace impl
}  // namespace aten
}  // namespace dgl
#endif  // DGL_ARRAY_ASCEND_CSR_LOOKUP_STATUS_H_
