#ifndef DGL_ARRAY_ASCEND_CSR_GET_ROW_NNZ_TILING_H_
#define DGL_ARRAY_ASCEND_CSR_GET_ROW_NNZ_TILING_H_

#include <cstdint>

// Reserve 64 KiB plus padding for each AIV's copy of the int32 row pointers.
constexpr uint32_t kCsrNnzCachedRows = 16 * 1024;
constexpr uint32_t kCsrNnzDmaBytes = 32;

#endif  // DGL_ARRAY_ASCEND_CSR_GET_ROW_NNZ_TILING_H_
