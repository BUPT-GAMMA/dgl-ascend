#ifndef DGL_ARRAY_ASCEND_CSR_SLICE_ROWS_TILING_H_
#define DGL_ARRAY_ASCEND_CSR_SLICE_ROWS_TILING_H_

#include <cstdint>

enum class CsrSlicePhase : uint32_t { Shift, Scan, AddOffsets, Copy, Range };

// Each AIV publishes its scan total in a separate 64-byte cache line.
constexpr uint32_t kCsrOffsetStride = 64 / sizeof(int64_t);

#endif  // DGL_ARRAY_ASCEND_CSR_SLICE_ROWS_TILING_H_
