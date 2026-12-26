#include "kernel_operator.h"
#include "csr_slice_rows_tiling.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "simt_api/asc_simt.h"
#endif
using namespace AscendC;

namespace {

constexpr uint32_t kDmaBytes = 32;
constexpr uint32_t kTileElements = 1024;

struct Slice {
  uint64_t begin;
  uint64_t end;
};

// Return this AIV's [begin, end) in elements. Divide whole DMA blocks
// evenly and assign any partial block to the last AIV.
template <typename T>
__aicore__ inline Slice CoreSlice(uint64_t count) {
  const uint64_t align = kDmaBytes / sizeof(T);
  const uint64_t core = GetBlockIdx();
  const uint64_t cores = GetBlockNum();
  const uint64_t blocks = count / align;
  const uint64_t share = blocks / cores;
  const uint64_t extra = blocks % cores;
  const uint64_t first = core * share + (core < extra ? core : extra);
  const uint64_t last = first + share + (core < extra);
  return {first * align, core + 1 == cores ? count : last * align};
}

// Cap the remaining element count at the capacity of this AIV's UB tile.
__aicore__ inline uint32_t TileSize(uint64_t remaining) {
  return remaining < kTileElements ? static_cast<uint32_t>(remaining) : kTileElements;
}

// Wait for the producing pipeline on this AIV before the consumer accesses UB.
template <HardEvent event>
__aicore__ inline void Fence() {
  const auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
  SetFlag<event>(id);
  WaitFlag<event>(id);
}

__aicore__ inline void WaitForVectorInput() {
  Fence<HardEvent::MTE2_V>();
}

// Wrap a GM address so tensor offsets are measured in elements of T.
template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR ptr) {
  GlobalTensor<T> tensor;
  tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
  return tensor;
}

// Load n elements from GM into the reusable UB tile, including short tails.
template <typename T>
__aicore__ inline void Load(LocalTensor<T> tile, GlobalTensor<T> src, uint32_t n) {
  DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  DataCopyPad(tile, src, copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
}

// Write exactly n elements to GM so a short tile leaves adjacent data intact.
template <typename T>
__aicore__ inline void Store(GlobalTensor<T> dst, LocalTensor<T> tile, uint32_t n) {
  DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  DataCopyPad(dst, tile, copy);
}

template <typename T>
struct TileMath {
  // Add the signed row-pointer adjustment to the tile in place.
  __aicore__ static inline void Shift(LocalTensor<T> tile, T delta, uint32_t n) {
    WaitForVectorInput();
    Adds(tile, tile, delta, static_cast<int32_t>(n));
    Fence<HardEvent::V_MTE3>();
  }

  // Fill the tile with consecutive implicit edge IDs starting at first.
  __aicore__ static inline void Range(LocalTensor<T> tile, T first, uint32_t n) {
    Fence<HardEvent::MTE3_V>();
    CreateVecIndex(tile, first, n);
    Fence<HardEvent::V_MTE3>();
  }
};

#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
template <>
struct TileMath<int64_t> {
  // Apply the offset with scalar arithmetic to preserve all 64 bits.
  __aicore__ static inline void Shift(LocalTensor<int64_t> tile, int64_t delta, uint32_t n) {
    Fence<HardEvent::MTE2_S>();
    for (uint32_t i = 0; i < n; ++i) tile.SetValue(i, tile.GetValue(i) + delta);
    Fence<HardEvent::S_MTE3>();
  }

  // Generate consecutive 64-bit edge IDs using the AIV scalar unit.
  __aicore__ static inline void Range(LocalTensor<int64_t> tile, int64_t first, uint32_t n) {
    Fence<HardEvent::MTE3_S>();
    for (uint32_t i = 0; i < n; ++i) tile.SetValue(i, first + i);
    Fence<HardEvent::S_MTE3>();
  }
};
#endif

// Rebase a contiguous slice by subtracting its first edge position, or
// add the preceding AIVs' edge count to a local prefix sum in place.
template <typename T>
__aicore__ inline void ShiftPointers(LocalTensor<T> tile, GlobalTensor<T> src,
                                     GlobalTensor<T> dst, Slice slice, T delta) {
  for (uint64_t pos = slice.begin; pos < slice.end;) {
    const uint32_t n = TileSize(slice.end - pos);
    Fence<HardEvent::MTE3_MTE2>();
    Load(tile, src[pos], n);
    TileMath<T>::Shift(tile, delta, n);
    Store(dst[pos], tile, n);
    pos += n;
  }
}

// Write implicit IDs for this output slice. Position pos maps to input
// edge base + pos, even when the range spans several AIVs.
template <typename T>
__aicore__ inline void WriteRange(LocalTensor<T> tile, GlobalTensor<T> dst,
                                  Slice slice, T base) {
  for (uint64_t pos = slice.begin; pos < slice.end;) {
    const uint32_t n = TileSize(slice.end - pos);
    TileMath<T>::Range(tile, static_cast<T>(base + pos), n);
    Store(dst[pos], tile, n);
    pos += n;
  }
}

// Write exclusive row offsets relative to the start of this AIV's slice.
// The last output slot holds the end offset. Publish the local edge count
// or -1 for an invalid row, negative degree or prefix overflow.
template <typename T>
__aicore__ inline void ScanRows(LocalTensor<T> tile, const __gm__ T* indptr,
                                const __gm__ T* rows, GlobalTensor<T> output,
                                GlobalTensor<int64_t> totals, Slice slice,
                                uint64_t src_rows, uint64_t output_size) {
  const int64_t max_id = sizeof(T) == sizeof(int32_t) ? INT32_MAX : INT64_MAX;
  int64_t sum = 0;
  for (uint64_t pos = slice.begin; pos < slice.end && sum >= 0;) {
    const uint32_t n = TileSize(slice.end - pos);
    Fence<HardEvent::MTE3_S>();
    for (uint32_t i = 0; i < n; ++i) {
      tile.SetValue(i, static_cast<T>(sum));
      if (pos + i == output_size - 1) break;  // The CSR sentinel has no row.
      const T row = rows[pos + i];
      if (row < 0 || static_cast<uint64_t>(row) >= src_rows) {
        sum = -1;
        break;
      }
      const uint64_t r = static_cast<uint64_t>(row);
      const T degree = indptr[r + 1] - indptr[r];
      if (degree < 0 || degree > max_id - sum) {
        sum = -1;
        break;
      }
      sum += degree;
    }
    if (sum < 0) break;  // The host checks all totals before using any prefix.
    Fence<HardEvent::S_MTE3>();
    Store(output[pos], tile, n);
    pos += n;
  }
  Fence<HardEvent::MTE3_S>();
  auto total = tile.template ReinterpretCast<int64_t>();
  total.SetValue(0, sum);
  Fence<HardEvent::S_MTE3>();
  Store(totals[GetBlockIdx() * kCsrOffsetStride], total, 1);
}

// Each AIV scans one tile of local offsets in int32, for either CSR width.
// Reserve at most 128 KiB plus one DMA block for the cached int64 indptr.
constexpr uint32_t kScanSize = 256;
constexpr uint32_t kScanPad = kScanSize / 2;
constexpr uint32_t kScanCacheRows = 16384;
static_assert(kTileElements >= 4 * kScanSize, "Insufficient scan workspace");

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
// Gather wraps indices within the register. Mask off the first D lanes so
// wrapped values cannot enter the inclusive scan.
template <int32_t D>
__simd_callee__ inline void PrefixStep(Reg::RegTensor<int32_t>& sum, Reg::MaskReg& all) {
  Reg::RegTensor<int32_t> index, shifted;
  Reg::MaskReg active;
  Reg::Arange(index, -D);
  Reg::Compares<int32_t, CMPMODE::GE>(active, index, 0, all);
  Reg::Gather(shifted, sum, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index));
  Reg::Add<int32_t, Reg::MaskMergeMode::MERGING>(sum, sum, shifted, active);
}

// GatherScan zero-pads the degrees to 256 and reserves a full output tile.
// Keep all intermediate prefix sums in registers, including the carry from
// each 64-lane vector to the next. Only final results go back to UB.
__simd_vf__ inline void RegisterPrefix(__ubuf__ int32_t* degrees, __ubuf__ int32_t* out,
                                      __ubuf__ int32_t* total) {
  constexpr uint16_t lanes = GetVecLen() / sizeof(int32_t);
  static_assert(lanes == 64 && kScanSize % lanes == 0);
  Reg::MaskReg all = Reg::CreateMask<int32_t>();
  Reg::RegTensor<int32_t> carry;
  Reg::Duplicate(carry, 0);
#pragma unroll
  for (uint16_t i = 0; i < kScanSize / lanes; ++i) {
    Reg::RegTensor<int32_t> degree, exclusive;
    Reg::LoadAlign(degree, degrees + i * lanes);
    auto sum = degree;
    PrefixStep<1>(sum, all);
    PrefixStep<2>(sum, all);
    PrefixStep<4>(sum, all);
    PrefixStep<8>(sum, all);
    PrefixStep<16>(sum, all);
    PrefixStep<32>(sum, all);
    Reg::Add(sum, sum, carry, all);
    Reg::Sub(exclusive, sum, degree, all);
    Reg::StoreAlign(out + i * lanes, exclusive, all);
    Reg::Duplicate<int32_t, Reg::HighLowPart::HIGHEST>(carry, sum, all);
  }
  auto first = Reg::CreateMask<int32_t, Reg::MaskPattern::VL1>();
  Reg::StoreAlign(total, carry, first);
}

__aicore__ inline int32_t VectorPrefix(
    LocalTensor<int32_t> a, LocalTensor<int32_t> b, LocalTensor<int32_t>,
    LocalTensor<int32_t> out, uint32_t, uint32_t) {
  RegisterPrefix((__ubuf__ int32_t*)a[kScanPad].GetPhyAddr(),
                 (__ubuf__ int32_t*)out.GetPhyAddr(), (__ubuf__ int32_t*)b.GetPhyAddr());
  Fence<HardEvent::V_S>();
  return b.GetValue(0);
}
#else
// Inclusive scan with zero padding on the left. Small shifts need Gather
// because Add requires 32-byte aligned operands. For larger shifts, alternate
// buffers so a repeat never overwrites a later repeat's input.
__aicore__ inline int32_t VectorPrefix(
    LocalTensor<int32_t> a, LocalTensor<int32_t> b, LocalTensor<int32_t> offsets,
    LocalTensor<int32_t> out, uint32_t rows, uint32_t count) {
  Duplicate(a, 0, kScanPad);
  Duplicate(b, 0, kScanPad);
  CreateVecIndex(offsets, 0, kScanSize);
  Muls(offsets, offsets, 4, kScanSize);
  auto index = offsets.ReinterpretCast<uint32_t>();
  for (uint32_t d = 1; d < kDmaBytes / sizeof(int32_t); d *= 2) {
    Gather(out, a, index, (kScanPad - d) * sizeof(int32_t), kScanSize);
    Add(a[kScanPad], a[kScanPad], out, kScanSize);
  }
  for (uint32_t d = kDmaBytes / sizeof(int32_t); d < kScanSize; d *= 2) {
    Add(b[kScanPad], a[kScanPad], a[kScanPad - d], kScanSize);
    auto tmp = a;
    a = b;
    b = tmp;
  }
  // Shift the inclusive result by one, including the final CSR sentinel.
  Gather(out, a, index, (kScanPad - 1) * sizeof(int32_t), count);
  Fence<HardEvent::V_S>();
  return a.GetValue(kScanPad + rows - 1);
}
#endif

// Return false to let ScanRows handle larger inputs, wide sums and invalid IDs.
template <typename T>
__aicore__ inline bool GatherScan(
    TPipe& pipe, LocalTensor<T> tile, GM_ADDR indptr, GM_ADDR selected,
    GM_ADDR output, GM_ADDR totals, Slice slice, uint64_t src_rows, uint64_t size) {
  constexpr bool kWide = sizeof(T) == sizeof(int64_t);
  constexpr uint32_t kIdWords = kScanSize * sizeof(T) / sizeof(int32_t);
  const uint64_t length = slice.end - slice.begin;
  if (src_rows == 0 || src_rows > kScanCacheRows ||
      length < 64 || length > kScanSize)
    return false;
  const uint32_t count = static_cast<uint32_t>(length);
  const uint32_t rows = count - (slice.end == size);
  const uint32_t table = static_cast<uint32_t>(src_rows + 1);
  TBuf<TPosition::VECCALC> cache_buf, scan_buf;
  pipe.InitBuffer(cache_buf, (table < kScanSize ? kScanSize : table) * sizeof(T));
  pipe.InitBuffer(scan_buf, 2 * (kScanPad + kScanSize) * sizeof(int32_t));
  auto cache = cache_buf.Get<T>();
  auto a = scan_buf.Get<int32_t>();
  auto b = a[kScanPad + kScanSize];
  auto degrees = a[kScanPad];
  auto start = b[kScanPad];
  // int32 reuses the input IDs in place. For int64, keep the original IDs
  // until the narrowed IDs have been checked against both 32-bit words.
  LocalTensor<int32_t> words = tile.template ReinterpretCast<int32_t>();
  auto ids = words[kWide ? kIdWords : 0];
  auto offsets = ids[kScanSize];
  auto valid = offsets[kScanSize].ReinterpretCast<uint8_t>();

  Load(cache, Global<T>(indptr), table);
  Duplicate(words, 0, kIdWords);
  Duplicate(degrees, 0, kScanSize);
  Fence<HardEvent::V_MTE2>();
  Load(tile, Global<T>(selected)[slice.begin], rows);
  WaitForVectorInput();
  if constexpr (kWide) Cast(ids, tile, RoundMode::CAST_NONE, kScanSize);
  // Clamp before gathering to prevent speculative out-of-bounds reads.
  Maxs(offsets, ids, 0, kScanSize);
  Mins(offsets, offsets, static_cast<int32_t>(src_rows - 1), kScanSize);
  if constexpr (kWide) {
    auto checked = tile[3 * kScanSize];
    Cast(checked, offsets, RoundMode::CAST_NONE, kScanSize);
    Compare(valid, checked.template ReinterpretCast<int32_t>(), words,
            CMPMODE::EQ, kIdWords);
    // A valid CSR starts at zero and is monotone. Its final pointer bounds
    // all entries, so a Gather can read just the low word of each int64.
    Fence<HardEvent::MTE2_S>();
    const int64_t edges = cache.GetValue(table - 1);
    if (edges < 0 || edges > INT32_MAX) {
      Fence<HardEvent::V_S>();
      return false;
    }
  } else {
    Compare(valid, offsets, ids, CMPMODE::EQ, kIdWords);
  }
  Muls(offsets, offsets, static_cast<int32_t>(sizeof(T)), kScanSize);
  auto index = offsets.ReinterpretCast<uint32_t>();
  auto low = cache.template ReinterpretCast<int32_t>();
  Gather(start, low, index, 0, rows);
  Gather(degrees, low, index, sizeof(T), rows);
  Sub(degrees, degrees, start, rows);

  // Bound every intermediate sum even when the same row occurs 256 times.
  // The degree mask follows the ID mask, one bit per compared int32 word.
  Maxs(start, degrees, 0, kScanSize);
  Mins(start, start, INT32_MAX / static_cast<int32_t>(kScanSize), kScanSize);
  Compare(valid[kIdWords / 8], start, degrees, CMPMODE::EQ, kScanSize);
  Fence<HardEvent::V_S>();
  auto bits = valid.ReinterpretCast<uint64_t>();
  for (uint32_t i = 0; i < (kIdWords + kScanSize) / 64; ++i)
    if (bits.GetValue(i) != UINT64_MAX) return false;

  const int32_t sum = VectorPrefix(a, b, offsets, ids, rows, count);
  if constexpr (kWide) Cast(tile, ids, RoundMode::CAST_NONE, count);
  Fence<HardEvent::V_MTE3>();
  Store(Global<T>(output)[slice.begin], tile, count);
  Fence<HardEvent::MTE3_S>();
  auto total = tile.template ReinterpretCast<int64_t>();
  total.SetValue(0, sum);
  Fence<HardEvent::S_MTE3>();
  Store(Global<int64_t>(totals)[GetBlockIdx() * kCsrOffsetStride], total, 1);
  return true;
}

// Search [lo, hi) for the first selected row with prefix[row + 1] > edge.
// This skips empty rows that share the same end offset.
template <typename T>
__aicore__ inline uint64_t FindRow(const __gm__ T* prefix, uint64_t lo,
                                   uint64_t hi, uint64_t edge) {
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    if (static_cast<uint64_t>(prefix[mid + 1]) <= edge)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// Stage a contiguous GM-to-GM copy through UB, waiting for the previous
// store to finish before the next load overwrites the tile.
template <typename T>
__aicore__ inline void CopyTile(LocalTensor<T> tile, GlobalTensor<T> src,
                                GlobalTensor<T> dst, uint32_t n) {
  Fence<HardEvent::MTE3_MTE2>();
  Load(tile, src, n);
  Fence<HardEvent::MTE2_MTE3>();
  Store(dst, tile, n);
}

template <typename T>
struct EdgeArrays {
  const __gm__ T* indptr;
  const __gm__ T* rows;
  const __gm__ T* prefix;
  GlobalTensor<T> indices;
  GlobalTensor<T> data;
  GlobalTensor<T> out_indices;
  GlobalTensor<T> out_data;
};

// Copy a half-open range of output edges that may start or end mid-row.
// Use the offset within each selected row to locate its source edges and
// use their original positions as IDs when data is absent.
template <typename T>
__aicore__ inline void CopySpan(LocalTensor<T> tile, EdgeArrays<T>& a, Slice slice,
                                uint64_t num_rows, bool has_data) {
  if (slice.begin == slice.end) return;
  uint64_t edge = slice.begin;
  uint64_t row = FindRow(a.prefix, 0, num_rows, edge);
  while (edge < slice.end) {
    const uint64_t row_end = a.prefix[row + 1];
    uint64_t src = static_cast<uint64_t>(a.indptr[a.rows[row]]) + (edge - a.prefix[row]);
    const uint64_t stop = row_end < slice.end ? row_end : slice.end;
    while (edge < stop) {
      const uint32_t n = TileSize(stop - edge);
      CopyTile(tile, a.indices[src], a.out_indices[edge], n);
      if (has_data) {
        CopyTile(tile, a.data[src], a.out_data[edge], n);
      } else {
        TileMath<T>::Range(tile, static_cast<T>(src), n);
        Store(a.out_data[edge], tile, n);
      }
      edge += n;
      src += n;
    }
    ++row;
    if (edge < slice.end && static_cast<uint64_t>(a.prefix[row + 1]) == edge)
      row = FindRow(a.prefix, row + 1, num_rows, edge);
  }
}

// Split the output by edge position so multiple AIVs can share a long row.
// For many rows, distribute aligned strips round-robin and split the tail.
template <typename T>
__aicore__ inline void CopyEdges(LocalTensor<T> tile, EdgeArrays<T>& a,
                                 uint64_t num_rows, uint64_t nnz, bool has_data) {
  const uint64_t cores = GetBlockNum();
  if (num_rows <= cores || cores == 1) {
    CopySpan(tile, a, CoreSlice<T>(nnz), num_rows, has_data);
    return;
  }
  // Copying many tiny rows costs more per edge than copying one long row.
  // Interleave strips so a cluster of tiny rows is spread across the AIVs.
  constexpr uint64_t kRounds = 8;
  constexpr uint64_t kAlign = kDmaBytes / sizeof(T);
  uint64_t strip = TileSize(nnz / cores / kRounds) / kAlign * kAlign;
  if (strip == 0) strip = kAlign;
  const uint64_t wave = strip * cores;
  const uint64_t tail = nnz - nnz % wave;
  for (uint64_t pos = GetBlockIdx() * strip; pos < tail; pos += wave)
    CopySpan(tile, a, {pos, pos + strip}, num_rows, has_data);
  const Slice rest = CoreSlice<T>(nnz - tail);
  CopySpan(tile, a, {tail + rest.begin, tail + rest.end}, num_rows, has_data);
}

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
// SIMT handles scattered reads directly in GM. Each lane owns different
// output positions, even if two selected rows refer to the same input row.
template <typename T>
struct CopyDistance {
  using type = uint64_t;
};

// With int32 row offsets, even the last unused increment fits in uint32.
template <>
struct CopyDistance<int32_t> {
  using type = uint32_t;
};

template <typename T, uint32_t Width>
__simt_vf__ __aicore__ inline void CopyRowsSimt(
    const __gm__ T* indptr, const __gm__ T* indices, const __gm__ T* data,
    const __gm__ T* rows, const __gm__ T* prefix, __gm__ T* out_idx,
    __gm__ T* out_data, uint32_t count, uint32_t has_data,
    uint32_t core, uint32_t cores) {
  const uint32_t thread = Simt::GetThreadIdx();
  const uint32_t lane = thread % Width;
  const uint32_t groups = Simt::GetThreadNum() / Width;
  // Pass the outer AIV coordinates explicitly across the SIMT VF boundary.
  const uint32_t stride = cores * groups;
  for (uint32_t r = core * groups + thread / Width;
       r < count; r += stride) {
    const T begin = prefix[r];
    const T length = prefix[r + 1] - begin;
    const T src = indptr[rows[r]];
    // Use unsigned distances so the final increment cannot overflow signed T.
    using Distance = typename CopyDistance<T>::type;
    for (Distance j = lane; j < static_cast<Distance>(length); j += Width) {
      out_idx[begin + j] = indices[src + j];
      out_data[begin + j] = has_data ? data[src + j] : static_cast<T>(src + j);
    }
  }
}

template <typename T, uint32_t Width, uint32_t Threads>
__aicore__ inline void LaunchCopy(
    const __gm__ T* indptr, GM_ADDR indices, GM_ADDR data, const __gm__ T* rows,
    GM_ADDR prefix, GM_ADDR out_idx, GM_ADDR out_data, uint64_t count, bool has_data) {
  static_assert(Threads % Width == 0);
  Simt::VF_CALL<CopyRowsSimt<T, Width>>(
      Simt::Dim3(Threads), indptr, reinterpret_cast<const __gm__ T*>(indices),
      reinterpret_cast<const __gm__ T*>(data), rows, reinterpret_cast<const __gm__ T*>(prefix),
      reinterpret_cast<__gm__ T*>(out_idx), reinterpret_cast<__gm__ T*>(out_data),
      static_cast<uint32_t>(count), static_cast<uint32_t>(has_data),
      static_cast<uint32_t>(GetBlockIdx()), static_cast<uint32_t>(GetBlockNum()));
}

#endif

// Run one phase. work_size counts row pointers
// for Shift, Scan and AddOffsets, and output edges for Copy and Range.
template <typename T>
__aicore__ inline void Run(GM_ADDR indptr, GM_ADDR indices, GM_ADDR data, GM_ADDR rows,
                           GM_ADDR out_ptr, GM_ADDR out_idx, GM_ADDR out_data,
                           GM_ADDR block_offsets, uint64_t num_rows, uint64_t work_size,
                           int64_t base, CsrSlicePhase phase, bool has_data) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, kTileElements * sizeof(T));
  auto tile = buffer.Get<T>();
  const Slice slice = CoreSlice<T>(work_size);
  auto src_ptr = reinterpret_cast<const __gm__ T*>(indptr);
  auto selected = reinterpret_cast<const __gm__ T*>(rows);
  switch (phase) {
    case CsrSlicePhase::Shift:
      ShiftPointers(tile, Global<T>(indptr), Global<T>(out_ptr), slice, static_cast<T>(-base));
      break;
    case CsrSlicePhase::Scan:
      if (GatherScan(pipe, tile, indptr, rows, out_ptr, block_offsets, slice,
                     num_rows, work_size)) break;
      ScanRows(tile, src_ptr, selected, Global<T>(out_ptr), Global<int64_t>(block_offsets),
               slice, num_rows, work_size);
      break;
    case CsrSlicePhase::AddOffsets: {
      auto offsets = reinterpret_cast<const __gm__ int64_t*>(block_offsets);
      const T delta = static_cast<T>(offsets[GetBlockIdx() * kCsrOffsetStride]);
      if (delta != 0) ShiftPointers(tile, Global<T>(out_ptr), Global<T>(out_ptr), slice, delta);
      break;
    }
    case CsrSlicePhase::Copy: {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
      // Keep the edge-balanced DMA path for few rows or long average rows.
      if (num_rows >= GetBlockNum() && num_rows <= INT32_MAX &&
          work_size <= num_rows * 128) {
        // Short rows use a smaller group to avoid leaving most lanes idle.
        if (work_size <= num_rows * 16) {
          LaunchCopy<T, 8, 512>(src_ptr, indices, data, selected, out_ptr, out_idx, out_data,
                                num_rows, has_data);
        } else {
          LaunchCopy<T, 32, 1024>(src_ptr, indices, data, selected, out_ptr, out_idx, out_data,
                                  num_rows, has_data);
        }
        break;
      }
#endif
      EdgeArrays<T> arrays{src_ptr, selected, reinterpret_cast<const __gm__ T*>(out_ptr),
                           Global<T>(indices), Global<T>(data), Global<T>(out_idx),
                           Global<T>(out_data)};
      CopyEdges(tile, arrays, num_rows, work_size, has_data);
      break;
    }
    case CsrSlicePhase::Range:
      WriteRange(tile, Global<T>(out_data), slice, static_cast<T>(base));
      break;
  }
}

}  // namespace

// Dispatch one AIV phase by CSR index width. Each launch runs one
// phase, so pointers unused by that phase may be null.
extern "C" __global__ __aicore__ void csr_slice_rows(
    GM_ADDR indptr, GM_ADDR indices, GM_ADDR data, GM_ADDR rows, GM_ADDR out_ptr,
    GM_ADDR out_idx, GM_ADDR out_data, GM_ADDR block_offsets, uint64_t num_rows,
    uint64_t work_size, int64_t base, uint32_t id_bytes, uint32_t phase, uint32_t has_data) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (id_bytes == sizeof(int32_t))
    Run<int32_t>(indptr, indices, data, rows, out_ptr, out_idx, out_data, block_offsets,
                 num_rows, work_size, base, static_cast<CsrSlicePhase>(phase), has_data);
  else
    Run<int64_t>(indptr, indices, data, rows, out_ptr, out_idx, out_data, block_offsets,
                 num_rows, work_size, base, static_cast<CsrSlicePhase>(phase), has_data);
}
