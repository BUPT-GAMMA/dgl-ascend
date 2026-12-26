#include "kernel_operator.h"
#include "csr_get_row_nnz_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kDmaBytes = kCsrNnzDmaBytes;
constexpr uint32_t kTile = 512;
constexpr uint32_t kPad = kDmaBytes / sizeof(int32_t);

// Wait for the producing pipeline on this AIV before the consumer accesses UB.
template <HardEvent event>
__aicore__ inline void Fence() {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  constexpr event_t id = EVENT_ID0;
#else
  auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
#endif
  SetFlag<event>(id);
  WaitFlag<event>(id);
}

// Wrap a GM address so tensor offsets are measured in elements of T.
template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR ptr) {
  GlobalTensor<T> tensor;
  tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
  return tensor;
}

// Load count elements from GM into UB, allowing a partial final DMA block.
template <typename T>
__aicore__ inline void Load(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
  DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
  DataCopyPad(dst, src, copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
}

// Write only the valid elements of the UB tile to the output in GM.
template <typename T>
__aicore__ inline void Store(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count) {
  DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
  DataCopyPad(dst, src, copy);
}

struct Span {
  uint64_t begin;
  uint64_t end;
};

// Return this AIV's half-open query range. Count a partial final DMA block
// as one unit so each 32-byte output block has a single writer.
template <typename T>
__aicore__ inline Span CoreSpan(uint64_t n, uint64_t cores = GetBlockNum()) {
  constexpr uint32_t align = kDmaBytes / sizeof(T);
  const uint64_t units = n / align + (n % align != 0);
  const uint64_t core = GetBlockIdx();
  const uint64_t share = units / cores, rest = units % cores;
  const uint64_t begin = core * share + (core < rest ? core : rest);
  const uint64_t end = begin + share + (core < rest);
  return {begin * align, end == units ? n : end * align};
}

// Limit this batch to the remaining queries that fit in one UB tile.
__aicore__ inline uint32_t Count(uint64_t remaining, uint32_t tile = kTile) {
  return remaining < tile ? static_cast<uint32_t>(remaining) : tile;
}

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
// Each AIV holds one indptr copy and four query tiles (128 KiB + 32 B).
__aicore__ inline void CachedDegrees(
    GM_ADDR ptr, GM_ADDR row_ids, GM_ADDR result, uint32_t rows, Span span) {
  constexpr uint32_t tile = 4096;
  constexpr int32_t width = sizeof(int32_t);
  const int32_t limit = static_cast<int32_t>(rows);
  constexpr uint32_t table = kCsrNnzCachedRows + kPad;
  constexpr uint32_t base = table * width;
  constexpr uint32_t stride = tile * width;
  static_assert(base % kDmaBytes == 0 && stride % kDmaBytes == 0);
  static_assert(base + 4 * stride <= 192 * 1024);
  LocalTensor<int32_t> cache(TPosition::VECCALC, 0, table);
  LocalTensor<int32_t> query(TPosition::VECCALC, base, tile);
  LocalTensor<int32_t> next(TPosition::VECCALC, base + stride, tile);
  LocalTensor<int32_t> start(TPosition::VECCALC, base + 2 * stride, tile);
  LocalTensor<int32_t> out(TPosition::VECCALC, base + 3 * stride, tile);
  auto ids = Global<int32_t>(row_ids);
  auto dst = Global<int32_t>(result);

  Load(cache, Global<int32_t>(ptr), rows + 1);
  for (uint64_t pos = span.begin; pos < span.end;) {
    const bool first = pos == span.begin;
    const uint32_t count = Count(span.end - pos, tile);
    if (!first) Fence<HardEvent::V_MTE2>();
    Load(query, ids[pos], count);
    // On 910B2 an MTE2_V event alone could leave Gather reading stale
    // indptr entries. Drain both loads once, then reuse the resident table.
    if (first) {
      PipeBarrier<PIPE_ALL>();
    } else {
      Fence<HardEvent::MTE2_V>();
    }

    // Clamp before scaling so even INT_MIN and INT_MAX are safe. Invalid
    // queries use [0, 0] or [rows, rows] and therefore have degree zero.
    Maxs(query, query, -1, count);
    Mins(query, query, limit, count);
    Muls(query, query, width, count);
    Adds(next, query, width, count);
    Maxs(query, query, 0, count);
    Mins(next, next, limit * width, count);
    Gather(start, cache, query.ReinterpretCast<uint32_t>(), 0, count);
    if (!first) Fence<HardEvent::MTE3_V>();
    Gather(out, cache, next.ReinterpretCast<uint32_t>(), 0, count);
    Sub(out, out, start, count);
    Fence<HardEvent::V_MTE3>();
    Store(dst[pos], out, count);
    pos += count;
  }
}
#else
// Cache the int32 indptr table once per AIV. Use byte offsets to gather
// indptr[row] and indptr[row + 1], then subtract to get each degree.
__aicore__ inline void CachedDegrees(
    GM_ADDR ptr, GM_ADDR row_ids, GM_ADDR result, uint32_t rows, Span span) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> cache_buf, query_buf, start_buf, out_buf;
  // Keep a full gather tile addressable even for a very short index table.
  const uint32_t cache_count = rows + 2 * kPad + 1;
  pipe.InitBuffer(cache_buf, (cache_count < kTile ? kTile : cache_count) * sizeof(int32_t));
  pipe.InitBuffer(query_buf, kTile * sizeof(int32_t));
  pipe.InitBuffer(start_buf, kTile * sizeof(int32_t));
  pipe.InitBuffer(out_buf, kTile * sizeof(int32_t));
  auto cache = cache_buf.Get<int32_t>();
  auto query = query_buf.Get<int32_t>();
  auto start = start_buf.Get<int32_t>();
  auto out = out_buf.Get<int32_t>();
  auto ids = Global<int32_t>(row_ids);
  auto dst = Global<int32_t>(result);

  Load(cache[kPad], Global<int32_t>(ptr), rows + 1);
  Fence<HardEvent::MTE2_S>();
  // Clamp invalid queries to virtual rows -1 or rows. Repeating the end
  // pointers gives each virtual row degree zero without an out-of-range load.
  cache.SetValue(kPad - 1, cache.GetValue(kPad));
  cache.SetValue(kPad + rows + 1, cache.GetValue(kPad + rows));
  Fence<HardEvent::S_V>();

  for (uint64_t pos = span.begin; pos < span.end;) {
    const uint32_t count = Count(span.end - pos);
    Fence<HardEvent::V_MTE2>();
    Load(query, ids[pos], count);
    Fence<HardEvent::MTE2_V>();
    Maxs(query, query, -1, count);
    Mins(query, query, static_cast<int32_t>(rows), count);
    Adds(query, query, static_cast<int32_t>(kPad), count);
    Muls(query, query, static_cast<int32_t>(sizeof(int32_t)), count);
    auto offsets = query.ReinterpretCast<uint32_t>();
    Gather(start, cache, offsets, 0, count);
    Fence<HardEvent::MTE3_V>();
    Gather(out, cache, offsets, sizeof(int32_t), count);
    Sub(out, out, start, count);
    Fence<HardEvent::V_MTE3>();
    Store(dst[pos], out, count);
    pos += count;
  }
}
#endif

// Read indptr directly from GM for large tables or int64 IDs. Stage
// queries and results in UB, returning zero for invalid row IDs.
template <typename T, bool check_ids = false>
__aicore__ inline void IndexedDegrees(
    GM_ADDR ptr, GM_ADDR row_ids, GM_ADDR result, uint64_t rows, Span span) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  LocalTensor<T> query(TPosition::VECCALC, 0, kTile);
  LocalTensor<T> out(TPosition::VECCALC, kTile * sizeof(T), kTile);
#else
  TPipe pipe;
  TBuf<TPosition::VECCALC> query_buf, out_buf;
  pipe.InitBuffer(query_buf, kTile * sizeof(T));
  pipe.InitBuffer(out_buf, kTile * sizeof(T));
  auto query = query_buf.Get<T>();
  auto out = out_buf.Get<T>();
#endif
  auto indptr = reinterpret_cast<const __gm__ T*>(ptr);
  auto ids = Global<T>(row_ids);
  auto dst = Global<T>(result);
  uint32_t invalid = 0;
  for (uint64_t pos = span.begin; pos < span.end;) {
    const uint32_t count = Count(span.end - pos);
    Fence<HardEvent::S_MTE2>();
    Load(query, ids[pos], count);
    Fence<HardEvent::MTE2_S>();
    if constexpr (!check_ids) Fence<HardEvent::MTE3_S>();
    for (uint32_t i = 0; i < count; ++i) {
      const T id = query.GetValue(i);
      const uint64_t row = static_cast<uint64_t>(id);
      if constexpr (check_ids) {
        if (row >= rows) invalid |= id < 0 ? 1U : 2U;
      } else {
        out.SetValue(i, row < rows ? indptr[row + 1] - indptr[row] : 0);
      }
    }
    if constexpr (!check_ids) {
      Fence<HardEvent::S_MTE3>();
      Store(dst[pos], out, count);
    }
    pos += count;
  }
  if constexpr (check_ids) {
    // One independent DMA block per core. Only the first word is read.
    auto status = out.template ReinterpretCast<uint32_t>();
    status.SetValue(0, invalid);
    Fence<HardEvent::S_MTE3>();
    Store(Global<uint32_t>(result)[GetBlockIdx() * kPad], status, 1);
  }
}

}  // namespace

// Public out_degrees rejects invalid IDs. Other NNZ callers need zero degrees.
extern "C" __global__ __aicore__ void check_degree_ids(
    GM_ADDR ids, GM_ADDR status, uint64_t rows, uint64_t n, uint32_t id_bytes) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  InitSocState();
#endif
  if (id_bytes == sizeof(int32_t))
    IndexedDegrees<int32_t, true>(nullptr, ids, status, rows, CoreSpan<int32_t>(n));
  else
    IndexedDegrees<int64_t, true>(nullptr, ids, status, rows, CoreSpan<int64_t>(n));
}

// Return one degree per query in input order, including repeated rows.
// Use the cached path only for int32 tables up to kCsrNnzCachedRows rows.
extern "C" __global__ __aicore__ void csr_get_row_nnz(
    GM_ADDR indptr, GM_ADDR rows, GM_ADDR out, uint64_t num_rows,
    uint64_t num_queries, uint32_t id_bytes) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  InitSocState();
#endif
  if (id_bytes == sizeof(int32_t)) {
    uint64_t cores = GetBlockNum();
    const Span span = CoreSpan<int32_t>(num_queries, cores);
    if (num_rows <= kCsrNnzCachedRows)
      CachedDegrees(indptr, rows, out, static_cast<uint32_t>(num_rows), span);
    else
      IndexedDegrees<int32_t>(indptr, rows, out, num_rows, span);
  } else {
    IndexedDegrees<int64_t>(indptr, rows, out, num_rows, CoreSpan<int64_t>(num_queries));
  }
}
