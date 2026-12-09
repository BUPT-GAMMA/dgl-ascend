#include "csr_kernel_utils.h"

using namespace AscendC;
using namespace csr_kernel;

namespace {
// A2 duplicates int32 lanes. For an int64 row ID, the high word stays zero
// and the vector mask selects its low word.
template <typename T>
__aicore__ inline void FillRow(LocalTensor<T> rows, uint32_t start,
                               uint32_t count, uint32_t row) {
  constexpr uint32_t words = sizeof(T) / 4;
  constexpr uint32_t lanes = 64 / words;
  const uint64_t full = words == 1 ? ~uint64_t(0) : 0x5555555555555555ULL;
  auto out = rows.template ReinterpretCast<int32_t>();
  while (count) {
    const uint32_t lane = start % lanes;
    uint32_t repeats = 1, take = count < lanes - lane ? count : lanes - lane;
    uint64_t mask[1] = {full};
    if (!lane && count >= lanes) {
      repeats = count / lanes;
      take = repeats * lanes;
    } else {
      mask[0] &= (~uint64_t(0) >> (64 - take * words)) << (lane * words);
    }
    Duplicate(out[(start - lane) * words], static_cast<int32_t>(row), mask, repeats, 1, 8);
    start += take;
    count -= take;
  }
}

template <typename T>
__aicore__ inline void Permute(LocalTensor<T> rows, LocalTensor<T> cols,
    LocalTensor<T> ids, GlobalTensor<T> out_row, GlobalTensor<T> out_col,
    LocalTensor<T> staged_row, LocalTensor<T> staged_col, LocalTensor<uint32_t> offsets,
    uint32_t n) {
  constexpr uint32_t words = sizeof(T) / 4, align = 32 / sizeof(T);
  const T first = ids.GetValue(0), last = ids.GetValue(n - 1);
  const bool reverse = first > last;
  const T low = reverse ? last : first;
  bool contiguous = static_cast<uint64_t>(reverse ? first - last : last - first) == n - 1;
  // Check the whole permutation before coalescing stores. Endpoint checks
  // alone would silently misorder a tile with two interior IDs exchanged.
  if (contiguous && sizeof(T) == 4 && n >= 32) {
    auto seq = offsets.template ReinterpretCast<int32_t>();
    auto equal = staged_row.template ReinterpretCast<uint8_t>();
    const uint32_t padded = (n + 63) / 64 * 64;
    const auto start = static_cast<int32_t>(first);
    CreateVecIndex(seq, reverse ? -start : start, padded);
    if (reverse) {
      PipeBarrier<PIPE_V>();
      Muls(seq, seq, int32_t(-1), padded);
    }
    PipeBarrier<PIPE_V>();
    Compare(equal, ids.template ReinterpretCast<int32_t>(), seq, CMPMODE::EQ, padded);
    SyncPipe<HardEvent::V_S>();
    auto mask = equal.template ReinterpretCast<uint64_t>();
    for (uint32_t i = 0; i < n; i += 64) {
      const uint32_t valid = n - i < 64 ? n - i : 64;
      if ((~mask.GetValue(i / 64)) & (~uint64_t(0) >> (64 - valid))) contiguous = false;
    }
  } else if (contiguous) {
    for (uint32_t i = 1; i + 1 < n; ++i) {
      if (ids.GetValue(i) != (reverse ? first - i : first + i)) {
        contiguous = false;
        break;
      }
    }
  }
  if (contiguous && !reverse) {
    Store(out_row, first, rows, n);
    Store(out_col, first, cols, n);
    return;
  }
  if (contiguous) {
    auto seq = offsets.template ReinterpretCast<int32_t>();
    CreateVecIndex(seq, -static_cast<int32_t>((n - 1) * words), n * words);
    PipeBarrier<PIPE_V>();
    Muls(seq, seq, int32_t(-4), n * words);
    if constexpr (words == 2) {
      // Reverse ID order while retaining the low/high order within an ID.
      PipeBarrier<PIPE_V>();
      uint64_t odd[1] = {0xaaaaaaaaaaaaaaaaULL};
      Adds(seq, seq, int32_t(8), odd, (n * 2 + 63) / 64, UnaryRepeatParams{});
    }
    PipeBarrier<PIPE_V>();
    Gather(staged_row.template ReinterpretCast<int32_t>(),
           rows.template ReinterpretCast<int32_t>(), offsets, 0, n * words);
    Gather(staged_col.template ReinterpretCast<int32_t>(),
           cols.template ReinterpretCast<int32_t>(), offsets, 0, n * words);
    SyncPipe<HardEvent::V_MTE3>();
    Store(out_row, low, staged_row, n);
    Store(out_col, low, staged_col, n);
    return;
  }
  // One aligned UB slot per edge permits exact-length writes to arbitrary
  // destinations, including adjacent destinations owned by different cores.
  if constexpr (sizeof(T) == 4) {
    Brcb(staged_row, rows, (n + 7) / 8, BrcbRepeatParams{1, 8});
    Brcb(staged_col, cols, (n + 7) / 8, BrcbRepeatParams{1, 8});
    SyncPipe<HardEvent::V_MTE3>();
  } else {
    // Each 32-byte store slot receives the low and high words of one ID.
    auto seq = staged_row.template ReinterpretCast<int32_t>();
    auto lanes = offsets.template ReinterpretCast<int32_t>();
    const uint32_t groups = (n + 7) / 8;
    CreateVecIndex(seq, int32_t(0), groups * 8);
    PipeBarrier<PIPE_V>();
    Muls(seq, seq, int32_t(8), groups * 8);
    PipeBarrier<PIPE_V>();
    Brcb(lanes, seq, groups, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();
    uint64_t odd[1] = {0xaaaaaaaaaaaaaaaaULL};
    Adds(lanes, lanes, int32_t(4), odd, groups, UnaryRepeatParams{});
    PipeBarrier<PIPE_V>();
    Gather(staged_row.template ReinterpretCast<int32_t>(),
           rows.template ReinterpretCast<int32_t>(), offsets, 0, n * 8);
    Gather(staged_col.template ReinterpretCast<int32_t>(),
           cols.template ReinterpretCast<int32_t>(), offsets, 0, n * 8);
    SyncPipe<HardEvent::V_MTE3>();
  }
  for (uint32_t i = 0; i < n; ++i) {
    const T dst = ids.GetValue(i);
    Store(out_row, dst, staged_row[i * align], 1);
    Store(out_col, dst, staged_col[i * align], 1);
  }
}

template <typename T, bool Ordered>
__aicore__ inline void Convert(GM_ADDR ptr, GM_ADDR indices, GM_ADDR order,
    GM_ADDR row_out, GM_ADDR col_out, uint32_t num_rows, uint64_t nnz) {
  constexpr uint32_t kTile = Ordered ? 1024 : 2048;
  TPipe pipe;
  TBuf<TPosition::VECCALC> pointer_buf, row_buf, col_buf, id_buf, dst_r, dst_c, offset_buf;
  auto rows = Buffer<T>(pipe, row_buf, kTile);
  RowCursor<T> cursor(ptr, num_rows, Buffer<T>(pipe, pointer_buf, 264));
  auto out_row = Global<T>(row_out);
  LocalTensor<T> cols, ids, staged_row, staged_col;
  LocalTensor<uint32_t> offsets;
  if constexpr (Ordered) {
    cols = Buffer<T>(pipe, col_buf, kTile);
    ids = Buffer<T>(pipe, id_buf, kTile);
    staged_row = Buffer<T>(pipe, dst_r, kTile * 32 / sizeof(T));
    staged_col = Buffer<T>(pipe, dst_c, kTile * 32 / sizeof(T));
    offsets = Buffer<uint32_t>(pipe, offset_buf, kTile * (sizeof(T) == 8 ? 8 : 1));
  }
  const uint64_t chunk = ((nnz + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
  uint64_t begin = GetBlockIdx() * chunk;
  uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  bool by_row = num_rows >= GetBlockNum() && nnz <= uint64_t(num_rows) * 128;
  if constexpr (Ordered) {
    // Coalesced output makes row traversal the main cost. For scattered writes
    // balance edges instead. These samples affect scheduling only: Permute
    // checks the entire tile before accepting a contiguous destination.
    by_row = by_row && num_rows > 256 && nnz >= kTile;
    if (by_row) {
      const auto ids = Global<T>(order);
      const uint64_t first = ids.GetValue(0), mid = ids.GetValue(nnz / 2);
      const uint64_t last = ids.GetValue(nnz - 1);
      by_row = (!first && mid == nnz / 2 && last == nnz - 1) ||
               (!last && mid == nnz - 1 - nnz / 2 && first == nnz - 1);
    }
  }
  if (by_row) {
    const uint64_t step = (uint64_t(num_rows) + GetBlockNum() - 1) / GetBlockNum();
    const uint64_t first = GetBlockIdx() * step;
    if (first >= num_rows) return;
    const auto pointers = Global<T>(ptr);
    begin = pointers.GetValue(first);
    end = pointers.GetValue(first + step < num_rows ? first + step : num_rows);
    if (begin < end) cursor.Start(first);
  } else if (begin < end && num_rows <= 256) {
    cursor.Start(0);
  }
  if (begin >= end) return;
  if constexpr (sizeof(T) == 8) {
    const uint32_t used = end - begin < kTile ? end - begin : kTile;
    Duplicate(rows.template ReinterpretCast<int32_t>(), int32_t(0), used * 2);
    PipeBarrier<PIPE_V>();
  }
  for (uint64_t base = begin; base < end; base += kTile) {
    const uint32_t n = end - base < kTile ? end - base : kTile;
    if constexpr (Ordered) {
      Load(cols, Global<T>(indices), base, n);
      Load(ids, Global<T>(order), base, n);
    }
    for (uint32_t i = 0; i < n;) {
      const uint64_t row = cursor.Seek(base + i);
      const uint32_t stop = cursor.end - base < n ? cursor.end - base : n;
      FillRow(rows, i, stop - i, row);
      i = stop;
    }
    if constexpr (Ordered) {
      PipeBarrier<PIPE_ALL>();
      Permute(rows, cols, ids, out_row, Global<T>(col_out), staged_row, staged_col, offsets, n);
      PipeBarrier<PIPE_ALL>();
    } else {
      SyncPipe<HardEvent::V_MTE3>();
      Store(out_row, base, rows, n);
      SyncPipe<HardEvent::MTE3_V>();
    }
  }
}
}  // namespace

#define CSR_TO_COO_ENTRY(NAME, TYPE, ORDERED)                                   \
extern "C" __global__ __aicore__ void NAME(GM_ADDR ptr, GM_ADDR idx, GM_ADDR ids, \
    GM_ADDR rows, GM_ADDR cols, uint32_t num_rows, uint64_t nnz) {               \
  Convert<TYPE, ORDERED>(ptr, idx, ids, rows, cols, num_rows, nnz);              \
}
CSR_TO_COO_ENTRY(csr_to_coo_int32, int32_t, false)
CSR_TO_COO_ENTRY(csr_to_coo_int64, int64_t, false)
CSR_TO_COO_ENTRY(csr_to_coo_order_int32, int32_t, true)
CSR_TO_COO_ENTRY(csr_to_coo_order_int64, int64_t, true)
#undef CSR_TO_COO_ENTRY
