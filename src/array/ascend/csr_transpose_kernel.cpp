#include "csr_kernel_utils.h"
using namespace AscendC;
using namespace csr_kernel;

namespace {
constexpr uint32_t kTile = 1024;
constexpr uint32_t kBatch = 64;
// 计算每个核负责的边数
__aicore__ inline uint64_t EdgeChunk(uint64_t nnz) {
  // Identical partitioning for count and scatter; 32-byte alignment for int64.
  return ((nnz + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
}

template <typename IdT, typename CountT>
__aicore__ inline void Count(GM_ADDR indices, GM_ADDR counts, uint64_t nnz,
                            uint64_t first, uint32_t cols) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> hist_buf, in_buf;
  const uint32_t stride = (cols + 7) / 8 * 8;
  auto hist = Buffer<CountT>(pipe, hist_buf, stride);
  auto input = Buffer<IdT>(pipe, in_buf, kTile);
  auto idx = Global<IdT>(indices);
  auto out = Global<CountT>(counts);
  Duplicate<int32_t>(hist.template ReinterpretCast<int32_t>(), 0,
                     stride * sizeof(CountT) / 4);
  PipeBarrier<PIPE_ALL>();
  const uint64_t chunk = EdgeChunk(nnz);
  const uint64_t begin = chunk * GetBlockIdx();
  const uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  for (uint64_t base = begin; base < end; base += kTile) {
    const uint32_t n = end - base < kTile ? end - base : kTile;
    SyncPipe<HardEvent::S_MTE2>();
    Load(input, idx, base, n);
    SyncPipe<HardEvent::MTE2_S>();
    // 遍历当前tile的列号
    for (uint32_t i = 0; i < n; ++i) {
      // 取得这条边对应的原矩阵列号
      const uint64_t col = static_cast<uint64_t>(input.GetValue(i));
      // 只统计属于当前band的列号
      if (col >= first && col - first < cols) {
        // 将全局列号转换为band内部下标
        const uint32_t c = col - first;
        // 对应列的计数加1
        hist.SetValue(c, hist.GetValue(c) + 1);
      }
    }
  }
  SyncPipe<HardEvent::S_MTE3>();
  Store(out, GetBlockIdx() * stride, hist, stride);
  SyncPipe<HardEvent::MTE3_S>();
}

// Reduce independent column tiles in parallel. Each tile publishes its column
// counts and total before the prefix launch consumes them on the same stream.
constexpr uint32_t kPrefixColumns = 512;
template <typename CountT>
__aicore__ inline void AddCounts(LocalTensor<CountT> sum, LocalTensor<CountT> input,
                                uint32_t count) {
  if constexpr (sizeof(CountT) == 4) {
    Add(sum, sum, input, count);
  } else {
    for (uint32_t i = 0; i < count; ++i)
      sum.SetValue(i, sum.GetValue(i) + input.GetValue(i));
  }
}

template <typename CountT>
__aicore__ inline void ReduceColumns(GM_ADDR counts, GM_ADDR carry,
                                     uint32_t blocks, uint64_t first, uint32_t cols) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> sums_buf, input_buf, tile_buf;
  auto sums = Buffer<CountT>(pipe, sums_buf, kPrefixColumns);
  auto input = Buffer<CountT>(pipe, input_buf, kPrefixColumns);
  auto tile = Buffer<CountT>(pipe, tile_buf, 8);
  auto matrix = Global<CountT>(counts);
  auto state = Global<CountT>(carry);
  const uint32_t start = GetBlockIdx() * kPrefixColumns;
  const uint32_t n = cols - start < kPrefixColumns ? cols - start : kPrefixColumns;
  const uint32_t stride = (cols + 7) / 8 * 8;
  Load(sums, matrix, start, n);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t b = 1; b < blocks; ++b) {
    Load(input, matrix, b * stride + start, n);
    PipeBarrier<PIPE_ALL>();
    AddCounts(sums, input, n);
    PipeBarrier<PIPE_ALL>();
  }
  CountT initial = 0;
  if (!start && first) {
    Load(tile, state, 0, 1);
    PipeBarrier<PIPE_ALL>();
    initial = tile.GetValue(0);
  }
  CountT total = initial;
  for (uint32_t i = 0; i < n; ++i) total += sums.GetValue(i);
  tile.SetValue(0, total);
  tile.SetValue(1, initial);
  PipeBarrier<PIPE_ALL>();
  Store(matrix, blocks * stride + start, sums, n);
  Store(state, (GetBlockIdx() + 1) * 8, tile, 2);
  PipeBarrier<PIPE_ALL>();
}

template <typename IdT, typename CountT>
__aicore__ inline void Prefix(GM_ADDR counts, GM_ADDR offsets, GM_ADDR outptr,
                             GM_ADDR carry, uint32_t blocks, uint64_t first,
                             uint32_t cols) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> sum_buf, tmp_buf, ptr_buf, tile_buf;
  const bool tiled = GetBlockNum() > 1;
  const uint32_t block = GetBlockIdx(), start = block * kPrefixColumns;
  const uint32_t n = tiled && cols - start > kPrefixColumns ? kPrefixColumns : cols - start;
  const uint32_t stride = (cols + 7) / 8 * 8;
  const uint32_t local_stride = (n + 7) / 8 * 8;
  auto sums = Buffer<CountT>(pipe, sum_buf, local_stride);
  auto tmp = Buffer<CountT>(pipe, tmp_buf, local_stride);
  auto ptr = Buffer<IdT>(pipe, ptr_buf, kTile + 8);
  auto tiles = Buffer<CountT>(pipe, tile_buf, GetBlockNum() * 8);
  auto matrix = Global<CountT>(counts);
  auto starts = Global<CountT>(offsets);
  auto state = Global<CountT>(carry);
  auto out = Global<IdT>(outptr);
  CountT position = 0;
  if (tiled) {
    Load(tiles, state, 8, (block + 1) * 8);
    Load(sums, matrix, blocks * stride + start, n);
    PipeBarrier<PIPE_ALL>();
    position = block ? 0 : tiles.GetValue(1);
    for (uint32_t b = 0; b < block; ++b) position += tiles.GetValue(b * 8);
  } else {
    Load(sums, matrix, 0, n);
    if (first) Load(tiles, state, 0, 1);
    PipeBarrier<PIPE_ALL>();
    if (first) position = tiles.GetValue(0);
    for (uint32_t b = 1; b < blocks; ++b) {
      Load(tmp, matrix, b * stride, n);
      PipeBarrier<PIPE_ALL>();
      AddCounts(sums, tmp, n);
      PipeBarrier<PIPE_ALL>();
    }
  }
  uint32_t staged = 0;
  uint64_t out_base = first + start;
  for (uint32_t i = 0; i < n; ++i) {
    const CountT count = sums.GetValue(i);
    sums.SetValue(i, position);
    ptr.SetValue(staged++, position);
    position += count;
    if (staged == kTile) {
      PipeBarrier<PIPE_ALL>();
      Store(out, out_base, ptr, staged);
      PipeBarrier<PIPE_ALL>();
      out_base += staged;
      staged = 0;
    }
  }
  const bool last = block + 1 == GetBlockNum();
  if (last) { ptr.SetValue(staged++, position); tiles.SetValue(0, position); }
  PipeBarrier<PIPE_ALL>();
  if (staged) Store(out, out_base, ptr, staged);
  if (last) Store(state, 0, tiles, 1);
  // Assign disjoint destinations in source-core order to keep the transpose stable.
  for (uint32_t b = 0; b < blocks; ++b) {
    Store(starts, b * stride + start, sums, n);
    if (b + 1 == blocks) break;
    Load(tmp, matrix, b * stride + start, n);
    PipeBarrier<PIPE_ALL>();
    AddCounts(sums, tmp, n);
    PipeBarrier<PIPE_ALL>();
  }
  PipeBarrier<PIPE_ALL>();
}

template <typename IdT, typename CountT>
__aicore__ inline void WriteEdges(LocalTensor<CountT> dest, LocalTensor<IdT> rows,
    LocalTensor<IdT> ids, GM_ADDR outidx, GM_ADDR outdata, uint32_t n) {
  constexpr uint32_t align = 32 / sizeof(IdT);
  const CountT first = dest.GetValue(0);
  uint32_t run = 1;
  while (run < n && dest.GetValue(run) == first + run) ++run;
  if (run == n) {
    // Compact in place. Packed destinations precede the unread aligned slots.
    for (uint32_t i = 1; i < n; ++i) {
      rows.SetValue(i, rows.GetValue(i * align));
      ids.SetValue(i, ids.GetValue(i * align));
    }
    SyncPipe<HardEvent::S_MTE3>();
    Store(Global<IdT>(outidx), first, rows, n);
    Store(Global<IdT>(outdata), first, ids, n);
  } else {
    SyncPipe<HardEvent::S_MTE3>();
    for (uint32_t i = 0; i < n; ++i) {
      const auto target = dest.GetValue(i);
      Store(Global<IdT>(outidx), target, rows[i * align], 1);
      Store(Global<IdT>(outdata), target, ids[i * align], 1);
    }
  }
  SyncPipe<HardEvent::MTE3_S>();
}

// Each core owns a slice of CSR edges. The prefix stage assigns disjoint
// ranges per output row, so stable order requires no atomics in this pass.
template <typename IdT, typename CountT>
__aicore__ inline void Scatter(GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR offsets,
    GM_ADDR outidx, GM_ADDR outdata, uint64_t rows, uint64_t nnz, uint64_t first,
    uint32_t cols, bool has_data) {
  TPipe pipe;
  constexpr uint32_t align = 32 / sizeof(IdT);
  const uint32_t stride = (cols + 7) / 8 * 8;
  const uint64_t chunk = EdgeChunk(nnz), begin = GetBlockIdx() * chunk;
  const uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  if (begin >= end) return;
  TBuf<TPosition::VECCALC> pos_buf, ptr_buf, col_buf, eid_buf, dst_buf, row_buf, value_buf;
  auto pos = Buffer<CountT>(pipe, pos_buf, stride);
  RowCursor<IdT> cursor(ptr, rows, Buffer<IdT>(pipe, ptr_buf, 264));
  auto columns = Buffer<IdT>(pipe, col_buf, kTile);
  auto eids = Buffer<IdT>(pipe, eid_buf, kTile);
  auto dest = Buffer<CountT>(pipe, dst_buf, kBatch);
  auto out_rows = Buffer<IdT>(pipe, row_buf, kBatch * align);
  auto out_ids = Buffer<IdT>(pipe, value_buf, kBatch * align);
  Load(pos, Global<CountT>(offsets), GetBlockIdx() * stride, stride);
  SyncPipe<HardEvent::MTE2_S>();

  if (!begin || rows <= 256) cursor.Start(0);
  uint32_t pending = 0;
  for (uint64_t base = begin; base < end; base += kTile) {
    const uint32_t n = end - base < kTile ? end - base : kTile;
    SyncPipe<HardEvent::S_MTE2>();
    Load(columns, Global<IdT>(idx), base, n);
    if (has_data) Load(eids, Global<IdT>(data), base, n);
    SyncPipe<HardEvent::MTE2_S>();
    for (uint32_t i = 0; i < n; ++i) {
      const uint64_t col = columns.GetValue(i);
      if (col < first || col - first >= cols) continue;
      const CountT target = pos.GetValue(col - first);
      pos.SetValue(col - first, target + 1);
      dest.SetValue(pending, target);
      out_rows.SetValue(pending * align, static_cast<IdT>(cursor.Seek(base + i)));
      out_ids.SetValue(pending * align, has_data ? eids.GetValue(i) : static_cast<IdT>(base + i));
      if (++pending == kBatch) {
        WriteEdges(dest, out_rows, out_ids, outidx, outdata, pending);
        pending = 0;
      }
    }
  }
  if (pending) WriteEdges(dest, out_rows, out_ids, outidx, outdata, pending);
}

template <typename IdT>
__aicore__ inline void Zero(GM_ADDR outptr, uint64_t size) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  auto staging = Buffer<IdT>(pipe, buf, kTile);
  Duplicate<int32_t>(staging.template ReinterpretCast<int32_t>(), 0,
                     kTile * sizeof(IdT) / 4);
  PipeBarrier<PIPE_ALL>();
  auto out = Global<IdT>(outptr);
  const uint64_t chunk = ((size + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
  const uint64_t begin = GetBlockIdx() * chunk;
  const uint64_t end = begin + chunk < size ? begin + chunk : size;
  for (uint64_t base = begin; base < end; base += kTile) {
    const uint32_t n = end - base < kTile ? end - base : kTile;
    Store(out, base, staging, n);
  }
  PipeBarrier<PIPE_ALL>();
}
}  // namespace

#define TRANSPOSE_KERNELS(SUFFIX, ID_T, COUNT_T)                               \
extern "C" __global__ __aicore__ void csr_transpose_count_##SUFFIX(            \
    GM_ADDR idx, GM_ADDR counts, uint64_t nnz, uint64_t first, uint32_t cols) { \
  Count<ID_T, COUNT_T>(idx, counts, nnz, first, cols);                         \
}                                                                              \
extern "C" __global__ __aicore__ void csr_transpose_prefix_##SUFFIX(           \
    GM_ADDR counts, GM_ADDR offsets, GM_ADDR outptr, GM_ADDR carry,            \
    uint32_t blocks, uint64_t first, uint32_t cols) {                          \
  Prefix<ID_T, COUNT_T>(counts, offsets, outptr, carry, blocks, first, cols);  \
}                                                                              \
extern "C" __global__ __aicore__ void csr_transpose_reduce_##SUFFIX( \
    GM_ADDR counts, GM_ADDR carry, uint32_t blocks, uint64_t first, uint32_t cols) { \
  ReduceColumns<COUNT_T>(counts, carry, blocks, first, cols); \
} \
extern "C" __global__ __aicore__ void csr_transpose_scatter_##SUFFIX(          \
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR offsets, GM_ADDR outidx,   \
    GM_ADDR outdata, uint64_t rows, uint64_t nnz, uint64_t first,              \
    uint32_t cols, uint32_t has_data) {                                        \
  Scatter<ID_T, COUNT_T>(ptr, idx, data, offsets, outidx, outdata, rows, nnz,  \
                         first, cols, has_data);                              \
}                                                                              \
extern "C" __global__ __aicore__ void csr_transpose_zero_##SUFFIX(             \
    GM_ADDR outptr, uint64_t size) { Zero<ID_T>(outptr, size); }
TRANSPOSE_KERNELS(int32, int32_t, int32_t)
TRANSPOSE_KERNELS(int64, int64_t, int32_t)
TRANSPOSE_KERNELS(int64_wide, int64_t, int64_t)
#undef TRANSPOSE_KERNELS
