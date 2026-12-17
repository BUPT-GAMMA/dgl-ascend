#include "csr_kernel_utils.h"
using namespace AscendC;
using namespace csr_kernel;

namespace {
constexpr uint32_t kTile = 1024;
constexpr uint32_t kBatch = 64;
// 给输入边划分连续区间，不足一块的补齐
__aicore__ inline uint64_t EdgeChunk(uint64_t nnz) {
  // Identical partitioning for count and scatter; 32-byte alignment for int64.
  return ((nnz + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
}

template <typename IdT, typename CountT>
__aicore__ inline void Count(
    GM_ADDR indices,  // 原CSR列号数组
    GM_ADDR counts,   // GM中所有核的计数数组
    uint64_t nnz,     // 原矩阵总边数
    uint64_t first,   // 当前band的起始列号
    uint32_t cols) {  // 当前band包含的列数
  TPipe pipe;
  TBuf<TPosition::VECCALC> hist_buf, in_buf;
  const uint32_t stride = (cols + 7) / 8 * 8;
  // hist是当前核独立拥有的列计数数组。
  auto hist = Buffer<CountT>(pipe, hist_buf, stride);
  // 每次从GM读取最多1024个输入列号
  auto input = Buffer<IdT>(pipe, in_buf, kTile);
  auto idx = Global<IdT>(indices);
  auto out = Global<CountT>(counts);
  // 将本核的整个直方图清零
  Duplicate<int32_t>(hist.template ReinterpretCast<int32_t>(), 0,
                     stride * sizeof(CountT) / 4);
  PipeBarrier<PIPE_ALL>();
  // 确定当前核负责的CSR边区间
  const uint64_t chunk = EdgeChunk(nnz);
  const uint64_t begin = chunk * GetBlockIdx();
  const uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  for (uint64_t base = begin; base < end; base += kTile) {
    // 本轮需要读取的列号数量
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

// 把每个核分别统计的多少条边计数相加
constexpr uint32_t kPrefixColumns = 512;
template <typename CountT>
__aicore__ inline void AddCounts(LocalTensor<CountT> sum, LocalTensor<CountT> input,
                                uint32_t count) {
  // int32计数直接进行向量加法
  if constexpr (sizeof(CountT) == 4) {
    Add(sum, sum, input, count);
  } else {
  // int64计数采用标量逐项相加
    for (uint32_t i = 0; i < count; ++i)
      sum.SetValue(i, sum.GetValue(i) + input.GetValue(i));
  }
}
// 将band分块计算，避免工作分给一个Prefix核
template <typename CountT>
__aicore__ inline void ReduceColumns(
    GM_ADDR counts,   // GM中的所有局部计数
    GM_ADDR carry,    // 列块统计与跨band前缀状态
    uint32_t blocks,  // Count阶段的核数
    uint64_t first,   // 当前band的起始列
    uint32_t cols) {  // 当前band的列数
  TPipe pipe;
  TBuf<TPosition::VECCALC> sums_buf, input_buf, tile_buf;
  auto sums = Buffer<CountT>(pipe, sums_buf, kPrefixColumns);
  auto input = Buffer<CountT>(pipe, input_buf, kPrefixColumns);
  auto tile = Buffer<CountT>(pipe, tile_buf, 8);
  auto matrix = Global<CountT>(counts);
  auto state = Global<CountT>(carry);
  const uint32_t start = GetBlockIdx() * kPrefixColumns;
  // 最后一个列块可能不足512列。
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
  // 如果当前是本band的第一个列块，
  // 并且不是整个矩阵的第一个band，
  // 就读取上一个band结束时的累计边数。
  if (!start && first) {
    Load(tile, state, 0, 1);
    PipeBarrier<PIPE_ALL>();
    initial = tile.GetValue(0);
  }
  // 计算当前列块中的总边数。
  // 第一个列块还要包含之前band的累计边数。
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
__aicore__ inline void Prefix(
    GM_ADDR counts,   // 每核计数及汇总计数
    GM_ADDR offsets,  // 输出：每核的写入起点
    GM_ADDR outptr,   // 输出：转置后的行指针
    GM_ADDR carry,    // 跨band累计值和列块统计
    uint32_t blocks,  // Count阶段的核数
    uint64_t first,   // 当前band的起始列
    uint32_t cols) {  // 当前band的列数
  TPipe pipe;
  TBuf<TPosition::VECCALC> sum_buf, tmp_buf, ptr_buf, tile_buf;
  // 是否启动了多个Prefix核
  const bool tiled = GetBlockNum() > 1;
  const uint32_t block = GetBlockIdx(), start = block * kPrefixColumns;
  // 多核Prefix时，每个核最多处理512列。
  // 单核Prefix时，由该核处理整个band。
  const uint32_t n = tiled && cols - start > kPrefixColumns ? kPrefixColumns : cols - start;
  const uint32_t stride = (cols + 7) / 8 * 8;
  // 当前Prefix核内部的列块长度，向上补齐。
  const uint32_t local_stride = (n + 7) / 8 * 8;
  // 当前列块的总计数
  auto sums = Buffer<CountT>(pipe, sum_buf, local_stride);
  auto tmp = Buffer<CountT>(pipe, tmp_buf, local_stride);
  // 暂存即将写出的行指针。
  auto ptr = Buffer<IdT>(pipe, ptr_buf, kTile + 8);
  // 缓存carry中的列块统计。
  auto tiles = Buffer<CountT>(pipe, tile_buf, GetBlockNum() * 8);
  auto matrix = Global<CountT>(counts);
  auto starts = Global<CountT>(offsets);
  auto state = Global<CountT>(carry);
  auto out = Global<IdT>(outptr);
  // 当前列块开始时，之前已经累计的边数。
  CountT position = 0;
  if (tiled) {
    // 多核Prefix模式。
    // 此时Host已经启动过ReduceColumns。

    // 读取当前列块及之前列块的统计信息。
    // 跳过carry中用于跨band状态的第0个槽。
    Load(tiles, state, 8, (block + 1) * 8);
    // 直接读取ReduceColumns汇总后的列计数。
    Load(sums, matrix, blocks * stride + start, n);
    PipeBarrier<PIPE_ALL>();
    position = block ? 0 : tiles.GetValue(1);
    // 计算当前列块之前已经存在多少条边。
    for (uint32_t b = 0; b < block; ++b) position += tiles.GetValue(b * 8);
  } else {
    // 单核Prefix模式。
    // 此时没有提前执行ReduceColumns，
    // 因此Prefix自己负责汇总计数。
    Load(sums, matrix, 0, n);
    if (first) Load(tiles, state, 0, 1);
    PipeBarrier<PIPE_ALL>();
    if (first) position = tiles.GetValue(0);
    // 将所有Count核的计数相加。
    for (uint32_t b = 1; b < blocks; ++b) {
      Load(tmp, matrix, b * stride, n);
      PipeBarrier<PIPE_ALL>();
      AddCounts(sums, tmp, n);
      PipeBarrier<PIPE_ALL>();
    }
  }
  // 生成转置后的行指针
  // 当前暂存了多少个行指针
  uint32_t staged = 0;
  // 当前即将写入的全局行指针位置
  uint64_t out_base = first + start;
  // 遍历当前Prefix核负责的所有列
  for (uint32_t i = 0; i < n; ++i) {
    // 当前列包含多少条边
    const CountT count = sums.GetValue(i);
    // 将sums中的原计数覆盖为前缀位置。
    // 这部分数据后面用于生成每核offsets。计算每个Scatter核的写入起点
    sums.SetValue(i, position);
    // 将当前行的起始边位置存入行指针暂存区。用于输出完整的CSR行指针
    ptr.SetValue(staged++, position);
    position += count;
    // 如果暂存区已经积累1024个行指针，
    // 就进行一次连续写回。
    if (staged == kTile) {
      PipeBarrier<PIPE_ALL>();
      Store(out, out_base, ptr, staged);
      PipeBarrier<PIPE_ALL>();
      out_base += staged;
      staged = 0;
    }
  }
  // 判断是否为当前band的最后一个Prefix核
  const bool last = block + 1 == GetBlockNum();
  // CSR行指针需要比行数多一个元素。
  // 因此最后一个核额外写入结束指针。
  if (last) { ptr.SetValue(staged++, position); tiles.SetValue(0, position); }
  PipeBarrier<PIPE_ALL>();
  // 写出不足1024个的剩余行指针。
  if (staged) Store(out, out_base, ptr, staged);
  // 最后一个Prefix核更新跨band状态。
  if (last) Store(state, 0, tiles, 1);
  // 按照Count核的编号顺序，
  // 依次为每个核安排输出起点
  for (uint32_t b = 0; b < blocks; ++b) {
    // 当前sums就是第b个核应该使用的起始位置。
    // 将它写入GM中第b个核的offsets区域。
    Store(starts, b * stride + start, sums, n);
    if (b + 1 == blocks) break;
    // 读取当前Count核原来统计的边数
    Load(tmp, matrix, b * stride + start, n);
    PipeBarrier<PIPE_ALL>();
    // 下一个核的起点 = 当前核的起点 + 当前核拥有的边数
    AddCounts(sums, tmp, n);
    PipeBarrier<PIPE_ALL>();
  }
  PipeBarrier<PIPE_ALL>();
}

template <typename IdT, typename CountT>
__aicore__ inline void WriteEdges(

    LocalTensor<CountT> dest, // 每条边的目标位置
    LocalTensor<IdT> rows,    // 原行号，即转置后的列号
    LocalTensor<IdT> ids,     // 边编号

    GM_ADDR outidx,          // 最终列号输出
    GM_ADDR outdata,         // 最终边编号输出

    uint32_t n) {            // 当前batch有效边数
  constexpr uint32_t align = 32 / sizeof(IdT);
  const CountT first = dest.GetValue(0);
  // 从第一个元素开始，
  // 检查目标位置是否全部连续递增。
  uint32_t run = 1;
  while (run < n && dest.GetValue(run) == first + run) ++run;
  if (run == n) {
    // 连续递增
    for (uint32_t i = 1; i < n; ++i) {
      rows.SetValue(i, rows.GetValue(i * align));
      ids.SetValue(i, ids.GetValue(i * align));
    }
    SyncPipe<HardEvent::S_MTE3>();
    Store(Global<IdT>(outidx), first, rows, n);
    Store(Global<IdT>(outdata), first, ids, n);
  } else {
  // 逐边离散写回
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
__aicore__ inline void Scatter(
    GM_ADDR ptr,      // 原CSR行指针
    GM_ADDR idx,      // 原CSR列号
    GM_ADDR data,     // 原CSR边编号
    GM_ADDR offsets,  // Prefix生成的每核写入起点

    GM_ADDR outidx,   // 转置后的列号输出
    GM_ADDR outdata,  // 转置后的边编号输出

    uint64_t rows,    // 原CSR行数
    uint64_t nnz,     // 总边数
    uint64_t first,   // 当前band的起始列
    uint32_t cols,    // 当前band的列数
    bool has_data) {  // 是否有显式边编号
  TPipe pipe;
  constexpr uint32_t align = 32 / sizeof(IdT);
  const uint32_t stride = (cols + 7) / 8 * 8;
  const uint64_t chunk = EdgeChunk(nnz), begin = GetBlockIdx() * chunk;
  const uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  if (begin >= end) return;
  TBuf<TPosition::VECCALC>
      pos_buf,    // 当前核的各列写入位置
      ptr_buf,    // 行指针缓存
      col_buf,    // 当前tile的原列号
      eid_buf,    // 当前tile的边编号
      dst_buf,    // 当前batch的目标位置
      row_buf,    // 当前batch的新列号暂存
      value_buf;  // 当前batch的边编号暂存
  // 每个列对应一个下一次写入的位置。
  auto pos = Buffer<CountT>(pipe, pos_buf, stride);
  // 根据原CSR位置查找原行号。
  RowCursor<IdT> cursor(ptr, rows, Buffer<IdT>(pipe, ptr_buf, 264));
  auto columns = Buffer<IdT>(pipe, col_buf, kTile);
  auto eids = Buffer<IdT>(pipe, eid_buf, kTile);
  auto dest = Buffer<CountT>(pipe, dst_buf, kBatch);
  auto out_rows = Buffer<IdT>(pipe, row_buf, kBatch * align);
  auto out_ids = Buffer<IdT>(pipe, value_buf, kBatch * align);
  // 从GM中读取当前核专属的offsets
  Load(pos, Global<CountT>(offsets), GetBlockIdx() * stride, stride);
  SyncPipe<HardEvent::MTE2_S>();

  if (!begin || rows <= 256) cursor.Start(0);
  // 当前已经收集了多少条待写回的边。
  uint32_t pending = 0;
  for (uint64_t base = begin; base < end; base += kTile) {
    const uint32_t n = end - base < kTile ? end - base : kTile;
    SyncPipe<HardEvent::S_MTE2>();
    Load(columns, Global<IdT>(idx), base, n);
    if (has_data) Load(eids, Global<IdT>(data), base, n);
    SyncPipe<HardEvent::MTE2_S>();
    // 遍历当前tile中的每条输入边。
    for (uint32_t i = 0; i < n; ++i) {
       // 原列号就是转置后的新行号
      const uint64_t col = columns.GetValue(i);
      if (col < first || col - first >= cols) continue;
      // 读取当前核在该输出行中的下一个可用位置。
      const CountT target = pos.GetValue(col - first);
      // 更新该输出行的写入位置。
      // 下一条属于这一行的边写到下一个位置。
      pos.SetValue(col - first, target + 1);
      // 将最终写入位置存入batch缓冲区。
      dest.SetValue(pending, target);
      // 根据原边位置查找原行号。
      // 原行号就是转置后的新列号。
      // 直接写到32字节槽的起始位置。
      out_rows.SetValue(pending * align, static_cast<IdT>(cursor.Seek(base + i)));
      // 如果输入有显式边编号，则保留原编号。
      // 否则使用原CSR中的存储位置作为隐式边编号。
      out_ids.SetValue(pending * align, has_data ? eids.GetValue(i) : static_cast<IdT>(base + i));
      // 收集满64条有效边，执行一次批量写回。
      if (++pending == kBatch) {
        WriteEdges(dest, out_rows, out_ids, outidx, outdata, pending);
        pending = 0;
      }
    }
  }
  // 写回剩余边
  if (pending) WriteEdges(dest, out_rows, out_ids, outidx, outdata, pending);
}

// 没有边时清空行指针
template <typename IdT>
__aicore__ inline void Zero(GM_ADDR outptr, uint64_t size) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // 申请UB暂存空间
  auto staging = Buffer<IdT>(pipe, buf, kTile);
  // 将整个暂存区清零
  Duplicate<int32_t>(staging.template ReinterpretCast<int32_t>(), 0,
                     kTile * sizeof(IdT) / 4);
  PipeBarrier<PIPE_ALL>();
  auto out = Global<IdT>(outptr);
  // 将输出行指针数组平均分配给不同核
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
// 宏生成设备入口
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
