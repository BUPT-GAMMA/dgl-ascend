// 每核处理一段CSR边，离散边编号逐目标写回。
#include "kernel_operator.h"
namespace csr_kernel {
using namespace AscendC;
// 等待指定流水线事件，保证搬运与计算的先后顺序。
template <HardEvent event>
__aicore__ inline void SyncPipe() {
  SetFlag<event>(0);
  WaitFlag<event>(0);
}
// 按有效字节数把全局内存搬入 UB。
template <typename T>
__aicore__ inline void Load(LocalTensor<T> dst, GlobalTensor<T> src,
                            uint64_t offset, uint32_t count) {
  DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
  DataCopyPadExtParams<T> pad{false, 0, 0, 0};
  DataCopyPad(dst, src[offset], copy, pad);
}
// 按有效字节数把 UB 结果搬回全局内存。
template <typename T>
__aicore__ inline void Store(GlobalTensor<T> dst, uint64_t offset,
                             LocalTensor<T> src, uint32_t count) {
  DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
  DataCopyPad(dst[offset], src, copy);
}
// 把裸设备地址包装为全局张量视图。
template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR address) {
  GlobalTensor<T> tensor;
  tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
  return tensor;
}
// 从当前核的 UB 申请临时向量空间。
template <typename T>
__aicore__ inline LocalTensor<T> Buffer(TPipe& pipe, TBuf<TPosition::VECCALC>& buf,
                                        uint32_t count) {
  pipe.InitBuffer(buf, count * sizeof(T));
  return buf.Get<T>();
}
// 缓存一段行指针，用边位置定位 CSR 行。
template <typename T>
class RowCursor {
 public:
  // 建立行指针的全局视图，窗口在 Start 中载入。
  __aicore__ inline RowCursor(GM_ADDR ptr, uint64_t rows, LocalTensor<T> tile)
      : ptr_(Global<T>(ptr)), rows_(rows), tile_(tile) {}
  // 载入从指定行开始的行指针窗口。
  __aicore__ inline void Start(uint64_t row) {
    base_ = row_ = row;
    limit_ = rows_ - row < 256 ? rows_ : row + 256;
    SyncPipe<HardEvent::S_MTE2>();
    Load(tile_, ptr_, row, static_cast<uint32_t>(limit_ - row + 1));
    SyncPipe<HardEvent::MTE2_S>();
    end = tile_.GetValue(1);
  }
  // 先查缓存窗口，跨窗口时二分定位边所在行。
  __aicore__ inline uint64_t Seek(uint64_t edge) {
    if (edge < end) return row_;
    if (row_ + 1 < limit_) {
      ++row_;
      end = tile_.GetValue(row_ + 1 - base_);
      if (edge < end) return row_;
      if (static_cast<uint64_t>(tile_.GetValue(limit_ - base_)) > edge) {
        uint32_t lo = row_ - base_, hi = limit_ - base_ - 1;
        while (lo < hi) {
          const uint32_t mid = (lo + hi) / 2;
          if (static_cast<uint64_t>(tile_.GetValue(mid + 1)) <= edge) lo = mid + 1;
          else hi = mid;
        }
        row_ = base_ + lo;
        end = tile_.GetValue(lo + 1);
        return row_;
      }
    }
    uint64_t lo = limit_, hi = rows_;
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2;
      if (static_cast<uint64_t>(ptr_.GetValue(mid + 1)) <= edge) lo = mid + 1;
      else hi = mid;
    }
    Start(lo);
    return lo;
  }
  uint64_t end = 0;
 private:
  GlobalTensor<T> ptr_;
  uint64_t rows_;
  uint64_t base_ = 0;
  uint64_t limit_ = 0;
  uint64_t row_ = 0;
  LocalTensor<T> tile_;
};
}
using namespace AscendC;
using namespace csr_kernel;
namespace {
// 用向量重复指令把行号填满当前边区间。
template <typename T>
__aicore__ inline void FillRow(
    LocalTensor<T> rows,
    uint32_t start,
    uint32_t count,
    uint32_t row) {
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
// 先在 UB 整理对齐写回槽，再按任意 EID 逐目标写回。
template <typename T>
__aicore__ inline void Permute(LocalTensor<T> rows, LocalTensor<T> cols,
    LocalTensor<T> ids, GlobalTensor<T> out_row, GlobalTensor<T> out_col,
    LocalTensor<T> staged_row, LocalTensor<T> staged_col, LocalTensor<uint32_t> offsets,
    uint32_t n) {
  constexpr uint32_t align = 32 / sizeof(T);
  if constexpr (sizeof(T) == 4) {
    // 生成每条边在 32 字节写回槽中的偏移，再向量化复制行列值。
    auto positions = offsets.template ReinterpretCast<int32_t>();
    CreateVecIndex(positions, int32_t(0), n * 8);
    PipeBarrier<PIPE_V>();
    ShiftRight(positions, positions, int32_t(3), n * 8);
    PipeBarrier<PIPE_V>();
    Muls(positions, positions, int32_t(4), n * 8);
    PipeBarrier<PIPE_V>();
    Gather(staged_row, rows, offsets, 0, n * 8);
    Gather(staged_col, cols, offsets, 0, n * 8);
  } else {
    for (uint32_t i = 0; i < n; ++i) {
      staged_row.SetValue(i * align, rows.GetValue(i));
      staged_col.SetValue(i * align, cols.GetValue(i));
    }
  }
  PipeBarrier<PIPE_ALL>();
  // EID 可能离散，槽内数据已经就绪后逐目标搬出。
  for (uint32_t i = 0; i < n; ++i) {
    const T dst = ids.GetValue(i);
    Store(out_row, dst, staged_row[i * align], 1);
    Store(out_col, dst, staged_col[i * align], 1);
  }
}
// 按核分配边区间，展开 CSR 行号并按需重排。
template <typename T, bool Ordered>
__aicore__ inline void Convert(
    GM_ADDR ptr,
    GM_ADDR indices,
    GM_ADDR order,
    GM_ADDR row_out,
    GM_ADDR col_out,
    uint32_t num_rows,
    uint64_t nnz,
    uint32_t tile) {
  TPipe pipe;
  TBuf<TPosition::VECCALC>
      pointer_buf,
      row_buf,
      col_buf,
      id_buf,
      dst_r,
      dst_c,
      offset_buf;
  auto rows = Buffer<T>(pipe, row_buf, tile);
  RowCursor<T> cursor(ptr, num_rows, Buffer<T>(pipe, pointer_buf, 264));
  auto out_row = Global<T>(row_out);
  LocalTensor<T> cols, ids, staged_row, staged_col;
  LocalTensor<uint32_t> offsets;
  if constexpr (Ordered) {
    cols = Buffer<T>(pipe, col_buf, tile);
    ids = Buffer<T>(pipe, id_buf, tile);
    staged_row = Buffer<T>(pipe, dst_r, tile * 32 / sizeof(T));
    staged_col = Buffer<T>(pipe, dst_c, tile * 32 / sizeof(T));
    if constexpr (sizeof(T) == 4)
      offsets = Buffer<uint32_t>(pipe, offset_buf, tile * 8);
  }
  const uint64_t chunk = ((nnz + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
  uint64_t begin = GetBlockIdx() * chunk;
  uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  const bool by_row = !Ordered && num_rows >= GetBlockNum() &&
                      nnz <= uint64_t(num_rows) * 128;
  // 非重排路径可按行切核，减少跨核重复查找行指针。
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
    const uint32_t used = end - begin < tile ? end - begin : tile;
    Duplicate(rows.template ReinterpretCast<int32_t>(), int32_t(0), used * 2);
    PipeBarrier<PIPE_V>();
  }
  for (uint64_t base = begin; base < end; base += tile) {
    const uint32_t n = end - base < tile ? end - base : tile;
    // 先搬入边列号及 EID，再由行指针生成对应的行号。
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
}
#define CSR_TO_COO_ENTRY(NAME, TYPE, ORDERED)                                   \
extern "C" __global__ __aicore__ void NAME(GM_ADDR ptr, GM_ADDR idx, GM_ADDR ids, \
    GM_ADDR rows, GM_ADDR cols, uint32_t num_rows, uint64_t nnz, uint32_t tile) { \
  Convert<TYPE, ORDERED>(ptr, idx, ids, rows, cols, num_rows, nnz, tile);        \
}
CSR_TO_COO_ENTRY(csr_to_coo_int32, int32_t, false)
CSR_TO_COO_ENTRY(csr_to_coo_int64, int64_t, false)
CSR_TO_COO_ENTRY(csr_to_coo_order_int32, int32_t, true)
CSR_TO_COO_ENTRY(csr_to_coo_order_int64, int64_t, true)
#undef CSR_TO_COO_ENTRY
