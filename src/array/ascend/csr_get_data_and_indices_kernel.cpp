// 设备端统计并输出每个查询命中的全部边，包括平行边。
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
}
namespace csr_kernel {
constexpr uint32_t kRowHead = 128;
// 先检查查询范围，再加载目标行的首段列号。
template <typename T>
struct QueryRows {
  GlobalTensor<T> indptr, indices;
  LocalTensor<T> pointers;
  uint64_t num_rows, num_cols;
  bool cached;
  // 越界查询按空行处理；有效查询搬入首段列号。
  __aicore__ inline void LoadHead(
    T row,
    T col,
    uint64_t query,
    LocalTensor<T> head,
    LocalTensor<T> starts,
    LocalTensor<T> stops,
    uint32_t slot,
    uint64_t& error) {
    const bool valid_row = row >= 0 && static_cast<uint64_t>(row) < num_rows;
    const bool valid_col = col >= 0 && static_cast<uint64_t>(col) < num_cols;
    T start = 0, stop = 0;
    if (valid_row && valid_col) {
      start = cached ? pointers.GetValue(row) : indptr.GetValue(row);
      stop = cached ? pointers.GetValue(row + 1) : indptr.GetValue(row + 1);
    } else if (!error) {
      error = 2 * query + (valid_row ? 2 : 1);
    }
    starts.SetValue(slot, start);
    stops.SetValue(slot, stop);
    const uint64_t degree = stop - start;
    if (degree)
      Load(head, indices, start, degree < kRowHead ? degree : kRowHead);
  }
};
// 将 int32 或 int64 比较结果还原为有效位置掩码。
template <typename T>
__aicore__ inline uint64_t MaskWord(
    LocalTensor<uint64_t> low,
    LocalTensor<uint64_t> high,
    uint32_t slot,
    uint32_t count,
    uint32_t group) {
  constexpr uint32_t words = sizeof(T) / 4, span = 64 / words;
  if (group * span >= count) return 0;
  uint64_t bits = low.GetValue(slot);
  if constexpr (words == 2) bits &= (high.GetValue(slot) >> 1) & 0x5555555555555555ULL;
  const uint32_t valid = count - group * span;
  if (valid < span) bits &= (uint64_t(1) << (valid * words)) - 1;
  return bits;
}
// 对批量查询行的首段列号做向量比较。
template <typename T, uint32_t Batch>
class HeadMatches {
  static constexpr uint32_t words = sizeof(T) / 4;
  static constexpr uint32_t groups = kRowHead * words / 64;
  TBuf<TPosition::VECCALC> seeds_, masks_;
 public:
  // 申请批量比较所需的掩码缓冲区。
  __aicore__ inline void Init(TPipe* pipe) {
    pipe->InitBuffer(seeds_, Batch * 32 * words);
    pipe->InitBuffer(masks_, groups * Batch * 8 * words);
  }
  // 将每个查询列广播到行段并生成命中掩码。
  __aicore__ inline void CompareRows(LocalTensor<T> rows, LocalTensor<T> cols,
                                     uint32_t count, bool per_query) {
    auto seeds = seeds_.Get<int32_t>();
    if (per_query) {
      Brcb(seeds, cols.template ReinterpretCast<int32_t>(), (count * words + 7) / 8,
           BrcbRepeatParams{1, 8});
    } else {
      const T col = cols.GetValue(0);
      Duplicate(seeds, static_cast<int32_t>(col), words == 1 ? Batch * 8 : 8);
      if constexpr (words == 2)
        Duplicate(seeds[8], static_cast<int32_t>(static_cast<uint64_t>(col) >> 32), 8);
    }
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams repeat;
    repeat.src1BlkStride = 0;
    repeat.src0RepStride = kRowHead * words / 8;
    repeat.src1RepStride = words == 1 || per_query ? words : 0;
    auto data = rows.template ReinterpretCast<int32_t>();
    auto mask = masks_.Get<uint8_t>();
    for (uint32_t g = 0; g < groups; ++g) {
      Compare(
        mask[g * Batch * 8],
        data[g * 64],
        seeds,
        CMPMODE::EQ,
        uint64_t(64),
        static_cast<uint8_t>(count),
        repeat);
      if constexpr (words == 2)
        Compare(mask[(groups + g) * Batch * 8], data[g * 64], seeds[8], CMPMODE::EQ,
                uint64_t(64), static_cast<uint8_t>(count), repeat);
    }
  }
  // 读取一个查询在指定向量组中的有效命中位。
  __aicore__ inline uint64_t Get(uint32_t query, uint32_t g, uint32_t count) {
    auto mask = masks_.Get<uint64_t>();
    return MaskWord<T>(mask, mask[(words - 1) * groups * Batch], g * Batch + query, count, g);
  }
  // 找出首段中第一个命中位置。
  __aicore__ inline int32_t First(uint32_t query, uint32_t count) {
    auto mask = masks_.Get<uint64_t>();
    if constexpr (words == 1) {
      uint64_t bits = mask.GetValue(query);
      uint32_t begin = 0;
      if (!bits && count > 64) {
        begin = 64;
        bits = mask.GetValue(Batch + query);
      }
      if (bits) {
        const uint32_t pos = begin + GetSFFValue<1>(bits);
        if (pos < count) return pos;
      }
    } else {
      for (uint32_t g = 0; g * 32 < count; ++g) {
        const uint64_t bits = Get(query, g, count);
        if (bits) return g * 32 + GetSFFValue<1>(bits) / words;
      }
    }
    return -1;
  }
};
// 分段扫描长行的剩余列号。
template <typename IdT>
class TailMatches {
 public:
  static constexpr uint32_t kWords = sizeof(IdT) / 4;
  static constexpr uint32_t kMasks = 2 * kWords;
  static constexpr uint32_t kSpan = 64 / kWords;
  static constexpr uint32_t kScan = 4096 / kWords;
  // 申请长行分段扫描的比较缓冲区。
  __aicore__ inline void Init(TPipe* pipe) {
    pipe->InitBuffer(low_, kScan * kWords / 8);
    pipe->InitBuffer(high_, sizeof(IdT) == 8 ? kScan * kWords / 8 : 32);
  }
  // 搬入长行的一段列号并生成相等掩码。
  __aicore__ inline void Scan(
    LocalTensor<IdT> input,
    GlobalTensor<IdT> idx,
    uint64_t pos,
    IdT col,
    uint32_t take
    ) {
    SyncPipe<HardEvent::S_MTE2>();
    Load(input, idx, pos, take);
    SyncPipe<HardEvent::MTE2_V>();
    const uint32_t lanes = (take * kWords + 63) / 64 * 64;
    auto words = input.template ReinterpretCast<int32_t>();
    CompareScalar(low_.Get<uint8_t>(), words, static_cast<int32_t>(col),
                  CMPMODE::EQ, lanes);
    if constexpr (sizeof(IdT) == 8)
      CompareScalar(high_.Get<uint8_t>(), words,
                    static_cast<int32_t>(static_cast<uint64_t>(col) >> 32),
                    CMPMODE::EQ, lanes);
    SyncPipe<HardEvent::V_S>();
  }
  // 读取长行当前段的有效命中位。
  __aicore__ inline uint64_t Get(uint32_t word, uint32_t take) {
    return MaskWord<IdT>(low_.Get<uint64_t>(), high_.Get<uint64_t>(), word, take, word);
  }
 private:
  TBuf<TPosition::VECCALC> low_, high_;
};
}
using namespace AscendC;
using csr_kernel::SyncPipe;
namespace {
constexpr uint32_t kBatch = 64;
constexpr uint32_t kRow = csr_kernel::kRowHead;
constexpr uint32_t kOutput = 128;
constexpr uint32_t kPtrLimit = 12288;
using csr_kernel::Load;
using csr_kernel::Store;
// 按核数对齐分配查询区间。
__aicore__ inline uint64_t Chunk(uint64_t n) {
  return ((n + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
}
using csr_kernel::TailMatches;
template <typename IdT>
class CountMatches {
 public:
  static constexpr uint32_t kMasks = TailMatches<IdT>::kMasks;
  static constexpr uint32_t kRecord = 2 + kMasks;
  // 绑定 CSR 和查询地址，分配计数阶段的 UB 缓冲区。
  __aicore__ inline void Init(GM_ADDR ptr, GM_ADDR idx, GM_ADDR rows,
      GM_ADDR cols, GM_ADDR records, GM_ADDR stats, uint64_t m, uint64_t n,
      uint64_t queries, uint32_t rs, uint32_t cs, uint32_t sorted, TPipe* pipe) {
    ptr_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(ptr));
    idx_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(idx));
    rows_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(rows));
    cols_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(cols));
    records_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(records));
    stats_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(stats));
    m_ = m; n_ = n; queries_ = queries; rs_ = rs; cs_ = cs;
    chunk_ = Chunk(queries);
    begin_ = GetBlockIdx() * chunk_;
    end_ = begin_ + chunk_ < queries ? begin_ + chunk_ : queries;
    cached_ = m < kPtrLimit && chunk_ >= kBatch;
    pipe->InitBuffer(ptr_buf_, cached_ ? ((m + 8) / 8 * 8) * sizeof(IdT) : 32);
    pipe->InitBuffer(row_buf_, kBatch * kRow * sizeof(IdT));
    pipe->InitBuffer(rows_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(cols_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(start_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(end_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(record_buf_, kBatch * kRecord * 8);
    pipe->InitBuffer(stat_buf_, 32);
    masks_.Init(pipe);
    heads_.Init(pipe);
  }
  // 统计每个查询的全部命中数，并记录首段掩码。
  __aicore__ inline void Process() {
    uint64_t total = 0, error = 0;
    auto pointers = ptr_buf_.Get<IdT>();
    auto rows = rows_buf_.Get<IdT>(); auto cols = cols_buf_.Get<IdT>();
    auto starts = start_buf_.Get<IdT>(); auto stops = end_buf_.Get<IdT>();
    auto data = row_buf_.Get<IdT>(); auto rec = record_buf_.Get<uint64_t>();
    csr_kernel::QueryRows<IdT> matrix{ptr_, idx_, pointers, m_, n_, cached_};
    if (cached_ && begin_ < end_) {
      Load(pointers, ptr_, 0, static_cast<uint32_t>(m_ + 1));
      SyncPipe<HardEvent::MTE2_S>();
    }
    for (uint64_t base = begin_; base < end_; base += kBatch) {
      const uint32_t qn = end_ - base < kBatch ? end_ - base : kBatch;
      SyncPipe<HardEvent::S_MTE2>();
      Load(rows, rows_, rs_ ? base : 0, rs_ ? qn : 1);
      Load(cols, cols_, cs_ ? base : 0, cs_ ? qn : 1);
      SyncPipe<HardEvent::MTE2_S>();
      for (uint32_t i = 0; i < qn; ++i) {
        const IdT r = rows.GetValue(rs_ ? i : 0), c = cols.GetValue(cs_ ? i : 0);
        matrix.LoadHead(r, c, base + i, data[i * kRow], starts, stops, i, error);
      }
      // 一次向量比较覆盖每个查询行的首段，再逐段统计长行。
      SyncPipe<HardEvent::MTE2_V>();
      SyncPipe<HardEvent::S_V>();
      heads_.CompareRows(data, cols, qn, cs_);
      SyncPipe<HardEvent::V_S>();
      for (uint32_t i = 0; i < qn; ++i) {
        const uint64_t start = starts.GetValue(i), stop = stops.GetValue(i);
        const uint64_t degree = stop - start;
        const IdT col = cols.GetValue(cs_ ? i : 0);
        rec.SetValue(i * kRecord, start); rec.SetValue(i * kRecord + 1, stop);
        uint64_t matches = 0;
        const uint32_t take = degree < kRow ? degree : kRow;
        for (uint32_t w = 0; w < kMasks; ++w) {
          const uint64_t bits = heads_.Get(i, w, take);
          rec.SetValue(i * kRecord + 2 + w, bits);
          matches += GetBitCount<1>(bits);
        }
        for (uint64_t tile = start + take; tile < stop;) {
          const uint32_t count = stop - tile < TailMatches<IdT>::kScan ? stop - tile : TailMatches<IdT>::kScan;
          masks_.Scan(data, idx_, tile, col, count);
          for (uint32_t w = 0; w * TailMatches<IdT>::kSpan < count; ++w)
            matches += GetBitCount<1>(masks_.Get(w, count));
          tile += count;
        }
        if (!matches) rec.SetValue(i * kRecord + 1, start);
        total += matches;
      }
      SyncPipe<HardEvent::S_MTE3>();
      // 每个查询保存行边界和首段掩码，供第二阶段直接复用。
      Store(records_, base * kRecord, rec, qn * kRecord);
      SyncPipe<HardEvent::MTE3_S>();
    }
    auto state = stat_buf_.Get<uint64_t>();
    state.SetValue(0, total); state.SetValue(1, error);
    state.SetValue(2, 0); state.SetValue(3, 0);
    SyncPipe<HardEvent::S_MTE3>();
    Store(stats_, GetBlockIdx() * 4, state, 4);
    SyncPipe<HardEvent::MTE3_S>();
  }
 private:
  GlobalTensor<IdT> ptr_, idx_, rows_, cols_;
  GlobalTensor<uint64_t> records_, stats_;
  uint64_t m_, n_, queries_, chunk_, begin_, end_;
  uint32_t rs_, cs_;
  bool cached_;
  TailMatches<IdT> masks_;
  TBuf<TPosition::VECCALC> ptr_buf_, row_buf_, rows_buf_, cols_buf_, start_buf_, end_buf_, record_buf_, stat_buf_;
  csr_kernel::HeadMatches<IdT, kBatch> heads_;
};
template <typename IdT>
class EmitMatches {
 public:
  static constexpr uint32_t kWords = TailMatches<IdT>::kWords;
  static constexpr uint32_t kMasks = TailMatches<IdT>::kMasks;
  static constexpr uint32_t kRecord = 2 + kMasks;
  // 绑定输入及输出地址，分配写出阶段的 UB 缓冲区。
  __aicore__ inline void Init(GM_ADDR idx, GM_ADDR data, GM_ADDR rows,
      GM_ADDR cols, GM_ADDR records, GM_ADDR stats, GM_ADDR out_rows,
      GM_ADDR out_cols, GM_ADDR out_ids, uint64_t queries, uint32_t rs,
      uint32_t cs, uint32_t has_data, uint32_t sorted, TPipe* pipe) {
    idx_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(idx));
    data_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(data));
    rows_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(rows));
    cols_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(cols));
    records_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(records));
    stats_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(stats));
    out_rows_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(out_rows));
    out_cols_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(out_cols));
    out_ids_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(out_ids));
    queries_ = queries; rs_ = rs; cs_ = cs; has_data_ = has_data;
    pipe->InitBuffer(records_buf_, kBatch * kRecord * 8);
    pipe->InitBuffer(stats_buf_, 32);
    pipe->InitBuffer(rows_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(cols_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(tile_buf_, TailMatches<IdT>::kScan * sizeof(IdT));
    pipe->InitBuffer(pos_buf_, kOutput * sizeof(IdT));
    pipe->InitBuffer(out_row_buf_, kOutput * sizeof(IdT));
    pipe->InitBuffer(out_col_buf_, kOutput * sizeof(IdT));
    pipe->InitBuffer(out_id_buf_, kOutput * sizeof(IdT));
    pipe->InitBuffer(padded_buf_, kOutput * 32);
    pipe->InitBuffer(gather_buf_, kOutput * kWords * sizeof(uint32_t));
    masks_.Init(pipe);
  }
  // 根据前缀偏移，输出每条命中边的行、列和编号。
  __aicore__ inline void Process() {
    const uint64_t chunk = Chunk(queries_);
    const uint64_t begin = GetBlockIdx() * chunk;
    const uint64_t end = begin + chunk < queries_ ? begin + chunk : queries_;
    if (begin >= end) return;
    auto state = stats_buf_.Get<uint64_t>();
    Load(state, stats_, GetBlockIdx() * 4, 4);
    SyncPipe<HardEvent::MTE2_S>();
    cursor_ = state.GetValue(2);
    auto gather = gather_buf_.Get<uint32_t>();
    for (uint32_t i = 0; i < kOutput; ++i) {
      gather.SetValue(i * kWords, i * 32);
      if constexpr (kWords == 2) gather.SetValue(i * kWords + 1, i * 32 + 4);
    }
    auto rec = records_buf_.Get<uint64_t>();
    auto rows = rows_buf_.Get<IdT>(); auto cols = cols_buf_.Get<IdT>();
    for (uint64_t base = begin; base < end; base += kBatch) {
      const uint32_t qn = end - base < kBatch ? end - base : kBatch;
      SyncPipe<HardEvent::S_MTE2>();
      Load(rec, records_, base * kRecord, qn * kRecord);
      Load(rows, rows_, rs_ ? base : 0, rs_ ? qn : 1);
      Load(cols, cols_, cs_ ? base : 0, cs_ ? qn : 1);
      SyncPipe<HardEvent::MTE2_S>();
      for (uint32_t i = 0; i < qn; ++i) {
        const uint64_t start = rec.GetValue(i * kRecord), stop = rec.GetValue(i * kRecord + 1);
        if (start == stop) continue;
        const IdT row = rows.GetValue(rs_ ? i : 0), col = cols.GetValue(cs_ ? i : 0);
        for (uint32_t w = 0; w < kMasks; ++w)
          AppendBits(rec.GetValue(i * kRecord + 2 + w), w, start, row, col);
        for (uint64_t tile = start + kRow; tile < stop;) {
          const uint32_t take = stop - tile < TailMatches<IdT>::kScan ? stop - tile : TailMatches<IdT>::kScan;
          masks_.Scan(tile_buf_.Get<IdT>(), idx_, tile, col, take);
          for (uint32_t w = 0; w * TailMatches<IdT>::kSpan < take; ++w)
            AppendBits(masks_.Get(w, take), w, tile, row, col);
          tile += take;
        }
      }
    }
    if (pending_) Flush();
  }
 private:
  // 把命中位转换为当前行内的边位置。
  __aicore__ inline void AppendBits(
    uint64_t bits,
    uint32_t word,
    uint64_t base,
    IdT row,
    IdT col) {
    constexpr uint64_t full = kWords == 1 ? ~uint64_t(0) : 0x5555555555555555ULL;
    if (bits == full) {
      AppendSpan(base + word * TailMatches<IdT>::kSpan, TailMatches<IdT>::kSpan, row, col);
      return;
    }
    while (bits) {
      const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(bits));
      Append(base + word * TailMatches<IdT>::kSpan + bit / kWords, row, col);
      bits &= bits - 1;
    }
  }
  // 向量填充同一查询的行号或列号。
  __aicore__ inline void FillId(LocalTensor<IdT> output, IdT value, uint32_t n) {
    auto words = output.template ReinterpretCast<int32_t>();
    Duplicate<int32_t>(words, static_cast<int32_t>(value), n * kWords);
    if constexpr (kWords == 2) {
      PipeBarrier<PIPE_V>();
      uint64_t odd[1] = {0xaaaaaaaaaaaaaaaaULL};
      Duplicate<int32_t>(words, static_cast<int32_t>(static_cast<uint64_t>(value) >> 32),
                         odd, (n * 2 + 63) / 64, 1, 8);
    }
  }
  // 整理连续命中边并追加到写回缓冲区。
  __aicore__ inline void AppendSpan(uint64_t edge, uint64_t count, IdT row, IdT col) {
    if (count < 16) {
      for (uint32_t i = 0; i < count; ++i) Append(edge + i, row, col);
      return;
    }
    if (pending_) Flush();
    auto rows = out_row_buf_.Get<IdT>();
    auto cols = out_col_buf_.Get<IdT>();
    auto ids = out_id_buf_.Get<IdT>();
    while (count) {
      const uint32_t n = count < kOutput ? count : kOutput;
      PipeBarrier<PIPE_ALL>();
      FillId(rows, row, n);
      FillId(cols, col, n);
      if (has_data_) Load(ids, data_, edge, n);
      else if constexpr (kWords == 1) CreateVecIndex(ids, static_cast<IdT>(edge), n);
      else for (uint32_t i = 0; i < n; ++i) ids.SetValue(i, static_cast<IdT>(edge + i));
      PipeBarrier<PIPE_ALL>();
      Store(out_rows_, cursor_, rows, n);
      Store(out_cols_, cursor_, cols, n);
      Store(out_ids_, cursor_, ids, n);
      PipeBarrier<PIPE_ALL>();
      cursor_ += n;
      edge += n;
      count -= n;
    }
  }
  // 追加单条命中边，缓冲区满时写回。
  __aicore__ inline void Append(uint64_t edge, IdT row, IdT col) {
    if (has_data_) pos_buf_.Get<IdT>().SetValue(pending_, static_cast<IdT>(edge));
    out_row_buf_.Get<IdT>().SetValue(pending_, row);
    out_col_buf_.Get<IdT>().SetValue(pending_, col);
    if (!has_data_) out_id_buf_.Get<IdT>().SetValue(pending_, static_cast<IdT>(edge));
    if (++pending_ == kOutput) Flush();
  }
  // 将已填满的结果缓冲区一次搬回全局内存。
  __aicore__ inline void Flush() {
    auto ids = out_id_buf_.Get<IdT>();
    if (has_data_) {
      auto positions = pos_buf_.Get<IdT>();
      const IdT first = positions.GetValue(0);
      bool consecutive = true;
      for (uint32_t i = 1; i < pending_; ++i)
        if (positions.GetValue(i) != first + i) { consecutive = false; break; }
      SyncPipe<HardEvent::S_MTE2>();
      if (consecutive) {
        Load(ids, data_, first, pending_);
        SyncPipe<HardEvent::MTE2_S>();
      } else {
        auto padded = padded_buf_.Get<IdT>();
        for (uint32_t i = 0; i < pending_; ++i)
          Load(padded[i * (32 / sizeof(IdT))], data_, positions.GetValue(i), 1);
        SyncPipe<HardEvent::MTE2_V>();
        SyncPipe<HardEvent::S_V>();
        Gather(ids.template ReinterpretCast<int32_t>(), padded.template ReinterpretCast<int32_t>(),
               gather_buf_.Get<uint32_t>(), 0, pending_ * kWords);
        SyncPipe<HardEvent::V_S>();
      }
    }
    SyncPipe<HardEvent::S_MTE3>();
    Store(out_rows_, cursor_, out_row_buf_.Get<IdT>(), pending_);
    Store(out_cols_, cursor_, out_col_buf_.Get<IdT>(), pending_);
    Store(out_ids_, cursor_, ids, pending_);
    SyncPipe<HardEvent::MTE3_S>();
    cursor_ += pending_; pending_ = 0;
  }
  GlobalTensor<IdT> idx_, data_, rows_, cols_, out_rows_, out_cols_, out_ids_;
  GlobalTensor<uint64_t> records_, stats_;
  uint64_t queries_, cursor_ = 0;
  uint32_t rs_, cs_, has_data_, pending_ = 0;
  TailMatches<IdT> masks_;
  TBuf<TPosition::VECCALC> records_buf_, stats_buf_, rows_buf_, cols_buf_, tile_buf_;
  TBuf<TPosition::VECCALC> pos_buf_, out_row_buf_, out_col_buf_, out_id_buf_, padded_buf_, gather_buf_;
};
}
extern "C" __global__ __aicore__ void csr_all_prefix(GM_ADDR stats_ptr, GM_ADDR summary_ptr, uint32_t cores) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> stats_buf, summary_buf;
  pipe.InitBuffer(stats_buf, 64 * 32); pipe.InitBuffer(summary_buf, 32);
  auto stats = stats_buf.Get<uint64_t>(); auto summary = summary_buf.Get<uint64_t>();
  GlobalTensor<uint64_t> gm; gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(stats_ptr));
  Load(stats, gm, 0, cores * 4);
  SyncPipe<HardEvent::MTE2_S>();
  uint64_t total = 0, error = 0;
  for (uint32_t c = 0; c < cores; ++c) {
    stats.SetValue(c * 4 + 2, total); total += stats.GetValue(c * 4);
    const uint64_t code = stats.GetValue(c * 4 + 1);
    if (code && (!error || code < error)) error = code;
  }
  summary.SetValue(0, total); summary.SetValue(1, error);
  summary.SetValue(2, 0); summary.SetValue(3, 0);
  SyncPipe<HardEvent::S_MTE3>();
  GlobalTensor<uint64_t> output;
  output.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(summary_ptr));
  Store(gm, 0, stats, cores * 4);
  Store(output, 0, summary, 4);
  SyncPipe<HardEvent::MTE3_S>();
}
#define ALL_KERNELS(SUFFIX, ID) \
extern "C" __global__ __aicore__ void csr_all_count_##SUFFIX( \
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR rows, GM_ADDR cols, GM_ADDR records, GM_ADDR stats, \
    uint64_t m, uint64_t n, uint64_t queries, uint32_t rs, uint32_t cs, uint32_t sorted) { \
  TPipe pipe; CountMatches<ID> op; \
  op.Init(ptr, idx, rows, cols, records, stats, m, n, queries, rs, cs, sorted, &pipe); op.Process(); \
} \
extern "C" __global__ __aicore__ void csr_all_emit_##SUFFIX( \
    GM_ADDR idx, GM_ADDR data, GM_ADDR rows, GM_ADDR cols, GM_ADDR records, GM_ADDR stats, \
    GM_ADDR out_rows, GM_ADDR out_cols, GM_ADDR out_ids, uint64_t queries, \
    uint32_t rs, uint32_t cs, uint32_t has_data, uint32_t sorted) { \
  TPipe pipe; EmitMatches<ID> op; \
  op.Init(idx, data, rows, cols, records, stats, out_rows, out_cols, out_ids, \
          queries, rs, cs, has_data, sorted, &pipe); op.Process(); \
}
ALL_KERNELS(int32, int32_t)
ALL_KERNELS(int64, int64_t)
#undef ALL_KERNELS
