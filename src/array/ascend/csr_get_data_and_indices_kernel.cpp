#include "csr_query_kernel.h"
using namespace AscendC;
using csr_kernel::SyncPipe;

namespace {
constexpr uint32_t kBatch = 64;
constexpr uint32_t kRow = csr_kernel::kRowHead;
constexpr uint32_t kOutput = 128;
constexpr uint32_t kPtrLimit = 12288;

using csr_kernel::Load;
using csr_kernel::Store;
__aicore__ inline uint64_t Chunk(uint64_t n) {
  return ((n + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
}
using csr_kernel::TailMatches;

// Each query records its CSR range and first-tile masks for the emit pass.
// For long sorted rows the same record holds the matching [first, last) range.
template <typename IdT>
class CountMatches {
 public:
  static constexpr uint32_t kMasks = TailMatches<IdT>::kMasks;
  static constexpr uint32_t kRecord = 2 + kMasks;
  __aicore__ inline void Init(GM_ADDR ptr, GM_ADDR idx, GM_ADDR rows,
      GM_ADDR cols, GM_ADDR records, GM_ADDR stats, uint64_t m, uint64_t n,
      uint64_t queries, uint32_t rs, uint32_t cs, uint32_t sorted, TPipe* pipe) {
    ptr_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(ptr));
    idx_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(idx));
    rows_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(rows));
    cols_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(cols));
    records_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(records));
    stats_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(stats));
    m_ = m; n_ = n; queries_ = queries; rs_ = rs; cs_ = cs; sorted_ = sorted;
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
  __aicore__ inline void Process() {
    uint64_t total = 0, error = 0;
    auto pointers = ptr_buf_.Get<IdT>();
    auto rows = rows_buf_.Get<IdT>(); auto cols = cols_buf_.Get<IdT>();
    auto starts = start_buf_.Get<IdT>(); auto stops = end_buf_.Get<IdT>();
    auto data = row_buf_.Get<IdT>(); auto rec = record_buf_.Get<uint64_t>();
    csr_kernel::QueryRows<IdT> matrix{ptr_, idx_, pointers, m_, n_, cached_, bool(sorted_)};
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
        if (sorted_ && degree > kRow) {
          const uint64_t first = csr_kernel::ColumnBound<false>(idx_, start, stop, col);
          const uint64_t last = csr_kernel::ColumnBound<true>(idx_, first, stop, col);
          matches = last - first;
          for (uint32_t w = 0; w < kMasks; ++w)
            rec.SetValue(i * kRecord + 2 + w, w == 0 ? first : w == 1 ? last : 0);
        } else {
          const uint32_t take = degree < kRow ? degree : kRow;
          for (uint32_t w = 0; w < kMasks; ++w) {
            const uint64_t bits = heads_.Get(i, w, take);
            rec.SetValue(i * kRecord + 2 + w, bits);
            matches += GetBitCount<1>(bits);
          }
          // First-tile results already live in heads_, so the whole
          // row buffer is available for each remaining contiguous scan.
          for (uint64_t tile = start + take; tile < stop;) {
            const uint32_t count = stop - tile < TailMatches<IdT>::kScan ? stop - tile : TailMatches<IdT>::kScan;
            masks_.Scan(data, idx_, tile, col, count);
            for (uint32_t w = 0; w * TailMatches<IdT>::kSpan < count; ++w)
              matches += GetBitCount<1>(masks_.Get(w, count));
            tile += count;
          }
        }
        // An empty range tells emit to skip misses, including a previously
        // scanned long row. Nonempty ranges retain all duplicate matches.
        if (!matches) rec.SetValue(i * kRecord + 1, start);
        total += matches;
      }
      SyncPipe<HardEvent::S_MTE3>();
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
  uint32_t rs_, cs_, sorted_;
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
    queries_ = queries; rs_ = rs; cs_ = cs; has_data_ = has_data; sorted_ = sorted;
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
        if (sorted_ && stop - start > kRow) {
          const uint64_t first = rec.GetValue(i * kRecord + 2), last = rec.GetValue(i * kRecord + 3);
          AppendSpan(first, last - first, row, col);
        } else {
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
    }
    if (pending_) Flush();
  }
 private:
  __aicore__ inline void AppendBits(uint64_t bits, uint32_t word, uint64_t base, IdT row, IdT col) {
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

  // Consecutive matches share both endpoints. Their EIDs occupy a single
  // CSR interval even when the explicit edge-ID values are arbitrary.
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

  __aicore__ inline void Append(uint64_t edge, IdT row, IdT col) {
    if (has_data_) pos_buf_.Get<IdT>().SetValue(pending_, static_cast<IdT>(edge));
    out_row_buf_.Get<IdT>().SetValue(pending_, row);
    out_col_buf_.Get<IdT>().SetValue(pending_, col);
    if (!has_data_) out_id_buf_.Get<IdT>().SetValue(pending_, static_cast<IdT>(edge));
    if (++pending_ == kOutput) Flush();
  }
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
  uint32_t rs_, cs_, has_data_, sorted_, pending_ = 0;
  TailMatches<IdT> masks_;
  TBuf<TPosition::VECCALC> records_buf_, stats_buf_, rows_buf_, cols_buf_, tile_buf_;
  TBuf<TPosition::VECCALC> pos_buf_, out_row_buf_, out_col_buf_, out_id_buf_, padded_buf_, gather_buf_;
};
}  // namespace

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
