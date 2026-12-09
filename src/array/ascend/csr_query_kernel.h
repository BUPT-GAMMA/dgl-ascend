#ifndef DGL_ARRAY_ASCEND_CSR_QUERY_KERNEL_H_
#define DGL_ARRAY_ASCEND_CSR_QUERY_KERNEL_H_

#include "csr_kernel_utils.h"

namespace csr_kernel {
constexpr uint32_t kRowHead = 128;

// A short row needs just one transfer. Sorted long rows are searched in GM.
template <typename T>
struct QueryRows {
  GlobalTensor<T> indptr, indices;
  LocalTensor<T> pointers;
  uint64_t num_rows, num_cols;
  bool cached, sorted;

  __aicore__ inline void LoadHead(T row, T col, uint64_t query, LocalTensor<T> head,
      LocalTensor<T> starts, LocalTensor<T> stops, uint32_t slot, uint64_t& error) {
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
    if (degree && !(sorted && degree > kRowHead))
      Load(head, indices, start, degree < kRowHead ? degree : kRowHead);
  }
};

// One bit per int32 word. An int64 ID matches only when both halves match;
// clear padding bits so the last partial vector cannot contribute false hits.
template <typename T>
__aicore__ inline uint64_t MaskWord(LocalTensor<uint64_t> low, LocalTensor<uint64_t> high,
                                   uint32_t slot, uint32_t count, uint32_t group) {
  constexpr uint32_t words = sizeof(T) / 4, span = 64 / words;
  if (group * span >= count) return 0;
  uint64_t bits = low.GetValue(slot);
  if constexpr (words == 2) bits &= (high.GetValue(slot) >> 1) & 0x5555555555555555ULL;
  const uint32_t valid = count - group * span;
  if (valid < span) bits &= (uint64_t(1) << (valid * words)) - 1;
  return bits;
}

template <typename T, uint32_t Batch>
class HeadMatches {
  static constexpr uint32_t words = sizeof(T) / 4;
  static constexpr uint32_t groups = kRowHead * words / 64;
  TBuf<TPosition::VECCALC> seeds_, masks_;

 public:
  __aicore__ inline void Init(TPipe* pipe) {
    pipe->InitBuffer(seeds_, Batch * 32 * words);
    pipe->InitBuffer(masks_, groups * Batch * 8 * words);
  }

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
      Compare(mask[g * Batch * 8], data[g * 64], seeds, CMPMODE::EQ,
              uint64_t(64), static_cast<uint8_t>(count), repeat);
      if constexpr (words == 2)
        Compare(mask[(groups + g) * Batch * 8], data[g * 64], seeds[8], CMPMODE::EQ,
                uint64_t(64), static_cast<uint8_t>(count), repeat);
    }
  }

  __aicore__ inline uint64_t Get(uint32_t query, uint32_t g, uint32_t count) {
    auto mask = masks_.Get<uint64_t>();
    return MaskWord<T>(mask, mask[(words - 1) * groups * Batch], g * Batch + query, count, g);
  }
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

template <bool Upper, typename T, typename Offset>
__aicore__ inline Offset ColumnBound(GlobalTensor<T> indices, Offset lo, Offset hi, T col) {
  while (lo < hi) {
    const Offset mid = lo + (hi - lo) / 2;
    const T value = indices.GetValue(mid);
    if (Upper ? value <= col : value < col) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

template <typename IdT>
class TailMatches {
 public:
  static constexpr uint32_t kWords = sizeof(IdT) / 4;
  static constexpr uint32_t kMasks = 2 * kWords;
  static constexpr uint32_t kSpan = 64 / kWords;
  // Stream an unsorted row tail through 16 KiB of UB for each GM transfer.
  static constexpr uint32_t kScan = 4096 / kWords;
  __aicore__ inline void Init(TPipe* pipe) {
    pipe->InitBuffer(low_, kScan * kWords / 8);
    pipe->InitBuffer(high_, sizeof(IdT) == 8 ? kScan * kWords / 8 : 32);
  }
  __aicore__ inline void Scan(LocalTensor<IdT> input, GlobalTensor<IdT> idx,
                              uint64_t pos, IdT col, uint32_t take) {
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
  __aicore__ inline uint64_t Get(uint32_t word, uint32_t take) {
    return MaskWord<IdT>(low_.Get<uint64_t>(), high_.Get<uint64_t>(), word, take, word);
  }
 private:
  TBuf<TPosition::VECCALC> low_, high_;
};

}  // namespace csr_kernel
#endif  // DGL_ARRAY_ASCEND_CSR_QUERY_KERNEL_H_
