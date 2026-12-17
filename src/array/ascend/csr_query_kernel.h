#ifndef DGL_ARRAY_ASCEND_CSR_QUERY_KERNEL_H_
#define DGL_ARRAY_ASCEND_CSR_QUERY_KERNEL_H_

#include "csr_kernel_utils.h"

namespace csr_kernel {
// 每个查询最多预取的 CSR 行头部元素数
constexpr uint32_t kRowHead = 128;

// A short row needs just one transfer. Sorted long rows are searched in GM.
template <typename T>
// 定位CSR行并预取行头
struct QueryRows {
  GlobalTensor<T> indptr, indices;
  LocalTensor<T> pointers;
  uint64_t num_rows, num_cols;
  bool cached, sorted;

  __aicore__ inline void LoadHead(
    T row,                  // 当前查询行号
    T col,                  // 当前查询列号
    uint64_t query,         // 当前查询的全局编号
    LocalTensor<T> head,    // 当前查询对应的行头缓冲区
    LocalTensor<T> starts,  // 当前 batch 的行起始位置
    LocalTensor<T> stops,   // 当前 batch 的行结束位置
    uint32_t slot,          // 当前查询在 batch 中的编号
    uint64_t& error) {      // 当前核心的错误状态
    const bool valid_row = row >= 0 && static_cast<uint64_t>(row) < num_rows;
    const bool valid_col = col >= 0 && static_cast<uint64_t>(col) < num_cols;
    T start = 0, stop = 0;
    // 只有行列号都合法才允许访问 CSR
    if (valid_row && valid_col) {
      // 如果已经缓存完整 indptr，则从 UB 中读取，否则从 GM 中读取
      start = cached ? pointers.GetValue(row) : indptr.GetValue(row);
      stop = cached ? pointers.GetValue(row + 1) : indptr.GetValue(row + 1);
    } else if (!error) {
      error = 2 * query + (valid_row ? 2 : 1);
    }
    starts.SetValue(slot, start);
    stops.SetValue(slot, stop);
    const uint64_t degree = stop - start;
    // 非空行才需要加载
    // 长有序行不加载头部，留给后续二分查找
    if (degree && !(sorted && degree > kRowHead))
      Load(head, indices, start, degree < kRowHead ? degree : kRowHead);
  }
};

// One bit per int32 word. An int64 ID matches only when both halves match;
// 将 64 位数据拆解为 32 位单元，利用已有向量指令处理，但保证原始 64 位数据的完整性
template <typename T>
__aicore__ inline uint64_t MaskWord(
    LocalTensor<uint64_t> low,   // 低32位比较结果
    LocalTensor<uint64_t> high,  // 高32位比较结果
    uint32_t slot,             // 当前掩码存储位置
    uint32_t count,            // 当前行或扫描块的有效元素数
    uint32_t group) {          // 当前掩码组编号
  constexpr uint32_t words = sizeof(T) / 4, span = 64 / words;
  if (group * span >= count) return 0;
  uint64_t bits = low.GetValue(slot);
  // int64索引
  // 高32位对应的匹配 bit 向右移动1位，
  // 对齐到低32位对应的位置
  // 只有高位和低位同时匹配才保留
  // 0x5555... 用于保留偶数 bit
  if constexpr (words == 2) bits &= (high.GetValue(slot) >> 1) & 0x5555555555555555ULL;
  const uint32_t valid = count - group * span;
  // 如果最后一组不满，
  // 将有效长度之外的 bit 全部清零
  if (valid < span) bits &= (uint64_t(1) << (valid * words)) - 1;
  return bits;
}

// 将已经加载到 UB 的多个 CSR 行头，与各自对应的查询列号进行批量比较
template <typename T, uint32_t Batch>
class HeadMatches {
  static constexpr uint32_t words = sizeof(T) / 4;
  static constexpr uint32_t groups = kRowHead * words / 64;
  // 保存用于比较的广播列号
  // 和比较结果位掩码
  TBuf<TPosition::VECCALC> seeds_, masks_;

 public:
 // 申请缓冲区
  __aicore__ inline void Init(TPipe* pipe) {
    pipe->InitBuffer(seeds_, Batch * 32 * words);
    pipe->InitBuffer(masks_, groups * Batch * 8 * words);
  }

  __aicore__ inline void CompareRows(LocalTensor<T> rows, LocalTensor<T> cols,
                                     uint32_t count, bool per_query) {
    auto seeds = seeds_.Get<int32_t>();
    if (per_query) {
      // 将查询列号重新解释为32位word
      // 并使用 Brcb 生成广播数据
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
    // 第二个输入的块间距设为0
    // 同一个32字节查询广播块在一次比较中重复使用
    // 每完成一次比较 repeat，第一个输入跳到下一个查询对应的 CSR 行头
    repeat.src1BlkStride = 0;
    // 一个比较 repeat 中，第二个输入重复使用同一个 32 字节的广播数据块
    // 第一个输入每次repeat跳到下一个CSR行头
    // 单位是32字节 / DataBlock
    repeat.src0RepStride = kRowHead * words / 8;
    // 第二个输入每次repeat如何切换查询列号
    repeat.src1RepStride = words == 1 || per_query ? words : 0;
    // 将所有行头重新解释成32位word
    auto data = rows.template ReinterpretCast<int32_t>();
    // Compare的输出是位掩码
    auto mask = masks_.Get<uint8_t>();
    // 对每个行头的不同组进行处理
    for (uint32_t g = 0; g < groups; ++g) {
      // 比较32位索引，或者64位索引的低32位
      Compare(
        mask[g * Batch * 8],       // 当前组掩码输出位置
        data[g * 64],             // 当前组的行头起点
        seeds,                    // 目标列号广播值
        CMPMODE::EQ,               // 判断相等
        uint64_t(64),              // 比较64个word
        static_cast<uint8_t>(count), // repeat次数
        repeat);
      // int64需要再执行一次高32位比较
      if constexpr (words == 2)
        Compare(mask[(groups + g) * Batch * 8], data[g * 64], seeds[8], CMPMODE::EQ,
                uint64_t(64), static_cast<uint8_t>(count), repeat);
    }
  }

  // 获取指定查询、指定组的比较结果
  __aicore__ inline uint64_t Get(uint32_t query, uint32_t g, uint32_t count) {
    auto mask = masks_.Get<uint64_t>();
    return MaskWord<T>(mask, mask[(words - 1) * groups * Batch], g * Batch + query, count, g);
  }
  // 找到第一个匹配的位置
  __aicore__ inline int32_t First(uint32_t query, uint32_t count) {
    auto mask = masks_.Get<uint64_t>();
    if constexpr (words == 1) {
      // int32路径：最多两组比较结果
      // 先获取前64个元素的比较掩码
      uint64_t bits = mask.GetValue(query);
      uint32_t begin = 0;
      // 如果第一组没有任何匹配
      // 且第二组存在有效元素
      if (!bits && count > 64) {
        begin = 64;
        bits = mask.GetValue(Batch + query);
      }
      // 如果存在匹配
      if (bits) {
        const uint32_t pos = begin + GetSFFValue<1>(bits);
        if (pos < count) return pos;
      }
    } else {
      for (uint32_t g = 0; g * 32 < count; ++g) {
        // 合并高低位比较掩码
        const uint64_t bits = Get(query, g, count);
        if (bits) return g * 32 + GetSFFValue<1>(bits) / words;
      }
    }
    return -1;
  }
};

// 有序行的二分查找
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

// 长无序行怎么进行向量搜索
template <typename IdT>
class TailMatches {
 public:
  static constexpr uint32_t kWords = sizeof(IdT) / 4;
  static constexpr uint32_t kMasks = 2 * kWords;
  static constexpr uint32_t kSpan = 64 / kWords;
  // Stream an unsorted row tail through 16 KiB of UB for each GM transfer.
  static constexpr uint32_t kScan = 4096 / kWords;
  __aicore__ inline void Init(TPipe* pipe) {
    // 每个32位word对应一个匹配bit
    pipe->InitBuffer(low_, kScan * kWords / 8);
    // int64需要额外的高位比较掩码
    // int32不需要高位比较，保留32字节占位空间
    pipe->InitBuffer(high_, sizeof(IdT) == 8 ? kScan * kWords / 8 : 32);
  }
  // 加载并比较长行的一块数据
  __aicore__ inline void Scan(
    LocalTensor<IdT> input, // 复用的UB数据缓冲区
    GlobalTensor<IdT> idx,  // CSR列索引GM数组
    uint64_t pos,           // 当前扫描块的起点
    IdT col,               // 需要查找的目标列号
    uint32_t take           // 本次实际扫描元素数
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
  // 获取指定组的完整匹配掩码
  __aicore__ inline uint64_t Get(uint32_t word, uint32_t take) {
    return MaskWord<IdT>(low_.Get<uint64_t>(), high_.Get<uint64_t>(), word, take, word);
  }
 private:
  TBuf<TPosition::VECCALC> low_, high_;
};

}  // namespace csr_kernel
#endif  // DGL_ARRAY_ASCEND_CSR_QUERY_KERNEL_H_
