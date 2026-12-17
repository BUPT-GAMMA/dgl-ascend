#include "csr_query_kernel.h"
using namespace AscendC;
using csr_kernel::SyncPipe;

namespace {
// 一轮处理的查询数量，输入输出块分开管理（不确定的匹配结果）
constexpr uint32_t kBatch = 64;
// 每个查询最多预取的行头索引数
constexpr uint32_t kRow = csr_kernel::kRowHead;
// Emit 阶段输出缓冲区的元素容量
constexpr uint32_t kOutput = 128;
// 缓存完整 indptr 的阈值
constexpr uint32_t kPtrLimit = 12288;

using csr_kernel::Load;
using csr_kernel::Store;
// 分核函数
__aicore__ inline uint64_t Chunk(uint64_t n) {
  return ((n + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
}
using csr_kernel::TailMatches;

// Each query records its CSR range and first-tile masks for the emit pass.
// For long sorted rows the same record holds the matching [first, last) range.
// 统计全部匹配边
// 输出records（每个查询的所有搜索范围和匹配信息）和stats（每个核心的匹配总数与错误状态）
template <typename IdT>
class CountMatches {
 public:
  // 每个查询的行头匹配掩码数量
  static constexpr uint32_t kMasks = TailMatches<IdT>::kMasks;
  // 每条记录的uint64元素数量
  static constexpr uint32_t kRecord = 2 + kMasks;
  // 初始化函数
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
    // 是否缓存完整的indptr
    cached_ = m < kPtrLimit && chunk_ >= kBatch;
    // 行指针缓存
    pipe->InitBuffer(ptr_buf_, cached_ ? ((m + 8) / 8 * 8) * sizeof(IdT) : 32);
    // 多个查询的行头数据
    pipe->InitBuffer(row_buf_, kBatch * kRow * sizeof(IdT));
    // 查询行号和列号
    pipe->InitBuffer(rows_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(cols_buf_, kBatch * sizeof(IdT));
    // 每个查询对应CSR行的起止位置
    pipe->InitBuffer(start_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(end_buf_, kBatch * sizeof(IdT));
    // 当前batch的中间记录
    pipe->InitBuffer(record_buf_, kBatch * kRecord * 8);
    // 当前核心的统计状态
    pipe->InitBuffer(stat_buf_, 32);
    // 尾部扫描与行头匹配工具
    masks_.Init(pipe);
    heads_.Init(pipe);
  }
  __aicore__ inline void Process() {
    uint64_t total = 0, error = 0;
    // 获取各个UB缓冲区
    auto pointers = ptr_buf_.Get<IdT>();
    auto rows = rows_buf_.Get<IdT>(); auto cols = cols_buf_.Get<IdT>();
    auto starts = start_buf_.Get<IdT>(); auto stops = end_buf_.Get<IdT>();
    auto data = row_buf_.Get<IdT>(); auto rec = record_buf_.Get<uint64_t>();
    csr_kernel::QueryRows<IdT> matrix{ptr_, idx_, pointers, m_, n_, cached_, bool(sorted_)};
    // 如果满足缓存条件且有实际任务
    if (cached_ && begin_ < end_) {
      // 将整个indptr加载到实际任务
      Load(pointers, ptr_, 0, static_cast<uint32_t>(m_ + 1));
      SyncPipe<HardEvent::MTE2_S>();
    }
    // 每轮加载最多 64 个查询
    for (uint64_t base = begin_; base < end_; base += kBatch) {
      // 当前批次实际查询数量
      const uint32_t qn = end_ - base < kBatch ? end_ - base : kBatch;
      SyncPipe<HardEvent::S_MTE2>();
      // 如果行号为广播，则只加载一个元素
      Load(rows, rows_, rs_ ? base : 0, rs_ ? qn : 1);
      Load(cols, cols_, cs_ ? base : 0, cs_ ? qn : 1);
      SyncPipe<HardEvent::MTE2_S>();
      // 批量预取每个查询的行头部
      for (uint32_t i = 0; i < qn; ++i) {
        const IdT r = rows.GetValue(rs_ ? i : 0), c = cols.GetValue(cs_ ? i : 0);
        matrix.LoadHead(r, c, base + i, data[i * kRow], starts, stops, i, error);
      }
      SyncPipe<HardEvent::MTE2_V>();
      SyncPipe<HardEvent::S_V>();
      // 批量进行向量化行头比较
      heads_.CompareRows(data, cols, qn, cs_);
      SyncPipe<HardEvent::V_S>();
      // 保存csr行范围
      for (uint32_t i = 0; i < qn; ++i) {
        // 获取当前查询对应的行范围
        const uint64_t start = starts.GetValue(i), stop = stops.GetValue(i);
        const uint64_t degree = stop - start;
        const IdT col = cols.GetValue(cs_ ? i : 0);
        rec.SetValue(i * kRecord, start); rec.SetValue(i * kRecord + 1, stop);
        // 当前查询匹配到多少条边
        uint64_t matches = 0;
        // 长有序行：使用两次二分查找
        if (sorted_ && degree > kRow) {
          // 第一个大于等于col的位置
          const uint64_t first = csr_kernel::ColumnBound<false>(idx_, start, stop, col);
          // 第一个严格大于col的位置
          const uint64_t last = csr_kernel::ColumnBound<true>(idx_, first, stop, col);
          // 所有匹配元素连续分布
          matches = last - first;
          // 将匹配区间保存到record中
          for (uint32_t w = 0; w < kMasks; ++w)
            rec.SetValue(i * kRecord + 2 + w, w == 0 ? first : w == 1 ? last : 0);
        } else {
          // 短行和长无序行：统计匹配掩码中的1
          const uint32_t take = degree < kRow ? degree : kRow;
          for (uint32_t w = 0; w < kMasks; ++w) {
            // 获取当前组全部匹配结果
            const uint64_t bits = heads_.Get(i, w, take);
            // 保存匹配掩码，供Emit复用
            rec.SetValue(i * kRecord + 2 + w, bits);
            // 统计掩码中为1的bit数量
            matches += GetBitCount<1>(bits);
          }
          // 前128个元素的匹配结果已经保存在heads_和record中
          // 因此可以复用row_buf_用于长行尾部扫描
          // 对于长无序行，统计所有尾部匹配
          for (uint64_t tile = start + take; tile < stop;) {
            const uint32_t count = stop - tile < TailMatches<IdT>::kScan ? stop - tile : TailMatches<IdT>::kScan;
            // 加载当前尾部块，并与查询列号比较
            masks_.Scan(data, idx_, tile, col, count);
            // 统计所有匹配掩码
            for (uint32_t w = 0; w * TailMatches<IdT>::kSpan < count; ++w)
              matches += GetBitCount<1>(masks_.Get(w, count));
            tile += count;
          }
        }
        // 空范围会告诉 emit 跳过未命中的情况，包括之前扫描过的长行。
        // 非空范围会保留所有重复匹配。
        if (!matches) rec.SetValue(i * kRecord + 1, start);
        total += matches;
      }
      SyncPipe<HardEvent::S_MTE3>();
      // 将本批次所有查询记录连续写回GM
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

// 第三阶段，生成输出结果
template <typename IdT>
class EmitMatches {
 public:
  static constexpr uint32_t kWords = TailMatches<IdT>::kWords;
  static constexpr uint32_t kMasks = TailMatches<IdT>::kMasks;
  static constexpr uint32_t kRecord = 2 + kMasks;
  // 初始化
  __aicore__ inline void Init(GM_ADDR idx, GM_ADDR data, GM_ADDR rows,
      GM_ADDR cols, GM_ADDR records, GM_ADDR stats, GM_ADDR out_rows,
      GM_ADDR out_cols, GM_ADDR out_ids, uint64_t queries, uint32_t rs,
      uint32_t cs, uint32_t has_data, uint32_t sorted, TPipe* pipe) {
    idx_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(idx)); // CSR列索引
    data_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(data)); // 实际EID数组
    rows_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(rows)); // 查询行号
    cols_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(cols)); // 查询列号
    records_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(records)); // Count保存的中间记录
    stats_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(stats)); // Prefix计算好的偏移
    out_rows_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(out_rows)); // 输出行号
    out_cols_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(out_cols)); // 输出列号
    out_ids_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(out_ids)); // 输出EID
    queries_ = queries; rs_ = rs; cs_ = cs; has_data_ = has_data; sorted_ = sorted;
    pipe->InitBuffer(records_buf_, kBatch * kRecord * 8); // 当前batch的查询记录
    pipe->InitBuffer(stats_buf_, 32); // 当前核心自己的stats
    pipe->InitBuffer(rows_buf_, kBatch * sizeof(IdT)); // 查询行号和列号
    pipe->InitBuffer(cols_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(tile_buf_, TailMatches<IdT>::kScan * sizeof(IdT)); // 长无序行的尾部扫描空间
    pipe->InitBuffer(pos_buf_, kOutput * sizeof(IdT)); // 保存找到的CSR边位置
    pipe->InitBuffer(out_row_buf_, kOutput * sizeof(IdT)); // 三份输出缓冲区
    pipe->InitBuffer(out_col_buf_, kOutput * sizeof(IdT));
    pipe->InitBuffer(out_id_buf_, kOutput * sizeof(IdT));
    pipe->InitBuffer(padded_buf_, kOutput * 32); // 保存非连续加载回来的EID，每个32字节槽位
    pipe->InitBuffer(gather_buf_, kOutput * kWords * sizeof(uint32_t)); // Gather使用的字节偏移
    masks_.Init(pipe); // 长行匹配工具
  }
  
  __aicore__ inline void Process() {
    // 获取本核心的任务区间
    const uint64_t chunk = Chunk(queries_);
    const uint64_t begin = GetBlockIdx() * chunk;
    const uint64_t end = begin + chunk < queries_ ? begin + chunk : queries_;
    if (begin >= end) return;
    // 读取Prefix计算好的输出起点
    auto state = stats_buf_.Get<uint64_t>();
    Load(state, stats_, GetBlockIdx() * 4, 4);
    SyncPipe<HardEvent::MTE2_S>();
    // 从Prefix阶段计算的offset开始写入
    cursor_ = state.GetValue(2);
    // 为Gather准备偏移
    auto gather = gather_buf_.Get<uint32_t>();
    for (uint32_t i = 0; i < kOutput; ++i) {
      gather.SetValue(i * kWords, i * 32);
      if constexpr (kWords == 2) gather.SetValue(i * kWords + 1, i * 32 + 4);
    }
    // 每次加载一批记录和查询条件
    auto rec = records_buf_.Get<uint64_t>();
    auto rows = rows_buf_.Get<IdT>(); auto cols = cols_buf_.Get<IdT>();
    for (uint64_t base = begin; base < end; base += kBatch) {
      const uint32_t qn = end - base < kBatch ? end - base : kBatch;
      SyncPipe<HardEvent::S_MTE2>();
      Load(rec, records_, base * kRecord, qn * kRecord);
      Load(rows, rows_, rs_ ? base : 0, rs_ ? qn : 1);
      Load(cols, cols_, cs_ ? base : 0, cs_ ? qn : 1);
      SyncPipe<HardEvent::MTE2_S>();
      // 根据记录恢复所有匹配边
      for (uint32_t i = 0; i < qn; ++i) {
        // 读取Count保存的CSR搜索范围
        const uint64_t start = rec.GetValue(i * kRecord), stop = rec.GetValue(i * kRecord + 1);
        if (start == stop) continue;
        // 获取当前查询的列号
        const IdT row = rows.GetValue(rs_ ? i : 0), col = cols.GetValue(cs_ ? i : 0);
        // 长有序行
        if (sorted_ && stop - start > kRow) {
          // Count已经获取到lower_bound和upper_bound
          const uint64_t first = rec.GetValue(i * kRecord + 2), last = rec.GetValue(i * kRecord + 3);
          // 直接输出连续匹配的CSR区间
          AppendSpan(first, last - first, row, col);
        } else {
          // 短行或长无序行
          // 根据Count保存的行头掩码，恢复前128个元素中的全部匹配位置
          for (uint32_t w = 0; w < kMasks; ++w)
            AppendBits(rec.GetValue(i * kRecord + 2 + w), w, start, row, col);
          // 对于长无序行，需要重新扫描尾部
          for (uint64_t tile = start + kRow; tile < stop;) {
            const uint32_t take = stop - tile < TailMatches<IdT>::kScan ? stop - tile : TailMatches<IdT>::kScan;
            // 重新获得当前尾部块的匹配掩码
            masks_.Scan(tile_buf_.Get<IdT>(), idx_, tile, col, take);
            // 将掩码中的所有匹配元素加入输出
            for (uint32_t w = 0; w * TailMatches<IdT>::kSpan < take; ++w)
              AppendBits(masks_.Get(w, take), w, tile, row, col);
            tile += take;
          }
        }
      }
    }
    // 写回最后一批未满的输出
    if (pending_) Flush();
  }
 private:
  // 从掩码恢复全部匹配位置
  __aicore__ inline void AppendBits(
    uint64_t bits,   // 当前匹配掩码
    uint32_t word,   // 当前掩码组编号
    uint64_t base,   // 当前行头或尾部块的CSR起点
    IdT row,         // 输出行号
    IdT col) {          // 输出列号
    // 当前组全部元素匹配时的掩码
    constexpr uint64_t full = kWords == 1 ? ~uint64_t(0) : 0x5555555555555555ULL;
    // 如果整组匹配，走连续区间输出优化
    if (bits == full) {
      AppendSpan(base + word * TailMatches<IdT>::kSpan, TailMatches<IdT>::kSpan, row, col);
      return;
    }
    // 否则逐个枚举有效匹配bit
    while (bits) {
      const uint32_t bit = static_cast<uint32_t>(GetSFFValue<1>(bits));
      Append(base + word * TailMatches<IdT>::kSpan + bit / kWords, row, col);
      // 清除最低位的1
      bits &= bits - 1;
    }
  }
  // 批量生成重复行列号
  __aicore__ inline void FillId(LocalTensor<IdT> output, IdT value, uint32_t n) {
    auto words = output.template ReinterpretCast<int32_t>();
    Duplicate<int32_t>(words, static_cast<int32_t>(value), n * kWords);
    // int64先填入低32位，再通过mask覆盖搞32位，保留完整的值
    if constexpr (kWords == 2) {
      PipeBarrier<PIPE_V>();
      uint64_t odd[1] = {0xaaaaaaaaaaaaaaaaULL};
      Duplicate<int32_t>(words, static_cast<int32_t>(static_cast<uint64_t>(value) >> 32),
                         odd, (n * 2 + 63) / 64, 1, 8);
    }
  }

  // 连续匹配区间的快速输出
  // 长有序行通过二分查找得到连续匹配区间 / AppendBits发现一整个掩码组全部匹配
  __aicore__ inline void AppendSpan(uint64_t edge, uint64_t count, IdT row, IdT col) {
    // 匹配数量小于16，走Append
    if (count < 16) {
      for (uint32_t i = 0; i < count; ++i) Append(edge + i, row, col);
      return;
    }
    // 对较大的连续区间进行批量输出
    // 写回先前Append积累的结果
    if (pending_) Flush();
    auto rows = out_row_buf_.Get<IdT>();
    auto cols = out_col_buf_.Get<IdT>();
    auto ids = out_id_buf_.Get<IdT>();
    while (count) {
      const uint32_t n = count < kOutput ? count : kOutput;
      PipeBarrier<PIPE_ALL>();
      // 匹配边来自同一节点对，行列号完全相同
      FillId(rows, row, n);
      FillId(cols, col, n);
      // 如果存在显式EID，从连续的CSR存储位置批量读取真实EID
      if (has_data_) Load(ids, data_, edge, n);
      // 否则int32直接生成连续边位置
      else if constexpr (kWords == 1) CreateVecIndex(ids, static_cast<IdT>(edge), n);
      // int64逐个生成连续索引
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

  // 将一条边加入输出缓冲区
  __aicore__ inline void Append(uint64_t edge, IdT row, IdT col) {
    if (has_data_) pos_buf_.Get<IdT>().SetValue(pending_, static_cast<IdT>(edge));
    out_row_buf_.Get<IdT>().SetValue(pending_, row);
    out_col_buf_.Get<IdT>().SetValue(pending_, col);
    if (!has_data_) out_id_buf_.Get<IdT>().SetValue(pending_, static_cast<IdT>(edge));
    // 输出缓冲区满128个元素
    // 则执行一次Flush
    if (++pending_ == kOutput) Flush();
  }
  // 将积累的结果高效写回GM
  __aicore__ inline void Flush() {
    auto ids = out_id_buf_.Get<IdT>();
    // 有显式data时，需要读取真实边ID
    if (has_data_) {
      auto positions = pos_buf_.Get<IdT>();
      const IdT first = positions.GetValue(0);
      // 判断所有匹配CSR位置是否连续
      bool consecutive = true;
      for (uint32_t i = 1; i < pending_; ++i)
        if (positions.GetValue(i) != first + i) { consecutive = false; break; }
      SyncPipe<HardEvent::S_MTE2>();
      // 连续路径：一次load所有EID
      if (consecutive) {
        Load(ids, data_, first, pending_);
        SyncPipe<HardEvent::MTE2_S>();
      } else {
        // 非连续路径：离散Load + Gather
        // 32字节槽位缓冲区
        auto padded = padded_buf_.Get<IdT>();
        // 按各个CSR位置分别读取实际EID
        for (uint32_t i = 0; i < pending_; ++i)
          Load(padded[i * (32 / sizeof(IdT))], data_, positions.GetValue(i), 1);
        SyncPipe<HardEvent::MTE2_V>();
        SyncPipe<HardEvent::S_V>();
        // 将32字节间隔的EID槽位，提取成连续的EID数组
        Gather(ids.template ReinterpretCast<int32_t>(), padded.template ReinterpretCast<int32_t>(),
               gather_buf_.Get<uint32_t>(), 0, pending_ * kWords);
        SyncPipe<HardEvent::V_S>();
      }
    }
    SyncPipe<HardEvent::S_MTE3>();
    // 写回三个输出数组到GM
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

// 根据匹配数量计算输出偏移
extern "C" __global__ __aicore__ void csr_all_prefix(GM_ADDR stats_ptr, GM_ADDR summary_ptr, uint32_t cores) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> stats_buf, summary_buf;
  pipe.InitBuffer(stats_buf, 64 * 32); pipe.InitBuffer(summary_buf, 32);
  auto stats = stats_buf.Get<uint64_t>(); auto summary = summary_buf.Get<uint64_t>();
  GlobalTensor<uint64_t> gm; gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(stats_ptr));
  Load(stats, gm, 0, cores * 4);
  SyncPipe<HardEvent::MTE2_S>();
  // 计算个核心的输出offset
  uint64_t total = 0, error = 0;
  for (uint32_t c = 0; c < cores; ++c) {
    // 当前core的输出起点是前面所有核心的匹配数量之和
    stats.SetValue(c * 4 + 2, total); total += stats.GetValue(c * 4);
    const uint64_t code = stats.GetValue(c * 4 + 1);
    if (code && (!error || code < error)) error = code;
  }
  // 写回统计信息与全局summary
  summary.SetValue(0, total); summary.SetValue(1, error);
  summary.SetValue(2, 0); summary.SetValue(3, 0);
  SyncPipe<HardEvent::S_MTE3>();
  GlobalTensor<uint64_t> output;
  output.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(summary_ptr));
  // 将包含offset的新stats写回GM
  Store(gm, 0, stats, cores * 4);
  // 将全局summary写回Host可读取的位置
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
