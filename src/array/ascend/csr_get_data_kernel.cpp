#include "csr_query_kernel.h"
using namespace AscendC;
using csr_kernel::SyncPipe;

namespace {
// 缓存完整indptr的行数阈值
constexpr uint32_t kPtrLimit = 12288;

using csr_kernel::Load;

template <typename IdT, typename OutT, bool Weighted>
class KernelLookup {
 public:
  // 普通查询中，一个批次并行处理多少个查询
  // UB容量有限，int64的kBatch减半
  static constexpr uint32_t kBatch = sizeof(IdT) == 4 ? 128 : 64;
  // 一个核心的大循环每轮最多处理多少个查询
  static constexpr uint32_t kQueries = 512;
  // 每个查询预取的 CSR 行头部长度
  static constexpr uint32_t kRow = csr_kernel::kRowHead;
  // 分核，分配UB，绑定GM
  __aicore__ inline void Init(
      GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR rows, GM_ADDR cols,
      GM_ADDR weights, GM_ADDR out, GM_ADDR status, uint32_t num_rows, uint64_t num_cols,
      uint64_t count, uint32_t row_stride, uint32_t col_stride,
      uint32_t has_data, uint32_t sorted, uint32_t status_stride, uint64_t filler, TPipe* pipe) {
    // 绑定GM内存，将 Host 传来的设备内存地址转换成对应类型的 GlobalTensor
    ptr_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(ptr));
    idx_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(idx));
    data_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(data));
    rows_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(rows));
    cols_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(cols));
    weights_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(weights));
    out_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(out));
    status_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(status));
    pipe->InitBuffer(status_buf_, 32);
    status_stride_ = status_stride;
    num_rows_ = num_rows; num_cols_ = num_cols; count_ = count;
    row_stride_ = row_stride; col_stride_ = col_stride;
    has_data_ = has_data; sorted_ = sorted; filler_ = static_cast<OutT>(filler);
    // 对查询任务进行分核，根据查询数量
    const uint64_t chunk = ((count + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
    begin_ = GetBlockIdx() * chunk;
    end_ = begin_ + chunk < count ? begin_ + chunk : count;
    // 判断是否缓存完整indptr到UB，减少GM访存次数
    cache_ptr_ = num_rows < kPtrLimit && chunk >= kBatch;
    pipe->InitBuffer(ptr_buf_, cache_ptr_ ? ((num_rows + 8) / 8 * 8) * sizeof(IdT) : 32);
    // 当前一轮查询的行号
    pipe->InitBuffer(rows_buf_, kQueries * sizeof(IdT));
    pipe->InitBuffer(cols_buf_, kQueries * sizeof(IdT));
    pipe->InitBuffer(out_buf_, kQueries * sizeof(OutT));
    pipe->InitBuffer(row_buf_, kBatch * kRow * sizeof(IdT));
    pipe->InitBuffer(start_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(end_buf_, kBatch * sizeof(IdT));
    heads_.Init(pipe);
    tail_.Init(pipe);
    // 每个查询预留一个32字节EID槽位
    pipe->InitBuffer(eid_buf_, kBatch * 32);
    pipe->InitBuffer(value_buf_, Weighted ? kBatch * 32 : 32);
    // Gather 操作使用的偏移数组
    pipe->InitBuffer(field_offsets_buf_, kBatch * sizeof(OutT));
  }

  // 选择模板分支
  __aicore__ inline void Process() {
    // 具备完整 indptr 缓存
    // 且 rows 和 cols 均不需要广播
    const bool contiguous = cache_ptr_ && row_stride_ && col_stride_;
    // CSR是否存在显式边ID
    if (has_data_) {
      if (contiguous) ProcessQueries<true, true>();
      else ProcessQueries<false, true>();
    } else {
      if (contiguous) ProcessQueries<true, false>();
      else ProcessQueries<false, false>();
    }
  }

 private:
  template <bool Contiguous, bool ExplicitIds>
  __aicore__ inline void ProcessQueries() {
    if (begin_ >= end_) { WriteStatus(0); return; }
    uint64_t error = 0;
    // 获取 Init 阶段申请的各个 UB Tensor
    auto pointers = ptr_buf_.Get<IdT>();
    auto rows = rows_buf_.Get<IdT>();
    auto cols = cols_buf_.Get<IdT>();
    auto result = out_buf_.Get<OutT>();
    auto row_data = row_buf_.Get<IdT>();
    auto starts = start_buf_.Get<IdT>();
    auto ends = end_buf_.Get<IdT>();
    auto eid_slots = eid_buf_.Get<IdT>();
    auto value_slots = value_buf_.Get<OutT>();
    auto offsets = field_offsets_buf_.Get<uint32_t>();
    // 一个输出元素包含多少个 32 位 word
    constexpr uint32_t out_words = sizeof(OutT) / 4;
    const uint32_t slots = end_ - begin_ < kBatch ? end_ - begin_ : kBatch;
    // 为之后的 Gather 准备固定偏移
    for (uint32_t i = 0; i < slots; ++i) {
      offsets.SetValue(i * out_words, i * 32);
      // 64 位元素还需要读取后四个字节
      if constexpr (out_words == 2) offsets.SetValue(i * out_words + 1, i * 32 + 4);
    }
    // 加载指针缓存
    const bool row_vector = Contiguous || row_stride_;
    const bool col_vector = Contiguous || col_stride_;
    const bool local_pointers = Contiguous || cache_ptr_;
    // 创建封装 CSR 行查询操作的辅助对象
    csr_kernel::QueryRows<IdT> matrix{ptr_gm_, idx_gm_, pointers, num_rows_, num_cols_,
                                     local_pointers, bool(sorted_)};
    // 如果是完整indptr缓存，整个搬运到UB
    if (local_pointers) {
      Load(pointers, ptr_gm_, 0, num_rows_ + 1);
      SyncPipe<HardEvent::MTE2_S>();
    }
    // 一次搬运最多512个查询
    for (uint64_t base = begin_; base < end_; base += kQueries) {
      const uint32_t n = end_ - base < kQueries ? end_ - base : kQueries;
      SyncPipe<HardEvent::S_MTE2>();
      // row_vector 为 true：搬运 n 个行号
      // row_vector 为 false：只搬运一个用于广播的行号
      Load(rows, rows_gm_, row_vector ? base : 0, row_vector ? n : 1);
      Load(cols, cols_gm_, col_vector ? base : 0, col_vector ? n : 1);
      SyncPipe<HardEvent::MTE2_S>();
      // 尝试同行查询优化
      const bool common = LookupCommonRow(base, n, rows, cols, pointers, result, error);
      // 不满足进行普通查询路径
      for (uint32_t batch = common ? n : 0; batch < n; batch += kBatch) {
        const uint32_t qn = n - batch < kBatch ? n - batch : kBatch;
        SyncPipe<HardEvent::S_MTE2>();
        for (uint32_t i = 0; i < qn; ++i) {
          const IdT r = rows.GetValue(row_vector ? batch + i : 0);
          const IdT c = cols.GetValue(col_vector ? batch + i : 0);
          // 获取该行的 start/end，
          // 并预加载行头部到 row_data 的独立区域
          matrix.LoadHead(r, c, base + batch + i, row_data[i * kRow], starts, ends, i, error);
        }
        SyncPipe<HardEvent::MTE2_S>();
        SyncPipe<HardEvent::MTE2_V>();
        SyncPipe<HardEvent::S_V>();
        // 对这个 batch 的行头部执行匹配
        heads_.CompareRows(row_data, cols[col_vector ? batch : 0], qn, col_vector);
        SyncPipe<HardEvent::V_S>();
        // 查询的是EID且CSR没有显式数据
        if constexpr (!Weighted && !ExplicitIds) {
          // 最终结果初始化为-1
          Duplicate<int32_t>(result.template ReinterpretCast<int32_t>()[batch * out_words], -1, qn * out_words);
        } else if constexpr (!Weighted || ExplicitIds)
          // 将所有EID槽位初始化为-1
          Duplicate<int32_t>(eid_buf_.Get<int32_t>(), -1, kBatch * 32 / 4);
        // 权重查询则将权重槽位初始化为 filler
        if constexpr (Weighted) FillValues(value_slots);
        SyncPipe<HardEvent::V_MTE2>();
        SyncPipe<HardEvent::V_S>();

        // 查找目标列号，普通搜索的三种策略
        for (uint32_t i = 0; i < qn; ++i) {
          const IdT start = starts.GetValue(i), stop = ends.GetValue(i);
          const uint32_t take = stop - start < kRow ? stop - start : kRow;
          if (!take) continue;
          IdT found = -1;
          // 1. 长有序行
          if (sorted_ && stop - start > kRow) {
            const IdT c = cols.GetValue(col_vector ? batch + i : 0);
            // lower_bound preserves the first occurrence in a multigraph.
            // 二分查找第一个>=c的位置
            const IdT lo = csr_kernel::ColumnBound<false>(idx_gm_, start, stop, c);
            if (lo < stop && idx_gm_.GetValue(lo) == c) found = lo;
          } else { // 2. 短行或3. 长无序行的头部
            const int32_t match = heads_.First(i, take);
            if (match >= 0) found = start + match;
            if (found < 0 && stop - start > kRow)
            // 行头没有找到，进入SearchTail继续搜索
              found = SearchTail(start + take, stop,
                                 cols.GetValue(col_vector ? batch + i : 0));
          }
          if (found >= 0) {
            if constexpr (ExplicitIds) {
              // 有显式 data 数组
              // 先从 GM 读取真正的 EID
              Load(eid_slots[i * (32 / sizeof(IdT))], data_gm_, found, 1);
            } else if constexpr (Weighted) {
              // 没有显式 EID，所以 found 就是边 ID
              // 直接读取 weights[found]    
              Load(value_slots[i * (32 / sizeof(OutT))], weights_gm_, found, 1);
            } else {
              // 没有显式 EID，且只查询边 ID
              // 直接写入 found
              result.SetValue(batch + i, found);
            }
          }
        }
        if constexpr (Weighted && ExplicitIds) {
          // 等待前面加载的 EID 全部到达 UB
          SyncPipe<HardEvent::MTE2_S>();
          for (uint32_t i = 0; i < qn; ++i) {
            // 从独立的 EID 槽位读取真实边 ID
            const IdT eid = eid_slots.GetValue(i * (32 / sizeof(IdT)));
            // 如果找到了边，则再读取它的权重
            if (eid >= 0)
              Load(value_slots[i * (32 / sizeof(OutT))], weights_gm_, eid, 1);
          }
        }
        SyncPipe<HardEvent::MTE2_V>();
        SyncPipe<HardEvent::S_V>();
        if constexpr (Weighted) {
          // 将离散的权重槽位通过Gather取出
          // 并存放到连续的result中
          Gather(result.template ReinterpretCast<int32_t>()[batch * out_words],
                 value_slots.template ReinterpretCast<int32_t>(), offsets, 0, qn * out_words);
        } else if constexpr (ExplicitIds) {
          // 将离散的EID槽位提取为连续输出
          Gather(result.template ReinterpretCast<int32_t>()[batch * out_words],
                 eid_slots.template ReinterpretCast<int32_t>(), offsets, 0, qn * out_words);
        }
        SyncPipe<HardEvent::V_S>();
      }
      SyncPipe<HardEvent::S_MTE3>();
      // 配置本轮输出的字节数
      DataCopyExtParams cp{1, static_cast<uint32_t>(n * sizeof(OutT)), 0, 0, 0};
      // 将UB中连续排列的结果一次搬回GM
      // 不是每找到一条边，就单独调用一次 GM 写入
      DataCopyPad(out_gm_[base], result, cp);
      SyncPipe<HardEvent::MTE3_S>();
    }
    WriteStatus(error);
  }

  // 计算哈希地址
  __aicore__ inline uint32_t HashColumn(IdT col, uint32_t mask) {
    // 将列号转换成 64 位无符号整数
    const uint64_t bits = static_cast<uint64_t>(col);
    // 将高 32 位和低 32 位异或
    // 使 64 位列号的高位也参与哈希计算
    uint32_t hash = static_cast<uint32_t>(bits) ^ static_cast<uint32_t>(bits >> 32);
    // 对整数位进行混合
    hash ^= hash >> 16;
    hash *= 0x7feb352dU;
    // 将哈希结果映射到有效槽位
    return (hash ^ (hash >> 15)) & mask;
  }

  // 发生哈希冲突的解决方法
  __aicore__ inline uint32_t FindSlot(LocalTensor<IdT> keys, IdT col, uint32_t mask, IdT& key) {
    uint32_t slot = HashColumn(col, mask);
    for (;;) {
      key = keys.GetValue(slot);
      if (key == -1 || key == col) return slot;
      // 发生冲突时，线性探测下一个槽位
      slot = (slot + 1) & mask;
    }
  }

  // A broadcast or a run of identical rows shares one scan. Hash the query
  // columns in UB so first matches are retained even for unsorted multigraphs.
  __aicore__ inline bool LookupCommonRow(uint64_t base, uint32_t n,
      LocalTensor<IdT> rows, LocalTensor<IdT> cols, LocalTensor<IdT> pointers,
      LocalTensor<OutT> result, uint64_t& error) {
    if (n < 32) return false;
    // 获取第一个查询的行号
    const IdT row = rows.GetValue(0);
    // 如果行号不是通过广播提供的
    if (row_stride_) {
      // 快速检查
      if (rows.GetValue(n - 1) != row) return false;
      for (uint32_t i = 1; i + 1 < n; ++i)
        if (rows.GetValue(i) != row) return false;
    }
    // 行号不合法返回通用路径处理
    if (row < 0 || static_cast<uint64_t>(row) >= num_rows_) return false;
    // 获取公共CSR行的开始和结束位置
    const IdT begin = cache_ptr_ ? pointers.GetValue(row) : ptr_gm_.GetValue(row);
    const IdT end = cache_ptr_ ? pointers.GetValue(row + 1) : ptr_gm_.GetValue(row + 1);
    // 对于很长的有序行，如果查询数量稀疏且有序，使用普通二分查找处理
    if (sorted_ && static_cast<uint64_t>(end - begin) > n * 8) return false;
    // 创建哈希表
    uint32_t capacity = 64;
    // 保证容量至少为查询数量的两倍
    // 开放寻址哈希表，降低装载因子减少冲突
    while (capacity < n * 2) capacity *= 2;
    const uint32_t mask = capacity - 1;
    // 复用原本用于普通行头缓存的 row_buf_
    auto keys = row_buf_.Get<IdT>();
    // 保存各个 key 第一次命中的 CSR 位置
    auto matches = keys[capacity];
    // 加载CSR行的边索引
    auto edges = keys[2 * capacity];
    SyncPipe<HardEvent::S_V>();
    // 将 keys 和 matches 全部初始化为 -1
    Duplicate<int32_t>(keys.template ReinterpretCast<int32_t>(), -1,
                       2 * capacity * sizeof(IdT) / 4);
    SyncPipe<HardEvent::V_S>();
    // 尚未找到结果的不同列号数量
    uint32_t unresolved = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const IdT c = cols.GetValue(col_stride_ ? i : 0);
      if (c < 0 || static_cast<uint64_t>(c) >= num_cols_) {
        // 记录非法列号对应的错误码
        if (!error) error = 2 * (base + i) + 2;
        // 记录改查询无效
        rows.SetValue(i, -1);
        continue;
      }
      IdT key;
      // 找到该列号的哈希槽位
      const uint32_t slot = FindSlot(keys, c, mask, key);
      if (key == -1) {
        keys.SetValue(slot, c);
        ++unresolved;
      }
      rows.SetValue(i, slot);
    }
    // 扫描 CSR 行，匹配所有查询列号
    constexpr uint32_t tile = 1024;
    for (IdT pos = begin; pos < end && unresolved;) {
      const uint32_t width = end - pos < tile ? end - pos : tile;
      SyncPipe<HardEvent::S_MTE2>();
      Load(edges, idx_gm_, pos, width);
      SyncPipe<HardEvent::MTE2_S>();
      // 依次检查每个真实边的列号
      for (uint32_t j = 0; j < width && unresolved; ++j) {
        const IdT col = edges.GetValue(j);
        IdT key;
        // 在查询哈希表中寻找这个列号
        const uint32_t slot = FindSlot(keys, col, mask, key);
        if (key != -1 && matches.GetValue(slot) == -1) {
          matches.SetValue(slot, pos + j);
          --unresolved;
        }
      }
      pos += width;
    }
    for (uint32_t i = 0; i < n; ++i) {
      const IdT slot = rows.GetValue(i);
      // 根据槽位取得匹配的CSR位置
      IdT eid = slot < 0 ? -1 : matches.GetValue(slot);
      if (has_data_ && eid >= 0) eid = data_gm_.GetValue(eid);
      if constexpr (Weighted)
        result.SetValue(i, eid < 0 ? filler_ : weights_gm_.GetValue(eid));
      else result.SetValue(i, eid);
    }
    return true;
  }

  // 分块搜索行的剩余部分
  __aicore__ inline IdT SearchTail(IdT begin, IdT end, IdT col) {
    using Tail = csr_kernel::TailMatches<IdT>;
    for (IdT pos = begin; pos < end;) {
      const uint32_t n = end - pos < Tail::kScan ? end - pos : Tail::kScan;
      tail_.Scan(row_buf_.Get<IdT>(), idx_gm_, pos, col, n);
      for (uint32_t g = 0; g * Tail::kSpan < n; ++g) {
        const uint64_t bits = tail_.Get(g, n);
        if (bits) return pos + g * Tail::kSpan + GetSFFValue<1>(bits) / Tail::kWords;
      }
      pos += n;
    }
    return -1;
  }

  // 将每个核的错误信息传回Host
  __aicore__ inline void WriteStatus(uint64_t error) {
    // 取得当前核心的状态 UB 缓冲区
    auto status = status_buf_.Get<uint64_t>();
    status.SetValue(0, error);
    SyncPipe<HardEvent::S_MTE3>();
    // 只写入实际的8字节状态
    DataCopyExtParams cp{1, 8, 0, 0, 0};
    DataCopyPad(status_gm_[GetBlockIdx() * status_stride_], status, cp);
    SyncPipe<HardEvent::MTE3_S>();
  }
  
  // FP64特殊的初始化
  template <typename T>
  __aicore__ inline void FillValues(LocalTensor<T> buffer) {
    // 计算整个32字节槽位数组包含多少个int32
    constexpr uint32_t nwords = kBatch * 32 / 4;
    // 将输出缓冲区重新解释为int32数组
    auto words = buffer.template ReinterpretCast<int32_t>();
    // 首先全部填入 filler 的低 32 位
    Duplicate<int32_t>(words, static_cast<int32_t>(filler_), nwords);
    if constexpr (sizeof(T) == 8) {
      PipeBarrier<PIPE_V>();
      // 选中组成 64 位元素的高 32 位位置
      uint64_t mask[1] = {0xAAAAAAAAAAAAAAAAULL};
      // 将高 32 位覆盖到对应位置
      Duplicate<int32_t>(words,
          static_cast<int32_t>(static_cast<uint64_t>(filler_) >> 32),
          mask, nwords / 64, 1, 8);
    }
  }
  GlobalTensor<IdT> ptr_gm_, idx_gm_, data_gm_, rows_gm_, cols_gm_;
  GlobalTensor<OutT> weights_gm_, out_gm_;
  GlobalTensor<uint64_t> status_gm_;
  TBuf<TPosition::VECCALC> status_buf_;
  TBuf<TPosition::VECCALC> ptr_buf_, rows_buf_, cols_buf_, out_buf_, row_buf_;
  TBuf<TPosition::VECCALC> start_buf_, end_buf_;
  csr_kernel::HeadMatches<IdT, kBatch> heads_;
  csr_kernel::TailMatches<IdT> tail_;
  TBuf<TPosition::VECCALC> eid_buf_, value_buf_, field_offsets_buf_;
  uint64_t num_cols_, count_, begin_, end_;
  uint32_t status_stride_;
  uint32_t num_rows_, row_stride_, col_stride_, has_data_, sorted_;
  bool cache_ptr_;
  OutT filler_;
};
}  // namespace

// Floating values are transferred as integer bits. This supports float64
// without unsupported FP64 arithmetic, preserving filler/weight bit patterns.
#define GET_DATA_ENTRY(NAME, ID, OUT, WEIGHTED)                               \
extern "C" __global__ __aicore__ void NAME(                                  \
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR rows, GM_ADDR cols,         \
    GM_ADDR weights, GM_ADDR out, GM_ADDR status,                            \
    uint32_t num_rows, uint64_t num_cols,                                    \
    uint64_t count, uint32_t row_stride, uint32_t col_stride,                  \
    uint32_t has_data, uint32_t sorted, uint32_t status_stride, uint64_t filler) {
  // 创建流水线和UB内存管理对象
  TPipe pipe;         
  // 创建Kernel算法对象                                                       
  KernelLookup<ID, OUT, WEIGHTED> op;
  // 初始化GM、UB、分核信息                                         
  op.Init(ptr, idx, data, rows, cols, weights, out, status,                    
          num_rows, num_cols, count,                                        
          row_stride, col_stride, has_data, sorted, status_stride, filler, &pipe);            
  // 执行算法
  op.Process();                                                              
}
// 六种入口对应的模板参数
// float32权重使用int32_t，float64权重使用int64_t
// 这里不执行浮点计算，而是按照整数位模式搬运浮点数据
GET_DATA_ENTRY(csr_get_data_int32, int32_t, int32_t, false)
GET_DATA_ENTRY(csr_get_data_int64, int64_t, int64_t, false)
GET_DATA_ENTRY(csr_get_data_weighted_int32, int32_t, int32_t, true)
GET_DATA_ENTRY(csr_get_data_weighted_int64, int64_t, int32_t, true)
GET_DATA_ENTRY(csr_get_data_weighted_f64_int32, int32_t, int64_t, true)
GET_DATA_ENTRY(csr_get_data_weighted_f64_int64, int64_t, int64_t, true)
#undef GET_DATA_ENTRY
