// 设备端把 CSR 的行指针展开成 COO 行号。每核按块处理自己的边区间，
// 行号在片上缓冲区（UB）中生成，再按 CSR 位置或边编号写入设备全局内存（GM）。
#include "csr_kernel_utils.h"

using namespace AscendC;
using namespace csr_kernel;

namespace {
// 把当前块的 rows[start, start + count) 填成同一个行号。Duplicate 按 32 位通道写入；
// 对 int64 行号，只写每个元素的低 32 位。高位已在 Convert 中清零，行号范围由 Host 保证。
template <typename T>
__aicore__ inline void FillRow(
    LocalTensor<T> rows, // 当前tile的行号UB数组
    uint32_t start,     // 从rows的哪个元素开始填
    uint32_t count,     // 一共填多少个元素
    uint32_t row) {     // 填入的具体行号
  // // 每个T类型元素包含多少个32位字。
  constexpr uint32_t words = sizeof(T) / 4;
  // 一次重复覆盖 64 个 32 位通道，即 64 个 int32 行号或 32 个 int64 行号。
  constexpr uint32_t lanes = 64 / words;
  // 定义基础掩码。
  // int32：64个bit全部为1，所有通道均允许写入。
  // int64：偶数bit为1、奇数bit为0，只允许写低32位。
  const uint64_t full = words == 1 ? ~uint64_t(0) : 0x5555555555555555ULL;
  auto out = rows.template ReinterpretCast<int32_t>();
  while (count) {
    // start在当前向量组内的相对位置。
    // lane==0表示start正好位于向量组边界。
    const uint32_t lane = start % lanes;
    // 默认只提交一次向量repeat。
    uint32_t repeats = 1, take = count < lanes - lane ? count : lanes - lane;
    // 初始掩码使用full。
    uint64_t mask[1] = {full};
    // 如果从向量组起点开始，并且剩余元素至少有一整组，
    // 则可以用一次Duplicate调用提交多个完整repeat。
    if (!lane && count >= lanes) {
      repeats = count / lanes;
      take = repeats * lanes;
    } else {
      // 首尾不足一个向量时，只打开本行所占通道，避免改写相邻行已填好的位置。
      mask[0] &= (~uint64_t(0) >> (64 - take * words)) << (lane * words);
    }
    // 对目标位置进行向量化填充。
    Duplicate(out[(start - lane) * words], static_cast<int32_t>(row), mask, repeats, 1, 8);
    start += take;
    count -= take;
  }
}

// 输入 rows、cols、ids 都按 CSR 顺序存放。第 i 条边的最终位置为 ids[i]，
// 即 out_row[ids[i]] = rows[i]，out_col[ids[i]] = cols[i]。n 是本块有效边数。
template <typename T>
__aicore__ inline void Permute(LocalTensor<T> rows, LocalTensor<T> cols,
    LocalTensor<T> ids, GlobalTensor<T> out_row, GlobalTensor<T> out_col,
    LocalTensor<T> staged_row, LocalTensor<T> staged_col, LocalTensor<uint32_t> offsets,
    uint32_t n) {
  constexpr uint32_t words = sizeof(T) / 4, align = 32 / sizeof(T);
  const T first = ids.GetValue(0), last = ids.GetValue(n - 1);
  const bool reverse = first > last;
  const T low = reverse ? last : first;
  // 判断首尾编号的绝对差是否等于n-1。
  // 如果满足，说明当前块有可能是连续排列。
  bool contiguous = static_cast<uint64_t>(reverse ? first - last : last - first) == n - 1;
  // 利用向量指令并行验证所有编号
  if (contiguous && sizeof(T) == 4 && n >= 32) {
    // 用于保存期望的连续编号序列。
    auto seq = offsets.template ReinterpretCast<int32_t>();
    auto equal = staged_row.template ReinterpretCast<uint8_t>();
    const uint32_t padded = (n + 63) / 64 * 64;
    // 构造 first+i 或 first-i，与实际编号并行比较。临时借用 staged_row 存比较结果。
    const auto start = static_cast<int32_t>(first);
    CreateVecIndex(seq, reverse ? -start : start, padded);
    if (reverse) {
      // 等待CreateVecIndex完成，避免Muls读取未生成的数据。
      PipeBarrier<PIPE_V>();
      // 把递增序列转换成递减序列。
      Muls(seq, seq, int32_t(-1), padded);
    }
    PipeBarrier<PIPE_V>();
    // 将实际边编号ids与期望序列seq逐项比较。
    Compare(equal, ids.template ReinterpretCast<int32_t>(), seq, CMPMODE::EQ, padded);
    // 向量比较结束后，标量单元才能读取比较结果。
    SyncPipe<HardEvent::V_S>();
    auto mask = equal.template ReinterpretCast<uint64_t>();
    // 每个比较结果占一位。只检查前 n 个真实编号对应的位，忽略末组补齐的通道。
    for (uint32_t i = 0; i < n; i += 64) {
      const uint32_t valid = n - i < 64 ? n - i : 64;
      if ((~mask.GetValue(i / 64)) & (~uint64_t(0) >> (64 - valid))) contiguous = false;
    }
  } else if (contiguous) {
    // 短块和 int64 编号在设备标量单元逐项检查中间元素，保留完整的编号宽度。
    for (uint32_t i = 1; i + 1 < n; ++i) {
      if (ids.GetValue(i) != (reverse ? first - i : first + i)) {
        contiguous = false;
        break;
      }
    }
  }
  if (contiguous && !reverse) {
    // 递增时 ids[i] == first+i，行列各做一次连续写回。
    Store(out_row, first, rows, n);
    Store(out_col, first, cols, n);
    return;
  }
  if (contiguous) {
    // 递减时先把块内元素反转，再从最小编号 low 连续写回。Gather 接收字节偏移。
    auto seq = offsets.template ReinterpretCast<int32_t>();
    CreateVecIndex(seq, -static_cast<int32_t>((n - 1) * words), n * words);
    PipeBarrier<PIPE_V>();
    Muls(seq, seq, int32_t(-4), n * words);
    if constexpr (words == 2) {
      // int64 的两个 32 位字必须一起移动。奇数通道补 8 字节，使读取顺序为
      // “最后一个元素的低字、高字，倒数第二个元素的低字、高字，……”。
      PipeBarrier<PIPE_V>();
      // 掩码0xAAAAAAAA只打开奇数编号通道：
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
  // 离散编号逐边写回。每条边的行、列分别占一个 32 字节对齐的 UB 槽，
  // 最终仅向 GM 写一个索引值，避免覆盖由其他核负责的相邻目标位置。
  if constexpr (sizeof(T) == 4) {
    // Brcb 每次重复将 8 个源元素分别广播到 8 个槽，向上取整覆盖不足 8 条边的尾部。
    Brcb(staged_row, rows, (n + 7) / 8, BrcbRepeatParams{1, 8});
    Brcb(staged_col, cols, (n + 7) / 8, BrcbRepeatParams{1, 8});
    SyncPipe<HardEvent::V_MTE3>();
  } else {
    // 第 i 个 int64 元素的低、高字位于字节偏移 8*i 和 8*i+4。
    // 先广播 8*i，再给奇数通道加 4，Gather 后每个对齐槽的前 8 字节就是完整元素。
    auto seq = staged_row.template ReinterpretCast<int32_t>();
    auto lanes = offsets.template ReinterpretCast<int32_t>();
    const uint32_t groups = (n + 7) / 8;
    CreateVecIndex(seq, int32_t(0), groups * 8);
    PipeBarrier<PIPE_V>();
    // 每个int64占8字节。
    // 将元素下标转换成对应元素低字的字节偏移：
    Muls(seq, seq, int32_t(8), groups * 8);
    PipeBarrier<PIPE_V>();
    Brcb(lanes, seq, groups, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();
    // 构造只打开奇数通道的掩码。
    uint64_t odd[1] = {0xaaaaaaaaaaaaaaaaULL};
    // 高32位的地址比低32位多4字节。
    // 因此只给奇数通道的偏移加4。
    Adds(lanes, lanes, int32_t(4), odd, groups, UnaryRepeatParams{});
    PipeBarrier<PIPE_V>();
    // 每条边需要生成8个int32字，
    // 即每个槽32字节。
    // 根据offsets从原始rows中读取低字和高字，
    // 形成包含完整int64元素的暂存区。
    Gather(staged_row.template ReinterpretCast<int32_t>(),
           rows.template ReinterpretCast<int32_t>(), offsets, 0, n * 8);
    Gather(staged_col.template ReinterpretCast<int32_t>(),
           cols.template ReinterpretCast<int32_t>(), offsets, 0, n * 8);
    SyncPipe<HardEvent::V_MTE3>();
  }

  // 遍历当前tile的每一条有效边。
  for (uint32_t i = 0; i < n; ++i) {
    // 读取这条边的最终目标编号。
    const T dst = ids.GetValue(i);
    Store(out_row, dst, staged_row[i * align], 1);
    Store(out_col, dst, staged_col[i * align], 1);
  }
}

template <typename T, bool Ordered>
__aicore__ inline void Convert(
    GM_ADDR ptr,       // GM中的CSR行指针 indptr
    GM_ADDR indices,   // GM中的CSR列号数组
    GM_ADDR order,     // GM中的边编号数组
    GM_ADDR row_out,   // GM中的输出行号数组地址
    GM_ADDR col_out,   // GM中的输出列号数组地址
    uint32_t num_rows, // CSR总行数
    uint64_t nnz) {    // CSR总边数
  // kTile 是每核每轮的边数上限。普通展开沿用 2048 条批量写回，只需暂存行号。
  // 重排还需列、边编号和两个对齐槽数组；1024 条时，这两个数组合计占 64 KiB UB，
  // 随机重排路径的 Brcb 需重复 128 次，能用其 8 位次数参数表示。
  // 一个核每轮处理的最大边数。
  constexpr uint32_t kTile = Ordered ? 1024 : 2048;
  // 创建当前核的流水和片上缓冲管理对象。
  TPipe pipe;
  TBuf<TPosition::VECCALC>
      pointer_buf,  // 行指针缓存
      row_buf,      // 当前tile的行号
      col_buf,      // 当前tile的列号
      id_buf,       // 当前tile的边编号
      dst_r,        // 重排时行号暂存区
      dst_c,        // 重排时列号暂存区
      offset_buf;   // Gather等操作需要的辅助偏移
  // 在UB中申请kTile个T类型元素。
  // rows用于保存当前tile计算出来的行号。
  auto rows = Buffer<T>(pipe, row_buf, kTile);
  // 行游标一次缓存最多 256 行的起止信息，需读取最多 257 个指针，缓冲预留到 264 个元素。
  RowCursor<T> cursor(ptr, num_rows, Buffer<T>(pipe, pointer_buf, 264));
  auto out_row = Global<T>(row_out);
  LocalTensor<T> cols, ids, staged_row, staged_col;
  LocalTensor<uint32_t> offsets;
  if constexpr (Ordered) {
    cols = Buffer<T>(pipe, col_buf, kTile);
    ids = Buffer<T>(pipe, id_buf, kTile);
    staged_row = Buffer<T>(pipe, dst_r, kTile * 32 / sizeof(T));
    staged_col = Buffer<T>(pipe, dst_c, kTile * 32 / sizeof(T));
    // int32路径：每条边预留1个uint32_t偏移。
    // int64路径：每条边预留8个uint32_t偏移。
    offsets = Buffer<uint32_t>(pipe, offset_buf, kTile * (sizeof(T) == 8 ? 8 : 1));
  }

  // GetBlockNum()：Host启动的核数。
  // 先计算平均每核需要处理多少条边，向上取整。
  // 再将其向上对齐到8条边的倍数。
  const uint64_t chunk = ((nnz + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
  // 当前核负责的第一条边在CSR数组中的位置。
  uint64_t begin = GetBlockIdx() * chunk;
  uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  // 当行数足够且平均每行不超过 128 条边，可改为分配整行，直接从行指针取得边界。
  bool by_row = num_rows >= GetBlockNum() && nnz <= uint64_t(num_rows) * 128;
  if constexpr (Ordered) {
    // 重排时只对较大的候选图抽查首、中、末三个编号。看起来是正序或逆序就按行分核，
    // 否则按边数均分，以分摊离散写入。抽样只用于调度，连续写回仍由 Permute 逐块验证。
    // 重排模式下，提高按行分核的条件：
    // 行数必须超过256，总边数至少达到一个tile。
    by_row = by_row && num_rows > 256 && nnz >= kTile;
    if (by_row) {
      const auto ids = Global<T>(order);
      const uint64_t first = ids.GetValue(0), mid = ids.GetValue(nnz / 2);
      const uint64_t last = ids.GetValue(nnz - 1);
      // 检查采样点是否符合正序或逆序。
      by_row = (!first && mid == nnz / 2 && last == nnz - 1) ||
               (!last && mid == nnz - 1 - nnz / 2 && first == nnz - 1);
    }
  }
  // 如果满足条件，改为按行分核
  if (by_row) {
    const uint64_t step = (uint64_t(num_rows) + GetBlockNum() - 1) / GetBlockNum();
    const uint64_t first = GetBlockIdx() * step;
    if (first >= num_rows) return;
    const auto pointers = Global<T>(ptr);
    // 将本核的半开行区间换算为半开边区间 [begin, end)；区间内全为空行时会直接返回。
    begin = pointers.GetValue(first);
    end = pointers.GetValue(first + step < num_rows ? first + step : num_rows);
    if (begin < end) cursor.Start(first);
  } else if (begin < end && num_rows <= 256) {
    cursor.Start(0);
  }
  if (begin >= end) return;

  if constexpr (sizeof(T) == 8) {
    // 一次清零本核会用到的区域；每轮复用时 FillRow 只覆盖低字，因此高字始终为零。
    const uint32_t used = end - begin < kTile ? end - begin : kTile;
    Duplicate(rows.template ReinterpretCast<int32_t>(), int32_t(0), used * 2);
    PipeBarrier<PIPE_V>();
  }

  // base 是本块首条边在 CSR 中的全局位置，i 和 stop 则是块内偏移。
  // 每轮最多前进kTile条边。
  for (uint64_t base = begin; base < end; base += kTile) {
    const uint32_t n = end - base < kTile ? end - base : kTile;
    if constexpr (Ordered) {
      // 将当前tile的列号和边编号从GM搬入UB。
      Load(cols, Global<T>(indices), base, n);
      Load(ids, Global<T>(order), base, n);
    }
    for (uint32_t i = 0; i < n;) {
      // Seek 找到包含 base+i 的行，cursor.end 是该行的全局结束位置（不含）。
      // 取行尾与块尾中较早的位置作为 stop，一次填完该行落在本块内的所有边。
      const uint64_t row = cursor.Seek(base + i);
      const uint32_t stop = cursor.end - base < n ? cursor.end - base : n;
      FillRow(rows, i, stop - i, row);
      i = stop;
    }
    if constexpr (Ordered) {
      // 等列号、边编号搬入且行号填好后再重排；写回完成后下一轮才能复用这些 UB。
      PipeBarrier<PIPE_ALL>();
      Permute(rows, cols, ids, out_row, Global<T>(col_out), staged_row, staged_col, offsets, n);
      PipeBarrier<PIPE_ALL>();
    } else {
      // 先等向量填充完成，再由 MTE3 把行号从 UB 搬到 GM；写完才能覆盖同一块 UB。
      SyncPipe<HardEvent::V_MTE3>();
      Store(out_row, base, rows, n);
      SyncPipe<HardEvent::MTE3_V>();
    }
  }
}
}  // namespace

// 四个导出名称对应 Host 的四个启动入口。索引宽度和是否重排都在编译期确定。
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
