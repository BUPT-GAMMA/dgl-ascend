# Ascend CSR 行查询与行切片

这四个算子接受 `int32` 和 `int64` 索引。第 `r` 行对应 CSR 数组的半开区间
`[indptr[r], indptr[r + 1])`。查询和切片保留行内顺序、重复列和显式的零值。

| 算子 | Python DGL 入口 | 结果 |
|---|---|---|
| `CSRGetRowNNZ` | `g.out_degrees(rows)`、`g.in_degrees(rows)` | 单行返回 Python 整数，批量返回与查询顺序一致的度数张量 |
| `CSRGetRowData` | `g.out_edges(row, form="eid")` | 返回指定行的边 ID。未存储边 ID 时使用原 CSR 中的边位置 |
| `CSRGetRowColumnIndices` | `g.successors(row)` | 返回指定行的列索引 |
| `CSRSliceRows` | `a.range_select(0, interval)`、`a.index_select(0, rows)` | 返回重新编号的稀疏矩阵。离散选行允许乱序和重复 |

## 实现

- 标量度数查询一次读回相邻的两个偏移。批量查询按核分配行号，行数不超过
  16,384 的 `int32` 输入可在每个向量核上缓存行指针。其他输入按索引读取行指针。
- 单行列索引和边 ID 查询共用行边界核，校验起点、终点及边数组容量。
  C++ 层对列索引和显式边 ID 创建视图。Python 标量 `out_edges` 仅复制
  `form` 所请求的目标节点或边 ID，避免修改返回值时改写图结构。
- 连续切片保留独立的输出行指针，列索引与已有边 ID 使用视图。
  全行切片在地址对齐时直接在设备内复制行指针。离散切片先分块计算前缀和，
  主机根据各块小计确定输出大小，再按需修正块偏移并复制对应的边。
- `dgl.sparse` 中与索引同类型、按 CSR 排列的一维整数值可随列索引直接复制。
  有值重排映射或其他类型的输入通过原始位置选择对应的值。

架构差异集中在 `src/array/ascend/csr_get_row_nnz_kernel.cpp` 和
`src/array/ascend/csr_slice_rows_kernel.cpp`。A2 的向量路径在加载行指针后
执行流水同步，950 的批量度数和前缀和路径使用寄存器向量操作。两者共用主机接口、
单行边界核和 Python 测试。

## 运行测试

从仓库根目录运行。先加载 CANN 环境，按目标芯片构建 DGL 主库和同一 PyTorch
版本的稀疏扩展。使用 PyTorch、torch_npu、NumPy 和 SciPy，性能测试还需要
`msprof`。先确认物理卡空闲并设置 `ASCEND_RT_VISIBLE_DEVICES`，以下命令假定只
暴露一张卡。`--device 0` 指进程内的逻辑卡号。

```bash
export DGLBACKEND=pytorch
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export DGL_LIBRARY_PATH="$PWD/build"
python3 tests/ascend/test_csr_rows_accuracy_npu.py --device 0 --repeat 10
python3 tests/ascend/test_csr_rows_performance_npu.py --device 0
```

两个入口都接受 `--output-dir`，默认在 `build/csr_rows_reports/` 下分别生成结果目录。
输入由 [csr_rows_cases.py](../../../tests/ascend/csr_rows_cases.py) 按固定种子生成，
无需下载数据或读取外部二进制样本。

### 功能和精度

[精度脚本](../../../tests/ascend/test_csr_rows_accuracy_npu.py) 覆盖任务书附件 3.1.2
的 61 个场景。每个场景测试两种索引宽度。度数查询对相同压缩数组分别使用原图的
CSR 和转置图的 CSC，覆盖出度、入度两个方向。每轮共 150 项检查，10 轮共 1,500 项。

CPU 和 NPU 的公开接口结果分别与 SciPy 比对。检查张量所在设备、类型、形状和
所有元素。切片还检查行指针、列索引、值和输出非零元数量。对于无显式数据的
稀疏矩阵，`from_csr(val=None)` 默认生成单位值。逐项结果写入 `accuracy.csv`，
有错误或检查数量不足时进程返回非零状态。

### 性能

[性能脚本](../../../tests/ascend/test_csr_rows_performance_npu.py) 只使用任务书附件
3.1.3 的 12 个 `int32` 场景，每项预热 10 次、正式执行 100 次。
`calls.csv` 记录公开接口的调用窗口，用于关联设备任务。计时取自 `msprof`，
排除造图、主机同步、跨设备传输和结果校验。下表列出每次调用计入的设备任务。

| 目标 | 设备计时范围 |
|---|---|
| 行度数 | 使用 `in_degrees`，计入一次 `csr_get_row_nnz` |
| 行边 ID | 单行 `out_edges` 依次查询列索引、边 ID 并生成源节点。计入第二次 `csr_get_row_bounds` |
| 行列索引 | 计入 `successors` 的一次 `csr_get_row_bounds`，排除节点 ID 校验 |
| 全部行连续切片 | 输入、输出均为 `(4096, 4096, 65536)`，区间为 `[0, 4096)`。计入 DGL 流上复制行指针的一次设备内拷贝 |
| 离散切片 | 典型批量、邻居采样各计入扫描、修正块偏移、复制边三个阶段的设备时间之和 |

`samples.csv` 区分预热和正式样本。`performance.csv` 的 `mean_us` 是每个场景
100 次正式设备耗时的算术平均值，单位为微秒。脚本在执行结果不匹配、采集不完整
或目标核序列异常时会报错。更改核名称或调度顺序时应同步核对计时规则。
