#include "kernel_operator.h"

#define DGL_SPMM_CSR_DEVICE
#include "spmm_csr.h"
#undef DGL_SPMM_CSR_DEVICE

namespace {
using namespace AscendC;

constexpr uint32_t dataBlockBytes = 32;

template <HardEvent direction>
__aicore__ inline void SyncPipelines() {
  const auto eventId = GetTPipePtr()->FetchEventID(direction);
  SetFlag<direction>(eventId);
  WaitFlag<direction>(eventId);
}

template <typename ElementType>
__aicore__ inline DataCopyExtParams MakeContiguousCopyParams(uint32_t elementCount) {
  return {1, elementCount * static_cast<uint32_t>(sizeof(ElementType)), 0, 0, 0};
}

template <typename IdType, typename DType, bool useBroadcast, bool hasEdgeMap>
class SpMMCsrKernel {
  static constexpr uint32_t blockElementNum = dataBlockBytes / sizeof(DType);
  static constexpr bool isFp16 = sizeof(DType) == sizeof(half);

 public:
  __aicore__ inline void Init(TPipe& pipe, GM_ADDR indptr, GM_ADDR indices, GM_ADDR edgeMap, GM_ADDR ufeat, GM_ADDR efeat, GM_ADDR out, GM_ADDR argU, GM_ADDR argE, GM_ADDR ufeatOffset, GM_ADDR efeatOffset, const SpMMCsrTilingData& tilingData) {
    tiling_ = tilingData;
    useUfeat_ = tiling_.operation != SpMMCsrOp::CopyEfeat;
    useEfeat_ = tiling_.operation != SpMMCsrOp::CopyUfeat;
    indptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType*>(indptr));
    if (useUfeat_) {
      indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType*>(indices));
      ufeatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(ufeat));
    }
    if (useEfeat_) {
      efeatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(efeat));
      if (hasEdgeMap) {
        edgeMapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType*>(edgeMap));
      }
    }
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(out));
    if (tiling_.writeArgU) {
      argUGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType*>(argU));
    }
    if (tiling_.writeArgE) {
      argEGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType*>(argE));
    }
    const uint32_t blockIndex = GetBlockIdx();
    blockRowBegin_ = FindBlockStartRow(blockIndex);
    blockRowEnd_ = FindBlockStartRow(blockIndex + 1);

    const uint32_t stride = tiling_.featureStride;
    ufeatStride_ = stride;
    efeatStride_ = stride;
    if (useBroadcast && tiling_.hasUfeatOffset) {
      ufeatStride_ = InitBroadcast(pipe, ufeatOffset, tiling_.ufeatSize, ufeatOffsetGm_, ufeatOffsetBuf_, ufeatInputBuf_);
    }
    if (useBroadcast && tiling_.hasEfeatOffset) {
      efeatStride_ = InitBroadcast(pipe, efeatOffset, tiling_.efeatSize, efeatOffsetGm_, efeatOffsetBuf_, efeatInputBuf_);
    }

    const uint32_t tileEdgeBytes = tiling_.tileEdgeNum * stride * sizeof(DType);
    pipe.InitBuffer(messageBuf_, tileEdgeBytes);
    if (useUfeat_ && useEfeat_) {
      pipe.InitBuffer(efeatBuf_, tileEdgeBytes);
    }
    pipe.InitBuffer(outBuf_, tiling_.outBufBytes);
    if (isFp16 && tiling_.reducer == SpMMCsrReducer::Sum) {
      pipe.InitBuffer(sumBuf_, stride * sizeof(float));
    }
    if (tiling_.reducer != SpMMCsrReducer::Sum) {
      pipe.InitBuffer(selectMaskBuf_, tiling_.tileEdgeNum * tiling_.maskStrideBytes);
      if (tiling_.writeArgU) {
        pipe.InitBuffer(argUBuf_, stride * sizeof(IdType));
      }
      if (tiling_.writeArgE) {
        pipe.InitBuffer(argEBuf_, stride * sizeof(IdType));
      }
    }
  }

  __aicore__ inline void Run() {
    if (blockRowBegin_ == blockRowEnd_) return;

    // 每个核只转换一次广播偏移，随后所有行共用。
    if (useBroadcast) {
      if (tiling_.hasUfeatOffset) PrepareOffsets(ufeatOffsetGm_, ufeatOffsetBuf_);
      if (tiling_.hasEfeatOffset) PrepareOffsets(efeatOffsetGm_, efeatOffsetBuf_);
    }

    const auto result = outBuf_.Get<DType>();
    const auto messages = messageBuf_.Get<DType>();
    const bool isSum = tiling_.reducer == SpMMCsrReducer::Sum;
    const bool accumulateFp32 = isFp16 && isSum;
    const bool writeIds = tiling_.writeArgU || tiling_.writeArgE;
    // Duplicate 按 int32_t 初始化整行 ID，int64_t ID 占两个字。
    const uint32_t featureIndexNum = tiling_.outFeatureSize * sizeof(IdType) / sizeof(int32_t);
    uint64_t edgeBegin = indptrGm_.GetValue(blockRowBegin_);

    for (uint64_t row = blockRowBegin_; row < blockRowEnd_; ++row) {
      const uint64_t edgeEnd = indptrGm_.GetValue(row + 1);
      if (accumulateFp32) {
        Duplicate(sumBuf_.Get<float>(), 0.0f, tiling_.featureStride);
      } else {
        Duplicate(result, InitialValue(edgeBegin == edgeEnd), tiling_.featureStride);
      }
      PipeBarrier<PIPE_V>();
      if (tiling_.writeArgU) {
        Duplicate(argUBuf_.Get<int32_t>(), int32_t{0}, featureIndexNum);
      }
      if (tiling_.writeArgE) {
        Duplicate(argEBuf_.Get<int32_t>(), int32_t{0}, featureIndexNum);
      }
      if (writeIds) SyncPipelines<HardEvent::V_S>();

      for (uint64_t begin = edgeBegin; begin < edgeEnd; begin += tiling_.tileEdgeNum) {
        const uint64_t remaining = edgeEnd - begin;
        const uint32_t count = remaining < tiling_.tileEdgeNum ? remaining : tiling_.tileEdgeNum;
        MessageIds ids[spmmMaxtileEdgeNum];
        LoadMessages(begin, count, ids);
        for (uint32_t i = 0; i < count; ++i) {
          const auto message = messages[i * tiling_.featureStride];
          if (accumulateFp32) {
            // 消息以 FP16 计算。只在 UB 内升精度累加，跨批次保留 FP32 和。
            const auto sum = sumBuf_.Get<float>();
            const auto messageFp32 = outBuf_.Get<float>();
            Cast(messageFp32, message, RoundMode::CAST_NONE, tiling_.outFeatureSize);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, messageFp32, tiling_.outFeatureSize);
          } else if (isSum) {
            Add(result, result, message, tiling_.outFeatureSize);
          } else {
            const auto selectMask = selectMaskBuf_.Get<uint8_t>()[i * tiling_.maskStrideBytes];
            const auto comparison = tiling_.reducer == SpMMCsrReducer::Max ? CMPMODE::GT : CMPMODE::LT;
            Compare(selectMask, message, result, comparison, tiling_.featureStride);
            PipeBarrier<PIPE_V>();
            Select(result, selectMask, message, result, SELMODE::VSEL_TENSOR_TENSOR_MODE, tiling_.featureStride);
          }
          PipeBarrier<PIPE_V>();
        }
        if (writeIds) {
          SyncPipelines<HardEvent::V_S>();
          for (uint32_t i = 0; i < count; ++i) {
            updateSelectId(i, ids[i], tiling_.outFeatureSize);
          }
          SyncPipelines<HardEvent::S_V>();
        }
        SyncPipelines<HardEvent::V_MTE2>();
      }

      if (accumulateFp32) {
        Cast(result, sumBuf_.Get<float>(), RoundMode::CAST_RINT, tiling_.outFeatureSize);
      }
      const uint64_t outputOffset = row * tiling_.outFeatureSize;
      SyncPipelines<HardEvent::V_MTE3>();
      DataCopyPad(outGm_[outputOffset], result, MakeContiguousCopyParams<DType>(tiling_.outFeatureSize));
      if (writeIds) {
        SyncPipelines<HardEvent::S_MTE3>();
        const auto copyParams = MakeContiguousCopyParams<IdType>(tiling_.outFeatureSize);
        if (tiling_.writeArgU) {
          DataCopyPad(argUGm_[outputOffset], argUBuf_.Get<IdType>(), copyParams);
        }
        if (tiling_.writeArgE) {
          DataCopyPad(argEGm_[outputOffset], argEBuf_.Get<IdType>(), copyParams);
        }
        SyncPipelines<HardEvent::MTE3_S>();
      }
      SyncPipelines<HardEvent::MTE3_V>();
      edgeBegin = edgeEnd;
    }
  }

 private:
  struct MessageIds {
    IdType node_; // 每条消息的源节点 ID
    IdType edge_; // 每条消息的边 ID
  };

  __aicore__ inline uint64_t FindBlockStartRow(uint32_t blockIndex) {
    const uint32_t blockNum = GetBlockNum();
    if (blockIndex == 0) return 0;
    if (blockIndex == blockNum) return tiling_.rowNum;
    const uint64_t totalWork = tiling_.rowNum + tiling_.edgeNum;
    const uint64_t startWork = totalWork / blockNum * blockIndex + totalWork % blockNum * blockIndex / blockNum;
    uint64_t lowerRow = 0, upperRow = tiling_.rowNum;
    while (lowerRow < upperRow) {
      const uint64_t midRow = lowerRow + (upperRow - lowerRow) / 2;
      if (midRow + indptrGm_.GetValue(midRow) < startWork) {
        lowerRow = midRow + 1;
      } else {
        upperRow = midRow;
      }
    }
    return lowerRow;
  }

  __aicore__ inline MessageIds LoadMessageIds(uint64_t position) {
    MessageIds ids{};
    if (useUfeat_) ids.node_ = indicesGm_.GetValue(position);
    if (useEfeat_) {
      ids.edge_ = hasEdgeMap ? edgeMapGm_.GetValue(position) : static_cast<IdType>(position);
    }
    return ids;
  }

  __aicore__ inline DType InitialValue(bool emptyRow) {
    if (emptyRow || tiling_.reducer == SpMMCsrReducer::Sum) return 0;
    return static_cast<DType>(tiling_.reducer == SpMMCsrReducer::Max ? -__builtin_inff() : __builtin_inff());
  }

  __aicore__ inline uint32_t InitBroadcast(TPipe& pipe, GM_ADDR offsetAddress, uint64_t inputSize, GlobalTensor<int64_t>& offsetsGm, TBuf<TPosition::VECCALC>& offsetBuf, TBuf<TPosition::VECCALC>& inputBuf) {
    offsetsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offsetAddress));
    const uint32_t inputStride = (inputSize + blockElementNum - 1) / blockElementNum * blockElementNum;
    pipe.InitBuffer(offsetBuf, tiling_.featureStride * sizeof(int64_t));
    pipe.InitBuffer(inputBuf, tiling_.tileEdgeNum * inputStride * sizeof(DType));
    return inputStride;
  }

  __aicore__ inline void PrepareOffsets(const GlobalTensor<int64_t>& offsetsGm, TBuf<TPosition::VECCALC>& offsetBuf) {
    const uint32_t featureSize = tiling_.outFeatureSize;
    // 即使 FP16 每批只有一条边，行输出缓冲区也能容纳整行 int32 偏移。
    const auto elementOffsets = outBuf_.Get<int32_t>();
    const auto elements = offsetBuf.Get<int64_t>();
    DataCopyPad(elements, offsetsGm, MakeContiguousCopyParams<int64_t>(featureSize), DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    SyncPipelines<HardEvent::MTE2_V>();

    uint64_t retainedCount = 0;
    GatherMask(elementOffsets, elements.ReinterpretCast<int32_t>(), uint8_t{1}, true, 2 * featureSize, GatherMaskParams{1, 1, 8, 0}, retainedCount);
    PipeBarrier<PIPE_V>();
    Muls(offsetBuf.Get<int32_t>(), elementOffsets, static_cast<int32_t>(sizeof(DType)), featureSize);
    SyncPipelines<HardEvent::V_MTE2>();
  }

  __aicore__ inline void GatherFeatures(const LocalTensor<DType>& dst, const LocalTensor<DType>& input, const LocalTensor<uint32_t>& byteOffsets, uint32_t inputStride, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
      Gather(dst[i * tiling_.featureStride], input[i * inputStride], byteOffsets, 0, tiling_.outFeatureSize);
    }
  }

  __aicore__ inline void LoadFeatures(const LocalTensor<DType>& dst, const GlobalTensor<DType>& features, uint64_t row, uint64_t featureSize) {
    const uint64_t base = row * featureSize;
    if (useBroadcast && featureSize == 1 && tiling_.outFeatureSize > 1) {
      Duplicate(dst, features.GetValue(base), tiling_.outFeatureSize);
      return;
    }
    DataCopyPad(dst, features[base], MakeContiguousCopyParams<DType>(featureSize), DataCopyPadExtParams<DType>{false, 0, 0, 0});
  }

  __aicore__ inline void LoadMessages(uint64_t begin, uint32_t count, MessageIds* ids) {
    const auto messages = messageBuf_.Get<DType>();
    const auto efeatBatch = useUfeat_ && useEfeat_ ? efeatBuf_.Get<DType>() : messages;
    const bool gatherUfeat = useBroadcast && tiling_.hasUfeatOffset;
    const bool gatherEfeat = useBroadcast && tiling_.hasEfeatOffset;
    const auto ufeatInput = gatherUfeat ? ufeatInputBuf_.Get<DType>() : messages;
    const auto efeatInput = gatherEfeat ? efeatInputBuf_.Get<DType>() : efeatBatch;
    for (uint32_t i = 0; i < count; ++i) {
      ids[i] = LoadMessageIds(begin + i);
      if (useUfeat_) {
        LoadFeatures(ufeatInput[i * ufeatStride_], ufeatGm_, ids[i].node_, tiling_.ufeatSize);
      }
      if (useEfeat_) {
        LoadFeatures(efeatInput[i * efeatStride_], efeatGm_, ids[i].edge_, tiling_.efeatSize);
      }
    }
    SyncPipelines<HardEvent::MTE2_V>();
    if (useUfeat_ && useEfeat_) {
      if (gatherUfeat) GatherFeatures(messages, ufeatInput, ufeatOffsetBuf_.Get<uint32_t>(), ufeatStride_, count);
      if (gatherEfeat) GatherFeatures(efeatBatch, efeatInput, efeatOffsetBuf_.Get<uint32_t>(), efeatStride_, count);
      PipeBarrier<PIPE_V>();
      // 行尾存在对齐填充时，逐行计算实际特征元素。
      const uint32_t tileRowNum = tiling_.outFeatureSize == tiling_.featureStride ? count : 1;
      const uint32_t elements = tileRowNum * tiling_.outFeatureSize;
      for (uint32_t i = 0; i < count; i += tileRowNum) {
        const auto ufeat = messages[i * tiling_.featureStride];
        const auto efeat = efeatBatch[i * tiling_.featureStride];
        switch (tiling_.operation) {
          case SpMMCsrOp::Add: Add(ufeat, ufeat, efeat, elements); break;
          case SpMMCsrOp::Mul: Mul(ufeat, ufeat, efeat, elements); break;
          case SpMMCsrOp::Sub: Sub(ufeat, ufeat, efeat, elements); break;
          case SpMMCsrOp::Div: Div(ufeat, ufeat, efeat, elements); break;
          default: break;
        }
      }
      PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ inline void updateSelectId(uint32_t edgeInBatch, const MessageIds& ids, uint32_t featureCount) {
    const auto maskWordOffset = edgeInBatch * tiling_.maskStrideBytes / sizeof(uint32_t);
    const auto selectMask = selectMaskBuf_.Get<uint32_t>()[maskWordOffset];
    for (uint32_t firstFeature = 0; firstFeature < featureCount; firstFeature += 32) {
      uint32_t selectBits = selectMask.GetValue(firstFeature / 32);
      if (featureCount - firstFeature < 32) {
        selectBits &= (1U << (featureCount - firstFeature)) - 1;
      }
      while (selectBits != 0) {
        const uint32_t feature = firstFeature + __builtin_ctz(selectBits);
        if (tiling_.writeArgU) {
          argUBuf_.Get<IdType>().SetValue(feature, ids.node_);
        }
        if (tiling_.writeArgE) {
          argEBuf_.Get<IdType>().SetValue(feature, ids.edge_);
        }
        selectBits &= selectBits - 1;
      }
    }
  }

  SpMMCsrTilingData tiling_;
  uint64_t blockRowBegin_, blockRowEnd_;
  GlobalTensor<IdType> indptrGm_, indicesGm_, edgeMapGm_;
  GlobalTensor<IdType> argUGm_, argEGm_;
  GlobalTensor<int64_t> ufeatOffsetGm_, efeatOffsetGm_;
  TBuf<TPosition::VECCALC> ufeatOffsetBuf_, efeatOffsetBuf_;
  TBuf<TPosition::VECCALC> ufeatInputBuf_, efeatInputBuf_;
  uint32_t ufeatStride_, efeatStride_;
  GlobalTensor<DType> ufeatGm_, efeatGm_, outGm_;
  TBuf<TPosition::VECCALC> messageBuf_, efeatBuf_, outBuf_, sumBuf_;
  TBuf<TPosition::VECCALC> selectMaskBuf_, argUBuf_, argEBuf_;
  bool useUfeat_, useEfeat_;
};
}  // namespace

#define SPMMCSR_ENTRY(KernelName, IdType, DType, Broadcast, Map) \
  extern "C" __global__ __aicore__ void KernelName(GM_ADDR indptr, GM_ADDR indices, GM_ADDR edgeMap, GM_ADDR ufeat, GM_ADDR efeat, GM_ADDR out, GM_ADDR argU, GM_ADDR argE, GM_ADDR ufeatOffset, GM_ADDR efeatOffset, GM_ADDR tilingAddress) { \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); \
    AscendC::TPipe pipe; \
    SpMMCsrTilingData tilingData; \
    AscendC::GlobalTensor<uint32_t> tilingWordsGm; \
    tilingWordsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tilingAddress)); \
    auto* tilingWords = reinterpret_cast<uint32_t*>(&tilingData); \
    for (uint32_t word = 0; word < sizeof(tilingData) / sizeof(uint32_t);++word) \
      tilingWords[word] = tilingWordsGm.GetValue(word); \
    SpMMCsrKernel<IdType, DType, Broadcast, Map> kernel; \
    kernel.Init(pipe, indptr, indices, edgeMap, ufeat, efeat, out, argU, argE, ufeatOffset, efeatOffset, tilingData); \
    kernel.Run(); \
  }

#define SPMMCSR_ENTRIES(Key, Broadcast, Map) \
  SPMMCSR_ENTRY(spmm_csr_f16_i32_##Key, int32_t, half, Broadcast, Map) \
  SPMMCSR_ENTRY(spmm_csr_f16_i64_##Key, int64_t, half, Broadcast, Map) \
  SPMMCSR_ENTRY(spmm_csr_f32_i32_##Key, int32_t, float, Broadcast, Map) \
  SPMMCSR_ENTRY(spmm_csr_f32_i64_##Key, int64_t, float, Broadcast, Map)
SPMMCSR_FOR_EACH_KEY(SPMMCSR_ENTRIES)
#undef SPMMCSR_ENTRIES
#undef SPMMCSR_ENTRY
