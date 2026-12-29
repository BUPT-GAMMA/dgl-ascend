#include "kernel_operator.h"

#define DGL_SDDMM_CSR_DEVICE
#include "sddmm_csr.h"
#undef DGL_SDDMM_CSR_DEVICE

template <typename IdType, uint32_t InputLhsTarget, uint32_t InputRhsTarget, bool UseBroadcast, bool HasEdgeMap>
class SDDMMCsrKernel {
    // InputLhs/InputRhs 对应原始输入；内部 lhs/rhs 将源节点操作数优先放到 lhs 槽。
    // 例如 v+u 内部按 u+v 执行，特征、target 和 offset 必须一起交换。
    static constexpr bool SwapInputsHs = InputRhsTarget == 0 && InputLhsTarget != 0;
    static constexpr uint32_t LhsTarget = SwapInputsHs ? InputRhsTarget : InputLhsTarget;
    static constexpr uint32_t RhsTarget = SwapInputsHs ? InputLhsTarget : InputRhsTarget;
    static constexpr bool HasSourceOperand = LhsTarget == 0;
    static constexpr bool BothOperandsUseSource = LhsTarget == 0 && RhsTarget == 0;
    static constexpr bool HasDestinationOperand = InputLhsTarget == 2 || InputRhsTarget == 2;

public:
    __aicore__ inline void Run(AscendC::TPipe &pipe, GM_ADDR indptr, GM_ADDR indices, GM_ADDR inputLhs, GM_ADDR inputRhs, GM_ADDR edgeMap, GM_ADDR inputLhsOffset, GM_ADDR inputRhsOffset, GM_ADDR out, const SDDMMCsrTilingData &tiling)
    {
        rowNum_ = tiling.rowNum;
        blockEdgeBegin_ = tiling.edgeNum * AscendC::GetBlockIdx() / tiling.blockNum;
        blockEdgeEnd_ = tiling.edgeNum * (AscendC::GetBlockIdx() + 1) / tiling.blockNum;
        if (blockEdgeBegin_ >= blockEdgeEnd_ || tiling.edgeNum == 0) return;

        operation_ = static_cast<SDDMMCsrOp>(tiling.operation);
        dotReduceLength_ = tiling.reduceSize;
        dotGroupStride_ = tiling.dotGroupStride;
        tileEdgeNum_ = tiling.tileEdgeNum;
        tileSourceRowNum_ = tiling.tileSourceRowNum;
        localFeatureStride_ = tiling.featureStride;
        outFeatureLength_ = tiling.outFeatureSize;
        lhsFeatureLength_ = SwapInputsHs ? tiling.rhsFeatureSize : tiling.lhsFeatureSize;
        rhsFeatureLength_ = SwapInputsHs ? tiling.lhsFeatureSize : tiling.rhsFeatureSize;
        ubEdgeIndexNum_ = tiling.ubEdgeIndexNum;  // indices/edgeMap 临时缓冲区可以容纳的边数
        lhsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(SwapInputsHs ? inputRhs : inputLhs));
        rhsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(SwapInputsHs ? inputLhs : inputRhs));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out));
        outGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        const bool hasLhsOffset = SwapInputsHs ? tiling.hasRhsOffset : tiling.hasLhsOffset;
        const bool hasRhsOffset = SwapInputsHs ? tiling.hasLhsOffset : tiling.hasRhsOffset;

        if constexpr (HasSourceOperand) {
            indptrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType *>(indptr));
            pipe.InitBuffer(indptrBuf_, CSRUbIndptrElementNum * sizeof(IdType));
            indptrLocal_ = indptrBuf_.Get<IdType>();
        }
        if constexpr (HasDestinationOperand) {
            indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType *>(indices));
            pipe.InitBuffer(indicesBuf_, Align32(ubEdgeIndexNum_ * sizeof(IdType)));
            indicesLocal_ = indicesBuf_.Get<IdType>();
        }
        if constexpr (HasEdgeMap) {
            edgeMapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdType *>(edgeMap));
            pipe.InitBuffer(edgeMapBuf_, Align32(ubEdgeIndexNum_ * sizeof(IdType)));
            edgeMapLocal_ = edgeMapBuf_.Get<IdType>();
        }
        if constexpr (UseBroadcast) {
            if (hasLhsOffset) lhsOffsetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(SwapInputsHs ? inputRhsOffset : inputLhsOffset));
            if (hasRhsOffset) rhsOffsetsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(SwapInputsHs ? inputLhsOffset : inputRhsOffset));
        }

        InitEvents(pipe);

        // 查找起始边对应的源节点行号
        uint64_t sourceRowBegin = 0;
        if constexpr (HasSourceOperand) {
            uint64_t low = 0, high = rowNum_;
            while (low < high) {
                const uint64_t mid = (low + high + 1) / 2;
                if (static_cast<uint64_t>(indptrGm_.GetValue(mid)) <= blockEdgeBegin_) low = mid;
                else high = mid - 1;
            }
            sourceRowBegin = low;
        }

        if (OperationIsDot()) {
            dotFeatureCount_ = outFeatureLength_ / dotReduceLength_;
            dotFeatureStride_ = AlignedFeature(dotFeatureCount_);
            // 单组的起点就是已对齐的行首，多组的每个起点也需要对齐。
            const bool groupStartsAligned = dotFeatureCount_ == 1 || dotGroupStride_ % FloatsPerBlock == 0;
            if (!groupStartsAligned || localFeatureStride_ / FloatsPerBlock > 255 || dotFeatureStride_ / FloatsPerBlock > 255) {
                dotReduction_ = DotReduction::Scalar;
            } else if (!HasEdgeMap) {
                // 完整行可按 CSR 顺序连续写回，一次归约相邻边中的多个组。
                dotReduction_ = DotReduction::Packed;
                dotFeatureStride_ = dotFeatureCount_;
            } else {
                dotReduction_ = DotReduction::Strided;
            }
            tileDotOutElements = tileEdgeNum_ * AlignedFeature(dotFeatureCount_);
            pipe.InitBuffer(dotOutBuf_, CSRBufferNum * tileDotOutElements * sizeof(float));
            if (UseSplitDot()) {
                pipe.InitBuffer(dotSplitBuf_, DotSplitBytes(tileEdgeNum_ * localFeatureStride_, tileDotOutElements));
            }
            if (dotReduction_ != DotReduction::Scalar && dotReduceLength_ > CSRDotReduceRepeatFloats) {
                const uint32_t tempRowBytes = Align32((localFeatureStride_ / FloatsPerBlock) * sizeof(float));
                pipe.InitBuffer(dotTempBuf_, tileEdgeNum_ * tempRowBytes);
            }
        }

        lhsTileElements_ = (HasSourceOperand ? tileSourceRowNum_ : tileEdgeNum_) * localFeatureStride_;
        rhsTileElements_ = (tileEdgeNum_ + (BothOperandsUseSource ? tileSourceRowNum_ : 0)) * localFeatureStride_;
        pipe.InitBuffer(lhsBuf_, CSRBufferNum * lhsTileElements_ * sizeof(float) + 32);
        pipe.InitBuffer(rhsBuf_, CSRBufferNum * rhsTileElements_ * sizeof(float));
        lhsLocal_ = lhsBuf_.Get<float>();
        rhsLocal_ = rhsBuf_.Get<float>();
        if constexpr (UseBroadcast) {
            const uint32_t inputStride = AlignedFeature(lhsFeatureLength_ > rhsFeatureLength_ ? lhsFeatureLength_ : rhsFeatureLength_);
            // 广播的数据对象
            pipe.InitBuffer(broadcastTempBuf_, tileEdgeNum_ * inputStride * sizeof(float));
            // 左右操作数的偏移量
            pipe.InitBuffer(lhsOffsetBuf_, localFeatureStride_ * sizeof(int64_t));
            pipe.InitBuffer(rhsOffsetBuf_, localFeatureStride_ * sizeof(int64_t));
        }

        const auto lhsBroadcast = PrepareBroadcast<LhsTarget>(hasLhsOffset, lhsFeatureLength_, lhsOffsetsGm_, lhsOffsetBuf_);
        const auto rhsBroadcast = PrepareBroadcast<RhsTarget>(hasRhsOffset, rhsFeatureLength_, rhsOffsetsGm_, rhsOffsetBuf_);
        for (uint32_t bufferIndex = 0; bufferIndex < CSRBufferNum; ++bufferIndex) SetForBuffer(bufferIndex);
        uint64_t sourceRow = sourceRowBegin;
        uint32_t tileIndex = 0;
        // 对边进行遍历
        for (uint64_t edgeIndex = blockEdgeBegin_; edgeIndex < blockEdgeEnd_; ++tileIndex) {
            CopyIndices(edgeIndex);
            // tileEdgeCount 不能超过当前核处理的边界
            uint32_t tileEdgeCount = static_cast<uint32_t>(Min(blockEdgeEnd_ - edgeIndex, tileEdgeNum_));
            // tileEdgeCount 不能超过搬运边的边界
            if constexpr (HasDestinationOperand || HasEdgeMap) tileEdgeCount = static_cast<uint32_t>(Min(tileEdgeCount, ubEdgeEnd_ - edgeIndex));
            uint64_t tileSourceRowBegin = sourceRow;
            uint32_t tileSourceRowCount = 0;
            // 一次性计算多个源节点，统计每个源节点要计算多少条边
            uint32_t sourceRowEdgeEnds[CSRUbSourceRowNumMax];
            if constexpr (HasSourceOperand) {
                // 获得 indptr[u+1]
                while (GetSourceRowEdgeEnd(tileSourceRowBegin) <= edgeIndex) ++tileSourceRowBegin;
                // 源节点不能超出当前核处理的边界
                const uint64_t tileSourceRowEnd = Min(rowNum_ - 1, tileSourceRowBegin + tileSourceRowNum_ - 1);
                tileEdgeCount = static_cast<uint32_t>(Min(tileEdgeCount, GetSourceRowEdgeEnd(tileSourceRowEnd) - edgeIndex));
                uint64_t rowEnd;
                do {
                    rowEnd = GetSourceRowEdgeEnd(tileSourceRowBegin + tileSourceRowCount);
                    sourceRowEdgeEnds[tileSourceRowCount++] = static_cast<uint32_t>(Min(rowEnd, edgeIndex + tileEdgeCount) - edgeIndex);
                } while (rowEnd < edgeIndex + tileEdgeCount);
                sourceRow = tileSourceRowBegin + tileSourceRowCount - 1 + (rowEnd == edgeIndex + tileEdgeCount ? 1 : 0);
            }
            const uint32_t bufferSlot = tileIndex % CSRBufferNum;
            WaitForBuffer(bufferSlot);
            auto lhsTile = lhsLocal_[bufferSlot * lhsTileElements_];
            auto rhsTile = rhsLocal_[bufferSlot * rhsTileElements_];
            const uint32_t outputLocalOffset = BothOperandsUseSource ? tileSourceRowNum_ * localFeatureStride_ : 0;
            if (!OperationIsCopy()) CopyOperand<LhsTarget>(lhsTile, lhsGm_, lhsFeatureLength_, lhsOffsetBuf_, lhsBroadcast, edgeIndex, tileEdgeCount, tileSourceRowBegin, tileSourceRowCount);
            CopyOperand<RhsTarget>(rhsTile, rhsGm_, rhsFeatureLength_, rhsOffsetBuf_, rhsBroadcast, edgeIndex, tileEdgeCount, tileSourceRowBegin, tileSourceRowCount);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2ToVectorEvents_[bufferSlot]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVectorEvents_[bufferSlot]);
            // 输出会直接放在 rhsTile 里面
            auto outTile = rhsTile[outputLocalOffset];
            if constexpr (HasSourceOperand) {
                uint32_t sourceRowEdgeBegin = 0;
                // 依次对每个源节点进行计算
                for (uint32_t sourceRowIndex = 0; sourceRowIndex < tileSourceRowCount; ++sourceRowIndex) {
                    const uint32_t sourceRowEdgeEnd = sourceRowEdgeEnds[sourceRowIndex];
                    if (sourceRowEdgeEnd != sourceRowEdgeBegin) {
                        auto lhsSegment = lhsTile[sourceRowIndex * localFeatureStride_];
                        auto rhsSegment = rhsTile[BothOperandsUseSource ? sourceRowIndex * localFeatureStride_ : sourceRowEdgeBegin * localFeatureStride_];
                        ComputeTile(outTile[sourceRowEdgeBegin * localFeatureStride_], lhsSegment, rhsSegment, sourceRowEdgeEnd - sourceRowEdgeBegin);
                    }
                    sourceRowEdgeBegin = sourceRowEdgeEnd;
                }
            } else {
                ComputeTile(outTile, lhsTile, rhsTile, tileEdgeCount);
            }
            auto resultTile = outTile;
            if (OperationIsDot()) {
                resultTile = dotOutBuf_.Get<float>()[bufferSlot * tileDotOutElements];
<<<<<<< HEAD
                if (UseSplitDot()) {
                    auto high = dotSplitBuf_.Get<float>();
                    AscendC::LocalTensor<float> residualSum = high[DotSplitElements(tileEdgeNum_ * localFeatureStride_)];
                    SplitDotProducts(high, outTile, residualSum.ReinterpretCast<uint8_t>(), tileEdgeCount * localFeatureStride_);
                    DotReduce(resultTile, high, tileEdgeCount);
                    DotReduce(residualSum, outTile, tileEdgeCount);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(resultTile, resultTile, residualSum, tileEdgeCount * dotFeatureStride_);
                } else {
                    DotReduce(resultTile, outTile, tileEdgeCount);
                }
=======
                DotReduce(resultTile, outTile, tileEdgeCount);
>>>>>>> origin/950PR
            }
            if (OperationIsDot() && dotReduction_ == DotReduction::Scalar) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(dotScalarToMte3Event_);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(dotScalarToMte3Event_);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3Events_[bufferSlot]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vectorToMte3Events_[bufferSlot]);
            }
            const uint32_t outputWidth = OperationIsDot() ? dotFeatureCount_ : outFeatureLength_;
            const uint32_t outputStride = OperationIsDot() ? dotFeatureStride_ : localFeatureStride_;
            CopyOutputRows(resultTile, edgeIndex, tileEdgeCount, outputWidth, outputStride);
            SetForBuffer(bufferSlot);
            edgeIndex += tileEdgeCount;
        }
        for (uint32_t bufferIndex = 0; bufferIndex < CSRBufferNum; ++bufferIndex)
            WaitForBuffer(bufferIndex);
        AscendC::PipeBarrier<PIPE_ALL>();
        ReleaseEvents(pipe);
    }

private:
    __aicore__ inline uint32_t Align32(uint32_t byteCount) const { return (byteCount + 31U) & ~31U; }
    __aicore__ inline uint32_t AlignedFeature(uint32_t featureCount) const {
        return Align32(featureCount * sizeof(float)) / sizeof(float);
    }
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const { return lhs < rhs ? lhs : rhs; }
    __aicore__ inline void InitEvents(AscendC::TPipe &pipe) {
        if (OperationIsDot()) {
            dotVectorToScalarEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_S>());
            dotScalarToMte3Event_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::S_MTE3>());
        }
        for (uint32_t slot = 0; slot < CSRBufferNum; ++slot) {
            mte2ToVectorEvents_[slot] = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
            vectorToMte3Events_[slot] = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_MTE3>());
            mte3ToScalarEvents_[slot] = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE3_S>());
        }
        if constexpr (HasSourceOperand || HasDestinationOperand || HasEdgeMap) {
            mte2ToScalarMetadataEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_S>());
        }
        if constexpr (UseBroadcast) {
            mte2ToScalarOffsetsEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_S>());
            scalarToVectorOffsetsEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::S_V>());
            mte2ToVectorBroadcastEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
            vectorToMte2BroadcastEvent_ = static_cast<int32_t>(pipe.AllocEventID<AscendC::HardEvent::V_MTE2>());
        }
    }
    __aicore__ inline void ReleaseEvents(AscendC::TPipe &pipe) {
        if (OperationIsDot()) {
            pipe.ReleaseEventID<AscendC::HardEvent::V_S>(dotVectorToScalarEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::S_MTE3>(dotScalarToMte3Event_);
        }
        for (uint32_t slot = 0; slot < CSRBufferNum; ++slot) {
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(mte2ToVectorEvents_[slot]);
            pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(vectorToMte3Events_[slot]);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(mte3ToScalarEvents_[slot]);
        }
        if constexpr (HasSourceOperand || HasDestinationOperand || HasEdgeMap) {
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
        }
        if constexpr (UseBroadcast) {
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(mte2ToScalarOffsetsEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::S_V>(scalarToVectorOffsetsEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(mte2ToVectorBroadcastEvent_);
            pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(vectorToMte2BroadcastEvent_);
        }
    }
    __aicore__ inline void WaitForBuffer(uint32_t slot) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(mte3ToScalarEvents_[slot]);
    }
    // MTE3 写回完成后允许该槽被后续输入搬运覆盖，与 WaitForBuffer 配对。
    __aicore__ inline void SetForBuffer(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(mte3ToScalarEvents_[slot]);
    }
    __aicore__ inline void CopyIndices(uint64_t edgeIndex) {
        if constexpr (HasDestinationOperand || HasEdgeMap) {
            if (edgeIndex < ubEdgeBegin_ || edgeIndex >= ubEdgeEnd_) {
                ubEdgeBegin_ = edgeIndex;
                ubEdgeEnd_ = Min(blockEdgeEnd_, edgeIndex + ubEdgeIndexNum_);
                const AscendC::DataCopyExtParams copyParams = {1, static_cast<uint32_t>((ubEdgeEnd_ - edgeIndex) * sizeof(IdType)), 0, 0, 0};
                const AscendC::DataCopyPadExtParams<IdType> padParams = {false, 0, 0, 0};
                if constexpr (HasDestinationOperand) AscendC::DataCopyPad(indicesLocal_, indicesGm_[edgeIndex], copyParams, padParams);
                if constexpr (HasEdgeMap) AscendC::DataCopyPad(edgeMapLocal_, edgeMapGm_[edgeIndex], copyParams, padParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
            }
        }
    }
    // 对于源节点行 u 的边范围，返回 indptr[u+1]
    __aicore__ inline uint64_t GetSourceRowEdgeEnd(uint64_t sourceRow) {
        const uint64_t indptrIndex = sourceRow + 1;
        if (indptrIndex < indptrCacheBegin_ || indptrIndex >= indptrCacheEnd_) {
            indptrCacheBegin_ = indptrIndex / CSRUbIndptrElementNum * CSRUbIndptrElementNum;
            indptrCacheEnd_ = Min(rowNum_ + 1, indptrCacheBegin_ + CSRUbIndptrElementNum);
            const AscendC::DataCopyExtParams copyParams = {1, static_cast<uint32_t>((indptrCacheEnd_ - indptrCacheBegin_) * sizeof(IdType)), 0, 0, 0};
            AscendC::DataCopyPad(indptrLocal_, indptrGm_[indptrCacheBegin_], copyParams, AscendC::DataCopyPadExtParams<IdType>{false, 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarMetadataEvent_);
        }
        return static_cast<uint64_t>(indptrLocal_.GetValue(indptrIndex - indptrCacheBegin_));
    }
    template <uint32_t Target>
    // 返回特征向量所对应的行号
    __aicore__ inline uint64_t GetFeatureRow(uint64_t edgeIndex, uint32_t rowIndex, uint64_t tileSourceRowBegin) {
        if constexpr (Target == 0) {
            return tileSourceRowBegin + rowIndex;
        } else if constexpr (Target == 1) {
            if constexpr (HasEdgeMap) {
                return static_cast<uint64_t>(edgeMapLocal_.GetValue(edgeIndex - ubEdgeBegin_ + rowIndex));
            } else {
                return edgeIndex + rowIndex;
            }
        } else {
            return static_cast<uint64_t>(indicesLocal_.GetValue(edgeIndex - ubEdgeBegin_ + rowIndex));
        }
    }
    __aicore__ inline void CopyFeatureRow(const AscendC::LocalTensor<float> &localData, const AscendC::GlobalTensor<float> &globalData, uint64_t globalElementOffset, uint32_t featureCount, uint32_t localRowStride) {
        const uint32_t paddingElements = localRowStride - featureCount;
        AscendC::DataCopyPad(localData, globalData[globalElementOffset], AscendC::DataCopyExtParams{1, featureCount * static_cast<uint32_t>(sizeof(float)), 0, 0, 0}, AscendC::DataCopyPadExtParams<float>{paddingElements != 0, 0, static_cast<uint8_t>(paddingElements), 0});
    }
    // 将所选实体行的完整输入特征搬入 UB。
    template <uint32_t Target>
    __aicore__ inline void CopyInFeatures(const AscendC::LocalTensor<float> &localData, const AscendC::GlobalTensor<float> &globalData, uint32_t inputFeatureSize, uint64_t edgeIndex, uint32_t rowCount, uint64_t tileSourceRowBegin) {
        const uint32_t localRowStride = AlignedFeature(inputFeatureSize);
        if constexpr (Target == 0 || (Target == 1 && !HasEdgeMap)) {
            const uint64_t featureRowBegin = Target == 0 ? tileSourceRowBegin : edgeIndex;
            const uint32_t rowBytes = inputFeatureSize * sizeof(float);
            const uint8_t rightPadding = static_cast<uint8_t>(localRowStride - inputFeatureSize);
            const bool contiguousRows = rightPadding == 0;
            const uint16_t blockCount = contiguousRows ? 1 : static_cast<uint16_t>(rowCount);
            const uint32_t blockBytes = contiguousRows ? rowCount * rowBytes : rowBytes;
            AscendC::DataCopyPad(localData, globalData[featureRowBegin * inputFeatureSize], AscendC::DataCopyExtParams{blockCount, blockBytes, 0, 0, 0}, AscendC::DataCopyPadExtParams<float>{rightPadding != 0, 0, rightPadding, 0});
            return;
        }
        uint32_t rowIndex = 0;
        for (; rowIndex + 4 <= rowCount; rowIndex += 4) {
            const uint64_t row0 = GetFeatureRow<Target>(edgeIndex, rowIndex, tileSourceRowBegin);
            CopyFeatureRow(localData[rowIndex * localRowStride], globalData, row0 * inputFeatureSize, inputFeatureSize, localRowStride);
            const uint64_t row1 = GetFeatureRow<Target>(edgeIndex, rowIndex + 1, tileSourceRowBegin);
            CopyFeatureRow(localData[(rowIndex + 1) * localRowStride], globalData, row1 * inputFeatureSize, inputFeatureSize, localRowStride);
            const uint64_t row2 = GetFeatureRow<Target>(edgeIndex, rowIndex + 2, tileSourceRowBegin);
            CopyFeatureRow(localData[(rowIndex + 2) * localRowStride], globalData, row2 * inputFeatureSize, inputFeatureSize, localRowStride);
            const uint64_t row3 = GetFeatureRow<Target>(edgeIndex, rowIndex + 3, tileSourceRowBegin);
            CopyFeatureRow(localData[(rowIndex + 3) * localRowStride], globalData, row3 * inputFeatureSize, inputFeatureSize, localRowStride);
        }
        for (; rowIndex < rowCount; ++rowIndex) {
            const uint64_t featureRowBegin = GetFeatureRow<Target>(edgeIndex, rowIndex, tileSourceRowBegin);
            CopyFeatureRow(localData[rowIndex * localRowStride], globalData, featureRowBegin * inputFeatureSize, inputFeatureSize, localRowStride);
        }
    }

    template <uint32_t Target>
    __aicore__ inline void CopyInPaddedDotFeatures(const AscendC::LocalTensor<float> &localData, const AscendC::GlobalTensor<float> &globalData, uint32_t inputFeatureSize, uint64_t edgeIndex, uint32_t rowCount, uint64_t tileSourceRowBegin) {
        const AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(dotFeatureCount_), dotReduceLength_ * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<float> padParams{true, 0, static_cast<uint8_t>(dotGroupStride_ - dotReduceLength_), 0};
        if constexpr (Target == 0 || (Target == 1 && !HasEdgeMap)) {
            if (rowCount > 1) {
                // 950 DMA 按行循环，每行内仍按归约组搬运并补零。行步长单位为字节。
                const uint64_t firstRow = Target == 0 ? tileSourceRowBegin : edgeIndex;
                const AscendC::LoopModeParams rows{rowCount, 1, inputFeatureSize * sizeof(float), localFeatureStride_ * sizeof(float), 0, 0};
                AscendC::SetLoopModePara(rows, AscendC::DataCopyMVType::OUT_TO_UB);
                AscendC::DataCopyPad(localData, globalData[firstRow * inputFeatureSize], copyParams, padParams);
                AscendC::ResetLoopModePara(AscendC::DataCopyMVType::OUT_TO_UB);
                return;
            }
        }
        for (uint32_t rowIndex = 0; rowIndex < rowCount; ++rowIndex) {
            const uint64_t row = GetFeatureRow<Target>(edgeIndex, rowIndex, tileSourceRowBegin);
            AscendC::DataCopyPad(localData[rowIndex * localFeatureStride_], globalData[row * inputFeatureSize], copyParams, padParams);
        }
    }

    // 普通算子的 offset 按元素给出；dot 按规约组给出，需要在 UB 中展开。
    __aicore__ inline void CopyOffsets(const AscendC::GlobalTensor<int64_t> &offsets, const AscendC::LocalTensor<int64_t> &elements, uint32_t gatherCount) {
        uint32_t count = outFeatureLength_;
        if (dotReduceLength_ > 1) {
            count = outFeatureLength_ / dotReduceLength_;
        }
        AscendC::DataCopyPad(elements, offsets, AscendC::DataCopyExtParams{1, count * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0}, AscendC::DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarOffsetsEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(mte2ToScalarOffsetsEvent_);

        if (dotGroupStride_ == 1) return;
        // 逆序展开组偏移。填充位置读组首，归约 mask 会跳过这些位置。
        for (uint32_t i = gatherCount; i > 0; --i) {
            const uint32_t pos = i - 1;
            const int64_t group = elements.GetValue(pos / dotGroupStride_);
            const uint32_t lane = pos % dotGroupStride_;
            elements.SetValue(pos, group * dotReduceLength_ + (lane < dotReduceLength_ ? lane : 0));
        }
    }

    enum class BroadcastMode { None, Gather, ScalarDma };

    template <uint32_t Target>
    __aicore__ inline BroadcastMode PrepareBroadcast(bool hasOffset, uint32_t inputFeatureSize, const AscendC::GlobalTensor<int64_t> &offsets, AscendC::TBuf<AscendC::TPosition::VECCALC> &offsetBuf) {
        if constexpr (!UseBroadcast) return BroadcastMode::None;
        // 广播只扩展长度为 1 的轴。元素数相同的一侧可直接搬入计算缓冲区。
        if (inputFeatureSize == outFeatureLength_) return BroadcastMode::None;
        if constexpr (Target == 0 || (Target == 1 && !HasEdgeMap)) {
            if (inputFeatureSize == 1 && dotGroupStride_ == 1) {
                // 输入在本次 kernel 内只读，每核在首次 NDDMA 前刷新一次缓存。
                if ASCEND_IS_AIV { AscendC::NdDmaDci(); }
                return BroadcastMode::ScalarDma;
            }
        }
        // 将 offsets 单位从元素转换为字节
        const uint32_t gatherCount = dotGroupStride_ != dotReduceLength_ ? localFeatureStride_ : outFeatureLength_;
        auto byteOffsets = offsetBuf.Get<int32_t>();
        if (hasOffset) {
            auto elements = offsetBuf.Get<int64_t>();
            CopyOffsets(offsets, elements, gatherCount);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(scalarToVectorOffsetsEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(scalarToVectorOffsetsEvent_);

            // 借用尚未搬入特征的 lhs UB 缓冲区，取每个 int64 偏移的低 32 位。
            auto elementOffsets = lhsLocal_.ReinterpretCast<int32_t>();
            uint64_t retainedCount = 0;
            AscendC::GatherMask(elementOffsets, elements.ReinterpretCast<int32_t>(), uint8_t{1}, true, 2 * gatherCount, AscendC::GatherMaskParams{1, 1, 8, 0}, retainedCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(byteOffsets, elementOffsets, static_cast<int32_t>(sizeof(float)), gatherCount);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vectorToMte2BroadcastEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vectorToMte2BroadcastEvent_);
        } else {
            AscendC::Duplicate(byteOffsets, int32_t{0}, gatherCount);
        }
        return BroadcastMode::Gather;
    }

    template <uint32_t Target>
    __aicore__ inline void CopyOperand(const AscendC::LocalTensor<float> &localData, const AscendC::GlobalTensor<float> &globalData, uint32_t inputFeatureSize, AscendC::TBuf<AscendC::TPosition::VECCALC> &offsetBuf, BroadcastMode broadcast, uint64_t edgeIndex, uint32_t edgeCount, uint64_t tileSourceRowBegin, uint32_t tileSourceRowCount) {
        const uint32_t rowCount = Target == 0 ? tileSourceRowCount : edgeCount;
        if constexpr (UseBroadcast) {
            if (broadcast == BroadcastMode::ScalarDma) {
                const uint64_t firstRow = Target == 0 ? tileSourceRowBegin : edgeIndex;
                // 内层重复同一个标量，外层前进一个 GM 元素；UB 行尾按原布局补零。
                const uint8_t rightPad = static_cast<uint8_t>(localFeatureStride_ - outFeatureLength_);
                const AscendC::NdDmaLoopInfo<2> loops{{0, 1}, {1, localFeatureStride_},
                    {outFeatureLength_, rowCount}, {0, 0}, {rightPad, 0}};
                AscendC::DataCopy<float, 2>(localData, globalData[firstRow], AscendC::NdDmaParams<float, 2>{loops, 0.0F});
                return;
            }
            if (broadcast == BroadcastMode::Gather) {
                auto temp = broadcastTempBuf_.Get<float>();
                const uint32_t inputStride = AlignedFeature(inputFeatureSize);
                CopyInFeatures<Target>(temp, globalData, inputFeatureSize, edgeIndex, rowCount, tileSourceRowBegin);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2ToVectorBroadcastEvent_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVectorBroadcastEvent_);
                const uint32_t gatherCount = dotGroupStride_ != dotReduceLength_ ? localFeatureStride_ : outFeatureLength_;
                if (gatherCount != localFeatureStride_) {
                    AscendC::Duplicate(localData, 0.0F, rowCount * localFeatureStride_);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                auto byteOffsets = offsetBuf.Get<uint32_t>();
                for (uint32_t i = 0; i < rowCount; ++i) {
                    AscendC::Gather(localData[i * localFeatureStride_], temp[i * inputStride], byteOffsets, 0, gatherCount);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vectorToMte2BroadcastEvent_);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vectorToMte2BroadcastEvent_);
                return;
            }
        }
        if (dotGroupStride_ != dotReduceLength_) {
            CopyInPaddedDotFeatures<Target>(localData, globalData, inputFeatureSize, edgeIndex, rowCount, tileSourceRowBegin);
        } else {
            CopyInFeatures<Target>(localData, globalData, inputFeatureSize, edgeIndex, rowCount, tileSourceRowBegin);
        }
    }

    __aicore__ inline bool OperationIsCopy() const {
        return operation_ == SDDMMCsrOp::CopyLhs || operation_ == SDDMMCsrOp::CopyRhs;
    }
    __aicore__ inline bool OperationIsDot() const {
        return operation_ == SDDMMCsrOp::Dot;
    }
    __aicore__ inline void VectorCompute(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &lhs, const AscendC::LocalTensor<float> &rhs, uint32_t count) {
        const auto left = SwapInputsHs ? rhs : lhs;
        const auto right = SwapInputsHs ? lhs : rhs;
        switch (operation_) {
            case SDDMMCsrOp::Sub: AscendC::Sub(out, left, right, count); break;
            case SDDMMCsrOp::Mul:
            case SDDMMCsrOp::Dot: AscendC::Mul(out, left, right, count); break;
            case SDDMMCsrOp::Div: AscendC::Div(out, left, right, count); break;
            default: AscendC::Add(out, left, right, count); break;
        }
    }
    __aicore__ inline void VectorCompute(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &lhs, const AscendC::LocalTensor<float> &rhs, uint32_t mask, uint8_t repeats, AscendC::BinaryRepeatParams params) {
        const auto left = SwapInputsHs ? rhs : lhs;
        const auto right = SwapInputsHs ? lhs : rhs;
        if constexpr (SwapInputsHs) {
            const uint8_t saved = params.src0RepStride;
            params.src0RepStride = params.src1RepStride;
            params.src1RepStride = saved;
        }
        switch (operation_) {
            case SDDMMCsrOp::Sub: AscendC::Sub<float, false>(out, left, right, mask, repeats, params); break;
            case SDDMMCsrOp::Mul:
            case SDDMMCsrOp::Dot: AscendC::Mul<float, false>(out, left, right, mask, repeats, params); break;
            case SDDMMCsrOp::Div: AscendC::Div<float, false>(out, left, right, mask, repeats, params); break;
            default: AscendC::Add<float, false>(out, left, right, mask, repeats, params); break;
        }
    }
    __aicore__ inline void ComputeTile(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &lhs, const AscendC::LocalTensor<float> &rhs, uint32_t edgeCount) {
        if (OperationIsCopy()) {
            if constexpr (BothOperandsUseSource) {
                for (uint32_t i = 0; i < edgeCount; ++i) {
                    AscendC::DataCopy(out[i * localFeatureStride_], rhs, localFeatureStride_);
                }
            }
            return;
        }
        if constexpr (!HasSourceOperand) {
            VectorCompute(out, lhs, rhs, edgeCount * localFeatureStride_);
            return;
        }
        const uint32_t computeLength = dotGroupStride_ != dotReduceLength_ ? localFeatureStride_ : outFeatureLength_;
        // 有源节点时，需要设置 repeat，BinaryRepeatParams里面的参数类型都是 uint8_t，stride 不能超过 255 个块。
        if (localFeatureStride_ / 8 < 256) {
            const uint8_t strideBlocks = static_cast<uint8_t>(localFeatureStride_ / 8);
            const AscendC::BinaryRepeatParams repeatParams = {1, 1, 1, strideBlocks, 0, static_cast<uint8_t>(BothOperandsUseSource ? 0 : strideBlocks)};
            AscendC::SetMaskNorm();
            AscendC::SetVectorMask<float>(static_cast<int32_t>(computeLength < 64 ? computeLength : 64));
            const uint32_t fullVectorFeatures = computeLength / 64 * 64;
            for (uint32_t featureIndex = 0; featureIndex < fullVectorFeatures; featureIndex += 64) {
                VectorCompute(out[featureIndex], lhs[featureIndex], rhs[featureIndex], 64, static_cast<uint8_t>(edgeCount), repeatParams);
            }
            const uint32_t tailFeatures = computeLength - fullVectorFeatures;
            if (tailFeatures != 0) {
                if (fullVectorFeatures != 0) AscendC::SetVectorMask<float>(static_cast<int32_t>(tailFeatures));
                VectorCompute(out[fullVectorFeatures], lhs[fullVectorFeatures], rhs[fullVectorFeatures], tailFeatures, static_cast<uint8_t>(edgeCount), repeatParams);
                if (fullVectorFeatures != 0) AscendC::SetVectorMask<float>(64);
            }
            return;
        }
        for (uint32_t i = 0; i < edgeCount; ++i) {
            VectorCompute(out[i * localFeatureStride_], lhs, rhs[BothOperandsUseSource ? 0 : i * localFeatureStride_], computeLength);
        }
    }
    __aicore__ inline uint64_t GetOutputEdge(uint64_t edgeIndex, uint32_t row) const {
        if constexpr (HasEdgeMap) return static_cast<uint64_t>(edgeMapLocal_.GetValue(edgeIndex - ubEdgeBegin_ + row));
        return edgeIndex + row;
    }
    static constexpr uint32_t FloatsPerBlock = CSRBlockBytes / sizeof(float);
    enum class DotReduction { Scalar, Strided, Packed };

<<<<<<< HEAD
    // 长向量相消时，分开归约乘积的高位和余量，减少求和中的舍入误差。
    static constexpr uint32_t dotSplitMinLength = 32;

    // CompareScalar 按 64 个 FP32 元素生成掩码，掩码空间随后复用为余量和。
    __aicore__ inline uint32_t DotSplitElements(uint32_t count) {
        return (count + 63) / 64 * 64;
    }

    __aicore__ inline uint32_t DotSplitBytes(uint32_t count, uint32_t outputElements) {
        const uint32_t maskBytes = (count + 255) / 256 * 32;
        const uint32_t outputBytes = outputElements * sizeof(float);
        return DotSplitElements(count) * sizeof(float) + (maskBytes > outputBytes ? maskBytes : outputBytes);
    }

    __aicore__ inline void SplitDotProducts(
        const AscendC::LocalTensor<float>& high, const AscendC::LocalTensor<float>& products,
        const AscendC::LocalTensor<uint8_t>& finite, uint32_t count) {
        // 非有限值完整保留在余量中，避免 inf - inf 产生 NaN。
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(high, products, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(finite, high, 3.402823466e38f, AscendC::CMPMODE::LE, DotSplitElements(count));
        AscendC::PipeBarrier<PIPE_V>();

        // 截断尾数的低 12 位，保留符号、指数和 12 位有效数字。
        constexpr uint32_t lowBits = 12;
        auto bits = high.ReinterpretCast<uint32_t>();
        AscendC::ShiftRight(bits, products.ReinterpretCast<uint32_t>(), lowBits, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(bits, bits, lowBits, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(high, finite, high, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(products, products, high, count);
    }

    __aicore__ inline bool UseSplitDot() const {
        return dotReduction_ != DotReduction::Scalar && dotReduceLength_ >= dotSplitMinLength;
    }
=======
>>>>>>> origin/950PR

    // 同时归约多行。group 是该和在输出行中的列号，输入从当前组的第一个乘积开始。
    template <bool Packed>
    __aicore__ inline void ReduceDotVectors(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &products, uint32_t group, uint32_t dotReduceLength, uint32_t repeatTime, uint32_t inputStrideBlocks, uint32_t outputStride) {
        AscendC::WholeReduceSum<float, true>(out[group], products, Min(dotReduceLength, CSRDotReduceRepeatFloats), repeatTime, outputStride, 1, inputStrideBlocks);
        if (dotReduceLength <= CSRDotReduceRepeatFloats) return;
        auto temp = dotTempBuf_.Get<float>();
        const uint32_t floatIndex = group % FloatsPerBlock;
        // 对于 packed 模式，可能一次性无法将所有的 dotReduceLength 归约完，需要分批次进行，然后相加。
        for (uint32_t offset = CSRDotReduceRepeatFloats; offset < dotReduceLength; offset += CSRDotReduceRepeatFloats) {
            const uint32_t reduceLength = static_cast<uint32_t>(Min(dotReduceLength - offset, CSRDotReduceRepeatFloats));
            AscendC::WholeReduceSum<float, true>(temp[floatIndex], products[offset], reduceLength, repeatTime, Packed ? 1 : FloatsPerBlock, 1, inputStrideBlocks);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (Packed) {
                AscendC::Add(out, out, temp, repeatTime);
                if (offset + CSRDotReduceRepeatFloats >= dotReduceLength) return;
            } else {
                // Add 需要块对齐的起点，只累加每行中属于当前组的一个元素。
                uint64_t mask[2] = {1ULL << floatIndex, 0};
                const uint8_t stride = static_cast<uint8_t>(outputStride / FloatsPerBlock);
                auto block = out[group - floatIndex];
                AscendC::Add<float, true>(block, block, temp, mask, repeatTime, AscendC::BinaryRepeatParams{1, 1, 1, stride, stride, 1});
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void DotReduce(const AscendC::LocalTensor<float> &out, const AscendC::LocalTensor<float> &products, uint32_t edgeCount) {
        if (dotReduction_ == DotReduction::Scalar) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(dotVectorToScalarEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(dotVectorToScalarEvent_);
        } else {
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (dotReduction_ == DotReduction::Packed) {
            uint32_t remainingReduce = edgeCount * dotFeatureCount_;
            // 单组的下一次 repeat 跳到下一行，多组的下一次 repeat 跳到下一组。
            const uint32_t inputStride = dotFeatureCount_ == 1 ? localFeatureStride_ : dotGroupStride_;
            const uint32_t inputStrideBlocks = inputStride / FloatsPerBlock;
            // 一次最多 255 个 repeat，取 8 的倍数使下一批 Add 的起点对齐。
            constexpr uint32_t reduceBatchSize = 255 / FloatsPerBlock * FloatsPerBlock;
            uint32_t begin = 0;
            while (remainingReduce > 255) {
                ReduceDotVectors<true>(out[begin], products[begin * inputStride], 0, dotReduceLength_, reduceBatchSize, inputStrideBlocks, 1);
                AscendC::PipeBarrier<PIPE_V>();
                remainingReduce -= reduceBatchSize;
                begin += reduceBatchSize;
            }
            ReduceDotVectors<true>(out[begin], products[begin * inputStride], 0, dotReduceLength_, remainingReduce, inputStrideBlocks, 1);
            return;
        }
        for (uint32_t group = 0; group < dotFeatureCount_; ++group) {
            const uint32_t inputOffset = group * dotGroupStride_;
            if (dotReduction_ == DotReduction::Strided) {
                ReduceDotVectors<false>(out, products[inputOffset], group, dotReduceLength_, edgeCount, localFeatureStride_ / FloatsPerBlock, dotFeatureStride_);
            } else {
                for (uint32_t row = 0; row < edgeCount; ++row) {
                    const uint32_t begin = row * localFeatureStride_ + inputOffset;
                    float sum = 0;
                    for (uint32_t k = 0; k < dotReduceLength_; ++k) sum += products.GetValue(begin + k);
                    out.SetValue(row * dotFeatureStride_ + group, sum);
                }
            }
        }
    }
    __aicore__ inline void CopyOutputRows(const AscendC::LocalTensor<float> &data, uint64_t edgeIndex, uint32_t edgeCount, uint32_t width, uint32_t stride) {
        const uint32_t rowBytes = width * sizeof(float);
        if constexpr (!HasEdgeMap) {
            const AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(edgeCount), rowBytes, 0, 0, 0};
            auto dst = outGm_[edgeIndex * width];
            if (width == stride) {
                AscendC::DataCopyPad<float, AscendC::PaddingMode::Compact>(dst, data, copyParams);
            } else {
                AscendC::DataCopyPad(dst, data, copyParams);
            }
        } else {
            for (uint32_t row = 0; row < edgeCount; ++row) {
                AscendC::DataCopyPad(outGm_[GetOutputEdge(edgeIndex, row) * width], data[row * stride], AscendC::DataCopyExtParams{1, rowBytes, 0, 0, 0});
            }
        }
    }

    AscendC::GlobalTensor<float> lhsGm_, rhsGm_, outGm_;
    AscendC::GlobalTensor<IdType> indptrGm_, indicesGm_, edgeMapGm_;
    AscendC::GlobalTensor<int64_t> lhsOffsetsGm_, rhsOffsetsGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lhsBuf_, rhsBuf_, indptrBuf_, indicesBuf_, edgeMapBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> broadcastTempBuf_, lhsOffsetBuf_, rhsOffsetBuf_;
    AscendC::LocalTensor<float> lhsLocal_, rhsLocal_;
    AscendC::LocalTensor<IdType> indptrLocal_, indicesLocal_, edgeMapLocal_;
    uint64_t rowNum_, blockEdgeBegin_, blockEdgeEnd_;
    uint64_t ubEdgeBegin_ = 0, ubEdgeEnd_ = 0;  // 一次性无法将边所有 indice Copy 进去，每次只能 Copy 一部分
    uint64_t indptrCacheBegin_ = 0, indptrCacheEnd_ = 0;  // 一次性无法将边所有 indptr Copy 进去，每次只能 Copy 一部分
    uint32_t tileEdgeNum_;          // 单个计算 tile 的最大边数。
    uint32_t tileSourceRowNum_;    // 单个 tile 可加载的最大源节点行数。
    uint32_t outFeatureLength_;     // 每条边逐元素计算的长度，dot 归约之前的长度。
    uint32_t localFeatureStride_;   // UB 中完整特征行对齐后的步长。
    uint32_t lhsFeatureLength_, rhsFeatureLength_;
    uint32_t lhsTileElements_, rhsTileElements_;  // 每个双缓冲槽占用的元素数。
    uint32_t ubEdgeIndexNum_;         // 一次缓存 indices/edge_map 的最大边数。
    int32_t mte2ToVectorEvents_[CSRBufferNum];
    int32_t vectorToMte3Events_[CSRBufferNum];
    int32_t mte3ToScalarEvents_[CSRBufferNum];
    int32_t mte2ToScalarMetadataEvent_;
    int32_t mte2ToScalarOffsetsEvent_, scalarToVectorOffsetsEvent_;
    int32_t mte2ToVectorBroadcastEvent_, vectorToMte2BroadcastEvent_;
    SDDMMCsrOp operation_;
    uint32_t dotReduceLength_, dotGroupStride_, tileDotOutElements, dotFeatureCount_, dotFeatureStride_;
    DotReduction dotReduction_;
<<<<<<< HEAD
    AscendC::TBuf<AscendC::TPosition::VECCALC> dotOutBuf_, dotTempBuf_, dotSplitBuf_;
=======
    AscendC::TBuf<AscendC::TPosition::VECCALC> dotOutBuf_, dotTempBuf_;
>>>>>>> origin/950PR
    int32_t dotVectorToScalarEvent_, dotScalarToMte3Event_;
};

#define SDDMMCSR_ENTRY(Name, IdType, LhsTarget, RhsTarget, UseBroadcast, HasEdgeMap) \
  extern "C" __global__ __aicore__ void Name(GM_ADDR indptr, GM_ADDR indices, GM_ADDR lhs, GM_ADDR rhs, GM_ADDR edgeMap, GM_ADDR lhsOffset, GM_ADDR rhsOffset, GM_ADDR out, GM_ADDR tiling) { \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); \
    SDDMMCsrTilingData tilingData; \
    AscendC::GlobalTensor<uint32_t> tilingGm; \
    tilingGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tiling)); \
    auto* words = reinterpret_cast<uint32_t*>(&tilingData); \
    for (uint32_t i = 0; i < sizeof(tilingData) / sizeof(uint32_t); ++i) \
      words[i] = tilingGm.GetValue(i); \
    AscendC::TPipe pipe; \
    SDDMMCsrKernel<IdType, LhsTarget, RhsTarget, UseBroadcast, HasEdgeMap> kernel; \
    kernel.Run(pipe, indptr, indices, lhs, rhs, edgeMap, lhsOffset, rhsOffset, out, tilingData); \
  }

#define SDDMMCSR_F32_ENTRIES(Key, Lhs, Rhs, Bcast, Map) \
  SDDMMCSR_ENTRY(sddmm_csr_f32_i32_##Key, int32_t, Lhs, Rhs, Bcast, Map) \
  SDDMMCSR_ENTRY(sddmm_csr_f32_i64_##Key, int64_t, Lhs, Rhs, Bcast, Map)
SDDMMCSR_FOR_EACH_KEY(SDDMMCSR_F32_ENTRIES)

#undef SDDMMCSR_F32_ENTRIES
#undef SDDMMCSR_ENTRY
