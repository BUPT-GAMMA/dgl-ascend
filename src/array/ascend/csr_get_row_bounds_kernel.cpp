#include "kernel_operator.h"

using namespace AscendC;

namespace {

// Return {begin, end - begin} when 0 <= begin <= end <= nnz. Otherwise,
// set result[0] to -1 so the host rejects the row before creating a view.
template <typename T>
__aicore__ inline void CheckBounds(GM_ADDR pair, GM_ADDR result, int64_t nnz) {
  constexpr uint32_t kDmaBlockBytes = 32;
  constexpr uint32_t kNumBounds = 2;
  GlobalTensor<T> input, output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pair), kNumBounds);
  output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(result), kNumBounds);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510)
  // This single-row kernel owns one UB block and a single event per pipe.
  InitSocState();
  LocalTensor<T> bounds(TPosition::VECCALC, 0, kDmaBlockBytes / sizeof(T));
  const DataCopyExtParams params{1, kNumBounds * sizeof(T), 0, 0, 0};
  T begin, end;
  if ((reinterpret_cast<uint64_t>(pair) & (sizeof(T) - 1)) == 0) {
    begin = input.GetValue(0);
    end = input.GetValue(1);
  } else {
    // An external CSR view need not align its first element for scalar GM loads.
    DataCopyPad(bounds, input, params, DataCopyPadExtParams<T>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    begin = bounds.GetValue(0);
    end = bounds.GetValue(1);
  }
  const bool valid = begin >= 0 && end >= begin && end <= nnz;
  bounds.SetValue(0, valid ? begin : static_cast<T>(-1));
  bounds.SetValue(1, valid ? end - begin : end);
  constexpr event_t checked = EVENT_ID0;
#else
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, kDmaBlockBytes);
  auto bounds = buf.Get<T>();
  const DataCopyExtParams params{1, kNumBounds * sizeof(T), 0, 0, 0};
  DataCopyPad(bounds, input, params, DataCopyPadExtParams<T>{false, 0, 0, 0});
  const auto loaded = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
  SetFlag<HardEvent::MTE2_S>(loaded);
  WaitFlag<HardEvent::MTE2_S>(loaded);

  const T begin = bounds.GetValue(0);
  const T end = bounds.GetValue(1);
  if (begin < 0 || end < begin || end > nnz) {
    bounds.SetValue(0, static_cast<T>(-1));
  } else {
    bounds.SetValue(1, end - begin);
  }
  const auto checked = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
#endif
  SetFlag<HardEvent::S_MTE3>(checked);
  WaitFlag<HardEvent::S_MTE3>(checked);
  DataCopyPad(output, bounds, params);
}

}  // namespace

// Process one row on a single AIV using the index width of the input CSR.
extern "C" __global__ __aicore__ void csr_get_row_bounds(
    GM_ADDR pair, GM_ADDR result, int64_t nnz, uint32_t id_bytes) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (id_bytes == sizeof(int32_t)) {
    CheckBounds<int32_t>(pair, result, nnz);
  } else {
    CheckBounds<int64_t>(pair, result, nnz);
  }
}
