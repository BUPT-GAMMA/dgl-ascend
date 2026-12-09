#ifndef DGL_ARRAY_ASCEND_CSR_KERNEL_UTILS_H_
#define DGL_ARRAY_ASCEND_CSR_KERNEL_UTILS_H_

#include "kernel_operator.h"

namespace csr_kernel {
using namespace AscendC;

// Order the named producer and consumer pipelines before reusing local memory.
// All four kernels reserve event 0 for these immediate set/wait pairs.
template <HardEvent event>
__aicore__ inline void SyncPipe() {
  SetFlag<event>(0);
  WaitFlag<event>(0);
}

template <typename T>
__aicore__ inline void Load(LocalTensor<T> dst, GlobalTensor<T> src,
                            uint64_t offset, uint32_t count) {
  DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
  DataCopyPadExtParams<T> pad{false, 0, 0, 0};
  DataCopyPad(dst, src[offset], copy, pad);
}

// Copy exactly count elements: adjacent cores may own parts of one DMA block.
template <typename T>
__aicore__ inline void Store(GlobalTensor<T> dst, uint64_t offset,
                             LocalTensor<T> src, uint32_t count) {
  DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
  DataCopyPad(dst[offset], src, copy);
}

template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR address) {
  GlobalTensor<T> tensor;
  tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
  return tensor;
}

template <typename T>
__aicore__ inline LocalTensor<T> Buffer(TPipe& pipe, TBuf<TPosition::VECCALC>& buf,
                                        uint32_t count) {
  pipe.InitBuffer(buf, count * sizeof(T));
  return buf.Get<T>();
}

// CSRToCOO and CSRTranspose traverse increasing edge positions. Cache nearby
// pointers in UB and jump over long runs of empty rows by binary search.
template <typename T>
class RowCursor {
 public:
  __aicore__ inline RowCursor(GM_ADDR ptr, uint64_t rows, LocalTensor<T> tile)
      : ptr_(Global<T>(ptr)), rows_(rows), tile_(tile) {}

  __aicore__ inline void Start(uint64_t row) {
    base_ = row_ = row;
    limit_ = rows_ - row < 256 ? rows_ : row + 256;
    SyncPipe<HardEvent::S_MTE2>();
    Load(tile_, ptr_, row, static_cast<uint32_t>(limit_ - row + 1));
    SyncPipe<HardEvent::MTE2_S>();
    end = tile_.GetValue(1);
  }

  __aicore__ inline uint64_t Seek(uint64_t edge) {
    if (edge < end) return row_;
    if (row_ + 1 < limit_) {
      ++row_;
      end = tile_.GetValue(row_ + 1 - base_);
      if (edge < end) return row_;
      if (static_cast<uint64_t>(tile_.GetValue(limit_ - base_)) > edge) {
        uint32_t lo = row_ - base_, hi = limit_ - base_ - 1;
        while (lo < hi) {
          const uint32_t mid = (lo + hi) / 2;
          if (static_cast<uint64_t>(tile_.GetValue(mid + 1)) <= edge) lo = mid + 1;
          else hi = mid;
        }
        row_ = base_ + lo;
        end = tile_.GetValue(lo + 1);
        return row_;
      }
    }
    uint64_t lo = limit_, hi = rows_;
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2;
      if (static_cast<uint64_t>(ptr_.GetValue(mid + 1)) <= edge) lo = mid + 1;
      else hi = mid;
    }
    Start(lo);
    return lo;
  }
  uint64_t end = 0;

 private:
  GlobalTensor<T> ptr_;
  uint64_t rows_, row_ = 0, base_ = 0, limit_ = 0;
  LocalTensor<T> tile_;
};

}  // namespace csr_kernel
#endif  // DGL_ARRAY_ASCEND_CSR_KERNEL_UTILS_H_
