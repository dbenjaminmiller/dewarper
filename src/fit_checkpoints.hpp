#pragma once
#include "dewarper/page_geometry.hpp"
#include <mutex>

namespace dewarper::detail {
class FitCheckpoints {
  public:
    explicit FitCheckpoints(const FitCheckpoint &callback) : callback_(callback) {}
    void operator()() const {
        if (callback_) {
            std::lock_guard<std::mutex> lock(mutex_);
            callback_();
        }
    }

  private:
    const FitCheckpoint &callback_;
    mutable std::mutex mutex_;
};
} // namespace dewarper::detail
