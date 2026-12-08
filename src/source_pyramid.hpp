#pragma once
#include "cache_memory.hpp"
#include "dewarper/image_io.hpp"

namespace dewarper::detail {
class SourcePyramid {
  public:
    static std::shared_ptr<SourcePyramid> make();
    std::vector<cv::Mat> levels(const cv::Mat &source, int last);
    bool inUse();

  private:
    std::mutex mutex_;
    const unsigned char *halved_ = nullptr;
    cv::Size halved_size_;
    std::vector<cv::Mat> halvings_;
    std::shared_ptr<CacheResidency> residency_;
};
inline SourcePyramid *keptPyramid(const InputImage &image, const cv::Mat &pixels) {
    return pixels.data == image.bgr.data ? image.pyramid.get() : nullptr;
}
} // namespace dewarper::detail
