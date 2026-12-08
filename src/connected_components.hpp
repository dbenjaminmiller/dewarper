#pragma once
#include <opencv2/imgproc.hpp>

namespace dewarper::detail {
inline cv::Rect componentBox(const cv::Mat &statistics, int label) {
    return {statistics.at<int>(label, cv::CC_STAT_LEFT), statistics.at<int>(label, cv::CC_STAT_TOP),
            statistics.at<int>(label, cv::CC_STAT_WIDTH),
            statistics.at<int>(label, cv::CC_STAT_HEIGHT)};
}
} // namespace dewarper::detail
