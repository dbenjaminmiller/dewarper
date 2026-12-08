#pragma once
#include <opencv2/core.hpp>

namespace dewarper::detail {
void cpuMorphology(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel);
}
