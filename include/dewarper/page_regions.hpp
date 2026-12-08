#pragma once
#include <opencv2/core.hpp>
#include <vector>

namespace dewarper {
std::vector<cv::Rect> detectBoundPageRegions(const cv::Mat &gray);
std::vector<cv::Rect> splitAtFold(const cv::Mat &gray);
bool facingLeafAtFold(const cv::Mat &gray, double fold_column, int side);
} // namespace dewarper
