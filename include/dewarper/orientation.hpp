#pragma once
#include <opencv2/core.hpp>

namespace dewarper {
int detectQuarterTurn(const cv::Mat &image); // counterclockwise, -1 to 2
void applyQuarterTurn(cv::Mat &image, int quarter_turns);
void releaseIdleRecognizers() noexcept;
} // namespace dewarper
