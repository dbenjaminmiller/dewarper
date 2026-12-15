#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace dewarper::detail {
struct StampEvidence {
    cv::Mat bgr, marks, darkness, colour_darkness, hue_blue, hue_green, edge;
    double print_blue = 0, print_green = 0, colour_limit = .1, pen = 3, crisp = .3;
};
struct FoundStamp {
    std::vector<cv::Point> outline;
    cv::Rect box;
    cv::Vec3b colour;
    double hue = 0, confidence = 0;
    std::string name;
    int ink = 0;
    cv::Mat mask;
    bool stamp = false;
};
std::vector<FoundStamp> findStamps(const StampEvidence &evidence);
} // namespace dewarper::detail
