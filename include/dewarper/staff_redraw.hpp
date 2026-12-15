#pragma once
#include "dewarper/pipeline.hpp"
#include <opencv2/core.hpp>
#include <cstddef>
#include <vector>

namespace dewarper {
struct RedrawnLines {
    cv::Mat coverage;
    cv::Mat colour;
    double thickness = 0;
    double spacing = 0;
};

RedrawnLines redrawStaffLines(const cv::Mat &bgr, const std::vector<StaffTrace> &staves,
                              const cv::Mat &removed, const std::vector<VerticalRule> &rules = {});
RedrawnLines redrawStaffLines(const Document &document, std::size_t page, const cv::Mat &removed);
void restorePrintColour(cv::Mat &bgr, const cv::Mat &paper, const cv::Mat &printed,
                        const cv::Mat &marked);
} // namespace dewarper
