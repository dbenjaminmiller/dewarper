#pragma once
#include "dewarper/document_detection.hpp"

namespace dewarper {
std::vector<DocumentReferenceLine>
documentStemGuides(const cv::Mat &gray, const cv::Mat &page_mask,
                   const std::vector<std::vector<cv::Point2d>> &text_baselines,
                   const cv::Mat &stroke_contrast = {});
}
