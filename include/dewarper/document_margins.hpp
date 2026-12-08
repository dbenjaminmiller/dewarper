#pragma once
#include "dewarper/document_detection.hpp"

namespace dewarper {
std::vector<DocumentReferenceLine>
textBlockMarginGuides(const cv::Mat &gray, const cv::Mat &page_mask,
                      const cv::Mat &text_contrast = {},
                      std::vector<DocumentReferenceLine> *aligned_blocks = nullptr);
}
