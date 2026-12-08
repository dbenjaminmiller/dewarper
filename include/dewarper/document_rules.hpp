#pragma once
#include "dewarper/document_detection.hpp"

namespace dewarper {
std::vector<DocumentReferenceLine> traceDocumentRules(const cv::Mat &gray, const cv::Mat &page_mask,
                                                      const cv::Mat &stroke_contrast = {});
}
