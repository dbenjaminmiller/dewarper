#pragma once
#include "dewarper/pipeline.hpp"

namespace dewarper::detail {
struct MarkLayers {
    cv::Mat printed, handwriting, paper;
    cv::Mat ambiguous_print;
};
MarkLayers separateMarks(const cv::Mat &bgr, const cv::Mat &page, const PageResult &fit,
                         double caution, nlohmann::json &diagnostics, bool appearance,
                         const PipelineCallbacks &callbacks);
} // namespace dewarper::detail
