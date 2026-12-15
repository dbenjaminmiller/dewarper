#pragma once
#include "dewarper/pipeline.hpp"
#include "layer_stamps.hpp"

namespace dewarper::detail {
struct MarkLayers {
    cv::Mat printed, handwriting, paper;
    cv::Mat ambiguous_print, stamps, confidence;
    std::vector<FoundStamp> found_stamps;
};
MarkLayers separateMarks(const cv::Mat &bgr, const cv::Mat &page, const PageResult &fit,
                         double caution, nlohmann::json &diagnostics, bool appearance,
                         const PipelineCallbacks &callbacks);
} // namespace dewarper::detail
