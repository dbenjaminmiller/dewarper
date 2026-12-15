#pragma once
#include "dewarper/pipeline.hpp"
#include <opencv2/core.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dewarper {
enum class LeafBeyond : std::uint8_t { Unknown, Background, Sheet, Facing, Frame };
struct LeafEdge {
    LeafBeyond beyond = LeafBeyond::Unknown;
    double confidence = 0.;
};
struct LeafOutline {
    std::vector<cv::Point2d> outline;
    cv::Mat mask, fill;
    std::array<LeafEdge, 4> edges{}; // left, right, top, bottom of the corrected page
};

LeafOutline leafOutline(const Document &document, std::size_t page,
                        const PipelineCallbacks &callbacks = {});
LeafOutline leafOutline(const Document &document, std::size_t page, const Canvas &canvas,
                        const PipelineCallbacks &callbacks = {});
LeafOutline leafOutline(const cv::Mat &image, const PipelineCallbacks &callbacks = {});
} // namespace dewarper
