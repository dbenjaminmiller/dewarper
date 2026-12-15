#pragma once
#include "dewarper/leaf_outline.hpp"
#include "dewarper/pipeline.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace dewarper {
enum class Layer : std::uint8_t {
    Foreground = 0,
    Printed = 1,
    Page = 2,
    Background = 3,
    Handwriting = 4,
    Stamp = 5
};

struct LayerOptions {
    double handwriting_caution = .5;
};

struct Stamp {
    std::vector<cv::Point> outline;
    cv::Rect box;
    cv::Vec3b colour;
    double hue = 0, confidence = 0;
    std::string colour_name;
    int ink = 0;
};

struct LayerMeasurements {
    cv::Mat labels;
    cv::Mat printed;
    cv::Mat handwriting;
    cv::Mat stamps;
    cv::Mat confidence;
    std::vector<Stamp> stamp_list;
    std::vector<cv::Point> outline;
    nlohmann::json diagnostics = nlohmann::json::object();
    cv::Mat ambiguous_print;
    std::vector<cv::Point> tight_outline;
    std::vector<cv::Point> crop_reference_outline;
    std::array<LeafEdge, 4> leaf_edges{};
};

struct LayerSeparation : LayerMeasurements {
    cv::Mat paper;
};

LayerMeasurements measureLayers(const Document &document, std::size_t page,
                                const LayerOptions &options = {},
                                const PipelineCallbacks &callbacks = {});

LayerSeparation separateLayers(const Document &document, std::size_t page,
                               const LayerOptions &options = {},
                               const PipelineCallbacks &callbacks = {});

std::vector<std::filesystem::path> exportLayers(const Document &document,
                                                const std::filesystem::path &output,
                                                const LayerOptions &options,
                                                const std::filesystem::path &diagnostics = {});
} // namespace dewarper
