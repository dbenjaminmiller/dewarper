#pragma once
#include "dewarper/pipeline.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace dewarper {
enum class Layer : std::uint8_t {
    Foreground = 0,
    Printed = 1,
    Page = 2,
    Background = 3,
    Handwriting = 4
};

struct LayerOptions {
    double handwriting_caution = .5;
};

struct LayerMeasurements {
    cv::Mat labels;
    cv::Mat printed;
    cv::Mat handwriting;
    std::vector<cv::Point> outline;
    nlohmann::json diagnostics = nlohmann::json::object();
    cv::Mat ambiguous_print;
    std::vector<cv::Point> tight_outline;
    std::vector<cv::Point> crop_reference_outline;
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
