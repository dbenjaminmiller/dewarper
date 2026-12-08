#pragma once

#include "dewarper/pipeline.hpp"

namespace dewarper::detail {
cv::Mat removeExteriorColorContent(const cv::Mat &image, const cv::Mat &content,
                                   const cv::Mat &page, const cv::Mat &physical_page,
                                   nlohmann::json &diagnostics,
                                   const PipelineCallbacks &callbacks = {});
}
