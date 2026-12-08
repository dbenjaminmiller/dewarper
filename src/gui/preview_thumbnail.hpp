#pragma once

#include "preview_cache.hpp"
#include "../pipeline_internal.hpp"

namespace dewarper::gui {
inline PreparedPreview resizedPreview(const PreparedPreview &source, cv::Size maximum) {
    if (maximum.width < 1 || maximum.height < 1)
        throw std::invalid_argument("preview size must be positive");
    if (source.bgr.empty())
        return source;
    const double ratio = std::min(
        {1., double(maximum.width) / source.bgr.cols, double(maximum.height) / source.bgr.rows});
    const cv::Size size{std::max(1, cvRound(source.bgr.cols * ratio)),
                        std::max(1, cvRound(source.bgr.rows * ratio))};
    auto result = source;
    if (size != source.bgr.size()) {
        if (source.alpha.empty()) {
            cv::resize(source.bgr, result.bgr, size, 0., 0., cv::INTER_AREA);
        } else {
            cv::Mat covered(source.bgr.size(), CV_32FC4);
            for (int y = 0; y < covered.rows; ++y) {
                const auto *colour = source.bgr.ptr<cv::Vec3b>(y);
                const auto *alpha = source.alpha.ptr<std::uint8_t>(y);
                auto *out = covered.ptr<cv::Vec4f>(y);
                for (int x = 0; x < covered.cols; ++x) {
                    const float coverage = alpha[x] / 255.f;
                    out[x] = {colour[x][0] * coverage, colour[x][1] * coverage,
                              colour[x][2] * coverage, coverage};
                }
            }
            cv::Mat reduced;
            cv::resize(covered, reduced, size, 0., 0., cv::INTER_AREA);
            result.bgr.create(size, CV_8UC3);
            result.alpha.create(size, CV_8UC1);
            for (int y = 0; y < size.height; ++y) {
                const auto *pixel = reduced.ptr<cv::Vec4f>(y);
                auto *colour = result.bgr.ptr<cv::Vec3b>(y);
                auto *alpha = result.alpha.ptr<std::uint8_t>(y);
                for (int x = 0; x < size.width; ++x) {
                    const float coverage = pixel[x][3];
                    alpha[x] = cv::saturate_cast<std::uint8_t>(coverage * 255.f);
                    for (int c = 0; c < 3; ++c)
                        colour[x][c] = coverage > 0.f
                                           ? cv::saturate_cast<std::uint8_t>(pixel[x][c] / coverage)
                                           : 0;
                }
            }
        }
        result.canvas =
            detail::resizedRegionCanvas(source.canvas, {{0, 0}, source.bgr.size()}, size);
        result.rgb = displayRgb(result);
    } else if (result.rgb.empty()) {
        result.rgb = displayRgb(result);
    }
    return result;
}
} // namespace dewarper::gui
