#pragma once
#include "dewarper/pipeline.hpp"
#include "gpu_analysis.hpp"
#include "parallel.hpp"
#include <opencv2/core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace dewarper::detail {
constexpr std::array<float, 3> kLuminance{.0722f, .7152f, .2126f};

inline double linear(double encoded) {
    return encoded <= .04045 ? encoded / 12.92 : std::pow((encoded + .055) / 1.055, 2.4);
}

inline cv::Mat linearLight(const cv::Mat &bgr) {
    static const auto table = [] {
        std::array<float, 256> values;
        for (int value = 0; value < 256; ++value)
            values[value] = static_cast<float>(linear(value / 255.));
        return values;
    }();
    if (bgr.depth() != CV_8U) {
        cv::Mat table_mat(1, 256, CV_32F, const_cast<float *>(table.data()));
        cv::Mat light;
        cv::LUT(bgr, table_mat, light);
        return light;
    }
    cv::Mat light(bgr.size(), CV_MAKETYPE(CV_32F, bgr.channels()));
    const int row_elems = bgr.cols * bgr.channels();
    parallelChunks(bgr.rows, std::max(16, 65536 / std::max(1, row_elems)), [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *in = bgr.ptr<std::uint8_t>(y);
            auto *out = light.ptr<float>(y);
            for (int x = 0; x < row_elems; ++x)
                out[x] = table[in[x]];
        }
    });
    return light;
}

inline const std::array<float, 255> &encodedSteps() {
    static const auto steps = [] {
        std::array<float, 255> values;
        for (int level = 0; level < 255; ++level)
            values[level] = static_cast<float>(linear((level + .5) / 255.));
        return values;
    }();
    return steps;
}

inline std::uint8_t encodedLevel(float light) {
    const auto &steps = encodedSteps();
    unsigned level = 0;
    for (unsigned step = 128; step > 0; step >>= 1)
        level += light >= steps[level + step - 1] ? step : 0;
    return static_cast<std::uint8_t>(level);
}

inline cv::Mat encodedColour(const cv::Mat &light) {
    if (gpuAnalysis() && light.type() == CV_32FC3 && light.isContinuous() &&
        light.total() >= 250000) {
        static const cv::Mat levels = [] {
            cv::Mat m(1, 255, CV_32F);
            const auto &steps = encodedSteps();
            std::copy(steps.begin(), steps.end(), m.ptr<float>());
            return m;
        }();
        cv::Mat bgr;
        if (gpu::quantize(light, levels, bgr))
            return bgr;
    }
    cv::Mat bgr(light.size(), CV_8UC3);
    parallelChunks(light.rows, 32, [&](int begin, int end) {
        const auto &steps = encodedSteps();
        for (int y = begin; y < end; ++y) {
            const auto *in = light.ptr<float>(y);
            auto *out = bgr.ptr<std::uint8_t>(y);
            const int n = light.cols * 3;
            for (int i = 0; i < n; ++i) {
                const float v = in[i];
                unsigned level = 0;
                for (unsigned step = 128; step > 0; step >>= 1)
                    level += v >= steps[level + step - 1] ? step : 0;
                out[i] = static_cast<std::uint8_t>(level);
            }
        }
    });
    return bgr;
}

inline cv::Mat luminanceOf(const cv::Mat &light) {
    cv::Mat out;
    cv::transform(light, out, cv::Matx13f(kLuminance[0], kLuminance[1], kLuminance[2]));
    return out;
}
} // namespace dewarper::detail
