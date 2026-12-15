#pragma once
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
    static const cv::Mat table = [] {
        cv::Mat values(1, 256, CV_32F);
        for (int value = 0; value < 256; ++value)
            values.at<float>(value) = static_cast<float>(linear(value / 255.));
        return values;
    }();
    cv::Mat light;
    cv::LUT(bgr, table, light);
    return light;
}

inline std::uint8_t encodedLevel(float light) {
    static const auto steps = [] {
        std::array<float, 255> values;
        for (int level = 0; level < 255; ++level)
            values[level] = static_cast<float>(linear((level + .5) / 255.));
        return values;
    }();
    return static_cast<std::uint8_t>(std::upper_bound(steps.begin(), steps.end(), light) -
                                     steps.begin());
}

inline cv::Mat encodedColour(const cv::Mat &light) {
    cv::Mat bgr(light.size(), CV_8UC3);
    for (int y = 0; y < light.rows; ++y) {
        const auto *in = light.ptr<cv::Vec3f>(y);
        auto *out = bgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < light.cols; ++x)
            for (int c = 0; c < 3; ++c)
                out[x][c] = encodedLevel(in[x][c]);
    }
    return bgr;
}

inline cv::Mat luminanceOf(const cv::Mat &light) {
    cv::Mat out;
    cv::transform(light, out, cv::Matx13f(kLuminance[0], kLuminance[1], kLuminance[2]));
    return out;
}
} // namespace dewarper::detail
