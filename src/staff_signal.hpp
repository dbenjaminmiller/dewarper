#pragma once

#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>

namespace dewarper::staff_signal {
inline cv::Mat remapLinear(const cv::Mat &source, const cv::Mat &mapX, const cv::Mat &mapY,
                           int border = cv::BORDER_CONSTANT) {
    CV_Assert(source.type() == CV_32FC1 && mapX.type() == CV_32FC1 && mapY.type() == CV_32FC1 &&
              mapX.size() == mapY.size());
    CV_Assert(border == cv::BORDER_CONSTANT || border == cv::BORDER_REFLECT);
    cv::Mat result(mapX.size(), CV_32F);
    const int minRows = std::max(8, 16384 / std::max(1, result.cols));
    detail::parallelChunks(result.rows, minRows, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *coordinatesX = mapX.ptr<float>(y);
            const auto *coordinatesY = mapY.ptr<float>(y);
            auto *output = result.ptr<float>(y);
            for (int x = 0; x < result.cols; ++x) {
                const int left = cvFloor(coordinatesX[x]), top = cvFloor(coordinatesY[x]);
                const float fx = coordinatesX[x] - left, fy = coordinatesY[x] - top;
                float a, b, c, d;
                if (left >= 0 && left + 1 < source.cols && top >= 0 && top + 1 < source.rows) {
                    const float *above = source.ptr<float>(top) + left,
                                *below = source.ptr<float>(top + 1) + left;
                    a = above[0];
                    b = above[1];
                    c = below[0];
                    d = below[1];
                } else {
                    auto sample = [&](int sx, int sy) {
                        sx = cv::borderInterpolate(sx, source.cols, border);
                        sy = cv::borderInterpolate(sy, source.rows, border);
                        return sx < 0 || sy < 0 ? 0.f : source.at<float>(sy, sx);
                    };
                    a = sample(left, top);
                    b = sample(left + 1, top);
                    c = sample(left, top + 1);
                    d = sample(left + 1, top + 1);
                }
                const float upper = std::fma(fx, b - a, a), lower = std::fma(fx, d - c, c);
                output[x] = std::fma(fy, lower - upper, upper);
            }
        }
    });
    return result;
}

inline cv::Mat gaussianBlur(const cv::Mat &source, cv::Size kernelSize, double sigmaX,
                            double sigmaY) {
    CV_Assert(source.type() == CV_32FC1 && !source.empty());
    if (sigmaY <= 0)
        sigmaY = sigmaX;
    if (kernelSize.width <= 0)
        kernelSize.width = cvRound(std::fma(sigmaX * 4., 2., 1.)) | 1;
    if (kernelSize.height <= 0)
        kernelSize.height = cvRound(std::fma(sigmaY * 4., 2., 1.)) | 1;
    if (source.cols == 1)
        kernelSize.width = 1;
    if (source.rows == 1)
        kernelSize.height = 1;
    CV_Assert((kernelSize.width == 1 || kernelSize.width >= 7) && kernelSize.width % 2 == 1 &&
              kernelSize.height > 0 && kernelSize.height % 2 == 1);
    const cv::Mat kernelX = cv::getGaussianKernel(kernelSize.width, sigmaX, CV_32F);
    const cv::Mat kernelY = cv::getGaussianKernel(kernelSize.height, sigmaY, CV_32F);
    const int radiusX = kernelSize.width / 2, radiusY = kernelSize.height / 2;
    const int minRows = std::max(8, 16384 / source.cols);
    cv::Mat horizontal(source.size(), CV_32F);
    if (radiusX == 0) {
        source.copyTo(horizontal);
    } else {
        const float *weights = kernelX.ptr<float>();
        detail::parallelChunks(source.rows, minRows, [&](int begin, int end) {
            cv::Mat padded;
            for (int y = begin; y < end; ++y) {
                cv::copyMakeBorder(source.row(y), padded, 0, 0, radiusX, radiusX,
                                   cv::BORDER_REFLECT_101 | cv::BORDER_ISOLATED);
                const float *input = padded.ptr<float>();
                float *output = horizontal.ptr<float>(y);
                for (int x = 0; x < source.cols; ++x)
                    output[x] = input[x] * weights[0];
                for (int k = 1; k < kernelSize.width; ++k)
                    for (int x = 0; x < source.cols; ++x)
                        output[x] = std::fma(input[x + k], weights[k], output[x]);
            }
        });
    }
    if (radiusY == 0)
        return horizontal;
    cv::Mat result(source.size(), CV_32F);
    const float *weights = kernelY.ptr<float>() + radiusY;
    detail::parallelChunks(source.rows, minRows, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const float *middle = horizontal.ptr<float>(y);
            float *output = result.ptr<float>(y);
            for (int x = 0; x < source.cols; ++x)
                output[x] = middle[x] * weights[0];
            for (int k = 1; k <= radiusY; ++k) {
                const float *above = horizontal.ptr<float>(
                    cv::borderInterpolate(y - k, source.rows, cv::BORDER_REFLECT_101));
                const float *below = horizontal.ptr<float>(
                    cv::borderInterpolate(y + k, source.rows, cv::BORDER_REFLECT_101));
                for (int x = 0; x < source.cols; ++x)
                    output[x] = std::fma(above[x] + below[x], weights[k], output[x]);
            }
        }
    });
    return result;
}
} // namespace dewarper::staff_signal
