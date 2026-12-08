// Adapted from OpenCV modules/core/src/lapack.cpp (small SVD/back substitution).
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//   * Redistributions of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//   * Redistributions in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//   * The name of the copyright holders may not be used to endorse or promote
//     products derived from this software without specific prior written permission.
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages (including,
// but not limited to, procurement of substitute goods or services; loss of use,
// data, or profits; or business interruption) however caused and on any theory
// of liability, whether in contract, strict liability, or tort (including negligence
// or otherwise) arising in any way out of the use of this software, even if advised
// of the possibility of such damage.
#pragma once

#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace dewarper::staff_math {
inline constexpr int smallSvdRows = 24;

inline double jacobiNorm(double a, double b) {
    a = std::abs(a);
    b = std::abs(b);
    if (a > b) {
        const double ratio = b / a;
        return a * std::sqrt(std::fma(ratio, ratio, 1.));
    }
    if (b > 0) {
        const double ratio = a / b;
        return b * std::sqrt(std::fma(ratio, ratio, 1.));
    }
    return 0.;
}

inline cv::Mat solveSmallLeastSquares(const cv::Mat &design, const cv::Mat &rhs) {
    CV_Assert(design.type() == CV_64FC1 && rhs.type() == CV_64FC1 && design.rows >= design.cols &&
              design.cols > 0 && design.rows <= smallSvdRows && rhs.rows == design.rows &&
              rhs.cols == 1);
    const int rows = design.rows, cols = design.cols;
    const double epsilon = std::numeric_limits<double>::epsilon();
    cv::Mat columns, vectors = cv::Mat::eye(cols, cols, CV_64F);
    cv::transpose(design, columns);
    std::vector<double> norms(cols);
    auto squaredNorm = [rows](const double *column) {
        double result = 0.;
        for (int row = 0; row < rows; ++row)
            result = std::fma(column[row], column[row], result);
        return result;
    };
    for (int i = 0; i < cols; ++i)
        norms[i] = squaredNorm(columns.ptr<double>(i));
    for (int sweep = 0; sweep < std::max(rows, 30); ++sweep) {
        bool changed = false;
        for (int i = 0; i + 1 < cols; ++i)
            for (int j = i + 1; j < cols; ++j) {
                double *a = columns.ptr<double>(i), *b = columns.ptr<double>(j);
                double product = 0.;
                for (int row = 0; row < rows; ++row)
                    product = std::fma(a[row], b[row], product);
                if (std::abs(product) <= (epsilon * 10) * std::sqrt(norms[i] * norms[j]))
                    continue;
                product *= 2;
                const double difference = norms[i] - norms[j];
                const double magnitude = jacobiNorm(product, difference);
                double cosine, sine;
                if (difference < 0) {
                    const double delta = (magnitude - difference) * .5;
                    sine = std::sqrt(delta / magnitude);
                    cosine = product / (magnitude * sine * 2);
                } else {
                    cosine = std::sqrt((magnitude + difference) / (magnitude * 2));
                    sine = product / (magnitude * cosine * 2);
                }
                auto rotate = [cosine, sine](double &first, double &second) {
                    const double x = std::fma(cosine, first, sine * second);
                    const double y = std::fma(-sine, first, cosine * second);
                    first = x;
                    second = y;
                };
                for (int row = 0; row < rows; ++row)
                    rotate(a[row], b[row]);
                norms[i] = squaredNorm(a);
                norms[j] = squaredNorm(b);
                auto *v = vectors.ptr<double>(i), *w = vectors.ptr<double>(j);
                for (int col = 0; col < cols; ++col)
                    rotate(v[col], w[col]);
                changed = true;
            }
        if (!changed)
            break;
    }
    for (int i = 0; i < cols; ++i)
        norms[i] = std::sqrt(squaredNorm(columns.ptr<double>(i)));
    for (int i = 0; i + 1 < cols; ++i) {
        int largest = i;
        for (int j = i + 1; j < cols; ++j)
            if (norms[largest] < norms[j])
                largest = j;
        if (largest != i) {
            std::swap(norms[i], norms[largest]);
            for (int row = 0; row < rows; ++row)
                std::swap(columns.at<double>(i, row), columns.at<double>(largest, row));
            for (int col = 0; col < cols; ++col)
                std::swap(vectors.at<double>(i, col), vectors.at<double>(largest, col));
        }
    }
    double threshold = 0.;
    for (double norm : norms)
        threshold += norm;
    threshold *= epsilon * 2;
    cv::Mat answer = cv::Mat::zeros(cols, 1, CV_64F);
    for (int i = 0; i < cols; ++i) {
        if (std::abs(norms[i]) <= threshold)
            continue;
        const double inverse = 1. / norms[i];
        double projection = 0.;
        for (int row = 0; row < rows; ++row) {
            const double unit = columns.at<double>(i, row) * inverse;
            projection = std::fma(unit, rhs.at<double>(row), projection);
        }
        projection *= inverse;
        for (int col = 0; col < cols; ++col)
            answer.at<double>(col) =
                std::fma(projection, vectors.at<double>(i, col), answer.at<double>(col));
    }
    return answer;
}
} // namespace dewarper::staff_math
