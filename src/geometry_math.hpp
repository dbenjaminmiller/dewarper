#pragma once
#include "fit_math.hpp"
#include <opencv2/core.hpp>
#include <cmath>
#include <limits>

namespace dewarper::geometry_math {
inline double dot2(cv::Point2d a, cv::Point2d b) { return std::fma(a.x, b.x, a.y * b.y); }

inline cv::Vec3d matrixVectorProduct(const cv::Matx33d &matrix, const cv::Vec3d &vector) {
    cv::Vec3d result;
    for (int i = 0; i < 3; ++i) {
        double sum = 0.;
        for (int j = 0; j < 3; ++j)
            sum = std::fma(matrix(i, j), vector[j], sum);
        result[i] = sum;
    }
    return result;
}

inline cv::Matx33d rotationFromVector(cv::Vec3d vector) {
    const double theta = std::sqrt(
        std::fma(vector[2], vector[2], std::fma(vector[0], vector[0], vector[1] * vector[1])));
    if (theta < std::numeric_limits<double>::epsilon())
        return cv::Matx33d::eye();
    const auto trigonometry = fit_math::sineCosine(theta);
    const double cosine = trigonometry.cosine, sine = trigonometry.sine, complement = 1. - cosine;
    vector *= 1. / theta;
    const cv::Matx33d cross(0., -vector[2], vector[1], vector[2], 0., -vector[0], -vector[1],
                            vector[0], 0.);
    cv::Matx33d result;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const double outer = vector[i] * vector[j];
            const volatile double diagonal = cosine * (i == j ? 1. : 0.);
            const volatile double symmetric = complement * outer;
            const volatile double antisymmetric = sine * cross(i, j);
            result(i, j) = (diagonal + symmetric) + antisymmetric;
        }
    return result;
}
} // namespace dewarper::geometry_math
