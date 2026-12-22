#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace dewarper::detail {
inline double upperMedianOrZero(std::vector<double> values) {
    if (values.empty())
        return 0.;
    const auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

inline double rankQuantileOrZero(std::vector<double> values, double fraction) {
    if (values.empty())
        return 0.;
    const auto index = static_cast<std::size_t>(fraction * (values.size() - 1));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

template <class T = double>
double clampedRankQuantileOrNaN(std::vector<T> values, double fraction) {
    if (values.empty())
        return std::numeric_limits<double>::quiet_NaN();
    const auto index = static_cast<std::size_t>(std::clamp(fraction, 0., 1.) * (values.size() - 1));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

inline double sortedInterpolatedQuantileOrZero(std::vector<double> values, double fraction) {
    if (values.empty())
        return 0.;
    std::sort(values.begin(), values.end());
    const double position = fraction * (values.size() - 1);
    const auto below = static_cast<std::size_t>(position);
    return values[below] +
           (values[std::min(below + 1, values.size() - 1)] - values[below]) * (position - below);
}

inline double selectedInterpolatedQuantileOrZero(std::vector<double> values, double fraction) {
    if (values.empty())
        return 0.;
    const double position = fraction * (values.size() - 1);
    const auto below = static_cast<std::size_t>(position);
    std::nth_element(values.begin(), values.begin() + below, values.end());
    const double lower = values[below];
    const double upper = below + 1 < values.size()
                             ? *std::min_element(values.begin() + below + 1, values.end())
                             : lower;
    return lower + (upper - lower) * (position - below);
}

inline double finiteInterpolatedQuantile(std::vector<double> values, double fraction) {
    values.erase(std::remove_if(values.begin(), values.end(),
                                [](double value) { return !std::isfinite(value); }),
                 values.end());
    if (values.empty())
        return std::numeric_limits<double>::quiet_NaN();
    std::sort(values.begin(), values.end());
    const double position = fraction * (values.size() - 1);
    const auto below = static_cast<std::size_t>(position);
    return std::fma(position - below,
                    values[std::min(below + 1, values.size() - 1)] - values[below], values[below]);
}
} // namespace dewarper::detail
