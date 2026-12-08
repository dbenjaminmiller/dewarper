#pragma once
#include "dewarper/page_geometry.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace dewarper::detail {
inline constexpr double kEdgeOnSpread = 8.;
bool visible(const PageModel &model, cv::Size size, int nx = 35, int ny = 39, double margin = 0);
double minimumStretch(cv::Point2d dx, cv::Point2d dy);
bool turnsEdgeOn(const PageModel &model, cv::Size size, const std::vector<cv::Point2d> &music);

template <typename Model>
std::vector<double> minimumStretches(const Model &model, const std::vector<cv::Point2d> &flat) {
    constexpr double step = 1e-5;
    std::array<std::vector<cv::Point2d>, 4> shifted;
    for (auto &points : shifted)
        points.reserve(flat.size());
    for (const auto &point : flat) {
        shifted[0].emplace_back(point.x + step, point.y);
        shifted[1].emplace_back(point.x - step, point.y);
        shifted[2].emplace_back(point.x, point.y + step);
        shifted[3].emplace_back(point.x, point.y - step);
    }
    std::array<std::vector<cv::Point2d>, 4> photographed;
    for (int i = 0; i < 4; ++i)
        photographed[i] = model.forward(shifted[i]);
    std::vector<double> stretches(flat.size());
    for (size_t i = 0; i < flat.size(); ++i)
        stretches[i] = minimumStretch((photographed[0][i] - photographed[1][i]) / (2 * step),
                                      (photographed[2][i] - photographed[3][i]) / (2 * step));
    return stretches;
}

enum class Coverage { whole, partial, folded };
template <typename Model> Coverage coverage(const Model &model, cv::Size photograph) {
    constexpr int grid = 41;
    const auto spaced = [](int count, int length) {
        return Eigen::VectorXd::LinSpaced(count, 0., length - 1.);
    };
    const auto edge = [&](int length) { return spaced(std::max(2, length / 2 + 1), length); };
    const double right = photograph.width - 1., bottom = photograph.height - 1.;
    std::vector<cv::Point2d> samples;
    for (double x : edge(photograph.width)) {
        samples.emplace_back(x, 0.);
        samples.emplace_back(x, bottom);
    }
    for (double y : edge(photograph.height)) {
        samples.emplace_back(0., y);
        samples.emplace_back(right, y);
    }
    const auto first = samples.size();
    for (double y : spaced(grid, photograph.height))
        for (double x : spaced(grid, photograph.width))
            samples.emplace_back(x, y);
    const auto flat = model.inverse(samples), back = model.forward(flat);
    const auto finite = [](cv::Point2d point) {
        return std::isfinite(point.x) && std::isfinite(point.y);
    };
    for (std::size_t i = 0; i < samples.size(); ++i)
        if (!finite(flat[i]) || !finite(back[i]) || cv::norm(back[i] - samples[i]) > .25)
            return Coverage::partial;
    for (int y = 0; y + 1 < grid; ++y)
        for (int x = 0; x + 1 < grid; ++x) {
            const auto corner = first + y * grid + x;
            if ((flat[corner + 1] - flat[corner]).cross(flat[corner + grid] - flat[corner]) <= 0)
                return Coverage::folded;
        }
    return Coverage::whole;
}
} // namespace dewarper::detail
