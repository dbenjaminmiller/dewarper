#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace dewarper::detail {
class StaffLineRegression {
  public:
    StaffLineRegression(const std::vector<int> &groups, const std::vector<int> &lines,
                        int staff_count)
        : groups_(groups), counts_(staff_count), mean_lines_(staff_count),
          denominators_(staff_count), centered_lines_(lines.size()) {
        for (std::size_t i = 0; i < lines.size(); ++i) {
            counts_[groups_[i]]++;
            mean_lines_[groups_[i]] += lines[i];
        }
        for (int g = 0; g < staff_count; ++g)
            mean_lines_[g] /= std::max(1., counts_[g]);
        for (std::size_t i = 0; i < lines.size(); ++i) {
            centered_lines_[i] = lines[i] - mean_lines_[groups_[i]];
            auto &denominator = denominators_[groups_[i]];
            denominator = std::fma(centered_lines_[i], centered_lines_[i], denominator);
        }
        for (double &denominator : denominators_)
            denominator = std::max(1., denominator);
    }

    std::pair<std::vector<double>, std::vector<double>>
    fit(const std::vector<cv::Point2d> &flat) const {
        std::vector<double> means(counts_.size()), spacing(counts_.size());
        for (std::size_t i = 0; i < flat.size(); ++i)
            means[groups_[i]] += flat[i].y;
        for (std::size_t g = 0; g < counts_.size(); ++g)
            means[g] /= std::max(1., counts_[g]);
        for (std::size_t i = 0; i < flat.size(); ++i)
            spacing[groups_[i]] =
                std::fma(centered_lines_[i], flat[i].y - means[groups_[i]], spacing[groups_[i]]);
        for (std::size_t g = 0; g < counts_.size(); ++g) {
            spacing[g] /= denominators_[g];
            means[g] = std::fma(-spacing[g], mean_lines_[g], means[g]);
        }
        return {std::move(means), std::move(spacing)};
    }

  private:
    std::vector<int> groups_;
    std::vector<double> counts_, mean_lines_, denominators_, centered_lines_;
};

struct EndpointConstraints {
    std::vector<cv::Point2d> active_points;
    std::vector<int> active_indices;
    std::vector<std::vector<cv::Point2d>> systems;

    EndpointConstraints(const std::vector<cv::Point2d> &endpoints,
                        const std::vector<std::uint8_t> &active,
                        const std::vector<std::vector<int>> &system_indices) {
        for (std::size_t i = 0; i < endpoints.size(); ++i)
            if (active[i]) {
                active_points.push_back(endpoints[i]);
                active_indices.push_back(static_cast<int>(i));
            }
        for (const auto &indices : system_indices) {
            auto &points = systems.emplace_back();
            for (int index : indices)
                points.push_back(endpoints[index]);
        }
    }
};
} // namespace dewarper::detail
