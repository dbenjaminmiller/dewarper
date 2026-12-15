#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <vector>

namespace dewarper {
struct StaffTrace {
    std::vector<double> x;
    std::vector<std::array<double, 5>> y;
    std::optional<cv::Point2d> left, right;
    double confidence = 0;
    struct Lost {
        cv::Point2d end;
        std::size_t followed = 0;
    };
    std::optional<Lost> lost_left, lost_right;
    struct Reach {
        std::vector<double> x;
        std::vector<std::array<double, 5>> y;
    };
    Reach reach;
    double spacing() const {
        std::vector<double> gaps;
        for (const auto &row : y)
            for (int k = 1; k < 5; ++k)
                if (std::isfinite(row[k]) && std::isfinite(row[k - 1]))
                    gaps.push_back(row[k] - row[k - 1]);
        if (gaps.empty())
            return 0;
        std::sort(gaps.begin(), gaps.end());
        auto count = gaps.size();
        return count % 2 ? gaps[count / 2] : (gaps[count / 2 - 1] + gaps[count / 2]) / 2;
    }
};
} // namespace dewarper
