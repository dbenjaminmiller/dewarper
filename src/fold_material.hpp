#pragma once

#include "dewarper/page_folds.hpp"
#include "dewarper/page_geometry.hpp"
#include "page_support.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace dewarper::detail {
inline bool validMaterialPath(const PageFold &fold) {
    if (!fold.vertical || fold.points.size() < 2)
        return false;
    for (std::size_t k = 0; k < fold.points.size(); ++k) {
        const auto point = fold.points[k];
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            (k && (point.y < fold.points[k - 1].y ||
                   (point.y == fold.points[k - 1].y && point.x != fold.points[k - 1].x))))
            return false;
    }
    return fold.points.back().y > fold.points.front().y;
}

struct FoldFlanks {
    FoldFlanks(const cv::Mat &gray, const PageFold &fold)
        : gray(gray), fold(fold), near(std::max(3, int(.005 * gray.cols))),
          half(std::max(1, near / 2)),
          first(int(std::clamp(std::ceil(fold.points.front().y), 0., double(gray.rows)))),
          last(int(std::clamp(std::floor(fold.points.back().y), -1., double(gray.rows - 1)))) {}
    int column(int y, int reach) const {
        const double x = -fold.offset({0., double(y)});
        return x >= reach + half && x <= gray.cols - 1 - reach - half ? cvRound(x) : -1;
    }
    double rowMedian(int y, int center) {
        const auto *row = gray.ptr<unsigned char>(y);
        values.assign(row + center - half, row + center + half + 1);
        const auto middle = values.begin() + values.size() / 2;
        std::nth_element(values.begin(), middle, values.end());
        return double(*middle);
    }
    const cv::Mat &gray;
    const PageFold &fold;
    const int near, half, first, last;
    std::vector<unsigned char> values;
};

inline bool narrowDarkRidgeOnPaper(const cv::Mat &gray, const PageFold &fold,
                                   nlohmann::json &diagnostics,
                                   const FitCheckpoint &checkpoint = {}) {
    diagnostics = {{"method", "narrow dark ridge between similar paper flanks"}};
    if (gray.empty() || gray.type() != CV_8U || !validMaterialPath(fold))
        return false;
    FoldFlanks flanks(gray, fold);
    const int near = flanks.near, half = flanks.half;
    int sampled = 0, measured = 0, narrow = 0;
    for (int y = flanks.first; y <= flanks.last; y += half) {
        if (checkpoint)
            checkpoint();
        ++sampled;
        const int x = flanks.column(y, near);
        if (x < 0)
            continue;
        const auto *row = gray.ptr<unsigned char>(y);
        const double left = flanks.rowMedian(y, x - near), right = flanks.rowMedian(y, x + near),
                     paper = std::min(left, right);
        const auto darkest_pixel = std::min_element(row + x - near, row + x + near + 1);
        const double darkest = *darkest_pixel;
        const double darkness = paper - darkest;
        const int width =
            std::count_if(row + x - near, row + x + near + 1,
                          [&](unsigned char value) { return paper - value > darkness / 2.; });
        narrow += std::abs(darkest_pixel - (row + x)) <= half && darkness > .35 * paper &&
                  width <= half && std::abs(left - right) < darkness / 2.;
        ++measured;
    }
    diagnostics["sampled_rows"] = sampled;
    diagnostics["measured_rows"] = measured;
    diagnostics["ink_profile_rows"] = narrow;
    diagnostics["flank_distance_analysis_pixels"] = near;
    diagnostics["maximum_ridge_width_analysis_pixels"] = half;
    const bool supported = sampled > 0 && narrow * 2 > sampled;
    diagnostics["supported"] = supported;
    return supported;
}

inline bool sustainedFoldMaterialStep(const cv::Mat &gray, const PageFold &fold,
                                      nlohmann::json &diagnostics,
                                      const FitCheckpoint &checkpoint = {}) {
    diagnostics = {{"method", "sustained signed material step across observed fold"}};
    if (gray.empty() || gray.type() != CV_8U || !validMaterialPath(fold))
        return false;
    FoldFlanks flanks(gray, fold);
    const int near = flanks.near, far = 2 * near, half = flanks.half, step = half,
              neighborhood = 2 * (far + half) + 1;
    int longest = 0, current = 0, previous_sign = 0, windows = 0, measured = 0;
    int positive = 0, negative = 0;
    for (int begin = flanks.first; begin + neighborhood - 1 <= flanks.last; begin += neighborhood) {
        if (checkpoint)
            checkpoint();
        int plus = 0, minus = 0, samples = 0;
        for (int y = begin; y < begin + neighborhood; y += step) {
            ++samples;
            const int x = flanks.column(y, far);
            if (x < 0)
                continue;
            const double left_near = flanks.rowMedian(y, x - near),
                         left_far = flanks.rowMedian(y, x - far),
                         right_near = flanks.rowMedian(y, x + near),
                         right_far = flanks.rowMedian(y, x + far);
            const double jump = (2 * right_near - right_far) - (2 * left_near - left_far);
            const double variation =
                std::max(std::abs(left_near - left_far), std::abs(right_near - right_far));
            const double threshold = std::max(14., 3 * variation);
            plus += jump > threshold;
            minus += jump < -threshold;
            ++measured;
        }
        positive += plus;
        negative += minus;
        const int sign = plus * 2 > samples ? 1 : (minus * 2 > samples ? -1 : 0);
        current = sign && sign == previous_sign ? current + 1 : (sign ? 1 : 0);
        previous_sign = sign;
        longest = std::max(longest, current);
        ++windows;
    }
    diagnostics["observations"] = measured;
    diagnostics["positive_observations"] = positive;
    diagnostics["negative_observations"] = negative;
    diagnostics["neighborhood_pixels"] = neighborhood;
    diagnostics["neighborhoods"] = windows;
    diagnostics["longest_consistent_neighborhoods"] = longest;
    const bool supported = longest >= 8;
    diagnostics["supported"] = supported;
    return supported;
}

inline bool stronglyObservedFold(const PageFold &fold) {
    const auto &diagnostics = fold.diagnostics;
    const auto at_least = [&](const char *key, double floor) {
        const double number = numberAt(diagnostics, key);
        return std::isfinite(number) && number >= floor && number <= 1.;
    };
    return diagnostics.is_object() && std::isfinite(fold.support) && fold.support >= .8 &&
           fold.support <= 1. && at_least("first_end", .6) && at_least("last_end", .6) &&
           at_least("in_margins", .8);
}
} // namespace dewarper::detail
