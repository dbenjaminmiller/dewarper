#pragma once

#include "dewarper/paper_detection.hpp"
#include "fold_bounds.hpp"
#include "fold_material.hpp"
#include "page_support.hpp"
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <limits>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif

namespace dewarper::detail {
struct SheetFoldRelation {
    int page_side = 0;
    int observed_rows = 0, matched_rows = 0, longest_match = 0;
    std::int64_t opposite_pixels = 0;
    double tolerance_analysis_px = 0., core_coverage = 0.;
    const char *reason = "unproven measured sheet";
};

inline SheetFoldRelation measureSheetFold(const PageFold &fold, const PaperOutline &paper,
                                          const std::vector<cv::Point> &target_core,
                                          double clearance, const FitCheckpoint &checkpoint = {}) {
    SheetFoldRelation result;
    if (checkpoint)
        checkpoint();
    if (!stronglyObservedFold(fold) || !std::isfinite(clearance) || clearance <= 0 ||
        !std::isfinite(paper.confidence) || paper.confidence < .85 || paper.confidence > 1 ||
        !std::isfinite(paper.uncertainty_px) || paper.uncertainty_px < 0 ||
        paper.observed_mask.empty() || paper.observed_mask.type() != CV_8UC1 ||
        !paper.diagnostics.is_object() || paper.diagnostics.contains("target_paper_on_sheet") ||
        (paper.diagnostics.contains("frame_filled") &&
         (!paper.diagnostics["frame_filled"].is_boolean() ||
          paper.diagnostics["frame_filled"].get<bool>())))
        return result;
    if (!fold.vertical || fold.points.size() < 2)
        return result;
    if (!validMaterialPath(fold)) {
        result.reason = "nonfinite or unordered fold observations";
        return result;
    }
    const auto reference = measureFoldPrint(fold, target_core, clearance);
    if (!reference.valid_geometry || !reference.page_side) {
        result.reason = "target core crosses fold or fold is malformed";
        return result;
    }
    const int side = reference.page_side;
    std::vector<double> rows;
    for (const auto &point : target_core)
        rows.push_back(point.y);
    const auto extent = std::minmax_element(rows.begin(), rows.end());
    const double first_row = *extent.first, last_row = *extent.second;
    for (const auto &point : fold.points)
        if (point.y >= first_row && point.y <= last_row)
            rows.push_back(point.y);
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    for (const double y : rows) {
        if (checkpoint)
            checkpoint();
        double first = std::numeric_limits<double>::infinity(), last = -first;
        const auto include = [&](double x) {
            first = std::min(first, x);
            last = std::max(last, x);
        };
        for (std::size_t i = 0; i < target_core.size(); ++i) {
            const cv::Point2d a = target_core[i], b = target_core[(i + 1) % target_core.size()];
            if (y < std::min(a.y, b.y) || y > std::max(a.y, b.y))
                continue;
            if (a.y == b.y) {
                include(a.x);
                include(b.x);
            } else
                include(std::fma((y - a.y) / (b.y - a.y), b.x - a.x, a.x));
        }
        const double separation = side * fold.offset({side > 0 ? first : last, y});
        if (!std::isfinite(separation) || separation <= clearance) {
            result.reason = "target core touches or crosses fold clearance";
            return result;
        }
    }
    const char *edge = side > 0 ? "left" : "right";
    if (!hasMeasuredPaperSide(paper.diagnostics, edge, paper.observed_mask.size())) {
        result.reason = "sheet side lacks reliable observations";
        return result;
    }
    for (const auto &point : target_core)
        if (point.x < 0 || point.x >= paper.observed_mask.cols || point.y < 0 ||
            point.y >= paper.observed_mask.rows) {
            result.reason = "target core extends outside the measured image";
            return result;
        }
    cv::Mat core(paper.observed_mask.size(), CV_8U, cv::Scalar(0));
    cv::fillConvexPoly(core, target_core, cv::Scalar(255));
    const int core_pixels = cv::countNonZero(core);
    if (!core_pixels)
        return result;
    result.core_coverage = double(cv::countNonZero(core & paper.observed_mask)) / core_pixels;
    if (result.core_coverage < .95) {
        result.reason = "measured sheet does not contain the target core";
        return result;
    }
    result.tolerance_analysis_px = std::max({3., clearance, paper.uncertainty_px});
    if (result.tolerance_analysis_px > .02 * std::min(core.cols, core.rows)) {
        result.reason = "sheet boundary uncertainty is too broad";
        return result;
    }
    int sheet_rows = 0, matching_run = 0;
    for (int y = 0; y < paper.observed_mask.rows; ++y) {
        if (checkpoint && y % 64 == 0)
            checkpoint();
        const auto *row = paper.observed_mask.ptr<std::uint8_t>(y);
        int first = 0, last = paper.observed_mask.cols - 1;
        while (first <= last && !row[first])
            ++first;
        while (last >= first && !row[last])
            --last;
        if (first > last) {
            matching_run = 0;
            continue;
        }
        ++sheet_rows;
        const double column = -fold.offset({0., double(y)});
        if (!std::isfinite(column)) {
            result.reason = "nonfinite fold projection";
            return result;
        }
        for (int x = first; x <= last; ++x)
            if (row[x] && side * (x - column) < -result.tolerance_analysis_px)
                ++result.opposite_pixels;
        if (y < fold.points.front().y || y > fold.points.back().y) {
            matching_run = 0;
            continue;
        }
        ++result.observed_rows;
        const bool matches =
            std::abs((side > 0 ? first : last) - column) <= result.tolerance_analysis_px;
        result.matched_rows += matches;
        matching_run = matches ? matching_run + 1 : 0;
        result.longest_match = std::max(result.longest_match, matching_run);
    }
    if (result.observed_rows < 50 || result.observed_rows < .75 * sheet_rows ||
        result.matched_rows < .75 * result.observed_rows ||
        result.longest_match < .5 * sheet_rows) {
        result.reason = "fold does not follow a sustained measured outside edge";
        return result;
    }
    if (result.opposite_pixels) {
        result.reason = "measured sheet continues across fold";
        return result;
    }
    result.page_side = side;
    result.reason = "strong fold follows independently observed sheet boundary";
    return result;
}
} // namespace dewarper::detail
