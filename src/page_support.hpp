#pragma once

#include "dewarper/page_geometry.hpp"
#include "dewarper/paper_detection.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
#include <limits>

namespace dewarper::detail {
inline std::vector<cv::Point2d> perimeter(const std::array<double, 4> &bounds, int steps) {
    const std::array<cv::Point2d, 4> corners{{{bounds[0], bounds[1]},
                                              {bounds[2], bounds[1]},
                                              {bounds[2], bounds[3]},
                                              {bounds[0], bounds[3]}}};
    std::vector<cv::Point2d> points;
    for (int side = 0; side < 4; ++side) {
        const auto from = corners[side], to = corners[(side + 1) % 4];
        for (int step = 0; step < steps; ++step)
            points.push_back(from + (to - from) * (step / double(steps)));
    }
    return points;
}

inline bool sideCandidatePreservesContent(double intercept, double slope, double middle_row,
                                          const std::vector<int> &rows,
                                          const std::vector<int> &content_end) {
    for (const int row : rows) {
        const int at = static_cast<int>(std::lround(intercept + slope * (row - middle_row)));
        if (at <= content_end[row])
            return false;
    }
    return true;
}

struct PageAssignment {
    std::vector<cv::Point2d> points;
    bool other_on_right = false;
    double column(double y) const {
        const auto next = std::lower_bound(points.begin(), points.end(), y,
                                           [](auto point, double at) { return point.y < at; });
        if (next == points.begin())
            return points.front().x;
        if (next == points.end())
            return points.back().x;
        const auto previous = next - 1;
        const double fraction = (y - previous->y) / (next->y - previous->y);
        return std::fma(fraction, next->x - previous->x, previous->x);
    }
};

inline PageAssignment facingPageAssignment(const PageModel &target, const PageModel &other) {
    PageAssignment result;
    const auto finite = [](cv::Point2d point) {
        return std::isfinite(point.x) && std::isfinite(point.y) && std::abs(point.x) < 1e7 &&
               std::abs(point.y) < 1e7;
    };
    const auto bounds = target.music_bounds, other_bounds = other.music_bounds;
    const auto center =
        target.forward({(bounds[0] + bounds[2]) / 2., (bounds[1] + bounds[3]) / 2.});
    const auto other_center = other.forward(
        {(other_bounds[0] + other_bounds[2]) / 2., (other_bounds[1] + other_bounds[3]) / 2.});
    if (!finite(center) || !finite(other_center) || center.x == other_center.x)
        return result;
    result.other_on_right = other_center.x > center.x;
    for (int row = 0; row <= 100; ++row) {
        const double fraction = row / 100.;
        const auto first = target.forward({bounds[result.other_on_right ? 2 : 0],
                                           bounds[1] + (bounds[3] - bounds[1]) * fraction});
        const auto second =
            other.forward({other_bounds[result.other_on_right ? 0 : 2],
                           other_bounds[1] + (other_bounds[3] - other_bounds[1]) * fraction});
        if (!finite(first) || !finite(second) ||
            (result.other_on_right ? first.x >= second.x : first.x <= second.x))
            return {};
        result.points.push_back((first + second) / 2.);
    }
    std::sort(result.points.begin(), result.points.end(),
              [](auto first, auto second) { return first.y < second.y; });
    for (std::size_t k = 1; k < result.points.size(); ++k)
        if (result.points[k].y - result.points[k - 1].y <= 1e-6)
            return {};
    return result;
}

inline cv::Mat assignedPageMask(const PageAssignment &assignment, cv::Size size,
                                const std::vector<cv::Point> &target_ink,
                                const std::vector<cv::Point> &other_ink, double clearance,
                                const FitCheckpoint &checkpoint = {}) {
    if (assignment.points.empty() || target_ink.size() < 3 || other_ink.size() < 3 ||
        size.width <= 0 || size.height <= 0 || !std::isfinite(clearance) || clearance < 0)
        return {};
    const double direction = assignment.other_on_right ? 1. : -1.;
    for (const auto &point : target_ink)
        if (direction * (point.x - assignment.column(point.y)) >= -clearance)
            return {};
    for (const auto &point : other_ink)
        if (direction * (point.x - assignment.column(point.y)) <= clearance)
            return {};
    cv::Mat mask(size, CV_8U, cv::Scalar(0));
    for (int y = 0; y < size.height; ++y) {
        if (y % 64 == 0 && checkpoint)
            checkpoint();
        const double x = assignment.column(y);
        if (cv::pointPolygonTest(target_ink, cv::Point2f(float(x), float(y)), true) >= -clearance ||
            cv::pointPolygonTest(other_ink, cv::Point2f(float(x), float(y)), true) >= -clearance)
            return {};
        const int column = static_cast<int>(std::clamp(std::ceil(x), 0., double(size.width)));
        if (assignment.other_on_right)
            mask.row(y).colRange(0, column).setTo(255);
        else
            mask.row(y).colRange(column, size.width).setTo(255);
    }
    return mask;
}

inline double numberAt(const nlohmann::json &object, const char *key) {
    const auto value = object.find(key);
    return value != object.end() && value->is_number() ? value->get<double>()
                                                       : std::numeric_limits<double>::quiet_NaN();
}

inline cv::Mat observedBlankPage(const PaperOutline &physical, cv::Size size, cv::Point2d target,
                                 const cv::Mat &blocked, bool assessed_blank, bool has_trusted_ink,
                                 bool classic_content_empty, std::size_t page_count,
                                 const FitCheckpoint &checkpoint = {}) {
    if (checkpoint)
        checkpoint();
    const auto &diagnostics = physical.diagnostics;
    const auto is = [&](const char *key, const nlohmann::json &value) {
        const auto found = diagnostics.find(key);
        return found != diagnostics.end() && *found == value;
    };
    const double coverage = numberAt(diagnostics, "target_reference_coverage");
    if (!assessed_blank || has_trusted_ink || !classic_content_empty || page_count != 1 ||
        !diagnostics.is_object() ||
        !is("method", "observed paper foreground and physical binding") ||
        !is("color_evidence", true) || !is("printed_area_added", false) ||
        !is("frame_filled", false) || diagnostics.contains("target_paper_on_sheet") ||
        !std::isfinite(coverage) || coverage < .95 || coverage > 1. ||
        !std::isfinite(physical.confidence) || physical.confidence < .85 ||
        physical.confidence > 1. || !std::isfinite(physical.uncertainty_px) ||
        physical.uncertainty_px < 0 || physical.observed_mask.type() != CV_8U ||
        physical.observed_mask.size() != size || physical.observed_mask.empty() ||
        !std::isfinite(target.x) || !std::isfinite(target.y) || target.x < 0 || target.y < 0 ||
        target.x >= size.width || target.y >= size.height ||
        (!blocked.empty() && (blocked.type() != CV_8U || blocked.size() != size)))
        return {};
    cv::Mat measured = physical.observed_mask != 0;
    if (cv::countNonZero(measured) >= .99 * measured.total())
        return {};
    cv::Mat labels;
    if (cv::connectedComponents(measured, labels, 8, CV_32S) != 2)
        return {};
    if (!blocked.empty())
        measured &= ~blocked;
    const cv::Point seed(static_cast<int>(target.x), static_cast<int>(target.y));
    if (!measured.at<unsigned char>(seed))
        return {};
    if (checkpoint)
        checkpoint();
    cv::connectedComponents(measured, labels, 8, CV_32S);
    return labels == labels.at<int>(seed);
}

inline bool hasMeasuredPaperSide(const nlohmann::json &diagnostics, const char *name,
                                 cv::Size size) {
    const auto refinement = diagnostics.find("boundary_refinement");
    if (size.width <= 0 || size.height <= 0 || refinement == diagnostics.end() ||
        !refinement->is_object())
        return false;
    const auto side = refinement->find(name);
    if (side == refinement->end() || !side->is_object())
        return false;
    const double observations = numberAt(*side, "observations"),
                 inliers = numberAt(*side, "inlier_fraction"),
                 scatter = numberAt(*side, "scatter_analysis_px");
    return std::isfinite(observations) && observations >= 50 && std::isfinite(inliers) &&
           inliers >= .75 && inliers <= 1. && std::isfinite(scatter) && scatter >= 0 &&
           scatter <= std::max(3., .005 * std::min(size.width, size.height));
}

inline bool hasObservedSilhouetteSide(const nlohmann::json &diagnostics, const char *name) {
    const auto evidence = diagnostics.find("silhouette_side_evidence");
    if (evidence == diagnostics.end() || !evidence->is_object())
        return false;
    const auto side = evidence->find(name);
    if (side == evidence->end() || !side->is_object())
        return false;
    const double observations = numberAt(*side, "observations"),
                 support = numberAt(*side, "support_fraction"),
                 run = numberAt(*side, "longest_supported_run");
    return std::isfinite(observations) && observations >= 50 && observations <= 101 &&
           std::isfinite(support) && support >= .75 && support <= 1. && std::isfinite(run) &&
           run >= 25 && run <= observations;
}

inline bool weakLayerBoundary(double evidence, double line_support, bool coarse,
                              double luminance_step, double hue_step,
                              std::size_t material_observations, std::size_t sampled_rows) {
    if (!std::isfinite(evidence) || evidence < 0 || !std::isfinite(line_support) ||
        line_support < 0 || line_support > 1.)
        return false;
    const bool unchanged_material =
        coarse && sampled_rows > 0 && material_observations >= (sampled_rows + 1) / 2 &&
        material_observations <= sampled_rows && std::isfinite(luminance_step) &&
        luminance_step >= 0 && luminance_step < .05 && std::isfinite(hue_step) && hue_step >= 0 &&
        hue_step < 8.;
    return evidence < 1. || (evidence < 2. && (line_support < .6 || unchanged_material));
}

inline double measuredSupportUncertainty(const nlohmann::json &diagnostics, const char *name,
                                         cv::Size size, double overall) {
    if (!std::isfinite(overall) || overall < 0)
        return std::numeric_limits<double>::infinity();
    const double baseline = std::max(2., .002 * std::min(size.width, size.height));
    double side = std::min(std::max(2., overall), baseline), explained = baseline;
    const auto bindings = diagnostics.find("bindings");
    if (bindings != diagnostics.end() && bindings->is_array())
        for (const auto &binding : *bindings) {
            if (!binding.is_object())
                continue;
            const auto uncertainty = binding.find("uncertainty_px"), where = binding.find("side");
            if (uncertainty == binding.end() || !uncertainty->is_number() ||
                where == binding.end() || !where->is_string())
                continue;
            const double value = uncertainty->get<double>();
            const auto at = where->get<std::string>();
            if (!std::isfinite(value) || value < 0 || (at != "left" && at != "right"))
                continue;
            explained = std::max(explained, value);
            if (at == name)
                side = std::max(side, value);
        }
    if (overall > explained)
        side = std::max(side, overall);
    if (hasMeasuredPaperSide(diagnostics, name, size))
        side = std::max(side, 1.5 * diagnostics.at("boundary_refinement")
                                        .at(name)
                                        .at("scatter_analysis_px")
                                        .get<double>());
    return side;
}

inline cv::Mat guardedPageExtension(const cv::Mat &measured, const cv::Mat &extension,
                                    const cv::Mat &outside_sides,
                                    const std::array<double, 4> &uncertainty,
                                    const FitCheckpoint &checkpoint = {}) {
    CV_Assert(measured.type() == CV_8U && extension.type() == CV_8U &&
              outside_sides.type() == CV_8U && measured.size() == extension.size() &&
              measured.size() == outside_sides.size());
    cv::Mat guarded = extension & (outside_sides != 0);
    for (int side = 0; side < 4; ++side) {
        if (checkpoint)
            checkpoint();
        const double residual = uncertainty[side] - 2.;
        if (std::isfinite(residual) && uncertainty[side] >= 0 && residual <= 0)
            continue;
        cv::Mat safe;
        if (!std::isfinite(residual) || uncertainty[side] < 0 ||
            residual >= std::min(measured.cols, measured.rows) / 2.)
            safe = cv::Mat::zeros(measured.size(), CV_8U);
        else {
            const int radius = static_cast<int>(std::ceil(residual));
            cv::erode(measured, safe,
                      cv::getStructuringElement(cv::MORPH_RECT, {2 * radius + 1, 2 * radius + 1}),
                      {-1, -1}, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
        }
        for (int y = 0; y < guarded.rows; ++y) {
            if (y % 64 == 0 && checkpoint)
                checkpoint();
            auto *pixel = guarded.ptr<unsigned char>(y);
            const auto *owner = outside_sides.ptr<unsigned char>(y),
                       *inside = safe.ptr<unsigned char>(y);
            for (int x = 0; x < guarded.cols; ++x)
                if ((owner[x] & (1 << side)) && !inside[x])
                    pixel[x] = 0;
        }
    }
    return guarded;
}

inline cv::Mat measuredPageExtension(const cv::Mat &page, const cv::Mat &measured,
                                     const cv::Mat &eligible, const cv::Mat &core,
                                     const cv::Mat &blocked, double side_length,
                                     nlohmann::json &diagnostics,
                                     const FitCheckpoint &checkpoint = {}) {
    if (checkpoint)
        checkpoint();
    CV_Assert(page.type() == CV_8U && measured.type() == CV_8U && eligible.type() == CV_8U &&
              core.type() == CV_8U && measured.size() == page.size() &&
              eligible.size() == page.size() && core.size() == page.size() &&
              (blocked.empty() || (blocked.type() == CV_8U && blocked.size() == page.size())));
    const int existing = cv::countNonZero(page), target = cv::countNonZero(core);
    if (!existing || !target || !std::isfinite(side_length) || side_length <= 0.)
        return {};
    const double target_coverage = double(cv::countNonZero(core & measured)) / target;
    const double page_coverage = double(cv::countNonZero(page & measured)) / existing;
    diagnostics["target_core_coverage"] = target_coverage;
    diagnostics["existing_page_coverage"] = page_coverage;
    if (target_coverage < .99 || page_coverage < .90)
        return {};

    cv::Mat exterior;
    cv::copyMakeBorder(~page, exterior, 1, 1, 1, 1, cv::BORDER_CONSTANT, 255);
    cv::floodFill(exterior, {0, 0}, 128, nullptr, 0, 0, 4);
    exterior = exterior(cv::Rect(1, 1, page.cols, page.rows)) == 128;
    cv::Mat extension = measured & exterior & eligible;
    if (!blocked.empty())
        extension &= ~blocked;
    if (cv::countNonZero(extension) < .01 * existing)
        return {};
    if (checkpoint)
        checkpoint();
    cv::Mat beside, labels, statistics, centers;
    cv::dilate(page, beside, cv::Mat::ones(3, 3, CV_8U));
    const int count = cv::connectedComponentsWithStats(extension, labels, statistics, centers, 8);
    std::vector<int> contacts(count, 0);
    for (int y = 0; y < labels.rows; ++y) {
        if (checkpoint && y % 64 == 0)
            checkpoint();
        const auto *label = labels.ptr<int>(y);
        const auto *near_page = beside.ptr<unsigned char>(y);
        for (int x = 0; x < labels.cols; ++x)
            if (label[x] && near_page[x])
                ++contacts[label[x]];
    }
    std::vector<bool> keep(count, false);
    int added = 0, contact = 0;
    for (int label = 1; label < count; ++label) {
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        keep[label] = area >= .01 * existing && contacts[label] >= std::max(8., .25 * side_length);
        if (keep[label]) {
            added += area;
            contact += contacts[label];
        }
    }
    if (!added)
        return {};
    for (int y = 0; y < labels.rows; ++y) {
        if (checkpoint && y % 64 == 0)
            checkpoint();
        const auto *label = labels.ptr<int>(y);
        auto *pixel = extension.ptr<unsigned char>(y);
        for (int x = 0; x < labels.cols; ++x)
            if (!keep[label[x]])
                pixel[x] = 0;
    }
    diagnostics["shared_border_pixels"] = contact;
    diagnostics["minimum_side_span_pixels"] = side_length;
    diagnostics["added_pixels"] = added;
    diagnostics["added_fraction"] = double(added) / existing;
    return extension;
}
} // namespace dewarper::detail
