#include "dewarper/document_stems.hpp"
#include "connected_components.hpp"
#include "gpu_analysis.hpp"
#include "statistics.hpp"
#include "document_analysis.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <vector>

namespace dewarper {
namespace {
using Points = std::vector<cv::Point2d>;
struct Stem {
    cv::Point2d first, last;
    int row = 0;
    double angle = 0.;
};

std::vector<Points> sortedBaselines(const std::vector<Points> &text_baselines) {
    std::vector<Points> sorted;
    for (auto points : text_baselines) {
        if (points.size() < 8)
            points.clear();
        else
            std::sort(points.begin(), points.end(), [](auto a, auto b) { return a.x < b.x; });
        sorted.push_back(std::move(points));
    }
    return sorted;
}
int nearestBaselineRow(const std::vector<Points> &sorted_baselines, cv::Point2d center,
                       const cv::Rect &box, double &baseline_slope) {
    int nearest_row = -1;
    double nearest_distance = 1e30;
    for (std::size_t row = 0; row < sorted_baselines.size(); ++row) {
        const auto &points = sorted_baselines[row];
        if (points.empty() || center.x < points.front().x - box.width ||
            center.x > points.back().x + box.width)
            continue;
        const auto right = std::lower_bound(points.begin(), points.end(), center.x,
                                            [](auto p, double at) { return p.x < at; });
        const auto index = std::clamp<std::ptrdiff_t>(right - points.begin(), 1, points.size() - 1);
        const auto before = points[index - 1], after = points[index];
        const double fraction =
            after.x > before.x ? std::clamp((center.x - before.x) / (after.x - before.x), 0., 1.)
                               : 0.;
        const double baseline = before.y + fraction * (after.y - before.y);
        const double distance = std::abs(box.br().y - 1 - baseline);
        if (distance < nearest_distance && distance < box.height * .28) {
            nearest_distance = distance;
            nearest_row = static_cast<int>(row);
            baseline_slope = (points.back().y - points.front().y) /
                             std::max(1., points.back().x - points.front().x);
        }
    }
    return nearest_row;
}

std::vector<Stem> dominantStems(const std::vector<Stem> &candidates) {
    constexpr double kThreshold = 1.25 * CV_PI / 180.;
    std::vector<double> angles;
    angles.reserve(candidates.size());
    for (const auto &c : candidates)
        angles.push_back(c.angle);
    std::sort(angles.begin(), angles.end());
    std::size_t best_size = 0;
    double best_angle = 1e30;
    std::size_t best_index = candidates.size();
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const double angle = candidates[i].angle;
        const auto lo = std::upper_bound(angles.begin(), angles.end(), angle - kThreshold);
        const auto hi = std::lower_bound(angles.begin(), angles.end(), angle + kThreshold);
        const std::size_t size = static_cast<std::size_t>(hi - lo);
        if (size > best_size * 1.2 || (size >= best_size * .85 && std::abs(angle) < best_angle)) {
            best_size = size;
            best_angle = std::abs(angle);
            best_index = i;
        }
    }
    std::vector<Stem> consensus;
    if (best_index < candidates.size()) {
        consensus.reserve(best_size);
        const double angle = candidates[best_index].angle;
        for (const auto &other : candidates)
            if (std::abs(other.angle - angle) < kThreshold)
                consensus.push_back(other);
    }
    return consensus;
}
} // namespace

std::vector<DocumentReferenceLine>
documentStemGuides(const cv::Mat &gray, const cv::Mat &page_mask,
                   const std::vector<std::vector<cv::Point2d>> &text_baselines,
                   const cv::Mat &stroke_contrast) {
    if (text_baselines.size() < 3)
        return {};
    cv::Mat ink, labels, statistics, centroids;
    cv::compare(stroke_contrast.empty() ? detail::strokeContrast(gray) : stroke_contrast, 18., ink,
                cv::CMP_GT);
    ink.setTo(0, page_mask == 0);
    detail::connectedComponentsWithStats(ink, labels, statistics, centroids);
    std::vector<cv::Vec4f> segments;
    cv::createLineSegmentDetector(cv::LSD_REFINE_STD)->detect(gray, segments);
    const auto baselines = sortedBaselines(text_baselines);
    std::map<int, std::vector<Stem>> glyph_stems;
    for (const auto &segment : segments) {
        cv::Point2d first(segment[0], segment[1]), last(segment[2], segment[3]);
        if (last.y < first.y)
            std::swap(first, last);
        const auto delta = last - first;
        if (delta.y < 10. || std::abs(delta.x) > delta.y * .20)
            continue;
        const auto center = (first + last) * .5;
        const int x = cvRound(center.x), y = cvRound(center.y);
        if (x < 3 || y < 3 || x >= gray.cols - 3 || y >= gray.rows - 3)
            continue;
        int label = 0;
        for (int offset = -2; offset <= 2; ++offset)
            if (labels.at<int>(y, x + offset) != 0) {
                label = labels.at<int>(y, x + offset);
                break;
            }
        if (label == 0)
            continue;
        const cv::Rect box = detail::componentBox(statistics, label);
        const double fill = statistics.at<int>(label, cv::CC_STAT_AREA) / double(box.area());
        if (box.height < 14 || box.height > gray.rows * .055 || box.width < 2 ||
            box.width > box.height * 1.4 || fill < .08 || fill > .8 || delta.y < box.height * .45 ||
            delta.y > box.height * 1.1)
            continue;
        double baseline_slope = 0.;
        const int nearest_row = nearestBaselineRow(baselines, center, box, baseline_slope);
        if (nearest_row < 0)
            continue;
        const double angle = std::atan(delta.x / delta.y) + std::atan(baseline_slope);
        if (std::abs(angle) > 8. * CV_PI / 180.)
            continue;
        glyph_stems[label].push_back({first, last, nearest_row, angle});
    }
    std::vector<Stem> candidates;
    for (auto &[label, stems] : glyph_stems) {
        std::vector<double> angles;
        for (const auto &stem : stems)
            angles.push_back(stem.angle);
        const double center = detail::upperMedianOrZero(angles);
        const auto best = std::min_element(stems.begin(), stems.end(), [center](auto a, auto b) {
            return std::abs(a.angle - center) < std::abs(b.angle - center);
        });
        candidates.push_back(*best);
    }
    if (candidates.size() < 12)
        return {};
    auto consensus = dominantStems(candidates);
    std::set<int> rows;
    double top = 1e30, bottom = -1e30;
    for (const auto &stem : consensus) {
        rows.insert(stem.row);
        top = std::min(top, stem.first.y);
        bottom = std::max(bottom, stem.last.y);
    }
    if (consensus.size() < 12 || rows.size() < 3 || bottom - top < gray.rows * .08)
        return {};
    std::sort(consensus.begin(), consensus.end(), [](auto a, auto b) {
        return a.first.y < b.first.y || (a.first.y == b.first.y && a.first.x < b.first.x);
    });
    std::vector<DocumentReferenceLine> result;
    const std::size_t step = std::max<std::size_t>(1, consensus.size() / 24);
    for (std::size_t index = 0; index < consensus.size(); index += step) {
        const auto &stem = consensus[index];
        std::vector<cv::Point2d> points;
        for (int i = 0; i < 9; ++i)
            points.push_back(stem.first + (stem.last - stem.first) * (i / 8.));
        result.push_back({"glyph_stem_" + std::to_string(result.size() + 1), 0, std::move(points)});
    }
    return result;
}
} // namespace dewarper
