#pragma once
#include "detection_spatial_index.hpp"
#include "gpu_analysis.hpp"
#include <opencv2/core.hpp>
#include <algorithm>
#include <cstddef>
#include <map>
#include <numeric>
#include <set>
#include <vector>

namespace dewarper::detail {
std::vector<std::vector<cv::Point2d>>
alignedTextBand(const std::vector<std::vector<cv::Point2d>> &rows, double width);

bool inconsistentMargin(const std::vector<cv::Point2d> &points, double height);

inline bool steppedMargin(const std::vector<cv::Point2d> &points, double height) {
    if (points.size() < 6)
        return false;
    for (std::size_t i = 1; i < points.size(); ++i) {
        const auto step = points[i] - points[i - 1];
        if (step.y > 0. && step.y < .035 * height &&
            std::abs(step.x) > std::max(.007 * height, .55 * step.y))
            return true;
    }
    return false;
}

inline cv::Mat printedBorderInk(const cv::Mat &gray) {
    cv::Mat blur, difference, ink;
    detail::gaussianBlur(gray, blur, {0, 0}, std::max(6., gray.cols * .005));
    cv::subtract(blur, gray, difference, cv::noArray(), CV_32F);
    cv::compare(difference, 18, ink, cv::CMP_GT);
    return ink;
}
inline cv::Mat textContrast(const cv::Mat &gray) {
    cv::Mat blur, contrast;
    detail::gaussianBlur(gray, blur, {0, 0}, std::max(7., std::min(gray.rows, gray.cols) * .013));
    cv::subtract(blur, gray, contrast);
    return contrast;
}
inline cv::Mat strokeContrast(const cv::Mat &gray) {
    cv::Mat background, contrast;
    detail::gaussianBlur(gray, background, {0, 0}, 8.);
    cv::subtract(background, gray, contrast);
    return contrast;
}
template <class Box, class WindowWidth, class Apart>
std::vector<std::vector<Box>> glyphRowGroups(const std::vector<Box> &boxes, int image_height,
                                             WindowWidth window_width, Apart apart) {
    std::vector<int> parent(boxes.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    DetectionSpatialIndex nearby_boxes(std::max(16., image_height * .01));
    for (std::size_t i = 0; i < boxes.size(); ++i)
        nearby_boxes.add(i, cv::Rect2d(boxes[i]));
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        const auto bounds = boxes[i];
        const cv::Rect2d neighborhood(bounds.x, bounds.y, window_width(bounds), bounds.height);
        for (const auto j : nearby_boxes.candidates(neighborhood)) {
            if (j <= i)
                continue;
            const auto a = boxes[i], b = boxes[j];
            if (apart(a, b))
                continue;
            const double overlap = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
            if (overlap > .28 * std::min(a.height, b.height))
                parent[root(j)] = root(i);
        }
    }
    std::map<int, std::vector<Box>> groups;
    for (std::size_t i = 0; i < boxes.size(); ++i)
        groups[root(i)].push_back(boxes[i]);
    std::vector<std::vector<Box>> rows;
    for (auto &[_, group] : groups)
        rows.push_back(std::move(group));
    return rows;
}
inline std::vector<cv::Point2d> evenlySampled(const std::vector<cv::Point2d> &points,
                                              std::size_t maximum) {
    const std::size_t count = std::min<std::size_t>(maximum, points.size());
    std::set<std::size_t> indices;
    for (std::size_t i = 0; i < count; ++i)
        indices.insert(
            count > 1 ? static_cast<std::size_t>((points.size() - 1) * i / double(count - 1)) : 0);
    std::vector<cv::Point2d> sampled;
    for (auto i : indices)
        sampled.push_back(points[i]);
    return sampled;
}
inline double cross(cv::Point2d a, cv::Point2d b) { return a.x * b.y - a.y * b.x; }
template <class Segment> cv::Point2d lineIntersection(const Segment &first, const Segment &second) {
    const auto u = first.b - first.a, v = second.b - second.a;
    return first.a + u * (cross(second.a - first.a, v) / cross(u, v));
}
} // namespace dewarper::detail
