#include "geometry_math.hpp"
#include "fit_math.hpp"
#include "dewarper/document_detection.hpp"
#include "connected_components.hpp"
#include "document_analysis.hpp"
#include "fit_checkpoints.hpp"
#include "statistics.hpp"
#include "dewarper/document_alignment.hpp"
#include "dewarper/document_rules.hpp"
#include "dewarper/document_stems.hpp"
#include "dewarper/document_margins.hpp"
#include "dewarper/document_ornaments.hpp"
#include "dewarper/messages.hpp"
#include "dewarper/numerics.hpp"
#include "detection_spatial_index.hpp"
#include "gpu_analysis.hpp"
#include "page_visibility.hpp"
#include "page_support.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <exception>
#include <iterator>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <set>

namespace dewarper {
namespace {
using Points = std::vector<cv::Point2d>;
using Edges = std::map<std::string, Points>;
using Json = nlohmann::json;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

int roundedPixel(double x) { return static_cast<int>(std::nearbyint(x)); }
double coordinate(const cv::Point2d &p, int axis) { return axis == 0 ? p.x : p.y; }
bool isVerticalSide(const std::string &side) { return side == "left" || side == "right"; }
double quantile(std::vector<double> values, double q) {
    return detail::selectedInterpolatedQuantileOrZero(std::move(values), q);
}
double median(const std::vector<double> &values) { return quantile(values, .5); }
double centralRange(const std::vector<double> &values) {
    return quantile(values, .99) - quantile(values, .01);
}
Json quantileOrNull(const std::vector<double> &values, double q) {
    return values.empty() ? Json(nullptr) : Json(quantile(values, q));
}
double mean(const std::vector<double> &values) {
    return values.empty() ? 0. : std::accumulate(values.begin(), values.end(), 0.) / values.size();
}
double range(const std::vector<double> &values) {
    if (values.empty())
        return 0.;
    auto bounds = std::minmax_element(values.begin(), values.end());
    return *bounds.second - *bounds.first;
}
std::vector<double> pointCoordinates(const Points &points, int axis) {
    std::vector<double> out;
    out.reserve(points.size());
    for (const auto &p : points)
        out.push_back(coordinate(p, axis));
    return out;
}
std::vector<double> finiteValues(std::vector<double> values) {
    values.erase(std::remove_if(values.begin(), values.end(),
                                [](double value) { return !std::isfinite(value); }),
                 values.end());
    return values;
}
double flatMedian(const PageModel &model, const Points &points, int axis) {
    return detail::finiteInterpolatedQuantile(pointCoordinates(model.inverse(points), axis), .5);
}
std::vector<double> absoluteDeviations(const std::vector<double> &values, double center = 0.) {
    std::vector<double> result;
    result.reserve(values.size());
    for (double v : values)
        result.push_back(std::abs(v - center));
    return result;
}
double robustSigma(const std::vector<double> &values) {
    return 1.4826 * median(absoluteDeviations(values, median(values)));
}
std::vector<double> valuesUnderMask(const cv::Mat &values, const cv::Mat &mask,
                                    bool inside = true) {
    cv::Mat data;
    values.convertTo(data, CV_64F);
    std::vector<double> out;
    out.reserve(values.total());
    for (int y = 0; y < data.rows; ++y)
        for (int x = 0; x < data.cols; ++x)
            if ((mask.at<uchar>(y, x) != 0) == inside)
                out.push_back(data.at<double>(y, x));
    return out;
}
std::pair<double, double> horizontalExtent(const Points &points) {
    const auto xs = pointCoordinates(points, 0);
    return {*std::min_element(xs.begin(), xs.end()), *std::max_element(xs.begin(), xs.end())};
}

struct LineFit {
    std::vector<double> error;
    double intercept = 0., slope = 0., center = 0.;
};
LineFit robustLine(const Points &points, int dependent = 1) {
    auto x = pointCoordinates(points, 1 - dependent), y = pointCoordinates(points, dependent);
    LineFit result;
    result.center = mean(x);
    for (double &v : x)
        v -= result.center;
    std::vector<double> weights(x.size(), 1.);
    for (int iteration = 0; iteration < 13; ++iteration) {
        double sum_w = 0, sum_wx = 0, sum_wxx = 0, sum_wy = 0, sum_wxy = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            double w = weights[i] * weights[i];
            sum_w += w;
            sum_wx += w * x[i];
            sum_wxx += w * x[i] * x[i];
            sum_wy += w * y[i];
            sum_wxy += w * x[i] * y[i];
        }
        double determinant = sum_w * sum_wxx - sum_wx * sum_wx;
        result.intercept = std::abs(determinant) > 1e-20
                               ? (sum_wy * sum_wxx - sum_wx * sum_wxy) / determinant
                               : mean(y);
        result.slope =
            std::abs(determinant) > 1e-20 ? (sum_w * sum_wxy - sum_wx * sum_wy) / determinant : 0.;
        result.error.resize(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            result.error[i] = y[i] - result.intercept - result.slope * x[i];
        double sigma = std::max(.65, robustSigma(result.error));
        for (std::size_t i = 0; i < x.size(); ++i)
            weights[i] = std::min(1., 1.8 * sigma / std::max(std::abs(result.error[i]), 1e-8));
    }
    return result;
}

std::pair<cv::Mat, bool> pageMask(const cv::Mat &gray) {
    int h = gray.rows, w = gray.cols;
    cv::Mat smooth, bright, labels, stats, centroids;
    cv::GaussianBlur(gray, smooth, {5, 5}, 1.);
    cv::threshold(smooth, bright, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    int closing = std::max(3, roundedPixel(std::min(h, w) * .004)) | 1;
    cv::morphologyEx(bright, bright, cv::MORPH_CLOSE, cv::Mat::ones(closing, closing, CV_8U));
    int component_count = cv::connectedComponentsWithStats(bright, labels, stats, centroids),
        page_label = -1, largest_area = 0;
    for (int i = 1; i < component_count; ++i) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area > h * w * .12 && stats.at<int>(i, cv::CC_STAT_WIDTH) > w * .25 &&
            stats.at<int>(i, cv::CC_STAT_HEIGHT) > h * .25 && area >= largest_area) {
            page_label = i;
            largest_area = area;
        }
    }
    if (page_label < 0)
        return {cv::Mat(gray.size(), CV_8U, cv::Scalar(255)), false};
    cv::Mat mask = labels == page_label;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::drawContours(mask, contours, -1, 255, cv::FILLED);
    return {mask, true};
}

Points traceMaskSide(const cv::Mat &mask, const std::string &side, int margin) {
    const int h = mask.rows, w = mask.cols;
    const bool vertical = isVerticalSide(side);
    const int extent = vertical ? h : w, across = vertical ? w : h;
    std::set<int> scan_lines;
    for (int i = 0; i < 180; ++i) {
        const int along = static_cast<int>(margin + (extent - 2 * margin - 1) * i / 179.);
        if (along >= 0 && along < extent)
            scan_lines.insert(along);
    }
    Points points;
    for (int along : scan_lines) {
        int first = -1, last = -1, count = 0;
        for (int offset = 0; offset < across; ++offset)
            if (mask.at<uchar>(vertical ? along : offset, vertical ? offset : along)) {
                if (first < 0)
                    first = offset;
                last = offset;
                ++count;
            }
        if (count < across * .18)
            continue;
        int boundary = (side == "left" || side == "top") ? first : last;
        if (boundary <= margin || boundary >= across - margin - 1)
            continue;
        points.emplace_back(vertical ? boundary : along, vertical ? along : boundary);
    }
    return points;
}
Points withoutSteepSections(const Points &points, int across_axis) {
    const int along_axis = 1 - across_axis;
    Points kept;
    for (std::size_t i = 0; i < points.size(); ++i) {
        double slope;
        if (i == 0 || i + 1 == points.size()) {
            auto lo = i ? i - 1 : i, hi = i ? i : i + 1;
            slope = (coordinate(points[hi], across_axis) - coordinate(points[lo], across_axis)) /
                    (coordinate(points[hi], along_axis) - coordinate(points[lo], along_axis));
        } else {
            double d1 = coordinate(points[i], along_axis) - coordinate(points[i - 1], along_axis),
                   d2 = coordinate(points[i + 1], along_axis) - coordinate(points[i], along_axis);
            slope = -d2 / (d1 * (d1 + d2)) * coordinate(points[i - 1], across_axis) +
                    (d2 - d1) / (d1 * d2) * coordinate(points[i], across_axis) +
                    d1 / (d2 * (d1 + d2)) * coordinate(points[i + 1], across_axis);
        }
        if (std::abs(slope) < .65)
            kept.push_back(points[i]);
    }
    return kept;
}
Edges paperEdges(const cv::Mat &mask, bool reject_outliers = true) {
    Edges edges;
    int h = mask.rows, w = mask.cols, margin = std::max(3, roundedPixel(std::min(h, w) * .003));
    for (const std::string side : {"left", "right", "top", "bottom"}) {
        const bool vertical = isVerticalSide(side);
        const int extent = vertical ? h : w;
        const auto points = traceMaskSide(mask, side, margin);
        if (points.size() < 10)
            continue;
        const int across_axis = vertical ? 0 : 1, along_axis = 1 - across_axis;
        Points filtered = withoutSteepSections(points, across_axis);
        if (filtered.size() < 10 || range(pointCoordinates(filtered, along_axis)) < extent * .16)
            continue;
        if (!reject_outliers && !vertical) {
            edges.emplace(side, std::move(filtered));
            continue;
        }
        auto fit = robustLine(filtered, across_axis);
        double scatter = std::max(1., robustSigma(fit.error));
        double threshold = std::max(extent * (vertical ? .006 : .025), 5 * scatter);
        Points accepted;
        for (std::size_t i = 0; i < filtered.size(); ++i)
            if (std::abs(fit.error[i]) < threshold)
                accepted.push_back(filtered[i]);
        if (accepted.size() >= 10)
            edges.emplace(side, std::move(accepted));
    }
    return edges;
}
cv::Rect2d edgeBounds(const Edges &edges) {
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    for (const auto &[_, points] : edges)
        for (auto p : points) {
            x0 = std::min(x0, p.x);
            x1 = std::max(x1, p.x);
            y0 = std::min(y0, p.y);
            y1 = std::max(y1, p.y);
        }
    return {x0, y0, x1 - x0, y1 - y0};
}
bool paperOutside(const cv::Mat &gray, const Edges &edges) {
    const cv::Mat inside = gray(cv::Rect(edgeBounds(edges)) & cv::Rect({}, gray.size())).clone();
    const double paper =
        quantile(std::vector<double>(inside.begin<uchar>(), inside.end<uchar>()), .75);
    const double reach = std::max(8., gray.cols * .006);
    int darker = 0;
    for (const auto &[side, points] : edges) {
        const bool vertical = isVerticalSide(side);
        const double outward = side == "left" || side == "top" ? -reach : reach;
        std::vector<double> near, far;
        for (const auto &point : points)
            for (const int steps : {1, 2}) {
                const cv::Point beyond(point + (vertical ? cv::Point2d(steps * outward, 0)
                                                         : cv::Point2d(0, steps * outward)));
                if (cv::Rect({}, gray.size()).contains(beyond))
                    (steps == 1 ? near : far).push_back(gray.at<uchar>(beyond));
            }
        if (!near.empty() && !far.empty() && std::max(median(near), median(far)) < paper * .8)
            ++darker;
    }
    return darker < 2;
}

std::vector<Edges> printedBorders(const cv::Mat &gray, const cv::Mat &foreground,
                                  double minimum_width, const cv::Mat &prepared_ink = {}) {
    int h = gray.rows, w = gray.cols;
    cv::Mat ink = prepared_ink.empty() ? detail::printedBorderInk(gray) : prepared_ink.clone();
    cv::Mat labels, stats, centroids;
    if (!foreground.empty()) {
        int radius = std::max(3, roundedPixel(std::min(h, w) * .03)) | 1;
        cv::Mat interior;
        detail::erode(foreground, interior, cv::Mat::ones(radius, radius, CV_8U));
        ink.setTo(0, interior == 0);
    }
    int closing = std::max(3, roundedPixel(std::min(h, w) * .002)) | 1;
    cv::morphologyEx(ink, ink, cv::MORPH_CLOSE, cv::Mat::ones(closing, closing, CV_8U));
    int count = cv::connectedComponentsWithStats(ink, labels, stats, centroids);
    std::vector<std::pair<double, Edges>> candidates;
    for (int i = 1; i < count; ++i) {
        int box_width = stats.at<int>(i, cv::CC_STAT_WIDTH),
            box_height = stats.at<int>(i, cv::CC_STAT_HEIGHT),
            area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (box_width < w * minimum_width || box_height < h * .45 ||
            area > box_width * box_height * .15)
            continue;
        cv::Mat mask = labels == i;
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        cv::drawContours(mask, contours, -1, 255, cv::FILLED);
        if (cv::countNonZero(mask) < double(box_width) * box_height * .60)
            continue;
        auto edges = paperEdges(mask, false);
        if (edges.size() == 4 && paperOutside(gray, edges))
            candidates.emplace_back(double(box_width) * box_height, std::move(edges));
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<Edges> selected;
    selected.reserve(candidates.size());
    for (auto &[_, edges] : candidates)
        selected.push_back(std::move(edges));
    return selected;
}
std::vector<Edges> closedPanels(const cv::Mat &gray, const cv::Mat &ink, bool holes_only = false) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(ink, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    const auto isHole = [&](std::size_t i) {
        int depth = 0;
        for (int parent = hierarchy[i][3]; parent >= 0; parent = hierarchy[parent][3])
            ++depth;
        return depth % 2 == 1;
    };
    std::vector<Edges> frames;
    for (std::size_t i = 0; i < contours.size(); ++i) {
        if (holes_only && !isHole(i))
            continue;
        const auto box = cv::boundingRect(contours[i]);
        const double area = std::abs(cv::contourArea(contours[i]));
        if (box.width < gray.cols * .20 || box.height < gray.rows * .07 ||
            area < gray.total() * .012 || area < box.area() * .80)
            continue;
        std::vector<cv::Point> corners;
        cv::approxPolyDP(contours[i], corners, cv::arcLength(contours[i], true) * .02, true);
        if (corners.size() != 4 || !cv::isContourConvex(corners))
            continue;
        const cv::Rect padded = cv::Rect(box.x - 10, box.y - 10, box.width + 20, box.height + 20) &
                                cv::Rect({}, gray.size());
        cv::Mat mask = cv::Mat::zeros(padded.size(), CV_8U);
        cv::drawContours(mask, contours, static_cast<int>(i), 255, cv::FILLED, cv::LINE_8,
                         cv::noArray(), std::numeric_limits<int>::max(), -padded.tl());
        auto sides = paperEdges(mask);
        if (sides.size() == 4) {
            for (auto &[side, points] : sides)
                for (auto &point : points)
                    point += cv::Point2d(padded.x, padded.y);
            frames.push_back(std::move(sides));
        }
    }
    return frames;
}
Edges projectingBorder(const cv::Mat &gray, cv::Rect &extent) {
    const int unit = std::min(gray.cols, gray.rows);
    if (unit < 700)
        return {};
    const int width = std::max(3, cvRound(unit * .0017)) | 1;
    const auto kernel = cv::Mat::ones(width, width, CV_8U);
    for (int level : {148, 172}) {
        cv::Mat ink;
        cv::morphologyEx(gray < level, ink, cv::MORPH_CLOSE, kernel);
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(ink, contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
        for (std::size_t i = 0; i < contours.size(); ++i) {
            const int parent = hierarchy[i][3];
            if (parent < 0)
                continue;
            const auto hole = cv::boundingRect(contours[i]);
            if (hole.width < .45 * gray.cols || hole.height < .45 * gray.rows ||
                cv::contourArea(contours[i]) < .91 * hole.area())
                continue;
            const auto box = cv::boundingRect(contours[parent]);
            const std::array<int, 4> tips{hole.x - box.x, hole.y - box.y, box.br().x - hole.br().x,
                                          box.br().y - hole.br().y};
            if (*std::min_element(tips.begin(), tips.end()) < .009 * unit ||
                *std::max_element(tips.begin(), tips.end()) > .06 * unit ||
                std::abs(tips[1] - tips[3]) > .012 * unit)
                continue;
            cv::Mat mask = cv::Mat::zeros(box.size(), CV_8U);
            cv::drawContours(mask, contours, static_cast<int>(i), 255, cv::FILLED, cv::LINE_8,
                             cv::noArray(), 0, -box.tl());
            auto edges = paperEdges(mask, false);
            if (edges.size() != 4)
                continue;
            for (auto &[_, points] : edges)
                for (auto &point : points)
                    point += cv::Point2d(box.x, box.y);
            extent = box;
            return edges;
        }
    }
    return {};
}

std::vector<Edges> printedInsetBorders(const cv::Mat &gray, const cv::Mat &prepared_ink = {}) {
    const cv::Mat raw = prepared_ink.empty() ? detail::printedBorderInk(gray) : prepared_ink;
    const int closing = std::max(3, roundedPixel(std::min(gray.rows, gray.cols) * .002)) | 1;
    cv::Mat ink;
    cv::morphologyEx(raw, ink, cv::MORPH_CLOSE, cv::Mat::ones(closing, closing, CV_8U));
    auto frames = closedPanels(gray, ink);
    if (!frames.empty())
        return frames;
    const int reach = std::max(5, roundedPixel(std::min(gray.rows, gray.cols) * .012)) | 1;
    cv::Mat across, down;
    cv::morphologyEx(raw, across, cv::MORPH_CLOSE, cv::Mat::ones(1, reach, CV_8U));
    cv::morphologyEx(raw, down, cv::MORPH_CLOSE, cv::Mat::ones(reach, 1, CV_8U));
    cv::bitwise_or(across, down, ink);
    const auto hasRaggedSide = [](const Edges &frame) {
        return std::any_of(frame.begin(), frame.end(), [](const auto &side) {
            const auto &[name, points] = side;
            const auto line = robustLine(points, isVerticalSide(name) ? 0 : 1);
            return quantile(absoluteDeviations(line.error), .9) > 3.;
        });
    };
    auto joined_frames = closedPanels(gray, ink, true);
    joined_frames.erase(std::remove_if(joined_frames.begin(), joined_frames.end(), hasRaggedSide),
                        joined_frames.end());
    return joined_frames;
}
std::vector<Points> splitPrintedLine(const Points &points, int axis) {
    if (points.empty())
        return {};
    const int along = 1 - axis;
    auto ordered = points;
    std::sort(ordered.begin(), ordered.end(),
              [along](auto a, auto b) { return coordinate(a, along) < coordinate(b, along); });
    std::vector<Points> segments(1);
    for (auto p : ordered) {
        if (!segments.back().empty()) {
            const auto previous = segments.back().back();
            const double distance = coordinate(p, along) - coordinate(previous, along);
            if (std::abs(coordinate(p, axis) - coordinate(previous, axis)) > 6. + distance * .15)
                segments.emplace_back();
        }
        segments.back().push_back(p);
    }
    segments.erase(std::remove_if(segments.begin(), segments.end(),
                                  [axis, along](const auto &line) {
                                      if (line.size() < 8)
                                          return true;
                                      const double span = range(pointCoordinates(line, along));
                                      const auto fit = robustLine(line, axis);
                                      return quantile(absoluteDeviations(fit.error), .95) >
                                             std::max(1.25, span * .015);
                                  }),
                   segments.end());
    if (segments.size() == 3) {
        const auto &left = segments.front();
        const auto &right = segments.back();
        Points joined = left;
        joined.insert(joined.end(), right.begin(), right.end());
        const auto fit = robustLine(joined, axis);
        const double span = range(pointCoordinates(joined, along));
        const double left_span = range(pointCoordinates(left, along));
        const double right_span = range(pointCoordinates(right, along));
        std::vector<double> panel_offsets;
        for (auto p : segments[1])
            panel_offsets.push_back(coordinate(p, axis) - fit.intercept -
                                    fit.slope * (coordinate(p, along) - fit.center));
        if (left_span > span * .08 && right_span > span * .08 &&
            std::abs(robustLine(left, axis).slope - robustLine(right, axis).slope) < .15 &&
            quantile(absoluteDeviations(fit.error), .95) < std::max(2., span * .015) &&
            std::abs(median(panel_offsets)) > std::max(8., span * .015)) {
            Points panel = std::move(segments[1]);
            segments = {std::move(joined), std::move(panel)};
        }
    }
    return segments;
}

cv::Mat textInk(const cv::Mat &contrast, const cv::Mat &mask, int image_width) {
    cv::Mat ink, safe;
    double threshold = std::max(13., quantile(valuesUnderMask(contrast, mask), .96) * .55);
    cv::compare(contrast, threshold, ink, cv::CMP_GT);
    int radius = std::max(3, roundedPixel(image_width * .012)) | 1;
    detail::erode(mask, safe, cv::Mat::ones(radius, radius, CV_8U));
    ink.setTo(0, safe == 0);
    return ink;
}
cv::Mat textComponentStatistics(const cv::Mat &contrast, const cv::Mat &mask, int image_width) {
    cv::Mat labels, stats, centroids;
    cv::connectedComponentsWithStats(textInk(contrast, mask, image_width), labels, stats,
                                     centroids);
    return stats;
}
std::vector<cv::Rect2d> glyphBoxes(const cv::Mat &stats, cv::Size size, bool include_small_glyphs) {
    const int h = size.height, w = size.width;
    const double minimum_height = include_small_glyphs ? 5. : std::max(5., h * .0035);
    std::vector<cv::Rect2d> boxes;
    for (int i = 1; i < stats.rows; ++i) {
        double x = stats.at<int>(i, cv::CC_STAT_LEFT), y = stats.at<int>(i, cv::CC_STAT_TOP),
               width = stats.at<int>(i, cv::CC_STAT_WIDTH),
               height = stats.at<int>(i, cv::CC_STAT_HEIGHT),
               area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (height >= minimum_height && height < h * .10 && width >= 2 && width >= height * .1 &&
            width < w * .15 && area >= 8 && area / (width * height) > .04 &&
            area / (width * height) < .95)
            boxes.emplace_back(x, y, width, height);
    }
    return boxes;
}
std::vector<cv::Rect2d> outermostBoxes(const std::vector<cv::Rect2d> &boxes, int image_height) {
    detail::DetectionSpatialIndex containing_boxes(std::max(16., image_height * .01));
    for (std::size_t i = 0; i < boxes.size(); ++i)
        containing_boxes.add(i, boxes[i]);
    std::vector<cv::Rect2d> ordered;
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        bool inner = false;
        auto b = boxes[i];
        for (const auto j : containing_boxes.candidates(b.tl())) {
            auto a = boxes[j];
            if (i != j && a.x <= b.x && a.y <= b.y && a.x + a.width >= b.x + b.width &&
                a.y + a.height >= b.y + b.height && a.area() > b.area() * 1.1) {
                inner = true;
                break;
            }
        }
        if (!inner)
            ordered.push_back(b);
    }
    std::sort(ordered.begin(), ordered.end(), [](auto a, auto b) { return a.x < b.x; });
    return ordered;
}
std::vector<std::vector<cv::Rect2d>> textRowSegments(const std::vector<cv::Rect2d> &ordered,
                                                     int image_height) {
    const auto groups = detail::glyphRowGroups(
        ordered, image_height, [](const cv::Rect2d &box) { return box.width + 3 * box.height; },
        [](const cv::Rect2d &a, const cv::Rect2d &b) {
            return b.x - (a.x + a.width) > 3 * std::min(a.height, b.height);
        });
    std::vector<std::vector<cv::Rect2d>> segments;
    for (const auto &group : groups) {
        std::vector<double> heights;
        for (auto b : group)
            heights.push_back(b.height);
        double typical = median(heights);
        std::vector<cv::Rect2d> segment;
        for (auto box : group) {
            if (!segment.empty() &&
                box.x - (segment.back().x + segment.back().width) > 5 * typical) {
                segments.push_back(segment);
                segment.clear();
            }
            segment.push_back(box);
        }
        if (!segment.empty())
            segments.push_back(segment);
    }
    return segments;
}
double quadraticBaselineResiduals(const Points &points, std::vector<double> &errors) {
    double sag = 0.;
    const double center = mean(pointCoordinates(points, 0));
    const double scale = range(pointCoordinates(points, 0));
    std::vector<double> weights(points.size(), 1.);
    for (int iteration = 0; iteration < 12; ++iteration) {
        cv::Matx33d matrix = cv::Matx33d::zeros();
        cv::Vec3d rhs(0., 0., 0.), coefficients;
        for (std::size_t i = 0; i < points.size(); ++i) {
            const double x = (points[i].x - center) / scale;
            const cv::Vec3d basis(1., x, x * x);
            matrix += weights[i] * basis * basis.t();
            rhs += weights[i] * basis * points[i].y;
        }
        if (!cv::solve(matrix, rhs, coefficients, cv::DECOMP_SVD))
            break;
        sag = coefficients[2] * .25;
        for (std::size_t i = 0; i < points.size(); ++i) {
            const double x = (points[i].x - center) / scale;
            errors[i] = points[i].y - coefficients.dot(cv::Vec3d(1., x, x * x));
        }
        const double scatter = std::max(.65, robustSigma(errors));
        for (std::size_t i = 0; i < points.size(); ++i)
            weights[i] = std::min(1., 1.5 * scatter / std::max(.01, std::abs(errors[i])));
    }
    return sag;
}
struct TextRow {
    Points baseline;
    Points glyph_bottoms;
};
std::optional<TextRow> segmentBaseline(const std::vector<cv::Rect2d> &group, int image_width,
                                       bool include_small_glyphs) {
    const std::size_t minimum_glyphs = include_small_glyphs ? 8 : 3;
    if (group.size() < minimum_glyphs)
        return std::nullopt;
    Points points;
    std::vector<double> heights, point_heights, point_widths;
    for (auto b : group)
        heights.push_back(b.height);
    const double height = median(heights);
    for (auto b : group)
        if (b.height >= height * .5) {
            points.emplace_back(b.x + b.width / 2, b.y + b.height - 1);
            point_heights.push_back(b.height);
            point_widths.push_back(b.width);
        }
    if (points.size() < minimum_glyphs)
        return std::nullopt;
    if (range(pointCoordinates(points, 0)) < image_width * .07)
        return std::nullopt;
    const auto line = robustLine(points);
    auto errors = line.error;
    const double line_scatter = median(absoluteDeviations(errors, median(errors)));
    if (points.size() >= 8 && line_scatter > std::max(.8, height * .06))
        quadraticBaselineResiduals(points, errors);
    double sigma = std::max(.75, robustSigma(errors)),
           limit = std::max(1.8, std::min(height * .15, sigma * 2.8));
    Points keep;
    std::vector<std::size_t> kept_indices;
    for (std::size_t i = 0; i < points.size(); ++i)
        if (std::abs(errors[i]) < limit) {
            keep.push_back(points[i]);
            kept_indices.push_back(i);
        }
    if (keep.size() < 6) {
        std::vector<double> kept_heights;
        bool letter_shapes = true;
        for (auto index : kept_indices) {
            kept_heights.push_back(point_heights[index]);
            letter_shapes &= point_widths[index] <= point_heights[index] * 1.8;
        }
        if (!letter_shapes ||
            (!kept_heights.empty() &&
             *std::max_element(kept_heights.begin(), kept_heights.end()) >
                 *std::min_element(kept_heights.begin(), kept_heights.end()) * 1.8))
            return std::nullopt;
    }
    if (keep.size() >= minimum_glyphs &&
        keep.size() >= points.size() * (include_small_glyphs ? .75 : .60) &&
        std::abs(line.slope) <= .6 && range(pointCoordinates(keep, 0)) >= image_width * .07)
        return TextRow{keep, points};
    return std::nullopt;
}
std::vector<cv::Rect2d> stackedGlyphs(const std::vector<cv::Rect2d> &group) {
    std::vector<cv::Rect2d> stacked;
    for (const auto &box : group) {
        if (!stacked.empty()) {
            auto &last = stacked.back();
            const double shared =
                std::min(last.x + last.width, box.x + box.width) - std::max(last.x, box.x);
            if (shared > .5 * std::min(last.width, box.width)) {
                last |= box;
                continue;
            }
        }
        stacked.push_back(box);
    }
    return stacked;
}
std::vector<cv::Rect2d> onDensestRows(std::vector<cv::Rect2d> group, const cv::Mat &ink) {
    for (auto &box : group) {
        const auto area = cv::Rect(box) & cv::Rect({}, ink.size());
        if (area.empty())
            continue;
        cv::Mat counts;
        cv::reduce(ink(area) / 255, counts, 1, cv::REDUCE_SUM, CV_32S);
        cv::Point densest;
        cv::minMaxLoc(counts, nullptr, nullptr, nullptr, &densest);
        box.y = area.y + densest.y - box.height + 1;
    }
    return group;
}
void addSupportedSmallTypeRows(const std::vector<Points> &small_rows,
                               const std::vector<Points> &small_extents, int image_height,
                               std::vector<Points> &baselines, std::vector<Points> *line_extents) {
    struct RowSpan {
        double left, right, y;
        double width() const { return right - left; }
        double overlap(const RowSpan &other) const {
            return std::min(right, other.right) - std::max(left, other.left);
        }
    };
    const auto span = [](const Points &row) {
        const auto [left, right] = horizontalExtent(row);
        return RowSpan{left, right, median(pointCoordinates(row, 1))};
    };
    std::vector<RowSpan> small_spans, existing_spans;
    for (const auto &row : small_rows)
        small_spans.push_back(span(row));
    for (const auto &existing : baselines)
        existing_spans.push_back(span(existing));
    for (std::size_t i = 0; i < small_rows.size(); ++i) {
        const auto &row = small_spans[i];
        int neighbors = 0;
        for (std::size_t j = 0; j < small_rows.size(); ++j) {
            if (i == j)
                continue;
            const auto &other = small_spans[j];
            const double distance = std::abs(row.y - other.y);
            if (distance >= 7. && distance <= image_height * .07 &&
                row.overlap(other) >= std::min(row.width(), other.width()) * .65)
                ++neighbors;
        }
        if (neighbors < 3)
            continue;
        const bool duplicate =
            std::any_of(existing_spans.begin(), existing_spans.end(), [&](const RowSpan &existing) {
                return std::abs(row.y - existing.y) < 5. &&
                       row.overlap(existing) > row.width() * .6;
            });
        if (duplicate)
            continue;
        baselines.push_back(small_rows[i]);
        existing_spans.push_back(row);
        if (line_extents)
            line_extents->push_back(small_extents[i]);
    }
}
std::vector<Points>
textBaselines(const cv::Mat &gray, const cv::Mat &mask, std::vector<Points> *line_extents = nullptr,
              bool include_small_glyphs = false, const cv::Mat &prepared_contrast = {},
              const cv::Mat &prepared_statistics = {}, TextScript script = TextScript::Latin) {
    int h = gray.rows, w = gray.cols;
    const auto contrast =
        prepared_contrast.empty() ? detail::textContrast(gray) : prepared_contrast;
    const cv::Mat stats = prepared_statistics.empty() ? textComponentStatistics(contrast, mask, w)
                                                      : prepared_statistics;
    const auto boxes = glyphBoxes(stats, gray.size(), include_small_glyphs);
    const auto ordered = outermostBoxes(boxes, h);
    std::vector<TextRow> rows;
    cv::Mat ink;
    for (const auto &group : textRowSegments(ordered, h)) {
        auto row = segmentBaseline(group, w, include_small_glyphs);
        if (!row && (script == TextScript::Han || script == TextScript::Japanese ||
                     script == TextScript::Hangul)) {
            const auto stacked = stackedGlyphs(group);
            if (stacked.size() < group.size())
                row = segmentBaseline(stacked, w, include_small_glyphs);
        }
        if (!row && script == TextScript::Arabic) {
            if (ink.empty())
                ink = textInk(contrast, mask, w);
            row = segmentBaseline(onDensestRows(group, ink), w, include_small_glyphs);
        }
        if (row)
            rows.push_back(std::move(*row));
    }
    if (script == TextScript::Arabic && !include_small_glyphs) {
        std::vector<cv::Rect2d> connected;
        for (const auto &box : ordered)
            if (box.height >= .005 * h && box.width >= std::max(4., .28 * box.height))
                connected.push_back(box);
        if (ink.empty())
            ink = textInk(contrast, mask, w);
        connected = onDensestRows(std::move(connected), ink);
        for (auto &box : connected) {
            box.y += box.height - .011 * h;
            box.height = .011 * h;
        }
        std::vector<TextRow> candidates;
        for (const auto &group : textRowSegments(connected, h))
            if (auto row = segmentBaseline(group, w, false))
                candidates.push_back(std::move(*row));
        const auto support = [&](const auto &collection) {
            int count = 0;
            for (const auto &row : collection)
                if (row.baseline.size() >= 8 && range(pointCoordinates(row.baseline, 0)) >= .25 * w)
                    ++count;
            return count;
        };
        if (support(candidates) >= std::max(5, support(rows) + 3))
            rows = std::move(candidates);
    }
    std::vector<Points> baselines;
    for (auto &row : rows) {
        baselines.push_back(std::move(row.baseline));
        if (line_extents)
            line_extents->push_back(std::move(row.glyph_bottoms));
    }
    if (!include_small_glyphs && h * .0035 > 5.) {
        std::vector<Points> small_extents;
        auto small_rows = textBaselines(gray, mask, &small_extents, true, contrast, stats, script);
        addSupportedSmallTypeRows(small_rows, small_extents, h, baselines, line_extents);
    }
    std::vector<double> levels;
    for (const auto &line : baselines)
        levels.push_back(median(pointCoordinates(line, 1)));
    std::vector<std::size_t> order(baselines.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return levels[a] < levels[b]; });
    const auto reorder = [&](std::vector<Points> &lines) {
        std::vector<Points> sorted;
        sorted.reserve(lines.size());
        for (auto i : order)
            sorted.push_back(std::move(lines[i]));
        lines = std::move(sorted);
    };
    reorder(baselines);
    if (line_extents)
        reorder(*line_extents);
    return baselines;
}
struct DocumentTextAnalysis {
    cv::Mat image, mask;
    bool observed_boundary = false;
    bool light_ink = false;
    std::vector<Points> rows, extents;
    cv::Mat contrast;
};
bool centralRowPosition(double x, double y, cv::Size size) {
    return x > size.width * .20 && x < size.width * .80 && y > size.height * .12 &&
           y < size.height * .90;
}
int coherentTextRowCount(const std::vector<Points> &rows, cv::Size size) {
    std::vector<double> wide_positions, narrow_positions;
    for (const auto &row : rows) {
        if (row.size() < 5)
            continue;
        const double width = range(pointCoordinates(row, 0));
        const double x = median(pointCoordinates(row, 0));
        const double y = median(pointCoordinates(row, 1));
        if (!centralRowPosition(x, y, size))
            continue;
        if (width >= size.width * .10)
            wide_positions.push_back(y);
        if (width >= size.width * .07)
            narrow_positions.push_back(y);
    }
    const int wide_count =
        range(wide_positions) >= size.height * .025 ? static_cast<int>(wide_positions.size()) : 0;
    if (narrow_positions.size() >= 3 && range(narrow_positions) >= size.height * .08)
        return std::max(wide_count, static_cast<int>(narrow_positions.size()));
    return wide_count;
}
bool hasCoherentTextLayout(const std::vector<Points> &rows, cv::Size size) {
    for (const auto &row : rows)
        if (row.size() >= 8 && range(pointCoordinates(row, 0)) >= size.width * .12 &&
            quantile(absoluteDeviations(robustLine(row).error), .8) <
                std::max(1.5, size.height * .0015))
            return true;
    const int count = coherentTextRowCount(rows, size);
    if (count >= 3)
        return true;
    if (count != 2)
        return false;
    std::vector<double> positions;
    std::size_t letters = 0;
    for (const auto &row : rows) {
        const double x = median(pointCoordinates(row, 0));
        const double y = median(pointCoordinates(row, 1));
        if (row.size() >= 5 && range(pointCoordinates(row, 0)) >= size.width * .10 &&
            centralRowPosition(x, y, size)) {
            letters += row.size();
            positions.push_back(y);
        }
    }
    return letters >= 20 && range(positions) >= size.height * .15;
}
bool rowsOnDarkStock(const cv::Mat &gray, const std::vector<Points> &rows) {
    std::vector<double> backgrounds;
    for (const auto &row : rows) {
        const auto xs = pointCoordinates(row, 0);
        const int y = roundedPixel(median(pointCoordinates(row, 1)));
        const int x = roundedPixel(*std::min_element(xs.begin(), xs.end()));
        const int width = std::max(1, roundedPixel(range(xs)));
        const int half_height = std::max(3, gray.rows / 100);
        const auto area =
            cv::Rect(x, y - half_height, width, half_height * 2) & cv::Rect({}, gray.size());
        if (!area.empty())
            backgrounds.push_back(cv::mean(gray(area))[0]);
    }
    return !backgrounds.empty() && median(backgrounds) <= 160.;
}
void excludeDarkSurround(const cv::Mat &gray, std::vector<Points> &rows,
                         std::vector<Points> &extents) {
    if (rows.empty() || rows.size() != extents.size() || std::min(gray.rows, gray.cols) < 600)
        return;
    const auto center = cv::Rect(gray.cols / 4, gray.rows / 4, gray.cols / 2, gray.rows / 2);
    const double paper = cv::mean(gray(center))[0];
    if (paper < 82.)
        return;
    const double limit = std::min(63., .51 * paper);
    const int step = std::max(1, gray.rows / 1000);
    std::size_t kept = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        int count = 0, light = 0;
        double sum = 0.;
        for (const auto &point : rows[i]) {
            const int x = roundedPixel(point.x), y = roundedPixel(point.y);
            if (x < 0 || x >= gray.cols)
                continue;
            for (int j = std::max(0, y - 10 * step); j <= y + 10 * step && j < gray.rows;
                 j += step) {
                const int value = gray.at<uchar>(j, x);
                sum += value;
                light += value >= 124;
                ++count;
            }
        }
        if (count >= 50 && sum < count * limit && 30 * light < count)
            continue;
        if (kept != i) {
            rows[kept] = std::move(rows[i]);
            extents[kept] = std::move(extents[i]);
        }
        ++kept;
    }
    rows.resize(kept);
    extents.resize(kept);
}
DocumentTextAnalysis analyzeDocumentText(const cv::Mat &gray,
                                         TextScript script = TextScript::Latin) {
    auto [mask, boundary] = pageMask(gray);
    DocumentTextAnalysis result{gray, mask, boundary, false, {}, {}, detail::textContrast(gray)};
    const auto native_contrast = result.contrast;
    result.rows = textBaselines(gray, mask, &result.extents, false, native_contrast, {}, script);
    excludeDarkSurround(gray, result.rows, result.extents);
    int best_score = coherentTextRowCount(result.rows, gray.size());
    if (hasCoherentTextLayout(result.rows, gray.size()))
        return result;
    cv::Mat reversed = 255 - gray;
    auto [dark_mask, dark_boundary] = pageMask(reversed);
    const cv::Mat full_mask(gray.size(), CV_8U, cv::Scalar(255));
    for (bool light_ink : {false, true}) {
        const auto &image = light_ink ? reversed : gray;
        const auto contrast = light_ink ? detail::textContrast(reversed) : native_contrast;
        for (const auto &[candidate_mask, observed] : std::vector<std::pair<cv::Mat, bool>>{
                 {dark_mask, dark_boundary}, {full_mask, false}}) {
            std::vector<Points> extents;
            auto rows = textBaselines(image, candidate_mask, &extents, false, contrast, {}, script);
            excludeDarkSurround(gray, rows, extents);
            const int score = coherentTextRowCount(rows, gray.size());
            if (light_ink && !rowsOnDarkStock(gray, rows))
                continue;
            if (hasCoherentTextLayout(rows, gray.size()) && score >= best_score + 2) {
                best_score = score;
                result = {image,           candidate_mask,     observed, light_ink,
                          std::move(rows), std::move(extents), contrast};
            }
        }
    }
    return result;
}
Edges textMargins(const std::vector<Points> &rows, cv::Size size) {
    Points left, right;
    for (const auto &row : rows) {
        if (row.size() < 8 || range(pointCoordinates(row, 0)) < size.width * .28)
            continue;
        const auto ends =
            std::minmax_element(row.begin(), row.end(), [](auto a, auto b) { return a.x < b.x; });
        left.push_back(*ends.first);
        right.push_back(*ends.second);
    }
    if (left.size() < 8)
        return {};
    Edges result;
    for (const auto &[name, points] :
         std::vector<std::pair<std::string, Points>>{{"left", left}, {"right", right}}) {
        const double tolerance = std::max(4., size.width * .007);
        Points accepted;
        double best_span = 0.;
        for (std::size_t first = 0; first < points.size(); ++first) {
            for (std::size_t last = first + 1; last < points.size(); ++last) {
                const double delta_y = points[last].y - points[first].y;
                if (std::abs(delta_y) < size.height * .10)
                    continue;
                const double slope = (points[last].x - points[first].x) / delta_y;
                if (std::abs(slope) > .4)
                    continue;
                Points consensus;
                for (auto point : points)
                    if (std::abs(point.x - points[first].x - slope * (point.y - points[first].y)) <
                        tolerance)
                        consensus.push_back(point);
                const double span = range(pointCoordinates(consensus, 1));
                if (consensus.size() > accepted.size() ||
                    (consensus.size() == accepted.size() && span > best_span)) {
                    accepted = std::move(consensus);
                    best_span = span;
                }
            }
        }
        if (accepted.size() >= 7 && accepted.size() >= points.size() * .55 &&
            best_span > size.height * .12)
            result.emplace(name, std::move(accepted));
    }
    return result.size() == 2 ? result : Edges{};
}

struct LineSegment {
    cv::Point2d a, b;
    double length;
};
bool segmentSupportsSide(const LineSegment &s, cv::Point2d a, cv::Point2d b, double fraction) {
    const double length = cv::norm(b - a);
    return s.length >= length * fraction &&
           std::min(cv::norm(s.a - a) + cv::norm(s.b - b), cv::norm(s.a - b) + cv::norm(s.b - a)) <
               length * (1.05 - fraction);
}
std::vector<LineSegment> joinCollinearSegments(const std::vector<LineSegment> &lines, double extent,
                                               double tolerance) {
    std::vector<LineSegment> joined = lines;
    const auto sameEnds = [&](const LineSegment &a, const LineSegment &b) {
        return (cv::norm(a.a - b.a) <= tolerance && cv::norm(a.b - b.b) <= tolerance) ||
               (cv::norm(a.a - b.b) <= tolerance && cv::norm(a.b - b.a) <= tolerance);
    };
    for (const auto &seed : lines) {
        const auto unit = (seed.b - seed.a) / seed.length;
        auto normalDistance = [&](cv::Point2d p) {
            p -= seed.a;
            return std::abs(p.x * unit.y - p.y * unit.x);
        };
        std::vector<cv::Point2f> points{seed.a, seed.b};
        for (const auto &line : lines) {
            const auto direction = (line.b - line.a) / line.length;
            if (std::abs(unit.dot(direction)) < .9995)
                continue;
            const double a = (line.a - seed.a).dot(unit);
            const double b = (line.b - seed.a).dot(unit);
            const double gap = std::max({0., std::min(a, b) - seed.length, -std::max(a, b)});
            if (std::max(normalDistance(line.a), normalDistance(line.b)) > tolerance ||
                gap > extent * .12)
                continue;
            points.push_back(line.a);
            points.push_back(line.b);
        }
        if (points.size() <= 4)
            continue;
        cv::Vec4f fit;
        cv::fitLine(points, fit, cv::DIST_L2, 0., .01, .01);
        const cv::Point2d direction(fit[0], fit[1]), origin(fit[2], fit[3]);
        double first = std::numeric_limits<double>::infinity(), last = -first;
        for (auto point : points) {
            const double t = (cv::Point2d(point) - origin).dot(direction);
            first = std::min(first, t);
            last = std::max(last, t);
        }
        const LineSegment fitted{origin + direction * first, origin + direction * last,
                                 last - first};
        if (std::any_of(joined.begin() + static_cast<std::ptrdiff_t>(lines.size()), joined.end(),
                        [&](const LineSegment &other) { return sameEnds(fitted, other); }))
            continue;
        joined.push_back(fitted);
    }
    return joined;
}
void keepLongestSegments(std::vector<LineSegment> &lines, std::size_t count) {
    std::sort(lines.begin(), lines.end(), [](auto a, auto b) { return a.length > b.length; });
    if (lines.size() > count)
        lines.resize(count);
}
Points sampledSide(cv::Point2d from, cv::Point2d to) {
    Points points;
    for (int n = 0; n < 100; ++n)
        points.push_back(from + (to - from) * (n / 99.));
    return points;
}
Edges longEdgeRectangle(const cv::Mat &gray) {
    cv::Mat smooth;
    cv::GaussianBlur(gray, smooth, {0, 0}, 3.);
    std::vector<cv::Vec4f> segments;
    cv::createLineSegmentDetector()->detect(smooth, segments);
    std::vector<LineSegment> horizontal, vertical;
    for (auto l : segments) {
        cv::Point2d a(l[0], l[1]), b(l[2], l[3]);
        const auto d = b - a;
        const double length = cv::norm(d);
        if (std::abs(d.y) < std::abs(d.x) * .35 && length > gray.cols * .15)
            horizontal.push_back({a, b, length});
        if (std::abs(d.x) < std::abs(d.y) * .35 && length > gray.rows * .10)
            vertical.push_back({a, b, length});
    }
    const double tolerance = std::max(3., std::min(gray.cols, gray.rows) * .004);
    horizontal = joinCollinearSegments(horizontal, gray.cols, tolerance);
    vertical = joinCollinearSegments(vertical, gray.rows, tolerance);
    keepLongestSegments(horizontal, 12);
    keepLongestSegments(vertical, 12);
    double best = gray.total() * .15;
    Edges result;
    for (std::size_t i = 0; i < horizontal.size(); ++i)
        for (std::size_t j = i + 1; j < horizontal.size(); ++j)
            for (std::size_t k = 0; k < vertical.size(); ++k)
                for (std::size_t l = k + 1; l < vertical.size(); ++l) {
                    auto top = horizontal[i], bottom = horizontal[j];
                    auto left = vertical[k], right = vertical[l];
                    if (top.a.y + top.b.y > bottom.a.y + bottom.b.y)
                        std::swap(top, bottom);
                    if (left.a.x + left.b.x > right.a.x + right.b.x)
                        std::swap(left, right);
                    const auto tl = detail::lineIntersection(top, left),
                               tr = detail::lineIntersection(top, right),
                               bl = detail::lineIntersection(bottom, left),
                               br = detail::lineIntersection(bottom, right);
                    if (!segmentSupportsSide(top, tl, tr, .85) ||
                        !segmentSupportsSide(bottom, bl, br, .85) ||
                        !segmentSupportsSide(left, tl, bl, .65) ||
                        !segmentSupportsSide(right, tr, br, .65))
                        continue;
                    std::vector<cv::Point2f> polygon{tl, tr, br, bl};
                    if (std::any_of(polygon.begin(), polygon.end(),
                                    [&](auto p) {
                                        return p.x < 2 || p.y < 2 || p.x > gray.cols - 3 ||
                                               p.y > gray.rows - 3;
                                    }) ||
                        !cv::isContourConvex(polygon))
                        continue;
                    const double area = std::abs(cv::contourArea(polygon));
                    if (area <= best)
                        continue;
                    best = area;
                    result = {{"top", sampledSide(tl, tr)},
                              {"bottom", sampledSide(bl, br)},
                              {"left", sampledSide(tl, bl)},
                              {"right", sampledSide(tr, br)}};
                }
    return result;
}
bool outlineContainsText(cv::InputArray outline, const std::vector<Points> &text, double ratio) {
    int inside = 0, total = 0;
    for (const auto &row : text)
        for (auto point : row) {
            ++total;
            if (cv::pointPolygonTest(outline, point * ratio, false) >= 0.)
                ++inside;
        }
    return inside >= total * .80;
}
std::vector<std::vector<cv::Point>> pageOutlineProposals(const cv::Mat &small) {
    cv::Mat blurred, edges;
    cv::GaussianBlur(small, blurred, {5, 5}, 1.);
    std::vector<std::vector<cv::Point>> contours;
    for (double threshold : {20., 30., 40.}) {
        cv::Canny(blurred, edges, threshold, threshold * 3.);
        cv::morphologyEx(edges, edges, cv::MORPH_CLOSE, cv::Mat::ones(3, 3, CV_8U));
        std::vector<std::vector<cv::Point>> candidates;
        cv::findContours(edges, candidates, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        contours.insert(contours.end(), candidates.begin(), candidates.end());
    }
    cv::Mat values, broad, detail, energy, texture;
    small.convertTo(values, CV_32F);
    cv::GaussianBlur(values, broad, {0, 0}, 3.);
    cv::absdiff(values, broad, detail);
    cv::GaussianBlur(detail, energy, {0, 0}, 12.);
    const cv::Mat all(small.size(), CV_8U, cv::Scalar(255));
    const double detail_threshold = std::max(7., quantile(valuesUnderMask(energy, all), .90) * .60);
    cv::compare(energy, detail_threshold, texture, cv::CMP_GT);
    cv::morphologyEx(texture, texture, cv::MORPH_CLOSE, cv::Mat::ones(21, 21, CV_8U));
    std::vector<std::vector<cv::Point>> textured_contours;
    cv::findContours(texture, textured_contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto &contour : textured_contours) {
        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);
        if (cv::contourArea(contour) >= cv::contourArea(hull) * .75)
            contours.push_back(std::move(hull));
    }
    return contours;
}
void scaleEdges(Edges &edges, double factor) {
    for (auto &[side, points] : edges)
        for (auto &point : points)
            point *= factor;
}
Edges apparentPageRectangle(const cv::Mat &gray, const std::vector<Points> &text) {
    const double ratio = std::min(1., 1500. / std::max(gray.cols, gray.rows));
    if (cvRound(gray.cols * ratio) < 2 || cvRound(gray.rows * ratio) < 2)
        return {};
    cv::Mat small;
    detail::resizeArea(gray, small, {}, ratio);
    const bool must_contain_text = hasCoherentTextLayout(text, gray.size());
    auto measured = longEdgeRectangle(small);
    if (!measured.empty()) {
        const std::vector<cv::Point2f> polygon{
            measured.at("top").front(), measured.at("top").back(), measured.at("bottom").back(),
            measured.at("bottom").front()};
        if (!must_contain_text || outlineContainsText(polygon, text, ratio)) {
            scaleEdges(measured, 1. / ratio);
            return measured;
        }
    }
    const int margin = std::max(2, roundedPixel(std::min(small.rows, small.cols) * .005));
    double best_area = 0.;
    std::vector<cv::Point> selected;
    for (const auto &contour : pageOutlineProposals(small)) {
        const double area = std::abs(cv::contourArea(contour));
        if (area < small.total() * .10 || area < best_area)
            continue;
        std::vector<cv::Point> polygon;
        cv::approxPolyDP(contour, polygon, cv::arcLength(contour, true) * .02, true);
        if (polygon.size() != 4 || !cv::isContourConvex(polygon))
            continue;
        const auto box = cv::boundingRect(polygon);
        if (box.x < margin || box.y < margin || box.br().x > small.cols - margin ||
            box.br().y > small.rows - margin || box.width < small.cols * .25 ||
            box.height < small.rows * .40 || area < box.area() * .70)
            continue;
        if (must_contain_text && !outlineContainsText(polygon, text, ratio))
            continue;
        best_area = area;
        selected = std::move(polygon);
    }
    if (selected.empty())
        return {};
    cv::Mat mask = cv::Mat::zeros(small.size(), CV_8U);
    cv::fillConvexPoly(mask, selected, 255);
    auto result = paperEdges(mask);
    if (result.size() != 4)
        return {};
    scaleEdges(result, 1. / ratio);
    return result;
}
Points measuredFoldGuide(const cv::Mat &gray, int split, int inward) {
    const int band = std::max(16, roundedPixel(gray.cols * .025));
    const int step = std::max(3, roundedPixel(gray.cols * .002));
    if (gray.rows < 4 || split - band - step < 0 || split + band + step >= gray.cols)
        return {};
    cv::Mat values, smooth;
    gray.colRange(split - band - step, split + band + step + 1).convertTo(values, CV_32F);
    cv::GaussianBlur(values, smooth, {0, 0}, step);
    Points candidates;
    for (int index = 0; index < 100; ++index) {
        const int y = roundedPixel(gray.rows * (.15 + .70 * index / 99.));
        const auto *row = smooth.ptr<float>(y);
        double best_contrast = 6.;
        int best_x = -1;
        for (int x = step; x <= 2 * band + step; ++x) {
            const double contrast = inward * (row[x + step] - row[x - step]);
            if (contrast > best_contrast) {
                best_contrast = contrast;
                best_x = x;
            }
        }
        if (best_x > step + band * .08 && best_x < step + band * 1.92)
            candidates.emplace_back(split - band - step + best_x, y);
    }
    if (candidates.size() < 70)
        return {};
    const auto line = robustLine(candidates, 0);
    if (std::abs(line.slope) > .25)
        return {};
    Points accepted;
    for (std::size_t i = 0; i < candidates.size(); ++i)
        if (std::abs(line.error[i]) <= std::max(3., band * .12))
            accepted.push_back(candidates[i]);
    if (accepted.size() < 70 || range(pointCoordinates(accepted, 1)) < gray.rows * .55)
        return {};
    return accepted;
}
bool wholeFrameVisible(const PageModel &model, cv::Size size) {
    constexpr int columns = 23, rows = 29;
    Points source;
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < columns; ++x)
            source.emplace_back((size.width - 1) * x / double(columns - 1),
                                (size.height - 1) * y / double(rows - 1));
    auto flat = model.inverse(source);
    for (auto p : flat)
        if (!std::isfinite(p.x) || !std::isfinite(p.y))
            return false;
    auto roundtrip = model.forward(flat);
    for (std::size_t i = 0; i < source.size(); ++i)
        if (cv::norm(roundtrip[i] - source[i]) > .05)
            return false;
    for (int y = 0; y < rows - 1; ++y)
        for (int x = 0; x < columns - 1; ++x) {
            auto origin = flat[y * columns + x], dx = flat[y * columns + x + 1] - origin,
                 dy = flat[(y + 1) * columns + x] - origin;
            if (dx.x * dy.y - dx.y * dy.x <= 0)
                return false;
        }
    return detail::coverage(model, size) == detail::Coverage::whole;
}
Json pointsJson(const Points &points) {
    Json out = Json::array();
    for (auto p : points)
        out.push_back({p.x, p.y});
    return out;
}
std::vector<std::string> edgeNames(const Edges &edges) {
    std::vector<std::string> out;
    for (const auto &[name, _] : edges)
        out.push_back(name);
    return out;
}

Points shoulderTips(const std::vector<double> &envelope, const cv::Rect &box, double first,
                    double last) {
    const int begin = roundedPixel(box.width * first);
    const int end = roundedPixel(box.width * last);
    std::vector<double> heights;
    for (int x = begin; x < end; ++x)
        if (std::isfinite(envelope[x]))
            heights.push_back(envelope[x]);
    if (heights.size() < (end - begin) * .8)
        return {};
    const double top = *std::min_element(heights.begin(), heights.end());
    if (top > box.y + box.height * .08 ||
        quantile(heights, .30) - top > std::max(6., box.height * .008))
        return {};
    const int spacing = std::max(6, roundedPixel(box.width * .008));
    Points tips;
    for (int x = begin; x < end; x += spacing) {
        int selected = x;
        for (int candidate = x; candidate < std::min(end, x + spacing); ++candidate)
            if (std::isfinite(envelope[candidate]) &&
                (!std::isfinite(envelope[selected]) || envelope[candidate] < envelope[selected]))
                selected = candidate;
        if (envelope[selected] <= top + std::max(3., box.height * .004))
            tips.emplace_back(box.x + selected, envelope[selected]);
    }
    if (tips.size() < 6 || range(pointCoordinates(tips, 0)) < box.width * .10)
        return {};
    return tips;
}
Points pairedContentTop(const cv::Mat &ink, const cv::Rect2d &reference, int closing) {
    cv::Mat joined, labels, statistics, centers;
    cv::morphologyEx(ink, joined, cv::MORPH_CLOSE, cv::Mat::ones(closing, closing, CV_8U));
    const int count = cv::connectedComponentsWithStats(joined, labels, statistics, centers);
    Points best;
    double best_span = 0.;
    for (int component = 1; component < count; ++component) {
        const cv::Rect box = detail::componentBox(statistics, component);
        if (box.width < reference.width * .85 || box.width > reference.width * 1.15 ||
            box.height < reference.height * .75 ||
            std::abs(box.br().y - (reference.y + reference.height)) > reference.height * .04 ||
            std::abs(box.x - reference.x) > reference.width * .08)
            continue;
        std::vector<double> envelope(box.width, nan);
        for (int x = box.x; x < box.br().x; ++x)
            for (int y = box.y; y < box.br().y; ++y)
                if (labels.at<int>(y, x) == component) {
                    envelope[x - box.x] = y;
                    break;
                }
        auto left = shoulderTips(envelope, box, 0., .28),
             right = shoulderTips(envelope, box, .72, 1.);
        if (left.empty() || right.empty())
            continue;
        const double left_y = median(pointCoordinates(left, 1));
        const double right_y = median(pointCoordinates(right, 1));
        const double left_width = range(pointCoordinates(left, 0));
        const double right_width = range(pointCoordinates(right, 0));
        if (std::abs(left_y - right_y) > box.height * .05 ||
            std::min(left_width, right_width) < std::max(left_width, right_width) * .55)
            continue;
        std::vector<double> middle;
        for (int x = roundedPixel(box.width * .45); x < roundedPixel(box.width * .55); ++x)
            if (std::isfinite(envelope[x]))
                middle.push_back(envelope[x]);
        if (middle.empty() || median(middle) < (left_y + right_y) * .5 + box.height * .012)
            continue;
        const std::size_t samples = std::min<std::size_t>({left.size(), right.size(), 12});
        Points paired = detail::evenlySampled(left, samples);
        const auto right_tips = detail::evenlySampled(right, samples);
        paired.insert(paired.end(), right_tips.begin(), right_tips.end());
        const double span = range(pointCoordinates(paired, 0));
        if (span > best_span) {
            best_span = span;
            best = std::move(paired);
        }
    }
    return best;
}

Points decorativeContentTop(const cv::Mat &gray, const cv::Mat &foreground, const Edges &frame) {
    if (frame.size() < 3)
        return {};
    const auto reference = edgeBounds(frame);
    if (reference.width < gray.cols * .45 || reference.height < gray.rows * .40)
        return {};
    cv::Mat values, smooth, ink;
    gray.convertTo(values, CV_32F);
    cv::GaussianBlur(values, smooth, {0, 0}, 7.);
    cv::compare(smooth - values, 18., ink, cv::CMP_GT);
    if (!foreground.empty())
        cv::bitwise_and(ink, foreground, ink);
    const int closing = std::max(3, roundedPixel(std::min(gray.rows, gray.cols) * .0015)) | 1;
    auto tips = pairedContentTop(ink, reference, closing);
    if (tips.empty() && closing < 7)
        tips = pairedContentTop(ink, reference, closing + 2);
    return tips;
}

void eraseIrregularShortRows(std::vector<Points> &rows) {
    rows.erase(std::remove_if(rows.begin(), rows.end(),
                              [](const auto &row) {
                                  return row.size() < 6 &&
                                         quantile(absoluteDeviations(robustLine(row).error), .9) >
                                             1.5;
                              }),
               rows.end());
}
bool hasStraightOppositeSides(const Edges &edges, int image_width) {
    if (!edges.count("left") || !edges.count("right"))
        return false;
    for (const auto side : {"left", "right"}) {
        const auto line = robustLine(edges.at(side), 0);
        if (quantile(absoluteDeviations(line.error), .90) > image_width * .003)
            return false;
    }
    return true;
}
bool opposingBows(const Edges &edges, int image_width) {
    double top = 0.;
    for (const auto side : {"top", "bottom"}) {
        const auto it = edges.find(side);
        if (it == edges.end() || it->second.size() < 40)
            return false;
        const auto &points = it->second;
        auto xs = pointCoordinates(points, 0);
        const double width = range(xs);
        if (width < image_width * .55)
            return false;
        std::sort(xs.begin(), xs.end());
        for (std::size_t i = 1; i < xs.size(); ++i)
            if (xs[i] - xs[i - 1] > width * .045)
                return false;
        std::vector<double> errors(points.size());
        const double sag = quadraticBaselineResiduals(points, errors) / width;
        if (std::abs(sag) < .014 || std::abs(sag) > .085 ||
            quantile(absoluteDeviations(errors), .95) > width * .0035)
            return false;
        if (top != 0.)
            return sag / top < -.2 && sag / top > -5.;
        top = sag;
    }
    return false;
}
void eraseJaggedSides(Edges &edges, cv::Size image_size) {
    for (auto it = edges.begin(); it != edges.end();) {
        const bool vertical = isVerticalSide(it->first);
        const auto line = robustLine(it->second, vertical ? 0 : 1);
        if (quantile(absoluteDeviations(line.error), .9) >
            (vertical ? image_size.width : image_size.height) * .008)
            it = edges.erase(it);
        else
            ++it;
    }
}
bool splitInterruptedFrameRules(Edges &edges, std::vector<Points> &frame_segments) {
    bool decorative_top = false;
    for (const std::string side : {"top", "bottom"}) {
        if (!edges.count(side))
            continue;
        auto segments = splitPrintedLine(edges.at(side), 1);
        if (side == "top" && segments.empty())
            decorative_top = true;
        if (segments.size() != 1 || segments.front().size() != edges.at(side).size()) {
            frame_segments.insert(frame_segments.end(), segments.begin(), segments.end());
            edges.erase(side);
        }
    }
    return decorative_top;
}
void trimToTracedBorder(Points &points, const std::vector<DocumentReferenceLine> &rules,
                        cv::Size image_size) {
    if (points.empty())
        return;
    const double x = median(pointCoordinates(points, 0));
    const auto side_ys = pointCoordinates(points, 1);
    const auto [side_top, side_bottom] = std::minmax_element(side_ys.begin(), side_ys.end());
    const DocumentReferenceLine *support = nullptr;
    double longest = 0.;
    for (const auto &rule : rules) {
        if (rule.orientation != 0 ||
            std::abs(median(pointCoordinates(rule.points, 0)) - x) > image_size.width * .035)
            continue;
        const auto ys = pointCoordinates(rule.points, 1);
        if (ys.empty())
            continue;
        const auto [top, bottom] = std::minmax_element(ys.begin(), ys.end());
        if (*bottom < *side_top || *top > *side_bottom)
            continue;
        const double span = *bottom - *top;
        if (span > longest) {
            support = &rule;
            longest = span;
        }
    }
    if (!support || longest < image_size.height * .25)
        return;
    const auto ys = pointCoordinates(support->points, 1);
    const double first = *std::min_element(ys.begin(), ys.end()),
                 last = *std::max_element(ys.begin(), ys.end());
    Points trimmed;
    std::copy_if(points.begin(), points.end(), std::back_inserter(trimmed),
                 [&](auto p) { return p.y >= first && p.y <= last; });
    if (trimmed.size() >= 10)
        points = std::move(trimmed);
}
double finiteOrClamped(double value) {
    return std::isfinite(value) ? value : (value < 0 ? -100. : 100.);
}
std::array<double, 2> documentImageResidualScales(const PageModel &model, cv::Point2d flat,
                                                  double reference_width) {
    const double u = model.unarc(flat.x);
    const auto frame = model.embedding(u, flat.y);
    const auto camera = model.rotation * frame[0] + model.translation;
    const auto along_x = model.rotation * (frame[1] / cv::norm(frame[1]));
    const auto along_y = model.rotation * frame[2];
    const auto projectDerivative = [&](cv::Vec3d direction) {
        return cv::Point2d(direction[0] * camera[2] - camera[0] * direction[2],
                           direction[1] * camera[2] - camera[1] * direction[2]) *
               (model.focal / (camera[2] * camera[2]));
    };
    const auto dx = projectDerivative(along_x), dy = projectDerivative(along_y);
    const double determinant = std::abs(dx.x * dy.y - dx.y * dy.x);
    std::array<double, 2> scales{determinant / std::max(1e-12, cv::norm(dy)),
                                 determinant / std::max(1e-12, cv::norm(dx))};
    for (double &scale : scales)
        scale = std::isfinite(scale)
                    ? std::clamp(scale, reference_width * .05, reference_width * 20.)
                    : reference_width;
    return scales;
}
void eraseStemsContradictingBlocks(std::vector<DocumentReferenceLine> &stems,
                                   const std::vector<DocumentReferenceLine> &aligned_blocks) {
    for (std::size_t i = 0; i + 1 < aligned_blocks.size(); ++i) {
        const auto &left = aligned_blocks[i], &right = aligned_blocks[i + 1];
        const auto block = left.name.substr(0, left.name.rfind('_'));
        if (left.name != block + "_left" || right.name != block + "_right")
            continue;
        const auto left_xs = pointCoordinates(left.points, 0);
        const auto right_xs = pointCoordinates(right.points, 0);
        auto ys = pointCoordinates(left.points, 1);
        const auto right_ys = pointCoordinates(right.points, 1);
        ys.insert(ys.end(), right_ys.begin(), right_ys.end());
        const double top = *std::min_element(ys.begin(), ys.end());
        const double bottom = *std::max_element(ys.begin(), ys.end());
        const double pitch =
            (bottom - top) / (std::max(left.points.size(), right.points.size()) - 1.);
        const double first = *std::min_element(left_xs.begin(), left_xs.end());
        const double last = *std::max_element(right_xs.begin(), right_xs.end());
        const double angle =
            std::atan((robustLine(left.points, 0).slope + robustLine(right.points, 0).slope) * .5);
        stems.erase(
            std::remove_if(stems.begin(), stems.end(),
                           [&](const DocumentReferenceLine &stem) {
                               const auto middle = (stem.points.front() + stem.points.back()) * .5;
                               const auto delta = stem.points.back() - stem.points.front();
                               return middle.x >= first && middle.x <= last &&
                                      middle.y >= top - pitch && middle.y <= bottom &&
                                      std::abs(std::atan(delta.x / delta.y) - angle) > CV_PI / 180.;
                           }),
            stems.end());
    }
}
std::vector<double> textRowDeviations(const PageModel &model, const std::vector<Points> &text,
                                      double reference_width) {
    std::vector<double> errors;
    for (const auto &row : text) {
        auto recovered = finiteValues(pointCoordinates(model.inverse(row), 1));
        for (double &v : recovered)
            v *= reference_width;
        auto centered = absoluteDeviations(recovered, median(recovered));
        errors.insert(errors.end(), centered.begin(), centered.end());
    }
    return errors;
}
bool distributedColumnRows(const std::vector<Points> &rows, double width, int height) {
    struct Span {
        double left, right, y;
    };
    std::vector<Span> spans;
    std::vector<double> ends;
    double support = 0.;
    for (const auto &row : rows) {
        if (row.size() < 8)
            continue;
        const auto [left, right] = horizontalExtent(row);
        if (right - left < width * .19)
            continue;
        const double relative_width = std::min(1., (right - left) / (width * .38));
        const double squared_width = relative_width * relative_width;
        support = std::fma(squared_width, squared_width, support);
        spans.push_back({left, right, mean(pointCoordinates(row, 1))});
        ends.push_back(left);
        ends.push_back(right);
    }
    if (support < 5.)
        return false;
    std::sort(ends.begin(), ends.end());
    double covered = 0.;
    for (std::size_t i = 1; i < ends.size(); ++i) {
        const double middle = (ends[i - 1] + ends[i]) * .5;
        int count = 0;
        double top = INFINITY, bottom = -INFINITY;
        for (const auto &span : spans)
            if (span.left <= middle && span.right >= middle) {
                ++count;
                top = std::min(top, span.y);
                bottom = std::max(bottom, span.y);
            }
        if (count >= 5 && bottom - top > height * .35)
            covered += ends[i] - ends[i - 1];
    }
    return covered > width * .50;
}

std::array<double, 2> physicalHorizontalErrors(const PageModel &model, const Edges &edges,
                                               double width) {
    std::array<double, 2> errors{INFINITY, INFINITY};
    int index = 0;
    for (const auto side : {"top", "bottom"}) {
        const auto found = edges.find(side);
        if (found == edges.end() || found->second.size() < 16)
            return errors;
        const auto [left, right] = horizontalExtent(found->second);
        if (right - left < width * .70)
            return errors;
        const auto flat = model.inverse(found->second);
        std::vector<double> heights, scales;
        for (const auto &point : flat) {
            if (!std::isfinite(point.y))
                return errors;
            heights.push_back(point.y);
            scales.push_back(documentImageResidualScales(model, point, width)[1]);
        }
        const double center = median(heights);
        for (std::size_t i = 0; i < heights.size(); ++i)
            heights[i] = std::abs(heights[i] - center) * scales[i];
        errors[index++] = quantile(heights, .90);
    }
    return errors;
}

bool physicalEdgesConfirmBend(const std::array<double, 2> &before,
                              const std::array<double, 2> &after) {
    for (int i = 0; i < 2; ++i)
        if (!std::isfinite(before[i]) || !std::isfinite(after[i]) || before[i] - after[i] <= .75 ||
            after[i] >= before[i] * .8)
            return false;
    return true;
}
} // namespace

nlohmann::json DocumentEvidence::toJson() const {
    Json result = {{"mode", "document"},
                   {"reference_boundary", reference_boundary},
                   {"text_baselines", Json::array()},
                   {"page_edges", Json::object()},
                   {"physical_page_edges", Json::object()},
                   {"reference_lines", Json::array()}};
    for (const auto &row : text_baselines)
        result["text_baselines"].push_back(pointsJson(row));
    for (const auto &[name, points] : page_edges)
        result["page_edges"][name] = pointsJson(points);
    for (const auto &[name, points] : physical_page_edges)
        result["physical_page_edges"][name] = pointsJson(points);
    for (const auto &line : reference_lines)
        result["reference_lines"].push_back({{"name", line.name},
                                             {"orientation", line.orientation},
                                             {"points", pointsJson(line.points)}});
    return result;
}

namespace {
Points dottedRule(const cv::Mat &band, int offset, bool vertical = false) {
    const int w = band.cols;
    cv::Mat smooth, contrast, peak;
    cv::GaussianBlur(band, smooth, {5, 5}, 1.);
    const int radius = std::max(3, roundedPixel(.012 * w));
    cv::morphologyEx(smooth, contrast, cv::MORPH_BLACKHAT, cv::Mat::ones(2 * radius + 1, 1, CV_8U));
    cv::dilate(contrast, peak, cv::Mat::ones(radius, radius, CV_8U));
    peak.convertTo(peak, CV_8U, vertical ? .58 : .55);
    cv::max(peak, vertical ? 11. : 19., peak);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(contrast > peak, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    struct Dash {
        cv::Point2d point;
        double width, height;
        int previous = -1, count = 1;
        double slope = 0.;
    };
    std::vector<Dash> marks;
    for (const auto &contour : contours) {
        const auto r = cv::boundingRect(contour);
        if (r.width < .005 * w || r.width > .04 * w || r.height < (vertical ? .0012 : .003) * w ||
            r.height > .019 * w || r.width < .85 * r.height ||
            r.width > (vertical ? 9. : 3.5) * r.height)
            continue;
        const auto m = cv::moments(contour);
        if (m.m00 >= .48 * r.area())
            marks.push_back({{m.m10 / m.m00, offset + m.m01 / m.m00},
                             static_cast<double>(r.width),
                             static_cast<double>(r.height)});
    }
    if (marks.size() < 16 || marks.size() > 1500)
        return {};
    std::sort(marks.begin(), marks.end(),
              [](const auto &a, const auto &b) { return a.point.x < b.point.x; });
    int best = 0;
    for (int i = 1; i < static_cast<int>(marks.size()); ++i) {
        auto &b = marks[i];
        for (int j = i - 1; j >= 0; --j) {
            const auto &a = marks[j];
            const auto d = b.point - a.point;
            if (d.x > 3.2 * b.width)
                break;
            if (a.count < b.count || std::abs(d.y) > .55 * d.x ||
                std::abs(a.height - b.height) > .41 * b.height ||
                std::abs(a.width - b.width) > .43 * b.width)
                continue;
            const double pitch = 2 * d.x / (a.width + b.width);
            if (pitch < .91 || pitch > 2.65 || (pitch > 1.45 && pitch < 1.86))
                continue;
            const double slope = d.y / d.x;
            if (a.count > 1 && std::abs(slope - a.slope) > .18)
                continue;
            b.previous = j;
            b.count = a.count + 1;
            b.slope = a.count == 1 ? slope : .6 * slope + .4 * a.slope;
        }
        if (b.count > marks[best].count)
            best = i;
    }
    Points row;
    for (int i = best; i >= 0; i = marks[i].previous)
        row.push_back(marks[i].point);
    if (row.size() >= 10) {
        const auto fit = robustLine(row);
        std::vector<double> widths;
        for (int i = best; i >= 0; i = marks[i].previous)
            widths.push_back(marks[i].width);
        const double width = median(widths);
        Points extended;
        for (const auto &mark : marks) {
            const auto p = mark.point;
            const double predicted = fit.intercept + fit.slope * (p.x - fit.center);
            if (std::abs(p.y - predicted) < .24 * width &&
                std::abs(mark.width - width) < .3 * width &&
                (extended.empty() || p.x > extended.back().x + .65 * width))
                extended.push_back(p);
        }
        if ((vertical || extended.size() > row.size()) && extended.size() * width > .42 * w) {
            std::reverse(extended.begin(), extended.end());
            row = std::move(extended);
        }
    }
    if (row.size() < 16 || row.front().x - row.back().x < .55 * w)
        return {};
    std::reverse(row.begin(), row.end());
    return row;
}

void appendDottedFrame(const cv::Mat &gray, std::vector<DocumentReferenceLine> &rules) {
    if (gray.cols < 480 || gray.rows < 480)
        return;
    const int height = gray.rows / 4, bottom = gray.rows - height;
    auto top_row = dottedRule(gray.rowRange(0, height), 0);
    if (top_row.empty())
        return;
    auto bottom_row = dottedRule(gray.rowRange(bottom, gray.rows), bottom);
    if (bottom_row.empty() ||
        std::abs(top_row.front().x - bottom_row.front().x) > .12 * gray.cols ||
        std::abs(top_row.back().x - bottom_row.back().x) > .12 * gray.cols ||
        std::min(top_row.size(), bottom_row.size()) <
            .76 * std::max(top_row.size(), bottom_row.size()))
        return;
    rules.push_back({"dotted_frame_top", 1, std::move(top_row)});
    rules.push_back({"dotted_frame_bottom", 1, std::move(bottom_row)});
    for (bool right : {false, true}) {
        const int extent = gray.cols / 4, start = right ? gray.cols - extent : 0;
        cv::Mat side;
        cv::transpose(gray.colRange(start, start + extent), side);
        auto column = dottedRule(side, start, true);
        if (column.empty())
            continue;
        for (auto &point : column)
            std::swap(point.x, point.y);
        const auto &a = right ? rules[0].points.back() : rules[0].points.front();
        const auto &b = right ? rules[1].points.back() : rules[1].points.front();
        if (cv::norm(column.front() - a) < .09 * gray.cols &&
            cv::norm(column.back() - b) < .09 * gray.cols)
            rules.push_back(
                {right ? "dotted_frame_right" : "dotted_frame_left", 0, std::move(column)});
    }
}

struct DocumentObservations {
    DocumentTextAnalysis analysis;
    Edges physical_edges;
    bool physical_rectangle = false;
    cv::Mat border_ink;
    std::vector<Edges> borders;
    Edges printed_edges;
    cv::Rect projecting_frame;
    std::vector<Points> text;
    std::vector<DocumentReferenceLine> rules, stems, ornaments, aligned_blocks, block_margins;
    std::vector<DocumentReferenceLine> compact_guides, dotted_frame;
};

void excludeObliqueRows(DocumentTextAnalysis &analysis, const Edges &edges) {
    auto &rows = analysis.rows;
    if (rows.size() < 3 || rows.size() != analysis.extents.size() ||
        !hasStraightOppositeSides(edges, analysis.image.cols))
        return;
    const auto left = robustLine(edges.at("left"), 0);
    const auto right = robustLine(edges.at("right"), 0);
    const auto start = [&](double y) { return left.intercept + left.slope * (y - left.center); };
    const auto width = [&](double y) {
        return right.intercept + right.slope * (y - right.center) - start(y);
    };
    const auto size = analysis.image.size();
    if (std::min(width(0.), width(size.height)) < .45 * size.width)
        return;
    const auto coordinate = [&](cv::Point2d p) { return (p.x - start(p.y)) / width(p.y); };
    std::array<Points, 2> edges_uv;
    for (int i = 0; i < 2; ++i) {
        const auto it = edges.find(i ? "bottom" : "top");
        if (it == edges.end() || it->second.size() < 24)
            return;
        auto &curve = edges_uv[i];
        for (const auto p : it->second) {
            const double u = coordinate(p);
            if (!curve.empty() && (u <= curve.back().x || u - curve.back().x > .045))
                return;
            curve.emplace_back(u, p.y);
        }
        std::vector<double> errors(curve.size());
        quadraticBaselineResiduals(curve, errors);
        if (curve.back().x - curve.front().x < .65 ||
            quantile(absoluteDeviations(errors), .95) > .004 * size.height)
            return;
    }
    const auto height = [](const Points &curve, double u) {
        const auto next = std::lower_bound(curve.begin(), curve.end(), u,
                                           [](cv::Point2d p, double x) { return p.x < x; });
        if (next == curve.begin() || next == curve.end())
            return nan;
        const auto &a = next[-1], &b = *next;
        return a.y + (b.y - a.y) * ((u - a.x) / (b.x - a.x));
    };
    const auto residual = [&](const Points &row) {
        Points flat;
        for (const auto p : row) {
            const double u = coordinate(p);
            const double a = height(edges_uv[0], u), b = height(edges_uv[1], u);
            if (a < p.y && p.y < b && b - a > .35 * size.height)
                flat.emplace_back(u, (p.y - a) * width(b) / ((b - a) * width(p.y)));
        }
        if (flat.size() < 6 || flat.size() < .8 * row.size() ||
            range(pointCoordinates(flat, 0)) < .12)
            return nan;
        return robustLine(flat).slope;
    };
    std::vector<double> offsets, supported;
    for (const auto &row : rows) {
        const double value = residual(row);
        offsets.push_back(value);
        if (std::isfinite(value) && row.size() >= 6)
            supported.push_back(value);
    }
    const bool sparse = supported.size() == 3 && rows.size() == 3;
    if (!sparse && (supported.size() < 4 || supported.size() < .55 * rows.size()))
        return;
    const double center = median(supported);
    const double spread = robustSigma(supported);
    if (std::abs(center) > .025 || spread > .02)
        return;
    const double limit = std::max(sparse ? .09 : .065, 5. * spread);
    std::size_t kept = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (std::abs(offsets[i] - center) > limit && std::abs(offsets[i]) > .06)
            continue;
        if (i != kept) {
            rows[kept] = std::move(rows[i]);
            analysis.extents[kept] = std::move(analysis.extents[i]);
        }
        ++kept;
    }
    rows.resize(kept);
    analysis.extents.resize(kept);
}

void discardDiagonalRules(DocumentObservations &observed) {
    if (!observed.text.empty() || observed.physical_edges.size() != 4)
        return;
    const bool isolated = observed.rules.size() == 1 && observed.printed_edges.empty() &&
                          observed.stems.empty() && observed.ornaments.empty();
    if (!isolated && (!observed.physical_rectangle || observed.rules.size() < 5))
        return;
    const auto slope = [](const Points &points, int axis) {
        const auto v = points.back() - points.front();
        const double span = axis ? v.x : v.y;
        return std::abs(span) > 1. ? (axis ? v.y : v.x) / span : nan;
    };
    const auto &edges = observed.physical_edges;
    for (int axis : {0, 1}) {
        const double a = slope(edges.at(axis ? "top" : "left"), axis);
        const double b = slope(edges.at(axis ? "bottom" : "right"), axis);
        if (!std::isfinite(a + b) || std::abs(a - b) > .035)
            continue;
        const auto deviation = [&](const DocumentReferenceLine &line) {
            return std::abs(slope(line.points, axis) - .5 * (a + b));
        };
        auto &rules = observed.rules;
        const auto aligned = std::count_if(rules.begin(), rules.end(), [&](const auto &line) {
            return line.orientation == axis && line.points.size() >= 4 && deviation(line) < .028;
        });
        if (aligned < 3 && !isolated)
            continue;
        rules.erase(std::remove_if(rules.begin(), rules.end(),
                                   [&](const auto &line) {
                                       return line.orientation == axis && line.points.size() >= 4 &&
                                              deviation(line) > .085;
                                   }),
                    rules.end());
    }
}

Edges repeatedMargins(const DocumentObservations &observed) {
    const auto &margins = observed.block_margins;
    const auto size = observed.analysis.image.size();
    if (margins.size() != 2 || observed.text.size() < 5 || margins[0].name != "text_block_left_1" ||
        margins[1].name != "text_block_right_1")
        return {};
    const auto &left = margins[0].points, &right = margins[1].points;
    bool anchored = false;
    for (const auto &margin : margins) {
        const auto &points = margin.points;
        if (points.size() < 8 || range(pointCoordinates(points, 1)) < .3 * size.height)
            return {};
        const auto error = quantile(absoluteDeviations(robustLine(points, 0).error), .9);
        if (!(error <= size.width * .005))
            return {};
        if (error < size.width * .0015 && range(pointCoordinates(points, 1)) > .5 * size.height)
            anchored = true;
    }
    const double a = median(pointCoordinates(left, 0)), b = median(pointCoordinates(right, 0));
    if (b - a < .4 * size.width)
        return {};
    std::vector<double> levels;
    for (const auto &row : observed.text) {
        const auto [lo, hi] = horizontalExtent(row);
        if (row.size() >= 8 && std::abs(lo - a) < .065 * size.width &&
            std::abs(hi - b) < .065 * size.width)
            levels.push_back(median(pointCoordinates(row, 1)));
    }
    if (levels.size() < (anchored ? 4u : 5u) || range(levels) < .35 * size.height)
        return {};
    return {{"left", left}, {"right", right}};
}

bool fragmentedRows(const std::vector<Points> &rows) {
    if (rows.size() < 8)
        return false;
    const auto short_rows =
        std::count_if(rows.begin(), rows.end(), [](const auto &row) { return row.size() < 10; });
    return short_rows * 2 > static_cast<int>(rows.size());
}

DocumentObservations gatherObservations(const cv::Mat &gray, const Edges &fold_edges,
                                        const detail::FitCheckpoints &check, TextScript script) {
    const int image_width = gray.cols;
    DocumentObservations observed;
    observed.analysis = analyzeDocumentText(gray, script);
    const auto &analysis = observed.analysis;
    auto &physical_edges = observed.physical_edges;
    auto &text = observed.text;
    if (analysis.observed_boundary)
        physical_edges = paperEdges(analysis.mask);
    for (const auto &[side, points] : fold_edges)
        physical_edges[side] = points;
    observed.border_ink = detail::printedBorderInk(analysis.image);
    observed.borders = printedBorders(analysis.image, analysis.mask, .45, observed.border_ink);
    if (!observed.borders.empty()) {
        observed.printed_edges = observed.borders.front();
        auto frame = projectingBorder(analysis.image, observed.projecting_frame);
        if (!frame.empty()) {
            observed.borders.front() = frame;
            observed.printed_edges = std::move(frame);
        }
    }
    check();
    if (fold_edges.empty() && observed.printed_edges.empty() && !fragmentedRows(analysis.rows))
        excludeObliqueRows(observed.analysis, physical_edges);
    text = analysis.rows;
    eraseIrregularShortRows(text);
    const auto stroke_contrast = detail::strokeContrast(analysis.image);
    observed.rules = traceDocumentRules(analysis.image, analysis.mask, stroke_contrast);
    if (observed.printed_edges.empty() && text.size() < 16)
        appendDottedFrame(analysis.image, observed.dotted_frame);
    observed.stems = documentStemGuides(analysis.image, analysis.mask, text, stroke_contrast);
    observed.ornaments =
        ornamentBoxGuides(analysis.image, analysis.mask, text, observed.border_ink);
    observed.block_margins = textBlockMarginGuides(analysis.image, analysis.mask, analysis.contrast,
                                                   &observed.aligned_blocks);
    if (fold_edges.empty() && observed.printed_edges.empty() && physical_edges.size() == 4 &&
        observed.stems.size() >= 12 && hasStraightOppositeSides(physical_edges, image_width)) {
        auto &margins = observed.block_margins;
        margins.erase(std::remove_if(margins.begin(), margins.end(),
                                     [&](const auto &margin) {
                                         const auto line = robustLine(margin.points, 0);
                                         return quantile(absoluteDeviations(line.error), .8) >
                                                std::max(1.5, .002 * image_width);
                                     }),
                      margins.end());
    }
    const auto divider = [&](const auto &rule) {
        return rule.orientation == 0 && range(pointCoordinates(rule.points, 1)) >= .4 * gray.rows;
    };
    if (text.size() >= 16 && std::any_of(observed.rules.begin(), observed.rules.end(), divider)) {
        auto &margins = observed.block_margins;
        margins.erase(std::remove_if(margins.begin(), margins.end(),
                                     [&](const auto &m) {
                                         return detail::steppedMargin(m.points, gray.rows);
                                     }),
                      margins.end());
    }
    eraseStemsContradictingBlocks(observed.stems, observed.aligned_blocks);
    observed.compact_guides = observed.aligned_blocks;
    observed.compact_guides.insert(observed.compact_guides.end(), observed.ornaments.begin(),
                                   observed.ornaments.end());
    if (observed.printed_edges.empty() &&
        !(physical_edges.count("left") && physical_edges.count("right"))) {
        auto rectangle = apparentPageRectangle(gray, text);
        if (!rectangle.empty()) {
            physical_edges = std::move(rectangle);
            observed.physical_rectangle = true;
        }
    }
    if (observed.physical_rectangle && !hasCoherentTextLayout(text, gray.size()))
        text.clear();
    const auto isPrintedLine = [&](const Points &row) {
        return row.size() >= 8 && range(pointCoordinates(row, 0)) >= image_width * .25;
    };
    if (!observed.physical_rectangle && text.size() < 3 &&
        hasStraightOppositeSides(physical_edges, image_width) &&
        (physical_edges.count("top") || physical_edges.count("bottom")) &&
        std::none_of(text.begin(), text.end(), isPrintedLine))
        text.clear();
    discardDiagonalRules(observed);
    return observed;
}

struct DocumentReference {
    Edges edges;
    std::string name;
    bool uses_physical_edges = false, reliable_fold_sides = false;
    double boundary_weight = 1., horizontal_boundary_weight = 1.;
    std::vector<Points> frame_segments;
    Points content_top;
    std::vector<Edges> inset_frames;
    bool paired_bows = false;
};

DocumentReference chooseReference(const DocumentObservations &observed, const Edges &fold_edges,
                                  const cv::Mat &gray) {
    const int image_height = gray.rows, image_width = gray.cols;
    const auto &analysis = observed.analysis;
    const auto &physical_edges = observed.physical_edges;
    const auto &printed_edges = observed.printed_edges;
    const auto &text = observed.text;
    const auto &rules = observed.rules;
    const auto &block_margins = observed.block_margins;
    const bool reliable_paper_sides =
        !observed.physical_rectangle && hasStraightOppositeSides(physical_edges, image_width);
    auto text_edges = printed_edges.empty() && !reliable_paper_sides
                          ? textMargins(analysis.extents, gray.size())
                          : Edges{};
    if (text_edges.empty() && printed_edges.empty() && !observed.physical_rectangle &&
        fold_edges.empty() && physical_edges.size() < 2)
        text_edges = repeatedMargins(observed);
    Edges edges = !printed_edges.empty() ? printed_edges
                                         : (!text_edges.empty() ? text_edges : physical_edges);
    const std::string name = !printed_edges.empty()
                                 ? "printed border"
                                 : (!text_edges.empty() ? "text margins" : "paper edges");
    const bool uses_physical_edges = printed_edges.empty() && text_edges.empty();
    if (uses_physical_edges)
        eraseJaggedSides(edges, gray.size());
    const bool paired_bows = uses_physical_edges && reliable_paper_sides && !text.empty() &&
                             !fragmentedRows(text) && fold_edges.empty() &&
                             (!edges.count("top") || !edges.count("bottom")) &&
                             opposingBows(physical_edges, image_width);
    if (paired_bows)
        for (const auto side : {"top", "bottom"})
            edges[side] = physical_edges.at(side);
    const bool printed_guidance = !text.empty() || !rules.empty();
    std::vector<double> broad_row_heights;
    for (const auto &row : text)
        if (row.size() >= 6 && range(pointCoordinates(row, 0)) >= image_width * .20)
            broad_row_heights.push_back(median(pointCoordinates(row, 1)));
    const bool distributed_text =
        broad_row_heights.size() >= 3 && range(broad_row_heights) >= image_height * .35;
    const bool long_printed_margin =
        std::any_of(block_margins.begin(), block_margins.end(), [&](const auto &margin) {
            return margin.points.size() >= 4 &&
                   range(pointCoordinates(margin.points, 1)) >= image_height * .35;
        });
    const bool reliable_fold_sides =
        !distributed_text && !long_printed_margin && !fold_edges.empty() && reliable_paper_sides &&
        uses_physical_edges && edges.count("left") && edges.count("right");
    const double boundary_weight =
        reliable_fold_sides ? 1.5 : (uses_physical_edges ? (printed_guidance ? .10 : 1.) : 1.5);
    const double horizontal_boundary_weight =
        uses_physical_edges && printed_guidance && !paired_bows ? .10 : 1.;

    std::vector<Points> frame_segments;
    const bool decorative_top =
        !uses_physical_edges && splitInterruptedFrameRules(edges, frame_segments);
    if (decorative_top)
        for (const auto side : {"left", "right"})
            if (edges.count(side))
                trimToTracedBorder(edges.at(side), rules, gray.size());
    auto content_top = decorative_top
                           ? decorativeContentTop(analysis.image, analysis.mask, printed_edges)
                           : Points{};
    std::vector<Edges> inset_frames;
    const auto reference_box =
        edges.empty() ? cv::Rect2d(0, 0, image_width, image_height) : edgeBounds(edges);
    for (auto frame : printedInsetBorders(analysis.image, observed.border_ink)) {
        const auto box = edgeBounds(frame);
        if (box.area() < reference_box.area() * .65)
            inset_frames.push_back(std::move(frame));
    }
    if (text.empty() && rules.empty() && edges.size() < 2)
        throw InsufficientDocumentGeometry("could not find enough text or visible paper boundaries "
                                           "to estimate a document projection");
    return {std::move(edges),          name,
            uses_physical_edges,       reliable_fold_sides,
            boundary_weight,           horizontal_boundary_weight,
            std::move(frame_segments), std::move(content_top),
            std::move(inset_frames),   paired_bows};
}

struct CameraObservations {
    CameraObservations(const DocumentObservations &observed, const DocumentReference &reference,
                       cv::Size size);
    const DocumentObservations &observed;
    const DocumentReference &reference;
    cv::Size size;
    bool has_opposite_sides = false;
    cv::Point2d principal;
    double focal = 0., reference_width = 0., reference_center_x = 0.;
    std::vector<Points> reference_rows;
    std::size_t printed_row_count = 0;
    Points observations;
    std::vector<int> row_indices;
    bool askew_edges = false;

    PageModel model(const std::vector<double> &p) const {
        const auto rotation = geometry_math::rotationFromVector(cv::Vec3d(p[0], p[1], p[2]));
        return PageModel(rotation, {p[3], 0., fit_math::exp(p[4])}, fit_math::exp(p[7]), principal,
                         p[5], p[6], reference_width, p.size() > 8 ? p[8] : 0.);
    }
    bool isEdge(int row) const { return row >= static_cast<int>(printed_row_count); }
    double rowWeight(int row) const {
        return !isEdge(row) || askew_edges ? 1. : reference.horizontal_boundary_weight;
    }
    void levelEdges(Points &flat, const std::vector<double> &image_scales,
                    const std::vector<double> &means, const std::vector<double> &weights) const;
    std::vector<double> residuals(const std::vector<double> &p) const;
};

CameraObservations::CameraObservations(const DocumentObservations &observed,
                                       const DocumentReference &reference, cv::Size size)
    : observed(observed), reference(reference), size(size) {
    const int image_height = size.height, image_width = size.width;
    const auto &edges = reference.edges;
    has_opposite_sides = edges.count("left") && edges.count("right");
    principal = cv::Point2d(image_width / 2., image_height / 2.);
    focal = std::max(image_height, image_width);
    reference_width = image_width;
    reference_center_x = image_width / 2.;
    if (has_opposite_sides) {
        const double left_x = median(pointCoordinates(edges.at("left"), 0));
        const double right_x = median(pointCoordinates(edges.at("right"), 0));
        reference_width = std::max(image_width * .15, right_x - left_x);
        reference_center_x = (left_x + right_x) / 2.;
    }
    reference_rows = observed.text;
    for (const auto &rule : observed.rules)
        if (rule.orientation == 1)
            reference_rows.push_back(rule.points);
    reference_rows.insert(reference_rows.end(), reference.frame_segments.begin(),
                          reference.frame_segments.end());
    if (!reference.content_top.empty())
        reference_rows.push_back(reference.content_top);
    for (const auto &frame : reference.inset_frames)
        for (const auto side : {"top", "bottom"})
            reference_rows.push_back(frame.at(side));
    printed_row_count = reference_rows.size();
    for (const std::string side : {"top", "bottom"})
        if (edges.count(side))
            reference_rows.push_back(detail::evenlySampled(edges.at(side), 35));
    if (reference_rows.empty())
        throw InsufficientDocumentGeometry("visible side boundaries need text or a horizontal "
                                           "paper edge to determine orientation");
    for (std::size_t i = 0; i < reference_rows.size(); ++i)
        for (auto p : reference_rows[i]) {
            observations.push_back(p);
            row_indices.push_back(i);
        }
}

void CameraObservations::levelEdges(Points &flat, const std::vector<double> &image_scales,
                                    const std::vector<double> &means,
                                    const std::vector<double> &weights) const {
    std::vector<double> centers(reference_rows.size(), 0.), spreads = centers, slopes = centers;
    const auto weight = [&](std::size_t i) { return image_scales[i] * image_scales[i]; };
    for (std::size_t i = 0; i < flat.size(); ++i)
        if (isEdge(row_indices[i]))
            centers[row_indices[i]] += finiteOrClamped(flat[i].x) * weight(i);
    for (std::size_t i = 0; i < reference_rows.size(); ++i)
        centers[i] /= weights[i];
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const int row = row_indices[i];
        if (!isEdge(row))
            continue;
        const double x = finiteOrClamped(flat[i].x) - centers[row];
        spreads[row] += x * x * weight(i);
        slopes[row] += x * (flat[i].y - means[row]) * weight(i);
    }
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const int row = row_indices[i];
        if (isEdge(row) && spreads[row] > 0.)
            flat[i].y -= slopes[row] / spreads[row] * (finiteOrClamped(flat[i].x) - centers[row]);
    }
}

std::vector<double> CameraObservations::residuals(const std::vector<double> &p) const {
    const int image_height = size.height, image_width = size.width;
    const auto &edges = reference.edges;
    const auto &inset_frames = reference.inset_frames;
    const double boundary_weight = reference.boundary_weight;
    const auto &stems = observed.stems;
    const auto candidate = model(p);
    auto flat = candidate.inverse(observations);
    std::vector<double> means(reference_rows.size(), 0.), weights(reference_rows.size(), 0.),
        image_scales(flat.size()), residual;
    residual.reserve(observations.size() + 400);
    for (std::size_t i = 0; i < flat.size(); ++i) {
        image_scales[i] = documentImageResidualScales(candidate, flat[i], reference_width)[1];
        const double weight = image_scales[i] * image_scales[i];
        flat[i].y = finiteOrClamped(flat[i].y);
        means[row_indices[i]] = std::fma(flat[i].y, weight, means[row_indices[i]]);
        weights[row_indices[i]] += weight;
    }
    for (std::size_t i = 0; i < reference_rows.size(); ++i)
        means[i] /= weights[i];
    if (askew_edges)
        levelEdges(flat, image_scales, means, weights);
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const double weight = rowWeight(row_indices[i]);
        const double sampling = std::sqrt(35. / reference_rows[row_indices[i]].size());
        residual.push_back((flat[i].y - means[row_indices[i]]) * image_scales[i] * weight *
                           sampling);
    }
    if (has_opposite_sides)
        for (const auto &[name, target] :
             std::vector<std::pair<std::string, double>>{{"left", -.5}, {"right", .5}})
            for (auto point : candidate.inverse(edges.at(name)))
                residual.push_back(
                    (finiteOrClamped(point.x) - target) *
                    documentImageResidualScales(candidate, point, reference_width)[0] *
                    boundary_weight * std::sqrt(35. / edges.at(name).size()));
    auto appendStraight = [&](const Points &points, int axis, double weight) {
        const auto flat_points = candidate.inverse(points);
        const auto values = pointCoordinates(flat_points, axis);
        std::vector<double> scales(points.size());
        double weighted_sum = 0., total_weight = 0.;
        for (std::size_t i = 0; i < points.size(); ++i) {
            scales[i] =
                documentImageResidualScales(candidate, flat_points[i], reference_width)[axis];
            const double precision = scales[i] * scales[i];
            weighted_sum = std::fma(finiteOrClamped(values[i]), precision, weighted_sum);
            total_weight += precision;
        }
        const double center = weighted_sum / total_weight;
        for (std::size_t i = 0; i < values.size(); ++i)
            residual.push_back((finiteOrClamped(values[i]) - center) * scales[i] * weight *
                               std::sqrt(35. / points.size()));
    };
    auto appendVertical = [&](const Points &points, double weight) {
        appendStraight(points, 0, weight);
    };
    if (!has_opposite_sides)
        for (const auto side : {"left", "right"})
            if (edges.count(side))
                appendVertical(edges.at(side), boundary_weight);
    for (const auto &frame : inset_frames)
        for (const auto side : {"left", "right"})
            appendVertical(frame.at(side), 1.5);
    for (const auto &rule : observed.rules)
        if (rule.orientation == 0)
            appendVertical(rule.points, 1.5);
    for (const auto &margin : observed.block_margins)
        appendVertical(margin.points, .6);
    for (const auto &guide : observed.compact_guides) {
        const int axis = guide.orientation;
        const double span = range(pointCoordinates(guide.points, 1 - axis));
        const double extent = axis == 0 ? image_height : image_width;
        appendStraight(guide.points, axis, .6 * std::max(1., extent * .15 / std::max(8., span)));
    }
    for (const auto &stem : stems) {
        const double span = range(pointCoordinates(stem.points, 1));
        appendVertical(stem.points, .30 * image_height * .15 /
                                        (std::max(8., span) * std::sqrt(double(stems.size()))));
    }
    residual.insert(residual.end(), {p[0] * .1, p[1] * .1, p[5] * .1, p[6] * .5,
                                     std::max(0., std::fma(1.5, std::abs(p[6]), -std::abs(p[5]))) *
                                         reference_width * .2,
                                     (p[7] - std::log(focal)) * .2});
    if (!stems.empty() && !edges.count("left") && !edges.count("right") &&
        observed.block_margins.empty() && observed.ornaments.empty() && observed.rules.empty() &&
        inset_frames.empty() && !observed.text.empty()) {
        double top = image_height, bottom = 0.;
        for (const auto &line : observed.text)
            for (const auto &point : line) {
                top = std::min(top, static_cast<double>(point.y));
                bottom = std::max(bottom, static_cast<double>(point.y));
            }
        double left = image_width, right = 0.;
        for (const auto &guide : observed.aligned_blocks)
            if (guide.orientation == 0)
                for (const auto &point : guide.points) {
                    left = std::min(left, static_cast<double>(point.x));
                    right = std::max(right, static_cast<double>(point.x));
                }
        const double span = std::max((bottom - top) / image_height, (right - left) / image_width);
        const double scarcity = std::clamp(.55 - span, 0., .4);
        if (scarcity > 0.)
            residual.insert(residual.end(), 12, p[0] * .035 * scarcity * image_height);
    }
    if (p.size() > 8)
        residual.push_back(p[8] * .03);
    return residual;
}

struct CameraFit {
    PageModel model;
    std::string mode;
    bool success = true, has_vertical_evidence = false;
};

double rowDeviation(const CameraObservations &camera, const std::vector<double> &p,
                    std::optional<int> parity = std::nullopt) {
    const auto terms = camera.residuals(p);
    std::vector<double> kept;
    for (std::size_t i = 0; i < camera.observations.size(); ++i)
        if (!parity || camera.row_indices[i] % 2 == *parity)
            kept.push_back(terms[i]);
    return kept.empty() ? 0. : median(absoluteDeviations(kept));
}
std::vector<double> withoutRows(std::vector<double> terms, const CameraObservations &camera,
                                const std::vector<bool> &rows) {
    for (std::size_t i = 0; i < camera.observations.size(); ++i)
        if (rows[camera.row_indices[i]])
            terms[i] = 0.;
    return terms;
}
double lineDeviation(const CameraObservations &camera, const std::vector<double> &p,
                     const std::vector<bool> &rows) {
    const auto terms = camera.residuals(p);
    std::vector<double> kept;
    for (std::size_t i = 0; i < camera.observations.size(); ++i)
        if (rows[camera.row_indices[i]])
            kept.push_back(std::abs(terms[i]) / camera.rowWeight(camera.row_indices[i]));
    return kept.empty() ? 0. : quantile(kept, .9);
}
std::array<std::vector<bool>, 2> longLineHalves(const CameraObservations &camera) {
    std::vector<std::pair<double, int>> lines;
    for (std::size_t i = 0; i < camera.reference_rows.size(); ++i) {
        const auto &row = camera.reference_rows[i];
        if (row.size() >= 8 && range(pointCoordinates(row, 0)) > camera.reference_width * .38)
            lines.emplace_back(mean(pointCoordinates(row, 1)), static_cast<int>(i));
    }
    std::sort(lines.begin(), lines.end());
    std::array<std::vector<bool>, 2> halves;
    if (lines.size() < 2 || lines.back().first - lines.front().first < camera.size.height * .2)
        return halves;
    for (auto &half : halves)
        half.assign(camera.reference_rows.size(), false);
    for (std::size_t i = 0; i < lines.size(); ++i)
        halves[i % 2][lines[i].second] = true;
    return halves;
}
bool bendsSheetEdges(const CameraObservations &camera, const PageModel &straight,
                     const PageModel &curled) {
    const auto &edges = camera.observed.physical_edges;
    const auto before = physicalHorizontalErrors(straight, edges, camera.reference_width);
    const auto after = physicalHorizontalErrors(curled, edges, camera.reference_width);
    for (int i = 0; i < 2; ++i)
        if (std::isfinite(before[i]) && !(after[i] <= before[i] * 1.75))
            return true;
    return false;
}
double widthDisagreement(const CameraObservations &camera, const PageModel &first,
                         const PageModel &second) {
    Points row;
    for (int i = 0; i <= 8; ++i)
        row.emplace_back(camera.reference_center_x + camera.reference_width * (i - 4) / 8.,
                         camera.principal.y);
    const auto a = first.inverse(row), b = second.inverse(row);
    double worst = 0.;
    for (std::size_t i = 0; i < row.size(); ++i)
        worst = std::max(worst, std::abs(finiteOrClamped(a[i].x) - finiteOrClamped(b[i].x)));
    return worst;
}
double proportion(const CameraObservations &camera, const PageModel &model) {
    const auto flat = model.inverse(
        Points{{camera.reference_center_x, camera.principal.y - camera.size.height * .25},
               {camera.reference_center_x, camera.principal.y + camera.size.height * .25}});
    return finiteOrClamped(flat[1].y) - finiteOrClamped(flat[0].y);
}
void fitCurlFromLongLines(const CameraObservations &seen, const std::vector<double> &plane,
                          std::vector<double> lower, std::vector<double> upper,
                          const LeastSquaresOptions &options, CameraFit &fit,
                          const detail::FitCheckpoints &check) {
    auto camera = seen;
    camera.askew_edges = true;
    const auto halves = longLineHalves(camera);
    if (halves[0].empty())
        return;
    std::vector<bool> lines(halves[0].size());
    for (std::size_t i = 0; i < lines.size(); ++i)
        lines[i] = halves[0][i] || halves[1][i];
    lower.push_back(-12.);
    upper.push_back(12.);
    const auto curled = [&](double rate, const std::vector<bool> *held) {
        auto start = plane;
        start.push_back(rate);
        start[5] = rate > 0 ? .15 : -.15;
        return leastSquares(
            [&](const std::vector<double> &p) {
                auto terms = camera.residuals(p);
                return held ? withoutRows(std::move(terms), camera, *held) : terms;
            },
            start, lower, upper, options);
    };
    const std::array<double, 4> rates{-6., -2., 2., 6.};
    std::array<LeastSquaresResult, 4> fits;
    detail::parallelTasks(static_cast<int>(rates.size()), [&](int i) {
        check();
        fits[i] = curled(rates[i], nullptr);
    });
    check();
    int best = -1;
    for (int i = 0; i < 4; ++i)
        if (usableFit(fits[i], lower.size()) && (best < 0 || fits[i].cost < fits[best].cost))
            best = i;
    if (best < 0)
        return;
    auto model = camera.model(fits[best].parameters);
    const double straight = lineDeviation(camera, plane, lines),
                 deviation = lineDeviation(camera, fits[best].parameters, lines);
    if (straight - deviation <= camera.size.width * .0002 || deviation >= straight * .6 ||
        !wholeFrameVisible(model, camera.size) ||
        bendsSheetEdges(camera, camera.model(plane), model))
        return;
    if (std::abs(proportion(camera, model) / proportion(camera, camera.model(plane)) - 1.) > .02)
        return;
    std::array<bool, 2> confirmed{};
    detail::parallelTasks(2, [&](int half) {
        check();
        const auto others = curled(rates[best], &halves[half]);
        confirmed[half] = usableFit(others, lower.size()) &&
                          lineDeviation(camera, others.parameters, halves[half]) <
                              lineDeviation(camera, plane, halves[half]) * .75 &&
                          widthDisagreement(camera, model, camera.model(others.parameters)) < .005;
    });
    check();
    if (confirmed[0] && confirmed[1]) {
        fit.model = std::move(model);
        fit.success = fits[best].success;
        fit.mode = "pinhole camera and one developable document bend toward the gutter";
    }
}
void fitGutterCurl(const CameraObservations &camera, const std::vector<double> &base,
                   double base_deviation, std::vector<double> lower, std::vector<double> upper,
                   const LeastSquaresOptions &options, CameraFit &fit,
                   const detail::FitCheckpoints &check) {
    const auto residuals = [&](const std::vector<double> &p) { return camera.residuals(p); };
    lower.push_back(-12.);
    upper.push_back(12.);
    const std::array<double, 4> rates{-6., -2., 2., 6.};
    std::array<LeastSquaresResult, 4> fits;
    detail::parallelTasks(static_cast<int>(rates.size()), [&](int i) {
        check();
        auto start = base;
        start.push_back(rates[i]);
        if (std::abs(start[5]) < .05)
            start[5] = .1;
        fits[i] = leastSquares(residuals, start, lower, upper, options);
    });
    check();
    const LeastSquaresResult *curl = nullptr;
    for (const auto &candidate : fits)
        if (usableFit(candidate, lower.size()) && (!curl || candidate.cost < curl->cost))
            curl = &candidate;
    if (!curl)
        return;
    auto model = camera.model(curl->parameters);
    const double deviation = rowDeviation(camera, curl->parameters);
    if (base_deviation - deviation <= camera.size.width * .00005 ||
        deviation >= base_deviation * .6 || !wholeFrameVisible(model, camera.size))
        return;
    if (bendsSheetEdges(camera, camera.model(base), model))
        return;
    std::array<bool, 2> confirmed{};
    detail::parallelTasks(2, [&](int held) {
        check();
        const auto others = leastSquares(
            [&](const std::vector<double> &p) {
                auto terms = camera.residuals(p);
                for (std::size_t i = 0; i < camera.observations.size(); ++i)
                    if (camera.row_indices[i] % 2 == held)
                        terms[i] = 0.;
                return terms;
            },
            curl->parameters, lower, upper, options);
        confirmed[held] =
            usableFit(others, lower.size()) &&
            rowDeviation(camera, others.parameters, held) < rowDeviation(camera, base, held) * .75;
    });
    check();
    if (confirmed[0] && confirmed[1]) {
        fit.model = std::move(model);
        fit.success = curl->success;
        fit.mode = "pinhole camera and one developable document bend toward the gutter";
    }
}
void fitBend(const CameraObservations &camera, const std::vector<double> &plane,
             const std::vector<double> &lower, const std::vector<double> &upper,
             LeastSquaresOptions options, CameraFit &fit, const detail::FitCheckpoints &check) {
    const auto &observed = camera.observed;
    const auto &text = observed.text;
    const auto &physical_edges = observed.physical_edges;
    const int image_height = camera.size.height, image_width = camera.size.width;
    const double reference_width = camera.reference_width;
    const auto residuals = [&](const std::vector<double> &p) { return camera.residuals(p); };
    std::vector<double> broad_row_y;
    for (const auto &row : text)
        if (row.size() >= 8 && range(pointCoordinates(row, 0)) > reference_width * .38)
            broad_row_y.push_back(mean(pointCoordinates(row, 1)));
    const bool rows_span_page = broad_row_y.size() >= 5 && range(broad_row_y) > image_height * .35;
    std::array<double, 2> physical_before{INFINITY, INFINITY};
    const bool column_support = !rows_span_page && !observed.physical_rectangle &&
                                observed.analysis.observed_boundary && camera.has_opposite_sides &&
                                (camera.reference.paired_bows ||
                                 distributedColumnRows(text, reference_width, image_height));
    if (column_support)
        physical_before = physicalHorizontalErrors(fit.model, physical_edges, reference_width);
    const bool column_rows = column_support && std::isfinite(physical_before[0]) &&
                             std::isfinite(physical_before[1]) &&
                             std::min(physical_before[0], physical_before[1]) > 1.;
    if (!camera.has_opposite_sides)
        return;
    if (!rows_span_page && !column_rows) {
        fitCurlFromLongLines(camera, plane, lower, upper, options, fit, check);
        return;
    }
    auto plane_residuals = residuals(plane);
    LeastSquaresResult bent;
    double best_cost = std::numeric_limits<double>::infinity();
    options.max_iterations = 180;
    const std::array<double, 2> bends{-.15, .15};
    std::array<LeastSquaresResult, 2> bend_fits;
    detail::parallelTasks(static_cast<int>(bends.size()), [&](int i) {
        check();
        auto bend_start = plane;
        bend_start[5] = bends[i];
        bend_fits[i] = leastSquares(residuals, bend_start, lower, upper, options);
    });
    check();
    for (auto &bend_fit : bend_fits) {
        if (usableFit(bend_fit, lower.size()) && bend_fit.cost < best_cost) {
            best_cost = bend_fit.cost;
            bent = std::move(bend_fit);
        }
    }
    if (bent.parameters.empty())
        return;
    auto candidate = camera.model(bent.parameters);
    auto bent_residuals = residuals(bent.parameters);
    plane_residuals.resize(camera.observations.size());
    bent_residuals.resize(camera.observations.size());
    const double before = median(absoluteDeviations(plane_residuals)),
                 after = median(absoluteDeviations(bent_residuals));
    if (before - after > std::max(.4, image_width * .00035) && after < before * .7 &&
        wholeFrameVisible(candidate, camera.size) &&
        (!column_rows || physicalEdgesConfirmBend(
                             physical_before, physicalHorizontalErrors(candidate, physical_edges,
                                                                       reference_width)))) {
        fit.model = std::move(candidate);
        fit.success = bent.success;
        fit.mode = "pinhole camera and one smooth developable document bend";
        fitGutterCurl(camera, bent.parameters, after, lower, upper, options, fit, check);
    } else {
        fitGutterCurl(camera, plane, before, lower, upper, options, fit, check);
    }
}

CameraFit fitCamera(const CameraObservations &camera, const detail::FitCheckpoints &check) {
    const auto &observed = camera.observed;
    const auto &edges = camera.reference.edges;
    const auto &inset_frames = camera.reference.inset_frames;
    const auto &text = observed.text;
    const auto &rules = observed.rules;
    const auto &stems = observed.stems;
    const auto &block_margins = observed.block_margins;
    const auto &compact_guides = observed.compact_guides;
    const auto &reference_rows = camera.reference_rows;
    const bool has_opposite_sides = camera.has_opposite_sides;
    const double focal = camera.focal, reference_width = camera.reference_width;
    const double initial_x = (camera.reference_center_x - camera.principal.x) / reference_width;
    const double log_distance = std::log(focal / reference_width);
    std::vector<double> initial{0., 0., 0., initial_x, log_distance, 0., 0., std::log(focal)};
    CameraFit fit;
    fit.has_vertical_evidence =
        edges.count("left") || edges.count("right") || !inset_frames.empty() || !stems.empty() ||
        !block_margins.empty() ||
        std::any_of(compact_guides.begin(), compact_guides.end(),
                    [](const auto &guide) { return guide.orientation == 0; }) ||
        std::any_of(rules.begin(), rules.end(), [](const auto &r) { return r.orientation == 0; });
    const bool only_corner =
        reference_rows.size() == 1 && edges.count("left") + edges.count("right") == 1 &&
        edges.count("top") + edges.count("bottom") == 1 && text.empty() && rules.empty() &&
        inset_frames.empty() && stems.empty() && block_margins.empty() && compact_guides.empty();
    if (only_corner)
        throw InsufficientDocumentGeometry(
            "one visible paper corner cannot establish document perspective");
    if (!fit.has_vertical_evidence) {
        std::vector<double> slopes;
        for (const auto &row : (text.empty() ? reference_rows : text))
            if (row.size() >= 3)
                slopes.push_back(robustLine(row).slope);
        initial[2] = std::atan(median(slopes));
        fit.model = camera.model(initial);
        fit.mode = "text orientation, insufficient evidence for perspective or curvature";
    } else {
        const std::vector<double> lower{
            -1., -1., -.65, initial_x - 1.5, log_distance - 1.5, -1., -.5, std::log(focal * .25)};
        const std::vector<double> upper{
            1., 1., .65, initial_x + 1.5, log_distance + 1.5, 1., .5, std::log(focal * 4.)};
        const std::vector<int> free_parameters =
            has_opposite_sides ? std::vector<int>{0, 1, 2, 3, 4, 7} : std::vector<int>{0, 1, 2};
        auto planeParameters = [&](const std::vector<double> &q) {
            auto p = initial;
            for (std::size_t i = 0; i < free_parameters.size(); ++i)
                p[free_parameters[i]] = q[i];
            return p;
        };
        std::vector<double> start, low, high;
        for (int i : free_parameters) {
            start.push_back(initial[i]);
            low.push_back(lower[i]);
            high.push_back(upper[i]);
        }
        LeastSquaresOptions options;
        options.max_iterations = 200;
        options.soft_l1_scale = std::max(1., camera.size.width * .0012);
        std::vector<std::vector<double>> starts{start}, limits{high};
        if (has_opposite_sides)
            for (const double tilt : {-.3, .3}) {
                starts.push_back({tilt, start[1], start[2], start[3], start[4] + std::log(2.),
                                  start[5] + std::log(2.)});
                limits.push_back(high);
                limits.back()[5] = starts.back()[5];
            }
        std::vector<LeastSquaresResult> fits(starts.size());
        detail::parallelTasks(static_cast<int>(starts.size()), [&](int i) {
            check();
            fits[i] = leastSquares(
                [&](const std::vector<double> &q) { return camera.residuals(planeParameters(q)); },
                starts[i], low, limits[i], options);
        });
        check();
        const LeastSquaresResult *best = nullptr;
        for (const auto &candidate : fits) {
            const double needed = best == &fits.front() ? .5 : 1.;
            if (usableFit(candidate, start.size()) &&
                (!best || candidate.cost < best->cost * needed))
                best = &candidate;
        }
        if (!best)
            throw Error("document evidence does not support a usable planar fit");
        const auto plane = planeParameters(best->parameters);
        fit.model = camera.model(plane);
        fit.success = best->success;
        fit.mode = has_opposite_sides
                       ? "pinhole camera and planar document"
                       : "pinhole camera constrained by horizontal and vertical lines";
        if (!has_opposite_sides && edges.empty() &&
            std::max(std::abs(plane[0]), std::abs(plane[1])) > .7) {
            const double w = camera.size.width - 1., h = camera.size.height - 1.;
            const auto flat = fit.model.inverse(Points{{0., 0.}, {w, 0.}, {w, h}, {0., h}});
            const double spread =
                range(pointCoordinates(flat, 0)) * range(pointCoordinates(flat, 1));
            if (spread * reference_width * reference_width > 3.5 * w * h) {
                std::vector<double> slopes;
                for (const auto &row : text)
                    if (row.size() >= 8 && range(pointCoordinates(row, 0)) > .22 * reference_width)
                        slopes.push_back(robustLine(row).slope);
                if (slopes.size() >= 3)
                    initial[2] = std::atan(median(slopes));
                else if (slopes.empty() && text.size() <= 1 && inset_frames.empty() &&
                         std::none_of(rules.begin(), rules.end(),
                                      [](const auto &rule) { return rule.orientation == 1; }))
                    throw InsufficientDocumentGeometry(
                        "a single short line cannot establish document perspective");
                fit.model = camera.model(initial);
                fit.mode = "orientation only, unsupported perspective magnifies the frame";
            }
        }
        fitBend(camera, plane, lower, upper, options, fit, check);
    }
    if (!wholeFrameVisible(fit.model, camera.size))
        throw Error(
            "document evidence does not support a stable projection over the entire photograph");
    return fit;
}

void describeFit(CameraFit &fit, const CameraObservations &camera) {
    auto &model = fit.model;
    const auto &observed = camera.observed;
    const auto &reference = camera.reference;
    const auto &edges = reference.edges;
    const auto &physical_edges = observed.physical_edges;
    auto flat_observations = model.inverse(camera.observations);
    const auto flat_x = finiteValues(pointCoordinates(flat_observations, 0)),
               flat_y = finiteValues(pointCoordinates(flat_observations, 1));
    if (flat_x.empty() || flat_y.empty())
        throw Error("document evidence does not support a stable projection of the page");
    double ymin = *std::min_element(flat_y.begin(), flat_y.end()),
           ymax = *std::max_element(flat_y.begin(), flat_y.end());
    if (edges.count("top"))
        ymin = flatMedian(model, edges.at("top"), 1);
    if (edges.count("bottom"))
        ymax = flatMedian(model, edges.at("bottom"), 1);
    const double xmin =
        camera.has_opposite_sides ? -.5 : *std::min_element(flat_x.begin(), flat_x.end());
    const double xmax =
        camera.has_opposite_sides ? .5 : *std::max_element(flat_x.begin(), flat_x.end());
    if (!std::isfinite(ymin) || !std::isfinite(ymax))
        throw Error("document evidence does not support a stable projection of the page");
    model.music_bounds = {xmin, ymin, xmax, ymax};
    auto line_errors = textRowDeviations(model, observed.text, camera.reference_width);
    cv::Vec3d rotation_vector;
    cv::Rodrigues(model.rotation, rotation_vector);
    std::vector<std::string> missing;
    for (const std::string side : {"left", "right", "top", "bottom"})
        if (!physical_edges.count(side))
            missing.push_back(side);
    const bool curved = model.curvature != 0. || model.skew != 0.;
    model.diagnostics = {
        {"model", fit.mode},
        {"base_model", fit.mode},
        {"mode", "document"},
        {"staff_count", 0},
        {"text_line_count", observed.text.size()},
        {"ink_polarity", observed.analysis.light_ink ? "light" : "dark"},
        {"point_count", camera.observations.size()},
        {"observed_paper_edges", edgeNames(physical_edges)},
        {"physical_rectangle_fallback", observed.physical_rectangle},
        {"reference_boundary", reference.name},
        {"text_observation_weight", 1.0},
        {"boundary_observation_weight", reference.boundary_weight},
        {"reliable_fold_sides", reference.reliable_fold_sides},
        {"horizontal_boundary_observation_weight", reference.horizontal_boundary_weight},
        {"observed_reference_edges", edgeNames(edges)},
        {"missing_paper_edges", missing},
        {"curvature_estimated", curved},
        {"curvature", model.curvature},
        {"skew", model.skew},
        {"focal_px", model.focal},
        {"camera_translation", {model.translation[0], model.translation[1], model.translation[2]}},
        {"camera_rotation", {rotation_vector[0], rotation_vector[1], rotation_vector[2]}},
        {"principal", {model.principal.x, model.principal.y}},
        {"bend_rate", model.bend_rate},
        {"radial_distortion", model.radial},
        {"text_residual_median_px", quantileOrNull(line_errors, .5)},
        {"text_residual_p95_px", quantileOrNull(line_errors, .95)},
        {"fit_success", fit.success},
        {"confidence", fit.has_vertical_evidence
                           ? "perspective constrained by horizontal and vertical guides"
                           : "orientation only"},
        {"limitations",
         curved
             ? Json::array()
             : Json::array({"Curvature is not estimated from sparse or nearly straight text."})}};
}

struct ReliefConstraints {
    Points points;
    std::vector<int> line_ids, axes;
    std::vector<double> targets;
    std::vector<uint8_t> validation_mask;
    int next_line_id = 0;
    void append(const Points &line, int axis, double target) {
        points.insert(points.end(), line.begin(), line.end());
        line_ids.insert(line_ids.end(), line.size(), next_line_id++);
        axes.insert(axes.end(), line.size(), axis);
        targets.insert(targets.end(), line.size(), target);
        for (std::size_t i = 0; i < line.size(); ++i)
            validation_mask.push_back(i % 4 == 2);
    }
};

ReliefConstraints reliefConstraints(const PageModel &model, const CameraObservations &camera,
                                    DocumentEvidence &evidence) {
    const auto &observed = camera.observed;
    const auto &reference = camera.reference;
    const auto &content_top = reference.content_top;
    ReliefConstraints constraints;
    const bool border_only = observed.printed_edges.size() == 4;
    for (const auto &row : observed.text)
        constraints.append(row, 1, nan);
    for (const auto &rule : observed.rules) {
        constraints.append(rule.points, rule.orientation, nan);
        evidence.reference_lines.push_back(rule);
    }
    for (const auto &margin : observed.block_margins) {
        constraints.append(margin.points, 0, nan);
        evidence.reference_lines.push_back(margin);
    }
    if (!content_top.empty()) {
        constraints.append(content_top, 1, nan);
        evidence.reference_lines.push_back({"decorative_content_top", 1, content_top});
    }
    int frame_segment_index = 0;
    for (const auto &row : reference.frame_segments) {
        constraints.append(row, 1, nan);
        evidence.reference_lines.push_back(
            {"frame_segment_" + std::to_string(++frame_segment_index), 1, row});
    }
    const auto &bounds = model.music_bounds;
    const std::map<std::string, double> side_targets{
        {"left", bounds[0]}, {"right", bounds[2]}, {"top", bounds[1]}, {"bottom", bounds[3]}};
    for (const auto &[side, points] : reference.edges) {
        const bool fold_side = reference.reliable_fold_sides && isVerticalSide(side);
        constraints.append(reference.uses_physical_edges && !fold_side && !observed.text.empty()
                               ? detail::evenlySampled(points, 24)
                               : points,
                           isVerticalSide(side) ? 0 : 1, side_targets.at(side));
    }
    if (border_only) {
        const auto outer = edgeBounds(observed.printed_edges);
        int frame = 0;
        for (std::size_t i = 1; i < observed.borders.size(); ++i) {
            const auto inner = edgeBounds(observed.borders[i]);
            const bool contained = inner.x > outer.x && inner.y > outer.y &&
                                   inner.x + inner.width < outer.x + outer.width &&
                                   inner.y + inner.height < outer.y + outer.height;
            if (!contained || inner.area() < outer.area() * .5)
                continue;
            ++frame;
            for (const auto &[side, points] : observed.borders[i]) {
                const int axis = isVerticalSide(side) ? 0 : 1;
                const auto segments = splitPrintedLine(points, axis);
                if (segments.size() != 1 || segments.front().size() != points.size())
                    continue;
                const double target = flatMedian(model, points, axis);
                if (std::abs(target - side_targets.at(side)) * camera.reference_width < 1.)
                    continue;
                constraints.append(points, axis, target);
                evidence.reference_lines.push_back(
                    {"inset_frame_" + std::to_string(frame) + "_" + side, axis, points});
            }
        }
    }
    int panel = 0;
    for (const auto &frame : reference.inset_frames) {
        ++panel;
        for (const auto &[side, points] : frame) {
            const int axis = isVerticalSide(side) ? 0 : 1;
            const double target = flatMedian(model, points, axis);
            constraints.append(points, axis, target);
            evidence.reference_lines.push_back(
                {"printed_panel_" + std::to_string(panel) + "_" + side, axis, points});
        }
    }
    return constraints;
}

bool improvesFrame(const PageModel &ordinary, const PageModel &candidate,
                   const CameraObservations &camera) {
    const auto &observed = camera.observed;
    const double scale = camera.reference_width;
    const auto before = textRowDeviations(ordinary, observed.text, scale);
    const auto after = textRowDeviations(candidate, observed.text, scale);
    if (before.size() != after.size() ||
        (!before.empty() && (quantile(after, .5) > quantile(before, .5) + .1 ||
                             quantile(after, .95) > quantile(before, .95) + .15)))
        return false;
    double initial = 0., corrected = 0.;
    for (const auto &line : observed.dotted_frame) {
        const auto deviation = [&](const PageModel &model) {
            auto v = finiteValues(pointCoordinates(model.inverse(line.points), line.orientation));
            if (v.size() != line.points.size())
                return std::numeric_limits<double>::infinity();
            return quantile(absoluteDeviations(v, median(v)), .90) * scale;
        };
        const double a = deviation(ordinary), b = deviation(candidate);
        if (!std::isfinite(a) || !std::isfinite(b) || b > a + .5)
            return false;
        initial += a;
        corrected += b;
    }
    return corrected < .85 * initial;
}

void reportGeometry(PageModel &model, const std::vector<Points> &text, const Edges &edges,
                    double width) {
    const auto line_errors = textRowDeviations(model, text, width);
    model.diagnostics["text_residual_median_px"] = quantileOrNull(line_errors, .5);
    model.diagnostics["text_residual_p95_px"] = quantileOrNull(line_errors, .95);
    if (!model.height_grid.empty()) {
        model.diagnostics["curvature_estimated"] = true;
        model.diagnostics["confidence"] =
            "camera projection plus one shared 3D mesh; held-out geometry improves";
        model.diagnostics["limitations"] = {
            "Shallow crinkles use material coordinates with bounded metric strain.",
            "One image does not uniquely determine physical crinkle depth; residual bends can "
            "remain."};
    }
    model.diagnostics["reference_edge_residuals"] = Json::object();
    for (const auto &[side, points] : edges) {
        auto values =
            finiteValues(pointCoordinates(model.inverse(points), isVerticalSide(side) ? 0 : 1));
        for (double &v : values)
            v *= width;
        model.diagnostics["reference_edge_residuals"][side] = {
            {"p05_p95_range_px", detail::finiteInterpolatedQuantile(values, .95) -
                                     detail::finiteInterpolatedQuantile(values, .05)},
            {"observed_range_px", range(values)}};
    }
}

void refineAndReport(PageModel &model, DocumentEvidence &evidence, const cv::Mat &gray,
                     const ReliefConstraints &constraints, const CameraObservations &camera,
                     std::optional<bool> crinkled, const FitCheckpoint &checkpoint) {
    const auto &observed = camera.observed;
    const auto &reference = camera.reference;
    const auto &text = observed.text;
    const auto &edges = reference.edges;
    const bool border_only = observed.printed_edges.size() == 4;
    if (!observed.projecting_frame.empty()) {
        const auto r = observed.projecting_frame;
        model.diagnostics["projecting_frame"] = {r.x, r.y, r.width, r.height};
    }
    model.diagnostics["glyph_stem_guide_count"] = observed.stems.size();
    model.diagnostics["text_block_margin_guide_count"] = observed.block_margins.size();
    model.diagnostics["aligned_block_guide_count"] = observed.aligned_blocks.size();
    model.diagnostics["ornament_box_guide_count"] = observed.ornaments.size();
    model.diagnostics["decorative_content_top_points"] = reference.content_top.size();
    model.diagnostics["additional_reference_line_count"] = evidence.reference_lines.size();

    if (crinkled.value_or(true)) {
        model = fitRelief(model, constraints.points, constraints.line_ids, constraints.axes,
                          camera.size, constraints.targets, constraints.validation_mask,
                          crinkled.value_or(false), checkpoint);
        auto lines = text;
        std::vector<int> orientations(lines.size(), 1);
        if (!reference.uses_physical_edges || reference.reliable_fold_sides)
            for (const auto &[side, points] : edges) {
                if (reference.uses_physical_edges && !isVerticalSide(side))
                    continue;
                lines.push_back(points);
                orientations.push_back(isVerticalSide(side) ? 0 : 1);
            }
        for (const auto &line : evidence.reference_lines) {
            lines.push_back(line.points);
            orientations.push_back(line.orientation);
        }
        auto ordinary =
            refineDocumentAlignment(model, lines, orientations, camera.size, checkpoint);
        const auto &frame = observed.dotted_frame;
        if (frame.size() >= 2) {
            auto framed =
                refineFrameAlignment(model, frame[0].points, frame[1].points, text, camera.size);
            if (framed.diagnostics.contains("frame_alignment")) {
                for (const auto &row : frame) {
                    lines.push_back(row.points);
                    orientations.push_back(row.orientation);
                }
                auto candidate =
                    refineDocumentAlignment(framed, lines, orientations, camera.size, checkpoint);
                if (improvesFrame(ordinary, candidate, camera)) {
                    ordinary = std::move(candidate);
                }
            }
        }
        if (frame.empty() && !border_only && text.size() >= 3)
            if (auto corrected = refineRuledExamples(ordinary, gray, text))
                ordinary = std::move(*corrected);
        if (frame.empty() && text.size() >= 8 && !ordinary.diagnostics.contains("ruled_examples"))
            if (auto candidate = refinePanelRules(ordinary, gray, lines, orientations))
                ordinary = std::move(*candidate);
        model = std::move(ordinary);
    }
    if (model.diagnostics.contains("frame_alignment") ||
        (observed.physical_rectangle && observed.dotted_frame.size() >= 3)) {
        const auto &frame = observed.dotted_frame;
        evidence.reference_lines.insert(evidence.reference_lines.end(), frame.begin(), frame.end());
        model.diagnostics["additional_reference_line_count"] = evidence.reference_lines.size();
    }
    evidence.reference_lines.insert(evidence.reference_lines.end(), observed.compact_guides.begin(),
                                    observed.compact_guides.end());
    evidence.reference_lines.insert(evidence.reference_lines.end(), observed.stems.begin(),
                                    observed.stems.end());
    model.diagnostics["crinkle_mode"] =
        crinkled ? (*crinkled ? "enabled" : "disabled") : "automatic";
    model.diagnostics["relief_evidence"] =
        border_only ? "printed border" : "text and visible boundaries";
    if (border_only)
        model.diagnostics["text_validation_before"] = {
            {"median_px", model.diagnostics["text_residual_median_px"]},
            {"p95_px", model.diagnostics["text_residual_p95_px"]}};
    reportGeometry(model, text, edges, camera.reference_width);
}

void panelAspect(PageModel &model, const std::vector<Edges> &frames, cv::Size frame,
                 cv::Point2d center) {
    if (frames.size() < 2 || model.height_scale != 1. || model.curvature != 0.)
        return;
    std::vector<double> scales, focals;
    const double extent = std::max(frame.width, frame.height);
    for (const auto &panel : frames) {
        std::map<std::string, cv::Vec3d> lines;
        for (const auto &[side, points] : panel) {
            const bool vertical = isVerticalSide(side);
            if (points.size() < 12 ||
                range(pointCoordinates(points, vertical ? 1 : 0)) < .10 * extent)
                continue;
            const auto fit = robustLine(points, vertical ? 0 : 1);
            if (quantile(absoluteDeviations(fit.error), .9) > .0012 * extent)
                continue;
            const double c = fit.intercept - fit.slope * fit.center;
            lines[side] = vertical ? cv::Vec3d{-1., fit.slope, c} : cv::Vec3d{fit.slope, -1., c};
        }
        if (lines.size() != 4)
            continue;
        const auto meet = [&](const char *a, const char *b) {
            const auto v = lines.at(a).cross(lines.at(b));
            if (std::abs(v[2]) < 1e-9)
                return cv::Point2d(nan, nan);
            return cv::Point2d(v[0], v[1]) / v[2] - center;
        };
        const auto u = meet("left", "right"), v = meet("top", "bottom");
        const double square = -u.dot(v);
        if (!(square > .42 * extent * extent && square < 3.24 * extent * extent))
            continue;
        const double focal = std::sqrt(square);
        const auto ray = [&](const char *a, const char *b) {
            const auto p = meet(a, b);
            return cv::Vec3d(p.x, p.y, focal);
        };
        const auto a = ray("left", "top"), b = ray("right", "top");
        const auto c = ray("left", "bottom"), d = ray("right", "bottom");
        const auto n = a.cross(d);
        const double across = b.cross(d).dot(c), down = c.cross(d).dot(b);
        if (!(std::abs(across) > 1e-6 && std::abs(down) > 1e-6))
            continue;
        const double w = cv::norm((n.dot(c) / across) * b - a);
        const double h = cv::norm((n.dot(b) / down) * c - a);
        const double dx =
            flatMedian(model, panel.at("right"), 0) - flatMedian(model, panel.at("left"), 0);
        const double dy =
            flatMedian(model, panel.at("bottom"), 1) - flatMedian(model, panel.at("top"), 1);
        if (!(dx > 0. && dy > 0. && w > 0. && h > 0.))
            continue;
        const double scale = dx * h / (dy * w);
        if (scale > .76 && scale < 1.3) {
            scales.push_back(scale);
            focals.push_back(focal);
        }
    }
    if (scales.size() < 2 || range(focals) > .12 * median(focals) || range(scales) > .035 ||
        std::abs(1. - median(scales)) < .065)
        return;
    model.height_scale = median(scales);
    model.diagnostics["height_scale"] = model.height_scale;
    model.diagnostics["panel_aspect"] = {{"focal_px", focals}, {"height_ratios", scales}};
}

void documentAspect(PageModel &model, cv::Size frame, cv::Point2d center) {
    const double extent = std::max(frame.width, frame.height);
    if (model.height_scale != 1. || model.focal < 1.8 * extent || std::abs(model.curvature) > .15 ||
        std::abs(model.slope(0.)) > .05 || std::abs(model.slope(-.3)) > .1 ||
        std::abs(model.slope(.3)) > .1)
        return;
    const auto ray = [&](int axis, double focal) {
        const auto &r = model.rotation;
        return cv::Vec3d{r(0, axis) * model.focal + (model.principal.x - center.x) * r(2, axis),
                         r(1, axis) * model.focal + (model.principal.y - center.y) * r(2, axis),
                         r(2, axis) * focal};
    };
    const auto axes = [&](double focal) {
        const auto u = ray(0, focal), v = ray(1, focal);
        const double w = cv::norm(u), h = cv::norm(v);
        return std::pair{std::log(h / w), std::abs(u.dot(v)) / (w * h)};
    };
    const double skew = axes(model.focal).second;
    const auto [short_lens, short_skew] = axes(.9 * extent);
    const auto [long_lens, long_skew] = axes(1.5 * extent);
    if (!(skew > .03 && std::max(short_skew, long_skew) < std::min(.05, .7 * skew) &&
          short_lens * long_lens > 0. && std::abs(long_lens) > .06 && std::abs(short_lens) < .36))
        return;
    model.height_scale = std::exp(.5 * (short_lens + long_lens));
    model.diagnostics["height_scale"] = model.height_scale;
    model.diagnostics["document_aspect"] = {
        {"focal_bounds_px", {.9 * extent, 1.5 * extent}},
        {"height_range", {std::exp(short_lens), std::exp(long_lens)}}};
}

void requireGray(const cv::Mat &gray) {
    if (gray.empty() || gray.type() != CV_8UC1)
        throw std::invalid_argument("document analysis requires an 8-bit grayscale image");
}
} // namespace

void detail::alignPairedFrame(DocumentFit &fit, const cv::Mat &image,
                              const FitCheckpoint &checkpoint) {
    auto &[model, evidence] = fit;
    const auto &edges = evidence.page_edges;
    const auto &text = evidence.text_baselines;
    const int unit = std::min(image.cols, image.rows);
    if (unit < 900 || image.type() != CV_8UC3 || edges.size() != 4 ||
        !model.diagnostics.value("physical_rectangle_fallback", false) ||
        evidence.reference_boundary != "paper edges" || !model.height_grid.empty() ||
        !evidence.reference_lines.empty() || text.size() >= 8)
        return;
    const auto before = textRowDeviations(model, text, model.pixel_scale);
    if (!before.empty() && quantile(before, .9) < .003 * unit)
        return;
    std::vector<Points> lines;
    std::vector<int> axes;
    std::string unpaired;
    for (const auto &[side, points] : edges) {
        if (points.size() < 16)
            return;
        const bool vertical = isVerticalSide(side);
        const int direction = side == "left" || side == "top" ? 1 : -1;
        auto paired = pairedFrameEdge(image, points, vertical, direction, false);
        axes.push_back(vertical ? 0 : 1);
        if (paired.size() < .75 * points.size()) {
            if (!unpaired.empty())
                return;
            unpaired = side;
            lines.push_back(points);
            continue;
        }
        cv::Vec4f line;
        cv::fitLine(paired, line, cv::DIST_HUBER, 0., .01, .01);
        Points inliers;
        for (const auto &p : paired)
            if (std::abs((p.x - line[2]) * line[1] - (p.y - line[3]) * line[0]) < .003 * unit)
                inliers.emplace_back(p);
        if (inliers.size() < .72 * points.size() ||
            range(pointCoordinates(inliers, 1 - axes.back())) < .55 * unit)
            return;
        lines.push_back(std::move(inliers));
    }
    auto candidate = refineDocumentAlignment(model, lines, axes, image.size(), checkpoint);
    if (candidate.height_grid.empty())
        return;
    const auto &check = candidate.diagnostics.at("document_line_alignment");
    if (check.at("selected_validation_rms_px").get<double>() >
        .65 * check.at("base_validation_rms_px").get<double>())
        return;
    const auto after = textRowDeviations(candidate, text, model.pixel_scale);
    if (before.size() != after.size() ||
        (!before.empty() &&
         (median(after) > median(before) + .5 || quantile(after, .9) > quantile(before, .9) + .75)))
        return;
    candidate.diagnostics["paired_frame_alignment"] = {
        {"supported_sides", unpaired.empty() ? 4 : 3}, {"unpaired_side", unpaired}};
    reportGeometry(candidate, text, edges, model.pixel_scale);
    model = std::move(candidate);
}

std::vector<Points> detail::alignedTextBand(const std::vector<Points> &rows, double width) {
    std::vector<LineFit> lines;
    for (const auto &row : rows)
        lines.push_back(row.size() < 6 ? LineFit{} : robustLine(row));
    std::vector<Points> best;
    for (const auto &anchor : lines) {
        std::vector<Points> group;
        std::vector<double> xs;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto &row = rows[i];
            const auto &line = lines[i];
            if (row.size() < 6 || std::abs(line.slope - anchor.slope) > .009 ||
                std::abs(line.intercept - anchor.intercept) > .08 * width ||
                quantile(absoluteDeviations(line.error), .9) > .0015 * width)
                continue;
            const auto [left, right] = horizontalExtent(row);
            if (right - left < width * .075)
                continue;
            xs.push_back(left);
            xs.push_back(right);
            group.push_back(row);
        }
        if (group.size() >= 3 && group.size() > best.size() && range(xs) >= width * .55)
            best = std::move(group);
    }
    return best;
}

static void refineFoldedSheet(PageModel &model, const CameraObservations &camera, cv::Size frame,
                              cv::Point2d origin, const cv::Mat &gray, std::optional<bool> crinkled,
                              const FitCheckpoint &checkpoint) {
    const auto &ref = camera.reference;
    const auto &obs = camera.observed;
    if (frame.width < 1.45 * gray.cols || frame.height != gray.rows ||
        model.focal > .27 * camera.focal || !ref.reliable_fold_sides || !ref.uses_physical_edges ||
        ref.edges.size() != 4 || !ref.inset_frames.empty() || !ref.frame_segments.empty() ||
        !obs.rules.empty() || !obs.stems.empty() || obs.text.size() < 4 || obs.text.size() > 14)
        return;
    const double width = camera.reference_width;
    const auto edgeError = [&](const PageModel &fit) {
        const auto errors = physicalHorizontalErrors(fit, ref.edges, width);
        return std::max(errors[0], errors[1]);
    };
    const double initial = edgeError(model);
    if (!std::isfinite(initial) || initial < width * .01)
        return;
    auto rows = detail::alignedTextBand(obs.text, width);
    if (rows.empty() || rows.size() * 2 < obs.text.size() || rows.size() == obs.text.size())
        return;
    const auto before = textRowDeviations(model, rows, width);
    if (median(before) < 1.)
        return;
    auto subset = obs;
    subset.text = std::move(rows);
    auto reference = ref;
    reference.horizontal_boundary_weight = 1.;
    CameraObservations full(subset, reference, gray.size());
    full.principal = cv::Point2d(.5 * frame.width, .5 * frame.height) - origin;
    full.focal = std::max(frame.width, frame.height);
    const detail::FitCheckpoints check(checkpoint);
    CameraFit fit;
    try {
        fit = fitCamera(full, check);
    } catch (const Error &) {
        return;
    }
    auto &candidate = fit.model;
    if (candidate.focal < full.focal * .60 || candidate.focal > full.focal * 1.75)
        return;
    describeFit(fit, full);
    DocumentEvidence evidence{subset.text, ref.edges, obs.physical_edges, ref.name, {}};
    const auto constraints = reliefConstraints(candidate, full, evidence);
    refineAndReport(candidate, evidence, gray, constraints, full, crinkled, checkpoint);
    const double corrected = edgeError(candidate);
    const auto after = textRowDeviations(candidate, subset.text, width);
    if (!(corrected < .70 * initial) || before.size() != after.size() ||
        median(after) > .55 * median(before) || quantile(after, .9) > .7 * quantile(before, .9))
        return;
    const auto old_rows = textRowDeviations(model, obs.text, width);
    const auto new_rows = textRowDeviations(candidate, obs.text, width);
    if (new_rows.size() != old_rows.size() || median(new_rows) > median(old_rows) ||
        quantile(new_rows, .95) > quantile(old_rows, .95) + .5)
        return;
    auto spread = candidate;
    spread.principal += origin;
    spread.rebuild();
    if (!wholeFrameVisible(spread, frame))
        return;
    reportGeometry(candidate, obs.text, ref.edges, width);
    candidate.diagnostics["folded_sheet_alignment"] = {{"printed_rows", subset.text.size()},
                                                       {"edge_before_px", initial},
                                                       {"edge_after_px", corrected},
                                                       {"median_before_px", median(before)},
                                                       {"median_after_px", median(after)}};
    model = std::move(candidate);
}

static DocumentFit fitDocumentWithFolds(const cv::Mat &gray, std::optional<bool> crinkled,
                                        const Edges &fold_edges, const FitCheckpoint &checkpoint,
                                        TextScript script, cv::Size frame = {},
                                        cv::Point2d origin = {}) {
    const detail::FitCheckpoints check(checkpoint);
    check();
    requireGray(gray);
    const auto observed = gatherObservations(gray, fold_edges, check, script);
    check();
    const auto reference = chooseReference(observed, fold_edges, gray);
    const CameraObservations camera(observed, reference, gray.size());
    auto fit = fitCamera(camera, check);
    describeFit(fit, camera);
    DocumentEvidence evidence{
        observed.text, reference.edges, observed.physical_edges, reference.name, {}};
    const auto constraints = reliefConstraints(fit.model, camera, evidence);
    refineAndReport(fit.model, evidence, gray, constraints, camera, crinkled, checkpoint);
    if (frame.empty())
        frame = gray.size();
    refineFoldedSheet(fit.model, camera, frame, origin, gray, crinkled, checkpoint);
    if (camera.has_opposite_sides && observed.text.size() >= 3 &&
        fit.model.focal > 2.7 * camera.focal)
        documentAspect(fit.model, frame, cv::Point2d(frame.width * .5, frame.height * .5) - origin);
    else if (!camera.has_opposite_sides && observed.text.size() >= 3)
        panelAspect(fit.model, reference.inset_frames, frame,
                    cv::Point2d(frame.width * .5, frame.height * .5) - origin);
    fit.model.diagnostics["measured_fold_guide_count"] = fold_edges.size();
    return {std::move(fit.model), std::move(evidence)};
}

DocumentFit fitDocument(const cv::Mat &gray, std::optional<bool> crinkled,
                        const FitCheckpoint &checkpoint, TextScript script) {
    return fitDocumentWithFolds(gray, crinkled, {}, checkpoint, script);
}

namespace {
std::vector<cv::Rect> documentRegions(const cv::Mat &gray, bool force) {
    const int h = gray.rows, w = gray.cols;
    std::vector<cv::Rect2d> candidates;
    for (const auto &edges : printedBorders(gray, {}, .18))
        candidates.push_back(edgeBounds(edges));
    cv::Mat smooth, light, labels, stats, centroids;
    detail::gaussianBlur(gray, smooth, {0, 0}, std::max(2., w * .002));
    cv::threshold(smooth, light, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    int count = cv::connectedComponentsWithStats(light, labels, stats, centroids);
    for (int i = 1; i < count; ++i) {
        int x = stats.at<int>(i, cv::CC_STAT_LEFT), y = stats.at<int>(i, cv::CC_STAT_TOP),
            width = stats.at<int>(i, cv::CC_STAT_WIDTH),
            height = stats.at<int>(i, cv::CC_STAT_HEIGHT),
            area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (width > w * .18 && height > h * .55 && area > h * w * .12 &&
            area > double(width) * height * .55)
            candidates.emplace_back(x, y, width - 1, height - 1);
    }
    double best_area = 0.;
    int split_x = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i)
        for (std::size_t j = i + 1; j < candidates.size(); ++j) {
            auto left = candidates[i], right = candidates[j];
            if (right.x < left.x)
                std::swap(left, right);
            if (left.x + left.width >= right.x)
                continue;
            double overlap =
                std::min(left.y + left.height, right.y + right.height) - std::max(left.y, right.y);
            if (overlap < std::min(left.height, right.height) * .6)
                continue;
            if (!force &&
                (std::min(left.width, right.width) / std::max(left.width, right.width) < .55 ||
                 std::min(left.height, right.height) / std::max(left.height, right.height) < .65))
                continue;
            const double area = left.area() + right.area();
            if (area > best_area) {
                best_area = area;
                split_x = roundedPixel((left.x + left.width + right.x) / 2.);
            }
        }
    if (best_area <= 0.)
        return {};
    return {{0, 0, split_x, h}, {split_x, 0, w - split_x, h}};
}
void translatePoints(Points &points, cv::Point2d offset) {
    for (auto &point : points)
        point += offset;
}
} // namespace

DocumentFit fitDocumentRegion(const cv::Mat &gray, const cv::Rect &region,
                              std::optional<bool> crinkled, const FitCheckpoint &checkpoint,
                              TextScript script) {
    if (checkpoint)
        checkpoint();
    if (region.empty() || (region & cv::Rect({}, gray.size())) != region)
        throw std::invalid_argument("document page region must lie within the photograph");
    Edges folds;
    if (region.x > 0) {
        auto points = measuredFoldGuide(gray, region.x, 1);
        if (!points.empty())
            folds.emplace("left", std::move(points));
    }
    if (region.br().x < gray.cols) {
        auto points = measuredFoldGuide(gray, region.br().x, -1);
        if (!points.empty())
            folds.emplace("right", std::move(points));
    }
    cv::Rect observed_region = region;
    for (const auto &[side, points] : folds) {
        const auto bounds = std::minmax_element(points.begin(), points.end(),
                                                [](auto a, auto b) { return a.x < b.x; });
        const int first = std::max(0, static_cast<int>(std::floor(bounds.first->x)) - 3);
        const int last = std::min(gray.cols, static_cast<int>(std::ceil(bounds.second->x)) + 4);
        if (side == "left" && first < observed_region.x) {
            observed_region.width += observed_region.x - first;
            observed_region.x = first;
        }
        if (side == "right" && last > observed_region.br().x)
            observed_region.width = last - observed_region.x;
    }
    const cv::Point2d offset(observed_region.x, observed_region.y);
    for (auto &[side, points] : folds)
        translatePoints(points, -offset);
    auto result = fitDocumentWithFolds(gray(observed_region), crinkled, folds, checkpoint, script,
                                       gray.size(), offset);
    auto &[model, evidence] = result;
    model.principal += offset;
    model.rebuild();
    model.diagnostics["principal"] = {model.principal.x, model.principal.y};
    model.diagnostics["source_region"] = {observed_region.x, observed_region.y,
                                          observed_region.br().x, observed_region.br().y};
    for (auto &row : evidence.text_baselines)
        translatePoints(row, offset);
    for (auto &line : evidence.reference_lines)
        translatePoints(line.points, offset);
    for (Edges *edges : {&evidence.page_edges, &evidence.physical_page_edges})
        for (auto &[name, points] : *edges)
            translatePoints(points, offset);
    if (!wholeFrameVisible(model, gray.size()))
        throw Error("a document-page projection cannot cover the complete photograph");
    return result;
}

std::vector<DocumentFit> fitDocumentPages(const cv::Mat &gray, std::optional<int> page_count,
                                          std::optional<bool> crinkled,
                                          const FitCheckpoint &checkpoint,
                                          const DocumentRegionFallback &fallback,
                                          TextScript script) {
    if (checkpoint)
        checkpoint();
    if (page_count && *page_count != 1 && *page_count != 2)
        throw std::invalid_argument("page_count must be 1, 2 or absent");
    const auto regions =
        page_count == 1 ? std::vector<cv::Rect>{} : documentRegions(gray, page_count == 2);
    if (!regions.empty()) {
        std::vector<std::optional<DocumentFit>> candidates(regions.size());
        std::vector<std::string> failures(regions.size());
        std::exception_ptr insufficient, failed;
        std::size_t supported = 0;
        for (std::size_t index = 0; index < regions.size(); ++index) {
            try {
                candidates[index] =
                    fitDocumentRegion(gray, regions[index], crinkled, checkpoint, script);
                ++supported;
            } catch (const InsufficientDocumentGeometry &) {
                if (!insufficient)
                    insufficient = std::current_exception();
            } catch (const Error &error) {
                if (!fallback)
                    throw;
                if (!failed)
                    failed = std::current_exception();
                failures[index] = error.message().english();
            }
        }
        if (supported == regions.size() || (supported && fallback)) {
            std::vector<DocumentFit> fitted;
            for (std::size_t index = 0; index < regions.size(); ++index) {
                if (checkpoint)
                    checkpoint();
                if (!candidates[index]) {
                    candidates[index] = DocumentFit{fallback(regions[index]), {}};
                    if (!failures[index].empty())
                        candidates[index]->first.diagnostics["document_fit_failure"] =
                            failures[index];
                }
                candidates[index]->first.diagnostics["page_side"] = index == 0 ? "left" : "right";
                fitted.push_back(std::move(*candidates[index]));
            }
            return fitted;
        }
        if (page_count == 2 && failed)
            std::rethrow_exception(failed);
        if (page_count == 2 && insufficient)
            std::rethrow_exception(insufficient);
    }
    if (page_count == 2)
        throw InsufficientDocumentGeometry(
            "could not identify two reliable document page rectangles");
    return {fitDocument(gray, crinkled, checkpoint, script)};
}

std::vector<std::vector<cv::Point2d>> detectTextRows(const cv::Mat &gray) {
    requireGray(gray);
    auto rows = analyzeDocumentText(gray).rows;
    eraseIrregularShortRows(rows);
    return rows;
}

std::vector<NonMusicLine> detectNonMusicLines(const cv::Mat &gray,
                                              const std::function<bool(cv::Point2d)> &in_music) {
    requireGray(gray);
    const auto analysis = analyzeDocumentText(gray);
    std::vector<NonMusicLine> lines;
    const auto add = [&](NonMusicLine::Kind kind, bool vertical, bool level, double weight,
                         Points points) {
        if (points.size() < 3)
            return;
        const auto covered = !in_music ? 0 : std::count_if(points.begin(), points.end(), in_music);
        if (static_cast<std::size_t>(covered) * 2 < points.size())
            lines.push_back({kind, vertical, level, weight, std::move(points)});
    };
    auto rows = analysis.rows;
    eraseIrregularShortRows(rows);
    for (auto &row : rows)
        add(NonMusicLine::Kind::text, false, true, 1., std::move(row));
    for (auto &rule :
         traceDocumentRules(analysis.image, analysis.mask, detail::strokeContrast(analysis.image)))
        add(NonMusicLine::Kind::rule, rule.orientation == 0, true, 1., std::move(rule.points));
    const auto borders = printedBorders(analysis.image, analysis.mask, .45,
                                        detail::printedBorderInk(analysis.image));
    if (!borders.empty())
        for (const auto &[side, points] : borders.front())
            add(NonMusicLine::Kind::frame, isVerticalSide(side), true, 1., points);
    for (const auto &[side, points] :
         analysis.observed_boundary ? paperEdges(analysis.mask) : Edges{}) {
        const bool vertical = isVerticalSide(side);
        const int along = vertical ? 1 : 0;
        const auto positions = pointCoordinates(points, along);
        const double first = quantile(positions, .1), last = quantile(positions, .9);
        Points middle;
        for (const auto &point : points)
            if (coordinate(point, along) >= first && coordinate(point, along) <= last)
                middle.push_back(point);
        const double seen = (last - first) / (.8 * (vertical ? gray.rows : gray.cols));
        add(NonMusicLine::Kind::paper_edge, vertical, false, .5 * std::min(1., seen),
            std::move(middle));
    }
    return lines;
}

NonMusicFlatness nonMusicFlatness(const PageModel &model, const std::vector<NonMusicLine> &lines,
                                  cv::Size image_size) {
    NonMusicFlatness flatness;
    double total = 0.;
    for (const auto &line : lines) {
        const int along = line.vertical ? 1 : 0;
        const double length = range(pointCoordinates(line.points, along));
        if (line.points.size() < 3 || !(length > 0.) || !(line.weight > 0.))
            continue;
        std::vector<cv::Point2f> flat;
        for (const auto &point : model.inverse(line.points))
            if (std::isfinite(point.x) && std::isfinite(point.y))
                flat.emplace_back(point);
        double bow = 1., lean = 0.;
        if (flat.size() >= 3 && flat.size() * 2 >= line.points.size()) {
            cv::Vec4f fitted;
            cv::fitLine(flat, fitted, cv::DIST_L2, 0., .01, .01);
            const cv::Point2d direction(fitted[0], fitted[1]), origin(fitted[2], fitted[3]);
            std::vector<double> offsets, positions;
            for (const auto &point : flat) {
                const cv::Point2d relative = cv::Point2d(point) - origin;
                offsets.push_back(std::abs(relative.cross(direction)));
                positions.push_back(relative.dot(direction));
            }
            const double flat_length = range(positions);
            if (flat_length > 0.) {
                bow = std::min(1., quantile(offsets, .9) / flat_length);
                if (line.level)
                    lean = std::atan2(std::abs(coordinate(direction, 1 - along)),
                                      std::abs(coordinate(direction, along)));
            }
        }
        const double weight = line.weight * length;
        flatness.bow += weight * bow;
        flatness.lean += weight * lean;
        total += weight;
        ++flatness.lines;
    }
    if (total > 0.) {
        flatness.bow /= total;
        flatness.lean /= total;
        flatness.support = total / std::hypot(image_size.width, image_size.height);
    }
    return flatness;
}

namespace {
Json tinyImageAssessment(const cv::Mat &source) {
    double darkest, lightest;
    cv::minMaxLoc(source, &darkest, &lightest);
    if (darkest >= 250. && lightest - darkest <= 1.)
        return {{"action", "passthrough"},
                {"reason", "blank"},
                {"metrics", {{"foreground_region_reliable", true}, {"uniform_white_image", true}}}};
    return {{"action", "passthrough"},
            {"reason", "insufficient_foreground_geometry"},
            {"metrics", {{"foreground_region_reliable", false}, {"uniform_white_image", false}}}};
}
cv::Mat contentAssessmentMask(const cv::Mat &gray) {
    const int h = gray.rows, w = gray.cols;
    cv::Mat mask = pageMask(gray).first;
    const auto inside = valuesUnderMask(gray, mask), outside = valuesUnderMask(gray, mask, false);
    if (!inside.empty() && !outside.empty() && median(inside) - median(outside) < 40.)
        mask.setTo(255);
    int radius = std::max(3, roundedPixel(w * .10)) | 1;
    detail::erode(mask, mask, cv::Mat::ones(radius, radius, CV_8U));
    const int y_margin = std::max(1, roundedPixel(h * .05)),
              x_margin = std::max(1, roundedPixel(w * .06));
    mask.rowRange(0, std::min(y_margin, h)).setTo(0);
    mask.rowRange(std::max(0, h - y_margin), h).setTo(0);
    mask.colRange(0, std::min(x_margin, w)).setTo(0);
    mask.colRange(std::max(0, w - x_margin), w).setTo(0);
    return mask;
}
std::vector<cv::Rect> peripheralEdgeBoxes(const cv::Mat &weak) {
    const int h = weak.rows, w = weak.cols;
    cv::Mat joined, labels, stats, centers;
    cv::morphologyEx(weak, joined, cv::MORPH_CLOSE, cv::Mat::ones(25, 3, CV_8U));
    const int count = cv::connectedComponentsWithStats(joined, labels, stats, centers);
    std::vector<cv::Rect> boxes;
    for (int i = 1; i < count; ++i) {
        const cv::Rect box = detail::componentBox(stats, i);
        const double center_x = box.x + box.width / 2.;
        if (box.height > h * .15 && box.width < box.height * .12 &&
            (center_x < w * .20 || center_x > w * .80))
            boxes.push_back(box);
    }
    return boxes;
}
bool formsFragmentedBoundary(const Points &mark_centers, cv::Size size) {
    const int h = size.height, w = size.width;
    if (mark_centers.size() < 4)
        return false;
    const auto xs = pointCoordinates(mark_centers, 0);
    const auto ys = pointCoordinates(mark_centers, 1);
    if (range(ys) >= h * .15 && range(xs) < w * .08 &&
        (median(xs) < w * .20 || median(xs) > w * .80)) {
        const auto line = robustLine(mark_centers, 0);
        return std::abs(line.slope) < .20 &&
               quantile(absoluteDeviations(line.error), .8) < std::max(3., w * .003);
    }
    return false;
}
cv::Mat directionalRules(const cv::Mat &weak) {
    cv::Mat joined, rules(weak.size(), CV_8U, cv::Scalar(0));
    cv::morphologyEx(weak, joined, cv::MORPH_CLOSE, cv::Mat::ones(1, 3, CV_8U));
    for (double slope : {-.20, -.10, 0., .10, .20}) {
        cv::Mat kernel = cv::Mat::zeros(11, 31, CV_8U), opened;
        cv::line(kernel, {0, roundedPixel(5 - 15 * slope)}, {30, roundedPixel(5 + 15 * slope)}, 1,
                 1);
        cv::morphologyEx(joined, opened, cv::MORPH_OPEN, kernel);
        cv::max(rules, opened, rules);
    }
    return rules;
}
bool formsCompactCluster(const Points &mark_centers, cv::Size size) {
    const int h = size.height, w = size.width;
    const double cluster_width = range(pointCoordinates(mark_centers, 0));
    const double cluster_height = range(pointCoordinates(mark_centers, 1));
    return cluster_width >= std::max(4., w * .01) && cluster_width <= w * .12 &&
           cluster_height >= std::max(4., h * .006) && cluster_height <= h * .08;
}
double rectangleInteriorInkFraction(const cv::Mat &gray, const Edges &rectangle) {
    const auto bounds = edgeBounds(rectangle);
    cv::Rect interior(roundedPixel(bounds.x + bounds.width * .08),
                      roundedPixel(bounds.y + bounds.height * .08),
                      roundedPixel(bounds.width * .84), roundedPixel(bounds.height * .84));
    interior &= cv::Rect({}, gray.size());
    cv::Mat detail, blurred;
    cv::GaussianBlur(gray, blurred, {0, 0}, 3.);
    cv::absdiff(gray, blurred, detail);
    return interior.empty() ? 0.
                            : double(cv::countNonZero(detail(interior) > 12.)) / interior.area();
}
struct InkDetail {
    cv::Mat coarse, fine;
    cv::Mat weak;
    double noise = 0., strong_fraction = 0.;
};
InkDetail inkDetail(const cv::Mat &gray, const cv::Mat &mask, int area) {
    const int h = gray.rows, w = gray.cols;
    InkDetail ink;
    cv::Mat values, high_frequency, smooth;
    gray.convertTo(values, CV_32F);
    cv::GaussianBlur(values, smooth, {0, 0}, 12.);
    ink.coarse = smooth - values;
    cv::GaussianBlur(values, smooth, {0, 0}, 1.2);
    ink.fine = smooth - values;
    cv::GaussianBlur(values, smooth, {0, 0}, .8);
    high_frequency = values - smooth;
    const double noise = median(absoluteDeviations(valuesUnderMask(high_frequency, mask))) / .6745;
    const double weak_threshold = std::max(1.25, 4 * noise);
    ink.weak = cv::Mat(gray.size(), CV_8U, cv::Scalar(0));
    int strong = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (mask.at<uchar>(y, x)) {
                const float detail = ink.fine.at<float>(y, x), broad = ink.coarse.at<float>(y, x);
                if (detail > weak_threshold)
                    ink.weak.at<uchar>(y, x) = 255;
                if (broad > std::max(12., 10 * noise) && detail > std::max(3., 4 * noise))
                    ++strong;
            }
    ink.noise = noise;
    ink.strong_fraction = double(strong) / area;
    return ink;
}

struct LocalMarks {
    int pixels = 0;
    Points centers;
    bool fragmented_boundary = false;
};
LocalMarks localMarks(const cv::Mat &weak, const cv::Mat &stats, const std::vector<bool> &accepted,
                      int area) {
    const int h = weak.rows, w = weak.cols;
    const auto peripheral_edges = peripheralEdgeBoxes(weak);
    LocalMarks marks;
    const int minimum_mark = std::max(9, roundedPixel(area * .000009));
    for (int i = 1; i < stats.rows; ++i) {
        const int width = stats.at<int>(i, cv::CC_STAT_WIDTH);
        const int height = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        const int pixels = stats.at<int>(i, cv::CC_STAT_AREA);
        const bool boundary_stroke =
            (height > h * .15 && width < height * .12) || (width > w * .35 && height < width * .06);
        const cv::Point center(stats.at<int>(i, cv::CC_STAT_LEFT) + width / 2,
                               stats.at<int>(i, cv::CC_STAT_TOP) + height / 2);
        const bool edge_fragment =
            std::any_of(peripheral_edges.begin(), peripheral_edges.end(),
                        [&](const cv::Rect &edge) { return edge.contains(center); });
        if (accepted[i] && pixels >= minimum_mark && !boundary_stroke && !edge_fragment) {
            marks.pixels += pixels;
            marks.centers.emplace_back(center.x, center.y);
        }
    }
    marks.fragmented_boundary = formsFragmentedBoundary(marks.centers, weak.size());
    if (marks.fragmented_boundary)
        marks.pixels = 0;
    return marks;
}

struct InkSpread {
    double rule_fraction = 0., rule_x_span = 0., rule_y_span = 0.;
    double detail_x_span = 0., detail_y_span = 0., sharpness = 0.;
};
InkSpread inkSpread(const InkDetail &ink, const cv::Mat &mask, const cv::Mat &labels,
                    const std::vector<bool> &accepted, int area) {
    const int h = mask.rows, w = mask.cols;
    const cv::Mat rules = directionalRules(ink.weak);
    std::vector<double> rule_x, rule_y, detail_x, detail_y, sharpness_samples;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (mask.at<uchar>(y, x) && rules.at<uchar>(y, x)) {
                rule_x.push_back(x);
                rule_y.push_back(y);
            }
            if (accepted[labels.at<int>(y, x)]) {
                detail_x.push_back(x);
                detail_y.push_back(y);
                sharpness_samples.push_back(ink.fine.at<float>(y, x) /
                                            std::max(1.f, ink.coarse.at<float>(y, x)));
            }
        }
    InkSpread spread;
    spread.rule_fraction = double(rule_x.size()) / area;
    spread.rule_x_span = centralRange(rule_x) / w;
    spread.rule_y_span = centralRange(rule_y) / h;
    spread.detail_x_span = centralRange(detail_x) / w;
    spread.detail_y_span = centralRange(detail_y) / h;
    spread.sharpness = median(sharpness_samples);
    return spread;
}
} // namespace

nlohmann::json assessContent(const cv::Mat &source) {
    if (source.empty() || source.type() != CV_8UC1)
        throw std::invalid_argument("content assessment requires an 8-bit grayscale image");
    if (std::max(source.rows, source.cols) <= 32 || std::min(source.rows, source.cols) < 2)
        return tinyImageAssessment(source);
    cv::Mat gray = source;
    double ratio = std::min(1., 1600. / std::max(gray.rows, gray.cols));
    if (ratio < 1.)
        detail::resizeArea(source, gray,
                           {std::max(1, roundedPixel(source.cols * ratio)),
                            std::max(1, roundedPixel(source.rows * ratio))});
    const int h = gray.rows, w = gray.cols;
    const cv::Mat mask = contentAssessmentMask(gray);
    const int area = cv::countNonZero(mask);
    if (area < h * w * .08)
        return {{"action", "analyze"},
                {"reason", nullptr},
                {"metrics", {{"foreground_region_reliable", false}}}};

    const auto ink = inkDetail(gray, mask, area);
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(ink.weak, labels, stats, centroids);
    const int minimum_component = std::max(3, roundedPixel(area * .000003));
    std::vector<bool> accepted(count, false);
    int ink_pixels = 0;
    for (int i = 1; i < count; ++i)
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= minimum_component) {
            accepted[i] = true;
            ink_pixels += stats.at<int>(i, cv::CC_STAT_AREA);
        }
    const auto marks = localMarks(ink.weak, stats, accepted, area);
    const double weak_fraction = double(ink_pixels) / area;
    const auto spread = inkSpread(ink, mask, labels, accepted, area);
    const bool coherent_rules =
        spread.rule_fraction >= .001 && spread.rule_x_span >= .50 && spread.rule_y_span >= .25;
    const bool fine_content = weak_fraction >= .015 && spread.detail_x_span >= .50 &&
                              spread.detail_y_span >= .25 && spread.sharpness >= .38;
    const bool compact_mark_cluster = !marks.fragmented_boundary && marks.centers.size() >= 3 &&
                                      spread.sharpness >= .38 &&
                                      formsCompactCluster(marks.centers, gray.size());
    Json metrics = {{"foreground_region_reliable", true},
                    {"noise_sigma", ink.noise},
                    {"strong_ink_fraction", ink.strong_fraction},
                    {"connected_ink_fraction", weak_fraction},
                    {"local_mark_pixels", marks.pixels},
                    {"fragmented_boundary_marks", marks.fragmented_boundary},
                    {"compact_mark_cluster", compact_mark_cluster},
                    {"rule_fraction", spread.rule_fraction},
                    {"rule_horizontal_span", spread.rule_x_span},
                    {"rule_vertical_span", spread.rule_y_span},
                    {"coherent_rules", coherent_rules},
                    {"detail_sharpness", spread.sharpness},
                    {"distributed_fine_content", fine_content}};
    const bool has_local_marks =
        marks.pixels >= std::max(40., area * .00004) || compact_mark_cluster;
    bool printed_text = false;
    int text_line_count = 0;
    if (has_local_marks && ink.strong_fraction < .008 && !coherent_rules && !fine_content) {
        text_line_count = coherentTextRowCount(textBaselines(gray, mask), gray.size());
        printed_text = text_line_count >= 3;
    }
    metrics["sparse_text_line_count"] = text_line_count;
    metrics["coherent_printed_text"] = printed_text;
    const auto analyze = [&] {
        return Json{{"action", "analyze"}, {"reason", nullptr}, {"metrics", metrics}};
    };
    const auto analyzeAsText = [&](const DocumentTextAnalysis &text, cv::Size size) {
        metrics["coherent_printed_text"] = true;
        metrics["sparse_text_line_count"] = coherentTextRowCount(text.rows, size);
        metrics["ink_polarity"] = text.light_ink ? "light" : "dark";
        return analyze();
    };
    if ((ink.strong_fraction >= .008 && has_local_marks) || coherent_rules || fine_content ||
        printed_text)
        return analyze();
    const auto alternate_text = analyzeDocumentText(gray);
    if (hasCoherentTextLayout(alternate_text.rows, gray.size()))
        return analyzeAsText(alternate_text, gray.size());
    const auto rectangle = apparentPageRectangle(gray, alternate_text.rows);
    if (!rectangle.empty()) {
        const double interior_ink = rectangleInteriorInkFraction(gray, rectangle);
        metrics["rectangle_interior_ink_fraction"] = interior_ink;
        if (interior_ink > .035) {
            metrics["printed_rectangle_content"] = true;
            return analyze();
        }
    }
    if (has_local_marks && ratio < 1.) {
        const auto native_text = analyzeDocumentText(source);
        if (hasCoherentTextLayout(native_text.rows, source.size()))
            return analyzeAsText(native_text, source.size());
    }
    return {{"action", "passthrough"},
            {"reason", !has_local_marks ? "blank" : "insufficient_foreground_geometry"},
            {"metrics", metrics}};
}
} // namespace dewarper
