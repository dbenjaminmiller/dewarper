#include "geometry_math.hpp"
#include "fit_math.hpp"
#include "dewarper/document_detection.hpp"
#include "connected_components.hpp"
#include "document_analysis.hpp"
#include "document_observations.hpp"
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
using detail::absoluteDeviations;
using detail::coordinate;
using detail::DocumentObservations;
using detail::DocumentTextAnalysis;
using detail::edgeBounds;
using detail::Edges;
using detail::hasStraightOppositeSides;
using detail::horizontalExtent;
using detail::isVerticalSide;
using detail::Json;
using detail::median;
using detail::nan;
using detail::paperEdges;
using detail::pointCoordinates;
using detail::Points;
using detail::printedBorders;
using detail::quadraticBaselineResiduals;
using detail::quantile;
using detail::range;
using detail::requireGray;
using detail::robustLine;
using detail::robustSigma;
using detail::roundedPixel;
} // namespace

namespace detail {
int roundedPixel(double x) { return static_cast<int>(std::nearbyint(x)); }
double coordinate(const cv::Point2d &p, int axis) { return axis == 0 ? p.x : p.y; }
bool isVerticalSide(const std::string &side) { return side == "left" || side == "right"; }
double quantile(std::vector<double> values, double q) {
    return detail::selectedInterpolatedQuantileOrZero(std::move(values), q);
}
double median(const std::vector<double> &values) { return quantile(values, .5); }
} // namespace detail

namespace detail {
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
std::vector<double> absoluteDeviations(const std::vector<double> &values, double center) {
    std::vector<double> result;
    result.reserve(values.size());
    for (double v : values)
        result.push_back(std::abs(v - center));
    return result;
}
double robustSigma(const std::vector<double> &values) {
    return 1.4826 * median(absoluteDeviations(values, median(values)));
}
} // namespace detail

namespace {
double histogramQuantile(const std::array<std::size_t, 256> &counts, std::size_t total,
                         double probability) {
    if (!total)
        return 0.;
    const double position = probability * (total - 1);
    const std::size_t low = static_cast<std::size_t>(std::floor(position)),
                      high = static_cast<std::size_t>(std::ceil(position));
    std::size_t seen = 0;
    double low_value = 0., high_value = 0.;
    bool found_low = false;
    for (int value = 0; value < 256; ++value) {
        seen += counts[value];
        if (!found_low && seen > low) {
            low_value = value;
            found_low = true;
        }
        if (seen > high) {
            high_value = value;
            break;
        }
    }
    return low_value + (high_value - low_value) * (position - low);
}
double byteQuantileUnderMask(const cv::Mat &values, const cv::Mat &mask, double probability,
                             bool inside = true, std::size_t *matched = nullptr) {
    std::array<std::size_t, 256> counts{};
    std::size_t total = 0;
    for (int y = 0; y < values.rows; ++y) {
        const auto *row = values.ptr<uchar>(y);
        const auto *m = mask.ptr<uchar>(y);
        for (int x = 0; x < values.cols; ++x)
            if ((m[x] != 0) == inside) {
                ++counts[row[x]];
                ++total;
            }
    }
    if (matched)
        *matched = total;
    return histogramQuantile(counts, total, probability);
}
double floatQuantile(const cv::Mat &values, double probability) {
    if (values.empty())
        return 0.;
    std::vector<float> out(values.total());
    if (values.isContinuous())
        std::memcpy(out.data(), values.ptr<float>(), values.total() * sizeof(float));
    else
        for (int y = 0; y < values.rows; ++y)
            std::memcpy(out.data() + static_cast<std::size_t>(y) * values.cols,
                        values.ptr<float>(y),
                        static_cast<std::size_t>(values.cols) * sizeof(float));
    const double position = probability * (out.size() - 1);
    const std::size_t low = static_cast<std::size_t>(std::floor(position)),
                      high = static_cast<std::size_t>(std::ceil(position));
    std::nth_element(out.begin(), out.begin() + low, out.end());
    const double lo = out[low];
    if (high == low)
        return lo;
    const double hi = *std::min_element(out.begin() + low + 1, out.end());
    return lo + (hi - lo) * (position - low);
}
double floatMadUnderMask(const cv::Mat &values, const cv::Mat &mask) {
    std::vector<float> out;
    out.reserve(values.total());
    for (int y = 0; y < values.rows; ++y) {
        const auto *row = values.ptr<float>(y);
        const auto *m = mask.ptr<uchar>(y);
        for (int x = 0; x < values.cols; ++x)
            if (m[x])
                out.push_back(row[x]);
    }
    if (out.empty())
        return 0.;
    const auto mid = [&](std::vector<float> &v) {
        const std::size_t n = v.size(), half = n / 2;
        std::nth_element(v.begin(), v.begin() + half, v.end());
        const double hi = v[half];
        if (n % 2 == 1)
            return hi;
        const double lo = *std::max_element(v.begin(), v.begin() + half);
        return .5 * (lo + hi);
    };
    const double center = mid(out);
    for (float &v : out)
        v = static_cast<float>(std::abs(double(v) - center));
    return mid(out);
}
double histogramCentralRange(const std::vector<std::size_t> &counts, std::size_t total) {
    if (total < 2)
        return 0.;
    const auto at = [&](double probability) {
        const double position = probability * (total - 1);
        const std::size_t low = static_cast<std::size_t>(std::floor(position)),
                          high = static_cast<std::size_t>(std::ceil(position));
        std::size_t seen = 0;
        double low_value = 0., high_value = 0.;
        bool found_low = false;
        for (std::size_t i = 0; i < counts.size(); ++i) {
            seen += counts[i];
            if (!found_low && seen > low) {
                low_value = static_cast<double>(i);
                found_low = true;
            }
            if (seen > high) {
                high_value = static_cast<double>(i);
                break;
            }
        }
        return low_value + (high_value - low_value) * (position - low);
    };
    return at(.99) - at(.01);
}
} // namespace

namespace detail {
std::pair<double, double> horizontalExtent(const Points &points) {
    const auto xs = pointCoordinates(points, 0);
    return {*std::min_element(xs.begin(), xs.end()), *std::max_element(xs.begin(), xs.end())};
}
LineFit robustLine(const Points &points, int dependent) {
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
} // namespace detail

namespace {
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
} // namespace

namespace detail {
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
Edges paperEdges(const cv::Mat &mask, bool reject_outliers) {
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
bool paperOutside(const cv::Mat &gray, const Edges &edges, bool interrupted) {
    const auto inside = gray(cv::Rect(edgeBounds(edges)) & cv::Rect({}, gray.size()));
    if (inside.empty())
        return false;
    std::array<std::size_t, 256> levels{};
    for (int y = 0; y < inside.rows; ++y) {
        const auto *row = inside.ptr<uchar>(y);
        for (int x = 0; x < inside.cols; ++x)
            ++levels[row[x]];
    }
    std::partial_sum(levels.begin(), levels.end(), levels.begin());
    const auto value = [&](std::size_t rank) {
        return double(std::upper_bound(levels.begin(), levels.end(), rank) - levels.begin());
    };
    const double position = .75 * (inside.total() - 1);
    const auto below = static_cast<std::size_t>(position);
    const double paper =
        value(below) +
        (position - below) * (value(std::min(below + 1, inside.total() - 1)) - value(below));
    const double reach = std::max(8., gray.cols * .006);
    int darker = 0;
    bool horizontal_paper = false, vertical_paper = false;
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
        if (near.empty() || far.empty())
            continue;
        const double a = median(near), b = median(far);
        if (std::max(a, b) < paper * .8)
            ++darker;
        else if (std::min(a, b) >= paper * .9)
            (vertical ? vertical_paper : horizontal_paper) = true;
    }
    return darker < 2 || (interrupted && horizontal_paper && vertical_paper);
}

std::vector<Edges> printedBorders(const cv::Mat &gray, const cv::Mat &foreground,
                                  double minimum_width, const cv::Mat &prepared_ink) {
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
    detail::morphologyEx(ink, ink, cv::MORPH_CLOSE, cv::Mat::ones(closing, closing, CV_8U));
    int count = detail::connectedComponentsWithStats(ink, labels, stats, centroids);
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
} // namespace detail

namespace {
Edges projectingBorder(const cv::Mat &gray, cv::Rect &extent) {
    const int unit = std::min(gray.cols, gray.rows);
    if (unit < 700)
        return {};
    const int width = std::max(3, cvRound(unit * .0017)) | 1;
    const auto kernel = cv::Mat::ones(width, width, CV_8U);
    for (int level : {148, 172}) {
        cv::Mat ink;
        detail::morphologyEx(gray < level, ink, cv::MORPH_CLOSE, kernel);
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

cv::Mat textInk(const cv::Mat &contrast, const cv::Mat &mask, int image_width) {
    cv::Mat ink, safe;
    double threshold = std::max(13., byteQuantileUnderMask(contrast, mask, .96) * .55);
    cv::compare(contrast, threshold, ink, cv::CMP_GT);
    int radius = std::max(3, roundedPixel(image_width * .012)) | 1;
    detail::erode(mask, safe, cv::Mat::ones(radius, radius, CV_8U));
    ink.setTo(0, safe == 0);
    return ink;
}
cv::Mat textComponentStatistics(const cv::Mat &contrast, const cv::Mat &mask, int image_width) {
    cv::Mat labels, stats, centroids;
    detail::connectedComponentsWithStats(textInk(contrast, mask, image_width), labels, stats,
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
} // namespace

namespace detail {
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
} // namespace detail

namespace {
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
struct LongEdgeCandidates {
    std::vector<LineSegment> horizontal, vertical;
    cv::Size size;
};
LongEdgeCandidates extractLongEdgeCandidates(const cv::Mat &gray) {
    cv::Mat smooth;
    detail::gaussianBlur(gray, smooth, {0, 0}, 3.);
    std::vector<cv::Vec4f> segments;
    cv::createLineSegmentDetector()->detect(smooth, segments);
    LongEdgeCandidates candidates;
    candidates.size = gray.size();
    for (auto l : segments) {
        cv::Point2d a(l[0], l[1]), b(l[2], l[3]);
        const auto d = b - a;
        const double length = cv::norm(d);
        if (std::abs(d.y) < std::abs(d.x) * .35 && length > gray.cols * .15)
            candidates.horizontal.push_back({a, b, length});
        if (std::abs(d.x) < std::abs(d.y) * .35 && length > gray.rows * .10)
            candidates.vertical.push_back({a, b, length});
    }
    const double tolerance = std::max(3., std::min(gray.cols, gray.rows) * .004);
    candidates.horizontal = joinCollinearSegments(candidates.horizontal, gray.cols, tolerance);
    candidates.vertical = joinCollinearSegments(candidates.vertical, gray.rows, tolerance);
    keepLongestSegments(candidates.horizontal, 12);
    keepLongestSegments(candidates.vertical, 12);
    return candidates;
}
Edges selectLongEdgeRectangle(const LongEdgeCandidates &candidates, double across = .85,
                              double along = .65) {
    const auto &horizontal = candidates.horizontal;
    const auto &vertical = candidates.vertical;
    const cv::Size size = candidates.size;
    double best = double(size.area()) * .15;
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
                    if (!segmentSupportsSide(top, tl, tr, across) ||
                        !segmentSupportsSide(bottom, bl, br, across) ||
                        !segmentSupportsSide(left, tl, bl, along) ||
                        !segmentSupportsSide(right, tr, br, along))
                        continue;
                    std::vector<cv::Point2f> polygon{tl, tr, br, bl};
                    if (std::any_of(polygon.begin(), polygon.end(),
                                    [&](auto p) {
                                        return p.x < 2 || p.y < 2 || p.x > size.width - 3 ||
                                               p.y > size.height - 3;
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
Edges longEdgeRectangle(const cv::Mat &gray, double across = .85, double along = .65) {
    return selectLongEdgeRectangle(extractLongEdgeCandidates(gray), across, along);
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
    detail::gaussianBlur(values, broad, {0, 0}, 3.);
    cv::absdiff(values, broad, detail);
    detail::gaussianBlur(detail, energy, {0, 0}, 12.);
    const double detail_threshold = std::max(7., floatQuantile(energy, .90) * .60);
    cv::compare(energy, detail_threshold, texture, cv::CMP_GT);
    detail::morphologyEx(texture, texture, cv::MORPH_CLOSE, cv::Mat::ones(21, 21, CV_8U));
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
Json pointsJson(const Points &points) {
    Json out = Json::array();
    for (auto p : points)
        out.push_back({p.x, p.y});
    return out;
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
} // namespace

namespace detail {
namespace {
struct SheetSide {
    double center, slope;
    int span;
    std::vector<int> marks;
    double at(double p) const { return center + slope * (p - .5 * span); }
    double coverage(double a, double b) const {
        const auto from = std::lower_bound(marks.begin(), marks.end(), a);
        const auto to = std::upper_bound(marks.begin(), marks.end(), b);
        return 3. * (to - from) / (b - a);
    }
};

std::vector<SheetSide> sheetSides(const cv::Mat &strength, bool far, int contrast) {
    const cv::Size color(strength.cols, strength.rows + 4);
    cv::Mat maximum;
    cv::dilate(strength, maximum, cv::Mat::ones(11, 1, CV_8U));
    const int first = far ? color.height * 2 / 3 : 10,
              last = far ? color.height - 10 : color.height / 3;
    std::vector<cv::Point> peaks;
    for (int x = 0; x < color.width; x += 3)
        for (int y = first; y < last; ++y)
            if (strength.at<uchar>(y, x) >= contrast &&
                strength.at<uchar>(y, x) == maximum.at<uchar>(y, x))
                peaks.emplace_back(x, y + 2);
    if (peaks.size() < static_cast<std::size_t>(color.width / 11))
        return {};
    struct Candidate {
        int support, center;
        double slope;
    };
    std::vector<Candidate> candidates;
    std::vector<int> votes(color.height);
    for (int i = -30; i <= 30; ++i) {
        const double slope = .004 * i;
        std::fill(votes.begin(), votes.end(), 0);
        for (const auto &p : peaks) {
            const int c = cvRound(p.y - slope * (p.x - .5 * color.width));
            if (c >= 0 && c < color.height)
                ++votes[c];
        }
        for (int y = first; y < last; ++y) {
            const int count = std::accumulate(votes.begin() + y - 2, votes.begin() + y + 3, 0);
            if (count * 11 >= color.width)
                candidates.push_back({count, y, slope});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
        return a.support != b.support ? a.support > b.support : a.center < b.center;
    });
    std::vector<SheetSide> sides;
    for (const auto &q : candidates) {
        if (std::any_of(sides.begin(), sides.end(),
                        [&](const SheetSide &s) { return std::abs(q.center - s.center) < 6.; }))
            continue;
        SheetSide side{double(q.center), q.slope, color.width, {}};
        std::vector<cv::Point2f> pts;
        for (auto p : peaks)
            if (std::abs(p.y - side.at(p.x)) < 3.5 && (pts.empty() || pts.back().x != p.x))
                pts.emplace_back(p);
        if (pts.size() < 12)
            continue;
        cv::Vec4f line;
        cv::fitLine(pts, line, cv::DIST_L1, 0., .01, .01);
        if (std::abs(line[0]) < .98)
            continue;
        side.slope = line[1] / line[0];
        side.center = line[3] + side.slope * (.5 * color.width - line[2]);
        for (auto p : peaks)
            if (std::abs(p.y - side.at(p.x)) < 3.5 &&
                (side.marks.empty() || side.marks.back() != p.x))
                side.marks.push_back(p.x);
        if (11 * side.marks.size() >= static_cast<size_t>(color.width))
            sides.push_back(std::move(side));
        if (sides.size() == 9)
            break;
    }
    return sides;
}

std::vector<cv::Point2f> sheetCorners(const cv::Mat &color, int threshold, int clipped,
                                      bool complete) {
    cv::Mat rotated;
    cv::transpose(color, rotated);
    const auto contrast = [](const cv::Mat &image) {
        cv::Mat change, planes[3];
        cv::absdiff(image.rowRange(0, image.rows - 4), image.rowRange(4, image.rows), change);
        cv::split(change, planes);
        cv::Mat result = cv::max(planes[0], cv::max(planes[1], planes[2]));
        return result;
    };
    const auto horizontal = contrast(color);
    const auto tops = sheetSides(horizontal, false, threshold),
               bottoms = sheetSides(horizontal, true, threshold);
    if (tops.empty() || bottoms.empty())
        return {};
    const auto vertical = contrast(rotated);
    auto lefts = sheetSides(vertical, false, threshold),
         rights = sheetSides(vertical, true, threshold);
    const bool left_cut = clipped < 0 && lefts.empty(), right_cut = clipped > 0 && rights.empty();
    if (left_cut)
        lefts.push_back({0., 0., color.rows, {}});
    if (right_cut)
        rights.push_back({double(color.cols - 1), 0., color.rows, {}});
    auto intersect = [](const SheetSide &row, const SheetSide &column) {
        const double x =
            (column.at(0) + column.slope * row.at(0)) / (1. - row.slope * column.slope);
        return cv::Point2f(x, row.at(x));
    };
    double best = 0.;
    std::vector<cv::Point2f> result;
    for (const auto &t : tops)
        for (const auto &b : bottoms)
            for (const auto &l : lefts)
                for (const auto &r : rights) {
                    const auto tl = intersect(t, l), tr = intersect(t, r), bl = intersect(b, l),
                               br = intersect(b, r);
                    std::vector<cv::Point2f> panel{tl, tr, br, bl};
                    const cv::Rect2f inside(left_cut ? 0 : 5, 5,
                                            color.cols - (left_cut || right_cut ? 5 : 10),
                                            color.rows - 10);
                    if (!std::all_of(panel.begin(), panel.end(),
                                     [&](auto p) { return inside.contains(p); }))
                        continue;
                    const double area = std::abs(cv::contourArea(panel)) / color.total();
                    if (area < .235 || area > .88)
                        continue;
                    const double a = t.coverage(tl.x, tr.x), d = b.coverage(bl.x, br.x),
                                 e = l.coverage(tl.y, bl.y), f = r.coverage(tr.y, br.y);
                    double mean = (a + d + e + f) * .25;
                    if (left_cut || right_cut) {
                        const double far = left_cut ? f : e;
                        mean = (a + d + far) / 3.;
                        if (area < .5 || std::min(a, d) < .56 || far < .82 || mean < .76)
                            continue;
                    } else if (std::min({a, d, e, f}) < .50 || mean < (threshold < 20 ? .85 : .76))
                        continue;
                    if (complete &&
                        (area < .38 || mean < .84 || std::min({a, d, e, f}) < .68 ||
                         std::abs(t.slope - b.slope) > .045 || std::abs(l.slope - r.slope) > .045))
                        continue;
                    const double score = complete ? mean + .2 * area : area * (.5 + mean);
                    if (score > best) {
                        best = score;
                        result = std::move(panel);
                    }
                }
    return result;
}
} // namespace

std::optional<PaperOutline> scanBedSheet(const cv::Mat &image) {
    const int w = image.cols, h = image.rows;
    if (image.type() != CV_8UC3 || w < 800 || h < w || h > 2 * w)
        return {};
    const auto chroma = [](const cv::Vec3b &v) {
        return std::max({v[0], v[1], v[2]}) - std::min({v[0], v[1], v[2]});
    };
    std::array<LineFit, 4> lines;
    std::array<double, 4> scatter{};
    double tone = 0.;
    for (int side = 0; side < 4; ++side) {
        const bool column = side < 2;
        const int depth = column ? w : h, span = column ? h : w;
        const auto sample = [&](int pos, int offset) {
            const int u = side % 2 ? depth - 1 - offset : offset;
            return column ? image.at<cv::Vec3b>(pos, u) : image.at<cv::Vec3b>(u, pos);
        };
        if (column) {
            std::vector<double> strip;
            for (int j = 10; j <= 90; ++j) {
                cv::Vec3d sum{};
                const int width = w / 100;
                for (int k = 0; k < width; ++k)
                    sum += cv::Vec3d(sample(j * span / 100, k + 2));
                const cv::Vec3b v(sum / width);
                if (chroma(v) <= 14 && v[1] >= 155 && v[1] < 244)
                    strip.push_back(v[1]);
            }
            if (strip.size() < 73 || quantile(strip, .9) - quantile(strip, .1) > 13.)
                return {};
            const double level = median(strip);
            if (side && std::abs(level - tone) > 15.)
                return {};
            tone = level;
        }
        Points edge;
        for (int j = 10; j <= 90; ++j) {
            const int pos = j * span / 100;
            int run = 0;
            for (int k = 0; k < depth / 9; ++k) {
                if (chroma(sample(pos, k)) < 30) {
                    run = 0;
                    continue;
                }
                if (++run < 3)
                    continue;
                if (chroma(sample(pos, k + depth / 90)) >= 22)
                    edge.emplace_back(pos, k - 2);
                break;
            }
        }
        if (edge.size() < 65)
            return {};
        auto &line = lines[side];
        line = robustLine(edge);
        scatter[side] = quantile(absoluteDeviations(line.error), .85) / depth;
        if (std::abs(line.slope) > (column ? .032 : .024) ||
            scatter[side] > (column ? .0045 : .0025))
            return {};
        if (column && line.intercept < .016 * depth)
            return {};
        if (!column && line.intercept < .001 * depth)
            line.intercept = line.slope = 0.;
    }
    if ((lines[2].intercept == 0. && lines[3].intercept == 0.) ||
        std::abs(lines[2].slope + lines[3].slope) > .014)
        return {};
    const double divergence = std::abs(lines[0].slope + lines[1].slope);
    if (divergence > .014 || std::max(scatter[0], scatter[1]) > .0025 ||
        std::max(std::abs(lines[0].slope), std::abs(lines[1].slope)) > .024) {
        const int side = scatter[0] > scatter[1] ? 0 : 1;
        if (divergence > .031 || scatter[side] <= .0025 || scatter[1 - side] > .0015 ||
            std::max(scatter[2], scatter[3]) > .0015 || std::abs(lines[1 - side].slope) > .01 ||
            std::min(lines[2].intercept, lines[3].intercept) < .002 * h)
            return {};
        auto &edge = lines[side];
        edge.intercept += std::min(0., quantile(edge.error, .025));
    }
    const auto inset = [&](int index, double pos) {
        const auto &l = lines[index];
        return std::max(0., l.intercept + l.slope * (pos - l.center) - 1.);
    };
    const auto corner = [&](int x, int y) {
        cv::Point2d p;
        for (int i = 0; i < 3; ++i) {
            p.x = x ? w - 1 - inset(1, p.y) : inset(0, p.y);
            p.y = y ? h - 1 - inset(3, p.x) : inset(2, p.x);
        }
        return p;
    };
    const std::array<cv::Point2d, 4> hull{corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)};
    PaperOutline paper;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 128; ++j)
            paper.boundary.push_back(hull[i] + (hull[(i + 1) % 4] - hull[i]) * (j / 128.));
    paper.confidence = .94;
    paper.uncertainty_px = .002 * w;
    paper.diagnostics = {{"source", "colored sheet on neutral scan bed"}, {"scan_bed_sheet", true}};
    return paper;
}

std::vector<cv::Point> measuredSheet(const cv::Mat &image, const std::vector<Points> &rows,
                                     int clipped, bool complete) {
    if (image.type() != CV_8UC3 || rows.size() < 2 || std::min(image.cols, image.rows) < 900)
        return {};
    const double scale = std::min(1., 1500. / std::max(image.cols, image.rows));
    cv::Mat small;
    detail::resizeArea(image, small, {}, scale);
    cv::Mat smooth;
    cv::GaussianBlur(small, smooth, {5, 5}, 1.);
    const auto contains = [&](const std::vector<cv::Point2f> &corners) {
        for (const auto &row : rows)
            for (auto point : row)
                if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
                    cv::pointPolygonTest(corners, point * scale, true) < -3.)
                    return false;
        return true;
    };
    for (int threshold : {20, 14}) {
        const auto corners = sheetCorners(smooth, threshold, clipped, complete);
        if (corners.empty() || !contains(corners))
            continue;
        std::vector<cv::Point> hull;
        for (auto p : corners)
            hull.emplace_back(p * (1. / scale));
        return hull;
    }
    return {};
}

Edges chromaticOutline(const cv::Mat &image, const std::vector<Points> &text) {
    const double scale = std::min(1., 1500. / std::max(image.cols, image.rows));
    cv::Mat small, planes[3];
    detail::resizeArea(image, small, {}, scale);
    cv::split(small, planes);
    const cv::Mat chroma = cv::max(planes[0], cv::max(planes[1], planes[2])) -
                           cv::min(planes[0], cv::min(planes[1], planes[2]));
    const auto candidates = extractLongEdgeCandidates(chroma);
    auto edges = selectLongEdgeRectangle(candidates);
    if (edges.empty())
        edges = selectLongEdgeRectangle(candidates, .52, .52);
    if (edges.empty())
        return {};
    const std::vector<cv::Point2f> polygon{edges.at("top").front(), edges.at("top").back(),
                                           edges.at("bottom").back(), edges.at("bottom").front()};
    if (!outlineContainsText(polygon, text, scale) ||
        std::abs(cv::contourArea(polygon)) < .27 * small.total())
        return {};
    const double step = std::max(4., .009 * std::min(small.cols, small.rows));
    const cv::Rect bounds({}, small.size());
    int polarity = 0;
    for (const auto &[name, points] : edges) {
        const double offset = name == "top" || name == "left" ? step : -step;
        const auto shift = isVerticalSide(name) ? cv::Point2d(offset, 0.) : cv::Point2d(0., offset);
        int positive = 0, negative = 0;
        for (auto p : points) {
            const cv::Point inside = p + shift, outside = p - shift;
            if (bounds.contains(inside) && bounds.contains(outside)) {
                const int difference = chroma.at<uchar>(inside) - chroma.at<uchar>(outside);
                positive += difference >= 25;
                negative += difference <= -25;
            }
        }
        const int direction = positive > negative ? 1 : -1;
        if (std::max(positive, negative) < .62 * points.size() ||
            (polarity && direction != polarity))
            return {};
        polarity = direction;
    }
    scaleEdges(edges, 1. / scale);
    return edges;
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
} // namespace detail

namespace {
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

void excludeTiltedBlock(DocumentTextAnalysis &analysis) {
    auto &rows = analysis.rows;
    if (rows.size() < 9 || rows.size() != analysis.extents.size())
        return;
    const double width = analysis.image.cols;
    std::vector<double> slopes;
    double top = analysis.image.rows, bottom = 0.;
    for (const auto &row : rows) {
        if (row.size() < 8 || row.back().x - row.front().x < .32 * width)
            continue;
        slopes.push_back(robustLine(row).slope);
        top = std::min(top, row.front().y);
        bottom = std::max(bottom, row.front().y);
    }
    if (slopes.size() < 6 || robustSigma(slopes) > .006)
        return;
    const double slope = median(slopes);
    struct Candidate {
        std::size_t index;
        cv::Point2d center;
        double tilt;
    };
    std::vector<Candidate> outliers;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto &row = rows[i];
        if (row.size() < 4 || row.back().x - row.front().x > .16 * width ||
            (row.front().y >= top && row.front().y <= bottom))
            continue;
        const double tilt = robustLine(row).slope - slope;
        if (std::abs(tilt) >= .035)
            outliers.push_back({i, .5 * (row.front() + row.back()), tilt});
    }
    if (outliers.size() < 3)
        return;
    for (auto it = outliers.rbegin(); it != outliers.rend(); ++it) {
        int support = 0;
        for (const auto &other : outliers) {
            const auto delta = other.center - it->center;
            if (std::abs(delta.x) < .04 * width && std::abs(delta.y) < .09 * width &&
                std::abs(other.tilt - it->tilt) < .025 && ++support == 3)
                break;
        }
        if (support >= 3) {
            rows.erase(rows.begin() + it->index);
            analysis.extents.erase(analysis.extents.begin() + it->index);
        }
    }
}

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
    double first = size.height, last = 0.;
    int aligned = 0;
    if (supported.size() >= 8 && std::abs(center) < .01 && spread < .005) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (!(std::abs(offsets[i] - center) < .01))
                continue;
            const double y = .5 * (rows[i].front().y + rows[i].back().y);
            first = std::min(first, y);
            last = std::max(last, y);
            ++aligned;
        }
    }
    const bool body =
        aligned >= 7 && aligned >= .8 * supported.size() && last - first > .22 * size.height;
    std::size_t kept = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (std::abs(offsets[i] - center) > limit && std::abs(offsets[i]) > .06)
            continue;
        if (body && std::abs(offsets[i] - center) > std::max(.022, 7. * spread) &&
            std::abs(offsets[i]) > .02) {
            const double y = .5 * (rows[i].front().y + rows[i].back().y);
            if (y < first - .055 * size.height || y > last + .055 * size.height)
                continue;
        }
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
} // namespace

namespace detail {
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

Edges interruptedFrame(const DocumentObservations &observed, const cv::Mat &contrast) {
    const auto &gray = observed.analysis.image;
    const int unit = std::min(gray.rows, gray.cols);
    if (unit < 1000 || observed.text.size() < 2 || observed.rules.empty())
        return {};
    const int reach = cvRound(.008 * unit) | 1;
    const cv::Mat ink = contrast > 28;
    cv::Mat across, down;
    cv::morphologyEx(ink, across, cv::MORPH_CLOSE, cv::Mat::ones(1, reach, CV_8U));
    cv::morphologyEx(ink, down, cv::MORPH_CLOSE, cv::Mat::ones(reach, 1, CV_8U));
    across |= down;
    down.release();
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(across, labels, stats, centers);
    labels.release();
    for (int id = 1; id < count; ++id) {
        const int *s = stats.ptr<int>(id);
        const cv::Rect box(s[0], s[1], s[2], s[3]);
        if (box.width < .48 * gray.cols || box.height < .50 * gray.rows ||
            s[cv::CC_STAT_AREA] > .24 * box.area() || box.x < reach || box.y < reach ||
            box.br().x + reach >= gray.cols || box.br().y + reach >= gray.rows)
            continue;
        const auto region = box + cv::Size(0, cvRound(.06 * box.height));
        const std::vector<cv::Point> polygon{
            region.tl(), {region.br().x, region.y}, region.br(), {region.x, region.br().y}};
        if (!outlineContainsText(polygon, observed.text, 1.))
            continue;
        Edges result;
        for (const std::string side : {"top", "bottom", "left", "right"}) {
            const bool vertical = isVerticalSide(side);
            const int axis = vertical ? 0 : 1;
            const int length = vertical ? box.height : box.width;
            const int span = vertical ? box.width : box.height;
            const bool low = side == "left" || side == "top";
            Points line;
            for (int j = 1; j < 160; ++j) {
                const int along = j * length / 160;
                const auto at = [&](int depth) {
                    const int x = low ? depth : span - 1 - depth;
                    return box.tl() + (vertical ? cv::Point(x, along) : cv::Point(along, x));
                };
                for (int d = 0; d < span * .095; ++d) {
                    if (!ink.at<uchar>(at(d)))
                        continue;
                    const int start = d;
                    while (d < span * .11 && ink.at<uchar>(at(d)))
                        ++d;
                    if (d - start < 2 || d - start >= reach)
                        continue;
                    const int dark = gray.at<uchar>(at((d + start) / 2));
                    if (gray.at<uchar>(at(start - reach / 2)) < dark + 32 ||
                        gray.at<uchar>(at(d + reach / 2)) < dark + 32)
                        continue;
                    line.emplace_back(at(start));
                    break;
                }
            }
            if (line.size() < 120)
                break;
            const auto fit = robustLine(line, axis);
            if (std::abs(fit.slope) > .15)
                break;
            Points clean;
            for (std::size_t k = 0; k < line.size(); ++k) {
                if (std::abs(fit.error[k]) >= .009 * span)
                    continue;
                const auto start = k > 5 ? k - 5 : 0;
                const auto end = std::min(k + 6, line.size());
                std::vector<double> local(fit.error.begin() + start, fit.error.begin() + end);
                if (std::abs(fit.error[k] - median(local)) < 2. + .0006 * span)
                    clean.push_back(line[k]);
            }
            if (clean.size() < 108 || range(pointCoordinates(clean, 1 - axis)) < .90 * length)
                break;
            result.emplace(side, std::move(clean));
        }
        if (result.size() == 4) {
            const auto dense = [&](std::size_t minimum) {
                return std::count_if(result.begin(), result.end(), [&](const auto &edge) {
                    return edge.second.size() >= minimum;
                });
            };
            if ((dense(120) == 4 || dense(144) == 3) && paperOutside(gray, result, true))
                return result;
        }
    }
    return {};
}

static bool supportedFrame(const Edges &frame, const DocumentObservations &observed) {
    const auto &top = frame.at("top"), &bottom = frame.at("bottom");
    const std::vector<cv::Point2f> polygon{top.front(), top.back(), bottom.back(), bottom.front()};
    if (!outlineContainsText(polygon, observed.text, 1.))
        return false;
    int sides = 0;
    for (const auto &[side, points] : frame) {
        const int axis = isVerticalSide(side) ? 0 : 1;
        const auto fit = robustLine(points, axis);
        const double length = range(pointCoordinates(points, 1 - axis));
        const double tolerance = .006 * length;
        for (const auto &rule : observed.rules) {
            if (rule.orientation != axis ||
                range(pointCoordinates(rule.points, 1 - axis)) < .20 * length)
                continue;
            const auto close = std::count_if(rule.points.begin(), rule.points.end(), [&](auto p) {
                const double x = coordinate(p, 1 - axis);
                return std::abs(coordinate(p, axis) -
                                (fit.intercept + (x - fit.center) * fit.slope)) < tolerance;
            });
            if (close >= .85 * rule.points.size()) {
                ++sides;
                break;
            }
        }
    }
    if (sides >= 3)
        return true;
    const auto &image = observed.analysis.image;
    const int reach = std::max(5, cvRound(.006 * std::min(image.cols, image.rows)));
    const cv::Rect bounds({}, image.size());
    for (const auto &[side, points] : frame) {
        const int sign = side == "top" || side == "left" ? 1 : -1;
        const auto step = isVerticalSide(side) ? cv::Point(sign, 0) : cv::Point(0, sign);
        int verified = 0;
        for (cv::Point p : points) {
            if (!bounds.contains(p - step * reach) || !bounds.contains(p + step * reach))
                continue;
            int paper =
                std::min(image.at<uchar>(p - step * reach), image.at<uchar>(p + step * reach));
            int dark = 0;
            for (int i = -1; i < reach / 2; ++i)
                dark += paper - image.at<uchar>(p + step * i) > 46;
            verified += dark >= 2;
        }
        if (verified < .72 * points.size())
            return false;
    }
    return true;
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
    if (fold_edges.empty() && observed.printed_edges.empty())
        excludeTiltedBlock(observed.analysis);
    text = analysis.rows;
    eraseIrregularShortRows(text);
    const auto stroke_contrast = detail::strokeContrast(analysis.image);
    detail::parallelTasks(4, [&](int task) {
        if (task == 0) {
            observed.rules = traceDocumentRules(analysis.image, analysis.mask, stroke_contrast);
            if (observed.printed_edges.empty() && fold_edges.empty() &&
                analysis.observed_boundary && observed.rules.size() >= 3) {
                auto frames = printedBorders(analysis.image, {}, .45, observed.border_ink);
                for (auto &frame : frames)
                    if (supportedFrame(frame, observed)) {
                        observed.printed_edges = frame;
                        observed.borders.push_back(std::move(frame));
                        break;
                    }
            }
            if (observed.printed_edges.empty() && fold_edges.empty() &&
                analysis.observed_boundary &&
                (physical_edges.size() < 3 || observed.rules.size() >= 4)) {
                auto frame = interruptedFrame(observed, stroke_contrast);
                if (!frame.empty()) {
                    observed.printed_edges = frame;
                    observed.borders.push_back(std::move(frame));
                }
            }
            if (observed.printed_edges.empty() && text.size() < 16)
                appendDottedFrame(analysis.image, observed.dotted_frame);
        } else if (task == 1) {
            observed.stems =
                documentStemGuides(analysis.image, analysis.mask, text, stroke_contrast);
        } else if (task == 2) {
            observed.ornaments =
                ornamentBoxGuides(analysis.image, analysis.mask, text, observed.border_ink);
        } else {
            observed.block_margins = textBlockMarginGuides(
                analysis.image, analysis.mask, analysis.contrast, &observed.aligned_blocks);
        }
    });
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
} // namespace detail

std::vector<std::vector<cv::Point2d>> detectTextRows(const cv::Mat &gray) {
    requireGray(gray);
    auto rows = analyzeDocumentText(gray).rows;
    eraseIrregularShortRows(rows);
    return rows;
}

std::vector<NonMusicLine> detectNonMusicLines(const cv::Mat &gray,
                                              const std::function<bool(cv::Point2d)> &in_music,
                                              bool include_rules) {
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
    if (include_rules)
        for (auto &rule : traceDocumentRules(analysis.image, analysis.mask,
                                             detail::strokeContrast(analysis.image)))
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
    std::size_t inside_count = 0, outside_count = 0;
    const double inside_median = byteQuantileUnderMask(gray, mask, .5, true, &inside_count);
    const double outside_median = byteQuantileUnderMask(gray, mask, .5, false, &outside_count);
    if (inside_count && outside_count && inside_median - outside_median < 40.)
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
    detail::gaussianBlur(values, smooth, {0, 0}, 12.);
    ink.coarse = smooth - values;
    detail::gaussianBlur(values, smooth, {0, 0}, 1.2);
    ink.fine = smooth - values;
    detail::gaussianBlur(values, smooth, {0, 0}, .8);
    high_frequency = values - smooth;
    const double noise = floatMadUnderMask(high_frequency, mask) / .6745;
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
    std::vector<std::size_t> rule_x(w, 0), rule_y(h, 0), detail_x(w, 0), detail_y(h, 0);
    std::size_t rule_count = 0, detail_count = 0;
    std::vector<float> sharpness_samples;
    for (int y = 0; y < h; ++y) {
        const auto *m = mask.ptr<uchar>(y);
        const auto *r = rules.ptr<uchar>(y);
        const auto *l = labels.ptr<int>(y);
        const auto *fine = ink.fine.ptr<float>(y);
        const auto *coarse = ink.coarse.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            if (m[x] && r[x]) {
                ++rule_x[x];
                ++rule_y[y];
                ++rule_count;
            }
            if (accepted[l[x]]) {
                ++detail_x[x];
                ++detail_y[y];
                ++detail_count;
                sharpness_samples.push_back(fine[x] / std::max(1.f, coarse[x]));
            }
        }
    }
    InkSpread spread;
    spread.rule_fraction = double(rule_count) / area;
    spread.rule_x_span = histogramCentralRange(rule_x, rule_count) / w;
    spread.rule_y_span = histogramCentralRange(rule_y, rule_count) / h;
    spread.detail_x_span = histogramCentralRange(detail_x, detail_count) / w;
    spread.detail_y_span = histogramCentralRange(detail_y, detail_count) / h;
    if (!sharpness_samples.empty()) {
        const std::size_t n = sharpness_samples.size(), half = n / 2;
        std::nth_element(sharpness_samples.begin(), sharpness_samples.begin() + half,
                         sharpness_samples.end());
        const double hi = sharpness_samples[half];
        if (n % 2 == 1)
            spread.sharpness = hi;
        else
            spread.sharpness = .5 * (*std::max_element(sharpness_samples.begin(),
                                                       sharpness_samples.begin() + half) +
                                     hi);
    }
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
