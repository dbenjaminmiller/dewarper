#include "statistics.hpp"
#include "connected_components.hpp"
#include "page_support.hpp"
#include "fold_material.hpp"
#include "dewarper/paper_detection.hpp"
#include "detection_spatial_index.hpp"
#include "gpu_analysis.hpp"
#include "paper_marks.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <iterator>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace dewarper {
namespace {
using Points = std::vector<cv::Point2d>;
using json = nlohmann::json;
using detail::filledPolygonMask;
using detail::grayscale;
using detail::nearestPixel;
using detail::roundedPolygon;
using detail::sampleContours;

constexpr std::array<const char *, 4> side_names{"left", "top", "right", "bottom"};

const char *sideName(int direction) { return direction > 0 ? "right" : "left"; }

bool finite(cv::Point2d p) { return std::isfinite(p.x) && std::isfinite(p.y); }
[[noreturn]] void fail(const std::string &reason) {
    throw PaperAreaNotFound("cannot reliably detect the physical target page: " + reason);
}
struct PaperSideNotFound : PaperAreaNotFound {
    PaperSideNotFound(const std::string &message, int side)
        : PaperAreaNotFound(message), side(side) {}
    int side;
};
} // namespace

namespace detail {
cv::Point nearestPixel(cv::Point2d p, cv::Size size) {
    return {std::clamp(cvRound(p.x), 0, size.width - 1),
            std::clamp(cvRound(p.y), 0, size.height - 1)};
}
std::vector<cv::Point> roundedPolygon(const Points &points) {
    std::vector<cv::Point> polygon;
    for (const auto &point : points)
        if (finite(point))
            polygon.emplace_back(cvRound(point.x), cvRound(point.y));
    return polygon;
}
cv::Mat filledPolygonMask(cv::Size size, const std::vector<cv::Point> &polygon) {
    cv::Mat mask(size, CV_8U, cv::Scalar(0));
    if (polygon.size() >= 3)
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{polygon}, 255);
    return mask;
}
} // namespace detail

namespace {
void clearRowBeyond(cv::Mat &mask, int row, int column, bool right_side) {
    if (right_side)
        mask.row(row).colRange(column, mask.cols).setTo(0);
    else
        mask.row(row).colRange(0, column).setTo(0);
}
} // namespace

namespace detail {
cv::Mat grayscale(const cv::Mat &image) {
    if (image.empty() || image.depth() != CV_8U || (image.channels() != 1 && image.channels() != 3))
        throw std::invalid_argument("paper detection requires an 8-bit gray or BGR image");
    cv::Mat gray;
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image;
    return gray;
}
} // namespace detail

namespace {
Points targetSeeds(const PageModel *model, cv::Size size) {
    Points points;
    if (!model)
        return points;
    const auto bounds = model->music_bounds;
    for (int y = 0; y < 17; ++y)
        for (int x = 0; x < 9; ++x) {
            const auto point =
                model->forward({bounds[0] + (bounds[2] - bounds[0]) * (.10 + .80 * x / 8.),
                                bounds[1] + (bounds[3] - bounds[1]) * (.05 + .90 * y / 16.)});
            if (finite(point) && point.x >= 0 && point.y >= 0 && point.x < size.width &&
                point.y < size.height)
                points.push_back(point);
        }
    if (points.size() < 30)
        fail("too little of the target reference area is visible");
    return points;
}
void keepSeedChroma(const cv::Mat &image, double sigma, const Points &seeds, cv::Mat &mask) {
    cv::Mat blurred_color, lab;
    detail::gaussianBlur(image, blurred_color, {0, 0}, sigma);
    cv::cvtColor(blurred_color, lab, cv::COLOR_BGR2Lab);
    std::vector<double> seed_a, seed_b, distances;
    for (auto p : seeds) {
        const auto color = lab.at<cv::Vec3b>(nearestPixel(p, lab.size()));
        seed_a.push_back(color[1]);
        seed_b.push_back(color[2]);
    }
    const double paper_a = detail::sortedInterpolatedQuantileOrZero(seed_a, .5),
                 paper_b = detail::sortedInterpolatedQuantileOrZero(seed_b, .5);
    for (std::size_t i = 0; i < seed_a.size(); ++i)
        distances.push_back(std::hypot(seed_a[i] - paper_a, seed_b[i] - paper_b));
    const double tolerance =
        std::max(10., detail::sortedInterpolatedQuantileOrZero(distances, .8) + 6.);
    for (int y = 0; y < lab.rows; ++y)
        for (int x = 0; x < lab.cols; ++x) {
            const auto color = lab.at<cv::Vec3b>(y, x);
            if (std::hypot(color[1] - paper_a, color[2] - paper_b) > tolerance)
                mask.at<uchar>(y, x) = 0;
        }
}
cv::Mat paperLight(cv::Size size, const Points &seeds, const std::vector<double> &tones) {
    const int n = static_cast<int>(seeds.size());
    if (n < 30)
        return {};
    const auto terms = [&](double x, double y) {
        x = 2. * x / size.width - 1.;
        y = 2. * y / size.height - 1.;
        return cv::Vec6d(1., x, y, x * x, x * y, y * y);
    };
    cv::Mat design(n, 6, CV_64F), response(n, 1, CV_64F), weights(n, 1, CV_64F, cv::Scalar(1.)),
        solution;
    for (int i = 0; i < n; ++i) {
        const auto row = terms(seeds[i].x, seeds[i].y);
        for (int j = 0; j < 6; ++j)
            design.at<double>(i, j) = row[j];
        response.at<double>(i) = tones[i];
    }
    for (int iteration = 0; iteration < 10; ++iteration) {
        cv::Mat a = design.clone(), b = response.clone();
        for (int i = 0; i < n; ++i) {
            a.row(i) *= weights.at<double>(i);
            b.at<double>(i) *= weights.at<double>(i);
        }
        cv::solve(a, b, solution, cv::DECOMP_SVD);
        const cv::Mat fitted = design * solution;
        std::vector<double> residuals;
        for (int i = 0; i < n; ++i)
            residuals.push_back(std::abs(response.at<double>(i) - fitted.at<double>(i)));
        const double scale =
            std::max(2., 1.4826 * detail::sortedInterpolatedQuantileOrZero(residuals, .5));
        for (int i = 0; i < n; ++i) {
            const double u = residuals[i] / (4.685 * scale);
            weights.at<double>(i) = u < 1. ? (1. - u * u) * (1. - u * u) : 0.;
        }
    }
    const cv::Mat fitted = design * solution;
    double dimmest = 0., brightest = 0.;
    cv::minMaxLoc(fitted, &dimmest, &brightest);
    if (dimmest < 1. || brightest < 1.2 * dimmest)
        return {};
    double left = size.width, top = size.height, right = 0., bottom = 0.;
    for (const auto &seed : seeds) {
        left = std::min(left, seed.x);
        top = std::min(top, seed.y);
        right = std::max(right, seed.x);
        bottom = std::max(bottom, seed.y);
    }
    const cv::Vec6d c(solution.ptr<double>());
    cv::Mat light(size, CV_32F);
    for (int y = 0; y < size.height; ++y) {
        auto *row = light.ptr<float>(y);
        for (int x = 0; x < size.width; ++x)
            row[x] = static_cast<float>(std::clamp(c.dot(terms(std::clamp<double>(x, left, right),
                                                               std::clamp<double>(y, top, bottom))),
                                                   dimmest, brightest));
    }
    return light;
}
double seedsOnOneSheet(const cv::Mat &brightness, double threshold, const Points &seeds) {
    cv::Mat paper, labels;
    cv::threshold(brightness, paper, threshold, 255, cv::THRESH_BINARY);
    cv::morphologyEx(paper, paper, cv::MORPH_CLOSE, cv::Mat::ones(3, 3, CV_8U));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(paper, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::drawContours(paper, contours, -1, 255, cv::FILLED);
    std::vector<int> votes(cv::connectedComponents(paper, labels, 8, CV_32S), 0);
    for (auto p : seeds)
        ++votes[labels.at<int>(nearestPixel(p, paper.size()))];
    votes[0] = 0;
    return *std::max_element(votes.begin(), votes.end()) /
           double(std::max<std::size_t>(1, seeds.size()));
}
cv::Mat inkKernel(cv::Size size) {
    const int width = std::max(3, cvRound(std::min(size.width, size.height) * .009)) | 1;
    return cv::Mat::ones(width, width, CV_8U);
}
cv::Mat foregroundMask(const cv::Mat &image, const cv::Mat &gray, const Points &seeds,
                       bool preserve_corners = false, bool luminance_of_colour = false) {
    cv::Mat smooth, mask;
    const double broad = std::max(1., std::min(gray.rows, gray.cols) * .002);
    const double sigma = preserve_corners ? .6 : broad;
    detail::gaussianBlur(gray, smooth, {0, 0}, sigma);
    double otsu = cv::threshold(smooth, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    if (!seeds.empty()) {
        cv::Mat without_ink;
        detail::morphologyEx(gray, without_ink, cv::MORPH_CLOSE, inkKernel(gray.size()));
        std::vector<double> seed_brightness, seed_tone;
        for (auto p : seeds) {
            seed_brightness.push_back(smooth.at<uchar>(nearestPixel(p, gray.size())));
            seed_tone.push_back(without_ink.at<uchar>(nearestPixel(p, gray.size())));
        }
        const double paper_brightness =
            detail::sortedInterpolatedQuantileOrZero(seed_brightness, .5);
        const double paper_tone = detail::sortedInterpolatedQuantileOrZero(seed_tone, .5);
        if (paper_tone <= otsu && !luminance_of_colour) {
            cv::inRange(smooth, std::max(1., paper_brightness - 55.),
                        std::min(255., paper_brightness + 35.), mask);
        } else if (const auto light = paperLight(gray.size(), seeds, seed_tone); !light.empty()) {
            const auto relit = [&](const cv::Mat &values) {
                cv::Mat lit;
                values.convertTo(lit, CV_32F);
                cv::divide(lit, light, lit, paper_tone);
                lit.convertTo(lit, CV_8U);
                return lit;
            };
            cv::Mat broad_smooth = smooth;
            if (sigma != broad)
                detail::gaussianBlur(gray, broad_smooth, {0, 0}, broad);
            const auto broad_lit = relit(broad_smooth);
            std::vector<double> lit_brightness;
            for (auto p : seeds)
                lit_brightness.push_back(broad_lit.at<uchar>(nearestPixel(p, gray.size())));
            const double lit_otsu =
                cv::threshold(broad_lit, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
            const double least = detail::sortedInterpolatedQuantileOrZero(lit_brightness, .5) - 55.,
                         parting = std::max(least, lit_otsu),
                         below_print = std::max(
                             least,
                             detail::sortedInterpolatedQuantileOrZero(lit_brightness, .05) - 20.);
            const double threshold =
                parting > below_print && seedsOnOneSheet(broad_lit, parting, seeds) <
                                             .99 * seedsOnOneSheet(broad_lit, below_print, seeds)
                    ? below_print
                    : parting;
            cv::Mat judged;
            cv::max(sigma == broad ? broad_lit : relit(smooth), smooth, judged);
            cv::threshold(judged, mask, threshold, 255, cv::THRESH_BINARY);
        } else {
            const double threshold = std::max(otsu, paper_brightness - 55.);
            cv::threshold(smooth, mask, threshold, 255, cv::THRESH_BINARY);
        }
        if (image.channels() == 3)
            keepSeedChroma(image, sigma, seeds, mask);
    }
    cv::Mat near_black, near_white, extreme;
    cv::compare(gray, 8, near_black, cv::CMP_LE);
    cv::compare(gray, 247, near_white, cv::CMP_GE);
    cv::bitwise_or(near_black, near_white, extreme);
    const bool scanned_bilevel = cv::countNonZero(extreme) > gray.total() * .92;
    const int closing =
        scanned_bilevel ? (std::max(3, cvRound(std::min(gray.rows, gray.cols) * .005)) | 1) : 3;
    detail::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::Mat::ones(closing, closing, CV_8U));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::drawContours(mask, contours, -1, 255, cv::FILLED);
    if (!preserve_corners) {
        int opening = std::max(3, cvRound(std::min(gray.rows, gray.cols) * .012)) | 1;
        detail::morphologyEx(mask, mask, cv::MORPH_OPEN,
                             cv::getStructuringElement(cv::MORPH_ELLIPSE, {opening, opening}));
    }
    return mask;
}
constexpr double kSubstantialPaper = .025;
cv::Mat selectComponent(const cv::Mat &mask, const Points &seeds, double seed_fraction = .72) {
    cv::Mat labels, stats, centroids;
    int count = cv::connectedComponentsWithStats(mask, labels, stats, centroids);
    std::vector<int> votes(count, 0);
    for (auto p : seeds)
        ++votes[labels.at<int>(nearestPixel(p, mask.size()))];
    int chosen = -1;
    double best_score = -1.;
    for (int i = 1; i < count; ++i) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < mask.total() * kSubstantialPaper)
            continue;
        double score = seeds.empty() ? double(area) : votes[i] + area / double(mask.total());
        if (score > best_score) {
            best_score = score;
            chosen = i;
        }
    }
    if (chosen < 0)
        fail("no substantial paper foreground component");
    const int on_paper = int(seeds.size()) - votes[0];
    if (!seeds.empty() && votes[chosen] < seeds.size() * seed_fraction &&
        (votes[chosen] < on_paper * seed_fraction || votes[chosen] < seeds.size() * .5))
        fail("paper segmentation does not contain the target reference area");
    cv::Mat selected = labels == chosen;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(selected, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::drawContours(selected, contours, -1, 255, cv::FILLED);
    return selected;
}
Points contourPoints(const cv::Mat &mask) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty())
        fail("foreground contour disappeared");
    auto largest =
        std::max_element(contours.begin(), contours.end(), [](const auto &a, const auto &b) {
            return cv::contourArea(a) < cv::contourArea(b);
        });
    std::vector<cv::Point> simplified;
    cv::approxPolyDP(*largest, simplified, .65, true);
    Points points;
    for (auto p : simplified)
        points.emplace_back(p);
    return points;
}
std::array<double, 4> extentWith(std::array<double, 4> extent, const Points &points) {
    for (const auto &p : points)
        if (finite(p)) {
            extent[0] = std::min(extent[0], p.x);
            extent[1] = std::min(extent[1], p.y);
            extent[2] = std::max(extent[2], p.x);
            extent[3] = std::max(extent[3], p.y);
        }
    return extent;
}
std::array<double, 4> flatExtent(const PageModel &model, const cv::Mat &mask) {
    return extentWith(model.music_bounds, model.inverse(contourPoints(mask)));
}
cv::Mat printedArea(const PageModel &model, cv::Size size) {
    return filledPolygonMask(
        size, roundedPolygon(model.forward(detail::perimeter(model.music_bounds, 32))));
}
bool addPrintedArea(cv::Mat &paper, const PageModel &model, const cv::Mat &gray,
                    const cv::Mat &within = {}) {
    if (model.diagnostics.value("mode", "") == "passthrough")
        return false;
    cv::Mat printed = printedArea(model, paper.size()), missing;
    if (!within.empty())
        cv::bitwise_and(printed, within, printed);
    if (model.diagnostics.value("reference_boundary", "") == "paper edges") {
        cv::Mat closed;
        detail::morphologyEx(gray, closed, cv::MORPH_CLOSE, inkKernel(gray.size()));
        std::vector<double> tones;
        for (int y = 0; y < paper.rows; y += 4)
            for (int x = 0; x < paper.cols; x += 4)
                if (paper.at<uchar>(y, x))
                    tones.push_back(closed.at<uchar>(y, x));
        cv::Mat light;
        cv::threshold(closed, light, .5 * detail::sortedInterpolatedQuantileOrZero(tones, .5), 255,
                      cv::THRESH_BINARY);
        cv::bitwise_and(printed, light, printed);
    }
    cv::bitwise_and(printed, ~paper, missing);
    const int printed_area = cv::countNonZero(printed), missing_area = cv::countNonZero(missing);
    if (printed_area == 0 || missing_area == 0 || missing_area >= .3 * printed_area)
        return false;
    cv::bitwise_or(paper, printed, paper);
    return true;
}
double polygonArea(const Points &points) {
    double area = 0.;
    for (std::size_t i = 0; i < points.size(); ++i) {
        auto a = points[i], b = points[(i + 1) % points.size()];
        area += a.x * b.y - a.y * b.x;
    }
    return std::abs(area) * .5;
}

struct BoundaryCurve {
    cv::Vec3d coefficients;
    double center = 0., scale = 1., inlier_fraction = 0., scatter = 0.;
    double at(double independent) const {
        double t = (independent - center) / scale;
        return coefficients[0] + coefficients[1] * t + coefficients[2] * t * t;
    }
};
BoundaryCurve fitBoundaryCurve(const Points &observations, double tolerance, int inward = 0) {
    if (observations.size() < 30)
        fail("too little visible physical boundary");
    const double running_min = observations.front().x, running_max = observations.back().x;
    BoundaryCurve result;
    result.center = (running_min + running_max) / 2.;
    result.scale = std::max(1e-6, (running_max - running_min) / 2.);
    std::vector<std::pair<int, int>> rays;
    for (int i = 0; i < int(observations.size());) {
        int j = i + 1;
        while (j < int(observations.size()) &&
               std::abs(observations[j].x - observations[i].x) < 1e-10)
            ++j;
        rays.emplace_back(i, j);
        i = j;
    }
    if (rays.size() < 3 || !(running_max > running_min))
        fail("too little visible physical boundary");
    cv::Mat design(observations.size(), 3, CV_64F), response(observations.size(), 1, CV_64F);
    for (int i = 0; i < int(observations.size()); ++i) {
        double t = (observations[i].x - result.center) / result.scale;
        design.at<double>(i, 0) = 1.;
        design.at<double>(i, 1) = t;
        design.at<double>(i, 2) = t * t;
        response.at<double>(i) = observations[i].y;
    }
    std::vector<int> best_inliers;
    double best_span = 0., best_error = 1e100;
    double coordinate_scale = 1.;
    for (const auto &p : observations)
        coordinate_scale = std::max(coordinate_scale, std::abs(p.y));
    constexpr double roundoff = 256. * std::numeric_limits<double>::epsilon();
    const double coordinate_quantum = coordinate_scale * roundoff;
    const double span_quantum =
        std::max({1., std::abs(running_min), std::abs(running_max)}) * roundoff;
    const double error_quantum = coordinate_quantum * rays.size();
    const auto bucket = [](double value, double quantum) {
        return std::floor(value / quantum + .5);
    };
    double best_span_key = -1., best_error_key = 0., best_inward_key = 0.;

    std::uint32_t random_state = 31937;
    auto random_index = [&]() {
        random_state = 1664525u * random_state + 1013904223u;
        return int(random_state % observations.size());
    };
    std::vector<int> inliers;
    inliers.reserve(rays.size());
    std::vector<double> positions;
    positions.reserve(rays.size());
    for (int trial = 0; trial < 900; ++trial) {
        std::array<int, 3> picked{random_index(), random_index(), random_index()};
        std::sort(picked.begin(), picked.end());
        if (observations[picked[1]].x - observations[picked[0]].x <
                (running_max - running_min) * .08 ||
            observations[picked[2]].x - observations[picked[1]].x <
                (running_max - running_min) * .08)
            continue;
        const double t0 = design.at<double>(picked[0], 1), t1 = design.at<double>(picked[1], 1),
                     t2 = design.at<double>(picked[2], 1);
        const double y0 = response.at<double>(picked[0]), y1 = response.at<double>(picked[1]),
                     y2 = response.at<double>(picked[2]);
        const double d01 = (y1 - y0) / (t1 - t0), d12 = (y2 - y1) / (t2 - t1);
        const double c2 = (d12 - d01) / (t2 - t0);
        const double c1 = d01 - c2 * (t0 + t1);
        const double c0 = y0 - t0 * (c1 + c2 * t0);
        if (!std::isfinite(c0) || !std::isfinite(c1) || !std::isfinite(c2))
            continue;
        inliers.clear();
        double error = 0.;
        for (auto ray : rays) {
            const double t = design.at<double>(ray.first, 1);
            const double predicted = c0 + t * (c1 + c2 * t);
            int nearest = -1;
            double distance = tolerance;
            for (int i = ray.first; i < ray.second; ++i) {
                double residual = std::abs(predicted - response.at<double>(i));
                if (residual < distance) {
                    distance = residual;
                    nearest = i;
                }
            }
            if (nearest >= 0) {
                inliers.push_back(nearest);
                error += distance;
            }
        }
        double span =
            inliers.empty() ? 0. : observations[inliers.back()].x - observations[inliers.front()].x;
        bool better = inliers.size() > best_inliers.size() ||
                      (inliers.size() == best_inliers.size() &&
                       (span > best_span || (span == best_span && error < best_error)));
        double span_key = 0., error_key = 0., inward_key = 0.;
        if (inward && !inliers.empty()) {
            span_key = bucket(span, span_quantum);
            error_key = bucket(error, error_quantum);
            positions.clear();
            for (const auto index : inliers)
                positions.push_back(observations[index].y);
            const std::size_t mid = (positions.size() - 1) / 2;
            std::nth_element(positions.begin(), positions.begin() + mid, positions.end());
            inward_key = bucket(inward * positions[mid], coordinate_quantum);
            better = inliers.size() > best_inliers.size() ||
                     (inliers.size() == best_inliers.size() &&
                      (span_key > best_span_key ||
                       (span_key == best_span_key &&
                        (error_key < best_error_key ||
                         (error_key == best_error_key && inward_key > best_inward_key)))));
        }
        if (better) {
            best_inliers = inliers;
            best_span = span;
            best_error = error;
            best_span_key = span_key;
            best_error_key = error_key;
            best_inward_key = inward_key;
        }
    }
    if (best_inliers.size() < 3 || best_inliers.size() < rays.size() * .60 ||
        best_span < (running_max - running_min) * .70)
        fail("the physical boundary is obscured or mixed with background objects");
    cv::Mat system(best_inliers.size(), 3, CV_64F), rhs(best_inliers.size(), 1, CV_64F), solution;
    for (int i = 0; i < int(best_inliers.size()); ++i) {
        design.row(best_inliers[i]).copyTo(system.row(i));
        rhs.at<double>(i) = response.at<double>(best_inliers[i]);
    }
    cv::solve(system, rhs, solution, cv::DECOMP_SVD);
    result.coefficients = {solution.at<double>(0), solution.at<double>(1), solution.at<double>(2)};
    std::vector<double> errors;
    for (auto i : best_inliers)
        errors.push_back(std::abs(result.at(observations[i].x) - observations[i].y));
    result.inlier_fraction = best_inliers.size() / double(rays.size());
    result.scatter = detail::sortedInterpolatedQuantileOrZero(errors, .9);
    return result;
}
Points clipToImage(Points polygon, cv::Size size) {
    for (int side = 0; side < 4; ++side) {
        int axis = side % 2;
        double edge = side < 2 ? 0. : (axis ? size.height - 1. : size.width - 1.);
        auto coordinate = [&](cv::Point2d p) { return axis ? p.y : p.x; };
        auto inside = [&](cv::Point2d p) {
            return side < 2 ? coordinate(p) >= edge : coordinate(p) <= edge;
        };
        Points clipped;
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            auto a = polygon[i], b = polygon[(i + 1) % polygon.size()];
            bool a_inside = inside(a), b_inside = inside(b);
            if (a_inside)
                clipped.push_back(a);
            if (a_inside != b_inside) {
                double t = (edge - coordinate(a)) / (coordinate(b) - coordinate(a));
                clipped.push_back(a + (b - a) * t);
            }
        }
        polygon = std::move(clipped);
        if (polygon.empty())
            break;
    }
    return polygon;
}

struct Binding {
    cv::Vec3d polynomial;
    double center_y = 0., normalizer = 1., uncertainty = 2., strength = 0.;
    int direction = 1;
    double x(double y) const {
        double t = (y - center_y) / normalizer;
        return polynomial[0] + polynomial[1] * t + polynomial[2] * t * t;
    }
};
json bindingDiagnostics(const Binding &binding, const char *trigger = nullptr) {
    json entry = {{"side", sideName(binding.direction)},
                  {"strength", binding.strength},
                  {"uncertainty_px", binding.uncertainty},
                  {"image_x_polynomial",
                   {binding.polynomial[0], binding.polynomial[1], binding.polynomial[2]}},
                  {"center_y", binding.center_y},
                  {"y_normalizer", binding.normalizer}};
    if (trigger)
        entry["trigger"] = trigger;
    return entry;
}
Binding bindingFromDiagnostics(const json &entry) {
    Binding binding;
    const auto polynomial = entry.at("image_x_polynomial").get<std::array<double, 3>>();
    binding.polynomial = {polynomial[0], polynomial[1], polynomial[2]};
    binding.center_y = entry.at("center_y").get<double>();
    binding.normalizer = entry.at("y_normalizer").get<double>();
    binding.direction = entry.at("side") == "right" ? 1 : -1;
    return binding;
}
std::optional<Binding> findBinding(const json &bindings, int direction) {
    for (const auto &entry : bindings)
        if (entry["side"] == sideName(direction))
            return bindingFromDiagnostics(entry);
    return std::nullopt;
}
bool hasBinding(const json &bindings, int direction) {
    return std::any_of(bindings.begin(), bindings.end(),
                       [&](const json &entry) { return entry["side"] == sideName(direction); });
}
void clearBeyondBinding(cv::Mat &mask, const Binding &binding) {
    for (int y = 0; y < mask.rows; ++y)
        clearRowBeyond(mask, y, std::clamp(cvRound(binding.x(y)), 0, mask.cols),
                       binding.direction > 0);
}
void recordBinding(const Binding &binding, const char *trigger, json &bindings,
                   double &uncertainty) {
    uncertainty = std::max(uncertainty, binding.uncertainty);
    bindings.push_back(bindingDiagnostics(binding, trigger));
}
cv::Vec3d fitRobustQuadratic(const Points &points, double center_y, double normalizer,
                             std::vector<double> &errors, bool straight = false) {
    const int rows = static_cast<int>(points.size());
    cv::Mat design(rows, 3, CV_64F), response(rows, 1, CV_64F),
        weights(rows, 1, CV_64F, cv::Scalar(1.)), solution;
    for (int y = 0; y < rows; ++y) {
        double t = (points[y].y - center_y) / normalizer;
        design.at<double>(y, 0) = 1.;
        design.at<double>(y, 1) = t;
        design.at<double>(y, 2) = straight ? 0. : t * t;
        response.at<double>(y) = points[y].x;
    }
    errors.assign(rows, 0.);
    for (int iteration = 0; iteration < 7; ++iteration) {
        cv::Mat a = design.clone(), b = response.clone();
        for (int y = 0; y < rows; ++y) {
            a.row(y) *= weights.at<double>(y);
            b.at<double>(y) *= weights.at<double>(y);
        }
        cv::solve(a, b, solution, cv::DECOMP_SVD);
        for (int y = 0; y < rows; ++y) {
            double fitted = 0.;
            for (int x = 0; x < 3; ++x)
                fitted += design.at<double>(y, x) * solution.at<double>(x);
            errors[y] = std::abs(fitted - response.at<double>(y));
        }
        double sigma = std::max(1., detail::sortedInterpolatedQuantileOrZero(errors, .5) * 1.4826);
        for (int y = 0; y < rows; ++y)
            weights.at<double>(y) = std::min(1., 2 * sigma / std::max(errors[y], 1e-6));
    }
    return {solution.at<double>(0), solution.at<double>(1), solution.at<double>(2)};
}

struct SideSearch {
    static constexpr int runs = 101, samples = 401;
    bool vertical = false;
    bool lower = false;
    double run_low = 0., run_high = 0., run_span = 0.;
    double span = 0.;
    double edge = 0.;
    double ray_begin = 0., ray_end = 0.;
    double across(int sample) const {
        return ray_begin + (ray_end - ray_begin) * sample / (samples - 1.);
    }
    cv::Point2d flat(double running, double offset) const {
        return vertical ? cv::Point2d(offset, running) : cv::Point2d(running, offset);
    }
};
SideSearch sideSearch(int side, const std::array<double, 4> &bounds,
                      const std::array<double, 4> &extent) {
    SideSearch search;
    const double width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
    search.vertical = side == 0 || side == 2;
    search.lower = side < 2;
    search.run_low = search.vertical ? bounds[1] : bounds[0];
    search.run_high = search.vertical ? bounds[3] : bounds[2];
    search.run_span = search.run_high - search.run_low;
    search.span = search.vertical ? width : height;
    search.edge = bounds[side];
    const double span = search.span, edge = search.edge;
    search.ray_begin =
        search.lower ? std::min(edge - span * .70, extent[side] - span * .03) : edge - span * .05;
    search.ray_end =
        search.lower ? edge + span * .05 : std::max(edge + span * .70, extent[side] + span * .03);
    return search;
}

constexpr int edge_score_radius = 4;
double edgeScore(const cv::Mat &raster, const cv::Mat &color_raster, int r, int k, bool lower) {
    constexpr int radius = edge_score_radius;
    double left = 0., right = 0.;
    for (int d = 1; d <= radius; ++d) {
        left += raster.at<uchar>(r, k - d);
        right += raster.at<uchar>(r, k + d);
    }
    left /= radius;
    right /= radius;
    double step = lower ? right - left : left - right;
    double ridge = .5 * (left + right) - raster.at<uchar>(r, k);
    double score = std::max(step, ridge * 1.5);
    if (!color_raster.empty()) {
        cv::Vec2d before(0., 0.), after(0., 0.);
        for (int d = 1; d <= radius; ++d) {
            const auto preceding = color_raster.at<cv::Vec3b>(r, k - d);
            const auto following = color_raster.at<cv::Vec3b>(r, k + d);
            before += cv::Vec2d(preceding[1], preceding[2]);
            after += cv::Vec2d(following[1], following[2]);
        }
        score = std::max(score, 3. * cv::norm(after - before) / radius);
    }
    return score;
}
std::vector<int> separatedPeaks(std::vector<std::pair<double, int>> peaks,
                                std::size_t limit = std::numeric_limits<std::size_t>::max()) {
    std::sort(peaks.rbegin(), peaks.rend());
    std::vector<int> selected;
    for (const auto &peak : peaks) {
        if (std::any_of(selected.begin(), selected.end(),
                        [&](int k) { return std::abs(k - peak.second) < 8; }))
            continue;
        selected.push_back(peak.second);
        if (selected.size() == limit)
            break;
    }
    return selected;
}

struct SideObservations {
    Points mask_edges;
    Points candidates;
    Points image_edges;
    int masked_rays = 0, open_rays = 0;
};
SideObservations observeSide(const SideSearch &search, const PageModel &model, const cv::Mat &mask,
                             const cv::Mat &smooth_gray, const cv::Mat &chroma,
                             bool paper_reference) {
    constexpr int runs = SideSearch::runs, samples = SideSearch::samples;
    const bool vertical = search.vertical, lower = search.lower;
    Points material;
    material.reserve(runs * samples);
    for (int r = 0; r < runs; ++r) {
        const double t = search.run_low + search.run_span * (.025 + .95 * r / (runs - 1.));
        for (int s = 0; s < samples; ++s)
            material.push_back(search.flat(t, search.across(s)));
    }
    const auto image = model.forward(material);
    cv::Mat mapx(runs, samples, CV_32F), mapy(runs, samples, CV_32F), raster;
    for (int i = 0; i < runs * samples; ++i) {
        mapx.at<float>(i / samples, i % samples) = image[i].x;
        mapy.at<float>(i / samples, i % samples) = image[i].y;
    }
    cv::remap(smooth_gray, raster, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::Mat color_raster;
    if (!chroma.empty())
        cv::remap(chroma, color_raster, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    SideObservations result;
    for (int r = 0; r < runs; ++r) {
        int first = -1, last = -1;
        for (int s = 0; s < samples; ++s) {
            auto p = image[r * samples + s];
            if (!finite(p) || p.x < 0 || p.y < 0 || p.x > mask.cols - 1 || p.y > mask.rows - 1)
                continue;
            if (mask.at<uchar>(cvRound(p.y), cvRound(p.x))) {
                if (first < 0)
                    first = s;
                last = s;
            }
        }
        const int chosen = lower ? first : last;
        const double running = vertical ? material[r * samples].y : material[r * samples].x;
        if (chosen > 0 && chosen < samples - 1) {
            double q = search.across(chosen);
            result.mask_edges.emplace_back(running, q);
            result.candidates.emplace_back(running, q);
        }
        if (chosen >= 0) {
            const int beyond = lower ? chosen - 1 : chosen + 1;
            bool open = beyond < 0 || beyond >= samples;
            for (int s : {chosen, beyond}) {
                if (open)
                    break;
                const auto p = image[r * samples + s];
                open =
                    !finite(p) || p.x < 3 || p.y < 3 || p.x > mask.cols - 4 || p.y > mask.rows - 4;
            }
            ++result.masked_rays;
            result.open_rays += open;
        }
        std::vector<std::pair<double, int>> peaks;
        constexpr int radius = edge_score_radius;
        for (int k = radius; k < samples - radius; ++k) {
            auto p = image[r * samples + k];
            double q = search.across(k);
            if (!finite(p) || p.x < 2 || p.y < 2 || p.x > smooth_gray.cols - 3 ||
                p.y > smooth_gray.rows - 3 ||
                (lower ? search.edge - q : q - search.edge) <
                    search.span * (paper_reference ? -.05 : .015))
                continue;
            const double score = edgeScore(raster, color_raster, r, k, lower);
            if (score >= 14.)
                peaks.emplace_back(score, k);
        }
        for (const int k : separatedPeaks(std::move(peaks), 4)) {
            result.candidates.emplace_back(running, search.across(k));
            result.image_edges.emplace_back(running, search.across(k));
        }
    }
    return result;
}

json measureSilhouetteSides(const cv::Mat &gray, const cv::Mat &mask, const PageModel &model,
                            const FitCheckpoint &checkpoint = {}) {
    const auto bounds = model.music_bounds;
    const auto extent = flatExtent(model, mask);
    json result = json::object();
    constexpr int reach = 8, samples = 2 * reach + 1;
    for (int side = 0; side < 4; ++side) {
        if (checkpoint)
            checkpoint();
        const auto search = sideSearch(side, bounds, extent);
        if (!std::isfinite(search.span) || search.span <= 0 || !std::isfinite(search.run_span) ||
            search.run_span <= 0)
            continue;
        const auto observations = observeSide(search, model, mask, gray, {}, true);
        const auto &edges = observations.mask_edges;
        if (edges.empty())
            continue;
        std::vector<double> inside, outside;
        for (auto edge : edges) {
            inside.push_back(edge.y);
            outside.push_back(edge.y + (search.lower ? -1. : 1.) *
                                           (search.ray_end - search.ray_begin) /
                                           (SideSearch::samples - 1.));
        }
        for (int iteration = 0; iteration < 8; ++iteration) {
            if (checkpoint)
                checkpoint();
            Points middle;
            for (std::size_t row = 0; row < edges.size(); ++row)
                middle.push_back(search.flat(edges[row].x, (inside[row] + outside[row]) * .5));
            const auto source = model.forward(middle);
            for (std::size_t row = 0; row < edges.size(); ++row) {
                const auto point = source[row];
                const bool seen = finite(point) && point.x >= 0 && point.y >= 0 &&
                                  point.x <= mask.cols - 1 && point.y <= mask.rows - 1 &&
                                  mask.at<uchar>(cvRound(point.y), cvRound(point.x));
                (seen ? inside[row] : outside[row]) = (inside[row] + outside[row]) * .5;
            }
        }
        Points flat;
        flat.reserve(2 * edges.size());
        for (std::size_t row = 0; row < edges.size(); ++row) {
            const double across = (inside[row] + outside[row]) * .5;
            flat.push_back(search.flat(edges[row].x, across));
            flat.push_back(
                search.flat(edges[row].x, across + (search.lower ? 1. : -1.) * search.span * .001));
        }
        const auto source = model.forward(flat);
        cv::Mat mapx(int(edges.size()), samples, CV_32F), mapy(mapx.size(), CV_32F);
        std::vector<bool> observable(edges.size());
        for (std::size_t row = 0; row < edges.size(); ++row) {
            if (row % 64 == 0 && checkpoint)
                checkpoint();
            const auto edge = source[2 * row], delta = source[2 * row + 1] - edge;
            const double length = cv::norm(delta);
            observable[row] = finite(edge) && finite(delta) && length > 0;
            const cv::Point2d direction = observable[row] ? delta / length : cv::Point2d();
            for (int k = 0; k < samples; ++k) {
                const auto point =
                    observable[row] ? edge + direction * (k - reach) : cv::Point2d(-1., -1.);
                observable[row] = observable[row] && point.x >= 0 && point.y >= 0 &&
                                  point.x <= gray.cols - 1 && point.y <= gray.rows - 1;
                mapx.at<float>(int(row), k) = float(point.x);
                mapy.at<float>(int(row), k) = float(point.y);
            }
        }
        cv::Mat profiles, membership;
        cv::remap(gray, profiles, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        cv::remap(mask, membership, mapx, mapy, cv::INTER_NEAREST, cv::BORDER_CONSTANT);
        int valid = 0, supported = 0, run = 0, longest = 0;
        double previous = -std::numeric_limits<double>::infinity();
        const double ray_step = search.run_span * .95 / (SideSearch::runs - 1.);
        std::vector<double> contrast;
        for (std::size_t row = 0; row < edges.size(); ++row) {
            if (row % 64 == 0 && checkpoint)
                checkpoint();
            bool confirmed = false;
            if (observable[row]) {
                int crossing = -1;
                for (int k = 4; k < samples - 4; ++k)
                    if (!membership.at<uchar>(int(row), k - 1) &&
                        membership.at<uchar>(int(row), k) &&
                        (crossing < 0 || std::abs(k - reach) < std::abs(crossing - reach)))
                        crossing = k;
                if (crossing >= 0) {
                    double inner = 0., outer = 0.;
                    bool clean = true;
                    for (int k = 2; k <= 4; ++k) {
                        clean = clean && membership.at<uchar>(int(row), crossing + k) &&
                                !membership.at<uchar>(int(row), crossing - k);
                        inner += profiles.at<uchar>(int(row), crossing + k);
                        outer += profiles.at<uchar>(int(row), crossing - k);
                    }
                    if (clean) {
                        ++valid;
                        const double step = (inner - outer) / std::max(60., inner);
                        contrast.push_back(step);
                        confirmed = inner - outer >= 3 * 14. && step >= .05;
                    }
                }
            }
            if (confirmed) {
                ++supported;
                run = edges[row].x - previous <= 1.5 * ray_step ? run + 1 : 1;
                longest = std::max(longest, run);
                previous = edges[row].x;
            } else {
                run = 0;
                previous = -std::numeric_limits<double>::infinity();
            }
        }
        result[side_names[side]] = {
            {"method", "local outward material step at observed silhouette"},
            {"observations", valid},
            {"supported_observations", supported},
            {"support_fraction", double(supported) / SideSearch::runs},
            {"longest_supported_run", longest},
            {"relative_luminance_step",
             contrast.empty() ? 0. : detail::clampedRankQuantileOrNaN(contrast, .5)},
            {"minimum_luminance_step", 14.}};
    }
    return result;
}

std::optional<BoundaryCurve> nearestPersistentEdge(const SideSearch &search, const PageModel &model,
                                                   const cv::Mat &gray, const cv::Mat &chroma,
                                                   double tolerance, const BoundaryCurve &outer,
                                                   bool material_beyond, double reach,
                                                   double nearer_by, Points *seen = nullptr) {
    constexpr int runs = SideSearch::runs, radius = 5;
    const double outward = search.lower ? -1. : 1.;
    const double start = search.edge + outward * search.span * .015;
    const cv::Rect frame(2, 2, gray.cols - 4, gray.rows - 4);
    struct Ray {
        double t = 0., step = 0.;
        cv::Mat profile;
        std::vector<int> edges;
        std::vector<double> strengths;
    };
    std::vector<Ray> rays;
    Points candidates;
    for (int r = 0; r < runs; ++r) {
        const double t = search.run_low + search.run_span * (.025 + .95 * r / (runs - 1.));
        const double end = outer.at(t) + outward * reach;
        const auto first = model.forward(search.flat(t, start)),
                   last = model.forward(search.flat(t, end));
        if ((end - start) * outward < search.span * .02 || !finite(first) || !finite(last))
            continue;
        const int count = std::clamp(cvCeil(cv::norm(last - first)), 16, 4000);
        Points ray(count);
        for (int k = 0; k < count; ++k)
            ray[k] = search.flat(t, start + (end - start) * k / (count - 1.));
        const auto image = model.forward(ray);
        int n = 0;
        while (n < count && finite(image[n]) &&
               frame.contains(cv::Point(cvFloor(image[n].x), cvFloor(image[n].y))))
            ++n;
        if (n <= 2 * radius)
            continue;
        cv::Mat mapx(1, n, CV_32F), mapy(1, n, CV_32F), value, color;
        for (int k = 0; k < n; ++k) {
            mapx.at<float>(k) = image[k].x;
            mapy.at<float>(k) = image[k].y;
        }
        cv::remap(gray, value, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        if (!chroma.empty())
            cv::remap(chroma, color, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        std::vector<double> score(n, 0.);
        for (int k = radius; k < n - radius; ++k) {
            double inner = 0., beyond = 0.;
            cv::Vec2d inner_color(0., 0.), beyond_color(0., 0.);
            for (int d = 1; d <= radius; ++d) {
                inner += value.at<uchar>(k - d);
                beyond += value.at<uchar>(k + d);
                if (!color.empty()) {
                    const auto a = color.at<cv::Vec3b>(k - d), b = color.at<cv::Vec3b>(k + d);
                    inner_color += cv::Vec2d(a[1], a[2]);
                    beyond_color += cv::Vec2d(b[1], b[2]);
                }
            }
            inner /= radius;
            beyond /= radius;
            score[k] = std::max(inner - beyond, 1.5 * (.5 * (inner + beyond) - value.at<uchar>(k)));
            if (!color.empty())
                score[k] = std::max(score[k], 3. * cv::norm(beyond_color - inner_color) / radius);
        }
        std::vector<std::pair<double, int>> peaks;
        for (int k = radius; k < n - radius; ++k)
            if (score[k] >= 14. && score[k] >= score[k - 1] && score[k] >= score[k + 1])
                peaks.emplace_back(score[k], k);
        auto selected = separatedPeaks(std::move(peaks));
        std::sort(selected.begin(), selected.end());
        Ray ray_edges{t, (end - start) / (count - 1.), value, selected, {}};
        for (int k : selected) {
            ray_edges.strengths.push_back(score[k]);
            candidates.emplace_back(t, start + ray_edges.step * k);
        }
        rays.push_back(std::move(ray_edges));
    }
    const double margin = search.span * .03;
    auto sheetEdge = [&](const Ray &ray, std::size_t edge) {
        const int at = ray.edges[edge], band = cvRound(std::abs(margin / ray.step)), gap = 8,
                  n = ray.profile.cols;
        if (band <= 2 * gap || at - band < 0 || at + band / 2 > n)
            return false;
        const double faint = std::max(30., .5 * ray.strengths[edge]);
        bool blank_inside = true, blank_beyond = true;
        for (std::size_t i = 0; i < ray.edges.size(); ++i) {
            const int k = ray.edges[i];
            if (ray.strengths[i] < faint)
                continue;
            blank_inside = blank_inside && !(k < at - gap && k > at - band);
            blank_beyond = blank_beyond && !(k > at + gap && k < at + band);
        }
        if (!blank_inside)
            return false;
        if (blank_beyond && !material_beyond)
            return true;
        std::vector<double> inside;
        for (int k = at - band; k < at - gap; ++k)
            inside.push_back(ray.profile.at<uchar>(k));
        double material = 255.;
        for (int k = at + gap; k + gap <= std::min(n, at + band); ++k) {
            double lightest = 0.;
            for (int d = 0; d < gap; ++d)
                lightest = std::max(lightest, double(ray.profile.at<uchar>(k + d)));
            material = std::min(material, lightest);
        }
        return material < detail::sortedInterpolatedQuantileOrZero(inside, .5) - 25.;
    };
    auto paperEnd = [&](const Ray &ray, int at) {
        constexpr int gap = 8;
        const int band = cvRound(std::abs(margin / ray.step)), from = std::max(0, at - 2 * gap);
        std::vector<double> inside, grain;
        for (int k = std::max(0, at - band); k < from; ++k)
            inside.push_back(ray.profile.at<uchar>(k));
        if (inside.size() < 4)
            return double(at);
        const double paper = detail::sortedInterpolatedQuantileOrZero(inside, .5);
        for (const double value : inside)
            grain.push_back(std::abs(value - paper));
        const double darker =
            std::max(12., 4. * 1.4826 * detail::sortedInterpolatedQuantileOrZero(grain, .5));
        for (int k = from; k <= at; ++k)
            if (ray.profile.at<uchar>(k) < paper - darker)
                return k - .5;
        return double(at);
    };
    std::optional<BoundaryCurve> nearest;
    const double middle = (search.run_low + search.run_high) / 2.;
    for (int attempt = 0; attempt < 8 && candidates.size() >= 30; ++attempt) {
        BoundaryCurve curve;
        try {
            curve = fitBoundaryCurve(candidates, tolerance);
        } catch (const PaperAreaNotFound &) {
            break;
        }
        Points remaining;
        for (const auto &p : candidates)
            if (std::abs(curve.at(p.x) - p.y) >= tolerance)
                remaining.push_back(p);
        candidates = std::move(remaining);
        int supported = 0, sheet = 0;
        cv::Mat design(0, 2, CV_64F), response(0, 1, CV_64F);
        Points on_edge;
        for (const auto &ray : rays) {
            std::optional<std::size_t> on_curve, innermost;
            double distance = tolerance;
            for (std::size_t i = 0; i < ray.edges.size(); ++i) {
                const double off = std::abs(curve.at(ray.t) - start - ray.step * ray.edges[i]);
                if (off < tolerance && !innermost)
                    innermost = i;
                if (off < distance) {
                    distance = off;
                    on_curve = i;
                }
            }
            if (on_curve) {
                ++supported;
                sheet += sheetEdge(ray, *on_curve);
                design.push_back(cv::Mat(cv::Matx12d(1., (ray.t - curve.center) / curve.scale)));
                response.push_back(start + ray.step * ray.edges[*on_curve]);
                const double across = start + ray.step * paperEnd(ray, ray.edges[*innermost]);
                on_edge.push_back(search.flat(ray.t, across));
            }
        }
        if (supported < runs * .6 || sheet < supported * .6)
            continue;
        cv::Mat line;
        cv::solve(design, response, line, cv::DECOMP_SVD);
        curve.coefficients = {line.at<double>(0), line.at<double>(1), 0.};
        const double distance = (curve.at(middle) - start) * outward;
        if (distance < (outer.at(middle) - start) * outward - nearer_by &&
            (!nearest || distance < (nearest->at(middle) - start) * outward)) {
            nearest = curve;
            if (seen)
                *seen = std::move(on_edge);
        }
    }
    return nearest;
}

struct PaperBoundaryRefinement {
    Points outline;
    json diagnostics;
    std::vector<Points> shaded_strips;
};

std::vector<Points> observedShadowStrips(const SideSearch &search,
                                         const SideObservations &observations,
                                         const BoundaryCurve &curve, double tolerance) {
    std::vector<Points> strips;
    std::optional<std::array<cv::Point2d, 2>> previous;
    double previous_run = 0;
    const double run_step = search.run_span * .95 / (SideSearch::runs - 1.);
    for (const auto &mask : observations.mask_edges) {
        std::optional<double> measured;
        double error = tolerance;
        for (const auto &edge : observations.image_edges) {
            if (edge.x != mask.x)
                continue;
            const double residual = std::abs(edge.y - curve.at(edge.x));
            if (residual < error) {
                error = residual;
                measured = edge.y;
            }
        }
        if (!measured) {
            previous.reset();
            continue;
        }
        const double boundary = search.lower ? std::max(*measured, curve.at(mask.x))
                                             : std::min(*measured, curve.at(mask.x));
        const double inside =
            search.lower ? std::max(mask.y, boundary) : std::min(mask.y, boundary);
        const std::array<cv::Point2d, 2> current{search.flat(mask.x, boundary),
                                                 search.flat(mask.x, inside)};
        if (previous && mask.x - previous_run <= 1.5 * run_step)
            strips.push_back({(*previous)[0], current[0], current[1], (*previous)[1]});
        previous = current;
        previous_run = mask.x;
    }
    return strips;
}

std::vector<Points> corroboratedShadowStrips(const Points &strip, const PageModel &model,
                                             const cv::Mat &gray, const FitCheckpoint &checkpoint) {
    struct Ray {
        cv::Point2d edge, inside;
    };
    const auto project = [&](double t) {
        return Ray{model.forward(strip[0] + (strip[1] - strip[0]) * t),
                   model.forward(strip[3] + (strip[2] - strip[3]) * t)};
    };
    const auto valid = [&](const Ray &ray) {
        return finite(ray.edge) && finite(ray.inside) && ray.edge.x >= 0 && ray.edge.y >= 0 &&
               ray.edge.x <= gray.cols - 1 && ray.edge.y <= gray.rows - 1 && ray.inside.x >= 0 &&
               ray.inside.y >= 0 && ray.inside.x <= gray.cols - 1 && ray.inside.y <= gray.rows - 1;
    };
    std::vector<Ray> rays;
    const auto first = project(0.), last = project(1.);
    if (!valid(first) || !valid(last))
        return {};
    rays.push_back(first);
    const auto subdivide = [&](auto &&self, double begin, const Ray &a, double end, const Ray &b,
                               int depth) -> bool {
        if (checkpoint)
            checkpoint();
        if (rays.size() + 2 > 8192 || depth > 16)
            return false;
        const double middle = (begin + end) * .5;
        const auto m = project(middle);
        if (!valid(m))
            return false;
        const double spacing =
            std::max({cv::norm(a.edge - m.edge), cv::norm(m.edge - b.edge),
                      cv::norm(a.inside - m.inside), cv::norm(m.inside - b.inside)});
        if (spacing <= .5) {
            rays.push_back(m);
            rays.push_back(b);
            return true;
        }
        return self(self, begin, a, middle, m, depth + 1) &&
               self(self, middle, m, end, b, depth + 1);
    };
    if (!subdivide(subdivide, 0., first, 1., last, 0))
        return {};

    constexpr int radius = edge_score_radius, reach = radius + 2, samples = 2 * reach + 1;
    cv::Mat mapx(int(rays.size()), samples, CV_32F), mapy(mapx.size(), CV_32F);
    std::vector<bool> observable(rays.size());
    for (std::size_t i = 0; i < rays.size(); ++i) {
        if (i % 64 == 0 && checkpoint)
            checkpoint();
        const auto &ray = rays[i];
        const auto inward = ray.inside - ray.edge;
        const double width = cv::norm(inward);
        const cv::Point2d direction = width > 0 ? inward / width : cv::Point2d();
        observable[i] = width >= 1.;
        for (int k = 0; k < samples; ++k) {
            const auto point = ray.edge + direction * (k - reach);
            observable[i] = observable[i] && point.x >= 0 && point.y >= 0 &&
                            point.x <= gray.cols - 1 && point.y <= gray.rows - 1;
            mapx.at<float>(int(i), k) = float(point.x);
            mapy.at<float>(int(i), k) = float(point.y);
        }
    }
    cv::Mat profiles;
    cv::remap(gray, profiles, mapx, mapy, cv::INTER_NEAREST, cv::BORDER_CONSTANT);
    std::vector<Points> result;
    Points outer, inner;
    const auto finish = [&] {
        if (outer.size() >= 2) {
            outer.insert(outer.end(), inner.rbegin(), inner.rend());
            result.push_back(std::move(outer));
        }
        outer.clear();
        inner.clear();
    };
    for (std::size_t i = 0; i < rays.size(); ++i) {
        if (i % 64 == 0 && checkpoint)
            checkpoint();
        bool supported = false;
        if (observable[i])
            for (int k = reach - 2; k <= reach + 2; ++k)
                supported = supported || edgeScore(profiles, {}, int(i), k, true) >= 14.;
        if (supported) {
            outer.push_back(rays[i].edge);
            inner.push_back(rays[i].inside);
        } else {
            finish();
        }
    }
    finish();
    return result;
}

template <typename Function>
double newtonRoot(const Function &f, double x, double step, double reach, double precision) {
    for (int iteration = 0; iteration < 20; ++iteration) {
        const double value = f(x), slope = (f(x + step) - f(x - step)) / (2. * step);
        if (!std::isfinite(value) || !std::isfinite(slope) || std::abs(slope) < 1e-9)
            break;
        const double delta = std::clamp(value / slope, -reach, reach);
        x -= delta;
        if (std::abs(delta) < precision)
            break;
    }
    return x;
}

std::optional<BoundaryCurve> photographedEdge(const SideSearch &search, const PageModel &model,
                                              const Points &edges, double tolerance) {
    Points image;
    for (const auto &edge : edges) {
        const auto p = model.forward(search.flat(edge.x, edge.y));
        if (!finite(p))
            return std::nullopt;
        image.push_back(search.vertical ? cv::Point2d(p.y, p.x) : p);
    }
    std::sort(image.begin(), image.end(), [](cv::Point2d a, cv::Point2d b) { return a.x < b.x; });
    try {
        auto curve = fitBoundaryCurve(image, tolerance * model.pixel_scale);
        if (curve.inlier_fraction >= .9)
            return curve;
    } catch (const PaperAreaNotFound &) {
    }
    return std::nullopt;
}

PaperBoundaryRefinement refinePaperBoundary(const cv::Mat &mask, const cv::Mat &input,
                                            const PageModel &model, json &source_edges,
                                            double &uncertainty, const FitCheckpoint &checkpoint) {
    const auto gray = grayscale(input);
    cv::Mat smooth_gray;
    cv::GaussianBlur(gray, smooth_gray, {0, 0}, 1.);
    cv::Mat chroma;
    if (input.channels() == 3) {
        cv::Mat smooth;
        cv::GaussianBlur(input, smooth, {0, 0}, 1.);
        cv::cvtColor(smooth, chroma, cv::COLOR_BGR2Lab);
    }
    const auto bounds = model.music_bounds;
    const bool paper_reference = model.diagnostics.value("reference_boundary", "") == "paper edges";
    int bound_side = -1;
    for (const auto &edge : source_edges)
        if (!edge.contains("trigger"))
            bound_side = edge["side"] == "right" ? 2 : 0;
    const bool bound_leaf = bound_side >= 0;
    const auto extent = flatExtent(model, mask);
    std::array<BoundaryCurve, 4> curves;
    std::array<std::optional<BoundaryCurve>, 4> photographed;
    std::vector<Points> shaded_strips;
    json detail = json::object();
    for (int side = 0; side < 4; ++side) {
        if (checkpoint)
            checkpoint();
        const auto search = sideSearch(side, bounds, extent);
        const auto observations =
            observeSide(search, model, mask, smooth_gray, chroma, paper_reference);
        const double span = search.span, edge = search.edge;
        const double tolerance =
            std::max(span * .004, std::max(2., std::min(mask.rows, mask.cols) * .002) /
                                      std::max(1., model.pixel_scale) * 1.25);
        bool gradient = false;
        try {
            curves[side] = fitBoundaryCurve(observations.mask_edges, tolerance);
        } catch (const PaperAreaNotFound &) {
            try {
                curves[side] =
                    fitBoundaryCurve(observations.candidates, tolerance, search.lower ? 1 : -1);
                gradient = true;
            } catch (const PaperAreaNotFound &error) {
                throw PaperSideNotFound(
                    std::string(error.what()) + " (" + side_names[side] + " edge)", side);
            }
        }
        const bool open =
            observations.masked_rays > 0 && 2 * observations.open_rays >= observations.masked_rays;
        bool nearer_edge = false;
        if ((open || bound_leaf) && !(bound_leaf && side == bound_side))
            if (const auto nearer = nearestPersistentEdge(search, model, gray, chroma, tolerance,
                                                          curves[side], !open, 0., span * .01)) {
                curves[side] = *nearer;
                nearer_edge = true;
            }
        const auto pastMask = [&](BoundaryCurve curve) {
            const double outward = search.lower ? -1. : 1.;
            double beyond = 0.;
            for (const auto &p : observations.mask_edges)
                beyond = std::max(beyond, (p.y - curve.at(p.x)) * outward);
            curve.coefficients[0] += outward * beyond;
            return curve;
        };
        if (open && gradient && !nearer_edge)
            curves[side] = pastMask(curves[side]);
        const int direction = side == 2 ? 1 : -1;
        if (!open && !nearer_edge && !gradient && curves[side].inlier_fraction < .9 &&
            !(search.vertical && hasBinding(source_edges, direction))) {
            const auto outermost = pastMask(curves[side]);
            Points seen;
            const auto nearer =
                nearestPersistentEdge(search, model, gray, chroma, tolerance, outermost, true,
                                      span * .015, tolerance, &seen);
            const auto ending = std::count_if(
                observations.mask_edges.begin(), observations.mask_edges.end(), [&](cv::Point2d p) {
                    return nearer && std::abs(p.y - nearer->at(p.x)) <= tolerance;
                });
            if (nearer && ending >= .3 * observations.mask_edges.size()) {
                curves[side] = *nearer;
                nearer_edge = true;
                Points image;
                for (const auto &p : model.forward(seen))
                    if (finite(p))
                        image.push_back(p);
                if (search.vertical && image.size() >= 8) {
                    const auto [low, high] = std::minmax_element(
                        image.begin(), image.end(), [](auto a, auto b) { return a.y < b.y; });
                    const double center_y = (low->y + high->y) / 2.,
                                 normalizer = std::max(1., (high->y - low->y) / 2.);
                    std::vector<double> errors;
                    const auto line = fitRobustQuadratic(image, center_y, normalizer, errors, true);
                    const double edge_uncertainty =
                        std::max(2., detail::sortedInterpolatedQuantileOrZero(errors, .9) + 1.);
                    const Binding leaf{line, center_y, normalizer, edge_uncertainty, 0., direction};
                    recordBinding(leaf, "nearest of the leaf edges stacked beyond", source_edges,
                                  uncertainty);
                }
            }
        }
        const double middle = curves[side].at((search.run_low + search.run_high) / 2.);
        if ((search.lower ? middle - edge : edge - middle) > span * (paper_reference ? .05 : .001))
            throw PaperSideNotFound(
                std::string("cannot reliably detect the physical target page: the physical "
                            "boundary would enter the printed reference area (") +
                    side_names[side] + " edge)",
                side);
        if (gradient && !nearer_edge && !open && curves[side].inlier_fraction >= .9 &&
            curves[side].scatter * model.pixel_scale <=
                std::max(2., .002 * std::min(mask.rows, mask.cols))) {
            for (const auto &strip :
                 observedShadowStrips(search, observations, curves[side], tolerance)) {
                auto supported = corroboratedShadowStrips(strip, model, gray, checkpoint);
                shaded_strips.insert(shaded_strips.end(),
                                     std::make_move_iterator(supported.begin()),
                                     std::make_move_iterator(supported.end()));
            }
        }
        if (!open && !nearer_edge && !gradient && curves[side].inlier_fraction < .9)
            photographed[side] =
                photographedEdge(search, model, observations.mask_edges, tolerance);
        const auto &edge_fit = photographed[side] ? *photographed[side] : curves[side];
        detail[side_names[side]] = {
            {"observations", observations.mask_edges.size()},
            {"open_rays", observations.open_rays},
            {"gradient_candidates_used", gradient},
            {"nearer_edge", nearer_edge},
            {"out_of_photograph", open && !nearer_edge},
            {"photographed", photographed[side].has_value()},
            {"inlier_fraction", edge_fit.inlier_fraction},
            {"scatter_analysis_px",
             edge_fit.scatter * (photographed[side] ? 1. : model.pixel_scale)}};
    }
    auto across = [&](int side, double along) {
        const auto &edge = photographed[side];
        if (!edge)
            return curves[side].at(along);
        const bool vertical = side % 2 == 0;
        const auto miss = [&](double offset) {
            const auto p =
                model.forward(vertical ? cv::Point2d(offset, along) : cv::Point2d(along, offset));
            return vertical ? edge->at(p.y) - p.x : edge->at(p.x) - p.y;
        };
        return newtonRoot(miss, curves[side].at(along), 1e-4, .05, 1e-7);
    };
    auto corner = [&](int vertical_side, int horizontal_side) {
        cv::Point2d p(across(vertical_side, (bounds[1] + bounds[3]) / 2.),
                      across(horizontal_side, (bounds[0] + bounds[2]) / 2.));
        for (int i = 0; i < 15; ++i)
            p = {across(vertical_side, p.y), across(horizontal_side, p.x)};
        return p;
    };
    const auto tl = corner(0, 1), tr = corner(2, 1), br = corner(2, 3), bl = corner(0, 3);
    if (!finite(tl) || !finite(tr) || !finite(br) || !finite(bl) || tl.x >= tr.x || bl.x >= br.x ||
        tl.y >= bl.y || tr.y >= br.y)
        fail("physical edge trajectories do not enclose one sheet");
    const auto measured_left = findBinding(source_edges, -1);
    const auto measured_right = findBinding(source_edges, 1);
    auto measured_edge = [&](int side) -> const Binding * {
        const auto &measured = side == 0 ? measured_left : measured_right;
        return measured ? &*measured : nullptr;
    };
    auto snap = [&](cv::Point2d fitted, int side, int horizontal) {
        const auto *measured = measured_edge(side);
        if (!measured)
            return fitted;
        auto residual = [&](double image_y) {
            auto p = model.inverse({measured->x(image_y), image_y});
            return p.y - across(horizontal, p.x);
        };
        const double y = newtonRoot(residual, model.forward(fitted).y, .5, 50., 1e-4);
        return model.inverse({measured->x(y), y});
    };
    const auto top_left = snap(tl, 0, 1), top_right = snap(tr, 2, 1), bottom_right = snap(br, 2, 3),
               bottom_left = snap(bl, 0, 3);
    detail["corners_analysis"] = json::array();
    for (const auto &flat_corner : {top_left, top_right, bottom_right, bottom_left}) {
        const auto point = model.forward(flat_corner);
        detail["corners_analysis"].push_back({point.x, point.y});
    }
    Points outline;
    for (int i = 0; i < 101; ++i) {
        double u = top_left.x + (top_right.x - top_left.x) * i / 100.;
        outline.push_back(model.forward({u, across(1, u)}));
    }
    auto append_vertical_side = [&](int side, cv::Point2d start, cv::Point2d end,
                                    bool include_end) {
        const auto *measured = measured_edge(side);
        double y0 = model.forward(start).y, y1 = model.forward(end).y;
        for (int i = 1; i < (include_end ? 101 : 100); ++i) {
            if (measured) {
                double y = y0 + (y1 - y0) * i / 100.;
                outline.emplace_back(measured->x(y), y);
            } else {
                double v = start.y + (end.y - start.y) * i / 100.;
                outline.push_back(model.forward({across(side, v), v}));
            }
        }
    };
    append_vertical_side(2, top_right, bottom_right, true);
    for (int i = 1; i < 101; ++i) {
        double u = bottom_right.x + (bottom_left.x - bottom_right.x) * i / 100.;
        outline.push_back(model.forward({u, across(3, u)}));
    }
    append_vertical_side(0, bottom_left, top_left, false);
    for (auto p : outline)
        if (!finite(p))
            fail("physical edges extend beyond a stable projection");
    return {clipToImage(std::move(outline), mask.size()), std::move(detail),
            std::move(shaded_strips)};
}

std::vector<int> traceRidge(const cv::Mat &ridge_strength, int first_column, int last_column,
                            int peak, double strength) {
    const int rows = ridge_strength.rows;
    const int n = last_column - first_column + 1;
    std::vector<double> previous(n, 0.), current(n);
    std::vector<std::vector<int>> parents(rows, std::vector<int>(n));
    for (int y = 0; y < rows; ++y) {
        for (int j = 0; j < n; ++j) {
            double best = -1e100;
            int parent = j;
            for (int k = std::max(0, j - 3); k <= std::min(n - 1, j + 3); ++k) {
                double value = previous[k] - .7 * std::abs(j - k);
                if (value > best) {
                    best = value;
                    parent = k;
                }
            }
            current[j] = best +
                         std::min(ridge_strength.at<double>(y, first_column + j), strength * 3.) -
                         .015 * std::abs(first_column + j - peak);
            parents[y][j] = parent;
        }
        previous.swap(current);
    }
    int j = std::max_element(previous.begin(), previous.end()) - previous.begin();
    std::vector<int> columns(rows);
    for (int y = rows - 1; y >= 0; --y) {
        columns[y] = first_column + j;
        j = parents[y][j];
    }
    return columns;
}
Binding observeBinding(const cv::Mat &gray, const PageModel &target, int direction,
                       double outer_limit, bool known_other, bool step_edge = false,
                       const FitCheckpoint &checkpoint = {}, json *ridge_rejection = nullptr,
                       const cv::Mat *paper = nullptr) {
    const auto bounds = target.music_bounds;
    const double width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
    const double edge = direction > 0 ? bounds[2] : bounds[0];
    double near = edge + direction * width * (known_other ? .014 : -.04),
           far = edge + direction * width * .65;
    if (direction > 0)
        far = std::min(far, outer_limit - width * .012);
    else
        far = std::max(far, outer_limit + width * .012);
    if ((far - near) * direction < width * .035) {
        if (!known_other || (outer_limit - edge) * direction <= 0.)
            fail("no observed gap between the facing reference areas");
        const double middle = (edge + outer_limit) / 2.;
        Points line;
        for (int i = 0; i <= 32; ++i) {
            const auto p = target.forward({middle, bounds[1] + height * (-.1 + 1.2 * i / 32.)});
            if (finite(p))
                line.push_back(p);
        }
        if (line.size() < 8)
            fail("no observed gap between the facing reference areas");
        const double center_y = (line.front().y + line.back().y) / 2.,
                     normalizer = std::max(1., std::abs(line.back().y - line.front().y) / 2.);
        std::vector<double> errors;
        const auto polynomial = fitRobustQuadratic(line, center_y, normalizer, errors);
        const double row = (bounds[1] + bounds[3]) / 2.;
        const double gap =
            std::abs(target.forward({outer_limit, row}).x - target.forward({edge, row}).x);
        return {polynomial, center_y, normalizer, std::max(2., gap / 2.), 0., direction};
    }
    constexpr int columns = 241, rows = 128;
    const double u0 = std::min(near, far), u1 = std::max(near, far);
    cv::Mat mapx(rows, columns, CV_32F), mapy(rows, columns, CV_32F), band, smooth;
    detail::gaussianBlur(gray, smooth, {0, 0},
                         std::max(.8, std::min(gray.rows, gray.cols) * .0005));
    std::vector<cv::Point2d> query;
    query.reserve(static_cast<std::size_t>(rows) * columns);
    for (int y = 0; y < rows; ++y) {
        const double v = bounds[1] + height * (.04 + .92 * y / (rows - 1.));
        for (int x = 0; x < columns; ++x)
            query.emplace_back(u0 + (u1 - u0) * x / (columns - 1.), v);
    }
    const auto mapped = target.forward(query);
    for (int y = 0; y < rows; ++y) {
        auto *mx = mapx.ptr<float>(y);
        auto *my = mapy.ptr<float>(y);
        for (int x = 0; x < columns; ++x) {
            const auto &p = mapped[static_cast<std::size_t>(y) * columns + x];
            mx[x] = static_cast<float>(p.x);
            my[x] = static_cast<float>(p.y);
        }
    }
    cv::remap(smooth, band, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 255);
    int radius = std::clamp(cvRound(width * (step_edge ? .005 : .025) / (u1 - u0) * (columns - 1)),
                            step_edge ? 1 : 3, 45);
    cv::Mat ridge_strength(rows, columns, CV_64F, cv::Scalar(0));
    std::vector<double> profile(columns, 0.);
    for (int x = radius; x < columns - radius; ++x) {
        std::vector<double> values;
        for (int y = 0; y < rows; ++y) {
            double c = band.at<uchar>(y, x) -
                       .5 * (band.at<uchar>(y, x - radius) + band.at<uchar>(y, x + radius));
            double ridge = known_other ? std::abs(c) : std::max(0., -c);
            if (step_edge)
                ridge =
                    std::abs(double(band.at<uchar>(y, x - radius)) - band.at<uchar>(y, x + radius));
            ridge_strength.at<double>(y, x) = ridge;
            values.push_back(ridge);
        }
        profile[x] = detail::sortedInterpolatedQuantileOrZero(values, .5);
    }
    int peak = std::max_element(profile.begin(), profile.end()) - profile.begin();
    if (!known_other) {
        const double minimum = 3.5;
        for (int j = 0; j < columns - 2 * radius; ++j) {
            int x = direction > 0 ? radius + j : columns - radius - 1 - j;
            if (((u0 + (u1 - u0) * x / (columns - 1.)) - edge) * direction > width * .006 &&
                profile[x] >= minimum && profile[x] >= profile[x - 1] &&
                profile[x] >= profile[x + 1]) {
                peak = x;
                break;
            }
        }
    }
    constexpr double persistent = 3.5;
    const auto endsWithPrint = [&](const std::vector<int> &path, const cv::Vec3d &trajectory,
                                   double middle, double scale, double strength, json &margins) {
        constexpr int margin_rows = 24, slack = 2;
        const double dead = std::min(persistent, .5 * strength);
        const auto seen = [&](cv::Point2d p, bool on_paper) {
            return finite(p) && p.x >= 0 && p.y >= 0 && p.x <= gray.cols - 1 &&
                   p.y <= gray.rows - 1 &&
                   (!on_paper || paper->at<uchar>(nearestPixel(p, paper->size())));
        };
        const auto value = [&](cv::Point2d p) {
            return double(smooth.at<uchar>(nearestPixel(p, gray.size())));
        };
        margins = json::object();
        bool ends = false;
        for (const bool above : {true, false}) {
            const int row = above ? 0 : rows - 1, column = path[row];
            const int beside = column + radius < columns ? column + radius : column - radius;
            const double reach =
                std::abs(mapx.at<float>(row, beside) - mapx.at<float>(row, column));
            std::vector<double> contrast;
            for (int y = 0; y < margin_rows; ++y) {
                const double beyond = .01 + .04 * y / (margin_rows - 1.);
                const double v = above ? bounds[1] - height * beyond : bounds[3] + height * beyond;
                const double at_y = target.forward({u0 + (u1 - u0) * column / (columns - 1.), v}).y;
                const double t = (at_y - middle) / scale;
                const double at_x = trajectory[0] + trajectory[1] * t + trajectory[2] * t * t;
                double best = -1.;
                for (int dx = -slack; dx <= slack; ++dx) {
                    const cv::Point2d centre(at_x + dx, at_y), left(centre.x - reach, at_y),
                        right(centre.x + reach, at_y);
                    if (seen(centre, false) && seen(left, true) && seen(right, true))
                        best = std::max(
                            best, std::abs(value(centre) - .5 * (value(left) + value(right))));
                }
                if (best >= 0.)
                    contrast.push_back(best);
            }
            const char *name = above ? "above_print" : "below_print";
            if (contrast.size() * 2 < margin_rows) {
                margins[name] = nullptr;
                continue;
            }
            const double median = detail::sortedInterpolatedQuantileOrZero(contrast, .5);
            margins[name] = median;
            ends = ends || median < dead;
        }
        return ends;
    };
    json print = json::array();
    for (int candidate = 0;; ++candidate) {
        const double strength = profile[peak];
        if (strength < (known_other && !candidate ? 1.6 : persistent))
            fail("a physical binding could not be distinguished from the paper margins");
        int drift = std::max(5, cvRound(width * .035 / (u1 - u0) * (columns - 1)));
        int first = std::max(radius, peak - drift),
            last = std::min(columns - radius - 1, peak + drift);
        const auto path = traceRidge(ridge_strength, first, last, peak, strength);
        Points measured(rows);
        for (int y = rows - 1; y >= 0; --y)
            measured[y] = {mapx.at<float>(y, path[y]), mapy.at<float>(y, path[y])};
        const double center_y = (measured.front().y + measured.back().y) / 2.,
                     normalizer =
                         std::max(1., std::abs(measured.back().y - measured.front().y) / 2.);
        std::vector<double> errors;
        const auto polynomial = fitRobustQuadratic(measured, center_y, normalizer, errors);
        const double uncertainty =
            std::max(2., detail::sortedInterpolatedQuantileOrZero(errors, .9) + 1.);
        if (uncertainty > gray.cols * .012)
            fail("the observed binding is too irregular to locate safely");
        if (step_edge) {
            for (const int offset : {0, -radius, radius}) {
                PageFold measured_fold;
                measured_fold.points.reserve(rows);
                for (int y = 0; y < rows; ++y)
                    measured_fold.points.push_back(
                        {mapx.at<float>(y, path[y] + offset), mapy.at<float>(y, path[y] + offset)});
                json ink, material;
                if (detail::narrowDarkRidgeOnPaper(gray, measured_fold, ink, checkpoint) &&
                    !detail::sustainedFoldMaterialStep(gray, measured_fold, material, checkpoint)) {
                    if (ridge_rejection) {
                        const auto response = measured[rows / 2],
                                   tested = measured_fold.points[rows / 2];
                        *ridge_rejection = {
                            {"side", sideName(direction)},
                            {"reason", "ink-shaped ridge without a material transition"},
                            {"contrast_endpoint_offset_samples", offset},
                            {"response_midpoint_analysis", {response.x, response.y}},
                            {"tested_midpoint_analysis", {tested.x, tested.y}},
                            {"ink_profile", std::move(ink)},
                            {"material_corroboration", std::move(material)}};
                    }
                    fail("a printed rule does not establish a nearer sheet edge");
                }
            }
        }
        json margins;
        if (known_other && paper &&
            endsWithPrint(path, polynomial, center_y, normalizer, strength, margins)) {
            PageFold trace;
            trace.points = measured;
            json material;
            if (!detail::sustainedFoldMaterialStep(gray, trace, material, checkpoint)) {
                print.push_back(
                    {{"strength", strength},
                     {"response_midpoint_analysis", {measured[rows / 2].x, measured[rows / 2].y}},
                     {"margin_contrast", std::move(margins)},
                     {"material_corroboration", std::move(material)}});
                if (ridge_rejection)
                    *ridge_rejection = print;
                if (candidate == 3)
                    fail("print beside the gutter does not establish the binding");
                std::fill(profile.begin() + std::max(0, peak - 2 * radius),
                          profile.begin() + std::min(columns, peak + 2 * radius + 1), 0.);
                peak = std::max_element(profile.begin(), profile.end()) - profile.begin();
                continue;
            }
        }
        return {polynomial, center_y, normalizer, uncertainty, strength, direction};
    }
}
cv::Mat restorePaperShadow(const cv::Mat &image, const cv::Mat &gray, const Points &seeds,
                           const cv::Mat &previous, const json &edges) {
    auto paper =
        selectComponent(foregroundMask(gray, gray, seeds, false, image.channels() == 3), seeds);
    bool left = false, right = false;
    for (const auto &edge : edges) {
        const auto binding = bindingFromDiagnostics(edge);
        const bool is_right = binding.direction > 0;
        right = right || is_right;
        left = left || !is_right;
        clearBeyondBinding(paper, binding);
    }
    for (int y = 0; y < gray.rows; ++y) {
        int first = -1, last = -1;
        for (int x = 0; x < gray.cols; ++x)
            if (previous.at<uchar>(y, x)) {
                if (first < 0)
                    first = x;
                last = x;
            }
        if (first >= 0) {
            if (!left)
                paper.row(y).colRange(0, first).setTo(0);
            if (!right)
                paper.row(y).colRange(last + 1, gray.cols).setTo(0);
        }
    }
    return selectComponent(paper, seeds);
}
std::vector<double> contourMaterialX(const PageModel &target, const cv::Mat &paper) {
    const auto outline = target.inverse(contourPoints(paper));
    std::vector<double> xs;
    for (auto p : outline)
        if (finite(p))
            xs.push_back(p.x);
    return xs;
}
double outerLimit(const std::vector<double> &contour_x, int direction) {
    return detail::sortedInterpolatedQuantileOrZero(contour_x, direction > 0 ? .99 : .01);
}
std::vector<double> bindingMaterialX(const PageModel &target, const Binding &binding, double edge) {
    const auto b = target.music_bounds;
    std::vector<double> positions;
    for (int j = 0; j < 31; ++j) {
        auto q = target.forward({edge, b[1] + (b[3] - b[1]) * (.05 + .90 * j / 30.)});
        auto p = target.inverse({binding.x(q.y), q.y});
        if (finite(p))
            positions.push_back(p.x);
    }
    return positions;
}
std::optional<Binding> regionBinding(const PageModel &target, int direction, cv::Size size) {
    if (!target.diagnostics.contains("source_region"))
        return std::nullopt;
    const auto region = target.diagnostics.at("source_region").get<std::array<double, 4>>();
    const double x = direction > 0 ? region[2] : region[0];
    if (!(x > 0. && x < size.width))
        return std::nullopt;
    return Binding{{x, 0., 0.}, size.height / 2., std::max(1., size.height / 2.), 2.,
                   0.,          direction};
}
std::optional<Binding> assignmentBinding(const PageModel &target, const PageModel &other,
                                         int direction) {
    const auto assignment = detail::facingPageAssignment(target, other);
    const auto &line = assignment.points;
    if (line.size() < 8 || assignment.other_on_right != (direction > 0))
        return std::nullopt;
    const double center_y = (line.front().y + line.back().y) / 2.,
                 normalizer = std::max(1., std::abs(line.back().y - line.front().y) / 2.);
    std::vector<double> errors;
    const auto polynomial = fitRobustQuadratic(line, center_y, normalizer, errors);
    const auto b = target.music_bounds, q = other.music_bounds;
    const double gap = std::abs(other.forward({q[direction > 0 ? 0 : 2], (q[1] + q[3]) / 2.}).x -
                                target.forward({b[direction > 0 ? 2 : 0], (b[1] + b[3]) / 2.}).x);
    return Binding{polynomial, center_y, normalizer, std::max(2., gap / 2.), 0., direction};
}
void cutAtFacingBindings(const cv::Mat &gray, const PageModel &target,
                         const std::vector<PageModel> &others, cv::Mat &paper, json &bindings,
                         double &uncertainty) {
    const auto b = target.music_bounds;
    const double width = b[2] - b[0];
    const auto xs = contourMaterialX(target, paper);
    if (xs.empty())
        fail("the observed paper contour is outside the fitted projection");
    const double low = outerLimit(xs, -1), high = outerLimit(xs, 1);
    for (int direction : {-1, 1}) {
        const PageModel *connected_other = nullptr;
        double other_limit = direction > 0 ? high : low;
        for (const auto &other : others) {
            const auto q = other.music_bounds;
            const auto center = other.forward({(q[0] + q[2]) / 2., (q[1] + q[3]) / 2.});
            const auto material = target.inverse(center);
            if (!finite(material) || (material.x - (b[0] + b[2]) / 2.) * direction <= 0)
                continue;
            if (center.x < 0 || center.y < 0 || center.x >= gray.cols || center.y >= gray.rows)
                continue;
            if (!paper.at<uchar>(nearestPixel(center, gray.size())))
                continue;
            connected_other = &other;
            std::vector<double> near;
            const double edge = direction > 0 ? q[0] : q[2];
            for (int i = 0; i < 33; ++i) {
                auto p = target.inverse(other.forward({edge, q[1] + (q[3] - q[1]) * i / 32.}));
                if (finite(p))
                    near.push_back(p.x);
            }
            if (!near.empty())
                other_limit =
                    detail::sortedInterpolatedQuantileOrZero(near, direction > 0 ? .15 : .85);
        }
        const bool excessive = direction > 0 ? high > b[2] + width * .60 : low < b[0] - width * .60;
        if (!connected_other && !excessive)
            continue;
        Binding binding;
        const char *trigger = nullptr;
        json rejection;
        try {
            binding = observeBinding(gray, target, direction, other_limit,
                                     connected_other != nullptr, false, {}, &rejection, &paper);
        } catch (const PaperAreaNotFound &) {
            if (!connected_other)
                throw;
            const double print_edge = direction > 0 ? b[2] : b[0];
            const auto leavesPrintWithItsPage = [&](const Binding &cut) {
                for (const auto &print : rejection) {
                    const auto &at = print.at("response_midpoint_analysis");
                    const cv::Point2d point(at[0].get<double>(), at[1].get<double>());
                    const auto on_print = target.inverse(point),
                               on_cut = target.inverse({cut.x(point.y), point.y});
                    if (!finite(on_print) || !finite(on_cut))
                        continue;
                    const double from_page = (on_print.x - print_edge) * direction,
                                 from_facing = (other_limit - on_print.x) * direction,
                                 cut_at = (on_cut.x - print_edge) * direction;
                    if (from_facing < from_page ? cut_at >= from_page : cut_at <= from_page)
                        return false;
                }
                return true;
            };
            auto cut = regionBinding(target, direction, gray.size());
            trigger = "side of the page's region of the spread";
            if (!cut || !leavesPrintWithItsPage(*cut))
                if (const auto middle = assignmentBinding(target, *connected_other, direction)) {
                    cut = middle;
                    trigger = "midline of the gap between facing pages";
                }
            if (!cut)
                throw;
            binding = *cut;
        }
        clearBeyondBinding(paper, binding);
        const double sides_uncertainty = uncertainty;
        recordBinding(binding, trigger, bindings, uncertainty);
        if (!rejection.is_null()) {
            bindings.back()["print_passed_over"] = std::move(rejection);
            if (trigger)
                uncertainty = sides_uncertainty;
        }
    }
}
void cutAtNearerLeafEdges(const cv::Mat &gray, const PageModel &target, cv::Mat &paper,
                          json &bindings, double &uncertainty, json &rejected,
                          const FitCheckpoint &checkpoint) {
    const auto b = target.music_bounds;
    const double width = b[2] - b[0];
    for (int direction : {-1, 1}) {
        if (hasBinding(bindings, direction))
            continue;
        json rejection;
        try {
            const double edge = direction > 0 ? b[2] : b[0];
            const auto leaf =
                observeBinding(gray, target, direction, edge + direction * width * .65, false, true,
                               checkpoint, &rejection);
            const double limit = outerLimit(contourMaterialX(target, paper), direction);
            const auto positions = bindingMaterialX(target, leaf, edge);
            const double location = detail::sortedInterpolatedQuantileOrZero(positions, .5);
            if ((location - edge) * direction < width * .025 ||
                (limit - location) * direction < width * .025)
                continue;
            bool safely_outside = true;
            for (double u : positions)
                safely_outside = safely_outside && (u - edge) * direction > width * .008;
            if (!safely_outside)
                continue;
            clearBeyondBinding(paper, leaf);
            recordBinding(leaf, "nearer persistent sheet edge", bindings, uncertainty);
        } catch (const PaperAreaNotFound &) {
            if (!rejection.is_null())
                rejected.push_back(std::move(rejection));
        }
    }
}
bool findSeamsBeyondShadow(const cv::Mat &gray, const PageModel &target, const cv::Mat &paper,
                           json &bindings, double &uncertainty) {
    const auto b = target.music_bounds;
    const double width = b[2] - b[0];
    bool restore_shadow = false;
    for (int direction : {-1, 1}) {
        if (hasBinding(bindings, direction))
            continue;
        const double edge = direction > 0 ? b[2] : b[0],
                     limit = outerLimit(contourMaterialX(target, paper), direction);
        if ((limit - edge) * direction > width * .055)
            continue;
        try {
            const auto seam =
                observeBinding(gray, target, direction, edge + direction * width * .65, false);
            const auto locations = bindingMaterialX(target, seam, edge);
            const double location = detail::sortedInterpolatedQuantileOrZero(locations, .5);
            if (seam.strength < 6. || (location - limit) * direction < width * .010 ||
                (location - edge) * direction < width * .010)
                continue;
            bool outside = true;
            for (double u : locations)
                outside = outside && (u - edge) * direction > width * .003;
            if (!outside)
                continue;
            restore_shadow = true;
            recordBinding(seam, "coherent seam beyond foreground shadow", bindings, uncertainty);
        } catch (const PaperAreaNotFound &) {
        }
    }
    return restore_shadow;
}
PaperBoundaryRefinement refineWithShadedSideRetry(const cv::Mat &image, const cv::Mat &gray,
                                                  const PageModel &target, const Points &seeds,
                                                  cv::Mat &paper, json &bindings,
                                                  double &uncertainty,
                                                  const FitCheckpoint &checkpoint) {
    try {
        return refinePaperBoundary(paper, image, target, bindings, uncertainty, checkpoint);
    } catch (const PaperSideNotFound &error) {
        const int direction = error.side == 2 ? 1 : error.side == 0 ? -1 : 0;
        if (!direction)
            throw;
        const auto b = target.music_bounds;
        const double width = b[2] - b[0], edge = direction > 0 ? b[2] : b[0];
        const auto binding =
            observeBinding(gray, target, direction, edge + direction * width * .65, false);
        bindings.erase(
            std::remove_if(bindings.begin(), bindings.end(),
                           [&](const json &entry) { return entry["side"] == sideName(direction); }),
            bindings.end());
        recordBinding(binding, "ambiguous shaded side", bindings, uncertainty);
        paper = restorePaperShadow(image, gray, seeds, paper, bindings);
        return refinePaperBoundary(paper, image, target, bindings, uncertainty, checkpoint);
    }
}
int restoreObservedShadows(cv::Mat &paper, const cv::Mat &interior,
                           const std::vector<Points> &strips,
                           const FitCheckpoint &checkpoint = {}) {
    if (strips.empty())
        return 0;
    cv::Mat recovered = cv::Mat::zeros(paper.size(), CV_8U);
    for (const auto &strip : strips) {
        if (checkpoint)
            checkpoint();
        if (polygonArea(strip) > 0)
            cv::fillPoly(recovered, std::vector<std::vector<cv::Point>>{roundedPolygon(strip)},
                         255);
    }
    recovered &= interior & ~paper;
    const int count = cv::countNonZero(recovered);
    if (checkpoint)
        checkpoint();
    paper |= recovered;
    return count;
}

cv::Mat joinedAcrossFrame(const cv::Mat &inside, const cv::Mat &foreground,
                          const cv::Mat &interior) {
    cv::Mat labels, stats, centroids;
    const int count =
        cv::connectedComponentsWithStats(foreground & interior & ~inside, labels, stats, centroids);
    cv::Mat margin = cv::Mat::zeros(inside.size(), CV_8U);
    for (int i = 1; i < count; ++i)
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= kSubstantialPaper * inside.total())
            margin |= labels == i;
    if (!cv::countNonZero(margin))
        return inside;
    const cv::Mat kernel = inkKernel(inside.size());
    cv::Mat beside, sheet = inside | margin, bridged;
    cv::dilate(margin, beside, kernel, {-1, -1}, 2);
    std::vector<std::vector<cv::Point>> outlines;
    cv::findContours(inside, outlines, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    int framed = 0;
    for (const auto &outline : outlines)
        framed +=
            static_cast<int>(std::count_if(outline.begin(), outline.end(), [&](cv::Point point) {
                return beside.at<uchar>(point) != 0;
            }));
    const cv::Rect box = cv::boundingRect(inside);
    if (framed < box.width + box.height)
        return inside;
    detail::morphologyEx(sheet, bridged, cv::MORPH_CLOSE, kernel);
    return sheet | (bridged & interior);
}

cv::Mat retainObservedCorners(const cv::Mat &image, const cv::Mat &gray, const Points &seeds,
                              const Points &refined_outline, json &refinement,
                              const std::vector<Points> &shaded_strips, const json &bindings,
                              const FitCheckpoint &checkpoint) {
    const cv::Mat foreground = foregroundMask(image, gray, seeds, true);
    const cv::Mat interior = filledPolygonMask(gray.size(), roundedPolygon(refined_outline));
    const cv::Mat luminance =
        joinedAcrossFrame(selectComponent(foreground, seeds), foreground, interior);
    cv::Mat bounded = interior.clone();
    const int corner_radius = std::max(3, cvRound(std::min(gray.rows, gray.cols) * .02));
    double edge_error = 1.;
    for (const char *side : side_names)
        edge_error =
            std::max(edge_error, refinement.at(side).at("scatter_analysis_px").get<double>());
    const int edge_radius = std::min(corner_radius, std::max(2, cvCeil(edge_error * 1.5)));
    detail::dilate(
        bounded, bounded,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * edge_radius + 1, 2 * edge_radius + 1}));
    const auto &corners = refinement.at("corners_analysis");
    const auto cornerless = [&](int side) {
        const auto &found = refinement.at(side_names[side % 4]);
        return found.value("nearer_edge", false) || found.value("out_of_photograph", false);
    };
    for (int index = 0; index < 4; ++index) {
        if (cornerless(index) || cornerless(index + 1))
            continue;
        const auto &corner = corners[index];
        cv::circle(bounded, {cvRound(corner[0].get<double>()), cvRound(corner[1].get<double>())},
                   corner_radius, cv::Scalar(255), cv::FILLED);
    }
    for (const auto &binding : bindings)
        clearBeyondBinding(bounded, bindingFromDiagnostics(binding));
    cv::Mat paper;
    cv::bitwise_and(bounded, luminance, paper);
    refinement["restored_shaded_pixels"] =
        restoreObservedShadows(paper, interior, shaded_strips, checkpoint);
    for (const auto &binding : bindings)
        clearBeyondBinding(paper, bindingFromDiagnostics(binding));
    return selectComponent(paper, seeds);
}
cv::Mat darkSheet(const cv::Mat &image, const cv::Mat &paper) {
    if (image.type() != CV_8UC3 || std::min(image.rows, image.cols) < 200)
        return {};
    const int w = image.cols, h = image.rows;
    const cv::Rect box = cv::boundingRect(paper);
    const bool horizontal = box.height < .24 * h && box.width > .65 * w;
    const bool vertical_strip = box.width < .24 * w && box.height > .65 * h;
    const cv::Rect center(w / 4, h / 4, w / 2, h / 2);
    if ((!horizontal && !vertical_strip) || !(box & center).empty())
        return {};
    cv::Mat small, hsv;
    const double scale = std::min(1., 640. / std::max(w, h));
    cv::resize(image, small, {}, scale, scale, cv::INTER_AREA);
    cv::blur(small, small, {5, 5});
    cv::cvtColor(small, hsv, cv::COLOR_BGR2HSV);
    const cv::Rect core(small.cols / 4, small.rows / 4, small.cols / 2, small.rows / 2);
    cv::Scalar tone, variation;
    cv::meanStdDev(hsv(core), tone, variation);
    if (tone[2] < 35 || tone[2] > 135 || variation[2] > .23 * tone[2] || variation[1] > 21)
        return {};
    cv::Mat outer;
    cv::resize(paper, outer, small.size(), 0, 0, cv::INTER_NEAREST);
    const cv::Scalar rim = cv::mean(hsv, outer);
    if (rim[1] < tone[1] + 40 || rim[2] < tone[2] + 22)
        return {};
    cv::Mat mask;
    cv::inRange(
        hsv, cv::Scalar(),
        cv::Scalar(180, tone[1] + .47 * (rim[1] - tone[1]), tone[2] + .64 * (rim[2] - tone[2])),
        mask);
    if (cv::countNonZero(mask(core)) < .94 * core.area())
        return {};
    bool cross_edge = false;
    for (int side = 0; side < 4; ++side) {
        const bool vertical = side % 2 == 0;
        const int length = vertical ? small.rows : small.cols;
        const int depth = vertical ? small.cols : small.rows;
        const auto point = [&](int i, int j) {
            const int x = side < 2 ? j : depth - 1 - j;
            return vertical ? cv::Point(x, i) : cv::Point(i, x);
        };
        std::vector<double> steps;
        const int band = std::max(2, depth / 160);
        for (int i = length / 6; i < length - length / 6; ++i) {
            double peak = .24 * tone[2];
            int at = 0;
            for (int j = band; j < depth / 4; ++j) {
                const auto outside = hsv.at<cv::Vec3b>(point(i, j - band));
                const auto inside = hsv.at<cv::Vec3b>(point(i, j + band));
                const double change = outside[2] - inside[2];
                if (change > peak && outside[1] > tone[1] + 10) {
                    peak = change;
                    at = j;
                }
            }
            if (at)
                steps.push_back(at);
        }
        if (steps.size() < .4 * length)
            continue;
        const double middle = detail::sortedInterpolatedQuantileOrZero(steps, .5);
        const int count = std::count_if(steps.begin(), steps.end(), [&](double position) {
            return std::abs(position - middle) < .025 * depth;
        });
        if (count < .36 * length)
            continue;
        if (vertical == horizontal)
            cross_edge = true;
        cv::rectangle(mask, point(0, 0), point(length - 1, cvRound(middle)), 0, cv::FILLED);
    }
    if (!cross_edge)
        return {};
    mask = selectComponent(mask, {});
    const double area = cv::countNonZero(mask);
    if (area < .5 * mask.total() || area > .96 * mask.total() ||
        area < .8 * cv::boundingRect(mask).area() ||
        cv::countNonZero(mask & outer) > .06 * cv::countNonZero(outer))
        return {};
    cv::Mat sheet;
    cv::resize(mask, sheet, image.size(), 0, 0, cv::INTER_NEAREST);
    return sheet;
}

PaperOutline detectPaperOutline(const cv::Mat &image, const PageModel *target,
                                const std::vector<PageModel> &others,
                                const FitCheckpoint &checkpoint = {}) {
    if (checkpoint)
        checkpoint();
    const auto gray = grayscale(image);
    const auto seeds = targetSeeds(target, gray.size());
    cv::Mat paper = selectComponent(foregroundMask(image, gray, seeds, !target), seeds);
    const auto sheet = target ? cv::Mat() : darkSheet(image, paper);
    if (!sheet.empty())
        paper = sheet;
    json bindings = json::array(), rejected_edges = json::array();
    double uncertainty = std::max(2., std::min(gray.rows, gray.cols) * .002);
    if (target) {
        cutAtFacingBindings(gray, *target, others, paper, bindings, uncertainty);
        cutAtNearerLeafEdges(gray, *target, paper, bindings, uncertainty, rejected_edges,
                             checkpoint);
        if (findSeamsBeyondShadow(gray, *target, paper, bindings, uncertainty))
            paper = restorePaperShadow(image, gray, seeds, paper, bindings);
        paper = selectComponent(paper, seeds);
    }
    auto boundary = contourPoints(paper);
    Points content_boundary;
    json refinement = nullptr;
    bool printed_added = false;
    if (target) {
        auto refined = refineWithShadedSideRetry(image, gray, *target, seeds, paper, bindings,
                                                 uncertainty, checkpoint);
        refinement = std::move(refined.diagnostics);
        content_boundary = refined.outline;
        paper = retainObservedCorners(image, gray, seeds, refined.outline, refinement,
                                      refined.shaded_strips, bindings, checkpoint);
        printed_added = addPrintedArea(
            paper, *target, gray, filledPolygonMask(gray.size(), roundedPolygon(refined.outline)));
        boundary = contourPoints(paper);
    }
    if (boundary.size() < 4 || polygonArea(boundary) < gray.total() * .025)
        fail("paper outline is too small or incomplete");
    std::array<bool, 4> clipped{false, false, false, false};
    for (auto p : boundary) {
        clipped[0] = clipped[0] || p.x <= 1;
        clipped[1] = clipped[1] || p.y <= 1;
        clipped[2] = clipped[2] || p.x >= gray.cols - 2;
        clipped[3] = clipped[3] || p.y >= gray.rows - 2;
    }
    const double area = cv::countNonZero(paper) / double(gray.total());
    double coverage = 1.;
    if (!seeds.empty()) {
        int contained = 0;
        for (auto p : seeds)
            contained += paper.at<uchar>(nearestPixel(p, gray.size())) != 0;
        coverage = contained / double(seeds.size());
        if (coverage < .90)
            fail("the physical outline would exclude part of the target music area");
    }
    json clipped_sides = json::array();
    for (int i = 0; i < 4; ++i)
        if (clipped[i])
            clipped_sides.push_back(side_names[i]);
    double confidence =
        std::clamp(.92 - .025 * bindings.size() - .01 * clipped_sides.size(), .70, .95);
    json diagnostics = {{"method", "observed paper foreground and physical binding"},
                        {"foreground_fraction", area},
                        {"frame_filled", area > .995},
                        {"target_reference_coverage", coverage},
                        {"printed_area_added", printed_added},
                        {"frame_clipped_sides", clipped_sides},
                        {"bindings", bindings},
                        {"boundary_refinement", refinement},
                        {"color_evidence", image.channels() == 3},
                        {"confidence", confidence},
                        {"uncertainty_px", uncertainty}};
    if (!sheet.empty())
        diagnostics["dark_sheet"] = true;
    if (!rejected_edges.empty())
        diagnostics["rejected_nearer_leaf_edges"] = std::move(rejected_edges);
    return {std::move(boundary),         confidence,      uncertainty, std::move(diagnostics),
            std::move(content_boundary), std::move(paper)};
}

cv::Mat targetRegionMask(cv::Size size, const PageModel *target,
                         const std::vector<PageModel> &others) {
    cv::Mat mask(size, CV_8U, cv::Scalar(255));
    if (!target)
        return mask;
    const auto &diagnostics = target->diagnostics;
    if (diagnostics.contains("source_region")) {
        const auto region = diagnostics.at("source_region").get<std::array<double, 4>>();
        const int left = std::clamp(int(std::floor(region[0])), 0, size.width);
        const int top = std::clamp(int(std::floor(region[1])), 0, size.height);
        const int right = std::clamp(int(std::ceil(region[2])), left, size.width);
        const int bottom = std::clamp(int(std::ceil(region[3])), top, size.height);
        mask.setTo(0);
        mask(cv::Rect(left, top, right - left, bottom - top)).setTo(255);
        return mask;
    }
    for (const auto &other : others) {
        const auto assignment = detail::facingPageAssignment(*target, other);
        if (assignment.points.empty())
            continue;
        for (int y = 0; y < size.height; ++y)
            clearRowBeyond(mask, y, std::clamp(cvRound(assignment.column(y)), 0, size.width),
                           assignment.other_on_right);
    }
    return mask;
}

PaperOutline silhouetteFallback(const cv::Mat &image, const PageModel *target,
                                const std::vector<PageModel> &others,
                                const std::string &refinement_failure,
                                const FitCheckpoint &checkpoint = {}) {
    const auto gray = grayscale(image);
    double maximum = 0.;
    cv::minMaxLoc(gray, nullptr, &maximum);
    if (maximum < 8.)
        fail("no observable paper area");
    const auto seeds = targetSeeds(target, gray.size());
    const auto region = targetRegionMask(gray.size(), target, others);
    cv::Mat paper;
    std::string segmentation_failure;
    try {
        paper = foregroundMask(image, gray, seeds, true);
        cv::bitwise_and(paper, region, paper);
        paper = selectComponent(paper, seeds, .35);
    } catch (const PaperAreaNotFound &error) {
        segmentation_failure = error.what();
        if (seeds.empty())
            throw;
        std::vector<double> values;
        for (auto point : seeds)
            values.push_back(gray.at<uchar>(nearestPixel(point, gray.size())));
        const double paper_value = detail::sortedInterpolatedQuantileOrZero(values, .65);
        if (paper_value < 8.)
            throw;
        cv::Mat smooth;
        cv::GaussianBlur(gray, smooth, {0, 0}, std::max(1., std::min(gray.rows, gray.cols) * .002));
        cv::inRange(smooth, std::max(1., paper_value - 65.), std::min(255., paper_value + 65.),
                    paper);
        cv::bitwise_and(paper, region, paper);
        paper = selectComponent(paper, seeds, .35);
    }
    if (checkpoint)
        checkpoint();
    cv::Mat measured = paper.clone();
    const json side_evidence =
        target ? measureSilhouetteSides(gray, measured, *target, checkpoint) : json::object();
    const bool printed_added = target && addPrintedArea(paper, *target, gray, region);
    const auto boundary = contourPoints(paper);
    if (boundary.size() < 4)
        fail("the visible paper silhouette has no area");
    const double fraction = cv::countNonZero(paper) / double(cv::countNonZero(region));
    return {boundary,
            .70,
            1.,
            {{"method", "observed target-paper silhouette"},
             {"refinement_failure", refinement_failure},
             {"segmentation_fallback_reason", segmentation_failure},
             {"printed_area_added", printed_added},
             {"foreground_fraction", fraction},
             {"frame_filled", cv::countNonZero(paper) > gray.total() * .995},
             {"target_region_restricted", target != nullptr},
             {"silhouette_side_evidence", side_evidence},
             {"confidence", .70},
             {"uncertainty_px", 1.}},
            Points{},
            std::move(measured)};
}

std::optional<PaperOutline> sheetBelow(const cv::Mat &image, const PaperOutline &found) {
    const double area = polygonArea(found.boundary), frame = double(image.total());
    if (found.boundary.size() < 3 || area >= frame / 6.)
        return std::nullopt;
    const auto gray = grayscale(image);
    const auto slip = filledPolygonMask(image.size(), roundedPolygon(found.boundary));
    cv::Mat around;
    const int reach = std::max(3, cvRound(std::min(image.rows, image.cols) * .03));
    detail::dilate(slip, around,
                   cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * reach + 1, 2 * reach + 1}));
    const auto ring = sampleContours(around);
    Points seeds;
    for (std::size_t i = 0; i < ring.size(); i += std::max<std::size_t>(1, ring.size() / 96))
        if (ring[i].x >= 0 && ring[i].y >= 0 && ring[i].x < image.cols && ring[i].y < image.rows)
            seeds.push_back(ring[i]);
    if (seeds.size() < 30)
        return std::nullopt;
    cv::Mat sheet;
    try {
        sheet = selectComponent(foregroundMask(image, gray, seeds), seeds);
    } catch (const PaperAreaNotFound &) {
        return std::nullopt;
    }
    const int border = cv::countNonZero(sheet.row(0)) +
                       cv::countNonZero(sheet.row(image.rows - 1)) +
                       cv::countNonZero(sheet.col(0)) + cv::countNonZero(sheet.col(image.cols - 1));
    if (cv::countNonZero(sheet) < 4. * area ||
        cv::countNonZero(slip & sheet) < .95 * cv::countNonZero(slip) ||
        border > image.rows + image.cols)
        return std::nullopt;
    const double fraction = cv::countNonZero(sheet) / frame;
    return PaperOutline{contourPoints(sheet),
                        .75,
                        std::max(2., std::min(image.rows, image.cols) * .002),
                        {{"method", "observed sheet under the target's paper"},
                         {"target_paper_on_sheet", area / frame},
                         {"foreground_fraction", fraction},
                         {"frame_filled", fraction > .995},
                         {"confidence", .75}},
                        Points{},
                        {}};
}
} // namespace

PaperOutline detectPhysicalPage(const cv::Mat &image, const PageModel &target,
                                const std::vector<PageModel> &other_pages,
                                const FitCheckpoint &checkpoint) {
    if (checkpoint)
        checkpoint();
    if (std::min(image.rows, image.cols) < 2)
        return detectPhysicalPage(image);
    PaperOutline found;
    try {
        found = detectPaperOutline(image, &target, other_pages, checkpoint);
    } catch (const PaperAreaNotFound &error) {
        found = silhouetteFallback(image, &target, other_pages, error.what(), checkpoint);
    }
    if (!other_pages.empty())
        return found;
    auto sheet = sheetBelow(image, found);
    if (!sheet)
        return found;
    const json share = sheet->diagnostics.at("target_paper_on_sheet");
    const auto onSheet = [&](PaperOutline page) {
        page.content_boundary =
            found.content_boundary.size() >= 3 ? found.content_boundary : found.boundary;
        page.diagnostics["target_paper_on_sheet"] = share;
        return page;
    };
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const auto extent =
        extentWith({infinity, infinity, -infinity, -infinity}, target.inverse(sheet->boundary));
    const double width = extent[2] - extent[0], height = extent[3] - extent[1];
    if (!(width > 0.) || !(height > 0.))
        return onSheet(std::move(*sheet));
    PageModel widened = target;
    widened.music_bounds = {extent[0] + .05 * width, extent[1] + .05 * height,
                            extent[2] - .05 * width, extent[3] - .05 * height};
    try {
        return onSheet(detectPaperOutline(image, &widened, {}, checkpoint));
    } catch (const PaperAreaNotFound &) {
        return onSheet(std::move(*sheet));
    }
}
PaperOutline detectPhysicalPage(const cv::Mat &image) {
    if (!image.empty() && std::min(image.rows, image.cols) < 2) {
        const auto gray = grayscale(image);
        double maximum = 0.;
        cv::minMaxLoc(gray, nullptr, &maximum);
        if (maximum < 8.)
            fail("no observable paper area");
        return {{{0., 0.},
                 {double(image.cols - 1), 0.},
                 {double(image.cols - 1), double(image.rows - 1)},
                 {0., double(image.rows - 1)}},
                1.,
                0.,
                {{"method", "complete tiny image"}, {"frame_filled", true}},
                Points{},
                {}};
    }
    try {
        return detectPaperOutline(image, nullptr, {});
    } catch (const PaperAreaNotFound &error) {
        return silhouetteFallback(image, nullptr, {}, error.what());
    }
}
namespace detail {
namespace {
struct CoverRow {
    cv::Rect2d box;
    int letters;
};
std::vector<CoverRow> coverRows(const cv::Mat &mask, const cv::Mat &gray, const PageModel &model,
                                const cv::Rect &label) {
    cv::Mat components, stats, centers;
    const int n = cv::connectedComponentsWithStats(mask, components, stats, centers);
    const double unit = std::min(mask.rows, mask.cols);
    std::vector<cv::Rect2d> glyphs;
    for (int i = 1; i < n; ++i) {
        const auto box = componentBox(stats, i);
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (box.height < .014 * unit || box.height > .065 * unit || box.width < .18 * box.height ||
            box.width > 1.8 * box.height || area < .13 * box.area() || area > .9 * box.area() ||
            !(box & label).empty())
            continue;
        const int pad = box.height / 3;
        auto surroundings = (box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) &
                            cv::Rect(0, 0, mask.cols, mask.rows);
        if (cv::mean(gray(surroundings))[0] > 155.)
            continue;
        const auto corners = model.inverse(
            perimeter({double(box.x), double(box.y), double(box.br().x), double(box.br().y)}, 1));
        cv::Point2d lo = corners.front(), hi = lo;
        for (const auto &p : corners) {
            if (!finite(p))
                return {};
            lo.x = std::min(lo.x, p.x);
            lo.y = std::min(lo.y, p.y);
            hi.x = std::max(hi.x, p.x);
            hi.y = std::max(hi.y, p.y);
        }
        if (lo.x < hi.x && lo.y < hi.y)
            glyphs.emplace_back(lo, hi);
    }
    if (glyphs.size() < 9 || glyphs.size() > 300)
        return {};
    std::sort(glyphs.begin(), glyphs.end(), [](const auto &a, const auto &b) { return a.x < b.x; });
    std::vector<CoverRow> rows;
    for (const auto &g : glyphs) {
        auto line = g;
        int letters = 1;
        for (const auto &q : glyphs) {
            if (q.x < line.br().x - .1 * g.height || q.x > line.br().x + 3.5 * g.height ||
                std::abs(q.height - g.height) > .35 * g.height ||
                std::abs(q.br().y - g.br().y) > .24 * g.height)
                continue;
            line |= q;
            ++letters;
        }
        if (letters < 4 || line.width < 3. * g.height)
            continue;
        auto found = std::find_if(rows.begin(), rows.end(),
                                  [&](auto &r) { return !(r.box & line).empty(); });
        if (found == rows.end())
            rows.push_back({line, letters});
        else if (letters > found->letters)
            *found = {line, letters};
    }
    return rows;
}

double coverEdge(const cv::Mat &image, const PageModel &model, cv::Rect2d marks, int side,
                 double unit) {
    const bool vertical = side % 2 == 0;
    const double sign = side < 2 ? -1. : 1.;
    const auto corner = side < 2 ? marks.tl() : marks.br();
    const double edge = vertical ? corner.x : corner.y;
    const int size = std::max(3, cvRound(std::min(image.rows, image.cols) * .003));
    const auto sample = [&](double x, double y) {
        const auto point = model.forward({x, y});
        if (!(point.x >= size && point.y >= size && point.x <= image.cols - size - 1 &&
              point.y <= image.rows - size - 1))
            return cv::Vec4d();
        const cv::Rect box(cvRound(point.x) - size, cvRound(point.y) - size, 2 * size + 1,
                           2 * size + 1);
        cv::Scalar mean, dev;
        cv::meanStdDev(image(box), mean, dev);
        return cv::Vec4d(mean[0], mean[1], mean[2], dev[1]);
    };
    double best = .65, position = 0.;
    for (int k = 3; k <= 92; ++k) {
        const double distance = .004 * k;
        std::vector<double> scores;
        scores.reserve(28);
        for (int j = 0; j < 28; ++j) {
            const double f = (j + .5) / 28.;
            const auto along = marks.tl() + cv::Point2d(marks.width * f, marks.height * f);
            const auto cross = [&](double t) {
                const double x = edge + sign * t * unit;
                return vertical ? sample(x, along.y) : sample(along.x, x);
            };
            const auto a = cross(distance - .012), b = cross(distance + .012);
            if (a[3] == 0. || b[3] == 0.)
                continue;
            const auto diff = a - b;
            const double change = std::abs(diff[0]) + std::abs(diff[1]) + std::abs(diff[2]);
            const double texture = std::clamp((a[3] - b[3]) / (a[3] + b[3]), -.5, .5);
            scores.push_back(std::min(2., change / 65.) + 2. * texture);
        }
        if (scores.size() < 21)
            continue;
        const double score = std::min(1.85, upperMedianOrZero(std::move(scores))) - distance;
        if (score > best) {
            best = score;
            position = distance;
            if (best >= 1.85 - distance)
                break;
        }
    }
    return edge + sign * unit * std::max(.006, position - .032);
}
} // namespace

bool supportBehindLabel(PaperOutline &outline, const Points &clipped, const cv::Mat &gray) {
    const auto before = cv::boundingRect(roundedPolygon(outline.boundary));
    const auto after = cv::boundingRect(roundedPolygon(clipped));
    if (after.empty() || after.width >= .46 * after.height || after.width >= .63 * before.width ||
        after.height <= .8 * before.height || after.x < before.x + .06 * before.width ||
        after.br().x > before.br().x - .06 * before.width)
        return false;
    if (outline.diagnostics.contains("target_paper_on_sheet"))
        return true;
    const int side = std::min(gray.cols, gray.rows);
    if (side < 900 || gray.type() != CV_8U)
        return false;
    std::vector<int> levels;
    for (int y = side / 100; y < gray.rows; y += side / 50)
        for (int x = side / 100; x < gray.cols; x += side / 50)
            levels.push_back(gray.at<uchar>(y, x));
    const double base = clampedRankQuantileOrNaN(levels, .5);
    const double light = clampedRankQuantileOrNaN(levels, .99);
    if (base > 64. || light < base + 105.)
        return false;
    const int reach = cvRound(.011 * side) | 1;
    const auto kernel = cv::getStructuringElement(cv::MORPH_RECT, {reach, reach});
    const auto regions = [&](double threshold) {
        cv::Mat mask;
        cv::threshold(gray, mask, threshold, 255., cv::THRESH_BINARY);
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        return contours;
    };
    std::vector<cv::Point> hull;
    for (const auto &c : regions(base + 70.)) {
        const auto box = cv::boundingRect(c);
        if (box.area() < .22 * gray.total() || box.area() > .68 * gray.total() || box.x <= reach ||
            box.y <= reach || box.br().x >= gray.cols - reach || box.br().y >= gray.rows - reach ||
            box.x > after.x - .1 * side || box.br().x < after.br().x + .1 * side ||
            cv::contourArea(c) < .65 * box.area())
            continue;
        cv::convexHull(c, hull);
        if (cv::contourArea(hull) > .87 * box.area())
            break;
        hull.clear();
    }
    if (hull.empty())
        return false;
    for (const auto &c : regions(base + .9 * (light - base))) {
        const auto box = cv::boundingRect(c);
        if (box.area() < .04 * gray.total() || box.area() > .25 * gray.total() ||
            box.width < .85 * after.width || cv::contourArea(c) < .7 * box.area() ||
            std::abs(box.x + .5 * box.width - after.x - .5 * after.width) > .14 * side)
            continue;
        const int pad = std::min(box.width, box.height) / 10;
        const auto inner = box + cv::Point(pad, pad) - cv::Size(2 * pad, 2 * pad);
        if (cv::countNonZero(gray(inner) < base + 65.) < .003 * inner.area() ||
            !std::all_of(c.begin(), c.end(),
                         [&](cv::Point p) { return cv::pointPolygonTest(hull, p, true) > reach; }))
            continue;
        auto inside = filledPolygonMask(gray.size(), hull);
        const int inset = cvRound(.055 * side);
        cv::erode(inside, inside,
                  cv::getStructuringElement(cv::MORPH_RECT, {inset * 2 + 1, inset * 2 + 1}));
        cv::drawContours(inside, std::vector<std::vector<cv::Point>>{c}, 0, 255, cv::FILLED);
        outline.boundary.assign(hull.begin(), hull.end());
        outline.content_boundary = contourPoints(inside);
        outline.observed_mask.release();
        outline.diagnostics["label_on_backing"] = true;
        return true;
    }
    return false;
}

std::optional<PaperOutline> colorArtwork(const cv::Mat &image) {
    const int w = image.cols, h = image.rows;
    if (image.type() != CV_8UC3 || w < 600 || h < w || h > 2 * w)
        return {};
    struct Cell {
        int dark = 0, light = 0;
    };
    std::array<std::array<Cell, 10>, 10> cells{};
    std::array<int, 3> ground{};
    std::array<std::array<int, 4>, 3> accents{};
    int dark = 0, light = 0, color = 0;
    constexpr int samples = 300;
    constexpr int count = samples * samples;
    for (int j = 0; j < samples; ++j) {
        const auto *row = image.ptr<cv::Vec3b>((2 * j + 1) * h / (2 * samples));
        for (int i = 0; i < samples; ++i) {
            const auto v = row[(2 * i + 1) * w / (2 * samples)];
            const int low = std::min({v[0], v[1], v[2]}), high = std::max({v[0], v[1], v[2]});
            const int value = (v[0] + 5 * v[1] + 2 * v[2]) / 8;
            auto &cell = cells[j * 10 / samples][i * 10 / samples];
            const int channel = v[0] == high ? 0 : v[1] == high ? 1 : 2;
            color += high - low >= 32;
            if (high > 110 && high > 2 * std::max(v[(channel + 1) % 3], v[(channel + 2) % 3]))
                ++accents[channel][(j >= samples / 2) * 2 + (i >= samples / 2)];
            if (value < 94) {
                ++cell.dark;
                ++dark;
                if (high - low >= 24 && high > 34)
                    ++ground[channel];
            } else if (value > 145) {
                ++cell.light;
                ++light;
            }
        }
    }
    if (dark < .18 * count || light < .05 * count || color < .18 * count)
        return {};
    std::array<double, 4> box{0., 0., w - 1., h - 1.};
    const auto peak = std::max_element(ground.begin(), ground.end());
    const auto partial = [&] {
        constexpr int area = count / 100;
        int pattern = 0;
        for (int y = 1; y < 9; ++y)
            for (int x = 1; x < 9; ++x) {
                const auto &cell = cells[y][x];
                if (cell.light > .035 * area)
                    return false;
                pattern += cell.dark > .20 * area && cell.dark < .94 * area;
            }
        if (pattern < 28)
            return false;
        const auto margins = [&](bool columns) {
            int first = 0, last = 0;
            for (int i = 1; i < 9; ++i) {
                first += (columns ? cells[i].front() : cells.front()[i]).light > .10 * area;
                last += (columns ? cells[i].back() : cells.back()[i]).light > .10 * area;
            }
            return std::max(first, last) >= 7 && std::min(first, last) == 0;
        };
        return margins(false) && margins(true);
    };
    if (*peak > .56 * count && !partial()) {
        const int channel = int(peak - ground.begin());
        for (int n : accents[channel])
            if (n < .002 * count)
                return {};
        const auto field = [&](const cv::Vec3b &v) {
            const int first = v[(channel + 1) % 3], second = v[(channel + 2) % 3];
            return v[channel] > 32 && v[channel] * .7 > std::max(first, second) &&
                   v[channel] >= std::min(first, second) + 20 && v[channel] < 176;
        };
        std::array<int, 4> inset{};
        for (int side = 0; side < 4; ++side) {
            const bool column = side < 2;
            const int depth = column ? w : h, length = column ? h : w;
            std::vector<double> ends;
            for (int i = length / 10; i < length * 9 / 10; i += std::max(1, length / 200)) {
                int run = 0;
                const int limit = std::max(4, depth / 400);
                for (int j = 0; j < depth / 10; ++j) {
                    const int at = side % 2 ? depth - 1 - j : j;
                    const auto v = column ? image.at<cv::Vec3b>(i, at) : image.at<cv::Vec3b>(at, i);
                    run = field(v) ? run + 1 : 0;
                    if (run == limit) {
                        ends.push_back(j + 1 - limit);
                        break;
                    }
                }
            }
            if (ends.size() < 100 || sortedInterpolatedQuantileOrZero(ends, .8) -
                                             sortedInterpolatedQuantileOrZero(ends, .2) >
                                         .016 * depth)
                return {};
            const int edge = cvRound(sortedInterpolatedQuantileOrZero(ends, .1));
            inset[side] = edge < depth / 70 ? 0 : std::max(0, edge - 2);
        }
        box = {double(inset[0]), double(inset[2]), double(w - 1 - inset[1]),
               double(h - 1 - inset[3])};
    } else if (*peak <= .56 * count) {
        if (light < .25 * count)
            return {};
        const auto mixed = [](Cell cell) {
            return std::min(cell.light, cell.dark) >= .03 * count / 100;
        };
        std::array<int, 4> contacts{};
        for (int i = 0; i < 10; ++i) {
            contacts[0] += mixed(cells[i].front());
            contacts[1] += mixed(cells[i].back());
            contacts[2] += mixed(cells.front()[i]);
            contacts[3] += mixed(cells.back()[i]);
        }
        if (*std::min_element(contacts.begin(), contacts.end()) < 5 ||
            std::accumulate(contacts.begin(), contacts.end(), 0) < 30)
            return {};
    }
    PaperOutline paper;
    paper.boundary = perimeter(box, 128);
    paper.content_boundary = paper.boundary;
    paper.confidence = .9;
    paper.uncertainty_px = 0.;
    paper.diagnostics = {{"source", "color artwork across the sheet"}, {"scanned_artwork", true}};
    return paper;
}

std::optional<PaperOutline> framedPrint(const cv::Mat &gray) {
    const int w = gray.cols, h = gray.rows;
    if (gray.type() != CV_8U || w < 800 || h < w || h > 2 * w)
        return {};
    const int depth = h / 40;
    std::vector<double> tones;
    for (int y = h / 20; y < h - h / 20; y += std::max(1, h / 100))
        for (int x = w / 20; x < w - w / 20; x += std::max(1, w / 100))
            tones.push_back(gray.at<uchar>(y, x));
    const double base = rankQuantileOrZero(tones, .7);
    if (base < 107 || rankQuantileOrZero(tones, .9) - rankQuantileOrZero(tones, .55) > 30)
        return {};
    const double level = base > 240 ? 130 : base - 50;
    int last = -1, widest = 0;
    for (int y = 0; y < depth; ++y) {
        const auto *row = gray.ptr<uchar>(y);
        const int n = int(std::count_if(row, row + w, [&](uchar v) { return v < level; }));
        widest = std::max(widest, n);
        if (n > .10 * w)
            last = y;
    }
    const bool rim = widest > .60 * w && last >= 2 && last < depth - 1;
    const auto quiet = [&](int x) {
        auto strip = gray(cv::Rect(x, h / 18, w / 50, h - 2 * (h / 18)));
        return cv::countNonZero(strip < level) < (rim ? .13 : .001) * strip.total();
    };
    if (!quiet(0) || !quiet(w - w / 50))
        return {};
    if (!rim &&
        (last >= 0 || cv::countNonZero(gray.rowRange(h - depth, h) < level) > .002 * depth * w))
        return {};
    cv::Mat ink;
    cv::threshold(gray, ink, level, 255, cv::THRESH_BINARY_INV);
    int top = 0;
    if (rim) {
        top = last + 1;
        const int end = top + h / 45;
        while (top < end && cv::countNonZero(ink.row(top).colRange(w / 12, w - w / 12)) > .002 * w)
            ++top;
        if (top == end || cv::countNonZero(ink(cv::Rect(w / 12, top, w - 2 * (w / 12), h / 70))) >
                              .002 * w * h / 70)
            return {};
    }
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(ink, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::Rect print;
    cv::Rect details;
    bool frame = false, left = false, right = false, illustration = false;
    int ornaments = 0, glyphs = 0;
    const double area = double(w) * h;
    for (const auto &c : contours) {
        auto r = cv::boundingRect(c);
        if (r.y < top || r.x < .025 * w || r.br().x > .975 * w || r.height < .002 * h)
            continue;
        const double enclosed = cv::contourArea(c);
        if (r.height >= .004 * h && (enclosed >= .0000025 * area || r.height > .010 * h))
            details |= r;
        if (enclosed < .000012 * area)
            continue;
        print |= r;
        if (r.height > .60 * h && r.width > .44 * w)
            frame = true;
        if (r.height > .54 * h && r.width < .07 * w) {
            left |= r.x < w / 4;
            right |= r.x > w * 3 / 4;
        }
        if (r.height > .16 * h && r.width > .14 * w && enclosed > .0025 * area) {
            ++ornaments;
            illustration |= enclosed > .065 * area;
        }
        if (r.height > .005 * h && r.height < .035 * h && r.width > .003 * w && r.width < .035 * w)
            ++glyphs;
    }
    if (print.height < .60 * h || print.width < .54 * w || (rim && print.y < top + h / 70))
        return {};
    if (rim ? !(frame || (left && right) || (glyphs >= 100 && print.width > .65 * w))
            : ornaments < 2 || !illustration)
        return {};
    print |= details;
    if (!rim &&
        (print.br().y > .977 * h || cv::countNonZero(ink(print)) < .94 * cv::countNonZero(ink)))
        return {};
    PaperOutline paper;
    paper.boundary = perimeter({0., double(top), double(w - 1), double(h - 1)}, 128);
    paper.content_boundary = perimeter(
        {double(print.x), double(print.y), double(print.br().x - 1), double(print.br().y - 1)},
        128);
    paper.confidence = .93;
    paper.uncertainty_px = 0.;
    paper.diagnostics = {{"source", "framed print on continuous paper"},
                         {"scanned_artwork", true},
                         {"scanner_rim", rim}};
    return paper;
}

bool denseFramedPrint(const cv::Mat &gray) {
    if (gray.type() != CV_8U || gray.cols < 800 || gray.rows < gray.cols)
        return false;
    const int step = std::max(1, gray.cols / 120);
    int dark = 0, total = 0;
    for (int y = step / 2; y < gray.rows; y += step) {
        const auto *row = gray.ptr<uchar>(y);
        for (int x = step / 2; x < gray.cols; x += step) {
            dark += row[x] < 128;
            ++total;
        }
    }
    return dark > .22 * total && dark < .68 * total && framedPrint(gray).has_value();
}

std::optional<PaperOutline> printedPlate(const cv::Mat &gray) {
    const int w = gray.cols, h = gray.rows;
    if (gray.type() != CV_8U || w < 600 || h < w || h > 2 * w)
        return {};
    int total = 0, dark = 0, gray_levels = 0;
    const int step = std::max(1, w / 120);
    for (int y = step / 2; y < h; y += step) {
        const auto *row = gray.ptr<uchar>(y);
        for (int x = step / 2; x < w; x += step) {
            ++total;
            dark += row[x] < 128;
            gray_levels += row[x] > 0 && row[x] < 255;
        }
    }
    if (gray_levels > .18 * total || dark < .2 * total ||
        (dark > .69 * total && dark < .79 * total))
        return {};
    const bool reverse = dark > .79 * total;
    cv::Mat ink;
    cv::threshold(gray, ink, 127., 255., reverse ? cv::THRESH_BINARY : cv::THRESH_BINARY_INV);
    PaperOutline paper;
    paper.boundary = perimeter({0., 0., double(w - 1), double(h - 1)}, 128);
    paper.confidence = .94;
    paper.uncertainty_px = 0.;
    if (reverse && cv::countNonZero(ink) < .0004 * gray.total()) {
        paper.diagnostics = {{"frame_filled", true}, {"light_print_scan", true}};
        return paper;
    }
    const cv::Rect inner(w / 5, h / 5, 3 * w / 5, 3 * h / 5);
    if (!reverse && cv::countNonZero(ink(inner)) < .12 * inner.area())
        return {};
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(ink, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::Rect print;
    bool panel = false, upper_panel = false;
    int uprights = 0;
    for (const auto &c : contours) {
        const auto box = cv::boundingRect(c);
        if (box.width < .006 * w || box.height < .006 * h)
            continue;
        const double area = cv::contourArea(c);
        if (area < .00004 * gray.total())
            continue;
        if (reverse) {
            if (box.height > .8 * h && box.width > .30 * w && box.x > .015 * w &&
                box.br().x < .985 * w)
                ++uprights;
        } else if (box.width > .87 * w && box.height > .38 * h && area > .3 * gray.total() &&
                   cv::countNonZero(ink(box)) < .93 * box.area()) {
            panel = true;
        }
        if (box.width > .8 * w && box.y < .02 * h && box.height > .07 * h && box.height < .28 * h)
            upper_panel = true;
        print |= box;
    }
    if (reverse ? uprights < 2 || print.width < .75 * w
                : !panel || print.height < (upper_panel ? .72 : .86) * h)
        return {};
    paper.content_boundary = perimeter(
        {double(print.x), double(print.y), double(print.br().x - 1), double(print.br().y - 1)},
        128);
    paper.diagnostics = {{"source", "bilevel plate spanning the sheet"},
                         {"scanned_artwork", true},
                         {"negative", reverse}};
    return paper;
}

std::optional<PaperOutline> scannedArtwork(const cv::Mat &gray) {
    const int w = gray.cols, h = gray.rows;
    if (gray.type() != CV_8U || w < 800 || h < w || h > 2 * w)
        return {};
    const int depth = h / 40;
    int widest = 0, start = -1, end = 0;
    for (int y = 0; y < depth; ++y) {
        const auto *row = gray.ptr<uchar>(y);
        const int count = int(std::count_if(row, row + w, [](uchar v) { return v < 100; }));
        if (count < .83 * w)
            continue;
        if (start < 0)
            start = y;
        end = y + 1;
        widest = std::max(widest, count);
    }
    const bool rim =
        start >= 0 && widest >= .89 * w && end - start >= .0018 * w && end - start <= .018 * w;
    if (!rim) {
        int mixed = 0, black = 0, count = 0;
        for (int y = 8; y < h; y += 23)
            for (int x = 9; x < w; x += 29) {
                const int v = gray.at<uchar>(y, x);
                mixed += v > 0 && v < 255;
                black += v == 0;
                ++count;
            }
        if (mixed > 0 || black < .028 * count || black > .68 * count)
            return {};
    }
    const auto clear = [&](int x) {
        const auto strip = gray(cv::Rect(x, h / 25, w / 90, h * 9 / 10));
        return cv::countNonZero(strip < 100) < .004 * strip.total();
    };
    if (!clear(0) || !clear(w - w / 90))
        return {};
    std::vector<double> samples;
    for (int i = 1; i < 100; ++i)
        samples.push_back(gray.at<uchar>(h / 22, w * i / 100));
    const double tone = upperMedianOrZero(samples);
    const bool white = !rim || tone > 240 || (tone < 30 && cv::mean(gray.col(0))[0] > 246);
    if (!white &&
        (tone < 118 || rankQuantileOrZero(samples, .8) - rankQuantileOrZero(samples, .2) > 31.))
        return {};
    cv::Mat ink;
    cv::threshold(gray, ink, white ? 127. : tone - 45., 255., cv::THRESH_BINARY_INV);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(ink, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::Rect art, print;
    double enclosed = 0.;
    for (const auto &c : contours) {
        const auto r = cv::boundingRect(c);
        const bool large = r.width > .68 * w && r.height > .62 * h;
        if ((large || (!rim && r.width > .29 * w && r.height > .23 * h)) && r.x > .018 * w &&
            r.br().x < .982 * w && std::abs(r.x + r.br().x - w) < .19 * w &&
            r.area() > art.area()) {
            art = r;
            enclosed = cv::contourArea(c);
        }
        if (r.y >= depth && r.height > .003 * h && r.x > .009 * w && r.br().x < .991 * w &&
            cv::contourArea(c) > .000025 * gray.total())
            print |= r;
    }
    if (art.empty())
        return {};
    if (!rim) {
        const int inside = cv::countNonZero(ink(art));
        if (art.y < depth || art.br().y > h - depth || enclosed < .35 * art.area() ||
            inside < .11 * art.area() || inside > .78 * art.area() ||
            inside < .985 * cv::countNonZero(ink))
            return {};
    }
    print |= art;
    const bool joined = rim && art.y < end;
    if (rim && !joined &&
        (art.y < end + h / 100 ||
         cv::countNonZero(ink.rowRange(end + h / 250, std::min(art.y, 2 * depth))) >
             .02 * depth * w))
        return {};
    const int top = joined || !rim ? 0 : end + h / 200;
    const auto inset = [&](bool right) {
        if (white)
            return 0;
        std::vector<double> profile;
        const int n = w / 25;
        for (int i = 0; i < n; ++i) {
            samples.clear();
            const int x = right ? w - 1 - i : i;
            for (int j = 1; j < 50; ++j)
                samples.push_back(gray.at<uchar>(h * j / 50, x));
            profile.push_back(upperMedianOrZero(samples));
        }
        const double base =
            upperMedianOrZero(std::vector<double>(profile.begin() + n * 3 / 4, profile.end()));
        for (int i = n * 3 / 4; i >= 0; --i)
            if (profile[i] > base + 12.)
                return i + std::max(2, w / 400);
        return 0;
    };
    const int left = inset(false), right = w - 1 - inset(true);
    if (left >= print.x || right < print.br().x || top > print.y)
        return {};
    PaperOutline paper;
    paper.boundary = perimeter({double(left), double(top), double(right), double(h - 1)}, 128);
    paper.content_boundary = perimeter(
        {double(print.x), double(print.y), double(print.br().x - 1), double(print.br().y - 1)},
        128);
    paper.confidence = .94;
    paper.uncertainty_px = 0.;
    paper.diagnostics = {{"source", "continuous artwork inside scan margins"},
                         {"scanned_artwork", true},
                         {"joined_to_frame", joined},
                         {"scanner_rim", rim}};
    return paper;
}

void protectMarginType(const cv::Mat &image, PaperOutline &paper) {
    if (image.type() != CV_8UC3 || paper.boundary.size() < 4)
        return;
    auto outline = roundedPolygon(paper.boundary);
    const auto box = cv::boundingRect(outline) & cv::Rect({}, image.size());
    const int side = std::min(box.width, box.height);
    if (side < 600)
        return;
    const int inset = side / 10;
    const cv::Rect inner = box + cv::Point(inset, inset) - cv::Size(2 * inset, 2 * inset);
    cv::Mat hsv;
    cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);
    std::array<int, 180> counts{};
    const int gap = std::max(4, side / 100);
    for (int y = inner.y; y < inner.br().y; y += 2) {
        const auto *row = hsv.ptr<cv::Vec3b>(y);
        for (int x = inner.x; x < inner.br().x; x += 2) {
            const auto p = row[x];
            if (p[1] < 155 || p[2] < 70)
                continue;
            const auto paper_nearby = [&](const cv::Vec3b &q) {
                return q[2] >= p[2] + 20 && q[1] + 50 < p[1];
            };
            if (paper_nearby(row[x - gap]) || paper_nearby(row[x + gap]) ||
                paper_nearby(hsv.at<cv::Vec3b>(y - gap, x)) ||
                paper_nearby(hsv.at<cv::Vec3b>(y + gap, x)))
                ++counts[p[0]];
        }
    }
    const int hue = std::max_element(counts.begin(), counts.end()) - counts.begin();
    const auto related = [hue](int h) {
        const int difference = std::abs(h - hue);
        return std::min(difference, 180 - difference) <= 6;
    };
    int support = 0;
    for (int h = 0; h < 180; ++h)
        if (related(h))
            support += counts[h];
    if (support < .0015 * inner.area() || support > .045 * inner.area())
        return;
    const auto region =
        (box + cv::Size(2 * gap, 2 * gap) - cv::Point(gap, gap)) & cv::Rect({}, image.size());
    cv::Mat mask = cv::Mat::zeros(region.size(), CV_8U);
    for (int y = 0; y < region.height; ++y) {
        const auto *row = hsv.ptr<cv::Vec3b>(y + region.y) + region.x;
        auto *ink = mask.ptr<uchar>(y);
        for (int x = 0; x < region.width; ++x)
            if (row[x][1] >= 136 && row[x][2] >= 60 && related(row[x][0]))
                ink[x] = 255;
    }
    hsv.release();
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
    std::vector<std::vector<cv::Point>> marks;
    cv::findContours(mask, marks, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, region.tl());
    std::vector<cv::Rect> letters;
    for (const auto &mark : marks) {
        const auto b = cv::boundingRect(mark);
        if (b.height < .006 * side || b.height > .055 * side || b.width < .12 * b.height ||
            b.width > 2.4 * b.height || cv::contourArea(mark) < .13 * b.area())
            continue;
        const double d = cv::pointPolygonTest(outline, .5 * (b.tl() + b.br()), true);
        if (d > 0. && d < .055 * side)
            letters.push_back(b);
    }
    if (letters.size() < 3 || letters.size() > 120)
        return;
    const int pad = std::max(2, side / 700);
    const cv::Rect limits(0, 0, image.cols - 1, image.rows - 1);
    for (const auto &b : letters) {
        const auto aligned = [&](cv::Rect peer) {
            return std::abs(peer.x - b.x) < 6 * b.height &&
                   std::abs(peer.br().y - b.br().y) < .26 * b.height &&
                   std::abs(peer.height - b.height) < .4 * b.height;
        };
        if (std::count_if(letters.begin(), letters.end(), aligned) < 3)
            continue;
        const auto mark = (b + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) & limits;
        paper.diagnostics["margin_type"].push_back({mark.x, mark.y, mark.width, mark.height});
        outline.insert(outline.end(),
                       {mark.tl(), {mark.x, mark.br().y}, mark.br(), {mark.br().x, mark.y}});
    }
    if (paper.diagnostics.contains("margin_type")) {
        std::vector<cv::Point> hull;
        cv::convexHull(outline, hull);
        paper.boundary.assign(hull.begin(), hull.end());
    }
}

std::optional<PaperOutline> darkSheet(const cv::Mat &gray, const PageModel &model,
                                      const DocumentEvidence &evidence) {
    if (evidence.text_baselines.size() < 3 || evidence.reference_boundary != "paper edges" ||
        evidence.physical_page_edges.size() != 4 || gray.type() != CV_8U || gray.empty())
        return {};
    std::array<double, 4> edges;
    std::array<double, 4> spans;
    for (int i = 0; i < 4; ++i) {
        const auto found = evidence.physical_page_edges.find(side_names[i]);
        if (found == evidence.physical_page_edges.end() || found->second.size() < 20)
            return {};
        std::vector<double> along, across;
        for (const auto &p : model.inverse(found->second)) {
            if (!finite(p))
                return {};
            along.push_back(i % 2 ? p.x : p.y);
            across.push_back(i % 2 ? p.y : p.x);
        }
        spans[i] = clampedRankQuantileOrNaN(along, .95) - clampedRankQuantileOrNaN(along, .05);
        edges[i] = clampedRankQuantileOrNaN(across, i < 2 ? .95 : .05);
    }
    const double w = edges[2] - edges[0], h = edges[3] - edges[1];
    if (!(w > 0. && h > 0.))
        return {};
    for (const auto &line : evidence.text_baselines)
        for (const auto &p : model.inverse(line))
            if (!(p.x > edges[0] && p.x < edges[2] && p.y > edges[1] && p.y < edges[3]))
                return {};
    int changes = 0, dark = 0;
    const auto sample = [&](double x, double y) {
        const auto q = model.forward(cv::Point2d(x, y));
        if (!(q.x >= 0 && q.x < gray.cols && q.y >= 0 && q.y < gray.rows))
            return -1;
        return int(gray.at<uchar>(int(q.y), int(q.x)));
    };
    for (int i = 0; i < 4; ++i) {
        if (spans[i] < .65 * (i % 2 ? w : h))
            return {};
        int transitions = 0;
        for (int j = 1; j < 40; ++j) {
            const auto probe = [&](double t) {
                const double d = (i < 2 ? t : -t) * std::min(w, h);
                return i % 2 ? sample(edges[0] + j * w / 40., edges[i] + d)
                             : sample(edges[i] + d, edges[1] + j * h / 40.);
            };
            const int inside = probe(.025), outside = probe(-.035);
            if (inside < 0)
                return {};
            transitions += outside > inside + 35;
            dark += inside < 112;
        }
        changes += transitions >= 24;
    }
    if (changes < 3 || dark < 115)
        return {};
    PaperOutline result;
    result.boundary = model.forward(perimeter(edges, 64));
    for (const auto &p : result.boundary)
        if (!(p.x >= 0 && p.x < gray.cols && p.y >= 0 && p.y < gray.rows))
            return {};
    result.confidence = .9;
    result.uncertainty_px = .004 * std::min(gray.cols, gray.rows);
    result.diagnostics = {{"source", "light print on a measured dark sheet"},
                          {"dark_sheet", true},
                          {"contrasting_edges", changes}};
    return result;
}

std::optional<PaperOutline> labeledCover(const cv::Mat &image, const cv::Mat &gray,
                                         const PageModel &model) {
    const int side = std::min(image.cols, image.rows);
    if (image.type() != CV_8UC3 || gray.type() != CV_8U || side < 900 ||
        image.size() != gray.size())
        return {};
    std::vector<int> samples;
    for (int y = side / 100; y < gray.rows; y += side / 50)
        for (int x = side / 100; x < gray.cols; x += side / 50)
            samples.push_back(gray.at<uchar>(y, x));
    const double base = clampedRankQuantileOrNaN(samples, .5);
    if (base > 112. || std::count_if(samples.begin(), samples.end(), [&](int p) {
                           return p > std::max(115., base + 85.);
                       }) < .045 * samples.size())
        return {};
    const auto close = [&](cv::Mat &m, double scale) {
        const int n = cvRound(side * scale) | 1;
        cv::morphologyEx(m, m, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {n, n}));
    };
    cv::Mat mask;
    cv::Rect label;
    std::vector<cv::Point> hull;
    for (double contrast : {100., 32.}) {
        cv::inRange(image,
                    cv::Scalar(std::max(52., base + contrast), std::max(95., base + contrast * .8),
                               std::max(115., base + contrast)),
                    cv::Scalar::all(255), mask);
        close(mask, .007);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto &c : contours) {
            const auto box = cv::boundingRect(c);
            if (box.area() <= .05 * image.total() || box.area() >= .28 * image.total() ||
                cv::contourArea(c) <= .72 * box.area() || box.height <= .17 * side ||
                box.width <= .22 * side || box.x == 0 || box.y == 0 || box.br().x == image.cols ||
                box.br().y == image.rows || box.area() <= label.area())
                continue;
            const int pad = std::min(box.width, box.height) / 10;
            const cv::Rect inside(box.x + pad, box.y + pad, box.width - 2 * pad,
                                  box.height - 2 * pad);
            const int ink = cv::countNonZero(gray(inside) < base + 55.);
            if (ink >= .004 * inside.area() && ink <= .35 * inside.area()) {
                label = box;
                cv::convexHull(c, hull);
            }
        }
        if (!label.empty())
            break;
    }
    if (label.empty())
        return {};
    const double bright = std::max(125., base + 110.);
    for (int y = 0; y < image.rows; ++y) {
        const auto *src = image.ptr<cv::Vec3b>(y);
        auto *out = mask.ptr<uchar>(y);
        for (int x = 0; x < image.cols; ++x) {
            const auto p = src[x];
            out[x] = (p[2] > bright && p[1] > 80 && p[2] - p[0] > 70) ||
                             (p[0] > bright && p[1] > bright && p[2] > bright)
                         ? 255
                         : 0;
        }
    }
    close(mask, .002);
    const auto rows = coverRows(mask, gray, model, label);
    if (rows.size() < 2 || rows.size() > 8)
        return {};
    const auto a = model.inverse(cv::Point2d(image.cols * .25, image.rows * .5));
    const auto b = model.inverse(cv::Point2d(image.cols * .75, image.rows * .5));
    const double unit = (b.x - a.x) * 2. * side / image.cols;
    if (!(unit > 0.) || !std::isfinite(unit))
        return {};
    cv::Rect2d text = rows.front().box;
    int letters = 0;
    for (const auto &row : rows) {
        text |= row.box;
        letters += row.letters;
    }
    if (letters < 10 || text.height < .18 * unit || text.width < .25 * unit)
        return {};
    auto low = text.tl(), high = text.br();
    for (const auto &v : hull) {
        const auto p = model.inverse(cv::Point2d(v));
        if (!finite(p))
            return {};
        low.x = std::min(low.x, p.x);
        low.y = std::min(low.y, p.y);
        high.x = std::max(high.x, p.x);
        high.y = std::max(high.y, p.y);
    }
    const cv::Rect2d marks(low, high);
    if (marks.height < .5 * unit || marks.height > 1.85 * unit || marks.width < .34 * unit ||
        marks.width > unit)
        return {};
    std::array<double, 4> edges;
    for (int i = 0; i < 4; ++i)
        edges[i] = coverEdge(image, model, marks, i, unit);
    PaperOutline result;
    result.boundary = model.forward(perimeter(edges, 64));
    for (const auto &p : result.boundary)
        if (!(p.x >= 0 && p.x < image.cols && p.y >= 0 && p.y < image.rows))
            return {};
    result.content_boundary =
        model.forward(perimeter({marks.x - .005 * unit, marks.y - .005 * unit,
                                 marks.br().x + .005 * unit, marks.br().y + .005 * unit},
                                32));
    result.diagnostics = {{"method", "light lettering and a printed label"},
                          {"labeled_cover", true},
                          {"letter_count", letters},
                          {"letter_rows", rows.size()}};
    result.confidence = .9;
    return result;
}
} // namespace detail
} // namespace dewarper
