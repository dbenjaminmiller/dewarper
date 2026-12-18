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
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace dewarper {
namespace {
using Points = std::vector<cv::Point2d>;
using json = nlohmann::json;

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
void clearRowBeyond(cv::Mat &mask, int row, int column, bool right_side) {
    if (right_side)
        mask.row(row).colRange(column, mask.cols).setTo(0);
    else
        mask.row(row).colRange(0, column).setTo(0);
}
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
    for (int trial = 0; trial < 900; ++trial) {
        std::array<int, 3> picked{random_index(), random_index(), random_index()};
        std::sort(picked.begin(), picked.end());
        if (observations[picked[1]].x - observations[picked[0]].x <
                (running_max - running_min) * .08 ||
            observations[picked[2]].x - observations[picked[1]].x <
                (running_max - running_min) * .08)
            continue;
        cv::Mat system(3, 3, CV_64F), rhs(3, 1, CV_64F), solution;
        for (int i = 0; i < 3; ++i) {
            design.row(picked[i]).copyTo(system.row(i));
            rhs.at<double>(i) = response.at<double>(picked[i]);
        }
        if (!cv::solve(system, rhs, solution, cv::DECOMP_SVD))
            continue;
        std::vector<int> inliers;
        double error = 0.;
        for (auto ray : rays) {
            double predicted = 0.;
            for (int j = 0; j < 3; ++j)
                predicted += design.at<double>(ray.first, j) * solution.at<double>(j);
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
            std::vector<double> positions;
            positions.reserve(inliers.size());
            for (const auto index : inliers)
                positions.push_back(observations[index].y);
            std::sort(positions.begin(), positions.end());
            inward_key = bucket(inward * positions[(positions.size() - 1) / 2], coordinate_quantum);
            better = inliers.size() > best_inliers.size() ||
                     (inliers.size() == best_inliers.size() &&
                      (span_key > best_span_key ||
                       (span_key == best_span_key &&
                        (error_key < best_error_key ||
                         (error_key == best_error_key && inward_key > best_inward_key)))));
        }
        if (better) {
            best_inliers = std::move(inliers);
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
    cv::GaussianBlur(gray, smooth, {0, 0}, std::max(.8, std::min(gray.rows, gray.cols) * .0005));
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < columns; ++x) {
            auto p = target.forward({u0 + (u1 - u0) * x / (columns - 1.),
                                     bounds[1] + height * (.04 + .92 * y / (rows - 1.))});
            mapx.at<float>(y, x) = p.x;
            mapy.at<float>(y, x) = p.y;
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
PaperOutline detectPaperOutline(const cv::Mat &image, const PageModel *target,
                                const std::vector<PageModel> &others,
                                const FitCheckpoint &checkpoint = {}) {
    if (checkpoint)
        checkpoint();
    const auto gray = grayscale(image);
    const auto seeds = targetSeeds(target, gray.size());
    cv::Mat paper = selectComponent(foregroundMask(image, gray, seeds, !target), seeds);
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

using detail::componentBox;
cv::Point2d componentCentroid(const cv::Mat &centers, int label) {
    return {centers.at<double>(label, 0), centers.at<double>(label, 1)};
}

struct InkEvidence {
    cv::Mat normalized;
    cv::Mat ink;
    std::vector<double> paper_samples;
    double paper_brightness = 0.;
    bool light_ink = false;
    double noise = 0., ink_threshold = 0., fine_threshold = 0.;
};
InkEvidence extractInk(const cv::Mat &gray, const cv::Mat &allowed, const cv::Rect &paper_bounds) {
    InkEvidence result;
    auto &paper_samples = result.paper_samples;
    int sampling_step = std::max(1, std::min(gray.rows, gray.cols) / 128);
    const auto samplePaper = [&] {
        paper_samples.clear();
        for (int y = 0; y < gray.rows; y += sampling_step)
            for (int x = 0; x < gray.cols; x += sampling_step)
                if (allowed.at<uchar>(y, x))
                    paper_samples.push_back(gray.at<uchar>(y, x));
    };
    samplePaper();
    if (paper_samples.size() < 64 && sampling_step > 1) {
        sampling_step = 1;
        samplePaper();
    }
    const double paper_brightness = detail::sortedInterpolatedQuantileOrZero(paper_samples, .65);
    result.paper_brightness = paper_brightness;
    const int diameter =
        std::max(5, cvRound(std::min(paper_bounds.width, paper_bounds.height) / 100.)) | 1;
    const bool light_ink =
        paper_brightness < 110. &&
        detail::sortedInterpolatedQuantileOrZero(paper_samples, .998) > paper_brightness + 60.;
    result.light_ink = light_ink;
    cv::Mat normalized, background, contrast, ink, blurred, edge_contrast;
    if (light_ink)
        cv::bitwise_not(gray, normalized);
    else
        normalized = gray;
    detail::morphologyEx(normalized, background, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {diameter, diameter}));
    cv::subtract(background, normalized, contrast);
    cv::GaussianBlur(normalized, blurred, {0, 0},
                     std::max(1., std::min(paper_bounds.width, paper_bounds.height) / 800.));
    cv::subtract(blurred, normalized, edge_contrast);
    cv::Mat noise_smooth, noise_difference, fine_ink;
    cv::GaussianBlur(normalized, noise_smooth, {0, 0}, .8);
    cv::absdiff(normalized, noise_smooth, noise_difference);
    std::vector<double> noise_samples, background_lift_samples;
    for (int y = 0; y < gray.rows; y += sampling_step)
        for (int x = 0; x < gray.cols; x += sampling_step)
            if (allowed.at<uchar>(y, x)) {
                noise_samples.push_back(noise_difference.at<uchar>(y, x));
                background_lift_samples.push_back(contrast.at<uchar>(y, x));
            }
    const double noise = detail::sortedInterpolatedQuantileOrZero(noise_samples, .5) / .6745;
    const double ink_threshold =
        std::max(7., detail::sortedInterpolatedQuantileOrZero(background_lift_samples, .5) +
                         std::max(5., noise * 6.));
    const double fine_threshold = std::max(3., noise * 4.);
    cv::threshold(contrast, ink, ink_threshold, 255, cv::THRESH_BINARY);
    cv::threshold(edge_contrast, fine_ink, fine_threshold, 255, cv::THRESH_BINARY);
    cv::bitwise_or(ink, fine_ink, ink);
    cv::bitwise_and(ink, allowed, ink);
    result.normalized = normalized;
    result.ink = ink;
    result.noise = noise;
    result.ink_threshold = ink_threshold;
    result.fine_threshold = fine_threshold;
    return result;
}
int excludeEdgeOcclusions(const cv::Mat &image, const cv::Mat &allowed, const cv::Mat &distance,
                          const cv::Rect &paper_bounds, cv::Mat &ink) {
    int excluded_occlusions = 0;
    const cv::Mat occlusions =
        warmOcclusions(image, allowed, distance, paper_bounds, &excluded_occlusions);
    if (excluded_occlusions)
        ink.setTo(0, occlusions);
    return excluded_occlusions;
}
std::vector<cv::Rect> peripheralTraces(const cv::Mat &ink, const cv::Rect &paper_bounds,
                                       double resolution) {
    std::vector<cv::Rect> traces;
    for (const bool vertical : {false, true}) {
        cv::Mat joined, edge_labels, edge_stats, edge_centers;
        const int length = std::max(7, cvRound(100 * resolution)) | 1;
        const int thickness = std::max(3, cvRound(5 * resolution)) | 1;
        detail::morphologyEx(
            ink, joined, cv::MORPH_CLOSE,
            cv::Mat::ones(vertical ? length : thickness, vertical ? thickness : length, CV_8U));
        const int edge_count =
            cv::connectedComponentsWithStats(joined, edge_labels, edge_stats, edge_centers);
        for (int label = 1; label < edge_count; ++label) {
            const cv::Rect box = componentBox(edge_stats, label);
            const double across = vertical ? box.width : box.height;
            const double along = vertical ? box.height : box.width;
            const double page_along = vertical ? paper_bounds.height : paper_bounds.width;
            const double position =
                vertical ? (box.x + box.width / 2. - paper_bounds.x) / paper_bounds.width
                         : (box.y + box.height / 2. - paper_bounds.y) / paper_bounds.height;
            const double filled = edge_stats.at<int>(label, cv::CC_STAT_AREA) / double(box.area());
            if (along > page_along * .20 && across < along * .18 && filled < .25 &&
                (position < .18 || position > .82))
                traces.push_back(box);
        }
    }
    return traces;
}
int rejectIsolatedSpecks(int count, const cv::Mat &statistics, const cv::Mat &centers,
                         const cv::Mat &normalized, double resolution, double stock_brightness,
                         std::vector<bool> &accepted) {
    int rejected = 0;
    const double neighbor_radius = resolution * 35.;
    detail::DetectionSpatialIndex neighbors_by_position(neighbor_radius);
    for (int label = 1; label < count; ++label)
        if (accepted[label])
            neighbors_by_position.add(label, componentCentroid(centers, label));
    for (int label = 1; label < count; ++label) {
        if (!accepted[label])
            continue;
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        const cv::Rect box = componentBox(statistics, label);
        if (area >= resolution * resolution * 9. ||
            std::max(box.width, box.height) >= resolution * 8.)
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        bool nearby_letter = false;
        int neighbors = 0;
        const cv::Rect2d neighborhood(center.x - neighbor_radius, center.y - neighbor_radius,
                                      neighbor_radius * 2., neighbor_radius * 2.);
        for (const auto other_index : neighbors_by_position.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other == label || !accepted[other])
                continue;
            if (cv::norm(center - componentCentroid(centers, other)) <= neighbor_radius) {
                ++neighbors;
                nearby_letter = nearby_letter || statistics.at<int>(other, cv::CC_STAT_AREA) >=
                                                     resolution * resolution * 6.;
            }
        }
        if (nearby_letter || neighbors >= 2)
            continue;
        double darkest = 255.;
        cv::minMaxLoc(normalized(box), &darkest, nullptr);
        if (darkest > stock_brightness * .25) {
            accepted[label] = false;
            ++rejected;
        }
    }
    return rejected;
}
int rejectMarginMarks(int count, const cv::Mat &statistics, const cv::Mat &centers,
                      const cv::Mat &labels, const cv::Mat &normalized, const cv::Mat &distance,
                      const cv::Rect &paper_bounds, double resolution, double stock_brightness,
                      double touch_limit, std::vector<bool> &accepted) {
    const double band =
        std::max(resolution * 20., .08 * std::min(paper_bounds.width, paper_bounds.height));
    const double substantial = resolution * resolution * 9.;
    std::vector<double> darkness;
    for (int label = 1; label < count; ++label) {
        if (!accepted[label] || statistics.at<int>(label, cv::CC_STAT_AREA) < substantial)
            continue;
        double darkest = 255.;
        cv::minMaxLoc(normalized(componentBox(statistics, label)), &darkest, nullptr);
        darkness.push_back(darkest);
    }
    const double faint_limit =
        darkness.size() >= 8
            ? stock_brightness -
                  .5 * (stock_brightness - detail::sortedInterpolatedQuantileOrZero(darkness, .5))
            : stock_brightness * .85;
    const double neighbor_radius = resolution * 35.;
    detail::DetectionSpatialIndex neighbors_by_position(neighbor_radius);
    for (int label = 1; label < count; ++label)
        if (accepted[label] && statistics.at<int>(label, cv::CC_STAT_AREA) >= substantial)
            neighbors_by_position.add(label, componentCentroid(centers, label));
    int rejected = 0;
    for (int label = 1; label < count; ++label) {
        if (!accepted[label])
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        if (distance.at<float>(nearestPixel(center, distance.size())) > band)
            continue;
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        double darkest = 255.;
        cv::minMaxLoc(normalized(box), &darkest, nullptr);
        const bool faint = darkest > faint_limit || area < substantial;
        const bool vertical_side =
            std::min(center.x - paper_bounds.x, paper_bounds.br().x - center.x) <
            std::min(center.y - paper_bounds.y, paper_bounds.br().y - center.y);
        const double along = vertical_side ? box.height : box.width,
                     across = std::max(1, vertical_side ? box.width : box.height);
        const bool line_like =
            std::max(box.width, box.height) > 5. * std::max(1, std::min(box.width, box.height)) ||
            along > 3.5 * across;
        const bool thin =
            area <= .3 * box.area() && std::max(box.width, box.height) >= 8. * resolution;
        float nearest = std::numeric_limits<float>::infinity();
        if (touch_limit >= 0.)
            for (int y = box.y; y < box.y + box.height; ++y)
                for (int x = box.x; x < box.x + box.width; ++x)
                    if (labels.at<int>(y, x) == label)
                        nearest = std::min(nearest, distance.at<float>(y, x));
        const bool touching = nearest <= touch_limit && area < resolution * resolution * 400.;
        if (!faint && !line_like && !touching && !thin)
            continue;
        int neighbors = 0;
        const cv::Rect2d neighborhood(center.x - neighbor_radius, center.y - neighbor_radius,
                                      neighbor_radius * 2., neighbor_radius * 2.);
        for (const auto other_index : neighbors_by_position.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other != label && accepted[other] &&
                cv::norm(center - componentCentroid(centers, other)) <= neighbor_radius)
                ++neighbors;
        }
        if (!line_like && neighbors >= 2)
            continue;
        accepted[label] = false;
        ++rejected;
    }
    return rejected;
}
cv::Mat printLikeMarks(const cv::Mat &ink, const cv::Mat &normalized, double stock_brightness,
                       double resolution, int *count) {
    cv::Mat result = cv::Mat::zeros(ink.size(), CV_8U);
    *count = 0;
    cv::Mat labels, statistics, centers;
    const int components = cv::connectedComponentsWithStats(ink, labels, statistics, centers, 8);
    const double glyph = resolution * resolution * 9.;
    const double dark_limit = stock_brightness * .6;
    std::vector<bool> candidate(components, false);
    const double neighbor_radius = resolution * 35.;
    detail::DetectionSpatialIndex neighbors_by_position(neighbor_radius);
    for (int label = 1; label < components; ++label) {
        if (statistics.at<int>(label, cv::CC_STAT_AREA) < glyph)
            continue;
        const cv::Rect box = componentBox(statistics, label);
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        double darkest = 255.;
        cv::minMaxLoc(normalized(box), &darkest, nullptr, nullptr, nullptr, component);
        if (darkest > dark_limit)
            continue;
        candidate[label] = true;
        neighbors_by_position.add(label, componentCentroid(centers, label));
    }
    for (int label = 1; label < components; ++label) {
        if (!candidate[label])
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        int neighbors = 0;
        const cv::Rect2d neighborhood(center.x - neighbor_radius, center.y - neighbor_radius,
                                      neighbor_radius * 2., neighbor_radius * 2.);
        for (const auto other_index : neighbors_by_position.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other != label &&
                cv::norm(center - componentCentroid(centers, other)) <= neighbor_radius)
                ++neighbors;
        }
        if (neighbors < 3)
            continue;
        const cv::Rect box = componentBox(statistics, label);
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        result(box).setTo(255, component);
        ++*count;
    }
    return result;
}
int rejectEdgeFleckLines(int count, const cv::Mat &centers, const cv::Rect &paper_bounds,
                         double resolution, std::vector<bool> &accepted) {
    int rejected = 0;
    for (int side = 0; side < 4; ++side) {
        const bool vertical = side % 2 == 0;
        const bool lower = side < 2;
        const double edge_origin = vertical ? paper_bounds.x : paper_bounds.y;
        const double across_span = vertical ? paper_bounds.width : paper_bounds.height;
        const double along_span = vertical ? paper_bounds.height : paper_bounds.width;
        std::vector<cv::Point2f> edge_marks;
        std::vector<int> edge_labels;
        for (int label = 1; label < count; ++label) {
            if (!accepted[label])
                continue;
            const auto center = cv::Point2f(float(centers.at<double>(label, 0)),
                                            float(centers.at<double>(label, 1)));
            const double position = ((vertical ? center.x : center.y) - edge_origin) / across_span;
            if (lower ? position < .18 : position > .82) {
                edge_marks.push_back(center);
                edge_labels.push_back(label);
            }
        }
        if (edge_marks.size() < 8)
            continue;
        cv::Vec4f line;
        cv::fitLine(edge_marks, line, cv::DIST_HUBER, 0., .01, .01);
        if (std::abs(vertical ? line[0] : line[1]) > .18)
            continue;
        std::vector<double> distances, positions;
        for (auto center : edge_marks) {
            distances.push_back(
                std::abs((center.x - line[2]) * line[1] - (center.y - line[3]) * line[0]));
            positions.push_back(vertical ? center.y : center.x);
        }
        std::vector<double> coherent_positions;
        for (std::size_t i = 0; i < distances.size(); ++i)
            if (distances[i] <= resolution * 15.)
                coherent_positions.push_back(positions[i]);
        if (coherent_positions.size() < edge_marks.size() * .70 ||
            detail::sortedInterpolatedQuantileOrZero(coherent_positions, .95) -
                    detail::sortedInterpolatedQuantileOrZero(coherent_positions, .05) <
                along_span * .25 ||
            detail::sortedInterpolatedQuantileOrZero(distances, .5) > resolution * 5.)
            continue;
        for (std::size_t i = 0; i < edge_labels.size(); ++i)
            if (distances[i] <= resolution * 15.) {
                accepted[edge_labels[i]] = false;
                ++rejected;
            }
    }
    return rejected;
}
bool onlyBlankArtifacts(int count, const cv::Mat &statistics, const std::vector<bool> &accepted,
                        const cv::Mat &distance, const PaperOutline &paper,
                        const cv::Rect &paper_bounds, double resolution) {
    std::vector<cv::Point2d> interior_marks;
    bool substantial_mark = false;
    const double edge_guard = std::max(paper.uncertainty_px * 4.,
                                       std::min(paper_bounds.width, paper_bounds.height) * .08);
    for (int label = 1; label < count; ++label) {
        if (!accepted[label])
            continue;
        const cv::Rect box = componentBox(statistics, label);
        const cv::Point center(box.x + box.width / 2, box.y + box.height / 2);
        if (distance.at<float>(center) <= edge_guard)
            continue;
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area >= resolution * resolution * 2.)
            interior_marks.emplace_back(center);
        substantial_mark =
            substantial_mark || (std::max(box.width, box.height) >= resolution * 30. &&
                                 area >= resolution * resolution * 150.);
    }
    bool compact_cluster = false;
    for (auto center : interior_marks) {
        int nearby = 0;
        for (auto other : interior_marks)
            nearby += cv::norm(center - other) < resolution * 35.;
        compact_cluster = compact_cluster || nearby >= 4;
    }
    return !substantial_mark && !compact_cluster;
}
Points sampleContours(const cv::Mat &mask) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    Points samples;
    for (const auto &contour : contours)
        for (std::size_t i = 0; i < contour.size(); ++i) {
            const cv::Point2d first = contour[i], second = contour[(i + 1) % contour.size()];
            const int steps = std::max(1, int(std::ceil(cv::norm(second - first) / 4.)));
            for (int step = 0; step < steps; ++step)
                samples.push_back(first + (second - first) * (double(step) / steps));
        }
    return samples;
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

PrintedContent detectPrintedContent(const cv::Mat &image, const PaperOutline &paper,
                                    bool blank_page_hint) {
    const auto gray = grayscale(image);
    const auto polygon = roundedPolygon(paper.boundary);
    if (polygon.size() < 3)
        throw PaperAreaNotFound("content cropping requires a target-paper area");
    cv::Mat allowed = filledPolygonMask(gray.size(), polygon);
    const auto measured_polygon = roundedPolygon(paper.content_boundary);
    if (measured_polygon.size() >= 3) {
        const cv::Mat measured = filledPolygonMask(gray.size(), measured_polygon);
        cv::bitwise_and(allowed, measured, allowed);
    }
    const auto paper_bounds = cv::boundingRect(polygon) & cv::Rect({}, gray.size());
    if (paper_bounds.empty())
        throw PaperAreaNotFound("the target paper lies outside the image");

    auto evidence = extractInk(gray, allowed, paper_bounds);
    const cv::Mat &normalized = evidence.normalized;
    cv::Mat &ink = evidence.ink;
    const bool light_ink = evidence.light_ink;
    const double stock_brightness =
        light_ink ? 255. - evidence.paper_brightness : evidence.paper_brightness;

    const cv::Mat distance = detail::edgeDistance(allowed);
    int excluded_occlusions = 0;
    if (image.channels() == 3)
        excluded_occlusions = excludeEdgeOcclusions(image, allowed, distance, paper_bounds, ink);

    cv::Mat labels, statistics, centers;
    const int count = cv::connectedComponentsWithStats(ink, labels, statistics, centers);
    const double resolution =
        std::max(1., std::min(paper_bounds.width, paper_bounds.height) / 1600.);
    const bool bilevel = !evidence.paper_samples.empty() &&
                         std::all_of(evidence.paper_samples.begin(), evidence.paper_samples.end(),
                                     [](double value) { return value == 0. || value == 255.; });
    const int minimum_area = bilevel ? 1 : std::max(2, cvRound(resolution * resolution));
    std::vector<cv::Rect> peripheral_traces;
    if (blank_page_hint)
        peripheral_traces = peripheralTraces(ink, paper_bounds, resolution);
    const double edge_band = std::max(
        {2., resolution * 2., paper.uncertainty_px * 3.,
         std::min(paper_bounds.width, paper_bounds.height) * (blank_page_hint ? .035 : .025)});
    std::vector<bool> accepted(count, false);
    int marks = 0, rejected_edges = 0, rejected_holes = 0;
    for (int label = 1; label < count; ++label) {
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        const cv::Rect box = componentBox(statistics, label);
        if (area < minimum_area)
            continue;
        int boundary_pixels = 0, component_pixels = 0;
        for (int y = box.y; y < box.y + box.height; ++y)
            for (int x = box.x; x < box.x + box.width; ++x)
                if (labels.at<int>(y, x) == label) {
                    ++component_pixels;
                    boundary_pixels += distance.at<float>(y, x) <= edge_band;
                }
        const bool long_edge =
            box.height > paper_bounds.height * .15 || box.width > paper_bounds.width * .15;
        const cv::Point center(box.x + box.width / 2, box.y + box.height / 2);
        const bool peripheral_fragment =
            std::any_of(peripheral_traces.begin(), peripheral_traces.end(), [&](const auto &trace) {
                return trace.contains(center) && box.width <= trace.width &&
                       box.height <= trace.height;
            });
        const double relative_x = (center.x - paper_bounds.x) / double(paper_bounds.width);
        const double relative_y = (center.y - paper_bounds.y) / double(paper_bounds.height);
        const bool sparse_curve = area < box.area() * .25;
        const bool peripheral_crease =
            blank_page_hint && sparse_curve &&
            (((relative_x < .18 || relative_x > .82) && box.height > paper_bounds.height * .20 &&
              box.width < box.height * .18) ||
             ((relative_y < .18 || relative_y > .82) && box.width > paper_bounds.width * .20 &&
              box.height < box.width * .18));
        const bool near_physical_edge = boundary_pixels > component_pixels * .60;
        const bool tiny_edge_fragment =
            area < resolution * resolution * (blank_page_hint ? 50. : 25.) &&
            std::max(box.width, box.height) < resolution * 20.;
        const bool narrow_edge_fragment =
            std::max(box.width, box.height) > resolution * 20. &&
            std::min(box.width, box.height) <
                std::max(box.width, box.height) * (blank_page_hint ? .40 : .12);
        double darkest = 255.;
        cv::minMaxLoc(normalized(box), &darkest, nullptr);
        const bool weak_edge_fibre = box.width > box.height * 2. && box.height < resolution * 10. &&
                                     area < resolution * resolution * 70. &&
                                     darkest > stock_brightness * .55;
        const bool fragmented_photo_edge =
            !bilevel && !paper.diagnostics.value("frame_filled", false) && near_physical_edge &&
            (tiny_edge_fragment || narrow_edge_fragment || weak_edge_fibre);
        if ((long_edge && near_physical_edge) || peripheral_fragment || peripheral_crease ||
            fragmented_photo_edge) {
            ++rejected_edges;
            continue;
        }
        const double aspect = double(box.width) / box.height;
        const double solidity = double(area) / box.area();
        const double center_x = box.x + box.width / 2.;
        const bool outer_margin = center_x < paper_bounds.x + paper_bounds.width * .065 ||
                                  center_x > paper_bounds.x + paper_bounds.width * .935;
        const bool punch_hole = outer_margin && aspect > .65 && aspect < 1.5 && solidity > .64 &&
                                box.width >= paper_bounds.width * .009 &&
                                box.width <= paper_bounds.width * .045;
        if (punch_hole) {
            ++rejected_holes;
            continue;
        }
        accepted[label] = true;
        ++marks;
    }
    int rejected_margin_marks = 0;
    if (!bilevel) {
        marks -= rejectIsolatedSpecks(count, statistics, centers, normalized, resolution,
                                      stock_brightness, accepted);
        rejected_margin_marks =
            rejectMarginMarks(count, statistics, centers, labels, normalized, distance,
                              paper_bounds, resolution, stock_brightness,
                              paper.diagnostics.value("frame_filled", false)
                                  ? -1.
                                  : std::max(2., paper.uncertainty_px * 1.5),
                              accepted);
        marks -= rejected_margin_marks;
    }
    bool blank_artifacts_only = false;
    if (blank_page_hint) {
        const int fleck_lines =
            rejectEdgeFleckLines(count, centers, paper_bounds, resolution, accepted);
        marks -= fleck_lines;
        rejected_edges += fleck_lines;
        blank_artifacts_only = onlyBlankArtifacts(count, statistics, accepted, distance, paper,
                                                  paper_bounds, resolution);
        if (blank_artifacts_only) {
            std::fill(accepted.begin(), accepted.end(), false);
            marks = 0;
        }
    }
    detail::parallelChunks(ink.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y)
            for (int x = 0; x < ink.cols; ++x)
                ink.at<uchar>(y, x) = accepted[labels.at<int>(y, x)] ? 255 : 0;
    });
    int foreign_objects = 0, shiny_objects = 0, edge_objects = 0;
    bool traces_only = false;
    cv::Rect content_mark;
    std::optional<detail::MarkComponents> components;
    if (!bilevel && marks) {
        const double paper_bright =
            light_ink ? 255. - detail::sortedInterpolatedQuantileOrZero(evidence.paper_samples, .1)
                      : detail::sortedInterpolatedQuantileOrZero(evidence.paper_samples, .9);
        components = detail::markComponents(ink);
        cv::Mat objects = detail::shinyMarks(normalized, ink, stock_brightness, paper_bright,
                                             cvRound(resolution * resolution * 100.), &*components);
        if (cv::countNonZero(objects)) {
            cv::Mat object_labels;
            shiny_objects = cv::connectedComponents(objects, object_labels, 8) - 1;
        }
        if (!paper.diagnostics.value("frame_filled", false))
            objects |= detail::edgeObjects(ink, allowed, edge_band, &edge_objects, &*components,
                                           &distance);
        if (cv::countNonZero(objects)) {
            cv::Mat object_labels;
            foreign_objects = cv::connectedComponents(objects, object_labels, 8) - 1;
            ink.setTo(0, objects);
            components = detail::markComponents(ink);
        }
        traces_only = detail::tracesOnly(normalized, ink, allowed, stock_brightness, edge_band,
                                         &content_mark, &*components, &distance);
        if (traces_only) {
            ink.setTo(0);
            components.reset();
        }
    }
    json component_bounds = json::array();
    if (!components)
        components = detail::markComponents(ink);
    const int kept = components->count;
    const cv::Mat &kept_statistics = components->statistics;
    marks = kept - 1;
    for (int label = 1; label < kept; ++label) {
        const cv::Rect box = componentBox(kept_statistics, label);
        component_bounds.push_back({box.x, box.y, box.width, box.height,
                                    kept_statistics.at<int>(label, cv::CC_STAT_AREA)});
    }
    PrintedContent result;
    result.boundary = sampleContours(ink);
    const cv::Mat rules = longRules(ink, std::max(20, cvRound(.2 * paper_bounds.width)));
    if (cv::countNonZero(rules)) {
        cv::Mat notation;
        cv::bitwise_and(ink, ~rules, notation);
        result.notation_boundary = sampleContours(notation);
    }
    int print_like_marks = 0;
    if (marks && !bilevel)
        result.print_boundary = sampleContours(
            printLikeMarks(ink, normalized, stock_brightness, resolution, &print_like_marks));
    else if (marks)
        result.print_boundary = result.boundary;
    result.diagnostics = {
        {"method", "local ink contrast within target physical paper"},
        {"ink_polarity", light_ink ? "light" : "dark"},
        {"components", marks},
        {"blank", result.boundary.empty()},
        {"noise_sigma", evidence.noise},
        {"ink_threshold", evidence.ink_threshold},
        {"fine_threshold", evidence.fine_threshold},
        {"rejected_paper_edges", rejected_edges},
        {"rejected_punch_holes", rejected_holes},
        {"rejected_margin_marks", rejected_margin_marks},
        {"foreign_objects", foreign_objects},
        {"foreign_object_kinds", {{"shiny", shiny_objects}, {"at_edge", edge_objects}}},
        {"traces_only", traces_only},
        {"content_mark", content_mark.empty() ? json()
                                              : json{content_mark.x, content_mark.y,
                                                     content_mark.width, content_mark.height}},
        {"print_like_marks", bilevel ? marks : print_like_marks},
        {"long_rules", result.notation_boundary.size() > 0},
        {"excluded_edge_occlusions", excluded_occlusions},
        {"minimum_component_pixels", minimum_area},
        {"blank_assessment_hint", blank_page_hint},
        {"blank_artifacts_only", blank_artifacts_only},
        {"component_bounds", component_bounds},
        {"paper_detection", paper.diagnostics}};
    return result;
}

cv::Mat warmOcclusions(const cv::Mat &image, const cv::Mat &allowed, const cv::Mat &distance,
                       const cv::Rect &paper_bounds, int *count) {
    cv::Mat occlusions(image.size(), CV_8U, cv::Scalar(0));
    if (count)
        *count = 0;
    if (image.channels() != 3 || allowed.size() != image.size() ||
        distance.size() != image.size() || paper_bounds.empty())
        return occlusions;
    std::atomic<bool> coloured{false};
    detail::parallelChunks(image.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end && !coloured.load(std::memory_order_relaxed); ++y) {
            const auto *pixels = image.ptr<cv::Vec3b>(y);
            const auto *inside = allowed.ptr<std::uint8_t>(y);
            for (int x = 0; x < image.cols; ++x)
                if (inside[x] && (pixels[x][0] != pixels[x][1] || pixels[x][1] != pixels[x][2])) {
                    coloured.store(true, std::memory_order_relaxed);
                    break;
                }
        }
    });
    if (!coloured)
        return occlusions;
    std::array<std::vector<uchar>, 3> paper_channels;
    {
        const auto luma = [](const cv::Vec3b &color) {
            return (color[2] * 299 + color[1] * 587 + color[0] * 114) / 1000;
        };
        std::vector<uchar> luminance;
        for (int y = 0; y < image.rows; y += 4)
            for (int x = 0; x < image.cols; x += 4)
                if (allowed.at<uchar>(y, x))
                    luminance.push_back(static_cast<uchar>(luma(image.at<cv::Vec3b>(y, x))));
        if (luminance.empty())
            return occlusions;
        std::nth_element(luminance.begin(), luminance.begin() + luminance.size() / 2,
                         luminance.end());
        const uchar median_luminance = luminance[luminance.size() / 2];
        for (int y = 0; y < image.rows; y += 4)
            for (int x = 0; x < image.cols; x += 4)
                if (allowed.at<uchar>(y, x)) {
                    const auto color = image.at<cv::Vec3b>(y, x);
                    if (luma(color) >= median_luminance)
                        for (int channel = 0; channel < 3; ++channel)
                            paper_channels[channel].push_back(color[channel]);
                }
    }
    cv::Vec3d paper;
    for (int channel = 0; channel < 3; ++channel) {
        auto &values = paper_channels[channel];
        if (values.empty())
            return occlusions;
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        paper[channel] = values[values.size() / 2];
    }
    const double paper_value = std::max({paper[0], paper[1], paper[2], 1.});
    const double paper_saturation =
        (paper_value - std::min({paper[0], paper[1], paper[2]})) / paper_value;
    const double minimum_saturation = std::max(.18, paper_saturation + .10);
    cv::Mat warm_material(image.size(), CV_8U, cv::Scalar(0));
    detail::parallelChunks(image.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y)
            for (int x = 0; x < image.cols; ++x) {
                if (!allowed.at<uchar>(y, x))
                    continue;
                const auto color = image.at<cv::Vec3b>(y, x);
                const int blue = color[0], green = color[1], red = color[2];
                if (red < green || red < blue || red < .3 * paper_value)
                    continue;
                const int chroma = red - std::min(green, blue);
                if (chroma < minimum_saturation * red)
                    continue;
                if (green - blue > .58 * chroma || blue - green > .25 * chroma)
                    continue;
                warm_material.at<uchar>(y, x) = 255;
            }
    });
    if (!cv::countNonZero(warm_material))
        return occlusions;
    const int opening =
        std::max(5, cvRound(std::min(paper_bounds.width, paper_bounds.height) * .009)) | 1;
    detail::morphologyEx(warm_material, warm_material, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_RECT, {opening, opening}));
    std::vector<std::vector<cv::Point>> regions;
    cv::findContours(warm_material, regions, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    int excluded = 0;
    for (const auto &region : regions) {
        const double area = cv::contourArea(region);
        const auto bounds = cv::boundingRect(region);
        if (area < paper_bounds.area() * .0015 || area > paper_bounds.area() * .15 ||
            bounds.width > paper_bounds.width * .55 || bounds.height > paper_bounds.height * .55)
            continue;
        const bool touches_edge = std::any_of(region.begin(), region.end(), [&](auto p) {
            return p.x <= 1 || p.y <= 1 || p.x >= image.cols - 2 || p.y >= image.rows - 2 ||
                   distance.at<float>(p) < opening;
        });
        if (!touches_edge)
            continue;
        cv::drawContours(occlusions, std::vector<std::vector<cv::Point>>{region}, -1, 255,
                         cv::FILLED);
        ++excluded;
    }
    if (excluded)
        detail::dilate(occlusions, occlusions,
                       cv::getStructuringElement(cv::MORPH_RECT, {opening, opening}));
    if (count)
        *count = excluded;
    return occlusions;
}

cv::Mat longRules(const cv::Mat &ink, int length) {
    const int k = std::max(3, length) | 1;
    cv::Mat rules;
    std::atomic<bool> other_values{false};
    if (!ink.empty() && ink.type() == CV_8UC1) {
        rules = cv::Mat::zeros(ink.size(), CV_8UC1);
        detail::parallelChunks(ink.rows, 32, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *row = ink.ptr<std::uint8_t>(y);
                auto *kept = rules.ptr<std::uint8_t>(y);
                for (int x = 0; x < ink.cols;) {
                    if (!row[x]) {
                        ++x;
                        continue;
                    }
                    int stop = x;
                    for (; stop < ink.cols && row[stop]; ++stop)
                        if (row[stop] != 255)
                            other_values.store(true, std::memory_order_relaxed);
                    const int run = stop - x;
                    if (run >= k || ((x == 0 || stop == ink.cols) && run >= (k + 1) / 2) ||
                        run == ink.cols)
                        std::memcpy(kept + x, row + x, run);
                    x = stop;
                }
            }
        });
    }
    if (rules.empty() || other_values)
        cv::morphologyEx(ink, rules, cv::MORPH_OPEN, cv::Mat::ones(1, k, CV_8U));
    if (cv::countNonZero(rules))
        cv::dilate(rules, rules, cv::Mat::ones(3, 3, CV_8U));
    return rules;
}

detail::MarkComponents detail::markComponents(const cv::Mat &marks) {
    MarkComponents result;
    result.count = cv::connectedComponentsWithStats(marks, result.labels, result.statistics,
                                                    result.centers, 8);
    return result;
}
cv::Mat detail::edgeDistance(const cv::Mat &allowed) {
    cv::Mat distance;
    cv::distanceTransform(allowed, distance, cv::DIST_L2, 3);
    return distance;
}

namespace {
double paperAbout(const cv::Mat &gray, const cv::Mat &marks, const cv::Mat &labels, int label,
                  const cv::Rect &mark, int from, int to) {
    const cv::Rect box =
        cv::Rect(mark.x - to, mark.y - to, mark.width + 2 * to, mark.height + 2 * to) &
        cv::Rect({}, gray.size());
    cv::Mat component, near, far;
    cv::compare(labels(box), label, component, cv::CMP_EQ);
    cv::dilate(component, near, cv::Mat::ones(2 * from + 1, 2 * from + 1, CV_8U));
    cv::dilate(component, far, cv::Mat::ones(2 * to + 1, 2 * to + 1, CV_8U));
    far &= ~near;
    far &= ~marks(box);
    std::vector<uchar> samples;
    for (int y = 0; y < box.height; ++y)
        for (int x = 0; x < box.width; ++x)
            if (far.at<uchar>(y, x))
                samples.push_back(gray(box).at<uchar>(y, x));
    if (samples.size() < 16)
        return 0.;
    const std::size_t upper = samples.size() * 3 / 4;
    std::nth_element(samples.begin(), samples.begin() + upper, samples.end());
    return samples[upper];
}
} // namespace
cv::Mat shinyMarks(const cv::Mat &gray, const cv::Mat &marks, double paper_brightness,
                   double paper_bright, int minimum_area) {
    return detail::shinyMarks(gray, marks, paper_brightness, paper_bright, minimum_area, nullptr);
}
cv::Mat detail::shinyMarks(const cv::Mat &gray, const cv::Mat &marks, double paper_brightness,
                           double paper_bright, int minimum_area,
                           const MarkComponents *components) {
    cv::Mat result = cv::Mat::zeros(marks.size(), CV_8U);
    if (gray.empty() || gray.size() != marks.size() || !cv::countNonZero(marks))
        return result;
    const double threshold =
        std::max(paper_bright + 8., paper_brightness + .4 * (255. - paper_brightness));
    if (threshold >= 250.)
        return result;
    cv::Mat bright;
    cv::compare(gray, threshold, bright, cv::CMP_GT);
    MarkComponents measured;
    if (!components)
        components = &(measured = markComponents(marks));
    const cv::Mat &labels = components->labels, &statistics = components->statistics;
    const int count = components->count;
    const int reach = 3;
    for (int label = 1; label < count; ++label) {
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area < minimum_area)
            continue;
        cv::Rect box = componentBox(statistics, label);
        box.x = std::max(0, box.x - reach);
        box.y = std::max(0, box.y - reach);
        box.width = std::min(marks.cols - box.x, box.width + 2 * reach);
        box.height = std::min(marks.rows - box.y, box.height + 2 * reach);
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        cv::Mat around;
        cv::dilate(component, around, cv::Mat::ones(2 * reach + 1, 2 * reach + 1, CV_8U));
        around &= ~component;
        if (cv::countNonZero(around & bright(box)) < .1 * area)
            continue;
        const double lift = paperAbout(gray, marks, labels, label, componentBox(statistics, label),
                                       2 * reach, 6 * reach) -
                            paper_brightness;
        if (lift > 0. && cv::countNonZero(around & (gray(box) > threshold + lift)) < .1 * area)
            continue;
        result(box).setTo(255, component);
    }
    return result;
}

cv::Mat edgeObjects(const cv::Mat &marks, const cv::Mat &allowed, double edge_band, int *count) {
    return detail::edgeObjects(marks, allowed, edge_band, count, nullptr, nullptr);
}
cv::Mat detail::edgeObjects(const cv::Mat &marks, const cv::Mat &allowed, double edge_band,
                            int *count, const MarkComponents *labelled,
                            const cv::Mat *edge_distance) {
    cv::Mat result = cv::Mat::zeros(marks.size(), CV_8U);
    if (count)
        *count = 0;
    if (marks.empty() || allowed.size() != marks.size() || !cv::countNonZero(marks))
        return result;
    MarkComponents measured;
    if (!labelled)
        labelled = &(measured = markComponents(marks));
    const cv::Mat &labels = labelled->labels, &statistics = labelled->statistics,
                  &centers = labelled->centers;
    const int components = labelled->count;
    if (components <= 1)
        return result;
    const cv::Mat distance = edge_distance ? *edge_distance : edgeDistance(allowed);
    const cv::Rect bounds = cv::boundingRect(allowed);
    const double resolution = std::max(1., std::min(bounds.width, bounds.height) / 1600.);
    const double glyph = resolution * resolution * 25.;
    const double long_mark = .15 * std::max(bounds.width, bounds.height);
    const auto thinForItsBox = [&](const cv::Rect &box, int area) {
        return area <= .3 * box.area() && std::max(box.width, box.height) >= 8. * resolution;
    };
    const double neighbor_radius = resolution * 50.;
    detail::DetectionSpatialIndex neighbors_by_position(neighbor_radius);
    std::vector<bool> company(components, false);
    for (int label = 1; label < components; ++label) {
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area >= glyph && !thinForItsBox(componentBox(statistics, label), area)) {
            neighbors_by_position.add(label, componentCentroid(centers, label));
            company[label] = true;
        }
    }
    int objects = 0;
    cv::Mat beside_long = cv::Mat::zeros(marks.size(), CV_8U);
    for (int label = 1; label < components; ++label) {
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (std::max(box.width, box.height) < long_mark)
            continue;
        int hugging = 0;
        for (int y = box.y; y < box.y + box.height; ++y)
            for (int x = box.x; x < box.x + box.width; ++x)
                if (labels.at<int>(y, x) == label && distance.at<float>(y, x) <= edge_band)
                    ++hugging;
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        if (hugging < .6 * area) {
            beside_long(box).setTo(255, component);
            continue;
        }
        result(box).setTo(255, component);
        ++objects;
    }
    if (cv::countNonZero(beside_long))
        cv::dilate(beside_long, beside_long,
                   cv::Mat::ones(1, 2 * cvRound(neighbor_radius) + 1, CV_8U));
    for (int label = 1; label < components; ++label) {
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (std::max(box.width, box.height) >= long_mark)
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        if (distance.at<float>(nearestPixel(center, distance.size())) > 3. * edge_band)
            continue;
        const double fill = area / std::max(1., box.area() * 1.);
        const bool thin = thinForItsBox(box, area);
        const bool solid = fill >= .6 && area >= resolution * resolution * 100.;
        const bool small = area < glyph;
        float nearest = std::numeric_limits<float>::infinity();
        for (int y = box.y; y < box.y + box.height; ++y)
            for (int x = box.x; x < box.x + box.width; ++x)
                if (labels.at<int>(y, x) == label)
                    nearest = std::min(nearest, distance.at<float>(y, x));
        const bool touching = nearest <= 2.f && area < resolution * resolution * 400.;
        if (!thin && !solid && !small && !touching)
            continue;
        if (thin) {
            cv::Mat component;
            cv::compare(labels(box), label, component, cv::CMP_EQ);
            std::vector<std::vector<cv::Point>> contours;
            std::vector<cv::Vec4i> hierarchy;
            cv::findContours(component, contours, hierarchy, cv::RETR_CCOMP,
                             cv::CHAIN_APPROX_SIMPLE);
            int holes = 0;
            for (const auto &relation : hierarchy)
                holes += relation[3] >= 0;
            if (holes >= 4)
                continue;
        }
        int neighbors = 0;
        const cv::Rect2d neighborhood(center.x - neighbor_radius, center.y - neighbor_radius,
                                      neighbor_radius * 2., neighbor_radius * 2.);
        for (const auto other_index : neighbors_by_position.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other != label &&
                cv::norm(center - componentCentroid(centers, other)) <= neighbor_radius)
                ++neighbors;
        }
        if (neighbors >= 2)
            continue;
        const int reach = cvRound(neighbor_radius);
        const cv::Rect around =
            cv::Rect(box.x - reach, box.y - reach, box.width + 2 * reach, box.height + 2 * reach) &
            cv::Rect({}, labels.size());
        std::array<int, 2> beside{};
        for (int y = around.y; y < around.br().y && !beside[1]; ++y)
            for (int x = around.x; x < around.br().x && !beside[1]; ++x)
                if (const int other = labels.at<int>(y, x);
                    other && other != label && other != beside[0] && company[other])
                    beside[beside[0] ? 1 : 0] = other;
        if (beside[1])
            continue;
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        if (!thin && !touching && cv::countNonZero(beside_long(box) & component))
            continue;
        result(box).setTo(255, component);
        ++objects;
    }
    if (count)
        *count = objects;
    return result;
}

cv::Mat detail::loneSpecks(const cv::Mat &marks, const cv::Mat &allowed,
                           const MarkComponents *labelled) {
    cv::Mat result = cv::Mat::zeros(marks.size(), CV_8U);
    if (marks.empty() || allowed.size() != marks.size() || !cv::countNonZero(marks))
        return result;
    MarkComponents measured;
    if (!labelled)
        labelled = &(measured = markComponents(marks));
    const cv::Mat &labels = labelled->labels, &statistics = labelled->statistics,
                  &centers = labelled->centers;
    const cv::Rect bounds = cv::boundingRect(allowed);
    const double resolution = std::max(1., std::min(bounds.width, bounds.height) / 1600.);
    const double glyph = resolution * resolution * 25., neighbor_radius = resolution * 50.;
    cv::Mat clear(marks.size(), CV_8U, cv::Scalar(255));
    detail::DetectionSpatialIndex specks(neighbor_radius);
    for (int label = 1; label < labelled->count; ++label) {
        if (statistics.at<int>(label, cv::CC_STAT_AREA) < glyph) {
            specks.add(label, componentCentroid(centers, label));
            continue;
        }
        const cv::Rect box = componentBox(statistics, label);
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        clear(box).setTo(0, component);
    }
    cv::Mat to_ink;
    cv::distanceTransform(clear, to_ink, cv::DIST_L2, 3);
    for (int label = 1; label < labelled->count; ++label) {
        if (statistics.at<int>(label, cv::CC_STAT_AREA) >= glyph)
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        if (to_ink.at<float>(nearestPixel(center, to_ink.size())) <= neighbor_radius)
            continue;
        int neighbors = 0;
        const cv::Rect2d neighborhood(center.x - neighbor_radius, center.y - neighbor_radius,
                                      neighbor_radius * 2., neighbor_radius * 2.);
        for (const auto other_index : specks.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other != label &&
                cv::norm(center - componentCentroid(centers, other)) <= neighbor_radius)
                ++neighbors;
        }
        if (neighbors >= 2)
            continue;
        const cv::Rect box = componentBox(statistics, label);
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        result(box).setTo(255, component);
    }
    return result;
}

bool tracesOnly(const cv::Mat &gray, const cv::Mat &marks, const cv::Mat &allowed,
                double paper_brightness, double edge_band, cv::Rect *content_mark) {
    return detail::tracesOnly(gray, marks, allowed, paper_brightness, edge_band, content_mark,
                              nullptr, nullptr);
}
bool detail::tracesOnly(const cv::Mat &gray, const cv::Mat &marks, const cv::Mat &allowed,
                        double paper_brightness, double edge_band, cv::Rect *content_mark,
                        const MarkComponents *components, const cv::Mat *edge_distance) {
    if (content_mark)
        *content_mark = {};
    if (gray.empty() || gray.size() != marks.size() || allowed.size() != gray.size())
        return false;
    MarkComponents measured;
    if (!components)
        components = &(measured = markComponents(marks));
    const cv::Mat &labels = components->labels, &statistics = components->statistics,
                  &centers = components->centers;
    const int count = components->count;
    if (count <= 1)
        return true;
    const cv::Mat distance = edge_distance ? *edge_distance : edgeDistance(allowed);
    const cv::Rect bounds = cv::boundingRect(allowed);
    const double resolution = std::max(1., std::min(bounds.width, bounds.height) / 1600.);
    const double speck = resolution * resolution * 9., small = resolution * resolution * 64.;
    const int ring = std::max(2, cvRound(resolution * 3.));
    const auto faint = [&](int label, const cv::Rect &box) {
        const cv::Rect around = cv::Rect(box.x - 4 * ring, box.y - 4 * ring, box.width + 8 * ring,
                                         box.height + 8 * ring) &
                                cv::Rect({}, gray.size());
        cv::Mat component;
        cv::compare(labels(around), label, component, cv::CMP_EQ);
        double darkest = 255.;
        cv::minMaxLoc(gray(around), &darkest, nullptr, nullptr, nullptr, component);
        cv::Mat near, far;
        cv::dilate(component, near, cv::Mat::ones(2 * ring + 1, 2 * ring + 1, CV_8U));
        cv::dilate(component, far, cv::Mat::ones(6 * ring + 1, 6 * ring + 1, CV_8U));
        cv::Mat paper_ring;
        cv::bitwise_and(far, ~near, paper_ring);
        paper_ring &= ~marks(around);
        paper_ring &= allowed(around);
        std::vector<uchar> samples;
        for (int y = 0; y < around.height; ++y)
            for (int x = 0; x < around.width; ++x)
                if (paper_ring.at<uchar>(y, x))
                    samples.push_back(gray(around).at<uchar>(y, x));
        double paper = paper_brightness;
        if (samples.size() >= 16) {
            const std::size_t upper = samples.size() * 3 / 4;
            std::nth_element(samples.begin(), samples.begin() + upper, samples.end());
            paper = samples[upper];
        }
        if (darkest <= .85 * paper)
            return false;
        cv::Mat edge;
        cv::dilate(component, edge, cv::Mat::ones(3, 3, CV_8U));
        cv::Mat horizontal, vertical, magnitude;
        cv::Sobel(gray(around), horizontal, CV_32F, 1, 0, 3);
        cv::Sobel(gray(around), vertical, CV_32F, 0, 1, 3);
        cv::magnitude(horizontal, vertical, magnitude);
        std::vector<float> steps;
        for (int y = 0; y < around.height; ++y)
            for (int x = 0; x < around.width; ++x)
                if (edge.at<uchar>(y, x))
                    steps.push_back(magnitude.at<float>(y, x) / 4.f);
        if (steps.empty())
            return true;
        const std::size_t ninetieth = steps.size() * 9 / 10;
        std::nth_element(steps.begin(), steps.begin() + ninetieth, steps.end());
        return steps[ninetieth] < .4 * (paper - darkest);
    };
    const auto at_edge = [&](int label) {
        return distance.at<float>(nearestPixel(componentCentroid(centers, label), gray.size())) <=
               3. * edge_band;
    };
    const auto thin = [&](const cv::Rect &box, int area) {
        const double longest = std::max(box.width, box.height);
        return longest >= 8. * (area / std::max(1., longest));
    };
    cv::Mat crease_zone = cv::Mat::zeros(gray.size(), CV_8U);
    bool crease = false;
    for (int label = 1; label < count; ++label) {
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area < speck || !thin(box, area))
            continue;
        const bool along_edge = std::max(box.width, box.height) >= 4. * edge_band && at_edge(label);
        const bool upright = box.height >= .25 * bounds.height && box.width <= .15 * bounds.width;
        if (!along_edge && !upright)
            continue;
        crease = true;
        const double reach = 3. * edge_band;
        const cv::Rect zone =
            cv::Rect(cvRound(box.x - reach), cvRound(box.y - reach), cvRound(box.width + 2 * reach),
                     cvRound(box.height + 2 * reach)) &
            cv::Rect({}, gray.size());
        crease_zone(zone).setTo(255);
    }
    const auto fragment = [&](int label, const cv::Rect &box, int area) {
        if (!crease || !(thin(box, area) || area < small))
            return false;
        const cv::Point center = nearestPixel(componentCentroid(centers, label), gray.size());
        return crease_zone.at<uchar>(center) || at_edge(label);
    };
    std::vector<bool> fleck(count, false);
    {
        const double glyph = resolution * resolution * 25.;
        std::array<std::vector<cv::Point2f>, 4> edge_marks;
        std::array<std::vector<int>, 4> edge_labels;
        const double breadth = std::sqrt(8. * glyph);
        for (int label = 1; label < count; ++label) {
            const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
            const cv::Point2d center = componentCentroid(centers, label);
            const std::array<double, 4> from_side{center.x - bounds.x, bounds.br().x - center.x,
                                                  center.y - bounds.y, bounds.br().y - center.y};
            const int side = static_cast<int>(std::min_element(from_side.begin(), from_side.end()) -
                                              from_side.begin());
            if (from_side[side] > .18 * (side < 2 ? bounds.width : bounds.height))
                continue;
            const cv::Rect box = componentBox(statistics, label);
            const double along = side < 2 ? box.height : box.width,
                         across = side < 2 ? box.width : box.height;
            const bool drawn_out = across <= resolution * 30. && area <= breadth * along;
            if (area < speck || (area > 8. * glyph && !drawn_out))
                continue;
            edge_marks[side].emplace_back(center);
            edge_labels[side].push_back(label);
        }
        for (int side = 0; side < 4; ++side) {
            if (edge_marks[side].size() < 6)
                continue;
            const bool vertical = side < 2;
            cv::Vec4f line;
            cv::fitLine(edge_marks[side], line, cv::DIST_HUBER, 0., .01, .01);
            if (std::abs(vertical ? line[0] : line[1]) > .18)
                continue;
            std::vector<double> distances, positions, coherent;
            for (const auto &center : edge_marks[side]) {
                distances.push_back(
                    std::abs((center.x - line[2]) * line[1] - (center.y - line[3]) * line[0]));
                positions.push_back(vertical ? center.y : center.x);
            }
            for (std::size_t i = 0; i < distances.size(); ++i)
                if (distances[i] <= resolution * 15.)
                    coherent.push_back(positions[i]);
            const double along = vertical ? bounds.height : bounds.width;
            if (coherent.size() < edge_marks[side].size() * .7 ||
                detail::sortedInterpolatedQuantileOrZero(coherent, .95) -
                        detail::sortedInterpolatedQuantileOrZero(coherent, .05) <
                    along * .25 ||
                detail::sortedInterpolatedQuantileOrZero(distances, .5) > resolution * 5.)
                continue;
            for (std::size_t i = 0; i < distances.size(); ++i)
                if (distances[i] <= resolution * 15.)
                    fleck[edge_labels[side][i]] = true;
        }
    }
    for (int label = 1; label < count; ++label) {
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area < speck || fleck[label] || faint(label, box) || fragment(label, box, area))
            continue;
        if (content_mark)
            *content_mark = box;
        return false;
    }
    return true;
}
} // namespace dewarper
