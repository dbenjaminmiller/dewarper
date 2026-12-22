#include "dewarper/layer_separation.hpp"
#include "dewarper/image_io.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/paper_detection.hpp"
#include "dewarper/staff_redraw.hpp"
#include "connected_components.hpp"
#include "document_observations.hpp"
#include "fold_bounds.hpp"
#include "gpu_analysis.hpp"
#include "page_boundary.hpp"
#include "pipeline_internal.hpp"
#include "statistics.hpp"
#include "layer_marks.hpp"
#include "layer_crop.hpp"
#include "layer_sides.hpp"
#include "page_support.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <vector>
#include <utility>

namespace dewarper {
namespace {
using json = nlohmann::json;

using detail::clampedRankQuantileOrNaN;
using detail::findSide;
using detail::FineSurface;
using detail::fineSurface;
using detail::FlatRect;
using detail::kSideNames;
using detail::leafSide;
using detail::pageCorners;
using detail::pageOutline;
using detail::printLikeMarks;
using detail::refineSide;
using detail::regionOutline;
using detail::SideEdge;
using detail::Surface;
using detail::workingOutline;

cv::Mat paperLevel(const cv::Mat &channel, double stroke) {
    constexpr double kShrink = .25;
    cv::Mat small;
    cv::resize(channel, small, {}, kShrink, kShrink, cv::INTER_AREA);
    const int size = std::max(3, static_cast<int>(std::lround(stroke * kShrink)) | 1);
    detail::morphologyEx(small, small, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size}));
    cv::blur(small, small, {3, 3});
    cv::Mat level;
    cv::resize(small, level, channel.size(), 0, 0, cv::INTER_LINEAR_EXACT);
    return level;
}

cv::Mat grainNoise(const cv::Mat &gray) {
    cv::Mat blurred, detail;
    detail::gaussianBlur(gray, blurred, {0, 0}, 1.2);
    cv::absdiff(gray, blurred, detail);
    constexpr int kBlock = 32;
    const int columns = (gray.cols + kBlock - 1) / kBlock, rows = (gray.rows + kBlock - 1) / kBlock;
    cv::Mat noise(rows, columns, CV_32F);
    detail::parallelChunks(rows, 1, [&](int begin, int end) {
        std::vector<std::uint8_t> values;
        for (int by = begin; by < end; ++by)
            for (int bx = 0; bx < columns; ++bx) {
                const cv::Rect block =
                    cv::Rect(bx * kBlock, by * kBlock, kBlock, kBlock) & cv::Rect({}, gray.size());
                values.clear();
                for (int y = block.y; y < block.y + block.height; ++y) {
                    const auto *row = detail.ptr<std::uint8_t>(y);
                    values.insert(values.end(), row + block.x, row + block.x + block.width);
                }
                std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
                noise.at<float>(by, bx) = static_cast<float>(values[values.size() / 2] * 1.4826);
            }
    });
    cv::Mat full;
    cv::resize(noise, full, gray.size(), 0, 0, cv::INTER_LINEAR);
    return full;
}

cv::Mat glyphsBesidePrint(const cv::Mat &printed, const cv::Mat &along, int band) {
    cv::Mat labels, statistics, centroids;
    const int count = cv::connectedComponentsWithStats(printed, labels, statistics, centroids, 8);
    std::vector<std::uint8_t> glyph(count, 0), crossing(count, 0), beside(count, 0);
    for (int label = 1; label < count; ++label)
        glyph[label] = std::max(statistics.at<int>(label, cv::CC_STAT_WIDTH),
                                statistics.at<int>(label, cv::CC_STAT_HEIGHT)) <= 4 * band;
    for (int y = 0; y < labels.rows; ++y)
        for (int x = 0; x < labels.cols; ++x)
            if (along.at<std::uint8_t>(y, x))
                crossing[labels.at<int>(y, x)] = 1;
    cv::Mat company(labels.size(), CV_8U);
    for (int y = 0; y < labels.rows; ++y)
        for (int x = 0; x < labels.cols; ++x) {
            const int label = labels.at<int>(y, x);
            company.at<std::uint8_t>(y, x) = glyph[label] && !crossing[label] ? 255 : 0;
        }
    cv::dilate(company, company,
               cv::getStructuringElement(cv::MORPH_ELLIPSE, {band | 1, band | 1}));
    for (int y = 0; y < labels.rows; ++y)
        for (int x = 0; x < labels.cols; ++x)
            if (company.at<std::uint8_t>(y, x))
                beside[labels.at<int>(y, x)] = 1;
    cv::Mat glyphs(labels.size(), CV_8U);
    for (int y = 0; y < labels.rows; ++y)
        for (int x = 0; x < labels.cols; ++x) {
            const int label = labels.at<int>(y, x);
            glyphs.at<std::uint8_t>(y, x) = glyph[label] && beside[label] ? 255 : 0;
        }
    return glyphs;
}
cv::Mat printedMarks(const cv::Mat &gray, json &diagnostics) {
    const double long_side = std::max(gray.cols, gray.rows);
    const cv::Mat level = paperLevel(gray, long_side * .02);
    const cv::Mat noise = grainNoise(gray);
    cv::Mat strong(gray.size(), CV_8U), weak(gray.size(), CV_8U);
    detail::parallelChunks(gray.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *g = gray.ptr<std::uint8_t>(y), *l = level.ptr<std::uint8_t>(y);
            const auto *n = noise.ptr<float>(y);
            auto *s = strong.ptr<std::uint8_t>(y), *w = weak.ptr<std::uint8_t>(y);
            for (int x = 0; x < gray.cols; ++x) {
                const double contrast = double(l[x]) - g[x];
                s[x] = contrast > std::max({.10 * l[x], 7. * n[x], 14.}) ? 255 : 0;
                w[x] = contrast > std::max({.05 * l[x], 3.5 * n[x], 7.}) ? 255 : 0;
            }
        }
    });
    cv::Mat labels, weak_stats, weak_centroids;
    const int count =
        detail::connectedComponentsWithStats(weak, labels, weak_stats, weak_centroids, 8);
    std::vector<std::uint8_t> keep(count, 0);
    for (int y = 0; y < gray.rows; ++y) {
        const auto *s = strong.ptr<std::uint8_t>(y);
        const auto *label = labels.ptr<int>(y);
        for (int x = 0; x < gray.cols; ++x)
            if (s[x])
                keep[label[x]] = 1;
    }
    keep[0] = 0;
    cv::Mat marks(gray.size(), CV_8U);
    detail::parallelChunks(gray.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *m = marks.ptr<std::uint8_t>(y);
            for (int x = 0; x < gray.cols; ++x)
                m[x] = keep[label[x]] ? 255 : 0;
        }
    });
    const double resolution = std::max(1., long_side / 3000.);
    cv::Mat stats, centroids;
    const int marks_count =
        detail::connectedComponentsWithStats(marks, labels, stats, centroids, 8);
    const int small_area = static_cast<int>(std::lround(30 * resolution * resolution));
    cv::Mat large = cv::Mat::zeros(gray.size(), CV_8U);
    detail::parallelChunks(gray.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *l = large.ptr<std::uint8_t>(y);
            for (int x = 0; x < gray.cols; ++x)
                if (label[x] && stats.at<int>(label[x], cv::CC_STAT_AREA) >= small_area)
                    l[x] = 255;
        }
    });
    const int reach = static_cast<int>(std::lround(18 * resolution)) | 1;
    cv::Mat near;
    detail::dilate(large, near, cv::getStructuringElement(cv::MORPH_ELLIPSE, {reach, reach}));
    int specks = 0;
    std::vector<std::uint8_t> drop(marks_count, 0);
    for (int label = 1; label < marks_count; ++label) {
        if (stats.at<int>(label, cv::CC_STAT_AREA) >= small_area)
            continue;
        const cv::Point center(cvRound(centroids.at<double>(label, 0)),
                               cvRound(centroids.at<double>(label, 1)));
        if (!near.at<std::uint8_t>(center)) {
            drop[label] = 1;
            ++specks;
        }
    }
    detail::parallelChunks(gray.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *m = marks.ptr<std::uint8_t>(y);
            for (int x = 0; x < gray.cols; ++x)
                if (drop[label[x]])
                    m[x] = 0;
        }
    });
    diagnostics["marks"] = {{"components", marks_count - 1 - specks}, {"specks_removed", specks}};
    return marks;
}

} // namespace

namespace detail {
bool includePrintedFrame(const PageResult &fit, cv::Mat &mask, const cv::Mat &blocked) {
    if (!fit.evidence || fit.evidence->reference_boundary != "printed border" ||
        fit.evidence->page_edges.size() != 4 || mask.empty() ||
        !std::isfinite(fit.model.pixel_scale) || fit.model.pixel_scale <= 0.)
        return false;
    const std::array<std::string, 4> names{"left", "top", "right", "bottom"};
    std::array<double, 4> bounds{};
    const int unit = std::min(mask.cols, mask.rows);
    const double pad = .007 * unit / fit.model.pixel_scale;
    bool outside = false;
    for (int side = 0; side < 4; ++side) {
        const auto found = fit.evidence->page_edges.find(names[side]);
        if (found == fit.evidence->page_edges.end() || found->second.size() < 24)
            return false;
        std::vector<double> along, across;
        int missing = 0;
        for (cv::Point p : found->second)
            missing += !cv::Rect({}, mask.size()).contains(p) || !mask.at<uchar>(p);
        outside |= missing > .08 * found->second.size();
        for (const auto &p : fit.model.inverse(found->second)) {
            if (!finite(p))
                return false;
            along.push_back(side % 2 ? p.x : p.y);
            across.push_back(side % 2 ? p.y : p.x);
        }
        const auto [lo, hi] = std::minmax_element(along.begin(), along.end());
        if ((*hi - *lo) * fit.model.pixel_scale < .36 * unit)
            return false;
        const double first = rankQuantileOrZero(across, .03),
                     last = rankQuantileOrZero(across, .97);
        if (last - first > 4. * pad)
            return false;
        bounds[side] = side < 2 ? first - pad : last + pad;
    }
    if (!outside || bounds[2] <= bounds[0] || bounds[3] <= bounds[1])
        return false;
    const auto border = fit.model.forward(perimeter(bounds, 96));
    for (const auto &p : border)
        if (!finite(p) || !cv::Rect2d({}, mask.size()).contains(p))
            return false;
    auto frame = outlinePageMask(mask.size(), border);
    if (!blocked.empty())
        frame.setTo(0, blocked);
    const int area = cv::countNonZero(frame);
    if (area < .25 * mask.total() || cv::countNonZero(frame & mask) < .76 * area)
        return false;
    mask |= frame;
    return true;
}

cv::Mat printLikeMarks(const cv::Mat &marks) {
    cv::Mat labels, stats, centroids;
    const int count = detail::connectedComponentsWithStats(marks, labels, stats, centroids, 8);
    const double long_side = std::max(marks.cols, marks.rows);
    std::vector<std::uint8_t> keep(count, 0);
    for (int label = 1; label < count; ++label) {
        const int width = stats.at<int>(label, cv::CC_STAT_WIDTH),
                  height = stats.at<int>(label, cv::CC_STAT_HEIGHT);
        const int longest = std::max(width, height),
                  shortest = std::max(1, std::min(width, height));
        keep[label] = longest <= long_side * .15 && longest <= shortest * 12;
    }
    cv::Mat print(marks.size(), CV_8U);
    parallelChunks(marks.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *label = labels.ptr<int>(y);
            auto *out = print.ptr<std::uint8_t>(y);
            for (int x = 0; x < marks.cols; ++x)
                out[x] = keep[label[x]] ? 255 : 0;
        }
    });
    return print;
}
} // namespace detail

namespace {
Surface surfaceFeatures(const cv::Mat &bgr, const cv::Mat &marks, const cv::Mat &print_like) {
    Surface surface;
    surface.scale = std::min(1., 1000. / std::max(bgr.cols, bgr.rows));
    cv::Mat small, small_marks, small_print;
    detail::resizeArea(bgr, small, {}, surface.scale);
    detail::resizeArea(marks, small_marks, small.size());
    detail::resizeArea(print_like, small_print, small.size());
    const double stroke = std::max(small.cols, small.rows) * .02;
    std::array<cv::Mat, 3> channels, levels;
    cv::split(small, channels.data());
    for (int c = 0; c < 3; ++c) {
        levels[c] = paperLevel(channels[c], stroke);
        levels[c].convertTo(levels[c], CV_32F);
    }
    surface.luminance = .114f * levels[0] + .587f * levels[1] + .299f * levels[2];
    const cv::Mat sum = levels[0] + levels[1] + levels[2] + 1.f;
    cv::divide(levels[2], sum, surface.red);
    cv::divide(levels[1], sum, surface.green);
    cv::Mat gray;
    cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F);
    surface.raw = gray.clone();
    surface.luminance.copyTo(gray, small_marks > 0);
    cv::Mat mean, square;
    cv::blur(gray, mean, {7, 7});
    cv::blur(gray.mul(gray), square, {7, 7});
    cv::sqrt(cv::max(square - mean.mul(mean), 0.f), surface.texture);
    small_print.convertTo(surface.marks, CV_32F, 1. / 255);
    small_marks.convertTo(surface.all_marks, CV_32F, 1. / 255);
    return surface;
}

std::optional<FlatRect> observedCore(const PageResult &fit, const std::vector<PageFold> &folds,
                                     double near_fold, const std::vector<cv::Point2f> &paper) {
    std::vector<cv::Point2d> points;
    for (const auto &staff : fit.staves)
        for (std::size_t column = 0; column < staff.x.size(); ++column)
            for (const double y : staff.y[column])
                if (std::isfinite(y))
                    points.emplace_back(staff.x[column], y);
    if (fit.evidence)
        for (const auto &row : fit.evidence->text_baselines)
            points.insert(points.end(), row.begin(), row.end());
    for (const auto &end : detail::mixedTextEnds(fit.model))
        points.push_back(end);
    cv::Rect2d print;
    if (points.size() >= 4) {
        cv::Point2d low(std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity()),
            high = -low;
        for (const auto &point : points)
            if (detail::finite(point)) {
                low = {std::min(low.x, point.x), std::min(low.y, point.y)};
                high = {std::max(high.x, point.x), std::max(high.y, point.y)};
            }
        if (high.x > low.x && high.y > low.y)
            print = cv::Rect2d(low, high);
    }
    const cv::Rect2d near_print(print.x - .6 * print.width, print.y - .6 * print.height,
                                2.2 * print.width, 2.2 * print.height);
    const auto astray = [&](cv::Point2d point) {
        return !near_print.contains(point) &&
               cv::pointPolygonTest(paper, cv::Point2f(point), true) < -near_fold;
    };
    if (fit.evidence) {
        for (const auto &line : fit.evidence->reference_lines) {
            if (!print.empty() && !paper.empty() &&
                std::any_of(line.points.begin(), line.points.end(), astray))
                continue;
            int on_edge = 0, on_fold = 0;
            for (const auto &point : line.points) {
                on_edge += detail::distanceToPaperEdges(fit, point) < 12.;
                on_fold += std::any_of(folds.begin(), folds.end(), [&](const PageFold &fold) {
                    return std::abs(fold.offset(point)) < near_fold;
                });
            }
            if (on_edge * 2 <= int(line.points.size()) && on_fold * 2 <= int(line.points.size()))
                points.insert(points.end(), line.points.begin(), line.points.end());
        }
    }
    if (points.size() < 4)
        return std::nullopt;
    std::vector<double> xs, ys;
    for (const auto &flat : fit.model.inverse(points))
        if (detail::finite(flat)) {
            xs.push_back(flat.x);
            ys.push_back(flat.y);
        }
    if (xs.size() < 4)
        return std::nullopt;
    FlatRect core{clampedRankQuantileOrNaN(xs, .01), clampedRankQuantileOrNaN(ys, .01),
                  clampedRankQuantileOrNaN(xs, .99), clampedRankQuantileOrNaN(ys, .99)};
    if (!(core.width() > 0) || !(core.height() > 0))
        return std::nullopt;
    return core;
}

FlatRect grownCore(FlatRect core, const PageModel &model, const cv::Mat &marks,
                   const Surface &surface, const cv::Mat &blocked) {
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(marks, labels, stats, centroids, 8);
    const double long_side = std::max(marks.cols, marks.rows);
    const double resolution = std::max(1., long_side / 3000.);
    const auto working_pixel = [&](cv::Point2d point) {
        return cv::Point(
            std::clamp(cvRound(point.x * surface.scale), 0, surface.luminance.cols - 1),
            std::clamp(cvRound(point.y * surface.scale), 0, surface.luminance.rows - 1));
    };
    std::vector<cv::Point2d> centers;
    for (int label = 1; label < count; ++label) {
        const int left = stats.at<int>(label, cv::CC_STAT_LEFT),
                  top = stats.at<int>(label, cv::CC_STAT_TOP),
                  width = stats.at<int>(label, cv::CC_STAT_WIDTH),
                  height = stats.at<int>(label, cv::CC_STAT_HEIGHT),
                  area = stats.at<int>(label, cv::CC_STAT_AREA);
        const int longest = std::max(width, height),
                  shortest = std::max(1, std::min(width, height));
        const bool compact = longest <= long_side * .15 && longest <= shortest * 12;
        const bool system = longest <= long_side * .9 && area >= 12 * resolution * longest &&
                            shortest >= 20 * resolution;
        if ((!compact && !system) || area < 50 * resolution * resolution ||
            longest < 10 * resolution)
            continue;
        const cv::Point2d center(centroids.at<double>(label, 0), centroids.at<double>(label, 1));
        if (blocked.at<std::uint8_t>(working_pixel(center)))
            continue;
        if (compact)
            centers.push_back(center);
        else
            for (const cv::Point2d &corner :
                 {cv::Point2d(left, top), cv::Point2d(left + width - 1, top),
                  cv::Point2d(left, top + height - 1),
                  cv::Point2d(left + width - 1, top + height - 1)})
                centers.push_back(corner);
    }
    const auto flat = model.inverse(centers);
    std::vector<double> rs, gs, ys, ts;
    for (std::size_t k = 0; k < centers.size(); ++k)
        if (detail::finite(flat[k]) && flat[k].x > core.x0 && flat[k].x < core.x1 &&
            flat[k].y > core.y0 && flat[k].y < core.y1) {
            const cv::Point working = working_pixel(centers[k]);
            rs.push_back(surface.red.at<float>(working));
            gs.push_back(surface.green.at<float>(working));
            ys.push_back(surface.luminance.at<float>(working));
            ts.push_back(surface.texture.at<float>(working));
        }
    const double r_ref = clampedRankQuantileOrNaN(rs, .5), g_ref = clampedRankQuantileOrNaN(gs, .5),
                 y_ref = clampedRankQuantileOrNaN(ys, .5), t_ref = clampedRankQuantileOrNaN(ts, .5);
    std::vector<cv::Point2d> candidates;
    for (std::size_t k = 0; k < centers.size(); ++k) {
        if (!detail::finite(flat[k]))
            continue;
        const cv::Point working = working_pixel(centers[k]);
        const double chroma = std::hypot(surface.red.at<float>(working) - r_ref,
                                         surface.green.at<float>(working) - g_ref) *
                              1000.;
        const double brightness = surface.luminance.at<float>(working) / std::max(20., y_ref);
        if (chroma < 20. && brightness > .6 && surface.texture.at<float>(working) < t_ref + 4.)
            candidates.push_back(flat[k]);
    }
    const FlatRect observed = core;
    const double limit_x = observed.width() * .2, limit_y = observed.height() * .2;
    for (int round = 0; round < 12; ++round) {
        const double reach = std::max(core.width(), core.height()) * .06;
        std::vector<double> xs{core.x0, core.x1}, ys_inside{core.y0, core.y1};
        for (const auto &point : candidates)
            if (point.x > core.x0 - reach && point.x < core.x1 + reach &&
                point.y > core.y0 - reach && point.y < core.y1 + reach) {
                xs.push_back(point.x);
                ys_inside.push_back(point.y);
            }
        const FlatRect grown{
            std::max(observed.x0 - limit_x, std::min(core.x0, clampedRankQuantileOrNaN(xs, .002))),
            std::max(observed.y0 - limit_y,
                     std::min(core.y0, clampedRankQuantileOrNaN(ys_inside, .002))),
            std::min(observed.x1 + limit_x, std::max(core.x1, clampedRankQuantileOrNaN(xs, .998))),
            std::min(observed.y1 + limit_y,
                     std::max(core.y1, clampedRankQuantileOrNaN(ys_inside, .998)))};
        if (grown.x0 == core.x0 && grown.y0 == core.y0 && grown.x1 == core.x1 &&
            grown.y1 == core.y1)
            break;
        core = grown;
    }
    return core;
}

FlatRect blankCore(const PageResult &fit, const Surface &surface) {
    const auto bounds = fit.model.music_bounds;
    std::vector<cv::Point2d> corners{{bounds[0], bounds[1]},
                                     {bounds[2], bounds[1]},
                                     {bounds[2], bounds[3]},
                                     {bounds[0], bounds[3]}};
    cv::Rect area({}, surface.luminance.size());
    std::vector<cv::Point> polygon;
    for (const auto &corner : fit.model.forward(corners))
        if (detail::finite(corner))
            polygon.emplace_back(cvRound(corner.x * surface.scale),
                                 cvRound(corner.y * surface.scale));
    if (polygon.size() == 4)
        area &= cv::boundingRect(polygon);
    if (area.empty())
        area = cv::Rect({}, surface.luminance.size());
    cv::Mat luminance;
    surface.luminance(area).convertTo(luminance, CV_8U);
    cv::Mat bright;
    cv::threshold(luminance, bright, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::Mat labels, stats, centroids;
    const int count =
        bright.empty() ? 0 : cv::connectedComponentsWithStats(bright, labels, stats, centroids, 8);
    int best = 0;
    for (int label = 1; label < count; ++label)
        if (!best || stats.at<int>(label, cv::CC_STAT_AREA) > stats.at<int>(best, cv::CC_STAT_AREA))
            best = label;
    cv::Rect region = best ? detail::componentBox(stats, best) : cv::Rect({}, area.size());
    region.x += area.x + region.width / 4;
    region.y += area.y + region.height / 4;
    region.width /= 2;
    region.height /= 2;
    const std::vector<cv::Point2d> image_corners{
        {region.x / surface.scale, region.y / surface.scale},
        {region.br().x / surface.scale, region.br().y / surface.scale}};
    const auto flat = fit.model.inverse(image_corners);
    return {std::min(flat[0].x, flat[1].x), std::min(flat[0].y, flat[1].y),
            std::max(flat[0].x, flat[1].x), std::max(flat[0].y, flat[1].y)};
}
} // namespace

cv::Mat punchedHoles(const cv::Mat &gray, const cv::Mat &page_inside) {
    cv::Mat holes = cv::Mat::zeros(gray.size(), CV_8U);
    std::vector<std::uint8_t> levels;
    for (int y = 0; y < gray.rows; y += 4)
        for (int x = 0; x < gray.cols; x += 4)
            if (page_inside.at<std::uint8_t>(y, x))
                levels.push_back(gray.at<std::uint8_t>(y, x));
    if (levels.empty())
        return holes;
    std::nth_element(levels.begin(), levels.begin() + levels.size() * 3 / 4, levels.end());
    const double paper = levels[levels.size() * 3 / 4];
    const double size = std::max(gray.cols, gray.rows);
    cv::Mat dark = gray < .45 * paper, blobs;
    const int opening = std::max(3, static_cast<int>(.008 * size)) | 1;
    detail::morphologyEx(dark, blobs, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, {opening, opening}));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(blobs, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    struct Disc {
        cv::Point2d center;
        double radius;
        std::vector<cv::Point> hull;
    };
    std::vector<Disc> discs;
    constexpr int kFrame = 3;
    for (const auto &contour : contours) {
        const cv::Rect box = cv::boundingRect(contour);
        const bool left = box.x <= kFrame, right = box.x + box.width >= gray.cols - kFrame,
                   top = box.y <= kFrame, bottom = box.y + box.height >= gray.rows - kFrame;
        if (int(left) + int(right) + int(top) + int(bottom) > 1)
            continue;
        double radius = 0.;
        if (left || right) {
            radius = box.height / 2.;
            if (box.width > 2.2 * radius || box.width < .3 * radius)
                continue;
        } else if (top || bottom) {
            radius = box.width / 2.;
            if (box.height > 2.2 * radius || box.height < .3 * radius)
                continue;
        } else {
            if (std::max(box.width, box.height) > 1.8 * std::min(box.width, box.height))
                continue;
            radius = std::max(box.width, box.height) / 2.;
        }
        if (radius < .005 * size || radius > .03 * size)
            continue;
        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);
        const double hull_area = cv::contourArea(hull), area = cv::contourArea(contour);
        cv::Mat blob = cv::Mat::zeros(box.size(), CV_8U);
        cv::drawContours(blob, std::vector<std::vector<cv::Point>>{contour}, 0, 255, cv::FILLED,
                         cv::LINE_8, cv::noArray(), INT_MAX, -box.tl());
        if (cv::countNonZero(blob & page_inside(box)) < .7 * cv::countNonZero(blob))
            continue;
        const bool cut = left || right || top || bottom;
        if (hull_area < (cut ? .3 : .6) * CV_PI * radius * radius || area < .6 * hull_area)
            continue;
        cv::Moments moments = cv::moments(hull);
        discs.push_back({{moments.m10 / moments.m00, moments.m01 / moments.m00}, radius, hull});
    }
    std::vector<std::uint8_t> punched(discs.size(), 0);
    for (int axis = 0; axis < 2; ++axis)
        for (std::size_t k = 0; k < discs.size(); ++k) {
            const auto across = [&](const Disc &disc) {
                return axis == 0 ? disc.center.x : disc.center.y;
            };
            const auto along = [&](const Disc &disc) {
                return axis == 0 ? disc.center.y : disc.center.x;
            };
            const double extent = axis == 0 ? gray.cols : gray.rows;
            const double place = across(discs[k]);
            if (std::min(place, extent - place) > .12 * extent)
                continue;
            std::vector<std::size_t> line{k};
            for (std::size_t m = 0; m < discs.size(); ++m)
                if (m != k && std::abs(across(discs[m]) - place) <= .015 * size &&
                    std::max(discs[m].radius, discs[k].radius) <=
                        2.2 * std::min(discs[m].radius, discs[k].radius) &&
                    std::abs(along(discs[m]) - along(discs[k])) > 4 * discs[k].radius)
                    line.push_back(m);
            if (line.size() >= 2)
                for (const auto m : line)
                    punched[m] = 1;
        }
    for (std::size_t k = 0; k < discs.size(); ++k)
        if (punched[k])
            cv::fillPoly(holes, std::vector<std::vector<cv::Point>>{discs[k].hull}, 255);
    const int rim = std::max(3, static_cast<int>(.003 * size)) | 1;
    detail::dilate(holes, holes, cv::getStructuringElement(cv::MORPH_ELLIPSE, {rim, rim}));
    return holes;
}

namespace {
void recoverShortSheet(const cv::Mat &bgr, const cv::Mat &blocked, cv::Mat &page,
                       std::vector<cv::Point> &tight, json &support) {
    const auto box = cv::boundingRect(page);
    if (bgr.type() != CV_8UC3 || bgr.size() != page.size() || box.width < .56 * page.cols ||
        box.height > .46 * page.rows || box.height < .16 * page.rows ||
        box.height > .89 * box.width || box.x < .05 * page.cols || box.br().x > .95 * page.cols ||
        page.rows < 1.12 * page.cols)
        return;
    const bool down = box.br().y < .6 * page.rows;
    if (!down && box.y < .4 * page.rows)
        return;
    cv::Mat hsv, sat;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    cv::extractChannel(hsv, sat, 1);
    hsv.release();
    const int step = std::max(3, box.width / 110);
    cv::blur(sat, sat, {step, step});
    const auto transition = [&](cv::Point origin, cv::Point direction, int range) {
        int best = -1, strength = 24;
        for (int i = -range; i <= range; ++i) {
            const auto p = origin + direction * i;
            const auto a = p - direction * step, b = p + direction * step;
            if (a.inside({0, 0, sat.cols, sat.rows}) && b.inside({0, 0, sat.cols, sat.rows})) {
                const int value = sat.at<uchar>(b) - sat.at<uchar>(a);
                if (value > strength) {
                    strength = value;
                    best = direction.x ? p.x : p.y;
                }
            }
        }
        return best;
    };
    const auto fit = [&](const std::vector<cv::Point2f> &points, int count) {
        if (points.size() < .65 * count)
            return cv::Vec4f();
        cv::Vec4f line;
        cv::fitLine(points, line, cv::DIST_L1, 0., .01, .01);
        if (std::abs(line[1]) > .10)
            return cv::Vec4f();
        int agree = 0;
        for (auto p : points)
            agree += std::abs((p.y - line[3]) * line[0] - (p.x - line[2]) * line[1]) < step;
        return agree >= .58 * count ? line : cv::Vec4f();
    };
    const auto at = [](const cv::Vec4f &line, double x) {
        return line[3] + (x - line[2]) * line[1] / line[0];
    };
    std::vector<cv::Point2f> samples;
    const int edge = down ? box.br().y : box.y, sign = down ? 1 : -1;
    const int gap = down ? page.rows - edge : edge;
    for (int k = 0; k < 41; ++k) {
        const int x = box.x + (k + 5) * box.width / 50;
        const int y = transition({x, edge + sign * (gap * 3 / 5)}, {0, sign}, gap / 3);
        if (y >= 0)
            samples.emplace_back(x, y);
    }
    const auto end = fit(samples, 41);
    if (!end[0])
        return;
    const double reach = sign * (at(end, box.x + box.width * .5) - edge);
    if (reach < .24 * page.rows || reach + box.height < 1.04 * box.width)
        return;
    std::vector<cv::Point> corners;
    for (int side : {-1, 1}) {
        const int x = side < 0 ? box.x : box.br().x - 1;
        samples.clear();
        for (int k = 0; k < 47; ++k) {
            const int y = edge + sign * cvRound((reach + box.height) * (k + 2) / 50 - box.height);
            const int border = transition({x, y}, {side, 0}, 6 * step);
            if (border >= 0)
                samples.emplace_back(y, border);
        }
        const auto boundary = fit(samples, 47);
        if (!boundary[0])
            return;
        const int start = edge - sign * box.height / 3;
        const int y = cvRound(at(end, at(boundary, at(end, x)))) - sign * step / 2;
        const int near = cvRound(at(boundary, start)), far = cvRound(at(boundary, y));
        if (std::abs(near - x) > 4 * step || std::abs(far - x) > 6 * step)
            return;
        corners.emplace_back(near - side * step / 2, start);
        corners.emplace_back(far - side * step / 2, y);
    }
    std::swap(corners[2], corners[3]);
    cv::Mat extra = cv::Mat::zeros(page.size(), CV_8U);
    cv::fillConvexPoly(extra, corners, 255);
    if (cv::countNonZero(extra & blocked) > .01 * cv::countNonZero(extra))
        return;
    page |= extra & ~blocked;
    tight = regionOutline(page);
    support["extended_sheet"] = true;
}

void recoverSheet(const PageResult &fit, const cv::Mat &image, const cv::Mat &blocked,
                  cv::Mat &page, std::vector<cv::Point> &tight, json &support) {
    if (!fit.staves.empty() || !fit.evidence || fit.evidence->reference_boundary != "paper edges" ||
        !fit.model.diagnostics.is_object() ||
        fit.model.diagnostics.contains("mixed_print_directions"))
        return;
    const auto current = cv::boundingRect(page);
    const bool narrow =
        current.width < .54 * current.height && support.value("reliable_layer_sides", 4) < 4;
    if (fit.evidence->page_edges.size() >= 3 && !narrow &&
        !fit.model.diagnostics.value("physical_rectangle_fallback", false))
        return;
    const int clipped = !narrow ? 0 : current.x == 0 ? -1 : current.br().x == image.cols ? 1 : 0;
    std::vector<cv::Point> hull;
    if (fit.model.diagnostics.contains("measured_sheet")) {
        for (const auto *name : {"top", "right", "bottom", "left"}) {
            const auto &edges = fit.evidence->physical_page_edges;
            const auto edge = edges.find(name);
            if (edge == edges.end() || edge->second.empty())
                return;
            hull.emplace_back(edge->second.front());
        }
    } else
        hull = detail::measuredSheet(image, fit.evidence->text_baselines, clipped);
    if (hull.empty())
        return;
    cv::Mat mask = cv::Mat::zeros(image.size(), CV_8U);
    cv::fillConvexPoly(mask, hull, 255);
    const int area = cv::countNonZero(mask);
    const int covered = cv::countNonZero(page & mask);
    if (covered > .93 * area || covered < .46 * area || covered < .77 * cv::countNonZero(page))
        return;
    mask &= ~blocked;
    if (cv::countNonZero(mask) < .95 * area)
        return;
    page = std::move(mask);
    tight = regionOutline(page);
    support["measured_sheet"] = true;
    support["status"] = "corroborated";
}

void recoverDocumentFrame(const PageResult &fit, const cv::Mat &blocked, cv::Mat &page,
                          std::vector<cv::Point> &tight, json &support) {
    if (!fit.evidence || !fit.model.diagnostics.is_object() ||
        fit.evidence->physical_page_edges.size() != 4)
        return;
    const bool paper = fit.model.diagnostics.contains("mixed_print_directions");
    if (!paper &&
        (!fit.model.diagnostics.value("physical_rectangle_fallback", false) ||
         !fit.evidence->text_baselines.empty() || fit.evidence->reference_lines.size() < 3))
        return;
    std::vector<cv::Point> points, hull;
    for (const auto &[name, line] : fit.evidence->physical_page_edges) {
        if (line.size() < 8)
            return;
        for (auto point : line)
            if (detail::finite(point))
                points.emplace_back(cvRound(point.x), cvRound(point.y));
    }
    if (points.empty())
        return;
    cv::convexHull(points, hull);
    const double area = cv::contourArea(hull);
    const auto sheet = cv::boundingRect(hull);
    if (area < (paper ? .27 : .45) * page.total() || area < .90 * sheet.area())
        return;
    if (paper) {
        cv::Mat mask = cv::Mat::zeros(page.size(), CV_8U);
        cv::fillConvexPoly(mask, hull, 255);
        mask &= ~blocked;
        if (cv::countNonZero(mask) < .97 * area || cv::countNonZero(page & mask) < .75 * area)
            return;
        page = std::move(mask);
        tight = regionOutline(page);
        support["chromatic_outline"] = true;
        support["status"] = "corroborated";
        return;
    }
    const auto box = cv::boundingRect(page);
    const int size = cv::countNonZero(page);
    const bool strip =
        box.width < .22 * sheet.width && box.height > .72 * sheet.height &&
        (box.br().x < sheet.x + .12 * sheet.width || box.x > sheet.br().x - .12 * sheet.width);
    if (!strip && (size < .30 * area || size > .85 * area))
        return;
    cv::Mat mask = cv::Mat::zeros(page.size(), CV_8U);
    cv::fillConvexPoly(mask, hull, 255);
    mask &= ~blocked;
    if (cv::countNonZero(mask) < .86 * area ||
        (!strip && cv::countNonZero(page & mask) < .96 * size))
        return;
    bool crossing = false;
    for (const auto &rule : fit.evidence->reference_lines) {
        if (rule.points.size() < 12)
            continue;
        const auto &a = rule.points.front();
        const auto &b = rule.points.back();
        if (rule.orientation == 0 && std::abs(a.y - b.y) > .63 * sheet.height)
            crossing |= std::min(a.y, b.y) < box.y - .1 * sheet.height ||
                        std::max(a.y, b.y) > box.br().y + .1 * sheet.height;
        if (rule.orientation == 1 && std::abs(a.x - b.x) > .63 * sheet.width)
            crossing |= std::min(a.x, b.x) < box.x - .1 * sheet.width ||
                        std::max(a.x, b.x) > box.br().x + .1 * sheet.width;
    }
    if (!strip && !crossing)
        return;
    if (strip)
        page = std::move(mask);
    else
        page |= mask;
    tight.clear();
    support["document_frame"] = {sheet.x, sheet.y, sheet.width, sheet.height};
    support["status"] = "corroborated";
}

void recoverWeakPageSides(cv::Mat &page, std::vector<cv::Point> &tight_outline,
                          const PageResult &fit, const std::vector<SideEdge> &sides,
                          const FlatRect &observed, const std::vector<cv::Point2d> &flat,
                          cv::Size working, const cv::Mat &blocked, const PaperOutline *physical,
                          json &diagnostics, const PipelineCallbacks &callbacks) {
    std::array<bool, 4> weak{};
    int reliable = 0;
    for (int side = 0; side < 4; ++side) {
        const auto &measurement = diagnostics["sides"][kSideNames[side]];
        const double evidence = measurement.value("mean_evidence", 0.);
        const auto edge = measurement.value("first_edge", json::object());
        weak[side] = detail::weakLayerBoundary(
            evidence, edge.value("support", 0.), measurement.value("refined", "") == "coarse",
            edge.value("step", std::numeric_limits<double>::infinity()),
            edge.value("hue_change", std::numeric_limits<double>::infinity()),
            edge.value("material_observations", std::size_t(0)),
            edge.value("sampled_rows", std::size_t(0)));
        const auto leaf = measurement.value("leaf_choice", std::string());
        weak[side] = weak[side] && measurement.value("refined", "") != "paper to background" &&
                     (leaf.empty() || leaf == "background beyond");
        reliable += (std::isfinite(evidence) && evidence >= 1.5) || !leaf.empty();
    }
    const int original_area = cv::countNonZero(page);
    const bool collapsed = original_area < .01 * page.total() && reliable == 0;
    diagnostics["page_support"] = {{"status", collapsed ? "insufficient" : "measured"},
                                   {"layer_area_pixels", original_area},
                                   {"reliable_layer_sides", reliable}};
    if (!physical || physical->observed_mask.empty() ||
        physical->observed_mask.size() != page.size() || !std::isfinite(physical->confidence) ||
        physical->diagnostics.contains("target_paper_on_sheet"))
        return;
    json eligible_sides = json::array();
    std::array<double, 4> uncertainty{};
    double minimum_side_length = std::numeric_limits<double>::infinity();
    for (int side = 0; side < 4; ++side) {
        const bool measured_side =
            physical->confidence >= .85 &&
            detail::hasMeasuredPaperSide(physical->diagnostics, kSideNames[side], page.size());
        const bool observed_silhouette =
            physical->confidence >= .70 &&
            detail::hasObservedSilhouetteSide(physical->diagnostics, kSideNames[side]);
        weak[side] = weak[side] && (measured_side || observed_silhouette);
        if (!weak[side])
            continue;
        eligible_sides.push_back(kSideNames[side]);
        uncertainty[side] = detail::measuredSupportUncertainty(
            physical->diagnostics, kSideNames[side], page.size(), physical->uncertainty_px);
        const auto &edge = sides[side];
        std::vector<cv::Point2d> points;
        for (int k = 0; k <= 16; ++k) {
            const double along =
                edge.along.front() + (edge.along.back() - edge.along.front()) * k / 16.;
            points.emplace_back(side < 2 ? cv::Point2d(edge.at(along), along)
                                         : cv::Point2d(along, edge.at(along)));
        }
        points = fit.model.forward(points);
        double length = 0.;
        for (std::size_t k = 0; k < points.size(); ++k) {
            if (!detail::finite(points[k]))
                return;
            if (k)
                length += cv::norm(points[k] - points[k - 1]);
        }
        minimum_side_length = std::min(minimum_side_length, length);
    }
    if (eligible_sides.empty())
        return;
    cv::Mat eligible(working, CV_8U, cv::Scalar(0)), core(working, CV_8U, cv::Scalar(0));
    for (int y = 0; y < working.height; ++y) {
        if (y % 64 == 0)
            detail::checkCancelled(callbacks);
        auto *allowed = eligible.ptr<unsigned char>(y);
        auto *target = core.ptr<unsigned char>(y);
        for (int x = 0; x < working.width; ++x) {
            const auto &point = flat[y * working.width + x];
            if (!detail::finite(point))
                continue;
            target[x] = point.x >= observed.x0 && point.x <= observed.x1 &&
                                point.y >= observed.y0 && point.y <= observed.y1
                            ? 255
                            : 0;
            unsigned char outside_weak = 0;
            bool crosses_reliable = false;
            for (int side = 0; side < 4; ++side)
                if (!sides[side].inside(point)) {
                    if (weak[side])
                        outside_weak |= 1 << side;
                    crosses_reliable = crosses_reliable || !weak[side];
                }
            allowed[x] = !crosses_reliable ? outside_weak : 0;
        }
    }
    cv::resize(eligible, eligible, page.size(), 0, 0, cv::INTER_NEAREST);
    cv::resize(core, core, page.size(), 0, 0, cv::INTER_NEAREST);
    cv::Mat outside_sides = eligible.clone();
    eligible = eligible != 0;
    core &= page;
    if (collapsed) {
        diagnostics["page_support"]["reason"] =
            "target layer is too small and has no reliable side";
        return;
    }
    json recovered = {{"eligible_sides", eligible_sides},
                      {"physical_confidence", physical->confidence},
                      {"physical_uncertainty_pixels", physical->uncertainty_px},
                      {"physical_side_evidence",
                       physical->diagnostics.value("silhouette_side_evidence", json::object())}};
    const cv::Mat extension = detail::measuredPageExtension(
        page, physical->observed_mask, eligible, core, blocked, minimum_side_length, recovered,
        [&] { detail::checkCancelled(callbacks); });
    if (!extension.empty()) {
        const auto guarded =
            detail::guardedPageExtension(physical->observed_mask, extension, outside_sides,
                                         uncertainty, [&] { detail::checkCancelled(callbacks); });
        if (cv::countNonZero(guarded != extension))
            tight_outline = regionOutline(page | guarded);
        recovered["tight_added_pixels"] = cv::countNonZero(guarded);
        recovered["tight_support_uncertainty_pixels"] = json::object();
        for (int side = 0; side < 4; ++side)
            if (weak[side])
                recovered["tight_support_uncertainty_pixels"][kSideNames[side]] = uncertainty[side];
        page |= extension;
        diagnostics["page_support"]["status"] = "corroborated";
        diagnostics["recovered_page_support"] = std::move(recovered);
    } else {
        diagnostics["page_support"]["physical_proposal_rejected"] = std::move(recovered);
    }
}

std::optional<FlatRect> markedCore(const PageResult &fit, const Surface &surface) {
    if (!detail::withoutAutoCorrection(fit))
        return std::nullopt;
    cv::Mat marks = surface.marks > .5f, labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(marks, labels, stats, centroids, 8);
    if (count < 40)
        return std::nullopt;
    std::vector<cv::Point2d> centers;
    for (int label = 1; label < count; ++label)
        centers.emplace_back(centroids.at<double>(label, 0), centroids.at<double>(label, 1));
    const double company = .03 * std::max(marks.cols, marks.rows);
    std::vector<cv::Point2d> kept;
    for (const auto &center : centers) {
        int near = 0;
        for (const auto &other : centers)
            near += cv::norm(other - center) <= company;
        if (near >= 4)
            kept.push_back(center / surface.scale);
    }
    if (kept.size() < 30)
        return std::nullopt;
    std::vector<double> xs, ys;
    for (const auto &flat : fit.model.inverse(kept))
        if (detail::finite(flat)) {
            xs.push_back(flat.x);
            ys.push_back(flat.y);
        }
    if (xs.size() < 30)
        return std::nullopt;
    FlatRect core{clampedRankQuantileOrNaN(xs, .01), clampedRankQuantileOrNaN(ys, .01),
                  clampedRankQuantileOrNaN(xs, .99), clampedRankQuantileOrNaN(ys, .99)};
    if (!(core.width() > 0) || !(core.height() > 0))
        return std::nullopt;
    return core;
}

FlatRect printedCore(const PageResult &fit, const std::vector<PageFold> &found_folds,
                     int image_width, const Surface &surface,
                     const std::vector<cv::Point2f> &paper = {}) {
    if (auto observed = observedCore(fit, found_folds, .01 * image_width, paper))
        return *observed;
    if (auto marked = markedCore(fit, surface))
        return *marked;
    return blankCore(fit, surface);
}

struct OtherPages {
    cv::Mat blocked, other_paper;
};
OtherPages otherPages(const Document &document, std::size_t page,
                      const std::vector<PageFold> &found_folds,
                      const std::vector<BoundingFold> &bounding_folds, int image_width,
                      const Surface &surface, const FlatRect &own_core) {
    const auto &fit = document.pages.at(page);
    const cv::Size working = surface.luminance.size();
    cv::Mat blocked = cv::Mat::zeros(working, CV_8U), other_paper = cv::Mat::zeros(working, CV_8U);
    for (std::size_t other = 0; other < document.pages.size(); ++other) {
        if (other == page || detail::pagesStacked(document))
            continue;
        const auto &other_fit = detail::pageSeenFrom(document, page, other);
        const FlatRect other_core = printedCore(other_fit, found_folds, image_width, surface);
        const auto outline = workingOutline(other_core, other_fit.model, surface.scale);
        if (outline.size() >= 3)
            cv::fillPoly(blocked, std::vector<std::vector<cv::Point>>{outline}, 255);
        std::vector<cv::Point2d> line;
        bool paper_edge = false;
        if (other_fit.evidence) {
            const auto &edges = other_fit.evidence->physical_page_edges;
            const auto facing = edges.find(other > page ? "left" : "right");
            if (facing != edges.end() && facing->second.size() >= 10) {
                double sy = 0, sx = 0, syy = 0, sxy = 0, low = 1e18, high = -1e18;
                for (const auto &point : facing->second) {
                    sy += point.y;
                    sx += point.x;
                    syy += point.y * point.y;
                    sxy += point.x * point.y;
                    low = std::min(low, point.y);
                    high = std::max(high, point.y);
                }
                const double n = double(facing->second.size());
                const double variance = syy - sy * sy / n;
                const double image_height = working.height / surface.scale;
                if (variance > 0 && high - low >= .6 * image_height) {
                    const double a = (sxy - sx * sy / n) / variance, b = (sx - a * sy) / n;
                    for (int k = 0; k <= 16; ++k) {
                        const double y = image_height * k / 16.;
                        line.push_back(cv::Point2d(a * y + b, y) * surface.scale);
                    }
                    const auto own = workingOutline(own_core, fit.model, surface.scale);
                    bool crosses = false;
                    for (const auto &point : line)
                        crosses = crosses ||
                                  (own.size() >= 3 && cv::pointPolygonTest(own, point, false) > 0);
                    const auto other_print =
                        other_fit.model.forward(cv::Point2d((other_core.x0 + other_core.x1) / 2.,
                                                            (other_core.y0 + other_core.y1) / 2.));
                    const bool past_fold = std::any_of(
                        bounding_folds.begin(), bounding_folds.end(), [&](const auto &bound) {
                            const auto inside = [&](cv::Point2d point) {
                                return bound.page_side * bound.fold.offset(point);
                            };
                            return bound.fold.vertical && inside(other_print) < 0. &&
                                   inside(line[8] / surface.scale) > .01 * image_width;
                        });
                    paper_edge = !crosses && !past_fold;
                    if (!paper_edge)
                        line.clear();
                }
            }
        }
        if (!paper_edge) {
            std::vector<cv::Point2d> near_edge;
            const double x = other > page ? other_core.x0 : other_core.x1;
            for (int k = 0; k <= 16; ++k)
                near_edge.emplace_back(x, other_core.y0 + other_core.height() * k / 16.);
            for (const auto &point : other_fit.model.forward(near_edge))
                if (detail::finite(point))
                    line.push_back(point * surface.scale);
        }
        if (line.size() < 2)
            continue;
        const auto extended = [](cv::Point2d from, cv::Point2d towards, double y) {
            const cv::Point2d direction = towards - from;
            return std::abs(direction.y) < 1e-6 ? cv::Point2d(from.x, y)
                                                : from + direction * ((y - from.y) / direction.y);
        };
        std::vector<cv::Point> region;
        const double beyond = other > page ? working.width + 10. : -10.;
        region.emplace_back(cvRound(beyond), -10);
        const std::size_t reach_back = std::min<std::size_t>(line.size() - 1, 10);
        const auto top = extended(line[0], line[reach_back], -10.);
        region.emplace_back(cvRound(top.x), -10);
        for (const auto &point : line)
            region.emplace_back(cvRound(point.x), cvRound(point.y));
        const auto bottom =
            extended(line.back(), line[line.size() - 1 - reach_back], working.height + 10.);
        region.emplace_back(cvRound(bottom.x), working.height + 10);
        region.emplace_back(cvRound(beyond), working.height + 10);
        cv::fillPoly(blocked, std::vector<std::vector<cv::Point>>{region}, 255);
        if (paper_edge)
            cv::fillPoly(other_paper, std::vector<std::vector<cv::Point>>{region}, 255);
    }
    return {std::move(blocked), std::move(other_paper)};
}

bool foldBetween(const std::vector<BoundingFold> &bounding_folds,
                 const std::vector<cv::Point> &other_print, double clearance) {
    return std::any_of(bounding_folds.begin(), bounding_folds.end(), [&](const auto &bound) {
        return bound.fold.vertical &&
               detail::measureFoldPrint(bound.fold, other_print, clearance).page_side ==
                   -bound.page_side;
    });
}

bool printCrosses(const detail::PageAssignment &line, const cv::Mat &marks,
                  const std::vector<cv::Point> &print) {
    if (line.points.empty() || print.size() < 3)
        return false;
    cv::Mat labels, printed = cv::Mat::zeros(marks.size(), CV_8U);
    cv::fillConvexPoly(printed, print, 255);
    const std::size_t count = cv::connectedComponents(marks, labels, 8, CV_32S);
    std::vector<std::uint8_t> in_print(count, 0);
    for (int y = 0; y < marks.rows; ++y)
        for (int x = 0; x < marks.cols; ++x)
            if (printed.at<std::uint8_t>(y, x))
                in_print[labels.at<int>(y, x)] = 1;
    in_print[0] = 0;
    const int top = std::max(0, cvCeil(line.points.front().y)),
              bottom = std::min(marks.rows - 1, cvFloor(line.points.back().y));
    for (int y = top; y <= bottom; ++y) {
        const int x = cvRound(line.column(y));
        if (x >= 0 && x < marks.cols && in_print[labels.at<int>(y, x)])
            return true;
    }
    return false;
}

cv::Mat assignedPage(const Document &document, std::size_t page,
                     const std::vector<PageFold> &found_folds,
                     const std::vector<BoundingFold> &bounding_folds, const cv::Mat &marks,
                     cv::Mat &blocked, json &diagnostics, const PipelineCallbacks &callbacks) {
    const cv::Size size = marks.size();
    const auto &fit = document.pages.at(page);
    cv::Mat assigned_page;
    diagnostics["page_assignment"] = json::array();
    if (!fit.folds && !document.options.boundary && document.pages.size() == 2) {
        const auto &other = detail::pageSeenFrom(document, page, 1 - page);
        const auto other_print = detail::targetInkOutline(other, found_folds, .01 * size.width);
        const auto assignment = detail::facingPageAssignment(fit.model, other.model);
        const auto print = detail::targetInkOutline(fit, found_folds, .01 * size.width);
        const double clearance = .005 * size.width;
        if (foldBetween(bounding_folds, other_print, clearance) &&
            printCrosses(assignment, marks, print))
            return assigned_page;
        assigned_page = detail::assignedPageMask(assignment, size, print, other_print, clearance,
                                                 [&] { detail::checkCancelled(callbacks); });
        if (!assigned_page.empty()) {
            cv::Mat excluded;
            cv::resize(255 - assigned_page, excluded, blocked.size(), 0, 0, cv::INTER_NEAREST);
            blocked |= excluded;
            diagnostics["page_assignment"].push_back(
                {{"method", "gap between independently fitted printed pages"},
                 {"other_page", 1 - page},
                 {"other_on_right", assignment.other_on_right},
                 {"points", json::array()}});
            for (const auto &point : assignment.points)
                diagnostics["page_assignment"].back()["points"].push_back({point.x, point.y});
        }
    }
    return assigned_page;
}

cv::Mat edgeDiscount(const Surface &surface, const std::vector<cv::Point2d> &flat,
                     const FlatRect &core) {
    const cv::Size working = surface.luminance.size();
    cv::Mat discount = surface.marks.clone();
    const double margin = std::max(core.width(), core.height()) * .03;
    for (int y = 0; y < working.height; ++y)
        for (int x = 0; x < working.width; ++x) {
            const auto &point = flat[y * working.width + x];
            if (detail::finite(point) && point.x > core.x0 - margin && point.x < core.x1 + margin &&
                point.y > core.y0 - margin && point.y < core.y1 + margin)
                discount.at<float>(y, x) =
                    std::max(discount.at<float>(y, x), surface.all_marks.at<float>(y, x));
        }
    cv::blur(discount, discount, {5, 5});
    return discount;
}

FineSurface pageContent(const cv::Mat &bgr, const cv::Mat &gray, const cv::Mat &marks,
                        cv::Mat print_like, const FlatRect &observed, const PageModel &model,
                        const Surface &surface, const cv::Mat &blocked) {
    const cv::Size working = surface.luminance.size();
    FineSurface fine = fineSurface(bgr, gray, marks);
    cv::Mat observed_area = cv::Mat::zeros(gray.size(), CV_8U);
    const auto observed_outline = workingOutline(observed, model, 1.);
    if (observed_outline.size() >= 3)
        cv::fillPoly(observed_area, std::vector<std::vector<cv::Point>>{observed_outline}, 255);
    const cv::Rect observed_box = cv::boundingRect(observed_area);
    const int around =
        std::max(3, static_cast<int>(.02 * std::max(observed_box.width, observed_box.height))) | 1;
    cv::Mat near_observed;
    detail::dilate(observed_area, near_observed,
                   cv::getStructuringElement(cv::MORPH_ELLIPSE, {around, around}));
    const cv::Mat attached = marks & near_observed;
    cv::Mat core_marks;
    detail::dilate(attached, core_marks, cv::getStructuringElement(cv::MORPH_ELLIPSE, {9, 9}));
    cv::Mat core_float;
    core_marks.convertTo(core_float, CV_32F, 1. / 255);
    cv::max(fine.marks, core_float, fine.marks);
    cv::Mat on_paper;
    {
        std::vector<double> rs, gs, ys;
        cv::Mat observed_working;
        cv::resize(observed_area, observed_working, working, 0, 0, cv::INTER_NEAREST);
        for (int y = 0; y < working.height; y += 2)
            for (int x = 0; x < working.width; x += 2)
                if (observed_working.at<std::uint8_t>(y, x)) {
                    rs.push_back(surface.red.at<float>(y, x));
                    gs.push_back(surface.green.at<float>(y, x));
                    ys.push_back(surface.luminance.at<float>(y, x));
                }
        const double r_ref = rs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(rs, .5),
                     g_ref = gs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(gs, .5),
                     y_ref = ys.empty() ? 200. : std::max(20., clampedRankQuantileOrNaN(ys, .5));
        cv::Mat like(working, CV_8U);
        for (int y = 0; y < working.height; ++y)
            for (int x = 0; x < working.width; ++x) {
                const double chroma = std::hypot(surface.red.at<float>(y, x) - r_ref,
                                                 surface.green.at<float>(y, x) - g_ref) *
                                      1000.;
                like.at<std::uint8_t>(y, x) =
                    chroma < 20. && surface.luminance.at<float>(y, x) > .5 * y_ref &&
                            surface.texture.at<float>(y, x) < 6.
                        ? 255
                        : 0;
            }
        cv::resize(like, on_paper, gray.size(), 0, 0, cv::INTER_NEAREST);
    }
    {
        cv::Mat labels, stats, centroids;
        const int count =
            cv::connectedComponentsWithStats(print_like, labels, stats, centroids, 8, CV_32S);
        std::vector<std::uint8_t> keep(count, 0);
        for (int label = 1; label < count; ++label) {
            const cv::Rect box =
                (detail::componentBox(stats, label) - cv::Point(3, 3) + cv::Size(6, 6)) &
                cv::Rect(0, 0, gray.cols, gray.rows);
            keep[label] = cv::mean(on_paper(box))[0] > 127.;
        }
        detail::parallelChunks(labels.rows, 64, [&](int begin, int end) {
            for (int y = begin; y < end; ++y)
                for (int x = 0; x < labels.cols; ++x)
                    if (!keep[labels.at<int>(y, x)])
                        print_like.at<std::uint8_t>(y, x) = 0;
        });
    }
    cv::Mat content = attached | print_like;
    cv::Mat other_pages;
    cv::resize(blocked, other_pages, gray.size(), 0, 0, cv::INTER_NEAREST);
    content &= ~other_pages;
    content.convertTo(fine.content, CV_32F, 1. / 255);
    cv::Mat core_print = marks & observed_area & ~other_pages;
    core_print.convertTo(fine.core_print, CV_32F, 1. / 255);
    cv::Mat glyphs = print_like & ~other_pages;
    detail::dilate(glyphs, glyphs, cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3}));
    glyphs.convertTo(fine.glyphs, CV_32F, 1. / 255);
    cv::Mat ink;
    detail::dilate(content, ink, cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7}));
    ink.convertTo(fine.ink, CV_32F, 1. / 255);
    cv::Mat near_content;
    detail::dilate(content, near_content, cv::getStructuringElement(cv::MORPH_ELLIPSE, {25, 25}));
    near_content.convertTo(near_content, CV_32F, 1. / 255);
    cv::max(fine.marks, near_content, fine.marks);
    return fine;
}

std::vector<SideEdge> pageSides(const Document &document, std::size_t page, const FlatRect &core,
                                const FlatRect &observed, const Surface &surface,
                                const cv::Mat &blocked, const cv::Mat &other_paper,
                                const cv::Mat &blocked_full, const cv::Mat &discount,
                                const FineSurface &fine, json &diagnostics,
                                const PipelineCallbacks &callbacks) {
    const auto &fit = document.pages.at(page);
    cv::Mat blocked_float, other_float, blocked_fine;
    blocked.convertTo(blocked_float, CV_32F, 1. / 255);
    other_paper.convertTo(other_float, CV_32F, 1. / 255);
    blocked_full.convertTo(blocked_fine, CV_32F, 1. / 255);
    std::vector<SideEdge> rough(4);
    std::array<json, 4> rough_diag;
    detail::parallelTasks(4, [&](int side) {
        rough[side] = findSide(side, core, fit.model, surface, blocked_float, other_float, discount,
                               rough_diag[side]);
    });
    for (int side = 0; side < 4; ++side)
        if (rough_diag[side].contains("sides") &&
            rough_diag[side]["sides"].contains(kSideNames[side]))
            diagnostics["sides"][kSideNames[side]] =
                std::move(rough_diag[side]["sides"][kSideNames[side]]);
    detail::checkCancelled(callbacks);
    const auto rough_middle = [](const SideEdge &edge) {
        return clampedRankQuantileOrNaN(edge.across, .5);
    };
    rough[0].endAt(rough_middle(rough[2]), rough_middle(rough[3]));
    rough[1].endAt(rough_middle(rough[2]), rough_middle(rough[3]));
    rough[2].endAt(rough_middle(rough[0]), rough_middle(rough[1]));
    rough[3].endAt(rough_middle(rough[0]), rough_middle(rough[1]));
    const auto corners = pageCorners(rough);
    static constexpr std::array<std::array<int, 2>, 4> kEnds{{{0, 3}, {1, 2}, {0, 1}, {3, 2}}};
    std::vector<SideEdge> sides(4);
    std::array<json, 4> side_diag;
    detail::parallelTasks(4, [&](int side) {
        detail::checkCancelled(callbacks);
        const bool vertical = side < 2;
        const auto &first = corners[kEnds[side][0]], &last = corners[kEnds[side][1]];
        const double from = vertical ? first.y : first.x, to = vertical ? last.y : last.x;
        std::optional<std::pair<double, double>> span;
        if (to - from > 0)
            span = std::make_pair(from + .03 * (to - from), to - .03 * (to - from));
        const bool faces_page = document.pages.size() == 2 &&
                                side == (detail::pagesStacked(document) ? 3 : 1) - int(page);
        sides[side] =
            refineSide(findSide(side, core, fit.model, surface, blocked_float, other_float,
                                discount, side_diag[side], span),
                       observed, fit.model, fine, blocked_fine, faces_page, side_diag[side]);
    });
    for (int side = 0; side < 4; ++side)
        if (side_diag[side].contains("sides") &&
            side_diag[side]["sides"].contains(kSideNames[side]))
            diagnostics["sides"][kSideNames[side]] =
                std::move(side_diag[side]["sides"][kSideNames[side]]);
    return sides;
}

std::array<LeafEdge, 4> leafSides(std::vector<SideEdge> &sides, const Document &document,
                                  std::size_t page, const FlatRect &observed, const FlatRect &core,
                                  const FineSurface &fine, const cv::Mat &blocked_full,
                                  const PaperOutline *physical, json &diagnostics,
                                  const PipelineCallbacks &callbacks) {
    const auto &fit = document.pages.at(page);
    const int facing =
        document.pages.size() == 2 ? (detail::pagesStacked(document) ? 3 : 1) - int(page) : -1;
    bool slip = false;
    if (physical && physical->boundary.size() >= 3 &&
        !physical->diagnostics.contains("target_paper_on_sheet")) {
        std::vector<cv::Point2f> paper(physical->boundary.begin(), physical->boundary.end());
        const auto found = pageOutline(sides, fit.model);
        slip = found.size() >= 3 && cv::contourArea(found) < .3 * cv::contourArea(paper);
        diagnostics["slip_on_paper"] = slip;
    }
    FineSurface leaf_surface = fine;
    leaf_surface.content = fine.core_print;
    leaf_surface.ink = fine.glyphs;
    if (physical && physical->confidence >= .7 &&
        physical->observed_mask.size() == blocked_full.size() &&
        !physical->diagnostics.contains("target_paper_on_sheet"))
        physical->observed_mask.convertTo(leaf_surface.paper, CV_32F, 1. / 255);
    cv::Mat blocked_fine;
    blocked_full.convertTo(blocked_fine, CV_32F, 1. / 255);
    std::vector<std::pair<std::optional<SideEdge>, LeafEdge>> leaves(4);
    const auto measure = [&] {
        std::array<json, 4> records;
        for (const auto &edge : sides)
            if (edge.side != facing)
                records[edge.side] = diagnostics["sides"][kSideNames[edge.side]];
        detail::parallelTasks(static_cast<int>(sides.size()), [&](int idx) {
            detail::checkCancelled(callbacks);
            const auto &edge = sides[idx];
            if (edge.side == facing)
                return;
            leaves[edge.side] = leafSide(edge, observed, core, fit.model, fit.staves, leaf_surface,
                                         blocked_fine, slip, records[edge.side]);
        });
        int sheet_sides = 0;
        for (const auto &edge : sides) {
            if (edge.side == facing)
                continue;
            diagnostics["sides"][kSideNames[edge.side]] = std::move(records[edge.side]);
            sheet_sides +=
                diagnostics["sides"][kSideNames[edge.side]].value("sheet_beyond", 0.) >= .8;
        }
        return sheet_sides;
    };
    if (measure() >= 3 && !slip) {
        slip = true;
        diagnostics["slip_on_paper"] = "sheet beyond three sides";
        measure();
    }
    const auto sheet = [&](int side) {
        return leaves[side].first && leaves[side].second.beyond == LeafBeyond::Sheet;
    };
    for (const int side : {0, 2})
        if (!slip && sheet(side) && sheet(side + 1)) {
            diagnostics["slip_on_paper"] = "sheet beyond opposite sides";
            for (const int s : {side, side + 1}) {
                leaves[s] = {};
                diagnostics["sides"][kSideNames[s]].erase("leaf_choice");
            }
        }
    std::array<LeafEdge, 4> edges{};
    for (auto &edge : sides) {
        const auto &measured = diagnostics["sides"][kSideNames[edge.side]];
        auto &known = edges[edge.side];
        known = leaves[edge.side].second;
        if (leaves[edge.side].first)
            edge = std::move(*leaves[edge.side].first);
        else if (edge.side == facing)
            known = {LeafBeyond::Facing, 1.};
        else if (known.beyond == LeafBeyond::Unknown)
            known.confidence = std::clamp(measured.value("mean_evidence", 0.) / 3., 0., 1.);
    }
    return edges;
}

json leafSideLines(const std::vector<SideEdge> &sides, const std::array<LeafEdge, 4> &edges,
                   const PageModel &model) {
    constexpr std::array<const char *, 5> kBeyond{"unknown", "background", "sheet", "facing",
                                                  "frame"};
    constexpr std::array<std::pair<int, int>, 4> kEnds{{{0, 3}, {1, 2}, {0, 1}, {3, 2}}};
    constexpr int kSteps = 32;
    const auto corners = pageCorners(sides);
    json record;
    for (const auto &edge : sides) {
        const auto [from, to] = kEnds[edge.side];
        std::vector<cv::Point2d> flat;
        for (int k = 0; k <= kSteps; ++k) {
            const auto at = corners[from] + (corners[to] - corners[from]) * (double(k) / kSteps);
            flat.push_back(edge.side < 2 ? cv::Point2d(edge.at(at.y), at.y)
                                         : cv::Point2d(at.x, edge.at(at.x)));
        }
        json line = json::array();
        for (const auto &point : model.forward(flat))
            if (detail::finite(point))
                line.push_back({point.x, point.y});
        const auto &kind = edges[edge.side];
        record[kSideNames[edge.side]] = {{"beyond", kBeyond[static_cast<int>(kind.beyond)]},
                                         {"confidence", kind.confidence},
                                         {"line", std::move(line)}};
    }
    return record;
}

cv::Mat pageInside(std::vector<SideEdge> &sides, const PageModel &model,
                   const cv::Mat &blocked_full) {
    const auto middle = [](const SideEdge &edge) {
        return clampedRankQuantileOrNaN(edge.across, .5);
    };
    const double left = middle(sides[0]), right = middle(sides[1]), top = middle(sides[2]),
                 bottom = middle(sides[3]);
    sides[0].endAt(top, bottom);
    sides[1].endAt(top, bottom);
    sides[2].endAt(left, right);
    sides[3].endAt(left, right);
    cv::Mat page_inside = cv::Mat::zeros(blocked_full.size(), CV_8U);
    const auto outline = pageOutline(sides, model);
    if (outline.size() >= 3)
        cv::fillPoly(page_inside, std::vector<std::vector<cv::Point>>{outline}, 255);
    page_inside &= ~blocked_full;
    {
        constexpr int kBand = 6;
        cv::Mat border(page_inside.size(), CV_8U, cv::Scalar(255));
        if (border.cols > 2 * kBand && border.rows > 2 * kBand)
            border(cv::Rect(kBand, kBand, border.cols - 2 * kBand, border.rows - 2 * kBand))
                .setTo(0);
        cv::Mat grown;
        detail::dilate(page_inside, grown, cv::Mat::ones(2 * kBand + 1, 2 * kBand + 1, CV_8U));
        page_inside |= grown & border & ~blocked_full;
    }
    return page_inside;
}

void selectBlankSheet(cv::Mat &page_inside, LayerSeparation &result, const Document &document,
                      std::size_t page, const cv::Mat &bgr,
                      const std::vector<PageFold> &found_folds, const FlatRect &observed,
                      const cv::Mat &blocked_full, const PaperOutline *physical,
                      const PipelineCallbacks &callbacks) {
    auto &diagnostics = result.diagnostics;
    const auto &fit = document.pages.at(page);
    const cv::Size size = page_inside.size();
    const bool assessed_blank = detail::assessedBlank(fit, document).value_or(false);
    if (!physical || !assessed_blank || document.pages.size() != 1 ||
        !detail::targetInkOutline(fit, found_folds, .01 * size.width).empty())
        return;
    detail::checkCancelled(callbacks);
    const auto classic = detectPrintedContent(bgr, *physical, false);
    detail::checkCancelled(callbacks);
    const auto target =
        fit.model.forward({(observed.x0 + observed.x1) / 2., (observed.y0 + observed.y1) / 2.});
    auto measured = detail::observedBlankPage(*physical, size, target, blocked_full, true, false,
                                              classic.boundary.empty(), document.pages.size(),
                                              [&] { detail::checkCancelled(callbacks); });
    std::vector<cv::Point> blank_tight_outline;
    if (!measured.empty() && physical->uncertainty_px > 2.) {
        cv::Mat owners(measured.size(), CV_8U, cv::Scalar(15));
        const double uncertainty = physical->uncertainty_px;
        const auto guarded = detail::guardedPageExtension(
            measured, measured, owners, {uncertainty, uncertainty, uncertainty, uncertainty},
            [&] { detail::checkCancelled(callbacks); });
        blank_tight_outline = regionOutline(guarded);
        if (blank_tight_outline.size() < 3)
            measured.release();
    }
    diagnostics["page_support"]["blank_physical_selection"] = {
        {"classic_content_empty", classic.boundary.empty()}, {"selected", !measured.empty()}};
    if (!measured.empty()) {
        page_inside = std::move(measured);
        result.tight_outline = std::move(blank_tight_outline);
        diagnostics["page_support"]["status"] = "independent blank sheet";
        diagnostics["recovered_page_support"] = {
            {"method", "independent blank sheet replacement"},
            {"physical_confidence", physical->confidence},
            {"physical_uncertainty_pixels", physical->uncertainty_px}};
    }
}

cv::Mat paperLike(const Surface &surface, const cv::Mat &page_inside, const cv::Mat &blocked) {
    const cv::Size working = surface.luminance.size();
    cv::Mat page_mask;
    detail::resizeArea(page_inside, page_mask, working);
    page_mask.convertTo(page_mask, CV_32F, 1. / 255);
    std::vector<double> ys, rs, gs, ts;
    for (int y = 0; y < working.height; y += 2)
        for (int x = 0; x < working.width; x += 2)
            if (page_mask.at<float>(y, x) > .5f) {
                ys.push_back(surface.luminance.at<float>(y, x));
                rs.push_back(surface.red.at<float>(y, x));
                gs.push_back(surface.green.at<float>(y, x));
                ts.push_back(surface.texture.at<float>(y, x));
            }
    const double y_ref = std::max(20., clampedRankQuantileOrNaN(ys, .5)),
                 r_ref = clampedRankQuantileOrNaN(rs, .5), g_ref = clampedRankQuantileOrNaN(gs, .5),
                 t_ref = clampedRankQuantileOrNaN(ts, .5);
    cv::Mat paper_like(working, CV_32F);
    for (int y = 0; y < working.height; ++y)
        for (int x = 0; x < working.width; ++x) {
            const double chroma = std::hypot(surface.red.at<float>(y, x) - r_ref,
                                             surface.green.at<float>(y, x) - g_ref) *
                                  1000.;
            const double brightness = surface.luminance.at<float>(y, x) / y_ref;
            const bool like = chroma < 25. && brightness > .35 && brightness < 1.6 &&
                              surface.texture.at<float>(y, x) < t_ref + 6.;
            paper_like.at<float>(y, x) = like || blocked.at<std::uint8_t>(y, x) ? 1.f : 0.f;
        }
    return paper_like;
}

void labelLayers(LayerSeparation &result, detail::MarkLayers &layers, const cv::Mat &page_inside,
                 const cv::Mat &holes, const cv::Mat &paper_full) {
    const cv::Size size = page_inside.size();
    result.labels.create(size, CV_8U);
    std::array<std::size_t, 6> counts{};
    std::size_t both = 0;
    std::mutex counted;
    detail::parallelChunks(size.height, 64, [&](int begin, int end) {
        std::array<std::size_t, 6> chunk_counts{};
        std::size_t chunk_both = 0;
        for (int y = begin; y < end; ++y) {
            const auto *inside = page_inside.ptr<std::uint8_t>(y);
            const auto *punched = holes.ptr<std::uint8_t>(y);
            const auto *paper = paper_full.ptr<float>(y);
            const auto *printed = layers.printed.ptr<std::uint8_t>(y),
                       *handwriting = layers.handwriting.ptr<std::uint8_t>(y),
                       *stamped = layers.stamps.ptr<std::uint8_t>(y);
            auto *label = result.labels.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x) {
                const Layer layer = punched[x]       ? Layer::Foreground
                                    : inside[x]      ? handwriting[x] ? Layer::Handwriting
                                                       : stamped[x]   ? Layer::Stamp
                                                       : printed[x]   ? Layer::Printed
                                                                      : Layer::Page
                                    : paper[x] > .5f ? Layer::Foreground
                                                     : Layer::Background;
                label[x] = static_cast<std::uint8_t>(layer);
                ++chunk_counts[label[x]];
                chunk_both += handwriting[x] && printed[x];
            }
        }
        std::lock_guard<std::mutex> lock(counted);
        for (std::size_t i = 0; i < counts.size(); ++i)
            counts[i] += chunk_counts[i];
        both += chunk_both;
    });
    result.printed = std::move(layers.printed);
    result.handwriting = std::move(layers.handwriting);
    result.stamps = std::move(layers.stamps);
    result.confidence = std::move(layers.confidence);
    for (auto &found : layers.found_stamps)
        result.stamp_list.push_back({std::move(found.outline), found.box, found.colour, found.hue,
                                     found.confidence, std::move(found.name), found.ink});
    result.ambiguous_print = std::move(layers.ambiguous_print);
    result.paper = std::move(layers.paper);
    const double total = double(page_inside.total());
    result.diagnostics["fractions"] = {{"foreground", counts[0] / total},
                                       {"printed", counts[1] / total},
                                       {"page", counts[2] / total},
                                       {"background", counts[3] / total},
                                       {"handwriting", counts[4] / total},
                                       {"stamps", counts[5] / total},
                                       {"handwriting_over_print", both / total}};
}

LayerSeparation separateLayersImpl(const Document &document, std::size_t page,
                                   const LayerOptions &options, bool appearance,
                                   const PipelineCallbacks &callbacks, const PaperOutline *physical,
                                   const detail::OutlineReady &outline_ready = {}) {
    detail::checkCancelled(callbacks);
    LayerSeparation result;
    auto &diagnostics = result.diagnostics;
    const auto &fit = document.pages.at(page);
    const cv::Mat bgr = analysisPixels(document);
    const cv::Mat gray = grayPixels(document);
    const double working_scale = std::min(1., 1000. / std::max(gray.cols, gray.rows));
    if (gray.cols < 32 || gray.rows < 32 || std::min(gray.cols, gray.rows) * working_scale < 16)
        throw PaperAreaNotFound(Message("the photograph is too small to separate into layers"));
    cv::Mat marks = printedMarks(gray, diagnostics);
    cv::Mat print_like_marks = printLikeMarks(marks);
    const auto surface = surfaceFeatures(bgr, marks, print_like_marks);
    detail::checkCancelled(callbacks);
    const cv::Size working = surface.luminance.size();

    const auto cached_folds = detail::foundPageFolds(document);
    const auto &found_folds = *cached_folds;
    json measured_folds;
    const auto bounding_folds = boundingFolds(
        document, page, found_folds, detail::targetInkOutline(fit, found_folds, .01 * gray.cols),
        .005 * gray.cols, &measured_folds, callbacks);
    diagnostics["folds"] = measured_folds;
    std::vector<cv::Point2f> paper;
    if (physical)
        paper.assign(physical->boundary.begin(), physical->boundary.end());
    const FlatRect observed = printedCore(fit, found_folds, gray.cols, surface, paper);
    auto [blocked, other_paper] =
        otherPages(document, page, found_folds, bounding_folds, gray.cols, surface, observed);
    cv::Mat assigned_page = assignedPage(document, page, found_folds, bounding_folds, marks,
                                         blocked, diagnostics, callbacks);

    std::vector<PageFold> folds;
    for (const auto &bound : bounding_folds) {
        const auto region = beyondFold(bound, working, surface.scale);
        cv::fillPoly(blocked, std::vector<std::vector<cv::Point>>{region}, 255);
        cv::fillPoly(other_paper, std::vector<std::vector<cv::Point>>{region}, 255);
        folds.push_back(bound.fold);
    }
    const FlatRect core = grownCore(observed, fit.model, marks, surface, blocked);
    diagnostics["core"] = {{"observed", {observed.x0, observed.y0, observed.x1, observed.y1}},
                           {"grown", {core.x0, core.y0, core.x1, core.y1}}};

    std::vector<cv::Point2d> working_points;
    working_points.reserve(working.area());
    for (int y = 0; y < working.height; ++y)
        for (int x = 0; x < working.width; ++x)
            working_points.emplace_back((x + .5) / surface.scale, (y + .5) / surface.scale);
    const auto flat = fit.model.inverse(working_points);
    const cv::Mat discount = edgeDiscount(surface, flat, core);

    FineSurface fine = pageContent(bgr, gray, marks, std::move(print_like_marks), observed,
                                   fit.model, surface, blocked);
    marks.release();
    cv::Mat blocked_full;
    cv::resize(blocked, blocked_full, gray.size(), 0, 0, cv::INTER_NEAREST);
    if (!assigned_page.empty())
        blocked_full |= 255 - assigned_page;
    assigned_page.release();
    for (const auto &bound : bounding_folds)
        cv::fillPoly(blocked_full,
                     std::vector<std::vector<cv::Point>>{beyondFold(bound, gray.size())}, 255);
    auto sides = pageSides(document, page, core, observed, surface, blocked, other_paper,
                           blocked_full, discount, fine, diagnostics, callbacks);
    result.leaf_edges = leafSides(sides, document, page, observed, core, fine, blocked_full,
                                  physical, diagnostics, callbacks);
    fine = {};
    cv::Mat page_inside = pageInside(sides, fit.model, blocked_full);
    const auto original_outline = regionOutline(page_inside);
    result.crop_reference_outline = original_outline;
    recoverWeakPageSides(page_inside, result.tight_outline, fit, sides, observed, flat, working,
                         blocked_full, physical, diagnostics, callbacks);
    diagnostics["page_support"]["original_outline"] = json::array();
    for (const auto &point : original_outline)
        diagnostics["page_support"]["original_outline"].push_back({point.x, point.y});
    diagnostics["page_support"]["original_outline_coordinates"] = "analysis image pixels";
    diagnostics["leaf_sides"] = leafSideLines(sides, result.leaf_edges, fit.model);
    diagnostics["leaf_sides_coordinates"] = "analysis image pixels";
    selectBlankSheet(page_inside, result, document, page, bgr, found_folds, observed, blocked_full,
                     physical, callbacks);
    if (document.pages.size() == 1 && !fit.folds && !fit.seen_by_facing) {
        if (fit.staves.empty() && fit.evidence && !fit.evidence->text_baselines.empty())
            recoverShortSheet(bgr, blocked_full, page_inside, result.tight_outline,
                              diagnostics["page_support"]);
        detail::recoverPlatenPage(gray, blocked_full, page_inside, diagnostics["page_support"]);
        recoverDocumentFrame(fit, blocked_full, page_inside, result.tight_outline,
                             diagnostics["page_support"]);
        if (!document.options.boundary)
            recoverSheet(fit, bgr, blocked_full, page_inside, result.tight_outline,
                         diagnostics["page_support"]);
        if (detail::includePrintedFrame(fit, page_inside, blocked_full)) {
            result.tight_outline = regionOutline(page_inside);
            diagnostics["page_support"]["printed_frame"] = true;
        }
        if (!document.options.boundary && fit.staves.empty() && fit.evidence &&
            detail::includeFrameText(*fit.evidence, gray, page_inside, blocked_full)) {
            result.tight_outline = regionOutline(page_inside);
            diagnostics["page_support"]["exterior_print"] = true;
        }
    }
    if (diagnostics["page_support"].value("status", "") != "insufficient")
        result.outline = regionOutline(page_inside);
    if (outline_ready)
        outline_ready(result.outline);
    const cv::Mat paper_like = paperLike(surface, page_inside, blocked);

    blocked_full.release();
    detail::checkCancelled(callbacks);
    auto layers = detail::separateMarks(bgr, page_inside, fit, options.handwriting_caution,
                                        diagnostics, appearance, callbacks);
    detail::checkCancelled(callbacks);
    if (!folds.empty()) {
        cv::Mat along = cv::Mat::zeros(gray.size(), CV_8U);
        const int band = std::max(3, static_cast<int>(std::lround(.004 * gray.cols)));
        for (const auto &fold : folds) {
            std::vector<cv::Point> line;
            for (const auto &point : fold.points)
                line.emplace_back(cvRound(point.x), cvRound(point.y));
            cv::polylines(along, line, false, 255, 2 * band + 1);
        }
        layers.printed &= ~along | glyphsBesidePrint(layers.printed, along, band);
        layers.handwriting &= ~along;
        layers.stamps &= ~along;
        layers.ambiguous_print &= ~along;
    }
    const cv::Mat holes = punchedHoles(gray, page_inside);
    layers.printed &= ~holes;
    layers.handwriting &= ~holes;
    layers.stamps &= ~holes;
    layers.ambiguous_print &= ~holes;
    diagnostics["punched_holes"] = cv::countNonZero(holes) > 0;
    cv::Mat paper_full;
    cv::resize(paper_like, paper_full, gray.size(), 0, 0, cv::INTER_LINEAR);
    labelLayers(result, layers, page_inside, holes, paper_full);
    return result;
}

LayerSeparation separateLayersMeasuringPaper(const Document &document, std::size_t page,
                                             const LayerOptions &options, bool appearance,
                                             const PipelineCallbacks &callbacks) {
    std::optional<PaperOutline> physical;
    try {
        physical = detail::measureCropPaper(document, page, callbacks);
    } catch (const PaperAreaNotFound &) {
    }
    return separateLayersImpl(document, page, options, appearance, callbacks,
                              physical ? &*physical : nullptr);
}
} // namespace

LayerSeparation separateLayers(const Document &document, std::size_t page,
                               const LayerOptions &options, const PipelineCallbacks &callbacks) {
    return separateLayersMeasuringPaper(document, page, options, true, callbacks);
}

LayerMeasurements measureLayers(const Document &document, std::size_t page,
                                const LayerOptions &options, const PipelineCallbacks &callbacks) {
    return separateLayersMeasuringPaper(document, page, options, false, callbacks);
}

LayerMeasurements detail::measureLayersWithPaper(const Document &document, std::size_t page,
                                                 const PaperOutline *physical,
                                                 const PipelineCallbacks &callbacks,
                                                 const OutlineReady &outline_ready) {
    return separateLayersImpl(document, page, {}, false, callbacks, physical, outline_ready);
}

std::vector<std::filesystem::path> exportLayers(const Document &document,
                                                const std::filesystem::path &output,
                                                const LayerOptions &options,
                                                const std::filesystem::path &diagnostics) {
    namespace fs = std::filesystem;
    static const cv::Vec3b colours[] = {{190, 70, 200}, {25, 25, 25},  {238, 243, 245},
                                        {150, 115, 70}, {235, 110, 0}, {40, 40, 220},
                                        {130, 50, 10}};
    const cv::Mat photo = analysisPixels(document);
    const bool dual = document.pages.size() > 1;
    for (std::size_t page = 0; page < document.pages.size(); ++page)
        if (sameFile(detail::pageOutputPath(output, dual, page), document.source_path))
            throw Error("input and output must be different files");
    if (!diagnostics.empty())
        fs::create_directories(diagnostics);
    std::vector<fs::path> written;
    json report = json::object();
    for (std::size_t page = 0; page < document.pages.size(); ++page) {
        const auto layers = separateLayers(document, page, options);
        cv::Mat map(layers.labels.size(), CV_8UC3);
        for (int y = 0; y < map.rows; ++y) {
            const auto *label = layers.labels.ptr<std::uint8_t>(y);
            const auto *printed = layers.printed.ptr<std::uint8_t>(y);
            auto *pixel = map.ptr<cv::Vec3b>(y);
            for (int x = 0; x < map.cols; ++x)
                pixel[x] =
                    colours[label[x] == static_cast<std::uint8_t>(Layer::Handwriting) && printed[x]
                                ? 6
                                : label[x]];
        }
        const auto path = detail::pageOutputPath(output, dual, page);
        writeTiff(path, map, {});
        written.push_back(path);
        auto &entry = report[dual ? (page ? "b" : "a") : "page"] = layers.diagnostics;
        entry["stamps"] = json::array();
        for (const auto &stamp : layers.stamp_list)
            entry["stamps"].push_back(
                {{"box", {stamp.box.x, stamp.box.y, stamp.box.width, stamp.box.height}},
                 {"colour", {stamp.colour[2], stamp.colour[1], stamp.colour[0]}},
                 {"hue", stamp.hue},
                 {"name", stamp.colour_name},
                 {"confidence", stamp.confidence}});
        if (diagnostics.empty())
            continue;
        const std::string prefix = dual ? (page ? "layers-b-" : "layers-a-") : "layers-";
        const auto write_layer = [&](const std::string &name, const cv::Mat &pixels) {
            writeDiagnosticImage(diagnostics, document.source_path, prefix + name + ".png", pixels);
        };
        const auto only = [&](const cv::Mat &mask, const cv::Mat &pixels) {
            cv::Mat rgba = cv::Mat::zeros(pixels.size(), CV_8UC4), shown;
            cv::cvtColor(pixels, shown, cv::COLOR_BGR2BGRA);
            shown.copyTo(rgba, mask);
            std::vector<cv::Mat> channels;
            cv::split(rgba, channels);
            channels[3] = mask.clone();
            cv::merge(channels, rgba);
            return rgba;
        };
        const auto labelled = [&](Layer layer) {
            cv::Mat mask;
            cv::compare(layers.labels, static_cast<int>(layer), mask, cv::CMP_EQ);
            return mask;
        };
        cv::Mat on_page = labelled(Layer::Page) | labelled(Layer::Printed) |
                          labelled(Layer::Handwriting) | labelled(Layer::Stamp);
        cv::Mat paper = photo.clone();
        layers.paper.copyTo(paper, layers.printed | layers.handwriting | layers.stamps);
        write_layer("foreground", only(labelled(Layer::Foreground), photo));
        write_layer("printed", only(layers.printed, photo));
        write_layer("handwriting", only(layers.handwriting, photo));
        write_layer("stamps", only(layers.stamps, photo));
        write_layer("page", only(on_page, paper));
        write_layer("background", only(labelled(Layer::Background), photo));
        cv::Mat removed = layers.handwriting & ~layers.printed;
        detail::dilate(removed, removed, cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5}));
        removed &= ~layers.printed & on_page;
        cv::Mat without = photo.clone(), marked;
        layers.paper.copyTo(without, removed);
        detail::dilate(layers.handwriting, marked,
                       cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5}));
        restorePrintColour(without, layers.paper, layers.printed, marked);
        const auto lines = redrawStaffLines(document, page, removed);
        if (lines.spacing > 0)
            entry["staff_lines"] = {{"thickness_pixels", lines.thickness},
                                    {"spacing_pixels", lines.spacing}};
        for (int y = 0; y < without.rows; ++y) {
            const auto *coverage = lines.coverage.ptr<std::uint8_t>(y);
            const auto *ink = lines.colour.ptr<cv::Vec3b>(y);
            auto *pixel = without.ptr<cv::Vec3b>(y);
            for (int x = 0; x < without.cols; ++x)
                if (coverage[x])
                    for (int c = 0; c < 3; ++c)
                        pixel[x][c] = static_cast<std::uint8_t>(
                            (pixel[x][c] * (255 - coverage[x]) + ink[x][c] * coverage[x] + 127) /
                            255);
        }
        write_layer("without-handwriting", without);
    }
    if (!diagnostics.empty()) {
        writeDiagnosticText(diagnostics, document.source_path, "layers.json",
                            json{{"source", document.source_path.u8string()},
                                 {"handwriting_caution", options.handwriting_caution},
                                 {"pages", report}}
                                .dump(2));
    }
    return written;
}
} // namespace dewarper
