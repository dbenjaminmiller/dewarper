#include "dewarper/layer_separation.hpp"
#include "dewarper/image_io.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/paper_detection.hpp"
#include "dewarper/staff_redraw.hpp"
#include "connected_components.hpp"
#include "fold_bounds.hpp"
#include "gpu_analysis.hpp"
#include "page_boundary.hpp"
#include "pipeline_internal.hpp"
#include "statistics.hpp"
#include "layer_marks.hpp"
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
    cv::GaussianBlur(gray, blurred, {0, 0}, 1.2);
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
    cv::Mat labels;
    const int count = cv::connectedComponents(weak, labels, 8, CV_32S);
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
    const int marks_count = cv::connectedComponentsWithStats(marks, labels, stats, centroids, 8);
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

cv::Mat printLikeMarks(const cv::Mat &marks) {
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(marks, labels, stats, centroids, 8);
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
    for (int y = 0; y < marks.rows; ++y) {
        const auto *label = labels.ptr<int>(y);
        auto *out = print.ptr<std::uint8_t>(y);
        for (int x = 0; x < marks.cols; ++x)
            out[x] = keep[label[x]] ? 255 : 0;
    }
    return print;
}

struct Surface {
    double scale = 1.; // working pixels per analysis pixel
    cv::Mat luminance;
    cv::Mat red, green;
    cv::Mat texture;
    cv::Mat marks;
    cv::Mat all_marks;
    cv::Mat raw;
};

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

struct FlatRect {
    double x0, y0, x1, y1;
    double width() const { return x1 - x0; }
    double height() const { return y1 - y0; }
};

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

struct SideEdge {
    int side = 0; // 0 left, 1 right, 2 top, 3 bottom
    double step = 0.;
    std::vector<double> along, across;
    double at(double a) const {
        if (a <= along.front())
            return across.front();
        if (a >= along.back())
            return across.back();
        const auto next = std::upper_bound(along.begin(), along.end(), a) - along.begin();
        const double t = (a - along[next - 1]) / (along[next] - along[next - 1]);
        return across[next - 1] + (across[next] - across[next - 1]) * t;
    }
    bool inside(cv::Point2d flat) const {
        const double a = side < 2 ? flat.y : flat.x, c = side < 2 ? flat.x : flat.y;
        const double edge = at(a);
        return side == 0 || side == 2 ? c > edge : c < edge;
    }
    void endAt(double from, double to) {
        const double first = at(from), last = at(to);
        for (std::size_t i = 0; i < along.size(); ++i)
            across[i] = along[i] < from ? first : along[i] > to ? last : across[i];
    }
};
constexpr std::array<const char *, 4> kSideNames{"left", "right", "top", "bottom"};

class SideSampler {
  public:
    SideSampler(const std::vector<cv::Point2d> &image, int rows, int columns, double scale)
        : map_x_(rows, columns, CV_32F), map_y_(rows, columns, CV_32F) {
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < columns; ++j) {
                const auto &point = image[std::size_t(i) * columns + j];
                const bool valid = detail::finite(point);
                map_x_.at<float>(i, j) = valid ? float(point.x * scale) : -1e6f;
                map_y_.at<float>(i, j) = valid ? float(point.y * scale) : -1e6f;
            }
    }
    cv::Mat operator()(const cv::Mat &feature, float outside) const {
        cv::Mat out;
        cv::remap(feature, out, map_x_, map_y_, cv::INTER_LINEAR, cv::BORDER_CONSTANT, outside);
        return out;
    }

  private:
    cv::Mat map_x_, map_y_;
};

double windowMean(const cv::Mat &feature, int i, int from, int to, int last) {
    double sum = 0.;
    int count = 0;
    for (int k = std::max(0, from); k <= std::min(last, to); ++k) {
        sum += feature.at<float>(i, k);
        ++count;
    }
    return count ? sum / count : 0.;
}

void keepStrongest(cv::Mat &map, int i, int last, int spread, int from) {
    std::vector<float> row(map.cols, 0.f);
    for (int j = 0; j <= last; ++j) {
        float value = map.at<float>(i, j);
        for (int k = std::max(0, j - spread); k <= std::min(last, j + spread); ++k)
            if (map.at<float>(i, k) > value || (k < j && map.at<float>(i, k) == value))
                value = 0.f;
        row[j] = value;
    }
    for (int j = 0; j < map.cols; ++j)
        map.at<float>(i, j) = j < from ? 0.f : row[j];
}

double colourLikeness(double chroma) { return std::exp(-std::pow(chroma / 25., 2.)); }
double brightnessLikeness(double ratio) { return std::clamp((ratio - .15) / .25, 0., 1.); }

struct StraightLine {
    double a = 0., b = 0.;
};
StraightLine fitStraightLine(const std::vector<int> &rows, const std::vector<double> &along,
                             const std::vector<double> &across, double least_spread) {
    std::vector<std::uint8_t> used(along.size(), 0);
    for (const int i : rows)
        used[i] = 1;
    double a = 0., b = 0.;
    for (int round = 0; round < 4; ++round) {
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (const int i : rows)
            if (used[i]) {
                const double x = along[i], y = across[i];
                n += 1;
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
            }
        const double variance = sxx - sx * sx / std::max(n, 1.);
        b = n >= 2 && variance > 0 ? (sxy - sx * sy / n) / variance : 0.;
        a = (sy - b * sx) / std::max(n, 1.);
        std::vector<double> residuals;
        for (const int i : rows)
            residuals.push_back(std::abs(across[i] - (a + b * along[i])));
        const double spread =
            std::max(least_spread, 1.4826 * clampedRankQuantileOrNaN(residuals, .5));
        for (const int i : rows)
            used[i] = std::abs(across[i] - (a + b * along[i])) < 2.5 * spread;
    }
    return {a, b};
}

SideEdge findSide(int side, const FlatRect &core, const PageModel &model, const Surface &surface,
                  const cv::Mat &blocked, const cv::Mat &other_paper, const cv::Mat &discount,
                  json &diagnostics, std::optional<std::pair<double, double>> span = std::nullopt) {
    constexpr int kRows = 120, kColumns = 320;
    const bool vertical = side < 2;
    const double along_size = vertical ? core.height() : core.width();
    const double across_size = vertical ? core.width() : core.height();
    const double extension = along_size * .5, inward = across_size * .04;
    double reach = std::max(across_size, along_size) * 2.;
    {
        const cv::Size analysis(cvRound(surface.luminance.cols / surface.scale),
                                cvRound(surface.luminance.rows / surface.scale));
        const double w = analysis.width - 1., h = analysis.height - 1.;
        double low = std::numeric_limits<double>::infinity(), high = -low;
        for (const auto &flat_corner : model.inverse({{0., 0.},
                                                      {w, 0.},
                                                      {w, h},
                                                      {0., h},
                                                      {w / 2, 0.},
                                                      {w / 2, h},
                                                      {0., h / 2},
                                                      {w, h / 2}})) {
            if (!detail::finite(flat_corner))
                continue;
            const double across = vertical ? flat_corner.x : flat_corner.y;
            low = std::min(low, across);
            high = std::max(high, across);
        }
        if (std::isfinite(low) && std::isfinite(high) && high > low)
            reach = std::max(reach, high - low);
    }
    const double step = (reach + inward) / kColumns;
    const double outward = side == 0 || side == 2 ? -1. : 1.;
    const double edge = side == 0 ? core.x0 : side == 1 ? core.x1 : side == 2 ? core.y0 : core.y1;
    const double start = edge - outward * inward;
    const double along0 = span ? span->first : (vertical ? core.y0 : core.x0) - extension;
    const double along_step =
        (span ? span->second - span->first : along_size + 2 * extension) / (kRows - 1);
    std::vector<cv::Point2d> flat;
    flat.reserve(kRows * kColumns);
    for (int i = 0; i < kRows; ++i)
        for (int j = 0; j < kColumns; ++j) {
            const double a = along0 + i * along_step, c = start + outward * j * step;
            flat.emplace_back(vertical ? c : a, vertical ? a : c);
        }
    const SideSampler sample(model.forward(flat), kRows, kColumns, surface.scale);
    const cv::Mat Y = sample(surface.luminance, -1.f), R = sample(surface.red, 0.f),
                  G = sample(surface.green, 0.f), T = sample(surface.texture, 0.f);
    const cv::Mat B = sample(blocked, 0.f), M = sample(discount, 0.f),
                  Raw = sample(surface.raw, -1.f);
    cv::Mat Seen(kRows, kColumns, CV_32F);
    for (int i = 0; i < kRows; ++i)
        for (int j = 0; j < kColumns; ++j) {
            const float print = std::clamp(4.f * M.at<float>(i, j), 0.f, 1.f);
            const float level = Y.at<float>(i, j), raw = Raw.at<float>(i, j);
            Seen.at<float>(i, j) =
                level < 0 || raw < 0 ? -1.f : level * print + raw * (1.f - print);
        }
    const cv::Mat O = sample(other_paper, 0.f);
    const int first_edge_column = static_cast<int>((inward + across_size * .015) / step);

    const int reference_columns = std::max(3, static_cast<int>(inward / step));
    std::vector<double> y_ref(kRows), r_ref(kRows), g_ref(kRows), t_ref(kRows);
    for (int i = 0; i < kRows; ++i) {
        std::vector<double> ys, rs, gs, ts;
        for (int di = -6; di <= 6; ++di) {
            const int row = std::clamp(i + di, 0, kRows - 1);
            for (int j = 0; j < reference_columns; ++j)
                if (Y.at<float>(row, j) >= 0) {
                    ys.push_back(Y.at<float>(row, j));
                    rs.push_back(R.at<float>(row, j));
                    gs.push_back(G.at<float>(row, j));
                    ts.push_back(T.at<float>(row, j));
                }
        }
        y_ref[i] = ys.empty() ? 200. : std::max(20., clampedRankQuantileOrNaN(ys, .5));
        r_ref[i] = rs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(rs, .5);
        g_ref[i] = gs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(gs, .5);
        t_ref[i] = ts.empty() ? 2. : clampedRankQuantileOrNaN(ts, .5);
    }

    constexpr int kWindow = 3;
    cv::Mat paper(kRows, kColumns, CV_32F), evidence(kRows, kColumns, CV_32F);
    cv::Mat bonus = cv::Mat::zeros(kRows, kColumns, CV_32F);
    std::vector<int> last_valid(kRows, kColumns - 1);
    std::vector<std::uint8_t> meets_page(kRows, 0);
    std::vector<std::vector<std::pair<int, int>>> object_rows(kRows);
    for (int i = 0; i < kRows; ++i) {
        for (int j = 0; j < kColumns; ++j)
            if (Y.at<float>(i, j) < 0 || B.at<float>(i, j) > .5f) {
                last_valid[i] = j - 1;
                meets_page[i] = Y.at<float>(i, j) >= 0 && O.at<float>(i, j) <= .5f;
                break;
            }
        double r_paper = r_ref[i], g_paper = g_ref[i];
        for (int j = 0; j < kColumns; ++j) {
            const double y = Y.at<float>(i, j);
            if (y < 0) {
                paper.at<float>(i, j) = 0.f;
                continue;
            }
            const double r = R.at<float>(i, j), g = G.at<float>(i, j);
            const double chroma = std::hypot(r - r_paper, g - g_paper) * 1000.;
            const double colour = colourLikeness(chroma);
            const double seen = std::max(0.f, Seen.at<float>(i, j));
            const double brightness = brightnessLikeness(std::min(y, seen) / y_ref[i]);
            const double texture = std::exp(-std::max(0., T.at<float>(i, j) - t_ref[i] - 1.5) / 3.);
            const double likeness = colour * brightness * texture;
            paper.at<float>(i, j) = static_cast<float>(likeness);
            if (chroma < 10. && brightness * texture > .5) {
                r_paper += (r - r_paper) * .25;
                g_paper += (g - g_paper) * .25;
            }
        }
        {
            const int narrowest = std::max(6, static_cast<int>(.02 * across_size / step)),
                      widest = static_cast<int>(.4 * across_size / step),
                      resume = std::max(8, static_cast<int>(.1 * across_size / step));
            int j = first_edge_column;
            while (j <= last_valid[i]) {
                if (paper.at<float>(i, j) >= .5f) {
                    ++j;
                    continue;
                }
                int end = j;
                double likeness = 0.;
                while (end <= last_valid[i] && paper.at<float>(i, end) < .5f) {
                    likeness += paper.at<float>(i, end);
                    ++end;
                }
                const int width = end - j;
                int paper_beyond = 0;
                while (end + paper_beyond <= last_valid[i] &&
                       paper.at<float>(i, end + paper_beyond) >= .6f)
                    ++paper_beyond;
                const bool paper_before =
                    j >= 4 && paper.at<float>(i, j - 1) >= .5f && paper.at<float>(i, j - 2) >= .5f;
                if (paper_before && width >= narrowest && width <= widest &&
                    likeness / width < .3 && paper_beyond >= std::max(resume, 2 * width)) {
                    for (int k = j; k < end; ++k)
                        paper.at<float>(i, k) = 1.f;
                    object_rows[i].emplace_back(std::max(0, j - kWindow),
                                                std::min(last_valid[i], end + kWindow));
                }
                j = end;
            }
        }
        for (int j = 0; j < kColumns; ++j) {
            double value = 0.;
            if (j + 1 <= last_valid[i]) {
                const auto mean = [&](const cv::Mat &feature, int from, int to) {
                    return windowMean(feature, i, from, to, last_valid[i]);
                };
                const double inner = mean(Y, j - kWindow + 1, j),
                             outer = mean(Y, j + 1, j + kWindow);
                const double step_contrast =
                    std::max(std::abs(inner - outer), std::abs(mean(Seen, j - kWindow + 1, j) -
                                                               mean(Seen, j + 1, j + kWindow))) /
                    y_ref[i] / .12;
                double inner_max = 0., outer_max = 0.;
                for (int k = std::max(0, j - kWindow); k < j; ++k)
                    inner_max = std::max(inner_max, double(Y.at<float>(i, k)));
                for (int k = j + 1; k <= std::min(last_valid[i], j + kWindow); ++k)
                    outer_max = std::max(outer_max, double(Y.at<float>(i, k)));
                double valley = std::max(0., std::min(inner_max, outer_max) - Y.at<float>(i, j)) /
                                y_ref[i] / .06;
                for (const int width : {8, 20}) {
                    double before = 0., after = 0.;
                    for (int k = std::max(0, j - width); k < j; ++k)
                        before = std::max(before, double(Y.at<float>(i, k)));
                    for (int k = j + 1; k <= std::min(last_valid[i], j + width); ++k)
                        after = std::max(after, double(Y.at<float>(i, k)));
                    if (j + width <= last_valid[i] && j >= width)
                        valley = std::max(
                            valley, std::max(0., std::min(before, after) - Y.at<float>(i, j)) /
                                        y_ref[i] / .10);
                }
                double raw_inner = 0., raw_outer = 0.;
                for (int k = std::max(0, j - kWindow); k < j; ++k)
                    raw_inner = std::max(raw_inner, double(Raw.at<float>(i, k)));
                for (int k = j + 1; k <= std::min(last_valid[i], j + kWindow); ++k)
                    raw_outer = std::max(raw_outer, double(Raw.at<float>(i, k)));
                const double line =
                    std::max(0., std::min(raw_inner, raw_outer) - Raw.at<float>(i, j)) / y_ref[i] /
                    .08;
                const double chroma_step =
                    std::hypot(mean(R, j + 1, j + kWindow) - mean(R, j - kWindow + 1, j),
                               mean(G, j + 1, j + kWindow) - mean(G, j - kWindow + 1, j)) *
                    1000. / 15.;
                const double texture_step =
                    (mean(T, j + 1, j + kWindow) - mean(T, j - kWindow + 1, j)) / 4.;
                value = std::max({step_contrast, valley, line, chroma_step, texture_step});
                value = std::min(4., std::max(0., value - .5));
                value *= std::clamp(1. - 3. * M.at<float>(i, j), 0., 1.);
                if (j < first_edge_column)
                    value = 0.;
                for (const auto &[from, to] : object_rows[i])
                    if (j >= from && j <= to)
                        value *= .2;
            }
            evidence.at<float>(i, j) = static_cast<float>(value);
        }
        keepStrongest(evidence, i, kColumns - 1, 2, 0);
        if (last_valid[i] >= 0) {
            const int end =
                meets_page[i] ? std::max(first_edge_column, (first_edge_column + last_valid[i]) / 2)
                              : last_valid[i];
            bonus.at<float>(i, end) = meets_page[i] ? .5f : 1.5f;
        }
    }

    constexpr double kNotPaper = .12, kCrossing = 1., kDistance = .0005, kMostObjection = 2.;
    std::vector<std::vector<float>> costs(kRows, std::vector<float>(kColumns, 0.f));
    for (int i = 0; i < kRows; ++i) {
        auto &out = costs[i];
        if (last_valid[i] < 0)
            continue;
        double crossed = 0., passed = 0.;
        for (int j = 0; j <= last_valid[i]; ++j) {
            crossed += 1. - paper.at<float>(i, j);
            out[j] = static_cast<float>(-evidence.at<float>(i, j) - bonus.at<float>(i, j) +
                                        kNotPaper * crossed + kCrossing * passed + kDistance * j);
            passed += evidence.at<float>(i, j);
        }
        for (int j = last_valid[i] + 1; j < kColumns; ++j)
            out[j] = out[last_valid[i]];
        const float best = *std::min_element(out.begin(), out.begin() + last_valid[i] + 1);
        for (auto &value : out)
            value = std::min(value - best, static_cast<float>(kMostObjection));
    }
    constexpr int kSlopes = 41;
    const double most_slope = std::tan(8. * CV_PI / 180.) * along_step / step;
    const double middle_row = (kRows - 1) / 2.;
    double best_cost = std::numeric_limits<double>::infinity(), best_column = 0., best_slope = 0.;
    for (int k = 0; k < kSlopes; ++k) {
        const double slope = most_slope * (2. * k / (kSlopes - 1) - 1.);
        for (int column = 0; column < kColumns; ++column) {
            double total = 0.;
            for (int i = 0; i < kRows && total < best_cost; ++i) {
                const int j =
                    std::clamp(static_cast<int>(std::lround(column + slope * (i - middle_row))), 0,
                               kColumns - 1);
                total += costs[i][j];
            }
            if (total < best_cost) {
                best_cost = total;
                best_column = column;
                best_slope = slope;
            }
        }
    }
    SideEdge result;
    result.side = side;
    result.step = step;
    std::vector<int> path(kRows);
    for (int i = 0; i < kRows; ++i) {
        const int j = static_cast<int>(std::lround(best_column + best_slope * (i - middle_row)));
        path[i] = std::clamp(j, 0, last_valid[i] >= 0 ? last_valid[i] : kColumns - 1);
    }
    double evidence_sum = 0.;
    int frame_rows = 0;
    for (int i = 0; i < kRows; ++i) {
        result.along.push_back(along0 + i * along_step);
        result.across.push_back(start + outward * (path[i] + .5) * step);
        frame_rows += path[i] == last_valid[i];
        evidence_sum += evidence.at<float>(i, path[i]);
    }
    int object_samples = 0;
    for (const auto &row : object_rows)
        for (const auto &[from, to] : row)
            object_samples += to - from + 1;
    diagnostics["sides"][kSideNames[side]] = {{"mean_evidence", evidence_sum / kRows},
                                              {"frame_fraction", double(frame_rows) / kRows},
                                              {"core_edge", edge},
                                              {"object_samples", object_samples}};
    return result;
}

struct FineSurface {
    cv::Mat luminance, red, green, marks;
    cv::Mat content, core_print;
    cv::Mat ink, glyphs, paper;
};

FineSurface fineSurface(const cv::Mat &bgr, const cv::Mat &gray, const cv::Mat &marks) {
    FineSurface fine;
    gray.convertTo(fine.luminance, CV_32F);
    cv::GaussianBlur(fine.luminance, fine.luminance, {0, 0}, 1.);
    {
        cv::Mat colour;
        bgr.convertTo(colour, CV_32FC3);
        cv::GaussianBlur(colour, colour, {0, 0}, 2.);
        std::array<cv::Mat, 3> channels;
        cv::split(colour, channels.data());
        const cv::Mat sum = channels[0] + channels[1] + channels[2] + 1.f;
        cv::divide(channels[2], sum, fine.red);
        cv::divide(channels[1], sum, fine.green);
    }
    cv::Mat print = printLikeMarks(marks);
    detail::dilate(print, print, cv::getStructuringElement(cv::MORPH_ELLIPSE, {17, 17}));
    print.convertTo(fine.marks, CV_32F, 1. / 255);
    return fine;
}

struct SideBand {
    static constexpr int kRows = 240;
    int side = 0;
    bool vertical = false;
    double outward = 1.;
    double pixel = 0.;
    double across_size = 0.;
    double along0 = 0., along_step = 0., start = 0., step = 0.;
    int columns = 0;
    cv::Mat Y, R, G, M, C, I, B, P;
    std::vector<int> first_valid, last_valid, first_near;
    std::vector<std::uint8_t> meets_frame;
    std::vector<int> rows;
    std::vector<double> y_ref, r_ref, g_ref;
    int line_window = 2;
    cv::Mat paper, evidence, straight;
};

std::optional<SideBand> sideBand(const SideEdge &coarse, const FlatRect &observed,
                                 const PageModel &model, const FineSurface &fine,
                                 const cv::Mat &blocked) {
    constexpr int kRows = SideBand::kRows;
    const int side = coarse.side;
    const bool vertical = side < 2;
    const double outward = side == 0 || side == 2 ? -1. : 1.;
    const auto flatPoint = [&](double along, double across) {
        return vertical ? cv::Point2d(across, along) : cv::Point2d(along, across);
    };
    const double middle = .5 * (coarse.along.front() + coarse.along.back());
    const double probe = 1e-3;
    const auto probes = model.forward(
        {flatPoint(middle, coarse.at(middle)), flatPoint(middle, coarse.at(middle) + probe)});
    if (!detail::finite(probes[0]) || !detail::finite(probes[1]))
        return std::nullopt;
    const double pixel = probe / std::max(1e-9, cv::norm(probes[1] - probes[0]));
    const double observed_edge = side == 0   ? observed.x0
                                 : side == 1 ? observed.x1
                                 : side == 2 ? observed.y0
                                             : observed.y1;
    const double across_size = vertical ? observed.width() : observed.height();
    const double core_limit = observed_edge + outward * .01 * across_size;
    const auto inner = [&](double along) {
        const double edge = coarse.at(along);
        return outward * (edge - core_limit) > 0 ? core_limit : edge;
    };
    const auto near_coarse = [&](double along) {
        const double inside = coarse.at(along) - outward * 6 * coarse.step;
        return outward * (inside - core_limit) > 0 ? inside : core_limit;
    };
    double start = inner(coarse.along.front());
    for (const double along : coarse.along)
        if (outward * (inner(along) - start) < 0)
            start = inner(along);
    double reach = 0.;
    for (const double edge : coarse.across)
        reach = std::max(reach, outward * (edge - start));
    const double beyond = 2 * coarse.step + .03 * across_size;
    reach += beyond;
    if (!(reach > 20 * pixel))
        return std::nullopt;
    constexpr int kMostColumns = 2400;
    const int columns = std::min(kMostColumns, static_cast<int>(reach / pixel) + 1);
    const double step = reach / (columns - 1);
    const double along0 = coarse.along.front(),
                 along_step = (coarse.along.back() - coarse.along.front()) / (kRows - 1);
    std::vector<cv::Point2d> flat;
    flat.reserve(std::size_t(kRows) * columns);
    for (int i = 0; i < kRows; ++i)
        for (int j = 0; j < columns; ++j)
            flat.push_back(flatPoint(along0 + i * along_step, start + outward * j * step));
    SideBand band;
    band.side = side;
    band.vertical = vertical;
    band.outward = outward;
    band.pixel = pixel;
    band.across_size = across_size;
    band.along0 = along0;
    band.along_step = along_step;
    band.start = start;
    band.step = step;
    band.columns = columns;
    const SideSampler sample(model.forward(flat), kRows, columns, 1.);
    band.Y = sample(fine.luminance, -1.f);
    band.R = sample(fine.red, 0.f);
    band.G = sample(fine.green, 0.f);
    band.M = sample(fine.marks, 0.f);
    band.C = sample(fine.content, 0.f);
    band.I = sample(fine.ink, 0.f);
    band.B = sample(blocked, 0.f);
    if (!fine.paper.empty())
        band.P = sample(fine.paper, 0.f);
    const cv::Mat &Y = band.Y, &C = band.C, &B = band.B;

    auto &first_valid = band.first_valid, &last_valid = band.last_valid,
         &first_near = band.first_near;
    first_valid.resize(kRows);
    last_valid.resize(kRows);
    first_near.resize(kRows);
    auto &meets_frame = band.meets_frame;
    meets_frame.assign(kRows, 0);
    for (int i = 0; i < kRows; ++i) {
        const double along = along0 + i * along_step;
        first_valid[i] =
            std::clamp(static_cast<int>(outward * (inner(along) - start) / step), 0, columns - 1);
        const double limit = outward * (coarse.at(along) - start) + beyond;
        last_valid[i] = std::clamp(static_cast<int>(limit / step), 0, columns - 1);
        for (int j = 0; j <= last_valid[i]; ++j)
            if (Y.at<float>(i, j) < 0 || B.at<float>(i, j) > .5f) {
                last_valid[i] = j - 1;
                meets_frame[i] = Y.at<float>(i, j) < 0;
                break;
            }
        const int clearance = static_cast<int>(std::ceil(8 * pixel / step));
        for (int j = last_valid[i]; j >= first_valid[i]; --j)
            if (C.at<float>(i, j) > .5f) {
                first_valid[i] = std::min(last_valid[i], j + clearance);
                break;
            }
        first_near[i] =
            std::max(first_valid[i],
                     std::clamp(static_cast<int>(outward * (near_coarse(along) - start) / step), 0,
                                columns - 1));
    }
    for (int i = 0; i < kRows; ++i)
        if (last_valid[i] >= 0 && first_valid[i] <= last_valid[i])
            band.rows.push_back(i);
    return band;
}

void measureEdgeEvidence(SideBand &band) {
    constexpr int kRows = SideBand::kRows;
    const int columns = band.columns;
    const double pixel = band.pixel, step = band.step;
    const cv::Mat &Y = band.Y, &R = band.R, &G = band.G, &M = band.M, &I = band.I, &B = band.B;
    const auto &first_valid = band.first_valid, &last_valid = band.last_valid;
    const auto &meets_frame = band.meets_frame;
    const int reference = std::min(columns, std::max(8, static_cast<int>(20 * pixel / step)));
    auto &y_ref = band.y_ref, &r_ref = band.r_ref, &g_ref = band.g_ref;
    y_ref.resize(kRows);
    r_ref.resize(kRows);
    g_ref.resize(kRows);
    for (int i = 0; i < kRows; ++i) {
        std::vector<double> ys, rs, gs;
        for (int di = -4; di <= 4; ++di) {
            const int row = std::clamp(i + di, 0, kRows - 1);
            for (int j = first_valid[row];
                 j < std::min(first_valid[row] + reference, last_valid[row] + 1); ++j) {
                ys.push_back(Y.at<float>(row, j));
                rs.push_back(R.at<float>(row, j));
                gs.push_back(G.at<float>(row, j));
            }
        }
        y_ref[i] = ys.empty() ? 200. : std::max(20., clampedRankQuantileOrNaN(ys, .7));
        r_ref[i] = rs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(rs, .5);
        g_ref[i] = gs.empty() ? 1. / 3 : clampedRankQuantileOrNaN(gs, .5);
    }
    const int line_window = band.line_window =
        std::max(2, static_cast<int>(std::lround(3 * pixel / step)));
    const int step_window = std::max(3, static_cast<int>(std::lround(5 * pixel / step)));
    auto &paper = band.paper, &evidence = band.evidence, &straight = band.straight;
    paper = cv::Mat(kRows, columns, CV_32F, cv::Scalar(0));
    evidence = cv::Mat(kRows, columns, CV_32F, cv::Scalar(0));
    straight = cv::Mat(kRows, columns, CV_32F, cv::Scalar(0));
    for (int i = 0; i < kRows; ++i) {
        const int last = last_valid[i];
        if (last < 0)
            continue;
        const auto mean = [&](const cv::Mat &feature, int from, int to) {
            return windowMean(feature, i, from, to, last);
        };
        for (int j = 0; j <= last; ++j) {
            const double y = Y.at<float>(i, j);
            const double chroma =
                std::hypot(R.at<float>(i, j) - r_ref[i], G.at<float>(i, j) - g_ref[i]) * 1000.;
            paper.at<float>(i, j) =
                static_cast<float>(colourLikeness(chroma) * brightnessLikeness(y / y_ref[i]));
            double inner_max = 0., outer_max = 0.;
            for (int k = std::max(0, j - line_window); k < j; ++k)
                inner_max = std::max(inner_max, double(Y.at<float>(i, k)));
            for (int k = j + 1; k <= std::min(last, j + line_window); ++k)
                outer_max = std::max(outer_max, double(Y.at<float>(i, k)));
            const double line = std::max(0., std::min(inner_max, outer_max) - y) / y_ref[i] / .08;
            const double brightness_step =
                std::abs(mean(Y, j - step_window + 1, j) - mean(Y, j + 1, j + step_window)) /
                y_ref[i] / .10;
            const double colour_step =
                std::hypot(mean(R, j + 1, j + step_window) - mean(R, j - step_window + 1, j),
                           mean(G, j + 1, j + step_window) - mean(G, j - step_window + 1, j)) *
                1000. / 25.;
            double value = std::max({line, brightness_step, colour_step});
            value = std::min(4., std::max(0., value - .5));
            straight.at<float>(i, j) =
                static_cast<float>(value * std::clamp(1. - 3. * I.at<float>(i, j), 0., 1.));
            value *= std::clamp(1. - 3. * M.at<float>(i, j), 0., 1.);
            evidence.at<float>(i, j) = static_cast<float>(value);
        }
    }
    cv::blur(evidence, evidence, {1, 7});
    cv::blur(straight, straight, {1, 7});
    const int spread = std::max(2, line_window);
    for (int i = 0; i < kRows; ++i) {
        const int last = last_valid[i];
        if (last < 0)
            continue;
        keepStrongest(evidence, i, last, spread, first_valid[i]);
        keepStrongest(straight, i, last, spread, 0);
        if (meets_frame[i] || (last + 1 < columns && B.at<float>(i, last + 1) > .5f))
            evidence.at<float>(i, last) = std::max(evidence.at<float>(i, last), 1.5f);
    }
}

std::vector<int> firstEdge(const SideBand &band, const std::vector<int> &first) {
    constexpr int kRows = SideBand::kRows;
    const int columns = band.columns;
    const double pixel = band.pixel, step = band.step;
    const auto &last_valid = band.last_valid;
    const cv::Mat &paper = band.paper, &evidence = band.evidence;
    constexpr double kCrossing = 1.5, kNotPaper = .02, kDistance = .0002;
    const double bend = .15 * step / pixel;
    const int reach_rows = std::max(1, static_cast<int>(60 * pixel / step));
    const double forbidden = std::numeric_limits<double>::infinity();
    std::vector<double> cost(columns), next(columns), unary(columns);
    std::vector<std::vector<int>> from(kRows, std::vector<int>(columns, -1));
    const auto unaryRow = [&](int i) {
        if (last_valid[i] < 0 || first[i] > last_valid[i]) {
            std::fill(unary.begin(), unary.end(), 0.);
            return;
        }
        double crossed = 0., passed = 0.;
        for (int j = 0; j < columns; ++j) {
            if (j > last_valid[i] || j < first[i]) {
                unary[j] = forbidden;
                continue;
            }
            crossed += 1. - paper.at<float>(i, j);
            unary[j] = -evidence.at<float>(i, j) + kNotPaper * crossed * (step / pixel) +
                       kCrossing * passed + kDistance * (j - first[i]) * (step / pixel);
            passed += evidence.at<float>(i, j);
        }
    };
    unaryRow(0);
    cost = unary;
    for (int i = 1; i < kRows; ++i) {
        unaryRow(i);
        const int best =
            static_cast<int>(std::min_element(cost.begin(), cost.end()) - cost.begin());
        for (int j = 0; j < columns; ++j) {
            next[j] = forbidden;
            if (!std::isfinite(unary[j]))
                continue;
            for (int k = std::max(0, j - reach_rows); k <= std::min(columns - 1, j + reach_rows);
                 ++k) {
                if (!std::isfinite(cost[k]))
                    continue;
                const double candidate = cost[k] + std::min(bend * std::abs(j - k), 4.) + unary[j];
                if (candidate < next[j]) {
                    next[j] = candidate;
                    from[i][j] = k;
                }
            }
            if (std::isfinite(cost[best]) && cost[best] + 4. + unary[j] < next[j]) {
                next[j] = cost[best] + 4. + unary[j];
                from[i][j] = best;
            }
        }
        std::swap(cost, next);
    }
    int column = static_cast<int>(std::min_element(cost.begin(), cost.end()) - cost.begin());
    std::vector<int> path(kRows);
    for (int i = kRows - 1; i >= 0; --i) {
        path[i] = std::max(0, column);
        if (i > 0)
            column = from[i][column] >= 0 ? from[i][column] : column;
    }
    return path;
}

struct StraightEdge {
    double a = 0., b = 0., support = 0.;
};
std::vector<StraightEdge> straightEdges(const SideBand &band, const std::vector<int> &page_rows) {
    constexpr int kRows = SideBand::kRows;
    const int columns = band.columns;
    const double pixel = band.pixel, step = band.step;
    const auto &rows = band.rows, &last_valid = band.last_valid;
    const cv::Mat &Y = band.Y, &R = band.R, &G = band.G, &C = band.C;
    const auto &y_ref = band.y_ref;
    std::vector<int> print_end(kRows, -1);
    for (const int i : rows)
        for (int j = std::min(last_valid[i], columns - 1); j >= 0; --j)
            if (C.at<float>(i, j) > .5f) {
                print_end[i] = j;
                break;
            }
    const double tilt = std::tan(8. * CV_PI / 180.) * band.along_step / step;
    constexpr int kTilts = 33;
    std::vector<StraightEdge> candidates;
    const double middle_row = (kRows - 1) / 2.;
    for (int k = 0; k < kTilts; ++k) {
        const double b = tilt * (2. * k / (kTilts - 1) - 1.);
        std::vector<double> support(columns, 0.);
        for (int c = 0; c < columns; ++c) {
            int on = 0, counted = 0;
            for (const int i : page_rows) {
                const int j = static_cast<int>(std::lround(c + b * (i - middle_row)));
                if (j < 0 || j > last_valid[i])
                    continue;
                ++counted;
                if (j <= print_end[i])
                    continue;
                float best = 0.f;
                for (int m = std::max(0, j - 1); m <= std::min(last_valid[i], j + 1); ++m)
                    best = std::max(best, band.straight.at<float>(i, m));
                on += best >= .8f;
            }
            support[c] = counted >= .6 * page_rows.size() ? double(on) / page_rows.size() : 0.;
        }
        for (int c = 0; c < columns; ++c) {
            bool peak = support[c] >= .4;
            for (int m = std::max(0, c - 3); peak && m <= std::min(columns - 1, c + 3); ++m)
                peak = support[m] < support[c] || (support[m] == support[c] && m >= c);
            if (!peak)
                continue;
            if (!detail::sideCandidatePreservesContent(c, b, middle_row, rows, print_end))
                continue;
            std::vector<double> darkness, colour;
            const int side_gap = std::max(2, band.line_window + 1);
            for (const int i : page_rows) {
                const int j = static_cast<int>(std::lround(c + b * (i - middle_row)));
                if (j - side_gap < 0 || j + side_gap > last_valid[i])
                    continue;
                const double both =
                    std::min(Y.at<float>(i, j - side_gap), Y.at<float>(i, j + side_gap));
                darkness.push_back((both - Y.at<float>(i, j)) / y_ref[i]);
                colour.push_back(
                    std::hypot(R.at<float>(i, j) - .5 * (R.at<float>(i, j - side_gap) +
                                                         R.at<float>(i, j + side_gap)),
                               G.at<float>(i, j) - .5 * (G.at<float>(i, j - side_gap) +
                                                         G.at<float>(i, j + side_gap))) *
                    1000.);
            }
            if (!darkness.empty() && (clampedRankQuantileOrNaN(darkness, .5) > .35 ||
                                      clampedRankQuantileOrNaN(colour, .5) > 12.))
                continue;
            candidates.push_back({c - b * middle_row, b, support[c]});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto &x, const auto &y) { return x.support > y.support; });
    std::vector<StraightEdge> lines;
    const double apart = 2. * pixel / step;
    for (const auto &candidate : candidates) {
        const double at = candidate.a + candidate.b * middle_row;
        if (std::none_of(lines.begin(), lines.end(), [&](const auto &line) {
                return std::abs(line.a + line.b * middle_row - at) < apart;
            }))
            lines.push_back(candidate);
    }
    std::sort(lines.begin(), lines.end(), [&](const auto &x, const auto &y) {
        return x.a + x.b * middle_row < y.a + y.b * middle_row;
    });
    return lines;
}

std::string firstEdgeChoice(const SideBand &band, const std::vector<int> &page_rows,
                            std::vector<int> &path, json &record) {
    constexpr int kRows = SideBand::kRows;
    const double pixel = band.pixel, step = band.step;
    const auto &rows = band.rows, &last_valid = band.last_valid;
    const cv::Mat &Y = band.Y, &R = band.R, &G = band.G, &paper = band.paper;
    const auto &y_ref = band.y_ref;
    const int line_window = band.line_window;
    std::vector<double> row_numbers(kRows);
    std::iota(row_numbers.begin(), row_numbers.end(), 0.);
    const auto near_line = fitStraightLine(
        rows, row_numbers, std::vector<double>(path.begin(), path.end()), 2. * pixel / step);
    const auto lines = straightEdges(band, page_rows);
    const double middle_row = (kRows - 1) / 2.;
    const double apart = 2. * pixel / step;
    const double near_at = near_line.a + near_line.b * middle_row;
    record["straight_edges"] = lines.size();
    if (lines.empty())
        return "coarse";
    const auto &first = lines.front();
    const double first_at = first.a + first.b * middle_row;
    const double gap = near_at - first_at;
    const double stack_reach = std::max(40. * pixel, .03 * band.across_size) / step;
    const int edges =
        static_cast<int>(std::count_if(lines.begin() + 1, lines.end(), [&](const auto &line) {
            const double at = line.a + line.b * middle_row;
            return at < near_at - apart && at - first_at <= stack_reach;
        }));
    double likeness = 0.;
    int samples = 0;
    for (const int i : page_rows) {
        const double from = first.a + first.b * i + apart, to = near_line.a + near_line.b * i;
        for (int j = std::max(0, static_cast<int>(std::ceil(from)));
             j <= std::min(last_valid[i], static_cast<int>(std::floor(to))); ++j) {
            likeness += paper.at<float>(i, j);
            ++samples;
        }
    }
    const double paper_like = samples ? likeness / samples : 1.;
    std::vector<double> steps, hues;
    const int strip = std::max(3, static_cast<int>(std::lround(6 * pixel / step)));
    for (const int i : page_rows) {
        const int j = static_cast<int>(std::lround(first.a + first.b * i));
        const int in0 = j - line_window - strip, out1 = j + line_window + strip;
        if (in0 < 0 || out1 > last_valid[i])
            continue;
        double y_in = 0., y_out = 0., r_in = 0., r_out = 0., g_in = 0., g_out = 0.;
        for (int k = 0; k < strip; ++k) {
            y_in += Y.at<float>(i, in0 + k);
            r_in += R.at<float>(i, in0 + k);
            g_in += G.at<float>(i, in0 + k);
            y_out += Y.at<float>(i, out1 - k);
            r_out += R.at<float>(i, out1 - k);
            g_out += G.at<float>(i, out1 - k);
        }
        steps.push_back(std::abs(y_in - y_out) / strip / y_ref[i]);
        hues.push_back(std::hypot(r_in - r_out, g_in - g_out) / strip * 1000.);
    }
    std::vector<double> widths;
    const int around = std::max(6, static_cast<int>(std::lround(16 * pixel / step)));
    for (const int i : page_rows) {
        const int j = static_cast<int>(std::lround(first.a + first.b * i));
        if (j - around < 0 || j + around > last_valid[i])
            continue;
        const int flank = std::max(2, around / 4);
        double inside = 0., outside = 0.;
        for (int k = 0; k < flank; ++k) {
            inside += Y.at<float>(i, j - around + k);
            outside += Y.at<float>(i, j + around - k);
        }
        inside /= flank;
        outside /= flank;
        const double change = outside - inside;
        if (std::abs(change) < .05 * y_ref[i])
            continue;
        int fifth = -1, four_fifths = -1;
        for (int k = j - around; k <= j + around; ++k) {
            const double made = (Y.at<float>(i, k) - inside) / change;
            if (fifth < 0 && made >= .2)
                fifth = k;
            if (four_fifths < 0 && made >= .8)
                four_fifths = k;
        }
        if (fifth >= 0 && four_fifths >= 0)
            widths.push_back(std::abs(four_fifths - fifth) * step / pixel);
    }
    const bool sharp =
        widths.size() >= page_rows.size() / 3 && clampedRankQuantileOrNaN(widths, .5) <= 6.;
    const bool sheet_beyond =
        sharp && first.support >= .6 && steps.size() >= page_rows.size() / 2 &&
        clampedRankQuantileOrNaN(steps, .5) >= .12 && clampedRankQuantileOrNaN(hues, .5) < 8.;
    record["first_edge"] = {
        {"gap_pixels", gap * step / pixel},
        {"support", first.support},
        {"material_observations", steps.size()},
        {"sampled_rows", page_rows.size()},
        {"edges_beyond", edges},
        {"paper_like_beyond", paper_like},
        {"step", steps.empty() ? 0. : clampedRankQuantileOrNaN(steps, .5)},
        {"hue_change", hues.empty() ? 0. : clampedRankQuantileOrNaN(hues, .5)},
        {"edge_width_pixels", widths.empty() ? -1. : clampedRankQuantileOrNaN(widths, .5)}};
    double resumed = 0.;
    int resumed_samples = 0;
    for (const int i : page_rows) {
        const double from = first.a + first.b * i + apart, to = near_line.a + near_line.b * i;
        const int last = std::min(last_valid[i], static_cast<int>(std::floor(to)));
        const int span = last - static_cast<int>(std::ceil(from));
        if (span < 8)
            continue;
        for (int j = last - std::max(2, span / 5); j <= last; ++j) {
            resumed += paper.at<float>(i, j);
            ++resumed_samples;
        }
    }
    const bool paper_resumes = resumed_samples && resumed / resumed_samples >= .6;
    record["first_edge"]["paper_resumes_before_coarse_edge"] = paper_resumes;
    const bool not_paper = samples && paper_like < .45 && sharp && !paper_resumes;
    if (!(gap > apart && (edges >= 2 || not_paper || (sheet_beyond && !paper_resumes))))
        return "coarse";
    for (int i = 0; i < kRows; ++i)
        path[i] = std::clamp(static_cast<int>(std::lround(first.a + first.b * i)), 0,
                             std::max(0, last_valid[i]));
    return edges >= 2  ? "first edge, striated beyond"
           : not_paper ? "first edge, not paper beyond"
                       : "first edge, another sheet beyond";
}

std::optional<StraightLine> materialEdge(const SideBand &band, const std::vector<int> &rows) {
    const int reach = std::max(2, cvRound(5 * band.pixel / band.step));
    std::vector<double> along(SideBand::kRows), across(SideBand::kRows);
    std::vector<int> supported;
    for (const int i : rows) {
        const auto *y = band.Y.ptr<float>(i), *r = band.R.ptr<float>(i), *g = band.G.ptr<float>(i);
        const auto hue = [&](int a, int b) { return std::hypot(r[a] - r[b], g[a] - g[b]); };
        const auto score = [&](int j) {
            const int a = j - reach, b = j + reach;
            return y[a] - y[b] + 550. * hue(a, b);
        };
        int best = -1;
        double peak = 0.;
        for (int j = band.first_valid[i] + 3 * reach; j + 4 * reach <= band.last_valid[i]; ++j) {
            const int a = j - reach, b = j + reach;
            if (y[a] < 100 || y[b] < 30 || y[a] - y[b] < 12 || hue(a, b) < .008)
                continue;
            if (y[j - 3 * reach] - y[j + 4 * reach] < 14 ||
                hue(j - 3 * reach, j + 4 * reach) < .012)
                continue;
            const double value = score(j);
            if (value > peak) {
                peak = value;
                best = j;
            }
        }
        if (best < 0)
            continue;
        const double left = score(best - 1), right = score(best + 1);
        const double shift =
            std::clamp(.5 * (right - left) / std::max(.001, 2 * peak - left - right), -.5, .5);
        along[i] = i;
        across[i] = best + shift;
        supported.push_back(i);
    }
    if (supported.size() < .65 * rows.size())
        return std::nullopt;
    const double tolerance = 3 * band.pixel / band.step;
    const auto line = fitStraightLine(supported, along, across, tolerance);
    int good = 0;
    for (const int i : rows) {
        const double at = line.a + line.b * i;
        if (at < band.first_valid[i] || at > band.last_valid[i])
            return std::nullopt;
        good += across[i] > 0 && std::abs(at - across[i]) <= 2 * tolerance;
    }
    return good >= .62 * rows.size() ? std::optional(line) : std::nullopt;
}

SideEdge refineSide(const SideEdge &coarse, const FlatRect &observed, const PageModel &model,
                    const FineSurface &fine, const cv::Mat &blocked, bool faces_page,
                    json &diagnostics) {
    constexpr int kRows = SideBand::kRows;
    auto found = sideBand(coarse, observed, model, fine, blocked);
    if (!found)
        return coarse;
    auto &band = *found;
    measureEdgeEvidence(band);
    const int side = band.side;
    const double pixel = band.pixel, step = band.step;
    const auto &last_valid = band.last_valid;
    auto path = firstEdge(band, band.first_near);
    std::string choice = "coarse";
    std::vector<int> page_rows;
    {
        const double first_along = band.vertical ? observed.y0 : observed.x0,
                     last_along = band.vertical ? observed.y1 : observed.x1;
        for (const int i : band.rows) {
            const double along = band.along0 + i * band.along_step;
            if (along >= first_along && along <= last_along)
                page_rows.push_back(i);
        }
    }
    if (!faces_page && page_rows.size() >= 8)
        choice = firstEdgeChoice(band, page_rows, path, diagnostics["sides"][kSideNames[side]]);
    std::optional<StraightLine> material;
    if (!faces_page && !band.vertical && page_rows.size() >= 80 && choice == "coarse" &&
        diagnostics["sides"][kSideNames[side]].value("mean_evidence", 0.) < 1.5) {
        material = materialEdge(band, page_rows);
        if (material)
            choice = "paper to background";
    }
    SideEdge result;
    result.side = side;
    result.step = step;
    std::vector<double> shifts;
    for (int i = 0; i < kRows; ++i) {
        const double along = band.along0 + i * band.along_step;
        result.along.push_back(along);
        const bool at_frame = !material && path[i] == last_valid[i] && band.meets_frame[i];
        const double sample = material ? material->a + material->b * i : path[i];
        result.across.push_back(band.start +
                                band.outward * (sample * step + (at_frame ? 4 * pixel : 0.)));
        shifts.push_back(std::abs(result.across.back() - coarse.at(along)) / pixel);
    }
    if (band.rows.size() >= 8) {
        const auto fit = fitStraightLine(band.rows, result.along, result.across, 2. * pixel);
        const double bend = .005 * band.across_size;
        for (int i = 0; i < kRows; ++i) {
            const double line = fit.a + fit.b * result.along[i];
            const double beyond = band.outward * (result.across[i] - line);
            result.across[i] = line + band.outward * std::clamp(beyond, 0., bend);
        }
    }
    diagnostics["sides"][kSideNames[side]]["refined_shift_pixels"] =
        clampedRankQuantileOrNaN(shifts, .5);
    diagnostics["sides"][kSideNames[side]]["refined"] = choice;
    return result;
}

double frameDistance(const PageModel &model, cv::Size frame, int side, double along, double from,
                     double limit) {
    const bool vertical = side < 2;
    const double outward = side == 0 || side == 2 ? -1. : 1.;
    const auto inside = [&](double distance) {
        const double across = from + outward * distance;
        const auto point =
            model.forward(vertical ? cv::Point2d(across, along) : cv::Point2d(along, across));
        return detail::finite(point) && point.x >= 0 && point.y >= 0 &&
               point.x <= frame.width - 1 && point.y <= frame.height - 1;
    };
    if (!inside(0.))
        return 0.;
    if (inside(limit))
        return limit;
    double low = 0., high = limit;
    for (int k = 0; k < 24; ++k)
        (inside(.5 * (low + high)) ? low : high) = .5 * (low + high);
    return low;
}

void widenLines(SideBand &band) {
    constexpr int kRows = SideBand::kRows;
    const double pixel = band.pixel, step = band.step;
    cv::Mat wide(kRows, band.columns, CV_32F, cv::Scalar(0));
    for (int i = 0; i < kRows; ++i) {
        const int last = band.last_valid[i];
        for (const double width : {8., 16.}) {
            const int reach = std::max(2, static_cast<int>(std::lround(width * pixel / step)));
            for (int j = std::max(reach, band.first_valid[i]); j + reach <= last; ++j) {
                float before = 0.f, after = 0.f;
                for (int k = 1; k <= reach; ++k) {
                    before = std::max(before, band.Y.at<float>(i, j - k));
                    after = std::max(after, band.Y.at<float>(i, j + k));
                }
                const double depth =
                    (std::min(before, after) - band.Y.at<float>(i, j)) / band.y_ref[i];
                const double value = std::clamp(depth / .08 - .5, 0., 4.) *
                                     std::clamp(1. - 3. * band.I.at<float>(i, j), 0., 1.);
                wide.at<float>(i, j) = std::max(wide.at<float>(i, j), static_cast<float>(value));
            }
        }
    }
    cv::blur(wide, wide, {1, 7});
    const int spread = std::max(2, band.line_window);
    for (int i = 0; i < kRows; ++i)
        if (band.last_valid[i] >= 0)
            keepStrongest(wide, i, band.last_valid[i], spread, 0);
    cv::max(band.straight, wide, band.straight);
}

struct LeafCurve {
    double c = 0., b = 0., q = 0., support = 0.;
    double at(int i) const {
        constexpr double middle = (SideBand::kRows - 1) / 2.;
        const double t = (i - middle) / middle;
        return c + b * (i - middle) + q * t * t;
    }
};
std::vector<LeafCurve> leafCurves(const SideBand &band, const std::vector<int> &rows) {
    constexpr int kRows = SideBand::kRows, kTilts = 33, kBows = 17;
    const int columns = band.columns;
    const double tilt = std::tan(8. * CV_PI / 180.) * band.along_step / band.step,
                 bow = std::max(4., .03 * band.across_size / band.step);
    std::vector<std::vector<std::uint8_t>> on(kRows, std::vector<std::uint8_t>(columns, 0));
    for (const int i : rows)
        for (int j = 0; j <= band.last_valid[i]; ++j)
            for (int m = std::max(0, j - 2); m <= std::min(band.last_valid[i], j + 2); ++m)
                if (band.straight.at<float>(i, m) >= .8f) {
                    on[i][j] = 1;
                    break;
                }
    std::vector<LeafCurve> candidates;
    std::vector<double> support(columns);
    std::vector<int> hits(columns), counted(columns);
    std::vector<std::uint8_t> in_print(columns);
    for (int k = 0; k < kTilts; ++k)
        for (int m = 0; m < kBows; ++m) {
            const LeafCurve shape{0., tilt * (2. * k / (kTilts - 1) - 1.),
                                  bow * (2. * m / (kBows - 1) - 1.), 0.};
            std::fill(hits.begin(), hits.end(), 0);
            std::fill(counted.begin(), counted.end(), 0);
            std::fill(in_print.begin(), in_print.end(), 0);
            for (const int i : rows) {
                const int offset = static_cast<int>(std::lround(shape.at(i)));
                const int from = std::max(0, -offset),
                          to = std::min(columns - 1, band.last_valid[i] - offset);
                for (int c = from; c <= to; ++c) {
                    ++counted[c];
                    hits[c] += on[i][c + offset];
                }
                for (int c = std::max(0, -offset);
                     c < std::min(columns, band.first_valid[i] - offset); ++c)
                    in_print[c] = 1;
            }
            for (int c = 0; c < columns; ++c)
                support[c] = !in_print[c] && counted[c] >= .6 * rows.size()
                                 ? double(hits[c]) / rows.size()
                                 : 0.;
            for (int c = 0; c < columns; ++c) {
                bool peak = support[c] >= .4;
                for (int n = std::max(0, c - 3); peak && n <= std::min(columns - 1, c + 3); ++n)
                    peak = support[n] < support[c] || (support[n] == support[c] && n >= c);
                if (peak)
                    candidates.push_back({double(c), shape.b, shape.q, support[c]});
            }
        }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto &x, const auto &y) { return x.support > y.support; });
    std::vector<LeafCurve> curves;
    const double apart = 3. * band.pixel / band.step;
    for (const auto &candidate : candidates)
        if (std::none_of(curves.begin(), curves.end(), [&](const auto &curve) {
                return std::abs(curve.c - candidate.c) < apart;
            }))
            curves.push_back(candidate);
    std::sort(curves.begin(), curves.end(), [](const auto &x, const auto &y) { return x.c < y.c; });
    return curves;
}

struct EdgeMaterial {
    double ratio = 1., hue = 0., paper_beyond = 1., width = -1., resumed_ratio = -1.;
    double resumed_hue = 0., valley = 0., rule = 0., hue_step = 0.;
    std::size_t rows = 0;
};
EdgeMaterial edgeMaterial(const SideBand &band, const LeafCurve &curve,
                          const std::vector<int> &rows) {
    const double pixel = band.pixel, step = band.step;
    const cv::Mat &Y = band.Y, &R = band.R, &G = band.G;
    const auto columns = [&](double pixels) {
        return std::max(2, static_cast<int>(std::lround(pixels * pixel / step)));
    };
    const int gap = std::max(band.line_window + 1, columns(12)), strip = columns(6),
              around = columns(16), near = columns(3),
              dark_run = std::max(strip, static_cast<int>(.02 * band.across_size / step));
    std::vector<double> ratios, hues, papers, widths, resumed, resumed_hues, valleys, rules;
    std::vector<double> red, green;
    for (const int i : rows) {
        const int j = static_cast<int>(std::lround(curve.at(i))), last = band.last_valid[i];
        const int beyond_gap = std::min(gap, (last - j) / 3),
                  beyond_strip = std::min(strip, last - j - beyond_gap + 1),
                  inside_gap = std::min(gap, j / 3),
                  inside_strip = std::min(strip, j - inside_gap + 1);
        if (inside_gap < 2 || inside_strip < 2 || beyond_gap < 2 || beyond_strip < 2)
            continue;
        double y_in = 0., y_out = 0., r_in = 0., r_out = 0., g_in = 0., g_out = 0., paper = 0.;
        int clean = 0;
        for (int k = 0; k < inside_strip; ++k)
            if (band.I.at<float>(i, j - inside_gap - k) <= .5f) {
                y_in += Y.at<float>(i, j - inside_gap - k);
                r_in += R.at<float>(i, j - inside_gap - k);
                g_in += G.at<float>(i, j - inside_gap - k);
                ++clean;
            }
        if (!clean)
            continue;
        for (int k = 0; k < beyond_strip; ++k) {
            y_out += Y.at<float>(i, j + beyond_gap + k);
            r_out += R.at<float>(i, j + beyond_gap + k);
            g_out += G.at<float>(i, j + beyond_gap + k);
            paper += band.paper.at<float>(i, j + beyond_gap + k);
        }
        y_in /= clean;
        r_in /= clean;
        g_in /= clean;
        y_out /= beyond_strip;
        r_out /= beyond_strip;
        g_out /= beyond_strip;
        float darkest = std::numeric_limits<float>::infinity();
        for (int k = j - inside_gap + 1; k < j + beyond_gap; ++k)
            darkest = std::min(darkest, Y.at<float>(i, k));
        valleys.push_back((std::min(y_in, y_out) - darkest) / std::max(1., y_in));
        float centre = std::numeric_limits<float>::infinity();
        for (int k = j - 1; k <= j + 1; ++k)
            centre = std::min(centre, Y.at<float>(i, k));
        rules.push_back(
            (std::min(Y.at<float>(i, j - near - 1), Y.at<float>(i, j + near + 1)) - centre) /
            std::max(1., y_in));
        ratios.push_back(y_out / std::max(1., y_in));
        hues.push_back(std::hypot(r_in - r_out, g_in - g_out) * 1000.);
        red.push_back(r_in - r_out);
        green.push_back(g_in - g_out);
        papers.push_back(paper / beyond_strip);
        if (j - around >= 0 && j + around <= last) {
            const int flank = std::max(2, around / 4);
            double inside = 0., outside = 0.;
            for (int k = 0; k < flank; ++k) {
                inside += Y.at<float>(i, j - around + k);
                outside += Y.at<float>(i, j + around - k);
            }
            inside /= flank;
            outside /= flank;
            const double change = outside - inside;
            if (std::abs(change) >= .05 * band.y_ref[i]) {
                int fifth = -1, four_fifths = -1;
                for (int k = j - around; k <= j + around; ++k) {
                    const double made = (Y.at<float>(i, k) - inside) / change;
                    if (fifth < 0 && made >= .2)
                        fifth = k;
                    if (four_fifths < 0 && made >= .8)
                        four_fifths = k;
                }
                if (fifth >= 0 && four_fifths >= 0)
                    widths.push_back(std::abs(four_fifths - fifth) * step / pixel);
            }
        }
        for (int k = j + gap; k <= std::min(last - 3 * strip, j + gap + dark_run); ++k) {
            double y = 0., r = 0., g = 0.;
            for (int n = 0; n < strip; ++n) {
                y += Y.at<float>(i, k + n);
                r += R.at<float>(i, k + n);
                g += G.at<float>(i, k + n);
            }
            if (y / strip / std::max(1., y_in) > .8) {
                resumed.push_back(y / strip / std::max(1., y_in));
                resumed_hues.push_back(std::hypot(r_in - r / strip, g_in - g / strip) * 1000.);
                break;
            }
        }
    }
    EdgeMaterial material;
    material.rows = ratios.size();
    if (ratios.empty())
        return material;
    material.ratio = clampedRankQuantileOrNaN(ratios, .5);
    material.hue = clampedRankQuantileOrNaN(hues, .5);
    material.hue_step =
        1000. * std::hypot(clampedRankQuantileOrNaN(red, .5), clampedRankQuantileOrNaN(green, .5));
    material.paper_beyond = clampedRankQuantileOrNaN(papers, .5);
    material.valley = clampedRankQuantileOrNaN(valleys, .5);
    material.rule = clampedRankQuantileOrNaN(rules, .5);
    if (widths.size() * 3 >= ratios.size())
        material.width = clampedRankQuantileOrNaN(widths, .5);
    if (resumed.size() * 2 >= ratios.size()) {
        material.resumed_ratio = clampedRankQuantileOrNaN(resumed, .5);
        material.resumed_hue = clampedRankQuantileOrNaN(resumed_hues, .5);
    }
    return material;
}

std::vector<double> tracedPath(const SideBand &band, const LeafCurve &curve,
                               const std::vector<int> &rows) {
    constexpr int kRows = SideBand::kRows;
    const int drift = std::max(2, static_cast<int>(std::lround(3. * band.pixel / band.step)));
    const auto nearest = [&](int i, double around) -> std::optional<int> {
        const int at = static_cast<int>(std::lround(around));
        for (int offset = 0; offset <= 3 * drift; ++offset)
            for (const int m : {at + offset, at - offset})
                if (m >= std::max(0, band.first_valid[i]) && m <= band.last_valid[i] &&
                    band.straight.at<float>(i, m) >= (offset <= drift ? .8f : 1.6f))
                    return m;
        return std::nullopt;
    };
    std::vector<double> path(kRows);
    for (int i = 0; i < kRows; ++i)
        path[i] = curve.at(i);
    int start = -1;
    for (const int i : rows)
        if (nearest(i, curve.at(i)) &&
            (start < 0 || std::abs(i - (kRows - 1) / 2.) < std::abs(start - (kRows - 1) / 2.)))
            start = i;
    if (start < 0)
        return path;
    path[start] = *nearest(start, curve.at(start));
    for (const int direction : {-1, 1})
        for (int i = start + direction, previous = start; i >= 0 && i < kRows;
             previous = i, i += direction) {
            const double predicted = path[previous] + curve.at(i) - curve.at(previous);
            path[i] =
                band.last_valid[i] >= 0 ? nearest(i, predicted).value_or(predicted) : predicted;
        }
    std::vector<double> smooth(kRows);
    for (int i = 0; i < kRows; ++i) {
        std::vector<double> window;
        for (int k = std::max(0, i - 4); k <= std::min(kRows - 1, i + 4); ++k)
            window.push_back(path[k]);
        smooth[i] = clampedRankQuantileOrNaN(window, .5);
    }
    return smooth;
}

std::optional<double> stavesResume(const std::vector<StaffTrace> &staves, const PageModel &model,
                                   const cv::Mat &luminance, int side, double from, double to,
                                   double pixel, double least) {
    if (side > 1 || staves.size() < 2 || !(to > from))
        return std::nullopt;
    const double outward = side == 0 ? -1. : 1.;
    const auto sample = [&](cv::Point2d flat) {
        const auto point = model.forward(flat);
        if (!detail::finite(point) || point.x < 0 || point.y < 0 || point.x > luminance.cols - 2 ||
            point.y > luminance.rows - 2)
            return -1.f;
        const int x = static_cast<int>(point.x), y = static_cast<int>(point.y);
        const float fx = static_cast<float>(point.x - x), fy = static_cast<float>(point.y - y);
        return (1 - fy) *
                   ((1 - fx) * luminance.at<float>(y, x) + fx * luminance.at<float>(y, x + 1)) +
               fy * ((1 - fx) * luminance.at<float>(y + 1, x) +
                     fx * luminance.at<float>(y + 1, x + 1));
    };
    struct Lines {
        std::array<double, 5> y;
        double space;
    };
    std::vector<Lines> lines;
    for (const auto &staff : staves) {
        if (staff.x.empty())
            continue;
        const auto &rows = side == 0 ? staff.y.front() : staff.y.back();
        const double x = side == 0 ? staff.x.front() : staff.x.back();
        Lines flat;
        bool known = true;
        for (int k = 0; k < 5; ++k) {
            const auto point = model.inverse(cv::Point2d(x, rows[k]));
            known = known && std::isfinite(rows[k]) && detail::finite(point);
            flat.y[k] = point.y;
        }
        flat.space = (flat.y[4] - flat.y[0]) / 4.;
        if (known && flat.space > 0.)
            lines.push_back(flat);
    }
    if (lines.size() < 2)
        return std::nullopt;
    const double step = 2. * pixel;
    const int count = static_cast<int>((to - from) / step);
    std::vector<double> found(count, 0.);
    for (int n = 0; n < count; ++n) {
        const double across = from + outward * n * step;
        int seen = 0, ruled = 0;
        for (const auto &staff : lines) {
            double best = -1.;
            bool sampled = false;
            for (double shift = -.4; shift <= .41; shift += .1) {
                std::vector<double> on, between;
                for (int k = 0; k < 5; ++k) {
                    const double y = staff.y[k] + shift * staff.space;
                    on.push_back(sample({across, y}));
                    if (k < 4)
                        between.push_back(sample({across, y + .5 * staff.space}));
                }
                if (*std::min_element(on.begin(), on.end()) < 0 ||
                    *std::min_element(between.begin(), between.end()) < 0)
                    continue;
                sampled = true;
                const double paper = clampedRankQuantileOrNaN(between, .5);
                best = std::max(best,
                                (paper - clampedRankQuantileOrNaN(on, .5)) / std::max(1., paper));
            }
            seen += sampled;
            ruled += best >= .08;
        }
        found[n] = seen >= 2 ? double(ruled) / seen : 0.;
    }
    std::optional<double> resumed;
    bool gap = false;
    int run = 0;
    const int least_run = std::max(3, static_cast<int>(least / step));
    for (int n = 0; n < count; ++n) {
        if (found[n] < .5) {
            gap = gap || n > 0;
            run = 0;
            continue;
        }
        if (gap && ++run >= least_run)
            resumed = from + outward * n * step;
    }
    return resumed;
}

bool sheetAt(const SideBand &band, int i, int j, double paper) {
    const double brightness = band.Y.at<float>(i, j) / paper,
                 chroma =
                     std::hypot(band.R.at<float>(i, j) - 1. / 3, band.G.at<float>(i, j) - 1. / 3) *
                     1000.;
    return brightness >= .55 && brightness <= 1.6 && chroma < 60.;
}

bool stopsShort(const SideBand &band, const LeafCurve &curve, const std::vector<int> &page_rows,
                double across_size, double paper) {
    constexpr int kRows = SideBand::kRows;
    const double pixel = band.pixel, step = band.step;
    const int flank = std::max(4, static_cast<int>(std::lround(12 * pixel / step))),
              drift = std::max(2, static_cast<int>(std::lround(3. * pixel / step))),
              look = std::max(3 * drift, static_cast<int>(.02 * across_size / step));
    int extended = 0, counted = 0;
    for (const int direction : {-1, 1}) {
        int i = direction < 0 ? page_rows.front() : page_rows.back();
        double j = curve.at(i);
        const int at = static_cast<int>(std::lround(j));
        const auto edgeAt = [&](int m) {
            return m >= 0 && m <= band.last_valid[i] && band.straight.at<float>(i, m) >= .8f;
        };
        for (int offset = 0; offset <= look; ++offset)
            if (edgeAt(at + offset) || edgeAt(at - offset)) {
                j = edgeAt(at + offset) ? at + offset : at - offset;
                break;
            }
        for (i += direction; i >= 0 && i < kRows; i += direction) {
            const int last = band.last_valid[i], here = static_cast<int>(std::lround(j));
            if (last < 0 || here - flank < 0 || here + flank > last)
                continue;
            float best = 0.f;
            int best_at = here;
            for (int m = std::max(0, here - drift); m <= std::min(last, here + drift); ++m)
                if (band.straight.at<float>(i, m) > best) {
                    best = band.straight.at<float>(i, m);
                    best_at = m;
                }
            const bool edge = best >= .8f;
            if (edge)
                j = best_at;
            const double across = band.Y.at<float>(i, here + flank) /
                                  std::max(1.f, band.Y.at<float>(i, here - flank));
            const bool continues = sheetAt(band, i, here - flank, paper) &&
                                   sheetAt(band, i, here + flank, paper) &&
                                   std::abs(across - 1.) < .1;
            counted += edge || continues;
            extended += edge;
        }
    }
    return counted >= .1 * kRows && extended < .3 * counted;
}

double &sideOf(FlatRect &rect, int side) {
    return side == 0 ? rect.x0 : side == 1 ? rect.x1 : side == 2 ? rect.y0 : rect.y1;
}

std::optional<double> gutterMargin(const SideBand &band, const std::vector<int> &rows, double edge,
                                   json &record) {
    const double span = band.across_size / band.step;
    const int flank = std::max(5, cvRound(.012 * span)), stride = std::max(2, flank / 5);
    if (rows.size() < 80 || edge < 0. || edge > .07 * span)
        return std::nullopt;
    cv::Mat light;
    cv::GaussianBlur(band.Y, light, {0, 1}, std::max(.8, .00055 * span));
    const int width = std::min(light.cols, cvRound(edge + .07 * span) + flank + 1);
    cv::Mat paper_light(light.rows, width, CV_32F);
    for (const int i : rows) {
        auto *dst = paper_light.ptr<float>(i);
        for (int j = 0; j < width; ++j) {
            std::array<float, 11> values;
            for (int k = 0; k < 11; ++k)
                values[k] = light.at<float>(std::clamp(i + k - 5, 0, light.rows - 1), j);
            std::nth_element(values.begin(), values.begin() + 5, values.end());
            dst[j] = values[5];
        }
    }
    std::vector<double> cuts;
    int gap = 0, longest = 0;
    for (const int i : rows) {
        const int last = std::min(band.last_valid[i] - flank, cvRound(edge + .07 * span));
        const auto *y = paper_light.ptr<float>(i);
        double best = 0.;
        int cut = -1;
        for (int j = std::max(flank, cvRound(edge + .008 * span)); j <= last; ++j) {
            const double inner = y[j - flank], outer = y[j + flank];
            if (inner < .42 * band.y_ref[i] || outer < .4 * band.y_ref[i] || y[j] > .87 * inner ||
                y[j] > .86 * outer || y[j] > .95 * y[j - stride] || y[j] > .95 * y[j + stride])
                continue;
            const double score =
                std::min(inner, outer) - y[j] + .5 * (y[j - stride] + y[j + stride] - 2 * y[j]);
            if (score > best) {
                cut = j;
                best = score;
            }
        }
        if (cut < 0) {
            longest = std::max(longest, ++gap);
            continue;
        }
        cuts.push_back(cut);
        gap = 0;
    }
    if (cuts.size() < .70 * rows.size() || longest > .13 * rows.size())
        return std::nullopt;
    const double mid = clampedRankQuantileOrNaN(cuts, .5);
    cuts.erase(std::remove_if(cuts.begin(), cuts.end(),
                              [&](double x) { return std::abs(x - mid) > .022 * span; }),
               cuts.end());
    if (cuts.size() < .68 * rows.size())
        return std::nullopt;
    const double low = clampedRankQuantileOrNaN(cuts, .03);
    const double high = clampedRankQuantileOrNaN(cuts, .97);
    record["gutter_rows"] = cuts.size();
    record["gutter_extent_pixels"] = {(low - edge) * band.step / band.pixel,
                                      (high - edge) * band.step / band.pixel};
    if (high - low > .036 * span || low - edge < .009 * span)
        return std::nullopt;
    const int at = cvRound(low - .005 * span);
    int paper = 0;
    for (const int i : rows) {
        if (band.last_valid[i] < at)
            continue;
        const auto *y = light.ptr<float>(i);
        const double start = std::max(.5 * band.y_ref[i], static_cast<double>(y[cvRound(edge)]));
        bool continuous = true;
        for (int j = cvRound(edge); j <= at; j += stride)
            if (y[j] < .55 * start || y[j] < .4 * band.y_ref[i]) {
                continuous = false;
                break;
            }
        paper += continuous;
    }
    record["gutter_paper_rows"] = paper;
    if (paper < .76 * rows.size())
        return std::nullopt;
    record["gutter_margin_pixels"] = at * band.step / band.pixel;
    return at;
}

std::optional<double> marginalPrint(const SideBand &band, const std::vector<int> &rows, double edge,
                                    json &record) {
    const double span = band.across_size / band.step;
    const double limit = band.vertical ? .045 : .10;
    const int reach = std::min(band.columns - 1, cvRound(limit * span));
    const int flank = std::max(3, cvRound(.005 * span));
    if (rows.size() < 40 || edge < 0 || edge > (limit - .015) * span || reach <= 2 * flank)
        return std::nullopt;
    std::vector<double> ends;
    for (const int i : rows) {
        const int last = std::min(band.last_valid[i], reach);
        const auto *y = band.Y.ptr<float>(i);
        int end = -1;
        for (int j = std::max(flank, cvRound(edge) - flank); j + flank <= last; ++j) {
            if (y[j] > .65 * y[j - flank] || y[j] > .65 * y[j + flank] ||
                std::min(y[j - flank], y[j + flank]) < .55 * band.y_ref[i])
                continue;
            if (band.M.at<float>(i, j) > .5f || band.I.at<float>(i, j) > .5f)
                end = j;
        }
        if (end > edge)
            ends.push_back(end);
    }
    record["margin_ink_rows"] = ends.size();
    if (ends.size() < 4 || ends.size() > .4 * rows.size())
        return std::nullopt;
    const int at = cvRound(clampedRankQuantileOrNaN(ends, .98)) + 2 * flank;
    int supported = 0;
    for (const int i : rows) {
        if (band.last_valid[i] < at || band.Y.at<float>(i, at) < .55 * band.y_ref[i])
            continue;
        const bool observed = !band.P.empty() && band.P.at<float>(i, at) > .5f;
        bool continuous = true;
        for (int j = at; j > edge && j >= flank; j -= flank) {
            const int inner = j - flank;
            const double change = std::hypot(band.R.at<float>(i, j) - band.R.at<float>(i, inner),
                                             band.G.at<float>(i, j) - band.G.at<float>(i, inner));
            if (band.Y.at<float>(i, inner) < .55 * band.y_ref[i] || (!observed && change > .04)) {
                continuous = false;
                break;
            }
        }
        supported += continuous;
    }
    record["margin_paper_rows"] = supported;
    record["margin_candidate_pixels"] = at * band.step / band.pixel;
    if (supported < .65 * rows.size())
        return std::nullopt;
    return at;
}

std::pair<std::optional<SideEdge>, LeafEdge>
leafSide(const SideEdge &found, const FlatRect &observed, const FlatRect &grown,
         const PageModel &model, const std::vector<StaffTrace> &staves, const FineSurface &fine,
         const cv::Mat &blocked, bool slip, json &record) {
    constexpr int kRows = SideBand::kRows;
    const int side = found.side;
    const bool vertical = side < 2;
    const double outward = side == 0 || side == 2 ? -1. : 1.;
    const double across_size = vertical ? observed.width() : observed.height();
    const cv::Size frame = fine.luminance.size();
    record.erase("leaf_choice");
    SideEdge reach = found;
    if (slip) {
        const double first = found.along.front(), last = found.along.back(), length = last - first;
        for (std::size_t i = 0; i < reach.along.size(); ++i) {
            reach.along[i] = first - length + 3. * length * i / (reach.along.size() - 1.);
            reach.across[i] = found.at(reach.along[i]);
        }
    }
    for (std::size_t i = 0; i < reach.along.size(); ++i)
        reach.across[i] +=
            outward * (frameDistance(model, frame, side, reach.along[i], reach.across[i],
                                     10. * std::max(observed.width(), observed.height())) +
                       .01 * across_size);
    FlatRect inner = observed, reached = grown;
    const double attached = outward * (sideOf(reached, side) - sideOf(inner, side));
    sideOf(inner, side) +=
        outward *
        ((attached > 0. && attached <= .03 * across_size ? attached : 0.) - .01 * across_size);
    auto made = sideBand(reach, inner, model, fine, blocked);
    if (!made)
        return {std::nullopt, {}};
    auto &band = *made;
    measureEdgeEvidence(band);
    widenLines(band);
    const double pixel = band.pixel, step = band.step;
    std::vector<int> page_rows;
    const double first_along = vertical ? observed.y0 : observed.x0,
                 last_along = vertical ? observed.y1 : observed.x1;
    for (const int i : band.rows) {
        const double along = band.along0 + i * band.along_step;
        if (along >= first_along && along <= last_along)
            page_rows.push_back(i);
    }
    if (page_rows.size() < 8)
        return {std::nullopt, {}};
    const auto curves = leafCurves(band, page_rows);
    const double stack_reach = std::max(40. * pixel, .03 * across_size) / step;
    std::vector<double> found_columns;
    for (const int i : page_rows)
        found_columns.push_back(outward *
                                (found.at(band.along0 + i * band.along_step) - band.start) / step);
    const double found_at = clampedRankQuantileOrNaN(found_columns, .5);
    std::vector<double> y_refs;
    for (const int i : page_rows)
        y_refs.push_back(band.y_ref[i]);
    const double y_paper = clampedRankQuantileOrNaN(y_refs, .5);
    const auto sheetLike = [&](int i, int j) { return sheetAt(band, i, j, y_paper); };
    {
        const int far = static_cast<int>(.2 * across_size / step),
                  clear = 2 * std::max(4, static_cast<int>(std::lround(6 * pixel / step)));
        std::vector<double> shares;
        for (std::size_t n = 0; n < page_rows.size(); ++n) {
            const int i = page_rows[n],
                      from = std::max(0, static_cast<int>(std::lround(found_columns[n]))) + clear;
            int sheet = 0;
            for (int j = from; j <= std::min(band.last_valid[i], from + far); j += 2)
                sheet += sheetLike(i, j);
            shares.push_back(sheet / (far / 2 + 1.));
        }
        record["sheet_beyond"] = clampedRankQuantileOrNaN(shares, .5);
    }
    double print_reach = 0.;
    if (const auto resumed = stavesResume(
            staves, model, fine.luminance, side, band.start,
            band.start + outward * band.last_valid[page_rows[page_rows.size() / 2]] * step, pixel,
            .05 * across_size)) {
        print_reach = outward * (*resumed - band.start) / step;
        record["staves_resume_pixels"] = print_reach * step / pixel;
    }
    const bool found_in_print = found_at <= print_reach;
    bool beyond_found = found_in_print || slip;
    record["leaf_band"] = {{"curves", curves.size()}, {"found_pixels", found_at * step / pixel}};
    record.erase("leaf");
    const int flank = std::max(4, static_cast<int>(std::lround(12 * pixel / step)));
    std::optional<LeafCurve> chosen;
    std::string reason;
    LeafEdge kind;
    for (std::size_t k = 0; k < curves.size() && !chosen; ++k) {
        const auto &curve = curves[k];
        const bool outside = curve.c > found_at + 2. * pixel / step && !beyond_found;
        if (outside && (staves.size() < 4 || record.value("refined", "") != "coarse" ||
                        (curve.c - found_at) * step > .16 * across_size))
            break;
        if ((slip && curve.c <= found_at + 16. * pixel / step) || curve.c <= print_reach)
            continue;
        const auto material = edgeMaterial(band, curve, page_rows);
        const bool object = stopsShort(band, curve, page_rows, across_size, y_paper);
        int crossing = 0, print_beyond = 0;
        const int beyond_reach = static_cast<int>(.03 * across_size / step);
        for (const int i : band.rows) {
            const int j = static_cast<int>(std::lround(curve.at(i)));
            crossing += j >= 0 && j <= band.last_valid[i] && band.I.at<float>(i, j) > .5f;
            for (int k = std::max(0, j + flank);
                 k <= std::min(band.last_valid[i], j + flank + beyond_reach); ++k)
                if (band.I.at<float>(i, k) > .5f) {
                    ++print_beyond;
                    break;
                }
        }
        double paper_far = 0.;
        if (!band.P.empty())
            for (const int i : page_rows) {
                const int j = static_cast<int>(std::lround(curve.at(i) + 3. * stack_reach));
                paper_far += (j >= 0 && j < band.columns && band.P.at<float>(i, j) > .5f) /
                             double(page_rows.size());
            }
        std::vector<double> lines;
        for (const int i : page_rows) {
            const int j = static_cast<int>(std::lround(curve.at(i)));
            int count = 0;
            for (int m = std::max(0, j + band.line_window + 1);
                 m <= std::min<double>(band.last_valid[i], j + stack_reach); ++m)
                count += band.straight.at<float>(i, m) >= .8f;
            lines.push_back(count);
        }
        const double followers = clampedRankQuantileOrNaN(lines, .5);
        const bool rule = material.rule > .3;
        const bool sharp = material.width >= 0. && material.width <= 10.;
        const bool stepped = std::abs(material.ratio - 1.) >= .06 || material.hue >= 8.;
        const bool resumes_same = material.resumed_ratio >= .9 && material.resumed_ratio <= 1.1 &&
                                  material.resumed_hue < 8.;
        const bool paper_beyond = material.paper_beyond >= .45;
        const bool supported = curve.support >= .5, clear = print_beyond <= .05 * band.rows.size(),
                   faint = material.valley < .3 && material.rule < .2;
        const bool background = supported && !paper_beyond && stepped && !resumes_same;
        const bool close_to_print = curve.c * step < .015 * across_size && !staves.empty();
        const bool distinct = std::abs(material.ratio - 1.) >= .06 || material.hue_step >= 8.;
        const bool consistent =
            distinct && material.rows >= .5 * page_rows.size() && curve.support >= .65;
        const bool sheet =
            supported && sharp && stepped && paper_beyond && (!close_to_print || consistent);
        const bool striated = faint && !(side >= 2 && !staves.empty()) && paper_far <= .5 &&
                              followers >= 2 && paper_beyond && material.valley >= .05 &&
                              (!close_to_print || distinct || (!crossing && !print_beyond));
        const json measured = {{"at_pixels", curve.c * step / pixel},
                               {"tilt", curve.b},
                               {"bow_pixels", curve.q * step / pixel},
                               {"support", curve.support},
                               {"ratio", material.ratio},
                               {"hue", material.hue},
                               {"hue_step", material.hue_step},
                               {"paper_beyond", material.paper_beyond},
                               {"width_pixels", material.width},
                               {"resumed_ratio", material.resumed_ratio},
                               {"valley", material.valley},
                               {"rule", material.rule},
                               {"followers", followers},
                               {"paper_past", paper_far},
                               {"crossing_rows", crossing},
                               {"print_beyond_rows", print_beyond}};
        if (outside) {
            const bool strong_edge =
                background && material.hue_step > 16. && material.paper_beyond < .25;
            const bool binding = vertical && sheet && material.valley > .09 &&
                                 material.hue_step > 8. && material.ratio < .94;
            if ((!strong_edge && !binding) || curve.support < .7 || object || !clear)
                continue;
            int connected = 0;
            for (const int i : page_rows) {
                const int j = cvRound(curve.at(i));
                if (j > band.last_valid[i] || j <= found_at)
                    continue;
                int paper = 0;
                for (int s = 1; s <= 7; ++s) {
                    const int at = cvRound(found_at + (j - found_at) * s / 8.);
                    if (at >= 0 && at <= band.last_valid[i] &&
                        (sheetLike(i, at) || (!band.P.empty() && band.P.at<float>(i, at) > .5f)))
                        ++paper;
                }
                connected += paper >= 6;
            }
            record["extended_support"] = connected / static_cast<double>(page_rows.size());
            if (connected < .68 * page_rows.size())
                continue;
        }
        const bool dark_bar = vertical && close_to_print && paper_beyond && material.valley > .3 &&
                              material.ratio > 1.12 && curve.c < found_at;
        if (rule || dark_bar || crossing > .03 * band.rows.size())
            continue;
        if (object) {
            beyond_found = beyond_found || std::abs(curve.c - found_at) <= 4. * pixel / step;
            continue;
        }
        if (clear && (background || sheet || striated)) {
            chosen = curve;
            reason = background ? "background beyond"
                     : sheet    ? "another sheet beyond"
                                : "striated beyond";
            kind = {background ? LeafBeyond::Background : LeafBeyond::Sheet,
                    std::clamp(curve.support, 0., 1.)};
            record["leaf"] = measured;
        }
    }
    SideEdge result;
    result.side = side;
    result.step = step;
    if (!chosen) {
        if (!slip && staves.size() >= 4 &&
            (vertical ||
             (record.value("refined", "") == "coarse" && attached > .03 * across_size))) {
            auto margin = marginalPrint(band, page_rows, found_at, record);
            if (vertical && !found_in_print)
                if (auto gutter = gutterMargin(band, page_rows, found_at, record))
                    margin = std::max(margin.value_or(0.), *gutter);
            if (margin) {
                result = found;
                for (auto &point : result.across)
                    point = band.start +
                            outward * std::max(outward * (point - band.start), *margin * step);
                record["margin_print_pixels"] = *margin * step / pixel;
                return {std::move(result), {}};
            }
        }
        if (!found_in_print && !slip) {
            int framed = 0, bounded = 0;
            for (std::size_t n = 0; n < page_rows.size(); ++n) {
                const int i = page_rows[n];
                if (band.last_valid[i] - found_columns[n] > 4. * pixel / step)
                    continue;
                ++(band.meets_frame[i] ? framed : bounded);
            }
            const auto most = [&](int rows) { return 2 * rows >= int(page_rows.size()); };
            return {std::nullopt,
                    {most(framed)    ? LeafBeyond::Frame
                     : most(bounded) ? LeafBeyond::Facing
                                     : LeafBeyond::Unknown,
                     most(framed) || most(bounded) ? 1. : 0.}};
        }
        int samples = 0, sheet = 0;
        for (std::size_t n = 0; n < page_rows.size(); ++n)
            for (int j = std::max(0, static_cast<int>(std::lround(found_columns[n])));
                 j <= band.last_valid[page_rows[n]]; j += 2, ++samples)
                sheet += sheetLike(page_rows[n], j);
        if (4 * sheet < samples)
            return {std::nullopt, {}};
        for (int i = 0; i < kRows; ++i) {
            const double along = band.along0 + i * band.along_step;
            result.along.push_back(along);
            result.across.push_back(band.last_valid[i] >= 0
                                        ? band.start + outward * band.last_valid[i] * step
                                        : found.at(along));
        }
        const auto framed = std::count(band.meets_frame.begin(), band.meets_frame.end(), 1);
        record["leaf_choice"] = "paper to the frame";
        return {std::move(result),
                LeafEdge{2 * framed >= kRows ? LeafBeyond::Frame : LeafBeyond::Facing, 1.}};
    }
    const auto path = tracedPath(band, *chosen, page_rows);
    const bool past_found = chosen->c > found_at + 2. * pixel / step;
    const bool binding = past_found && kind.beyond == LeafBeyond::Sheet && vertical &&
                         record.contains("extended_support");
    const double inner_limit = binding
                                   ? clampedRankQuantileOrNaN(path, .03) - .004 * across_size / step
                                   : std::numeric_limits<double>::infinity();
    for (int i = 0; i < kRows; ++i) {
        const double along = band.along0 + i * band.along_step,
                     at = band.start + outward * std::min(path[i], inner_limit) * step;
        result.along.push_back(along);
        result.across.push_back(
            past_found && outward * (found.at(along) - at) > 0. ? found.at(along) : at);
    }
    record["leaf_choice"] = reason;
    return {std::move(result), kind};
}

std::array<cv::Point2d, 4> pageCorners(const std::vector<SideEdge> &sides) {
    const auto corner = [](const SideEdge &upright, const SideEdge &level) {
        double x = clampedRankQuantileOrNaN(upright.across, .5),
               y = clampedRankQuantileOrNaN(level.across, .5);
        for (int k = 0; k < 6; ++k) {
            x = upright.at(y);
            y = level.at(x);
        }
        return cv::Point2d(x, y);
    };
    return {corner(sides[0], sides[2]), corner(sides[1], sides[2]), corner(sides[1], sides[3]),
            corner(sides[0], sides[3])};
}

std::vector<cv::Point> pageOutline(const std::vector<SideEdge> &sides, const PageModel &model) {
    const auto [top_left, top_right, bottom_right, bottom_left] = pageCorners(sides);
    constexpr int kSteps = 200;
    std::vector<cv::Point2d> flat;
    for (int k = 0; k <= kSteps; ++k) {
        const double x = top_left.x + (top_right.x - top_left.x) * k / kSteps;
        flat.emplace_back(x, sides[2].at(x));
    }
    for (int k = 0; k <= kSteps; ++k) {
        const double y = top_right.y + (bottom_right.y - top_right.y) * k / kSteps;
        flat.emplace_back(sides[1].at(y), y);
    }
    for (int k = 0; k <= kSteps; ++k) {
        const double x = bottom_right.x + (bottom_left.x - bottom_right.x) * k / kSteps;
        flat.emplace_back(x, sides[3].at(x));
    }
    for (int k = 0; k <= kSteps; ++k) {
        const double y = bottom_left.y + (top_left.y - bottom_left.y) * k / kSteps;
        flat.emplace_back(sides[0].at(y), y);
    }
    std::vector<cv::Point> outline;
    for (const auto &point : model.forward(flat))
        if (detail::finite(point))
            outline.emplace_back(cvRound(point.x), cvRound(point.y));
    return outline;
}

std::vector<cv::Point> regionOutline(const cv::Mat &region) {
    const cv::Rect bounds = cv::boundingRect(region);
    if (bounds.empty())
        return {};
    const int size = std::max(3, static_cast<int>(std::min(bounds.width, bounds.height) * .01)) | 1;
    cv::Mat opened;
    detail::morphologyEx(region, opened, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size}));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(opened, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty())
        return {};
    const auto largest =
        std::max_element(contours.begin(), contours.end(), [](const auto &a, const auto &b) {
            return cv::contourArea(a) < cv::contourArea(b);
        });
    std::vector<cv::Point> simplified;
    cv::approxPolyDP(*largest, simplified, 1., true);
    return simplified;
}

std::vector<cv::Point> workingOutline(const FlatRect &rect, const PageModel &model, double scale) {
    std::vector<cv::Point2d> flat;
    for (int k = 0; k <= 16; ++k) {
        const double t = k / 16.;
        flat.emplace_back(rect.x0 + rect.width() * t, rect.y0);
    }
    for (int k = 0; k <= 16; ++k)
        flat.emplace_back(rect.x1, rect.y0 + rect.height() * k / 16.);
    for (int k = 0; k <= 16; ++k)
        flat.emplace_back(rect.x1 - rect.width() * k / 16., rect.y1);
    for (int k = 0; k <= 16; ++k)
        flat.emplace_back(rect.x0, rect.y1 - rect.height() * k / 16.);
    std::vector<cv::Point> polygon;
    for (const auto &point : model.forward(flat))
        if (detail::finite(point))
            polygon.emplace_back(cvRound(point.x * scale), cvRound(point.y * scale));
    return polygon;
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
void recoverDocumentFrame(const PageResult &fit, const cv::Mat &blocked, cv::Mat &page,
                          std::vector<cv::Point> &tight, json &support) {
    if (!fit.evidence || !fit.model.diagnostics.is_object() ||
        !fit.model.diagnostics.value("physical_rectangle_fallback", false) ||
        !fit.evidence->text_baselines.empty() || fit.evidence->physical_page_edges.size() != 4 ||
        fit.evidence->reference_lines.size() < 3)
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
    if (area < .45 * page.total() || area < .90 * sheet.area())
        return;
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
    std::vector<SideEdge> rough;
    for (int side = 0; side < 4; ++side)
        rough.push_back(findSide(side, core, fit.model, surface, blocked_float, other_float,
                                 discount, diagnostics));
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
    std::vector<SideEdge> sides;
    for (int side = 0; side < 4; ++side) {
        detail::checkCancelled(callbacks);
        const bool vertical = side < 2;
        const auto &first = corners[kEnds[side][0]], &last = corners[kEnds[side][1]];
        const double from = vertical ? first.y : first.x, to = vertical ? last.y : last.x;
        std::optional<std::pair<double, double>> span;
        if (to - from > 0)
            span = std::make_pair(from + .03 * (to - from), to - .03 * (to - from));
        const bool faces_page = document.pages.size() == 2 &&
                                side == (detail::pagesStacked(document) ? 3 : 1) - int(page);
        sides.push_back(refineSide(findSide(side, core, fit.model, surface, blocked_float,
                                            other_float, discount, diagnostics, span),
                                   observed, fit.model, fine, blocked_fine, faces_page,
                                   diagnostics));
    }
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
        int sheet_sides = 0;
        for (const auto &edge : sides) {
            detail::checkCancelled(callbacks);
            if (edge.side == facing)
                continue;
            auto &record = diagnostics["sides"][kSideNames[edge.side]];
            leaves[edge.side] = leafSide(edge, observed, core, fit.model, fit.staves, leaf_surface,
                                         blocked_fine, slip, record);
            sheet_sides += record.value("sheet_beyond", 0.) >= .8;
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
                                   const PipelineCallbacks &callbacks,
                                   const PaperOutline *physical) {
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
        detail::recoverPlatenPage(gray, blocked_full, page_inside, diagnostics["page_support"]);
        recoverDocumentFrame(fit, blocked_full, page_inside, result.tight_outline,
                             diagnostics["page_support"]);
    }
    if (diagnostics["page_support"].value("status", "") != "insufficient")
        result.outline = regionOutline(page_inside);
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
                                                 const PipelineCallbacks &callbacks) {
    return separateLayersImpl(document, page, {}, false, callbacks, physical);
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
