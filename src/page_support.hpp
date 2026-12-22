#pragma once

#include "dewarper/document_detection.hpp"
#include "dewarper/page_geometry.hpp"
#include "statistics.hpp"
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
#include <numeric>

namespace dewarper::detail {
bool supportBehindLabel(PaperOutline &outline, const std::vector<cv::Point2d> &clipped,
                        const cv::Mat &gray);
std::optional<PaperOutline> scanBedSheet(const cv::Mat &image);
std::optional<PaperOutline> colorArtwork(const cv::Mat &image);
std::optional<PaperOutline> framedPrint(const cv::Mat &gray);
bool denseFramedPrint(const cv::Mat &gray);
std::optional<PaperOutline> printedPlate(const cv::Mat &gray);
std::optional<PaperOutline> scannedArtwork(const cv::Mat &gray);
void protectMarginType(const cv::Mat &image, PaperOutline &paper);
std::optional<PaperOutline> darkSheet(const cv::Mat &gray, const PageModel &model,
                                      const DocumentEvidence &evidence);
std::optional<PaperOutline> labeledCover(const cv::Mat &image, const cv::Mat &gray,
                                         const PageModel &model);
inline bool adjacentSheets(const cv::Rect2d &a, const cv::Rect2d &b) {
    const auto adjacent = [](double x, double w, double u, double v) {
        const double overlap = std::min(x + w, u + v) - std::max(x, u);
        return std::min(w, v) > .55 * std::max(w, v) && std::abs(overlap) < .05 * std::min(w, v);
    };
    const auto aligned = [](double x, double w, double u, double v) {
        return std::min(x + w, u + v) - std::max(x, u) > .75 * std::max(w, v);
    };
    return (adjacent(a.x, a.width, b.x, b.width) && aligned(a.y, a.height, b.y, b.height)) ||
           (adjacent(a.y, a.height, b.y, b.height) && aligned(a.x, a.width, b.x, b.width));
}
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

inline cv::Rect dividedCornerMark(const cv::Mat &depth, int edge) {
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(depth >= 31, labels, stats, centers);
    for (int i = 1; i < count; ++i) {
        const int *s = stats.ptr<int>(i);
        const cv::Rect box(s[0], s[1], s[2], s[3]);
        const int cut = edge - box.x;
        if (cut < 2 || cut > .55 * edge || box.br().x <= edge || box.y > .25 * edge ||
            box.width < .45 * edge || box.width > 3 * edge || box.height < .6 * edge ||
            box.height > 3 * edge || s[4] < .16 * edge * edge || s[4] > .5 * box.area())
            continue;
        cv::Mat parts, bounds, means;
        const cv::Mat mark = labels(box).colRange(cut, box.width) == i;
        const int n = cv::connectedComponentsWithStats(mark, parts, bounds, means);
        int first = box.height, last = 0;
        for (int j = 1; j < n; ++j) {
            const int *p = bounds.ptr<int>(j);
            if (p[0] != 0 || p[2] < .2 * edge || p[4] < .12 * s[4])
                continue;
            first = std::min(first, p[1]);
            last = std::max(last, p[1]);
        }
        if (last - first > .45 * box.height)
            return box;
    }
    return {};
}

inline bool continuousPaper(const cv::Mat &image, const cv::Mat &labels, int paper,
                            cv::Point2d start, cv::Point2d end) {
    if (image.type() != CV_8UC3 || labels.type() != CV_8U || labels.size() != image.size())
        return false;
    const double length = cv::norm(end - start);
    if (!std::isfinite(length) || length < 64.)
        return false;
    const int steps = std::clamp(cvRound(length / 6.), 24, 128);
    const int radius = std::clamp(cvRound(length / steps * .65), 2, 8);
    const cv::Rect frame(radius, radius, image.cols - 2 * radius, image.rows - 2 * radius);
    cv::Scalar first, previous;
    for (int i = 0; i <= steps; ++i) {
        const cv::Point p = start + (end - start) * (double(i) / steps);
        if (!frame.contains(p) || labels.at<uchar>(p) != paper)
            return false;
        const auto color =
            cv::mean(image(cv::Rect(p.x - radius, p.y - radius, 2 * radius + 1, 2 * radius + 1)));
        if (!i)
            first = previous = color;
        for (int k = 0; k < 3; ++k)
            if (std::abs(color[k] - previous[k]) > 9. || std::abs(color[k] - first[k]) > 36.)
                return false;
        previous = color;
    }
    return true;
}
inline int blankFrameInset(const cv::Mat &band, int expected) {
    if (band.type() != CV_8UC3 || expected < 4 || band.rows < expected + 10)
        return 0;
    cv::Mat gray;
    cv::cvtColor(band, gray, cv::COLOR_BGR2GRAY);
    int missing = 0, affected = 0;
    for (int x = 0; x < gray.cols; ++x) {
        int y = 0;
        while (y < gray.rows && gray.at<uchar>(y, x) >= 248)
            ++y;
        if (y > expected + 3)
            return 0;
        missing = std::max(missing, y);
        affected += y > 0;
        for (int k = 0; k <= y; ++k)
            gray.at<uchar>(k, x) = std::min(gray.at<uchar>(k, x), gray.at<uchar>(y + 1, x));
    }
    if (missing < expected - 3 || affected < gray.cols * .12)
        return 0;
    cv::Mat paper, contrast, labels, stats, centers;
    cv::GaussianBlur(gray, paper, {11, 11}, 2.);
    cv::subtract(paper, gray, contrast);
    cv::Mat solid;
    cv::erode(contrast.rowRange(0, missing + 6), solid, {}, {-1, -1}, 1, cv::BORDER_CONSTANT,
              cv::Scalar::all(0));
    if (cv::countNonZero(solid > 15))
        return 0;
    const int count = cv::connectedComponentsWithStats(contrast > 22, labels, stats, centers);
    for (int i = 1; i < count; ++i) {
        const int *s = stats.ptr<int>(i);
        if (s[1] > missing + 4 || s[4] < 6 ||
            (s[2] <= 2 && (s[0] == 0 || s[0] + s[2] == gray.cols)))
            continue;
        if (s[4] < 10 && s[4] * 2 < s[2] * s[3] && s[4] > std::max(s[2], s[3])) {
            const cv::Rect box(s[0], s[1], s[2], s[3]);
            cv::Mat smooth;
            cv::GaussianBlur(contrast(box), smooth, {3, 3}, .9);
            double peak = 0.;
            cv::minMaxLoc(smooth, nullptr, &peak);
            if (peak <= 22.)
                continue;
        }
        return 0;
    }
    return std::max(missing, expected) + 2;
}

inline int clippedBracket(const cv::Mat &strip, int edge) {
    if (strip.type() != CV_8UC3 || edge < 10 || strip.cols != 6 * edge + 1 ||
        strip.rows < 30 * edge)
        return 0;
    cv::Mat gray, light, ink;
    cv::cvtColor(strip, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, {3, 3}, .7);
    cv::morphologyEx(gray, light, cv::MORPH_CLOSE, cv::Mat::ones(edge | 1, edge | 1, CV_8U));
    ink = (gray < light * .68) & (light > 85);
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(ink, labels, stats, centers);
    const int cut = 2 * edge;
    const int gap = std::max(3, cvRound(.16 * edge));
    int first = cut + gap;
    for (int i = 1; i < count; ++i) {
        const int *s = stats.ptr<int>(i);
        const cv::Rect box(s[0], s[1], s[2], s[3]);
        if (box.x < .85 * edge || box.x >= first || box.y < edge ||
            box.br().y > strip.rows - edge || box.height < 4 * edge ||
            box.height > .65 * strip.rows || box.width < .24 * edge ||
            s[4] < .09 * edge * box.height)
            continue;
        const cv::Mat system = ink.rowRange(box.y, box.br().y);
        cv::Mat mass;
        cv::reduce(system, mass, 0, cv::REDUCE_AVG, CV_32F);
        const auto present = [&](int x) { return x < strip.cols && mass.at<float>(0, x) > 178.; };
        int x = box.x;
        while (x < strip.cols && !present(x))
            ++x;
        const int start = x;
        while (present(x))
            ++x;
        const int width = x - start;
        if (width < .2 * edge || width > .74 * edge || start - box.x > 1.48 * edge)
            continue;
        if (start - box.x > .35 * edge &&
            (box.br().x > start + .1 * edge || box.br().x < start - .5 * edge))
            continue;
        const int end = x;
        while (x < strip.cols && !present(x))
            ++x;
        const int bar = x;
        while (present(x))
            ++x;
        if (bar - end < .06 * edge || bar - end > .53 * edge || x - bar < .048 * edge ||
            x - bar > .65 * width || x + edge >= strip.cols)
            continue;
        int joins = 0;
        bool joined = false;
        for (int y = 0; y < system.rows; ++y) {
            const bool line = cv::countNonZero(system.row(y).colRange(x, x + edge)) >= .86 * edge;
            if (line && !joined)
                ++joins;
            joined = line;
        }
        if (joins >= 4)
            first = box.x;
    }
    if (first >= cut + gap)
        return 0;
    const auto margin = gray.colRange(first - 2 * gap, first);
    if (cv::countNonZero(margin < 77) > .003 * margin.total() ||
        cv::countNonZero(ink.colRange(first - 2 * gap, first)) > .003 * margin.total() ||
        cv::countNonZero(margin > 251) > .015 * margin.total())
        return 0;
    return cut - first + gap;
}

inline int clippedFolio(const cv::Mat &strip, int edge) {
    if (strip.type() != CV_8UC3 || edge < 10 || strip.cols != 5 * edge + 1 ||
        strip.rows < 30 * edge)
        return 0;
    cv::Mat gray, light, depth;
    cv::cvtColor(strip, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, {3, 3}, .7);
    const int width = std::max(9, cvRound(.67 * edge)) | 1;
    cv::morphologyEx(gray, light, cv::MORPH_CLOSE, cv::Mat::ones(width, width, CV_8U));
    cv::subtract(light, gray, depth);
    cv::Mat labels, stats, centers;
    const int count =
        cv::connectedComponentsWithStats((depth >= 14) & (light > 133), labels, stats, centers);
    std::vector<cv::Rect> clipped, inside;
    for (int i = 1; i < count; ++i) {
        const int *s = stats.ptr<int>(i);
        const cv::Rect box(s[0], s[1], s[2], s[3]);
        const int inset = std::min(box.y, strip.rows - box.br().y);
        if (inset < .5 * edge || inset > 6 * edge || box.height < .5 * edge ||
            box.height > 4 * edge || box.width < .2 * edge || box.width > 3 * edge ||
            box.width < .14 * box.height || box.width > 1.65 * box.height ||
            box.br().x >= strip.cols - 1 || s[4] < .13 * edge * edge || s[4] < .07 * box.area() ||
            s[4] > .65 * box.area())
            continue;
        const cv::Mat mask = labels(box) == i;
        if (cv::countNonZero(mask & (depth(box) >= 31)) < .15 * s[4])
            continue;
        const int cut = edge - box.x;
        if (cut <= 0)
            inside.push_back(box);
        else if (cut >= 2 && cut <= .55 * edge && cut < .6 * box.width &&
                 cv::countNonZero(mask.colRange(0, cut)) > .04 * s[4])
            clipped.push_back(box);
    }
    cv::Rect selected;
    for (const auto &a : clipped)
        for (const auto &b : inside) {
            const int tall = std::max(a.height, b.height);
            const double jump = b.y - a.y + .5 * (b.height - a.height);
            if (b.x >= a.x + .8 * a.width && b.x <= a.br().x + edge &&
                std::min(a.height, b.height) > .46 * tall && std::abs(jump) < .45 * tall &&
                (selected.empty() || a.x < selected.x))
                selected = a;
        }
    if (selected.empty()) {
        const int rows = 4 * edge;
        selected = dividedCornerMark(depth.rowRange(0, rows), edge);
        if (selected.empty()) {
            cv::Mat lower;
            cv::flip(depth.rowRange(depth.rows - rows, depth.rows), lower, 0);
            selected = dividedCornerMark(lower, edge);
            selected.y = depth.rows - selected.br().y;
        }
    }
    if (selected.empty())
        return 0;
    const int add = edge - selected.x + 1;
    if (cv::countNonZero(gray.colRange(edge - add, edge) < 100) > .008 * add * strip.rows)
        return 0;
    cv::Mat outer, inner, delta;
    cv::reduce(strip.colRange(edge - add, edge), outer, 1, cv::REDUCE_AVG, CV_32F);
    cv::reduce(strip.colRange(edge, edge + add), inner, 1, cv::REDUCE_AVG, CV_32F);
    cv::absdiff(outer, inner, delta);
    delta.rowRange(selected.y, selected.br().y).setTo(cv::Scalar());
    if (cv::countNonZero(delta.reshape(1) > 28.) > .018 * strip.rows)
        return 0;
    return add;
}

inline constexpr int kBindingWidth = 1200, kBindingMargin = 192;

inline cv::Rect repairedBinding(const cv::Mat &page) {
    constexpr int width = kBindingWidth;
    if (page.cols != width + kBindingMargin || page.rows < 900 || page.rows > 2100)
        return {};
    cv::Mat band, gray;
    cv::resize(page.colRange(width - 48, page.cols), band, {240, 100}, 0., 0., cv::INTER_AREA);
    cv::cvtColor(band, gray, cv::COLOR_BGR2GRAY);
    std::vector<double> valleys, edges;
    for (int y = 10; y < 90; ++y) {
        const auto *row = gray.ptr<std::uint8_t>(y);
        const auto step = [&](int x) { return static_cast<int>(row[x - 3]) - row[x + 3]; };
        int start = 30;
        for (int x = start + 1; x < 90; ++x)
            if (step(x) > step(start))
                start = x;
        int end = start + 55;
        for (int x = end + 1; x < 231; ++x)
            if (step(x) < step(end))
                end = x;
        const int span = end - start;
        if (span > 169 || step(start) < 30 || step(end) > -24 || row[start - 4] < 140 ||
            row[start + 5] < .5 * row[start - 4] || row[start + 5] > .83 * row[start - 4])
            continue;
        const int flank = cvRound(.32 * span);
        const int at =
            static_cast<int>(std::min_element(row + start + flank, row + end - flank) - row);
        const int reach = cvRound(.1 * span);
        if (row[at] < 50 || row[at] + 10 > std::min(row[at - reach], row[at + reach]))
            continue;
        const auto tape = band.at<cv::Vec3b>(y, start + 5);
        const auto paper = band.at<cv::Vec3b>(y, start - 6);
        if (tape[2] - tape[0] < 28 || tape[2] - tape[0] < paper[2] - paper[0])
            continue;
        valleys.push_back(at - 48);
        edges.push_back(start - 48);
    }
    if (valleys.size() < 56)
        return {};
    const double fold = rankQuantileOrZero(valleys, .05);
    if (rankQuantileOrZero(valleys, .95) - fold > 19.)
        return {};
    const int least = std::max(12, 20 + cvRound(rankQuantileOrZero(edges, .9)));
    cv::cvtColor(page, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, {3, 3}, .75);
    for (int add = cvFloor(fold) - 8; add >= least; --add) {
        const auto guard = [&](bool top) {
            int inset = 0;
            for (int y = 0; y < 25; ++y) {
                const auto *row = gray.ptr<std::uint8_t>(top ? y : gray.rows - y - 1);
                if (*std::min_element(row + width, row + width + add + 3) < 90)
                    inset = y + 4;
            }
            return inset;
        };
        const int top = guard(true), bottom = guard(false);
        if (top > 18 || bottom > 18)
            continue;
        if (cv::countNonZero(gray(cv::Rect(width, top, add, gray.rows - top - bottom)) < 75))
            continue;
        for (const bool upper : {true, false}) {
            const int trim = upper ? top : bottom;
            if (!trim)
                continue;
            for (int x = 0; x < width; ++x) {
                bool paper = false;
                for (int y = 0; y < trim + 6; ++y) {
                    const int v = gray.at<std::uint8_t>(upper ? y : gray.rows - y - 1, x);
                    if (v < 90 && (paper || y >= trim))
                        return {};
                    paper = paper || v > 150;
                }
            }
        }
        return {0, top, width + add, gray.rows - top - bottom};
    }
    return {};
}

inline int clippedMusicEdge(const cv::Mat &gray, bool frame) {
    const int edge = gray.cols / 2, along = gray.rows;
    if (gray.type() != CV_8UC1 || edge < 16 || along < 600)
        return 0;
    const int guard = edge / 4;
    const cv::Mat outside = gray.colRange(0, guard);
    if (cv::countNonZero(outside < 125) > .012 * outside.total() ||
        cv::countNonZero(outside > 251) > .02 * outside.total())
        return 0;
    cv::Mat light, depth;
    const int width = edge / 2 | 1;
    cv::morphologyEx(gray, light, cv::MORPH_CLOSE, cv::Mat::ones(width, width, CV_8U));
    cv::subtract(light, gray, depth);
    const cv::Mat ink = depth > 35;
    int first = edge;
    if (frame) {
        int paired = 0;
        std::vector<int> crossing;
        for (int y = 0; y < along; ++y) {
            const auto *row = ink.ptr<std::uint8_t>(y);
            const int end = edge + edge / 2;
            int start = -1;
            for (int x = guard; x < end;) {
                if (!row[x]) {
                    ++x;
                    continue;
                }
                const int at = x;
                while (x < end && row[x])
                    ++x;
                if (x - at > .11 * edge)
                    continue;
                if (start >= 0 && at - start >= .065 * edge && at - start <= .44 * edge) {
                    ++paired;
                    if (start < edge)
                        crossing.push_back(start);
                    break;
                }
                start = at;
            }
        }
        if (paired < .35 * along || crossing.size() < .012 * along)
            return 0;
        std::sort(crossing.begin(), crossing.end());
        first = crossing[crossing.size() / 30];
        int previous = -edge, start = 0;
        for (int y = 0; y < along; ++y) {
            const auto *row = ink.ptr<std::uint8_t>(y);
            int x = edge - 1;
            while (x >= 0 && !row[x])
                --x;
            if (x < .88 * edge)
                continue;
            const int end = x;
            while (x >= 0 && row[x])
                --x;
            if (end - x < .54 * edge || x < 1)
                continue;
            if (y - previous >= .055 * edge && y - previous <= .4 * edge &&
                std::abs(x - start) <= .08 * edge)
                first = std::min(first, 1 + std::min(start, x));
            previous = y;
            start = x;
        }
    } else {
        cv::Mat labels, stats, centers;
        const int n = cv::connectedComponentsWithStats(ink, labels, stats, centers);
        int top = along, bottom = 0, hits = 0;
        for (int i = 1; i < n; ++i) {
            const auto *s = stats.ptr<int>(i);
            if (s[0] < guard || s[0] > edge - 2 || s[0] + s[2] < .93 * edge || s[2] < .08 * edge ||
                s[2] > .48 * edge || s[3] < .021 * along || s[3] > .115 * along ||
                s[3] < 4 * s[2] || s[4] < .08 * s[2] * s[3] || s[4] > .64 * s[2] * s[3])
                continue;
            first = std::min(first, s[0]);
            top = std::min(top, s[1]);
            bottom = std::max(bottom, s[1]);
            ++hits;
        }
        if (hits < 2 || bottom - top < .24 * along)
            return 0;
    }
    return std::min(edge - 1, edge - first + cvRound(.16 * edge));
}

inline int clippedGutterPrint(const cv::Mat &gray) {
    const int edge = gray.cols / 2, along = gray.rows;
    if (gray.type() != CV_8UC1 || edge < 10 || along < 600)
        return 0;
    cv::Mat paper, depth;
    const int diameter = std::max(9, cvRound(.01 * along)) | 1;
    cv::morphologyEx(gray, paper, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {diameter, diameter}));
    cv::subtract(paper, gray, depth);
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats((depth > 35) & (depth > .32 * paper), labels,
                                                       stats, centers);
    int first = edge;
    for (int i = 1; i < count; ++i) {
        const auto *s = stats.ptr<int>(i);
        const int x = s[0], y = s[1], w = s[2], h = s[3];
        if (x >= first || x < .35 * edge || x + w <= edge + .24 * w || y < .01 * along ||
            y + h > .99 * along || w < .0022 * along || h < .0035 * along ||
            s[4] < .000006 * along * along)
            continue;
        const bool glyph = h < .03 * along && w < 2.5 * h && h < 3.5 * w && s[4] > .09 * w * h &&
                           s[4] < .84 * w * h;
        const bool brace = h < .13 * along && h > 3.5 * w && w >= .003 * along &&
                           s[4] > .06 * w * h && s[4] < .58 * w * h;
        if (!glyph && !brace)
            continue;
        const cv::Rect mark(x, y, w, h);
        const auto ink = labels(mark) == i;
        const double level = cv::mean(paper(mark), ink)[0];
        if (level < 76. || cv::mean(gray(mark), ink)[0] > .49 * level)
            continue;
        first = x;
    }
    return first < edge ? edge - first + std::max(2, cvRound(.001 * along)) : 0;
}

inline bool cutAtGutter(const cv::Mat &gray, int across) {
    const int along = gray.rows;
    if (gray.type() != CV_8UC1 || across < 3 || across >= gray.cols || along < 600)
        return false;
    cv::Mat light, depth;
    const int width = std::clamp(cvRound(.011 * along), 9, 67) | 1;
    cv::morphologyEx(gray, light, cv::MORPH_CLOSE, cv::Mat::ones(width, width, CV_8U));
    cv::subtract(light, gray, depth);
    if (cv::countNonZero(light.colRange(0, across) < 145) > .04 * across * along)
        return false;
    cv::Mat labels, stats, centers;
    const int n = cv::connectedComponentsWithStats(depth > 56, labels, stats, centers);
    int hits = 0, first = along, last = -1;
    for (int i = 1; i < n; ++i) {
        const int *s = stats.ptr<int>(i);
        if (s[0] < 1 || s[0] > across + 1 || s[0] + s[2] < across + 2 || s[1] < .018 * along ||
            s[1] + s[3] > .982 * along || s[3] < .005 * along || s[3] > .055 * along ||
            s[2] < .002 * along || s[4] < .000009 * along * along || s[4] < .07 * s[2] * s[3])
            continue;
        if (s[0] > across - 2) {
            if (across > .008 * along || s[3] < .008 * along || s[3] > .026 * along ||
                s[2] < .32 * s[3] || s[2] > 1.8 * s[3])
                continue;
            int neighbors = 0;
            for (int j = 1; j < n; ++j) {
                const int *t = stats.ptr<int>(j);
                const int gap = t[0] - s[0] - s[2];
                if (gap >= -1 && gap < 1.7 * s[3] && t[3] >= .55 * s[3] && t[3] <= 2 * s[3] &&
                    std::abs(t[1] + t[3] - s[1] - s[3]) < .46 * s[3] && t[2] > .14 * s[3] &&
                    t[2] < 2 * s[3] && t[4] > .09 * t[2] * t[3])
                    ++neighbors;
            }
            if (neighbors >= 2)
                return true;
            continue;
        }
        first = std::min(first, s[1]);
        last = std::max(last, s[1]);
        ++hits;
    }
    return hits >= 2 && last - first >= .12 * along;
}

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

inline int platenEdge(const cv::Mat &gray, bool horizontal, bool reverse, int begin, int end) {
    const int length = horizontal ? gray.rows : gray.cols;
    const int step = std::max(1, length / 1400);
    std::vector<double> transitions;
    for (int i = 0; i < 41; ++i) {
        const int along = begin + (end - begin) * (i + 10) / 60;
        auto sample = [&](int at) {
            const int across = reverse ? length - 1 - at : at;
            return horizontal ? gray.at<uchar>(across, along) : gray.at<uchar>(along, across);
        };
        int dark = 0;
        for (int at = length / 80; at < length / 3; at += step) {
            if (sample(at) < 100)
                ++dark;
            if (sample(at) < 128 || sample(at + 2 * step) < 128)
                continue;
            if (dark * step > .63 * (at - length / 80) && at > .028 * length &&
                std::max(sample(at + length / 120), sample(at + length / 60)) >= 135)
                transitions.push_back(at);
            break;
        }
        if (transitions.size() + 40 - i < 30)
            return -1;
    }
    const double low = clampedRankQuantileOrNaN(transitions, .12);
    const double high = clampedRankQuantileOrNaN(transitions, .88);
    if (high - low > .012 * length)
        return -1;
    const int inside = cvRound(high + .002 * length);
    return reverse ? length - inside : inside;
}

inline int platenBinding(const cv::Mat &gray, bool reverse, int top, int bottom) {
    const int limit = gray.cols / 6;
    const int flank = cvRound(.012 * gray.cols);
    std::vector<int> votes(limit);
    for (int i = 0; i < 53; ++i) {
        const auto *row = gray.ptr<uchar>(top + (bottom - top) * (i + 1) / 54);
        auto sample = [&](int x) { return row[reverse ? gray.cols - 1 - x : x]; };
        if (sample(flank) < 125)
            continue;
        int last = -limit;
        for (int x = 2 * flank; x < limit; ++x) {
            const int paper = std::min(sample(x - flank), sample(x + flank));
            if (paper < 140 || paper - sample(x) < 22)
                continue;
            const int radius = flank / 3;
            for (int k = std::max(last + 1, x - radius); k <= std::min(limit - 1, x + radius); ++k)
                ++votes[k];
            last = x + radius;
        }
    }
    const auto peak = std::max_element(votes.begin(), votes.end());
    if (*peak < 40)
        return -1;
    const int inside = static_cast<int>(peak - votes.begin()) + flank / 3;
    return reverse ? gray.cols - inside : inside;
}

inline int backingEdge(const cv::Mat &gray, bool reverse, int start, int top, int end) {
    const int outer = reverse ? gray.cols - start : start;
    const int gap = gray.cols / 40;
    if (outer > gray.cols / 6)
        return start;
    std::vector<double> edges;
    for (int i = 0; i < 41; ++i) {
        const auto *row = gray.ptr<uchar>(top + (end - top) * (i + 5) / 50);
        auto at = [&](int x) { return row[reverse ? gray.cols - 1 - x : x]; };
        const int first = outer + 2 * gap;
        int x = first;
        while (x < .37 * gray.cols && at(x) >= 222)
            ++x;
        if (x - first < 2 * gap || x >= .37 * gray.cols)
            continue;
        const int background = at(x - gap);
        const int paper = at(x + gap);
        if (background >= 233 && paper > 160 && paper + 7 < background)
            edges.push_back(x);
    }
    if (edges.size() < 21 ||
        clampedRankQuantileOrNaN(edges, .90) - clampedRankQuantileOrNaN(edges, .10) >
            .014 * gray.cols)
        return start;
    const int edge = cvRound(clampedRankQuantileOrNaN(edges, .9));
    if (edges.size() < 32) {
        int shadow = 0;
        for (int i = 0; i < 41; ++i) {
            const auto *row = gray.ptr<uchar>(top + (end - top) * (i + 5) / 50);
            const int x = reverse ? gray.cols - 1 - edge : edge;
            shadow += *std::min_element(row + x - gap / 2, row + x + gap / 2) < 190;
        }
        if (shadow < 33)
            return start;
    }
    const int inset = outer + gap;
    const cv::Rect strip(reverse ? gray.cols - edge + gap : inset, top + gap, edge - gap - inset,
                         end - top - 2 * gap);
    if (cv::countNonZero(gray(strip) < 190) > .0002 * strip.area())
        return start;
    return reverse ? gray.cols - edge : edge;
}

inline bool trimOppositeBands(const cv::Mat &gray, cv::Mat &page, nlohmann::json &support) {
    const int h = gray.rows, w = gray.cols;
    cv::Mat profile;
    cv::reduce(gray.colRange(w / 6, w - w / 6), profile, 1, cv::REDUCE_AVG, CV_32F);
    const int flank = std::max(3, h / 220);
    const auto edge = [&](bool reverse) {
        const auto mean = [&](int at) { return profile.at<float>(reverse ? h - 1 - at : at); };
        int first = flank;
        while (first < h * .36 && mean(first) < 86)
            ++first;
        if (first < .12 * h || first >= .36 * h || mean(first - flank) > 70 ||
            mean(first + flank) < 105 || mean(first + 3 * flank) < 105)
            return -1;
        int matches = 0;
        for (int i = 0; i < 41; ++i) {
            const int x = w * (i + 6) / 52;
            const int y = reverse ? h - 1 - first : first;
            const int dy = reverse ? -2 * flank : 2 * flank;
            matches += gray.at<uchar>(y - dy, x) < 75 && gray.at<uchar>(y + dy, x) > 97;
        }
        return matches >= 34 ? first : -1;
    };
    const int top = edge(false), bottom = edge(true);
    const auto box = cv::boundingRect(page);
    if (top < 0 || bottom < 0 || top + bottom > .60 * h || box.y > top - .07 * h ||
        box.br().y < h - bottom + .07 * h)
        return false;
    const int y0 = top + flank, y1 = h - bottom - flank;
    page.rowRange(0, y0).setTo(0);
    page.rowRange(y1, h).setTo(0);
    support["platen_limits"] = {0, y0, w, y1};
    return true;
}

std::optional<DocumentFit> fitIsolatedHeading(const cv::Mat &gray, const FitCheckpoint &checkpoint);
void fitMixedDirections(DocumentFit &fit, const cv::Mat &image, const FitCheckpoint &checkpoint);
void refineSheetOutline(DocumentFit &fit, const cv::Mat &image, const cv::Mat &gray,
                        std::optional<bool> crinkled, const FitCheckpoint &checkpoint);
void alignPairedFrame(DocumentFit &fit, const cv::Mat &image, const FitCheckpoint &checkpoint);

inline std::vector<cv::Point2f> pairedFrameEdge(const cv::Mat &image,
                                                const std::vector<cv::Point2d> &line, bool vertical,
                                                int direction, bool warm) {
    const int unit = std::min(image.cols, image.rows);
    const int reach = cvRound((warm ? .076 : .05) * unit);
    std::vector<uchar> levels;
    std::vector<cv::Point2f> observed;
    for (const auto &p : line) {
        const int x = cvRound(p.x), y = cvRound(p.y);
        const int center = vertical ? x : y, end = vertical ? image.cols : image.rows;
        if (x < 0 || x >= image.cols || y < 0 || y >= image.rows)
            continue;
        const auto sample = [&](int t) {
            return vertical ? image.at<cv::Vec3b>(y, x + direction * t)
                            : image.at<cv::Vec3b>(y + direction * t, x);
        };
        const int low = -std::min(reach, direction > 0 ? center : end - 1 - center);
        const int high = std::min(reach, direction > 0 ? end - 1 - center : center);
        int paper = 0;
        if (warm) {
            levels.clear();
            for (int t = low; t <= high; ++t)
                levels.push_back(sample(t)[2]);
            auto at = levels.begin() + 4 * levels.size() / 5;
            std::nth_element(levels.begin(), at, levels.end());
            paper = *at;
        }
        int start = low, before = low, last = low;
        bool dark = false;
        for (int t = low; t <= high; ++t) {
            const auto pixel = sample(t);
            const auto [lo, hi] = std::minmax({pixel[0], pixel[1], pixel[2]});
            const bool ink = warm ? pixel[2] < .75 * paper : hi < 135 && hi - lo < 70;
            if (ink && !dark)
                start = t;
            if (!ink && dark) {
                const int outer = last - before, gap = start - last, inner = t - start;
                bool pair;
                if (warm) {
                    const int flank = std::max(2, cvRound(.0018 * unit));
                    pair = before - flank >= low && t + flank <= high && outer > .00175 * unit &&
                           outer < .009 * unit && outer > 1.55 * inner && inner > .00025 * unit &&
                           inner < .0024 * unit && gap > .0012 * unit && gap < .0058 * unit &&
                           sample((before + last) / 2)[2] < .57 * paper;
                    if (pair) {
                        int blue = 0, green = 0;
                        for (int pos : {before - flank, (start + last) / 2, t + flank}) {
                            const auto pix = sample(pos);
                            pair &= pix[2] > .78 * paper;
                            blue += pix[2] - pix[0];
                            green += pix[2] - pix[1];
                        }
                        pair &= blue > 141 && green > 63;
                    }
                } else {
                    pair = before > low && outer > .066 * reach && outer < .66 * reach &&
                           outer > 1.4 * inner && inner > .016 * reach && inner < .14 * reach &&
                           gap > .028 * reach && gap < .26 * reach && t + 5 <= high &&
                           sample(t + 5)[2] > 142 && sample((start + last) / 2)[2] > 142;
                }
                if (pair) {
                    const int pad = warm ? cvRound(.012 * unit) : std::max(2, reach / 20);
                    const int edge = direction * (before - pad);
                    observed.emplace_back(vertical ? x + edge : x, vertical ? y : y + edge);
                    break;
                }
                before = start;
                last = t;
            }
            dark = ink;
        }
    }
    return observed;
}

template <typename Edges>
void checkPairedFrame(const cv::Mat &image, const Edges &edges, PaperOutline &outline) {
    if (image.type() != CV_8UC3 || std::min(image.rows, image.cols) < 900 || edges.size() != 4 ||
        outline.boundary.size() < 3 || outline.diagnostics.contains("target_paper_on_sheet"))
        return;
    std::array<cv::Vec4f, 4> sides;
    const std::array<std::string, 4> names{"left", "top", "right", "bottom"};
    const auto fit = [&](bool warm) {
        int supported = 0;
        for (int i = 0; i < 4; ++i) {
            const auto found = edges.find(names[i]);
            if (found == edges.end() || found->second.size() < 16)
                return 0;
            const auto &line = found->second;
            auto points = pairedFrameEdge(image, line, i % 2 == 0, i < 2 ? 1 : -1, warm);
            if (points.size() >= .64 * line.size()) {
                ++supported;
            } else {
                if (warm)
                    return 0;
                points.clear();
                for (const auto &p : line)
                    points.emplace_back(p);
            }
            cv::fitLine(points, sides[i], cv::DIST_HUBER, 0., .01, .01);
        }
        return supported;
    };
    int supported = fit(false);
    const bool warm = supported < 3;
    if (warm)
        supported = fit(true);
    if (supported < 3)
        return;
    std::vector<cv::Point2f> panel, previous;
    for (int i = 0; i < 4; ++i) {
        const auto &a = sides[i], &b = sides[(i + 1) % 4];
        cv::Point2f x(a[2], a[3]), y(b[2], b[3]), u(a[0], a[1]), v(b[0], b[1]);
        if (std::abs(u.cross(v)) < .95)
            return;
        const auto corner = x + u * ((y - x).cross(v) / u.cross(v));
        if (corner.x < 0 || corner.y < 0 || corner.x >= image.cols || corner.y >= image.rows)
            return;
        panel.push_back(corner);
    }
    for (const auto &point : outline.boundary)
        previous.emplace_back(point);
    const double area = cv::contourArea(panel), before = cv::contourArea(previous);
    if (area < (warm ? .81 : .91) * before || area > 1.25 * before || area < .34 * image.total())
        return;
    for (const auto &corner : panel)
        if (cv::pointPolygonTest(previous, corner, true) < -.065 * std::min(image.cols, image.rows))
            return;
    outline.boundary.clear();
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 128; ++j) {
            const double t = j / 128.;
            outline.boundary.emplace_back((1. - t) * panel[i] + t * panel[(i + 1) % 4]);
        }
    outline.content_boundary = outline.boundary;
    outline.observed_mask = cv::Mat::zeros(image.size(), CV_8U);
    std::vector<cv::Point> corners(panel.begin(), panel.end());
    cv::fillConvexPoly(outline.observed_mask, corners, 255);
    outline.uncertainty_px = std::min(outline.uncertainty_px, 2.);
    outline.diagnostics["uncertainty_px"] = outline.uncertainty_px;
    outline.diagnostics["paired_frame_sides"] = supported;
}

inline int printedEdgeInset(const cv::Mat &strip, bool frame) {
    const int width = strip.rows / 3;
    if (strip.type() != CV_8UC3 || width < 3 || strip.cols < 256)
        return 0;
    const int margin = frame ? strip.cols / 20 : 0;
    const int length = strip.cols - 2 * margin;
    int foreign = 0;
    std::vector<int> dark(strip.rows);
    for (int y = 0; y < strip.rows; ++y) {
        const auto *row = strip.ptr<cv::Vec3b>(y);
        for (int x = margin; x < strip.cols - margin; ++x) {
            const auto [low, high] = std::minmax({row[x][0], row[x][1], row[x][2]});
            dark[y] += high < 135 && high - low < 70;
            foreign += y < width / 2 && (low < 130 || high - low > 90);
        }
    }
    if (frame) {
        if (dark[width] > .4 * length)
            return 0;
        const int depth = std::max(3, width / 3);
        for (int y = width + 1; y <= 2 * width; ++y) {
            const auto begin = dark.begin() + y;
            if (*std::min_element(begin, begin + depth) >= .88 * length)
                return y - width;
        }
        return 0;
    }
    if (foreign > std::max(1., .00015 * width * length))
        return 0;
    const auto near =
        std::accumulate(dark.begin() + width / 2, dark.begin() + width + width / 2 + 1, 0);
    const auto inside = std::accumulate(dark.begin() + width, dark.begin() + 2 * width, 0);
    return near >= std::max(5., .002 * length) && inside >= std::max(8., .004 * length) ? -width
                                                                                        : 0;
}

inline bool lightPrintOnBlack(const cv::Mat &gray) {
    if (gray.type() != CV_8UC1 || std::min(gray.rows, gray.cols) < 200)
        return false;
    const int step = std::max(1, std::min(gray.rows, gray.cols) / 128);
    int total = 0, dark = 0, bright = 0;
    for (int y = step / 2; y < gray.rows; y += step) {
        const auto *line = gray.ptr<uchar>(y);
        for (int x = step / 2; x < gray.cols; x += step) {
            ++total;
            dark += line[x] < 8;
            bright += line[x] > 220;
        }
    }
    if (dark < .77 * total || bright < 6)
        return false;
    cv::Mat sample;
    const double scale = std::min(1., 640. / std::max(gray.rows, gray.cols));
    cv::resize(gray, sample, {}, scale, scale, cv::INTER_AREA);
    const int h = sample.rows, w = sample.cols;
    const int edge = std::min(w, h) / 17;
    if (edge < 2 || cv::mean(sample.rowRange(0, edge))[0] > 50. ||
        cv::mean(sample.rowRange(h - edge, h))[0] > 50. ||
        cv::mean(sample.colRange(0, edge))[0] > 50. ||
        cv::mean(sample.colRange(w - edge, w))[0] > 50.)
        return false;
    cv::Mat solid;
    const int width = 1 + 2 * cvRound(.026 * std::min(w, h));
    cv::erode(sample, solid, cv::Mat::ones(width, width, CV_8U));
    return cv::countNonZero(solid > 140) < .0005 * sample.total();
}

inline void checkPlatenOutline(const cv::Mat &image, PaperOutline &outline, cv::Rect frame = {}) {
    if (image.type() != CV_8UC3 || image.cols < 600 || image.rows < image.cols ||
        image.rows > 2 * image.cols || outline.diagnostics.contains("target_paper_on_sheet"))
        return;
    const double scale = std::min(1., 720. / image.cols);
    cv::Mat sample, color;
    cv::resize(image, sample, {}, scale, scale, cv::INTER_AREA);
    const int w = sample.cols, h = sample.rows;
    cv::GaussianBlur(sample, color, {7, 7}, 1.6);
    cv::Mat mask(h, w, CV_8U);
    std::vector<int> rows(h), cols(w);
    for (int y = 0; y < h; ++y) {
        const auto *pixels = color.ptr<cv::Vec3b>(y);
        auto *line = mask.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) {
            const auto p = pixels[x];
            const auto [lo, hi] = std::minmax({p[0], p[1], p[2]});
            const bool book = hi > 125 || (hi > 62 && hi - lo > 36);
            line[x] = book ? 255 : 0;
            rows[y] += book;
            cols[x] += book;
        }
    }
    const auto band = [](const std::vector<int> &counts, double threshold) {
        const auto hit = [&](int count) { return count > threshold; };
        const int a = std::find_if(counts.begin(), counts.end(), hit) - counts.begin();
        const int b = counts.rend() - std::find_if(counts.rbegin(), counts.rend(), hit);
        return std::pair{a, b};
    };
    const auto [t, b] = band(rows, .52 * w);
    const auto [l, r] = band(cols, .45 * h);
    if (t < .05 * h || h - b < .04 * h || std::max(l, w - r) < .065 * w || b - t < .54 * h ||
        r - l < .58 * w)
        return;
    const cv::Rect sheet(l, t, r - l, b - t);
    if (cv::countNonZero(mask(sheet)) < .70 * sheet.area())
        return;
    cv::Mat gray, smooth, texture;
    cv::cvtColor(sample, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, smooth, {9, 9}, 2.);
    cv::absdiff(gray, smooth, texture);
    const auto platen = [&](cv::Rect part) {
        return cv::countNonZero(gray(part) > 110) < .15 * part.area() &&
               cv::countNonZero(texture(part) > 5) > .21 * part.area();
    };
    if (!platen({0, 0, w, t - 8}) || !platen({0, b + 8, w, h - b - 8}) ||
        !platen(l > w - r ? cv::Rect(0, t, l - 8, b - t) : cv::Rect(r + 8, t, w - r - 8, b - t)))
        return;
    std::vector<cv::Point2f> previous;
    for (const auto &p : outline.boundary)
        previous.emplace_back(p.x * scale, p.y * scale);
    const auto before = cv::boundingRect(previous);
    const bool strip = before.height > .55 * sheet.height && before.width < .25 * sheet.width;
    const bool inside =
        !frame.empty() &&
        sheet.contains(cv::Point(cvRound(frame.x * scale), cvRound(frame.y * scale))) &&
        sheet.contains(cv::Point(cvRound(frame.br().x * scale), cvRound(frame.br().y * scale)));
    if (strip || inside) {
        const int seam = platenBinding(gray, l > w - r, t, b);
        const double margin = .01 * w;
        double left = l + margin, right = r - margin;
        if (seam > 0 && seam < .25 * w)
            left = std::max(left, seam + margin);
        if (seam > .75 * w && seam < w)
            right = std::min(right, seam - margin);
        left /= scale;
        right /= scale;
        if (inside) {
            left = std::min(left, frame.x - .004 * image.cols);
            right = std::max(right, frame.br().x + .004 * image.cols);
        }
        const double top = (t + margin) / scale, bottom = (b - margin) / scale;
        if ((!inside || (top < frame.y && bottom > frame.br().y)) && left > 0. &&
            right < image.cols && right - left > .5 * image.cols) {
            outline.boundary = perimeter({left, top, right, bottom}, 128);
            outline.content_boundary = outline.boundary;
            outline.observed_mask = cv::Mat::zeros(image.size(), CV_8U);
            cv::rectangle(outline.observed_mask, cv::Point(cvRound(left), cvRound(top)),
                          cv::Point(cvRound(right), cvRound(bottom)), 255, cv::FILLED);
            outline.confidence = .91;
            outline.uncertainty_px = 2.;
            outline.diagnostics[strip ? "platen_strip" : "projecting_frame"] = true;
            outline.diagnostics["frame_filled"] = false;
            outline.diagnostics["confidence"] = outline.confidence;
            outline.diagnostics["uncertainty_px"] = outline.uncertainty_px;
            return;
        }
    }
    const auto common = (before & sheet).area();
    if (common > .86 * before.area()) {
        if (common > .89 * sheet.area())
            outline.diagnostics["confirmed_on_platen"] = true;
        return;
    }
    std::vector<std::vector<cv::Point>> contours;
    const auto window = (sheet + cv::Size(16, 16) - cv::Point(8, 8)) & cv::Rect(0, 0, w, h);
    cv::findContours(mask(window), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE,
                     window.tl());
    for (const auto &contour : contours) {
        if (cv::contourArea(contour) < .80 * sheet.area())
            continue;
        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);
        outline.boundary.clear();
        for (const auto &p : hull)
            outline.boundary.emplace_back((p.x + .5) / scale - .5, (p.y + .5) / scale - .5);
        outline.content_boundary = outline.boundary;
        outline.observed_mask = cv::Mat::zeros(image.size(), CV_8U);
        for (auto &p : hull)
            p = cv::Point2d((p.x + .5) / scale - .5, (p.y + .5) / scale - .5);
        cv::fillConvexPoly(outline.observed_mask, hull, 255);
        outline.confidence = .91;
        outline.uncertainty_px = 2. / scale;
        if (!outline.diagnostics.contains("method"))
            outline.diagnostics["method"] = "paper on a textured scan bed";
        outline.diagnostics["textured_platen"] = {l / scale, t / scale, r / scale, b / scale};
        outline.diagnostics["frame_filled"] = false;
        outline.diagnostics["confidence"] = outline.confidence;
        outline.diagnostics["uncertainty_px"] = outline.uncertainty_px;
        return;
    }
}

inline void recoverPlatenPage(const cv::Mat &gray, const cv::Mat &blocked, cv::Mat &page,
                              nlohmann::json &support) {
    if (std::min(gray.rows, gray.cols) < 600 || support.value("status", "") != "measured")
        return;
    const int top = platenEdge(gray, true, false, 0, gray.cols);
    if (top < 0) {
        trimOppositeBands(gray, page, support);
        return;
    }
    const int bottom = platenEdge(gray, true, true, 0, gray.cols);
    const int end = bottom > 0 ? bottom : gray.rows;
    int left = platenEdge(gray, false, false, top, end);
    int right = platenEdge(gray, false, true, top, end);
    if (left < 0 && right < 0) {
        trimOppositeBands(gray, page, support);
        return;
    }
    const auto found = cv::boundingRect(page);
    const auto dark = [&](cv::Rect strip) {
        return cv::countNonZero(gray(strip) > 110) < .10 * strip.area();
    };
    const int dx = std::max(1, gray.cols / 90);
    const int dy = std::max(1, gray.rows / 90);
    cv::Rect within({}, gray.size());
    if (top - found.y > .045 * gray.rows && dark({0, 0, gray.cols, top - dy})) {
        within.y = top - dy / 4;
        within.height -= within.y;
    }
    if (bottom > 0 && found.br().y - bottom > .045 * gray.rows &&
        dark({0, bottom + dy, gray.cols, gray.rows - bottom - dy}))
        within.height = bottom + dy / 4 - within.y;
    const auto sideLimit = [&](bool reverse, int edge) {
        if (edge <= 0)
            return -1;
        const int width = reverse ? gray.cols - edge : edge;
        if (width <= dx || !dark({reverse ? edge + dx : 0, 0, width - dx, gray.rows}))
            return -1;
        const int inside = backingEdge(gray, reverse, edge, top, end);
        const int extra = reverse ? found.br().x - inside : inside - found.x;
        return extra > .045 * gray.cols ? inside : -1;
    };
    int a = sideLimit(false, left), b = sideLimit(true, right);
    const int reserve = std::max(2, gray.cols / 280);
    if (a > left && right < 0 && left > 0) {
        const int seam = platenBinding(gray, true, top, end);
        if (seam > a + .5 * gray.cols && found.br().x > seam + .025 * gray.cols)
            b = seam;
    }
    if (b > 0 && b < right && left < 0) {
        const int seam = platenBinding(gray, false, top, end);
        if (seam > 0 && b > seam + .5 * gray.cols && found.x < seam - .025 * gray.cols)
            a = seam;
    }
    if (a > 0) {
        within.x = a - (left > 0 ? dx / 4 : reserve);
        within.width -= within.x;
    }
    if (b > 0)
        within.width = b + (right > 0 ? dx / 4 : reserve) - within.x;
    if (within.size() != gray.size() && (found & within).area() > .4 * found.area()) {
        page.rowRange(0, within.y).setTo(0);
        page.rowRange(within.br().y, gray.rows).setTo(0);
        page.colRange(0, within.x).setTo(0);
        page.colRange(within.br().x, gray.cols).setTo(0);
        support["platen_limits"] = {within.x, within.y, within.br().x, within.br().y};
        return;
    }
    if (bottom < 0)
        return;
    const bool bound_left = left < 0;
    const bool bound_right = right < 0;
    if (bound_left)
        left = platenBinding(gray, false, top, bottom);
    else if (bound_right)
        right = platenBinding(gray, true, top, bottom);
    if (left < 0 || right - left < .60 * gray.cols)
        return;
    const cv::Rect sheet(left, top, right - left, bottom - top);
    const auto common = sheet & found;
    if (common.area() < .28 * sheet.area())
        return;
    const bool facing = (bound_left && found.x < .02 * gray.cols && left > .075 * gray.cols) ||
                        (bound_right && found.br().x > .98 * gray.cols && right < .925 * gray.cols);
    if (facing && common.area() > .96 * sheet.area()) {
        if (bound_left)
            page.colRange(0, left - reserve).setTo(0);
        else
            page.colRange(right + reserve, gray.cols).setTo(0);
    } else {
        if (common.area() < .9 * found.area())
            return;
        if (common.area() > .88 * sheet.area()) {
            const int band = sheet.width / 12;
            int missing = 0;
            for (int y = top; y < bottom; ++y) {
                const auto *row = page.ptr<uchar>(y);
                missing += !row[left + band] || !row[right - band];
            }
            if (missing < .13 * sheet.height)
                return;
        }
        const auto middle = cv::Rect(left + sheet.width / 4, top, sheet.width / 2, sheet.height);
        if (cv::countNonZero(blocked(middle)) ||
            (!bound_left && !bound_right && cv::countNonZero(blocked(sheet))))
            return;
        page(sheet).setTo(255);
    }
    support["platen"] = {left, top, right, bottom};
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
