#include "layer_stamps.hpp"
#include "connected_components.hpp"
#include "gpu_analysis.hpp"
#include "parallel.hpp"
#include "statistics.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numeric>
#include <tuple>

namespace dewarper::detail {
namespace {
std::string colourName(double hue) {
    static const std::array<std::pair<double, const char *>, 9> names{{{20, "red"},
                                                                       {45, "orange"},
                                                                       {70, "yellow"},
                                                                       {170, "green"},
                                                                       {200, "cyan"},
                                                                       {255, "blue"},
                                                                       {290, "violet"},
                                                                       {335, "purple"},
                                                                       {361, "red"}}};
    for (const auto &[limit, name] : names)
        if (hue < limit)
            return name;
    return "red";
}

double hueOf(const cv::Vec3b &bgr) {
    cv::Mat pixel(1, 1, CV_8UC3, cv::Scalar(bgr[0], bgr[1], bgr[2])), hsv;
    cv::cvtColor(pixel, hsv, cv::COLOR_BGR2HSV_FULL);
    return hsv.at<cv::Vec3b>(0, 0)[0] * 360. / 256.;
}

struct Region {
    cv::Rect box;
    cv::Mat own;
    double spread = 0, peak = 0, sharp = 0, vivid = 0, largest = 0, solid = 0, stroke = 0;
    int ink = 0, longest = 0, lined = 0;
    bool frame = false;
};

struct Glyph {
    cv::Point2d centre;
    std::vector<cv::Point> hull;
    int size = 0;
};

std::pair<double, double> span(const Glyph &glyph, cv::Point2d direction) {
    double low = INFINITY, high = -INFINITY;
    for (const auto &point : glyph.hull) {
        const double along = point.x * direction.x + point.y * direction.y;
        low = std::min(low, along);
        high = std::max(high, along + 1);
    }
    return {low, high};
}

std::pair<int, int> textLines(const cv::Mat &labels, const cv::Mat &stats, const cv::Mat &centroids,
                              int count, double smallest, double least) {
    std::vector<Glyph> glyphs;
    for (int label = 1; label < count; ++label) {
        const cv::Rect box = componentBox(stats, label);
        if (std::max(box.width, box.height) < smallest)
            continue;
        std::vector<cv::Point> points;
        cv::findNonZero(labels(box) == label, points);
        for (auto &point : points)
            point += box.tl();
        Glyph glyph{{centroids.at<double>(label, 0), centroids.at<double>(label, 1)},
                    {},
                    std::max(box.width, box.height)};
        cv::convexHull(points, glyph.hull);
        glyphs.push_back(std::move(glyph));
    }
    const int n = static_cast<int>(glyphs.size());
    std::vector<std::vector<std::pair<int, cv::Point2d>>> links(n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const cv::Point2d step = glyphs[j].centre - glyphs[i].centre;
            const double distance = cv::norm(step);
            if (i == j || !distance || distance >= 3 * std::max(glyphs[i].size, glyphs[j].size))
                continue;
            const cv::Point2d along = step / distance, across(-along.y, along.x);
            const auto [a0, a1] = span(glyphs[i], across);
            const auto [b0, b1] = span(glyphs[j], across);
            const double low = std::min(a1 - a0, b1 - b0), high = std::max(a1 - a0, b1 - b0);
            const double gap = span(glyphs[j], along).first - span(glyphs[i], along).second;
            if (low >= least && high <= 1.35 * low &&
                std::min(a1, b1) - std::max(a0, b0) >= .7 * high && gap <= .8 * high &&
                gap >= -.2 * high)
                links[i].emplace_back(j, along);
        }
    std::vector<int> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](int x) {
        while (parent[x] != x)
            x = parent[x] = parent[parent[x]];
        return x;
    };
    std::vector<bool> chained(n);
    for (int i = 0; i < n; ++i)
        for (std::size_t a = 0; a < links[i].size(); ++a)
            for (std::size_t b = a + 1; b < links[i].size(); ++b)
                if (links[i][a].second.dot(links[i][b].second) < -.9)
                    for (const int j : {links[i][a].first, links[i][b].first}) {
                        chained[i] = chained[j] = true;
                        parent[root(i)] = root(j);
                    }
    std::vector<int> members(n);
    int lined = 0;
    for (int i = 0; i < n; ++i)
        if (chained[i]) {
            ++members[root(i)];
            ++lined;
        }
    return {n ? *std::max_element(members.begin(), members.end()) : 0, lined};
}

bool framed(const cv::Mat &piece, int pixels, cv::Size box, double pen) {
    const cv::Rect bounds = cv::boundingRect(piece);
    if (bounds.width < .8 * box.width || bounds.height < .8 * box.height ||
        std::min(box.width, box.height) < 12 * pen)
        return false;
    constexpr int kSectors = 36;
    std::array<bool, kSectors> square_seen{}, round_seen{};
    int square = 0, round = 0;
    for (int y = 0; y < piece.rows; ++y)
        for (int x = 0; x < piece.cols; ++x)
            if (piece.at<std::uint8_t>(y, x)) {
                const double dx = (x - (box.width - 1) / 2.) / (box.width / 2.),
                             dy = (y - (box.height - 1) / 2.) / (box.height / 2.);
                const int sector =
                    static_cast<int>((std::atan2(dy, dx) + CV_PI) / (2 * CV_PI) * kSectors) %
                    kSectors;
                if (std::max(std::abs(dx), std::abs(dy)) >= .76) {
                    ++square;
                    square_seen[sector] = true;
                }
                if (const double radius = std::hypot(dx, dy); radius >= .7 && radius <= 1.08) {
                    ++round;
                    round_seen[sector] = true;
                }
            }
    const auto around = [](const std::array<bool, kSectors> &seen) {
        return std::count(seen.begin(), seen.end(), true) >= kSectors * 5 / 6;
    };
    return (square >= .35 * pixels && around(square_seen)) ||
           (round >= .35 * pixels && around(round_seen));
}

Region measureRegion(const cv::Mat &own, const cv::Rect &box, const StampEvidence &evidence,
                     const cv::Mat &angle, const cv::Mat &strength) {
    Region region;
    region.box = box;
    region.own = own;
    region.ink = cv::countNonZero(region.own);
    std::vector<double> peaks, strengths;
    std::complex<double> direction;
    for (int y = 0; y < box.height; ++y)
        for (int x = 0; x < box.width; ++x)
            if (region.own.at<std::uint8_t>(y, x)) {
                const cv::Point p = box.tl() + cv::Point(x, y);
                peaks.push_back(evidence.darkness.at<float>(p));
                strengths.push_back(strength.at<float>(p));
                direction += std::polar(1., double(angle.at<float>(p)));
            }
    direction /= std::max(1, region.ink);
    region.spread = std::sqrt(-2 * std::log(std::max(std::abs(direction), 1e-6)));
    region.peak = clampedRankQuantileOrNaN(peaks, .9);
    region.vivid = clampedRankQuantileOrNaN(strengths, .5);
    cv::Mat around;
    detail::dilate(region.own, around, cv::Mat::ones(3, 3, CV_8U));
    std::vector<double> edges;
    for (int y = 0; y < box.height; ++y)
        for (int x = 0; x < box.width; ++x)
            if (around.at<std::uint8_t>(y, x))
                edges.push_back(evidence.edge.at<float>(box.tl() + cv::Point(x, y)));
    region.sharp = clampedRankQuantileOrNaN(edges, .9) / std::max(region.peak, .1);
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(region.own, labels, stats, centroids, 8);
    const double long_side = std::max(evidence.darkness.cols, evidence.darkness.rows);
    int biggest = 0;
    for (int label = 1; label < count; ++label)
        if (!biggest ||
            stats.at<int>(label, cv::CC_STAT_AREA) > stats.at<int>(biggest, cv::CC_STAT_AREA))
            biggest = label;
    std::tie(region.longest, region.lined) =
        textLines(labels, stats, centroids, count, std::max(4., long_side / 700),
                  std::max(long_side / 500, 2.5 * evidence.pen));
    if (biggest) {
        const int pixels = stats.at<int>(biggest, cv::CC_STAT_AREA);
        region.largest = double(pixels) / region.ink;
        region.frame = framed(region.own, region.ink, box.size(), evidence.pen);
    }
    {
        cv::Mat depth, widest;
        cv::distanceTransform(region.own, depth, cv::DIST_L2, 5);
        cv::dilate(depth, widest, cv::Mat::ones(3, 3, CV_8U));
        std::vector<double> widths;
        for (int y = 0; y < box.height; ++y)
            for (int x = 0; x < box.width; ++x)
                if (const float d = depth.at<float>(y, x); d > 0 && d >= widest.at<float>(y, x))
                    widths.push_back(2 * d);
        region.stroke = clampedRankQuantileOrNaN(widths, .5);
    }
    std::vector<cv::Point> points;
    cv::findNonZero(region.own, points);
    std::vector<cv::Point> hull;
    cv::convexHull(points, hull);
    region.solid = region.ink / std::max(1., cv::contourArea(hull));
    return region;
}
} // namespace

std::vector<FoundStamp> findStamps(const StampEvidence &evidence) {
    const cv::Size size = evidence.darkness.size();
    const double long_side = std::max(size.width, size.height), pen = evidence.pen;
    const double resolution = long_side / 3000.;
    cv::Mat tinted(size, CV_8U), angle(size, CV_32F), strength(size, CV_32F);
    parallelChunks(size.height, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *m = evidence.marks.ptr<std::uint8_t>(y);
            const auto *cd = evidence.colour_darkness.ptr<float>(y),
                       *hb = evidence.hue_blue.ptr<float>(y),
                       *hg = evidence.hue_green.ptr<float>(y);
            auto *t = tinted.ptr<std::uint8_t>(y);
            auto *a = angle.ptr<float>(y), *s = strength.ptr<float>(y);
            for (int x = 0; x < size.width; ++x) {
                const double blue = hb[x] - evidence.print_blue,
                             green = hg[x] - evidence.print_green;
                const double offset = std::hypot(blue, green);
                a[x] = static_cast<float>(std::atan2(green, blue));
                s[x] = static_cast<float>(offset * cd[x]);
                t[x] = m[x] && cd[x] >= .12f && offset > evidence.colour_limit && s[x] >= .03f ? 255
                                                                                               : 0;
            }
        }
    });
    {
        cv::Mat labels, stats, centroids;
        const int count = detail::connectedComponentsWithStats(tinted, labels, stats, centroids, 8);
        const double least = std::max(12. * resolution * resolution, pen * pen / 2);
        parallelChunks(size.height, 64, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *lp = labels.ptr<int>(y);
                auto *tp = tinted.ptr<std::uint8_t>(y);
                for (int x = 0; x < size.width; ++x)
                    if (const int label = lp[x];
                        label && label < count && stats.at<int>(label, cv::CC_STAT_AREA) < least)
                        tp[x] = 0;
            }
        });
    }
    std::array<std::uint8_t, 6> active_sectors{};
    cv::Mat sector_bits = cv::Mat::zeros(size, CV_8U);
    constexpr int kChunk = 64;
    const int chunks = (size.height + kChunk - 1) / kChunk;
    std::vector<std::uint8_t> chunk_active(chunks, 0);
    std::array<double, 6> centres{};
    for (int sector = 0; sector < 6; ++sector)
        centres[sector] = sector * CV_PI / 3 - CV_PI;
    parallelTasks(chunks, [&](int idx) {
        const int begin = idx * kChunk, end = std::min(size.height, begin + kChunk);
        std::uint8_t mask_seen = 0;
        for (int y = begin; y < end; ++y) {
            const auto *t = tinted.ptr<std::uint8_t>(y);
            const auto *a = angle.ptr<float>(y);
            auto *sb = sector_bits.ptr<std::uint8_t>(y);
            for (int x = 0; x < size.width; ++x) {
                if (!t[x])
                    continue;
                std::uint8_t bits = 0;
                const double ang = a[x];
                for (int sector = 0; sector < 6; ++sector)
                    if (std::abs(std::remainder(ang - centres[sector], 2 * CV_PI)) <= .9)
                        bits |= static_cast<std::uint8_t>(1u << sector);
                sb[x] = bits;
                mask_seen |= bits;
            }
        }
        chunk_active[idx] = mask_seen;
    });
    std::uint8_t any_sector = 0;
    for (std::uint8_t m : chunk_active)
        any_sector |= m;
    if (!any_sector)
        return {};
    std::vector<int> non_empty;
    for (int sector = 0; sector < 6; ++sector)
        if (any_sector & (1u << sector)) {
            active_sectors[sector] = 1;
            non_empty.push_back(sector);
        }
    const int reach = static_cast<int>(std::lround(std::fmax(8., std::fmin(9 * pen, long_side))));
    const cv::Mat join =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * reach + 1, 2 * reach + 1});
    std::vector<FoundStamp> found;
    cv::Mat own(size, CV_8U), closed, labels, stats, centroids;
    for (const int sector : non_empty) {
        const std::uint8_t bit = static_cast<std::uint8_t>(1u << sector);
        parallelChunks(size.height, 64, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *sb = sector_bits.ptr<std::uint8_t>(y);
                auto *o = own.ptr<std::uint8_t>(y);
                for (int x = 0; x < size.width; ++x)
                    o[x] = (sb[x] & bit) ? 255 : 0;
            }
        });
        detail::morphologyEx(own, closed, cv::MORPH_CLOSE, join);
        const int count = detail::connectedComponentsWithStats(closed, labels, stats, centroids, 8);
        auto &local = found;
        for (int label = 1; label < count; ++label) {
            const cv::Rect box = componentBox(stats, label);
            if (std::max(box.width, box.height) < 12 * pen ||
                std::max(box.width, box.height) > long_side / 1.2 || box.x == 0 || box.y == 0 ||
                box.br().x >= size.width || box.br().y >= size.height)
                continue;
            const cv::Mat mine = (labels(box) == label) & own(box);
            const int ink = cv::countNonZero(mine);
            if (ink < std::max(140. * resolution * resolution, .02 * box.area()) ||
                ink > .6 * box.area())
                continue;
            const Region region = measureRegion(mine, box, evidence, angle, strength);
            const bool lettered =
                region.lined <= 100 &&
                ((region.longest >= 7 && region.lined >= std::max(10, region.longest + 3)) ||
                 (region.frame && region.lined >= 6));
            const bool emblem = region.solid >= .4 && box.width >= .6 * box.height &&
                                box.width <= 1.7 * box.height && region.largest <= .6 &&
                                std::min(box.width, box.height) >= 40 * pen;
            cv::Mat core = region.own.clone();
            {
                std::vector<double> levels;
                for (int y = 0; y < box.height; ++y)
                    for (int x = 0; x < box.width; ++x)
                        if (region.own.at<std::uint8_t>(y, x))
                            levels.push_back(
                                evidence.darkness.at<float>(box.tl() + cv::Point(x, y)));
                const double cut = clampedRankQuantileOrNaN(levels, .6);
                for (int y = 0; y < box.height; ++y)
                    for (int x = 0; x < box.width; ++x)
                        if (evidence.darkness.at<float>(box.tl() + cv::Point(x, y)) < cut)
                            core.at<std::uint8_t>(y, x) = 0;
            }
            std::array<std::vector<double>, 3> channels, paper;
            for (int y = 0; y < box.height; ++y)
                for (int x = 0; x < box.width; ++x) {
                    const cv::Point p = box.tl() + cv::Point(x, y);
                    const auto &pixel = evidence.bgr.at<cv::Vec3b>(p);
                    for (int c = 0; c < 3; ++c)
                        if (core.at<std::uint8_t>(y, x))
                            channels[c].push_back(pixel[c]);
                        else if (!evidence.marks.at<std::uint8_t>(p))
                            paper[c].push_back(pixel[c]);
                }
            cv::Vec3b colour, seen;
            for (int c = 0; c < 3; ++c) {
                const double level = clampedRankQuantileOrNaN(channels[c], .5),
                             blank =
                                 paper[c].empty() ? 255 : clampedRankQuantileOrNaN(paper[c], .5);
                colour[c] = cv::saturate_cast<std::uint8_t>(level);
                seen[c] = cv::saturate_cast<std::uint8_t>(255 * level / std::max(blank, 1.));
            }
            const double hue = hueOf(colour);
            const bool stamp = !(hue >= 15 && hue < 75) && region.spread <= .65 &&
                               region.sharp >= .6 * evidence.crisp && (lettered || emblem) &&
                               region.peak >= .25 && region.vivid >= .09 && region.vivid <= .6 &&
                               region.stroke <= 2.5 * evidence.pen;
            FoundStamp entry;
            entry.box = box;
            entry.colour = colour;
            entry.hue = hueOf(seen);
            entry.name = colourName(entry.hue);
            entry.ink = ink;
            entry.mask = region.own;
            entry.stamp = stamp;
            entry.confidence =
                std::clamp(std::min({(.65 - region.spread) / .3, region.sharp / evidence.crisp - .6,
                                     (region.vivid - .09) / .1, (region.peak - .25) / .2}),
                           0., 1.);
            std::vector<cv::Point> points;
            cv::findNonZero(mine, points);
            for (auto &point : points)
                point += box.tl();
            cv::convexHull(points, entry.outline);
            local.push_back(std::move(entry));
        }
    }
    std::sort(found.begin(), found.end(), [](const auto &a, const auto &b) {
        return a.stamp != b.stamp ? a.stamp : a.ink > b.ink;
    });
    std::vector<FoundStamp> kept;
    for (auto &entry : found) {
        const bool covered = std::any_of(kept.begin(), kept.end(), [&](const FoundStamp &other) {
            const cv::Rect overlap = entry.box & other.box;
            return overlap.width > .5 * entry.box.width && overlap.height > .5 * entry.box.height;
        });
        if (!covered && entry.stamp)
            kept.push_back(std::move(entry));
    }
    return kept;
}
} // namespace dewarper::detail
