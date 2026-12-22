#include "crop_arbiter.hpp"
#include "gpu_analysis.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>

namespace dewarper::detail {
namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double median(std::vector<double> values) {
    if (values.empty())
        return kNaN;
    auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}
double quantile(std::vector<double> values, double q) {
    if (values.empty())
        return kNaN;
    auto at = values.begin() +
              static_cast<std::ptrdiff_t>(std::clamp(q, 0., 1.) * double(values.size() - 1));
    std::nth_element(values.begin(), at, values.end());
    return *at;
}

struct Box {
    double x0 = 0., y0 = 0., x1 = 0., y1 = 0.;
    double edge(CropSide side) const {
        switch (side) {
        case CropSide::Left:
            return x0;
        case CropSide::Top:
            return y0;
        case CropSide::Right:
            return x1;
        case CropSide::Bottom:
            return y1;
        }
        return 0.;
    }
    void set(CropSide side, double at) {
        switch (side) {
        case CropSide::Left:
            x0 = at;
            break;
        case CropSide::Top:
            y0 = at;
            break;
        case CropSide::Right:
            x1 = at;
            break;
        case CropSide::Bottom:
            y1 = at;
            break;
        }
    }
    double size(CropSide side) const { return horizontalSide(side) ? y1 - y0 : x1 - x0; }
    int first(CropSide side) const {
        const double a = horizontalSide(side) ? x0 : y0, b = horizontalSide(side) ? x1 : y1;
        return int(std::ceil(a + .1 * (b - a)));
    }
    int last(CropSide side) const {
        const double a = horizontalSide(side) ? x0 : y0, b = horizontalSide(side) ? x1 : y1;
        return int(std::floor(a + .9 * (b - a)));
    }
};
int inward(CropSide side) { return lowSide(side) ? 1 : -1; }

Box boxOnGrid(const FlatGrid &grid, const cv::Rect2d &flat) {
    const auto low = grid.pixel(flat.tl()), high = grid.pixel(flat.br());
    return {low.x, low.y, high.x + 1., high.y + 1.};
}
cv::Rect rectOnGrid(const FlatGrid &grid, const cv::Rect2d &flat) {
    const auto low = grid.pixel(flat.tl()), high = grid.pixel(flat.br());
    return cv::Rect(cv::Point(cvFloor(low.x), cvFloor(low.y)),
                    cv::Point(cvCeil(high.x) + 1, cvCeil(high.y) + 1)) &
           cv::Rect(cv::Point(), grid.size);
}

double edgeOf(const std::vector<float> &profile, const Box &box, CropSide side,
              bool outer = false) {
    std::vector<double> values;
    const int first = box.first(side), last = box.last(side);
    for (int t = first; t < last; ++t)
        if (t >= 0 && t < int(profile.size()) && !std::isnan(profile[static_cast<std::size_t>(t)]))
            values.push_back(profile[static_cast<std::size_t>(t)]);
    if (last <= first || values.size() < .5 * (last - first))
        return kNaN;
    if (outer)
        return quantile(values, lowSide(side) ? .1 : .9);
    return median(values);
}

bool cutRows(const cv::Mat &ink, const cv::Mat &sheet, const Box &box, CropSide side) {
    const int edge = cvRound(box.edge(side));
    const int reach = std::max(6, cvRound(.045 * (box.y1 - box.y0)));
    if (edge < reach || edge + reach > ink.cols)
        return false;
    int count = 0, start = -1, last = -1;
    const int top = std::max(0, box.first(side));
    const int bottom = std::min(ink.rows, box.last(side));
    for (int y = top; y <= bottom; ++y) {
        bool row = false;
        if (y < bottom && sheet.at<uchar>(y, edge)) {
            const auto line = ink.row(y);
            row = cv::countNonZero(line.colRange(edge - reach, edge)) > .06 * reach &&
                  cv::countNonZero(line.colRange(edge, edge + reach)) > .06 * reach;
        }
        if (row) {
            if (start < 0)
                start = y;
            last = y;
        } else if (start >= 0 && (y == bottom || y - last > .05 * reach)) {
            if (last - start + 1 >= .04 * reach && last - start < .7 * reach)
                ++count;
            start = -1;
        }
    }
    return count >= 3;
}

std::vector<cv::Point2d> marksIn(const std::vector<cv::Point2d> &marks, const Box &box,
                                 CropSide side, double to) {
    std::vector<cv::Point2d> in;
    for (const auto &mark : marks) {
        const double along = horizontalSide(side) ? mark.x : mark.y;
        const double from_along = horizontalSide(side) ? box.x0 : box.y0,
                     to_along = horizontalSide(side) ? box.x1 : box.y1;
        if (along < from_along - 1 || along > to_along + 1)
            continue;
        const double at = horizontalSide(side) ? mark.y : mark.x;
        const double from = box.edge(side);
        if (lowSide(side) ? at >= from - 1 && at < to : at <= from + 1 && at > to)
            in.push_back(mark);
    }
    return in;
}
double stopAtMarks(const std::vector<cv::Point2d> &marks, const Box &box, CropSide side,
                   double to) {
    double stop = to;
    for (const auto &mark : marksIn(marks, box, side, to)) {
        const double at = horizontalSide(side) ? mark.y : mark.x;
        stop = lowSide(side) ? std::min(stop, std::floor(at)) : std::max(stop, std::ceil(at) + 1.);
    }
    return stop;
}

bool repeatedBorder(const cv::Mat &image, const Box &box, const Box &cover) {
    const double width = box.x1 - box.x0, height = box.y1 - box.y0;
    const double left = box.x0 - cover.x0, right = cover.x1 - box.x1;
    if (!(left > .1 * width && right > .1 * width && left + right < .7 * width &&
          std::abs(left - right) < .08 * width && cover.y0 <= box.y0 + .025 * height &&
          cover.y1 >= box.y1 - .025 * height && cover.y1 - cover.y0 < 1.3 * height))
        return false;
    const int top = cvCeil(box.y0 + .15 * height), bottom = cvFloor(box.y1 - .04 * height);
    const auto stripes = [&](int first, int last) {
        if (last - first < 36 || bottom - top < 96 || first < 0 || last > image.cols || top < 0 ||
            bottom > image.rows)
            return cv::Mat();
        cv::Mat strip;
        cv::resize(image(cv::Range(top, bottom), cv::Range(first, last)), strip, {24, 48}, 0., 0.,
                   cv::INTER_AREA);
        cv::cvtColor(strip, strip, cv::COLOR_BGR2GRAY);
        return strip;
    };
    const auto a = stripes(cvCeil(cover.x0), cvFloor(box.x0));
    const auto b = stripes(cvCeil(box.x1), cvFloor(cover.x1));
    if (a.empty() || b.empty())
        return false;
    int paired = 0;
    for (int y = 0; y < a.rows; ++y) {
        const auto gap = [y](const cv::Mat &strip, int x) {
            const auto *row = strip.ptr<uchar>(y);
            return row[x] > 24 + std::max(row[x - 5], row[x + 5]);
        };
        for (int x = 5; x < a.cols - 5; ++x) {
            const int j = b.cols - 1 - x;
            if (gap(a, x) &&
                (gap(b, j) || (j > 5 && gap(b, j - 1)) || (j + 5 < b.cols - 1 && gap(b, j + 1)))) {
                ++paired;
                break;
            }
        }
    }
    return paired >= 16;
}

bool ownInkBeyond(const cv::Mat &ink, const cv::Mat &beyond, const cv::Rect &area, int reach,
                  double speck) {
    const cv::Rect within = area & cv::Rect(cv::Point(), ink.size());
    if (within.area() <= 0)
        return false;
    const cv::Mat there = ink(within) & beyond(within);
    cv::Mat near_page;
    detail::dilate(ink(within) & ~beyond(within), near_page,
                   cv::getStructuringElement(cv::MORPH_RECT, {2 * reach + 1, 2 * reach + 1}));
    cv::Mat labels, stats, centres;
    const int count = cv::connectedComponentsWithStats(there, labels, stats, centres, 8);
    int own = 0;
    for (int i = 1; i < count; ++i) {
        if (stats.at<int>(i, cv::CC_STAT_AREA) < speck)
            continue;
        const cv::Rect mark(stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                            stats.at<int>(i, cv::CC_STAT_WIDTH),
                            stats.at<int>(i, cv::CC_STAT_HEIGHT));
        if (cv::countNonZero(near_page(mark) & (labels(mark) == i)) == 0)
            return false;
        ++own;
    }
    return own > 0;
}

double ownLabelsReach(const cv::Mat &marks, const std::vector<cv::Rect> &staves, const Box &box,
                      int gap) {
    if (staves.size() < 2 || marks.empty())
        return kNaN;
    const double width = box.x1 - box.x0;
    int start = std::numeric_limits<int>::max();
    std::vector<double> heights;
    for (const auto &staff : staves) {
        start = std::min(start, staff.x);
        heights.push_back(staff.height);
    }
    const double staff_height = median(heights);
    const int x0 = std::max(int(std::floor(box.x0)), start - int(std::ceil(width / 6.)));
    const cv::Rect area = cv::Rect(cv::Point(x0, int(std::floor(box.y0))),
                                   cv::Point(start + gap, int(std::ceil(box.y1)))) &
                          cv::Rect(cv::Point(), marks.size());
    if (area.width <= 0 || area.height <= 0)
        return kNaN;
    cv::Mat labels, stats, centres;
    const int count = cv::connectedComponentsWithStats(marks(area), labels, stats, centres, 8);
    struct Part {
        cv::Rect rect;
        bool system = false, small = false;
    };
    std::vector<Part> parts;
    for (int i = 1; i < count; ++i) {
        Part part;
        part.rect = cv::Rect(
            area.x + stats.at<int>(i, cv::CC_STAT_LEFT), area.y + stats.at<int>(i, cv::CC_STAT_TOP),
            stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT));
        const cv::Rect &r = part.rect;
        if (r.width > .1 * width)
            continue;
        bool level = false, meets = false;
        int spanned = 0;
        for (const auto &staff : staves) {
            if (r.br().y > staff.y - staff.height && r.y < staff.br().y + staff.height)
                level = true;
            if (r.br().y <= staff.y || r.y >= staff.br().y)
                continue;
            ++spanned;
            meets = meets || (r.x < staff.x && r.br().x > staff.x);
        }
        if (!level)
            continue;
        part.system = meets && spanned >= 2;
        part.small = r.height <= 1.5 * staff_height;
        parts.push_back(part);
    }
    const auto near = [&](const cv::Rect &a, const cv::Rect &b) {
        const int dx = std::max({0, b.x - a.br().x, a.x - b.br().x});
        const int dy = std::max({0, b.y - a.br().y, a.y - b.br().y});
        return dx <= gap && dy <= gap;
    };
    std::vector<char> taken(parts.size(), 0);
    double outermost = kNaN;
    for (bool grown = true; grown;) {
        grown = false;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (taken[i])
                continue;
            bool joins = parts[i].system;
            for (std::size_t j = 0; !joins && parts[i].small && j < parts.size(); ++j)
                joins = taken[j] && near(parts[j].rect, parts[i].rect);
            if (!joins)
                continue;
            taken[i] = 1;
            grown = true;
            if (std::isnan(outermost) || parts[i].rect.x < outermost)
                outermost = parts[i].rect.x;
        }
    }
    return outermost;
}

std::optional<Box> musicHeader(const EvidenceView &view, const Box &box, double top);
bool printedStrip(const cv::Mat &marks, const Box &box, CropSide side, double to);

struct FoundEdge {
    double position = kNaN, inner = kNaN, outer = kNaN;
    double share = 0., step = 0.;
    double slope = 0., intercept = 0.;
};
struct SheetProfile {
    FoundEdge table, backing, artwork, shadow;
};

SheetProfile sheetProfile(const EvidenceView &view, const Box &box, CropSide side) {
    SheetProfile result;
    const bool horizontal = horizontalSide(side);
    const int first = std::max(0, box.first(side));
    const int last = std::min(horizontal ? view.bgr.cols : view.bgr.rows, box.last(side));
    const int axis = horizontal ? view.bgr.rows : view.bgr.cols;
    const double width = box.size(side);
    if (last - first < 90 || width < 140. || width > 1.2 * axis || view.bgr.type() != CV_8UC3 ||
        view.photo.type() != CV_8U || view.photo.size() != view.bgr.size())
        return result;
    const int step = std::max(1, cvRound(.0018 * width));
    const int sign = inward(side);
    const int origin = cvRound(box.edge(side));
    const int begin =
        std::max(3 * step, origin - cvRound((horizontal && sign > 0 ? .26 : .16) * width));
    const int end =
        std::min(axis - 3 * step, origin + cvRound((horizontal && sign < 0 ? .4 : .16) * width));
    constexpr int n = 64;
    std::array<std::vector<double>, 4> hits;
    for (int i = 0; i < n; ++i) {
        const int t = first + (last - first) * (2 * i + 1) / (2 * n);
        const auto point = [&](int u) { return horizontal ? cv::Point(t, u) : cv::Point(u, t); };
        const auto color = [&](int u) { return cv::Vec3i(view.bgr.at<cv::Vec3b>(point(u))); };
        std::array<int, 4> best{}, at{};
        for (int u = begin; u < end; ++u) {
            const int d = sign * step;
            const auto a = color(u + d), b = color(u - d);
            const auto delta = a - b;
            const int peak = std::max({std::abs(delta[0]), std::abs(delta[1]), std::abs(delta[2])});
            if (peak < 9 || !view.photo.at<uchar>(point(u - 3 * d)) ||
                !view.photo.at<uchar>(point(u + 3 * d)))
                continue;
            const auto inner = color(u + 3 * d), outer = color(u - 3 * d);
            const auto change = inner - outer;
            const int warm = inner[2] - inner[0], surround = outer[2] - outer[0];
            const auto vote = [&](int k, int strength) {
                if (strength > best[k]) {
                    best[k] = strength;
                    at[k] = u;
                }
            };
            if (inner[1] >= 100 && outer[1] >= 48 && surround >= 52 && surround - warm >= 20 &&
                change[0] >= 32 && change[1] >= 8 && delta[0] >= 18 && delta[1] >= 4)
                vote(0, delta[0] + delta[1]);
            if (inner[1] >= 85 && outer[1] >= 100 && surround <= 42 && warm >= 12 &&
                warm - surround >= 12 && change[0] <= -13 && delta[0] <= -8 &&
                std::abs(outer[1] - outer[0]) < 25)
                vote(1, -delta[0] + delta[2] - std::min(delta[1], 0));
            if (inner[1] < 105 && outer[1] >= 65 && outer[2] >= 95 && surround >= 35 &&
                change[1] < -38 && delta[1] < -25 && u + 9 * d >= 0 && u + 9 * d < axis &&
                color(u + 9 * d)[1] < 105)
                vote(2, -delta[1]);
            if (inner[1] >= 84 && outer[1] < 85 && change[1] >= 38 && delta[1] >= 26)
                vote(3, delta[1]);
        }
        for (int k = 0; k < 4; ++k)
            if (best[k])
                hits[k].push_back(at[k] + .5);
    }
    const auto fit = [&](std::vector<double> &values, FoundEdge &edge) {
        if (values.size() < .55 * n)
            return;
        const double center = median(values);
        values.erase(std::remove_if(values.begin(), values.end(),
                                    [&](double v) { return std::abs(v - center) > .018 * width; }),
                     values.end());
        if (values.size() < .55 * n)
            return;
        edge.share = double(values.size()) / n;
        edge.position = median(values);
        edge.inner = quantile(values, sign > 0 ? .93 : .07) + sign * step;
        edge.outer = quantile(values, sign > 0 ? .07 : .93) - sign * step;
    };
    fit(hits[0], result.table);
    fit(hits[1], result.backing);
    fit(hits[2], result.artwork);
    fit(hits[3], result.shadow);
    return result;
}

double insideBacking(const EvidenceView &view, const Box &box, CropSide side, double target) {
    const bool horizontal = horizontalSide(side);
    const int sign = inward(side);
    const int depth = cvRound(.014 * box.size(side));
    const int axis = horizontal ? view.bgr.rows : view.bgr.cols;
    const int span = horizontal ? view.bgr.cols : view.bgr.rows;
    const int first = std::max(0, cvCeil(horizontal ? box.x0 : box.y0));
    const int last = std::min(span, cvFloor(horizontal ? box.x1 : box.y1));
    const int start = cvRound(target);
    const int end = start + sign * depth;
    if (depth < 3 || std::min(start, end) < 0 || std::max(start, end) >= axis)
        return target;
    int inset = 0, previous = 0;
    for (int t = first; t < last; ++t) {
        const auto pixel = [&](int d) {
            const int u = start + d * sign;
            const cv::Point p = horizontal ? cv::Point(t, u) : cv::Point(u, t);
            return view.photo.at<uchar>(p) ? view.bgr.at<cv::Vec3b>(p) : cv::Vec3b{};
        };
        const auto inside = pixel(depth);
        int margin = 0;
        if (inside[2] - inside[0] >= 35 && inside[1] > 110) {
            while (margin < depth) {
                const auto c = pixel(margin);
                if (c[1] < 128 || c[2] - c[0] > 20 || c[0] - inside[0] < 16)
                    break;
                ++margin;
            }
        }
        inset = std::max(inset, std::min(previous, margin));
        previous = margin;
    }
    return inset ? target + sign * (inset + 1) : target;
}

// Leaves under the page show as faint lines along its edge; print is darker.
bool leavesBeyond(const EvidenceView &view, const Box &box, CropSide side, double target) {
    const bool horizontal = horizontalSide(side);
    const int sign = inward(side), axis = horizontal ? view.bgr.rows : view.bgr.cols;
    const double width = box.size(side);
    const int reach = cvRound(.006 * width) + 2;
    const int from = cvRound(box.edge(side)) - sign * reach, to = cvRound(target) + sign * reach;
    const int low = std::max(0, std::min(from, to)), high = std::min(axis, std::max(from, to));
    const int first = std::max(0, box.first(side));
    const int last = std::min(horizontal ? view.bgr.cols : view.bgr.rows, box.last(side));
    constexpr int bands = 24;
    if (high - low < 2 * reach || last - first < 6 * bands)
        return false;
    const cv::Rect area = horizontal ? cv::Rect(first, low, last - first, high - low)
                                     : cv::Rect(low, first, high - low, last - first);
    cv::Mat gray;
    cv::cvtColor(view.bgr(area), gray, cv::COLOR_BGR2GRAY);
    if (horizontal)
        cv::transpose(gray, gray);
    std::vector<cv::Point2d> lines;
    for (int band = 0; band < bands; ++band) {
        cv::Mat profile;
        cv::reduce(gray.rowRange(gray.rows * band / bands, gray.rows * (band + 1) / bands), profile,
                   0, cv::REDUCE_AVG, CV_64F);
        const auto *v = profile.ptr<double>();
        double depth = 0.;
        int at = -1;
        for (int u = reach; u < profile.cols - reach; ++u) {
            const double before = *std::max_element(v + u - reach, v + u);
            const double after = *std::max_element(v + u + 1, v + u + reach + 1);
            const double dip = std::min(before, after) - v[u];
            if (dip > depth) {
                depth = dip;
                at = u;
            }
        }
        if (depth >= 2.5 && depth < 40.)
            lines.emplace_back(band, at);
    }
    if (lines.size() < .7 * bands)
        return false;
    for (std::size_t i = 0; i < lines.size() / 3; ++i) {
        const auto a = lines[i], b = lines[lines.size() - 1 - i];
        const double slope = (b.y - a.y) / (b.x - a.x);
        const auto near = std::count_if(lines.begin(), lines.end(), [&](cv::Point2d p) {
            return std::abs(p.y - a.y - slope * (p.x - a.x)) < reach;
        });
        if (near >= .6 * bands)
            return true;
    }
    return false;
}

std::optional<Box> colouredCover(const EvidenceView &view, const Box &box) {
    if (view.bgr.type() != CV_8UC3 || view.photo.type() != CV_8U ||
        view.photo.size() != view.bgr.size() || std::min(box.x1 - box.x0, box.y1 - box.y0) < 300)
        return {};
    const auto chroma = [](const cv::Vec3b &c) { return cv::Point2d(c[0] - c[1], c[2] - c[1]); };
    const cv::Rect interior =
        cv::Rect(
            cv::Point(cvRound(.75 * box.x0 + .25 * box.x1), cvRound(.75 * box.y0 + .25 * box.y1)),
            cv::Point(cvRound(.25 * box.x0 + .75 * box.x1), cvRound(.25 * box.y0 + .75 * box.y1))) &
        cv::Rect({}, view.bgr.size());
    if (interior.empty())
        return {};
    const auto mean = cv::mean(view.bgr(interior));
    const cv::Point2d base(mean[0] - mean[1], mean[2] - mean[1]);
    if (cv::norm(base) < 80.)
        return {};
    const auto hue = base * (1. / cv::norm(base));
    Box result = box;
    int sides = 0;
    for (auto side : kCropSides) {
        const bool h = horizontalSide(side);
        const int sign = inward(side);
        const int origin = cvRound(box.edge(side));
        const int span = h ? view.bgr.cols : view.bgr.rows;
        const int axis = h ? view.bgr.rows : view.bgr.cols;
        const int step = std::max(2, cvRound(.0035 * box.size(side)));
        std::vector<double> offsets;
        for (int j = 0; j < 96; ++j) {
            const double f = .01 + .98 * (j + .5) / 96.;
            const int t =
                cvRound(h ? box.x0 + f * (box.x1 - box.x0) : box.y0 + f * (box.y1 - box.y0));
            if (t < 0 || t >= span)
                continue;
            const auto distance = [&](int u) {
                const auto p = h ? cv::Point(t, u) : cv::Point(u, t);
                if (u < 0 || u >= axis || !view.photo.at<uchar>(p))
                    return kNaN;
                const auto v = chroma(view.bgr.at<cv::Vec3b>(p));
                const double norm = cv::norm(v);
                return norm < 35. ? kNaN : cv::norm(v * (1. / norm) - hue);
            };
            for (int i = cvRound(.18 * box.size(side)); i > -.04 * box.size(side);
                 i -= std::max(1, step / 2)) {
                const int u = origin + sign * i, d = sign * step;
                if (distance(u - d) > .5 && distance(u + d) < .3 && distance(u - 3 * d) > .5 &&
                    distance(u + 3 * d) < .3) {
                    offsets.push_back(i);
                    break;
                }
            }
        }
        if (offsets.size() < 62)
            continue;
        const double center = median(offsets);
        offsets.erase(std::remove_if(offsets.begin(), offsets.end(),
                                     [&](double p) { return std::abs(p - center) > 5 * step; }),
                      offsets.end());
        if (offsets.size() < 62)
            continue;
        ++sides;
        const double delta = quantile(offsets, .98) + step;
        if (delta > 0.)
            result.set(side, box.edge(side) + sign * delta);
    }
    return sides >= 3 ? std::optional<Box>(result) : std::nullopt;
}

using SheetProfiles = std::array<SheetProfile, 4>;
SheetProfiles sheetProfiles(const EvidenceView &view, const Box &box) {
    SheetProfiles profiles;
    for (auto side : kCropSides)
        profiles[static_cast<std::size_t>(side)] = sheetProfile(view, box, side);
    return profiles;
}

bool fullBleed(const SheetProfiles &profiles) {
    return std::all_of(profiles.begin(), profiles.end(),
                       [](const auto &p) { return p.artwork.share >= .7; });
}

std::optional<double> marginToFold(const EvidenceView &view, const CheckInputs &inputs,
                                   const Box &box, CropSide side, double staff) {
    const auto &beyond = inputs.beyond_folds;
    const int sign = inward(side);
    const double w = box.size(side), edge = box.edge(side);
    if (beyond.empty() || beyond.size() != view.photo.size() || w < 180. ||
        std::abs(staff - edge) > .025 * w)
        return {};
    const int start = cvRound(edge) - (sign < 0);
    const int first = std::max(0, cvFloor(box.y0)), last = std::min(beyond.rows, cvCeil(box.y1));
    if (start < 0 || start >= beyond.cols || last - first < 100)
        return {};
    const int span = cvRound(.11 * w);
    int narrow = span, wide = 0;
    for (int y = first; y < last; ++y) {
        const auto *fold = beyond.ptr<uchar>(y), *photo = view.photo.ptr<uchar>(y);
        int distance = 0;
        for (int x = start; x >= 0 && x < beyond.cols && distance <= span; x -= sign, ++distance) {
            if (fold[x]) {
                narrow = std::min(narrow, distance);
                wide = std::max(wide, distance);
                break;
            }
            if (!photo[x] || x == 0 || x == beyond.cols - 1)
                return {};
        }
        if (distance > span)
            return {};
    }
    if (narrow < .01 * w || wide - narrow > .05 * w)
        return {};
    const int guard = std::max(2, cvCeil(.004 * w));
    return edge - sign * (inputs.tight ? narrow - guard : wide);
}

std::optional<double> shallowFold(const EvidenceView &view, const Box &box, CropSide side,
                                  double staff, bool tight) {
    const int sign = inward(side);
    const double width = box.size(side);
    const double gap = (staff - box.edge(side)) * sign;
    if (gap < .125 * width || gap > .24 * width || view.marks.size() != view.bgr.size() ||
        view.photo.size() != view.bgr.size() || width < 350.)
        return {};
    const int y0 = std::max(0, box.first(side)), y1 = std::min(view.bgr.rows, box.last(side));
    if (y1 - y0 < 200)
        return {};
    const int d = std::max(3, cvRound(width * .007));
    const auto strip = [&](int a, int b) {
        return cv::Rect(std::min(a, b), y0, std::abs(b - a), y1 - y0);
    };
    double best = 1.8;
    int at = 0;
    for (int u = 6 * d; u <= std::min(17. * d, gap - 7 * d); u += std::max(1, d / 3)) {
        const int x = cvRound(staff) - u * sign;
        if (x < 9 * d || x + 9 * d >= view.bgr.cols)
            continue;
        const auto inner = strip(x + sign * d, x + sign * 4 * d),
                   outer = strip(x - sign * 8 * d, std::clamp(x - sign * 14 * d, 0, view.bgr.cols));
        const double density = double(cv::countNonZero(view.marks(inner))) / inner.area();
        if (density > .055 ||
            cv::countNonZero(view.marks(outer)) < (density + .022) * outer.area() ||
            cv::countNonZero(view.photo(outer)) < .95 * outer.area())
            continue;
        double sum = 0.;
        int support = 0;
        for (int t = 0; t < 40; ++t) {
            const int y = y0 + (2 * t + 1) * (y1 - y0) / 80;
            const auto value = [&](int offset) {
                int total = 0;
                for (int k = -d / 2; k <= d / 2; ++k)
                    total += view.bgr.at<cv::Vec3b>(y, x + offset * d + k)[1];
                return double(total) / (2 * (d / 2) + 1);
            };
            const double drop = std::min(value(-5), value(5)) - value(0);
            sum += std::clamp(drop, -4., 7.);
            support += drop > 1.5;
        }
        if (support >= 23 && sum / 40 > best) {
            best = sum / 40;
            at = x;
        }
    }
    if (!at)
        return {};
    return at + (tight ? sign * d : -sign * d);
}

std::optional<double> leafMargin(const EvidenceView &view, const Box &box, CropSide side,
                                 double staff, bool tight) {
    const int sign = inward(side);
    const int first = std::max(0, box.first(side));
    const int last = std::min(view.bgr.rows, box.last(side));
    const double w = box.size(side);
    const int d = cvRound(.004 * w);
    if (last - first < 100 || d < 2 || view.marks.size() != view.bgr.size() ||
        view.photo.size() != view.bgr.size() || std::abs(staff - box.edge(side)) > .2 * w)
        return {};
    double best = 5.;
    int at = 0;
    for (int u = cvRound(.024 * w); u <= .205 * w; ++u) {
        const int x = cvRound(staff) - sign * u;
        if (x < 20 * d || x >= view.bgr.cols - 20 * d)
            continue;
        int score = 0, supported = 0;
        for (int i = 0; i < 64; ++i) {
            const int y = first + (last - first) * (2 * i + 1) / 128;
            if (!view.photo.at<uchar>(y, x - sign * 19 * d))
                continue;
            const auto *row = view.bgr.ptr<cv::Vec3b>(y);
            int delta = 0;
            for (int j = -d / 2; j <= d / 2; ++j)
                delta += row[x + j + sign * d][1] - row[x + j - sign * d][1];
            delta /= 2 * (d / 2) + 1;
            score += std::clamp(delta, -10, 30);
            supported += delta >= 7;
        }
        if (score > best * 64 && supported >= 24) {
            best = score / 64.;
            at = x;
        }
    }
    if (!at)
        return {};
    const auto density = [&](int direction) {
        const int x0 = at + direction * 3 * d,
                  x1 = at + direction * (direction == sign ? 7 : 19) * d;
        const cv::Rect area(std::min(x0, x1), first, std::abs(x1 - x0), last - first);
        return double(cv::countNonZero(view.marks(area))) / area.area();
    };
    const double outside = density(-sign), inside = density(sign);
    if (std::abs(staff - at) > .1 * w && outside > .045 && inside < .055 &&
        outside > inside + .012 && best >= 5.)
        return at + sign * (tight ? d : -d);
    if (outside < .12 || inside > .065 || outside < inside + .085)
        return {};
    return at + sign * (tight ? d : -d);
}

std::optional<double> marginEnd(const EvidenceView &view, const Box &box, CropSide side,
                                bool tight) {
    const int sign = inward(side);
    const double w = box.size(side);
    const int first = std::max(0, box.first(side)), last = std::min(view.bgr.cols, box.last(side));
    const int d = std::max(2, cvRound(.006 * w));
    if (w < 250. || last - first < 160 || view.photo.size() != view.bgr.size())
        return {};
    int best = 0, at = 0;
    for (int i = 0; i <= .4 * w; i += std::max(1, d / 3)) {
        const int y = cvRound(box.edge(side)) - sign * i;
        if (y < 4 * d || y >= view.bgr.rows - 4 * d)
            break;
        int score = 0, hits = 0, mild = 0, paper = 0, cover = 0, near = 0;
        for (int j = 0; j < 64; ++j) {
            const int x = first + (last - first) * (2 * j + 1) / 128;
            if (!view.photo.at<uchar>(y - 4 * sign * d, x))
                continue;
            const auto pixel = [&](int k) {
                return cv::Vec3i(view.bgr.at<cv::Vec3b>(y + sign * k * d, x));
            };
            const auto in = pixel(1), out = pixel(-1), far = pixel(-4);
            const auto change = in - out;
            if (in[1] >= 100 && change[0] > 27 && change[1] > 19 && in[1] >= far[1] + 20 &&
                in[0] >= far[0] + 26)
                ++near;
            if (out[1] < 65 && pixel(-2)[1] < 65 && change[1] > 40)
                ++cover;
            if (sign < 0 && in[2] - in[0] < 25 && far[2] - far[0] > 34 && change[0] > 28 &&
                change[1] > 14)
                ++paper;
            if (sign < 0 && i < .022 * w && in[1] - out[1] > 6 && in[0] - out[0] > 7 &&
                far[2] - far[0] > 60)
                ++mild;
            if (sign > 0 && in[1] > 78 && out[1] > 30 && far[2] - far[0] > 65 && change[0] > 7 &&
                change[1] > 3 && pixel(4)[0] - far[0] > 0)
                ++mild;
            if (in[1] < 80 || change[1] < 12 || change[0] < 13 ||
                (in[1] - far[1] < 10 && (out[1] > 65 || change[1] < 32)) ||
                (far[1] > 48 && far[2] - far[0] < 46))
                continue;
            ++hits;
            score += std::min(50, change[1]);
        }
        if (tight && i < .018 * w && near >= 32)
            return {};
        if (paper >= 36 || cover >= 38) {
            at = i;
            break;
        }
        if (sign < 0 && mild >= 30)
            return {};
        if (mild >= 29 && best < 10 * mild) {
            best = 10 * mild;
            at = i;
        }
        if (hits >= 39 && score > best) {
            best = score;
            at = i;
        }
    }
    if (at < .03 * w)
        return {};
    return box.edge(side) - sign * (at + (tight ? -d : d));
}

std::optional<double> whiteSurround(const EvidenceView &view, const Box &box, CropSide side,
                                    bool tight) {
    const bool horizontal = horizontalSide(side);
    const int axis = horizontal ? view.bgr.rows : view.bgr.cols;
    const int span = horizontal ? view.bgr.cols : view.bgr.rows;
    const int first = std::max(0, cvCeil(horizontal ? box.x0 : box.y0));
    const int last = std::min(span, cvFloor(horizontal ? box.x1 : box.y1));
    const int sign = inward(side);
    if (last - first < 100 || axis < 100 || view.photo.size() != view.bgr.size())
        return {};
    const int border = sign > 0 ? 0 : axis - 1;
    if (std::abs(box.edge(side) - border) > .09 * axis)
        return {};
    std::vector<double> edges;
    int centerHits = 0, darker = 0;
    for (int t = first; t < last; ++t) {
        int white = 0;
        for (int i = 0; i < .25 * axis; ++i) {
            const int u = border + sign * i;
            const auto p = horizontal ? cv::Point(t, u) : cv::Point(u, t);
            if (!view.photo.at<uchar>(p))
                continue;
            const auto v = view.bgr.at<cv::Vec3b>(p);
            if (std::min({v[0], v[1], v[2]}) >= 250) {
                ++white;
                continue;
            }
            if (!white)
                break;
            if (v[1] >= 235 && v[0] >= 220 && i - white < 3)
                continue;
            if (v[1] < 235 || v[0] < 220) {
                const int inner = u + sign * std::max(4, axis / 38);
                const auto inside =
                    view.bgr.at<cv::Vec3b>(horizontal ? cv::Point(t, inner) : cv::Point(inner, t));
                darker += std::min({inside[0], inside[1], inside[2]}) < 228;
                edges.push_back(i);
                if (std::abs(2 * t - last - first) < (last - first) / 2)
                    ++centerHits;
            }
            break;
        }
    }
    if (edges.size() < .13 * (last - first) || centerHits < .06 * (last - first) ||
        darker < .65 * edges.size())
        return {};
    const double high = quantile(edges, .9);
    const double depth = tight ? std::min(quantile(edges, .99), high + std::max(2., .24 * high))
                               : quantile(edges, .02);
    return border + sign * (depth + (tight ? 1. : -1.));
}

std::optional<double> scannerBinding(const EvidenceView &view, const Box &box, CropSide side,
                                     bool tight) {
    const int sign = inward(side);
    const int edge = sign > 0 ? 0 : view.bgr.cols - 1;
    const int first = std::max(0, box.first(side)), last = std::min(view.bgr.rows, box.last(side));
    const double w = box.size(side);
    const int d = std::max(2, cvRound(.006 * w));
    double best = 3.;
    int at = 0;
    for (int j = 2 * d; j < .04 * w && j + d < view.bgr.cols; ++j) {
        const int x = edge + sign * j;
        std::vector<double> contrasts;
        for (int i = 0; i < 64; ++i) {
            const auto row = view.bgr.ptr<cv::Vec3b>(first + (last - first) * (2 * i + 1) / 128);
            contrasts.push_back(std::min(row[x - d][1], row[x + d][1]) - row[x][1]);
        }
        const auto score = median(contrasts);
        if (score > best) {
            at = x;
            best = score;
        }
    }
    if (!at)
        return {};
    return at + sign * (tight ? d : -d);
}

std::optional<double> outerSupport(const EvidenceView &view, const Box &box, CropSide side,
                                   bool tight) {
    const int sign = inward(side);
    const double w = box.size(side);
    const int first = std::max(0, box.first(side)), last = std::min(view.bgr.rows, box.last(side));
    const int d = std::max(3, cvRound(.009 * w));
    if (last - first < 180 || w < 300. || view.photo.size() != view.bgr.size())
        return {};
    int best = 0, at = 0;
    for (int i = -cvRound(.10 * w); i <= .17 * w; i += std::max(1, d / 4)) {
        const int x = cvRound(box.edge(side)) - sign * i;
        if (x < 3 * d || x >= view.bgr.cols - 3 * d)
            continue;
        int strength = 0, hits = 0;
        for (int n = 0; n < 64; ++n) {
            const int y = first + (last - first) * (2 * n + 1) / 128;
            if (!view.photo.at<uchar>(y, x - 3 * sign * d))
                continue;
            const auto row = view.bgr.ptr<cv::Vec3b>(y);
            const auto in = row[x + sign * d], out = row[x - sign * d], far = row[x - 3 * sign * d];
            if (in[1] - out[1] >= 15 && in[0] - out[0] >= 16 && in[1] >= 95 &&
                far[2] - far[0] >= 60 && out[2] - out[0] >= 52 && in[1] - far[1] > 10) {
                strength += std::min(in[0] - out[0], 60);
                ++hits;
            }
        }
        if (hits >= 36 && strength > best) {
            best = strength;
            at = x;
        }
    }
    if (!at)
        return {};
    return at + sign * (tight ? d : -d);
}
std::optional<double> clippedMargin(const EvidenceView &view, const Box &box, CropSide side) {
    const int sign = inward(side);
    const int edge = cvRound(box.edge(side));
    if (box.size(side) < .8 * view.bgr.cols || box.y1 - box.y0 < .85 * view.bgr.rows)
        return {};
    const int span = std::min({cvRound(.038 * box.size(side)), edge, view.bgr.cols - 1 - edge});
    if (span < 14 || view.photo.size() != view.bgr.size())
        return {};
    const int first = std::max(0, cvRound(box.y0) + span / 2),
              last = std::min(view.bgr.rows, cvRound(box.y1) - span / 2);
    if (last - first < 320)
        return {};
    const cv::Rect strip(edge - span, first, 2 * span + 1, last - first);
    cv::Mat gray, paper, dark;
    cv::cvtColor(view.bgr(strip), gray, cv::COLOR_BGR2GRAY);
    const int d = std::max(2, span / 6);
    cv::morphologyEx(gray, paper, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {2 * d + 1, 2 * d + 1}));
    cv::subtract(paper, gray, dark);
    cv::Mat marks = (dark > 40) & (dark > .28 * paper) & (paper > 100) & view.photo(strip);
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(marks, labels, stats, centers);
    int extent = 0;
    for (int i = 1; i < count; ++i) {
        const auto *r = stats.ptr<int>(i);
        const cv::Rect glyph(r[0], r[1], r[2], r[3]);
        if (glyph.x <= 0 || glyph.br().x >= marks.cols || glyph.x > span - 2 ||
            glyph.br().x < span + 2 || glyph.height < d || glyph.height > 6 * d ||
            glyph.width < d || glyph.width < .42 * glyph.height || glyph.width > 6 * glyph.height ||
            cv::countNonZero(marks(glyph)) < .14 * glyph.area())
            continue;
        const int end = sign > 0 ? glyph.x : glyph.br().x - 1;
        extent = std::max(extent, sign * (span - end));
    }
    if (extent < 2)
        return {};
    return edge - sign * (std::min(span - 1, extent + d + d / 3));
}

struct FrameProfile {
    double rule = kNaN;
    FoundEdge paper;
};

FrameProfile frameProfile(const EvidenceView &view, const Box &box, CropSide side) {
    FrameProfile profile;
    const bool horizontal = horizontalSide(side);
    const int axis = horizontal ? view.bgr.rows : view.bgr.cols;
    const int first = std::max(0, box.first(side));
    const int last = std::min(horizontal ? view.bgr.cols : view.bgr.rows, box.last(side));
    const int sign = inward(side);
    const double width = box.size(side);
    const int step = std::max(3, cvRound(.004 * width));
    if (last - first < 180 || width < 280. || width > 1.2 * axis)
        return profile;
    const auto point = [&](int u, int t) { return horizontal ? cv::Point(t, u) : cv::Point(u, t); };
    constexpr int samples = 64;
    const auto along = [&](int i) { return first + (last - first) * (2 * i + 1) / (2 * samples); };
    const int origin = cvRound(box.edge(side));
    const int from = origin - sign * cvRound(width * .034);
    const int end = origin + sign * cvRound(width * .30);
    for (int u = from; (end - u) * sign > 0; u += sign) {
        if (u < step * 3 || u >= axis - step * 3)
            continue;
        int count = 0;
        for (int i = 0; i < samples; ++i) {
            const int t = along(i);
            const auto green = [&](int x) { return view.bgr.at<cv::Vec3b>(point(x, t))[1]; };
            const int g = green(u);
            const int outer = green(u - sign * step * 2);
            const int inner = std::max(green(u + sign * step * 2), green(u + sign * step * 3));
            if (std::min(outer, inner) > g + 22 && std::abs(inner - outer) < 36)
                ++count;
        }
        if (count >= .49 * samples) {
            profile.rule = u;
            break;
        }
    }
    if (!std::isfinite(profile.rule))
        return profile;
    const auto change = [&](int u, int t) {
        const auto at = [&](int x) { return cv::Vec3d(view.bgr.at<cv::Vec3b>(point(x, t))); };
        const auto a = at(u + sign * step) - at(u - sign * step);
        const auto b = at(u + sign * step * 2) - at(u - sign * step * 2);
        return a.dot(b) > 0. ? (a + b) * .5 : cv::Vec3d();
    };
    int best = 0;
    double score = 0.;
    cv::Vec3d direction{};
    for (int u = cvRound(profile.rule) - sign * step * 4; (u - origin) * sign > -.355 * width;
         u -= sign) {
        if (u < 2 * step || u >= axis - 2 * step)
            break;
        cv::Vec3d sum{};
        int valid = 0;
        for (int i = 0; i < samples; ++i) {
            const int t = along(i);
            if (!view.photo.at<uchar>(point(u + sign * step * 2, t)) ||
                !view.photo.at<uchar>(point(u - sign * step * 2, t)))
                continue;
            const auto delta = change(u, t);
            sum += delta / std::max(22., cv::norm(delta));
            ++valid;
        }
        const double weight = cv::norm(sum) / samples;
        if (valid >= .72 * samples && weight > score) {
            best = u;
            score = weight;
            direction = sum / cv::norm(sum);
        }
    }
    if (!horizontal && score > .32 && score < .90) {
        double deepest = 0.;
        int at = 0;
        for (int u = cvRound(profile.rule) - sign * step * 6; (u - origin) * sign > -.13 * width;
             u -= sign) {
            if (u < 5 * step || u >= axis - 5 * step)
                break;
            double depth = 0.;
            for (int i = 0; i < samples; ++i) {
                const int t = along(i);
                const auto green = [&](int x) {
                    return int(view.bgr.at<cv::Vec3b>(point(x, t))[1]);
                };
                const int center = green(u);
                if (center < 36 || !view.photo.at<uchar>(point(u, t)))
                    continue;
                const int a = green(u - 5 * step), b = green(u + 5 * step);
                if (std::abs(a - b) < 30)
                    depth += std::clamp(std::min(a, b) - center, 0, 22);
            }
            if (depth > deepest) {
                deepest = depth;
                at = u;
            }
        }
        if (deepest > samples * 7 && std::abs(at - best) < .055 * width && at != 0) {
            auto &edge = profile.paper;
            edge.position = at;
            edge.inner = at + sign * step * 2;
            edge.outer = at - sign * step * 2;
            edge.step = deepest / samples;
            edge.share = score;
            return profile;
        }
    }
    if (score < .38)
        return profile;
    std::vector<double> positions, strength;
    for (int i = 0; i < samples; ++i) {
        const int t = along(i);
        double peak = 8.;
        int at = -1;
        for (int u = std::max(2 * step, best - 4 * step);
             u <= std::min(axis - 1 - 2 * step, best + 4 * step); ++u) {
            if ((profile.rule - u) * sign < 3 * step ||
                !view.photo.at<uchar>(point(u + sign * step * 2, t)) ||
                !view.photo.at<uchar>(point(u - sign * step * 2, t)))
                continue;
            const double value = change(u, t).dot(direction);
            if (value > peak) {
                peak = value;
                at = u;
            }
        }
        if (at >= 0) {
            positions.push_back(at);
            strength.push_back(peak);
        }
    }
    auto &edge = profile.paper;
    if (positions.size() < .55 * samples)
        return profile;
    const double center = median(positions);
    std::vector<double> deviations;
    for (double position : positions)
        deviations.push_back(std::abs(position - center));
    const double tolerance = std::max(1.5 * step, 3. * median(deviations));
    positions.erase(
        std::remove_if(positions.begin(), positions.end(),
                       [&](double position) { return std::abs(position - center) > tolerance; }),
        positions.end());
    edge.share = double(positions.size()) / samples;
    if (edge.share < .55)
        return profile;
    edge.step = median(strength);
    edge.position = median(positions);
    edge.inner = quantile(positions, lowSide(side) ? .95 : .05) + sign * step;
    edge.outer = quantile(positions, lowSide(side) ? .05 : .95) - sign * step;
    return profile;
}
using FrameEdges = std::array<FrameProfile, 4>;
std::optional<FrameEdges> framedPaper(const EvidenceView &view, const Box &box) {
    if (view.bgr.type() != CV_8UC3 || view.photo.type() != CV_8U ||
        view.photo.size() != view.bgr.size())
        return std::nullopt;
    FrameEdges sides;
    int supported = 0;
    bool missing = false, excess = false;
    for (const auto side : kCropSides) {
        auto &fit = sides[static_cast<std::size_t>(side)];
        fit = frameProfile(view, box, side);
        if (!std::isfinite(fit.rule))
            return std::nullopt;
        if (!std::isfinite(fit.paper.position))
            continue;
        ++supported;
        if ((box.edge(side) - fit.paper.position) * inward(side) > .022 * box.size(side) &&
            (fit.rule - box.edge(side)) * inward(side) < .065 * box.size(side))
            missing = true;
        if (!horizontalSide(side) && fit.paper.share > .8 &&
            (fit.paper.outer - box.edge(side)) * inward(side) > .04 * box.size(side))
            excess = true;
    }
    if (supported < 3 || (!missing && !(supported == 4 && excess)))
        return std::nullopt;
    return sides;
}

FoundEdge findEdge(const cv::Mat &closed, const Box &box, CropSide side, double around, double band,
                   double least_step) {
    FoundEdge found;
    const bool horizontal = horizontalSide(side);
    const int across = horizontal ? closed.rows : closed.cols;
    const int lo = std::max(1, int(std::floor(around - band))),
              hi = std::min(across - 2, int(std::ceil(around + band)));
    if (lo > hi)
        return found;
    const int t0 = std::max(0, box.first(side)),
              t1 = std::min(horizontal ? closed.cols : closed.rows, box.last(side));
    if (t0 >= t1)
        return found;
    constexpr int pad = 16;
    const int a_lo = std::max(0, lo - pad), a_hi = std::min(across, hi + pad + 1);
    const int t_lo = std::max(0, t0 - pad),
              t_hi = std::min(horizontal ? closed.cols : closed.rows, t1 + pad);
    const cv::Rect roi = horizontal ? cv::Rect(t_lo, a_lo, t_hi - t_lo, a_hi - a_lo)
                                    : cv::Rect(a_lo, t_lo, a_hi - a_lo, t_hi - t_lo);
    cv::Mat smooth;
    cv::GaussianBlur(closed(roi), smooth, cv::Size(), 1.5);
    std::vector<double> positions, steps;
    int lines = 0;
    for (int t = box.first(side); t < box.last(side); ++t) {
        if (t < 0 || t >= (horizontal ? closed.cols : closed.rows))
            continue;
        ++lines;
        const auto value = [&](int a) {
            return double(horizontal ? smooth.at<std::uint8_t>(a - a_lo, t - t_lo)
                                     : smooth.at<std::uint8_t>(t - t_lo, a - a_lo));
        };
        double best = 0.;
        int best_at = -1;
        for (int a = lo; a <= hi; ++a) {
            const double step = std::abs(value(a + 1) - value(a - 1));
            if (step > best) {
                best = step;
                best_at = a;
            }
        }
        if (best_at < 0)
            continue;
        const int a0 = std::max(0, best_at - 3), a1 = std::min(across - 1, best_at + 3);
        const double contrast = std::abs(value(a1) - value(a0));
        if (contrast < least_step)
            continue;
        const auto plateau = [&](int at, int direction) {
            const double near = value(at);
            const double far = value(std::clamp(best_at + 9 * direction, 0, across - 1));
            return (far - near) * (value(a1) - value(a0)) * direction > 0. ? std::abs(far - near)
                                                                           : 0.;
        };
        if (plateau(a0, -1) + plateau(a1, 1) <= .65 * contrast) {
            positions.push_back(best_at + .5);
            steps.push_back(contrast);
        }
    }
    if (!lines)
        return found;
    found.share = double(positions.size()) / lines;
    if (found.share > .5) {
        found.position = median(positions);
        const double low = quantile(positions, .1), high = quantile(positions, .9);
        found.inner = lowSide(side) ? high : low;
        found.outer = lowSide(side) ? low : high;
        found.step = median(steps);
    }
    return found;
}

FoundEdge paperTransition(const EvidenceView &view, const Box &box, CropSide side,
                          bool dark = false) {
    FoundEdge found;
    const bool horizontal = horizontalSide(side);
    const auto &image = view.closed;
    const int start = std::max(0, box.first(side));
    const int end = std::min(horizontal ? image.cols : image.rows, box.last(side));
    const int axis = horizontal ? image.rows : image.cols;
    const int sign = inward(side);
    const int edge = cvRound(box.edge(side));
    const double width = box.size(side);
    if (image.empty() || view.photo.empty() || end - start < 96 || width < 160.)
        return found;
    const int range = cvRound((dark ? .20 : horizontal ? .064 : .15) * width);
    const int step = std::max(2, cvRound(.002 * width));
    std::vector<double> positions, contrasts;
    constexpr int samples = 96;
    for (int i = 0; i < samples; ++i) {
        const int t = start + (end - start) * (2 * i + 1) / (2 * samples);
        const auto point = [&](int u) { return horizontal ? cv::Point(t, u) : cv::Point(u, t); };
        const auto value = [&](int u) { return int(image.at<uchar>(point(u))); };
        int best = 0, at = -1;
        for (int d = 0; d < range; ++d) {
            const int x = edge + sign * d;
            if (x < 3 * step || x >= axis - 3 * step)
                continue;
            const int rise = value(x + sign * step) - value(x - sign * step);
            if (rise < 13 || rise <= best || !view.photo.at<uchar>(point(x - sign * 2 * step)) ||
                !view.photo.at<uchar>(point(x + sign * 2 * step)))
                continue;
            const int inside = value(x + sign * 3 * step);
            const int outside = value(x - sign * 3 * step);
            if (dark && (outside > 60 || inside < 98 || inside - outside < 65))
                continue;
            if (inside < 80 || inside - outside < .7 * rise || inside - outside > 1.55 * rise ||
                std::abs(inside - value(x + sign * step)) > .65 * rise)
                continue;
            best = rise;
            at = x - step;
            while (at < x + step && sign * (2 * value(at) - (inside + outside)) < 0)
                ++at;
        }
        if (at >= 0) {
            positions.push_back(at);
            contrasts.push_back(best);
        }
    }
    if (positions.size() < .62 * samples)
        return found;
    const double centre = median(positions);
    std::vector<double> aligned;
    for (double at : positions)
        if (std::abs(at - centre) <= .008 * width)
            aligned.push_back(at);
    found.share = double(aligned.size()) / samples;
    if (found.share < .6)
        return found;
    found.step = median(contrasts);
    found.position = median(aligned);
    found.inner = quantile(aligned, lowSide(side) ? .8 : .2);
    found.outer = quantile(aligned, lowSide(side) ? .2 : .8);
    return found;
}

std::array<FoundEdge, 4> darkSurround(const EvidenceView &view, const Box &box) {
    std::array<FoundEdge, 4> edges{};
    int sides = 0;
    for (const auto side : kCropSides) {
        const int sign = inward(side);
        const bool horizontal = horizontalSide(side);
        const int start = std::max(0, box.first(side));
        const int end = std::min(horizontal ? view.closed.cols : view.closed.rows, box.last(side));
        const int outer =
            cvRound(box.edge(side)) + sign * std::max(3, cvRound(.01 * box.size(side)));
        if (end <= start || outer < 0 ||
            outer >= (horizontal ? view.closed.rows : view.closed.cols))
            continue;
        int dark = 0;
        for (int i = 0; i < 48; ++i) {
            const int t = start + (end - start) * (2 * i + 1) / 96;
            const cv::Point point = horizontal ? cv::Point(t, outer) : cv::Point(outer, t);
            dark += view.photo.at<uchar>(point) && view.closed.at<uchar>(point) < 65;
        }
        if (dark < 18)
            continue;
        const auto edge = paperTransition(view, box, side, true);
        if (!std::isfinite(edge.position) || edge.step < 65. ||
            (edge.position - box.edge(side)) * sign < .015 * box.size(side))
            continue;
        ++sides;
        edges[static_cast<std::size_t>(side)] = edge;
    }
    if (sides < 3)
        return {};
    return edges;
}

std::optional<double> turnedLeaf(const EvidenceView &view, const Box &box, CropSide side,
                                 bool tight) {
    const double width = box.x1 - box.x0, height = box.y1 - box.y0;
    if (horizontalSide(side) || width < 240. || height < 240. || view.closed.empty() ||
        view.photo.size() != view.closed.size())
        return {};
    const auto corner = [&](bool top) -> std::optional<double> {
        const int sign = top ? 1 : -1;
        const double edge = top ? box.y0 : box.y1;
        const int step = std::max(2, cvRound(.004 * height));
        if ((top ? edge : view.closed.rows - edge) < .035 * height)
            return {};
        std::vector<double> base;
        std::vector<cv::Point2d> slope, level;
        for (int i = 1; i <= 90; ++i) {
            const double d = .005 * i * width;
            const int x = cvRound(box.edge(side) + inward(side) * d);
            if (x < 0 || x >= view.closed.cols)
                continue;
            const int limit = cvRound(std::min(.24 * height, top ? edge : view.closed.rows - edge));
            for (int offset = -3 * step; offset < limit - 2 * step; ++offset) {
                const int y = cvRound(edge) - sign * offset;
                const int inside = y + sign * step, outside = y - sign * step;
                if (std::min(inside, outside) < 0 ||
                    std::max(inside, outside) >= view.closed.rows ||
                    !view.photo.at<uchar>(outside, x) || !view.photo.at<uchar>(inside, x))
                    continue;
                const int paper = view.closed.at<uchar>(inside, x);
                const int table = view.closed.at<uchar>(outside, x);
                if (paper < 95)
                    continue;
                if (paper - table < 45 || table > .68 * paper) {
                    if (view.bgr.type() != CV_8UC3 || view.bgr.size() != view.closed.size())
                        continue;
                    const auto chroma = [&](int row) {
                        const auto pixel = view.bgr.at<cv::Vec3b>(row, x);
                        return std::max({pixel[0], pixel[1], pixel[2]}) -
                               std::min({pixel[0], pixel[1], pixel[2]});
                    };
                    if (chroma(outside) - chroma(inside) < 28)
                        continue;
                }
                if (std::abs(offset) <= 3 * step) {
                    level.emplace_back(d, offset);
                    if (i > 56)
                        base.push_back(offset);
                } else if (i <= 54 && offset > 4 * step)
                    slope.emplace_back(d, offset);
                break;
            }
        }
        if (base.size() < 26 || slope.size() < 9 || slope.back().x - slope.front().x < .04 * width)
            return {};
        cv::Vec4d line;
        cv::fitLine(slope, line, cv::DIST_L1, 0., .01, .01);
        if (std::abs(line[0]) < .2 || line[1] / line[0] > -.28)
            return {};
        const double m = line[1] / line[0];
        const double flat = median(base);
        const double fold = line[2] + (flat - line[3]) / m;
        const auto agree = std::count_if(slope.begin(), slope.end(), [&](const auto &p) {
            return std::abs(p.y - line[3] - m * (p.x - line[2])) <= 2. * step;
        });
        if (agree < .8 * slope.size() || fold < .045 * width || fold > .27 * width ||
            std::abs(fold - slope.back().x) > .09 * width)
            return {};
        for (std::size_t i = 2; i < level.size(); ++i) {
            const auto &first = level[i - 2];
            if (first.x > slope.back().x && level[i].x - first.x <= .011 * width &&
                std::abs(first.y - flat) <= step && std::abs(level[i - 1].y - flat) <= step &&
                std::abs(level[i].y - flat) <= step)
                return std::min(fold, first.x + step);
        }
        return {};
    };
    const auto top = corner(true);
    if (!top)
        return {};
    const auto bottom = corner(false);
    if (!bottom || std::abs(*top - *bottom) > .018 * width)
        return {};
    const double depth = tight ? std::max(*top, *bottom) : std::min(*top, *bottom);
    return box.edge(side) + inward(side) * depth;
}

FoundEdge surfaceEdge(const EvidenceView &view, const Box &box, CropSide side) {
    FoundEdge found;
    const bool horizontal = horizontalSide(side);
    const int start = std::max(6, box.first(side));
    const int end = std::min((horizontal ? view.bgr.cols : view.bgr.rows) - 6, box.last(side));
    const int axis = horizontal ? view.bgr.rows : view.bgr.cols;
    const double width = box.size(side);
    if (width < 280. || end - start < 180 || view.bgr.type() != CV_8UC3 ||
        view.photo.size() != view.bgr.size() || view.closed.size() != view.bgr.size())
        return found;
    const int sign = inward(side), edge = cvRound(box.edge(side));
    const int step = std::max(2, cvRound(.0025 * width));
    const int reach = cvRound(.24 * width);
    constexpr int samples = 48;
    std::vector<double> positions, steps, along;
    for (int i = 0; i < samples; ++i) {
        const int t = start + (end - start) * (2 * i + 1) / (2 * samples);
        const auto point = [&](int u, int a = 0) {
            return horizontal ? cv::Point(t + a, u) : cv::Point(u, t + a);
        };
        const auto level = [&](int u) {
            int sum = 0;
            for (int j : {-3, 0, 3})
                sum += view.closed.at<uchar>(point(u, j));
            return (sum + 1) / 3;
        };
        int best = 0, at = -1;
        for (int d = step; d < reach; ++d) {
            const int u = edge + sign * d;
            if (u < 6 * step || u >= axis - 6 * step)
                continue;
            const int rise = level(u + sign * step) - level(u - sign * step);
            if (rise < 5 || rise <= best || level(u + sign * step) < 84 ||
                level(u + sign * 4 * step) - level(u - sign * 4 * step) < .5 * rise ||
                !view.photo.at<uchar>(point(u - sign * 5 * step)) ||
                !view.photo.at<uchar>(point(u + sign * 5 * step)))
                continue;
            const auto exterior = view.bgr.at<cv::Vec3b>(point(u - sign * 3 * step));
            if (exterior[1] < 38 || std::max({exterior[0], exterior[1], exterior[2]}) -
                                            std::min({exterior[0], exterior[1], exterior[2]}) <
                                        22)
                continue;
            best = rise;
            at = u;
        }
        if (at < 0)
            continue;
        struct Sample {
            double green = 0., color = 0., texture = 0.;
        };
        const auto sample = [&](int direction) {
            Sample value;
            for (int j : {2, 3, 4, 5}) {
                const int u = at + direction * step * j;
                for (int k = -3; k <= 3; ++k) {
                    const auto pixel = view.bgr.at<cv::Vec3b>(point(u, k));
                    const auto next = view.bgr.at<cv::Vec3b>(point(u + 2, k + 3));
                    value.green += pixel[1];
                    value.color += std::max({pixel[0], pixel[1], pixel[2]}) -
                                   std::min({pixel[0], pixel[1], pixel[2]});
                    value.texture += std::min(18, std::abs(pixel[1] - next[1]));
                }
            }
            return Sample{value.green / 28., value.color / 28., value.texture / 28.};
        };
        const auto outer = sample(-sign), inner = sample(sign);
        const double change = inner.green - outer.green;
        if (outer.color < 30. || inner.green < 84. || change < 6. || outer.texture > 12. ||
            inner.texture > 10.)
            continue;
        const bool color = outer.color > inner.color + 20. && change > 14.;
        const bool grain = outer.texture > inner.texture && outer.texture > 3.;
        if (!color && !grain)
            continue;
        const int middle = level(at - step) + level(at + step);
        int boundary = at - step;
        while (boundary < at + step && sign * (2 * level(boundary) - middle) < 0)
            ++boundary;
        positions.push_back(boundary);
        along.push_back(t);
        steps.push_back(best);
    }
    if (positions.size() < .54 * samples)
        return found;
    const double center = median(positions);
    std::vector<double> aligned;
    for (const double p : positions)
        if (std::abs(p - center) <= .017 * width)
            aligned.push_back(p);
    found.share = double(aligned.size()) / samples;
    if (found.share < .54 || (center - edge) * sign < .01 * width)
        return found;
    found.step = median(steps);
    found.position = median(aligned);
    found.inner = quantile(aligned, lowSide(side) ? .95 : .05) + sign * step;
    found.outer = quantile(aligned, lowSide(side) ? .05 : .95) - sign * step;
    if (horizontal) {
        std::vector<double> slopes;
        for (std::size_t i = 0; i < positions.size(); ++i)
            for (std::size_t j = i + 1; j < positions.size(); ++j) {
                const double span = along[j] - along[i];
                if (span > .26 * (end - start))
                    slopes.push_back((positions[j] - positions[i]) / span);
            }
        if (!slopes.empty()) {
            const double slope = median(slopes);
            std::vector<double> offsets;
            for (std::size_t i = 0; i < positions.size(); ++i)
                offsets.push_back(positions[i] - slope * along[i]);
            const double intercept = median(offsets);
            int support = 0;
            for (double value : offsets)
                support += std::abs(value - intercept) <= step * 1.6;
            if (std::abs(slope) > .013 && std::abs(slope) < .09 && support >= .45 * samples &&
                support >= .72 * positions.size()) {
                const double a = intercept + slope * box.x0;
                const double b = intercept + slope * box.x1;
                const double extreme = quantile(aligned, lowSide(side) ? .98 : .02) + sign * step;
                found.inner = lowSide(side) ? std::min(std::max(a, b) + step, extreme)
                                            : std::max(std::min(a, b) - step, extreme);

                found.slope = slope;
                found.intercept = intercept;
            }
        }
    }
    return found;
}

bool exposedBacking(const EvidenceView &view, const Box &box, CropSide side,
                    const FoundEdge &edge) {
    if (box.last(side) <= 0 || box.first(side) >= view.photo.rows ||
        !std::isfinite(edge.position) || edge.step < 22. || edge.share < .62 || view.bgr.empty() ||
        view.bgr.type() != CV_8UC3 || view.bgr.size() != view.photo.size())
        return false;
    const int sign = inward(side);
    const int width = cvRound((edge.position - box.edge(side)) * sign);
    const int step = std::max(4, cvRound(.012 * box.size(side)));
    if (width < 2 * step || width > .13 * box.size(side))
        return false;
    const int x = cvRound(edge.position);
    const int top = std::max(0, box.first(side)), bottom = std::min(view.bgr.rows, box.last(side));
    int agree = 0, samples = 0;
    for (int i = 0; i < 96; ++i) {
        const int y = top + (2 * i + 1) * (bottom - top) / 192;
        const auto sample = [&](int offset) -> std::optional<cv::Vec3b> {
            const int a = x + sign * offset;
            if (a < 0 || a >= view.bgr.cols || !view.photo.at<uchar>(y, a))
                return std::nullopt;
            return view.bgr.at<cv::Vec3b>(y, a);
        };
        auto paper = sample(step), outer = sample(-step), far = sample(-width * 2 / 3);
        if (!paper || !outer || !far)
            continue;
        ++samples;
        const auto range = [](const cv::Vec3b &pixel) {
            return std::max({pixel[0], pixel[1], pixel[2]}) -
                   std::min({pixel[0], pixel[1], pixel[2]});
        };
        const auto different = [&](const cv::Vec3b &outside) {
            return range(outside) >= std::max(38, range(*paper) + 24) &&
                   (*paper)[1] > outside[1] + 15;
        };
        const bool white = std::min({(*far)[0], (*far)[1], (*far)[2]}) >= 250;
        agree += different(*outer) && (different(*far) || white);
    }
    return samples >= 60 && agree >= .62 * samples;
}

bool slopingRules(const cv::Mat &marks, const cv::Rect &strip) {
    const cv::Rect inside = strip & cv::Rect(cv::Point(), marks.size());
    if (inside.width < 60 || inside.height < 150)
        return false;
    std::vector<cv::Vec4f> lines;
    cv::createLineSegmentDetector()->detect(marks(inside), lines);
    std::array<std::array<int, 3>, 8> bands{};
    for (const auto &line : lines) {
        const double dx = line[2] - line[0], dy = line[3] - line[1];
        if (std::abs(dx) < std::max(20., .16 * inside.width) || std::abs(dy) > .92 * std::abs(dx))
            continue;
        const int band = std::clamp(int(4. * (line[1] + line[3]) / inside.height), 0, 7);
        const int direction = std::abs(dy) < .09 * std::abs(dx) ? 0 : (dx * dy > 0. ? 1 : 2);
        ++bands[band][direction];
    }
    int first = 8, last = -1, runs = 0, previous = 0, changes = 0;
    for (int i = 0; i < 8; ++i) {
        const auto &votes = bands[i];
        const int dominant = votes[1] > votes[2] ? 1 : 2;
        if (votes[dominant] < 3 || votes[dominant] <= votes[0] + votes[3 - dominant])
            continue;
        first = std::min(first, i);
        last = i;
        ++runs;
        if (previous && previous != dominant)
            ++changes;
        previous = dominant;
    }
    return runs >= 4 && last - first >= 4 && changes <= 1;
}

double dividedMargin(const EvidenceView &view, const Box &box, CropSide side,
                     const std::vector<cv::Rect> &staves) {
    if (horizontalSide(side) || view.photo.empty())
        return kNaN;
    const int top = std::max(0, box.first(side)),
              bottom = std::min(view.marks.rows, box.last(side));
    const double width = box.size(side);
    if (bottom - top < 160 || width < 320.)
        return kNaN;
    const int sign = inward(side);
    const double edge = box.edge(side);
    double clear = staves.empty() ? .085 * width : .28 * width;
    int rows = 0;
    for (const auto &staff : staves) {
        if (staff.width < .46 * width)
            continue;
        const double at = lowSide(side) ? staff.x : staff.br().x;
        clear = std::min(clear, (at - edge) * sign - .01 * width);
        ++rows;
    }
    if ((!staves.empty() && rows < 3) || clear < .045 * width)
        return kNaN;
    const int step = std::max(2, cvRound(.003 * width));
    int empty = 0, printed = 0, columns = 0;
    double tone = 0., gap = 0.;
    for (int d = step / 2; d < clear; d += step) {
        const int x = cvRound(edge) + sign * d;
        if (x < 0 || x >= view.marks.cols)
            return kNaN;
        int n = 0, marks = 0, light = 0;
        for (int y = top; y < bottom; y += 2) {
            if (!view.photo.at<uchar>(y, x))
                continue;
            ++n;
            marks += view.marks.at<uchar>(y, x) != 0;
            light += view.closed.at<uchar>(y, x);
        }
        if (n < .35 * (bottom - top)) {
            if (d < .03 * width && !columns)
                continue;
            return kNaN;
        }
        const double density = double(marks) / n, level = double(light) / n;
        if (density < .05 && columns >= 5 && printed >= .65 * columns) {
            gap += level;
            ++empty;
            if (empty * step >= .016 * width) {
                const int span = d - (empty - 1) * step;
                const int left = cvRound(edge) - (sign > 0 ? 0 : span);
                if ((d < .16 * width && gap / empty >= tone / columns + 7.) ||
                    (rows >= 3 && slopingRules(view.marks, {left, top, span, bottom - top})))
                    return edge + sign * (d - .5 * (empty - 1) * step);
                return kNaN;
            }
        } else {
            columns += empty + 1;
            printed += density >= .08;
            tone += gap + level;
            gap = 0.;
            empty = 0;
        }
    }
    return kNaN;
}

struct StripReading {
    double marked = 0., gap = 0.;
    double strip_end = kNaN, own_start = kNaN;
};
bool crossesPrint(const cv::Mat &marks, const Box &box, double edge) {
    const int reach = std::max(3, cvRound(.012 * (box.x1 - box.x0)));
    const int x = cvRound(edge);
    const int top = std::max(0, int(std::ceil(box.y0)));
    const int bottom = std::min(marks.rows, int(std::floor(box.y1)));
    if (x < reach || x + reach > marks.cols || top >= bottom)
        return false;
    const auto strip = marks(cv::Range(top, bottom), cv::Range(x - reach, x + reach));
    cv::Mat labels, stats, centers;
    const int n = cv::connectedComponentsWithStats(strip, labels, stats, centers, 8);
    double first = bottom - top, last = 0.;
    for (int i = 1; i < n; ++i) {
        if (stats.at<int>(i, cv::CC_STAT_WIDTH) != strip.cols ||
            stats.at<int>(i, cv::CC_STAT_HEIGHT) > 4 * reach)
            continue;
        const double y = centers.at<double>(i, 1);
        first = std::min(first, y);
        last = std::max(last, y);
    }
    return last - first > 4 * reach;
}

StripReading readStrip(const cv::Mat &marks, const Box &box, CropSide side, double inner) {
    StripReading reading;
    const bool horizontal = horizontalSide(side);
    const int across = horizontal ? marks.rows : marks.cols;
    const int sign = inward(side);
    const double size = box.size(side);
    const int skip = std::max(1, int(std::lround(.01 * size)));
    const int search = int(std::lround(.3 * size));
    const int from = int(std::lround(box.edge(side))) + (lowSide(side) ? skip : -1 - skip);
    const int to = int(std::lround(inner));
    if ((to - from) * sign <= 0)
        return reading;
    const auto at = [&](int t, int a) {
        return a >= 0 && a < across &&
               (horizontal ? marks.at<std::uint8_t>(a, t) : marks.at<std::uint8_t>(t, a)) != 0;
    };
    std::vector<double> gaps, ends, starts;
    int lines = 0, marked = 0;
    for (int t = box.first(side); t < box.last(side); ++t) {
        if (t < 0 || t >= (horizontal ? marks.cols : marks.rows))
            continue;
        ++lines;
        int innermost = -1;
        for (int a = from; a != to; a += sign)
            if (at(t, a))
                innermost = a;
        int own = -1;
        for (int a = to, n = 0; n < search; a += sign, ++n)
            if (at(t, a)) {
                own = a;
                break;
            }
        if (own >= 0)
            starts.push_back(own);
        if (innermost < 0)
            continue;
        ++marked;
        ends.push_back(innermost);
        gaps.push_back(own < 0 ? search : std::abs(own - innermost));
    }
    if (lines) {
        reading.marked = double(marked) / lines;
        reading.gap = gaps.empty() ? 0. : median(gaps);
        if (!ends.empty())
            reading.strip_end = quantile(ends, sign > 0 ? .95 : .05);
        if (!starts.empty())
            reading.own_start = quantile(starts, sign > 0 ? .05 : .95);
    }
    return reading;
}

std::optional<double> gutterColumn(const EvidenceView &view, const cv::Mat &page, CropSide side,
                                   nlohmann::json &report) {
    const cv::Rect box = cv::boundingRect(page);
    if (box.area() <= 0)
        return std::nullopt;
    std::array<int, 256> histogram{};
    int samples = 0;
    for (int y = box.y; y < box.br().y; y += 2)
        for (int x = box.x; x < box.br().x; x += 2)
            if (page.at<std::uint8_t>(y, x) && !view.marks.at<std::uint8_t>(y, x)) {
                ++histogram[view.closed.at<std::uint8_t>(y, x)];
                ++samples;
            }
    if (samples < 100)
        return std::nullopt;
    int paper = 0;
    for (int below = 0; paper < 255; ++paper) {
        below += histogram[static_cast<std::size_t>(paper)];
        if (below >= samples / 2)
            break;
    }
    cv::Mat gray;
    cv::cvtColor(view.bgr, gray, cv::COLOR_BGR2GRAY);
    const double dark_limit = .75 * paper;
    const int sign = side == CropSide::Left ? -1 : 1;
    const int band_least = std::max(3, cvRound(.004 * std::max(box.width, box.height)));
    const int outer_quarter =
        side == CropSide::Left ? box.x + box.width / 4 : box.br().x - box.width / 4;
    std::vector<int> unmarked_col(box.width, 0), dark_col(box.width, 0);
    for (int y = box.y; y < box.br().y; ++y) {
        const auto *prow = page.ptr<std::uint8_t>(y);
        const auto *mrow = view.marks.ptr<std::uint8_t>(y);
        const auto *grow = gray.ptr<std::uint8_t>(y);
        for (int x = box.x; x < box.br().x; ++x) {
            if (!prow[x] || mrow[x])
                continue;
            const int c = x - box.x;
            ++unmarked_col[c];
            dark_col[c] += grow[x] < dark_limit;
        }
    }
    int run = 0, run_start = -1;
    for (int x = box.x + box.width / 2; x >= box.x && x < box.br().x; x += sign) {
        const int c = x - box.x;
        const int unmarked = unmarked_col[c], dark = dark_col[c];
        if (unmarked >= .3 * box.height && dark >= .6 * unmarked) {
            if (!run)
                run_start = x;
            ++run;
            continue;
        }
        const bool outer =
            side == CropSide::Left ? run_start <= outer_quarter : run_start >= outer_quarter;
        if (run >= band_least && outer) {
            int covered = 0;
            for (int y = box.y; y < box.br().y; ++y)
                for (int beyond = x; beyond >= box.x && beyond < box.br().x; beyond += sign)
                    if (page.at<std::uint8_t>(y, beyond) &&
                        view.marks.at<std::uint8_t>(y, beyond)) {
                        ++covered;
                        break;
                    }
            report = {{"band_columns", run},
                      {"paper", paper},
                      {"marked_beyond", double(covered) / box.height}};
            if (covered >= .4 * box.height)
                return side == CropSide::Left ? double(run_start) + 1. : double(run_start);
        }
        run = 0;
    }
    return std::nullopt;
}

struct StripJudgement {
    double paper = 0., model_page = -1.;
    double surface = -1., surface_inside = -1.;
    int pixels = 0, unmarked = 0;
};
StripJudgement judgeStrip(const EvidenceView &view, const Box &box, CropSide side, double inner,
                          double outer, const cv::Mat &page, const cv::Mat &surface = {}) {
    StripJudgement judgement;
    const bool horizontal = horizontalSide(side);
    const int along0 = box.first(side), along1 = box.last(side);
    const double size = box.size(side);
    const int a0 = int(std::floor(std::min(inner, outer))),
              a1 = int(std::ceil(std::max(inner, outer)));
    const int sign = inward(side);
    const int b_near = int(std::lround(inner + sign * .02 * size)),
              b_far = int(std::lround(inner + sign * .08 * size));
    const auto rect = [&](int c0, int c1) {
        const int lo = std::min(c0, c1), hi = std::max(c0, c1);
        return horizontal ? cv::Rect(along0, lo, along1 - along0, hi - lo)
                          : cv::Rect(lo, along0, hi - lo, along1 - along0);
    };
    const cv::Rect frame(cv::Point(), view.bgr.size());
    const cv::Rect strip = rect(a0, a1) & frame, band = rect(b_near, b_far) & frame;
    if (strip.area() <= 0 || band.area() <= 0)
        return judgement;
    const cv::Rect both = (strip | band) & frame;
    const int k = std::max(3, cvRound(.01 * std::max(box.x1 - box.x0, box.y1 - box.y0))) | 1;
    cv::Mat closed;
    cv::morphologyEx(view.bgr(both), closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {k, k}));
    std::array<std::vector<int>, 3> channels;
    for (int y = band.y; y < band.br().y; y += 2)
        for (int x = band.x; x < band.br().x; x += 2)
            if (!view.marks.at<std::uint8_t>(y, x) && view.photo.at<std::uint8_t>(y, x)) {
                const auto &pixel = closed.at<cv::Vec3b>(y - both.y, x - both.x);
                for (int c = 0; c < 3; ++c)
                    channels[static_cast<std::size_t>(c)].push_back(pixel[c]);
            }
    if (channels[0].size() < 20)
        return judgement;
    cv::Vec3d paper;
    for (int c = 0; c < 3; ++c) {
        auto &values = channels[static_cast<std::size_t>(c)];
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        paper[c] = values[values.size() / 2];
    }
    int unmarked = 0, paper_like = 0, inside = 0, all = 0;
    for (int y = strip.y; y < strip.br().y; ++y)
        for (int x = strip.x; x < strip.br().x; ++x) {
            if (!view.photo.at<std::uint8_t>(y, x))
                continue;
            ++all;
            if (!page.empty() && page.at<std::uint8_t>(y, x))
                ++inside;
            if (view.marks.at<std::uint8_t>(y, x))
                continue;
            ++unmarked;
            const auto &pixel = closed.at<cv::Vec3b>(y - both.y, x - both.x);
            paper_like += std::abs(pixel[0] - paper[0]) <= 30. &&
                          std::abs(pixel[1] - paper[1]) <= 30. &&
                          std::abs(pixel[2] - paper[2]) <= 30.;
        }
    judgement.pixels = all;
    judgement.unmarked = unmarked;
    judgement.paper = unmarked ? double(paper_like) / unmarked : 0.;
    if (!page.empty() && all)
        judgement.model_page = double(inside) / all;
    if (!surface.empty()) {
        judgement.surface = cv::mean(surface(strip))[0] / 255.;
        judgement.surface_inside = cv::mean(surface(band))[0] / 255.;
    }
    return judgement;
}

bool rulingAtCut(const EvidenceView &view, const Box &row, CropSide side, double from,
                 double pitch) {
    if (view.marks.empty() || horizontalSide(side))
        return false;
    const auto &grid = view.grid;
    const int x = cvRound(grid.pixel({from, 0.}).x);
    const int dx = std::max(1, cvRound(.12 * pitch * grid.ppu));
    if (x - dx < 0 || x + dx >= view.marks.cols)
        return false;
    const int low = std::max(0, cvRound(grid.pixel({0., row.y0 - .3 * pitch}).y));
    const int high = std::min(view.marks.rows, cvRound(grid.pixel({0., row.y1 + .3 * pitch}).y));
    const int gap = std::max(2, cvRound(.6 * grid.ppu * pitch));
    int hits = 0, last = low - gap;
    for (int y = low; y < high; ++y) {
        const auto *line = view.marks.ptr<uchar>(y);
        if (line[x - dx] && line[x] && line[x + dx]) {
            if (y - last >= gap)
                ++hits;
            last = y;
        }
    }
    return hits >= 3;
}

bool rulingContinues(const EvidenceView &view, const Box &row, CropSide side, double from,
                     double pitch) {
    const double space = view.grid.ppu * pitch;
    if (view.bgr.empty() || space < 4.)
        return false;
    const int sign = inward(side);
    const double a = from + sign * .6 * pitch, b = row.edge(side) + sign * .25 * pitch;
    const auto low = view.grid.pixel({std::min(a, b), row.y0 - .85 * pitch});
    const auto high = view.grid.pixel({std::max(a, b), row.y1 + .85 * pitch});
    const cv::Rect area(cv::Point(cvFloor(low.x), cvFloor(low.y)),
                        cv::Point(cvCeil(high.x), cvCeil(high.y)));
    if ((area & cv::Rect({}, view.bgr.size())) != area || area.width < space ||
        (!view.photo.empty() && cv::countNonZero(view.photo(area)) < .98 * area.area()))
        return false;
    cv::Mat gray;
    cv::cvtColor(view.bgr(area), gray, cv::COLOR_BGR2GRAY);
    const int delta = cvRound(.45 * space);
    const int half = std::max(1, cvRound(.19 * space));
    for (int direction : {1, -1}) {
        int stripes = 0, last = -gray.rows;
        for (int y = delta + half; y < gray.rows - delta - half; ++y) {
            int hits = 0, misses = 0;
            for (int x = 0; x < gray.cols; ++x) {
                bool supported = false;
                for (int j = y - half; j <= y + half; ++j) {
                    const int above = gray.at<uchar>(j - delta, x),
                              below = gray.at<uchar>(j + delta, x);
                    const int v = gray.at<uchar>(j, x);
                    if (direction * (above - v) > 18 && direction * (below - v) > 18) {
                        supported = true;
                        break;
                    }
                }
                hits += supported;
                misses = supported ? 0 : misses + 1;
                if (misses > .8 * space)
                    break;
            }
            if (hits < .73 * gray.cols || misses > .8 * space)
                continue;
            if (y - last > .35 * space && ++stripes >= 3)
                return true;
            last = y;
        }
    }
    return false;
}

double parallelRules(const cv::Mat &marks, double edge, double space, int sign) {
    cv::Mat density;
    cv::reduce(marks, density, 1, cv::REDUCE_AVG, CV_32F);
    const int tolerance = std::max(1, cvRound(.2 * space));
    const auto along = [&](int distance) {
        return sign > 0 ? distance : marks.rows - 1 - distance;
    };
    for (int y = 0; y < marks.rows - 2 * space && sign * (edge - along(y)) > 0.; ++y) {
        if (density.at<float>(along(y)) < 64.)
            continue;
        int hits = 1;
        for (int line = 1; line < 5; ++line) {
            const int next = y + cvRound(line * space);
            if (next + tolerance >= marks.rows)
                break;
            for (int d = -tolerance; d <= tolerance; ++d)
                if (density.at<float>(along(next + d)) >= 64.) {
                    ++hits;
                    break;
                }
        }
        if (hits >= 3)
            return along(y) - sign * .5 * space;
    }
    return edge;
}

double outerNotation(const EvidenceView &view, const Box &row, CropSide side, double edge,
                     double pitch) {
    const auto &grid = view.grid;
    const double space = pitch * grid.ppu;
    const int sign = inward(side);
    const double base = row.edge(side);
    if (view.marks.empty() || space < 3. || sign * (base - edge) > 7. * pitch)
        return edge;
    const double other = base - sign * 12. * pitch;
    const auto a = grid.pixel({row.x0 - 5. * pitch, std::min(base, other)});
    const auto b = grid.pixel({row.x1 + 5. * pitch, std::max(base, other)});
    const cv::Rect area =
        cv::Rect(cv::Point(cvFloor(a.x), cvFloor(a.y)), cv::Point(cvCeil(b.x), cvCeil(b.y))) &
        cv::Rect({}, view.marks.size());
    if (area.empty())
        return edge;
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(view.marks(area), labels, stats, centers, 8);
    const double boundary = grid.pixel({0., edge}).y - area.y;
    const double ruling = parallelRules(view.marks(area), boundary, space, sign);
    double limit = ruling == boundary ? edge : grid.flat({0., area.y + ruling}).y;
    for (int i = 1; i < count; ++i) {
        const int *s = stats.ptr<int>(i);
        const int w = s[cv::CC_STAT_WIDTH], h = s[cv::CC_STAT_HEIGHT];
        if (h < .45 * space || h > 6. * space || w < .15 * space ||
            s[cv::CC_STAT_AREA] < .2 * space * space)
            continue;
        const int x = s[cv::CC_STAT_LEFT], y = s[cv::CC_STAT_TOP];
        if ((sign > 0 && !y) || (sign < 0 && y + h == area.height))
            continue;
        const double at = grid.flat({0., double(area.y + y + (sign > 0 ? 0 : h))}).y;
        if (sign * (limit - at) <= 0.)
            continue;
        const double centre = grid.flat({area.x + x + .5 * w, 0.}).x;
        const double relative = (centre - row.x0) / (row.x1 - row.x0);
        const double density = double(s[cv::CC_STAT_AREA]) / (w * h);
        const bool near_end = relative < .08 || relative > .92 || std::abs(relative - .5) < .04;
        const bool folio = near_end && h >= 1.15 * space && h < 3.5 * space && w >= .2 * h &&
                           w < 1.3 * h && density > .12 && density < .72 && x > 0 &&
                           x + w < area.width && !view.closed.empty() && !view.bgr.empty();
        const bool arc = w >= 16. * space && w < .6 * area.width && h >= space && density < .25 &&
                         s[cv::CC_STAT_AREA] > w && sign * (base - at) <= 6. * pitch;
        if (!folio && !arc &&
            (w > 16. * space || centre < row.x0 - pitch || centre > row.x1 + pitch ||
             sign * (at - edge) + h / grid.ppu < -2. * pitch))
            continue;
        if (!view.closed.empty()) {
            const cv::Rect mark(area.x + x, area.y + y, w, h);
            const int depth = std::max(1, cvRound(.4 * space));
            const cv::Rect outside(mark.x, sign > 0 ? mark.y - depth : mark.br().y, w, depth);
            const cv::Rect inside(mark.x, sign > 0 ? mark.br().y : mark.y - depth, w, depth);
            if (outside.y >= 0 && outside.br().y <= view.closed.rows && inside.y >= 0 &&
                inside.br().y <= view.closed.rows) {
                const double outer = cv::mean(view.closed(outside))[0];
                const double inner = cv::mean(view.closed(inside))[0];
                if (outer < 90. && inner > outer + 30.)
                    continue;
                if (folio && sign * (at - edge) + h / grid.ppu < -2. * pitch &&
                    (std::min(outer, inner) < 100. ||
                     std::min(outer, inner) - cv::mean(view.bgr(mark), view.marks(mark))[1] < 55.))
                    continue;
            }
        }
        limit = at - sign * .45 * pitch;
    }
    return limit;
}

std::optional<double> marginLetters(const EvidenceView &view, const Box &crop, double pitch) {
    const auto &grid = view.grid;
    const double space = pitch * grid.ppu;
    const auto edge = grid.pixel({crop.x0, crop.y0});
    const auto bottom = grid.pixel({crop.x0, crop.y1});
    const int width = cvCeil(8. * space);
    const auto area =
        cv::Rect(cvFloor(edge.x) - width, cvFloor(edge.y), 2 * width, cvCeil(bottom.y - edge.y)) &
        cv::Rect({}, view.marks.size());
    if (area.width < 1.5 * width || area.height < 10. * space)
        return {};
    const int cut = cvRound(edge.x) - area.x;
    cv::Mat words, labels, stats, centers;
    const int gap = std::max(1, cvRound(.8 * space));
    cv::morphologyEx(view.marks(area), words, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {gap | 1, 1}));
    const int count = cv::connectedComponentsWithStats(words, labels, stats, centers, 8);
    std::vector<cv::Rect> parts;
    for (int i = 1; i < count; ++i) {
        const auto *s = stats.ptr<int>(i);
        const cv::Rect box(s[0], s[1], s[2], s[3]);
        if (box.x <= 0 || box.x > cut - .3 * space || box.br().x < cut + .3 * space ||
            box.height < .8 * space || box.height > 4.5 * space || box.width < 1.25 * space ||
            s[cv::CC_STAT_AREA] < .6 * space * space)
            continue;
        parts.push_back(box);
    }
    int left = cut;
    for (const auto &a : parts)
        for (const auto &b : parts) {
            const double dy = b.y - a.br().y;
            if (dy >= 0. && dy < 6. * space && std::abs(a.x - b.x) < 3. * space)
                left = std::min({left, a.x, b.x});
        }
    if (left == cut)
        return {};
    return grid.flat({area.x + left - .55 * space, 0.}).x;
}

std::optional<double> labelColumn(const EvidenceView &view, const std::vector<Box> &rows,
                                  const Box &crop, double pitch) {
    const auto &grid = view.grid;
    const double space = grid.ppu * pitch;
    if (rows.size() < 5 || view.marks.empty() || space < 2.5)
        return {};
    std::vector<double> starts;
    double top = crop.y1, bottom = crop.y0;
    for (const auto &row : rows) {
        starts.push_back(row.x0);
        top = std::min(top, row.y0);
        bottom = std::max(bottom, row.y1);
    }
    const double start = median(starts);
    const double reach = std::min(16. * pitch, .15 * (crop.x1 - crop.x0));
    if (start - crop.x0 > reach || crop.x0 - start > pitch)
        return {};
    const auto a = grid.pixel({start - reach, top - pitch});
    const auto b = grid.pixel({start - .35 * pitch, bottom + pitch});
    const auto area =
        cv::Rect(cv::Point(cvFloor(a.x), cvFloor(a.y)), cv::Point(cvCeil(b.x), cvCeil(b.y))) &
        cv::Rect({}, view.marks.size());
    if (area.width < 5. * space || area.height < 16. * space)
        return {};
    cv::Mat words, labels, stats, centres;
    const int width = std::max(3, cvRound(.85 * space) | 1);
    cv::morphologyEx(view.marks(area), words, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {width, 1}));
    const int count = cv::connectedComponentsWithStats(words, labels, stats, centres, 8);
    std::vector<cv::Rect> lines;
    for (int i = 1; i < count; ++i) {
        const auto *part = stats.ptr<int>(i);
        const cv::Rect line(part[0], part[1], part[2], part[3]);
        if (!line.x || line.height < .85 * space || line.height > 3.8 * space ||
            line.width < 1.9 * space || line.width < 1.2 * line.height ||
            area.width - line.br().x > 6. * space || line.y == 0 || line.br().y == area.height)
            continue;
        const double density = double(cv::countNonZero(view.marks(area)(line))) / line.area();
        if (density < .11 || density > .77)
            continue;
        const double y = grid.flat({0., area.y + line.y + .5 * line.height}).y;
        if (std::any_of(rows.begin(), rows.end(), [&](const Box &row) {
                return std::abs(row.x0 - start) < 1.5 * pitch && y >= row.y0 - 4. * pitch &&
                       y <= row.y1 + 4. * pitch;
            }))
            lines.push_back(line);
    }
    int left = area.width;
    for (const auto &line : lines) {
        int aligned = 0;
        int low = line.y, high = line.y;
        for (const auto &other : lines) {
            if (std::abs(line.br().x - other.br().x) > 1.6 * space ||
                std::abs(line.height - other.height) > space)
                continue;
            low = std::min(low, other.y);
            high = std::max(high, other.y);
            ++aligned;
        }
        if (aligned >= 3 && high - low > 10. * space)
            left = std::min(left, line.x);
    }
    const double at = grid.flat({area.x + left - .5 * space, 0.}).x;
    if (left == area.width || at >= crop.x0)
        return {};
    return at;
}

std::optional<double> instrumentLabels(const EvidenceView &view, const std::vector<Box> &rows,
                                       const Box &crop, double pitch) {
    if (view.marks.empty() || rows.size() < 5 || pitch * view.grid.ppu < 3.)
        return {};
    std::vector<double> starts;
    for (const auto &row : rows)
        starts.push_back(row.x0);
    const double start = median(starts);
    if (start - crop.x0 > 9. * pitch) {
        const auto letters = marginLetters(view, crop, pitch);
        if (letters) {
            const auto frame = boxOnGrid(
                view.grid, cv::Rect2d(crop.x0, crop.y0, crop.x1 - crop.x0, crop.y1 - crop.y0));
            const auto side = sheetProfile(view, frame, CropSide::Left);
            if (side.table.share >= .65 && side.table.outer > view.grid.pixel({*letters, 0.}).x &&
                side.table.outer < frame.x0 + .025 * frame.size(CropSide::Left))
                return {};
        }
        return letters;
    }
    if (crop.x0 - start > pitch)
        return {};
    const auto &grid = view.grid;
    const double space = pitch * grid.ppu;
    const double reach = std::min(14. * pitch, .14 * (crop.x1 - crop.x0));
    const int left = std::max(0, cvFloor(grid.pixel({start - reach, 0.}).x));
    const int right = std::min(view.marks.cols, cvCeil(grid.pixel({start - .25 * pitch, 0.}).x));
    if (right - left < 4. * space)
        return {};
    std::vector<cv::Rect> labels;
    for (const auto &row : rows) {
        if (std::abs(row.x0 - start) > pitch || row.y0 < crop.y0 || row.y1 > crop.y1)
            continue;
        const double middle = grid.pixel({0., .5 * (row.y0 + row.y1)}).y;
        const cv::Rect strip =
            cv::Rect(left, cvFloor(middle - 3. * space), right - left, cvCeil(6. * space)) &
            cv::Rect({}, view.marks.size());
        if (strip.empty())
            continue;
        cv::Mat components, stats, centres;
        const int count =
            cv::connectedComponentsWithStats(view.marks(strip), components, stats, centres, 8);
        std::vector<cv::Rect> letters;
        for (int i = 1; i < count; ++i) {
            const auto *part = stats.ptr<int>(i);
            const cv::Rect glyph(strip.x + part[0], strip.y + part[1], part[2], part[3]);
            if (glyph.x <= left || glyph.height < .65 * space || glyph.height > 3.7 * space ||
                glyph.width < .18 * space || glyph.width > 4. * space ||
                glyph.width > 2.25 * glyph.height ||
                std::abs(glyph.y + .5 * glyph.height - middle) > 1.8 * space ||
                part[cv::CC_STAT_AREA] < .10 * space * space)
                continue;
            letters.push_back(glyph);
        }
        std::sort(letters.begin(), letters.end(),
                  [](const auto &a, const auto &b) { return a.x > b.x; });
        cv::Rect line;
        int joined = 0;
        for (const auto &letter : letters) {
            if (line.empty() && right - letter.br().x > 5. * space)
                break;
            if (!line.empty() && (line.x - letter.br().x > 1.6 * space || letter.y > line.br().y ||
                                  letter.br().y < line.y))
                break;
            line |= letter;
            ++joined;
        }
        if (joined >= 2 && line.width >= 1.65 * space)
            labels.push_back(line);
    }
    if (labels.size() < 3 || 4 * labels.size() < rows.size())
        return {};
    std::vector<double> ends;
    for (const auto &label : labels)
        ends.push_back(label.br().x);
    const double end = median(ends);
    int aligned = 0;
    double outer = crop.x0;
    for (const auto &label : labels)
        if (std::abs(label.br().x - end) < 2. * space) {
            ++aligned;
            outer = std::min(outer, grid.flat({double(label.x), 0.}).x - .55 * pitch);
        }
    if (aligned < 3 || outer >= crop.x0)
        return {};
    return outer;
}

std::optional<double> cutBracket(const EvidenceView &view, const std::vector<Box> &rows, double at,
                                 double pitch) {
    const auto &grid = view.grid;
    const int x = cvRound(grid.pixel({at, 0.}).x);
    const double space = pitch * grid.ppu;
    if (view.marks.empty() || space < 3.)
        return {};
    const int radius = cvCeil(2.1 * space);
    const cv::Rect strip =
        cv::Rect(x - radius, 0, 2 * radius + 1, view.marks.rows) & cv::Rect({}, view.marks.size());
    if (strip.empty())
        return {};
    cv::Mat labels, stats, centres;
    const int count =
        cv::connectedComponentsWithStats(view.marks(strip), labels, stats, centres, 8);
    double limit = at;
    for (int i = 1; i < count; ++i) {
        const auto *part = stats.ptr<int>(i);
        const int left = strip.x + part[0], right = left + part[2];
        if (left >= x || right < x || left <= strip.x || right >= strip.br().x ||
            part[3] < 5. * space || part[3] > 22. * space || part[2] < .22 * space ||
            part[2] > 1.9 * space || part[2] * 3 > part[3])
            continue;
        for (const auto &row : rows) {
            const auto start = grid.pixel({row.x0, .5 * (row.y0 + row.y1)});
            if (cvRound(start.x) >= right && start.x - right < 2. * space && part[1] < start.y &&
                part[1] + part[3] > start.y) {
                limit = std::min(limit, grid.flat({double(left), 0.}).x - .35 * pitch);
                break;
            }
        }
    }
    if (limit < at)
        return limit;
    return {};
}

std::optional<double> paperSeam(const EvidenceView &view, const Box &box, CropSide side, double to,
                                double pitch) {
    const int sign = inward(side);
    const auto &paper = view.closed;
    const bool vertical = horizontalSide(side);
    const int extent = vertical ? paper.rows : paper.cols;
    const int span = vertical ? paper.cols : paper.rows;
    const int reach = std::max(2, cvRound(.3 * pitch));
    const int y0 = std::max(0, box.first(side)), y1 = std::min(span, box.last(side));
    if (y1 - y0 < 100)
        return {};
    const int stride = std::max(1, (y1 - y0) / 120);
    std::array<std::vector<double>, 2> points;
    for (int y = y0; y < y1; y += stride) {
        const auto value = [&](int x) {
            return vertical ? paper.at<uchar>(x, y) : paper.at<uchar>(y, x);
        };
        int strongest = 0, first = 0, last = 0;
        for (int x = cvRound(box.edge(side)); sign * (x - to) >= -1.8 * pitch; x -= sign) {
            if (x - reach < 0 || x + reach >= extent)
                continue;
            const int drop = int(value(x + sign * reach)) - value(x - sign * reach);
            if (std::abs(drop) > std::abs(strongest)) {
                strongest = drop;
                first = last = x;
            } else if (drop == strongest && std::abs(x - first) <= 2 * reach)
                last = x;
        }
        if (std::abs(strongest) >= 13)
            points[strongest > 0].push_back(.5 * (first + last));
    }
    for (auto &edge : points) {
        if (edge.size() * stride <= .65 * (y1 - y0))
            continue;
        const double center = median(edge);
        edge.erase(std::remove_if(edge.begin(), edge.end(),
                                  [&](double x) { return std::abs(x - center) > 2. * pitch; }),
                   edge.end());
        if (edge.size() * stride <= .6 * (y1 - y0))
            continue;
        std::sort(edge.begin(), edge.end());
        return edge[sign > 0 ? 3 * edge.size() / 4 : edge.size() / 4] + sign;
    }
    return {};
}
int backingInset(const EvidenceView &view, const Box &box, CropSide side,
                 const std::vector<cv::Rect2d> &staves) {
    const bool h = horizontalSide(side);
    const int sign = inward(side);
    const int edge = cvRound(box.edge(side)) - (sign < 0);
    const int first = std::max(0, cvCeil(h ? box.x0 : box.y0));
    const int last = std::min(h ? view.bgr.cols : view.bgr.rows, cvFloor(h ? box.x1 : box.y1));
    const int extent = h ? view.bgr.rows : view.bgr.cols;
    const int range = cvRound(.085 * box.size(side));
    int safe = cvRound(.045 * box.size(side));
    if (last - first < 200 || range < 16 || std::min(edge - sign * 4, edge + sign * range) < 0 ||
        std::max(edge - sign * 4, edge + sign * range) >= extent)
        return 0;
    for (const auto &staff : staves) {
        const double limit = boxOnGrid(view.grid, staff).edge(side);
        safe = std::min(safe, cvFloor(sign * (limit - box.edge(side)) - 3));
    }
    if (safe < 2)
        return 0;
    int end = 0, run = 0, previous = 0, longest = 0, missing = 0;
    std::vector<int> support(last - first);
    for (int t = first; t < last; ++t) {
        const auto point = [&](int d) {
            const int u = edge + sign * d;
            return h ? cv::Point(t, u) : cv::Point(u, t);
        };
        const auto color = [&](int d) { return view.bgr.at<cv::Vec3b>(point(d)); };
        const auto dark = [&](int d) {
            const auto c = color(d);
            return c[1] < 84 && c[2] < 115 && c[0] < 110;
        };
        if (!view.photo.at<uchar>(point(0))) {
            ++missing;
            run = previous = 0;
            continue;
        }
        int depth = 0;
        if (view.photo.at<uchar>(point(-4)) && dark(-4) && dark(-2) && dark(0)) {
            while (depth < range && color(depth)[1] < 104)
                ++depth;
            if (depth == range || !view.photo.at<uchar>(point(depth)) ||
                color(depth)[1] - color(0)[1] < 38)
                depth = 0;
        }
        support[t - first] = depth;
        if (!h && !depth && safe > 8) {
            const auto red = [&](int d) {
                const auto c = color(d);
                return c[2] - c[1] > 16 && c[2] - c[0] > 17 && c[1] < 134;
            };
            const auto in = color(safe);
            if (red(0) && red(4) && red(8) && in[1] > 115 && std::abs(in[2] - in[0]) < 12 &&
                in[1] - color(0)[1] > 32) {
                depth = 8;
                while (depth < safe && (red(depth) || color(depth)[1] < in[1] - 38))
                    ++depth;
            }
        }
        if (depth) {
            longest = std::max(longest, ++run);
            if (run >= 3)
                end = std::max(end, std::min(previous, depth));
        } else
            run = 0;
        previous = depth;
    }
    if (longest < std::max(7, (last - first) / 200) || end < 3 || missing > .08 * (last - first))
        return 0;
    safe = std::min(end + 2, safe);
    const int width = std::min(range, safe + 22);
    const int low = sign > 0 ? edge : edge + 1 - width;
    const cv::Rect strip =
        h ? cv::Rect(first, low, last - first, width) : cv::Rect(low, first, width, last - first);
    cv::Mat labels, stats, centers;
    cv::Mat marks = view.marks(strip).clone();
    for (int t = 0; t < last - first; ++t) {
        if (!support[t])
            continue;
        const int depth = std::min(width, support[t] + 3);
        for (int k = 0; k < depth; ++k) {
            const int u = sign > 0 ? k : width - 1 - k;
            marks.at<uchar>(h ? cv::Point(t, u) : cv::Point(u, t)) = 0;
        }
    }
    if (!h && longest > .5 * (last - first) && safe >= 20) {
        cv::Mat green;
        cv::extractChannel(view.bgr(strip), green, 1);
        marks.setTo(0, green >= 85);
    }
    const int n = cv::connectedComponentsWithStats(marks, labels, stats, centers);
    for (int i = 1; i < n; ++i) {
        const int *s = stats.ptr<int>(i);
        const int along = s[h ? 2 : 3], across = s[h ? 3 : 2];
        const int near = sign > 0 ? s[h ? 1 : 0] : width - s[h ? 1 : 0] - across;
        if (s[4] < 18 || along < 2 || across < 2)
            continue;
        if (longest > .12 * (last - first) && across <= 3 && along > 3 * across && s[4] < 40) {
            const cv::Rect rect(s[0], s[1], s[2], s[3]);
            if (cv::mean(view.bgr(strip)(rect), labels(rect) == i)[1] > 140.)
                continue;
        }
        safe = std::min(safe, near - 6);
    }
    return std::max(0, safe);
}
} // namespace

std::vector<SideCorrection> staffCropLimits(const cv::Rect2d &box, const cv::Rect2d &page,
                                            const std::vector<cv::Rect2d> &staves,
                                            std::optional<CropSide> facing, bool tight,
                                            const EvidenceView &view) {
    std::vector<SideCorrection> limits;
    if (box.empty() || page.empty() || staves.size() < 3)
        return limits;
    const auto bounds = [](const cv::Rect2d &r) { return Box{r.x, r.y, r.br().x, r.br().y}; };
    const auto crop = bounds(box), sheet = bounds(page);
    std::vector<double> heights;
    std::vector<Box> rows;
    for (const auto &staff : staves) {
        const double overlap = std::min(staff.br().x, box.br().x) - std::max(staff.x, box.x);
        if (!(staff.width > .22 * box.width && overlap > .72 * staff.width &&
              staff.height > .003 * box.height && staff.height < .065 * box.height &&
              staff.width > 5. * staff.height && staff.y >= page.y && staff.br().y <= page.br().y))
            continue;
        heights.push_back(staff.height);
        rows.push_back(bounds(staff));
    }
    if (rows.size() < 3)
        return limits;
    const double height = median(std::move(heights));
    rows.erase(std::remove_if(rows.begin(), rows.end(),
                              [&](const Box &row) {
                                  return row.y1 - row.y0 < .75 * height ||
                                         row.y1 - row.y0 > 1.4 * height;
                              }),
               rows.end());
    if (rows.size() < 3)
        return limits;
    for (const auto side : kCropSides) {
        if (side == facing && view.marks.empty())
            continue;
        const bool vertical = horizontalSide(side);
        const int sign = inward(side);
        const double from = crop.edge(side);
        const double pitch = .25 * height;
        std::vector<double> ends;
        if (!vertical)
            for (const auto &row : rows)
                ends.push_back(row.edge(side));
        const double aligned_end = vertical ? from : median(std::move(ends));
        double to = from;
        int support = 0;
        for (const auto &row : rows) {
            const double at = row.edge(side);
            const double outside = sign * (from - at);
            const double clearance = !tight ? .08 : vertical ? 1.5 : .25;
            if (outside < -clearance * pitch || outside > .16 * crop.size(side) ||
                sign * (at - sheet.edge(side)) < 0.)
                continue;
            int matches = 0;
            bool neighbor = false;
            for (const auto &other : rows) {
                const double gap = std::abs(other.y0 - row.y0);
                if (gap < .85 * height)
                    continue;
                const double overlap = std::min(row.x1, other.x1) - std::max(row.x0, other.x0);
                if (overlap < .65 * std::min(row.x1 - row.x0, other.x1 - other.x0))
                    continue;
                if (vertical || std::abs(other.edge(side) - at) <= 3. * pitch)
                    ++matches;
                const bool crossing =
                    outside < height && gap < .25 * box.height &&
                    (overlap > .85 * std::max(row.x1 - row.x0, other.x1 - other.x0) ||
                     (vertical && std::abs(row.x0 - other.x0) < height && row.x1 < other.x1));
                if ((gap < 6. * height || crossing) && sign * (other.edge(side) - from) > 0.)
                    neighbor = true;
            }
            if (vertical && (!neighbor || matches < 2))
                continue;
            if (!vertical && (side == facing || matches == 0)) {
                const bool aligned = matches >= 3 && outside >= 0. &&
                                     outside <= (matches >= 6 ? .75 : .15) * pitch &&
                                     rulingAtCut(view, row, side, from + sign * .5 * pitch, pitch);
                const bool crosses = tight && outside > 0. && outside <= 1.5 * pitch &&
                                     rulingAtCut(view, row, side, from, pitch);
                const bool continuous =
                    side != facing && outside > pitch && outside < 9. * pitch &&
                    (outside < 2. * pitch || (aligned_end - at) * sign < 10. * pitch) &&
                    rulingContinues(view, row, side, from, pitch);
                if (!neighbor || !(aligned || crosses || continuous))
                    continue;
            }
            const double pad = vertical ? (tight ? 3.75 : 2.25) : tight && side != facing ? .8 : .4;
            const double step = std::min(pad * pitch, sign * (at - sheet.edge(side)));
            if (sign * (to - at) + step > 0.) {
                to = at - sign * step;
                support = matches;
            }
        }
        nlohmann::json reason = {{"support", support}, {"pitch_flat", pitch}};
        if (vertical) {
            const auto &outer =
                *std::min_element(rows.begin(), rows.end(), [&](const Box &a, const Box &b) {
                    return sign * (a.edge(side) - b.edge(side)) < 0.;
                });
            if (sign * (outer.edge(side) - from) >= 0. || to != from) {
                const double edge = sign * (outer.edge(side) - to) < 3.75 * pitch && to != from
                                        ? outer.edge(side) - sign * 3.75 * pitch
                                        : to;
                const double needed = outerNotation(view, outer, side, edge, pitch);
                if (needed != edge && sign * (needed - sheet.edge(side)) >= 0.) {
                    to = needed;
                    reason["notation"] = to;
                }
            }
        }
        if (tight && side == CropSide::Left && side != facing) {
            if (const auto bracket = cutBracket(view, rows, to, pitch);
                bracket && *bracket >= sheet.x0) {
                to = *bracket;
                reason["bracket"] = to;
            }
        }
        if (side == CropSide::Left && side != facing) {
            const auto labels = instrumentLabels(view, rows, crop, pitch);
            const auto column = labelColumn(view, rows, crop, pitch);
            if (column && *column < to && *column >= sheet.x0) {
                to = *column;
                reason["label_column"] = to;
            }
            if (labels && *labels < to && *labels >= sheet.x0) {
                to = *labels;
                reason["instrument_labels"] = to;
            }
        }
        if (to == from)
            continue;
        if (tight && !view.bgr.empty() && !view.photo.empty() && !view.marks.empty()) {
            const auto frame = boxOnGrid(view.grid, box);
            const double inner = frame.edge(side);
            const double outer = inner + (to - from) * view.grid.ppu;
            const double area = std::abs(outer - inner) * (frame.last(side) - frame.first(side));
            const auto strip = judgeStrip(view, frame, side, inner, outer, {});
            const bool through =
                !vertical && std::any_of(rows.begin(), rows.end(), [&](const Box &row) {
                    return sign * (from - row.edge(side)) > pitch &&
                           rulingAtCut(view, row, side, from, pitch) &&
                           rulingAtCut(view, row, side, from - sign * pitch, pitch);
                });
            if (!through && strip.pixels >= std::max(100., .85 * area) && strip.paper < .1 &&
                strip.unmarked > .975 * strip.pixels)
                continue;
            if (side == facing && (strip.paper < .75 || strip.pixels < .8 * area))
                continue;
            const bool reaches_staff =
                vertical && std::any_of(rows.begin(), rows.end(), [&](const Box &row) {
                    return sign * (from - row.edge(side)) > 0.;
                });
            if (!through && !reaches_staff) {
                const auto seam = paperSeam(view, frame, side, outer, pitch * view.grid.ppu);
                if (seam) {
                    const double limit = from + (*seam - inner) / view.grid.ppu;
                    if (sign * (limit - from) >= 0.)
                        continue;
                    if (sign * (limit - to) > 0.)
                        to = limit;
                    reason["paper_seam"] = limit;
                }
            }
        }
        limits.push_back({side, "staff extent", from, to, "aligned staves reach the crop", reason});
    }
    if (tight && view.bgr.type() == CV_8UC3 && !view.bgr.empty() &&
        view.photo.size() == view.bgr.size() && view.photo.type() == CV_8U &&
        view.marks.size() == view.bgr.size() && view.marks.type() == CV_8U) {
        Box frame = boxOnGrid(view.grid, box);
        for (const auto side : {CropSide::Top, CropSide::Bottom, CropSide::Left, CropSide::Right}) {
            if (std::any_of(limits.begin(), limits.end(),
                            [&](const auto &limit) { return limit.side == side; }))
                continue;
            const int inset = backingInset(view, frame, side, staves);
            if (inset < 2)
                continue;
            const double from = crop.edge(side);
            const double to = from + inward(side) * inset / view.grid.ppu;
            frame.set(side, frame.edge(side) + inward(side) * inset);
            limits.push_back({side,
                              "exposed backing",
                              from,
                              to,
                              "backing reaches inside a blank margin",
                              {{"backing_inset", inset}}});
        }
    }
    return limits;
}
CropChecks checkCrop(const EvidenceView &view, const cv::Rect2d &box_flat,
                     const CheckInputs &inputs, const std::vector<Evidence> &models,
                     const CropCheckRules &rules) {
    CropChecks checks;
    if (view.bgr.empty())
        return checks;
    const FlatGrid &grid = view.grid;
    const Box original = boxOnGrid(grid, box_flat);
    Box box = original;
    const auto toFlat = [&](CropSide side, double at) {
        const double pixel = lowSide(side) ? at : at - 1.;
        return horizontalSide(side) ? grid.origin.y + pixel / grid.ppu
                                    : grid.origin.x + pixel / grid.ppu;
    };
    const auto percent = [&](CropSide side, double pixels) {
        return pixels / std::max(1., box.size(side)) * 100.;
    };
    const cv::Mat page = polygonOnGrid(inputs.page, grid);
    const double page_area = cv::countNonZero(page);
    std::vector<cv::Rect> staves;
    for (const auto &flat_box : inputs.staves) {
        const cv::Rect rect = rectOnGrid(grid, flat_box);
        if (rect.area() > 0)
            staves.push_back(rect);
    }
    const Evidence *sam = nullptr, *docaligner = nullptr, *text = nullptr;
    for (const auto &evidence : models) {
        if (evidence.source == "sam2")
            sam = &evidence;
        else if (evidence.source == "docaligner")
            docaligner = &evidence;
        else if (evidence.source == "ppocrv5")
            text = &evidence;
    }
    cv::Mat sam_mask, docaligner_mask, surface;
    if (sam && sam->available) {
        if (const auto *region = sam->region("page"))
            sam_mask = region->mask.clone();
        if (const auto *region = sam->region("surface"))
            surface = region->mask;
    }
    if (docaligner && docaligner->available)
        if (const auto *region = docaligner->region("page"))
            docaligner_mask = region->mask.clone();
    if (!inputs.beyond_folds.empty()) {
        if (!sam_mask.empty())
            sam_mask.setTo(0, inputs.beyond_folds);
        if (!docaligner_mask.empty())
            docaligner_mask.setTo(0, inputs.beyond_folds);
    }
    std::string unsure;
    const double sam_area = sam_mask.empty() ? 0. : cv::countNonZero(sam_mask);
    if (sam_area <= 0.)
        unsure = "no SAM 2 page";
    else if (docaligner_mask.empty())
        unsure = "no DocAligner quadrilateral";
    else if (docaligner->report.value("least_peak", 0.) < rules.low_peak)
        unsure = "DocAligner's corners unsure";
    else if (sam->report.value("parts", 1) > 1)
        unsure = "SAM 2's page in several parts";
    else if (page_area > 0. &&
             (sam_area < rules.least_area * page_area || sam_area * rules.least_area > page_area))
        unsure = "SAM 2's page not the page's size";
    checks.report["models_sure"] = unsure.empty();
    if (!unsure.empty())
        checks.report["models_unsure"] = unsure;
    std::array<std::vector<float>, 4> sam_profiles, docaligner_profiles;
    for (const auto side : kCropSides) {
        const auto s = static_cast<std::size_t>(side);
        if (!sam_mask.empty())
            sam_profiles[s] = sideProfile(sam_mask, side);
        if (!docaligner_mask.empty())
            docaligner_profiles[s] = sideProfile(docaligner_mask, side);
    }
    const auto modelEdge = [&](CropSide side, bool outer = false) {
        const auto s = static_cast<std::size_t>(side);
        if (!unsure.empty() || !sam->side(side) || !(sam->side(side)->confidence > 0.))
            return kNaN;
        const double a = edgeOf(sam_profiles[s], box, side, outer),
                     b = edgeOf(docaligner_profiles[s], box, side, outer);
        if (!std::isfinite(a) || !std::isfinite(b) || percent(side, std::abs(a - b)) > rules.band)
            return kNaN;
        return a;
    };
    const auto correct = [&](CropSide side, double to, const std::string &check,
                             const std::string &because, nlohmann::json evidence) {
        if (std::abs(to - box.edge(side)) < .5)
            return;
        SideCorrection correction;
        correction.side = side;
        correction.check = check;
        correction.from = toFlat(side, box.edge(side));
        correction.to = toFlat(side, to);
        correction.because = because;
        evidence["moves_percent"] = percent(side, (to - box.edge(side)) * inward(side));
        correction.evidence = std::move(evidence);
        checks.corrections.push_back(std::move(correction));
        box.set(side, to);
    };
    const auto note = [&](CropSide side, const std::string &check, const std::string &what,
                          nlohmann::json evidence) {
        checks.diagnostics.push_back({{"side", sideName(side)},
                                      {"check", check},
                                      {"not_made", what},
                                      {"evidence", std::move(evidence)}});
    };
    std::optional<std::vector<cv::Point2d>> own_marks;
    const auto ownMarks = [&]() -> std::vector<cv::Point2d> & {
        if (!own_marks) {
            std::vector<cv::Point2d> marks;
            if (inputs.marks)
                for (const auto &point : inputs.marks())
                    marks.push_back(grid.pixel(point));
            own_marks = std::move(marks);
        }
        return *own_marks;
    };
    const std::optional<cv::Rect2d> classic_crop =
        checksBetterEngine(rules, inputs.tight) && inputs.classic_crop ? inputs.classic_crop()
                                                                       : std::nullopt;
    const auto frame = models.empty() && rules.background_inside &&
                               (!inputs.tight || rules.background_inside_tight) && staves.empty()
                           ? framedPaper(view, original)
                           : std::nullopt;
    const auto surround = models.empty() && rules.background_inside && !inputs.folds_bound_page &&
                                  !view.closed.empty() && !view.photo.empty()
                              ? darkSurround(view, box)
                              : std::array<FoundEdge, 4>{};
    std::array<bool, 4> capped{};
    for (const auto side : kCropSides) {
        nlohmann::json seen = nlohmann::json::object();
        const auto &border = surround[static_cast<std::size_t>(side)];
        if (std::isfinite(border.position) && (!inputs.tight || rules.background_inside_tight) &&
            std::none_of(staves.begin(), staves.end(), [&](const auto &row) {
                const double limit = horizontalSide(side) ? (lowSide(side) ? row.y : row.br().y)
                                                          : (lowSide(side) ? row.x : row.br().x);
                return (limit - border.inner) * inward(side) < 0.;
            })) {
            const double to = inputs.tight ? border.inner : border.outer;
            correct(side, to, "background inside", "several paper edges against a dark surround",
                    {{"edge_share", border.share}, {"edge_step", border.step}});
            continue;
        }
        if (side == CropSide::Top && models.empty() && rules.background_inside &&
            (!inputs.tight || rules.background_inside_tight) && staves.size() >= 3 &&
            view.bgr.type() == CV_8UC3 && view.photo.size() == view.bgr.size() &&
            view.photo.type() == CV_8U) {
            const auto edge = frameProfile(view, original, side).paper;
            const double gap = original.y0 - edge.position;
            const double width = original.x1 - original.x0;
            if (edge.share >= .8 && edge.step > 26. && gap > .04 * width && gap < .18 * width &&
                musicHeader(view, original, edge.inner)) {
                correct(side, inputs.tight ? edge.inner : edge.outer, "print cut",
                        "a printed heading between the staff and the sheet edge",
                        {{"edge_share", edge.share}, {"edge_step", edge.step}});
                continue;
            }
        }
        if (frame) {
            const auto &fit = (*frame)[static_cast<std::size_t>(side)];
            const auto &edge = fit.paper;
            const double to = inputs.tight ? edge.inner : edge.outer;
            const double delta = (to - original.edge(side)) * inward(side);
            if (std::isfinite(to) &&
                (delta < -.007 * original.size(side) ||
                 (!horizontalSide(side) && delta > .016 * original.size(side) &&
                  delta < .10 * original.size(side) && edge.share > .8 &&
                  !printedStrip(view.marks, original, side, to))) &&
                (fit.rule - to) * inward(side) > .006 * original.size(side)) {
                correct(side, to, "paper outside frame",
                        "a separate surface boundary surrounds the printed frame",
                        {{"edge_share", edge.share},
                         {"edge_step", edge.step},
                         {"frame", toFlat(side, fit.rule)}});
                continue;
            }
        }
        if (models.empty() && rules.background_inside &&
            (!inputs.tight || rules.background_inside_tight)) {
            auto edge = surfaceEdge(view, original, side);
            if (!std::isfinite(edge.position) && inputs.tight && inputs.layer.empty() &&
                !inputs.classic.empty() && staves.size() >= 3 && !inputs.folds_bound_page) {
                Box search = original;
                search.set(side, original.edge(side) - inward(side) * .025 * original.size(side));
                edge = surfaceEdge(view, search, side);
            }
            if (std::isfinite(edge.position) &&
                std::none_of(staves.begin(), staves.end(),
                             [&](const auto &row) {
                                 const double limit = horizontalSide(side)
                                                          ? (lowSide(side) ? row.y : row.br().y)
                                                          : (lowSide(side) ? row.x : row.br().x);
                                 return (limit - edge.inner) * inward(side) < 0.;
                             }) &&
                !printedStrip(view.marks, original, side, edge.inner)) {
                Box margin = box;
                margin.set(side, edge.outer);
                double at = edge.outer - 3 * inward(side);
                if (inputs.tight && edge.slope == 0.)
                    at = stopAtMarks(ownMarks(), margin, side, edge.inner);
                else if (inputs.tight) {
                    at = edge.inner;
                    for (const auto &mark : marksIn(ownMarks(), margin, side, edge.inner)) {
                        if ((mark.y - edge.intercept - edge.slope * mark.x) * inward(side) <
                            .007 * original.size(side))
                            continue;
                        const double p = mark.y;
                        at = lowSide(side) ? std::min(at, std::floor(p))
                                           : std::max(at, std::ceil(p) + 1.);
                    }
                }
                const double least = inputs.tight ? .5 : .01 * original.size(side);
                if ((at - box.edge(side)) * inward(side) >= least) {
                    correct(side, at, "exposed backing", "the paper edge separates two surfaces",
                            {{"edge_share", edge.share}, {"edge_step", edge.step}});
                    continue;
                }
            }
        }
        const auto transition = models.empty() ? paperTransition(view, box, side) : FoundEdge{};
        if (!horizontalSide(side)) {
            std::optional<double> cap;
            std::string check, because;
            nlohmann::json evidence = nlohmann::json::object();
            const double now = box.edge(side);
            if (rules.fold_capped && inputs.folds_bound_page && !inputs.beyond_folds.empty()) {
                double innermost = kNaN, outermost = kNaN;
                const int y0 = std::max(0, int(std::floor(box.y0))),
                          y1 = std::min(grid.size.height, int(std::ceil(box.y1)));
                for (int y = y0; y < y1; ++y) {
                    const auto *row = inputs.beyond_folds.ptr<std::uint8_t>(y);
                    double at = kNaN;
                    if (side == CropSide::Left) {
                        int x = std::max(0, int(std::floor(box.x0)));
                        while (x < grid.size.width && row[x])
                            ++x;
                        at = x;
                    } else {
                        int x = std::min(grid.size.width, int(std::ceil(box.x1))) - 1;
                        while (x >= 0 && row[x])
                            --x;
                        at = x + 1.;
                    }
                    if (std::isnan(innermost) || (at - innermost) * inward(side) > 0.)
                        innermost = at;
                    if (std::isnan(outermost) || (at - outermost) * inward(side) < 0.)
                        outermost = at;
                }
                const double reach = inputs.tight ? innermost : outermost;
                if (std::isfinite(reach) && (reach - now) * inward(side) > 0.) {
                    cap = reach;
                    check = "fold capped";
                    because = "the side runs past the fold the page's paper stops at";
                    evidence["fold"] = toFlat(side, reach);
                }
            }
            if (!cap && rules.gutter) {
                nlohmann::json reading;
                const auto gutter = gutterColumn(view, page, side, reading);
                if (!reading.is_null())
                    seen["gutter"] = reading;
                if (gutter && (*gutter - now) * inward(side) > 0.) {
                    cap = *gutter;
                    check = "gutter";
                    because = "a gutter: a long dark band with another page's marks beyond it";
                    evidence["gutter"] = reading;
                }
            }
            bool separate_systems = false;
            if (!cap && rules.other_page) {
                double edge =
                    models.empty() && staves.size() >= 3 ? transition.position : modelEdge(side);
                const bool paper_here =
                    transition.share >= .8 && transition.step >= 30. &&
                    std::abs(percent(side, transition.position - now)) <= rules.band;
                if (models.empty() && !std::isfinite(edge) && !paper_here) {
                    edge = dividedMargin(view, box, side, staves);
                    separate_systems = std::isfinite(edge) && staves.size() >= 3;
                }
                if (!std::isfinite(edge) && unsure.empty()) {
                    const auto s = static_cast<std::size_t>(side);
                    const double a = edgeOf(sam_profiles[s], box, side),
                                 b = edgeOf(docaligner_profiles[s], box, side);
                    double inner = kNaN;
                    for (const double candidate : {a, b})
                        if (std::isfinite(candidate) &&
                            (std::isnan(inner) || (candidate - inner) * inward(side) > 0.))
                            inner = candidate;
                    if (std::isfinite(inner)) {
                        const auto found =
                            findEdge(view.closed, box, side, inner, .01 * box.size(side), 12.);
                        seen["single_model_edge"] = {{"edge", toFlat(side, inner)},
                                                     {"paper_edge_share", found.share}};
                        if (found.share >= .6)
                            edge = inner;
                    }
                }
                if (std::isfinite(edge) &&
                    percent(side, (edge - now) * inward(side)) > rules.band) {
                    const auto reading = readStrip(view.marks, box, side, edge);
                    separate_systems &= reading.marked >= .7 && percent(side, reading.gap) >= 4.;
                    const auto paper_edge =
                        findEdge(view.closed, box, side, edge, .01 * box.size(side), 12.);
                    seen["strip"] = {{"marked", reading.marked},
                                     {"gap_percent", percent(side, reading.gap)},
                                     {"paper_edge_share", paper_edge.share}};
                    cv::Mat beyond = cv::Mat::zeros(view.marks.size(), CV_8U);
                    const cv::Rect frame(cv::Point(), view.marks.size());
                    const int a = int(std::floor(std::min(now, edge))),
                              b = int(std::ceil(std::max(now, edge)));
                    beyond(cv::Rect(horizontalSide(side) ? int(box.x0) : a,
                                    horizontalSide(side) ? a : int(box.y0),
                                    horizontalSide(side) ? int(box.x1 - box.x0) : b - a,
                                    horizontalSide(side) ? b - a : int(box.y1 - box.y0)) &
                           frame)
                        .setTo(255);
                    const double page_size = std::max(box.x1 - box.x0, box.y1 - box.y0);
                    const bool own_beyond = ownInkBeyond(
                        view.marks & page, beyond,
                        cv::Rect(cv::Point(int(box.x0), int(box.y0)),
                                 cv::Point(int(std::ceil(box.x1)), int(std::ceil(box.y1)))),
                        std::max(1, cvRound(.01 * page_size)),
                        std::max(6., std::pow(.003 * page_size, 2.)));
                    const bool divided = !inputs.folds_bound_page && reading.marked >= .4 &&
                                         crossesPrint(view.marks, box, edge);
                    if (own_beyond || divided)
                        seen["strip_own_print"] = true;
                    const bool seam =
                        models.empty() && transition.share >= .9 && transition.step >= 90. &&
                        paper_edge.share >= .88 && reading.marked > .65 &&
                        std::none_of(staves.begin(), staves.end(), [&](const auto &row) {
                            const double limit = lowSide(side) ? row.x : row.br().x;
                            return (limit - edge) * inward(side) < 0.;
                        });
                    if (!own_beyond && !divided && reading.marked >= .4 &&
                        (!models.empty() || seam || percent(side, reading.gap) >= 1.) &&
                        (percent(side, reading.gap) >= 2. || paper_edge.share >= .6)) {
                        double fold = !separate_systems && std::isfinite(reading.strip_end)
                                          ? reading.strip_end
                                          : edge;
                        if (std::isfinite(reading.strip_end))
                            evidence["other_print_ends"] = toFlat(side, reading.strip_end);
                        if (std::isfinite(reading.own_start))
                            evidence["own_print_starts"] = toFlat(side, reading.own_start);
                        const double own =
                            side == CropSide::Left
                                ? ownLabelsReach(view.marks, staves, box,
                                                 std::max(1, cvRound(.015 * box.size(side))))
                                : kNaN;
                        if (std::isfinite(own) && (own - fold) * inward(side) < 0.) {
                            evidence["own_labels_reach"] = toFlat(side, own);
                            seen["own_labels_reach"] = toFlat(side, own);
                            fold = own;
                        }
                        cap = fold;
                        check = "other page";
                        because = "another page's print lies beyond the page's edge";
                        evidence[models.empty() ? "paper_edge" : "models_edge"] =
                            toFlat(side, edge);
                        evidence["strip"] = seen["strip"];
                    }
                }
            }
            if (!cap && rules.other_page && exposedBacking(view, box, side, transition) &&
                std::none_of(staves.begin(), staves.end(), [&](const auto &row) {
                    const double limit = lowSide(side) ? row.x : row.br().x;
                    return (limit - transition.position) * inward(side) < 0.;
                })) {
                cap = inputs.tight ? transition.inner : transition.outer;
                check = "exposed backing";
                because = "paper ends at a sustained change in tone and color";
                evidence["edge_share"] = transition.share;
                evidence["edge_step"] = transition.step;
            }
            if (cap && check != "other page" && check != "exposed backing") {
                const auto reading = readStrip(view.marks, box, side, *cap);
                evidence["strip"] = {{"marked", reading.marked},
                                     {"gap_percent", percent(side, reading.gap)}};
                if (!(reading.marked >= .4 && percent(side, reading.gap) >= 2.)) {
                    const double stop = stopAtMarks(ownMarks(), box, side, *cap);
                    if (stop != *cap)
                        evidence["stopped_at_marks"] = toFlat(side, stop);
                    cap = stop;
                }
            }
            if (cap && (*cap - now) * inward(side) <= 0.)
                cap.reset();
            if (cap) {
                const double moved = percent(side, (*cap - now) * inward(side));
                auto &page_marks = ownMarks();
                const auto beyond = marksIn(page_marks, box, side, *cap);
                const double share =
                    page_marks.empty() ? 0. : double(beyond.size()) / page_marks.size();
                evidence["marks_beyond_share"] = share;
                const bool through_print = check == "fold capped" && share > .25;
                const double limit =
                    separate_systems ? std::max(rules.cap_most, 25.) : rules.cap_most;
                if (moved <= limit && !through_print) {
                    correct(side, *cap, check, because, evidence);
                    capped[static_cast<std::size_t>(side)] = true;
                    page_marks.erase(std::remove_if(page_marks.begin(), page_marks.end(),
                                                    [&](const cv::Point2d &mark) {
                                                        return side == CropSide::Left
                                                                   ? mark.x < *cap
                                                                   : mark.x > *cap;
                                                    }),
                                     page_marks.end());
                } else {
                    evidence["moves_percent"] = moved;
                    note(side, check,
                         through_print ? "it would leave out a quarter of the page's marks"
                                       : "beyond the bound",
                         evidence);
                }
            }
        }
        if (classic_crop) {
            const double other = boxOnGrid(grid, *classic_crop).edge(side);
            const double now = box.edge(side);
            const double apart = percent(side, std::abs(other - now));
            const bool outward = (other - now) * inward(side) < 0.;
            if (apart > rules.engines_agree && apart <= rules.engines_most &&
                !(outward && capped[static_cast<std::size_t>(side)])) {
                const double inner = outward ? now : other, outer = outward ? other : now;
                const bool sure = unsure.empty();
                const auto judgement =
                    judgeStrip(view, box, side, inner, outer, sure ? sam_mask : cv::Mat(), surface);
                Box wide = box;
                wide.set(side, outer);
                const auto in_strip = marksIn(ownMarks(), wide, side, inner);
                const bool likeness = sure && rules.surface && judgement.surface >= 0. &&
                                      judgement.surface_inside > 0.;
                const double alike = likeness ? judgement.surface / judgement.surface_inside : 1.;
                const bool page_side = !in_strip.empty() ||
                                       (sure && judgement.paper >= rules.paper_page &&
                                        judgement.model_page >= .5 && alike >= rules.surface_alike);
                const bool other_surface =
                    in_strip.empty() &&
                    (judgement.paper <= rules.paper_not ||
                     (sure && judgement.model_page >= 0. && judgement.model_page <= .2) ||
                     alike < rules.surface_unlike);
                nlohmann::json evidence = {
                    {"classic", toFlat(side, other)}, {"layer", toFlat(side, now)},
                    {"paper", judgement.paper},       {"models_page", judgement.model_page},
                    {"surface", judgement.surface},   {"surface_inside", judgement.surface_inside},
                    {"marks", in_strip.size()}};
                seen["engines"] = evidence;
                const double target = page_side && !other_surface   ? outer
                                      : other_surface && !page_side ? inner
                                                                    : now;
                if (target != now)
                    correct(side, target, "better engine",
                            target == outer
                                ? (in_strip.empty() ? "the strip between the engines' sides is "
                                                      "the page's paper"
                                                    : "the strip between the engines' sides holds "
                                                      "the page's marks")
                                : "the strip between the engines' sides is no page",
                            evidence);
            }
        }
        if (rules.background_inside && (!inputs.tight || rules.background_inside_tight)) {
            const double now = box.edge(side);
            // An uncorrected page's edges may be tilted: a level cut would take a corner.
            if (models.empty() && (inputs.tight || !inputs.uncorrected) &&
                std::isfinite(transition.position) && !capped[static_cast<std::size_t>(side)] &&
                transition.step >= 18.) {
                const double target = inputs.tight ? transition.inner : transition.outer;
                const double move = percent(side, (target - now) * inward(side));
                if (move > .4 && move <= rules.trim_most) {
                    const auto beyond = judgeStrip(view, box, side, target, now, {});
                    const bool crossing =
                        !horizontalSide(side) && crossesPrint(view.marks, box, target);
                    const double stop = stopAtMarks(ownMarks(), box, side, target);
                    const double clear =
                        transition.share >= .74 && transition.step >= 35. ? .68 : .95;
                    if (!crossing && beyond.pixels > 0 && beyond.unmarked > clear * beyond.pixels &&
                        beyond.paper <= rules.paper_not &&
                        percent(side, (stop - now) * inward(side)) > .35)
                        correct(side, stop, "background inside", "a continuous paper edge",
                                {{"edge", toFlat(side, target)},
                                 {"edge_share", transition.share},
                                 {"edge_step", transition.step},
                                 {"strip_paper", beyond.paper}});
                }
            }
            const double edge = modelEdge(side, !inputs.tight);
            if (std::isfinite(edge) && percent(side, (edge - now) * inward(side)) > .5) {
                const double band = rules.band / 100. * box.size(side);
                const auto found = findEdge(view.closed, box, side, edge, band, 12.);
                nlohmann::json evidence = {{"models_edge", toFlat(side, edge)},
                                           {"edge_share", found.share},
                                           {"edge_step", found.step}};
                if (std::isfinite(found.position)) {
                    const double target = inputs.tight ? found.inner : found.outer;
                    const auto beyond = judgeStrip(view, box, side, target, now, cv::Mat());
                    evidence["strip_paper"] = beyond.paper;
                    const auto &page_marks = ownMarks();
                    std::vector<cv::Point2d> stopping = page_marks;
                    if (beyond.paper <= rules.paper_not) {
                        std::vector<cv::Point2d> on_page, off_page;
                        for (const auto &mark : page_marks) {
                            const int x = int(mark.x), y = int(mark.y);
                            if (x >= 0 && y >= 0 && x < sam_mask.cols && y < sam_mask.rows &&
                                sam_mask.at<std::uint8_t>(y, x))
                                on_page.push_back(mark);
                            else
                                off_page.push_back(mark);
                        }
                        const double near = .01 * std::max(box.x1 - box.x0, box.y1 - box.y0);
                        stopping = on_page;
                        for (const auto &mark : marksIn(off_page, box, side, target))
                            for (const auto &own : on_page)
                                if (std::abs(own.x - mark.x) <= near &&
                                    std::abs(own.y - mark.y) <= near) {
                                    stopping.push_back(mark);
                                    break;
                                }
                    }
                    const double stop = stopAtMarks(stopping, box, side, target);
                    const double moved = percent(side, (stop - now) * inward(side));
                    evidence["edge"] = toFlat(side, target);
                    if (moved > .5 && moved <= rules.trim_most)
                        correct(side, stop, "background inside",
                                std::abs(stop - target) > 1.
                                    ? "the models' page ends inside the side, an edge confirms "
                                      "it; stopped at the page's marks"
                                    : "the models' page ends inside the side, an edge confirms it",
                                evidence);
                    else if (moved > rules.trim_most)
                        note(side, "background inside", "beyond the bound", evidence);
                } else {
                    seen["background_inside"] = evidence;
                }
            }
        }
        if (rules.print_cut && text && text->available && !capped[static_cast<std::size_t>(side)]) {
            if (const auto *lines = text->region("text")) {
                const double now = box.edge(side), most = rules.extend_most / 100. * box.size(side);
                double reach = now;
                cv::Mat on = page.clone();
                if (unsure.empty())
                    on |= sam_mask;
                nlohmann::json kept = nlohmann::json::array();
                for (const auto &shape : lines->shapes) {
                    if (shape.size() < 3)
                        continue;
                    float bx0 = shape.front().x, by0 = shape.front().y, bx1 = bx0, by1 = by0;
                    for (const auto &point : shape) {
                        bx0 = std::min(bx0, point.x);
                        by0 = std::min(by0, point.y);
                        bx1 = std::max(bx1, point.x);
                        by1 = std::max(by1, point.y);
                    }
                    const cv::Rect2f bounds(bx0, by0, bx1 - bx0, by1 - by0);
                    const int cx = int(bounds.x + bounds.width / 2),
                              cy = int(bounds.y + bounds.height / 2);
                    if (cx < 0 || cy < 0 || cx >= page.cols || cy >= page.rows ||
                        !page.at<std::uint8_t>(cy, cx))
                        continue;
                    if (!inputs.beyond_folds.empty() &&
                        inputs.beyond_folds.at<std::uint8_t>(cy, cx))
                        continue;
                    const bool beside = horizontalSide(side) ? cx >= box.x0 && cx <= box.x1
                                                             : cy >= box.y0 && cy <= box.y1;
                    const double out = side == CropSide::Left    ? box.x0 - bounds.x
                                       : side == CropSide::Top   ? box.y0 - bounds.y
                                       : side == CropSide::Right ? bounds.br().x - box.x1
                                                                 : bounds.br().y - box.y1;
                    if (!beside || out <= 1. || out > most)
                        continue;
                    const float margin = .3f * std::min(bounds.width, bounds.height);
                    const cv::Rect2f core(bounds.x + margin, bounds.y + margin,
                                          bounds.width - 2.f * margin,
                                          bounds.height - 2.f * margin);
                    const cv::Rect within =
                        cv::Rect(core) & cv::Rect(cv::Point(), view.marks.size());
                    if (within.area() <= 0)
                        continue;
                    const cv::Mat on_page = view.marks(within) & on(within);
                    if (cv::countNonZero(on_page) == 0)
                        continue;
                    const cv::Rect ink = cv::boundingRect(on_page) + within.tl();
                    const double extent = side == CropSide::Left    ? ink.x
                                          : side == CropSide::Top   ? ink.y
                                          : side == CropSide::Right ? ink.br().x
                                                                    : ink.br().y;
                    if ((extent - now) * inward(side) >= 0.)
                        continue;
                    reach =
                        lowSide(side) ? std::min(reach, extent - 1.) : std::max(reach, extent + 1.);
                    kept.push_back({toFlat(CropSide::Left, bounds.x),
                                    toFlat(CropSide::Top, bounds.y),
                                    toFlat(CropSide::Right, bounds.br().x),
                                    toFlat(CropSide::Bottom, bounds.br().y)});
                }
                if (reach != now)
                    correct(side, reach, "print cut",
                            "lines of text on the page lie just beyond the side",
                            {{"lines", kept}});
            }
        }
        if (!seen.empty())
            checks.report[std::string("seen_") + sideName(side)] = seen;
    }
    if (models.empty() && rules.other_page && !inputs.folds_bound_page) {
        for (const auto side : {CropSide::Left, CropSide::Right}) {
            if (box.edge(side) != original.edge(side))
                continue;
            const auto fold = turnedLeaf(view, box, side, inputs.tight);
            if (fold &&
                std::none_of(staves.begin(), staves.end(),
                             [&](const auto &staff) {
                                 return (lowSide(side) ? staff.x < *fold : staff.br().x > *fold);
                             }) &&
                !crossesPrint(view.marks, box, *fold)) {
                correct(side, *fold, "other page", "both paper edges turn at the fold",
                        {{"turned_leaf", true}});
                break;
            }
        }
    }
    if (models.empty() && rules.background_inside && inputs.tight && staves.size() >= 3 &&
        page_area > 0. && checks.corrections.empty()) {
        const double top = cv::boundingRect(page).y;
        const double width = box.x1 - box.x0;
        if (box.y0 - top > .025 * width && box.y0 - top < .15 * width) {
            Box search = box;
            search.y0 = top - .02 * width;
            const auto edge = paperTransition(view, search, CropSide::Top);
            if (edge.share >= .8 && std::abs(edge.position - top) < .015 * width) {
                const double inside = edge.inner + .01 * width;
                if (musicHeader(view, box, inside))
                    correct(CropSide::Top, inside, "print cut",
                            "a heading inside a continuous top edge",
                            {{"edge_share", edge.share}, {"edge_step", edge.step}});
            }
        }
    }
    if (inputs.tight && inputs.staves.empty() && !inputs.folds_bound_page &&
        checks.corrections.empty() && unsure.empty() && !view.marks.empty() &&
        box.x1 - box.x0 < .55 * (box.y1 - box.y0) &&
        cv::countNonZero(sam_mask & docaligner_mask) >
            .86 * cv::countNonZero(sam_mask | docaligner_mask)) {
        const auto inner = [&](CropSide side) {
            const auto index = static_cast<std::size_t>(side);
            const double sam_edge = edgeOf(sam_profiles[index], box, side);
            const double doc_edge = edgeOf(docaligner_profiles[index], box, side);
            if (!std::isfinite(sam_edge) || !std::isfinite(doc_edge) ||
                std::abs(sam_edge - doc_edge) > .035 * (box.y1 - box.y0))
                return kNaN;
            const double at =
                lowSide(side) ? std::max(sam_edge, doc_edge) : std::min(sam_edge, doc_edge);
            return at + inward(side) * .012 * (box.y1 - box.y0);
        };
        const double left = inner(CropSide::Left), right = inner(CropSide::Right);
        const double h = box.y1 - box.y0;
        if (left < box.x0 - .03 * h && right > box.x1 + .03 * h && right - left > .57 * h &&
            right - left < .95 * h && cutRows(view.marks, sam_mask, box, CropSide::Left) &&
            cutRows(view.marks, sam_mask, box, CropSide::Right)) {
            for (const auto side : {CropSide::Left, CropSide::Right})
                correct(side, lowSide(side) ? left : right, "print cut",
                        "both sides cut through repeated rows inside the same sheet", {});
        }
    }
    if (inputs.clipped_cover && inputs.tight && inputs.staves.empty() && !inputs.folds_bound_page &&
        checks.corrections.empty() && unsure.empty() &&
        docaligner->report.value("least_peak", 0.) > .7) {
        Box enlarged;
        for (const auto side : kCropSides)
            enlarged.set(side, modelEdge(side));
        if (repeatedBorder(view.bgr, box, enlarged) &&
            cv::countNonZero(sam_mask & docaligner_mask) >
                .94 * cv::countNonZero(sam_mask | docaligner_mask)) {
            const double inset =
                .006 * std::min(enlarged.x1 - enlarged.x0, enlarged.y1 - enlarged.y0);
            for (const auto side : kCropSides) {
                const double target =
                    enlarged.edge(side) + inward(side) * inset * (horizontalSide(side) ? 2. : 1.);
                if ((box.edge(side) - target) * inward(side) > 0.)
                    correct(side, target, "printed border",
                            "both page models include matching outer rules", {});
            }
        }
    }
    if (models.empty() && rules.background_inside &&
        (!inputs.tight || rules.background_inside_tight)) {
        const auto profiles = sheetProfiles(view, box);
        const bool bleed =
            staves.empty() && fullBleed(profiles) &&
            std::none_of(checks.corrections.begin(), checks.corrections.end(),
                         [](const auto &c) { return c.check == "paper outside frame"; });
        int back = 0, table = 0;
        for (const auto &p : profiles) {
            back += p.backing.share >= .7;
            table += p.table.share >= .72;
        }
        bool fold = false;
        for (auto side : kCropSides) {
            const auto &p = profiles[static_cast<std::size_t>(side)];
            const int sign = inward(side);
            const double w = box.size(side);
            const auto setEdge = [&](double at, const char *why, double share) {
                if (!std::isfinite(at) || std::abs(at - box.edge(side)) > .2 * w)
                    return;
                const bool trim = (at - box.edge(side)) * sign > 0;
                if (trim) {
                    for (const auto &s : staves) {
                        const double edge = horizontalSide(side) ? (sign > 0 ? s.y : s.br().y)
                                                                 : (sign > 0 ? s.x : s.br().x);
                        if ((edge - at) * sign < 0)
                            return;
                    }
                }
                correct(side, at, trim ? "exposed backing" : "paper edge", why,
                        {{"edge_share", share}});
            };
            if (!bleed && (back >= 2 || p.backing.share ||
                           (profiles[3].shadow.share > .8 && box.x1 - box.x0 < box.y1 - box.y0))) {
                if (const auto limit = whiteSurround(view, box, side, inputs.tight)) {
                    const bool crosses =
                        std::any_of(staves.begin(), staves.end(), [&](const auto &staff) {
                            const int end = horizontalSide(side)
                                                ? (sign > 0 ? staff.y : staff.br().y)
                                                : (sign > 0 ? staff.x : staff.br().x);
                            return (end - *limit) * sign < 0;
                        });
                    if (!crosses && (*limit - box.edge(side)) * sign > 0 && *limit >= 0 &&
                        (back >= 2 || !p.backing.share || profiles[3].shadow.share > .8))
                        correct(side, *limit, "exposed backing",
                                "a white border meets a darker sheet", {});
                }
                if (back < 2 && p.shadow.share > .85 &&
                    (p.shadow.inner - box.edge(side)) * sign > .03 * w &&
                    profiles[1].backing.share > .65)
                    setEdge(inputs.tight ? p.shadow.inner : p.shadow.outer,
                            "the sheet ends above a dark support", p.shadow.share);
            }
            if (bleed) {
                setEdge(inputs.tight ? p.artwork.inner : p.artwork.outer,
                        "the artwork meets the support on all four sides", p.artwork.share);
                continue;
            }
            if (back >= 3 && !horizontalSide(side) && p.table.share > .9 && p.backing.share == 0. &&
                (box.edge(side) - (sign > 0 ? 0 : view.bgr.cols)) * sign > .04 * w &&
                std::abs(box.edge(side) - p.table.position) < .01 * w &&
                std::abs(box.edge(side) - (sign > 0 ? 0 : view.bgr.cols)) < .1 * w) {
                if (const auto hinge = scannerBinding(view, box, side, inputs.tight))
                    setEdge(*hinge, "the binding strip lies on the scanner sheet", p.table.share);
            }
            if ((back >= 2 && p.backing.share >= .55) ||
                (fold && p.backing.share >= .65 && !horizontalSide(side))) {
                double target = inputs.tight ? p.backing.inner : p.backing.outer;
                if ((p.backing.share < .85 || p.shadow.share > .6 ||
                     (back >= 3 && profiles[3].shadow.share > .55)) &&
                    back >= 2)
                    target = inputs.tight ? p.backing.position : p.backing.outer;
                if (inputs.tight && !horizontalSide(side) && profiles[3].shadow.share > .75 &&
                    back >= 2)
                    target = std::max(std::min(target - sign * .006 * w,
                                               std::max(p.backing.inner, p.backing.outer)),
                                      std::min(p.backing.inner, p.backing.outer));
                if (inputs.tight && back >= 3 && p.backing.share >= .9)
                    target = insideBacking(view, box, side, target);
                if (inputs.tight && side == CropSide::Top && p.backing.share > .9 &&
                    staves.size() >= 3) {
                    const int first = std::max(0, box.first(side)),
                              last = std::min(view.bgr.cols, box.last(side));
                    const int y = cvRound(target);
                    const int d = std::max(2, cvRound(.003 * w));
                    if (y >= 3 * d && y + 2 * d < view.bgr.rows && last - first > 100) {
                        const auto strip =
                            view.bgr(cv::Rect(first, y - 3 * d, last - first, 5 * d));
                        cv::Mat gray;
                        cv::cvtColor(strip, gray, cv::COLOR_BGR2GRAY);
                        const cv::Mat ink = (gray < 120);
                        for (int k = 3 * d; k > 0 && cv::countNonZero(ink.row(k)) > 1; --k)
                            target = std::max(p.backing.position, double(y - 3 * d + k - 1));
                    }
                }
                if (inputs.tight && staves.empty() && (target - box.edge(side)) * sign < 0.) {
                    const cv::Rect interior = rectOnGrid(grid, box_flat);
                    if (!interior.empty()) {
                        const auto color = cv::mean(view.bgr(interior));
                        if (std::abs(color[2] - color[0]) > 85.)
                            continue;
                    }
                }
                setEdge(target, "the sheet changes color against a neutral backing",
                        p.backing.share);
                continue;
            }
            if (!horizontalSide(side) && !back &&
                (table || profiles[1].table.share || profiles[3].table.share) &&
                staves.size() >= 3 && !inputs.folds_bound_page) {
                if (const auto tableEdge = outerSupport(view, box, side, inputs.tight)) {
                    if (std::abs(*tableEdge - box.edge(side)) > .018 * w) {
                        setEdge(*tableEdge, "the outer margin meets a colored support", 1.);
                        continue;
                    }
                }
            }
            if (!horizontalSide(side) && rules.other_page && staves.size() >= 3) {
                std::vector<double> ends;
                for (const auto &s : staves)
                    if (s.width > .5 * w)
                        ends.push_back(sign > 0 ? s.x : s.br().x);
                if (ends.size() >= 3) {
                    const double staff = median(ends);
                    if (const auto edge = marginToFold(view, inputs, box, side, staff)) {
                        fold = true;
                        setEdge(*edge,
                                "the photographed margin continues from the staves to the fold",
                                1.);
                        continue;
                    }
                    if (const auto valley = shallowFold(view, box, side, staff, inputs.tight)) {
                        fold = true;
                        setEdge(*valley, "a low-contrast fold separates two areas of print", 1.);
                        continue;
                    }
                    if (inputs.folds_bound_page)
                        continue;
                    const auto seam = leafMargin(view, box, side, staff, inputs.tight);
                    if (seam && inputs.beyond_folds.empty() &&
                        !(p.backing.share > .65 && p.table.share > .65)) {
                        fold = true;
                        setEdge(*seam, "a clear margin ends at a shadow before the facing print",
                                1.);
                        continue;
                    }
                }
            }
            if (horizontalSide(side) && !back &&
                (table || p.shadow.share >= .68 || staves.size() >= 3) &&
                !(fold && p.shadow.share >= .8 && sign < 0)) {
                if (const auto end = marginEnd(view, box, side, inputs.tight))
                    correct(side, *end, "paper edge",
                            "the blank margin ends at a sustained change to the support", {});
            }
            if ((table >= 2 && p.table.share >= .65) ||
                (horizontalSide(side) && p.table.share >= .65 && !staves.empty() && !back &&
                 p.shadow.share < .75)) {
                const double at = inputs.tight ? p.table.inner : p.table.outer;
                const double gain = (box.edge(side) - at) * sign;
                if ((gain > .012 * w && (!fold || horizontalSide(side)) &&
                     !(inputs.tight && leavesBeyond(view, box, side, at))) ||
                    gain < -.016 * w)
                    setEdge(at, "the sheet meets a darker colored support", p.table.share);
            }
        }
        if (fold)
            for (auto side : {CropSide::Top, CropSide::Bottom}) {
                const auto &edge = profiles[static_cast<std::size_t>(side)].shadow;
                int sign = inward(side);
                const double w = box.size(side);
                const double distance = (box.edge(side) - edge.inner) * sign;
                if (edge.share < .8 || !(distance > .035 * w && distance < .13 * w))
                    continue;
                const int d = std::max(1, cvRound(.003 * w));
                const int a = std::max(0, box.first(side)),
                          b = std::min(view.bgr.cols, box.last(side));
                double at = edge.inner;
                for (int i = cvRound(.012 * w); i < distance - 2 * d; ++i) {
                    const int y = cvRound(box.edge(side)) - sign * i;
                    if (y < d || y >= view.bgr.rows - d || b <= a)
                        continue;
                    int votes = 0;
                    for (int j = 0; j < 64; ++j) {
                        const int x = a + (b - a) * (2 * j + 1) / 128;
                        votes += view.bgr.at<cv::Vec3b>(y + sign * d, x)[1] -
                                     view.bgr.at<cv::Vec3b>(y - sign * d, x)[1] >=
                                 7;
                    }
                    if (votes >= 42) {
                        at = y + sign * (inputs.tight ? 1 : -2 * d);
                        break;
                    }
                }
                correct(side, at, "paper edge",
                        "the blank margin continues to the first edge before the cover",
                        {{"edge_share", edge.share}});
            }
    }
    if (models.empty() && staves.size() >= 3 && rules.background_inside &&
        (!inputs.tight || rules.background_inside_tight) && view.bgr.type() == CV_8UC3 &&
        view.photo.type() == CV_8U) {
        for (const auto side : {CropSide::Left, CropSide::Right}) {
            if (const auto at = clippedMargin(view, box, side)) {
                double bound = *at;
                if (inputs.beyond_folds.size() == view.bgr.size() &&
                    cv::countNonZero(inputs.beyond_folds.col(cvRound(bound))) >
                        .5 * view.bgr.rows) {
                    const int sign = inward(side);
                    while (cvRound(bound) >= 0 && cvRound(bound) < view.bgr.cols &&
                           (box.edge(side) - bound) * sign > 0 &&
                           cv::countNonZero(inputs.beyond_folds.col(cvRound(bound))) >
                               .5 * view.bgr.rows)
                        bound += sign;
                    if ((box.edge(side) - bound) * sign <= 0)
                        continue;
                    bound =
                        std::clamp(bound - sign * .005 * box.size(side),
                                   std::min(*at, box.edge(side)), std::max(*at, box.edge(side)));
                }
                correct(side, bound, "print cut", "a printed mark crosses the side of the sheet",
                        {});
            }
        }
    }
    if (inputs.tight && staves.empty() && rules.background_inside && rules.background_inside_tight)
        if (const auto cover = colouredCover(view, box))
            for (const auto side : kCropSides)
                correct(side, cover->edge(side), "exposed backing",
                        "a distinct cover hue meets the support on several sides", {});
    const cv::Mat classic =
        inputs.classic.size() >= 3 ? polygonOnGrid(inputs.classic, grid) : cv::Mat();
    const cv::Mat layer = inputs.layer.size() >= 3 ? polygonOnGrid(inputs.layer, grid) : cv::Mat();
    for (const auto side : kCropSides) {
        const double edge = modelEdge(side);
        if (!std::isfinite(edge))
            continue;
        const auto far = [&](const cv::Mat &mask) {
            if (mask.empty())
                return true;
            const double at = edgeOf(sideProfile(mask, side), box, side);
            return !std::isfinite(at) || percent(side, std::abs(at - edge)) > 5.;
        };
        if (far(classic) && far(layer))
            checks.diagnostics.push_back({{"side", sideName(side)},
                                          {"check", "engines far from the models"},
                                          {"models_edge", toFlat(side, edge)}});
    }
    return checks;
}

namespace {
std::vector<cv::Rect> printedRuns(const cv::Mat &ink, const cv::Rect &page, double maximum = .065) {
    const double extent = std::max(page.width, page.height);
    const int least = std::max(4, cvRound(.003 * extent));
    cv::Mat labels, stats, centres;
    const int count = cv::connectedComponentsWithStats(ink(page), labels, stats, centres, 8);
    std::vector<cv::Rect> letters;
    for (int i = 1; i < count; ++i) {
        const auto *part = stats.ptr<int>(i);
        const int w = part[2], h = part[3], area = part[4];
        if (h < least || h > maximum * extent || w < .12 * h || w > 2.1 * h || area < .09 * w * h ||
            area > .94 * w * h)
            continue;
        letters.emplace_back(part[0] + page.x, part[1] + page.y, w, h);
    }
    std::sort(letters.begin(), letters.end(),
              [](const auto &a, const auto &b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    struct Run {
        cv::Rect bounds, last;
        int count;
    };
    std::vector<Run> active;
    std::vector<cv::Rect> runs;
    const auto finish = [&](const Run &run) {
        if (run.count >= 3 && run.bounds.width >= 1.35 * run.bounds.height &&
            run.bounds.height <= 1.85 * run.last.height)
            runs.push_back(run.bounds);
    };
    for (const auto &letter : letters) {
        int best = -1;
        double score = 2.;
        for (int i = int(active.size()) - 1; i >= 0; --i) {
            auto &run = active[i];
            const auto &last = run.last;
            const int gap = letter.x - last.br().x;
            if (gap > 1.6 * last.height) {
                finish(run);
                run = active.back();
                active.pop_back();
                if (best == int(active.size()))
                    best = i;
                continue;
            }
            const double h = std::max(last.height, letter.height);
            const double dy = std::abs(last.br().y - letter.br().y);
            if (gap < -.22 * h || std::min(last.height, letter.height) < .55 * h || dy > .34 * h ||
                std::abs(letter.br().y - run.bounds.br().y) > .38 * h ||
                (run.bounds | letter).height > 1.65 * h)
                continue;
            const double cost = (std::abs(gap) + 2. * dy) / h;
            if (cost < score) {
                best = i;
                score = cost;
            }
        }
        if (best < 0) {
            active.push_back({letter, letter, 1});
        } else {
            auto &run = active[best];
            run.bounds |= letter;
            run.last = letter;
            ++run.count;
        }
    }
    for (const auto &run : active)
        finish(run);
    return runs;
}

bool printedStrip(const cv::Mat &marks, const Box &box, CropSide side, double to) {
    const bool horizontal = horizontalSide(side);
    const double extent = std::max(box.x1 - box.x0, box.y1 - box.y0);
    const double from = box.edge(side);
    const double depth = (to - from) * inward(side);
    if (depth < 2. || marks.empty())
        return false;
    const auto strip = [&](double end) {
        const int a = cvFloor(std::min(from, end)), b = cvCeil(std::max(from, end));
        const int l = cvFloor(horizontal ? box.x0 : box.y0);
        const int r = cvCeil(horizontal ? box.x1 : box.y1);
        return (horizontal ? cv::Rect(l, a, r - l, b - a) : cv::Rect(a, l, b - a, r - l)) &
               cv::Rect({}, marks.size());
    };
    const auto lost = strip(to);
    if (lost.empty() || cv::countNonZero(marks(lost)) < .000035 * extent * extent)
        return false;
    for (const auto &line : printedRuns(marks, strip(to + inward(side) * .035 * extent), .14))
        if ((line & lost).area() >= .3 * line.area() && line.width >= .025 * extent &&
            cv::countNonZero(marks(line)) >= .1 * line.area())
            return true;
    cv::Mat counts;
    cv::reduce(marks(lost), counts, horizontal ? 1 : 0, cv::REDUCE_SUM, CV_32S);
    const int length = horizontal ? lost.width : lost.height;
    const int long_rows = cv::countNonZero(counts > 255. * .45 * length);
    if (long_rows < 2)
        return false;
    cv::reduce(marks(lost), counts, horizontal ? 0 : 1, cv::REDUCE_SUM, CV_32S);
    return cv::countNonZero(counts > 255. * .7 * depth) >= 2;
}

Box marginalNumbers(const EvidenceView &view, Box print, const Box &page) {
    const int w = cvRound(print.x1 - print.x0);
    if (w < 340 || view.bgr.type() != CV_8UC3 || view.photo.size() != view.bgr.size())
        return print;
    const int d = std::max(2, w / 170);
    const double top = std::max(page.y0 - 2 * d, print.y0 - .115 * w);
    for (const auto side : {CropSide::Left, CropSide::Right}) {
        const int sign = inward(side);
        const double offset = print.edge(side);
        const double outer =
            offset - sign * std::clamp(sign * (offset - page.edge(side)) + 2 * d, 0., .09 * w);
        const double inner = offset + sign * .22 * w;
        if (print.y0 < top - 3 * d)
            continue;
        auto area =
            cv::Rect(cv::Point(cvFloor(std::min(outer, inner)), cvFloor(top)),
                     cv::Point(cvCeil(std::max(outer, inner)), cvCeil(print.y0 + .047 * w))) &
            cv::Rect({}, view.bgr.size());
        if (area.width < 10 * d || area.height < 5 * d)
            continue;
        cv::Mat gray, background, labels, stats, centers;
        cv::cvtColor(view.bgr(area), gray, cv::COLOR_BGR2GRAY);
        cv::morphologyEx(gray, background, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {2 * d + 1, 2 * d + 1}));
        cv::Mat ink = (background - gray > 52) & (background > 94) & view.photo(area);
        const int count = cv::connectedComponentsWithStats(ink, labels, stats, centers);
        std::vector<cv::Rect> glyphs;
        for (int i = 1; i < count; ++i) {
            const auto *r = stats.ptr<int>(i);
            cv::Rect rect(r[0], r[1], r[2], r[3]);
            if (rect.y < 1 || rect.x < 1 || rect.br().x >= area.width ||
                rect.br().y >= area.height || rect.height < 1.6 * d || rect.height > 5.5 * d ||
                rect.width < .17 * rect.height || rect.width > 1.25 * rect.height ||
                r[4] < .14 * rect.area() || r[4] > .8 * rect.area())
                continue;
            glyphs.push_back(rect + area.tl());
        }
        for (const auto &r : glyphs) {
            if (r.y >= print.y0 + 4 * d || (r.br().y >= print.y0 && r.y >= print.y0 - 1 &&
                                            (r.x + .5 * r.width - offset) * sign > 0.))
                continue;
            const bool pair = std::any_of(glyphs.begin(), glyphs.end(), [&](const cv::Rect &s) {
                return r != s && std::abs(r.y - s.y) < d && std::abs(r.height - s.height) < d &&
                       std::abs(s.x - r.x) < 1.7 * r.height;
            });
            const bool across =
                r.y < print.y0 - 1 && r.br().y > print.y0 && r.width > .23 * r.height;
            if (!pair && !across && (r.height < 3 * d || r.width < .47 * r.height))
                continue;
            const cv::Rect clear(r.x - d, r.br().y + d, r.width + 2 * d, 2 * d);
            if ((clear & area) != clear ||
                cv::countNonZero(ink(clear - area.tl())) > .03 * clear.area())
                continue;
            print.y0 = std::min(print.y0, double(r.y - 1));
            print.x0 = std::min(print.x0, double(r.x - 1));
            print.x1 = std::max(print.x1, double(r.br().x + 1));
        }
    }
    return print;
}

std::optional<double> versesBelow(const EvidenceView &view, const Box &crop, double lower,
                                  bool handwriting) {
    const double w = crop.x1 - crop.x0;
    if (w < 240. || lower - crop.y1 < .035 * w || view.closed.size() != view.bgr.size() ||
        view.photo.size() != view.bgr.size())
        return {};
    const int pad = cvCeil(.025 * w);
    const cv::Rect search = cv::Rect(cvFloor(crop.x0) + pad, cvFloor(crop.y1) - pad,
                                     cvFloor(w) - 2 * pad, cvFloor(lower - crop.y1) + pad - 2) &
                            cv::Rect({}, view.bgr.size());
    if (search.empty())
        return {};
    cv::Mat gray, dark;
    cv::cvtColor(view.bgr(search), gray, cv::COLOR_BGR2GRAY);
    cv::subtract(view.closed(search), gray, dark);
    const cv::Mat ink = (dark > 28) & (dark > .28 * view.closed(search)) & view.photo(search);
    int count = 0, last = 0;
    for (const auto &line : printedRuns(ink, cv::Rect({}, search.size()), .045)) {
        if (line.height < .004 * w || line.height > .04 * w || line.width < .11 * w ||
            line.width > .85 * w || cv::countNonZero(ink(line)) < .1 * line.area())
            continue;
        last = std::max(last, line.br().y);
        ++count;
    }
    if (count < 3 || last < 2 * pad)
        return {};
    if (handwriting) {
        for (int y = last; y < ink.rows; ++y)
            if (cv::countNonZero(ink.row(y)) > .012 * w)
                last = y + 1;
    }
    return std::min(lower, last + search.y + .006 * w);
}

std::optional<Box> musicHeader(const EvidenceView &view, const Box &box, double top) {
    const double width = box.x1 - box.x0;
    const int first = cvCeil(std::max(top, box.y0 - .31 * width));
    const int last = cvCeil(box.y0 + .06 * width);
    if (width < 240. || first >= box.y0 - 2. || view.bgr.type() != CV_8UC3 ||
        view.closed.size() != view.bgr.size() || view.photo.size() != view.bgr.size())
        return {};
    const int pad = cvCeil(.025 * width);
    const auto area =
        cv::Rect(cvFloor(box.x0) - pad, first, cvCeil(width) + 2 * pad, last - first) &
        cv::Rect({}, view.bgr.size());
    if (area.empty())
        return {};
    cv::Mat gray, dark;
    cv::cvtColor(view.bgr(area), gray, cv::COLOR_BGR2GRAY);
    cv::blur(gray, gray, {3, 3});
    const int inside = cvRound(box.y0) - area.y;
    if (inside > .035 * width && inside + 4 < area.height) {
        const double paper = cv::mean(view.closed(area).rowRange(inside + 2, area.height))[0];
        int run = 0;
        for (int y = 0; y < inside; ++y) {
            run = cv::countNonZero(gray.row(y) < .74 * paper) > .40 * area.width ? run + 1 : 0;
            if (paper > 150. && run > .009 * width)
                return {};
        }
    }
    cv::subtract(view.closed(area), gray, dark);
    const cv::Mat ink = (dark > 48) & (dark > .35 * view.closed(area)) & view.photo(area);
    const double limit = box.y0 - area.y;
    double start = limit;
    cv::Rect title;
    for (const auto &line : printedRuns(ink, cv::Rect({}, area.size()), .06)) {
        if (line.width < .045 * width || line.y > limit + .012 * width || line.y <= 1 ||
            line.br().y >= area.height - 1 || cv::countNonZero(ink(line)) < .12 * line.area())
            continue;
        if (line.y < start)
            start = line.y;
        if (line.width > title.width)
            title = line;
    }
    if (title.empty())
        return {};
    const int height = title.height;
    const int center = title.x + title.width / 2;
    Box result = box;
    const double margin = std::max(3., .005 * width);
    if (title.width >= .32 * width && title.y > height) {
        cv::Mat labels, stats, centers;
        const int count =
            cv::connectedComponentsWithStats(ink.rowRange(0, title.y), labels, stats, centers, 8);
        for (int i = 1; i < count; ++i) {
            const auto *part = stats.ptr<int>(i);
            const int x = part[0] + area.x, w = part[2], h = part[3];
            if (title.y - part[1] < 2 * height && h >= .45 * height && h < 1.5 * height &&
                w > .25 * height && w <= 1.8 * height &&
                std::abs(part[0] + .5 * w - center) < .85 * height && part[4] > .14 * w * h &&
                part[4] < .88 * w * h)
                start = std::min(start, double(part[1]));
            const double distance = std::min(std::abs(x - box.x0), std::abs(x + w - box.x1));
            if (distance > .04 * width || h < .012 * width || h > .032 * width || w < .22 * h ||
                w > .9 * h || part[4] < .2 * w * h || part[4] > .8 * w * h || part[1] <= 1 ||
                part[0] <= 1 || part[0] + w >= area.width - 1)
                continue;
            start = std::min(start, double(part[1]));
            result.x0 = std::min(result.x0, x - margin);
            result.x1 = std::max(result.x1, x + w + margin);
        }
    }
    if (start >= limit)
        return {};
    result.y0 = std::max(top, area.y + start - margin);
    return result;
}

struct PageMark {
    cv::Rect box;
    int area = 0;
    double contrast = 0.;
    double ink = 0.;
    float widest = 0.f;
    int company = 0, dark_company = 0;
    bool line = false, staff = false, text = false, faint = false, of_the_sheet = false;
    std::string kind;
    bool content = false;
};
std::vector<PageMark> pageMarks(const EvidenceView &view, const cv::Mat &allowed,
                                const std::vector<cv::Rect> &lines, const cv::Mat &text_ink,
                                double faint_share) {
    std::vector<PageMark> marks;
    const cv::Rect page = cv::boundingRect(allowed);
    if (page.area() <= 0)
        return marks;
    const double extent = std::max(page.width, page.height);
    const double speck = std::max(6., std::pow(.003 * extent, 2.));
    const double thin = std::max(2., .004 * extent);
    const double big = std::pow(.08 * extent, 2.);
    const double near = .03 * extent;
    const double edge_band = .03 * extent;
    cv::Mat ink;
    cv::morphologyEx(view.marks & allowed, ink, cv::MORPH_CLOSE, cv::Mat::ones(3, 3, CV_8U));
    ink &= allowed;
    cv::Mat gray, contrast;
    cv::cvtColor(view.bgr, gray, cv::COLOR_BGR2GRAY);
    cv::subtract(view.closed, gray, contrast);
    cv::Mat labels, stats, centres;
    const int count = cv::connectedComponentsWithStats(ink, labels, stats, centres, 8);
    marks.resize(static_cast<std::size_t>(std::max(0, count - 1)));
    std::vector<double> sums(marks.size(), 0.), inks(marks.size(), 0.);
    cv::Mat depth;
    cv::distanceTransform(ink, depth, cv::DIST_L2, 3);
    for (int y = 0; y < labels.rows; ++y) {
        const auto *row = labels.ptr<int>(y);
        const auto *c = contrast.ptr<std::uint8_t>(y);
        const auto *d = depth.ptr<float>(y);
        const auto *t = text_ink.empty() ? nullptr : text_ink.ptr<std::uint8_t>(y);
        for (int x = 0; x < labels.cols; ++x)
            if (row[x] > 0) {
                sums[static_cast<std::size_t>(row[x] - 1)] += c[x];
                auto &widest = marks[static_cast<std::size_t>(row[x] - 1)].widest;
                widest = std::max(widest, 2 * d[x]);
                if (t)
                    inks[static_cast<std::size_t>(row[x] - 1)] += t[x];
            }
    }
    std::vector<double> print_contrast;
    for (int i = 1; i < count; ++i) {
        auto &mark = marks[static_cast<std::size_t>(i - 1)];
        mark.box = {stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                    stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT)};
        mark.area = stats.at<int>(i, cv::CC_STAT_AREA);
        mark.contrast = sums[static_cast<std::size_t>(i - 1)] / std::max(1, mark.area);
        mark.ink = inks[static_cast<std::size_t>(i - 1)] / std::max(1, mark.area) / 255.;
        const int longest = std::max(mark.box.width, mark.box.height),
                  shortest = std::max(1, std::min(mark.box.width, mark.box.height));
        mark.line = longest >= .15 * extent || (longest >= 6 * shortest && shortest <= thin);
        for (const auto &line : lines)
            if ((line & mark.box).area() >= .5 * mark.box.area()) {
                mark.text = true;
                break;
            }
        mark.text = mark.text || mark.ink >= .3;
        if (mark.area >= speck && !mark.line)
            print_contrast.push_back(mark.contrast);
    }
    const double print_dark = print_contrast.empty() ? 0. : median(print_contrast);
    for (auto &mark : marks)
        mark.faint = print_dark > 0. && mark.contrast < faint_share * print_dark;
    for (std::size_t i = 0; i < marks.size(); ++i) {
        auto &mark = marks[i];
        if (!mark.line || mark.box.width <= mark.box.height)
            continue;
        int parallel = 0;
        for (std::size_t j = 0; j < marks.size() && parallel < 2; ++j) {
            if (j == i || !marks[j].line || marks[j].box.width <= marks[j].box.height)
                continue;
            const auto &other = marks[j];
            const double dy = std::abs((mark.box.y + mark.box.height / 2.) -
                                       (other.box.y + other.box.height / 2.));
            const int overlap =
                std::min(mark.box.br().x, other.box.br().x) - std::max(mark.box.x, other.box.x);
            if (dy <= near && overlap >= .5 * std::min(mark.box.width, other.box.width))
                ++parallel;
        }
        int bands = 0;
        if (mark.box.height > 3 * thin) {
            bool in_band = false;
            for (int y = mark.box.y; y < mark.box.br().y; ++y) {
                const int covered =
                    cv::countNonZero(ink.row(y).colRange(mark.box.x, mark.box.br().x));
                const bool band = covered >= .5 * mark.box.width;
                bands += band && !in_band;
                in_band = band;
            }
        }
        mark.staff = parallel >= 2 || bands >= 3;
    }
    const int close = std::max(2, cvRound(.01 * extent));
    const int cell = std::max(1, int(near));
    std::map<std::pair<int, int>, std::vector<std::size_t>> grid;
    for (std::size_t i = 0; i < marks.size(); ++i)
        if (marks[i].area >= speck)
            grid[{marks[i].box.x / cell, marks[i].box.y / cell}].push_back(i);
    for (std::size_t i = 0; i < marks.size(); ++i) {
        auto &mark = marks[i];
        if (mark.area < speck)
            continue;
        const cv::Rect reach(mark.box.x - cell, mark.box.y - cell, mark.box.width + 2 * cell,
                             mark.box.height + 2 * cell);
        const cv::Rect nearby(mark.box.x - close, mark.box.y - close, mark.box.width + 2 * close,
                              mark.box.height + 2 * close);
        for (int gx = reach.x / cell - 1; gx <= reach.br().x / cell; ++gx)
            for (int gy = reach.y / cell - 1; gy <= reach.br().y / cell; ++gy) {
                const auto found = grid.find({gx, gy});
                if (found == grid.end())
                    continue;
                for (const auto j : found->second) {
                    if (j == i)
                        continue;
                    const auto &other = marks[j];
                    if ((other.box & reach).area() > 0)
                        ++mark.company;
                    if (!other.faint && (!other.line || other.staff) &&
                        (other.box & nearby).area() > 0)
                        ++mark.dark_company;
                }
            }
    }
    const auto outlineLength = [&](const PageMark &mark) {
        cv::Mat component;
        cv::compare(labels(mark.box), static_cast<int>(&mark - marks.data()) + 1, component,
                    cv::CMP_EQ);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(component, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
        double length = 0.;
        for (const auto &contour : contours)
            length += cv::arcLength(contour, true);
        return length;
    };
    for (auto &mark : marks) {
        const double to_edge = std::min({double(mark.box.x - page.x), double(mark.box.y - page.y),
                                         double(page.br().x - mark.box.br().x),
                                         double(page.br().y - mark.box.br().y)});
        const bool vertical = mark.box.height > mark.box.width;
        const bool along_edge =
            to_edge <= edge_band &&
            (vertical ? std::min(mark.box.x - page.x, page.br().x - mark.box.br().x) <= edge_band
                      : std::min(mark.box.y - page.y, page.br().y - mark.box.br().y) <= edge_band);
        if (mark.area < speck && !mark.text)
            mark.kind = "speck";
        else if (mark.staff)
            mark.kind = "staff";
        else if (mark.line && along_edge && !mark.text && mark.dark_company == 0)
            mark.kind = "edge line";
        else if (mark.faint && mark.dark_company == 0 && to_edge <= 5 * edge_band)
            mark.kind = "pencil";
        else if (mark.line)
            mark.kind = "rule";
        else if (mark.area >= big)
            mark.kind = "picture";
        else
            mark.kind = "print";
        mark.content = mark.kind != "speck" && mark.kind != "edge line" && mark.kind != "pencil";
        mark.of_the_sheet = mark.kind == "print" && to_edge <= edge_band && !mark.text &&
                            2 * std::min(mark.box.width, mark.box.height) >=
                                std::max(mark.box.width, mark.box.height) &&
                            4. * mark.area < mark.widest * outlineLength(mark);
    }
    return marks;
}
} // namespace

std::optional<cv::Rect2d> projectedPrint(const EvidenceView &view, const cv::Rect2d &crop,
                                         const cv::Rect2d &sheet,
                                         const std::vector<std::array<cv::Point2d, 2>> &rows) {
    if (view.bgr.empty() || view.photo.empty() || sheet.empty() || crop.empty())
        return std::nullopt;
    const auto &grid = view.grid;
    const cv::Rect page =
        cv::Rect(grid.pixel(sheet.tl()), grid.pixel(sheet.br())) & cv::Rect({}, view.bgr.size());
    const double span = std::max(page.width, page.height);
    if (span < 350)
        return std::nullopt;
    cv::Rect keep;
    for (const auto &row : rows) {
        if ((crop.contains(row[0]) && crop.contains(row[1])) || !sheet.contains(row[0]) ||
            !sheet.contains(row[1]))
            continue;
        const auto a = grid.pixel(row[0]), b = grid.pixel(row[1]);
        const double width = b.x - a.x;
        if (width < .055 * span || std::abs(b.y - a.y) > .025 * width)
            continue;
        const int reach = cvRound(std::min(.115 * span, .55 * width));
        const bool above = std::max(row[0].y, row[1].y) < crop.y;
        const int top = above ? std::max(reach, cvRound(.05 * span)) : reach;
        const cv::Rect area =
            cv::Rect(cv::Point(cvFloor(a.x) - reach, cvFloor(std::min(a.y, b.y)) - top),
                     cv::Point(cvCeil(b.x) + reach, cvCeil(std::max(a.y, b.y)) + reach)) &
            page;
        if (area.empty())
            continue;
        cv::Mat gray, ink;
        cv::cvtColor(view.bgr(area), gray, cv::COLOR_BGR2GRAY);
        double paper;
        cv::minMaxLoc(gray, nullptr, &paper, nullptr, nullptr, view.photo(area));
        const double mean = cv::mean(gray)[0];
        const bool outside = above || std::min(row[0].y, row[1].y) >= crop.br().y;
        const auto threshold =
            outside ? std::min(.75 * paper, mean - 24.) : std::min(.83 * paper, mean - 20.);
        cv::threshold(gray, ink, threshold, 255, cv::THRESH_BINARY_INV);
        ink &= view.photo(area);
        for (auto line : printedRuns(ink, cv::Rect({}, area.size()), .28)) {
            line += area.tl();
            const double overlap =
                std::min(double(line.br().x), b.x) - std::max(double(line.x), a.x);
            if (overlap < .6 * std::min(width, double(line.width)) || line.width < .15 * width ||
                line.height > .12 * span)
                continue;
            const double y = a.y + (b.y - a.y) * (line.x + .5 * line.width - a.x) / width;
            if (y < line.y + .25 * line.height || y > line.br().y + .22 * line.height)
                continue;
            keep |= line;
            if (line.height > .04 * span)
                continue;
            const int extension = cvRound(std::min(.024 * span, 1.25 * line.height));
            const auto strip =
                cv::Rect(line.x - extension, line.y, line.width + 2 * extension, line.height) &
                area;
            if (strip.x <= a.x && strip.br().x >= b.x) {
                cv::Mat faint = gray(strip - area.tl()) <= std::min(.83 * paper, mean - 20.);
                faint &= view.photo(strip);
                keep |= cv::boundingRect(faint) + strip.tl();
            }
            if (!above || width < 5 * line.height)
                continue;
            const int h = line.height;
            const auto band = cv::Rect(cvRound(a.x), line.y - 5 * h, cvRound(width), 4 * h) & area;
            if (band.empty())
                continue;
            cv::Mat counts;
            cv::reduce(ink(band - area.tl()), counts, 1, cv::REDUCE_SUM, CV_32S);
            double peak;
            cv::Point pos;
            cv::minMaxLoc(counts, nullptr, &peak, nullptr, &pos);
            if (peak < .55 * width * 255. || pos.y < h)
                continue;
            const int bottom = band.y + pos.y;
            const auto heading =
                cv::Rect(band.x, bottom - cvRound(1.5 * h), band.width, cvRound(1.35 * h)) & area;
            const auto type = ink(heading - area.tl());
            const double fill = double(cv::countNonZero(type)) / heading.area();
            if (fill > .08 && fill < .55)
                keep |= cv::boundingRect(type) + heading.tl();
        }
    }
    if (keep.empty())
        return std::nullopt;
    return cv::Rect2d(grid.flat(keep.tl() - cv::Point(1, 1)),
                      grid.flat(keep.br() + cv::Point(1, 1))) &
           sheet;
}

static double crossingTitle(const EvidenceView &view, const Box &page, const FrameProfile &top) {
    const double width = page.x1 - page.x0;
    const double start = top.paper.position + .004 * width;
    if (!std::isfinite(start) || top.rule - start < .009 * width ||
        view.marks.size() != view.bgr.size())
        return top.rule;
    const cv::Rect region =
        cv::Rect(cvRound(page.x0 + .10 * width), cvCeil(start), cvRound(width * .8),
                 cvRound(top.rule - start + .045 * width)) &
        cv::Rect({}, view.bgr.size());
    if (region.empty())
        return top.rule;
    double edge = top.rule;
    for (const auto &run : printedRuns(view.marks, region, .13))
        if (run.y < top.rule - .004 * width && run.br().y > top.rule && run.width > .036 * width)
            edge = std::min(edge, double(run.y));
    return edge;
}

CropChecks checkContent(const EvidenceView &coarse, const EvidenceView &fine,
                        const cv::Rect2d &box_flat, const ContentInputs &inputs,
                        const std::vector<Evidence> &models, const ContentRules &rules) {
    CropChecks checks;
    const EvidenceView &view = fine.bgr.empty() ? coarse : fine;
    if (view.bgr.empty() || inputs.page.size() < 3)
        return checks;
    const FlatGrid &grid = view.grid;
    const auto onGrid = [&](const cv::Mat &mask, int interpolation) {
        if (mask.empty() || &view == &coarse)
            return mask;
        const double ratio = coarse.grid.ppu / grid.ppu;
        const cv::Point2d offset = (grid.origin - coarse.grid.origin) * coarse.grid.ppu;
        const cv::Matx23d map(ratio, 0., offset.x, 0., ratio, offset.y);
        cv::Mat out;
        cv::warpAffine(mask, out, map, grid.size, interpolation | cv::WARP_INVERSE_MAP,
                       cv::BORDER_CONSTANT, cv::Scalar(0));
        return out;
    };
    const auto pointOnGrid = [&](cv::Point2f point) {
        return cv::Point2f(grid.pixel(coarse.grid.flat(cv::Point2d(point))));
    };
    Box box = boxOnGrid(grid, box_flat);
    const auto toFlat = [&](CropSide side, double at) {
        const double pixel = lowSide(side) ? at : at - 1.;
        return horizontalSide(side) ? grid.origin.y + pixel / grid.ppu
                                    : grid.origin.x + pixel / grid.ppu;
    };
    const auto pageBound = [&](CropSide side) {
        return boxOnGrid(grid, *inputs.page_bounds).edge(side);
    };
    const auto beyondPage = [&](const cv::Rect &rect) {
        if (!inputs.page_bounds)
            return false;
        const double x = rect.x + rect.width / 2., y = rect.y + rect.height / 2.;
        return x < pageBound(CropSide::Left) || x > pageBound(CropSide::Right) ||
               y < pageBound(CropSide::Top) || y > pageBound(CropSide::Bottom);
    };
    const auto withinPage = [&](CropSide side, double at) {
        return inputs.page_bounds && (at - pageBound(side)) * inward(side) < 0. ? pageBound(side)
                                                                                : at;
    };
    checks.report["view_scale"] = grid.ppu / coarse.grid.ppu;
    const Evidence *sam = nullptr, *docaligner = nullptr, *text = nullptr;
    for (const auto &evidence : models) {
        if (!evidence.available)
            continue;
        if (evidence.source == "sam2")
            sam = &evidence;
        else if (evidence.source == "docaligner")
            docaligner = &evidence;
        else if (evidence.source == "ppocrv5")
            text = &evidence;
    }
    cv::Mat caps = onGrid(inputs.beyond_caps, cv::INTER_NEAREST);
    cv::Mat engines_page = polygonOnGrid(inputs.page, grid) & view.photo;
    if (!caps.empty() && cv::countNonZero(caps)) {
        const cv::Rect page_bounds = cv::boundingRect(engines_page);
        const double page_size = std::max(page_bounds.width, page_bounds.height);
        const cv::Rect in_box(cv::Point(int(std::floor(box.x0)), int(std::floor(box.y0))),
                              cv::Point(int(std::ceil(box.x1)), int(std::ceil(box.y1))));
        if (page_size > 0. && ownInkBeyond(view.marks & engines_page, caps, in_box,
                                           std::max(1, cvRound(.01 * page_size)),
                                           std::max(6., std::pow(.003 * page_size, 2.)))) {
            caps = caps.clone();
            caps(in_box & cv::Rect(cv::Point(), caps.size())).setTo(0);
            checks.report["caps_lifted"] = "the ink beyond them is the page's own";
        }
    }
    if (models.empty() && inputs.page_bounds) {
        const int top = std::clamp(cvRound(pageBound(CropSide::Top)), 0, grid.size.height);
        const int bottom = std::clamp(cvRound(pageBound(CropSide::Bottom)), 0, grid.size.height);
        const int left = std::clamp(cvRound(pageBound(CropSide::Left)), 0, grid.size.width);
        const int right = std::clamp(cvRound(pageBound(CropSide::Right)), 0, grid.size.width);
        if (top > 0 || bottom < grid.size.height || left > 0 || right < grid.size.width) {
            caps = caps.empty() ? cv::Mat::zeros(grid.size, CV_8U) : caps.clone();
            caps.colRange(0, left).setTo(255);
            caps.colRange(right, grid.size.width).setTo(255);
            caps.rowRange(0, top).setTo(255);
            caps.rowRange(bottom, grid.size.height).setTo(255);
        }
    }
    const cv::Mat paper = inputs.paper.size() >= 3 ? polygonOnGrid(inputs.paper, grid) : cv::Mat();
    if (!caps.empty())
        engines_page.setTo(0, caps);
    cv::Mat region = engines_page;
    std::string region_from = "the engines' page";
    cv::Mat models_whole;
    if (inputs.scan_page)
        checks.report["scan_page"] = true;
    if (sam && docaligner && docaligner->report.value("least_peak", 0.) >= .5 &&
        sam->report.value("parts", 1) == 1)
        if (const auto *page = sam->region("page")) {
            cv::Mat models_page = onGrid(page->mask, cv::INTER_NEAREST) & view.photo;
            if (!caps.empty())
                models_page.setTo(0, caps);
            const double area = cv::countNonZero(models_page),
                         engines_area = cv::countNonZero(engines_page);
            if (engines_area > 0.)
                checks.report["models_page_share"] = area / engines_area;
            if (area > .5 * engines_area && area < 2. * engines_area) {
                const cv::Rect bounds = cv::boundingRect(models_page);
                const int k = std::max(1, cvRound(.025 * std::max(bounds.width, bounds.height)));
                detail::morphologyEx(
                    models_page, models_page, cv::MORPH_OPEN,
                    cv::getStructuringElement(cv::MORPH_RECT, {2 * k + 1, 2 * k + 1}));
                cv::Mat labels, stats, centres;
                const int count =
                    cv::connectedComponentsWithStats(models_page, labels, stats, centres, 4);
                int largest = 0;
                for (int i = 1; i < count; ++i)
                    if (!largest || stats.at<int>(i, cv::CC_STAT_AREA) >
                                        stats.at<int>(largest, cv::CC_STAT_AREA))
                        largest = i;
                if (largest && inputs.scan_page) {
                    models_whole = labels == largest;
                    region = engines_page | models_whole;
                    region_from = "the engines' page and SAM 2's";
                } else if (largest) {
                    region = labels == largest;
                    region_from = "SAM 2's page";
                }
            }
        }
    const auto erodedRegion = [&](const cv::Mat &mask) {
        const cv::Rect bounds = cv::boundingRect(mask);
        const int k = std::max(1, cvRound(.015 * std::max(bounds.width, bounds.height)));
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {2 * k + 1, 2 * k + 1});
        cv::Mat eroded, photo_inner;
        detail::erode(mask, eroded, kernel);
        if (view.photo.isSubmatrix())
            cv::erode(view.photo, photo_inner, kernel, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT,
                      cv::Scalar(0));
        else {
            detail::erode(view.photo, photo_inner, kernel);
            const int rows = std::min(k, photo_inner.rows), columns = std::min(k, photo_inner.cols);
            photo_inner.rowRange(0, rows).setTo(0);
            photo_inner.rowRange(photo_inner.rows - rows, photo_inner.rows).setTo(0);
            photo_inner.colRange(0, columns).setTo(0);
            photo_inner.colRange(photo_inner.cols - columns, photo_inner.cols).setTo(0);
        }
        eroded |= mask & ~photo_inner;
        return eroded;
    };
    const cv::Mat whole = region.clone();
    region = erodedRegion(region);
    const cv::Mat models_region = models_whole.empty() ? cv::Mat() : erodedRegion(models_whole);
    const cv::Rect page_box = cv::boundingRect(whole);
    if (page_box.area() <= 0 || cv::countNonZero(region) == 0)
        return checks;
    checks.report["region"] = region_from;
    const double extent = std::max(page_box.width, page_box.height);
    const auto percent = [&](CropSide side, double pixels) {
        return pixels /
               std::max(1., double(horizontalSide(side) ? page_box.height : page_box.width)) * 100.;
    };
    std::vector<cv::Rect> lines, line_boxes;
    std::vector<char> line_off;
    cv::Mat text_ink;
    int lines_blob = 0, lines_outside = 0, lines_beyond = 0;
    cv::Mat allowed = whole;
    if (text) {
        if (const auto *found = text->region("text"))
            for (const auto &shape : found->shapes) {
                if (shape.size() < 3)
                    continue;
                std::vector<cv::Point2f> points;
                for (const auto &point : shape)
                    points.push_back(pointOnGrid(point));
                const cv::RotatedRect turned = cv::minAreaRect(points);
                if (std::min(turned.size.width, turned.size.height) >
                    .15 * std::min(page_box.width, page_box.height)) {
                    ++lines_blob;
                    continue;
                }
                const cv::Rect bounds =
                    cv::Rect(cv::boundingRect(points)) & cv::Rect(cv::Point(), grid.size);
                bool beyond = false;
                if (bounds.area() <= 0 || cv::countNonZero(region(bounds)) < .5 * bounds.area()) {
                    if (!inputs.scan_page || bounds.area() <= 0 ||
                        cv::countNonZero(view.photo(bounds)) < .5 * bounds.area()) {
                        ++lines_outside;
                        continue;
                    }
                    beyond = true;
                }
                const int margin = cvRound(.3 * std::min(turned.size.width, turned.size.height));
                const auto edge = [&](bool at) { return inputs.scan_page && at ? 0 : margin; };
                const int left = edge(bounds.x == 0), top = edge(bounds.y == 0),
                          right = edge(bounds.br().x == grid.size.width),
                          bottom = edge(bounds.br().y == grid.size.height);
                cv::Rect core(bounds.x + left, bounds.y + top, bounds.width - left - right,
                              bounds.height - top - bottom);
                core &=
                    cv::boundingRect(beyond ? view.photo(bounds) : region(bounds)) + bounds.tl();
                if (core.area() > 0) {
                    lines.push_back(core);
                    line_boxes.push_back(bounds);
                    line_off.push_back(!models_region.empty() && cv::countNonZero(models_region(
                                                                     bounds)) < .5 * bounds.area());
                    if (inputs.scan_page) {
                        if (allowed.data == whole.data)
                            allowed = whole.clone();
                        allowed(bounds) |= view.photo(bounds);
                        lines_beyond += beyond;
                    }
                }
            }
        if (const auto *ink = text->region("text_ink"))
            text_ink = onGrid(ink->mask, cv::INTER_LINEAR);
    }
    const cv::Mat ink_allowed = view.marks & allowed;
    if (!text) {
        lines = printedRuns(ink_allowed, page_box);
        for (const auto &line : lines) {
            const int margin = cvRound(.22 * line.height);
            line_boxes.push_back(
                (line + cv::Size(2 * margin, 2 * margin) - cv::Point(margin, margin)) & page_box);
        }
        line_off.resize(lines.size());
    }
    auto marks = pageMarks(view, allowed, lines, text_ink, rules.faint);
    nlohmann::json kinds = nlohmann::json::object();
    for (const auto &mark : marks)
        kinds[mark.kind] = kinds.value(mark.kind, 0) + 1;
    checks.report["marks"] = kinds;
    checks.report["text_lines"] = lines.size();
    checks.report["text_lines_dropped"] = {{"blob", lines_blob}, {"outside_region", lines_outside}};
    if (lines_beyond)
        checks.report["text_lines_beyond_region"] = lines_beyond;
    if (!models_whole.empty())
        checks.report["text_lines_off_models_page"] =
            std::count(line_off.begin(), line_off.end(), char(1));
    const double band = .04 * extent;
    const auto inBand = [&](const cv::Rect &rect) {
        return rect.br().x - page_box.x < band || rect.br().y - page_box.y < band ||
               page_box.br().x - rect.x < band || page_box.br().y - rect.y < band;
    };
    const auto centreIn = [&](const cv::Rect &rect, const cv::Mat &mask) {
        const cv::Point centre = (rect.tl() + rect.br()) / 2;
        return centre.x >= 0 && centre.y >= 0 && centre.x < mask.cols && centre.y < mask.rows &&
               mask.at<std::uint8_t>(centre) != 0;
    };
    const auto offModels = [&](const cv::Rect &rect) {
        return !models_whole.empty() && !centreIn(rect, models_whole);
    };
    const auto onPaper = [&](const cv::Rect &item) {
        if (text || view.closed.empty() || !inBand(item))
            return true;
        const int h = std::clamp(item.height, 3, std::max(3, cvRound(.015 * extent)));
        const int y0 = item.y - h / 2 - 1, y1 = item.br().y + h / 2;
        if (y0 < 0 || y1 >= view.closed.rows)
            return true;
        int votes = 0, steps = 0;
        const bool top = item.y < page_box.y + band;
        for (int i = 0; i < 16; ++i) {
            const int x = item.x + (2 * i + 1) * item.width / 32;
            if (x < 0 || x >= view.closed.cols || !view.photo.at<uchar>(y0, x) ||
                !view.photo.at<uchar>(y1, x))
                continue;
            const int difference = view.closed.at<uchar>(y1, x) - view.closed.at<uchar>(y0, x);
            steps += (top ? difference : -difference) > 32;
            ++votes;
        }
        return votes < 12 || steps < .8 * votes;
    };
    std::vector<cv::Rect> written;
    std::vector<char> written_off;
    std::vector<char> line_inked(lines.size(), 0);
    for (std::size_t l = 0; l < lines.size(); ++l) {
        const auto &line = lines[l];
        cv::Rect ink_extent;
        bool inked = false;
        for (const auto &mark : marks)
            if ((mark.box & line).area() > 0 && mark.kind != "speck" &&
                (mark.box & line_boxes[l]).area() >= .5 * mark.box.area()) {
                inked = inked || (!mark.faint && mark.kind != "pencil");
                ink_extent |= mark.box;
            }
        line_inked[l] = inked;
        if (inked && ink_extent.area() > 0 && onPaper(ink_extent)) {
            written.push_back(ink_extent);
            written_off.push_back(line_off[l]);
        }
    }
    double text_height = 0.;
    {
        std::vector<double> heights;
        for (const auto &line : written)
            heights.push_back(line.height);
        if (heights.empty())
            for (const auto &mark : marks)
                if (mark.kind == "print" && !mark.faint)
                    heights.push_back(mark.box.height);
        text_height = heights.empty() ? .01 * extent : median(heights);
    }
    std::vector<char> line_rest(marks.size(), 0);
    for (std::size_t l = 0; l < lines.size(); ++l) {
        const cv::Rect &line_box = line_boxes[l];
        if (!line_inked[l] || line_box.width < line_box.height || line_off[l])
            continue;
        cv::Rect reach;
        for (const auto &mark : marks)
            if ((mark.box & lines[l]).area() > 0 && mark.kind != "speck" &&
                (mark.box & line_box).area() >= .5 * mark.box.area())
                reach |= mark.box;
        const int gap = std::max(1, cvRound(2. * text_height));
        for (bool grown = reach.area() > 0; grown;) {
            grown = false;
            for (std::size_t i = 0; i < marks.size(); ++i) {
                const auto &mark = marks[i];
                const int centre = mark.box.y + mark.box.height / 2;
                if (line_rest[i] || mark.text || mark.faint || mark.kind != "print" ||
                    centre < line_box.y || centre >= line_box.br().y ||
                    mark.box.x > reach.br().x + gap || mark.box.br().x < reach.x - gap)
                    continue;
                line_rest[i] = 1;
                reach |= mark.box;
                grown = true;
            }
        }
    }
    const auto restOfLine = [&](const PageMark &mark) {
        return line_rest[static_cast<std::size_t>(&mark - marks.data())] != 0;
    };
    cv::Rect staves;
    std::vector<double> staff_heights;
    std::vector<cv::Rect> staff_boxes;
    for (const auto &flat_box : inputs.staves) {
        const cv::Rect rect = rectOnGrid(grid, flat_box);
        if (rect.area() > 0 && centreIn(rect, region) && rect.width >= .15 * page_box.width &&
            !beyondPage(rect))
            staff_boxes.push_back(rect);
    }
    if (!text && !inputs.handwriting && staff_boxes.size() >= 3) {
        for (auto &mark : marks) {
            if (mark.faint || mark.kind != "print" || mark.text || beyondPage(mark.box))
                continue;
            for (const auto &staff : staff_boxes) {
                const double gap = staff.x - mark.box.br().x;
                const double dy = mark.box.y + .5 * mark.box.height - (staff.y + .5 * staff.height);
                if (gap < 0. || gap > .8 * staff.height || std::abs(dy) > .43 * staff.height ||
                    mark.box.height < .2 * staff.height || mark.box.height > .85 * staff.height ||
                    mark.box.width > 2. * staff.height || mark.box.width < .22 * mark.box.height)
                    continue;
                mark.text = true;
                break;
            }
        }
    }
    const std::size_t traced = staff_boxes.size();
    for (const auto &mark : marks)
        if (mark.kind == "staff" && centreIn(mark.box, region) && !inBand(mark.box) &&
            mark.box.width >= .25 * page_box.width && !beyondPage(mark.box) &&
            (traced == 0 ||
             std::any_of(staff_boxes.begin(),
                         staff_boxes.begin() + static_cast<std::ptrdiff_t>(traced),
                         [&](const cv::Rect &staff) { return (staff & mark.box).area() > 0; })))
            staff_boxes.push_back(mark.box);
    for (const auto &rect : staff_boxes) {
        staves |= rect;
        staff_heights.push_back(rect.height);
    }
    cv::Rect text_block;
    int block_lines = 0;
    if (!written.empty()) {
        std::vector<int> parent(written.size());
        for (std::size_t i = 0; i < written.size(); ++i)
            parent[i] = int(i);
        const std::function<int(int)> root = [&](int i) {
            return parent[std::size_t(i)] == i
                       ? i
                       : parent[std::size_t(i)] = root(parent[std::size_t(i)]);
        };
        for (std::size_t i = 0; i < written.size(); ++i)
            for (std::size_t j = i + 1; j < written.size(); ++j) {
                if (written_off[i] || written_off[j])
                    continue;
                const auto &a = written[i], &b = written[j];
                const int across = std::min(a.br().x, b.br().x) - std::max(a.x, b.x);
                const int apart = std::max(a.y, b.y) - std::min(a.br().y, b.br().y);
                if (across > -.05 * page_box.width && apart <= 2.5 * text_height)
                    parent[std::size_t(root(int(i)))] = root(int(j));
            }
        std::map<int, std::pair<double, cv::Rect>> blocks;
        std::map<int, int> counts;
        for (std::size_t i = 0; i < written.size(); ++i) {
            if (beyondPage(written[i]) || written_off[i])
                continue;
            auto &block = blocks[root(int(i))];
            block.first += written[i].area();
            block.second |= written[i];
            ++counts[root(int(i))];
        }
        double most = 0.;
        for (const auto &[id, block] : blocks)
            if (counts[id] >= 2 && block.first > most && !inBand(block.second)) {
                most = block.first;
                text_block = block.second;
                block_lines = counts[id];
            }
    }
    cv::Rect core = staves | text_block;
    nlohmann::json layers = {{"staves", staff_heights.size()},
                             {"text_block_lines", block_lines},
                             {"written_lines", written.size()}};
    cv::Rect attached = core, outlying;
    int attached_marks = 0, outlying_lines = 0, outlying_glyphs = 0, outlying_numbers = 0;
    std::vector<cv::Rect> numbers;
    if (core.area() > 0) {
        if (staves.area() > 0) {
            const double staff_height = median(staff_heights);
            const int attach = std::max(2, cvRound(.01 * extent));
            const cv::Rect reach = cv::Rect(cv::Point(core.x - cvRound(.15 * page_box.width),
                                                      core.y - cvRound(2. * staff_height)),
                                            cv::Point(core.br().x + cvRound(.03 * page_box.width),
                                                      core.br().y + cvRound(2. * staff_height))) &
                                   page_box;
            const double brace_reach = core.x - .015 * page_box.width;
            cv::Mat held = cv::Mat::zeros(grid.size, CV_8U);
            const auto hold = [&](const cv::Rect &rect) {
                cv::rectangle(held,
                              cv::Rect(rect.x - attach, rect.y - attach, rect.width + 2 * attach,
                                       rect.height + 2 * attach) &
                                  cv::Rect(cv::Point(), grid.size),
                              cv::Scalar(255), cv::FILLED);
            };
            for (const auto &rect : staff_boxes)
                hold(rect);
            std::vector<char> taken(marks.size(), 0);
            for (bool grown = true; grown;) {
                grown = false;
                for (std::size_t i = 0; i < marks.size(); ++i) {
                    const auto &mark = marks[i];
                    if (taken[i] || mark.faint || mark.kind == "edge line" ||
                        mark.kind == "pencil" || mark.kind == "staff" || inBand(mark.box) ||
                        (mark.box & reach) != mark.box ||
                        (mark.box.x < brace_reach && !mark.text) || beyondPage(mark.box))
                        continue;
                    const cv::Rect on = mark.box & cv::Rect(cv::Point(), grid.size);
                    if (on.area() <= 0 || cv::countNonZero(held(on)) == 0)
                        continue;
                    taken[i] = 1;
                    attached |= mark.box;
                    ++attached_marks;
                    if (mark.kind != "speck") {
                        hold(mark.box);
                        grown = true;
                    }
                }
            }
        }
        outlying = attached;
        const double middle = page_box.x + page_box.width / 2.;
        const auto usual = [&](const cv::Rect &item) {
            const bool above = item.br().y <= outlying.y + text_height,
                       below =
                           item.y >= outlying.br().y - text_height || (item & outlying).area() > 0;
            const bool across =
                (item.br().x > outlying.x - .1 * page_box.width &&
                 item.x < outlying.br().x + .1 * page_box.width) ||
                std::abs((item.x + item.br().x) / 2. - middle) <= .15 * page_box.width;
            return (above || below) && across;
        };
        const auto placed = [&](const cv::Rect &group) {
            const double above = outlying.y - group.br().y, below = group.y - outlying.br().y;
            const bool up_down = (above >= 0. && above <= .125 * page_box.height) ||
                                 (below >= 0. && below <= .125 * page_box.height);
            const double centre = (group.x + group.br().x) / 2.,
                         content_centre = (outlying.x + outlying.br().x) / 2.;
            const bool across = std::abs(group.x - outlying.x) <= .06 * page_box.width ||
                                std::abs(group.br().x - outlying.br().x) <= .06 * page_box.width ||
                                std::abs(centre - content_centre) <= .08 * page_box.width;
            const bool folio = !text && written.size() >= 4 &&
                               group.height >= .007 * page_box.height &&
                               group.width <= 3. * group.height &&
                               (std::abs(centre - middle) < .04 * page_box.width ||
                                std::abs(centre - middle) > .37 * page_box.width);
            return up_down && (across || folio) && onPaper(group);
        };
        std::vector<cv::Rect> texts;
        for (const auto &line : written)
            if (!beyondPage(line))
                texts.push_back(line);
        for (const auto &mark : marks)
            if (mark.text && !mark.faint && mark.kind != "speck" && mark.kind != "pencil" &&
                !beyondPage(mark.box))
                texts.push_back(mark.box);
        std::vector<char> accepted_text(texts.size(), 0);
        for (bool grown = true; grown;) {
            grown = false;
            for (std::size_t i = 0; i < texts.size(); ++i)
                if (!accepted_text[i] && (texts[i] & outlying) != texts[i] && usual(texts[i])) {
                    accepted_text[i] = 1;
                    outlying |= texts[i];
                    ++outlying_lines;
                    grown = true;
                }
        }
        std::vector<cv::Rect> glyphs;
        for (const auto &mark : marks)
            if (!mark.faint && (mark.kind == "print" || mark.kind == "speck") &&
                mark.box.height >= .5 * text_height && mark.box.height <= 2.5 * text_height &&
                (mark.box & attached).area() == 0 && !beyondPage(mark.box))
                glyphs.push_back(mark.box);
        std::vector<char> used(glyphs.size(), 0);
        for (std::size_t i = 0; i < glyphs.size(); ++i) {
            if (used[i])
                continue;
            cv::Rect group = glyphs[i];
            int members = 1;
            used[i] = 1;
            for (bool grown = true; grown;) {
                grown = false;
                for (std::size_t j = 0; j < glyphs.size(); ++j) {
                    if (used[j])
                        continue;
                    const cv::Rect near(group.x - cvRound(.8 * text_height), group.y,
                                        group.width + cvRound(1.6 * text_height), group.height);
                    if ((glyphs[j] & near).area() > 0) {
                        group |= glyphs[j];
                        used[j] = 1;
                        ++members;
                        grown = true;
                    }
                }
            }
            if (members > 6 || group.width > .08 * page_box.width)
                continue;
            const cv::Rect around(
                group.x - cvRound(2. * text_height), group.y - cvRound(2. * text_height),
                group.width + cvRound(4. * text_height), group.height + cvRound(4. * text_height));
            bool alone = true;
            for (const auto &mark : marks)
                if (!mark.faint && mark.kind != "speck" && (mark.box & around).area() > 0 &&
                    (mark.box & group) != mark.box) {
                    alone = false;
                    break;
                }
            if (alone && placed(group)) {
                outlying |= group;
                ++outlying_glyphs;
            }
        }
        std::vector<std::size_t> digits;
        for (std::size_t i = 0; i < marks.size(); ++i) {
            const auto &mark = marks[i];
            if ((mark.kind == "print" || mark.kind == "speck" || mark.kind == "pencil") &&
                mark.box.height >= .5 * text_height && mark.box.height <= 2.5 * text_height &&
                mark.box.height >= .75 * mark.box.width && (mark.box & attached).area() == 0 &&
                !beyondPage(mark.box))
                digits.push_back(i);
        }
        std::vector<char> grouped(digits.size(), 0);
        for (std::size_t a = 0; a < digits.size(); ++a) {
            if (grouped[a])
                continue;
            cv::Rect group = marks[digits[a]].box;
            int members = 1;
            double inked = marks[digits[a]].area;
            grouped[a] = 1;
            for (bool grown = true; grown;) {
                grown = false;
                const int spacing = std::max(cvRound(.8 * text_height), group.height);
                const cv::Rect near(group.x - spacing, group.y, group.width + 2 * spacing,
                                    group.height);
                for (std::size_t b = 0; b < digits.size(); ++b)
                    if (!grouped[b] && (marks[digits[b]].box & near).area() > 0) {
                        group |= marks[digits[b]].box;
                        inked += marks[digits[b]].area;
                        grouped[b] = 1;
                        ++members;
                        grown = true;
                    }
            }
            if (10 * group.width < 3 * group.height ||
                inked < .1 * double(group.height) * group.height)
                continue;
            if (members > 4 || group.width > 4 * group.height || (group & outlying) == group ||
                !centreIn(group, whole))
                continue;
            const int reach = cvRound(2. * text_height);
            const cv::Rect around(group.x - reach, group.y - reach, group.width + 2 * reach,
                                  group.height + 2 * reach);
            bool alone = true;
            for (const auto &mark : marks)
                if ((mark.box & around).area() > 0 && (mark.box & group) != mark.box &&
                    (mark.box & outlying) != mark.box && 3 * mark.box.height >= group.height) {
                    alone = false;
                    break;
                }
            if (alone && placed(group)) {
                outlying |= group;
                ++outlying_numbers;
                numbers.push_back(group);
            }
        }
    }
    const cv::Rect reach = outlying;
    if (inputs.page_bounds && core.area() > 0) {
        const cv::Rect page_rect(cv::Point(int(std::floor(pageBound(CropSide::Left))),
                                           int(std::floor(pageBound(CropSide::Top)))),
                                 cv::Point(int(std::ceil(pageBound(CropSide::Right))),
                                           int(std::ceil(pageBound(CropSide::Bottom)))));
        core &= page_rect;
        attached &= page_rect;
        outlying &= page_rect;
    }
    {
        nlohmann::json texts = nlohmann::json::array();
        for (const auto &line : written)
            if (texts.size() < 80)
                texts.push_back({toFlat(CropSide::Left, line.x), toFlat(CropSide::Top, line.y),
                                 toFlat(CropSide::Right, line.br().x),
                                 toFlat(CropSide::Bottom, line.br().y),
                                 (line & outlying) == line && outlying.area() > 0});
        layers["written_flat"] = texts;
    }
    layers["attached_marks"] = attached_marks;
    layers["outlying_lines"] = outlying_lines;
    layers["outlying_glyphs"] = outlying_glyphs;
    layers["outlying_numbers"] = outlying_numbers;
    const auto flatBox = [&](const cv::Rect &rect) {
        return nlohmann::json{toFlat(CropSide::Left, rect.x), toFlat(CropSide::Top, rect.y),
                              toFlat(CropSide::Right, rect.br().x),
                              toFlat(CropSide::Bottom, rect.br().y)};
    };
    if (!numbers.empty()) {
        nlohmann::json boxes = nlohmann::json::array();
        for (const auto &number : numbers)
            boxes.push_back(flatBox(number));
        layers["numbers_flat"] = boxes;
    }
    if (core.area() > 0) {
        layers["core_flat"] = flatBox(core);
        layers["attached_flat"] = flatBox(attached);
        layers["outlying_flat"] = flatBox(outlying);
    }
    checks.report["layers"] = layers;
    const double engines_area = std::max(1., (box.x1 - box.x0) * (box.y1 - box.y0));
    bool text_sides = outlying.area() > 0 && !written.empty();
    if (text_sides) {
        const int slack = std::max(2, cvRound(.002 * extent));
        const auto setBy = [&](int at, bool low, bool horizontal) {
            for (const auto &line : written) {
                const int edge =
                    horizontal ? (low ? line.y : line.br().y) : (low ? line.x : line.br().x);
                if (std::abs(edge - at) <= slack)
                    return true;
            }
            return false;
        };
        text_sides = setBy(outlying.x, true, false) && setBy(outlying.br().x, false, false) &&
                     setBy(outlying.y, true, true) && setBy(outlying.br().y, false, true);
    }
    const bool model_sure = outlying.area() >= .5 * engines_area || text_sides;
    checks.report["model_sure"] = model_sure;
    checks.report["text_sides"] = text_sides;
    const auto whyNone = [&](const PageMark &mark) -> std::string {
        if (mark.kind == "speck" || mark.kind == "edge line" || mark.kind == "pencil")
            return mark.kind;
        if (mark.faint)
            return "faint";
        if (inBand(mark.box) && !mark.text)
            return "edge band";
        return "";
    };
    const auto noneOfIt = [&](const PageMark &mark) { return !whyNone(mark).empty(); };
    std::vector<cv::Rect> unrecognised;
    for (const auto &mark : marks)
        if (!noneOfIt(mark) && (mark.box & outlying) != mark.box)
            unrecognised.push_back(mark.box);
    checks.report["unrecognised_marks"] = unrecognised.size();
    std::vector<cv::Rect> pictures;
    {
        cv::Mat ink = cv::Mat::zeros(grid.size, CV_8U);
        std::vector<std::size_t> dark;
        for (std::size_t i = 0; i < marks.size(); ++i) {
            const auto &mark = marks[i];
            if (mark.faint || mark.kind == "speck" || mark.kind == "edge line" ||
                mark.kind == "pencil" || mark.kind == "staff")
                continue;
            dark.push_back(i);
            cv::rectangle(ink, mark.box, cv::Scalar(255), cv::FILLED);
        }
        const int r = std::max(1, cvRound(.01 * extent));
        detail::dilate(ink, ink, cv::getStructuringElement(cv::MORPH_RECT, {2 * r + 1, 2 * r + 1}));
        cv::Mat labels;
        const int count = cv::connectedComponents(ink, labels, 8, CV_32S);
        std::vector<cv::Rect> boxes(static_cast<std::size_t>(std::max(0, count)));
        std::vector<double> areas(boxes.size(), 0.), texts(boxes.size(), 0.);
        for (const auto i : dark) {
            const auto &mark = marks[i];
            const cv::Point centre = (mark.box.tl() + mark.box.br()) / 2;
            const int label = labels.at<int>(std::clamp(centre.y, 0, grid.size.height - 1),
                                             std::clamp(centre.x, 0, grid.size.width - 1));
            if (label <= 0)
                continue;
            const auto l = static_cast<std::size_t>(label);
            boxes[l] |= mark.box;
            areas[l] += mark.area;
            if (mark.text)
                texts[l] += mark.area;
        }
        for (std::size_t l = 1; l < boxes.size(); ++l) {
            const cv::Rect &b = boxes[l];
            if (b.width < extent / 12. || b.height < extent / 12. || areas[l] < b.area() / 16. ||
                texts[l] > .3 * areas[l])
                continue;
            const int to_left = b.x - page_box.x, to_right = page_box.br().x - b.br().x,
                      to_top = b.y - page_box.y, to_bottom = page_box.br().y - b.br().y;
            const bool beside = std::min(to_left, to_right) <= std::min(to_top, to_bottom);
            const bool along =
                inBand(b) && (beside ? b.height >= 4 * b.width : b.width >= 4 * b.height);
            if (!along)
                pictures.push_back(b);
        }
    }
    checks.report["picture_regions"] = pictures.size();
    const auto correct = [&](CropSide side, double to, const std::string &check,
                             const std::string &because, nlohmann::json evidence) {
        if (std::abs(to - box.edge(side)) < .5)
            return;
        SideCorrection correction;
        correction.side = side;
        correction.check = check;
        correction.from = toFlat(side, box.edge(side));
        correction.to = toFlat(side, to);
        correction.because = because;
        evidence["moves_percent"] = percent(side, (to - box.edge(side)) * inward(side));
        correction.evidence = std::move(evidence);
        checks.corrections.push_back(std::move(correction));
        box.set(side, to);
    };
    const auto alongside = [&](CropSide side, const cv::Rect &rect) {
        return horizontalSide(side) ? rect.br().x > box.x0 && rect.x < box.x1
                                    : rect.br().y > box.y0 && rect.y < box.y1;
    };
    const auto outerEdge = [&](CropSide side, const cv::Rect &rect) {
        return double(side == CropSide::Left    ? rect.x
                      : side == CropSide::Top   ? rect.y
                      : side == CropSide::Right ? rect.br().x
                                                : rect.br().y);
    };
    std::vector<Box> systems;
    std::vector<double> heights;
    for (const auto &staff : inputs.staves) {
        if (staff.width < .5 * box_flat.width || staff.height < .003 * box_flat.height ||
            staff.height > .065 * box_flat.height || staff.width < 5. * staff.height ||
            (staff & box_flat).width < .8 * staff.width ||
            (staff & box_flat).height < .8 * staff.height)
            continue;
        systems.push_back(boxOnGrid(grid, staff));
        heights.push_back(staff.height * grid.ppu);
    }
    const double height = heights.empty() ? 0. : median(std::move(heights));
    systems.erase(std::remove_if(systems.begin(), systems.end(),
                                 [&](const Box &s) {
                                     return s.y1 - s.y0 < .7 * height ||
                                            s.y1 - s.y0 > 1.75 * height;
                                 }),
                  systems.end());
    const auto outsideSystems = [&](CropSide side, double now, double target) {
        if (horizontalSide(side) || systems.size() < 6 || staves.empty() ||
            (now - target) * inward(side) < .025 * box.size(side) ||
            std::abs(outerEdge(side, staves) - target) > .25 * height)
            return false;
        std::vector<double> ends;
        for (const auto &s : systems)
            ends.push_back(s.edge(side));
        const double aligned = median(ends);
        if ((aligned - target) * inward(side) < 1.5 * height ||
            (now - aligned) * inward(side) > .25 * height)
            return false;
        const auto agree = std::count_if(ends.begin(), ends.end(), [&](double end) {
            return std::abs(end - aligned) < .5 * height;
        });
        const auto distant = std::count_if(ends.begin(), ends.end(), [&](double end) {
            return (aligned - end) * inward(side) > 1.25 * height;
        });
        const int count = static_cast<int>(systems.size());
        return distant > 0 && 6 * distant <= count && 5 * agree >= 4 * count;
    };
    const auto cutsSystem = [&](CropSide side, double now, double target) {
        return systems.size() >= 3 &&
               std::any_of(systems.begin(), systems.end(), [&](const Box &s) {
                   return (s.edge(side) - now) * inward(side) >= 0. &&
                          (target - s.edge(side)) * inward(side) > .08 * height;
               });
    };
    const double pad = std::max(1., .002 * extent);
    const bool better_engine = !inputs.handwriting && rules.better_engine &&
                               !(rules.model && core.area() > 0 && model_sure);
    const std::optional<cv::Rect2d> classic_box =
        better_engine && inputs.classic_box ? inputs.classic_box() : std::nullopt;
    for (const auto side : kCropSides) {
        nlohmann::json seen = nlohmann::json::object();
        if (models.empty() && inputs.page_bounds &&
            (pageBound(side) - box.edge(side)) * inward(side) > 0.)
            correct(side, pageBound(side), "exposed backing", "the side extends past the paper",
                    {});
        if (rules.fold_crossed && !caps.empty()) {
            const double now = box.edge(side);
            double content_edge = kNaN;
            for (const auto &mark : marks)
                if (mark.content && alongside(side, mark.box)) {
                    const double at = outerEdge(side, mark.box);
                    if (std::isnan(content_edge) || (at - content_edge) * inward(side) < 0.)
                        content_edge = at;
                }
            if (std::isfinite(content_edge) && (content_edge - now) * inward(side) > pad) {
                const bool horizontal = horizontalSide(side);
                const int a0 = int(std::floor(std::min(now, content_edge))),
                          a1 = int(std::ceil(std::max(now, content_edge)));
                int lines_across = 0, beyond = 0;
                for (int t = box.first(side); t < box.last(side); ++t) {
                    if (t < 0 || t >= (horizontal ? caps.cols : caps.rows))
                        continue;
                    ++lines_across;
                    for (int a = std::max(0, a0);
                         a < std::min(a1, horizontal ? caps.rows : caps.cols); ++a)
                        if (horizontal ? caps.at<std::uint8_t>(a, t)
                                       : caps.at<std::uint8_t>(t, a)) {
                            ++beyond;
                            break;
                        }
                }
                double target =
                    withinPage(side, lowSide(side) ? content_edge - pad : content_edge + pad);
                if (!horizontalSide(side) && cutsSystem(side, now, target)) {
                    const int sign = inward(side);
                    for (const auto &s : systems) {
                        const double at = s.edge(side);
                        const double outside = sign * (target - at);
                        if (outside < .08 * height || outside > 1.5 * height ||
                            (at - now) * sign < 0.)
                            continue;
                        const auto a = grid.flat({s.x0, s.y0}), b = grid.flat({s.x1, s.y1});
                        const double pitch = .25 * height / grid.ppu;
                        if (rulingAtCut(view, {a.x, a.y, b.x, b.y}, side, toFlat(side, target),
                                        pitch))
                            target = withinPage(side, at - sign * .3 * height);
                    }
                }
                const double moved = percent(side, (target - now) * inward(side));
                const double share = lines_across ? double(beyond) / lines_across : 0.;
                if (share >= .5 && moved > 0. && moved <= rules.cap_most)
                    correct(side, target, "fold crossed",
                            "beyond a fold or another page's edge lies the side",
                            {{"beyond_share", share}});
                else if (share >= .5)
                    seen["fold_crossed"] = {{"beyond_share", share}, {"moves_percent", moved}};
            }
        }
        if (rules.model) {
            const double now = box.edge(side);
            double accepted = kNaN, reaches = kNaN;
            if (core.area() > 0) {
                accepted = outerEdge(side, outlying);
                reaches = outerEdge(side, reach);
            } else {
                for (const auto &line : written)
                    if (alongside(side, line) && !beyondPage(line)) {
                        const double at = outerEdge(side, line);
                        if (std::isnan(reaches) || (at - reaches) * inward(side) < 0.)
                            reaches = at;
                    }
                if (std::isfinite(reaches))
                    accepted = withinPage(side, reaches);
            }
            if (std::isfinite(accepted)) {
                nlohmann::json evidence = nlohmann::json::object();
                if (core.area() > 0) {
                    evidence["core"] = toFlat(side, outerEdge(side, core));
                    evidence["attached"] = toFlat(side, outerEdge(side, attached));
                    evidence["outlying"] = toFlat(side, outerEdge(side, outlying));
                } else {
                    evidence["text"] = toFlat(side, accepted);
                }
                double out_target = lowSide(side) ? accepted - pad : accepted + pad;
                const double reach_target = lowSide(side) ? reaches - pad : reaches + pad;
                bool past_page = false;
                if (inputs.page_bounds) {
                    const double bound = pageBound(side);
                    past_page = (reach_target - bound) * inward(side) < -pad;
                    if (past_page) {
                        evidence["page_bound"] = toFlat(side, bound);
                        evidence["reaches"] = toFlat(side, reaches);
                    }
                    out_target = withinPage(side, out_target);
                }
                if (past_page && (reach_target - now) * inward(side) < -pad) {
                    evidence["not_made"] = "the content's outermost item lies past the page";
                    seen["model"] = evidence;
                } else if ((out_target - now) * inward(side) < -pad) {
                    const double moved = percent(side, (now - out_target) * inward(side));
                    evidence["moves_percent"] = -moved;
                    if (outsideSystems(side, now, out_target)) {
                        evidence["not_made"] = "isolated traces reach beyond the aligned systems";
                        seen["model"] = evidence;
                    } else if ((now - out_target) * inward(side) / extent * 100. <=
                               std::max(rules.model_extend_most,
                                        inputs.system_extension[static_cast<std::size_t>(side)]))
                        correct(side, out_target, "content model",
                                "the content's outermost item lies beyond the side", evidence);
                    else {
                        evidence["not_made"] = "beyond the bound";
                        seen["model"] = evidence;
                    }
                } else if (!inputs.handwriting && core.area() > 0 && model_sure) {
                    double stop = accepted;
                    std::string stopped_by = "accepted content";
                    const int near = std::max(1, cvRound(.006 * extent));
                    const cv::Rect accepted_near(outlying.x - near, outlying.y - near,
                                                 outlying.width + 2 * near,
                                                 outlying.height + 2 * near);
                    const auto away = [&](const cv::Rect &rect) {
                        return (rect & accepted_near).area() == 0;
                    };
                    const auto beyondPaper = [&](const cv::Rect &rect) {
                        if (paper.empty())
                            return false;
                        const cv::Point centre = (rect.tl() + rect.br()) / 2;
                        return centre.x >= 0 && centre.y >= 0 && centre.x < paper.cols &&
                               centre.y < paper.rows && !paper.at<std::uint8_t>(centre) &&
                               (rect & outlying).area() == 0;
                    };
                    const auto longDarkLine = [&](const PageMark &mark) {
                        if (!mark.line || mark.faint)
                            return false;
                        const bool upright = mark.box.height > mark.box.width;
                        return (upright ? mark.box.height : mark.box.width) >=
                               .25 * (upright ? page_box.height : page_box.width);
                    };
                    const auto printedBorder = [&](const PageMark &mark) {
                        if (!longDarkLine(mark))
                            return false;
                        if (!inBand(mark.box))
                            return true;
                        const bool upright = mark.box.height > mark.box.width;
                        for (const auto &other : marks) {
                            if (&other == &mark || !longDarkLine(other) ||
                                (other.box.height > other.box.width) != upright)
                                continue;
                            const double gap = upright ? std::abs((other.box.x + other.box.br().x) -
                                                                  (mark.box.x + mark.box.br().x)) /
                                                             2.
                                                       : std::abs((other.box.y + other.box.br().y) -
                                                                  (mark.box.y + mark.box.br().y)) /
                                                             2.;
                            if (gap > 0. && gap <= .02 * extent)
                                return true;
                        }
                        return false;
                    };
                    const auto plainlyNone = [&](const PageMark &mark) {
                        if (mark.kind == "staff" || printedBorder(mark))
                            return false;
                        if (mark.kind == "pencil" && away(mark.box))
                            return true;
                        if (mark.text || restOfLine(mark))
                            return false;
                        if (mark.of_the_sheet || beyondPaper(mark.box))
                            return true;
                        if (mark.kind == "speck" && (mark.box & outlying).area() == 0)
                            return true;
                        if (mark.kind == "edge line")
                            return true;
                        if (inBand(mark.box) && away(mark.box))
                            return true;
                        return (mark.kind == "speck" || mark.faint) && away(mark.box);
                    };
                    const bool clean_text = text_sides && staves.area() <= 0;
                    const auto level = [&](const cv::Rect &rect) {
                        return horizontalSide(side)
                                   ? rect.br().x > outlying.x && rect.x < outlying.br().x
                                   : rect.br().y > outlying.y && rect.y < outlying.br().y;
                    };
                    const auto stopAt = [&](double at, const std::string &by) {
                        if ((at - now) * inward(side) >= -pad && (at - stop) * inward(side) < 0.) {
                            stop = at;
                            stopped_by = by;
                        }
                    };
                    for (const auto &mark : marks)
                        if (alongside(side, mark.box) && (mark.box & outlying) != mark.box &&
                            !beyondPage(mark.box) &&
                            (!offModels(mark.box) || mark.kind == "staff" || printedBorder(mark)) &&
                            (clean_text ? mark.kind == "staff" || printedBorder(mark) ||
                                              (level(mark.box) && ((mark.text && !mark.faint &&
                                                                    mark.kind != "pencil") ||
                                                                   restOfLine(mark)))
                                        : !plainlyNone(mark)))
                            stopAt(outerEdge(side, mark.box),
                                   "a mark not plainly none of the content (" + mark.kind + ")");
                    for (std::size_t l = 0; l < line_boxes.size(); ++l)
                        if (alongside(side, line_boxes[l]) && !beyondPage(line_boxes[l]) &&
                            !line_off[l] &&
                            (clean_text ? line_inked[l] && level(line_boxes[l])
                                        : line_inked[l] || !away(line_boxes[l])))
                            stopAt(outerEdge(side, line_boxes[l]),
                                   "a line of text the models found");
                    for (const auto &picture : pictures)
                        if (alongside(side, picture) && !beyondPage(picture))
                            stopAt(outerEdge(side, picture), "a picture-like region");
                    if (side == CropSide::Left) {
                        const double own =
                            ownLabelsReach(ink_allowed, staff_boxes, box,
                                           std::max(1, cvRound(.015 * (box.x1 - box.x0))));
                        if (std::isfinite(own) && own - now >= -pad && own < stop) {
                            stop = own;
                            stopped_by = "the labels before the page's systems";
                        }
                    }
                    for (bool moved_out = true; moved_out;) {
                        moved_out = false;
                        for (const auto &mark : marks) {
                            if (!alongside(side, mark.box) || mark.faint || mark.kind == "speck" ||
                                mark.kind == "edge line" || mark.kind == "pencil" ||
                                mark.of_the_sheet || beyondPage(mark.box) || offModels(mark.box) ||
                                beyondPaper(mark.box))
                                continue;
                            const double at = outerEdge(side, mark.box),
                                         low = horizontalSide(side) ? mark.box.y : mark.box.x,
                                         high = horizontalSide(side) ? mark.box.br().y
                                                                     : mark.box.br().x;
                            if ((at - now) * inward(side) >= -pad && low < stop - pad &&
                                high > stop + pad) {
                                stop = at;
                                stopped_by =
                                    "a mark the trim would cut through (" + mark.kind + ")";
                                moved_out = true;
                            }
                        }
                    }
                    const double in_target =
                        withinPage(side, lowSide(side) ? stop - pad : stop + pad);
                    const double moved = percent(side, (in_target - now) * inward(side));
                    evidence["stopped_by"] = stopped_by;
                    evidence["moves_percent"] = moved;
                    nlohmann::json passed = nlohmann::json::object();
                    double covered = 0.;
                    for (const auto &mark : marks)
                        if (alongside(side, mark.box)) {
                            const double at = outerEdge(side, mark.box);
                            if ((at - in_target) * inward(side) < 0. &&
                                (at - now) * inward(side) >= -pad) {
                                const auto why = offModels(mark.box)
                                                     ? std::string("off the models' page")
                                                     : whyNone(mark);
                                const auto key = why.empty() ? std::string("accepted") : why;
                                passed[key] = passed.value(key, 0) + 1;
                                if (why == "speck" || why == "faint" || why == "pencil")
                                    covered += mark.area;
                            }
                        }
                    evidence["passed"] = passed;
                    const double strip_area =
                        std::abs(now - in_target) *
                        std::max(1., horizontalSide(side) ? box.x1 - box.x0 : box.y1 - box.y0);
                    const double coverage = covered / std::max(1., strip_area);
                    evidence["coverage"] = coverage;
                    if ((in_target - now) * inward(side) > pad && coverage >= rules.dense) {
                        evidence["not_made"] = "dense fine marks in the strip (a picture's lines)";
                        seen["model"] = evidence;
                    } else if ((in_target - now) * inward(side) <= pad &&
                               (out_target - now) * inward(side) > pad) {
                        evidence["not_made"] = "stopped where the side is";
                        evidence["stop"] = toFlat(side, stop);
                        seen["model"] = evidence;
                    } else if ((in_target - now) * inward(side) > pad) {
                        if (cutsSystem(side, now, in_target)) {
                            evidence["not_made"] = "the trim would cut a staff";
                            seen["model"] = evidence;
                        } else if (models.empty() && !inputs.scan_page &&
                                   ((horizontalSide(side) && passed.value("accepted", 0) >= 2) ||
                                    printedStrip(view.marks, box, side, in_target))) {
                            evidence["not_made"] = "printed text or a frame in the strip";
                            seen["model"] = evidence;
                        } else if (moved <= rules.model_trim_most)
                            correct(side, in_target, "content model",
                                    "beyond the content lies only what is none of it", evidence);
                        else {
                            evidence["not_made"] = "beyond the bound";
                            seen["model"] = evidence;
                        }
                    }
                } else if (core.area() > 0) {
                    evidence["not_made"] =
                        "the model's content holds less than half the engines' box";
                    seen["model"] = evidence;
                }
            }
        }
        if (classic_box) {
            const double other = boxOnGrid(grid, *classic_box).edge(side);
            const double now = box.edge(side);
            const bool inward_move = (other - now) * inward(side) > 0.;
            if (inward_move && percent(side, std::abs(other - now)) > rules.engines_agree) {
                nlohmann::json in_strip = nlohmann::json::object();
                bool content = false;
                for (const auto &mark : marks) {
                    if (!alongside(side, mark.box))
                        continue;
                    const double at = outerEdge(side, mark.box);
                    if ((at - other) * inward(side) >= 0. || (at - now) * inward(side) < -pad)
                        continue;
                    in_strip[mark.kind] = in_strip.value(mark.kind, 0) + 1;
                    content = content || !noneOfIt(mark) || (mark.text && !mark.faint);
                }
                seen["engines"] = {{"classic", toFlat(side, other)},
                                   {"layer", toFlat(side, now)},
                                   {"strip", in_strip}};
                if (!content)
                    correct(side, other, "better engine",
                            "the strip between the engines' sides holds none of the content",
                            seen["engines"]);
            }
        }
        if (!seen.empty())
            checks.report[std::string("seen_") + sideName(side)] = seen;
    }
    if (rules.model && models.empty() && !inputs.scan_page && inputs.staves.size() >= 3 &&
        !inputs.paper.empty() && !coarse.bgr.empty()) {
        const auto low = grid.flat({box.x0, box.y0}), high = grid.flat({box.x1 - 1., box.y1 - 1.});
        double top = inputs.paper.front().y;
        for (const auto &p : inputs.paper)
            top = std::min(top, p.y);
        if (inputs.page_bounds)
            top = std::max(top, inputs.page_bounds->y);
        const Box onPaper = boxOnGrid(coarse.grid, {low, high});
        Box paper = onPaper;
        for (const auto &corner : inputs.paper) {
            const auto point = coarse.grid.pixel(corner);
            paper.y0 = std::min(paper.y0, point.y);
            paper.x0 = std::min(paper.x0, point.x);
            paper.x1 = std::max(paper.x1, point.x);
        }
        const auto numbers = marginalNumbers(coarse, onPaper, paper);
        for (const auto side : {CropSide::Top, CropSide::Left, CropSide::Right}) {
            if ((onPaper.edge(side) - numbers.edge(side)) * inward(side) < .5)
                continue;
            const auto edge = numbers.edge(side);
            const auto p = grid.pixel(coarse.grid.flat({edge, edge}));
            const auto at = horizontalSide(side) ? p.y : p.x;
            if ((box.edge(side) - at) * inward(side) > .5)
                correct(side, at, "print cut", "an isolated page number near the upper margin", {});
        }
        const auto lower = marginEnd(coarse, onPaper, CropSide::Bottom, true);
        if (lower) {
            if (const auto end = versesBelow(coarse, onPaper, *lower, inputs.handwriting))
                correct(CropSide::Bottom, grid.pixel(coarse.grid.flat({0., *end})).y, "print cut",
                        "additional lines of text below the music", {});
        }
        const auto upper = marginEnd(coarse, onPaper, CropSide::Top, true);
        const auto heading =
            musicHeader(coarse, onPaper, upper.value_or(coarse.grid.pixel({0., top}).y));
        if (heading) {
            const auto bounds =
                boxOnGrid(grid, {coarse.grid.flat({heading->x0, heading->y0}),
                                 coarse.grid.flat({heading->x1 - 1., heading->y1 - 1.})});
            for (const auto side : {CropSide::Top, CropSide::Left, CropSide::Right}) {
                const double stop = side == CropSide::Top && upper
                                        ? bounds.edge(side)
                                        : withinPage(side, bounds.edge(side));
                if ((box.edge(side) - stop) * inward(side) > .5)
                    correct(side, stop, "print cut", "a heading above the music", {});
            }
        }
    }
    if (rules.model && models.empty() && !inputs.scan_page && inputs.staves.empty()) {
        const auto profiles = sheetProfiles(coarse, boxOnGrid(coarse.grid, box_flat));
        if (fullBleed(profiles)) {
            for (auto side : kCropSides) {
                const double at = profiles[static_cast<std::size_t>(side)].artwork.outer;
                const auto p = grid.pixel(coarse.grid.flat({at, at}));
                correct(side, horizontalSide(side) ? p.y : p.x, "print cut",
                        "the artwork reaches the sheet edge", {});
            }
            return checks;
        }
        const auto a = coarse.grid.pixel(inputs.page.front());
        Box page{a.x, a.y, a.x, a.y};
        for (auto point : inputs.page) {
            const auto p = coarse.grid.pixel(point);
            page.x0 = std::min(page.x0, p.x);
            page.x1 = std::max(page.x1, p.x);
            page.y0 = std::min(page.y0, p.y);
            page.y1 = std::max(page.y1, p.y);
        }

        auto frame = framedPaper(coarse, page);
        if (!frame) {
            page = boxOnGrid(coarse.grid, box_flat);
            frame = framedPaper(coarse, page);
        }
        if (frame)
            for (auto side : kCropSides) {
                const auto &fit = (*frame)[static_cast<std::size_t>(side)];
                const int sign = inward(side);
                const double rule =
                    side == CropSide::Top ? crossingTitle(coarse, page, fit) : fit.rule;
                const double at = rule - sign * .003 * page.size(side);
                const auto p = grid.pixel(coarse.grid.flat({at, at}));
                const double to = horizontalSide(side) ? p.y : p.x;
                if (!horizontalSide(side) && fit.paper.share > .8 && !view.marks.empty()) {
                    const double outer = grid.pixel(coarse.grid.flat({fit.paper.outer, 0.})).x;
                    const double over = (outer - box.edge(side)) * sign;
                    if (over > .004 * box.size(side) && over < .065 * box.size(side) &&
                        (to - outer) * sign > .01 * box.size(side) &&
                        !printedStrip(view.marks, box, side, outer)) {
                        const int lo = cvFloor(std::min(to, outer)),
                                  hi = cvCeil(std::max(to, outer));
                        const cv::Rect margin = cv::Rect(lo, cvFloor(box.y0), hi - lo,
                                                         cvCeil(box.y1) - cvFloor(box.y0)) &
                                                cv::Rect({}, view.marks.size());
                        const bool clear = margin.width == hi - lo &&
                                           margin.height == cvCeil(box.y1) - cvFloor(box.y0) &&
                                           !cv::countNonZero(view.marks(margin));
                        correct(side, clear ? to : outer, "exposed backing",
                                "the content extends beyond the sheet surrounding the frame", {});
                        continue;
                    }
                }
                if ((box.edge(side) - to) * sign > .002 * box.size(side) &&
                    std::isfinite(fit.paper.position))
                    correct(side, to, "print cut",
                            "the printed border continues outside the content", {});
            }
    }
    return checks;
}

nlohmann::json checksReport(const CropChecks &checks) {
    nlohmann::json report = checks.report;
    nlohmann::json corrections = nlohmann::json::array();
    for (const auto &correction : checks.corrections)
        corrections.push_back({{"side", sideName(correction.side)},
                               {"check", correction.check},
                               {"from_flat", correction.from},
                               {"to_flat", correction.to},
                               {"because", correction.because},
                               {"evidence", correction.evidence}});
    report["corrections"] = corrections;
    report["diagnostics"] = checks.diagnostics;
    return report;
}
} // namespace dewarper::detail
