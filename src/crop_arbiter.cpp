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

struct FoundEdge {
    double position = kNaN, inner = kNaN, outer = kNaN;
    double share = 0., step = 0.;
};
FoundEdge findEdge(const cv::Mat &closed, const Box &box, CropSide side, double around, double band,
                   double least_step) {
    FoundEdge found;
    cv::Mat smooth;
    cv::GaussianBlur(closed, smooth, cv::Size(), 1.5);
    const bool horizontal = horizontalSide(side);
    const int across = horizontal ? smooth.rows : smooth.cols;
    const int lo = std::max(1, int(std::floor(around - band))),
              hi = std::min(across - 2, int(std::ceil(around + band)));
    std::vector<double> positions, steps;
    int lines = 0;
    for (int t = box.first(side); t < box.last(side); ++t) {
        if (t < 0 || t >= (horizontal ? smooth.cols : smooth.rows))
            continue;
        ++lines;
        const auto value = [&](int a) {
            return double(horizontal ? smooth.at<std::uint8_t>(a, t)
                                     : smooth.at<std::uint8_t>(t, a));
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
        if (contrast >= least_step) {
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

struct StripReading {
    double marked = 0., gap = 0.;
    double strip_end = kNaN, own_start = kNaN;
};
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
    int run = 0, run_start = -1;
    for (int x = box.x + box.width / 2; x >= box.x && x < box.br().x; x += sign) {
        int unmarked = 0, dark = 0;
        for (int y = box.y; y < box.br().y; ++y) {
            if (!page.at<std::uint8_t>(y, x) || view.marks.at<std::uint8_t>(y, x))
                continue;
            ++unmarked;
            dark += gray.at<std::uint8_t>(y, x) < dark_limit;
        }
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
    int pixels = 0;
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
    judgement.paper = unmarked ? double(paper_like) / unmarked : 0.;
    if (!page.empty() && all)
        judgement.model_page = double(inside) / all;
    if (!surface.empty()) {
        judgement.surface = cv::mean(surface(strip))[0] / 255.;
        judgement.surface_inside = cv::mean(surface(band))[0] / 255.;
    }
    return judgement;
}
} // namespace

CropChecks checkCrop(const EvidenceView &view, const cv::Rect2d &box_flat,
                     const CheckInputs &inputs, const std::vector<Evidence> &models,
                     const CropCheckRules &rules) {
    CropChecks checks;
    if (view.bgr.empty())
        return checks;
    const FlatGrid &grid = view.grid;
    Box box = boxOnGrid(grid, box_flat);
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
    std::array<bool, 4> capped{};
    for (const auto side : kCropSides) {
        nlohmann::json seen = nlohmann::json::object();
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
            if (!cap && rules.other_page) {
                double edge = modelEdge(side);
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
                    if (own_beyond)
                        seen["strip_own_print"] = true;
                    if (!own_beyond && reading.marked >= .4 &&
                        (percent(side, reading.gap) >= 2. || paper_edge.share >= .6)) {
                        double fold = std::isfinite(reading.strip_end) ? reading.strip_end : edge;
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
                        evidence["models_edge"] = toFlat(side, edge);
                        evidence["strip"] = seen["strip"];
                    }
                }
            }
            if (cap && check != "other page") {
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
                if (moved <= rules.cap_most && !through_print) {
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
    auto marks = pageMarks(view, allowed, lines, text_ink, rules.faint);
    const cv::Mat ink_allowed = view.marks & allowed;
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
        if (inked && ink_extent.area() > 0) {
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
            return up_down && across;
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
    const double pad = std::max(1., .002 * extent);
    const bool better_engine =
        rules.better_engine && !(rules.model && core.area() > 0 && model_sure);
    const std::optional<cv::Rect2d> classic_box =
        better_engine && inputs.classic_box ? inputs.classic_box() : std::nullopt;
    for (const auto side : kCropSides) {
        nlohmann::json seen = nlohmann::json::object();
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
                const double target =
                    withinPage(side, lowSide(side) ? content_edge - pad : content_edge + pad);
                const double moved = percent(side, (target - now) * inward(side));
                const double share = lines_across ? double(beyond) / lines_across : 0.;
                if (share >= .5 && moved <= rules.cap_most)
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
                    if ((now - out_target) * inward(side) / extent * 100. <=
                        rules.model_extend_most)
                        correct(side, out_target, "content model",
                                "the content's outermost item lies beyond the side", evidence);
                    else {
                        evidence["not_made"] = "beyond the bound";
                        seen["model"] = evidence;
                    }
                } else if (core.area() > 0 && model_sure) {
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
                        if (moved <= rules.model_trim_most)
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
