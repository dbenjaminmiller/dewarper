#include "dewarper/staff_redraw.hpp"
#include "gpu_analysis.hpp"
#include "linear_light.hpp"
#include "statistics.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dewarper {
namespace {
constexpr double kBin = .25;
constexpr int kCentre = 400;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double median(std::vector<double> values) {
    return detail::clampedRankQuantileOrNaN(std::move(values), .5);
}

struct Surface {
    cv::Mat light, darkness;
};

Surface surfaceOf(const cv::Mat &bgr, double spacing) {
    Surface surface{detail::linearLight(bgr), {}};
    const cv::Mat luminance = detail::luminanceOf(surface.light);
    const int reach = std::max(3, static_cast<int>(std::lround(spacing)) | 1);
    cv::Mat paper;
    cv::blur(luminance, paper, {3, 3});
    detail::dilate(paper, paper, cv::getStructuringElement(cv::MORPH_RECT, {reach, reach}));
    cv::blur(paper, paper, {reach, reach});
    cv::divide(luminance, cv::max(paper, 1e-4), surface.darkness);
    cv::subtract(1., surface.darkness, surface.darkness);
    cv::max(surface.darkness, 0., surface.darkness);
    return surface;
}

struct Track {
    bool vertical = false;
    int first = 0;
    std::vector<double> centre;
    double reach = 3;
    cv::Point at(int t, int across) const {
        return vertical ? cv::Point(across, t) : cv::Point(t, across);
    }
};

std::vector<double> smoothed(const std::vector<double> &raw, int half) {
    const int n = static_cast<int>(raw.size());
    std::vector<double> out(n, kNaN);
    std::vector<int> known;
    for (int i = 0; i < n; ++i)
        if (std::isfinite(raw[i]))
            known.push_back(i);
    if (known.empty())
        return {};
    std::vector<double> window;
    for (const int i : known) {
        window.clear();
        for (int j = std::max(0, i - half); j <= std::min(n - 1, i + half); ++j)
            if (std::isfinite(raw[j]))
                window.push_back(raw[j]);
        out[i] = median(window);
    }
    for (std::size_t k = 0; k + 1 < known.size(); ++k)
        for (int i = known[k] + 1; i < known[k + 1]; ++i) {
            const double t = double(i - known[k]) / (known[k + 1] - known[k]);
            out[i] = out[known[k]] + (out[known[k + 1]] - out[known[k]]) * t;
        }
    std::fill(out.begin(), out.begin() + known.front(), out[known.front()]);
    std::fill(out.begin() + known.back() + 1, out.end(), out[known.back()]);
    return out;
}

struct Along {
    std::vector<double> offset, peak, seen;
    std::array<std::vector<double>, 3> ink;
    std::vector<std::uint8_t> crossed;
    bool known() const { return !offset.empty(); }
};

using Profile = std::vector<std::vector<float>>;

Along measure(const Track &track, const Surface &surface, const cv::Mat &removed, double widest,
              int half, Profile &profile) {
    const int n = static_cast<int>(track.centre.size());
    const cv::Rect frame({}, removed.size());
    std::vector<double> offset(n, kNaN), peak(n, kNaN);
    std::array<std::vector<double>, 3> ink;
    ink.fill(std::vector<double>(n, kNaN));
    std::vector<std::uint8_t> crossed(n, 0);
    std::vector<float> d;
    for (int i = 0; i < n; ++i) {
        const double middle = track.centre[i];
        const int from = static_cast<int>(std::floor(middle - track.reach)),
                  to = static_cast<int>(std::ceil(middle + track.reach));
        const int t = track.first + i;
        if (!frame.contains(track.at(t, from)) || !frame.contains(track.at(t, to)))
            continue;
        d.clear();
        for (int a = from; a <= to && !crossed[i]; ++a) {
            const cv::Point p = track.at(t, a);
            crossed[i] = removed.at<std::uint8_t>(p);
            d.push_back(surface.darkness.at<float>(p));
        }
        if (crossed[i])
            continue;
        int top = 0;
        for (int k = 0; k < static_cast<int>(d.size()); ++k)
            if (std::abs(from + k - middle) <= .7 * track.reach && d[k] > d[top])
                top = k;
        const float high = d[top];
        int low = top, high_end = top;
        while (low > 0 && d[low - 1] >= .5f * high)
            --low;
        while (high_end + 1 < static_cast<int>(d.size()) && d[high_end + 1] >= .5f * high)
            ++high_end;
        if (high < .12f || high_end - low + 1 > widest || d.front() > .35f * high ||
            d.back() > .35f * high)
            continue;
        double sum = 0, weight = 0;
        for (int k = low; k <= high_end; ++k) {
            sum += (from + k) * d[k];
            weight += d[k];
        }
        offset[i] = sum / weight - middle;
        peak[i] = high;
        const auto colour = surface.light.at<cv::Vec3f>(track.at(t, from + top));
        for (int c = 0; c < 3; ++c)
            ink[c][i] = colour[c];
    }
    Along along{smoothed(offset, half), smoothed(peak, 2 * half), offset, {}, std::move(crossed)};
    if (!along.known())
        return {};
    for (int c = 0; c < 3; ++c)
        along.ink[c] = smoothed(ink[c], 2 * half);
    profile.resize(2 * kCentre + 1);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(offset[i]))
            continue;
        const double middle = track.centre[i] + along.offset[i];
        const int t = track.first + i;
        for (int a = static_cast<int>(std::floor(middle - track.reach));
             a <= static_cast<int>(std::ceil(middle + track.reach)); ++a) {
            const cv::Point p = track.at(t, a);
            const int bin = static_cast<int>(std::lround((a - middle) / kBin)) + kCentre;
            if (frame.contains(p) && bin >= 0 && bin <= 2 * kCentre)
                profile[bin].push_back(surface.darkness.at<float>(p) /
                                       static_cast<float>(along.peak[i]));
        }
    }
    return along;
}

std::vector<double> shapeOf(const Profile &samples) {
    std::vector<double> shape(samples.size(), kNaN);
    for (std::size_t bin = 0; bin < samples.size(); ++bin)
        if (samples[bin].size() >= 5)
            shape[bin] = median({samples[bin].begin(), samples[bin].end()});
    shape = smoothed(shape, 0);
    if (shape.empty())
        return {};
    const auto top = std::max_element(shape.begin(), shape.end());
    if (shape.empty() || *top <= 0)
        return {};
    const double scale = *top;
    for (auto &value : shape)
        value = std::clamp(value / scale, 0., 1.);
    const auto centre = top - shape.begin();
    for (auto i = centre; i < static_cast<long>(shape.size()); ++i)
        if (shape[i] < .05) {
            std::fill(shape.begin() + i, shape.end(), 0.);
            break;
        }
    for (auto i = centre; i >= 0; --i)
        if (shape[i] < .05) {
            std::fill(shape.begin(), shape.begin() + i + 1, 0.);
            break;
        }
    return shape;
}

double widthOf(const std::vector<double> &shape) {
    return kBin * std::count_if(shape.begin(), shape.end(), [](double v) { return v >= .5; });
}

std::vector<std::uint8_t> bridged(const Along &along, double spacing) {
    const int n = static_cast<int>(along.seen.size()),
              side = std::max(2, static_cast<int>(std::lround(spacing)));
    const auto level = [&](int from, int step) {
        std::vector<double> found;
        for (int i = from; i >= 0 && i < n && std::abs(i - from) < side; i += step)
            if (std::isfinite(along.seen[i]))
                found.push_back(along.seen[i]);
        return found.size() >= .5 * side ? median(found) : kNaN;
    };
    std::vector<std::uint8_t> drawn(n, 0);
    for (int i = 0; i < n;) {
        int end = i;
        while (end < n && !std::isfinite(along.seen[end]))
            ++end;
        if (end > i && i > 0 && end < n &&
            std::count(along.crossed.begin() + i, along.crossed.begin() + end, 0) <= .5 * spacing &&
            std::abs(level(i - 1, -1) - level(end, 1)) <= .25 * spacing)
            std::fill(drawn.begin() + i, drawn.begin() + end, 1);
        i = end + 1;
    }
    return drawn;
}

void render(const Track &track, const Along &along, const std::vector<double> &shape,
            const cv::Mat &removed, double spacing, RedrawnLines &out) {
    if (!along.known() || shape.empty())
        return;
    const cv::Rect frame({}, removed.size());
    const int bins = static_cast<int>(shape.size());
    const auto drawn = bridged(along, spacing);
    for (int i = 0; i < static_cast<int>(track.centre.size()); ++i) {
        if (!drawn[i])
            continue;
        const double middle = track.centre[i] + along.offset[i];
        const int t = track.first + i;
        for (int a = static_cast<int>(std::floor(middle - track.reach));
             a <= static_cast<int>(std::ceil(middle + track.reach)); ++a) {
            const cv::Point p = track.at(t, a);
            if (!frame.contains(p) || !removed.at<std::uint8_t>(p))
                continue;
            const double position = (a - middle) / kBin + kCentre;
            const int bin = static_cast<int>(std::floor(position));
            if (bin < 0 || bin + 1 >= bins)
                continue;
            const double share = position - bin;
            const double alpha = shape[bin] * (1 - share) + shape[bin + 1] * share;
            const auto level = static_cast<std::uint8_t>(std::lround(255 * alpha));
            auto &covered = out.coverage.at<std::uint8_t>(p);
            if (alpha < .02 || level <= covered)
                continue;
            covered = level;
            auto &colour = out.colour.at<cv::Vec3b>(p);
            for (int c = 0; c < 3; ++c)
                colour[c] = detail::encodedLevel(static_cast<float>(along.ink[c][i]));
        }
    }
}

std::array<std::vector<double>, 5> staffSamples(const StaffTrace &staff, std::vector<double> &xs) {
    std::array<std::vector<double>, 5> lines;
    for (std::size_t i = 0; i < staff.x.size(); ++i) {
        double n = 0, sk = 0, sy = 0, skk = 0, sky = 0;
        for (int k = 0; k < 5; ++k)
            if (std::isfinite(staff.y[i][k])) {
                ++n;
                sk += k;
                sy += staff.y[i][k];
                skk += k * k;
                sky += k * staff.y[i][k];
            }
        if (n < 2 || n * skk - sk * sk <= 0)
            continue;
        const double gap = (n * sky - sk * sy) / (n * skk - sk * sk), base = (sy - gap * sk) / n;
        xs.push_back(staff.x[i]);
        for (int k = 0; k < 5; ++k)
            lines[k].push_back(std::isfinite(staff.y[i][k]) ? staff.y[i][k] : base + gap * k);
    }
    return lines;
}

std::vector<double> denseCurve(const std::vector<double> &xs, const std::vector<double> &ys,
                               int first, int last) {
    std::vector<double> curve;
    std::size_t segment = 0;
    for (int x = first; x <= last; ++x) {
        while (segment + 2 < xs.size() && xs[segment + 1] < x)
            ++segment;
        const double x0 = xs[segment], x1 = xs[segment + 1];
        const double t = x1 > x0 ? (x - x0) / (x1 - x0) : 0.;
        curve.push_back(ys[segment] + (ys[segment + 1] - ys[segment]) * t);
    }
    return curve;
}

struct Staff {
    std::array<Track, 5> lines;
    std::array<Along, 5> along;
    double spacing = 0;
};

void redrawBarlines(const Staff &staff, const Surface &surface, const cv::Mat &removed,
                    double line_width, std::vector<Track> &rules) {
    const auto &middle = staff.lines[2];
    const int n = static_cast<int>(middle.centre.size());
    for (const auto &along : staff.along)
        if (!along.known())
            return;
    const cv::Rect frame({}, removed.size());
    const double spacing = staff.spacing, skip = std::max(1.5, line_width);
    std::vector<std::uint8_t> candidate(n, 0);
    std::vector<double> slopes(n, 0.), tops(n), bottoms(n);
    const int reach = std::max(1, static_cast<int>(std::lround(spacing / 2)));
    for (int i = 0; i < n; ++i) {
        const int before = std::max(0, i - reach), after = std::min(n - 1, i + reach);
        if (after > before)
            slopes[i] = (middle.centre[after] - middle.centre[before]) / (after - before);
        std::array<double, 5> centre;
        for (int k = 0; k < 5; ++k)
            centre[k] = staff.lines[k].centre[i] + staff.along[k].offset[i];
        tops[i] = centre[0];
        bottoms[i] = centre[4];
        const double peak = staff.along[2].peak[i];
        int intact = 0, dark = 0, cut = 0;
        bool high = false, low = false;
        for (int y = static_cast<int>(std::ceil(centre[0])); y <= centre[4]; ++y) {
            if (std::any_of(centre.begin(), centre.end(),
                            [&](double c) { return std::abs(y - c) <= skip; }))
                continue;
            const cv::Point p(
                static_cast<int>(std::lround(middle.first + i - slopes[i] * (y - centre[2]))), y);
            if (!frame.contains(p))
                break;
            if (removed.at<std::uint8_t>(p)) {
                ++cut;
                continue;
            }
            ++intact;
            if (surface.darkness.at<float>(p) >= .4 * peak) {
                ++dark;
                high |= y < centre[1];
                low |= y > centre[3];
            }
        }
        candidate[i] = cut && intact >= spacing && dark >= .92 * intact && high && low;
    }
    for (int i = 0; i < n;) {
        if (!candidate[i]) {
            ++i;
            continue;
        }
        int end = i;
        while (end + 1 < n && candidate[end + 1])
            ++end;
        if (end - i + 1 <= .6 * spacing) {
            const int at = (i + end) / 2;
            Track rule{true, static_cast<int>(std::floor(tops[at])), {}, .45 * spacing};
            const double x = middle.first + (i + end) / 2.;
            for (int y = rule.first; y <= static_cast<int>(std::ceil(bottoms[at])); ++y)
                rule.centre.push_back(x - slopes[at] * (y - staff.lines[2].centre[at]));
            rules.push_back(std::move(rule));
        }
        i = end + 1;
    }
}

std::vector<Track> systemRules(const std::vector<VerticalRule> &found, double spacing) {
    std::vector<Track> rules;
    for (const auto &rule : found) {
        if (rule.points.size() < 2)
            continue;
        Track track{true, static_cast<int>(std::ceil(rule.points.front().y)), {}, .45 * spacing};
        std::size_t segment = 0;
        for (int y = track.first; y <= rule.points.back().y; ++y) {
            while (segment + 2 < rule.points.size() && rule.points[segment + 1].y < y)
                ++segment;
            const auto &a = rule.points[segment], &b = rule.points[segment + 1];
            const double t = b.y > a.y ? (y - a.y) / (b.y - a.y) : 0.;
            track.centre.push_back(a.x + (b.x - a.x) * t);
        }
        rules.push_back(std::move(track));
    }
    return rules;
}
} // namespace

RedrawnLines redrawStaffLines(const cv::Mat &bgr, const std::vector<StaffTrace> &staves,
                              const cv::Mat &removed, const std::vector<VerticalRule> &rules) {
    if (bgr.type() != CV_8UC3 || removed.type() != CV_8UC1 || removed.size() != bgr.size())
        throw std::invalid_argument("staff lines are redrawn on a colour image with its mask");
    RedrawnLines out{cv::Mat::zeros(bgr.size(), CV_8U), cv::Mat::zeros(bgr.size(), CV_8UC3)};
    std::vector<double> spacings;
    for (const auto &trace : staves)
        if (const double spacing = trace.spacing(); spacing > 2)
            spacings.push_back(spacing);
    if (spacings.empty())
        return out;
    const double spacing = out.spacing = median(spacings);
    const Surface surface = surfaceOf(bgr, spacing);
    std::vector<Staff> measured;
    Profile line_profile, rule_profile;
    for (const auto &trace : staves) {
        std::vector<double> xs;
        const auto samples = staffSamples(trace, xs);
        const double gap = trace.spacing();
        if (xs.size() < 2 || gap <= 2)
            continue;
        const int first = static_cast<int>(std::ceil(trace.left ? trace.left->x : xs.front())),
                  last = static_cast<int>(std::floor(trace.right ? trace.right->x : xs.back()));
        if (last <= first)
            continue;
        Staff staff;
        staff.spacing = gap;
        const int half = std::max(3, static_cast<int>(std::lround(gap / 2)));
        for (int k = 0; k < 5; ++k) {
            staff.lines[k] = {false, first, denseCurve(xs, samples[k], first, last), .45 * gap};
            staff.along[k] = measure(staff.lines[k], surface, removed, std::max(3., .35 * gap),
                                     half, line_profile);
        }
        measured.push_back(std::move(staff));
    }
    const auto line_shape = shapeOf(line_profile);
    out.thickness = widthOf(line_shape);
    if (!cv::countNonZero(removed))
        return out;

    std::vector<Track> vertical = systemRules(rules, spacing);
    for (const auto &staff : measured) {
        for (int k = 0; k < 5; ++k)
            render(staff.lines[k], staff.along[k], line_shape, removed, staff.spacing, out);
        redrawBarlines(staff, surface, removed, out.thickness, vertical);
    }
    std::vector<Along> rules_along;
    const int half = std::max(3, static_cast<int>(std::lround(spacing / 2)));
    for (const auto &rule : vertical)
        rules_along.push_back(
            measure(rule, surface, removed, std::max(3., .6 * spacing), half, rule_profile));
    const auto rule_shape = shapeOf(rule_profile);
    for (std::size_t i = 0; i < vertical.size(); ++i)
        render(vertical[i], rules_along[i], rule_shape, removed, spacing, out);
    return out;
}

void restorePrintColour(cv::Mat &bgr, const cv::Mat &paper, const cv::Mat &printed,
                        const cv::Mat &marked) {
    if (bgr.type() != CV_8UC3 || paper.type() != CV_8UC3 || printed.type() != CV_8UC1 ||
        marked.type() != CV_8UC1 || paper.size() != bgr.size() || printed.size() != bgr.size() ||
        marked.size() != bgr.size())
        throw std::invalid_argument("print colour is restored on a colour image with its masks");
    const cv::Mat tinted = printed & marked;
    if (!cv::countNonZero(tinted))
        return;
    static const auto lut = [] {
        std::array<float, 256> values;
        for (int v = 0; v < 256; ++v)
            values[v] = static_cast<float>(detail::linear(v / 255.));
        return values;
    }();
    cv::Mat ink(bgr.size(), CV_32FC3, cv::Scalar::all(0)), weight(bgr.size(), CV_32F, 0.f);
    std::vector<cv::Vec3d> row_totals(bgr.rows, cv::Vec3d{});
    std::vector<double> row_weights(bgr.rows, 0.);
    detail::parallelChunks(bgr.rows, 32, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *p = printed.ptr<std::uint8_t>(y), *m = marked.ptr<std::uint8_t>(y);
            const auto *cb = bgr.ptr<cv::Vec3b>(y), *pb = paper.ptr<cv::Vec3b>(y);
            auto *i = ink.ptr<cv::Vec3f>(y);
            auto *w = weight.ptr<float>(y);
            cv::Vec3d local_total{};
            double local_weight = 0.;
            for (int x = 0; x < bgr.cols; ++x) {
                if (!p[x] || m[x])
                    continue;
                const cv::Vec3f c(lut[cb[x][0]], lut[cb[x][1]], lut[cb[x][2]]);
                const float l = c[0] * detail::kLuminance[0] + c[1] * detail::kLuminance[1] +
                                c[2] * detail::kLuminance[2];
                const float bl = lut[pb[x][0]] * detail::kLuminance[0] +
                                 lut[pb[x][1]] * detail::kLuminance[1] +
                                 lut[pb[x][2]] * detail::kLuminance[2];
                const float cover = 1 - l / std::max(bl, 1e-4f);
                if (cover < .5f)
                    continue;
                const float c2 = cover * cover;
                w[x] = c2 * c2;
                i[x] = c * w[x];
                local_total += cv::Vec3d(i[x]);
                local_weight += w[x];
            }
            row_totals[y] = local_total;
            row_weights[y] = local_weight;
        }
    });
    cv::Vec3d total{};
    double total_weight = 0;
    for (int y = 0; y < bgr.rows; ++y) {
        total += row_totals[y];
        total_weight += row_weights[y];
    }
    if (total_weight <= 0)
        return;
    const int reach = std::max(15, std::max(bgr.cols, bgr.rows) / 80);
    cv::boxFilter(ink, ink, -1, {2 * reach + 1, 2 * reach + 1}, {-1, -1}, false);
    cv::boxFilter(weight, weight, -1, {2 * reach + 1, 2 * reach + 1}, {-1, -1}, false);
    const cv::Vec3f fallback = total / total_weight;
    detail::parallelChunks(bgr.rows, 32, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *t = tinted.ptr<std::uint8_t>(y);
            const auto *pb = paper.ptr<cv::Vec3b>(y);
            const auto *i = ink.ptr<cv::Vec3f>(y);
            const auto *w = weight.ptr<float>(y);
            auto *out = bgr.ptr<cv::Vec3b>(y);
            for (int x = 0; x < bgr.cols; ++x) {
                if (!t[x])
                    continue;
                const cv::Vec3f b(lut[pb[x][0]], lut[pb[x][1]], lut[pb[x][2]]);
                const float l = lut[out[x][0]] * detail::kLuminance[0] +
                                lut[out[x][1]] * detail::kLuminance[1] +
                                lut[out[x][2]] * detail::kLuminance[2];
                const float bl = b[0] * detail::kLuminance[0] + b[1] * detail::kLuminance[1] +
                                 b[2] * detail::kLuminance[2];
                const cv::Vec3f local = w[x] >= 3 ? i[x] / w[x] : fallback;
                const float local_level = local.dot(cv::Vec3f(detail::kLuminance.data()));
                const float cover =
                    std::clamp((bl - l) / std::max(bl - local_level, 1e-4f), 0.f, 1.f);
                const cv::Vec3f colour = (1 - cover) * b + cover * local;
                for (int k = 0; k < 3; ++k)
                    out[x][k] = detail::encodedLevel(colour[k]);
            }
        }
    });
}

RedrawnLines redrawStaffLines(const Document &document, std::size_t page, const cv::Mat &removed) {
    const auto &staves = document.pages.at(page).staves;
    return redrawStaffLines(analysisPixels(document), staves, removed,
                            detectVerticalRules(grayPixels(document), staves));
}
} // namespace dewarper
