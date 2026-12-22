#include "dewarper/document_alignment.hpp"
#include "dewarper/document_detection.hpp"
#include "alignment_fields.hpp"
#include "statistics.hpp"
#include "parallel.hpp"
#include "fit_checkpoints.hpp"
#include "page_visibility.hpp"
#include <Eigen/Dense>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <limits>
#include <array>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace dewarper {
namespace {
using detail::BarField;
using detail::ClosingBar;
using detail::ClosingField;
using detail::composeAlignment;
using detail::CornerField;
using detail::flatToSurface;
using detail::FoldProfile;
using detail::heldOut;
using detail::heldOutLineErrors;
using detail::isFinite;
using detail::isSafeCorrection;
using detail::Line;
using detail::observedSpreads;
using detail::Opening;
using detail::OpeningField;
using detail::PitchField;
using detail::Points;
using detail::ProfileField;
using detail::rootMeanSquare;
using detail::sampleLuminance;
using detail::StaffField;
using detail::staffLevels;
using detail::staffOffset;
using detail::storeGridDiagnostics;
using detail::WidthField;

Points traceStaffProfile(const PageModel &model, const cv::Mat &gray, double level, double pitch,
                         bool adaptive = false) {
    constexpr int count = ProfileField::columns, extent = 107, n = 2 * extent + 1;
    const auto &b = model.music_bounds;
    Points probes;
    probes.reserve(count * 21);
    for (int i = 0; i < count; ++i)
        for (int k = -10; k <= 10; ++k)
            probes.emplace_back(b[0] + (b[2] - b[0]) * i / (count - 1.), level + pitch * k);
    const auto picture = model.forward(probes);
    cv::Mat samples(count, 320, CV_32F, cv::Scalar(255));
    for (int i = 0; i < count; ++i)
        for (int k = 0; k < 20; ++k) {
            const auto a = picture[21 * i + k], z = picture[21 * i + k + 1];
            for (int t = 0; t < 16; ++t) {
                const auto p = a + (z - a) * (t / 16.);
                if (!(p.x >= 0. && p.x < gray.cols - 1 && p.y >= 0. && p.y < gray.rows - 1))
                    continue;
                samples.at<float>(i, 16 * k + t) = static_cast<float>(sampleLuminance(gray, p));
            }
        }
    cv::Mat contrast = cv::Mat::zeros(samples.size(), CV_32F);
    for (int i = 0; i < count; ++i) {
        const auto *a = samples.ptr<float>(i);
        auto *c = contrast.ptr<float>(i);
        for (int y = 6; y < 314; ++y)
            c[y] = std::max(0.f, std::min(a[y - 6], a[y + 6]) - a[y]);
    }
    cv::Mat path(count, n, CV_8U);
    std::array<double, n> previous{}, next{};
    std::array<double, 320> ink_row{};
    for (int i = 0; i < count; ++i) {
        const auto *row = contrast.ptr<float>(i);
        for (int pos = 0; pos < 320; ++pos) {
            float mx = row[pos];
            if (pos >= 2)
                mx = std::max(mx, row[pos - 2]);
            if (pos >= 1)
                mx = std::max(mx, row[pos - 1]);
            if (pos + 1 < 320)
                mx = std::max(mx, row[pos + 1]);
            if (pos + 2 < 320)
                mx = std::max(mx, row[pos + 2]);
            ink_row[pos] = .45 * std::min(1.f, mx / 34) + .55 * std::min(1.f, row[pos] / 53);
        }
        const auto ink = [&](int pos) { return ink_row[pos]; };
        for (int j = 0; j < n; ++j) {
            const int offset = j - extent;
            const int mid = 160 + offset;
            double best = previous[j], high = 0.;
            int source = j;
            for (int k = std::max(0, j - 2); k <= std::min(n - 1, j + 2); ++k) {
                const double score = previous[k] - .4 * (j - k) * (j - k);
                if (score > best) {
                    best = score;
                    source = k;
                }
            }
            if (adaptive) {
                double response = -4.;
                for (int step : {16, 15, 17}) {
                    double sum = 0., low = 1.;
                    high = 0.;
                    for (int k = -2; k <= 2; ++k) {
                        const double m = ink(mid + step * k);
                        high = std::max(high, m);
                        low = std::min(low, m);
                        sum += m;
                    }
                    const double side = ink(mid - 3 * step) + ink(mid + 3 * step);
                    response = std::max(response, sum - .58 * high + .65 * low - .36 * side -
                                                      (step == 16 ? 0. : .09));
                }
                next[j] = best + response - .00005 * offset * offset;
            } else {
                for (int k = -2; k <= 2; ++k) {
                    const double m = ink(mid + 16 * k);
                    high = std::max(high, m);
                    best += m;
                }
                next[j] = best - .35 * high - .57 * (ink(mid - 48) + ink(mid + 48)) -
                          .00002 * offset * offset;
            }
            path.at<uchar>(i, j) = static_cast<uchar>(source);
        }
        previous = next;
    }
    int j = static_cast<int>(std::max_element(previous.begin(), previous.end()) - previous.begin());
    Points result;
    for (int i = count - 1; i >= 0; --i) {
        const int offset = j - extent;
        j = path.at<uchar>(i, j);
        const auto *row = contrast.ptr<float>(i);
        std::vector<double> centers;
        for (int k = -2; k <= 2; ++k) {
            const auto *p = row + 160 + 16 * k + offset;
            const double high = *std::max_element(p - 6, p + 7);
            if (high < 14.)
                continue;
            double mass = 0., moment = 0.;
            for (int q = -6; q <= 6; ++q) {
                const double w = std::max(0., p[q] - .26 * high);
                mass += w;
                moment += q * w;
            }
            if (std::abs(moment) < 4.85 * mass)
                centers.push_back(moment / mass);
        }
        if (centers.size() < 3)
            continue;
        const double median = detail::upperMedianOrZero(centers);
        int agree = 0;
        double sum = 0.;
        for (double c : centers)
            if (std::abs(c - median) < 1.84) {
                sum += c;
                ++agree;
            }
        if (agree >= 3)
            result.emplace_back(i / (count - 1.), (offset + sum / agree) * pitch / 16.);
    }
    Points supported;
    supported.reserve(result.size());
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto a = result[i];
        supported.push_back(a);
        if (i + 2 >= result.size() || std::abs(result[i + 1].y - a.y) < .17 * pitch)
            continue;
        for (std::size_t j = i + 2; j < result.size() && a.x - result[j].x < .058; ++j) {
            if (std::abs(result[j].y - a.y) >= .14 * pitch)
                continue;
            if (std::abs(result[j].y - result[j - 1].y) > .13 * pitch)
                i = j - 1;
            break;
        }
    }
    return supported;
}

Eigen::VectorXd fitProfile(const Points &points, double pitch) {
    constexpr int n = ProfileField::knots;
    Eigen::MatrixXd penalty = Eigen::MatrixXd::Identity(n, n) * .009;
    for (int j = 1; j + 1 < n; ++j) {
        const Eigen::Vector3d v{1., -2., 1.};
        penalty.block<3, 3>(j - 1, j - 1) += 1.65 * v * v.transpose();
    }
    Eigen::VectorXd fit = Eigen::VectorXd::Zero(n);
    for (int pass = 0; pass < 3; ++pass) {
        Eigen::MatrixXd system = penalty;
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);
        for (const auto &p : points) {
            if (ProfileField::held(p.x))
                continue;
            const double u = p.x * (n - 1);
            const int k = std::min(n - 2, static_cast<int>(u));
            const Eigen::Vector2d basis{1. - u + k, u - k};
            const double error = p.y - basis.dot(fit.segment<2>(k));
            const double w = pass ? 1. / std::max(1., std::abs(error) / (.034 * pitch)) : 1.;
            system.block<2, 2>(k, k) += w * basis * basis.transpose();
            rhs.segment<2>(k) += w * p.y * basis;
        }
        fit = system.ldlt().solve(rhs);
    }
    return fit;
}

struct BarFit {
    double before = 0., after = 0., omitted = 0., loss = 0.;
};

BarFit measureBars(BarField &field, const std::vector<Points> &bars, double scale,
                   double strength) {
    struct Block {
        Eigen::MatrixXd normal, terms;
        Eigen::VectorXd rhs, x;
    };
    const int d = field.nx * field.ny;
    Eigen::MatrixXd normal = .008 * Eigen::MatrixXd::Identity(d, d);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(d);
    std::vector<Block> blocks;
    for (const auto &points : bars) {
        const int n = static_cast<int>(points.size()), count = (n + 1) / 4;
        Eigen::MatrixXd a(n - count, d);
        Eigen::VectorXd x(n - count);
        auto &b = blocks.emplace_back();
        b.terms.resize(count, d);
        b.x.resize(count);
        int training = 0, test = 0;
        for (int i = 0; i < n; ++i) {
            const auto p = points[i];
            if (heldOut(i, n)) {
                b.terms.row(test) = field.basis(p).transpose();
                b.x[test++] = p.x;
            } else {
                a.row(training) = field.basis(p).transpose();
                x[training++] = p.x;
            }
        }
        a.rowwise() -= a.colwise().mean().eval();
        x.array() -= x.mean();
        b.normal = a.transpose() * a;
        b.rhs = a.transpose() * x;
        normal += b.normal;
        rhs += b.rhs;
    }
    field.weights = strength * normal.ldlt().solve(rhs);
    const auto error = [scale](const Eigen::VectorXd &x) {
        std::vector<double> values(x.data(), x.data() + x.size());
        const double mid = detail::sortedInterpolatedQuantileOrZero(values, .5);
        return (x.array() - mid).square().sum() * scale * scale;
    };
    BarFit fit;
    int count = 0;
    for (const auto &b : blocks) {
        const Eigen::VectorXd omitted = strength * (normal - b.normal).ldlt().solve(rhs - b.rhs);
        const double before = error(b.x), after = error(b.x - b.terms * field.weights);
        fit.loss =
            std::max(fit.loss, (std::sqrt(after) - std::sqrt(before)) / std::sqrt(b.x.size()));
        fit.before += before;
        fit.after += after;
        fit.omitted += error(b.x - b.terms * omitted);
        count += b.x.size();
    }
    for (auto v : {&fit.before, &fit.after, &fit.omitted})
        *v = std::sqrt(*v / count);
    return fit;
}

Points bindingPoints(const PageModel &base, double center, int side) {
    Points binding;
    if (base.diagnostics.contains("vertical_rules"))
        for (const auto &rule : base.diagnostics.at("vertical_rules")) {
            if (rule.at("kind") != "binding" || rule.at("points").size() < 16)
                continue;
            Points points;
            for (const auto &p : rule.at("points"))
                points.emplace_back(p[0].get<double>(), p[1].get<double>());
            for (auto p : base.inverse(points))
                if (isFinite(p) && (side ? 1. : -1.) * (p.x - center) > 0.)
                    binding.push_back(p);
        }
    return binding;
}

std::optional<OpeningField> openingBars(const PageModel &base, const cv::Mat &gray,
                                        const std::vector<std::array<double, 5>> &levels) {
    std::vector<double> pitches;
    for (const auto &row : levels)
        pitches.push_back((row[4] - row[0]) / 4.);
    const double pitch = detail::upperMedianOrZero(pitches);
    if (pitch * base.pixel_scale < 12. || !(pitch > 0.))
        return std::nullopt;
    constexpr int unit = 20, step = 5;
    const double top = levels.front()[0] - 2. * pitch, bottom = levels.back()[4] + 2. * pitch;
    const double left = base.music_bounds[0] - 5. * pitch, scale = pitch / unit;
    if (!(bottom - top > 20. * pitch && bottom - top < 600. * pitch))
        return std::nullopt;
    cv::Mat map(cvCeil((bottom - top) / (step * scale)), 12 * unit / step, CV_32FC2);
    Points probes;
    probes.reserve(map.total());
    for (int y = 0; y < map.rows; ++y)
        for (int x = 0; x < map.cols; ++x)
            probes.emplace_back(left + (x + .5) * step * scale, top + (y + .5) * step * scale);
    const auto raw = base.forward(probes);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (!isFinite(raw[i]))
            return std::nullopt;
        map.ptr<cv::Vec2f>()[i] = {float(raw[i].x), float(raw[i].y)};
    }
    cv::Mat grid, image, paper, core, labels, stats, centers;
    cv::resize(map, grid, {}, step, step);
    cv::remap(gray, image, grid, {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 255);
    cv::dilate(image, paper, cv::Mat::ones(11, 2 * unit + 1, CV_8U));
    const cv::Mat ink = image < .62 * paper;
    cv::morphologyEx(ink, core, cv::MORPH_CLOSE, cv::Mat::ones(5, 1, CV_8U));
    cv::morphologyEx(core, core, cv::MORPH_OPEN, cv::Mat::ones(25, 1, CV_8U));
    const int count = cv::connectedComponentsWithStats(core, labels, stats, centers);
    const auto binding = bindingPoints(base, base.music_bounds[0] + 4. * pitch, 0);
    OpeningField field{base.music_bounds, pitch, {}};
    for (int id = 1; id < count; ++id) {
        const int *box = stats.ptr<int>(id);
        const int x = box[0], y = box[1], w = box[2], h = box[3];
        if (h < 8 * unit || x < unit || x + w > 9 * unit || w > 2 * unit || box[4] < 2 * h ||
            box[4] > 13 * h)
            continue;
        const double first = top + y * scale, last = top + (y + h) * scale;
        double low = first - 5. * pitch, high = last + 5. * pitch;
        std::vector<int> joins;
        for (const auto &row : levels) {
            if (row[4] < first - pitch)
                low = std::max(low, .5 * (row[4] + first));
            else if (row[0] > last + pitch)
                high = std::min(high, .5 * (row[0] + last));
            else if (row[0] >= first - pitch && row[4] <= last + pitch)
                for (double level : row)
                    joins.push_back(cvRound((level - top) / scale));
        }
        if (joins.size() < 10 || std::abs(joins.front() - y) > .8 * unit ||
            std::abs(joins.back() - y - h) > .8 * unit ||
            std::min(first - low, high - last) < 1.1 * pitch)
            continue;
        Points samples;
        std::vector<double> widths;
        for (int j = y; j < y + h; ++j) {
            const auto *row = labels.ptr<int>(j);
            int l = x, r = x + w - 1;
            while (l <= r && row[l] != id)
                ++l;
            while (r > l && row[r] != id)
                --r;
            if (l > r)
                continue;
            const auto *line = ink.ptr<uchar>(j);
            l = r = (l + r) / 2;
            if (!line[l])
                continue;
            while (l && line[l - 1])
                --l;
            while (r + 1 < ink.cols && line[r + 1])
                ++r;
            if (r - l < 1 || r - l >= 13)
                continue;
            widths.push_back(r + 1 - l);
            samples.emplace_back(.5 * (l + r + 1), j + .5);
        }
        if (samples.size() < .60 * h)
            continue;
        const double thickness = detail::upperMedianOrZero(widths);
        const int intervals = cvCeil(h / double(unit));
        Points held;
        std::vector<double> path;
        const auto fit = [&](double tolerance) {
            held.clear();
            path.clear();
            Points trace;
            double gap = 0., previous = y;
            for (std::size_t k = 0; k < samples.size(); ++k) {
                if (std::abs(widths[k] - thickness) > tolerance)
                    continue;
                const auto point = samples[k];
                gap = std::max(gap, point.y - previous);
                previous = point.y;
                if (int(point.y) % 4 == 1)
                    held.emplace_back(left + point.x * scale, top + point.y * scale);
                else
                    trace.push_back(point);
            }
            if (std::max(gap, y + h - previous) > 2.3 * unit || trace.size() < .40 * h ||
                held.size() < .12 * h)
                return false;
            for (int j = 0; j <= intervals; ++j) {
                const double level = y + h * (double(j) / intervals);
                double sw = 0., sx = 0., sy = 0., sxy = 0., syy = 0.;
                for (auto p : trace) {
                    const double t = (p.y - level) / unit;
                    if (std::abs(t) > 2.3)
                        continue;
                    const double weight = std::exp(-.8 * t * t);
                    sw += weight;
                    sx += weight * p.x;
                    sy += weight * t;
                    sxy += weight * p.x * t;
                    syy += weight * t * t;
                }
                const double det = sw * syy - sy * sy;
                if (sw < 3. || det < .04 * sw * sw)
                    break;
                const double center = (sx * syy - sy * sxy) / det;
                if (!path.empty() && std::abs(center - path.back()) > .11 * h / intervals)
                    break;
                path.push_back(center);
            }
            return int(path.size()) == intervals + 1;
        };
        if (!fit(std::max(1.6, .24 * thickness)) &&
            (joins.size() < 20 || samples.size() <= .94 * h || !fit(std::max(2., .36 * thickness))))
            continue;
        const auto [a, b] = std::minmax_element(path.begin(), path.end());
        const double drift = (*b - *a) * scale;
        if (drift < std::max(.072 * pitch, 1.65 / base.pixel_scale) ||
            drift > std::min(1.05 * pitch, .35 * std::min(first - low, high - last)))
            continue;
        const double mid = .5 * (*a + *b);
        int confirmed = 0;
        for (int level : joins) {
            const int k = std::clamp(cvRound((level - y) * double(intervals) / h), 0, intervals);
            const int col = cvRound(path[k]);
            if (level < 5 || level + 5 >= ink.rows || col < unit || col + 2 * unit >= ink.cols)
                continue;
            cv::Mat columns;
            cv::reduce(ink(cv::Rect(col + 7, level - 5, 24, 11)), columns, 0, cv::REDUCE_MAX);
            if (cv::countNonZero(columns) >= 18)
                ++confirmed;
        }
        if (confirmed < .78 * joins.size())
            continue;
        for (double &v : path)
            v = (v - mid) * scale;
        const double center = left + mid * scale;
        double clearance = 9.;
        for (const auto &p : binding)
            if (p.y >= low - pitch && p.y <= high + pitch)
                clearance = std::min(clearance, (center - p.x) / pitch - .6);
        if (clearance < 1.6 || drift > .23 * (clearance - .65) * pitch)
            continue;
        field.bars.push_back(
            {center, first, last, low, high, clearance, std::move(path), std::move(held)});
    }
    if (field.bars.empty())
        return std::nullopt;
    std::sort(field.bars.begin(), field.bars.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    for (std::size_t k = 1; k < field.bars.size(); ++k) {
        auto &a = field.bars[k - 1];
        auto &b = field.bars[k];
        if (b.first - a.last < 2.2 * pitch)
            return std::nullopt;
        const double middle = .5 * (a.last + b.first);
        a.bottom = std::min(a.bottom, middle);
        b.top = std::max(b.top, middle);
    }
    return field;
}

std::optional<ClosingBar> closingBar(const PageModel &model, const cv::Mat &gray,
                                     const std::array<double, 5> &levels, int side,
                                     bool paired = false) {
    constexpr int unit = 24, n = 6 * unit, step = 6;
    const double pitch = (levels[4] - levels[0]) / 4.;
    const double edge = model.music_bounds[2 * side];
    const double sign = side ? 1. : -1.;
    const auto point = [&](double x, double y) {
        return cv::Point2d{edge + sign * pitch * x, levels[2] + pitch * y};
    };
    cv::Mat map(n / step, n / step, CV_32FC2);
    Points probes;
    for (int y = 0; y < map.rows; ++y)
        for (int x = 0; x < map.cols; ++x)
            probes.push_back(point((x + .5) * step / unit - 3., (y + .5) * step / unit - 3.));
    const auto raw = model.forward(probes);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (!isFinite(raw[i]))
            return std::nullopt;
        map.ptr<cv::Vec2f>()[i] = {float(raw[i].x), float(raw[i].y)};
    }
    cv::Mat grid, image, paper;
    cv::resize(map, grid, {n, n});
    cv::remap(gray, image, grid, {}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    const int kernel = paired ? unit + 1 : unit / 2 + 1;
    cv::dilate(image, paper, cv::Mat::ones(kernel, kernel, CV_8U));
    int separate = 0;
    const cv::Mat ink = image < .69 * paper;
    Points samples;
    for (int y = unit; y < n - unit; ++y) {
        if (y % unit < 6 || y % unit >= unit - 6)
            continue;
        const auto *line = ink.ptr<uchar>(y);
        int last = paired ? n / 2 + unit : n - unit - 10;
        while (last >= 0 && line[last])
            --last;
        while (last >= 0 && !line[last])
            --last;
        int first = last;
        while (first > 0 && line[first - 1])
            --first;
        if (paired) {
            const int width = last - first + 1;
            if (first < unit || width < 4 || width > 19 || last + 3 >= n)
                continue;
            const auto *values = image.ptr<uchar>(y);
            if (width <= 11) {
                int stop = first - 1;
                while (stop >= unit && !line[stop])
                    --stop;
                int start = stop;
                while (start >= unit && line[start])
                    --start;
                if (first - stop > 7 || stop - start < 2 || stop - start > 8 || last - start < 9 ||
                    last - start > 21 || stop - start > width)
                    continue;
                ++separate;
            } else {
                const auto divide =
                    std::max_element(values + first + 2, values + first + width / 2);
                const double trough = std::max(*std::min_element(values + first, divide),
                                               *std::min_element(divide + 1, values + last + 1));
                if (*divide - trough > .14 * paper.at<uchar>(y, last))
                    ++separate;
            }
            const double threshold = .69 * paper.at<uchar>(y, last);
            const double change = values[last + 1] - values[last];
            if (change < 4.)
                continue;
            const double boundary =
                last + .5 + std::clamp((threshold - values[last]) / change, 0., 1.);
            samples.emplace_back((boundary - 3.) / unit - 3., (y + .5) / unit - 3.);
            continue;
        }
        if (first < unit + 4 || last - first < 1 || last - first >= 10)
            continue;
        double sum = 0., mass = 0.;
        for (int x = first; x <= last; ++x) {
            const double w = paper.at<uchar>(y, x) - image.at<uchar>(y, x);
            sum += (x + .5) * w;
            mass += w;
        }
        samples.emplace_back(sum / (unit * mass) - 3., (y + .5) / unit - 3.);
    }
    if (samples.size() < 39 || (paired && separate < 12))
        return std::nullopt;
    double slope = 0., center = 0.;
    const auto fit = [&](bool check) {
        double xx = 0., xy = 0., x = 0., y = 0., count = 0.;
        std::array<int, 4> spaces{};
        for (const auto &p : samples) {
            if ((static_cast<int>((p.y + 3.) * unit) % 2 != 0) != check ||
                std::abs(p.x - center - slope * p.y) > .06)
                continue;
            ++spaces[static_cast<int>(p.y + 2.)];
            xx += p.y * p.y;
            xy += p.y * p.x;
            x += p.y;
            y += p.x;
            ++count;
        }
        if (count < 18 || *std::min_element(spaces.begin(), spaces.end()) < 3)
            return false;
        slope = (count * xy - x * y) / (count * xx - x * x);
        center = (y - slope * x) / count;
        return std::abs(slope) < .095;
    };
    std::vector<double> top, bottom;
    for (const auto &p : samples) {
        if (static_cast<int>((p.y + 3.) * unit) % 2 != 0)
            continue;
        if (p.y < -1.)
            top.push_back(p.x);
        if (p.y > 1.)
            bottom.push_back(p.x);
    }
    if (top.size() < 3 || bottom.size() < 3)
        return std::nullopt;
    const double a = detail::upperMedianOrZero(top), b = detail::upperMedianOrZero(bottom);
    slope = (b - a) / 3.;
    center = .5 * (a + b);
    if (!fit(false))
        return std::nullopt;
    ClosingBar bar{point(center, 0).x, levels[2], pitch, sign * slope, {}};
    for (const auto &p : samples)
        if (static_cast<int>((p.y + 3.) * unit) % 2 && std::abs(p.x - center - slope * p.y) < .06)
            bar.checks.push_back(point(p.x, p.y));
    if (!fit(true) || std::abs(sign * slope - bar.slope) > .011 ||
        std::abs(point(center, 0).x - bar.x) > .025 * pitch)
        return std::nullopt;
    int inside = 0, outside = 0;
    for (int y = unit / 3; y < n - unit / 3; ++y) {
        const int x = static_cast<int>((3. + center + slope * ((y + .5) / unit - 3.)) * unit);
        if (x < 0 || x >= n || !ink.at<uchar>(y, x))
            continue;
        inside += y >= unit && y < n - unit;
        outside += y < unit - 6 || y >= n - unit + 6;
    }
    if (inside < 3.4 * unit || outside > .18 * unit)
        return std::nullopt;
    int joined = 0;
    for (int k = -2; k <= 2; ++k) {
        const int x = static_cast<int>((3. + center + slope * k) * unit);
        const int y = (k + 3) * unit;
        if (x < unit || x + unit + unit / 2 - 4 > n)
            return std::nullopt;
        const auto hits = [&](int start) {
            const cv::Rect region{start, y - 4, unit / 2, 8};
            cv::Mat columns;
            cv::reduce(ink(region), columns, 0, cv::REDUCE_MAX);
            return cv::countNonZero(columns);
        };
        if (hits(x - unit + 3) >= 10 && hits(x + (paired ? unit / 2 - 1 : unit - 4)) <= 3)
            ++joined;
    }
    return joined >= 4 ? std::optional<ClosingBar>(std::move(bar)) : std::nullopt;
}

std::optional<WidthField> fitFold(const PageModel &base, const std::vector<StaffTrace> &staves,
                                  int side, double pitch, double width_ratio) {
    WidthField field{base.music_bounds, side, pitch, -(base.rotation.t() * base.translation)};
    const double edge = field.bounds[2 * side], step = side ? -pitch : pitch;
    const auto point = [&](double x, double y) {
        const auto uv = flatToSurface(base, {x, y});
        return base.embedding(uv.x, uv.y)[0];
    };
    constexpr std::array<double, 8> stations{16., 12., 9., 7., 5., 3., 1.5, .25};
    using Row = std::array<cv::Vec3d, stations.size()>;
    std::vector<Row> rows;
    std::vector<double> centers;
    for (const auto &staff : staves) {
        const auto &end = side ? staff.right : staff.left;
        if (!end)
            continue;
        const auto tip = base.inverse(*end);
        if (!isFinite(tip) || std::abs(tip.x - edge) > 2. * pitch)
            continue;
        const auto levels = staffLevels(base, staff);
        if (!levels || std::abs(tip.y - (*levels)[2]) > .6 * pitch)
            continue;
        Points trace;
        for (std::size_t j = 0; j < staff.x.size(); ++j) {
            if (std::abs(staff.x[j] - end->x) > 32. * pitch * base.pixel_scale)
                continue;
            std::vector<double> xs, ys;
            for (int k = 0; k < 5; ++k) {
                if (!std::isfinite(staff.y[j][k]))
                    continue;
                const auto p = base.inverse(cv::Point2d{staff.x[j], staff.y[j][k]});
                if (isFinite(p) && std::abs(p.y - (*levels)[k]) < .6 * pitch) {
                    xs.push_back(field.distance(p.x));
                    ys.push_back(p.y - (*levels)[k]);
                }
            }
            if (xs.size() >= 3)
                trace.emplace_back(detail::finiteInterpolatedQuantile(xs, .5),
                                   detail::finiteInterpolatedQuantile(ys, .5));
        }
        const auto less = [](auto a, auto b) { return a.x < b.x; };
        std::sort(trace.begin(), trace.end(), less);
        if (trace.size() < 6 || trace.front().x > 3. || trace.back().x < 16.)
            continue;
        if (field.distance(tip.x) < trace.front().x)
            trace.insert(trace.begin(), {field.distance(tip.x), tip.y - (*levels)[2]});
        Row row;
        bool valid = true;
        for (std::size_t i = 0; i < stations.size(); ++i) {
            const double d = stations[i];
            auto b = std::lower_bound(trace.begin() + 1, trace.end(), cv::Point2d{d, 0}, less);
            const auto a = b - 1;
            if (b == trace.end() || !(b->x - a->x > 0. && b->x - a->x < 5.)) {
                valid = false;
                break;
            }
            const double t = std::clamp((d - a->x) / (b->x - a->x), 0., 1.);
            row[i] = point(edge + step * d, (*levels)[2] + (1. - t) * a->y + t * b->y);
        }
        if (valid) {
            rows.push_back(row);
            centers.push_back((*levels)[2]);
        }
    }
    if (rows.size() < 5)
        return std::nullopt;
    const auto median = [](const auto &v) { return detail::finiteInterpolatedQuantile(v, .5); };
    const double span = field.bounds[3] - field.bounds[1];
    bool steep = false;
    const auto estimate = [&](double separation, double quantile) -> std::optional<WidthField> {
        auto candidate = field;
        Eigen::Matrix3d normal = .002 * Eigen::Matrix3d::Identity();
        Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
        for (std::size_t i = 1; i < stations.size(); ++i) {
            std::vector<double> samples;
            for (std::size_t j = 0; j < rows.size(); ++j)
                for (std::size_t k = 0; k < j; ++k) {
                    if (std::abs(centers[j] - centers[k]) < separation * span)
                        continue;
                    const double ratio =
                        cv::norm(rows[j][0] - rows[k][0]) / cv::norm(rows[j][i] - rows[k][i]);
                    if (std::abs(ratio - 1.) < .075)
                        samples.push_back(ratio - 1.);
                }
            if (samples.size() < rows.size())
                return std::nullopt;
            const auto terms = field.basis(stations[i]);
            const Eigen::Vector3d t(terms[0], terms[1], terms[2]);
            const double typical = median(samples);
            if (i == stations.size() - 1 &&
                (!(typical > .002) ||
                 detail::finiteInterpolatedQuantile(samples, .25) < .15 * typical))
                return std::nullopt;
            const double value = detail::finiteInterpolatedQuantile(samples, quantile);
            normal += t * t.transpose();
            rhs += t * value;
        }
        const Eigen::Vector3d fit = normal.ldlt().solve(rhs);
        candidate.fit = {fit[0], fit[1], fit[2]};
        for (int i = 31; i >= 0; --i) {
            const double x = edge + step * .5 * i;
            std::vector<double> arc;
            for (const double y : centers) {
                const double next = x + .5 * step;
                const auto a = candidate.lift(point(x, y), x),
                           b = candidate.lift(point(next, y), next);
                arc.push_back(2. * cv::norm(b - a) / pitch);
            }
            const double ratio = median(arc);
            if (!(ratio > .93 && ratio < 1.6)) {
                steep = ratio >= 1.6;
                return std::nullopt;
            }
            candidate.extra[i] =
                candidate.extra[i + 1] + .5 * pitch * std::clamp(ratio - 1., 0., .32);
        }
        if (candidate.extra[0] - candidate.extra[8] < .20 * pitch ||
            candidate.extra[0] > 2.5 * pitch)
            return std::nullopt;
        return candidate;
    };
    if (auto fold = estimate(.35, .5 + std::clamp(.88 - width_ratio, 0., .18)))
        return fold;
    if (steep)
        return estimate(.16, .35);
    return std::nullopt;
}

std::optional<FoldProfile> foldProfile(const PageModel &base, const std::vector<StaffTrace> &staves,
                                       const cv::Mat &gray, const WidthField &fold) {
    const double pitch = fold.pitch;
    auto strip = base;
    const double edge = base.music_bounds[2 * fold.side];
    strip.music_bounds[2 - 2 * fold.side] = edge + (fold.side ? -16. : 16.) * pitch;
    strip.music_bounds[2 * fold.side] = edge + (fold.side ? 2. : -2.) * pitch;
    const double width = strip.music_bounds[2] - strip.music_bounds[0];
    struct FoldRowTask {
        double y = 0.;
        double staff_pitch = 0.;
        bool located = false;
    };
    std::vector<FoldRowTask> tasks;
    for (const auto &staff : staves) {
        const auto levels = staffLevels(base, staff);
        if (!levels)
            continue;
        const double y = (*levels)[2];
        if (!tasks.empty() && y - tasks.back().y < 5. * pitch)
            return std::nullopt;
        const auto &tip = fold.side ? staff.right : staff.left;
        const bool located = tip && std::abs(base.inverse(*tip).x - edge) <= 2. * pitch;
        tasks.push_back({y, ((*levels)[4] - (*levels)[0]) / 4., located});
    }
    constexpr int n = ProfileField::knots;
    FoldProfile profile{{strip.music_bounds, {}}, {}};
    auto &rows = profile.field.rows;
    rows.resize(tasks.size());
    profile.checks.resize(tasks.size());
    std::vector<int> row_active(tasks.size(), 0);
    detail::parallelTasks(static_cast<int>(tasks.size()), [&](int idx) {
        const auto &task = tasks[idx];
        auto &row = rows[idx];
        row.y = task.y;
        row.offset = Eigen::VectorXd::Zero(n);
        auto &check = profile.checks[idx];
        const auto track = traceStaffProfile(strip, gray, task.y, task.staff_pitch);
        if (track.size() < (task.located ? 280u : 450u))
            return;
        auto fit = fitProfile(track, pitch);
        if (!fit.allFinite())
            return;
        const auto index = [&](int i) { return fold.side ? n - 1 - i : i; };
        int outer = n;
        for (const auto &p : track)
            if (!ProfileField::held(p.x))
                outer = std::min(outer, index(static_cast<int>(std::lround((n - 1) * p.x))));
        if (outer >= 11)
            return;
        for (int i = 0; i < outer; ++i)
            fit[index(i)] = fit[index(outer)];
        const double end = fit.segment(fold.side ? n - 19 : 0, 19).cwiseAbs().maxCoeff();
        if (fit.cwiseAbs().maxCoeff() > 1.7 * pitch)
            return;
        if (end < .105 * pitch)
            return;
        if (fit.segment(fold.side ? 0 : n - 16, 16).cwiseAbs().maxCoeff() > .14 * pitch) {
            std::vector<double> shoulder;
            for (const auto &p : track) {
                const double d = fold.distance(strip.music_bounds[0] + p.x * width);
                if (d >= 6. && d <= 11. && ProfileField::held(p.x))
                    shoulder.push_back(std::abs(p.y));
            }
            if (shoulder.size() < 18 ||
                detail::finiteInterpolatedQuantile(shoulder, .9) > .10 * pitch ||
                fit.segment(fold.side ? n - 47 : 29, 18).cwiseAbs().maxCoeff() > .14 * pitch)
                return;
        }
        for (int i = 0; i < n; ++i) {
            const double t = std::clamp((46. - i) / 18., 0., 1.);
            fit[index(i)] *= t * t * (3. - 2. * t);
        }
        if ((fit.tail(n - 1) - fit.head(n - 1)).cwiseAbs().maxCoeff() > .54 * width / (n - 1))
            return;
        double last = 16.;
        for (const auto &p : track) {
            if (!ProfileField::held(p.x))
                continue;
            const double x = strip.music_bounds[0] + p.x * width;
            const double d = fold.distance(x);
            if (d > 4.)
                continue;
            last = std::min(last, d);
            check.emplace_back(x, task.y + p.y);
        }
        if (check.size() < (task.located ? 12u : 25u) || last > .65) {
            check.clear();
            return;
        }
        row.offset = std::move(fit);
        row_active[idx] = 1;
    });
    const int active = std::accumulate(row_active.begin(), row_active.end(), 0);
    if (active == 0)
        return std::nullopt;
    for (std::size_t i = 1; i < rows.size(); ++i)
        if ((rows[i].offset - rows[i - 1].offset).cwiseAbs().maxCoeff() >
            .16 * (rows[i].y - rows[i - 1].y))
            return std::nullopt;
    return profile;
}

bool improvesFold(const PageModel &base, const PageModel &candidate, const FoldProfile &profile) {
    for (std::size_t j = 0; j < profile.checks.size(); ++j) {
        const auto &pts = profile.checks[j];
        if (pts.empty())
            continue;
        const auto result = candidate.inverse(base.forward(pts));
        const double y = profile.field.rows[j].y;
        std::vector<double> before, after;
        for (std::size_t i = 0; i < pts.size(); ++i) {
            if (!isFinite(result[i]))
                return false;
            before.push_back(std::abs(pts[i].y - y));
            after.push_back(std::abs(result[i].y - y));
        }
        if (detail::finiteInterpolatedQuantile(after, .9) >
            .59 * detail::finiteInterpolatedQuantile(before, .9))
            return false;
    }
    return true;
}

struct Head {
    double x, y, width, height;
    int staff;
};

std::vector<Head> measureHeads(const PageModel &model, const std::vector<StaffTrace> &staves,
                               const cv::Mat &gray) {
    const auto &b = model.music_bounds;
    constexpr int unit = 20, step = 10;
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {9, 9});
    std::vector<std::vector<Head>> per_staff(staves.size());
    detail::parallelTasks(static_cast<int>(staves.size()), [&](int i) {
        const auto &staff = staves[i];
        const auto levels = staffLevels(model, staff);
        if (!levels || !staff.left || !staff.right)
            return;
        const double pitch = ((*levels)[4] - (*levels)[0]) / 4.;
        const double start = model.inverse(*staff.left).x;
        const double end = model.inverse(*staff.right).x;
        if (!std::isfinite(end - start) || end - start < .65 * (b[2] - b[0]) ||
            pitch * model.pixel_scale < 11. || (end - start) / pitch > 320.)
            return;
        const double left = start + 3. * pitch, top = (*levels)[0] - 2. * pitch;
        const int cols = cvCeil((end - left) * unit / (pitch * step)) + 2;
        if (cols < 64)
            return;
        cv::Mat map(8 * unit / step, cols, CV_32FC2);
        Points points;
        points.reserve(static_cast<std::size_t>(map.rows) * cols);
        for (int y = 0; y < map.rows; ++y)
            for (int x = 0; x < cols; ++x)
                points.emplace_back(left + (x + .5) * step * pitch / unit,
                                    top + (y + .5) * step * pitch / unit);
        const auto image = model.forward(points);
        if (!std::all_of(image.begin(), image.end(), [](auto p) { return isFinite(p); }))
            return;
        for (std::size_t j = 0; j < image.size(); ++j)
            map.ptr<cv::Vec2f>()[j] = {float(image[j].x), float(image[j].y)};
        cv::Mat grid, strip, paper, solid, labels, stats, centers;
        cv::resize(map, grid, {cols * step, map.rows * step});
        cv::remap(gray, strip, grid, {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(255));
        cv::dilate(strip, paper, cv::Mat::ones(unit + 1, 2 * unit + 1, CV_8U));
        cv::morphologyEx(strip < .64 * paper, solid, cv::MORPH_OPEN, kernel);
        const int count = cv::connectedComponentsWithStats(solid, labels, stats, centers);
        auto &local = per_staff[i];
        for (int k = 1; k < count; ++k) {
            const auto *s = stats.ptr<int>(k);
            const int w = s[cv::CC_STAT_WIDTH], h = s[cv::CC_STAT_HEIGHT];
            const double density = double(s[cv::CC_STAT_AREA]) / (w * h);
            const double x = left + (centers.at<double>(k, 0) + .5) * pitch / unit;
            const double row = 2. * ((centers.at<double>(k, 1) + .5) / unit - 2.);
            if (x < start + 4. * pitch || x > end - .25 * pitch || row > 10.5 || row < -2.5 ||
                std::abs(row - std::round(row)) > .31)
                continue;
            if (w > .57 * unit && w < 1.85 * unit && h > .78 * unit && h < 1.25 * unit &&
                density > .59 && density < .94)
                local.push_back(
                    {x, top + (2. + .5 * row) * pitch, double(w) / unit, double(h) / unit, i});
        }
    });
    std::vector<Head> heads;
    for (auto &local : per_staff)
        heads.insert(heads.end(), local.begin(), local.end());
    return heads;
}

std::vector<Head> mapHeads(const PageModel &base, const PageModel &candidate,
                           const std::vector<Head> &heads, double pitch) {
    Points samples;
    samples.reserve(4 * heads.size());
    for (const auto &h : heads) {
        samples.emplace_back(h.x - .5 * pitch * h.width, h.y);
        samples.emplace_back(h.x + .5 * pitch * h.width, h.y);
        samples.emplace_back(h.x, h.y - .5 * pitch * h.height);
        samples.emplace_back(h.x, h.y + .5 * pitch * h.height);
    }
    const auto moved = candidate.inverse(base.forward(samples));
    auto result = heads;
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto *p = moved.data() + 4 * i;
        if (!isFinite(p[0]) || !isFinite(p[1]) || !isFinite(p[2]) || !isFinite(p[3]))
            return {};
        auto &h = result[i];
        h.x = .5 * (p[0].x + p[1].x);
        h.y = .5 * (p[2].y + p[3].y);
        h.width = (p[1].x - p[0].x) / pitch;
        h.height = (p[3].y - p[2].y) / pitch;
    }
    return result;
}

struct WidthSample {
    double ratio, shoulder;
    int rows;
};

std::optional<WidthSample> sampleWidth(const std::vector<Head> &heads, int side,
                                       const std::array<double, 4> &bounds, double pitch, int count,
                                       double band) {
    const double span = bounds[2] - bounds[0];
    std::vector<double> middle, height;
    int samples = 0;
    std::vector<std::vector<double>> outer(count), near(count), heights(count);
    for (const auto &head : heads) {
        const double d = (side ? 1. : -1.) * (bounds[2 * side] - head.x);
        if (d > .22 * span && d < .65 * span) {
            middle.push_back(head.width);
            height.push_back(head.height);
        } else if (d > .1 * pitch && d < band * pitch) {
            outer[head.staff].push_back(head.width);
            heights[head.staff].push_back(head.height);
            ++samples;
        } else if (d >= band * pitch && d < 16. * pitch)
            near[head.staff].push_back(head.width);
    }
    if (middle.size() < 24 || samples < 7)
        return std::nullopt;
    const auto median = [](const auto &v) { return detail::finiteInterpolatedQuantile(v, .5); };
    const double normal = median(middle);
    if (normal < 1.1 || normal > 1.66)
        return std::nullopt;
    for (auto &width : middle)
        width = std::abs(width - normal);
    if (median(middle) > .12 * normal)
        return std::nullopt;
    std::vector<double> widths, tall, shoulder;
    int first = count, last = -1;
    for (int i = 0; i < count; ++i) {
        if (!outer[i].empty()) {
            widths.push_back(median(outer[i]));
            tall.push_back(median(heights[i]));
            first = std::min(first, i);
            last = i;
        }
        if (!near[i].empty())
            shoulder.push_back(median(near[i]));
    }
    if (widths.size() < 4 || last - first < .42 * count || shoulder.size() < 3 ||
        std::abs(median(tall) - median(height)) > .105)
        return std::nullopt;
    const double ratio = median(widths) / normal;
    const double consistent = detail::finiteInterpolatedQuantile(widths, .70) / normal;
    if (band == 5. && consistent > .92)
        return std::nullopt;
    return WidthSample{ratio, median(shoulder) / normal, int(widths.size())};
}
} // namespace

namespace detail {
std::optional<double> staffOffset(const cv::Mat &gray, const Points &picture, int i) {
    const auto sample = [&](cv::Point2d p) { return sampleLuminance(gray, p); };
    std::vector<double> offsets;
    for (int k = 0; k < 5; ++k) {
        const auto a = picture[10 * i + 2 * k], z = picture[10 * i + 2 * k + 1];
        const auto inside = [&](cv::Point2d p) {
            return p.x >= 0. && p.x < gray.cols - 1 && p.y >= 0. && p.y < gray.rows - 1;
        };
        if (!inside(a) || !inside(z) || cv::norm(z - a) < 5.)
            continue;
        const double paper = std::min(sample(a), sample(z));
        std::array<double, 23> dark;
        for (int j = 0; j < 23; ++j)
            dark[j] = paper - sample(a + ((j + 1.) / 24.) * (z - a));
        const auto peak = std::max_element(dark.begin(), dark.end());
        if (*peak < std::max(16., .13 * paper))
            continue;
        double mass = 0., moment = 0.;
        for (int j = 0; j < 23; ++j) {
            const double weight = std::max(0., dark[j] - .32 * *peak);
            moment += weight * (j - 11.);
            mass += weight;
        }
        if (mass < .78 * *peak || mass > 6.3 * *peak)
            continue;
        offsets.push_back(moment / (24. * mass));
    }
    if (offsets.size() < 3)
        return std::nullopt;
    const double offset = detail::upperMedianOrZero(offsets);
    int agree = 0;
    for (const double d : offsets)
        agree += std::abs(d - offset) < .072;
    if (agree < 3)
        return std::nullopt;
    return offset;
}
} // namespace detail

namespace {
bool bentEnds(const PageModel &base, const std::vector<StaffTrace> &staves, const cv::Mat &gray,
              int side) {
    int evidence = 0;
    const double edge = base.music_bounds[2 * side];
    for (const auto &staff : staves) {
        const auto level = staffLevels(base, staff);
        if (!level)
            continue;
        const double pitch = ((*level)[4] - (*level)[0]) / 4.;
        if (!(pitch > 0.))
            continue;
        constexpr int count = 19;
        Points probes;
        for (int i = 0; i < count; ++i) {
            const double distance = i < 3 ? .1 + .09 * i : .35 + .2 * (i - 3);
            const double x = edge + (side ? -1. : 1.) * distance * pitch;
            for (double y : *level)
                for (int sign : {-1, 1})
                    probes.emplace_back(x, y + sign * .5 * pitch);
        }
        const auto picture = base.forward(probes);
        int up = 0, down = 0;
        for (int i = 0; i < count; ++i) {
            const auto offset = staffOffset(gray, picture, i);
            if (!offset)
                continue;
            up += *offset < -.105;
            down += *offset > .105;
        }
        if (std::max(up, down) >= 3 && ++evidence >= 2)
            return true;
    }
    return false;
}

struct HeadingFit {
    double slope, spread;
};
HeadingFit headingFit(const Points &row) {
    const auto center = std::accumulate(row.begin(), row.end(), cv::Point2d{}) * (1. / row.size());
    double xx = 0., xy = 0., yy = 0.;
    for (const auto &p : row) {
        const auto d = p - center;
        xx += d.x * d.x;
        xy += d.x * d.y;
        yy += d.y * d.y;
    }
    return {xx > 0. ? xy / xx : 0., std::sqrt(yy / row.size())};
}
bool consistentSlope(const Points &row, double slope, double scale) {
    const double span = row.back().x - row.front().x;
    std::array<Points, 2> samples;
    for (size_t i = 0; i < row.size(); ++i)
        samples[i % 2].push_back(row[i]);
    for (const auto &sample : samples) {
        if (sample.back().x - sample.front().x < .55 * span ||
            !(std::abs(headingFit(sample).slope - slope) <= .4 * std::abs(slope)))
            return false;
    }
    std::vector<double> intercepts;
    for (const auto &p : row)
        intercepts.push_back(p.y - slope * p.x);
    const double center = detail::selectedInterpolatedQuantileOrZero(intercepts, .5);
    double sum = 0.;
    for (double v : intercepts)
        sum += (v - center) * (v - center);
    return std::sqrt(sum / row.size()) <= std::max(1.1 / scale, .24 * std::abs(slope) * span);
}
} // namespace

std::optional<PageModel> refineStaffHeadings(const PageModel &base,
                                             const std::vector<NonMusicLine> &lines,
                                             cv::Size image_size) {
    const auto &b = base.music_bounds;
    const double width = b[2] - b[0], scale = base.pixel_scale;
    if (!(width > 0.) || !(b[3] > b[1]))
        return std::nullopt;
    detail::MixedField field{b, {}, 6.};
    struct Observation {
        const Points &pixels;
        double drop, spread;
        bool fitted;
    };
    std::vector<Observation> checks;
    for (const auto &line : lines) {
        if (line.kind != NonMusicLine::Kind::text || line.vertical || line.points.size() < 8)
            continue;
        const auto row = base.inverse(line.points);
        if (!std::all_of(row.begin(), row.end(), isFinite))
            continue;
        const double y = row[row.size() / 2].y, clearance = std::max(b[1] - y, y - b[3]);
        const double span = row.back().x - row.front().x;
        if (clearance < .045 * width || span < .10 * width || span > 1.45 * width ||
            row.front().x < b[0] - .33 * width || row.back().x > b[2] + .33 * width)
            continue;
        const auto [slope, spread] = headingFit(row);
        const double drop = slope * span * scale;
        if (!(std::abs(slope) <= (line.level ? .035 : .022)))
            continue;
        const bool fit =
            std::abs(slope) > .004 && std::abs(drop) > 1.6 && consistentSlope(row, slope, scale);
        checks.push_back({line.points, drop, spread, fit});
        if (!fit)
            continue;
        const double radius = std::min(.026 * width, clearance * .135);
        const double pad = std::min(.025 * width, .16 * span);
        field.rows.push_back({y,
                              radius,
                              row.front().x - pad,
                              row.back().x + pad,
                              {0., slope * (span / 2. + pad), 0., 0.}});
        field.bounds[0] = std::min(field.bounds[0], row.front().x - .04 * width);
        field.bounds[1] = std::min(field.bounds[1], y - .04 * width);
        field.bounds[2] = std::max(field.bounds[2], row.back().x + .04 * width);
        field.bounds[3] = std::max(field.bounds[3], y + .04 * width);
    }
    if (field.rows.empty())
        return std::nullopt;
    auto candidate = composeAlignment(base, field);
    double strain;
    if (!isSafeCorrection(base, candidate, field, image_size, strain) || strain > .045)
        return std::nullopt;
    double before = 0., after = 0.;
    for (const auto &check : checks) {
        const auto row = candidate.inverse(check.pixels);
        if (!std::all_of(row.begin(), row.end(), isFinite))
            return std::nullopt;
        const auto [slope, spread] = headingFit(row);
        const double drop = slope * (row.back().x - row.front().x) * scale;
        if (!(std::abs(drop) <= std::abs(check.drop) + .4 && (spread - check.spread) * scale <= .2))
            return std::nullopt;
        if (check.fitted) {
            before += std::abs(check.drop);
            after += std::abs(drop);
        }
    }
    if (after > .55 * before)
        return std::nullopt;
    storeGridDiagnostics(candidate);
    candidate.diagnostics["heading_alignment"] = {
        {"rows", field.rows.size()},
        {"strain", strain},
        {"mean_drop_before_px", before / field.rows.size()},
        {"mean_drop_after_px", after / field.rows.size()}};
    return candidate;
}

void refineStaffAspect(PageModel &model, const std::vector<StaffTrace> &staves) {
    const auto &grid = model.offset_grid;
    if (model.height_scale != 1. || grid.rows < 4 || grid.cols < 4 || !model.height_bounds ||
        staves.size() < 6)
        return;
    const auto [x0, y0, x1, y1] = *model.height_bounds;
    if (x1 <= x0 || y1 <= y0)
        return;
    const int w = grid.cols - 1, h = grid.rows - 1;
    std::vector<double> dx, dy, local;
    const auto at = [&](int i, int j) { return grid.at<cv::Vec2d>(j, i); };
    for (int i = 0; i <= w; ++i)
        dy.push_back((at(i, h)[1] - at(i, 0)[1]) / (y1 - y0));
    for (int j = 0; j <= h; ++j)
        dx.push_back((at(w, j)[0] - at(0, j)[0]) / (x1 - x0));
    const auto median = [](const auto &v) {
        return detail::selectedInterpolatedQuantileOrZero(v, .5);
    };
    const double a = median(dx), b = median(dy);
    if (a * b >= 0. || std::max(std::abs(a), std::abs(b)) > .04)
        return;
    const double change = std::log1p(b) - std::log1p(a);
    if (!(std::abs(change) > .012 && std::abs(change) < .038))
        return;
    for (int j = 0; j <= h; ++j)
        for (int i = 0; i <= w; ++i) {
            const int l = std::max(0, i - 1), r = std::min(i + 1, w);
            const int t = std::max(0, j - 1), u = std::min(j + 1, h);
            local.push_back((at(i, u)[1] - at(i, t)[1]) * h / ((u - t) * (y1 - y0)) -
                            (at(r, j)[0] - at(l, j)[0]) * w / ((r - l) * (x1 - x0)));
        }
    const double slope = median(local);
    for (auto &e : local)
        e = std::abs(e - slope);
    if (std::abs(slope - change) > .004 || median(local) > .012)
        return;
    std::vector<double> ratios;
    int rows = 0;
    for (const auto &staff : staves) {
        if (staff.x.size() < 8 || staff.x.back() - staff.x.front() < .82 * model.pixel_scale)
            continue;
        ++rows;
        for (int i = 1; i <= 9; ++i) {
            const auto index = i * (staff.x.size() - 1) / 10;
            const cv::Point2d p{staff.x[index], staff.y[index][2]};
            if (!isFinite(p))
                continue;
            const auto x =
                model.inverse(p + cv::Point2d{2., 0.}) - model.inverse(p - cv::Point2d{2., 0.});
            const auto y =
                model.inverse(p + cv::Point2d{0., 2.}) - model.inverse(p - cv::Point2d{0., 2.});
            if (isFinite(x) && isFinite(y) && cv::norm(y) > 0. && cv::norm(x) > 0.)
                ratios.push_back(std::log(cv::norm(x) / cv::norm(y)));
        }
    }
    const double measured = median(ratios);
    if (rows < 6 || ratios.size() < 30 || measured / change < .72 || measured / change > 1.9)
        return;
    model.height_scale = std::exp(.85 * change);
    model.diagnostics["staff_aspect"] = {
        {"log_stretch", change}, {"median_derivative", slope}, {"measured", measured}};
    model.diagnostics["height_scale"] = model.height_scale;
}

std::optional<PageModel> refineBarlines(const PageModel &base, const std::vector<Points> &rules,
                                        const std::vector<StaffTrace> &staves,
                                        cv::Size image_size) {
    if (rules.size() < 7 || staves.size() < 3 || !base.height_bounds)
        return std::nullopt;
    const auto span = [](const Points &points, int axis) {
        std::pair<double, double> ends{INFINITY, -INFINITY};
        for (auto p : points) {
            const double value = axis ? p.y : p.x;
            ends.first = std::min(ends.first, value);
            ends.second = std::max(ends.second, value);
        }
        return ends;
    };
    const auto scale = base.pixel_scale;
    std::vector<Points> bars;
    std::vector<Line> measured;
    BarField field{base.music_bounds, INFINITY, -INFINITY};
    double left = INFINITY, right = -INFINITY;
    int interior = 0;
    for (const auto &rule : rules) {
        if (rule.size() < 16)
            continue;
        auto flat = base.inverse(rule);
        if (!std::all_of(flat.begin(), flat.end(), isFinite))
            continue;
        const auto [low, high] = span(flat, 1);
        const auto [a, b] = span(flat, 0);
        if (high - low < .07 || b - a > .04)
            continue;
        const double center = .5 * (a + b);
        left = std::min(left, center);
        right = std::max(right, center);
        interior += std::abs(center) < .41;
        field.top = std::min(field.top, low);
        field.bottom = std::max(field.bottom, high);
        measured.push_back({rule, 0});
        bars.push_back(std::move(flat));
    }
    if (bars.size() < 7 || interior < 3 || right - left < .60 || field.bottom - field.top < .4)
        return std::nullopt;
    const auto original = observedSpreads(base, measured, scale);
    if (original.empty() || *std::max_element(original.begin(), original.end()) < .8)
        return std::nullopt;
    std::vector<Line> ends(2), rows;
    for (const auto &staff : staves) {
        if (staff.left)
            ends[0].points.push_back(*staff.left);
        if (staff.right)
            ends[1].points.push_back(*staff.right);
        for (int k = 0; k < 5; ++k) {
            Points line;
            for (std::size_t i = 0; i < staff.y.size(); ++i)
                if (std::isfinite(staff.y[i][k]))
                    line.emplace_back(staff.x[i], staff.y[i][k]);
            if (line.size() >= 8)
                rows.push_back({std::move(line), 1});
        }
    }
    for (int side : {0, 1}) {
        auto &line = ends[side];
        line.axis = 0;
        const auto x = base.music_bounds[side * 2];
        const auto flat = base.inverse(line.points);
        std::vector<double> positions;
        for (auto p : flat)
            if (isFinite(p) && std::abs(p.x - x) < .035)
                positions.push_back(p.x);
        const double mid = detail::upperMedianOrZero(positions);
        Points points;
        for (std::size_t i = 0; i < flat.size(); ++i)
            if (isFinite(flat[i]) && std::abs(flat[i].x - x) < .035 &&
                std::abs(flat[i].x - mid) < .012)
                points.push_back(line.points[i]);
        if (points.size() < .72 * positions.size())
            return std::nullopt;
        line.points = std::move(points);
        if (line.points.size() < 3)
            return std::nullopt;
        const auto [a, b] = span(base.inverse(line.points), 0);
        (side ? field.right : field.left) = (b - a) * scale < 7.;
    }
    std::optional<BarField> best;
    BarFit metrics;
    for (int nx : {1, 2, 3}) {
        if (nx == 3 && (field.left || field.right))
            break;
        for (int ny : {1, 2, 3}) {
            field.nx = nx;
            field.ny = ny;
            for (double strength : {.88, .74, .58}) {
                const auto fit = measureBars(field, bars, scale, strength);
                if (!(fit.before > .5 && fit.after < .75 * fit.before))
                    break;
                if (fit.loss >= .13 || fit.omitted >= .82 * fit.before)
                    continue;
                if (!best || fit.omitted < .97 * metrics.omitted) {
                    best = field;
                    metrics = fit;
                }
                break;
            }
        }
    }
    if (!best)
        return std::nullopt;
    auto candidate = composeAlignment(base, *best);
    double strain;
    if (!isSafeCorrection(base, candidate, *best, image_size, strain) || strain > .038)
        return std::nullopt;
    const auto preserved = [&](const std::vector<Line> &lines, double tolerance, double ratio) {
        const auto before = observedSpreads(base, lines, scale);
        const auto after = observedSpreads(candidate, lines, scale);
        if (before.size() != lines.size() || after.size() != lines.size())
            return false;
        for (std::size_t i = 0; i < before.size(); ++i)
            if (after[i] > before[i] + tolerance)
                return false;
        return rootMeanSquare(after) < ratio * rootMeanSquare(before) + .015;
    };
    if (!preserved(measured, .32, .85) || !preserved(rows, .09, 1.015) ||
        !preserved(ends, .4, 1.025))
        return std::nullopt;
    storeGridDiagnostics(candidate);
    candidate.diagnostics["barline_alignment"] = {{"validation_rms_px", metrics.after},
                                                  {"base_rms_px", metrics.before},
                                                  {"omitted_rms_px", metrics.omitted},
                                                  {"strain", strain},
                                                  {"rules", bars.size()},
                                                  {"anchored", {field.left, field.right}},
                                                  {"degree", {best->nx - 1, best->ny}}};
    return candidate;
}

std::optional<PageModel> refineClosingBars(const PageModel &base,
                                           const std::vector<StaffTrace> &staves,
                                           const cv::Mat &gray) {
    if (gray.empty() || gray.type() != CV_8UC1 || base.diagnostics.contains("opening_bars") ||
        base.diagnostics.contains("closing_bars") || base.diagnostics.contains("terminal_bars") ||
        !base.height_bounds || staves.size() < 5 || staves.size() > 64)
        return std::nullopt;
    std::vector<std::array<double, 5>> levels;
    for (const auto &staff : staves)
        if (auto row = staffLevels(base, staff))
            levels.push_back(*row);
    if (levels.size() < .75 * staves.size())
        return std::nullopt;
    std::optional<PageModel> best;
    double gain = 0.;
    for (int pass : {1, 0, 2}) {
        const bool paired = pass == 2;
        const int side = paired ? 1 : pass;
        const auto &surface = paired && best ? *best : base;
        ClosingField field{surface.music_bounds, side, 0., 0., {}};
        std::vector<double> xs, spaces;
        if (!paired) {
            std::vector<std::optional<ClosingBar>> found(levels.size());
            detail::parallelTasks(static_cast<int>(levels.size()), [&](int j) {
                const auto &row = levels[j];
                if ((row[4] - row[0]) * base.pixel_scale >= 60.)
                    found[j] = closingBar(surface, gray, row, side, false);
            });
            for (auto &bar : found)
                if (bar) {
                    xs.push_back(bar->x);
                    spaces.push_back(bar->pitch);
                    field.bars.push_back(std::move(*bar));
                }
        } else {
            for (std::size_t j = 0; j < levels.size(); ++j) {
                const auto &row = levels[levels.size() - 1 - j];
                if ((row[4] - row[0]) * base.pixel_scale < 60.)
                    continue;
                if (auto bar = closingBar(surface, gray, row, side, true)) {
                    xs.push_back(bar->x);
                    spaces.push_back(bar->pitch);
                    field.bars.push_back(std::move(*bar));
                } else
                    break;
            }
        }
        auto &bars = field.bars;
        if (paired) {
            if (bars.size() < 3)
                continue;
            std::reverse(bars.begin(), bars.end());
        } else if (bars.size() < 4 || bars.size() < .32 * levels.size())
            continue;
        field.center = detail::upperMedianOrZero(xs);
        field.pitch = detail::upperMedianOrZero(spaces);
        const double pitch = field.pitch;
        bool valid = paired || bars.back().y - bars.front().y >=
                                   .40 * (base.music_bounds[3] - base.music_bounds[1]);
        double peak = 0.;
        for (std::size_t i = 0; i < bars.size(); ++i) {
            auto &bar = bars[i];
            peak = std::max(peak, std::abs(bar.slope));
            if (std::abs(bar.pitch - pitch) > .14 * pitch ||
                std::abs(bar.x - field.center) > 1.25 * pitch)
                valid = false;
            if (i) {
                const auto &last = bars[i - 1];
                const double span = bar.y - last.y;
                const double residual = bar.x - last.x - .5 * (last.slope + bar.slope) * span;
                if (span < 6. * pitch || std::abs(bar.x - last.x) > .075 * span ||
                    std::abs(residual) > .24 * pitch + .017 * span)
                    valid = false;
            }
        }
        if (!valid || peak < (paired ? .023 : .018) || peak * 4. * pitch * base.pixel_scale < 1.55)
            continue;
        const auto binding = bindingPoints(surface, field.center, side);
        for (auto &bar : bars) {
            std::vector<double> gaps;
            for (auto p : binding)
                if (std::abs(p.y - bar.y) <= 6. * pitch)
                    gaps.push_back((side ? 1. : -1.) * (p.x - bar.x));
            bar.clearance =
                gaps.empty() ? 2. * pitch
                             : std::min(4. * pitch, detail::finiteInterpolatedQuantile(gaps, .10));
            if (bar.clearance < .65 * pitch ||
                bar.clearance * .20 < 3. * pitch * std::abs(bar.slope))
                valid = false;
        }
        if (!valid)
            continue;
        auto candidate = composeAlignment(surface, field);
        double strain;
        if (!isSafeCorrection(surface, candidate, field, gray.size(), strain))
            continue;
        double before = 0., after = 0.;
        for (const auto &bar : bars) {
            const auto mapped = candidate.inverse(surface.forward(bar.checks));
            const auto error = [&](const Points &points) {
                std::vector<double> top, bottom;
                for (auto p : points) {
                    if (!isFinite(p))
                        return std::numeric_limits<double>::infinity();
                    if (p.y < bar.y - pitch)
                        top.push_back(p.x);
                    if (p.y > bar.y + pitch)
                        bottom.push_back(p.x);
                }
                if (top.size() < 3 || bottom.size() < 3)
                    return std::numeric_limits<double>::infinity();
                return std::abs(detail::upperMedianOrZero(top) -
                                detail::upperMedianOrZero(bottom)) *
                       base.pixel_scale;
            };
            const double old = error(bar.checks), now = error(mapped);
            if (!std::isfinite(now + old) || now > old + .32)
                valid = false;
            before += old * old;
            after += now * now;
        }
        if (!valid || after > .30 * before || (!paired && before - after <= gain))
            continue;
        gain = before - after;
        const auto key = paired ? "terminal_bars" : "closing_bars";
        candidate.diagnostics[key] = {{"side", side ? "right" : "left"},
                                      {"bars", bars.size()},
                                      {"before", std::sqrt(before / bars.size())},
                                      {"after", std::sqrt(after / bars.size())},
                                      {"strain", strain}};
        best = std::move(candidate);
    }
    if (best && best->diagnostics.contains("closing_bars") &&
        best->diagnostics.at("closing_bars").at("side") == "left")
        return best;
    const auto &start = best ? *best : base;
    const auto openings = openingBars(start, gray, levels);
    if (!openings)
        return best;
    auto aligned = composeAlignment(start, *openings);
    double strain;
    if (!isSafeCorrection(start, aligned, *openings, gray.size(), strain))
        return best;
    for (const auto &p : bindingPoints(start, start.music_bounds[0], 0)) {
        const auto original = start.forward(p), mapped = aligned.forward(p);
        if (!isFinite(original) || !isFinite(mapped) || cv::norm(mapped - original) > .55)
            return best;
    }
    if (start.diagnostics.contains("vertical_rules"))
        for (const auto &rule : start.diagnostics.at("vertical_rules")) {
            if (rule.at("kind") != "barline" || rule.at("points").size() < 16)
                continue;
            Points raw;
            for (const auto &p : rule.at("points"))
                raw.emplace_back(p[0].get<double>(), p[1].get<double>());
            const auto prior = start.inverse(raw);
            if (!std::all_of(prior.begin(), prior.end(), isFinite))
                continue;
            const auto close = [&](const Opening &bar) {
                return std::count_if(prior.begin(), prior.end(), [&](cv::Point2d p) {
                           return p.y >= bar.first && p.y <= bar.last &&
                                  std::abs(p.x - bar.x) < 2. * openings->pitch;
                       }) >= 16;
            };
            if (std::none_of(openings->bars.begin(), openings->bars.end(), close))
                continue;
            const auto deviation = [&](const Points &points) {
                std::vector<double> xs;
                for (auto p : points) {
                    if (!isFinite(p))
                        return std::numeric_limits<double>::infinity();
                    xs.push_back(p.x);
                }
                const double center = detail::upperMedianOrZero(xs);
                for (double &x : xs)
                    x = std::abs(x - center);
                return detail::finiteInterpolatedQuantile(xs, .90) / openings->pitch;
            };
            const double initial = deviation(prior);
            if (initial < .08 && deviation(aligned.inverse(raw)) > std::max(.10, initial + .04))
                return best;
        }
    double before = 0., after = 0.;
    for (const auto &bar : openings->bars) {
        const auto residual = [&](const Points &points) {
            std::vector<double> values;
            for (const auto &p : points) {
                if (!isFinite(p))
                    return std::numeric_limits<double>::infinity();
                values.push_back(std::abs(p.x - bar.x) * start.pixel_scale);
            }
            return detail::finiteInterpolatedQuantile(values, .90);
        };
        const auto corrected = aligned.inverse(start.forward(bar.checks));
        const auto initial = residual(bar.checks), final = residual(corrected);
        if (!(final < .70 * initial && final < .065 * openings->pitch * start.pixel_scale))
            return best;
        before += initial;
        after += final;
    }
    storeGridDiagnostics(aligned);
    aligned.diagnostics["opening_bars"] = {{"bars", openings->bars.size()},
                                           {"before", before / openings->bars.size()},
                                           {"after", after / openings->bars.size()},
                                           {"strain", strain}};
    return aligned;
}

std::optional<PageModel> refineStaffWidth(const PageModel &base,
                                          const std::vector<StaffTrace> &staves,
                                          const cv::Mat &gray) {
    const int count = static_cast<int>(staves.size());
    if (count < 5 || count > 64 || gray.type() != CV_8UC1 || gray.empty() ||
        base.diagnostics.contains("staff_width") || base.diagnostics.contains("staff_ends"))
        return std::nullopt;
    const auto &bounds = base.music_bounds;
    const double width = bounds[2] - bounds[0];
    std::vector<double> pitches;
    for (const auto &staff : staves)
        if (auto levels = staffLevels(base, staff))
            pitches.push_back(((*levels)[4] - (*levels)[0]) / 4.);
    if (pitches.size() < .7 * count)
        return std::nullopt;
    const double pitch = detail::upperMedianOrZero(pitches);
    if (!(width >= 80. * pitch && width <= 300. * pitch && base.pixel_scale * pitch >= 11.))
        return std::nullopt;
    const auto heads = measureHeads(base, staves, gray);
    std::optional<WidthField> field;
    WidthSample before{};
    for (int side : {0, 1}) {
        const auto fit = sampleWidth(heads, side, bounds, pitch, count, 5.);
        if (!fit || fit->ratio < .53 || fit->ratio > .865 || fit->shoulder < fit->ratio + .065 ||
            fit->shoulder > 1.1)
            continue;
        if (field)
            return std::nullopt;
        field = fitFold(base, staves, side, pitch, fit->ratio);
        if (field)
            before = *fit;
    }
    if (!field) {
        if (!base.height_bounds)
            return std::nullopt;
        for (int side : {1, 0}) {
            if (!bentEnds(base, staves, gray, side))
                continue;
            WidthField ends{bounds, side, pitch, -(base.rotation.t() * base.translation)};
            ends.profile = foldProfile(base, staves, gray, ends);
            if (!ends.profile)
                continue;
            const auto &checks = ends.profile->checks;
            const auto active = std::count_if(checks.begin(), checks.end(),
                                              [](const auto &v) { return !v.empty(); });
            if (active < 3 || active < .20 * count)
                continue;
            auto candidate = composeAlignment(base, ends);
            double strain;
            if (!isSafeCorrection(base, candidate, ends, gray.size(), strain) ||
                !improvesFold(base, candidate, *ends.profile))
                continue;
            storeGridDiagnostics(candidate);
            candidate.diagnostics["staff_ends"] = {
                {"side", side ? "right" : "left"}, {"rows", active}, {"strain", strain}};
            return candidate;
        }
        return std::nullopt;
    }

    const auto check = [&]() -> std::optional<PageModel> {
        auto candidate = composeAlignment(base, *field);
        candidate.music_bounds[2 * field->side] += (field->side ? 1. : -1.) * field->extra[0];
        double strain;
        if (!isSafeCorrection(base, candidate, *field, gray.size(), strain))
            return std::nullopt;
        if (field->profile && !improvesFold(base, candidate, *field->profile))
            return std::nullopt;
        const auto measure = [&](const std::vector<Head> &notes) {
            return sampleWidth(notes, field->side, candidate.music_bounds, pitch, count,
                               5. + field->extra[0] / pitch);
        };
        const auto preserved = [&](const WidthSample &s) {
            return s.rows >= .75 * before.rows && s.ratio > before.ratio && s.ratio <= 1.065 &&
                   std::abs(1. - s.shoulder) <= std::abs(1. - before.shoulder) + .05;
        };
        const auto improved = [&](const WidthSample &s) {
            return s.ratio > before.ratio + .025 &&
                   std::abs(1. - s.ratio) <= .90 * (1. - before.ratio);
        };
        const auto after = measure(measureHeads(candidate, staves, gray));
        if (!after || !preserved(*after))
            return std::nullopt;
        std::optional<WidthSample> matched;
        if (!improved(*after)) {
            if (!field->profile)
                return std::nullopt;
            matched = measure(mapHeads(base, candidate, heads, pitch));
            if (!matched || !preserved(*matched) || !improved(*matched) ||
                std::abs(matched->ratio - after->ratio) > .05)
                return std::nullopt;
        }
        storeGridDiagnostics(candidate);
        candidate.diagnostics["staff_width"] = {{"side", field->side ? "right" : "left"},
                                                {"rows", before.rows},
                                                {"added_spaces", field->extra[0] / pitch},
                                                {"before", before.ratio},
                                                {"after", after->ratio},
                                                {"strain", strain}};
        if (matched)
            candidate.diagnostics["staff_width"]["matched_ratio"] = matched->ratio;
        if (field->profile) {
            const auto &checks = field->profile->checks;
            candidate.diagnostics["staff_width"]["profile_rows"] = std::count_if(
                checks.begin(), checks.end(), [](const auto &v) { return !v.empty(); });
        }
        return candidate;
    };
    field->profile = foldProfile(base, staves, gray, *field);
    if (field->profile) {
        if (auto refined = check())
            return refined;
        const auto original = field->extra;
        for (double strength : {1., .92}) {
            field->profile->field.strength = strength;
            if (!field->limitStretch(original))
                continue;
            if (auto refined = check())
                return refined;
        }
        field->extra = original;
        field->profile.reset();
    }
    return check();
}

std::optional<PageModel> refineStaffPitch(const PageModel &base,
                                          const std::vector<StaffTrace> &staves,
                                          cv::Size image_size, double strength) {
    if (staves.size() < 6 || !base.height_bounds)
        return std::nullopt;
    std::vector<double> raw, pitch, center;
    std::vector<Line> lines;
    for (const auto &staff : staves) {
        if (staff.x.size() != staff.y.size() || staff.x.size() < 24)
            continue;
        Points top, bottom;
        std::vector<double> gaps;
        for (std::size_t i = 0; i < staff.x.size(); ++i) {
            const double a = staff.y[i][0], b = staff.y[i][4];
            if (!std::isfinite(b - a) || b <= a)
                continue;
            top.emplace_back(staff.x[i], a);
            bottom.emplace_back(staff.x[i], b);
            gaps.push_back(b - a);
        }
        if (gaps.size() < 20 || top.back().x - top.front().x < .3 * image_size.width)
            continue;
        const auto a = base.inverse(top), b = base.inverse(bottom);
        std::vector<double> heights, levels;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!isFinite(a[i]) || !isFinite(b[i]) || b[i].y <= a[i].y)
                return std::nullopt;
            heights.push_back(b[i].y - a[i].y);
            levels.push_back(.5 * (a[i].y + b[i].y));
        }
        raw.push_back(detail::upperMedianOrZero(gaps));
        pitch.push_back(detail::upperMedianOrZero(heights));
        center.push_back(detail::upperMedianOrZero(levels));
        for (int k = 0; k < 5; ++k) {
            Points row;
            for (std::size_t i = 0; i < staff.x.size(); ++i)
                if (std::isfinite(staff.y[i][k]))
                    row.emplace_back(staff.x[i], staff.y[i][k]);
            if (row.size() < 16)
                return std::nullopt;
            lines.push_back({std::move(row), 1});
        }
    }
    const int n = static_cast<int>(raw.size());
    if (n < 6 || n < .9 * staves.size())
        return std::nullopt;
    const auto spread = [](const std::vector<double> &v) {
        return detail::finiteInterpolatedQuantile(v, .90) /
                   detail::finiteInterpolatedQuantile(v, .10) -
               1.;
    };
    const auto [low, high] = std::minmax_element(center.begin(), center.end());
    const double half = .5 * (*high - *low), mid = .5 * (*high + *low);
    const double before = spread(pitch), source = spread(raw);
    const double coverage = n >= 10 && source < .015 ? .17 : .21;
    if (half < .2 || half * base.pixel_scale < coverage * image_size.height)
        return std::nullopt;
    const bool oblique = source > .025;
    if (oblique) {
        if (n < 10 || raw.size() != staves.size() || source > .22 || before < .03 ||
            (raw.back() - raw.front()) * (pitch.back() - pitch.front()) >= 0.)
            return std::nullopt;
        std::vector<double> normalized, intervals, relative;
        for (int i = 0; i < n; ++i) {
            const auto &staff = staves[i];
            if (staff.left && staff.right) {
                const double width = staff.right->x - staff.left->x;
                if (width > .4 * image_size.width)
                    normalized.push_back(raw[i] / (width * width));
            }
            if (i == 0)
                continue;
            const double distance = center[i] - center[i - 1];
            if (!(distance > pitch[i]))
                return std::nullopt;
            intervals.push_back(distance);
            relative.push_back(2. * distance / (pitch[i] + pitch[i - 1]));
        }
        const auto [lo, hi] = std::minmax_element(relative.begin(), relative.end());
        if (normalized.size() < .75 * n || spread(normalized) > .035 || spread(intervals) < .025 ||
            spread(intervals) > .10 || spread(relative) > .015 || *hi / *lo > 1.04)
            return std::nullopt;
    }
    const bool subtle = !oblique && before < source + .02;
    if (subtle && (n < 9 || source > .012 || before < source + .016))
        return std::nullopt;
    const double normal = detail::upperMedianOrZero(raw);
    Eigen::MatrixXd rows(n, 3);
    Eigen::VectorXd values(n);
    for (int i = 0; i < n; ++i) {
        if (!oblique && std::abs(std::log(raw[i] / normal)) > .045)
            return std::nullopt;
        const double t = (center[i] - mid) / half;
        rows.row(i) << 1., t, t * t;
        if (oblique) {
            const int left = std::max(0, i - 1), right = std::min(n - 1, i + 1);
            values[i] = std::log((center[right] - center[left]) / (right - left));
        } else
            values[i] = std::log(pitch[i]);
    }
    values.array() -= values.mean();
    Eigen::VectorXd fit;
    double best = (subtle ? .10 : .36) * values.squaredNorm();
    for (int count : {3, 4}) {
        if (count == 4) {
            if (n < 10)
                break;
            rows.conservativeResize(n, count);
            rows.col(3) = rows.col(1).cwiseProduct(rows.col(2));
        }
        const Eigen::MatrixXd gram = rows.transpose() * rows;
        if (gram.determinant() < 1e-5)
            break;
        const Eigen::MatrixXd solver = gram.ldlt().solve(rows.transpose());
        const Eigen::VectorXd trial = solver * values;
        double error = 0.;
        for (int i = 0; i < n; ++i) {
            const double remaining = 1. - rows.row(i).dot(solver.col(i));
            if (remaining < .025) {
                error = INFINITY;
                break;
            }
            error += std::pow((values[i] - rows.row(i).dot(trial)) / remaining, 2);
        }
        if (error < best) {
            best = .7 * error;
            fit = trial;
        }
    }
    if (fit.size() == 0)
        return std::nullopt;
    PitchField field{base.music_bounds, mid, half};
    field.integrate(strength * fit);
    if (oblique)
        field.measureEdges(base, staves, center, strength);
    auto candidate = composeAlignment(base, field);
    double strain;
    if (!isSafeCorrection(base, candidate, field, image_size, strain) || strain > .074)
        return std::nullopt;
    const auto original = observedSpreads(base, lines, base.pixel_scale);
    const auto adjusted = observedSpreads(candidate, lines, base.pixel_scale);
    if (original.size() != lines.size() || adjusted.size() != lines.size() ||
        rootMeanSquare(adjusted) > 1.03 * rootMeanSquare(original) + .025)
        return std::nullopt;
    std::vector<double> inner;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (adjusted[i] > original[i] + .16)
            return std::nullopt;
        if (i % 5 != 1 && i % 5 != 3)
            continue;
        std::vector<double> levels;
        for (const auto &p : candidate.inverse(lines[i].points))
            levels.push_back(p.y);
        const auto y = detail::upperMedianOrZero(levels);
        if (i % 5 == 1)
            inner.push_back(y);
        else
            inner.back() = y - inner.back();
    }
    const double after = spread(inner);
    if (!(after < .7 * before))
        return std::nullopt;
    storeGridDiagnostics(candidate);
    candidate.diagnostics["staff_pitch"] = {
        {"source_spread", source}, {"before", before}, {"after", after},
        {"strain", strain},        {"rows", n},        {"degree", fit.size() - 1},
        {"strength", strength}};
    if (oblique)
        candidate.diagnostics["staff_pitch"]["regular_spacing"] = true;
    if (field.shrink)
        candidate.diagnostics["staff_pitch"]["horizontal_correction"] =
            field.width > 0. ? field.shrink : -field.shrink;
    return candidate;
}

std::optional<PageModel> refineStaffAlignment(const PageModel &base,
                                              const std::vector<StaffTrace> &staves,
                                              cv::Size image_size) {
    if (staves.size() < 5 || !base.height_bounds)
        return std::nullopt;
    const auto &b = base.music_bounds;
    const double width = b[2] - b[0], height = b[3] - b[1];
    if (width < .1 || height < .25)
        return std::nullopt;
    StaffField field{b, {}};
    std::vector<Line> lines;
    std::vector<double> pitches;
    for (const auto &staff : staves) {
        if (staff.x.size() < 28 || staff.x.size() != staff.y.size())
            continue;
        std::vector<Points> columns(staff.x.size());
        std::array<double, 5> level{};
        bool complete = true;
        for (int k = 0; k < 5; ++k) {
            Points points;
            std::vector<std::size_t> positions;
            for (std::size_t i = 0; i < staff.x.size(); ++i)
                if (std::isfinite(staff.y[i][k])) {
                    points.emplace_back(staff.x[i], staff.y[i][k]);
                    positions.push_back(i);
                }
            if (points.size() < 16) {
                complete = false;
                break;
            }
            const auto flat = base.inverse(points);
            std::vector<double> ys;
            for (const auto p : flat)
                if (isFinite(p))
                    ys.push_back(p.y);
            if (ys.size() != points.size()) {
                complete = false;
                break;
            }
            level[k] = detail::upperMedianOrZero(ys);
            lines.push_back({points, 1});
            if (k != 2)
                for (std::size_t i = 0; i < flat.size(); ++i)
                    if (!heldOut(i, flat.size()))
                        columns[positions[i]].push_back({flat[i].x, flat[i].y - level[k]});
        }
        const double pitch = .25 * (level[4] - level[0]);
        if (!complete || !(pitch > 0.) ||
            (!field.rows.empty() && level[2] < field.rows.back().y + 3. * pitch))
            return std::nullopt;
        StaffField::Row row{level[2], {}};
        for (const auto &column : columns) {
            if (column.size() < 2)
                continue;
            std::vector<double> shifts;
            for (const auto p : column)
                shifts.push_back(p.y);
            const double shift = detail::upperMedianOrZero(shifts);
            int count = 0;
            for (const auto y : shifts)
                count += std::abs(y - shift) < .13 * pitch;
            if (count >= 2 && count + 1 >= static_cast<int>(shifts.size()) &&
                std::abs(shift) < .7 * pitch)
                row.samples.push_back({column.front().x, shift});
        }
        std::sort(row.samples.begin(), row.samples.end(),
                  [](const auto &a, const auto &b) { return a.x < b.x; });
        if (row.samples.size() < 12)
            return std::nullopt;
        field.rows.push_back(std::move(row));
        pitches.push_back(pitch * base.pixel_scale);
    }
    if (field.rows.size() < 5 || field.rows.size() < .85 * staves.size())
        return std::nullopt;
    const auto before = observedSpreads(base, lines, base.pixel_scale);
    const double pitch = detail::upperMedianOrZero(pitches);
    if (before.empty() || detail::upperMedianOrZero(before) < std::max(1.1, .055 * pitch))
        return std::nullopt;
    const auto held = heldOutLineErrors(base, lines, base.pixel_scale);
    if (held.empty())
        return std::nullopt;
    for (double amount : {.94, .91, .72, .45}) {
        field.strength = amount;
        double strain;
        auto candidate = composeAlignment(base, field);
        if (!isSafeCorrection(base, candidate, field, image_size, strain) || strain > .075)
            continue;
        const auto after = observedSpreads(candidate, lines, base.pixel_scale);
        const auto check = heldOutLineErrors(candidate, lines, base.pixel_scale);
        if (after.size() != before.size() || check.size() != held.size())
            continue;
        double worst = 0., center = 0., gain = 0.;
        for (std::size_t i = 0; i < after.size(); ++i) {
            worst = std::max(worst, after[i] - before[i]);
            if (i % 5 == 2) {
                center = std::max(center, after[i] - before[i]);
                gain += before[i] - after[i];
            }
        }
        if (amount == .94 && worst > .4) {
            for (std::size_t i = 0; i < after.size(); ++i)
                if (i % 5 != 2 && after[i] - before[i] > .4)
                    field.rows[i / 5].samples.clear();
            continue;
        }
        if (worst > .4 || center > .25 || gain < field.rows.size() * .25 ||
            rootMeanSquare(check) > .89 * rootMeanSquare(held) ||
            rootMeanSquare(after) > .84 * rootMeanSquare(before))
            continue;
        storeGridDiagnostics(candidate);
        candidate.diagnostics["staff_alignment"] = {{"strength", amount},
                                                    {"strain", strain},
                                                    {"rows", field.rows.size()},
                                                    {"held_before_px", rootMeanSquare(held)},
                                                    {"held_after_px", rootMeanSquare(check)},
                                                    {"worst_increase_px", worst},
                                                    {"center_increase_px", center}};
        return candidate;
    }
    return std::nullopt;
}

std::optional<PageModel> refineStaffProfiles(const PageModel &base,
                                             const std::vector<StaffTrace> &staves,
                                             const cv::Mat &gray) {
    if (gray.empty() || gray.type() != CV_8UC1 || !base.height_bounds || staves.size() < 6 ||
        staves.size() > 32)
        return std::nullopt;
    const auto before = staffCornerErrors(base, staves, gray);
    const bool corner = *std::max_element(before.begin(), before.end()) >= 3.25;
    const auto &b = base.music_bounds;
    const double width = b[2] - b[0];
    if (!(width > 0. && b[3] > b[1]))
        return std::nullopt;
    ProfileField field{b, {}};
    std::vector<std::pair<double, double>> centers;
    std::vector<Line> lines;
    std::vector<Points> checks;
    unsigned bent = 0;
    double peak = 0.;
    for (std::size_t i = 0; i < staves.size(); ++i) {
        const auto &staff = staves[i];
        const auto count = lines.size();
        const auto level = staffLevels(base, staff, &lines);
        if (!level) {
            lines.resize(count);
            if (i == 0 || i + 1 >= staves.size())
                return std::nullopt;
            const auto part = staffLevels(base, staff, &lines, true);
            if (!part)
                return std::nullopt;
            const auto matches = [&](const StaffTrace &other) {
                const auto mate = staffLevels(base, other);
                if (!mate ||
                    !(other.x.back() < staff.x.front() || staff.x.back() < other.x.front()))
                    return false;
                const double pitch = ((*mate)[4] - (*mate)[0]) / 4.;
                for (int k = 0; k < 5; ++k)
                    if (std::abs((*part)[k] - (*mate)[k]) > .35 * pitch)
                        return false;
                return true;
            };
            if (matches(staves[i - 1]) == matches(staves[i + 1]))
                return std::nullopt;
            continue;
        }
        const double y = (*level)[2], pitch = ((*level)[4] - (*level)[0]) * .25;
        if (pitch * base.pixel_scale < 8. ||
            (!centers.empty() && y < centers.back().first + 5. * pitch))
            return std::nullopt;
        centers.emplace_back(y, pitch);
    }
    if (centers.size() < 6)
        return std::nullopt;
    const auto observed = heldOutLineErrors(base, lines, base.pixel_scale);
    const double initial_rms = rootMeanSquare(observed);
    if (!std::isfinite(initial_rms) || (!corner && initial_rms < .55))
        return std::nullopt;
    struct ProfileRowResult {
        bool valid = false;
        Eigen::VectorXd fit;
        Points test;
    };
    std::vector<ProfileRowResult> row_results(centers.size());
    detail::parallelTasks(static_cast<int>(centers.size()), [&](int idx) {
        const auto [y, pitch] = centers[idx];
        auto track = traceStaffProfile(base, gray, y, pitch);
        if (track.size() < 480)
            return;
        auto fit = fitProfile(track, pitch);
        const double center = fit.segment(17, 31).cwiseAbs().maxCoeff();
        if (center > .52 * pitch) {
            track = traceStaffProfile(base, gray, y, pitch, true);
            if (track.size() < 480)
                return;
            fit = fitProfile(track, pitch);
            if (fit.segment(17, 31).cwiseAbs().maxCoeff() > std::min(.8 * pitch, .82 * center))
                return;
        }
        if (!fit.allFinite() || fit.cwiseAbs().maxCoeff() > 5. * pitch)
            return;
        Points test;
        for (const auto p : track)
            if (ProfileField::held(p.x))
                test.emplace_back(b[0] + width * p.x, y + p.y);
        if (test.size() < 104)
            return;
        row_results[idx] = {true, std::move(fit), std::move(test)};
    });
    for (std::size_t idx = 0; idx < centers.size(); ++idx) {
        if (!row_results[idx].valid)
            return std::nullopt;
        const auto [y, pitch] = centers[idx];
        auto &fit = row_results[idx].fit;
        const double largest = fit.cwiseAbs().maxCoeff();
        bent += largest > .5 * pitch;
        peak = std::max(peak, largest / pitch);
        if (!field.rows.empty()) {
            const auto &prev = field.rows.back();
            if ((prev.offset - fit).cwiseAbs().maxCoeff() > .2 * (y - prev.y))
                return std::nullopt;
        }
        checks.push_back(std::move(row_results[idx].test));
        field.rows.push_back({y, std::move(fit)});
    }
    const bool severe = peak > 2. && bent >= 5;
    field.steep = severe;
    if (peak < .13 || (peak > 1.5 && !severe) || (severe && initial_rms < 2.))
        return std::nullopt;
    const auto checked = [&](ProfileField &fit, bool anchored) -> std::optional<PageModel> {
        for (double strength : {1., .94, .86, .72}) {
            fit.strength = strength;
            double strain;
            auto candidate = composeAlignment(base, fit);
            if (!isSafeCorrection(base, candidate, fit, gray.size(), strain) ||
                strain > (severe ? .34 : .125))
                continue;
            const auto after = staffCornerErrors(candidate, staves, gray);
            bool supported = true;
            for (std::size_t i = 0; i < before.size(); ++i) {
                if (before[i] < 0.)
                    continue;
                if (after[i] < 0. || after[i] > before[i] + .45 ||
                    (before[i] > 3.2 && after[i] > before[i] * .68))
                    supported = false;
            }
            if (!supported)
                continue;
            std::vector<double> old, residual;
            for (std::size_t j = 0; j < checks.size(); ++j) {
                const auto &points = checks[j];
                const auto updated = candidate.inverse(base.forward(points));
                const double y = fit.rows[j].y;
                std::array<std::vector<double>, 3> first, last;
                for (std::size_t i = 0; i < points.size(); ++i) {
                    if (!isFinite(updated[i]))
                        return std::nullopt;
                    const double x = (points[i].x - b[0]) / width;
                    const int k = x < .12 ? 0 : x > .88 ? 2 : 1;
                    first[k].push_back(std::abs(points[i].y - y) * base.pixel_scale);
                    last[k].push_back(std::abs(updated[i].y - y) * base.pixel_scale);
                }
                for (int k = 0; k < 3; ++k) {
                    if (first[k].size() < 6)
                        continue;
                    const double initial = detail::finiteInterpolatedQuantile(first[k], .85);
                    const double final = detail::finiteInterpolatedQuantile(last[k], .85);
                    if (final > initial + .48)
                        supported = false;
                    old.push_back(initial);
                    residual.push_back(final);
                }
            }
            const auto check = heldOutLineErrors(candidate, lines, base.pixel_scale);
            if (!supported || old.empty() || check.size() != observed.size())
                continue;
            const double held_before = rootMeanSquare(old), held_after = rootMeanSquare(residual);
            const double line_after = rootMeanSquare(check);
            const bool verified = anchored && held_before > 1.8 && held_after < .4 * held_before;
            if (held_after > (anchored ? .48 : .64) * held_before ||
                line_after > (verified ? .975 : .89) * initial_rms)
                continue;
            storeGridDiagnostics(candidate);
            candidate.diagnostics["staff_profiles"] = {
                {"strength", strength},          {"strain", strain},
                {"before_px", before},           {"after_px", after},
                {"held_before_px", held_before}, {"held_after_px", held_after},
                {"line_before_px", initial_rms}, {"line_after_px", line_after}};
            if (anchored)
                candidate.diagnostics["staff_profiles"]["fixed_ends"] = true;
            return candidate;
        }
        return std::nullopt;
    };
    if (auto corrected = checked(field, false))
        return corrected;
    if (severe || peak < .18)
        return std::nullopt;
    for (const auto &span : {std::pair{3, 9}, std::pair{16, 32}}) {
        ProfileField anchored = field;
        if (!anchored.holdCorners(before, span.first, span.second))
            break;
        if (auto corrected = checked(anchored, true))
            return corrected;
    }
    return std::nullopt;
}

std::optional<PageModel> refineStaffCorners(const PageModel &base,
                                            const std::vector<StaffTrace> &staves,
                                            cv::Size image_size) {
    if (staves.size() < 4 || !base.height_bounds)
        return std::nullopt;
    CornerField field{base.music_bounds, {}};
    const auto &b = field.bounds;
    const double width = b[2] - b[0], height = b[3] - b[1];
    if (width < .1 || height < .25)
        return std::nullopt;
    std::vector<Line> checks;
    for (auto index : {std::size_t{0}, staves.size() - 1}) {
        const auto &staff = staves[index];
        if (staff.x.size() < 24)
            continue;
        std::array<Points, 5> lines;
        std::array<double, 5> level;
        bool complete = true;
        for (int k = 0; k < 5; ++k) {
            Points measured;
            for (std::size_t i = 0; i < staff.x.size(); ++i)
                if (std::isfinite(staff.y[i][k]))
                    measured.emplace_back(staff.x[i], staff.y[i][k]);
            lines[k] = base.inverse(measured);
            std::vector<double> middle;
            for (const auto &p : lines[k])
                if (isFinite(p) && p.x > b[0] + .2 * width && p.x < b[2] - .2 * width)
                    middle.push_back(p.y);
            complete &= middle.size() >= 10;
            level[k] = detail::upperMedianOrZero(middle);
            if (k == 2)
                checks.push_back({std::move(measured), 1});
        }
        const double pitch = (level[4] - level[0]) * .25;
        if (!complete || !(pitch > 0.))
            continue;
        for (bool right : {false, true}) {
            const double direction = right ? 1. : -1.;
            const double end = right ? b[2] : b[0];
            const double depth = .039 * width;
            std::vector<double> amplitudes;
            double held = 0.;
            for (int k = 0; k < 5; ++k) {
                double xx = 0., xy = 0.;
                int samples = 0;
                for (const auto &p : lines[k]) {
                    const double t = 1. + direction * (p.x - end) / depth;
                    const double error = p.y - level[k];
                    if (!isFinite(p) || t < .25 || t > 1.15 || std::abs(error) > .6 * pitch)
                        continue;
                    ++samples;
                    xx += t * t * t * t;
                    xy += t * t * error;
                }
                if (samples < 3 || xx < .65)
                    continue;
                if (k == 2)
                    held = xy / xx;
                else
                    amplitudes.push_back(xy / xx);
            }
            if (amplitudes.size() < 3)
                continue;
            const double amp = detail::upperMedianOrZero(amplitudes);
            if (std::abs(amp) * base.pixel_scale < 2. || std::abs(amp) > .45 * pitch ||
                std::abs(held - amp) > .35 * std::abs(amp))
                continue;
            int agree = 0;
            for (double a : amplitudes)
                agree += std::abs(a - amp) <= .45 * std::abs(amp);
            if (agree >= 3)
                field.ends.push_back({end, level[2], direction * depth, .077 * height, amp});
        }
    }
    if (field.ends.empty())
        return std::nullopt;
    double strain;
    auto candidate = composeAlignment(base, field);
    if (!isSafeCorrection(base, candidate, field, image_size, strain) || strain > .06)
        return std::nullopt;
    const auto before = observedSpreads(base, checks, base.pixel_scale);
    const auto after = observedSpreads(candidate, checks, base.pixel_scale);
    if (before.empty() || before.size() != after.size())
        return std::nullopt;
    for (std::size_t i = 0; i < before.size(); ++i)
        if (after[i] > before[i] + .15)
            return std::nullopt;
    storeGridDiagnostics(candidate);
    candidate.diagnostics["corner_alignment"] = {{"corners", field.ends.size()},
                                                 {"strain", strain},
                                                 {"center_before_px", before},
                                                 {"center_after_px", after}};
    return candidate;
}
} // namespace dewarper
