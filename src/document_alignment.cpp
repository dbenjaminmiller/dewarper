#include "dewarper/document_alignment.hpp"
#include "alignment_fields.hpp"
#include "document_observations.hpp"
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
using detail::composeAlignment;
using detail::CornerField;
using detail::FrameField;
using detail::heldOut;
using detail::heldOutLineErrors;
using detail::isFinite;
using detail::isSafeCorrection;
using detail::Json;
using detail::Line;
using detail::MixedField;
using detail::observedSpreads;
using detail::OrnamentField;
using detail::Points;
using detail::rootMeanSquare;
using detail::RowSlopes;
using detail::staffLevels;
using detail::staffOffset;
using detail::storeGridDiagnostics;
} // namespace

namespace detail {
bool isFinite(cv::Point2d point) { return std::isfinite(point.x) && std::isfinite(point.y); }

bool heldOut(std::size_t index, std::size_t count) {
    return count < 8 ? index == 1 || index + 2 == count : index % 4 == 2;
}
} // namespace detail

namespace {
struct Field {
    std::array<double, 4> bounds;
    int degree_x = 2, degree_y = 2;
    Eigen::VectorXd x, y;
    Eigen::VectorXd basis(cv::Point2d p) const {
        double u = 2 * (p.x - bounds[0]) / (bounds[2] - bounds[0]) - 1;
        double v = 2 * (p.y - bounds[1]) / (bounds[3] - bounds[1]) - 1;
        u = std::clamp(u, -1., 1.);
        v = std::clamp(v, -1., 1.);
        Eigen::VectorXd terms((degree_x + 1) * (degree_y + 1));
        int term = 0;
        double vp = 1.;
        for (int j = 0; j <= degree_y; ++j, vp *= v) {
            double up = 1.;
            for (int i = 0; i <= degree_x; ++i, up *= u)
                terms[term++] = up * vp;
        }
        return terms;
    }
    cv::Point2d shift(cv::Point2d p, double scale) const {
        const auto terms = basis(p);
        return {terms.dot(x) / scale, terms.dot(y) / scale};
    }
};
} // namespace

namespace detail {
cv::Point2d surfaceToFlat(const PageModel &model, cv::Point2d p) {
    const double cos_tilt = std::cos(model.axis_tilt), sin_tilt = std::sin(model.axis_tilt),
                 arc_length = model.arc(p.x);
    return {arc_length * cos_tilt - p.y * sin_tilt, arc_length * sin_tilt + p.y * cos_tilt};
}
cv::Point2d flatToSurface(const PageModel &model, cv::Point2d p) {
    const double cos_tilt = std::cos(model.axis_tilt), sin_tilt = std::sin(model.axis_tilt);
    return {model.unarc(p.x * cos_tilt + p.y * sin_tilt), -p.x * sin_tilt + p.y * cos_tilt};
}

static void evaluateLineMetrics(const PageModel &model, const std::vector<Line> &lines,
                                double scale, std::vector<double> *errors_out,
                                std::vector<double> *spreads_out) {
    if (errors_out)
        errors_out->clear();
    if (spreads_out)
        spreads_out->clear();
    const bool all_needed = spreads_out != nullptr;
    Points batched;
    std::vector<std::size_t> offsets;
    offsets.reserve(lines.size() + 1);
    offsets.push_back(0);
    for (const auto &line : lines) {
        if (all_needed)
            batched.insert(batched.end(), line.points.begin(), line.points.end());
        else
            for (std::size_t i = 0; i < line.points.size(); ++i)
                if (heldOut(i, line.points.size()))
                    batched.push_back(line.points[i]);
        offsets.push_back(batched.size());
    }
    const auto flat = model.inverse(batched);
    if (errors_out)
        errors_out->reserve(lines.size());
    if (spreads_out)
        spreads_out->reserve(lines.size());
    std::vector<double> held_values, all_values;
    for (std::size_t l = 0; l < lines.size(); ++l) {
        const auto &line = lines[l];
        const std::size_t begin = offsets[l], end = offsets[l + 1];
        const std::size_t n = end - begin;
        if (all_needed) {
            all_values.clear();
            all_values.reserve(n);
            if (errors_out)
                held_values.clear();
            for (std::size_t i = 0; i < n; ++i) {
                const auto p = flat[begin + i];
                if (!isFinite(p)) {
                    if (errors_out)
                        errors_out->clear();
                    if (spreads_out)
                        spreads_out->clear();
                    return;
                }
                const double coord = (line.axis ? p.y : p.x) * scale;
                all_values.push_back(coord);
                if (errors_out && heldOut(i, n))
                    held_values.push_back(coord);
            }
            if (errors_out) {
                const double center = detail::upperMedianOrZero(held_values);
                double sum = 0.;
                for (double value : held_values) {
                    const double error = value - center;
                    sum += 2 * 2.25 * (std::hypot(1., error / 1.5) - 1.);
                }
                errors_out->push_back(
                    std::sqrt(sum / std::max<std::size_t>(1, held_values.size())));
            }
            const double center = detail::upperMedianOrZero(all_values);
            for (double &value : all_values)
                value = std::abs(value - center);
            std::sort(all_values.begin(), all_values.end());
            const double index = .90 * (all_values.size() - 1);
            const auto lower = static_cast<std::size_t>(index);
            spreads_out->push_back(
                all_values[lower] +
                (index - lower) *
                    (all_values[std::min(lower + 1, all_values.size() - 1)] - all_values[lower]));
        } else {
            held_values.clear();
            held_values.reserve(n);
            for (std::size_t i = begin; i < end; ++i) {
                const auto p = flat[i];
                if (!isFinite(p)) {
                    errors_out->clear();
                    return;
                }
                held_values.push_back((line.axis ? p.y : p.x) * scale);
            }
            const double center = detail::upperMedianOrZero(held_values);
            double sum = 0.;
            for (double value : held_values) {
                const double error = value - center;
                sum += 2 * 2.25 * (std::hypot(1., error / 1.5) - 1.);
            }
            errors_out->push_back(std::sqrt(sum / std::max<std::size_t>(1, held_values.size())));
        }
    }
}

std::vector<double> heldOutLineErrors(const PageModel &model, const std::vector<Line> &lines,
                                      double scale) {
    std::vector<double> errors;
    evaluateLineMetrics(model, lines, scale, &errors, nullptr);
    return errors;
}
double rootMeanSquare(const std::vector<double> &values) {
    if (values.empty())
        return INFINITY;
    double sum = 0.;
    for (double value : values)
        sum += value * value;
    return std::sqrt(sum / values.size());
}
std::vector<double> observedSpreads(const PageModel &model, const std::vector<Line> &lines,
                                    double scale) {
    std::vector<double> result;
    evaluateLineMetrics(model, lines, scale, nullptr, &result);
    return result;
}
} // namespace detail

namespace {
struct DisplacementObservations {
    std::vector<Eigen::VectorXd> rows;
    std::vector<double> values, weights;
};

DisplacementObservations prepareDisplacement(const std::vector<Line> &lines,
                                             const std::vector<Points> &flat_lines,
                                             const Field &field, int axis, double scale) {
    const int dimension = (field.degree_x + 1) * (field.degree_y + 1);
    DisplacementObservations prepared;
    auto &rows = prepared.rows;
    auto &values = prepared.values;
    auto &weights = prepared.weights;
    for (std::size_t line = 0; line < lines.size(); ++line) {
        if (lines[line].axis != axis)
            continue;
        const auto &flat_points = flat_lines[line];
        std::vector<Eigen::VectorXd> line_rows;
        std::vector<double> line_values;
        for (std::size_t i = 0; i < flat_points.size(); ++i)
            if (!heldOut(i, flat_points.size()))
                line_values.push_back((axis ? flat_points[i].y : flat_points[i].x) * scale);
        const double center =
            std::accumulate(line_values.begin(), line_values.end(), 0.) / line_values.size();
        auto mean = Eigen::VectorXd::Zero(dimension).eval();
        for (std::size_t i = 0; i < flat_points.size(); ++i)
            if (!heldOut(i, flat_points.size())) {
                auto p = flat_points[i];
                (axis ? p.y : p.x) = center / scale;
                line_rows.push_back(field.basis(p));
                mean += line_rows.back();
            }
        mean /= line_rows.size();
        for (std::size_t i = 0; i < line_rows.size(); ++i) {
            rows.push_back(line_rows[i] - mean);
            values.push_back(line_values[i] - center);
            const double support = axis == 0 ? std::min(1., lines[line].points.size() / 12.) : 1.;
            weights.push_back(support / line_rows.size());
        }
    }
    return prepared;
}

std::vector<Eigen::VectorXd> gaugeBasis(const Field &field) {
    std::vector<Eigen::VectorXd> basis;
    basis.reserve(25 * 25);
    for (int j = 0; j <= 24; ++j)
        for (int i = 0; i <= 24; ++i) {
            const cv::Point2d p{field.bounds[0] + (field.bounds[2] - field.bounds[0]) * i / 24.,
                                field.bounds[1] + (field.bounds[3] - field.bounds[1]) * j / 24.};
            basis.push_back(field.basis(p));
        }
    return basis;
}

Eigen::VectorXd fitDisplacement(const DisplacementObservations &prepared, const Field &field,
                                const std::vector<Eigen::VectorXd> &gauge_basis,
                                double regularization) {
    const int dimension = (field.degree_x + 1) * (field.degree_y + 1);
    const auto &rows = prepared.rows;
    const auto &values = prepared.values;
    const auto &weights = prepared.weights;
    Eigen::VectorXd result = Eigen::VectorXd::Zero(dimension);
    if (rows.empty())
        return result;
    std::vector<double> robust_weights(rows.size(), 1.);
    for (int iteration = 0; iteration < 6; ++iteration) {
        Eigen::MatrixXd normal = Eigen::MatrixXd::Zero(dimension, dimension);
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(dimension);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const double weight = weights[i] * robust_weights[i];
            normal.noalias() += weight * rows[i] * rows[i].transpose();
            rhs.noalias() += weight * rows[i] * values[i];
        }
        int term = 0;
        for (int j = 0; j <= field.degree_y; ++j)
            for (int i = 0; i <= field.degree_x; ++i) {
                const int order = i + j;
                normal(term, term) += regularization * std::pow(std::max(1, order), 4) + 1e-8;
                ++term;
            }
        result = normal.ldlt().solve(rhs);
        if (!result.allFinite())
            return Eigen::VectorXd::Zero(dimension);
        for (std::size_t i = 0; i < rows.size(); ++i)
            robust_weights[i] =
                std::min(1., 2. / std::max(.01, std::abs(rows[i].dot(result) - values[i])));
    }
    double minimum = INFINITY, maximum = -INFINITY;
    for (const auto &basis : gauge_basis) {
        const double value = basis.dot(result);
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
    }
    result[0] -= (minimum + maximum) * .5;
    return result;
}
} // namespace

namespace detail {
double sampleLuminance(const cv::Mat &gray, cv::Point2d p) {
    const int x = static_cast<int>(p.x), y = static_cast<int>(p.y);
    const double dx = p.x - x, dy = p.y - y;
    const auto *top = gray.ptr<uchar>(y), *bottom = gray.ptr<uchar>(y + 1);
    return (1. - dy) * ((1. - dx) * top[x] + dx * top[x + 1]) +
           dy * ((1. - dx) * bottom[x] + dx * bottom[x + 1]);
}
} // namespace detail

namespace {
struct RuleBand {
    double center, pitch, strength;
    int count;
};

std::vector<RuleBand> ruledBands(const cv::Mat &profiles) {
    cv::Mat levels, low;
    cv::reduce(profiles.colRange(profiles.cols / 8, profiles.cols * 7 / 8), levels, 1,
               cv::REDUCE_AVG, CV_32F);
    cv::GaussianBlur(levels, low, {1, 27}, 4.);
    low -= levels;
    const auto peak = [&](int y) { return low.at<float>(y, 0); };
    std::vector<int> peaks;
    for (int j = 1; j + 1 < low.rows; ++j)
        if (peak(j) > 24. && peak(j) >= peak(j - 1) && peak(j) > peak(j + 1))
            peaks.push_back(j);
    std::vector<RuleBand> candidates, result;
    for (int start : peaks)
        for (auto it = std::lower_bound(peaks.begin(), peaks.end(), start + 7);
             it != peaks.end() && *it <= start + 42; ++it) {
            double pitch = *it - start, sum = start + *it;
            std::vector<double> contrast{peak(start), peak(*it)};
            for (int k = 2; k < 5; ++k) {
                const double target = start + k * pitch;
                int best = -1;
                for (auto p = std::lower_bound(peaks.begin(), peaks.end(), target - .18 * pitch);
                     p != peaks.end() && *p <= target + .18 * pitch; ++p)
                    if (best < 0 || peak(*p) > peak(best))
                        best = *p;
                if (best < 0)
                    break;
                pitch = (best - start) / static_cast<double>(k);
                sum += best;
                contrast.push_back(peak(best));
            }
            const double strength = detail::sortedInterpolatedQuantileOrZero(contrast, .3);
            const int count = static_cast<int>(contrast.size());
            if (count >= 4 && strength >= 30.)
                candidates.push_back({sum / count, pitch, strength, count});
        }
    std::sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
        return a.count != b.count ? a.count > b.count : a.strength > b.strength;
    });
    for (const auto &band : candidates) {
        if (std::none_of(result.begin(), result.end(), [&](const auto &other) {
                return std::abs(band.center - other.center) < 1.95 * (band.pitch + other.pitch);
            }))
            result.push_back(band);
        if (result.size() > 32)
            return {};
    }
    return result;
}

cv::Mat ruledProfiles(const PageModel &model, const cv::Mat &gray,
                      const std::array<double, 4> &bounds, double scale) {
    const auto [x0, y0, x1, y1] = bounds;
    constexpr int cols = 112, samples = 8;
    const int h = static_cast<int>(std::ceil((y1 - y0) * scale));
    const int lines = (h + 11) / 12;
    cv::Mat map(lines, cols, CV_32FC2);
    for (int j = 0; j < lines; ++j) {
        Points points;
        for (int i = 0; i < cols; ++i)
            points.emplace_back(x0 + (x1 - x0) * (i + .5) / cols,
                                y0 + ((j + .5) * 12. - .5) / scale);
        const auto xy = model.forward(points);
        for (int i = 0; i < cols; ++i) {
            if (!isFinite(xy[i]))
                return {};
            map.at<cv::Vec2f>(j, i) = {static_cast<float>(xy[i].x), static_cast<float>(xy[i].y)};
        }
    }
    cv::Mat grid, strip, profiles;
    cv::resize(map, grid, {cols * samples, lines * 12});
    cv::remap(gray, strip, grid.rowRange(0, h), {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT,
              cv::Scalar(255));
    cv::resize(strip, profiles, {cols, h}, 0., 0., cv::INTER_AREA);
    profiles.convertTo(profiles, CV_32F);
    return profiles;
}

bool fitRuleBand(const cv::Mat &profiles, const RuleBand &band, const PageModel &base, double scale,
                 MixedField &field, std::vector<Line> &checks) {
    const double x0 = field.bounds[0], y0 = field.bounds[1], x1 = field.bounds[2];
    const int w = profiles.cols, n = band.count, mid = n / 2;
    const double p = band.pitch;
    const auto xAt = [&](int i) { return x0 + (x1 - x0) * (i + .5) / w; };
    cv::Mat high;
    cv::GaussianBlur(profiles, high, {1, 47}, .26 * p);
    high -= profiles;
    std::vector<std::vector<double>> offsets(n, std::vector<double>(w, NAN));
    const auto median = [](const auto &v) { return detail::finiteInterpolatedQuantile(v, .5); };
    for (int k = 0; k < n; ++k) {
        const double y = band.center + (k - .5 * (n - 1)) * p;
        const int a = cvRound(y - .41 * p), b = cvRound(y + .41 * p);
        if (a < 1 || b + 1 >= profiles.rows)
            return false;
        for (int i = 1; i + 1 < w; ++i) {
            const auto value = [&](int j) { return high.at<float>(j, i); };
            int j = a;
            for (int q = a + 1; q <= b; ++q)
                if (value(q) > value(j))
                    j = q;
            const double l = value(j - 1), c = value(j), r = value(j + 1);
            if (c >= 20. && c >= l && c >= r)
                offsets[k][i] = j + .5 * (r - l) / std::max(.01, 2. * c - l - r);
        }
    }
    std::vector<double> levels;
    for (const auto &samples : offsets)
        levels.push_back(median(samples));
    std::vector<int> good;
    std::vector<double> error(w, NAN);
    for (int i = 0; i < w; ++i) {
        std::vector<double> differences;
        for (int k = 0; k < n; ++k)
            if (k != mid && std::isfinite(offsets[k][i]))
                differences.push_back(offsets[k][i] - levels[k]);
        const double e = median(differences);
        if (std::count_if(differences.begin(), differences.end(),
                          [=](double v) { return std::abs(v - e) < .09 * p; }) >= 3) {
            good.push_back(i);
            error[i] = e;
        }
    }
    if (good.size() < .46 * w || good.back() - good.front() < .57 * w)
        return false;
    MixedField::Row row{y0 + band.center / scale, p / scale, xAt(good.front()), xAt(good.back()),
                        Eigen::Vector4d::Zero()};
    const auto basis = [&](int i) {
        const double t = 2. * (xAt(i) - row.left) / (row.right - row.left) - 1.;
        return Eigen::Vector4d(1., t, t * t, t * t * t);
    };
    for (int it = 0; it < 4; ++it) {
        Eigen::Matrix4d normal = Eigen::Matrix4d::Zero();
        Eigen::Vector4d rhs = Eigen::Vector4d::Zero();
        int count = 0;
        for (int i : good) {
            if (i % 2)
                continue;
            const auto f = basis(i);
            const double residual = error[i] - f.dot(row.coefficients);
            const double weight = it ? 1. / std::max(1., residual * residual / .49) : 1.;
            normal += weight * (f * f.transpose());
            rhs += weight * error[i] * f;
            ++count;
        }
        if (count < 18)
            return false;
        row.coefficients = normal.ldlt().solve(rhs);
    }
    std::vector<double> predicted;
    for (int i : good)
        predicted.push_back(basis(i).dot(row.coefficients));
    row.coefficients[0] -= median(predicted);
    row.coefficients *= .94 / scale;
    if (!row.coefficients.allFinite())
        return false;
    std::vector<Line> held;
    std::vector<double> before, after;
    const auto spread = [&](std::vector<double> values) {
        const double center = median(values);
        for (auto &v : values)
            v = std::abs(v - center);
        return detail::selectedInterpolatedQuantileOrZero(values, .9);
    };
    for (int k = 0; k < n; ++k) {
        std::vector<double> a, b;
        Points points;
        for (int i : good) {
            if ((k != mid && i % 2 == 0) || !std::isfinite(offsets[k][i]))
                continue;
            const double shift = row.value(xAt(i)) * scale;
            if (std::abs(shift) > .53 * p)
                return false;
            points.emplace_back(xAt(i), y0 + offsets[k][i] / scale);
            a.push_back(offsets[k][i]);
            b.push_back(offsets[k][i] - shift);
        }
        if (a.size() < 14)
            return false;
        before.push_back(spread(a));
        after.push_back(spread(b));
        if (after.back() > before.back() + .09)
            return false;
        held.push_back({base.forward(points), 1});
    }
    if (median(before) < 1.3 || median(after) > .64 * median(before) ||
        after[mid] > .8 * before[mid])
        return false;
    field.rows.push_back(row);
    checks.insert(checks.end(), held.begin(), held.end());
    return true;
}

struct PanelRule {
    int first;
    std::vector<double> y, sizes;
    double darkness = 0.;
    int split = 0;
    int last() const { return first + static_cast<int>(y.size()) - 1; }
    double center() const { return detail::finiteInterpolatedQuantile(y, .5); }
    double thickness() const { return detail::finiteInterpolatedQuantile(sizes, .5); }
};

std::vector<PanelRule> panelRules(const cv::Mat &profile) {
    cv::Mat contrast, dark;
    cv::morphologyEx(profile, contrast, cv::MORPH_CLOSE, cv::Mat::ones(61, 1, CV_8U));
    contrast -= profile;
    cv::morphologyEx(contrast > 34., dark, cv::MORPH_CLOSE, cv::Mat::ones(5, 1, CV_8U));
    std::vector<PanelRule> open, result;
    for (int i = 1; i < profile.cols; ++i) {
        std::vector<PanelRule> next;
        for (int j = 1; i + 1 < profile.cols && j < profile.rows - 1;) {
            if (!dark.at<uchar>(j, i)) {
                ++j;
                continue;
            }
            const int first = j;
            double depth = 0., weight = 0., center = 0.;
            bool separated = false;
            while (j < profile.rows && dark.at<uchar>(j, i)) {
                const double value = std::max(0., contrast.at<float>(j, i) - 20.);
                separated |= value < 14.;
                depth = std::max(depth, value);
                center += j * value;
                weight += value;
                ++j;
            }
            const double size = j - first;
            if (depth < 30. || size > 42. || first < 6 || j + 6 >= profile.rows)
                continue;
            center = size >= 18 ? .5 * (first + j - 1) : center / weight;
            auto match = std::find_if(open.begin(), open.end(), [&](const auto &r) {
                return !r.y.empty() && std::abs(r.y.back() - center) < 4.2 &&
                       std::abs(r.sizes.back() - size) < 3. + .45 * size;
            });
            if (match != open.end())
                next.push_back(std::move(*match));
            else
                next.push_back({i, {}, {}});
            auto &row = next.back();
            row.y.push_back(center);
            row.sizes.push_back(size);
            row.darkness += depth + 20.;
            row.split += separated;
        }
        for (auto &row : open) {
            if (row.y.size() < 13 || row.darkness < 76. * row.y.size())
                continue;
            const auto spread = detail::finiteInterpolatedQuantile(row.sizes, .9) -
                                detail::finiteInterpolatedQuantile(row.sizes, .1);
            if (spread <= 1.5 + .30 * row.thickness())
                result.push_back(std::move(row));
        }
        open = std::move(next);
    }
    return result;
}

bool panelSides(const cv::Mat &profile, const PanelRule &a, const PanelRule &b) {
    const int top = cvRound(a.center()), bottom = cvRound(b.center());
    const int inset = (bottom - top) / 12;
    for (int side : {a.first, a.last()}) {
        if (side < 4 || side + 4 >= profile.cols)
            return false;
        int supported = 0;
        for (int j = top + inset; j <= bottom - inset; ++j) {
            const auto *row = profile.ptr<float>(j) + side;
            const double paper = std::max(row[-4], row[4]);
            supported += *std::min_element(row - 2, row + 3) < paper - 26.;
        }
        if (supported < .63 * (bottom - top - 2 * inset))
            return false;
    }
    return true;
}

struct PanelField : MixedField {
    cv::Point2d shift(cv::Point2d p, double scale) const {
        if (rows.size() != 2)
            return MixedField::shift(p, scale);
        const auto &a = rows.front(), &b = rows.back();
        const double width = bounds[2] - bounds[0];
        const double y = std::clamp(p.y, a.y, b.y);
        const double t = (y - a.y) / (b.y - a.y);
        const double x = std::clamp(p.x, std::min(a.left, b.left), std::max(a.right, b.right));
        const double du = (p.x - x) / (.08 * width), dv = (p.y - y) / (.054 * width);
        const double dy = a.value(p.x) * (1. - t) + b.value(p.x) * t;
        return {0., std::exp(-du * du - dv * dv) * dy};
    }
};

std::optional<RowSlopes> rowSlopes(const std::array<double, 4> &bounds,
                                   const std::vector<Line> &lines,
                                   const std::vector<Points> &flat) {
    const double width = bounds[2] - bounds[0];
    RowSlopes field{bounds, {}};
    int rising = 0, falling = 0;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto &row = flat[i];
        if (!lines[i].axis || row.size() < 8 || row.back().x - row.front().x < .08 * width)
            continue;
        Points sample;
        for (std::size_t j = 0; j < row.size(); ++j)
            if (!heldOut(j, row.size()))
                sample.push_back(row[j]);
        std::vector<double> slopes;
        const std::size_t half = sample.size() / 2;
        for (std::size_t j = 0; j + half < sample.size(); ++j) {
            const auto delta = sample[j + half] - sample[j];
            if (delta.x > .025 * width)
                slopes.push_back(delta.y / delta.x);
        }
        if (slopes.size() < 3)
            continue;
        const double slope = detail::selectedInterpolatedQuantileOrZero(slopes, .5);
        if (std::abs(slope) > .07)
            continue;
        rising += slope > .015;
        falling += slope < -.015;
        field.rows.emplace_back(sample[half].y, slope);
    }
    if (field.rows.size() < 8 || std::max(rising, falling) < 4)
        return std::nullopt;
    std::sort(field.rows.begin(), field.rows.end(), [](auto a, auto b) { return a.x < b.x; });
    if (field.rows.back().x - field.rows.front().x < .3 * width)
        return std::nullopt;
    return field;
}

struct AlignmentCandidate {
    PageModel model;
    double strain;
    bool valid, preserved;
    std::vector<double> line_errors, observed_spreads;
};

template <typename Map>
AlignmentCandidate evaluateAlignment(const PageModel &base, const Map &field,
                                     const std::vector<Line> &lines, cv::Size image_size,
                                     const std::vector<double> &base_errors,
                                     const std::vector<double> &observed_before) {
    auto candidate = composeAlignment(base, field);
    double strain;
    const bool valid = isSafeCorrection(base, candidate, field, image_size, strain);
    std::vector<double> line_errors, observed_after;
    if (valid)
        detail::evaluateLineMetrics(candidate, lines, base.pixel_scale, &line_errors,
                                    &observed_after);
    bool preserved =
        line_errors.size() == base_errors.size() && observed_after.size() == observed_before.size();
    if (preserved)
        for (std::size_t line = 0; line < line_errors.size(); ++line)
            if (line_errors[line] > std::max(2., base_errors[line] * 1.15 + .35) ||
                observed_after[line] > std::max(2.5, observed_before[line] * 1.15 + 1.))
                preserved = false;
    return {std::move(candidate),     strain, valid, preserved, std::move(line_errors),
            std::move(observed_after)};
}
} // namespace

namespace detail {
void storeGridDiagnostics(PageModel &model) {
    Json height = Json::array(), offsets = Json::array();
    for (int y = 0; y < model.height_grid.rows; ++y) {
        Json height_row = Json::array(), offset_row = Json::array();
        for (int x = 0; x < model.height_grid.cols; ++x) {
            height_row.push_back(model.height_grid.at<double>(y, x));
            const auto offset = model.offset_grid.at<cv::Vec2d>(y, x);
            offset_row.push_back({offset[0], offset[1]});
        }
        height.push_back(height_row);
        offsets.push_back(offset_row);
    }
    model.diagnostics["height_grid"] = height;
    model.diagnostics["offset_grid"] = offsets;
    model.diagnostics["height_bounds"] = *model.height_bounds;
}

std::optional<std::array<double, 5>> staffLevels(const PageModel &model, const StaffTrace &staff,
                                                 std::vector<Line> *lines, bool partial) {
    if (staff.x.size() < 16 || staff.x.size() != staff.y.size())
        return std::nullopt;
    const auto &b = model.music_bounds;
    const double width = b[2] - b[0];
    std::array<double, 5> level{};
    for (int k = 0; k < 5; ++k) {
        Points points;
        for (std::size_t i = 0; i < staff.x.size(); ++i)
            if (std::isfinite(staff.y[i][k]))
                points.emplace_back(staff.x[i], staff.y[i][k]);
        std::vector<double> ys;
        for (const auto p : model.inverse(points))
            if (isFinite(p) && (partial || (p.x > b[0] + .2 * width && p.x < b[2] - .2 * width)))
                ys.push_back(p.y);
        if (ys.size() < 8)
            return std::nullopt;
        level[k] = detail::upperMedianOrZero(std::move(ys));
        if (lines)
            lines->push_back({std::move(points), 1});
    }
    const double pitch = (level[4] - level[0]) / 4.;
    if (pitch * model.pixel_scale < 6.)
        return std::nullopt;
    for (int k = 1; k < 5; ++k)
        if (std::abs(level[k] - level[k - 1] - pitch) >= .22 * pitch)
            return std::nullopt;
    return level;
}
} // namespace detail

namespace {
struct MeasuredEnd {
    double level = 0., pitch = 0.;
    Points offsets;
};

std::array<double, 4> measureCorners(const PageModel &model, const std::vector<StaffTrace> &staves,
                                     const cv::Mat &gray, std::array<MeasuredEnd, 4> *profiles,
                                     bool curved = false) {
    std::array<double, 4> scores{-1., -1., -1., -1.};
    const auto &b = model.music_bounds;
    const double width = b[2] - b[0], height = b[3] - b[1];
    if (staves.size() < 3 || gray.type() != CV_8UC1 || gray.empty() || width <= 0. || height <= 0.)
        return scores;
    for (int row = 0; row < 2; ++row) {
        const auto levels = staffLevels(model, row ? staves.back() : staves.front());
        if (!levels || std::abs((*levels)[2] - b[row ? 3 : 1]) > .16 * height)
            continue;
        const auto &level = *levels;
        const double pitch = (level[4] - level[0]) / 4.;
        for (int side = 0; side < 2; ++side) {
            Points probes;
            const int count = curved ? 174 : 44;
            for (int i = 0; i < count; ++i) {
                const double dx = width * (.0018 + .044 * i / 44.);
                const double x = side ? b[2] - dx : b[0] + dx;
                for (double y : level)
                    for (int sign : {-1, 1})
                        probes.emplace_back(x, y + sign * .5 * pitch);
            }
            const auto picture = model.forward(probes);
            std::vector<double> errors;
            int tip = 0;
            for (int i = 0; i < count; ++i) {
                const auto measured = staffOffset(gray, picture, i);
                if (!measured)
                    continue;
                const double offset = *measured;
                if (profiles)
                    (*profiles)[row * 2 + side].offsets.emplace_back(.0018 + .044 * i / 44.,
                                                                     offset * pitch);
                if (i < 44)
                    errors.push_back(std::abs(offset) * pitch * model.pixel_scale);
                tip += i < 11;
            }
            if (profiles && !errors.empty()) {
                auto &profile = (*profiles)[row * 2 + side];
                profile.level = level[2];
                profile.pitch = pitch;
            }
            if (errors.size() >= 15 && tip >= 4)
                scores[row * 2 + side] = detail::finiteInterpolatedQuantile(errors, .83);
        }
    }
    return scores;
}

std::array<double, 4> fitCurve(const Points &samples, double pitch) {
    std::array<double, 4> fit{};
    if (samples.size() < 74)
        return fit;
    double best = 0.;
    for (const double extent : {.062, .08, .095, .112, .132, .166, .20}) {
        const auto terms = [&](double x) {
            const double u = std::min(1., x / extent);
            const double t = 1. - u;
            return Eigen::Vector3d(t * t, u * t * t, u * u * t * t);
        };
        Eigen::Matrix3d xx = Eigen::Matrix3d::Zero();
        Eigen::Vector3d xy = Eigen::Vector3d::Zero();
        for (std::size_t i = 0; i < samples.size(); i += 2) {
            const auto row = terms(samples[i].x);
            xx += row * row.transpose();
            xy += row * samples[i].y;
        }
        xx.diagonal() += Eigen::Vector3d(.003, .001, .0004);
        const Eigen::Vector3d c = xx.ldlt().solve(xy);
        if (!c.allFinite())
            continue;
        double peak = 0., slope = 0.;
        for (int i = -2; i <= 50; ++i) {
            const double x = extent * i / 50.;
            peak = std::max(peak, std::abs(terms(x).dot(c)));
            slope = std::max(slope, std::abs((terms(x + .0001) - terms(x)).dot(c)) / .0001);
        }
        if (peak > .46 * pitch || slope > .14)
            continue;
        int agree = 0, supported = 0;
        double before = 0., after = 0., distance = 0.;
        bool gap = false;
        for (std::size_t i = 1; i < samples.size(); i += 2) {
            const auto &p = samples[i];
            if (p.x > extent)
                break;
            const double residual = std::abs(p.y - terms(p.x).dot(c));
            gap |= p.x - distance > .024;
            distance = p.x;
            before += std::abs(p.y);
            after += residual;
            agree += residual < .058 * pitch;
            ++supported;
        }
        if (gap || distance < .72 * extent || agree < .79 * supported || after > .43 * before ||
            before - after < best)
            continue;
        best = before - after;
        fit = {extent, c[0], c[1], c[2]};
    }
    return fit;
}

std::pair<double, double> fitEnd(const Points &samples, double pitch) {
    double best = 0., depth = 0., amplitude = 0.;
    for (const double extent : {.026, .038, .052, .071, .095}) {
        double xx = 0., xy = 0.;
        for (std::size_t i = 0; i < samples.size(); i += 2) {
            const double t = std::max(0., 1. - samples[i].x / extent);
            xx += t * t * t * t;
            xy += t * t * samples[i].y;
        }
        if (xx < .92)
            continue;
        const double a = xy / xx;
        if (std::abs(a) > .43 * pitch)
            continue;
        double before = 0., after = 0.;
        int improved = 0;
        for (std::size_t i = 1; i < samples.size(); i += 2) {
            const double t = std::max(0., 1. - samples[i].x / extent);
            const double r = samples[i].y - a * t * t;
            before += std::abs(samples[i].y);
            after += std::abs(r);
            improved += std::abs(r) < .72 * std::abs(samples[i].y);
        }
        if (improved >= 5 && after < .61 * before && before - after > best) {
            best = before - after;
            depth = extent;
            amplitude = a;
        }
    }
    return {depth, amplitude};
}
} // namespace

std::array<double, 4> staffCornerErrors(const PageModel &model,
                                        const std::vector<StaffTrace> &staves,
                                        const cv::Mat &gray) {
    return measureCorners(model, staves, gray, nullptr);
}

std::optional<PageModel> refineObservedCorners(const PageModel &base,
                                               const std::vector<StaffTrace> &staves,
                                               const cv::Mat &gray, bool curved) {
    if ((!curved && !base.height_bounds) || staves.size() < 4)
        return std::nullopt;
    std::array<MeasuredEnd, 4> profiles;
    const auto before = measureCorners(base, staves, gray, &profiles, curved);
    const auto &b = base.music_bounds;
    const double width = b[2] - b[0], height = b[3] - b[1];
    CornerField field{b, {}};
    std::array<bool, 4> active{};
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (before[i] < 1.65)
            continue;
        const auto &profile = profiles[i];
        const double end = i % 2 ? b[2] : b[0];
        const double direction = i % 2 ? 1. : -1.;
        if (curved) {
            const auto [depth, a, linear, quadratic] = fitCurve(profile.offsets, profile.pitch);
            if (depth == 0.)
                continue;
            field.ends.push_back({end, profile.level, direction * depth * width, .053 * height, a,
                                  linear, quadratic});
        } else {
            const auto [depth, amplitude] = fitEnd(profile.offsets, profile.pitch);
            if (std::abs(amplitude) * base.pixel_scale < 1.85)
                continue;
            field.ends.push_back(
                {end, profile.level, direction * depth * width, .063 * height, amplitude});
        }
        active[i] = true;
    }
    if (field.ends.empty())
        return std::nullopt;
    auto candidate = composeAlignment(base, field);
    double strain;
    if (!isSafeCorrection(base, candidate, field, gray.size(), strain) || strain > .065)
        return std::nullopt;
    const auto after = staffCornerErrors(candidate, staves, gray);
    for (std::size_t i = 0; i < before.size(); ++i) {
        if (before[i] < 0.)
            continue;
        if (after[i] < 0. || after[i] > before[i] + .28 ||
            (active[i] && after[i] > .72 * before[i]))
            return std::nullopt;
    }
    storeGridDiagnostics(candidate);
    candidate.diagnostics["observed_corners"] = {{"curved", curved},
                                                 {"before_px", before},
                                                 {"after_px", after},
                                                 {"active", active},
                                                 {"strain", strain}};
    return candidate;
}

std::optional<PageModel> refineRuledExamples(const PageModel &base, const cv::Mat &gray,
                                             const std::vector<Points> &text) {
    const auto [l, t, r, b] = base.music_bounds;
    const double width = r - l, height = b - t;
    if (gray.type() != CV_8UC1 || gray.empty() || !(width > 0. && height > 0.) ||
        !(width * base.pixel_scale > 650. && height * base.pixel_scale > 460.) ||
        height > 2.4 * width || height < .28 * width)
        return {};
    const double scale = std::min(base.pixel_scale, 2800. / width);
    if (!std::isfinite(scale) || !std::isfinite(scale * (height + .16 * width)))
        return {};
    MixedField field{{l - .04 * width, t - .08 * width, r + .04 * width, b + .08 * width}, {}};
    auto profiles = ruledProfiles(base, gray, field.bounds, scale);
    if (profiles.empty())
        return {};
    const auto bands = ruledBands(profiles);
    if (bands.empty())
        return {};
    cv::GaussianBlur(profiles, profiles, {3, 3}, .69);
    std::vector<Line> checks;
    for (const auto &band : bands) {
        if (band.count == 4 && std::count_if(bands.begin(), bands.end(), [&](const auto &other) {
                                   return other.count == 4 &&
                                          std::abs(other.pitch / band.pitch - 1.) < .06;
                               }) < 3)
            continue;
        fitRuleBand(profiles, band, base, scale, field, checks);
    }
    if (checks.empty())
        return {};
    std::vector<Line> rows;
    for (const auto &line : text)
        if (line.size() >= 8)
            rows.push_back({line, 1});
    const auto before = observedSpreads(base, rows, scale);
    const auto original = observedSpreads(base, checks, scale);
    const auto tryFit = [&]() -> std::optional<PageModel> {
        auto candidate = composeAlignment(base, field);
        double strain;
        if (!isSafeCorrection(base, candidate, field, gray.size(), strain) || strain > .075)
            return std::nullopt;
        const auto adjusted = observedSpreads(candidate, checks, scale);
        if (original.size() != checks.size() || adjusted.size() != checks.size() ||
            rootMeanSquare(adjusted) > .74 * rootMeanSquare(original))
            return std::nullopt;
        for (std::size_t i = 0; i < checks.size(); ++i)
            if (adjusted[i] > original[i] + .18)
                return std::nullopt;
        const auto after = observedSpreads(candidate, rows, scale);
        if (before.size() != rows.size() || after.size() != rows.size() ||
            rootMeanSquare(after) > rootMeanSquare(before) + .10)
            return std::nullopt;
        for (std::size_t i = 0; i < rows.size(); ++i)
            if (after[i] > before[i] + .5)
                return std::nullopt;
        storeGridDiagnostics(candidate);
        candidate.diagnostics["ruled_examples"] = {{"staves", field.rows.size()},
                                                   {"falloff", field.falloff},
                                                   {"base_px", rootMeanSquare(original)},
                                                   {"validation_px", rootMeanSquare(adjusted)},
                                                   {"sample_scale", scale},
                                                   {"strain", strain}};
        return candidate;
    };
    if (auto fit = tryFit())
        return fit;
    field.falloff = 5.;
    return tryFit();
}

std::optional<PageModel> refinePanelRules(const PageModel &base, const cv::Mat &gray,
                                          const std::vector<Points> &rows,
                                          const std::vector<int> &axes) {
    const auto [l, t, r, b] = base.music_bounds;
    const double width = r - l, height = b - t;
    if (rows.size() != axes.size() || gray.type() != CV_8U || gray.empty() ||
        !(width * base.pixel_scale > 900. && height > .60 * width && height < 2.3 * width))
        return {};
    const double scale = 1500. / width;
    PanelField field;
    field.bounds = {l - .04 * width, t - .06 * width, r + .04 * width, b + .06 * width};
    const auto profile = ruledProfiles(base, gray, field.bounds, scale);
    if (profile.empty())
        return {};
    const auto rules = panelRules(profile);
    const auto xAt = [&](double i) {
        return field.bounds[0] + (i + .5) * 1.08 * width / profile.cols;
    };
    std::vector<Line> checks, guards;
    for (std::size_t i = 0; i < rows.size(); ++i)
        if (rows[i].size() >= 6)
            guards.push_back({rows[i], axes[i]});
    const auto fit = [&](const PanelRule &rule, int first, int last, double target, double pitch,
                         int side = 0) {
        const double start = xAt(first), end = xAt(last);
        const auto basis = [&](int i) {
            const double z = 2. * (i - first) / (last - first) - 1.;
            return Eigen::Vector4d(1., z, z * z, z * z * z);
        };
        Eigen::Matrix4d normal = Eigen::Matrix4d::Zero();
        Eigen::Vector4d rhs = Eigen::Vector4d::Zero();
        Points hold;
        for (int i = first; i <= last; ++i) {
            const double y = rule.y[i - rule.first];
            if ((i - first) % 3 == 1) {
                hold.emplace_back(xAt(i), field.bounds[1] + y / scale);
                continue;
            }
            const auto f = basis(i);
            normal += f * f.transpose();
            rhs += f * (y - target);
        }
        Eigen::Vector4d coeff = normal.ldlt().solve(rhs);
        if (!coeff.allFinite() || (!side && std::abs(coeff[2]) < 2.5))
            return false;
        double error = 0., offset = 0.;
        for (int i = first; i <= last; ++i) {
            const double dy = coeff.dot(basis(i));
            offset = std::max(offset, std::abs(dy));
            error = std::max(error, std::abs(rule.y[i - rule.first] - target - dy));
        }
        if (error > 2.25 || offset < 5. || offset > 43.)
            return false;
        if (side) {
            const double z = -1.02 * side;
            coeff[0] -= coeff.dot(Eigen::Vector4d(1., z, z * z, z * z * z));
            if (rule.thickness() < 16.)
                coeff *= .91;
        }
        const double center = field.bounds[1] + target / scale;
        field.rows.push_back({center, pitch, start, end, coeff * (.94 / scale)});
        checks.push_back({base.forward(hold), 1});
        return true;
    };
    for (const auto &a : rules) {
        if (a.y.size() < .38 * profile.cols || a.thickness() < 6.)
            continue;
        for (const auto &z : rules) {
            const double gap = z.center() - a.center();
            if (gap < 90. || gap > 435. || std::abs(a.first - z.first) > 3 ||
                std::abs(a.last() - z.last()) > 3 ||
                std::abs(z.thickness() / a.thickness() - 1.) > .24 || !panelSides(profile, a, z))
                continue;
            const double pitch = .22 * gap / scale;
            if (fit(a, a.first + 1, a.last() - 1, a.center(), pitch) &&
                fit(z, z.first + 1, z.last() - 1, z.center(), pitch)) {
                const auto &u = field.rows.front().coefficients;
                const auto &v = field.rows.back().coefficients;
                if (u.dot(v) > .86 * u.norm() * v.norm() && (u - v).norm() < .65 * u.norm())
                    break;
            }
            field.rows.clear();
            checks.clear();
        }
        if (!checks.empty())
            break;
    }
    if (checks.empty()) {
        for (const auto &a : rules) {
            if (a.center() > .37 * profile.rows || a.y.size() > 30 || a.thickness() < 16.)
                continue;
            const bool left = a.first < .10 * profile.cols;
            if (!left && a.last() < .90 * profile.cols)
                continue;
            for (const auto &z : rules) {
                if (std::abs(a.first + z.last() - profile.cols) > 5 ||
                    std::abs(a.last() + z.first - profile.cols) > 5 ||
                    std::abs(z.thickness() / a.thickness() - 1.) > .22 ||
                    std::abs(z.center() - (left ? a.y.back() : a.y.front())) > 10.)
                    continue;
                if (std::abs(z.y.front() - z.y.back()) > 5. ||
                    std::abs(a.y.front() - a.y.back()) < 16.)
                    continue;
                if (fit(a, a.first, a.last(), left ? a.y.back() : a.y.front(), .041 * width,
                        left ? -1 : 1))
                    break;
            }
            if (!checks.empty())
                break;
        }
    }
    if (checks.empty()) {
        for (const auto &a : rules) {
            if (a.y.size() < .58 * profile.cols || a.split < .48 * a.y.size() ||
                a.center() > .34 * profile.rows || a.thickness() < 7. || a.thickness() > 20.)
                continue;
            const double level = a.center();
            for (bool left : {false, true}) {
                const int first = left ? a.first : a.last() - 16;
                const int last = first + 16;
                const double y0 = left ? a.y[16] : a.y[a.y.size() - 17];
                const double y1 = left ? a.y.front() : a.y.back();
                if ((left ? first > .17 * profile.cols : last < .83 * profile.cols) ||
                    std::abs(y1 - level) < 12. || std::abs(y0 - level) > 4.)
                    continue;
                if (fit(a, first, last, y0, .048 * width, left ? -1 : 1))
                    break;
            }
            if (!checks.empty())
                break;
        }
    }
    if (checks.empty())
        return {};
    const auto trial = [&]() -> std::optional<PageModel> {
        auto candidate = composeAlignment(base, field);
        double strain;
        if (!isSafeCorrection(base, candidate, field, gray.size(), strain) || strain > .138)
            return {};
        const auto before = observedSpreads(base, checks, scale);
        const auto after = observedSpreads(candidate, checks, scale);
        if (before.size() != checks.size() || after.size() != checks.size() ||
            rootMeanSquare(after) > .38 * rootMeanSquare(before))
            return {};
        const auto original = observedSpreads(base, guards, scale);
        const auto adjusted = observedSpreads(candidate, guards, scale);
        if (adjusted.size() != guards.size() || original.size() != guards.size() ||
            rootMeanSquare(adjusted) > rootMeanSquare(original) + .13)
            return {};
        for (std::size_t k = 0; k < guards.size(); ++k)
            if (adjusted[k] > original[k] + .68)
                return {};
        storeGridDiagnostics(candidate);
        candidate.diagnostics["panel_rule_alignment"] = {{"before_px", before},
                                                         {"after_px", after},
                                                         {"sample_scale", scale},
                                                         {"strain", strain}};
        return candidate;
    };
    if (auto candidate = trial())
        return candidate;
    for (auto &row : field.rows)
        row.coefficients *= .78;
    return trial();
}

std::optional<PageModel> refineOrnamentSpacing(const PageModel &model,
                                               const std::vector<Line> &lines,
                                               std::array<double, 4> bounds, cv::Size size) {
    OrnamentField field{bounds};
    std::array<Points, 2> samples;
    std::array<double, 2> pitch{};
    for (int i = 0; i < 2; ++i) {
        const auto row = model.inverse(lines[i].points);
        if (row.size() < 24 || !std::all_of(row.begin(), row.end(), isFinite))
            return {};
        std::vector<double> gaps;
        for (std::size_t k = 1; k < row.size(); ++k)
            gaps.push_back(row[k].x - row[k - 1].x);
        pitch[i] = detail::finiteInterpolatedQuantile(gaps, .61);
        if (pitch[i] * model.pixel_scale < 7.)
            return {};
        for (std::size_t k = 0; k < gaps.size(); ++k) {
            const double units = gaps[k] / pitch[i];
            if (units < .5 || units > 2.35 || (units > 1.32 && units < 1.68))
                return {};
            samples[i].emplace_back(.5 * (row[k].x + row[k + 1].x),
                                    gaps[k] / (units > 1.5 ? 2. : 1.));
        }
    }
    if (std::abs(pitch[0] - pitch[1]) > .06 * pitch[0])
        return {};
    const double target = .5 * (pitch[0] + pitch[1]);
    const double dx = (bounds[2] - bounds[0]) / (field.offsets.size() - 1.);
    double largest = 0.;
    for (std::size_t j = 1; j < field.offsets.size(); ++j) {
        double x = bounds[0] + (j - .5) * dx;
        double lo = INFINITY, hi = -INFINITY;
        for (const auto &row : samples) {
            double total = 0., sum = 0.;
            for (std::size_t i = 0; i < row.size(); ++i) {
                if (i % 4 == 1)
                    continue;
                const double u = (x - row[i].x) / target;
                const double w = std::exp(-.30 * u * u);
                total += w;
                sum += w * row[i].y;
            }
            if (total < .25)
                return {};
            lo = std::min(lo, sum / total);
            hi = std::max(hi, sum / total);
        }
        if (hi - lo > .12 * target)
            return {};
        const double change = 1. - 2. * target / (lo + hi);
        field.offsets[j] = field.offsets[j - 1] + std::clamp(change, -.325, .13) * dx;
        largest = std::max(largest, -change);
    }
    if (largest < .14)
        return {};
    const double offset = .5 * field.offsets.back();
    for (auto &v : field.offsets)
        v -= offset;
    const auto before = heldOutLineErrors(model, lines, model.pixel_scale);
    const auto spread = observedSpreads(model, lines, model.pixel_scale);
    if (before.empty() || spread.empty())
        return {};
    auto trial = evaluateAlignment(model, field, lines, size, before, spread);
    if (!trial.valid || !trial.preserved)
        return {};
    for (int i = 0; i < 2; ++i) {
        const auto row = trial.model.inverse(lines[i].points);
        if (!std::all_of(row.begin(), row.end(), isFinite))
            return {};
        double initial = 0., final = 0.;
        for (std::size_t k = 1; k < samples[i].size(); k += 4) {
            const double gap = row[k + 1].x - row[k].x;
            initial += std::abs(samples[i][k].y - target);
            final += std::abs(gap / (gap > 1.5 * target ? 2. : 1.) - target);
        }
        if (!(final < .7 * initial))
            return {};
    }
    storeGridDiagnostics(trial.model);
    trial.model.diagnostics["ornament_spacing"] = {{"strain", trial.strain}, {"pitch", target}};
    return std::move(trial.model);
}

std::optional<PageModel> detail::refinePrintedBorder(const PageModel &base, const Edges &edges,
                                                     const std::vector<Points> &observations,
                                                     const std::vector<int> &axes, cv::Size size) {
    if (edges.size() != 4 || observations.size() != axes.size())
        return std::nullopt;
    constexpr std::array<const char *, 4> names{"left", "top", "right", "bottom"};
    BorderField field;
    std::vector<Line> lines;
    std::array<Points, 4> samples;
    for (int side = 0; side < 4; ++side) {
        const auto edge = edges.find(names[side]);
        if (edge == edges.end() || edge->second.size() < 56)
            return std::nullopt;
        const auto points = base.inverse(edge->second);
        std::vector<double> values;
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!isFinite(points[i]))
                return std::nullopt;
            if (heldOut(i, points.size()))
                continue;
            const auto p = points[i];
            samples[side].push_back(side % 2 ? p : cv::Point2d{p.y, p.x});
            values.push_back(samples[side].back().y);
        }
        field.bounds[side] = upperMedianOrZero(values);
        lines.push_back({edge->second, side % 2});
    }
    const auto &b = field.bounds;
    if (b[2] - b[0] < .2 || b[3] - b[1] < .2)
        return std::nullopt;
    const auto before = heldOutLineErrors(base, lines, base.pixel_scale);
    if (before.size() != 4 || *std::max_element(before.begin(), before.end()) < .85)
        return std::nullopt;
    for (int side = 0; side < 4; ++side) {
        const int axis = 1 - side % 2;
        const double span = b[axis + 2] - b[axis];
        auto &row = field.offsets[side];
        for (std::size_t i = 0; i < row.size(); ++i) {
            const double x = b[axis] + i * span / (row.size() - 1);
            Points local;
            for (const auto &p : samples[side])
                if (std::abs(p.x - x) < .052 * span)
                    local.emplace_back((p.x - x) * base.pixel_scale,
                                       (p.y - b[side]) * base.pixel_scale);
            if (local.size() < 4)
                continue;
            const auto fit = robustLine(local);
            const double y = (fit.intercept - fit.center * fit.slope) / base.pixel_scale;
            if (!std::isfinite(y) || std::abs(fit.slope) > .17 || std::abs(y) > .015 * span)
                continue;
            row[i] = y;
            const double width = b[3 - axis] - b[1 - axis];
            field.depth[side] = std::max(field.depth[side], 11. * std::abs(y) / width);
        }
    }
    for (std::size_t i = 0; i < observations.size(); ++i)
        if (observations[i].size() >= 5)
            lines.push_back({observations[i], axes[i]});
    const auto errors = heldOutLineErrors(base, lines, base.pixel_scale);
    const auto spread = observedSpreads(base, lines, base.pixel_scale);
    if (errors.size() != lines.size() || spread.size() != lines.size())
        return std::nullopt;
    for (double amount : {1., .8, .6}) {
        field.amount = amount;
        auto trial = evaluateAlignment(base, field, lines, size, errors, spread);
        if (!trial.valid || !trial.preserved || trial.strain > .095)
            continue;
        const auto &after = trial.line_errors;
        const std::vector<double> residuals(after.begin(), after.begin() + 4);
        if (rootMeanSquare(residuals) > .8 * rootMeanSquare(before))
            continue;
        bool preserved = true;
        for (std::size_t i = 0; i < errors.size(); ++i)
            if (after[i] > errors[i] + .32 || trial.observed_spreads[i] > spread[i] + .7)
                preserved = false;
        if (!preserved)
            continue;
        storeGridDiagnostics(trial.model);
        trial.model.diagnostics["printed_border_alignment"] = {{"before_px", before},
                                                               {"after_px", residuals},
                                                               {"amount", amount},
                                                               {"strain", trial.strain}};
        return std::move(trial.model);
    }
    return std::nullopt;
}

PageModel refineFrameAlignment(const PageModel &base, const std::vector<cv::Point2d> &top,
                               const std::vector<cv::Point2d> &bottom,
                               const std::vector<std::vector<cv::Point2d>> &text,
                               cv::Size image_size) {
    std::vector<Line> lines{{top, 1}, {bottom, 1}};
    FrameField field;
    for (int j = 0; j < 2; ++j) {
        const auto points = base.inverse(lines[j].points);
        auto &row = field.rows[j];
        std::vector<double> heights;
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto p = points[i];
            if (!isFinite(p))
                return base;
            if (heldOut(i, points.size()))
                continue;
            if (!row.empty() &&
                (p.x <= row.back().x || std::abs(p.y - row.back().y) > .55 * (p.x - row.back().x)))
                return base;
            row.push_back(p);
            heights.push_back(p.y);
        }
        if (row.size() < 10)
            return base;
        field.bounds[2 * j + 1] = detail::upperMedianOrZero(heights);
    }
    field.bounds[0] = std::min(field.rows[0].front().x, field.rows[1].front().x);
    field.bounds[2] = std::max(field.rows[0].back().x, field.rows[1].back().x);
    const double height = field.bounds[3] - field.bounds[1];
    if (height < .25)
        return base;
    for (int j = 0; j < 2; ++j)
        for (const auto &p : field.rows[j])
            if (std::abs(p.y - field.bounds[2 * j + 1]) > .10 * height)
                return base;
    for (const auto &row : text)
        if (row.size() >= 5)
            lines.push_back({row, 1});
    const auto before = heldOutLineErrors(base, lines, base.pixel_scale);
    const auto spread = observedSpreads(base, lines, base.pixel_scale);
    if (before.empty() || spread.empty() || std::max(spread[0], spread[1]) < 2.)
        return base;
    PageModel result = base;
    Json checks = Json::array();
    for (double amount : {1., .85, .7, .55, .4, .25}) {
        field.amount = amount;
        auto candidate = evaluateAlignment(base, field, lines, image_size, before, spread);
        checks.push_back({{"amount", amount},
                          {"valid", candidate.valid},
                          {"strain", candidate.strain},
                          {"preserved", candidate.preserved},
                          {"residuals", candidate.observed_spreads}});
        if (!candidate.valid || !candidate.preserved)
            continue;
        const auto &after = candidate.line_errors;
        if (std::hypot(after[0], after[1]) >= .80 * std::hypot(before[0], before[1]) ||
            rootMeanSquare(after) >= .92 * rootMeanSquare(before))
            continue;
        result = std::move(candidate.model);
        storeGridDiagnostics(result);
        result.diagnostics["model"] = "camera projection and paired printed frame alignment";
        result.diagnostics["frame_alignment"] = {
            {"observed_before", spread}, {"checks", checks}, {"amount", amount}};
        if (auto spaced = refineOrnamentSpacing(result, lines, field.bounds, image_size))
            result = std::move(*spaced);
        break;
    }
    return result;
}

PageModel refineDocumentAlignment(const PageModel &base, const std::vector<Points> &observations,
                                  const std::vector<int> &axes, cv::Size image_size,
                                  const FitCheckpoint &checkpoint) {
    const detail::FitCheckpoints check(checkpoint);
    check();
    if (observations.size() != axes.size())
        throw std::invalid_argument("document alignment lines and axes differ");
    std::vector<Line> lines;
    std::vector<Points> flat_lines;
    std::array<double, 4> bounds{INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (std::size_t i = 0; i < observations.size(); ++i) {
        if ((axes[i] != 0 && axes[i] != 1) || observations[i].size() < 5)
            continue;
        auto points = observations[i];
        std::sort(points.begin(), points.end(),
                  [&](auto a, auto b) { return axes[i] ? a.x < b.x : a.y < b.y; });
        auto flat_points = base.inverse(points);
        if (!std::all_of(flat_points.begin(), flat_points.end(), isFinite))
            continue;
        const double span = axes[i] ? flat_points.back().x - flat_points.front().x
                                    : flat_points.back().y - flat_points.front().y;
        if (span * base.pixel_scale < 60.)
            continue;
        for (auto p : flat_points) {
            bounds[0] = std::min(bounds[0], p.x);
            bounds[1] = std::min(bounds[1], p.y);
            bounds[2] = std::max(bounds[2], p.x);
            bounds[3] = std::max(bounds[3], p.y);
        }
        lines.push_back({std::move(points), axes[i]});
        flat_lines.push_back(std::move(flat_points));
    }
    if (lines.size() < 3 || bounds[2] - bounds[0] < .1 || bounds[3] - bounds[1] < .1)
        return base;
    auto base_errors = heldOutLineErrors(base, lines, base.pixel_scale);
    const auto observed_before = observedSpreads(base, lines, base.pixel_scale);
    const double base_rms = rootMeanSquare(base_errors);
    PageModel chosen = base;
    Json diagnostics{{"selected", false},
                     {"base_validation_rms_px", base_rms},
                     {"line_count", lines.size()},
                     {"candidates", Json::array()}};
    double best_rms = base_rms;
    if (base_rms >= .55)
        for (auto degrees : {std::pair<int, int>{2, 1}, {3, 2}, {3, 3}}) {
            if (lines.size() < 8 && degrees.first > 2)
                continue;
            check();
            const Field shape{bounds, degrees.first, degrees.second, {}, {}};
            const auto x_observations =
                prepareDisplacement(lines, flat_lines, shape, 0, base.pixel_scale);
            const auto y_observations =
                prepareDisplacement(lines, flat_lines, shape, 1, base.pixel_scale);
            const auto gauge_basis = gaugeBasis(shape);
            constexpr std::array<double, 6> penalties{.0003, .001, .002, .003, .03, .00005};
            std::array<std::optional<AlignmentCandidate>, penalties.size()> candidates;
            detail::parallelTasks(static_cast<int>(penalties.size()), [&](int index) {
                check();
                Field field = shape;
                field.x = fitDisplacement(x_observations, field, gauge_basis, penalties[index]);
                field.y = fitDisplacement(y_observations, field, gauge_basis, penalties[index]);
                candidates[index] =
                    evaluateAlignment(base, field, lines, image_size, base_errors, observed_before);
            });
            check();
            for (std::size_t index = 0; index < penalties.size(); ++index) {
                auto &candidate = *candidates[index];
                const double rms = rootMeanSquare(candidate.line_errors);
                diagnostics["candidates"].push_back(
                    {{"degree", {degrees.first, degrees.second}},
                     {"penalty", penalties[index]},
                     {"valid", candidate.valid},
                     {"maximum_added_strain", candidate.strain},
                     {"lines_preserved", candidate.preserved},
                     {"line_validation_before", base_errors},
                     {"line_validation_after", candidate.line_errors},
                     {"line_observed_p90_before", observed_before},
                     {"line_observed_p90_after", candidate.observed_spreads},
                     {"validation_rms_px", std::isfinite(rms) ? Json(rms) : Json(nullptr)}});
                if (penalties[index] < .0003 && candidate.strain > .08)
                    continue;
                if (candidate.valid && candidate.preserved && rms < base_rms * .88 &&
                    base_rms - rms > .10 && rms < best_rms - .025) {
                    chosen = std::move(candidate.model);
                    best_rms = rms;
                }
            }
        }
    if (best_rms > .65 * base_rms && base_rms > .9 && lines.size() >= 8 && lines.size() <= 96 &&
        base_errors.size() == lines.size() && observed_before.size() == lines.size()) {
        if (auto field = rowSlopes(bounds, lines, flat_lines)) {
            auto trial =
                evaluateAlignment(base, *field, lines, image_size, base_errors, observed_before);
            const double rms = rootMeanSquare(trial.line_errors);
            bool preserved = trial.valid && trial.line_errors.size() == lines.size() &&
                             trial.observed_spreads.size() == lines.size();
            for (std::size_t i = 0; preserved && i < lines.size(); ++i)
                preserved = trial.line_errors[i] <= std::max({2., 1.1 * base_errors[i] + .35,
                                                              .55 * observed_before[i]}) &&
                            trial.observed_spreads[i] <= std::max(2.5, observed_before[i] + .8);
            if (preserved && trial.strain < .115 && rms < .9 * best_rms &&
                rootMeanSquare(trial.observed_spreads) < .72 * rootMeanSquare(observed_before)) {
                chosen = std::move(trial.model);
                best_rms = rms;
                diagnostics["row_slope_guides"] = field->rows.size();
            }
        }
    }

    diagnostics["selected"] = best_rms < base_rms;
    diagnostics["selected_validation_rms_px"] = best_rms;
    chosen.diagnostics["document_line_alignment"] = std::move(diagnostics);
    if (best_rms < base_rms) {
        chosen.diagnostics["model"] = "camera projection and shared smooth document alignment";
        storeGridDiagnostics(chosen);
    }
    return chosen;
}
} // namespace dewarper
