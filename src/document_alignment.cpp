#include "dewarper/document_alignment.hpp"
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
using Points = std::vector<cv::Point2d>;
using Json = nlohmann::json;
bool isFinite(cv::Point2d point) { return std::isfinite(point.x) && std::isfinite(point.y); }

struct Line {
    Points points;
    int axis;
};

bool heldOut(std::size_t index, std::size_t count) {
    return count < 8 ? index == 1 || index + 2 == count : index % 4 == 2;
}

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
        for (int j = 0; j <= degree_y; ++j)
            for (int i = 0; i <= degree_x; ++i)
                terms[term++] = std::pow(u, i) * std::pow(v, j);
        return terms;
    }
    cv::Point2d shift(cv::Point2d p, double scale) const {
        const auto terms = basis(p);
        return {terms.dot(x) / scale, terms.dot(y) / scale};
    }
};

cv::Point2d surfaceToFlat(const PageModel &model, cv::Point2d p) {
    const double cos_tilt = std::cos(model.axis_tilt), sin_tilt = std::sin(model.axis_tilt),
                 arc_length = model.arc(p.x);
    return {arc_length * cos_tilt - p.y * sin_tilt, arc_length * sin_tilt + p.y * cos_tilt};
}
cv::Point2d flatToSurface(const PageModel &model, cv::Point2d p) {
    const double cos_tilt = std::cos(model.axis_tilt), sin_tilt = std::sin(model.axis_tilt);
    return {model.unarc(p.x * cos_tilt + p.y * sin_tilt), -p.x * sin_tilt + p.y * cos_tilt};
}

std::vector<double> heldOutLineErrors(const PageModel &model, const std::vector<Line> &lines,
                                      double scale) {
    std::vector<double> errors;
    for (const auto &line : lines) {
        Points held;
        for (std::size_t i = 0; i < line.points.size(); ++i)
            if (heldOut(i, line.points.size()))
                held.push_back(line.points[i]);
        const auto flat_points = model.inverse(held);
        std::vector<double> values;
        for (auto p : flat_points) {
            if (!isFinite(p))
                return {};
            values.push_back((line.axis ? p.y : p.x) * scale);
        }
        double center = detail::upperMedianOrZero(values), sum = 0.;
        for (double value : values) {
            double error = value - center;
            sum += 2 * 2.25 * (std::hypot(1., error / 1.5) - 1.);
        }
        errors.push_back(std::sqrt(sum / std::max<std::size_t>(1, values.size())));
    }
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
    for (const auto &line : lines) {
        std::vector<double> coordinates;
        for (auto p : model.inverse(line.points)) {
            if (!isFinite(p))
                return {};
            coordinates.push_back((line.axis ? p.y : p.x) * scale);
        }
        const double center = detail::upperMedianOrZero(coordinates);
        for (double &value : coordinates)
            value = std::abs(value - center);
        std::sort(coordinates.begin(), coordinates.end());
        const double index = .90 * (coordinates.size() - 1);
        const auto lower = static_cast<std::size_t>(index);
        result.push_back(
            coordinates[lower] +
            (index - lower) *
                (coordinates[std::min(lower + 1, coordinates.size() - 1)] - coordinates[lower]));
    }
    return result;
}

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

struct StaffField {
    struct Row {
        double y;
        Points samples;
    };
    std::array<double, 4> bounds;
    std::vector<Row> rows;
    double strength = .9;

    double value(const Row &row, double x) const {
        const double width = bounds[2] - bounds[0];
        const double radius = .068 * width;
        if (row.samples.empty())
            return 0.;
        const double center = std::clamp(x, row.samples.front().x, row.samples.back().x);
        const double edge = (x - center) / (.06 * width);
        double sum = 0., sx = 0., sy = 0., xx = 0., xy = 0.;
        for (const auto &p : row.samples) {
            const double t = (p.x - center) / radius;
            if (std::abs(t) >= 1.)
                continue;
            const double w = (1. - t * t) * (1. - t * t);
            sum += w;
            sx += w * t;
            sy += w * p.y;
            xx += w * t * t;
            xy += w * t * p.y;
        }
        if (sum < 1e-6)
            return 0.;
        xx += .06;
        const double confidence = std::clamp(sum / 3., 0., 1.);
        const double shift = (sy * xx - sx * xy) / (sum * xx - sx * sx);
        return std::exp(-edge * edge) * confidence * confidence * (3. - 2. * confidence) * shift;
    }

    cv::Point2d shift(cv::Point2d p, double) const {
        auto it = std::lower_bound(rows.begin(), rows.end(), p.y,
                                   [](const auto &row, double y) { return row.y < y; });
        if (it == rows.begin() || it == rows.end()) {
            const auto &row = it == rows.begin() ? rows.front() : rows.back();
            const double v = (p.y - row.y) / (.08 * (bounds[3] - bounds[1]));
            return {0., strength * value(row, p.x) * std::exp(-v * v)};
        }
        const auto &a = it[-1], &b = *it;
        const double u = (p.y - a.y) / (b.y - a.y);
        const double t = u * u * (3. - 2. * u);
        return {0., strength * ((1. - t) * value(a, p.x) + t * value(b, p.x))};
    }
};

double sampleLuminance(const cv::Mat &gray, cv::Point2d p) {
    const int x = static_cast<int>(p.x), y = static_cast<int>(p.y);
    const double dx = p.x - x, dy = p.y - y;
    const auto *top = gray.ptr<uchar>(y), *bottom = gray.ptr<uchar>(y + 1);
    return (1. - dy) * ((1. - dx) * top[x] + dx * top[x + 1]) +
           dy * ((1. - dx) * bottom[x] + dx * bottom[x + 1]);
}

struct ProfileField {
    static constexpr int knots = 65, columns = 641;
    static bool held(double x) { return static_cast<int>(std::lround((columns - 1) * x)) % 4 == 2; }
    struct Row {
        double y;
        Eigen::VectorXd offset;
    };
    std::array<double, 4> bounds;
    std::vector<Row> rows;
    double strength = 1.;
    bool steep = false;

    bool holdCorners(const std::array<double, 4> &errors, int start, int end) {
        bool active = false;
        for (int k = 0; k < 4; ++k) {
            if (errors[k] < 0. || errors[k] > 2.2)
                continue;
            auto &row = k < 2 ? rows.front() : rows.back();
            for (int i = 0; i < end; ++i) {
                const double t = std::max(0., (i - start) / static_cast<double>(end - start));
                row.offset[k % 2 ? knots - i - 1 : i] *= t * t * (3. - 2. * t);
            }
            active = true;
        }
        return active;
    }

    cv::Point2d shift(cv::Point2d p, double) const {
        const double u = (knots - 1) * (p.x - bounds[0]) / (bounds[2] - bounds[0]);
        const int k = std::clamp(static_cast<int>(u), 0, knots - 2);
        const auto value = [&](const Row &row) {
            const double slope = row.offset[k + 1] - row.offset[k];
            return strength * (row.offset[k] + std::clamp(u - k, -.9, 1.9) * slope);
        };
        auto next = std::lower_bound(rows.begin(), rows.end(), p.y, [&](const auto &row, double y) {
            return row.y + value(row) < y;
        });
        if (next == rows.end())
            return {0., value(rows.back())};
        if (next == rows.begin())
            return {0., value(rows.front())};
        const auto &a = next[-1], &b = *next;
        const double first = value(a), last = value(b);
        double v = (p.y - (a.y + first)) / (b.y + last - a.y - first);
        if (!steep)
            v = v * v * (3. - 2. * v);
        return {0., (1. - v) * first + v * last};
    }
};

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
        for (int y = 6; y < 314; ++y)
            contrast.at<float>(i, y) = std::max(0.f, std::min(a[y - 6], a[y + 6]) - a[y]);
    }
    cv::Mat peak;
    cv::dilate(contrast, peak, cv::Mat::ones(1, 5, CV_8U));
    cv::Mat path(count, n, CV_8U);
    std::array<double, n> previous{}, next{};
    for (int i = 0; i < count; ++i) {
        const auto *row = contrast.ptr<float>(i), *maxima = peak.ptr<float>(i);
        const auto ink = [&](int pos) {
            return .45 * std::min(1.f, maxima[pos] / 34) + .55 * std::min(1.f, row[pos] / 53);
        };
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

struct MixedField {
    struct Row {
        double y, pitch, left, right;
        Eigen::Vector4d coefficients;
        double value(double x) const {
            const double t = std::clamp(2. * (x - left) / (right - left) - 1., -1.02, 1.02);
            return coefficients.dot(Eigen::Vector4d(1., t, t * t, t * t * t));
        }
    };
    std::array<double, 4> bounds;
    std::vector<Row> rows;
    double falloff = 18.;
    cv::Point2d shift(cv::Point2d p, double) const {
        double sum = 0., weight = 0.;
        for (const auto &row : rows) {
            const double du = p.x - std::clamp(p.x, row.left, row.right);
            const double dv = std::max(0., std::abs(p.y - row.y) - 2. * row.pitch);
            const double w = std::exp(-(du * du + dv * dv) / (falloff * row.pitch * row.pitch));
            sum += w * row.value(p.x);
            weight += w;
        }
        return {0., sum / std::max(1., weight)};
    }
};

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

struct BarField {
    std::array<double, 4> bounds;
    double top, bottom;
    bool left = false, right = false;
    int nx = 2, ny = 1;
    Eigen::VectorXd weights{};

    Eigen::VectorXd basis(cv::Point2d p) const {
        const auto limit = [](double v) {
            const double t = std::clamp(v, -1., 1.);
            return t + .17 * std::tanh((v - t) / .17);
        };
        const double x = limit(2. * p.x), y = limit(2. * (p.y - top) / (bottom - top) - 1.);
        Eigen::VectorXd terms(nx * ny);
        const double edge = (left ? 1. + x : 1.) * (right ? 1. - x : 1.);
        double power = y;
        for (int j = 0; j < ny; ++j) {
            double term = edge * (j == 1 ? power - 1. / 3. : power);
            for (int i = 0; i < nx; ++i) {
                terms[j * nx + i] = term;
                term *= x;
            }
            power *= y;
        }
        return terms;
    }

    cv::Point2d shift(cv::Point2d p, double) const { return {basis(p).dot(weights), 0.}; }
};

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

struct PitchField {
    std::array<double, 4> bounds;
    double center, half;
    std::array<double, 129> steps{};
    double edge = 0., width = 0., shrink = 0.;

    void measureEdges(const PageModel &base, const std::vector<StaffTrace> &staves,
                      const std::vector<double> &centers, double strength) {
        const double span = bounds[2] - bounds[0];
        if (span < .5)
            return;
        std::vector<double> left, right;
        for (std::size_t i = 0; i < staves.size(); ++i) {
            const auto &staff = staves[i];
            if (!(staff.left && staff.right))
                continue;
            const auto a = *staff.left, d = *staff.right - a;
            if (!(d.x > 0.))
                continue;
            std::vector<double> deviation;
            for (std::size_t j = 0; j < staff.x.size(); ++j)
                if (std::isfinite(staff.y[j][2]))
                    deviation.push_back(
                        std::abs(staff.y[j][2] - a.y - (staff.x[j] - a.x) * d.y / d.x));
            if (deviation.size() < 16 ||
                detail::finiteInterpolatedQuantile(deviation, .95) > .001 * d.x)
                continue;
            const double y = centers[i], step = .012 * span;
            const auto local = [&](double x) {
                const auto at = [&](double u, double v) {
                    return base.forward(cv::Point2d{x + u, y + v});
                };
                const double along = cv::norm(at(step, 0.) - at(-step, 0.));
                const double across = cv::norm(at(0., step) - at(0., -step));
                return along / (across * across);
            };
            const double center_scale = local(.5 * (bounds[0] + bounds[2]));
            const double l = local(bounds[0]) / center_scale, r = local(bounds[2]) / center_scale;
            if (std::isfinite(l + r)) {
                left.push_back(1. - l);
                right.push_back(1. - r);
            }
        }
        if (left.size() < .8 * staves.size())
            return;
        for (int side : {0, 1}) {
            const auto &values = side ? right : left;
            const double reduction = detail::upperMedianOrZero(values);
            if (!(reduction > .038 && reduction < .13 &&
                  detail::finiteInterpolatedQuantile(values, .2) > .029 &&
                  detail::upperMedianOrZero(side ? left : right) < .022))
                continue;
            edge = bounds[2 * side];
            width = side ? -span : span;
            shrink = strength * std::min(.068, .93 * reduction);
            bounds[2 * side] -= .12 * width;
            return;
        }
    }

    double shiftX(double x) const {
        if (!shrink)
            return 0.;
        const double t = (x - edge) / width;
        const double r = std::clamp(1. - t / .30, 0., 1.);
        const double area = std::min(0., t) + .10 * (1. - r * r * r);
        return width * shrink * (area - .10 * t);
    }

    void integrate(const Eigen::VectorXd &fit) {
        const double count = steps.size() - 1;
        const double mean = fit[0] + fit[2] / 3.;
        for (std::size_t i = 1; i < steps.size(); ++i) {
            const double y = (2. * i - 1.) / count - 1.;
            const double z =
                fit[0] + y * (fit[1] + y * (fit[2] + y * (fit.size() > 3 ? fit[3] : 0.)));
            steps[i] = steps[i - 1] + std::clamp(.94 * (z - mean), -.065, .065) * 2. / count;
        }
        const double tilt = steps.back();
        for (std::size_t i = 1; i < steps.size(); ++i)
            steps[i] -= tilt * i / count;
    }

    cv::Point2d shift(cv::Point2d p, double) const {
        const double y = (p.y - center) / half;
        const double t = std::clamp(y, -1., 1.);
        const double radius = .5 * (steps.size() - 1);
        const double r = (t + 1.) * radius;
        const int index = std::min(static_cast<int>(r), static_cast<int>(steps.size()) - 2);
        const double tail = t * .15 * (1. - std::exp(-std::abs(y - t) / .15));
        const double d = steps[index + 1] - steps[index];
        return {shiftX(p.x), half * (steps[index] + d * (r - index + tail * radius))};
    }
};

struct FoldProfile {
    ProfileField field;
    std::vector<Points> checks;
};

struct WidthField {
    std::array<double, 4> bounds;
    int side;
    double pitch;
    cv::Vec3d eye, fit{};
    std::array<double, 33> extra{};
    std::optional<FoldProfile> profile = std::nullopt;

    double distance(double x) const { return (side ? 1. : -1.) * (bounds[2 * side] - x) / pitch; }

    static cv::Vec3d basis(double d) {
        if (d < 0.)
            d = 2. * std::expm1(.5 * d);
        const double t = std::max(0., 1. - d / 16.);
        return {t * t, std::pow(t, 4), std::pow(t, 8)};
    }

    cv::Vec3d lift(cv::Vec3d point, double x) const {
        return point + (point - eye) * fit.dot(basis(distance(x)));
    }

    bool limitStretch(const std::array<double, 33> &length) {
        const auto &surface = profile->field;
        const auto &rows = surface.rows;
        const double step = .5 * pitch;
        constexpr double bound = 1.34 * 1.34;
        const double dx = (surface.bounds[2] - surface.bounds[0]) / (ProfileField::knots - 1);
        std::array<double, 32> limits;
        limits.fill(.32);
        for (int k = 1; k < ProfileField::knots; ++k) {
            const double x = surface.bounds[0] + k * dx;
            const int first = std::max(0, cvFloor(2. * distance(side ? x : x - dx)));
            const int last = std::min(32, cvCeil(2. * distance(side ? x - dx : x)));
            if (first >= last)
                continue;
            double slope = 0., cross = 0.;
            for (std::size_t j = 0; j < rows.size(); ++j) {
                const auto &row = rows[j];
                slope = std::max(slope, surface.strength *
                                            std::abs(row.offset[k] - row.offset[k - 1]) / dx);
                if (!j)
                    continue;
                const auto &prev = rows[j - 1];
                for (int col : {k - 1, k}) {
                    const double d = surface.strength * (row.offset[col] - prev.offset[col]);
                    cross = std::max(cross, 1.5 * std::abs(d) / (row.y - prev.y + d));
                }
            }
            const double scale = 1. + cross;
            if (scale * scale >= bound)
                return false;
            const double limit =
                bound * (1. - slope * slope * scale * scale / (bound - scale * scale));
            if (limit < 1.)
                return false;
            for (int i = first; i < last; ++i)
                limits[i] = std::min(limits[i], std::sqrt(limit) - 1.);
        }
        for (int i = 31; i >= 0; --i)
            extra[i] = extra[i + 1] + std::min(length[i] - length[i + 1], step * limits[i]);
        return extra[0] < length[0] && extra[0] > .75 * length[0];
    }

    cv::Point2d shift(cv::Point2d p, double scale) const {
        const double d = 2. * distance(p.x);
        if (d >= 32.)
            return {};
        const int i = std::max(0, int(d));
        const double t = d < 0. ? 4. * std::expm1(.25 * d) : d - i;
        return {(side ? -1. : 1.) * (extra[i] + t * (extra[i + 1] - extra[i])),
                profile ? profile->field.shift(p, scale).y : 0.};
    }
};

struct Opening {
    double x, first, last, top, bottom, clearance;
    std::vector<double> offsets;
    Points checks;
};

struct OpeningField {
    std::array<double, 4> bounds;
    double pitch;
    std::vector<Opening> bars;

    cv::Point2d shift(cv::Point2d p, double) const {
        if (p.x - bounds[0] > 22. * pitch)
            return {};
        for (const auto &bar : bars) {
            if (p.y <= bar.top || p.y >= bar.bottom)
                continue;
            const double d = (p.x - bar.x) / pitch;
            const double w = std::clamp(
                d < 0. ? (d + bar.clearance) / (bar.clearance - .65) : (18. - d) / 15., 0., 1.);
            const double scale = w * w * (3. - 2. * w);
            const auto &z = bar.offsets;
            if (p.y < bar.first)
                return {scale * z.front() * (p.y - bar.top) / (bar.first - bar.top), 0.};
            if (p.y > bar.last)
                return {scale * z.back() * (bar.bottom - p.y) / (bar.bottom - bar.last), 0.};
            const int n = int(z.size()) - 1;
            const double u = n * (p.y - bar.first) / (bar.last - bar.first);
            const int k = std::clamp(int(u), 0, n - 1);
            return {scale * (z[k] + (u - k) * (z[k + 1] - z[k])), 0.};
        }
        return {};
    }
};

struct ClosingBar {
    double x, y, pitch, slope;
    Points checks;
    double clearance = 0.;
};

struct ClosingField {
    std::array<double, 4> bounds;
    int side;
    double pitch, center;
    std::vector<ClosingBar> bars;

    cv::Point2d shift(cv::Point2d p, double) const {
        const double sign = side ? 1. : -1.;
        if (sign * (center - p.x) >= 17.5 * pitch)
            return {};
        double offset = 0.;
        for (const auto &bar : bars) {
            const double height =
                std::min(6. * pitch, .20 * bar.clearance / std::max(.001, std::abs(bar.slope)));
            const double v = (p.y - bar.y) / height;
            if (std::abs(v) >= 1.)
                continue;
            const double distance = sign * (bar.x - p.x);
            const double w = std::clamp(
                std::min((16. - distance / pitch) / 14., 1. + distance / bar.clearance), 0., 1.);
            const double u = 1. - v * v * v * v;
            offset += (p.y - bar.y) * bar.slope * u * u * w * w * (3. - 2. * w);
        }
        return {offset, 0.};
    }
};

struct CornerField {
    struct Corner {
        double x, y, depth, extent, amplitude, linear = 0., quadratic = 0.;
    };
    std::array<double, 4> bounds;
    std::vector<Corner> ends;
    cv::Point2d shift(cv::Point2d p, double) const {
        double y = 0.;
        for (const auto &end : ends) {
            const double t = std::clamp(1. + (p.x - end.x) / end.depth, 0., 1.15);
            const double v = (p.y - end.y) / end.extent;
            const double u = 1. - t;
            y += (end.amplitude + u * (end.linear + u * end.quadratic)) * t * t * std::exp(-v * v);
        }
        return {0., y};
    }
};

struct OrnamentField {
    std::array<double, 4> bounds;
    std::array<double, 65> offsets{};

    cv::Point2d shift(cv::Point2d p, double) const {
        const double u = (p.x - bounds[0]) * (offsets.size() - 1) / (bounds[2] - bounds[0]);
        const int k = std::clamp(static_cast<int>(u), 0, static_cast<int>(offsets.size()) - 2);
        const double t = std::clamp(u - k, -2., 3.);
        return {(1. - t) * offsets[k] + t * offsets[k + 1], 0.};
    }
};

struct RowSlopes {
    std::array<double, 4> bounds;
    Points rows;

    cv::Point2d shift(cv::Point2d p, double) const {
        const double width = bounds[2] - bounds[0];
        const double y = std::clamp(p.y, rows.front().x, rows.back().x);
        double sum = 0., weight = 0.;
        for (const auto &row : rows) {
            const double t = (row.x - y) / (.081 * width);
            const double w = std::exp(-.5 * t * t);
            sum += w * row.y;
            weight += w;
        }
        const double slope = sum / std::max(1e-5, weight);
        const double t = std::clamp(std::abs(slope) / .014, 0., 1.);
        return {0., (p.x - .5 * (bounds[0] + bounds[2])) * slope * t * t * (3. - 2. * t)};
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

struct FrameField {
    std::array<double, 4> bounds;
    std::array<Points, 2> rows;
    double amount = 1.;

    double height(int side, double x) const {
        const auto &row = rows[side];
        auto next = std::lower_bound(row.begin(), row.end(), x,
                                     [](const auto &a, double b) { return a.x < b; });
        if (next == row.end())
            --next;
        else if (next == row.begin())
            ++next;
        const auto &a = next[-1], &b = *next;
        const double t = std::clamp((x - a.x) / (b.x - a.x), -1.5, 2.5);
        return a.y + t * (b.y - a.y);
    }

    cv::Point2d shift(cv::Point2d p, double) const {
        const double top = height(0, p.x), bottom = height(1, p.x);
        const double t = std::clamp((p.y - top) / (bottom - top), -.1, 1.1);
        return {0., amount * ((1. - t) * (top - bounds[1]) + t * (bottom - bounds[3]))};
    }
};

template <typename Map> PageModel composeAlignment(const PageModel &base, const Map &field) {
    PageModel model = base;
    model.height_grid.release();
    model.offset_grid.release();
    model.height_bounds.reset();
    model.rebuild();
    const PageModel primitive = model;
    int nx = 12, ny = 12;
    constexpr double inf = std::numeric_limits<double>::infinity();
    std::array<double, 4> bounds{inf, inf, -inf, -inf};
    for (const auto &corner : {cv::Point2d{field.bounds[0], field.bounds[1]},
                               cv::Point2d{field.bounds[2], field.bounds[1]},
                               cv::Point2d{field.bounds[0], field.bounds[3]},
                               cv::Point2d{field.bounds[2], field.bounds[3]}}) {
        const auto surface = flatToSurface(base, corner);
        bounds = {std::min(bounds[0], surface.x), std::min(bounds[1], surface.y),
                  std::max(bounds[2], surface.x), std::max(bounds[3], surface.y)};
    }
    if (base.height_bounds) {
        const auto &relief = *base.height_bounds;
        const std::array<double, 4> covered{
            std::min(bounds[0], relief[0]), std::min(bounds[1], relief[1]),
            std::max(bounds[2], relief[2]), std::max(bounds[3], relief[3])};
        const auto knots = [](double extent, double lines_extent) {
            return std::min(32, 1 + static_cast<int>(std::ceil(11 * (extent / lines_extent))));
        };
        nx = knots(covered[2] - covered[0], bounds[2] - bounds[0]);
        ny = knots(covered[3] - covered[1], bounds[3] - bounds[1]);
        bounds = covered;
    }
    if constexpr (std::is_same_v<Map, WidthField>) {
        bounds[2 * field.side] += (field.side ? 1. : -1.) * 4. * field.pitch;
        nx = std::max(field.profile ? 224 : 144, base.height_grid.cols);
        ny = std::max(32, base.height_grid.rows);
        if (field.profile)
            ny = std::max(
                ny, std::clamp(static_cast<int>(field.profile->field.rows.size()) * 6, 56, 96));
    }
    if constexpr (std::is_same_v<Map, ClosingField> || std::is_same_v<Map, OpeningField>) {
        bounds = *base.height_bounds;
        nx = std::max(224, base.height_grid.cols);
        ny = std::max(std::clamp(cvRound((bounds[3] - bounds[1]) / field.pitch), 96, 224),
                      base.height_grid.rows);
    }
    if constexpr (std::is_same_v<Map, OpeningField>) {
        double left = bounds[0];
        for (const auto &bar : field.bars) {
            const double x = bar.x - (bar.clearance + 1.) * field.pitch;
            for (double y : {bar.top, bar.bottom})
                left = std::min(left, flatToSurface(base, {x, y}).x);
        }
        const double step = (bounds[2] - bounds[0]) / (nx - 1);
        const int extra = std::min(std::max(0, 256 - nx), cvCeil((bounds[0] - left) / step));
        bounds[0] -= extra * step;
        nx += extra;
    }
    if constexpr (std::is_same_v<Map, FrameField>)
        nx = std::max(nx, 32);
    if constexpr (std::is_same_v<Map, OrnamentField>)
        nx = std::max(nx, 52);
    if constexpr (std::is_same_v<Map, ProfileField>) {
        nx = 96;
        ny = std::clamp(static_cast<int>(field.rows.size()) * 6, 56, 96);
    }
    if constexpr (std::is_same_v<Map, StaffField>) {
        nx = 56;
        ny = std::clamp(4 * static_cast<int>(field.rows.size()) + 1, 36, 64);
    }
    if constexpr (std::is_same_v<Map, PitchField> || std::is_same_v<Map, BarField>) {
        nx = std::max(32, base.height_grid.cols);
        ny = std::max(48, base.height_grid.rows);
    }
    if constexpr (std::is_same_v<Map, RowSlopes>) {
        nx = std::max(24, base.height_grid.cols);
        ny = std::max(44, base.height_grid.rows);
    }
    if constexpr (std::is_base_of_v<MixedField, Map>) {
        nx = std::max(40, base.height_grid.cols);
        ny = std::max(64, base.height_grid.rows);
    }
    if constexpr (std::is_same_v<Map, CornerField>) {
        nx = 64;
        ny = std::max(ny, 25);
        for (const auto &end : field.ends)
            if (end.linear != 0. || end.quadratic != 0.)
                ny = std::max(42, base.height_grid.rows);
    }
    model.height_bounds = bounds;
    model.height_grid = cv::Mat(ny, nx, CV_64F);
    model.offset_grid = cv::Mat(ny, nx, CV_64FC2);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            cv::Point2d uv{bounds[0] + (bounds[2] - bounds[0]) * i / (nx - 1.),
                           bounds[1] + (bounds[3] - bounds[1]) * j / (ny - 1.)};
            const auto desired = surfaceToFlat(base, uv);
            auto source = desired;
            for (int iteration = 0; iteration < 12; ++iteration)
                source = desired + field.shift(source, base.pixel_scale);
            const auto source_uv = flatToSurface(base, source);
            auto corrected = base.embedding(source_uv.x, source_uv.y)[0];
            if constexpr (std::is_same_v<Map, WidthField>)
                corrected = field.lift(corrected, source.x);
            const auto origin = primitive.embedding(uv.x, uv.y)[0];
            model.offset_grid.at<cv::Vec2d>(j, i) = {corrected[0] - origin[0],
                                                     corrected[1] - origin[1]};
            model.height_grid.at<double>(j, i) = corrected[2] - origin[2];
        }
    model.rebuild();
    return model;
}

template <typename Map>
bool isSafeCorrection(const PageModel &base, const PageModel &candidate, const Map &field,
                      cv::Size image_size, double &strain) {
    strain = 0.;
    for (int y = 0; y <= 24; ++y)
        for (int x = 0; x <= 24; ++x) {
            cv::Point2d p{field.bounds[0] + (field.bounds[2] - field.bounds[0]) * x / 24.,
                          field.bounds[1] + (field.bounds[3] - field.bounds[1]) * y / 24.};
            const auto displacement = field.shift(p, base.pixel_scale);
            if (cv::norm(displacement) > (std::is_same_v<Map, BarField> ? .013 : .08))
                return false;
            constexpr double step = 1e-5;
            const auto dx =
                (field.shift(p + cv::Point2d(step, 0), base.pixel_scale) - displacement) / step;
            const auto dy =
                (field.shift(p + cv::Point2d(0, step), base.pixel_scale) - displacement) / step;
            Eigen::Matrix2d jacobian;
            jacobian << 1 - dx.x, -dy.x, -dx.y, 1 - dy.y;
            const auto singular = jacobian.jacobiSvd().singularValues();
            strain = std::max({strain, std::abs(singular[0] - 1), std::abs(singular[1] - 1)});
            if (strain > (std::is_same_v<Map, FrameField> || std::is_same_v<Map, ProfileField> ||
                                  std::is_same_v<Map, OrnamentField> ||
                                  std::is_same_v<Map, WidthField>
                              ? .34
                              : .15))
                return false;
        }
    for (int y = 0; y <= 16; ++y)
        for (int x = 0; x <= 16; ++x) {
            cv::Point2d p{(image_size.width - 2.) * x / 16., (image_size.height - 2.) * y / 16.};
            const auto flat = candidate.inverse(p);
            const auto flat_right = candidate.inverse(p + cv::Point2d(1, 0));
            const auto flat_down = candidate.inverse(p + cv::Point2d(0, 1));
            if (!isFinite(flat) || !isFinite(flat_right) || !isFinite(flat_down))
                return false;
            const auto a = flat_right - flat, b = flat_down - flat;
            if (a.x * b.y - a.y * b.x <= 0 || cv::norm(candidate.forward(flat) - p) > .1)
                return false;
        }
    return detail::coverage(candidate, image_size) == detail::Coverage::whole;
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
    auto line_errors =
        valid ? heldOutLineErrors(candidate, lines, base.pixel_scale) : std::vector<double>{};
    auto observed_after =
        valid ? observedSpreads(candidate, lines, base.pixel_scale) : std::vector<double>{};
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
                                                 std::vector<Line> *lines = nullptr,
                                                 bool partial = false) {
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

struct MeasuredEnd {
    double level = 0., pitch = 0.;
    Points offsets;
};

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
    FoldProfile profile{{strip.music_bounds, {}}, {}};
    auto &rows = profile.field.rows;
    constexpr int n = ProfileField::knots;
    int active = 0;
    for (const auto &staff : staves) {
        const auto levels = staffLevels(base, staff);
        if (!levels)
            continue;
        const double y = (*levels)[2];
        if (!rows.empty() && y - rows.back().y < 5. * pitch)
            return std::nullopt;
        auto &row = rows.emplace_back(ProfileField::Row{y, Eigen::VectorXd::Zero(n)});
        auto &check = profile.checks.emplace_back();
        const auto &tip = fold.side ? staff.right : staff.left;
        const bool located = tip && std::abs(base.inverse(*tip).x - edge) <= 2. * pitch;
        const auto track = traceStaffProfile(strip, gray, y, ((*levels)[4] - (*levels)[0]) / 4.);
        if (track.size() < (located ? 280u : 450u))
            continue;
        auto fit = fitProfile(track, pitch);
        if (!fit.allFinite())
            continue;
        const auto index = [&](int i) { return fold.side ? n - 1 - i : i; };
        int outer = n;
        for (const auto &p : track)
            if (!ProfileField::held(p.x))
                outer = std::min(outer, index(static_cast<int>(std::lround((n - 1) * p.x))));
        if (outer >= 11)
            continue;
        for (int i = 0; i < outer; ++i)
            fit[index(i)] = fit[index(outer)];
        const double end = fit.segment(fold.side ? n - 19 : 0, 19).cwiseAbs().maxCoeff();
        if (fit.cwiseAbs().maxCoeff() > 1.7 * pitch)
            continue;
        if (end < .105 * pitch)
            continue;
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
                continue;
        }
        for (int i = 0; i < n; ++i) {
            const double t = std::clamp((46. - i) / 18., 0., 1.);
            fit[index(i)] *= t * t * (3. - 2. * t);
        }
        if ((fit.tail(n - 1) - fit.head(n - 1)).cwiseAbs().maxCoeff() > .54 * width / (n - 1))
            continue;
        double last = 16.;
        for (const auto &p : track) {
            if (!ProfileField::held(p.x))
                continue;
            const double x = strip.music_bounds[0] + p.x * width;
            const double d = fold.distance(x);
            if (d > 4.)
                continue;
            last = std::min(last, d);
            check.emplace_back(x, y + p.y);
        }
        if (check.size() < (located ? 12u : 25u) || last > .65) {
            check.clear();
            continue;
        }
        row.offset = std::move(fit);
        ++active;
    }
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
    std::vector<Head> heads;
    for (int i = 0; i < static_cast<int>(staves.size()); ++i) {
        const auto &staff = staves[i];
        const auto levels = staffLevels(model, staff);
        if (!levels || !staff.left || !staff.right)
            continue;
        const double pitch = ((*levels)[4] - (*levels)[0]) / 4.;
        const double start = model.inverse(*staff.left).x;
        const double end = model.inverse(*staff.right).x;
        if (!std::isfinite(end - start) || end - start < .65 * (b[2] - b[0]) ||
            pitch * model.pixel_scale < 11. || (end - start) / pitch > 320.)
            continue;
        const double left = start + 3. * pitch, top = (*levels)[0] - 2. * pitch;
        const int cols = cvCeil((end - left) * unit / (pitch * step)) + 2;
        if (cols < 64)
            continue;
        cv::Mat map(8 * unit / step, cols, CV_32FC2);
        Points points;
        for (int y = 0; y < map.rows; ++y)
            for (int x = 0; x < cols; ++x)
                points.emplace_back(left + (x + .5) * step * pitch / unit,
                                    top + (y + .5) * step * pitch / unit);
        const auto image = model.forward(points);
        if (!std::all_of(image.begin(), image.end(), [](auto p) { return isFinite(p); }))
            continue;
        for (std::size_t j = 0; j < image.size(); ++j)
            map.ptr<cv::Vec2f>()[j] = {float(image[j].x), float(image[j].y)};
        cv::Mat grid, strip, paper, solid, labels, stats, centers;
        cv::resize(map, grid, {cols * step, map.rows * step});
        cv::remap(gray, strip, grid, {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(255));
        cv::dilate(strip, paper, cv::Mat::ones(unit + 1, 2 * unit + 1, CV_8U));
        cv::morphologyEx(strip < .64 * paper, solid, cv::MORPH_OPEN, kernel);
        const int count = cv::connectedComponentsWithStats(solid, labels, stats, centers);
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
                heads.push_back(
                    {x, top + (2. + .5 * row) * pitch, double(w) / unit, double(h) / unit, i});
        }
    }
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
        for (std::size_t j = 0; j < levels.size(); ++j) {
            const auto &row = levels[paired ? levels.size() - 1 - j : j];
            if ((row[4] - row[0]) * base.pixel_scale < 60.)
                continue;
            if (auto bar = closingBar(surface, gray, row, side, paired)) {
                xs.push_back(bar->x);
                spaces.push_back(bar->pitch);
                field.bars.push_back(std::move(*bar));
            } else if (paired)
                break;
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
    for (const auto &[y, pitch] : centers) {
        auto track = traceStaffProfile(base, gray, y, pitch);
        if (track.size() < 480)
            return std::nullopt;
        auto fit = fitProfile(track, pitch);
        const double center = fit.segment(17, 31).cwiseAbs().maxCoeff();
        if (center > .52 * pitch) {
            track = traceStaffProfile(base, gray, y, pitch, true);
            if (track.size() < 480)
                return std::nullopt;
            fit = fitProfile(track, pitch);
            if (fit.segment(17, 31).cwiseAbs().maxCoeff() > std::min(.8 * pitch, .82 * center))
                return std::nullopt;
        }
        if (!fit.allFinite() || fit.cwiseAbs().maxCoeff() > 5. * pitch)
            return std::nullopt;
        const double largest = fit.cwiseAbs().maxCoeff();
        bent += largest > .5 * pitch;
        peak = std::max(peak, largest / pitch);
        if (!field.rows.empty()) {
            const auto &prev = field.rows.back();
            if ((prev.offset - fit).cwiseAbs().maxCoeff() > .2 * (y - prev.y))
                return std::nullopt;
        }
        Points test;
        for (const auto p : track)
            if (ProfileField::held(p.x))
                test.emplace_back(b[0] + width * p.x, y + p.y);
        if (test.size() < 104)
            return std::nullopt;
        checks.push_back(std::move(test));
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
