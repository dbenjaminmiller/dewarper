#pragma once
#include "dewarper/page_geometry.hpp"
#include "page_visibility.hpp"
#include "statistics.hpp"
#include <Eigen/Dense>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

namespace dewarper::detail {
using Points = std::vector<cv::Point2d>;
using Json = nlohmann::json;
bool isFinite(cv::Point2d point);
struct Line {
    Points points;
    int axis;
};
bool heldOut(std::size_t index, std::size_t count);
cv::Point2d surfaceToFlat(const PageModel &model, cv::Point2d p);
cv::Point2d flatToSurface(const PageModel &model, cv::Point2d p);
std::vector<double> heldOutLineErrors(const PageModel &model, const std::vector<Line> &lines,
                                      double scale);
double rootMeanSquare(const std::vector<double> &values);
std::vector<double> observedSpreads(const PageModel &model, const std::vector<Line> &lines,
                                    double scale);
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
double sampleLuminance(const cv::Mat &gray, cv::Point2d p);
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
struct BorderField {
    std::array<double, 4> bounds;
    std::array<std::array<double, 49>, 4> offsets{};
    std::array<double, 4> depth{.05, .05, .05, .05};
    double amount = 1.;

    cv::Point2d shift(cv::Point2d p, double) const {
        const double u = (p.x - bounds[0]) / (bounds[2] - bounds[0]);
        const double v = (p.y - bounds[1]) / (bounds[3] - bounds[1]);
        const auto at = [&](int side, double along, double distance) {
            const auto &row = offsets[side];
            const double k = std::clamp(along, 0., 1.) * (row.size() - 1);
            const int j = std::min(static_cast<int>(k), static_cast<int>(row.size()) - 2);
            const double a = distance / depth[side];
            return (row[j] + (k - j) * (row[j + 1] - row[j])) * std::exp(-a * a);
        };
        return {amount * (at(0, v, u) + at(2, v, 1. - u)),
                amount * (at(1, u, v) + at(3, u, 1. - v))};
    }
};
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
    if constexpr (std::is_same_v<Map, BorderField>) {
        nx = std::max(64, base.height_grid.cols);
        ny = std::max(64, base.height_grid.rows);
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
void storeGridDiagnostics(PageModel &model);
std::optional<std::array<double, 5>> staffLevels(const PageModel &model, const StaffTrace &staff,
                                                 std::vector<Line> *lines = nullptr,
                                                 bool partial = false);
std::optional<double> staffOffset(const cv::Mat &gray, const Points &picture, int i);
} // namespace dewarper::detail
