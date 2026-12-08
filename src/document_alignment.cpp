#include "dewarper/document_alignment.hpp"
#include "statistics.hpp"
#include "parallel.hpp"
#include "fit_checkpoints.hpp"
#include "page_visibility.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <limits>
#include <array>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>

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
            if (!heldOut(i, flat_points.size())) {
                line_rows.push_back(field.basis(flat_points[i]));
                line_values.push_back((axis ? flat_points[i].y : flat_points[i].x) * scale);
            }
        auto mean = Eigen::VectorXd::Zero(dimension).eval();
        for (const auto &row : line_rows)
            mean += row;
        mean /= line_rows.size();
        const double center =
            std::accumulate(line_values.begin(), line_values.end(), 0.) / line_values.size();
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

PageModel composeAlignment(const PageModel &base, const Field &field) {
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
            const auto corrected = base.embedding(source_uv.x, source_uv.y)[0];
            const auto origin = primitive.embedding(uv.x, uv.y)[0];
            model.offset_grid.at<cv::Vec2d>(j, i) = {corrected[0] - origin[0],
                                                     corrected[1] - origin[1]};
            model.height_grid.at<double>(j, i) = corrected[2] - origin[2];
        }
    model.rebuild();
    return model;
}

bool isSafeCorrection(const PageModel &base, const PageModel &candidate, const Field &field,
                      cv::Size image_size, double &strain) {
    strain = 0.;
    for (int y = 0; y <= 24; ++y)
        for (int x = 0; x <= 24; ++x) {
            cv::Point2d p{field.bounds[0] + (field.bounds[2] - field.bounds[0]) * x / 24.,
                          field.bounds[1] + (field.bounds[3] - field.bounds[1]) * y / 24.};
            const auto displacement = field.shift(p, base.pixel_scale);
            if (cv::norm(displacement) > .08)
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
            if (strain > .15)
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

AlignmentCandidate evaluateAlignment(const PageModel &base, const Field &field,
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
} // namespace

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
            constexpr std::array<double, 5> penalties{.0003, .001, .002, .003, .03};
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
                if (candidate.valid && candidate.preserved && rms < base_rms * .88 &&
                    base_rms - rms > .10 && rms < best_rms - .025) {
                    chosen = std::move(candidate.model);
                    best_rms = rms;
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
