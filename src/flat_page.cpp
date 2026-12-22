#include "dewarper/flat_page.hpp"
#include "dewarper/numerics.hpp"
#include "fit_math.hpp"
#include "geometry_math.hpp"
#include "gpu_analysis.hpp"
#include "parallel.hpp"
#include "parallel_morphology.hpp"
#include "statistics.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>

namespace dewarper {
namespace {
using json = nlohmann::json;
using geometry_math::matrixVectorProduct;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double kSignificance = 4., kKeystone = .006, kFocalStep = 1.15, kFocalRise = .05;
constexpr int kFocalSteps = 6, kLeastMarks = 20;
constexpr double kMarkSpread = .03;
constexpr double kFlatBend = .002, kCurvedBend = .004;
constexpr int kBlocks = 3;

bool finite(cv::Point2d point) { return std::isfinite(point.x) && std::isfinite(point.y); }

double median(std::vector<double> values) {
    return detail::finiteInterpolatedQuantile(std::move(values), .5);
}

double pseudoHuber(double residual, double scale) {
    return residual * std::sqrt(2. / (fit_math::hypot(1., residual / scale) + 1.));
}

std::vector<cv::Point2d> sampled(const std::vector<cv::Point2d> &points, std::size_t limit) {
    if (points.size() <= limit)
        return points;
    std::vector<cv::Point2d> kept;
    for (std::size_t i = 0; i < limit; ++i)
        kept.push_back(points[i * (points.size() - 1) / (limit - 1)]);
    return kept;
}

enum class Kind { staff, margin, text, rule, paper };

struct Line {
    std::vector<cv::Point2d> points;
    Kind kind = Kind::staff;
    bool vertical = false;
    double weight = 1., transition = 1.;
    int staff = -1, rank = 0;
    bool active = true;
};

bool paper(const Line &line) { return line.kind == Kind::paper; }

const char *kindName(Kind kind) {
    switch (kind) {
    case Kind::staff:
        return "staff";
    case Kind::margin:
        return "margin";
    case Kind::text:
        return "text";
    case Kind::rule:
        return "rule";
    default:
        return "paper";
    }
}

struct Pose {
    cv::Vec3d turn;
    double log_focal = 0., paper_angle = 0.;
};

struct Fit {
    Pose pose;
    double cost = 0.;
    bool usable = false;
};

class Problem {
  public:
    Problem(std::vector<Line> lines, cv::Point2d principal, cv::Rect2d extent)
        : lines_(std::move(lines)), principal_(principal) {
        for (const auto &line : lines_) {
            staves_ = std::max(staves_, line.staff + 1);
            for (const auto &point : line.points) {
                const int column =
                    std::clamp(int((point.x - extent.x) / extent.width * kBlocks), 0, kBlocks - 1);
                const int row =
                    std::clamp(int((point.y - extent.y) / extent.height * kBlocks), 0, kBlocks - 1);
                blocks_.push_back(row * kBlocks + column);
            }
        }
        spaced_.assign(staves_, true);
    }
    std::vector<Line> &lines() { return lines_; }
    const std::vector<Line> &lines() const { return lines_; }
    std::vector<bool> &spaced() { return spaced_; }
    int staves() const { return staves_; }

    struct Placed {
        std::vector<double> across, scale, fitted;
        std::vector<bool> used;
        std::vector<double> spacing, spacing_scale, spacing_count;
    };

    Placed place(const Pose &pose, int dropped = -1) const {
        const auto turn = geometry_math::rotationFromVector(pose.turn).t();
        const double focal = fit_math::exp(pose.log_focal);
        const auto angle = fit_math::sineCosine(pose.paper_angle);
        Placed placed;
        std::vector<std::array<double, 5>> sums(lines_.size()), staff_sums(staves_);
        std::size_t index = 0;
        for (std::size_t l = 0; l < lines_.size(); ++l) {
            const auto &line = lines_[l];
            for (const auto &point : line.points) {
                const cv::Vec3d ray((point.x - principal_.x) / focal,
                                    (point.y - principal_.y) / focal, 1.);
                const auto d = matrixVectorProduct(turn, ray);
                double across = nan, scale = 0.;
                if (d[2] > 1e-6) {
                    cv::Point2d p(d[0] / d[2], d[1] / d[2]);
                    if (paper(line))
                        p = {std::fma(angle.cosine, p.x, angle.sine * p.y),
                             std::fma(-angle.sine, p.x, angle.cosine * p.y)};
                    across = line.vertical ? p.x : p.y;
                    scale = focal * d[2] * std::sqrt(d[2]);
                }
                const bool used = line.active && std::isfinite(across) && blocks_[index] != dropped;
                placed.across.push_back(across);
                placed.scale.push_back(scale);
                placed.used.push_back(used);
                if (used) {
                    const double w = line.weight, r = line.rank;
                    auto &sum = line.staff >= 0 ? staff_sums[line.staff] : sums[l];
                    sum[0] += w;
                    sum[1] += w * r;
                    sum[2] += w * r * r;
                    sum[3] += w * across;
                    sum[4] += w * r * across;
                }
                ++index;
            }
        }
        const auto solve = [](const std::array<double, 5> &sum, bool spaced) -> cv::Vec2d {
            if (!(sum[0] > 0))
                return {nan, nan};
            const double determinant = sum[0] * sum[2] - sum[1] * sum[1];
            if (!spaced || !(determinant > 1e-9 * sum[0] * sum[0]))
                return {sum[3] / sum[0], 0.};
            return {(sum[2] * sum[3] - sum[1] * sum[4]) / determinant,
                    (sum[0] * sum[4] - sum[1] * sum[3]) / determinant};
        };
        std::vector<cv::Vec2d> line_fit(lines_.size()), staff_fit(staves_);
        for (std::size_t l = 0; l < lines_.size(); ++l)
            line_fit[l] = solve(sums[l], false);
        for (int g = 0; g < staves_; ++g)
            staff_fit[g] = solve(staff_sums[g], true);
        index = 0;
        placed.spacing.assign(staves_, nan);
        placed.spacing_scale.assign(staves_, 0.);
        placed.spacing_count.assign(staves_, 0.);
        for (std::size_t l = 0; l < lines_.size(); ++l) {
            const auto &line = lines_[l];
            const auto &fit = line.staff >= 0 ? staff_fit[line.staff] : line_fit[l];
            for (std::size_t i = 0; i < line.points.size(); ++i, ++index) {
                placed.fitted.push_back(fit[0] + fit[1] * line.rank);
                if (line.staff >= 0 && placed.used[index]) {
                    placed.spacing_scale[line.staff] += placed.scale[index];
                    placed.spacing_count[line.staff] += 1.;
                }
            }
        }
        for (int g = 0; g < staves_; ++g)
            if (placed.spacing_count[g] > 0) {
                placed.spacing[g] = staff_fit[g][1];
                placed.spacing_scale[g] /= placed.spacing_count[g];
            }
        return placed;
    }

    std::vector<double> residuals(const Pose &pose, int dropped = -1) const {
        const auto placed = place(pose, dropped);
        std::vector<double> values;
        values.reserve(placed.across.size() + staves_ + 3);
        std::size_t index = 0;
        for (const auto &line : lines_)
            for (std::size_t i = 0; i < line.points.size(); ++i, ++index) {
                if (!line.active || blocks_[index] == dropped)
                    values.push_back(0.);
                else if (!placed.used[index] || !std::isfinite(placed.fitted[index]))
                    values.push_back(100.);
                else
                    values.push_back(pseudoHuber((placed.across[index] - placed.fitted[index]) *
                                                     placed.scale[index],
                                                 line.transition) *
                                     std::sqrt(line.weight));
            }
        double total = 0., count = 0.;
        for (int g = 0; g < staves_; ++g)
            if (spaced_[g] && placed.spacing_count[g] >= 25 && std::isfinite(placed.spacing[g])) {
                total += placed.spacing[g] * placed.spacing_count[g];
                count += placed.spacing_count[g];
            }
        for (int g = 0; g < staves_; ++g) {
            const bool used = count > 0 && spaced_[g] && placed.spacing_count[g] >= 25 &&
                              std::isfinite(placed.spacing[g]);
            values.push_back(
                used ? pseudoHuber((placed.spacing[g] - total / count) * placed.spacing_scale[g],
                                   .3) *
                           std::sqrt(placed.spacing_count[g] / 5.)
                     : 0.);
        }
        values.push_back(pose.turn[0] * 10.);
        values.push_back(pose.turn[1] * 10.);
        values.push_back(pose.paper_angle * 10.);
        return values;
    }

    int block(std::size_t index) const { return blocks_[index]; }
    std::size_t points() const { return blocks_.size(); }

  private:
    std::vector<Line> lines_;
    cv::Point2d principal_;
    std::vector<int> blocks_;
    std::vector<bool> spaced_;
    int staves_ = 0;
};

struct Freedom {
    bool tilt = true, focal = true, paper = false;
};

Fit solve(const Problem &problem, const Pose &start, Freedom free, double focal_reference,
          int dropped = -1) {
    std::vector<double> initial{start.turn[2]}, lower{-3.2}, upper{3.2};
    if (free.tilt) {
        initial.insert(initial.end(), {start.turn[0], start.turn[1]});
        lower.insert(lower.end(), {-1.2, -1.2});
        upper.insert(upper.end(), {1.2, 1.2});
    }
    const double log_reference = std::log(focal_reference);
    if (free.focal) {
        initial.push_back(std::clamp(start.log_focal, log_reference - 1.38, log_reference + 1.38));
        lower.push_back(log_reference - 1.39);
        upper.push_back(log_reference + 1.39);
    }
    if (free.paper) {
        initial.push_back(start.paper_angle);
        lower.push_back(-.1);
        upper.push_back(.1);
    }
    for (std::size_t i = 0; i < initial.size(); ++i)
        initial[i] = std::clamp(initial[i], lower[i], upper[i]);
    const auto expand = [&](const std::vector<double> &x) {
        Pose pose{{0., 0., x[0]}, free.focal ? 0. : start.log_focal, 0.};
        std::size_t next = 1;
        if (free.tilt) {
            pose.turn[0] = x[next++];
            pose.turn[1] = x[next++];
        }
        if (free.focal)
            pose.log_focal = x[next++];
        if (free.paper)
            pose.paper_angle = x[next++];
        return pose;
    };
    LeastSquaresOptions options;
    options.max_iterations = 100;
    const auto fit = leastSquares(
        [&](const std::vector<double> &x) { return problem.residuals(expand(x), dropped); },
        initial, lower, upper, options);
    return {expand(fit.parameters), fit.cost, usableFit(fit, initial.size())};
}

std::optional<cv::Vec3d> vanishingPoint(const std::vector<Line> &lines, bool vertical,
                                        cv::Point2d principal, double scale) {
    cv::Matx33d moment = cv::Matx33d::zeros();
    int count = 0;
    for (const auto &line : lines) {
        if (!line.active || line.vertical != vertical || paper(line) || line.points.size() < 3)
            continue;
        cv::Point2d mean;
        for (const auto &point : line.points)
            mean += (point - principal) * (1. / (scale * line.points.size()));
        cv::Matx22d spread = cv::Matx22d::zeros();
        for (const auto &point : line.points) {
            const auto d = (point - principal) * (1. / scale) - mean;
            spread += cv::Matx22d(d.x * d.x, d.x * d.y, d.y * d.x, d.y * d.y);
        }
        cv::Matx21d values;
        cv::Matx22d vectors;
        cv::eigen(spread, values, vectors);
        const double length = std::sqrt(12 * values(0) / line.points.size());
        const cv::Vec3d normal(-vectors(0, 1), vectors(0, 0),
                               vectors(0, 1) * mean.x - vectors(0, 0) * mean.y);
        moment += normal * normal.t() * (line.weight * length);
        ++count;
    }
    if (count < 2)
        return std::nullopt;
    cv::Matx31d values;
    cv::Matx33d vectors;
    cv::eigen(moment, values, vectors);
    return cv::Vec3d(vectors(2, 0), vectors(2, 1), vectors(2, 2));
}

std::optional<Pose> vanishingPose(const std::vector<Line> &lines, cv::Point2d principal,
                                  double scale, double focal) {
    const auto across = vanishingPoint(lines, false, principal, scale),
               down = vanishingPoint(lines, true, principal, scale);
    if (!across)
        return std::nullopt;
    const auto ray = [&](const cv::Vec3d &v) {
        const cv::Vec3d d(scale * v[0] / focal, scale * v[1] / focal, v[2]);
        return d * (1. / cv::norm(d));
    };
    auto first = ray(*across);
    if (first[0] < 0)
        first = -first;
    cv::Vec3d second = down ? ray(*down) : cv::Vec3d(0, 1, 0);
    second -= first * first.dot(second);
    if (!(cv::norm(second) > 1e-6))
        second = cv::Vec3d(0, 1, 0) - first * first[1];
    second *= 1. / cv::norm(second);
    if (second[1] < 0)
        second = -second;
    const auto third = first.cross(second);
    const cv::Matx33d rotation(first[0], second[0], third[0], first[1], second[1], third[1],
                               first[2], second[2], third[2]);
    cv::Vec3d turn;
    cv::Rodrigues(rotation, turn);
    return Pose{turn, std::log(focal), 0.};
}

Fit better(const Fit &a, const Fit &b) {
    if (!b.usable)
        return a;
    return !a.usable || b.cost < a.cost ? b : a;
}

std::vector<Line> margins(const std::vector<StaffTrace> &staves, const PageModel &start,
                          double tolerance) {
    std::vector<Line> found;
    for (int side = 0; side < 2; ++side) {
        std::vector<std::pair<double, cv::Point2d>> ends;
        for (const auto &staff : staves) {
            const auto &end = side ? staff.right : staff.left;
            if (end && finite(*end)) {
                const auto flat = start.inverse(*end);
                if (finite(flat))
                    ends.emplace_back(flat.x, *end);
            }
        }
        std::sort(ends.begin(), ends.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        std::size_t best = 0, from = 0;
        for (std::size_t first = 0, last = 0; first < ends.size(); ++first) {
            last = std::max(last, first);
            while (last + 1 < ends.size() && ends[last + 1].first - ends[first].first <= tolerance)
                ++last;
            if (last + 1 - first > best) {
                best = last + 1 - first;
                from = first;
            }
        }
        if (best < 3)
            continue;
        Line margin;
        margin.kind = Kind::margin;
        margin.vertical = true;
        margin.weight = 6.;
        margin.transition = 1.5;
        for (std::size_t i = from; i < from + best; ++i)
            margin.points.push_back(ends[i].second);
        found.push_back(std::move(margin));
    }
    return found;
}

double pixelsPerUnit(const PageModel &model) {
    const auto &bounds = model.music_bounds;
    const cv::Point2d middle((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2);
    const double step = std::max(1e-3, (bounds[2] - bounds[0]) * .05);
    const auto a = model.forward(middle - cv::Point2d(step, 0)),
               b = model.forward(middle + cv::Point2d(step, 0));
    return finite(a) && finite(b) ? cv::norm(b - a) / (2 * step) : nan;
}

bool withinPage(const PageModel &start, const std::vector<cv::Point2d> &points) {
    const auto &b = start.music_bounds;
    const double width = b[2] - b[0], height = b[3] - b[1];
    const double left = b[0] - .35 * width, right = b[2] + .35 * width, top = b[1] - .35 * height,
                 bottom = b[3] + .35 * height;
    std::size_t inside = 0;
    for (const auto &point : points) {
        const auto flat = start.inverse(point);
        inside +=
            finite(flat) && flat.x >= left && flat.x <= right && flat.y >= top && flat.y <= bottom;
    }
    return inside * 5 >= points.size() * 4;
}

bool nearFrame(cv::Point2d point, cv::Size size) {
    const double margin = std::max(3., .004 * std::max(size.width, size.height));
    return point.x < margin || point.y < margin || point.x > size.width - margin ||
           point.y > size.height - margin;
}

bool alongFrame(const std::vector<cv::Point2d> &points, cv::Size size) {
    const auto near = std::count_if(points.begin(), points.end(),
                                    [&](cv::Point2d point) { return nearFrame(point, size); });
    return near * 2 >= static_cast<std::ptrdiff_t>(points.size());
}

std::vector<Line> observedLines(const PageModel &start, const std::vector<StaffTrace> &staves,
                                const std::vector<NonMusicLine> &found, cv::Size size) {
    std::vector<Line> lines;
    std::vector<double> spacings;
    for (int g = 0; g < static_cast<int>(staves.size()); ++g) {
        const auto &staff = staves[g];
        const auto count = std::min(staff.x.size(), staff.y.size());
        const double spacing = staff.spacing();
        if (count < 2 || !(spacing > 0))
            continue;
        spacings.push_back(spacing);
        const std::size_t samples = std::min<std::size_t>(45, count);
        for (int rank = 0; rank < 5; ++rank) {
            Line line;
            line.staff = g;
            line.rank = rank - 2;
            line.transition = std::max(.75, spacing * .12);
            for (std::size_t k = 0; k < samples; ++k) {
                const auto i = samples == 1 ? 0 : (count - 1) * k / (samples - 1);
                const cv::Point2d point(staff.x[i], staff.y[i][rank]);
                if (finite(point) && !nearFrame(point, size))
                    line.points.push_back(point);
            }
            if (line.points.size() >= 3)
                lines.push_back(std::move(line));
        }
    }
    if (!spacings.empty()) {
        const double scale = pixelsPerUnit(start);
        if (std::isfinite(scale) && scale > 0)
            for (auto &margin : margins(staves, start, std::max(3., .3 * median(spacings)) / scale))
                lines.push_back(std::move(margin));
    }
    for (const auto &line : found) {
        if (line.points.size() < 3 || !(line.weight > 0) ||
            (line.kind == NonMusicLine::Kind::text && !line.level))
            continue;
        Line traced;
        traced.points = sampled(line.points, 60);
        traced.vertical = line.vertical;
        switch (line.kind) {
        case NonMusicLine::Kind::text:
            traced.kind = Kind::text;
            traced.weight = .5;
            traced.transition = 2.;
            break;
        case NonMusicLine::Kind::paper_edge:
            traced.kind = Kind::paper;
            traced.weight = line.weight;
            traced.transition = 2.;
            break;
        default:
            traced.kind = Kind::rule;
            traced.transition = 1.;
        }
        if (withinPage(start, traced.points) && !alongFrame(traced.points, size))
            lines.push_back(std::move(traced));
    }
    return lines;
}

double kindFloor(Kind kind) {
    switch (kind) {
    case Kind::staff:
        return .75;
    case Kind::rule:
        return 1.5;
    case Kind::text:
        return 2.5;
    default:
        return 3.;
    }
}

void rejectOutliers(Problem &problem, const Pose &pose) {
    const auto placed = problem.place(pose);
    auto &lines = problem.lines();
    std::vector<double> rms(lines.size(), nan);
    std::size_t index = 0;
    for (std::size_t l = 0; l < lines.size(); ++l) {
        double squares = 0., count = 0.;
        for (std::size_t i = 0; i < lines[l].points.size(); ++i, ++index)
            if (placed.used[index] && std::isfinite(placed.fitted[index])) {
                const double error =
                    (placed.across[index] - placed.fitted[index]) * placed.scale[index];
                squares += error * error;
                count += 1.;
            }
        if (count > 0)
            rms[l] = std::sqrt(squares / count);
    }
    for (const auto kind : {Kind::staff, Kind::margin, Kind::text, Kind::rule, Kind::paper}) {
        std::vector<double> errors;
        for (std::size_t l = 0; l < lines.size(); ++l)
            if (lines[l].kind == kind && lines[l].active)
                errors.push_back(rms[l]);
        const double limit = std::max(4. * median(errors), kindFloor(kind));
        for (std::size_t l = 0; l < lines.size(); ++l)
            if (lines[l].kind == kind && !(rms[l] <= limit))
                lines[l].active = false;
    }
    std::vector<double> spacings;
    for (int g = 0; g < problem.staves(); ++g)
        if (placed.spacing_count[g] >= 25)
            spacings.push_back(placed.spacing[g]);
    const double typical = median(spacings);
    for (int g = 0; g < problem.staves(); ++g)
        problem.spaced()[g] =
            placed.spacing_count[g] >= 25 && std::abs(placed.spacing[g] / typical - 1.) <= .04;
}

struct Spread {
    cv::Vec2d convergence;
    cv::Matx22d covariance;
    int samples = 0;
};

cv::Vec2d convergence(const Pose &pose) {
    const auto rotation = geometry_math::rotationFromVector(pose.turn);
    const double focal = fit_math::exp(pose.log_focal);
    const cv::Vec3d normal(rotation(0, 2), rotation(1, 2), rotation(2, 2));
    return {normal[0] / (focal * normal[2]), normal[1] / (focal * normal[2])};
}

Spread jackknife(const Problem &problem, const Fit &fit, Freedom free, double focal_reference) {
    std::array<std::size_t, kBlocks * kBlocks> counts{};
    for (std::size_t i = 0; i < problem.points(); ++i)
        ++counts[problem.block(i)];
    std::array<std::optional<Fit>, kBlocks * kBlocks> refits;
    detail::parallelTasks(kBlocks * kBlocks, [&](int b) {
        if (counts[b] * 50 >= problem.points())
            if (auto refit = solve(problem, fit.pose, free, focal_reference, b); refit.usable)
                refits[b] = std::move(refit);
    });
    std::vector<Fit> fits;
    for (auto &refit : refits)
        if (refit)
            fits.push_back(std::move(*refit));
    Spread spread;
    spread.samples = static_cast<int>(fits.size());
    if (fits.size() < 6) {
        spread.covariance = cv::Matx22d(1, 0, 0, 1) * std::numeric_limits<double>::infinity();
        return spread;
    }
    const double n = fits.size();
    cv::Vec2d mean;
    for (const auto &refit : fits)
        mean += convergence(refit.pose) * (1. / n);
    cv::Matx22d covariance = cv::Matx22d::zeros();
    for (const auto &refit : fits) {
        const auto d = convergence(refit.pose) - mean;
        covariance +=
            cv::Matx22d(d[0] * d[0], d[0] * d[1], d[1] * d[0], d[1] * d[1]) * ((n - 1) / n);
    }
    spread.convergence = convergence(fit.pose);
    spread.covariance = covariance;
    return spread;
}

double significance(const Spread &spread) {
    const auto &c = spread.covariance;
    const double ridge = 1e-6 * (c(0, 0) + c(1, 1)) + 1e-30;
    const cv::Matx22d regular = c + cv::Matx22d(ridge, 0, 0, ridge);
    const double determinant = regular(0, 0) * regular(1, 1) - regular(0, 1) * regular(1, 0);
    if (!std::isfinite(determinant) || !(determinant > 0))
        return 0.;
    const auto &g = spread.convergence;
    const double squared = (regular(1, 1) * g[0] * g[0] - 2 * regular(0, 1) * g[0] * g[1] +
                            regular(0, 0) * g[1] * g[1]) /
                           determinant;
    return std::sqrt(std::max(0., squared));
}

cv::Rect2d extentOf(const std::vector<Line> &lines) {
    double left = std::numeric_limits<double>::infinity(), top = left, right = -left,
           bottom = -left;
    for (const auto &line : lines)
        for (const auto &point : line.points) {
            left = std::min(left, point.x);
            right = std::max(right, point.x);
            top = std::min(top, point.y);
            bottom = std::max(bottom, point.y);
        }
    return {left, top, std::max(1., right - left), std::max(1., bottom - top)};
}

double markStretch(const std::vector<cv::Point2d> &outline, const cv::Matx33d &turn, double focal,
                   cv::Point2d principal) {
    std::vector<cv::Point2d> flat;
    cv::Point2d mean;
    for (const auto &point : outline) {
        const auto d = matrixVectorProduct(
            turn, cv::Vec3d((point.x - principal.x) / focal, (point.y - principal.y) / focal, 1.));
        if (!(d[2] > 1e-6))
            return nan;
        flat.emplace_back(d[0] / d[2], d[1] / d[2]);
        mean += flat.back() * (1. / outline.size());
    }
    double area = 0., xx = 0., yy = 0.;
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const auto a = flat[i] - mean, b = flat[(i + 1) % flat.size()] - mean;
        const double cross = a.x * b.y - b.x * a.y;
        area += cross / 2;
        xx += (a.x * a.x + a.x * b.x + b.x * b.x) * cross / 12;
        yy += (a.y * a.y + a.y * b.y + b.y * b.y) * cross / 12;
    }
    return xx / area > 0 && yy / area > 0 ? std::log(yy / xx) / 2 : nan;
}

std::vector<double> stretches(const std::vector<std::vector<cv::Point2d>> &marks, const Pose &pose,
                              cv::Point2d principal) {
    const auto turn = geometry_math::rotationFromVector(pose.turn).t();
    const double focal = fit_math::exp(pose.log_focal);
    std::vector<double> values;
    for (const auto &outline : marks)
        values.push_back(markStretch(outline, turn, focal, principal));
    return values;
}

double scatter(const std::vector<double> &values) {
    const double middle = median(values);
    std::vector<double> deviations;
    for (const double value : values)
        deviations.push_back(std::abs(value - middle));
    return 1.4826 * median(std::move(deviations));
}

std::optional<double> roundFocal(const std::vector<Fit> &profile,
                                 const std::vector<std::vector<cv::Point2d>> &marks,
                                 cv::Point2d principal, double log_prior) {
    std::vector<double> middles;
    for (const auto &fit : profile)
        middles.push_back(fit.usable ? median(stretches(marks, fit.pose, principal)) : nan);
    std::optional<double> crossing;
    for (std::size_t k = 0; k + 1 < middles.size(); ++k)
        if (std::isfinite(middles[k]) && std::isfinite(middles[k + 1]) &&
            (middles[k] < 0) != (middles[k + 1] < 0)) {
            const double at = profile[k].pose.log_focal +
                              middles[k] / (middles[k] - middles[k + 1]) *
                                  (profile[k + 1].pose.log_focal - profile[k].pose.log_focal);
            if (!crossing || std::abs(at - log_prior) < std::abs(*crossing - log_prior))
                crossing = at;
        }
    return crossing;
}

PageModel posedModel(const PageModel &start, const json &diagnostics, cv::Point2d principal,
                     const Problem &problem, const Pose &pose) {
    auto model = start;
    model.diagnostics = diagnostics;
    model.principal = principal;
    model.curvature = model.skew = model.bend_rate = model.radial = model.twist = model.taper = 0.;
    model.axis_tilt = model.camera_skew = 0.;
    model.aspect = 1.;
    model.height_grid = cv::Mat();
    model.offset_grid = cv::Mat();
    model.height_bounds.reset();
    const auto rotation = geometry_math::rotationFromVector(pose.turn);
    const auto turn = rotation.t();
    const double focal = fit_math::exp(pose.log_focal);
    std::vector<cv::Point2d> from, to;
    for (const auto &line : problem.lines())
        if (line.active)
            for (const auto &point : sampled(line.points, 12)) {
                const auto flat = start.inverse(point);
                const auto d =
                    matrixVectorProduct(turn, cv::Vec3d((point.x - principal.x) / focal,
                                                        (point.y - principal.y) / focal, 1.));
                if (finite(flat) && d[2] > 1e-6) {
                    from.push_back(flat);
                    to.emplace_back(d[0] / d[2], d[1] / d[2]);
                }
            }
    cv::Point2d from_mean, to_mean;
    for (std::size_t i = 0; i < from.size(); ++i) {
        from_mean += from[i] * (1. / from.size());
        to_mean += to[i] * (1. / from.size());
    }
    double product = 0., spread = 0.;
    for (std::size_t i = 0; i < from.size(); ++i) {
        product += (to[i] - to_mean).dot(from[i] - from_mean);
        spread += (from[i] - from_mean).dot(from[i] - from_mean);
    }
    const double scale = spread > 0 ? product / spread : 0.;
    if (!(scale > 0))
        return model;
    const auto origin = to_mean - from_mean * scale;
    model.rotation = rotation;
    model.translation =
        matrixVectorProduct(rotation, cv::Vec3d(origin.x, origin.y, 1.)) * (1. / scale);
    model.focal = focal;
    model.rebuild();
    return model;
}
} // namespace

std::vector<std::vector<cv::Point2d>> detectRoundMarks(const cv::Mat &gray, double spacing) {
    std::vector<std::vector<cv::Point2d>> marks;
    if (gray.empty() || gray.type() != CV_8UC1 || !(spacing >= 6))
        return marks;
    const int side = int(2 * spacing) | 1;
    cv::Mat background, ink(gray.size(), CV_8U), labels, stats, centres;
    detail::morphologyEx(gray, background, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {side, side}));
    detail::parallelChunks(gray.rows, 32, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *g = gray.ptr<std::uint8_t>(y);
            const auto *b = background.ptr<std::uint8_t>(y);
            auto *out = ink.ptr<std::uint8_t>(y);
            for (int x = 0; x < gray.cols; ++x)
                out[x] = (10 * int(g[x]) < 7 * int(b[x]) && int(b[x]) - int(g[x]) > 30) ? 255 : 0;
        }
    });
    background.release();
    const int count = detail::connectedComponentsWithStats(ink, labels, stats, centres, 8);
    const double low = CV_PI * std::pow(.12 * spacing, 2), high = CV_PI * std::pow(.4 * spacing, 2);
    const int pad = int(spacing / 2) + 2;
    for (int label = 1; label < count && marks.size() < 400; ++label) {
        const cv::Rect box(
            stats.at<int>(label, cv::CC_STAT_LEFT), stats.at<int>(label, cv::CC_STAT_TOP),
            stats.at<int>(label, cv::CC_STAT_WIDTH), stats.at<int>(label, cv::CC_STAT_HEIGHT));
        const double area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < low || area > high || box.width < .6 * box.height ||
            box.width > 1.6 * box.height)
            continue;
        const double fill = area / (CV_PI / 4 * box.width * box.height);
        if (fill < .8 || fill > 1.15)
            continue;
        const auto around =
            (box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) & cv::Rect({}, gray.size());
        const cv::Mat near = labels(around);
        const auto others = cv::countNonZero((near != label) & (near != 0));
        if (others > .05 * area)
            continue;
        const cv::Mat patch = gray(around);
        std::vector<uchar> values(patch.begin<uchar>(), patch.end<uchar>());
        std::nth_element(values.begin(), values.begin() + values.size() * 9 / 10, values.end());
        double darkest;
        cv::minMaxLoc(patch, &darkest, nullptr, nullptr, nullptr, near == label);
        cv::Mat larger, inside;
        cv::resize(patch, larger, {}, 4, 4, cv::INTER_CUBIC);
        cv::threshold(larger, inside, (values[values.size() * 9 / 10] + darkest) / 2, 255,
                      cv::THRESH_BINARY_INV);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(inside, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
        const auto largest =
            std::max_element(contours.begin(), contours.end(), [](const auto &a, const auto &b) {
                return cv::contourArea(a) < cv::contourArea(b);
            });
        if (largest == contours.end() || largest->size() < 12)
            continue;
        std::vector<cv::Point2d> outline;
        for (const auto &point : *largest)
            outline.emplace_back(around.x + point.x / 4. - .375, around.y + point.y / 4. - .375);
        marks.push_back(std::move(outline));
    }
    return marks;
}

const char *flatnessName(Flatness::Verdict verdict) {
    switch (verdict) {
    case Flatness::Verdict::Flat:
        return "flat";
    case Flatness::Verdict::Doubtful:
        return "doubtful";
    case Flatness::Verdict::Curved:
        return "curved";
    default:
        return "unknown";
    }
}

PageModel fitFlatPage(const PageModel &start, const FlatPageEvidence &evidence, cv::Size image_size,
                      std::optional<double> focal_prior, bool rotation_only) {
    auto lines = observedLines(start, evidence.staves, evidence.lines, image_size);
    std::size_t horizontal = 0, total = 0;
    for (const auto &line : lines) {
        horizontal += !line.vertical && !paper(line);
        total += line.points.size();
    }
    auto diagnostics = start.diagnostics;
    const char *correction = rotation_only ? "rotation" : "perspective";
    diagnostics["correction"] = correction;
    for (const char *shape : {"curvature", "skew", "bend_rate", "radial", "twist", "taper"})
        if (diagnostics.contains(shape))
            diagnostics[shape] = 0.;
    const auto surface = [&](const char *reason) {
        auto fallback = flatPage(start);
        fallback.diagnostics["correction"] = correction;
        fallback.diagnostics["flat_fit"] = {{"method", "surface"}, {"reason", reason}};
        return fallback;
    };
    if (horizontal < 2 || total < 30)
        return surface("too few lines");
    std::vector<std::vector<cv::Point2d>> marks;
    for (const auto &outline : evidence.marks)
        if (withinPage(start, outline))
            marks.push_back(outline);
    const bool any_paper = std::any_of(lines.begin(), lines.end(), paper);
    const auto extent = extentOf(lines);
    const cv::Point2d principal(image_size.width / 2., image_size.height / 2.);
    Problem problem(std::move(lines), principal, extent);
    cv::Vec3d turn;
    cv::Rodrigues(start.rotation, turn);
    const double prior = focal_prior.value_or(std::max(image_size.width, image_size.height));
    const Pose posed{turn, std::log(prior), 0.}, facing{{0., 0., turn[2]}, std::log(prior), 0.};
    const Freedom fixed{true, false, any_paper}, rotation{false, false, any_paper};
    const double reach = fit_math::hypot(image_size.width, image_size.height) / 2;
    const auto fitted = [&](Freedom free, double log_focal, const Fit &previous) {
        const auto at = [&](Pose pose) {
            pose.log_focal = log_focal;
            return solve(problem, pose, free, prior);
        };
        auto fit = at(facing);
        if (!free.tilt)
            return fit;
        fit = better(fit, at(posed));
        if (previous.usable)
            fit = better(fit, at(previous.pose));
        if (const auto vanishing =
                vanishingPose(problem.lines(), principal, reach, std::exp(log_focal)))
            fit = better(fit, at(*vanishing));
        return fit;
    };
    auto fit = fitted(rotation_only ? rotation : fixed, std::log(prior), {});
    if (!fit.usable)
        return surface("unusable fit");
    rejectOutliers(problem, fit.pose);
    fit = fitted(rotation_only ? rotation : fixed, std::log(prior), fit);
    json report = {{"method", "lines"}};
    std::string focal_source = focal_prior ? "exif" : "assumed";
    if (!rotation_only && fit.usable) {
        auto best = fit;
        double rise = 0.;
        std::vector<Fit> profile;
        if (!focal_prior) {
            Fit previous = fit;
            for (int step = -kFocalSteps; step <= kFocalSteps; ++step) {
                previous = fitted(fixed, std::log(prior) + step * std::log(kFocalStep), previous);
                profile.push_back(previous);
            }
            const auto lowest =
                std::min_element(profile.begin(), profile.end(), [](const Fit &a, const Fit &b) {
                    return a.usable && (!b.usable || a.cost < b.cost);
                });
            const auto index = std::size_t(lowest - profile.begin());
            if (lowest->usable && index > 0 && index + 1 < profile.size()) {
                rise =
                    std::min(profile[index - 1].cost, profile[index + 1].cost) / lowest->cost - 1;
                const auto free = solve(problem, lowest->pose, {true, true, any_paper}, prior);
                best = free.usable && free.cost <= lowest->cost ? free : *lowest;
            }
        }
        const auto spread = jackknife(problem, best, fixed, prior);
        const double z = significance(spread),
                     keystone = cv::norm(spread.convergence) *
                                fit_math::hypot(extent.width, extent.height) / 2;
        const bool tilted = z > kSignificance && keystone > kKeystone;
        report.update({{"significance", z},
                       {"keystone", keystone},
                       {"blocks", spread.samples},
                       {"perspective", tilted}});
        if (!focal_prior)
            report["focal_rise"] = rise;
        if (tilted && rise > kFocalRise) {
            fit = best;
            focal_source = "measured";
        } else if (tilted && !focal_prior && marks.size() >= kLeastMarks) {
            report["marks"] = marks.size();
            if (const auto focal = roundFocal(profile, marks, principal, std::log(prior)))
                if (const auto marked = fitted(fixed, *focal, fit); marked.usable) {
                    const double scattering = scatter(stretches(marks, marked.pose, principal));
                    report["marks_spread"] = scattering;
                    if (scattering < kMarkSpread) {
                        fit = marked;
                        focal_source = "round marks";
                    }
                }
        }
        if (!tilted)
            fit =
                solve(problem, {{0., 0., fit.pose.turn[2]}, std::log(prior), fit.pose.paper_angle},
                      rotation, prior);
    }
    if (!fit.usable)
        return surface("unusable fit");
    json used = json::object(), rejected = json::object();
    for (const auto &line : problem.lines()) {
        const char *name = kindName(line.kind);
        auto &count = line.active ? used : rejected;
        count[name] = count.value(name, 0) + 1;
    }
    auto model = posedModel(start, diagnostics, principal, problem, fit.pose);
    report.update({{"cost", fit.cost},
                   {"focal_px", model.focal},
                   {"focal_source", focal_source},
                   {"lines", used},
                   {"rejected", rejected},
                   {"paper_angle", fit.pose.paper_angle}});
    model.diagnostics["flat_fit"] = std::move(report);
    const auto flatness = measureFlatness(model, evidence);
    model.diagnostics["flatness"] = {{"bend", flatness.bend},
                                     {"bend_error", flatness.bend_error},
                                     {"verdict", flatnessName(flatness.verdict)}};
    return model;
}

namespace {
struct Bow {
    double position, value, weight;
    int block;
};

std::optional<Bow> lineBow(const std::vector<cv::Point2d> &flat, bool vertical, double width,
                           double weight) {
    if (flat.size() < 5)
        return std::nullopt;
    double low = std::numeric_limits<double>::infinity(), high = -low, mean_across = 0.;
    for (const auto &point : flat) {
        const double along = vertical ? point.y : point.x;
        low = std::min(low, along);
        high = std::max(high, along);
        mean_across += (vertical ? point.x : point.y) / flat.size();
    }
    const double half = (high - low) / 2;
    if (!(half > .1 * width))
        return std::nullopt;
    const double middle = (low + high) / 2;
    cv::Matx33d normal = cv::Matx33d::zeros();
    cv::Vec3d right;
    for (const auto &point : flat) {
        const double t = ((vertical ? point.y : point.x) - middle) / half,
                     across = (vertical ? point.x : point.y) - mean_across;
        const cv::Vec3d basis(1., t, t * t);
        normal += basis * basis.t();
        right += basis * across;
    }
    cv::Vec3d coefficients;
    if (!cv::solve(normal, right, coefficients, cv::DECOMP_CHOLESKY))
        return std::nullopt;
    return Bow{mean_across, coefficients[2] / (2 * half), weight * half, 0};
}

struct BendEstimate {
    double bend = nan, error = nan;
    std::size_t lines = 0;
};

BendEstimate bendOf(const std::vector<Bow> &bows, double middle, double half) {
    const auto estimate = [&](int dropped) -> double {
        cv::Matx22d normal = cv::Matx22d::zeros();
        cv::Vec2d right;
        for (const auto &bow : bows)
            if (bow.block != dropped) {
                const cv::Vec2d basis(1., (bow.position - middle) / half);
                normal += basis * basis.t() * bow.weight;
                right += basis * (bow.value * bow.weight);
            }
        cv::Vec2d c;
        if (!cv::solve(normal, right, c, cv::DECOMP_CHOLESKY))
            return nan;
        return std::abs(c[0]) + std::abs(c[1]);
    };
    BendEstimate result;
    result.lines = bows.size();
    if (bows.size() < 4)
        return result;
    result.bend = estimate(-1);
    std::vector<int> blocks;
    for (const auto &bow : bows)
        blocks.push_back(bow.block);
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    if (blocks.size() < 4)
        return result;
    std::vector<double> values;
    for (const int block : blocks)
        if (const double value = estimate(block); std::isfinite(value))
            values.push_back(value);
    const double n = values.size();
    if (n < 4)
        return result;
    const double mean = std::accumulate(values.begin(), values.end(), 0.) / n;
    double variance = 0.;
    for (const double value : values)
        variance += (value - mean) * (value - mean) * ((n - 1) / n);
    result.error = std::sqrt(variance);
    return result;
}
} // namespace

Flatness measureFlatness(const PageModel &model, const FlatPageEvidence &evidence) {
    const auto &staves = evidence.staves;
    const auto &lines = evidence.lines;
    const auto &bounds = model.music_bounds;
    const double width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
    std::array<std::vector<Bow>, 2> bows;
    for (int g = 0; g < static_cast<int>(staves.size()); ++g) {
        const auto &staff = staves[g];
        const auto count = std::min(staff.x.size(), staff.y.size());
        for (int rank = 0; rank < 5; ++rank) {
            std::vector<cv::Point2d> points;
            for (std::size_t i = 0; i < count; ++i)
                if (std::isfinite(staff.y[i][rank]))
                    points.emplace_back(staff.x[i], staff.y[i][rank]);
            std::vector<cv::Point2d> flat;
            for (const auto &point : model.inverse(sampled(points, 60)))
                if (finite(point))
                    flat.push_back(point);
            if (auto bow = lineBow(flat, false, width, 1.)) {
                bow->block = g;
                bows[0].push_back(*bow);
            }
        }
    }
    const bool music = !bows[0].empty();
    for (const auto &line : lines) {
        if (line.kind == NonMusicLine::Kind::paper_edge ||
            (line.kind == NonMusicLine::Kind::text && (!line.level || music)))
            continue;
        std::vector<cv::Point2d> flat;
        for (const auto &point : model.inverse(sampled(line.points, 60)))
            if (finite(point))
                flat.push_back(point);
        const int axis = line.vertical ? 1 : 0;
        if (auto bow = lineBow(flat, line.vertical, axis ? height : width,
                               line.kind == NonMusicLine::Kind::text ? .5 : 1.)) {
            const double position =
                axis ? (bow->position - bounds[0]) / width : (bow->position - bounds[1]) / height;
            bow->block = 100 + std::clamp(int(position * 8), -2, 10);
            bows[axis].push_back(*bow);
        }
    }
    const auto across = bendOf(bows[0], (bounds[1] + bounds[3]) / 2, height / 2),
               along = bendOf(bows[1], (bounds[0] + bounds[2]) / 2, width / 2);
    Flatness flatness;
    const BendEstimate *chosen = nullptr;
    for (const auto *estimate : {&across, &along})
        if (std::isfinite(estimate->bend) && std::isfinite(estimate->error) &&
            (!chosen || estimate->bend > chosen->bend))
            chosen = estimate;
    if (!chosen)
        return flatness;
    flatness.bend = chosen->bend;
    flatness.bend_error = chosen->error;
    const double z = chosen->bend / std::max(chosen->error, 1e-9);
    flatness.verdict = chosen->bend < kFlatBend || z < 3. ? Flatness::Verdict::Flat
                       : chosen->bend > kCurvedBend && z > kSignificance
                           ? Flatness::Verdict::Curved
                           : Flatness::Verdict::Doubtful;
    return flatness;
}

Flatness pageFlatness(const PageModel &model) {
    Flatness flatness;
    const auto found = model.diagnostics.find("flatness");
    if (found == model.diagnostics.end() || !found->is_object())
        return flatness;
    flatness.bend = found->value("bend", 0.);
    flatness.bend_error = found->value("bend_error", 0.);
    const auto verdict = found->value("verdict", "");
    for (const auto candidate :
         {Flatness::Verdict::Flat, Flatness::Verdict::Doubtful, Flatness::Verdict::Curved})
        if (verdict == flatnessName(candidate))
            flatness.verdict = candidate;
    return flatness;
}
} // namespace dewarper
