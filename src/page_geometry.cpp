#include "dewarper/page_geometry.hpp"
#include "dewarper/staff_detection.hpp"
#include "dewarper/messages.hpp"
#include "statistics.hpp"
#include "dewarper/numerics.hpp"
#include "parallel.hpp"
#include "fit_math.hpp"
#include "geometry_math.hpp"
#include "fit_observations.hpp"
#include "fit_checkpoints.hpp"
#include "page_visibility.hpp"
#include <opencv2/calib3d.hpp>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <map>
#include <cstring>
#include <mutex>
#include <optional>
namespace dewarper {
namespace {
using json = nlohmann::json;
struct InsufficientStaffGeometry : NoMusicDetected {
    explicit InsufficientStaffGeometry(int count)
        : NoMusicDetected(
              Message("not enough staff lines and staff endpoints to fit one page surface"),
              count) {}
};
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double pi = 3.14159265358979323846;

double clamp(double x, double low, double high) { return std::max(low, std::min(high, x)); }
bool finite(cv::Point2d p) { return std::isfinite(p.x) && std::isfinite(p.y); }
bool sameBits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

std::vector<double> linspace(double lo, double hi, int count) {
    std::vector<double> values(count);
    for (int i = 0; i < count; ++i)
        values[i] = lo + (hi - lo) * i / (count - 1);
    return values;
}

double median(const std::vector<double> &values) {
    return detail::finiteInterpolatedQuantile(values, .5);
}
using geometry_math::dot2;
using geometry_math::matrixVectorProduct;

class TableIndex {
  public:
    TableIndex() = default;
    explicit TableIndex(const std::vector<double> &xs)
        : grid_(4 * (xs.size() - 1)), first_(xs.front()),
          scale_((grid_.size() - 1) / (xs.back() - xs.front())) {
        size_t cell = 0;
        for (size_t g = 0; g < grid_.size(); ++g) {
            const double x = first_ + g / scale_;
            while (cell + 2 < xs.size() && xs[cell + 1] <= x)
                ++cell;
            grid_[g] = static_cast<uint16_t>(cell);
        }
    }
    size_t cell(double x, const std::vector<double> &xs) const {
        const double g = (x - first_) * scale_;
        size_t i = g >= 0 && g < grid_.size() ? grid_[static_cast<size_t>(g)] : 0;
        while (i > 0 && x < xs[i])
            --i;
        while (x >= xs[i + 1])
            ++i;
        return i;
    }

  private:
    std::vector<uint16_t> grid_;
    double first_ = 0., scale_ = 0.;
};
double interp(double x, const std::vector<double> &xs, const std::vector<double> &ys,
              const TableIndex &cells) {
    if (x <= xs.front())
        return ys.front();
    if (x >= xs.back())
        return ys.back();
    const size_t i = cells.cell(x, xs);
    return std::fma((x - xs[i]) / (xs[i + 1] - xs[i]), ys[i + 1] - ys[i], ys[i]);
}
double pseudoHuber(double residual, double scale) {
    return residual * std::sqrt(2. / (fit_math::hypot(1., residual / scale) + 1.));
}
std::set<int> evenlySpacedIndices(int count, int limit) {
    const int samples = std::min(limit, count);
    std::set<int> indices;
    for (int k = 0; k < samples; ++k)
        indices.insert(samples == 1 ? 0 : static_cast<int>((count - 1) * k / double(samples - 1)));
    return indices;
}

json pointJson(cv::Point2d p) { return json::array({p.x, p.y}); }
json vecJson(cv::Vec3d v) { return json::array({v[0], v[1], v[2]}); }
json pointsJson(const std::vector<cv::Point2d> &points) {
    json array = json::array();
    for (auto point : points)
        array.push_back(pointJson(point));
    return array;
}
json gridJson(const cv::Mat &grid) {
    json rows = json::array();
    for (int y = 0; y < grid.rows; ++y) {
        json row = json::array();
        for (int x = 0; x < grid.cols; ++x) {
            if (grid.channels() == 1)
                row.push_back(grid.at<double>(y, x));
            else {
                auto value = grid.at<cv::Vec2d>(y, x);
                row.push_back(json::array({value[0], value[1]}));
            }
        }
        rows.push_back(row);
    }
    return rows;
}

template <class Transform>
std::vector<cv::Point2d> mapPoints(const std::vector<cv::Point2d> &points,
                                   const Transform &transform) {
    std::vector<cv::Point2d> out(points.size());
    detail::parallelChunks(static_cast<int>(points.size()), 64, [&](int begin, int end) {
        for (int i = begin; i < end; ++i)
            out[i] = transform(points[i]);
    });
    return out;
}

struct ShapeTerms {
    double bend = 0.;
    std::array<double, 8> coefficients{}, edges{};
    int term_count = 0;
    double cosh_half = 0., sinh_half = 0., k2 = 0., k3 = 0.;
    explicit ShapeTerms(double k) : bend(k) {
        if (std::abs(k) < .10) {
            double factorial = 2.;
            for (int n = 3; n <= 10; ++n) {
                factorial *= n;
                coefficients[n - 3] = 6 * std::pow(k, n - 3) / factorial;
                edges[n - 3] = std::pow(.5, n);
            }
            term_count = 8;
            while (term_count > 1 && coefficients[term_count - 1] == 0)
                --term_count;
        } else {
            const auto hyperbolic = fit_math::hyperbolicSineCosine(k / 2);
            cosh_half = hyperbolic.cosine;
            sinh_half = hyperbolic.sine;
            k2 = k * k;
            k3 = k * k * k;
        }
    }
};
using ProfilePowers = std::array<double, 9>;
ProfilePowers profilePowers(double u, int terms) {
    ProfilePowers powers{};
    for (int n = 2; n < 3 + terms; ++n)
        powers[n - 2] = std::pow(u, n);
    return powers;
}
std::array<double, 2> broadShape(const ShapeTerms &terms, double curvature, double skew, double u,
                                 const ProfilePowers *powers = nullptr) {
    double k = terms.bend, q = std::fma(u, u, -.25), bend = 0, bend_slope = 0;
    if (std::abs(k) < .10) {
        const auto &values = powers ? *powers : profilePowers(u, terms.term_count);
        for (int n = 3; n < 3 + terms.term_count; ++n) {
            double coeff = terms.coefficients[n - 3], edge = terms.edges[n - 3],
                   edge_value = n % 2 ? 2 * u * edge : edge, edge_slope = n % 2 ? 2 * edge : 0;
            bend = std::fma(coeff, values[n - 2] - edge_value, bend);
            bend_slope =
                std::fma(coeff, std::fma(double(n), values[n - 3], -edge_slope), bend_slope);
        }
    } else {
        double e = fit_math::exp(k * u);
        bend = 6 * (std::fma(-2 * u, terms.sinh_half, e - terms.cosh_half) - terms.k2 * q / 2) /
               terms.k3;
        bend_slope = 6 * std::fma(-terms.k2, u, std::fma(k, e, -2 * terms.sinh_half)) / terms.k3;
    }
    return {std::fma(curvature, q, skew * bend), std::fma(2 * curvature, u, skew * bend_slope)};
}
std::array<double, 2> continuedProfile(const std::array<double, 2> &edge, double u) {
    double uc = clamp(u, -.5, .5), d = u - uc, t = d == 0 ? d : fit_math::tanh(d);
    return {std::fma(edge[1], t, edge[0]), edge[1] * std::fma(-t, t, 1.)};
}
std::array<double, 2> broadProfile(const ShapeTerms &terms, double curvature, double skew,
                                   double u) {
    return continuedProfile(broadShape(terms, curvature, skew, clamp(u, -.5, .5)), u);
}
struct TiltTerms {
    double angle = 0., cosine = 1., sine = 0.;
    explicit TiltTerms(double tilt) : angle(tilt) {
        const auto trigonometry = fit_math::sineCosine(tilt);
        cosine = trigonometry.cosine;
        sine = trigonometry.sine;
    }
};

struct CubicAxis {
    int n;
    double lo, hi, h;
    std::vector<Eigen::MatrixXd> coefficients;
    CubicAxis(int node_count, double low, double high)
        : n(node_count), lo(low), hi(high), h((hi - lo) / (n - 1)) {
        if (n < 4 || !(h > 0))
            throw std::invalid_argument("bicubic interpolation needs at least four nodes per axis");
        Eigen::MatrixXd continuity = Eigen::MatrixXd::Zero(n, n), second_difference = continuity;
        continuity(0, 0) = 1;
        continuity(0, 1) = -2;
        continuity(0, 2) = 1;
        continuity(n - 1, n - 3) = 1;
        continuity(n - 1, n - 2) = -2;
        continuity(n - 1, n - 1) = 1;
        for (int i = 1; i < n - 1; ++i) {
            continuity(i, i - 1) = 1;
            continuity(i, i) = 4;
            continuity(i, i + 1) = 1;
            second_difference(i, i - 1) = 6 / (h * h);
            second_difference(i, i) = -12 / (h * h);
            second_difference(i, i + 1) = 6 / (h * h);
        }
        Eigen::MatrixXd m = continuity.partialPivLu().solve(second_difference);
        for (int j = 0; j < n - 1; ++j) {
            Eigen::MatrixXd cell = Eigen::MatrixXd::Zero(4, n);
            cell(0, j) = 1;
            cell(1, j) = -1;
            cell(1, j + 1) = 1;
            cell.row(1) -= (h * h / 6) * (2 * m.row(j) + m.row(j + 1));
            cell.row(2) = (h * h / 2) * m.row(j);
            cell.row(3) = (h * h / 6) * (m.row(j + 1) - m.row(j));
            coefficients.push_back(cell);
        }
    }
    std::pair<int, double> coordinate(double x) const {
        double q = (clamp(x, lo, hi) - lo) / h;
        int cell = std::min(n - 2, std::max(0, static_cast<int>(std::floor(q))));
        return {cell, q - cell};
    }
    Eigen::RowVectorXd basis(double x, int derivative = 0) const {
        auto [cell, t] = coordinate(x);
        Eigen::RowVector4d powers;
        if (derivative == 0)
            powers << 1, t, t * t, t * t * t;
        else
            powers << 0, 1 / h, 2 * t / h, 3 * t * t / h;
        return powers * coefficients[cell];
    }
};
std::shared_ptr<const CubicAxis> cubicAxis(int n, double lo, double hi) {
    static thread_local std::vector<std::shared_ptr<const CubicAxis>> recent;
    for (const auto &axis : recent)
        if (axis->n == n && std::memcmp(&axis->lo, &lo, sizeof(double)) == 0 &&
            std::memcmp(&axis->hi, &hi, sizeof(double)) == 0)
            return axis;
    auto axis = std::make_shared<CubicAxis>(n, lo, hi);
    if (n <= 64) {
        if (recent.size() == 16)
            recent.erase(recent.begin());
        recent.push_back(axis);
    }
    return axis;
}
constexpr double relief_reach = .15;

struct Bicubic {
    int nx, ny;
    std::array<double, 4> bounds;
    double hu, hv;
    std::vector<Eigen::Matrix4d> cells;
    Bicubic(const cv::Mat &values, std::array<double, 4> grid_bounds)
        : nx(values.cols), ny(values.rows), bounds(grid_bounds),
          hu((grid_bounds[2] - grid_bounds[0]) / (nx - 1)),
          hv((grid_bounds[3] - grid_bounds[1]) / (ny - 1)) {
        const auto u_axis = cubicAxis(nx, grid_bounds[0], grid_bounds[2]),
                   v_axis = cubicAxis(ny, grid_bounds[1], grid_bounds[3]);
        Eigen::MatrixXd z(ny, nx);
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                z(y, x) = values.at<double>(y, x);
        cells.reserve((ny - 1) * (nx - 1));
        for (int y = 0; y < ny - 1; ++y) {
            const auto row = (v_axis->coefficients[y] * z).eval();
            for (int x = 0; x < nx - 1; ++x)
                cells.push_back(row * u_axis->coefficients[x].transpose());
        }
    }
    struct Place {
        int cell;
        std::array<double, 4> powers_u, powers_v, slopes_u, slopes_v;
        double damp_u, damp_v, step_u, step_v;
    };
    Place place(double u, double v) const {
        double uc = clamp(u, bounds[0], bounds[2]), vc = clamp(v, bounds[1], bounds[3]);
        double tu = (clamp(uc, bounds[0], bounds[2]) - bounds[0]) / hu,
               tv = (clamp(vc, bounds[1], bounds[3]) - bounds[1]) / hv;
        int column = std::min(nx - 2, std::max(0, static_cast<int>(std::floor(tu)))),
            row = std::min(ny - 2, std::max(0, static_cast<int>(std::floor(tv))));
        tu -= column;
        tv -= row;
        double reach_u = relief_reach * (bounds[2] - bounds[0]),
               reach_v = relief_reach * (bounds[3] - bounds[1]);
        double du = u - uc, dv = v - vc, damp_u = du == 0 ? du : fit_math::tanh(du / reach_u),
               damp_v = dv == 0 ? dv : fit_math::tanh(dv / reach_v), step_u = reach_u * damp_u,
               step_v = reach_v * damp_v;
        return {row * (nx - 1) + column,
                {1, tu, tu * tu, tu * tu * tu},
                {1, tv, tv * tv, tv * tv * tv},
                {0, 1 / hu, 2 * tu / hu, 3 * tu * tu / hu},
                {0, 1 / hv, 2 * tv / hv, 3 * tv * tv / hv},
                damp_u,
                damp_v,
                step_u,
                step_v};
    }
    struct Spot {
        bool inside;
        int cell;
        std::array<double, 4> powers_u, powers_v;
    };
    Spot spot(double u, double v) const {
        const double uc = clamp(u, bounds[0], bounds[2]), vc = clamp(v, bounds[1], bounds[3]);
        if (!(u == uc && v == vc))
            return {false, 0, {}, {}};
        double tu = (uc - bounds[0]) / hu, tv = (vc - bounds[1]) / hv;
        const int column = std::min(nx - 2, std::max(0, static_cast<int>(std::floor(tu)))),
                  row = std::min(ny - 2, std::max(0, static_cast<int>(std::floor(tv))));
        tu -= column;
        tv -= row;
        return {true,
                row * (nx - 1) + column,
                {1, tu, tu * tu, tu * tu * tu},
                {1, tv, tv * tv, tv * tv * tv}};
    }
    std::array<double, 4> raw(const Place &at) const {
        const auto &powers_u = at.powers_u, &powers_v = at.powers_v, &slopes_u = at.slopes_u,
                   &slopes_v = at.slopes_v;
        std::array<double, 4> out{};
        const auto &cell = cells[at.cell];
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) {
                double z = cell(j, i);
                out[0] += z * powers_v[j] * powers_u[i];
                out[1] += z * powers_v[j] * slopes_u[i];
                out[2] += z * slopes_v[j] * powers_u[i];
                out[3] += z * slopes_v[j] * slopes_u[i];
            }
        return out;
    }
    double valueOnly(const Spot &where, double u, double v, const Place *at = nullptr) const {
        if (where.inside) {
            double out = 0;
            const auto &cell = cells[where.cell];
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 4; ++i) {
                    double z = cell(j, i);
                    out += z * where.powers_v[j] * where.powers_u[i];
                }
            if (out != 0)
                return out;
        }
        return (at ? value(*at) : value(u, v))[0];
    }
    double valueOnly(double u, double v) const { return valueOnly(spot(u, v), u, v); }
    cv::Vec3d value(const Place &at) const {
        const auto z = raw(at);
        const double step_u = at.step_u, step_v = at.step_v, damp_u = at.damp_u, damp_v = at.damp_v;
        return {z[0] + z[1] * step_u + z[2] * step_v + z[3] * step_u * step_v,
                (z[1] + z[3] * step_v) * (1 - damp_u * damp_u),
                (z[2] + z[3] * step_u) * (1 - damp_v * damp_v)};
    }
    cv::Vec3d value(double u, double v) const { return value(place(u, v)); }
};
bool sameGrid(const std::shared_ptr<Bicubic> &a, const std::shared_ptr<Bicubic> &b) {
    return !a || !b ||
           (a->nx == b->nx && a->ny == b->ny &&
            std::memcmp(a->bounds.data(), b->bounds.data(), sizeof(double) * 4) == 0);
}
Eigen::MatrixXd reliefBasis(const std::vector<cv::Point2d> &surface,
                            const std::array<double, 4> &bounds, int ny, int nx,
                            int derivative = -1) {
    const auto u_axis = cubicAxis(nx, bounds[0], bounds[2]),
               v_axis = cubicAxis(ny, bounds[1], bounds[3]);
    Eigen::MatrixXd result(surface.size(), nx * ny);
    double reach_u = relief_reach * (bounds[2] - bounds[0]),
           reach_v = relief_reach * (bounds[3] - bounds[1]);
    for (size_t k = 0; k < surface.size(); ++k) {
        auto point = surface[k];
        double uc = clamp(point.x, bounds[0], bounds[2]), vc = clamp(point.y, bounds[1], bounds[3]);
        double damp_u = fit_math::tanh((point.x - uc) / reach_u),
               damp_v = fit_math::tanh((point.y - vc) / reach_v);
        Eigen::RowVectorXd weights_u =
            derivative == 0 ? (u_axis->basis(uc, 1) * (1 - damp_u * damp_u)).eval()
                            : (u_axis->basis(uc) + reach_u * damp_u * u_axis->basis(uc, 1)).eval();
        Eigen::RowVectorXd weights_v =
            derivative == 1 ? (v_axis->basis(vc, 1) * (1 - damp_v * damp_v)).eval()
                            : (v_axis->basis(vc) + reach_v * damp_v * v_axis->basis(vc, 1)).eval();
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                result(k, y * nx + x) = weights_v[y] * weights_u[x];
    }
    return result;
}

std::vector<cv::Point2d> probeGrid(cv::Size size, int nx, int ny, double margin = 0) {
    std::vector<cv::Point2d> probes;
    for (double y : linspace(-margin, size.height - 1 + margin, ny))
        for (double x : linspace(-margin, size.width - 1 + margin, nx))
            probes.emplace_back(x, y);
    return probes;
}
} // namespace

bool detail::visible(const PageModel &model, cv::Size size, int nx, int ny, double margin) {
    auto probes = probeGrid(size, nx, ny, margin), flat = model.inverse(probes);
    for (auto point : flat)
        if (!finite(point))
            return false;
    auto round_trip = model.forward(flat);
    for (size_t i = 0; i < probes.size(); ++i)
        if (!finite(round_trip[i]) || cv::norm(round_trip[i] - probes[i]) >= .05)
            return false;
    for (int y = 0; y < ny - 1; ++y)
        for (int x = 0; x < nx - 1; ++x) {
            size_t i = y * nx + x;
            auto dx = flat[i + 1] - flat[i], dy = flat[i + nx] - flat[i];
            if (dx.x * dy.y - dx.y * dy.x <= 0)
                return false;
        }
    return true;
}

double detail::minimumStretch(cv::Point2d dx, cv::Point2d dy) {
    double xx = dx.dot(dx), yy = dy.dot(dy), xy = dx.dot(dy);
    return std::sqrt(std::max(0., .5 * (xx + yy - std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy))));
}

bool detail::turnsEdgeOn(const PageModel &model, cv::Size size,
                         const std::vector<cv::Point2d> &music) {
    double least_music = 1e100;
    for (double stretch : minimumStretches(model, model.inverse(music)))
        if (std::isfinite(stretch))
            least_music = std::min(least_music, stretch);
    if (!(least_music < 1e100))
        return false;
    for (double stretch : minimumStretches(model, model.inverse(probeGrid(size, 33, 33))))
        if (stretch * kEdgeOnSpread < least_music)
            return true;
    return false;
}

struct PageModel::Cache {
    struct ArcGrid {
        std::vector<double> u, continuation;
        std::vector<ProfilePowers> powers;
        TableIndex cells;
        ArcGrid() {
            const auto left = linspace(-6.5, -.5, 513), middle = linspace(-.5, .5, 4097),
                       right = linspace(.5, 6.5, 513);
            u.reserve(left.size() + middle.size() + right.size() - 2);
            u.insert(u.end(), left.begin(), left.end() - 1);
            u.insert(u.end(), middle.begin(), middle.end());
            u.insert(u.end(), right.begin() + 1, right.end());
            cells = TableIndex(u);
            powers.resize(u.size());
            continuation.resize(u.size());
            for (size_t i = 0; i < u.size(); ++i) {
                if (u[i] < -.5 || u[i] > .5)
                    continuation[i] = continuedProfile({0., 1.}, u[i])[1];
                else
                    powers[i] = profilePowers(u[i], 8);
            }
        }
    };
    struct Arc {
        explicit Arc(const ArcGrid &grid) : u(grid.u), u_cells(grid.cells) {}
        std::array<double, 3> shape;
        const std::vector<double> &u;
        const TableIndex &u_cells;
        std::vector<double> s;
        TableIndex s_cells;
        double left_metric = 1, right_metric = 1;
        std::array<std::array<double, 2>, 2> edges{};
    };
    std::shared_ptr<const Arc> arc;
    std::shared_ptr<Bicubic> z, dx, dy;
    bool one_grid = true;
    ShapeTerms shape{0.};
    TiltTerms tilt{0.};
};
namespace {
TiltTerms tiltTerms(const TiltTerms &cached, double angle) {
    return sameBits(cached.angle, angle) ? cached : TiltTerms(angle);
}
} // namespace
PageModel::PageModel() { rebuild(); }
PageModel::PageModel(cv::Matx33d camera_rotation, cv::Vec3d camera_translation, double focal_length,
                     cv::Point2d principal_point, double page_curvature, double page_skew,
                     double scale, double bend, double radial_value, double tilt)
    : rotation(camera_rotation), translation(camera_translation), focal(focal_length),
      principal(principal_point), curvature(page_curvature), skew(page_skew), pixel_scale(scale),
      bend_rate(bend), radial(radial_value), axis_tilt(tilt) {
    rebuild();
}
void PageModel::rebuild() {
    auto cache = std::make_shared<Cache>();
    cache->shape = ShapeTerms(bend_rate);
    cache->tilt = TiltTerms(axis_tilt);
    const std::array<double, 3> shape_key{curvature, skew, bend_rate};
    auto sameShape = [&](const std::shared_ptr<const Cache::Arc> &arc) {
        return arc && std::memcmp(arc->shape.data(), shape_key.data(),
                                  sizeof(double) * shape_key.size()) == 0;
    };
    thread_local std::vector<std::shared_ptr<const Cache::Arc>> recent_arcs;
    if (cache_ && sameShape(cache_->arc))
        cache->arc = cache_->arc;
    else if (curvature == 0. && skew == 0.) {
        static const std::shared_ptr<const Cache::Arc> flat_arc = [] {
            static const Cache::ArcGrid grid;
            auto arc = std::make_shared<Cache::Arc>(grid);
            arc->shape = {0., 0., 0.};
            arc->edges = {{{0., 0.}, {0., 0.}}};
            arc->s = grid.u;
            arc->left_metric = 1.;
            arc->right_metric = 1.;
            arc->s_cells = grid.cells;
            return arc;
        }();
        if (bend_rate == 0.)
            cache->arc = flat_arc;
    }
    if (!cache->arc) {
        const auto found = std::find_if(recent_arcs.begin(), recent_arcs.end(), sameShape);
        if (found != recent_arcs.end()) {
            cache->arc = *found;
            std::rotate(found, found + 1, recent_arcs.end());
        }
    }
    if (!cache->arc) {
        static const Cache::ArcGrid grid;
        auto arc = std::make_shared<Cache::Arc>(grid);
        arc->shape = shape_key;
        arc->edges = {broadShape(cache->shape, curvature, skew, -.5),
                      broadShape(cache->shape, curvature, skew, .5)};
        arc->s.resize(arc->u.size());
        auto metricAt = [&](size_t i) {
            const double u = grid.u[i];
            const double slope =
                u < -.5 || u > .5
                    ? arc->edges[u > .5 ? 1 : 0][1] * grid.continuation[i]
                    : broadShape(cache->shape, curvature, skew, u, &grid.powers[i])[1];
            return fit_math::hypot(1., slope);
        };
        double last = metricAt(0);
        arc->left_metric = last;
        for (size_t i = 1; i < arc->u.size(); ++i) {
            double metric = metricAt(i);
            arc->s[i] = std::fma((last + metric) * .5, arc->u[i] - arc->u[i - 1], arc->s[i - 1]);
            last = metric;
        }
        arc->right_metric = last;
        double origin = interp(0, arc->u, arc->s, arc->u_cells);
        for (double &s : arc->s)
            s -= origin;
        arc->s_cells = TableIndex(arc->s);
        if (recent_arcs.size() == 32)
            recent_arcs.erase(recent_arcs.begin());
        recent_arcs.push_back(arc);
        cache->arc = std::move(arc);
    }
    if (!height_grid.empty()) {
        if (!height_bounds || height_grid.type() != CV_64F || height_grid.rows < 4 ||
            height_grid.cols < 4)
            throw std::invalid_argument("invalid shared height grid");
        cache->z = std::make_shared<Bicubic>(height_grid, *height_bounds);
    }
    if (!offset_grid.empty()) {
        if (!height_bounds || offset_grid.type() != CV_64FC2 || offset_grid.rows < 4 ||
            offset_grid.cols < 4)
            throw std::invalid_argument("invalid shared offset grid");
        std::vector<cv::Mat> parts;
        cv::split(offset_grid, parts);
        cache->dx = std::make_shared<Bicubic>(parts[0], *height_bounds);
        cache->dy = std::make_shared<Bicubic>(parts[1], *height_bounds);
    }
    cache->one_grid = sameGrid(cache->z, cache->dx) && sameGrid(cache->z, cache->dy) &&
                      sameGrid(cache->dx, cache->dy);
    cache_ = std::move(cache);
}
std::array<double, 2> PageModel::profile(double u) const {
    if (cache_ && sameBits(cache_->shape.bend, bend_rate)) {
        const auto &arc = cache_->arc;
        if ((u < -.5 || u > .5) && arc && sameBits(arc->shape[0], curvature) &&
            sameBits(arc->shape[1], skew) && sameBits(arc->shape[2], bend_rate))
            return continuedProfile(arc->edges[u > .5 ? 1 : 0], u);
        return broadProfile(cache_->shape, curvature, skew, u);
    }
    return broadProfile(ShapeTerms(bend_rate), curvature, skew, u);
}
double PageModel::depth(double u) const { return profile(u)[0]; }
double PageModel::slope(double u) const { return profile(u)[1]; }
std::array<double, 2> PageModel::cross(double u) const {
    double uc = clamp(u, -.5, .5), z = std::fma(twist, uc, taper * std::fma(uc, uc, -.25)),
           d = std::fma(2 * taper, uc, twist);
    return {std::fma(d, u - uc, z), d};
}
namespace {
cv::Vec3d surfaceAt(double v, const std::array<double, 2> &cross_terms,
                    const std::array<double, 2> &profile_terms, const cv::Vec3d &relief) {
    return {std::fma(v, cross_terms[0], profile_terms[0]) + relief[0],
            std::fma(v, cross_terms[1], profile_terms[1]) + relief[1], cross_terms[0] + relief[2]};
}
} // namespace
cv::Vec3d PageModel::surface(double u, double v) const {
    auto cross_terms = cross(u);
    auto profile_terms = profile(u);
    cv::Vec3d relief = cache_->z ? cache_->z->value(u, v) : cv::Vec3d(0, 0, 0);
    return surfaceAt(v, cross_terms, profile_terms, relief);
}
std::array<cv::Vec3d, 3> PageModel::embedding(double u, double v) const {
    const auto &z_spline = cache_->z, &dx_spline = cache_->dx, &dy_spline = cache_->dy;
    std::optional<Bicubic::Place> at;
    if (cache_->one_grid)
        if (const auto &any = z_spline ? z_spline : dx_spline ? dx_spline : dy_spline)
            at = any->place(u, v);
    const auto valueOf = [&](const std::shared_ptr<Bicubic> &spline) {
        return !spline ? cv::Vec3d(0, 0, 0) : at ? spline->value(*at) : spline->value(u, v);
    };
    auto z = surfaceAt(v, cross(u), profile(u), valueOf(z_spline));
    auto dx = valueOf(dx_spline), dy = valueOf(dy_spline);
    return {cv::Vec3d(u + dx[0], v + dy[0], z[0]), cv::Vec3d(1 + dx[1], dy[1], z[1]),
            cv::Vec3d(dx[2], 1 + dy[2], z[2])};
}
cv::Vec3d PageModel::position(double u, double v) const {
    auto cross_terms = cross(u);
    auto profile_terms = profile(u);
    const auto &z_spline = cache_->z, &dx_spline = cache_->dx, &dy_spline = cache_->dy;
    const Bicubic *first = z_spline    ? z_spline.get()
                           : dx_spline ? dx_spline.get()
                                       : dy_spline.get();
    std::optional<Bicubic::Spot> where;
    std::optional<Bicubic::Place> at;
    if (cache_->one_grid && first)
        where = first->spot(u, v);
    const auto valueOf = [&](const std::shared_ptr<Bicubic> &spline) {
        if (!spline)
            return 0.;
        if (!where)
            return spline->valueOnly(u, v);
        if (!where->inside && !at)
            at = first->place(u, v);
        return spline->valueOnly(*where, u, v, at ? &*at : nullptr);
    };
    const double relief = valueOf(z_spline);
    const double z = std::fma(v, cross_terms[0], profile_terms[0]) + relief;
    const double dx = valueOf(dx_spline), dy = valueOf(dy_spline);
    return cv::Vec3d(u + dx, v + dy, z);
}
double PageModel::arc(double u) const {
    const auto &table = *cache_->arc;
    if (u < table.u.front())
        return std::fma(u - table.u.front(), table.left_metric, table.s.front());
    if (u > table.u.back())
        return std::fma(u - table.u.back(), table.right_metric, table.s.back());
    return interp(u, table.u, table.s, table.u_cells);
}
double PageModel::unarc(double s) const {
    const auto &table = *cache_->arc;
    if (s < table.s.front())
        return table.u.front() + (s - table.s.front()) / table.left_metric;
    if (s > table.s.back())
        return table.u.back() + (s - table.s.back()) / table.right_metric;
    return interp(s, table.s, table.u, table.s_cells);
}
PageModel::ForwardTables PageModel::forwardTables() const {
    const auto &arc = *cache_->arc;
    ForwardTables tables{arc.u, arc.s, arc.left_metric, arc.right_metric, {}, {}, {}};
    const auto terms =
        cache_ && sameBits(cache_->shape.bend, bend_rate) ? cache_->shape : ShapeTerms(bend_rate);
    tables.series_terms = std::abs(terms.bend) < .10 ? terms.term_count : 0;
    tables.coefficients = terms.coefficients;
    tables.edges = terms.edges;
    tables.cosh_half = terms.cosh_half;
    tables.sinh_half = terms.sinh_half;
    tables.k2 = terms.k2;
    tables.k3 = terms.k3;
    const auto cells = [](const std::shared_ptr<Bicubic> &spline, std::vector<double> &values) {
        if (spline)
            for (const auto &cell : spline->cells)
                for (int j = 0; j < 4; ++j)
                    for (int i = 0; i < 4; ++i)
                        values.push_back(cell(j, i));
    };
    cells(cache_->z, tables.z);
    cells(cache_->dx, tables.dx);
    cells(cache_->dy, tables.dy);
    return tables;
}
namespace {
double radialNormalizer(cv::Point2d principal) {
    return std::max(1., 2 * std::max(principal.x, principal.y));
}
bool pastRadialFold(double distorted_squared, double radial) {
    return radial < 0 && 27 * -radial * distorted_squared > 4;
}
double radialMiss(double radius, double distorted, double radial) {
    return std::fma(radius, std::fma(radial * radius, radius, 1.), -distorted);
}
double undistortedRadius(double distorted, double radial) {
    if (!std::isfinite(distorted) || pastRadialFold(distorted * distorted, radial))
        return nan;
    double radius = distorted;
    for (int i = 0; i < 100; ++i) {
        const double slope = std::fma(3 * radial * radius, radius, 1.);
        if (!(slope > 0))
            return nan;
        const double step = radialMiss(radius, distorted, radial) / slope;
        radius -= step;
        if (!(std::abs(step) > 4 * std::numeric_limits<double>::epsilon() * radius))
            break;
    }
    if (!std::isfinite(radius) || radius < 0 ||
        !(std::abs(radialMiss(radius, distorted, radial)) <= 1e-12 * std::max(1., distorted)))
        return nan;
    return radius;
}
cv::Point2d undistortedPoint(cv::Point2d distorted, double radial) {
    const double squared = dot2(distorted, distorted);
    if (pastRadialFold(squared, radial))
        return {nan, nan};
    auto point = distorted;
    for (int i = 0; i < 8; ++i) {
        const auto next = distorted * (1. / std::fma(radial, dot2(point, point), 1.));
        if (next == point)
            break;
        point = next;
    }
    const double radius = std::sqrt(squared);
    if (std::abs(radialMiss(std::sqrt(dot2(point, point)), radius, radial)) <=
        1e-9 * std::max(1., radius))
        return point;
    return radius > 0 ? distorted * (undistortedRadius(radius, radial) / radius) : distorted;
}
cv::Vec3d viewingRay(const PageModel &model, cv::Point2d point) {
    const double normalizer = radialNormalizer(model.principal);
    auto distorted = (point - model.principal) * (1. / normalizer), undistorted = distorted;
    if (model.radial != 0)
        undistorted = undistortedPoint(distorted, model.radial);
    auto ideal = undistorted * normalizer;
    double ry = ideal.y / (model.focal * model.aspect),
           rx = std::fma(-model.camera_skew, ry, ideal.x / model.focal);
    return {rx, ry, 1};
}
} // namespace

cv::Point2d PageModel::surfaceToImage(cv::Point2d uv) const {
    auto world = position(uv.x, uv.y);
    auto camera = matrixVectorProduct(rotation, world) + translation;
    if (camera[2] <= 1e-5)
        return {nan, nan};
    double x = camera[0] / camera[2], y = camera[1] / camera[2];
    cv::Point2d out{std::fma(camera_skew, y, x) * focal, aspect * y * focal};
    double normalizer = radialNormalizer(principal);
    double factor = 1 + radial * dot2(out, out) / (normalizer * normalizer);
    return principal + out * factor;
}
cv::Point2d PageModel::imageToSurface(cv::Point2d point) const {
    if (!finite(point))
        return {nan, nan};
    auto ray = matrixVectorProduct(rotation.t(), viewingRay(*this, point)),
         origin = -matrixVectorProduct(rotation.t(), translation);
    if (!std::isfinite(ray[0]) || !std::isfinite(ray[1]) || !std::isfinite(ray[2]))
        return {nan, nan};
    double dz = ray[2];
    if (std::abs(dz) < 1e-8)
        dz = std::copysign(1e-8, dz);
    const double step_limit = 2 * std::abs(translation[2]);
    struct Height {
        double error, derivative;
    };
    const auto height = [&](double distance) {
        const double u = std::fma(distance, ray[0], origin[0]),
                     v = std::fma(distance, ray[1], origin[1]);
        const auto z = surface(u, v);
        return Height{std::fma(distance, ray[2], origin[2]) - z[0],
                      std::fma(-z[2], ray[1], std::fma(-z[1], ray[0], ray[2]))};
    };
    const auto solve = [&](bool damped) {
        double distance = -origin[2] / dz;
        auto current = height(distance);
        for (int i = 0; i < (damped ? 40 : 14) && !(std::abs(current.error) < 1e-11); ++i) {
            double derivative = current.derivative;
            if (std::abs(derivative) < 1e-7)
                derivative = std::copysign(1e-7, derivative);
            double step = clamp(current.error / derivative, -step_limit, step_limit);
            if (!damped) {
                distance -= step;
                current = height(distance);
                continue;
            }
            bool improved = false;
            for (int halving = 0; halving <= 20 && !improved; ++halving, step *= .5) {
                const auto next = height(distance - step);
                if (std::abs(next.error) < std::abs(current.error)) {
                    distance -= step;
                    current = next;
                    improved = true;
                }
            }
            if (!improved)
                break;
        }
        cv::Point2d uv{std::fma(distance, ray[0], origin[0]),
                       std::fma(distance, ray[1], origin[1])};
        double residual = current.error;
        if (cache_->dx) {
            auto frame = embedding(uv.x, uv.y);
            cv::Vec3d error = frame[0] - origin - distance * ray;
            for (int i = 0; i < (damped ? 20 : 7); ++i) {
                if (std::max({std::abs(error[0]), std::abs(error[1]), std::abs(error[2])}) < 1e-11)
                    break;
                const cv::Vec3d c0 = frame[1], c1 = frame[2], c2 = -ray;
                const cv::Vec3d n0 = c1.cross(c2), n1 = c2.cross(c0), n2 = c0.cross(c1);
                const double det = c0.dot(n0);
                if (std::abs(det) < 1e-15)
                    return cv::Point2d(nan, nan);
                const double inv_det = 1. / det;
                cv::Vec3d step(error.dot(n0) * inv_det, error.dot(n1) * inv_det,
                               error.dot(n2) * inv_det);
                if (!damped) {
                    uv.x -= clamp(step[0], -.25, .25);
                    uv.y -= clamp(step[1], -.25, .25);
                    distance -= clamp(step[2], -step_limit, step_limit);
                    frame = embedding(uv.x, uv.y);
                    error = frame[0] - origin - distance * ray;
                    continue;
                }
                const double shortened = std::min({.25 / std::abs(step[0]), .25 / std::abs(step[1]),
                                                   step_limit / std::abs(step[2])});
                if (shortened < 1.)
                    step *= shortened;
                const double mismatch = cv::norm(error);
                bool improved = false;
                for (int halving = 0; halving <= 20 && !improved; ++halving, step *= .5) {
                    const cv::Point2d next(uv.x - step[0], uv.y - step[1]);
                    const double next_distance = distance - step[2];
                    const auto next_frame = embedding(next.x, next.y);
                    const cv::Vec3d next_error = next_frame[0] - origin - next_distance * ray;
                    if (cv::norm(next_error) < mismatch) {
                        uv = next;
                        distance = next_distance;
                        frame = next_frame;
                        error = next_error;
                        improved = true;
                    }
                }
                if (!improved)
                    break;
            }
            residual = cv::norm(error);
        }
        if (distance > 0 && std::abs(residual) <= 1e-5 && finite(uv))
            return uv;
        return cv::Point2d(nan, nan);
    };
    for (const bool damped : {false, true})
        if (const auto found = solve(damped); finite(found))
            return found;
    const auto crossing = [&](double along) {
        const cv::Vec2d target(std::fma(along, ray[0], origin[0]),
                               std::fma(along, ray[1], origin[1]));
        cv::Point2d at(target[0], target[1]);
        auto frame = embedding(at.x, at.y);
        cv::Vec2d error(frame[0][0] - target[0], frame[0][1] - target[1]);
        const auto converged = [&] {
            return std::max(std::abs(error[0]), std::abs(error[1])) < 1e-12;
        };
        for (int i = 0; i < 40 && !converged(); ++i) {
            const cv::Matx22d jacobian(frame[1][0], frame[2][0], frame[1][1], frame[2][1]);
            cv::Vec2d step = jacobian.solve(error, cv::DECOMP_LU);
            bool improved = false;
            for (int halving = 0; halving <= 20 && !improved; ++halving, step *= .5) {
                const cv::Point2d next(at.x - step[0], at.y - step[1]);
                const auto next_frame = embedding(next.x, next.y);
                const cv::Vec2d next_error(next_frame[0][0] - target[0],
                                           next_frame[0][1] - target[1]);
                if (cv::norm(next_error) < cv::norm(error)) {
                    at = next;
                    frame = next_frame;
                    error = next_error;
                    improved = true;
                }
            }
            if (!improved)
                break;
        }
        return std::make_pair(at,
                              converged() ? std::fma(along, ray[2], origin[2]) - frame[0][2] : nan);
    };
    const double reach = 2 * step_limit;
    constexpr int samples = 256;
    double low = 0., low_error = crossing(low).second;
    for (int k = 1; k <= samples; ++k) {
        const double high = reach * k / samples, high_error = crossing(high).second;
        if (std::isfinite(low_error) && std::isfinite(high_error) &&
            (high_error == 0. || (low_error < 0.) != (high_error < 0.))) {
            double a = low, b = high;
            for (int i = 0; i < 64; ++i) {
                const double middle = (a + b) * .5, error = crossing(middle).second;
                if (!std::isfinite(error))
                    break;
                ((error < 0.) == (low_error < 0.) ? a : b) = middle;
            }
            const double along = (a + b) * .5;
            const auto [at, error] = crossing(along);
            if (along > 0 && std::abs(error) <= 1e-5 && finite(at))
                return at;
            break;
        }
        low = high;
        low_error = high_error;
    }
    return {nan, nan};
}
cv::Point2d PageModel::forward(cv::Point2d point) const {
    const auto tilt = tiltTerms(cache_->tilt, axis_tilt);
    double c = tilt.cosine, s = tilt.sine;
    return surfaceToImage(
        {unarc(std::fma(point.x, c, point.y * s)), std::fma(-point.x, s, point.y * c)});
}
cv::Point2d PageModel::inverse(cv::Point2d point) const {
    return flattenSurface(imageToSurface(point));
}
cv::Point2d PageModel::flattenSurface(cv::Point2d uv) const {
    if (!finite(uv))
        return {nan, nan};
    const auto tilt = tiltTerms(cache_->tilt, axis_tilt);
    double s = arc(uv.x), cosine = tilt.cosine, sine = tilt.sine;
    return {std::fma(s, cosine, -uv.y * sine), std::fma(s, sine, uv.y * cosine)};
}
std::vector<cv::Point2d> PageModel::forward(const std::vector<cv::Point2d> &points) const {
    return mapPoints(points, [this](cv::Point2d point) { return forward(point); });
}
std::vector<cv::Point2d> PageModel::inverse(const std::vector<cv::Point2d> &points) const {
    return mapPoints(points, [this](cv::Point2d point) { return inverse(point); });
}
std::pair<std::vector<cv::Point2d>, std::vector<cv::Point2d>>
PageModel::inverseWithSurface(const std::vector<cv::Point2d> &points) const {
    auto surface = imageToSurface(points);
    auto flat = mapPoints(surface, [this](cv::Point2d uv) { return flattenSurface(uv); });
    return {std::move(flat), std::move(surface)};
}
std::vector<cv::Point2d> PageModel::surfaceToImage(const std::vector<cv::Point2d> &points) const {
    return mapPoints(points, [this](cv::Point2d uv) { return surfaceToImage(uv); });
}
std::vector<cv::Point2d> PageModel::imageToSurface(const std::vector<cv::Point2d> &points) const {
    return mapPoints(points, [this](cv::Point2d point) { return imageToSurface(point); });
}
PageModel flatPage(const PageModel &model) {
    auto flat = model;
    flat.curvature = flat.skew = flat.bend_rate = flat.radial = flat.twist = flat.taper = 0.;
    flat.height_grid = cv::Mat();
    flat.offset_grid = cv::Mat();
    flat.height_bounds.reset();
    flat.rebuild();
    const auto &bounds = model.music_bounds;
    const cv::Point2d centre((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2),
        reach((bounds[2] - bounds[0]) * .6, (bounds[3] - bounds[1]) * .6);
    constexpr int steps = 16;
    std::vector<cv::Point2d> page, image;
    for (int row = 0; row <= steps; ++row)
        for (int column = 0; column <= steps; ++column) {
            const cv::Point2d point(std::fma(reach.x, 2. * column / steps - 1, centre.x),
                                    std::fma(reach.y, 2. * row / steps - 1, centre.y));
            const auto seen = model.forward(point);
            if (finite(seen)) {
                page.push_back(point);
                image.push_back(seen);
            }
        }
    flat.diagnostics["correction"] = "perspective";
    for (const char *shape : {"curvature", "skew", "bend_rate", "radial", "twist", "taper"})
        if (flat.diagnostics.contains(shape))
            flat.diagnostics[shape] = 0.;
    if (page.size() < 12)
        return flat;
    cv::Point2d middle;
    for (const auto &point : image)
        middle += point * (1. / image.size());
    double spread = 0.;
    for (const auto &point : image)
        spread = std::max(spread, cv::norm(point - middle));
    if (!(spread > 0))
        return flat;
    cv::Vec3d turn;
    cv::Rodrigues(model.rotation, turn);
    const auto posed = [&](const std::vector<double> &x) {
        auto candidate = flat;
        candidate.rotation = geometry_math::rotationFromVector({x[0], x[1], x[2]});
        candidate.translation = {x[3], x[4], std::exp(x[5])};
        candidate.focal = std::exp(x[6]);
        return candidate;
    };
    const auto residual = [&](const std::vector<double> &x) {
        const auto candidate = posed(x);
        std::vector<double> values;
        values.reserve(2 * page.size());
        for (std::size_t i = 0; i < page.size(); ++i) {
            const auto seen = candidate.forward(page[i]);
            const auto error = finite(seen) ? (seen - image[i]) * (1. / spread) : cv::Point2d(1, 1);
            values.push_back(error.x);
            values.push_back(error.y);
        }
        return values;
    };
    const std::vector<double> start{turn[0],
                                    turn[1],
                                    turn[2],
                                    model.translation[0],
                                    model.translation[1],
                                    std::log(model.translation[2]),
                                    std::log(model.focal)};
    const double unbounded = std::numeric_limits<double>::infinity();
    const auto fit = leastSquares(residual, start, std::vector<double>(7, -unbounded),
                                  std::vector<double>(7, unbounded));
    if (!usableFit(fit, start.size()))
        return flat;
    auto result = posed(fit.parameters);
    double squared = 0.;
    for (const auto value : residual(fit.parameters))
        squared += value * value;
    result.diagnostics["flat_fit_rms_px"] = std::sqrt(squared / page.size()) * spread;
    return result;
}

namespace {
PageModel withGrid(const PageModel &base, const Eigen::VectorXd &values, int ny, int nx,
                   const std::array<double, 4> &bounds) {
    PageModel model = base;
    model.height_grid = cv::Mat(ny, nx, CV_64F);
    model.offset_grid = cv::Mat(ny, nx, CV_64FC2);
    model.height_bounds = bounds;
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            int i = 3 * (y * nx + x);
            model.offset_grid.at<cv::Vec2d>(y, x) = {values[i], values[i + 1]};
            model.height_grid.at<double>(y, x) = values[i + 2];
        }
    model.rebuild();
    return model;
}
double reliefStrain(const PageModel &model, const std::array<double, 4> &bounds) {
    double worst = 0;
    const auto us = linspace(bounds[0], bounds[2], 35);
    const auto vs = linspace(bounds[1], bounds[3], 39);
    std::array<std::array<double, 2>, 35> crosses;
    std::array<double, 35> slopes;
    for (int i = 0; i < 35; ++i) {
        crosses[i] = model.cross(us[i]);
        slopes[i] = model.slope(us[i]);
    }
    for (double v : vs)
        for (int i = 0; i < 35; ++i) {
            const double u = us[i];
            const auto &cross = crosses[i];
            const double zu = slopes[i] + v * cross[1], zv = cross[0];
            const double b00 = 1. + zu * zu, b01 = zu * zv, b11 = 1. + zv * zv;
            const double inv_b = 1. / (b00 * b11 - b01 * b01);
            const auto frame = model.embedding(u, v);
            const double a00 = frame[1].dot(frame[1]), a01 = frame[1].dot(frame[2]),
                         a11 = frame[2].dot(frame[2]);
            const double r00 = (b11 * a00 - b01 * a01) * inv_b,
                         r01 = (b11 * a01 - b01 * a11) * inv_b,
                         r10 = (-b01 * a00 + b00 * a01) * inv_b,
                         r11 = (-b01 * a01 + b00 * a11) * inv_b;
            const double trace = r00 + r11, det = r00 * r11 - r01 * r10,
                         disc = std::sqrt(std::max(0., trace * trace - 4 * det));
            for (double eigenvalue : {(trace - disc) / 2, (trace + disc) / 2})
                worst = std::max(worst, std::abs(std::sqrt(std::max(0., eigenvalue)) - 1));
        }
    return worst;
}
template <class Selected>
std::array<double, 4> boundingBox(const std::vector<cv::Point2d> &points,
                                  const Selected &selected) {
    std::array<double, 4> bounds{1e100, 1e100, -1e100, -1e100};
    for (size_t i = 0; i < points.size(); ++i)
        if (selected(static_cast<int>(i))) {
            bounds[0] = std::min(bounds[0], points[i].x);
            bounds[1] = std::min(bounds[1], points[i].y);
            bounds[2] = std::max(bounds[2], points[i].x);
            bounds[3] = std::max(bounds[3], points[i].y);
        }
    return bounds;
}
bool tooNarrow(const std::array<double, 4> &bounds) {
    return bounds[2] - bounds[0] < .1 || bounds[3] - bounds[1] < .1;
}
Eigen::MatrixXd reliefPenalty(int ny, int nx, const std::array<double, 4> &bounds, double scale,
                              double smoothness) {
    const int count = nx * ny, dim = count * 3;
    double du = (bounds[2] - bounds[0]) / (nx - 1), dv = (bounds[3] - bounds[1]) / (ny - 1);
    std::vector<Eigen::RowVectorXd> rows;
    for (int i = 0; i < count; ++i) {
        auto row = Eigen::RowVectorXd::Zero(count).eval();
        row[i] = .035;
        rows.push_back(row);
    }
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx - 1; ++x) {
            auto row = Eigen::RowVectorXd::Zero(count).eval();
            row[y * nx + x] = -.10 / du;
            row[y * nx + x + 1] = .10 / du;
            rows.push_back(row);
        }
    for (int y = 0; y < ny - 1; ++y)
        for (int x = 0; x < nx; ++x) {
            auto row = Eigen::RowVectorXd::Zero(count).eval();
            row[y * nx + x] = -.10 / dv;
            row[(y + 1) * nx + x] = .10 / dv;
            rows.push_back(row);
        }
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx - 2; ++x) {
            auto row = Eigen::RowVectorXd::Zero(count).eval();
            row[y * nx + x] = .0025 / (du * du);
            row[y * nx + x + 1] = -.005 / (du * du);
            row[y * nx + x + 2] = .0025 / (du * du);
            rows.push_back(row);
        }
    for (int y = 0; y < ny - 2; ++y)
        for (int x = 0; x < nx; ++x) {
            auto row = Eigen::RowVectorXd::Zero(count).eval();
            row[y * nx + x] = .0025 / (dv * dv);
            row[(y + 1) * nx + x] = -.005 / (dv * dv);
            row[(y + 2) * nx + x] = .0025 / (dv * dv);
            rows.push_back(row);
        }
    Eigen::MatrixXd penalty = Eigen::MatrixXd::Zero(rows.size() * 3, dim);
    for (size_t r = 0; r < rows.size(); ++r)
        for (int k = 0; k < count; ++k)
            for (int c = 0; c < 3; ++c)
                penalty(r * 3 + c, k * 3 + c) = rows[r][k] * scale * smoothness;
    return penalty;
}
constexpr int strain_directions = 8;
std::array<double, 2> strainDirection(int a) {
    const double angle = pi * a / strain_directions;
    return {fit_math::cos(angle), fit_math::sin(angle)};
}
Eigen::MatrixXd flatStrainOperator(const PageModel &base, const std::vector<cv::Point2d> &samples,
                                   const Eigen::MatrixXd &basis_u, const Eigen::MatrixXd &basis_v,
                                   int count) {
    const int sample_count = static_cast<int>(samples.size());
    Eigen::MatrixXd strain_operator =
        Eigen::MatrixXd::Zero(sample_count * strain_directions, count * 3);
    for (int j = 0; j < sample_count; ++j) {
        auto s = base.surface(samples[j].x, samples[j].y);
        double zu = s[1], zv = s[2], eu = 1 + zu * zu, ev = 1 + zv * zv, shear = std::sqrt(eu * ev);
        for (int a = 0; a < strain_directions; ++a) {
            const auto [ca, sa] = strainDirection(a);
            for (int k = 0; k < count; ++k) {
                const double bu = basis_u(j, k), bv = basis_v(j, k);
                strain_operator(a * sample_count + j, 3 * k) =
                    ca * ca * bu / eu + ca * sa * bv / shear;
                strain_operator(a * sample_count + j, 3 * k + 1) =
                    sa * sa * bv / ev + ca * sa * bu / shear;
                strain_operator(a * sample_count + j, 3 * k + 2) =
                    ca * ca * bu * zu / eu + sa * sa * bv * zv / ev +
                    ca * sa * (bv * zu + bu * zv) / shear;
            }
        }
    }
    return strain_operator;
}
Eigen::MatrixXd verticalProfileLift(int ny, int nx) {
    Eigen::MatrixXd lift = Eigen::MatrixXd::Zero(3 * ny * nx, 2 * ny);
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            lift(3 * (y * nx + x) + 1, 2 * y) = 1.;
            lift(3 * (y * nx + x) + 2, 2 * y + 1) = 1.;
        }
    return lift;
}
Eigen::VectorXd leastSquaresSolution(const Eigen::MatrixXd &design,
                                     const Eigen::VectorXd &response) {
    Eigen::MatrixXd normal = Eigen::MatrixXd::Zero(design.cols(), design.cols());
    normal.selfadjointView<Eigen::Lower>().rankUpdate(design.transpose());
    const Eigen::LLT<Eigen::MatrixXd, Eigen::Lower> factor(normal);
    if (factor.info() != Eigen::Success)
        return design.colPivHouseholderQr().solve(response);
    Eigen::VectorXd solution = factor.solve(design.transpose() * response);
    solution += factor.solve(design.transpose() * (response - design * solution));
    return solution;
}
struct MeshCandidate {
    int ny, nx;
    double smoothness;
    bool vertical_profile;
    bool exact_strain;
    bool fine = false;
};

bool flatter(double before, double after, double share) {
    return before - after > .10 && after < before * (1. - share);
}
bool rendersWhole(const PageModel &model, cv::Size size) {
    return detail::visible(model, size) && detail::coverage(model, size) == detail::Coverage::whole;
}
} // namespace

PageModel fitRelief(const PageModel &base, const std::vector<cv::Point2d> &points,
                    const std::vector<int> &line_ids, const std::vector<int> &axes,
                    cv::Size image_size, const std::vector<double> &target_coordinates,
                    const std::vector<uint8_t> &validation_mask, bool force,
                    const FitCheckpoint &checkpoint, bool detailed) {
    const detail::FitCheckpoints check(checkpoint);
    check();
    const int n = static_cast<int>(points.size());
    if (line_ids.size() != points.size() || axes.size() != points.size())
        throw std::invalid_argument("relief constraints have inconsistent sizes");
    std::set<int> labels(line_ids.begin(), line_ids.end());
    if (n < 120 || labels.size() < 3)
        return base;
    std::map<int, int> remap;
    int group_count = 0;
    for (int id : labels)
        remap[id] = group_count++;
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i)
        ids[i] = remap[line_ids[i]];
    std::vector<double> targets =
        target_coordinates.empty() ? std::vector<double>(n, nan) : target_coordinates;
    if (targets.size() != points.size())
        throw std::invalid_argument("relief targets have inconsistent size");
    auto [flat_base, surf_base] = base.inverseWithSurface(points);
    for (int i = 0; i < n; ++i)
        if (!finite(flat_base[i]) || !finite(surf_base[i]))
            return base;
    std::array<double, 4> bounds = boundingBox(surf_base, [](int) { return true; });
    if (tooNarrow(bounds))
        return base;
    std::vector<uint8_t> validation =
        validation_mask.empty() ? std::vector<uint8_t>(n, 0) : validation_mask;
    if (validation.size() != points.size())
        throw std::invalid_argument("relief validation mask has inconsistent size");
    if (validation_mask.empty()) {
        std::vector<int> seen(group_count);
        for (int i = 0; i < n; ++i)
            validation[i] = (seen[ids[i]]++ % 4) == 2;
    }
    std::vector<int> train, test;
    for (int i = 0; i < n; ++i)
        (validation[i] ? test : train).push_back(i);
    if (test.size() < 50 || train.size() < 100)
        return base;
    double scale = base.pixel_scale;
    std::vector<std::vector<int>> members(group_count), training_members(group_count);
    for (int i = 0; i < n; ++i) {
        members[ids[i]].push_back(i);
        if (!validation[i])
            training_members[ids[i]].push_back(i);
    }
    bounds = boundingBox(surf_base, [&](int i) { return !training_members[ids[i]].empty(); });
    if (tooNarrow(bounds))
        return base;
    auto residual = [&](const PageModel &model, const std::vector<int> &indices) {
        std::vector<cv::Point2d> sample;
        for (int i : indices)
            sample.push_back(points[i]);
        auto flat = model.inverse(sample);
        std::vector<std::vector<double>> free_coordinates(group_count);
        for (size_t j = 0; j < indices.size(); ++j) {
            int i = indices[j];
            if (!std::isfinite(targets[i]))
                free_coordinates[ids[i]].push_back(axes[i] ? flat[j].y : flat[j].x);
        }
        std::vector<double> centers(group_count);
        for (int g = 0; g < group_count; ++g)
            centers[g] = median(free_coordinates[g]);
        std::vector<double> out;
        for (size_t j = 0; j < indices.size(); ++j) {
            int i = indices[j];
            double value = axes[i] ? flat[j].y : flat[j].x,
                   desired = std::isfinite(targets[i]) ? targets[i] : centers[ids[i]];
            out.push_back((value - desired) * scale);
        }
        return out;
    };
    std::vector<int> vertical_count(group_count);
    std::set<int> horizontal;
    for (int i = 0; i < n; ++i) {
        if (axes[i] == 0)
            vertical_count[ids[i]]++;
        else
            horizontal.insert(ids[i]);
    }
    bool dense_vertical = std::count_if(vertical_count.begin(), vertical_count.end(),
                                        [](int count) { return count >= 80; }) >= 2;
    bool local = dense_vertical && horizontal.size() < 30;

    auto groupScores = [&](const std::vector<double> &errors) {
        std::vector<double> total(group_count), count(group_count);
        for (size_t k = 0; k < errors.size(); ++k) {
            int g = ids[test[k]];
            double r = pseudoHuber(errors[k], 1.5);
            total[g] += r * r;
            count[g]++;
        }
        for (int g = 0; g < group_count; ++g)
            total[g] = count[g] ? std::sqrt(total[g] / count[g]) : 0.;
        return total;
    };
    auto combinedScore = [&](const std::vector<double> &errors, const std::vector<double> &group) {
        double sum = 0;
        for (double error : errors) {
            if (!std::isfinite(error))
                return std::numeric_limits<double>::infinity();
            double r = pseudoHuber(error, 1.5);
            sum += r * r;
        }
        double mean = sum / errors.size();
        if (dense_vertical) {
            double worst = 0;
            for (int g = 0; g < group_count; ++g)
                if (vertical_count[g] >= 40)
                    worst = std::max(worst, group[g] * group[g]);
            mean = .5 * (mean + worst);
        }
        return std::sqrt(mean);
    };
    auto preservationError = [&](const std::vector<double> &errors) {
        std::vector<double> values;
        for (size_t j = 0; j < test.size(); ++j)
            if (training_members[ids[test[j]]].empty())
                values.push_back(std::abs(errors[j]));
        return values.empty() ? 0. : detail::finiteInterpolatedQuantile(values, .95);
    };
    const double end_reach = .1 * (bounds[2] - bounds[0]);
    auto endScore = [&, &surf_base = surf_base](const std::vector<double> &errors) {
        double sum = 0;
        int count = 0;
        for (size_t k = 0; k < errors.size(); ++k) {
            const double u = surf_base[test[k]].x;
            if (u < bounds[0] + end_reach || u > bounds[2] - end_reach) {
                const double r = pseudoHuber(errors[k], 1.5);
                sum += r * r;
                count++;
            }
        }
        return count ? std::sqrt(sum / count) : 0.;
    };
    struct ValidationScores {
        std::vector<double> groups;
        double score, preservation, ends;
    };
    auto validationScores = [&](const PageModel &model) {
        const auto errors = residual(model, test);
        auto groups = groupScores(errors);
        const double value = combinedScore(errors, groups),
                     preservation = preservationError(errors);
        return ValidationScores{std::move(groups), value, preservation, endScore(errors)};
    };
    const auto initial_validation = validationScores(base);
    double initial_preservation = initial_validation.preservation;
    const auto &initial_groups = initial_validation.groups;
    double initial_score = initial_validation.score, best_score = initial_score;
    auto verticalSidesPreserved = [&](const std::vector<double> &candidate_groups) {
        for (int g = 0; g < group_count; ++g)
            if (vertical_count[g] >= 40 &&
                candidate_groups[g] > initial_groups[g] + std::max(.25, .15 * initial_groups[g]))
                return false;
        return true;
    };
    auto contentPreserved = [&](double preservation) {
        return preservation <= std::max(initial_preservation * 1.3, initial_preservation + .5);
    };
    auto clearlyBetterThanBase = [&](double candidate_score) {
        return candidate_score < initial_score * .90 && initial_score - candidate_score > .15;
    };
    auto chosen_validation = initial_validation;
    PageModel chosen = base;
    bool selected = false;
    json selection = {
        {"base_validation_rms_px", initial_score},
        {"validation_points", test.size()},
        {"validation_metric", dense_vertical ? "balanced pseudo-Huber RMS with worst vertical group"
                                             : "pseudo-Huber RMS, 1.5 pixel transition"},
        {"forced_evaluation", force},
        {"selected", false},
        {"candidates", json::array()}};
    if (initial_score < .65 && !force) {
        chosen.diagnostics["crinkle_selection"] = selection;
        return chosen;
    }

    std::vector<double> border_weights(n, 1.), robust_scales(n, 1.5);
    if (dense_vertical) {
        int vertical_points = 0, horizontal_points = 0;
        for (int i = 0; i < n; ++i) {
            if (vertical_count[ids[i]] >= 40)
                vertical_points++;
            else if (axes[i] == 1)
                horizontal_points++;
        }
        double balance =
            std::sqrt(std::max(1., double(horizontal_points) / std::max(1, vertical_points)));
        for (int i = 0; i < n; ++i)
            if (vertical_count[ids[i]] >= 40) {
                border_weights[i] = balance;
                robust_scales[i] = 3.;
            }
    }
    if (local) {
        std::vector<int> all(n);
        std::iota(all.begin(), all.end(), 0);
        auto base_errors = residual(base, all);
        for (const auto &line : members) {
            double sum = 0;
            bool fixed = true, is_horizontal = true;
            for (int i : line) {
                sum += base_errors[i] * base_errors[i];
                fixed &= std::isfinite(targets[i]);
                is_horizontal &= axes[i] == 1;
            }
            if (fixed && is_horizontal && !line.empty()) {
                double weight =
                    clamp(std::sqrt(2 / std::max(.6, std::sqrt(sum / line.size()))), 1., 2.);
                for (int i : line)
                    border_weights[i] = weight;
            }
        }
    }

    std::vector<std::pair<int, int>> shapes{{4, 6}};
    if (horizontal.size() >= 30) {
        shapes.emplace_back(6, 8);
        if (dense_vertical || horizontal.size() >= 100)
            shapes.emplace_back(8, 10);
    } else if (dense_vertical) {
        shapes.emplace_back(8, 4);
        shapes.emplace_back(12, 4);
        shapes.emplace_back(16, 4);
    }
    std::vector<MeshCandidate> mesh_candidates;
    for (auto [ny, nx] : shapes)
        mesh_candidates.push_back({ny, nx, 1., false, false});
    if (dense_vertical)
        for (auto [ny, nx] : shapes)
            if (ny >= 6)
                mesh_candidates.push_back({ny, nx, .25, false, true});
    if (local)
        for (auto [ny, nx] : shapes)
            if (ny >= 8)
                mesh_candidates.push_back({ny, nx, .025, true, true});
    if (detailed && horizontal.size() >= 30) {
        mesh_candidates.push_back({4, 16, .6, false, true, true});
        mesh_candidates.push_back({6, 24, .5, false, true, true});
    }

    struct FittedCandidate {
        PageModel surface;
        double strain = 0.;
        ValidationScores validation;
        bool invertible = false;
    };
    std::vector<FittedCandidate> fitted(mesh_candidates.size());
    detail::parallelTasks(static_cast<int>(mesh_candidates.size()), [&](int candidate) {
        check();
        const auto [ny, nx, smoothness, vertical_profile, exact_strain, fine] =
            mesh_candidates[candidate];
        bool use_local = local || fine || (dense_vertical && exact_strain);
        int count = nx * ny, dim = count * 3;
        Eigen::VectorXd grid = Eigen::VectorXd::Zero(dim);
        auto current = withGrid(base, grid, ny, nx, bounds);
        const Eigen::MatrixXd penalty = reliefPenalty(ny, nx, bounds, scale, smoothness);
        std::vector<cv::Point2d> samples;
        int sample_count = 0;
        Eigen::MatrixXd basis_u, basis_v, strain_operator, reference_strain_operator;
        std::vector<std::array<double, strain_directions>> base_norms;
        if (use_local) {
            for (double v : linspace(bounds[1], bounds[3], 2 * ny + 1))
                for (double u : linspace(bounds[0], bounds[2], 2 * nx + 1))
                    samples.emplace_back(u, v);
            sample_count = static_cast<int>(samples.size());
            basis_u = reliefBasis(samples, bounds, ny, nx, 0);
            basis_v = reliefBasis(samples, bounds, ny, nx, 1);
            if (exact_strain) {
                strain_operator.resize(strain_directions * sample_count, dim);
                base_norms.resize(sample_count);
                for (int j = 0; j < sample_count; ++j) {
                    const auto base_frame = base.embedding(samples[j].x, samples[j].y);
                    for (int a = 0; a < strain_directions; ++a) {
                        const auto [ca, sa] = strainDirection(a);
                        base_norms[j][a] = cv::norm(base_frame[1] * ca + base_frame[2] * sa);
                    }
                }
            } else {
                strain_operator = flatStrainOperator(base, samples, basis_u, basis_v, count);
                reference_strain_operator = strain_operator;
            }
        }
        auto linearizeStrain = [&](const PageModel &surface) {
            Eigen::VectorXd values(strain_operator.rows());
            for (int j = 0; j < sample_count; ++j) {
                const auto current_frame = surface.embedding(samples[j].x, samples[j].y);
                for (int a = 0; a < strain_directions; ++a) {
                    const auto [ca, sa] = strainDirection(a);
                    const auto tangent = current_frame[1] * ca + current_frame[2] * sa;
                    const double normalizer = base_norms[j][a], length = cv::norm(tangent);
                    const double inv = 1. / std::max(1e-12, length * normalizer);
                    values[a * sample_count + j] = length / normalizer - 1.;
                    const int row_idx = a * sample_count + j;
                    for (int k = 0; k < count; ++k) {
                        const double coef = (ca * basis_u(j, k) + sa * basis_v(j, k)) * inv;
                        strain_operator(row_idx, 3 * k) = coef * tangent[0];
                        strain_operator(row_idx, 3 * k + 1) = coef * tangent[1];
                        strain_operator(row_idx, 3 * k + 2) = coef * tangent[2];
                    }
                }
            }
            return values;
        };
        std::vector<uint8_t> active(strain_operator.rows(), 0);
        const cv::Matx33d rt = base.rotation.t();
        std::vector<cv::Vec3d> world_rays(n);
        for (int i = 0; i < n; ++i)
            world_rays[i] = matrixVectorProduct(rt, viewingRay(base, points[i]));
        const double cos_t = std::cos(base.axis_tilt), sin_t = std::sin(base.axis_tilt);
        for (int iteration = 0; iteration < (exact_strain ? 10 : 4); ++iteration) {
            check();
            auto [flat, surface] = current.inverseWithSurface(points);
            bool valid = true;
            for (int i = 0; i < n; ++i)
                valid &= finite(flat[i]) && finite(surface[i]);
            if (!valid)
                break;
            Eigen::MatrixXd sensitivity(n, 3);
            for (int i = 0; i < n; ++i) {
                const auto frame = current.embedding(surface[i].x, surface[i].y);
                const cv::Vec3d c0 = frame[1], c1 = frame[2], c2 = -world_rays[i];
                const cv::Vec3d n0 = c1.cross(c2), n1 = c2.cross(c0);
                const double det = c0.dot(n0);
                const double ds_du = fit_math::hypot(1., current.slope(surface[i].x));
                const double g0 = axes[i] ? ds_du * sin_t : ds_du * cos_t;
                const double g1 = axes[i] ? cos_t : -sin_t;
                if (std::abs(det) > 1e-15) {
                    const double inv_det = -1. / det;
                    const cv::Vec3d w = (g0 * n0 + g1 * n1) * inv_det;
                    sensitivity(i, 0) = w[0];
                    sensitivity(i, 1) = w[1];
                    sensitivity(i, 2) = w[2];
                } else {
                    sensitivity(i, 0) = sensitivity(i, 1) = sensitivity(i, 2) = 0.;
                }
            }
            auto basis = reliefBasis(surface, bounds, ny, nx);
            Eigen::MatrixXd jacobian(n, dim);
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < count; ++k)
                    for (int c = 0; c < 3; ++c)
                        jacobian(i, 3 * k + c) = basis(i, k) * sensitivity(i, c) * scale;
            if (!jacobian.allFinite())
                break;
            Eigen::VectorXd error = Eigen::VectorXd::Zero(n);
            for (const auto &line : training_members) {
                if (line.empty())
                    continue;
                double mean = 0;
                bool fixed = true;
                Eigen::RowVectorXd mean_jacobian = Eigen::RowVectorXd::Zero(dim);
                for (int i : line) {
                    mean += axes[i] ? flat[i].y : flat[i].x;
                    mean_jacobian += jacobian.row(i);
                    fixed &= std::isfinite(targets[i]);
                }
                mean /= line.size();
                mean_jacobian /= line.size();
                for (int i : line) {
                    double value = axes[i] ? flat[i].y : flat[i].x;
                    error[i] = (value - (fixed ? targets[i] : mean)) * scale;
                    if (!fixed)
                        jacobian.row(i) -= mean_jacobian;
                }
            }
            Eigen::VectorXd stretch =
                use_local ? (exact_strain ? linearizeStrain(current)
                                          : (reference_strain_operator * grid).eval())
                          : Eigen::VectorXd::Zero(strain_operator.rows()).eval();
            if (use_local)
                for (int i = 0; i < stretch.size(); ++i)
                    active[i] |= std::abs(stretch[i]) > .020;
            int active_count = std::count(active.begin(), active.end(), 1);
            Eigen::MatrixXd design(train.size() + penalty.rows() + active_count, dim);
            Eigen::VectorXd response(design.rows());
            int row = 0;
            for (int i : train) {
                double weight =
                    std::sqrt(std::min(1., robust_scales[i] / std::max(std::abs(error[i]), 1e-6))) *
                    (std::isfinite(targets[i]) ? 6. : 1.) * border_weights[i];
                design.row(row) = jacobian.row(i) * weight;
                response[row++] = -error[i] * weight;
            }
            design.middleRows(row, penalty.rows()) = penalty;
            response.segment(row, penalty.rows()) = -penalty * grid;
            row += penalty.rows();
            if (active_count) {
                double strength = scale * 8;
                for (int i = 0; i < stretch.size(); ++i)
                    if (active[i]) {
                        design.row(row) = strain_operator.row(i) * strength;
                        response[row++] = (std::copysign(.020, stretch[i]) - stretch[i]) * strength;
                    }
            }
            Eigen::VectorXd change;
            if (vertical_profile) {
                const Eigen::MatrixXd lift = verticalProfileLift(ny, nx);
                Eigen::MatrixXd reduced = design * lift;
                change = lift * leastSquaresSolution(reduced, response);
            } else
                change = leastSquaresSolution(design, response);
            if (!change.allFinite())
                break;
            if (exact_strain) {
                auto objective = [&](const PageModel &surface,
                                     const Eigen::VectorXd &coefficients) {
                    double total = (penalty * coefficients).squaredNorm();
                    if (local || mesh_candidates[candidate].fine)
                        for (int j = 0; j < sample_count; ++j) {
                            const auto deformed = surface.embedding(samples[j].x, samples[j].y);
                            for (int a = 0; a < strain_directions; ++a) {
                                const auto [ca, sa] = strainDirection(a);
                                double directional_stretch =
                                    cv::norm(deformed[1] * ca + deformed[2] * sa) /
                                        base_norms[j][a] -
                                    1.;
                                double excess =
                                    std::max(0., std::abs(directional_stretch) - .020) * scale * 8;
                                total += excess * excess;
                            }
                        }
                    auto values = residual(surface, train);
                    for (size_t k = 0; k < values.size(); ++k) {
                        int i = train[k];
                        if (!std::isfinite(values[k]))
                            return std::numeric_limits<double>::infinity();
                        double r = pseudoHuber(values[k], robust_scales[i]) *
                                   (std::isfinite(targets[i]) ? 6. : 1.) * border_weights[i];
                        total += r * r;
                    }
                    return total;
                };
                double previous = objective(current, grid);
                bool improved = false;
                for (double step = 1.; step >= 1. / 128; step *= .5) {
                    Eigen::VectorXd trial = (grid + step * change).cwiseMax(-.045).cwiseMin(.045);
                    auto surface = withGrid(base, trial, ny, nx, bounds);
                    if (reliefStrain(surface, bounds) <= .03 &&
                        objective(surface, trial) < previous) {
                        grid = trial;
                        current = surface;
                        improved = true;
                        break;
                    }
                }
                if (!improved)
                    break;
            } else {
                grid = (grid + change).cwiseMax(-.045).cwiseMin(.045);
                current = withGrid(base, grid, ny, nx, bounds);
            }
            double strain = reliefStrain(current, bounds);
            if (use_local) {
                stretch = exact_strain ? linearizeStrain(current)
                                       : (reference_strain_operator * grid).eval();
                for (int i = 0; i < stretch.size(); ++i)
                    active[i] |= std::abs(stretch[i]) > .020;
            }
            double limit = use_local ? .25 : .03;
            if (strain > limit) {
                grid *= std::min(1., (use_local ? .20 : .029) / strain);
                current = withGrid(base, grid, ny, nx, bounds);
            }
        }
        double strain = reliefStrain(current, bounds);
        if (strain > .03) {
            grid *= .029 / strain;
            current = withGrid(base, grid, ny, nx, bounds);
            strain = reliefStrain(current, bounds);
        }
        auto validation = validationScores(current);
        const bool invertible = rendersWhole(current, image_size);
        check();
        fitted[candidate] = {std::move(current), strain, std::move(validation), invertible};
    });
    for (std::size_t candidate = 0; candidate < mesh_candidates.size(); ++candidate) {
        const auto [ny, nx, smoothness, vertical_profile, exact_strain, fine] =
            mesh_candidates[candidate];
        auto &[current, strain, candidate_validation, invertible] = fitted[candidate];
        double candidate_score = candidate_validation.score;
        const auto &candidate_groups = candidate_validation.groups;
        bool side_quality = !dense_vertical || verticalSidesPreserved(candidate_groups);
        double preservation = candidate_validation.preservation;
        bool content_preserved = contentPreserved(preservation);
        selection["candidates"].push_back(
            {{"validation_only_p95_px", preservation},
             {"validation_only_preserved", content_preserved},
             {"grid_shape", json::array({ny, nx})},
             {"smoothness_scale", smoothness},
             {"surface_family", vertical_profile ? "vertical extrusion" : "general mesh"},
             {"strain_linearization", exact_strain ? "current surface" : "conservative base prior"},
             {"validation_rms_px",
              std::isfinite(candidate_score) ? json(candidate_score) : json(nullptr)},
             {"end_validation_rms_px", candidate_validation.ends},
             {"maximum_added_strain", strain},
             {"invertible", invertible},
             {"vertical_sides_preserved", side_quality},
             {"group_validation_px", candidate_groups}});
        const bool better =
                       clearlyBetterThanBase(candidate_score) && candidate_score < best_score - .10,
                   flatter_ends = fine && candidate_score < best_score + .05 &&
                                  flatter(chosen_validation.ends, candidate_validation.ends, .25);
        if (invertible && side_quality && content_preserved && strain <= .03 &&
            (better || flatter_ends)) {
            chosen = current;
            chosen_validation = std::move(candidate_validation);
            best_score = candidate_score;
            selected = true;
        }
    }

    const bool lateral_document =
        local && base.diagnostics.value("mode", std::string()) == "document" &&
        base.diagnostics.value("reference_boundary", std::string()) == "printed border" &&
        std::abs(base.curvature) + std::abs(base.skew) + std::abs(base.twist) +
                std::abs(base.taper) + std::abs(base.axis_tilt) <
            1e-10;
    if (lateral_document) {
        PageModel lateral_best = chosen;
        auto lateral_validation = chosen_validation;
        double lateral_score = best_score;
        std::vector<PageModel> profile_seeds{base};
        if (!chosen.height_grid.empty())
            profile_seeds.push_back(chosen);
        for (std::size_t seed_index = 0; seed_index < profile_seeds.size(); ++seed_index) {
            const auto &profile_seed = profile_seeds[seed_index];
            const auto seed_flat = profile_seed.inverse(points);
            std::vector<int> vertical_train;
            std::array<double, 4> lateral_bounds{1e100, 1e100, -1e100, -1e100};
            for (int i = 0; i < n; ++i)
                if (axes[i] == 0 && vertical_count[ids[i]] >= 40 && std::isfinite(targets[i])) {
                    lateral_bounds[0] = std::min(lateral_bounds[0], targets[i]);
                    lateral_bounds[2] = std::max(lateral_bounds[2], targets[i]);
                    lateral_bounds[1] = std::min(lateral_bounds[1], seed_flat[i].y);
                    lateral_bounds[3] = std::max(lateral_bounds[3], seed_flat[i].y);
                    if (!validation[i])
                        vertical_train.push_back(i);
                }
            if (vertical_train.size() >= 100 && lateral_bounds[2] - lateral_bounds[0] > .1 &&
                lateral_bounds[3] - lateral_bounds[1] > .1)
                for (int ny : {8, 12, 16}) {
                    if (std::count_if(vertical_count.begin(), vertical_count.end(),
                                      [&](int count) { return count >= 5 * ny; }) < 2)
                        continue;
                    const auto axis = cubicAxis(ny, lateral_bounds[1], lateral_bounds[3]);
                    Eigen::MatrixXd design(vertical_train.size(), 2 * ny);
                    Eigen::VectorXd response(vertical_train.size());
                    for (std::size_t j = 0; j < vertical_train.size(); ++j) {
                        const int i = vertical_train[j];
                        const auto basis = axis->basis(seed_flat[i].y);
                        design.row(j).head(ny) = basis;
                        design.row(j).tail(ny) = basis * targets[i];
                        response[j] = seed_flat[i].x - targets[i];
                    }
                    for (double smoothness : {.01, .04, .08}) {
                        check();
                        const double penalty = smoothness / std::pow(axis->h, 1.5);
                        Eigen::MatrixXd system =
                            Eigen::MatrixXd::Zero(design.rows() + 2 * (ny - 2), 2 * ny);
                        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(system.rows());
                        system.topRows(design.rows()) = design;
                        rhs.head(response.size()) = response;
                        for (int component = 0; component < 2; ++component)
                            for (int y = 0; y < ny - 2; ++y) {
                                const int row = design.rows() + component * (ny - 2) + y,
                                          col = component * ny + y;
                                system(row, col) = penalty;
                                system(row, col + 1) = -2 * penalty;
                                system(row, col + 2) = penalty;
                            }
                        const Eigen::VectorXd coefficients =
                            system.colPivHouseholderQr().solve(rhs);
                        if (!coefficients.allFinite())
                            continue;
                        const int grid_ny = seed_index ? profile_seed.height_grid.rows : ny;
                        const int nx = seed_index ? profile_seed.height_grid.cols : 4;
                        const auto grid_bounds =
                            seed_index ? *profile_seed.height_bounds : lateral_bounds;
                        auto composedGrid = [&](double amplitude) {
                            Eigen::VectorXd grid = Eigen::VectorXd::Zero(3 * grid_ny * nx);
                            for (int y = 0; y < grid_ny; ++y)
                                for (int x = 0; x < nx; ++x) {
                                    const double u =
                                        grid_bounds[0] +
                                        (grid_bounds[2] - grid_bounds[0]) * x / (nx - 1.);
                                    const double v =
                                        grid_bounds[1] +
                                        (grid_bounds[3] - grid_bounds[1]) * y / (grid_ny - 1.);
                                    const double clamped =
                                        std::clamp(v, lateral_bounds[1], lateral_bounds[3]);
                                    auto basis = axis->basis(clamped);
                                    const double reach =
                                        relief_reach * (lateral_bounds[3] - lateral_bounds[1]);
                                    basis += reach * fit_math::tanh((v - clamped) / reach) *
                                             axis->basis(clamped, 1);
                                    const double shifted_u =
                                        u + amplitude * (basis.dot(coefficients.head(ny)) +
                                                         u * basis.dot(coefficients.tail(ny)));
                                    const auto embedded = profile_seed.embedding(shifted_u, v)[0];
                                    const auto original = base.embedding(u, v)[0];
                                    for (int component = 0; component < 3; ++component)
                                        grid[3 * (y * nx + x) + component] =
                                            embedded[component] - original[component];
                                }
                            return grid;
                        };
                        double amplitude = 1.;
                        auto grid = composedGrid(amplitude);
                        auto candidate = withGrid(base, grid, grid_ny, nx, grid_bounds);
                        double strain = reliefStrain(candidate, grid_bounds);
                        while ((strain > .03 || grid.cwiseAbs().maxCoeff() > .045) &&
                               amplitude > .125) {
                            amplitude *= .875;
                            grid = composedGrid(amplitude);
                            candidate = withGrid(base, grid, grid_ny, nx, grid_bounds);
                            strain = reliefStrain(candidate, grid_bounds);
                        }
                        if (grid.cwiseAbs().maxCoeff() > .045)
                            continue;
                        auto candidate_validation = validationScores(candidate);
                        const double candidate_score = candidate_validation.score;
                        const bool invertible = rendersWhole(candidate, image_size);
                        const auto &candidate_groups = candidate_validation.groups;
                        const bool side_quality = verticalSidesPreserved(candidate_groups);
                        const double preservation = candidate_validation.preservation;
                        const bool content_preserved = contentPreserved(preservation);
                        selection["candidates"].push_back(
                            {{"surface_family",
                              seed_index ? "shared lateral refinement" : "shared lateral profile"},
                             {"grid_shape", json::array({grid_ny, nx})},
                             {"profile_knots", ny},
                             {"smoothness_scale", smoothness},
                             {"lateral_step", amplitude},
                             {"validation_rms_px", std::isfinite(candidate_score)
                                                       ? json(candidate_score)
                                                       : json(nullptr)},
                             {"maximum_added_strain", strain},
                             {"invertible", invertible},
                             {"vertical_sides_preserved", side_quality},
                             {"group_validation_px", candidate_groups},
                             {"validation_only_p95_px", preservation},
                             {"validation_only_preserved", content_preserved}});
                        if (invertible && side_quality && content_preserved && strain <= .03 &&
                            clearlyBetterThanBase(candidate_score) &&
                            candidate_score < lateral_score) {
                            lateral_best = candidate;
                            lateral_validation = std::move(candidate_validation);
                            lateral_score = candidate_score;
                        }
                    }
                }
        }
        if (lateral_score < best_score - .10) {
            chosen = lateral_best;
            chosen_validation = std::move(lateral_validation);
            best_score = lateral_score;
            selected = true;
        }
    }
    selection["base_validation_only_p95_px"] = initial_preservation;
    selection["selected_validation_only_p95_px"] = chosen_validation.preservation;
    selection["base_group_validation_px"] = initial_groups;
    selection["selected_group_validation_px"] = chosen_validation.groups;
    selection["selected"] = selected;
    selection["selected_validation_rms_px"] = best_score;
    chosen.diagnostics["crinkle_selection"] = selection;
    if (selected) {
        chosen.diagnostics["model"] = "pinhole camera and one smooth crinkled 3D sheet embedding";
        chosen.diagnostics["height_grid"] = gridJson(chosen.height_grid);
        chosen.diagnostics["offset_grid"] = gridJson(chosen.offset_grid);
        chosen.diagnostics["height_bounds"] = *chosen.height_bounds;
        chosen.diagnostics["maximum_added_strain"] = reliefStrain(chosen, *chosen.height_bounds);
    }
    return chosen;
}

namespace {
namespace page_param {
enum : int {
    rotation_x,
    rotation_y,
    rotation_z,
    translation_x,
    log_distance,
    curvature,
    skew,
    log_focal,
    bend_rate,
    radial,
    principal_x,
    principal_y,
    axis_tilt,
    twist = principal_x,
    taper = principal_y,
};
constexpr std::array<const char *, 13> names{
    "rotation_x", "rotation_y", "rotation_z", "translation_x", "log_distance", "curvature", "skew",
    "log_focal",  "bend_rate",  "radial",     "principal_x",   "principal_y",  "axis_tilt"};
} // namespace page_param

struct ReliefConstraints {
    std::vector<cv::Point2d> points;
    std::vector<int> ids, axes;
    std::vector<double> targets;
    std::vector<uint8_t> held_out;
    void add(cv::Point2d point, int id, int axis, double target, bool held) {
        points.push_back(point);
        ids.push_back(id);
        axes.push_back(axis);
        targets.push_back(target);
        held_out.push_back(held);
    }
};
ReliefConstraints staffLineConstraints(const std::vector<StaffTrace> &staves, bool detailed) {
    ReliefConstraints constraints;
    for (int g = 0; g < static_cast<int>(staves.size()); ++g) {
        const auto &staff = staves[g];
        const std::set<int> indices = evenlySpacedIndices(static_cast<int>(staff.x.size()), 45);
        for (int line = 0; line < 5; ++line) {
            for (int i : indices)
                if (std::isfinite(staff.y[i][line]))
                    constraints.add({staff.x[i], staff.y[i][line]}, g * 5 + line, 1, nan,
                                    line == 2);
            for (size_t i = 0; detailed && i < staff.reach.x.size(); ++i)
                if (std::isfinite(staff.reach.y[i][line]))
                    constraints.add({staff.reach.x[i], staff.reach.y[i][line]}, g * 5 + line, 1,
                                    nan, line == 2);
        }
    }
    return constraints;
}
int addTextRows(ReliefConstraints &relief, const PageModel &model,
                const std::vector<std::vector<cv::Point2d>> &rows, int first_id) {
    int accepted = 0;
    for (const auto &row : rows) {
        std::vector<cv::Point2d> measured;
        for (const auto &pixel : row)
            if (finite(pixel) && finite(model.inverse(pixel)))
                measured.push_back(pixel);
        if (measured.size() < 8)
            continue;
        const int samples = std::min(60, static_cast<int>(measured.size()));
        for (int k = 0; k < samples; ++k)
            relief.add(measured[(measured.size() - 1) * k / (samples - 1)], first_id + accepted, 1,
                       nan, k % 4 == 2);
        accepted++;
    }
    return accepted;
}
template <typename Use>
double lineSpread(const PageModel &surface, const ReliefConstraints &relief, double pixel_scale,
                  Use use) {
    std::map<int, std::vector<double>> values;
    for (size_t i = 0; i < relief.points.size(); ++i)
        if (use(i)) {
            const auto flat = surface.inverse(relief.points[i]);
            values[relief.ids[i]].push_back(relief.axes[i] ? flat.y : flat.x);
        }
    double sum = 0;
    int count = 0;
    for (const auto &[id, line] : values) {
        const double center = median(line);
        for (const double value : line) {
            if (!std::isfinite(value))
                return std::numeric_limits<double>::infinity();
            const double r = pseudoHuber((value - center) * pixel_scale, 1.5);
            sum += r * r;
            count++;
        }
    }
    return count ? std::sqrt(sum / count) : 0.;
}
double textSpread(const PageModel &surface, const ReliefConstraints &relief, double pixel_scale,
                  int first_row) {
    return lineSpread(surface, relief, pixel_scale, [&](size_t i) {
        return relief.held_out[i] && relief.axes[i] == 1 && relief.ids[i] >= first_row;
    });
}
double staffSpread(const PageModel &surface, const ReliefConstraints &relief, double pixel_scale,
                   int staff_count) {
    return lineSpread(surface, relief, pixel_scale, [&](size_t i) {
        return relief.held_out[i] && relief.axes[i] == 1 && relief.ids[i] < staff_count * 5;
    });
}
bool textRowsHelp(double text_before, double text_after, double staves_before,
                  double staves_after) {
    return (flatter(text_before, text_after, .25) &&
            staves_after <= staves_before + std::max(.15, staves_before * .15)) ||
           (flatter(staves_before, staves_after, .15) && text_after <= text_before);
}
json textRowRefinement(int rows, bool selected, double text_before, double text_after,
                       double staves_before, double staves_after) {
    return {{"row_count", rows},
            {"selected", selected},
            {"text_before_px", text_before},
            {"text_after_px", text_after},
            {"staves_before_px", staves_before},
            {"staves_after_px", staves_after}};
}

bool rejectedEndpoint(const PageModel &model, cv::Point2d endpoint) {
    if (!model.diagnostics.contains("rejected_endpoints"))
        return false;
    for (const auto &stored : model.diagnostics["rejected_endpoints"]) {
        const cv::Point2d rejected(stored[0].get<double>(), stored[1].get<double>());
        if (cv::norm(endpoint - rejected) < .01)
            return true;
    }
    return false;
}

constexpr double kDoubtedWidth = .05;
// Zhang and He: a pictured rectangle's width over its height.
double rectangleAspect(const std::array<cv::Point2d, 4> &corners, cv::Point2d principal,
                       double focal) {
    std::array<cv::Vec3d, 4> rays;
    for (int i = 0; i < 4; ++i)
        rays[i] = {(corners[i].x - principal.x) / focal, (corners[i].y - principal.y) / focal, 1.};
    const double across = rays[0].cross(rays[3]).dot(rays[2]) / rays[1].cross(rays[3]).dot(rays[2]);
    const double down = rays[0].cross(rays[3]).dot(rays[1]) / rays[2].cross(rays[3]).dot(rays[1]);
    return cv::norm(across * rays[1] - rays[0]) / cv::norm(down * rays[2] - rays[0]);
}
} // namespace

PageModel fitPage(const std::vector<StaffTrace> &staves, cv::Size image_size,
                  std::optional<bool> crinkled, std::optional<cv::Point2d> camera_center,
                  std::optional<double> focal_prior, const FitCheckpoint &checkpoint,
                  double bend_rate_limit, bool detailed, std::optional<double> lens) {
    const detail::FitCheckpoints check(checkpoint);
    check();
    int w = image_size.width, h = image_size.height, staff_count = static_cast<int>(staves.size());
    if (staff_count < 3)
        throw Error(
            "at least three visible staves are needed to estimate perspective and page curvature");

    std::vector<cv::Point2d> observed, endpoints;
    std::vector<int> groups, lines, endpoint_groups;
    std::vector<double> targets, spacings, staff_heights;
    for (int g = 0; g < staff_count; ++g) {
        const auto &staff = staves[g];
        if (staff.x.size() != staff.y.size())
            throw std::runtime_error("staff detector returned an invalid trace");
        const std::set<int> indices = evenlySpacedIndices(static_cast<int>(staff.x.size()), 45);
        for (int line = 0; line < 5; ++line)
            for (int i : indices)
                if (std::isfinite(staff.y[i][line])) {
                    observed.emplace_back(staff.x[i], staff.y[i][line]);
                    groups.push_back(g);
                    lines.push_back(line - 2);
                }
        std::vector<double> heights, all_heights;
        for (const auto &row : staff.y) {
            heights.push_back(row[2]);
            all_heights.insert(all_heights.end(), row.begin(), row.end());
            for (int k = 1; k < 5; ++k)
                if (std::isfinite(row[k] - row[k - 1]))
                    spacings.push_back(row[k] - row[k - 1]);
        }
        const double height = median(heights);
        staff_heights.push_back(std::isfinite(height) ? height : median(all_heights));
        for (int side = 0; side < 2; ++side) {
            auto endpoint = side ? staff.right : staff.left;
            if (endpoint && finite(*endpoint)) {
                endpoints.push_back(*endpoint);
                targets.push_back(side ? .5 : -.5);
                endpoint_groups.push_back(g);
            }
        }
    }
    int n = static_cast<int>(observed.size()), ne = static_cast<int>(endpoints.size());
    const bool few_endpoints = ne < 4;
    int spanning = 0;
    for (const auto &staff : staves) {
        if (staff.x.empty())
            continue;
        const auto [first, last] = std::minmax_element(staff.x.begin(), staff.x.end());
        const bool left = *first <= .04 * w || (staff.left && finite(*staff.left)),
                   right = *last >= .96 * w || (staff.right && finite(*staff.right));
        spanning += (left && right) || *last - *first >= .75 * w;
    }
    if (n < 50 || (few_endpoints && spanning < 3))
        throw InsufficientStaffGeometry(static_cast<int>(staves.size()));

    std::vector<double> left_x, right_x, observed_x, observed_y;
    for (int i = 0; i < ne; ++i)
        (targets[i] < 0 ? left_x : right_x).push_back(endpoints[i].x);
    for (auto point : observed) {
        observed_x.push_back(point.x);
        observed_y.push_back(point.y);
    }
    double left = left_x.empty() ? detail::finiteInterpolatedQuantile(observed_x, .01)
                                 : median(left_x),
           right = right_x.empty() ? detail::finiteInterpolatedQuantile(observed_x, .99)
                                   : median(right_x),
           scale = std::max(20., right - left);
    const double initial_spacing = std::max(1., median(spacings));
    const double edge_tolerance = std::max(2., initial_spacing * .4);

    std::vector<uint8_t> active(ne, 1);
    for (double side : {-.5, .5}) {
        std::vector<int> ids;
        for (int i = 0; i < ne; ++i)
            if (targets[i] == side)
                ids.push_back(i);
        if (ids.size() < 3)
            continue;
        std::vector<int> boundary;
        double best_span = -1.;
        std::vector<std::pair<std::vector<int>, double>> halves;
        for (size_t i = 0; i < ids.size(); ++i)
            for (size_t j = i + 1; j < ids.size(); ++j) {
                const auto a = endpoints[ids[i]], b = endpoints[ids[j]];
                if (std::abs(b.y - a.y) <= scale * .05)
                    continue;
                const double slope = (b.x - a.x) / (b.y - a.y);
                std::vector<int> support;
                double low = std::numeric_limits<double>::infinity(), high = -low;
                for (int index : ids) {
                    const auto point = endpoints[index];
                    if (std::abs(point.x - a.x - slope * (point.y - a.y)) <= edge_tolerance) {
                        support.push_back(index);
                        low = std::min(low, point.y);
                        high = std::max(high, point.y);
                    }
                }
                const double span = high - low;
                if (support.size() >= 3 && support.size() * 2 >= ids.size()) {
                    double mean_x = 0.;
                    for (int index : support)
                        mean_x += endpoints[index].x / support.size();
                    halves.emplace_back(support, mean_x);
                }
                if (support.size() > boundary.size() ||
                    (support.size() == boundary.size() && span > best_span)) {
                    boundary = std::move(support);
                    best_span = span;
                }
            }
        if (boundary.size() >= 3 && boundary.size() * 2 >= ids.size()) {
            const auto outward = [&](double x) { return side > 0 ? x : -x; };
            double boundary_x = 0.;
            for (int index : boundary)
                boundary_x += endpoints[index].x / boundary.size();
            const std::vector<int> *outer = nullptr;
            double outer_x = boundary_x;
            for (const auto &[support, mean_x] : halves) {
                if (outward(mean_x) <= outward(boundary_x) + 2 * initial_spacing ||
                    (outer && outward(mean_x) <= outward(outer_x)))
                    continue;
                const bool shared = std::any_of(support.begin(), support.end(), [&](int index) {
                    return std::find(boundary.begin(), boundary.end(), index) != boundary.end();
                });
                if (!shared) {
                    outer = &support;
                    outer_x = mean_x;
                }
            }
            if (outer)
                boundary = *outer;
        }
        if (boundary.size() < 3 || boundary.size() * 2 < ids.size()) {
            for (int index : ids)
                active[index] = 0;
        } else
            for (int index : ids)
                active[index] =
                    std::find(boundary.begin(), boundary.end(), index) != boundary.end();
    }
    for (double side : {-.5, .5}) {
        std::vector<double> all, kept;
        for (int i = 0; i < ne; ++i)
            if (targets[i] == side) {
                all.push_back(endpoints[i].x);
                if (active[i])
                    kept.push_back(endpoints[i].x);
            }
        if (kept.size() < 3 || kept.size() == all.size())
            continue;
        const auto [lowest, highest] = std::minmax_element(kept.begin(), kept.end());
        const double middle = median(all);
        if (middle < *lowest || middle > *highest)
            (side < 0 ? left : right) = median(kept);
    }
    scale = std::max(20., right - left);
    cv::Point2d center{(left + right) / 2, median(observed_y)},
        principal = camera_center.value_or(cv::Point2d(w / 2., h / 2.));
    double focal = focal_prior.value_or(std::max(h, w));
    if (!finite(principal) || !std::isfinite(focal) || focal <= 0)
        throw std::runtime_error("camera prior needs a finite center and a positive focal length");
    cv::Vec3d translation((center.x - principal.x) / scale, (center.y - principal.y) / scale,
                          focal / scale);

    const detail::StaffLineRegression line_regression(groups, lines, staff_count);
    auto [min_height, max_height] = std::minmax_element(staff_heights.begin(), staff_heights.end());
    double extent = std::max(1., *max_height - *min_height);
    std::vector<double> row_scales(staff_count);
    for (int g = 0; g < staff_count; ++g) {
        double position = 2 * (staff_heights[g] - (*min_height + *max_height) / 2) / extent;
        row_scales[g] = std::sqrt(std::fma(2., std::pow(position, 4), 1.));
    }
    const double transition = std::max(.75, initial_spacing * .12);
    const double log_focal = std::log(focal), log_distance = std::log(translation[2]);
    bool twisted = false;
    auto modelFor = [&](const std::vector<double> &params) {
        namespace pp = page_param;
        const auto rotation = geometry_math::rotationFromVector(
            cv::Vec3d(params[pp::rotation_x], params[pp::rotation_y], params[pp::rotation_z]));
        const auto shift =
            twisted ? cv::Point2d() : cv::Point2d(params[pp::principal_x], params[pp::principal_y]);
        PageModel model(rotation,
                        cv::Vec3d(params[pp::translation_x], translation[1],
                                  fit_math::exp(params[pp::log_distance])),
                        fit_math::exp(params[pp::log_focal]), principal + shift * scale,
                        params[pp::curvature], params[pp::skew], scale, params[pp::bend_rate],
                        params[pp::radial], params[pp::axis_tilt]);
        if (twisted) {
            model.twist = params[pp::twist];
            model.taper = params[pp::taper];
        }
        return model;
    };

    auto systemEdges = [&] {
        const double reach = std::max(2., initial_spacing * 2);
        std::vector<std::vector<int>> systems;
        for (double side : {-.5, .5}) {
            std::vector<int> ids;
            for (int i = 0; i < ne; ++i)
                if (!active[i] && targets[i] == side)
                    ids.push_back(i);
            std::sort(ids.begin(), ids.end(),
                      [&](int a, int b) { return endpoints[a].y < endpoints[b].y; });
            std::vector<int> run;
            const auto close_run = [&] {
                const auto straight = [&] {
                    const auto &a = endpoints[run.front()], &b = endpoints[run.back()];
                    return b.y <= a.y || std::all_of(run.begin(), run.end(), [&](int index) {
                               const auto &point = endpoints[index];
                               return std::abs(point.x - a.x -
                                               (b.x - a.x) * (point.y - a.y) / (b.y - a.y)) <=
                                      edge_tolerance;
                           });
                };
                if (run.size() >= 2 && straight())
                    systems.push_back(run);
                run.clear();
            };
            for (int index : ids) {
                if (!run.empty() && std::abs(endpoints[index].x - endpoints[run.back()].x) > reach)
                    close_run();
                run.push_back(index);
            }
            close_run();
        }
        return systems;
    };
    auto endpoint_constraints = detail::EndpointConstraints(endpoints, active, systemEdges());

    const double flat_weight = .2 * initial_spacing * std::sqrt(double(n));
    bool prefer_flat = false;
    auto replaceNonfinite = [](std::vector<cv::Point2d> &flat) {
        for (auto &point : flat) {
            if (!std::isfinite(point.x))
                point.x = std::isinf(point.x) ? std::copysign(100., point.x) : 100.;
            if (!std::isfinite(point.y))
                point.y = std::isinf(point.y) ? std::copysign(100., point.y) : 100.;
        }
    };
    auto residual = [&](const std::vector<double> &params) {
        auto model = modelFor(params);
        auto flat = model.inverse(observed);
        replaceNonfinite(flat);
        auto [centers, spacing] = line_regression.fit(flat);
        double pitch = initial_spacing / std::max(1e-5, median(spacing));
        std::vector<double> result;
        result.reserve(n + ne * 2 + 9);
        for (int i = 0; i < n; ++i)
            result.push_back(pseudoHuber(std::fma(-spacing[groups[i]], double(lines[i]),
                                                  flat[i].y - centers[groups[i]]) *
                                             pitch,
                                         transition) *
                             row_scales[groups[i]]);
        const auto &active_indices = endpoint_constraints.active_indices;
        auto flat_endpoints = model.inverse(endpoint_constraints.active_points);
        replaceNonfinite(flat_endpoints);
        for (size_t k = 0; k < active_indices.size(); ++k)
            result.push_back((flat_endpoints[k].x - targets[active_indices[k]]) * scale * 12);
        for (size_t k = 0; k < active_indices.size(); ++k)
            result.push_back(pseudoHuber(
                (flat_endpoints[k].y - centers[endpoint_groups[active_indices[k]]]) * scale,
                transition));
        for (const auto &edge : endpoint_constraints.systems) {
            auto flat_edge = model.inverse(edge);
            replaceNonfinite(flat_edge);
            double edge_x = 0;
            for (const auto &point : flat_edge)
                edge_x += point.x / flat_edge.size();
            for (const auto &point : flat_edge)
                result.push_back((point.x - edge_x) * scale * 12);
        }
        namespace pp = page_param;
        std::vector<double> regularization{
            params[pp::skew] * .03,
            params[pp::rotation_y] * .10,
            std::max(0., -*std::min_element(spacing.begin(), spacing.end())) * scale * 100,
            (params[pp::log_focal] - log_focal) * 100,
            params[pp::bend_rate] * .03,
            params[pp::radial] * .1,
            params[pp::principal_x] * (twisted ? .1 : 100),
            params[pp::principal_y] * (twisted ? .1 : 100),
            params[pp::axis_tilt] * .1};
        if (few_endpoints)
            regularization.push_back((params[pp::log_distance] - log_distance) * scale);
        if (prefer_flat)
            regularization.push_back(params[pp::curvature] * flat_weight);
        result.insert(result.end(), regularization.begin(), regularization.end());
        return result;
    };
    double farthest = 0.;
    for (const auto &corner :
         {cv::Point2d(-1, -1), cv::Point2d(w, -1), cv::Point2d(w, h), cv::Point2d(-1, h)}) {
        const auto offset = (corner - principal) * (1. / radialNormalizer(principal));
        farthest = std::max(farthest, dot2(offset, offset));
    }
    const double radial_limit = farthest > 0 ? std::min(.5, .9 * 4 / (27 * farthest)) : .5;
    std::vector<double> lower{-1,
                              -1.05,
                              -.65,
                              translation[0] - 1.5,
                              log_distance - 1.6,
                              -2.5,
                              -3,
                              std::log(focal * .25),
                              -bend_rate_limit,
                              -radial_limit,
                              -1.5,
                              -1.5,
                              -.15},
        upper{1,
              1.05,
              .65,
              translation[0] + 1.5,
              log_distance + 1.6,
              2.5,
              3,
              std::log(focal * 4),
              bend_rate_limit,
              radial_limit,
              1.5,
              1.5,
              .15};
    const auto renders = [&](const std::vector<double> &params) {
        const auto model = modelFor(params);
        return detail::visible(model, image_size, 31, 39, 1.) &&
               detail::coverage(model, image_size) == detail::Coverage::whole;
    };
    auto visibleResidual = [&](const std::vector<double> &params) {
        auto result = residual(params);
        auto model = modelFor(params);
        std::array<cv::Point2d, 4> corners{
            {{-1, -1}, {double(w), -1}, {double(w), double(h)}, {-1, double(h)}}};
        std::array<cv::Vec3d, 4> rays;
        for (int i = 0; i < 4; ++i) {
            rays[i] = matrixVectorProduct(model.rotation.t(), viewingRay(model, corners[i]));
            rays[i] *= 1 / cv::norm(rays[i]);
        }
        for (double u : linspace(-.5, .5, 25)) {
            cv::Vec3d normal(-model.slope(u), 0, 1);
            normal *= 1 / cv::norm(normal);
            for (auto ray : rays)
                result.push_back(std::max(0., .04 - normal.dot(ray)) * scale * 20);
        }
        return result;
    };

    const std::array<double, 2> bends{-.20, .20};
    const auto start = [&](double bend) {
        return std::vector<double>{0, 0, 0, translation[0], log_distance, bend, 0, log_focal, 0, 0,
                                   0, 0, 0};
    };
    LeastSquaresOptions options;
    options.max_iterations = 160;
    const auto fitsFrom = [&](const std::vector<double> &low, const std::vector<double> &high) {
        std::vector<LeastSquaresResult> fits(bends.size());
        check();
        detail::parallelTasks(static_cast<int>(bends.size()), [&](int i) {
            fits[i] = leastSquares(residual, start(bends[i]), low, high, options);
        });
        check();
        return fits;
    };
    const auto fitFromStarts = [&] {
        auto candidates = fitsFrom(lower, upper);
        std::optional<LeastSquaresResult> chosen;
        bool visible = false;
        for (const auto &candidate : candidates) {
            if (!usableFit(candidate, lower.size()))
                continue;
            const bool seen = renders(candidate.parameters);
            if (!chosen || (seen && !visible) ||
                (seen == visible && candidate.cost < chosen->cost)) {
                chosen = candidate;
                visible = seen;
            }
        }
        return chosen;
    };
    auto fitted = fitFromStarts();
    const auto centredFit =
        [&, first = std::tuple(active, endpoint_constraints, lower, upper, options)] {
            const auto last = std::tuple(active, endpoint_constraints, lower, upper, options);
            std::tie(active, endpoint_constraints, lower, upper, options) = first;
            const bool flat = std::exchange(prefer_flat, false);
            twisted = true;
            const auto fit = fitFromStarts();
            twisted = false;
            prefer_flat = flat;
            std::tie(active, endpoint_constraints, lower, upper, options) = last;
            return fit;
        };
    if (!fitted)
        throw Error("could not obtain a usable page surface fit");
    auto best = *fitted;
    std::vector<cv::Point2d> music;
    for (std::size_t i = 0; i < observed.size();
         i += std::max<std::size_t>(1, observed.size() / 2000))
        music.push_back(observed[i]);
    const auto edgeOn = [&](const std::vector<double> &params) {
        return detail::turnsEdgeOn(modelFor(params), image_size, music);
    };
    const auto unheld = [&](double side) {
        for (int i = 0; i < ne; ++i)
            if (active[i] && targets[i] == side)
                return false;
        return true;
    };
    const auto flatter = [&]() -> std::optional<LeastSquaresResult> {
        if (prefer_flat)
            return std::nullopt;
        prefer_flat = true;
        auto fit = fitFromStarts();
        if (fit && renders(fit->parameters) && !edgeOn(fit->parameters))
            return fit;
        prefer_flat = false;
        return std::nullopt;
    };
    if (!renders(best.parameters) || (edgeOn(best.parameters) && (unheld(-.5) || unheld(.5))))
        if (const auto fit = flatter())
            best = *fit;
    std::optional<double> turn_limit;
    if (edgeOn(best.parameters))
        for (const double limit : {.3, .15, .05}) {
            auto limited_lower = lower, limited_upper = upper;
            limited_lower[page_param::rotation_y] = -limit;
            limited_upper[page_param::rotation_y] = limit;
            const auto limited = fitsFrom(limited_lower, limited_upper);
            const LeastSquaresResult *plausible = nullptr;
            for (const auto &fit : limited)
                if (usableFit(fit, lower.size()) && renders(fit.parameters) &&
                    !edgeOn(fit.parameters) && (!plausible || fit.cost < plausible->cost))
                    plausible = &fit;
            if (plausible) {
                best = *plausible;
                lower = std::move(limited_lower);
                upper = std::move(limited_upper);
                turn_limit = limit;
                break;
            }
        }
    auto preliminary = modelFor(best.parameters);
    auto preliminary_ends = preliminary.inverse(endpoints);
    std::vector<double> left_errors;
    for (int i = 0; i < ne; ++i)
        if (targets[i] < 0)
            left_errors.push_back(preliminary_ends[i].x + .5);
    if (left_errors.size() >= 3) {
        double typical = median(left_errors);
        std::vector<double> deviations;
        for (double error : left_errors)
            deviations.push_back(std::abs(error - typical));
        double spread = std::max(.004, 1.4826 * median(deviations));
        std::vector<uint8_t> reject(ne);
        int retained_left = 0, rejected = 0;
        for (int i = 0; i < ne; ++i) {
            reject[i] =
                targets[i] < 0 && preliminary_ends[i].x + .5 > typical + std::max(.035, 4 * spread);
            rejected += reject[i];
            if (targets[i] < 0 && !reject[i])
                retained_left++;
        }
        if (rejected && retained_left >= 2) {
            for (int i = 0; i < ne; ++i)
                if (reject[i])
                    active[i] = 0;
            endpoint_constraints = detail::EndpointConstraints(endpoints, active, systemEdges());
            check();
            auto refined = leastSquares(residual, best.parameters, lower, upper, options);
            check();
            if (usableFit(refined, lower.size()) &&
                (renders(refined.parameters) || !renders(best.parameters)))
                best = refined;
        }
    }
    bool repaired = false, planar_recovery = false;
    const auto visiblePlane = [&] {
        check();
        const auto base = start(0.);
        const int pose_count = page_param::log_distance + 1;
        const auto expand = [&](const std::vector<double> &values) {
            auto params = base;
            std::copy(values.begin(), values.end(), params.begin());
            return params;
        };
        auto plane =
            leastSquares([&](const auto &values) { return visibleResidual(expand(values)); },
                         std::vector<double>(base.begin(), base.begin() + pose_count),
                         std::vector<double>(lower.begin(), lower.begin() + pose_count),
                         std::vector<double>(upper.begin(), upper.begin() + pose_count), options);
        check();
        if (!usableFit(plane, pose_count))
            throw Error("could not obtain a usable planar page fit");
        plane.parameters = expand(plane.parameters);
        if (!renders(plane.parameters))
            throw Error("could not fit a page surface visible over the complete photograph");
        return plane;
    };
    if (!renders(best.parameters)) {
        options.max_iterations = 240;
        check();
        auto repair = leastSquares(visibleResidual, best.parameters, lower, upper, options);
        check();
        if (!usableFit(repair, lower.size()) || !renders(repair.parameters)) {
            repair = visiblePlane();
            planar_recovery = true;
        }
        best = repair;
        repaired = true;
    }

    const auto collapsed = [&](const std::vector<double> &params) {
        const auto spacing = line_regression.fit(modelFor(params).inverse(observed)).second;
        return median(spacing) * scale < .25 * median(spacings);
    };
    if (collapsed(best.parameters)) {
        const bool flat = prefer_flat;
        if (const auto fit = flatter(); fit && !collapsed(fit->parameters)) {
            best = *fit;
        } else {
            prefer_flat = flat;
            options.max_iterations = 240;
            best = visiblePlane();
            planar_recovery = true;
        }
    }
    auto model = modelFor(best.parameters);
    auto flat = model.inverse(observed);
    auto [centers, spacing] = line_regression.fit(flat);
    std::vector<double> errors;
    for (int i = 0; i < n; ++i) {
        double error = (flat[i].y - centers[groups[i]] - spacing[groups[i]] * lines[i]) * scale;
        if (std::isfinite(error))
            errors.push_back(std::abs(error));
    }
    if (errors.size() < .98 * n || *std::min_element(spacing.begin(), spacing.end()) <= 0)
        throw Error("could not find a visible, non-folding page surface");
    double ymin = 1e100, ymax = -1e100;
    for (int g = 0; g < staff_count; ++g) {
        ymin = std::min(ymin, centers[g] - 2 * spacing[g]);
        ymax = std::max(ymax, centers[g] + 2 * spacing[g]);
    }
    double observed_left = -.5, observed_right = .5;
    for (const double side : {-.5, .5}) {
        bool constrained = false;
        std::vector<double> measured;
        for (int i = 0; i < ne; ++i)
            if (targets[i] == side) {
                constrained = constrained || active[i];
                const auto point = model.inverse(endpoints[i]);
                if (finite(point))
                    measured.push_back(point.x);
            }
        if (!constrained && !measured.empty()) {
            if (side < 0)
                observed_left = detail::finiteInterpolatedQuantile(measured, .05);
            else
                observed_right = detail::finiteInterpolatedQuantile(measured, .95);
        }
    }
    model.music_bounds = {observed_left, ymin, observed_right, ymax};
    const auto stavesIn = [&](const PageModel &page) {
        const auto level = page.inverse(observed);
        const auto [middles, gaps] = line_regression.fit(level);
        const auto [top, bottom] = std::minmax_element(middles.begin(), middles.end());
        std::vector<double> departures;
        for (int i = 0; i < n; ++i)
            departures.push_back(
                std::abs(level[i].y - middles[groups[i]] - gaps[groups[i]] * lines[i]));
        return std::pair(*bottom - *top, median(departures) / median(gaps));
    };
    const auto pictured = [&]() -> std::optional<double> {
        if (!lens)
            return std::nullopt;
        std::vector<std::optional<cv::Point2d>> left(staff_count), right(staff_count);
        for (int i = 0; i < ne; ++i)
            if (active[i])
                (targets[i] < 0 ? left : right)[endpoint_groups[i]] = endpoints[i];
        std::vector<int> whole;
        for (int g = 0; g < staff_count; ++g)
            if (left[g] && right[g])
                whole.push_back(g);
        const auto apart = [&](int a, int b) { return cv::norm(*left[a] - *left[b]); };
        double farthest_apart = 0.;
        for (int a : whole)
            for (int b : whole)
                farthest_apart = std::max(farthest_apart, apart(a, b));
        const auto placed = [&](cv::Point2d point) {
            const auto at = model.imageToSurface(point);
            return model.embedding(at.x, at.y)[0];
        };
        std::vector<double> widths;
        for (int a : whole)
            for (int b : whole)
                if (a < b && apart(a, b) >= .5 * farthest_apart) {
                    const std::array<cv::Point2d, 4> corners{*left[a], *right[a], *left[b],
                                                             *right[b]};
                    std::array<cv::Vec3d, 4> on_page;
                    std::transform(corners.begin(), corners.end(), on_page.begin(), placed);
                    const double fitted_width =
                        (cv::norm(on_page[1] - on_page[0]) + cv::norm(on_page[3] - on_page[2])) /
                        (cv::norm(on_page[2] - on_page[0]) + cv::norm(on_page[3] - on_page[1]));
                    const double width = fitted_width / rectangleAspect(corners, principal, *lens);
                    if (std::isfinite(width) && width > 0)
                        widths.push_back(width);
                }
        if (widths.empty())
            return std::nullopt;
        return median(widths);
    };
    const auto pictured_width = pictured();
    const double seen = pictured_width ? std::log(*pictured_width) : 0.;
    const bool impossible = !cv::Rect2d(0, 0, w, h).contains(model.principal);
    if (!planar_recovery && (impossible || std::abs(seen) > .5 * kDoubtedWidth)) {
        const auto centred = centredFit();
        twisted = true;
        if (centred && renders(centred->parameters)) {
            const auto [height, departure] = stavesIn(modelFor(centred->parameters));
            const auto [own_height, own_departure] = stavesIn(model);
            const double taller = std::log(height / own_height), share = seen / taller;
            if (impossible ? departure <= own_departure
                           : std::abs(taller) > kDoubtedWidth && share >= .5)
                model.height_scale = height / own_height;
            else if (!impossible && std::abs(seen) > kDoubtedWidth && share > 0 && share < .5)
                model.height_scale = *pictured_width;
        }
        twisted = false;
    }
    std::vector<cv::Point2d> rejected;
    int indented = 0;
    for (int i = 0; i < ne; ++i)
        if (!active[i]) {
            rejected.push_back(endpoints[i]);
            indented += targets[i] < 0;
        }
    const auto &p = best.parameters;
    json at_bounds = json::object();
    for (std::size_t i = 0; i < p.size() && i < page_param::names.size(); ++i)
        for (const auto &[bound, side] :
             {std::make_pair(lower[i], "lower"), std::make_pair(upper[i], "upper")})
            if (std::abs(p[i] - bound) <= 1e-9 * std::max(1., std::abs(bound)))
                at_bounds[page_param::names[i]] = side;
    model.diagnostics = {
        {"model", "pinhole camera and one developable page with a smooth broad bend"},
        {"staff_count", staff_count},
        {"planar_visibility_recovery", planar_recovery},
        {"point_count", n},
        {"staff_spacing_px", median(spacing) * scale},
        {"line_residual_median_px", median(errors)},
        {"line_residual_p95_px", detail::finiteInterpolatedQuantile(errors, .95)},
        {"curvature", model.curvature},
        {"skew", model.skew},
        {"bend_rate", model.bend_rate},
        {"radial_distortion", model.radial},
        {"camera_rotation", json::array({p[page_param::rotation_x], p[page_param::rotation_y],
                                         p[page_param::rotation_z]})},
        {"camera_translation", vecJson(model.translation)},
        {"focal_px", model.focal},
        {"principal", pointJson(model.principal)},
        {"camera_aspect", model.aspect},
        {"camera_skew", model.camera_skew},
        {"twist", model.twist},
        {"taper", model.taper},
        {"axis_tilt", model.axis_tilt},
        {"height_scale", model.height_scale},
        {"pictured_width", pictured_width ? json(*pictured_width) : json()},
        {"fit_cost", best.cost},
        {"fit_success", best.success},
        {"parameters_at_bounds", at_bounds},
        {"edge_on_turn_limit", turn_limit ? json(*turn_limit) : json(nullptr)},
        {"indented_endpoints_ignored", indented},
        {"rejected_endpoint_count", rejected.size()},
        {"rejected_endpoints", pointsJson(rejected)},
        {"full_frame_visibility_repaired", repaired},
        {"crinkle_mode", !crinkled ? "automatic" : (*crinkled ? "enabled" : "disabled")}};
    if (crinkled && !*crinkled) {
        model.diagnostics["crinkle_selection"] = {
            {"selected", false}, {"disabled", true}, {"candidates", json::array()}};
        return model;
    }

    auto relief = staffLineConstraints(staves, detailed);
    int endpoint_index = 0;
    for (int i = 0; i < ne; ++i)
        if (active[i])
            relief.add(endpoints[i], staff_count * 5 + (targets[i] > 0), 0, targets[i],
                       endpoint_index++ % 4 == 2);
    auto result = fitRelief(model, relief.points, relief.ids, relief.axes, image_size,
                            relief.targets, relief.held_out, true, checkpoint, detailed);
    if (!result.height_grid.empty()) {
        result.diagnostics["base_line_residual_median_px"] =
            result.diagnostics["line_residual_median_px"];
        result.diagnostics["base_line_residual_p95_px"] =
            result.diagnostics["line_residual_p95_px"];
        flat = result.inverse(observed);
        std::tie(centers, spacing) = line_regression.fit(flat);
        errors.clear();
        for (int i = 0; i < n; ++i)
            errors.push_back(
                std::abs(flat[i].y - centers[groups[i]] - spacing[groups[i]] * lines[i]) * scale);
        result.diagnostics["line_residual_median_px"] = median(errors);
        result.diagnostics["line_residual_p95_px"] =
            detail::finiteInterpolatedQuantile(errors, .95);
    }
    return result;
}

PageModel refinePageWithRules(const PageModel &model, const std::vector<StaffTrace> &staves,
                              const std::vector<std::vector<cv::Point2d>> &rules,
                              cv::Size image_size, std::optional<bool> crinkled,
                              const FitCheckpoint &checkpoint,
                              const std::vector<std::vector<cv::Point2d>> &text_rows,
                              bool detailed) {
    const detail::FitCheckpoints check(checkpoint);
    check();
    if ((crinkled && !*crinkled) || rules.size() < 2)
        return model;
    auto relief = staffLineConstraints(staves, detailed);
    int staff_count = static_cast<int>(staves.size());
    json corrected_endpoints = json::array();
    auto boundaryCrossing = [&](const StaffTrace &staff, cv::Point2d endpoint,
                                int side) -> std::optional<cv::Point2d> {
        double best = std::numeric_limits<double>::infinity();
        std::optional<cv::Point2d> found;
        double tolerance = std::max(staff.spacing() * 6., model.pixel_scale * .04);
        auto middleLineY = [&](double x) {
            for (size_t k = 1; k < staff.x.size(); ++k)
                if (staff.x[k] >= x && std::isfinite(staff.y[k - 1][2]) &&
                    std::isfinite(staff.y[k][2])) {
                    double t = (x - staff.x[k - 1]) / std::max(1e-9, staff.x[k] - staff.x[k - 1]);
                    return staff.y[k - 1][2] + t * (staff.y[k][2] - staff.y[k - 1][2]);
                }
            return endpoint.y;
        };
        for (const auto &rule : rules) {
            if (rule.size() < 12)
                continue;
            auto ruleXAt = [&](double y) -> std::optional<double> {
                for (size_t k = 1; k < rule.size(); ++k) {
                    auto a = rule[k - 1], b = rule[k];
                    if ((a.y <= y && y <= b.y) || (b.y <= y && y <= a.y)) {
                        if (std::abs(b.y - a.y) < 1e-6)
                            return (a.x + b.x) / 2;
                        return a.x + (y - a.y) / (b.y - a.y) * (b.x - a.x);
                    }
                }
                return std::nullopt;
            };
            auto x = ruleXAt(endpoint.y);
            if (!x || std::abs(*x - endpoint.x) > tolerance)
                continue;
            cv::Point2d crossing(*x, middleLineY(*x));
            x = ruleXAt(crossing.y);
            if (!x)
                continue;
            crossing.x = *x;
            auto flat = model.inverse(crossing);
            if (!finite(flat) || std::abs(flat.x - (side ? .5 : -.5)) > .10)
                continue;
            double distance = std::abs(crossing.x - endpoint.x);
            if (distance < best) {
                found = crossing;
                best = distance;
            }
        }
        return found;
    };
    int endpoints_seen = 0;
    for (int g = 0; g < staff_count; ++g) {
        const auto &staff = staves[g];
        for (int side = 0; side < 2; ++side) {
            auto endpoint = side ? staff.right : staff.left;
            if (!endpoint || !finite(*endpoint))
                continue;
            auto crossing = boundaryCrossing(staff, *endpoint, side);
            if (!crossing && rejectedEndpoint(model, *endpoint))
                continue;
            if (crossing && cv::norm(*crossing - *endpoint) > .05)
                corrected_endpoints.push_back({{"staff", g},
                                               {"side", side ? "right" : "left"},
                                               {"original", pointJson(*endpoint)},
                                               {"measured_rule_crossing", pointJson(*crossing)}});
            relief.add(crossing.value_or(*endpoint), staff_count * 5 + side, 0, side ? .5 : -.5,
                       endpoints_seen++ % 4 == 2);
        }
    }
    int first_rule = staff_count * 5 + 2, accepted = 0;
    const double rules_left = model.music_bounds[0] - .06,
                 rules_right = model.music_bounds[2] + .06;
    for (const auto &rule : rules) {
        std::vector<cv::Point2d> measured;
        for (auto pixel : rule) {
            if (!finite(pixel))
                continue;
            auto flat = model.inverse(pixel);
            if (finite(flat) && flat.x > rules_left && flat.x < rules_right &&
                flat.y > model.music_bounds[1] - .08 && flat.y < model.music_bounds[3] + .08)
                measured.push_back(pixel);
        }
        if (measured.size() < 12)
            continue;
        int samples = std::min(120, static_cast<int>(measured.size()));
        for (int k = 0; k < samples; ++k) {
            int i = static_cast<int>((measured.size() - 1) * k / double(samples - 1));
            relief.add(measured[i], first_rule + accepted, 0, nan, k % 4 == 2);
        }
        accepted++;
    }
    if (accepted < 2)
        return model;
    PageModel broad = model;
    broad.height_grid.release();
    broad.offset_grid.release();
    broad.height_bounds.reset();
    for (const char *key : {"height_grid", "offset_grid", "height_bounds", "maximum_added_strain",
                            "crinkle_selection"})
        broad.diagnostics.erase(key);
    if (broad.diagnostics.contains("base_line_residual_median_px")) {
        broad.diagnostics["line_residual_median_px"] =
            broad.diagnostics["base_line_residual_median_px"];
        broad.diagnostics["line_residual_p95_px"] = broad.diagnostics["base_line_residual_p95_px"];
    }
    broad.rebuild();
    auto candidate =
        fitRelief(broad, relief.points, relief.ids, relief.axes, image_size, relief.targets,
                  relief.held_out, crinkled && *crinkled, checkpoint, detailed);
    auto directionScore = [&](const PageModel &surface, int orientation, bool only_rules) {
        return lineSpread(surface, relief, model.pixel_scale, [&](size_t i) {
            return relief.held_out[i] && relief.axes[i] == orientation &&
                   (!only_rules || relief.ids[i] >= first_rule);
        });
    };
    double before_x = directionScore(model, 0, true), after_x = directionScore(candidate, 0, true),
           before_y = directionScore(model, 1, false),
           after_y = directionScore(candidate, 1, false);
    json rule_metrics = json::array();
    bool each_rule_preserved = true, outer_sides_improve = true;
    for (int rule = 0; rule < accepted; ++rule) {
        std::vector<double> before, after, position;
        for (size_t i = 0; i < relief.points.size(); ++i)
            if (relief.ids[i] == first_rule + rule && relief.held_out[i]) {
                auto before_flat = model.inverse(relief.points[i]),
                     after_flat = candidate.inverse(relief.points[i]);
                before.push_back(before_flat.x * model.pixel_scale);
                after.push_back(after_flat.x * model.pixel_scale);
                position.push_back(before_flat.x);
            }
        if (before.empty())
            continue;
        auto robustRms = [](const std::vector<double> &values) {
            double center = median(values), sum = 0;
            for (double value : values) {
                if (!std::isfinite(value))
                    return std::numeric_limits<double>::infinity();
                double r = pseudoHuber(value - center, 1.5);
                sum += r * r;
            }
            return std::sqrt(sum / values.size());
        };
        double before_rms = robustRms(before), after_rms = robustRms(after),
               location = median(position);
        bool preserved = after_rms <= before_rms + std::max(.35, .25 * before_rms);
        each_rule_preserved &= preserved;
        if (std::abs(location) > .35 && before_rms > 1.0 && after_rms > before_rms * 1.05)
            outer_sides_improve = false;
        rule_metrics.push_back(
            {{"rule", rule},
             {"side", location < 0 ? "left" : "right"},
             {"flat_x", location},
             {"before_validation_px", before_rms},
             {"after_validation_px", after_rms},
             {"before_p05_p95_range_px", detail::finiteInterpolatedQuantile(before, .95) -
                                             detail::finiteInterpolatedQuantile(before, .05)},
             {"after_p05_p95_range_px", detail::finiteInterpolatedQuantile(after, .95) -
                                            detail::finiteInterpolatedQuantile(after, .05)},
             {"preserved", preserved}});
    }
    bool accept = !candidate.height_grid.empty() && each_rule_preserved && outer_sides_improve &&
                  before_x - after_x > .10 && after_x < before_x * .95 &&
                  after_y <= before_y + std::max(.15, before_y * .15);
    PageModel result = accept ? candidate : model;
    if (accept) {
        auto with_text = relief;
        const int first_row = first_rule + accepted,
                  row_count = addTextRows(with_text, model, text_rows, first_row);
        if (row_count > 0) {
            const auto textual =
                fitRelief(broad, with_text.points, with_text.ids, with_text.axes, image_size,
                          with_text.targets, with_text.held_out, true, checkpoint, detailed);
            const double scale = model.pixel_scale,
                         text_before = textSpread(candidate, with_text, scale, first_row),
                         text_after = textSpread(textual, with_text, scale, first_row),
                         staves_before = staffSpread(candidate, with_text, scale, staff_count),
                         staves_after = staffSpread(textual, with_text, scale, staff_count),
                         rules_after = directionScore(textual, 0, true);
            const bool with_rows =
                !textual.height_grid.empty() &&
                textRowsHelp(text_before, text_after, staves_before, staves_after) &&
                rules_after <= after_x + std::max(.15, after_x * .15);
            if (with_rows)
                result = textual;
            result.diagnostics["text_row_refinement"] = textRowRefinement(
                row_count, with_rows, text_before, text_after, staves_before, staves_after);
        }
    }
    result.diagnostics["measured_rectangle_endpoints"] = corrected_endpoints;
    result.diagnostics["vertical_rule_refinement"] = {
        {"rule_count", accepted},
        {"selected", accept},
        {"each_rule_preserved", each_rule_preserved},
        {"outer_sides_improve", outer_sides_improve},
        {"rules", rule_metrics},
        {"before_vertical_validation_px", before_x},
        {"after_vertical_validation_px", after_x},
        {"before_horizontal_validation_px", before_y},
        {"after_horizontal_validation_px", after_y},
        {"validation_metric", "pseudo-Huber RMS, 1.5 pixel transition"}};
    if (accept) {
        std::vector<double> error;
        for (int g = 0; g < staff_count; ++g)
            for (int line = 0; line < 5; ++line) {
                std::vector<double> row;
                for (size_t i = 0; i < staves[g].x.size(); ++i)
                    if (std::isfinite(staves[g].y[i][line]))
                        row.push_back(result.inverse({staves[g].x[i], staves[g].y[i][line]}).y);
                double center = median(row);
                for (double value : row)
                    if (std::isfinite(value))
                        error.push_back(std::abs(value - center) * model.pixel_scale);
            }
        result.diagnostics["line_residual_median_px"] = median(error);
        result.diagnostics["line_residual_p95_px"] = detail::finiteInterpolatedQuantile(error, .95);
    }
    return result;
}
PageModel refinePageWithTextRows(const PageModel &model, const std::vector<StaffTrace> &staves,
                                 const std::vector<std::vector<cv::Point2d>> &rows,
                                 cv::Size image_size, std::optional<bool> crinkled,
                                 const FitCheckpoint &checkpoint, bool detailed) {
    const detail::FitCheckpoints check(checkpoint);
    check();
    if ((crinkled && !*crinkled) || rows.empty())
        return model;
    auto relief = staffLineConstraints(staves, detailed);
    const int staff_count = static_cast<int>(staves.size());
    int endpoints_seen = 0;
    for (const auto &staff : staves)
        for (int side = 0; side < 2; ++side) {
            const auto endpoint = side ? staff.right : staff.left;
            if (!endpoint || !finite(*endpoint))
                continue;
            if (!rejectedEndpoint(model, *endpoint))
                relief.add(*endpoint, staff_count * 5 + side, 0, side ? .5 : -.5,
                           endpoints_seen++ % 4 == 2);
        }
    const int first_row = staff_count * 5 + 2,
              accepted = addTextRows(relief, model, rows, first_row);
    if (accepted == 0)
        return model;
    PageModel broad = model;
    broad.height_grid.release();
    broad.offset_grid.release();
    broad.height_bounds.reset();
    for (const char *key : {"height_grid", "offset_grid", "height_bounds", "maximum_added_strain",
                            "crinkle_selection"})
        broad.diagnostics.erase(key);
    broad.rebuild();
    const auto candidate = fitRelief(broad, relief.points, relief.ids, relief.axes, image_size,
                                     relief.targets, relief.held_out, true, checkpoint, detailed);
    const double text_before = textSpread(model, relief, model.pixel_scale, first_row),
                 text_after = textSpread(candidate, relief, model.pixel_scale, first_row),
                 staves_before = staffSpread(model, relief, model.pixel_scale, staff_count),
                 staves_after = staffSpread(candidate, relief, model.pixel_scale, staff_count);
    const bool accept = !candidate.height_grid.empty() &&
                        textRowsHelp(text_before, text_after, staves_before, staves_after);
    PageModel result = accept ? candidate : model;
    for (const char *key : {"vertical_rules", "vertical_rule_refinement",
                            "measured_rectangle_endpoints", "mixed_page"})
        if (model.diagnostics.contains(key))
            result.diagnostics[key] = model.diagnostics[key];
    result.diagnostics["text_row_refinement"] =
        textRowRefinement(accepted, accept, text_before, text_after, staves_before, staves_after);
    return result;
}
} // namespace dewarper
