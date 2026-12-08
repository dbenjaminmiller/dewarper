#include "pipeline_internal.hpp"
#include "page_support.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace dewarper::detail {
namespace {
struct RefusedEdit : Error {
    explicit RefusedEdit(Message message) : Error(std::move(message)) {}
};

double radialBasis(double radius_squared) {
    return radius_squared > 1e-24 ? radius_squared * std::log(radius_squared) : 0.;
}

double across(cv::Point2d point, int axis) { return axis == 0 ? point.x : point.y; }
double along(cv::Point2d point, int axis) { return axis == 0 ? point.y : point.x; }
void setAcross(cv::Point2d &point, int axis, double value) {
    (axis == 0 ? point.x : point.y) = value;
}
void setAlong(cv::Point2d &point, int axis, double value) {
    (axis == 0 ? point.y : point.x) = value;
}

constexpr std::size_t kAllTargets = 128, kEvenGuideTargets = 12, kGuideTargets = 24,
                      kMaximumTargets = 384;
constexpr std::size_t kTargetLimit = 1024;

std::vector<const ControlPoint *> splineTargets(const std::vector<ControlPoint> &controls) {
    std::vector<const ControlPoint *> targets;
    std::map<int, std::vector<const ControlPoint *>> guides;
    for (const auto &control : controls)
        if (control.edited) {
            targets.push_back(&control);
            if (straightGuidePoint(control))
                guides[control.guide_id].push_back(&control);
        }
    if (targets.size() <= kAllTargets)
        return targets;
    std::set<const ControlPoint *> left_out;
    for (auto &guide : guides) {
        auto &points = guide.second;
        const std::size_t count = points.size();
        if (count <= kGuideTargets)
            continue;
        const int axis = points.front()->guide_axis;
        std::stable_sort(points.begin(), points.end(), [axis](const auto *a, const auto *b) {
            return along(a->position, axis) < along(b->position, axis);
        });
        const auto at = [&](std::size_t i) { return along(points[i]->position, axis); };
        const auto shift = [&](std::size_t i) { return points[i]->anchor - points[i]->position; };
        std::vector<bool> chosen(count);
        for (std::size_t i = 0; i < kEvenGuideTargets; ++i)
            chosen[i * (count - 1) / (kEvenGuideTargets - 1)] = true;
        const double tolerance = 2.5e-4 * (at(count - 1) - at(0));
        for (std::size_t added = kEvenGuideTargets; added < kGuideTargets; ++added) {
            std::size_t worst = count, previous = 0;
            double farthest = tolerance;
            for (std::size_t i = 1; i + 1 < count; ++i) {
                if (chosen[i]) {
                    previous = i;
                    continue;
                }
                std::size_t next = i + 1;
                while (!chosen[next])
                    ++next;
                const double span = at(next) - at(previous);
                const double t = span > 0. ? (at(i) - at(previous)) / span : .5;
                const auto expected = shift(previous) + (shift(next) - shift(previous)) * t;
                const double departure = cv::norm(shift(i) - expected);
                if (departure > farthest) {
                    farthest = departure;
                    worst = i;
                }
            }
            if (worst == count)
                break;
            chosen[worst] = true;
        }
        for (std::size_t i = 0; i < count; ++i)
            if (!chosen[i])
                left_out.insert(points[i]);
    }
    targets.erase(
        std::remove_if(targets.begin(), targets.end(),
                       [&](const ControlPoint *target) { return left_out.count(target) > 0; }),
        targets.end());
    return targets;
}
std::size_t splineTargetBound(const std::vector<ControlPoint> &controls) {
    std::size_t edited = 0, bound = 0;
    std::map<int, std::size_t> guides;
    for (const auto &control : controls)
        if (control.edited) {
            ++edited;
            if (straightGuidePoint(control))
                ++guides[control.guide_id];
            else
                ++bound;
        }
    if (edited <= kAllTargets)
        return edited;
    for (const auto &[id, count] : guides)
        bound += std::min(count, kGuideTargets);
    return bound;
}

std::vector<ControlPoint> interpolationConstraints(const std::vector<ControlPoint> &controls,
                                                   const std::array<double, 4> &reference) {
    std::vector<ControlPoint> constraints;
    for (const auto *target : splineTargets(controls))
        constraints.push_back(*target);
    const std::size_t targets = constraints.size();
    if (targets > kTargetLimit)
        throw RefusedEdit(pluralMessage("a page supports at most %zu explicitly edited controls",
                                        "a page supports at most %zu explicitly edited controls",
                                        kTargetLimit, kTargetLimit));
    std::set<int> edited_guides;
    std::vector<cv::Point2d> edited;
    for (const auto &control : controls)
        if (control.edited) {
            edited.push_back(control.anchor);
            if (control.guide_id >= 0)
                edited_guides.insert(control.guide_id);
        }
    std::vector<double> nearest(controls.size(), std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < controls.size(); ++i) {
        if (controls[i].edited || controls[i].music_corner >= 0 || controls[i].marker ||
            edited_guides.count(controls[i].guide_id))
            nearest[i] = -1;
        else
            for (const auto &anchor : edited) {
                const auto delta = controls[i].anchor - anchor;
                nearest[i] = std::min(nearest[i], delta.dot(delta));
            }
    }
    for (int sample = 0; sample < 48; ++sample) {
        auto best = std::max_element(nearest.begin(), nearest.end());
        if (best == nearest.end() || *best <= 1e-16)
            break;
        const auto index = static_cast<std::size_t>(best - nearest.begin());
        const auto anchor = controls[index].anchor;
        constraints.push_back({controls[index].id, anchor, anchor, false});
        nearest[index] = -1;
        for (std::size_t i = 0; i < nearest.size(); ++i)
            if (nearest[i] >= 0) {
                const auto delta = controls[i].anchor - anchor;
                nearest[i] = std::min(nearest[i], delta.dot(delta));
            }
    }
    const double width = reference[2] - reference[0], height = reference[3] - reference[1];
    if (constraints.size() == targets && width > 0. && height > 0.)
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column) {
                const cv::Point2d pin(reference[0] + width * column / 2.,
                                      reference[1] + height * row / 2.);
                const auto clear = [&](const ControlPoint &target) {
                    const double clearance = std::min(width, height) / 8.;
                    return cv::norm(target.anchor - pin) > clearance &&
                           cv::norm(target.position - pin) > clearance;
                };
                if (std::all_of(constraints.begin(),
                                constraints.begin() + static_cast<std::ptrdiff_t>(targets), clear))
                    constraints.push_back({0, pin, pin, false});
            }
    return constraints;
}
} // namespace

std::array<cv::Point2d, 4> musicRectangle(const PageModel &model) {
    const auto bounds = model.music_bounds;
    return {cv::Point2d(bounds[0], bounds[1]), cv::Point2d(bounds[2], bounds[1]),
            cv::Point2d(bounds[2], bounds[3]), cv::Point2d(bounds[0], bounds[3])};
}

namespace {
cv::Matx33d normalization(const std::array<cv::Point2d, 4> &points) {
    cv::Point2d centroid;
    for (const auto &point : points)
        centroid += point * .25;
    double distance = 0;
    for (const auto &point : points)
        distance += cv::norm(point - centroid) * .25;
    if (!(distance > 0))
        throw Error("the music rectangle has no area");
    const double scale = 1. / distance;
    return {scale, 0, -scale * centroid.x, 0, scale, -scale * centroid.y, 0, 0, 1};
}

cv::Matx33d homography(const std::array<cv::Point2d, 4> &from,
                       const std::array<cv::Point2d, 4> &to) {
    const auto from_normalization = normalization(from), to_normalization = normalization(to);
    cv::Matx<double, 8, 8> system;
    cv::Vec<double, 8> values;
    for (int i = 0; i < 4; ++i) {
        const auto p = applyHomography(from_normalization, from[i]);
        const auto q = applyHomography(to_normalization, to[i]);
        const double rows[2][8] = {{p.x, p.y, 1, 0, 0, 0, -q.x * p.x, -q.x * p.y},
                                   {0, 0, 0, p.x, p.y, 1, -q.y * p.x, -q.y * p.y}};
        for (int row = 0; row < 2; ++row) {
            for (int column = 0; column < 8; ++column)
                system(2 * i + row, column) = rows[row][column];
            values[2 * i + row] = row == 0 ? q.x : q.y;
        }
    }
    cv::Vec<double, 8> h;
    if (!cv::solve(system, values, h, cv::DECOMP_LU))
        throw Error("the corrected music corners do not define a perspective");
    const cv::Matx33d normalized(h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1);
    return to_normalization.inv() * normalized * from_normalization;
}
} // namespace

cv::Point2d applyHomography(const cv::Matx33d &homography, cv::Point2d point) {
    const double w = homography(2, 0) * point.x + homography(2, 1) * point.y + homography(2, 2);
    if (!(w > 0))
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    return {(homography(0, 0) * point.x + homography(0, 1) * point.y + homography(0, 2)) / w,
            (homography(1, 0) * point.x + homography(1, 1) * point.y + homography(1, 2)) / w};
}

std::optional<cv::Matx33d> keystoneHomography(const PageResult &page) {
    if (!page.keystone)
        return std::nullopt;
    for (const auto &corner : *page.keystone)
        if (!finite(corner))
            throw std::runtime_error("a corrected music corner is not a finite point");
    const auto rectangle = musicRectangle(page.model);
    auto matrix = homography(rectangle, *page.keystone);
    const auto centre = (rectangle[0] + rectangle[2]) * .5;
    if (matrix(2, 0) * centre.x + matrix(2, 1) * centre.y + matrix(2, 2) < 0)
        matrix *= -1.;
    return matrix;
}

struct EditMap::Data {
    cv::Point2d center;
    double scale = 1.;
    std::vector<cv::Point2d> sites;
    Eigen::MatrixXd coefficients;

    template <bool WithJacobian = true>
    std::pair<cv::Point2d, cv::Matx22d> evaluate(cv::Point2d point) const {
        const auto normalized = (point - center) / scale;
        const auto affine = sites.size();
        cv::Point2d displacement(coefficients(affine, 0), coefficients(affine, 1));
        displacement.x +=
            coefficients(affine + 1, 0) * normalized.x + coefficients(affine + 2, 0) * normalized.y;
        displacement.y +=
            coefficients(affine + 1, 1) * normalized.x + coefficients(affine + 2, 1) * normalized.y;
        cv::Matx22d jacobian(1 + coefficients(affine + 1, 0), coefficients(affine + 2, 0),
                             coefficients(affine + 1, 1), 1 + coefficients(affine + 2, 1));
        for (std::size_t i = 0; i < affine; ++i) {
            const auto delta = normalized - sites[i];
            const double squared = delta.dot(delta);
            const double basis = radialBasis(squared);
            displacement.x += coefficients(i, 0) * basis;
            displacement.y += coefficients(i, 1) * basis;
            if constexpr (WithJacobian) {
                if (squared > 1e-24) {
                    const auto gradient = delta * (2 * (std::log(squared) + 1));
                    jacobian(0, 0) += coefficients(i, 0) * gradient.x;
                    jacobian(0, 1) += coefficients(i, 0) * gradient.y;
                    jacobian(1, 0) += coefficients(i, 1) * gradient.x;
                    jacobian(1, 1) += coefficients(i, 1) * gradient.y;
                }
            }
        }
        return {point + displacement * scale, jacobian};
    }
};

EditMap::EditMap(const std::vector<ControlPoint> &controls,
                 const std::array<double, 4> &reference) {
    if (controls.size() > 250000)
        throw RefusedEdit(Message("a page supports at most 250000 observed editing handles"));
    bool changed = false;
    std::set<std::uint64_t> ids;
    std::set<int> music_corners;
    for (const auto &control : controls) {
        if (!finite(control.anchor) || !finite(control.position))
            throw std::invalid_argument("control coordinates must be finite");
        if (!ids.insert(control.id).second)
            throw RefusedEdit(Message("control identifiers must be unique"));
        if (control.music_corner < -1 || control.music_corner > 3 ||
            (control.music_corner >= 0 && !music_corners.insert(control.music_corner).second))
            throw RefusedEdit(Message("music corner identifiers must be unique and in range"));
        changed |= control.edited && control.anchor != control.position;
    }
    if (!changed)
        return;
    const auto constraints = interpolationConstraints(controls, reference);
    auto data = std::make_shared<Data>();
    for (const auto &control : constraints)
        data->center += control.position;
    data->center *= 1. / constraints.size();
    double spread = 0.;
    for (const auto &control : constraints)
        spread = std::max(spread, cv::norm(control.position - data->center));
    data->scale = spread > 0. ? std::max(spread, 1e-6) : 1.;
    std::vector<ControlPoint> unique;
    for (const auto &control : constraints) {
        auto duplicate = std::find_if(unique.begin(), unique.end(), [&](const auto &other) {
            return cv::norm(other.position - control.position) < data->scale * 1e-10;
        });
        if (duplicate != unique.end()) {
            if (cv::norm(duplicate->anchor - control.anchor) > data->scale * 1e-9)
                throw RefusedEdit(Message("Staff points placed too close together."));
        } else
            unique.push_back(control);
    }
    const int site_count = static_cast<int>(unique.size());
    Eigen::MatrixXd design = Eigen::MatrixXd::Zero(site_count + 3, site_count + 3);
    Eigen::MatrixXd response = Eigen::MatrixXd::Zero(site_count + 3, 2);
    for (const auto &control : unique)
        data->sites.push_back((control.position - data->center) / data->scale);
    for (int i = 0; i < site_count; ++i) {
        for (int j = 0; j < site_count; ++j) {
            const auto delta = data->sites[i] - data->sites[j];
            design(i, j) = radialBasis(delta.dot(delta));
        }
        design(i, site_count) = design(site_count, i) = 1.;
        design(i, site_count + 1) = design(site_count + 1, i) = data->sites[i].x;
        design(i, site_count + 2) = design(site_count + 2, i) = data->sites[i].y;
        const auto displacement = (unique[i].anchor - unique[i].position) / data->scale;
        response(i, 0) = displacement.x;
        response(i, 1) = displacement.y;
    }
    data->coefficients = design.completeOrthogonalDecomposition().solve(response);
    if (!data->coefficients.allFinite() ||
        (design * data->coefficients - response).cwiseAbs().maxCoeff() > 1e-7)
        throw Error("editing controls do not define a stable shared mapping");
    data_ = std::move(data);
}
bool EditMap::identity() const { return !data_; }
cv::Point2d EditMap::toBase(cv::Point2d edited) const {
    return data_ ? data_->evaluate<false>(edited).first : edited;
}
std::optional<EditMap::Spline> EditMap::spline() const {
    if (!data_)
        return std::nullopt;
    Spline spline;
    spline.center = data_->center;
    spline.scale = data_->scale;
    spline.sites = data_->sites;
    const auto &coefficients = data_->coefficients;
    for (std::size_t i = 0; i < data_->sites.size(); ++i)
        spline.weights.emplace_back(coefficients(i, 0), coefficients(i, 1));
    for (std::size_t i = 0; i < 3; ++i)
        spline.affine[i] = {coefficients(data_->sites.size() + i, 0),
                            coefficients(data_->sites.size() + i, 1)};
    return spline;
}
double EditMap::determinant(cv::Point2d edited) const {
    return data_ ? cv::determinant(data_->evaluate(edited).second) : 1.;
}
cv::Point2d EditMap::fromBase(cv::Point2d base) const {
    if (!data_)
        return base;
    cv::Point2d current = base;
    for (int iteration = 0; iteration < 32; ++iteration) {
        const auto [mapped, jacobian] = data_->evaluate(current);
        const auto error = mapped - base;
        const double norm = cv::norm(error);
        if (norm < data_->scale * 1e-10)
            return current;
        const double determinant = cv::determinant(jacobian);
        if (!std::isfinite(determinant) || determinant <= 1e-8)
            break;
        const cv::Vec2d change = jacobian.inv() * cv::Vec2d(error.x, error.y);
        bool improved = false;
        for (double step = 1.; step >= 1. / 128; step *= .5) {
            const auto candidate = current - cv::Point2d(change[0], change[1]) * step;
            if (cv::norm(data_->evaluate<false>(candidate).first - base) < norm) {
                current = candidate;
                improved = true;
                break;
            }
        }
        if (!improved)
            break;
    }
    return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
}

PageProjection::PageProjection(const PageModel &model)
    : PageModel(model), edits_({}, model.music_bounds) {}
PageProjection::PageProjection(const PageResult &page)
    : PageProjection(page, EditMap(page.controls, page.model.music_bounds)) {}
PageProjection::PageProjection(const PageResult &page, const EditMap &edits)
    : PageModel(page.model), edits_(edits), keystone_(keystoneHomography(page)) {
    if (keystone_)
        keystone_inverse_ = keystone_->inv();
    if (!hasEdits())
        return;
    const auto original = music_bounds;
    music_bounds = {1e100, 1e100, -1e100, -1e100};
    for (int i = 0; i <= 64; ++i) {
        const double u = original[0] + (original[2] - original[0]) * i / 64.;
        const double v = original[1] + (original[3] - original[1]) * i / 64.;
        for (const auto &point : {cv::Point2d(u, original[1]), cv::Point2d(u, original[3]),
                                  cv::Point2d(original[0], v), cv::Point2d(original[2], v)}) {
            const auto edited = edits_.fromBase(point);
            if (!finite(edited))
                throw Error("manual correction folds the page");
            music_bounds[0] = std::min(music_bounds[0], edited.x);
            music_bounds[1] = std::min(music_bounds[1], edited.y);
            music_bounds[2] = std::max(music_bounds[2], edited.x);
            music_bounds[3] = std::max(music_bounds[3], edited.y);
        }
    }
    json controls = json::array();
    for (const auto &control : page.controls)
        if (control.edited)
            controls.push_back({{"id", control.id},
                                {"anchor", point(control.anchor)},
                                {"position", point(control.position)}});
    diagnostics["manual_edit"] = {{"model", "one shared thin-plate page coordinate map"},
                                  {"controls", controls},
                                  {"observed_handles", page.controls.size()},
                                  {"original_resampling_passes", 1}};
    if (page.keystone) {
        json corners = json::array();
        for (const auto &corner : *page.keystone)
            corners.push_back(point(corner));
        diagnostics["manual_edit"]["keystone"] = {
            {"model", "perspective map of the music rectangle onto its corrected corners"},
            {"corners", corners}};
    }
}
cv::Point2d PageProjection::toBase(cv::Point2d edited) const {
    const auto corrected = edits_.toBase(edited);
    return keystone_ ? applyHomography(*keystone_, corrected) : corrected;
}
cv::Point2d PageProjection::fromBase(cv::Point2d base) const {
    return edits_.fromBase(keystone_inverse_ ? applyHomography(*keystone_inverse_, base) : base);
}
cv::Point2d PageProjection::forward(cv::Point2d point) const {
    return PageModel::forward(toBase(point));
}
cv::Point2d PageProjection::inverse(cv::Point2d point) const {
    return fromBase(PageModel::inverse(point));
}
std::vector<cv::Point2d> PageProjection::forward(const std::vector<cv::Point2d> &points) const {
    if (!hasEdits())
        return PageModel::forward(points);
    auto base = points;
    for (auto &point : base)
        point = toBase(point);
    return PageModel::forward(base);
}
std::vector<cv::Point2d> PageProjection::inverse(const std::vector<cv::Point2d> &points) const {
    auto flat = PageModel::inverse(points);
    if (hasEdits())
        for (auto &point : flat)
            point = fromBase(point);
    return flat;
}
bool PageProjection::hasEdits() const { return !edits_.identity() || keystone_; }
double PageProjection::editDeterminant(cv::Point2d point) const {
    double determinant = edits_.determinant(point);
    if (keystone_) {
        const auto corrected = edits_.toBase(point);
        const auto &h = *keystone_;
        const double w = h(2, 0) * corrected.x + h(2, 1) * corrected.y + h(2, 2);
        determinant *= w > 0 ? cv::determinant(h) / (w * w * w) : -1.;
    }
    return determinant;
}

namespace {
std::vector<ControlPoint> observedControls(const PageResult &page) {
    std::vector<ControlPoint> controls;
    int guide = 0;
    const auto append = [&](const std::vector<cv::Point2d> &observed, int axis) {
        const auto flat = page.model.inverse(observed);
        const int group = axis >= 0 ? guide++ : -1;
        for (const auto &location : flat)
            if (finite(location)) {
                ControlPoint point{controls.size() + 1, location, location, false};
                point.guide_id = group;
                point.guide_axis = axis;
                controls.push_back(point);
            }
    };
    for (const auto &staff : page.staves) {
        std::vector<cv::Point2d> observed;
        for (std::size_t sample = 0; sample < staff.x.size(); ++sample)
            for (int line = 0; line < 5; ++line)
                if (std::isfinite(staff.y[sample][line]))
                    observed.emplace_back(staff.x[sample], staff.y[sample][line]);
        append(observed, -1);
    }
    if (page.evidence) {
        for (const auto &line : page.evidence->text_baselines)
            append(line, 1);
        for (const auto &[name, line] : page.evidence->page_edges)
            append(line, name == "left" || name == "right" ? 0 : 1);
        for (const auto &line : page.evidence->reference_lines)
            append(line.points, line.orientation);
    }
    if (controls.empty() && !withoutAutoCorrection(page)) {
        const auto bounds = page.model.music_bounds;
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x) {
                const cv::Point2d location(bounds[0] + (bounds[2] - bounds[0]) * x / 2.,
                                           bounds[1] + (bounds[3] - bounds[1]) * y / 2.);
                controls.push_back({controls.size() + 1, location, location, false});
            }
    }
    return controls;
}
struct FreeIds {
    std::uint64_t id = 1;
    int guide = 0;
};
FreeIds freeIds(const std::vector<ControlPoint> &controls) {
    FreeIds free;
    for (const auto &control : controls) {
        free.id = std::max(free.id, control.id + 1);
        free.guide = std::max(free.guide, control.guide_id + 1);
    }
    return free;
}
FreeIds freeIds(const PageResult &page) {
    auto free = freeIds(page.controls);
    if (!page.automatic_model) {
        const auto observed = freeIds(observedControls(page));
        free.id = std::max(free.id, observed.id);
        free.guide = std::max(free.guide, observed.guide);
    }
    return free;
}
void addRectangleCornersFrom(PageResult &page, std::uint64_t id) {
    const EditMap mapping(page.controls, page.model.music_bounds);
    const auto corners = musicRectangle(page.model);
    std::array<bool, 4> present{};
    for (const auto &control : page.controls)
        if (control.music_corner >= 0)
            present.at(control.music_corner) = true;
    for (int corner = 0; corner < 4; ++corner) {
        if (present[corner])
            continue;
        const auto position = mapping.fromBase(corners[corner]);
        if (!finite(position))
            throw Error("manual correction cannot project a corner of the perspective rectangle");
        page.controls.push_back({id++, corners[corner], position, false, corner});
    }
}
} // namespace

std::vector<ControlPoint> initialControls(const PageResult &page) {
    auto initialized = page;
    initialized.controls = observedControls(page);
    if (!page.staves.empty())
        addRectangleCornersFrom(initialized, freeIds(initialized.controls).id);
    return initialized.controls;
}

void addMissingMusicCorners(PageResult &page) {
    if (!page.staves.empty())
        addRectangleCorners(page);
}
namespace {
bool onSide(cv::Point2d point, cv::Point2d first, cv::Point2d second) {
    const auto along = second - first, offset = point - first;
    const double length_squared = along.dot(along);
    if (!(length_squared > 0.))
        return false;
    const double t = offset.dot(along) / length_squared;
    const double distance = std::abs(offset.x * along.y - offset.y * along.x);
    return t >= -.1 && t <= 1.1 && distance <= 1e-4 * length_squared;
}
std::array<std::optional<cv::Point2d>, 4>
rectangleCorners(const std::vector<ControlPoint> &controls) {
    std::array<std::optional<cv::Point2d>, 4> corners;
    for (const auto &control : controls)
        if (control.music_corner >= 0 && control.music_corner < 4)
            corners.at(static_cast<std::size_t>(control.music_corner)) = control.position;
    return corners;
}
constexpr std::size_t kSideCorners[4][2] = {{0, 1}, {1, 2}, {3, 2}, {0, 3}};
} // namespace

void markRectangleSides(std::vector<ControlPoint> &controls) {
    const auto corners = rectangleCorners(controls);
    for (int side = 0; side < 4; ++side) {
        const auto &first = corners[kSideCorners[side][0]],
                   &second = corners[kSideCorners[side][1]];
        if (!first || !second)
            continue;
        std::map<int, bool> on_side;
        for (const auto &control : controls)
            if (control.guide_id >= 0) {
                auto &all_on_side = on_side.try_emplace(control.guide_id, true).first->second;
                all_on_side = all_on_side && control.edited && control.music_corner < 0 &&
                              control.rectangle_side < 0 &&
                              onSide(control.position, *first, *second);
            }
        for (auto &control : controls)
            if (control.guide_id >= 0 && on_side[control.guide_id])
                control.rectangle_side = side;
    }
}
void addRectangleCorners(PageResult &page) { addRectangleCornersFrom(page, freeIds(page).id); }
EditMap validatePage(const Document &document, const PageResult &page) {
    EditMap mapping(page.controls, page.model.music_bounds);
    const PageProjection projection(page, mapping);
    if (!projection.hasEdits())
        return mapping;
    const auto size = sourceSize(document);
    (void)canvasForImage(projection, size, document.analysis_scale, combinedOptions(document, {}));
    for (int y = 0; y <= 64; ++y)
        for (int x = 0; x <= 64; ++x) {
            const cv::Point2d source((size.width - 1) * x / 64., (size.height - 1) * y / 64.);
            const auto flat = projection.inverse(source * document.analysis_scale);
            if (!finite(flat) || projection.editDeterminant(flat) <= 1e-6)
                throw Error("manual correction would fold the original photograph");
        }
    for (const auto &control : page.controls)
        if (projection.editDeterminant(control.position) <= 1e-6)
            throw Error("manual correction would fold near an editing control");
    return mapping;
}

namespace {
PageResult validated(const Document &document, PageResult candidate) {
    const auto mapping = validatePage(document, candidate);
    for (auto &control : candidate.controls)
        if (!control.edited) {
            control.position = mapping.fromBase(control.anchor);
            if (!finite(control.position))
                throw Error("manual correction cannot project every observed point");
        }
    return candidate;
}

struct GuideChord {
    int axis = 0;
    double line = 0.;
    std::array<cv::Point2d, 2> ends;
    bool operator==(const GuideChord &other) const {
        return axis == other.axis && line == other.line && ends == other.ends;
    }
};

std::map<int, std::vector<const ControlPoint *>>
straightGuides(const std::vector<ControlPoint> &controls) {
    std::map<int, std::vector<const ControlPoint *>> guides;
    for (const auto &control : controls)
        if (straightGuidePoint(control))
            guides[control.guide_id].push_back(&control);
    return guides;
}
double guideLine(const std::vector<const ControlPoint *> &points) {
    const int axis = points.front()->guide_axis;
    double sum = 0.;
    for (const auto *point : points)
        sum += across(point->position, axis);
    return sum / points.size();
}
std::pair<const ControlPoint *, const ControlPoint *>
endsAlong(const std::vector<const ControlPoint *> &points) {
    const int axis = points.front()->guide_axis;
    const auto [first, last] =
        std::minmax_element(points.begin(), points.end(), [axis](const auto *a, const auto *b) {
            return along(a->position, axis) < along(b->position, axis);
        });
    return {*first, *last};
}
std::vector<GuideChord> guideChords(const std::vector<ControlPoint> &controls,
                                    const std::function<cv::Point2d(cv::Point2d)> &fitted) {
    std::vector<GuideChord> chords;
    for (const auto &[id, points] : straightGuides(controls)) {
        if (std::any_of(points.begin(), points.end(), [](const ControlPoint *point) {
                return point->rectangle_side >= 0 || point->local;
            }))
            continue;
        const int axis = points.front()->guide_axis;
        const auto [first, last] = endsAlong(points);
        if (along(last->position, axis) > along(first->position, axis))
            chords.push_back(
                {axis, guideLine(points), {fitted(first->anchor), fitted(last->anchor)}});
    }
    return chords;
}

double quadArea(const std::array<cv::Point2d, 4> &quad) {
    double twice = 0.;
    for (int corner = 0; corner < 4; ++corner) {
        const auto &a = quad[corner], &b = quad[(corner + 1) % 4];
        twice += a.x * b.y - a.y * b.x;
    }
    return twice / 2;
}
bool wholePage(const std::array<cv::Point2d, 4> &keystone,
               const std::array<cv::Point2d, 4> &rectangle) {
    for (int corner = 0; corner < 4; ++corner) {
        const auto a = keystone[(corner + 1) % 4] - keystone[corner],
                   b = keystone[(corner + 2) % 4] - keystone[(corner + 1) % 4];
        if (!(a.x * b.y - a.y * b.x > 0.))
            return false;
    }
    const double ratio = quadArea(keystone) / quadArea(rectangle);
    return ratio >= .25 && ratio <= 4.;
}

cv::Point2d project(const cv::Matx33d &homography, cv::Point2d point) {
    const double w = homography(2, 0) * point.x + homography(2, 1) * point.y + homography(2, 2);
    if (!(std::abs(w) > 1e-12))
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    return {(homography(0, 0) * point.x + homography(0, 1) * point.y + homography(0, 2)) / w,
            (homography(1, 0) * point.x + homography(1, 1) * point.y + homography(1, 2)) / w};
}

std::vector<std::optional<std::array<cv::Point2d, 4>>>
solveKeystone(const std::array<cv::Point2d, 4> &rectangle, const std::array<bool, 4> &placed,
              std::array<cv::Point2d, 4> corners, const std::array<cv::Point2d, 4> &start,
              const std::vector<GuideChord> &chords) {
    std::vector<int> free;
    for (int corner = 0; corner < 4; ++corner)
        if (!placed[corner]) {
            free.push_back(corner);
            corners[corner] = rectangle[corner];
        }
    const double scale = cv::norm(rectangle[2] - rectangle[0]);
    const auto keystone = [&](std::array<cv::Point2d, 4> solved) {
        bool corrected = false;
        for (int corner = 0; corner < 4; ++corner)
            if (placed[corner] || cv::norm(solved[corner] - rectangle[corner]) > 1e-12 * scale)
                corrected = true;
            else
                solved[corner] = rectangle[corner];
        return corrected ? std::optional<std::array<cv::Point2d, 4>>(solved) : std::nullopt;
    };
    if (chords.empty() || free.empty())
        return {keystone(corners)};
    constexpr double kGuideWeight = 1e3, kGuideKnee = .1;
    constexpr double kAffineWeight = 30.;
    const bool affine = free.size() == 4;
    constexpr double kAreaWeight = 1.;
    const double rectangle_area = quadArea(rectangle);
    const int unknowns = static_cast<int>(2 * free.size());
    const int count = unknowns + static_cast<int>(2 * chords.size()) + (affine ? 2 : 0) + 1;
    const int chord_rows = unknowns, chord_end = unknowns + static_cast<int>(2 * chords.size());
    constexpr double kUnmet = 1e6;
    const auto residuals = [&](const Eigen::VectorXd &x) {
        auto trial = corners;
        for (std::size_t i = 0; i < free.size(); ++i)
            trial[free[i]] = {x[2 * i], x[2 * i + 1]};
        Eigen::VectorXd values(count);
        for (std::size_t i = 0; i < free.size(); ++i) {
            values[2 * i] = (trial[free[i]].x - rectangle[free[i]].x) / scale;
            values[2 * i + 1] = (trial[free[i]].y - rectangle[free[i]].y) / scale;
        }
        std::optional<cv::Matx33d> inverse;
        try {
            inverse = homography(rectangle, trial).inv();
        } catch (const std::runtime_error &) {
        }
        int row = unknowns;
        for (const auto &chord : chords)
            for (const auto &end : chord.ends) {
                const double off_line =
                    inverse ? (across(project(*inverse, end), chord.axis) - chord.line) / scale
                            : std::numeric_limits<double>::quiet_NaN();
                values[row++] = std::isfinite(off_line) ? off_line * kGuideWeight : kUnmet;
            }
        if (affine) {
            const auto skew = (trial[0] + trial[2] - trial[1] - trial[3]) * (1. / scale);
            values[row++] = skew.x * kAffineWeight;
            values[row++] = skew.y * kAffineWeight;
        }
        const double ratio = quadArea(trial) / rectangle_area;
        values[row++] = ratio > 1e-9 ? std::log(ratio) * kAreaWeight : 1e6;
        return values;
    };
    const auto costOf = [&](const Eigen::VectorXd &values) {
        double cost = 0.;
        for (int row = 0; row < count; ++row) {
            const double value = values[row], relative = value / kGuideKnee;
            cost += row >= chord_rows && row < chord_end && std::abs(value) < kUnmet
                        ? kGuideKnee * kGuideKnee * std::log1p(relative * relative)
                        : value * value;
        }
        return cost;
    };
    const auto solve = [&](const std::array<cv::Point2d, 4> &from) {
        Eigen::VectorXd x(unknowns);
        for (std::size_t i = 0; i < free.size(); ++i) {
            x[2 * i] = from[free[i]].x;
            x[2 * i + 1] = from[free[i]].y;
        }
        Eigen::VectorXd values = residuals(x);
        double cost = costOf(values), damping = 1e-3;
        for (int iteration = 0; iteration < 100; ++iteration) {
            Eigen::MatrixXd jacobian(count, unknowns);
            const double step = 1e-7 * scale;
            for (int j = 0; j < unknowns; ++j) {
                Eigen::VectorXd forward = x, backward = x;
                forward[j] += step;
                backward[j] -= step;
                jacobian.col(j) = (residuals(forward) - residuals(backward)) / (2 * step);
            }
            Eigen::VectorXd weighted = values;
            for (int row = chord_rows; row < chord_end; ++row)
                if (std::abs(values[row]) < kUnmet) {
                    const double relative = values[row] / kGuideKnee,
                                 weight = 1. / std::sqrt(1. + relative * relative);
                    weighted[row] *= weight;
                    jacobian.row(row) *= weight;
                }
            const Eigen::MatrixXd normal = jacobian.transpose() * jacobian;
            const Eigen::VectorXd gradient = jacobian.transpose() * weighted;
            bool improved = false, converged = false;
            while (!improved && damping < 1e12) {
                Eigen::MatrixXd damped = normal;
                damped.diagonal() += damping * normal.diagonal().cwiseMax(1e-12);
                const Eigen::VectorXd change = damped.ldlt().solve(-gradient);
                const Eigen::VectorXd trial = x + change;
                const Eigen::VectorXd trial_values = residuals(trial);
                const double trial_cost = costOf(trial_values);
                if (trial_cost < cost) {
                    converged = change.norm() < 1e-12 * scale || cost - trial_cost < 1e-15 * cost;
                    x = trial;
                    values = trial_values;
                    cost = trial_cost;
                    damping = std::max(damping / 3, 1e-12);
                    improved = true;
                } else
                    damping *= 4;
            }
            if (!improved || converged)
                break;
        }
        auto solved = corners;
        for (std::size_t i = 0; i < free.size(); ++i)
            solved[free[i]] = {x[2 * i], x[2 * i + 1]};
        return std::make_pair(cost, solved);
    };
    std::vector<std::pair<double, std::array<cv::Point2d, 4>>> solutions{solve(start)};
    double turn = 0.;
    for (const auto &chord : chords) {
        const auto direction = chord.ends[1] - chord.ends[0];
        const double angle = std::atan2(direction.y, direction.x);
        const double axis = chord.axis == 0 ? CV_PI / 2 : 0.;
        const double lean = std::remainder(axis - angle, CV_PI);
        if (std::abs(lean) > std::abs(turn))
            turn = lean;
    }
    if (std::abs(turn) > 1e-3) {
        const auto centre = (rectangle[0] + rectangle[2]) * .5;
        const double c = std::cos(-turn), s = std::sin(-turn);
        auto turned = rectangle;
        for (auto &corner : turned) {
            const auto offset = corner - centre;
            corner = centre + cv::Point2d(c * offset.x - s * offset.y, s * offset.x + c * offset.y);
        }
        solutions.push_back(solve(turned));
    }
    std::stable_sort(solutions.begin(), solutions.end(),
                     [](const auto &a, const auto &b) { return a.first < b.first; });
    std::vector<std::optional<std::array<cv::Point2d, 4>>> keystones;
    for (const auto &[cost, solved] : solutions)
        keystones.push_back(keystone(solved));
    return keystones;
}

std::optional<cv::Point2d> contentUnder(const EditMap &mapping,
                                        const std::optional<cv::Matx33d> &keystone,
                                        cv::Point2d place) {
    const auto anchor = mapping.toBase(place);
    if (!finite(anchor) || (keystone && !finite(applyHomography(*keystone, anchor))))
        return std::nullopt;
    return anchor;
}

template <typename Place, typename Reaches>
Place furthest(Place reachable, Place beyond, const Reaches &reaches, int halvings = 20) {
    if (reaches(beyond))
        return beyond;
    for (int step = 0; step < halvings; ++step) {
        const Place middle = (reachable + beyond) * .5;
        (reaches(middle) ? reachable : beyond) = middle;
    }
    return reachable;
}

void commitControls(Document &document, std::size_t page, std::vector<ControlPoint> controls,
                    const std::array<bool, 4> &placed,
                    const std::array<cv::Point2d, 4> &corner_content) {
    auto candidate = document.pages.at(page);
    const auto targets = splineTargetBound(controls);
    if (targets > kMaximumTargets && targets > splineTargetBound(candidate.controls))
        throw RefusedEdit(Message("too many edited points on the page (at most %zu, counting at "
                                  "most %zu of each straight guide): remove some guides or "
                                  "points first",
                                  kMaximumTargets, kGuideTargets));
    const auto old_keystone = keystoneHomography(candidate);
    const auto fitted = [&](cv::Point2d anchor) {
        return old_keystone ? applyHomography(*old_keystone, anchor) : anchor;
    };
    const auto rectangle = musicRectangle(candidate.model);
    std::map<std::uint64_t, const ControlPoint *> before;
    for (const auto &control : candidate.controls)
        before[control.id] = &control;
    std::set<int> changed_guides;
    for (const auto &control : controls) {
        const auto found = before.find(control.id);
        if (straightGuidePoint(control) &&
            (found == before.end() || found->second->anchor != control.anchor ||
             found->second->position != control.position || !found->second->edited))
            changed_guides.insert(control.guide_id);
    }
    for (auto &control : controls)
        if (control.local && changed_guides.count(control.guide_id))
            control.local = false;
    std::map<int, double> lines;
    for (const auto &[id, points] : straightGuides(controls)) {
        lines[id] = guideLine(points);
        const int axis = points.front()->guide_axis;
        const auto [first, last] = endsAlong(points);
        if (points.size() > 1 && changed_guides.count(id) &&
            !(along(last->position, axis) - along(first->position, axis) >
              1e-9 * cv::norm(rectangle[2] - rectangle[0])))
            throw RefusedEdit(axis == 0
                                  ? Message("a vertical guide's points must lie one above another")
                                  : Message("a horizontal guide's points must lie side by side"));
    }
    const auto chords = guideChords(controls, fitted);
    bool perspective_changed =
        placed != candidate.placed_corners || chords != guideChords(candidate.controls, fitted);
    for (std::size_t corner = 0; corner < 4; ++corner)
        perspective_changed =
            perspective_changed ||
            (placed[corner] &&
             (!candidate.keystone || (*candidate.keystone)[corner] != corner_content[corner]));
    const auto start = candidate.keystone.value_or(rectangle);
    candidate.placed_corners = placed;
    const auto corner_handles = rectangleCorners(controls);
    const auto sideEnd = [&](const ControlPoint &control) -> std::optional<std::size_t> {
        if (control.rectangle_side < 0 || control.rectangle_side > 3 ||
            !straightGuidePoint(control))
            return std::nullopt;
        for (const auto corner : kSideCorners[control.rectangle_side])
            if (corner_handles[corner] && cv::norm(control.position - *corner_handles[corner]) <=
                                              1e-6 * cv::norm(rectangle[2] - rectangle[0]))
                return corner;
        return std::nullopt;
    };
    const auto arrange = [&](const std::optional<std::array<cv::Point2d, 4>> &keystone,
                             double reach, double changed_reach) {
        auto attempt = candidate;
        attempt.keystone = keystone;
        const bool same_perspective = keystone == candidate.keystone;
        const auto new_keystone = keystoneHomography(attempt);
        const cv::Matx33d new_inverse = new_keystone ? new_keystone->inv() : cv::Matx33d::eye();
        auto moved = controls;
        for (auto &control : moved) {
            if (control.music_corner >= 0)
                continue;
            if (const auto corner = sideEnd(control)) {
                control.anchor = rectangle[*corner];
                continue;
            }
            const auto content = fitted(control.anchor);
            const auto anchor = same_perspective ? control.anchor
                                : new_keystone   ? applyHomography(new_inverse, content)
                                                 : content;
            if (!finite(anchor))
                throw Error("the perspective correction would fold the page");
            if (straightGuidePoint(control)) {
                const int axis = control.guide_axis;
                const bool changed = changed_guides.count(control.guide_id) > 0;
                auto place = control.position;
                if (changed)
                    setAcross(place, axis, lines.at(control.guide_id));
                setAlong(place, axis,
                         along(control.position, axis) + along(anchor, axis) -
                             along(control.anchor, axis));
                const double share = changed ? changed_reach : reach;
                control.position = share >= 1. ? place : anchor + (place - anchor) * share;
            }
            control.anchor = anchor;
        }
        attempt.controls = std::move(moved);
        return validated(document, std::move(attempt));
    };
    const auto keystones =
        perspective_changed
            ? solveKeystone(rectangle, placed, corner_content, start, chords)
            : std::vector<std::optional<std::array<cv::Point2d, 4>>>{candidate.keystone};
    std::exception_ptr failure;
    for (const auto &keystone : keystones) {
        try {
            document.pages.at(page) = arrange(keystone, 1., 1.);
            return;
        } catch (const std::exception &) {
            if (!failure)
                failure = std::current_exception();
        }
    }
    const auto current = candidate.keystone.value_or(rectangle);
    auto target = current;
    if (perspective_changed)
        for (const auto &keystone : keystones)
            if (wholePage(keystone.value_or(rectangle), rectangle)) {
                target = keystone.value_or(rectangle);
                break;
            }
    const auto blend = [&](double t) -> std::optional<std::array<cv::Point2d, 4>> {
        std::array<cv::Point2d, 4> corners;
        bool corrected = false;
        for (std::size_t corner = 0; corner < 4; ++corner) {
            corners[corner] = current[corner] + (target[corner] - current[corner]) * t;
            corrected = corrected || placed[corner] || corners[corner] != rectangle[corner];
        }
        return corrected ? std::optional<std::array<cv::Point2d, 4>>(corners) : std::nullopt;
    };
    const auto furthestPage = [](const std::function<PageResult(double)> &trial) {
        auto best = trial(0.);
        furthest(
            0., 1.,
            [&](double share) {
                try {
                    best = trial(share);
                    return true;
                } catch (const std::exception &) {
                    return false;
                }
            },
            6);
        return best;
    };
    const auto partWay = [&](bool keep_others) {
        double reached = 0.;
        if (target != current)
            (void)furthestPage([&](double t) {
                auto page_state = arrange(blend(t), keep_others ? 1. : 0., 0.);
                reached = t;
                return page_state;
            });
        const auto keystone = blend(reached);
        return furthestPage(
            [&](double share) { return arrange(keystone, keep_others ? 1. : share, share); });
    };
    try {
        document.pages.at(page) = partWay(true);
    } catch (const std::exception &) {
        try {
            document.pages.at(page) = partWay(false);
        } catch (const std::exception &) {
            std::rethrow_exception(failure);
        }
    }
}

void commitControls(Document &document, std::size_t page, std::vector<ControlPoint> controls) {
    const auto &current = document.pages.at(page);
    commitControls(document, page, std::move(controls), current.placed_corners,
                   current.keystone.value_or(musicRectangle(current.model)));
}

std::set<int> sideGuides(const std::vector<ControlPoint> &controls, int side) {
    std::set<int> guides;
    for (const auto &control : controls)
        if (control.rectangle_side == side && control.guide_id >= 0)
            guides.insert(control.guide_id);
    return guides;
}
void removeRectangle(std::vector<ControlPoint> &controls) {
    std::set<int> bends;
    for (int side = 0; side < 4; ++side)
        for (const int guide : sideGuides(controls, side))
            bends.insert(guide);
    controls.erase(std::remove_if(controls.begin(), controls.end(),
                                  [&](const ControlPoint &control) {
                                      return control.music_corner >= 0 ||
                                             (control.guide_id >= 0 &&
                                              bends.count(control.guide_id));
                                  }),
                   controls.end());
}

struct PerspectiveRectangle {
    struct BendPoint {
        ControlPoint control;
        int side = 0;
        double t = 0.;
        cv::Point2d photographed;
    };
    bool shown = false;
    std::array<bool, 4> placed{};
    std::array<cv::Point2d, 4> photographed{};
    std::vector<BendPoint> bends{};
};
PerspectiveRectangle perspectiveRectangle(const PageResult &page) {
    PerspectiveRectangle rectangle;
    rectangle.shown =
        std::any_of(page.controls.begin(), page.controls.end(),
                    [](const ControlPoint &control) { return control.music_corner >= 0; });
    if (!rectangle.shown)
        return rectangle;
    if (page.keystone)
        for (std::size_t corner = 0; corner < 4; ++corner)
            if (page.placed_corners[corner]) {
                const auto photographed = page.model.forward((*page.keystone)[corner]);
                rectangle.placed[corner] = finite(photographed);
                rectangle.photographed[corner] = photographed;
            }
    const auto keystone = keystoneHomography(page);
    const auto corners = rectangleCorners(page.controls);
    for (int side = 0; side < 4; ++side) {
        if (!corners[kSideCorners[side][0]] || !corners[kSideCorners[side][1]])
            continue;
        const auto first = *corners[kSideCorners[side][0]],
                   second = *corners[kSideCorners[side][1]];
        const auto along = second - first;
        for (const int guide : sideGuides(page.controls, side)) {
            std::vector<PerspectiveRectangle::BendPoint> points;
            for (const auto &control : page.controls)
                if (control.guide_id == guide) {
                    const auto content =
                        keystone ? applyHomography(*keystone, control.anchor) : control.anchor;
                    points.push_back({control, side,
                                      (control.position - first).dot(along) / along.dot(along),
                                      page.model.forward(content)});
                }
            if (std::all_of(points.begin(), points.end(),
                            [](const auto &point) { return finite(point.photographed); }))
                rectangle.bends.insert(rectangle.bends.end(), points.begin(), points.end());
        }
    }
    return rectangle;
}
void restoreRectangle(Document &document, std::size_t page, PageResult candidate,
                      const PerspectiveRectangle &rectangle) {
    const auto reference = musicRectangle(candidate.model);
    auto plain = candidate;
    if (rectangle.shown) {
        addRectangleCorners(candidate);
        plain = candidate;
        auto [id, guide] = freeIds(candidate);
        const auto corners = rectangleCorners(candidate.controls);
        std::map<int, int> guides;
        std::set<int> unreachable;
        std::vector<ControlPoint> bends;
        for (const auto &point : rectangle.bends) {
            auto control = point.control;
            const auto first = *corners[kSideCorners[point.side][0]],
                       second = *corners[kSideCorners[point.side][1]];
            control.id = id++;
            control.guide_id = guides.try_emplace(point.control.guide_id, guide).first->second;
            if (control.guide_id == guide)
                ++guide;
            control.position = first + (second - first) * point.t;
            control.anchor = candidate.model.inverse(point.photographed);
            if (!finite(control.anchor))
                unreachable.insert(control.guide_id);
            bends.push_back(control);
        }
        for (const auto &control : bends)
            if (!unreachable.count(control.guide_id))
                candidate.controls.push_back(control);
    }
    auto content = reference;
    std::array<bool, 4> placed{};
    for (std::size_t corner = 0; corner < 4; ++corner)
        if (rectangle.placed[corner]) {
            const auto fitted = candidate.model.inverse(rectangle.photographed[corner]);
            if (finite(fitted)) {
                content[corner] = fitted;
                placed[corner] = true;
            }
        }
    const auto original = std::exchange(document.pages.at(page), candidate);
    try {
        try {
            commitControls(document, page, candidate.controls, placed, content);
            const auto &keystone = document.pages.at(page).keystone;
            for (std::size_t corner = 0; corner < 4; ++corner)
                if (placed[corner] &&
                    (!keystone || cv::norm((*keystone)[corner] - content[corner]) >
                                      1e-9 * cv::norm(reference[2] - reference[0])))
                    throw std::runtime_error("the page cannot take its placed corners");
        } catch (const RefusedEdit &) {
            throw;
        } catch (const std::runtime_error &) {
            document.pages.at(page) = plain;
            commitControls(document, page, plain.controls, {}, reference);
        }
    } catch (...) {
        document.pages.at(page) = original;
        throw;
    }
}

PageModel uncorrectedModel(const PageModel &automatic, cv::Size size) {
    auto model = unwarpedFit(size).model;
    const cv::Point2d centre(size.width * .5, size.height * .5);
    cv::Point2d low(size.width - 1., size.height - 1.), high(0., 0.);
    for (const auto &point : automatic.forward(perimeter(automatic.music_bounds, 32)))
        if (finite(point)) {
            low = {std::min(low.x, point.x), std::min(low.y, point.y)};
            high = {std::max(high.x, point.x), std::max(high.y, point.y)};
        }
    low = {std::max(low.x, 0.), std::max(low.y, 0.)};
    high = {std::min(high.x, size.width - 1.), std::min(high.y, size.height - 1.)};
    if (high.x - low.x >= 2 && high.y - low.y >= 2)
        model.music_bounds = {low.x - centre.x, low.y - centre.y, high.x - centre.x,
                              high.y - centre.y};
    auto diagnostics = nlohmann::json::object();
    for (const char *key : {"page_side", "source_region", "spread_division", "input_quarter_turns",
                            "content_assessment"})
        if (automatic.diagnostics.contains(key))
            diagnostics[key] = automatic.diagnostics.at(key);
    diagnostics["mode"] = "passthrough";
    diagnostics["geometry"] = "identity";
    diagnostics["reason"] = "correction_cleared";
    diagnostics["music_bounds"] = model.music_bounds;
    model.diagnostics = std::move(diagnostics);
    return model;
}
} // namespace

std::optional<std::array<double, 4>>
followedCrop(const Document &document, const PageResult &before, const PageResult &after) {
    if (!before.custom_crop)
        return std::nullopt;
    try {
        const PageProjection old_projection(before), new_projection(after);
        const auto size = sourceSize(document);
        const double right = (size.width - 1) * document.analysis_scale,
                     bottom = (size.height - 1) * document.analysis_scale;
        cv::Point2d low(1e300, 1e300), high(-1e300, -1e300);
        for (const auto &point : perimeter(*before.custom_crop, 32)) {
            auto photographed = old_projection.forward(point);
            if (!finite(photographed))
                return std::nullopt;
            photographed = {std::clamp(photographed.x, 0., right),
                            std::clamp(photographed.y, 0., bottom)};
            const auto flat = new_projection.inverse(photographed);
            if (!finite(flat))
                return std::nullopt;
            low = {std::min(low.x, flat.x), std::min(low.y, flat.y)};
            high = {std::max(high.x, flat.x), std::max(high.y, flat.y)};
        }
        if (!(high.x > low.x && high.y > low.y))
            return std::nullopt;
        return std::array<double, 4>{low.x, low.y, high.x, high.y};
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

namespace {
struct Observations {
    std::map<std::uint64_t, ControlPoint> controls;
    double tolerance = 0.;

    explicit Observations(const PageResult &page) {
        const auto rectangle = musicRectangle(page.model);
        tolerance = 1e-9 * cv::norm(rectangle[2] - rectangle[0]);
        if (page.automatic_model)
            return;
        const auto keystone = keystoneHomography(page);
        const cv::Matx33d inverse = keystone ? keystone->inv() : cv::Matx33d::eye();
        for (auto control : initialControls(page)) {
            if (control.music_corner >= 0)
                continue;
            if (keystone)
                control.anchor = applyHomography(inverse, control.anchor);
            if (!finite(control.anchor))
                continue;
            control.position = control.anchor;
            controls.emplace(control.id, control);
        }
    }
    const ControlPoint *of(const ControlPoint &control) const {
        const auto found = controls.find(control.id);
        if (found == controls.end() || control.music_corner >= 0)
            return nullptr;
        const auto &observation = found->second;
        const bool same = control.guide_id >= 0
                              ? control.guide_id == observation.guide_id
                              : cv::norm(control.anchor - observation.anchor) <= tolerance;
        return same ? &observation : nullptr;
    }
};

void refuseCrowded(const Document &document, const PageResult &page,
                   const std::vector<ControlPoint> &controls, const ControlPoint &placed) {
    const double pixel = document.analysis_scale / page.model.pixel_scale;
    for (const auto &control : controls)
        if (control.edited && control.id != placed.id &&
            cv::norm(control.position - placed.position) < pixel &&
            cv::norm(control.anchor - placed.anchor) > pixel)
            throw RefusedEdit(Message("Staff points placed too close together."));
}

void moveControl(const PageResult &page, ControlPoint &control, cv::Point2d position,
                 std::optional<EditMap> &mapping) {
    if (!finite(position))
        throw std::invalid_argument("a control needs a finite position");
    if (!straightGuidePoint(control)) {
        control.position = position;
        control.edited = true;
        control.guide_id = control.guide_axis = -1;
        return;
    }
    if (!mapping)
        mapping.emplace(page.controls, page.model.music_bounds);
    const auto keystone = keystoneHomography(page);
    position = furthest(control.position, position, [&](cv::Point2d place) {
        return contentUnder(*mapping, keystone, place).has_value();
    });
    const auto anchor = contentUnder(*mapping, keystone, position);
    if (!anchor)
        throw Error("the guide cannot reach beyond the photograph");
    control.anchor = *anchor;
    setAlong(control.position, control.guide_axis, along(position, control.guide_axis));
}

void removeControl(std::vector<ControlPoint> &controls, std::vector<ControlPoint>::iterator found) {
    const int guide = straightGuidePoint(*found) ? found->guide_id : -1;
    const int side = found->rectangle_side;
    controls.erase(found);
    const auto on_guide = [guide](const ControlPoint &control) {
        return guide >= 0 && control.guide_id == guide && straightGuidePoint(control);
    };
    const auto corners = rectangleCorners(controls);
    const auto side_end = [&](const ControlPoint &control) {
        if (side < 0 || side > 3)
            return false;
        const auto &first = corners[kSideCorners[side][0]],
                   &second = corners[kSideCorners[side][1]];
        return first && second &&
               std::min(cv::norm(control.position - *first),
                        cv::norm(control.position - *second)) <= 1e-6 * cv::norm(*second - *first);
    };
    if (std::count_if(controls.begin(), controls.end(), on_guide) == 1 ||
        (side >= 0 && std::all_of(controls.begin(), controls.end(), [&](const auto &control) {
             return !on_guide(control) || side_end(control);
         })))
        controls.erase(std::remove_if(controls.begin(), controls.end(), on_guide), controls.end());
}

std::vector<ControlPoint>::iterator findControl(std::vector<ControlPoint> &controls,
                                                std::uint64_t id) {
    return std::find_if(controls.begin(), controls.end(),
                        [id](const ControlPoint &control) { return control.id == id; });
}

bool anyCornerPlaced(const PageResult &page) {
    return std::any_of(page.placed_corners.begin(), page.placed_corners.end(),
                       [](bool corner) { return corner; });
}
} // namespace
} // namespace dewarper::detail

namespace dewarper {
void setControlPoints(Document &document, std::size_t page,
                      const std::vector<ControlPoint> &controls) {
    detail::commitControls(document, page, controls);
}
std::uint64_t addControlPoint(Document &document, std::size_t page, cv::Point2d position) {
    auto controls = document.pages.at(page).controls;
    const detail::EditMap mapping(controls, document.pages.at(page).model.music_bounds);
    const auto id = detail::freeIds(document.pages.at(page)).id;
    controls.push_back({id, mapping.toBase(position), position, true});
    detail::refuseCrowded(document, document.pages.at(page), controls, controls.back());
    setControlPoints(document, page, controls);
    return id;
}
void moveControlPoint(Document &document, std::size_t page, std::uint64_t id,
                      cv::Point2d position) {
    auto controls = document.pages.at(page).controls;
    auto found = detail::findControl(controls, id);
    if (found == controls.end())
        throw std::invalid_argument("unknown editing control");
    if (found->music_corner >= 0) {
        if (!detail::finite(position))
            throw std::invalid_argument("a music corner needs a finite position");
        const auto &current = document.pages.at(page);
        const detail::EditMap mapping(current.controls, current.model.music_bounds);
        const auto old_keystone = detail::keystoneHomography(current);
        const auto corrected = detail::contentUnder(mapping, old_keystone, position);
        if (!corrected)
            throw Error("the music corner lies beyond the page's perspective");
        const auto fitted =
            old_keystone ? detail::applyHomography(*old_keystone, *corrected) : *corrected;
        const auto corner = static_cast<std::size_t>(found->music_corner);
        auto content = current.keystone.value_or(detail::musicRectangle(current.model));
        content.at(corner) = fitted;
        auto placed = current.placed_corners;
        placed.at(corner) = true;
        found->edited = false;
        detail::commitControls(document, page, std::move(controls), placed, content);
        return;
    }
    std::optional<detail::EditMap> mapping;
    detail::moveControl(document.pages.at(page), *found, position, mapping);
    if (!straightGuidePoint(*found))
        detail::refuseCrowded(document, document.pages.at(page), controls, *found);
    setControlPoints(document, page, controls);
}
void moveControlPoints(Document &document, std::size_t page, const std::vector<std::uint64_t> &ids,
                       cv::Point2d offset) {
    if (!detail::finite(offset))
        throw std::invalid_argument("control points move by a finite offset");
    const auto &controls = document.pages.at(page).controls;
    std::vector<std::pair<std::uint64_t, cv::Point2d>> positions;
    for (const auto id : ids) {
        const auto found = std::find_if(controls.begin(), controls.end(),
                                        [id](const auto &control) { return control.id == id; });
        if (found == controls.end())
            throw std::invalid_argument("unknown editing control");
        positions.emplace_back(id, found->position + offset);
    }
    moveControlPointsTo(document, page, positions);
}
void moveControlPointsTo(Document &document, std::size_t page,
                         const std::vector<std::pair<std::uint64_t, cv::Point2d>> &positions) {
    const auto &current = document.pages.at(page);
    auto controls = current.controls;
    std::optional<detail::EditMap> mapping;
    std::set<std::uint64_t> moved;
    for (const auto &[id, position] : positions) {
        if (!detail::finite(position))
            throw std::invalid_argument("control points move to finite positions");
        const auto found = detail::findControl(controls, id);
        if (found == controls.end())
            throw std::invalid_argument("unknown editing control");
        if (found->music_corner < 0 && moved.insert(id).second)
            detail::moveControl(current, *found, position, mapping);
    }
    if (moved.empty())
        throw std::invalid_argument("no control point to move");
    for (const auto &control : controls)
        if (moved.count(control.id) && !straightGuidePoint(control))
            detail::refuseCrowded(document, current, controls, control);
    setControlPoints(document, page, controls);
}
int addGuide(Document &document, std::size_t page, cv::Point2d from, cv::Point2d to, int axis,
             bool straighten) {
    if (axis != 0 && axis != 1)
        throw std::invalid_argument("a guide is vertical (0) or horizontal (1)");
    if (!detail::finite(from) || !detail::finite(to) || cv::norm(to - from) <= 0.)
        throw std::invalid_argument("a guide needs two distinct finite end points");
    if (detail::along(to, axis) == detail::along(from, axis))
        throw std::invalid_argument(axis == 0 ? "a vertical guide's ends must lie one above another"
                                              : "a horizontal guide's ends must lie side by side");
    auto controls = document.pages.at(page).controls;
    const detail::EditMap mapping(controls, document.pages.at(page).model.music_bounds);
    const auto keystone = detail::keystoneHomography(document.pages.at(page));
    auto [id, guide] = detail::freeIds(document.pages.at(page));
    const cv::Point2d middle = (from + to) * .5;
    const int samples = straighten ? 2 : 9;
    for (int i = 0; i < samples; ++i) {
        const cv::Point2d drawn = from + (to - from) * (i / double(samples - 1));
        const auto anchor = detail::contentUnder(mapping, keystone, drawn);
        if (!anchor)
            throw Error("the guide cannot reach beyond the photograph");
        ControlPoint control{id++, *anchor, drawn, straighten};
        if (straighten && axis == 0)
            control.position.x = middle.x;
        else if (straighten)
            control.position.y = middle.y;
        control.guide_id = guide;
        control.guide_axis = axis;
        control.marker = !straighten;
        controls.push_back(control);
    }
    setControlPoints(document, page, controls);
    return guide;
}
void moveGuide(Document &document, std::size_t page, int guide, cv::Point2d offset) {
    if (!detail::finite(offset))
        throw std::invalid_argument("a guide moves by a finite offset");
    auto controls = document.pages.at(page).controls;
    std::vector<std::size_t> members;
    for (std::size_t i = 0; i < controls.size(); ++i)
        if (controls[i].guide_id == guide && straightGuidePoint(controls[i]))
            members.push_back(i);
    if (members.empty())
        throw std::invalid_argument("unknown straight guide");
    const detail::EditMap mapping(controls, document.pages.at(page).model.music_bounds);
    const auto keystone = detail::keystoneHomography(document.pages.at(page));
    const auto contents = [&](double share) -> std::optional<std::vector<cv::Point2d>> {
        std::vector<cv::Point2d> anchors;
        for (const auto index : members) {
            const auto anchor =
                detail::contentUnder(mapping, keystone, controls[index].position + offset * share);
            if (!anchor)
                return std::nullopt;
            anchors.push_back(*anchor);
        }
        return anchors;
    };
    const double share =
        detail::furthest(0., 1., [&](double part) { return contents(part).has_value(); });
    const auto anchors = contents(share);
    if (!anchors)
        throw Error("the guide cannot reach beyond the photograph");
    for (std::size_t i = 0; i < members.size(); ++i) {
        auto &control = controls[members[i]];
        control.position += offset * share;
        control.anchor = (*anchors)[i];
    }
    setControlPoints(document, page, controls);
}
std::uint64_t addGuidePoint(Document &document, std::size_t page, int guide, cv::Point2d position) {
    if (!detail::finite(position))
        throw std::invalid_argument("a guide point needs a finite position");
    auto controls = document.pages.at(page).controls;
    const auto member =
        std::find_if(controls.begin(), controls.end(), [guide](const ControlPoint &control) {
            return control.guide_id == guide && straightGuidePoint(control);
        });
    if (member == controls.end())
        throw std::invalid_argument("points are added to straight guides only");
    const detail::EditMap mapping(controls, document.pages.at(page).model.music_bounds);
    const auto anchor = detail::contentUnder(
        mapping, detail::keystoneHomography(document.pages.at(page)), position);
    if (!anchor)
        throw Error("the guide cannot reach beyond the photograph");
    ControlPoint point{detail::freeIds(document.pages.at(page)).id, *anchor, member->position,
                       true};
    point.guide_id = guide;
    point.guide_axis = member->guide_axis;
    detail::setAlong(point.position, point.guide_axis, detail::along(position, point.guide_axis));
    for (const auto &control : controls)
        if (control.guide_id == guide && control.rectangle_side >= 0)
            point.rectangle_side = control.rectangle_side;
    controls.push_back(point);
    setControlPoints(document, page, controls);
    return point.id;
}
void straightenGuide(Document &document, std::size_t page, int guide) {
    if (guide < 0)
        throw std::invalid_argument("unknown guide");
    auto controls = document.pages.at(page).controls;
    std::vector<std::size_t> members;
    for (std::size_t i = 0; i < controls.size(); ++i)
        if (controls[i].guide_id == guide && controls[i].music_corner < 0)
            members.push_back(i);
    if (members.size() < 2)
        throw std::invalid_argument("a guide to straighten needs two handles");
    if (std::any_of(members.begin(), members.end(),
                    [&](std::size_t i) { return controls[i].rectangle_side >= 0; })) {
        removeGuide(document, page, guide);
        return;
    }
    const int axis = controls[members.front()].guide_axis;
    if (axis != 0 && axis != 1)
        throw std::invalid_argument("a guide is vertical (0) or horizontal (1)");
    const auto [first, last] =
        std::minmax_element(members.begin(), members.end(), [&](std::size_t a, std::size_t b) {
            return detail::along(controls[a].position, axis) <
                   detail::along(controls[b].position, axis);
        });
    const auto first_id = controls[*first].id, last_id = controls[*last].id;
    const double line = (detail::across(controls[*first].position, axis) +
                         detail::across(controls[*last].position, axis)) *
                        .5;
    for (const auto index : {*first, *last}) {
        detail::setAcross(controls[index].position, axis, line);
        controls[index].edited = true;
    }
    controls.erase(std::remove_if(controls.begin(), controls.end(),
                                  [&](const auto &control) {
                                      return control.guide_id == guide &&
                                             control.music_corner < 0 && control.id != first_id &&
                                             control.id != last_id;
                                  }),
                   controls.end());
    setControlPoints(document, page, controls);
}
void removeGuide(Document &document, std::size_t page, int guide) {
    if (guide < 0)
        throw std::invalid_argument("unknown guide");
    auto controls = document.pages.at(page).controls;
    const auto before = controls.size();
    controls.erase(
        std::remove_if(controls.begin(), controls.end(),
                       [guide](const auto &control) { return control.guide_id == guide; }),
        controls.end());
    if (controls.size() == before)
        throw std::invalid_argument("unknown guide");
    setControlPoints(document, page, controls);
}
int bendMusicSide(Document &document, std::size_t page, int side, cv::Point2d from,
                  cv::Point2d to) {
    if (side < 0 || side > 3)
        throw std::invalid_argument("a music rectangle side is 0 (top) to 3 (left)");
    if (!detail::finite(from) || !detail::finite(to))
        throw std::invalid_argument("bending a side needs finite points");
    const auto &current = document.pages.at(page);
    auto controls = current.controls;
    const auto corners = detail::rectangleCorners(controls);
    const auto &first_corner = corners.at(detail::kSideCorners[side][0]),
               &second_corner = corners.at(detail::kSideCorners[side][1]);
    if (!first_corner || !second_corner)
        throw std::invalid_argument("the page has no perspective rectangle");
    const cv::Point2d first = *first_corner, second = *second_corner;
    const auto along = second - first;
    if (!(along.dot(along) > 0.))
        throw std::invalid_argument("the perspective rectangle's side has no length");
    const detail::EditMap mapping(controls, current.model.music_bounds);
    const auto keystone = detail::keystoneHomography(current);
    const auto free = detail::freeIds(current);
    auto id = free.id;
    int guide = free.guide;
    const auto place = [&](double t, cv::Point2d content_at) {
        const auto anchor = detail::contentUnder(mapping, keystone, content_at);
        if (!anchor)
            throw Error("the side cannot be bent beyond the photograph");
        ControlPoint control{id++, *anchor, first + along * t, true};
        control.guide_id = guide;
        control.guide_axis = side % 2 == 0 ? 1 : 0;
        control.rectangle_side = side;
        controls.push_back(control);
    };
    if (const auto earlier = detail::sideGuides(controls, side); !earlier.empty())
        guide = *earlier.begin();
    else {
        place(0., first);
        place(1., second);
    }
    const auto at = [&](cv::Point2d point) {
        return (point - first).dot(along) / along.dot(along);
    };
    const double began = std::clamp(at(from), .02, .98), ends = std::clamp(at(to), .02, .98);
    const double pixel = document.analysis_scale / current.model.pixel_scale;
    controls.erase(std::remove_if(controls.begin(), controls.end(),
                                  [&](const ControlPoint &control) {
                                      return control.guide_id == guide &&
                                             at(control.position) > 1e-6 &&
                                             at(control.position) < 1. - 1e-6 &&
                                             cv::norm(control.position - (first + along * began)) <
                                                 pixel;
                                  }),
                   controls.end());
    place(ends, to);
    setControlPoints(document, page, controls);
    return guide;
}
void removeControlPoint(Document &document, std::size_t page, std::uint64_t id) {
    auto controls = document.pages.at(page).controls;
    auto found = detail::findControl(controls, id);
    if (found == controls.end())
        throw std::invalid_argument("unknown editing control");
    if (found->music_corner >= 0) {
        resetControlPoint(document, page, id);
        return;
    }
    detail::removeControl(controls, found);
    setControlPoints(document, page, controls);
}
void removeControlPoints(Document &document, std::size_t page,
                         const std::vector<std::uint64_t> &ids) {
    auto controls = document.pages.at(page).controls;
    for (const auto id : ids)
        if (detail::findControl(controls, id) == controls.end())
            throw std::invalid_argument("unknown editing control");
    bool removed = false;
    for (const auto id : ids) {
        const auto found = detail::findControl(controls, id);
        if (found == controls.end() || found->music_corner >= 0)
            continue;
        detail::removeControl(controls, found);
        removed = true;
    }
    if (!removed)
        throw std::invalid_argument("no control point to delete");
    setControlPoints(document, page, controls);
}
void resetControlPoint(Document &document, std::size_t page, std::uint64_t id) {
    auto controls = document.pages.at(page).controls;
    const auto found = detail::findControl(controls, id);
    if (found == controls.end())
        throw std::invalid_argument("unknown editing control");
    const auto &current = document.pages.at(page);
    if (found->music_corner >= 0) {
        found->position = found->anchor;
        found->edited = false;
        auto placed = current.placed_corners;
        placed.at(static_cast<std::size_t>(found->music_corner)) = false;
        detail::commitControls(document, page, std::move(controls), placed,
                               current.keystone.value_or(detail::musicRectangle(current.model)));
        return;
    }
    const detail::Observations observations(current);
    const auto reset = [&](ControlPoint &control) {
        if (const auto *observation = observations.of(control)) {
            control.anchor = observation->anchor;
            control.guide_id = observation->guide_id;
            control.guide_axis = observation->guide_axis;
            control.marker = false;
        } else
            control.marker = true;
        control.position = control.anchor;
        control.edited = false;
    };
    const int guide = straightGuidePoint(*found) ? found->guide_id : -1;
    reset(*found);
    const auto on_guide = [guide](const ControlPoint &control) {
        return guide >= 0 && control.guide_id == guide && straightGuidePoint(control);
    };
    if (std::count_if(controls.begin(), controls.end(), on_guide) == 1)
        reset(*std::find_if(controls.begin(), controls.end(), on_guide));
    setControlPoints(document, page, controls);
}
bool guideResettable(const Document &document, std::size_t page, int guide) {
    if (guide < 0)
        return false;
    const auto &target = document.pages.at(page);
    const detail::Observations observations(target);
    bool observed = false, changed = false;
    std::set<std::uint64_t> present;
    for (const auto &control : target.controls) {
        const auto *observation = observations.of(control);
        if (observation && observation->guide_id == guide) {
            present.insert(control.id);
            observed = observed || control.guide_id == guide;
            changed = changed || control.guide_id != guide || control.edited ||
                      cv::norm(control.anchor - observation->anchor) > observations.tolerance;
        } else if (control.guide_id == guide)
            changed = true;
    }
    for (const auto &[id, observation] : observations.controls)
        changed = changed || (observation.guide_id == guide && !present.count(id));
    return observed && changed;
}
void resetGuide(Document &document, std::size_t page, int guide) {
    if (guide < 0)
        throw std::invalid_argument("unknown guide");
    auto controls = document.pages.at(page).controls;
    const detail::Observations observations(document.pages.at(page));
    std::vector<ControlPoint> observed;
    for (const auto &[id, observation] : observations.controls)
        if (observation.guide_id == guide)
            observed.push_back(observation);
    const auto isObservation = [&](const ControlPoint &control) {
        const auto *observation = observations.of(control);
        return observation && observation->guide_id == guide;
    };
    if (!std::any_of(controls.begin(), controls.end(), [&](const ControlPoint &control) {
            return control.guide_id == guide && isObservation(control);
        }))
        throw std::invalid_argument("the guide is not a line of observations");
    const auto member = [&](const ControlPoint &control) {
        return control.guide_id == guide || isObservation(control);
    };
    const auto at = std::find_if(controls.begin(), controls.end(), member) - controls.begin();
    controls.erase(std::remove_if(controls.begin(), controls.end(), member), controls.end());
    auto id = detail::freeIds(document.pages.at(page)).id;
    std::set<std::uint64_t> taken;
    for (const auto &control : controls)
        taken.insert(control.id);
    for (auto &observation : observed)
        if (taken.count(observation.id))
            observation.id = id++;
    controls.insert(controls.begin() + std::min<std::ptrdiff_t>(at, controls.size()),
                    observed.begin(), observed.end());
    setControlPoints(document, page, controls);
}
void resetControlPoints(Document &document, std::size_t page) {
    auto candidate = document.pages.at(page);
    const auto rectangle = detail::perspectiveRectangle(candidate);
    if (candidate.automatic_model) {
        candidate.model = std::move(*candidate.automatic_model);
        candidate.automatic_model.reset();
        detail::keepSeenByFacing(document, page, candidate);
    }
    candidate.keystone.reset();
    candidate.placed_corners = {};
    candidate.controls = detail::initialControls(candidate);
    detail::removeRectangle(candidate.controls);
    const auto before = document.pages.at(page);
    detail::restoreRectangle(document, page, std::move(candidate), rectangle);
    auto &reset = document.pages.at(page);
    reset.custom_crop = detail::followedCrop(document, before, reset);
}
void clearControlPoints(Document &document, std::size_t page) {
    auto candidate = document.pages.at(page);
    auto rectangle = detail::perspectiveRectangle(candidate);
    if (!candidate.automatic_model && !detail::withoutAutoCorrection(candidate)) {
        if (rectangle.shown) {
            const auto reference = detail::musicRectangle(candidate.model);
            for (std::size_t corner = 0; corner < 4; ++corner)
                if (!rectangle.placed[corner]) {
                    const auto photographed = candidate.model.forward(
                        candidate.keystone ? (*candidate.keystone)[corner] : reference[corner]);
                    rectangle.placed[corner] = detail::finite(photographed);
                    rectangle.photographed[corner] = photographed;
                }
        }
        candidate.automatic_model = candidate.model;
        candidate.model = detail::uncorrectedModel(candidate.model, analysisSize(document));
        detail::keepSeenByFacing(document, page, candidate);
    }
    candidate.keystone.reset();
    candidate.placed_corners = {};
    candidate.controls.clear();
    const auto before = document.pages.at(page);
    detail::restoreRectangle(document, page, std::move(candidate), rectangle);
    auto &cleared = document.pages.at(page);
    cleared.custom_crop = detail::followedCrop(document, before, cleared);
}
bool controlPointsClearable(const Document &document, std::size_t page) {
    const auto &target = document.pages.at(page);
    const bool corrected_automatically =
        !target.automatic_model && !detail::withoutAutoCorrection(target);
    auto controls = target.controls;
    detail::removeRectangle(controls);
    return corrected_automatically || !controls.empty() ||
           (!perspectiveRectangleShown(document, page) &&
            (target.keystone || detail::anyCornerPlaced(target)));
}
bool automaticControlPoints(const Document &document, std::size_t page) {
    const auto &target = document.pages.at(page);
    if (target.automatic_model)
        return false;
    const bool placed = detail::anyCornerPlaced(target);
    const auto withoutRectangle = [](std::vector<ControlPoint> controls) {
        detail::removeRectangle(controls);
        return controls;
    };
    const auto current = withoutRectangle(target.controls),
               automatic = withoutRectangle(detail::initialControls(target));
    return std::equal(current.begin(), current.end(), automatic.begin(), automatic.end(),
                      [placed](const ControlPoint &a, const ControlPoint &b) {
                          return a.id == b.id && a.edited == b.edited && a.guide_id == b.guide_id &&
                                 a.guide_axis == b.guide_axis &&
                                 (placed || (a.anchor == b.anchor && a.position == b.position));
                      });
}
bool perspectiveRectangleShown(const Document &document, std::size_t page) {
    const auto &controls = document.pages.at(page).controls;
    return std::any_of(controls.begin(), controls.end(),
                       [](const auto &control) { return control.music_corner >= 0; });
}
void addPerspectiveRectangle(Document &document, std::size_t page) {
    if (perspectiveRectangleShown(document, page))
        throw std::invalid_argument("the page already has a perspective rectangle");
    auto candidate = document.pages.at(page);
    detail::addRectangleCorners(candidate);
    detail::commitControls(document, page, std::move(candidate.controls));
}
void removePerspectiveRectangle(Document &document, std::size_t page) {
    if (!perspectiveRectangleShown(document, page))
        throw std::invalid_argument("the page has no perspective rectangle");
    const auto &current = document.pages.at(page);
    auto controls = current.controls;
    detail::removeRectangle(controls);
    detail::commitControls(document, page, std::move(controls), {},
                           detail::musicRectangle(current.model));
}
void resetPerspectiveRectangle(Document &document, std::size_t page) {
    auto candidate = document.pages.at(page);
    if (candidate.staves.empty())
        throw std::invalid_argument("only a music page has an automatic perspective rectangle");
    detail::removeRectangle(candidate.controls);
    detail::restoreRectangle(document, page, std::move(candidate), {true, {}, {}});
}
bool perspectiveRectangleResettable(const Document &document, std::size_t page) {
    const auto &target = document.pages.at(page);
    if (target.staves.empty())
        return false;
    if (!perspectiveRectangleShown(document, page) || detail::anyCornerPlaced(target))
        return true;
    for (int side = 0; side < 4; ++side)
        if (!detail::sideGuides(target.controls, side).empty())
            return true;
    return false;
}
bool musicCornerCorrected(const Document &document, std::size_t page, int corner) {
    const auto &target = document.pages.at(page);
    return target.keystone && corner >= 0 && corner < 4 &&
           target.placed_corners.at(static_cast<std::size_t>(corner));
}
void setCustomCrop(Document &document, std::size_t page,
                   std::optional<std::array<double, 4>> bounds) {
    if (bounds) {
        if (!std::all_of(bounds->begin(), bounds->end(),
                         [](double value) { return std::isfinite(value); }) ||
            (*bounds)[2] <= (*bounds)[0] || (*bounds)[3] <= (*bounds)[1])
            throw Error("custom crop must be a finite rectangle with positive dimensions");
    }
    auto &target = document.pages.at(page);
    target.custom_crop = bounds;
    target.custom_crop_active = bounds.has_value();
}
cv::Point2d sourceToPage(const Document &document, std::size_t page, cv::Point2d source) {
    return detail::preparedProjection(document, page)->inverse(source * document.analysis_scale);
}
cv::Point2d pageToSource(const Document &document, std::size_t page, cv::Point2d flat) {
    return detail::preparedProjection(document, page)->forward(flat) / document.analysis_scale;
}
} // namespace dewarper
