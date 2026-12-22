#pragma once

#include <opencv2/core/types.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dewarper::detail {
struct InteriorCrop {
    cv::Rect2d rectangle;
    cv::Size grid;
    cv::Size2d precision;
    double filled_area = 0;
    cv::Rect2d protected_area;
    std::vector<cv::Point2d> protected_samples;
    bool has_protected_content = false;
    bool content_conflict = false;
    bool beyond_page = false;
};

namespace interior_crop {
using Interval = std::pair<double, double>;
using Intervals = std::vector<Interval>;

inline Intervals intersect(const Intervals &a, const Intervals &b) {
    Intervals result;
    for (std::size_t i = 0, j = 0; i < a.size() && j < b.size();) {
        const double left = std::max(a[i].first, b[j].first);
        const double right = std::min(a[i].second, b[j].second);
        if (right > left)
            result.emplace_back(left, right);
        if (a[i].second < b[j].second)
            ++i;
        else
            ++j;
    }
    return result;
}

struct Edge {
    cv::Point2d low, high;
    double x(double y) const {
        return std::fma(high.x - low.x, (y - low.y) / (high.y - low.y), low.x);
    }
};

inline InteriorCrop search(const std::vector<cv::Point2d> &polygon, double guard, cv::Size grid,
                           const std::function<void()> &checkpoint, const cv::Rect2d *required,
                           bool transposed) {
    if (checkpoint)
        checkpoint();
    if (polygon.size() < 3 || !std::isfinite(guard) || guard < 0 || grid.width < 1 ||
        grid.height < 1 || grid.width > 1536 || grid.height > 1536)
        throw std::invalid_argument("invalid interior-crop geometry");
    if (required && (!std::isfinite(required->x) || !std::isfinite(required->y) ||
                     !std::isfinite(required->br().x) || !std::isfinite(required->br().y) ||
                     required->width < 0 || required->height < 0))
        throw std::invalid_argument("invalid protected content bounds");
    std::vector<cv::Point2d> outline;
    outline.reserve(polygon.size());
    for (const auto &point : polygon) {
        if (checkpoint && outline.size() % 1024 == 0)
            checkpoint();
        if (!outline.empty() && point == outline.back())
            continue;
        if (outline.size() >= 2 && point == outline[outline.size() - 2])
            outline.pop_back();
        else
            outline.push_back(point);
    }
    if (outline.size() > 1 && outline.front() == outline.back())
        outline.pop_back();
    if (outline.size() < 3)
        throw std::invalid_argument("incomplete interior-crop outline");
    cv::Point2d low(std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity());
    cv::Point2d high(-low.x, -low.y);
    std::vector<Edge> edges;
    for (std::size_t i = 0; i < outline.size(); ++i) {
        if (checkpoint && i % 1024 == 0)
            checkpoint();
        auto a = outline[i], b = outline[(i + 1) % outline.size()];
        if (!std::isfinite(a.x) || !std::isfinite(a.y))
            throw std::invalid_argument("nonfinite interior-crop outline");
        low.x = std::min(low.x, a.x);
        low.y = std::min(low.y, a.y);
        high.x = std::max(high.x, a.x);
        high.y = std::max(high.y, a.y);
        if (a.y > b.y)
            std::swap(a, b);
        if (a.y < b.y)
            edges.push_back({a, b});
    }
    const auto domain_low = low + cv::Point2d(guard, guard);
    const auto domain_high = high - cv::Point2d(guard, guard);
    if (!(domain_high.x > domain_low.x && domain_high.y > domain_low.y))
        return {};
    const double dx = (domain_high.x - domain_low.x) / grid.width;
    const double dy = (domain_high.y - domain_low.y) / grid.height;
    const double edge_tolerance = 64 * std::numeric_limits<double>::epsilon() *
                                  std::max({std::abs(low.x), std::abs(high.x), high.x - low.x});
    if (!std::isfinite(dx) || !std::isfinite(dy) || dx <= 0 || dy <= 0)
        throw std::invalid_argument("invalid interior-crop extent");

    std::vector<double> levels{low.y, high.y};
    for (const auto &point : outline)
        levels.push_back(point.y);
    for (int row = 0; row <= grid.height; ++row) {
        const double y = std::fma(double(row), dy, domain_low.y);
        levels.push_back(std::clamp(y - guard, low.y, high.y));
        levels.push_back(std::clamp(y + guard, low.y, high.y));
    }
    std::sort(levels.begin(), levels.end());
    levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
    std::sort(edges.begin(), edges.end(),
              [](const Edge &a, const Edge &b) { return a.low.y < b.low.y; });
    std::vector<Intervals> rows(grid.height, {{domain_low.x, domain_high.x}});
    std::vector<std::size_t> active;
    std::size_t next = 0, visited_edges = 0, subdivisions = 0;
    double filled_area = 0;
    std::vector<std::pair<double, double>> pending;
    for (std::size_t slab = 1; slab < levels.size(); ++slab) {
        const double middle = std::fma(levels[slab] - levels[slab - 1], .5, levels[slab - 1]);
        if (!(middle > levels[slab - 1] && middle < levels[slab]))
            continue;
        while (next < edges.size() && edges[next].low.y <= middle)
            active.push_back(next++);
        active.erase(
            std::remove_if(active.begin(), active.end(),
                           [&](std::size_t index) { return edges[index].high.y <= middle; }),
            active.end());
        if (active.size() % 2)
            throw std::invalid_argument("incomplete interior-crop outline");
        pending.emplace_back(levels[slab - 1], levels[slab]);
        while (!pending.empty()) {
            if (checkpoint)
                checkpoint();
            const auto [bottom, top] = pending.back();
            pending.pop_back();
            const double center = std::fma(top - bottom, .5, bottom);
            if (!(center > bottom && center < top))
                continue;
            visited_edges += active.size();
            if (visited_edges > 8000000) {
                if (transposed)
                    throw std::invalid_argument(
                        "physical-page outline exceeds crop search complexity");
                for (auto &point : outline)
                    std::swap(point.x, point.y);
                cv::Rect2d protected_box;
                if (required)
                    protected_box = {required->y, required->x, required->height, required->width};
                auto result = search(outline, guard, {grid.height, grid.width}, checkpoint,
                                     required ? &protected_box : nullptr, true);
                std::swap(result.rectangle.x, result.rectangle.y);
                std::swap(result.rectangle.width, result.rectangle.height);
                std::swap(result.grid.width, result.grid.height);
                std::swap(result.precision.width, result.precision.height);
                return result;
            }
            std::sort(active.begin(), active.end(), [&](std::size_t a, std::size_t b) {
                const double xa = edges[a].x(center), xb = edges[b].x(center);
                return xa == xb ? a < b : xa < xb;
            });
            double split = top;
            for (std::size_t edge = 1; edge < active.size(); ++edge) {
                const auto &left = edges[active[edge - 1]], &right = edges[active[edge]];
                const double bottom_gap = right.x(bottom) - left.x(bottom);
                const double top_gap = right.x(top) - left.x(top);
                if (bottom_gap >= -edge_tolerance && top_gap >= -edge_tolerance)
                    continue;
                const double difference = top_gap - bottom_gap;
                if (difference == 0)
                    continue;
                const double crossing = std::fma(-bottom_gap / difference, top - bottom, bottom);
                if (crossing > bottom && crossing < top) {
                    split = crossing;
                    break;
                }
            }
            if (split > bottom && split < top) {
                if (++subdivisions > 65536)
                    throw std::invalid_argument("physical-page outline has too many crossings");
                pending.emplace_back(split, top);
                pending.emplace_back(bottom, split);
                continue;
            }
            Intervals allowed;
            for (std::size_t edge = 0; edge < active.size(); edge += 2) {
                const auto &left = edges[active[edge]], &right = edges[active[edge + 1]];
                filled_area = std::fma(.5 * (std::max(0., right.x(bottom) - left.x(bottom)) +
                                             std::max(0., right.x(top) - left.x(top))),
                                       top - bottom, filled_area);
                const double x0 = std::max(left.x(bottom), left.x(top));
                const double x1 = std::min(right.x(bottom), right.x(top));
                if (x1 > x0) {
                    if (!allowed.empty() && x0 <= allowed.back().second)
                        allowed.back().second = std::max(allowed.back().second, x1);
                    else
                        allowed.emplace_back(x0, x1);
                }
            }
            for (auto &interval : allowed) {
                interval.first += guard;
                interval.second -= guard;
            }
            allowed.erase(std::remove_if(allowed.begin(), allowed.end(),
                                         [](const Interval &v) { return v.second <= v.first; }),
                          allowed.end());
            const int first = int(std::clamp(std::floor((bottom - domain_low.y - guard) / dy), 0.,
                                             double(grid.height - 1)));
            const int last = int(std::clamp(std::ceil((top - domain_low.y + guard) / dy) - 1, 0.,
                                            double(grid.height - 1)));
            for (int row = first; row <= last; ++row)
                rows[row] = intersect(rows[row], allowed);
        }
    }

    std::vector<int> heights(grid.width), stack;
    cv::Rect best;
    long long best_area = 0;
    double best_distance = std::numeric_limits<double>::infinity();
    for (int row = 0; row < grid.height; ++row) {
        if (checkpoint && row % 32 == 0)
            checkpoint();
        std::size_t interval = 0;
        for (int column = 0; column < grid.width; ++column) {
            const double x0 = std::fma(double(column), dx, domain_low.x);
            const double x1 = std::fma(double(column + 1), dx, domain_low.x);
            while (interval < rows[row].size() && rows[row][interval].second < x1)
                ++interval;
            const bool inside = interval < rows[row].size() && rows[row][interval].first <= x0 &&
                                rows[row][interval].second >= x1;
            heights[column] = inside ? heights[column] + 1 : 0;
        }
        stack.clear();
        for (int column = 0; column <= grid.width; ++column) {
            const int height = column == grid.width ? 0 : heights[column];
            while (!stack.empty() && heights[stack.back()] > height) {
                const int h = heights[stack.back()];
                stack.pop_back();
                const int left = stack.empty() ? 0 : stack.back() + 1;
                const cv::Rect rectangle(left, row + 1 - h, column - left, h);
                if (required && (std::fma(double(left), dx, domain_low.x) > required->x ||
                                 std::fma(double(column), dx, domain_low.x) < required->br().x ||
                                 std::fma(double(rectangle.y), dy, domain_low.y) > required->y ||
                                 std::fma(double(row + 1), dy, domain_low.y) < required->br().y))
                    continue;
                const auto area = static_cast<long long>(rectangle.width) * h;
                const double x = (rectangle.x + rectangle.width * .5) / grid.width - .5;
                const double y = (rectangle.y + rectangle.height * .5) / grid.height - .5;
                const double distance = std::fma(x, x, y * y);
                if (area > best_area || (area == best_area && distance < best_distance)) {
                    best = rectangle;
                    best_area = area;
                    best_distance = distance;
                }
            }
            if (column < grid.width)
                stack.push_back(column);
        }
    }
    if (!best_area)
        return {};
    Intervals extent = rows[best.y];
    for (int row = best.y + 1; row < best.y + best.height; ++row)
        extent = intersect(extent, rows[row]);
    double x0 = std::fma(double(best.x), dx, domain_low.x),
           x1 = std::fma(double(best.width), dx, x0);
    for (const auto &[left, right] : extent)
        if (left <= x0 && right >= x1) {
            x0 = left;
            x1 = right;
            break;
        }
    return {{x0, std::fma(double(best.y), dy, domain_low.y), x1 - x0, best.height * dy},
            grid,
            {dx, dy},
            filled_area,
            {},
            {},
            false,
            false};
}
} // namespace interior_crop

inline InteriorCrop interiorCrop(const std::vector<cv::Point2d> &polygon, double guard,
                                 cv::Size grid = {1536, 1536},
                                 const std::function<void()> &checkpoint = {},
                                 const cv::Rect2d *required = nullptr) {
    return interior_crop::search(polygon, guard, grid, checkpoint, required, false);
}
} // namespace dewarper::detail
