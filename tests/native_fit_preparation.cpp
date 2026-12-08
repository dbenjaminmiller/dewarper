#include "../src/fit_observations.hpp"
#include "../src/statistics.hpp"
#include "../src/parallel.hpp"
#include "dewarper/page_geometry.hpp"
#include "dewarper/numerics.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
} // namespace
int main() {
    using namespace dewarper::detail;
    const auto residual = [](const auto &values) {
        return std::vector<double>{values[0] * values[0] - 2.};
    };
    const auto failed = dewarper::leastSquares(
        [](const auto &) { return std::vector<double>{NAN}; }, {0.}, {-1.}, {1.});
    require(!failed.success && !dewarper::usableFit(failed, 1),
            "a failed residual remained eligible for candidate selection");
    dewarper::LeastSquaresOptions limited;
    limited.max_iterations = 1;
    const auto partial = dewarper::leastSquares(residual, {1.}, {.1}, {3.}, limited);
    require(dewarper::usableFit(partial, 1), "a usable iteration-limited solution was rejected");
    auto invalid = partial;
    invalid.cost = -1.;
    require(!dewarper::usableFit(invalid, 1), "a failure sentinel remained eligible");
    invalid = partial;
    invalid.parameters[0] = INFINITY;
    require(!dewarper::usableFit(invalid, 1) && !dewarper::usableFit(partial, 2),
            "an invalid parameter vector remained eligible");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> even{8., 2., 4., 0.};
    require(upperMedianOrZero(even) == 4., "upper median changed for an even sample");
    require(rankQuantileOrZero(even, .5) == 2., "rank quantile was interpolated");
    require(selectedInterpolatedQuantileOrZero(even, .5) == 3., "interpolated median changed");
    require(finiteInterpolatedQuantile({nan, INFINITY, 8., 2., 4., 0., -INFINITY}, .5) == 3.,
            "finite quantile retained nonfinite samples");
    require(upperMedianOrZero({}) == 0. && rankQuantileOrZero({}, .5) == 0. &&
                selectedInterpolatedQuantileOrZero({}, .5) == 0.,
            "zero-empty rules changed");
    require(std::isnan(finiteInterpolatedQuantile({nan, INFINITY}, .5)) &&
                std::isnan(clampedRankQuantileOrNaN({}, .5)),
            "NaN-empty rules changed");
    require(clampedRankQuantileOrNaN(even, -1.) == 0. && clampedRankQuantileOrNaN(even, 2.) == 8.,
            "rank clamping changed");
    require(selectedInterpolatedQuantileOrZero({7.}, 1.) == 7. &&
                rankQuantileOrZero({7.}, 0.) == 7.,
            "singleton quantile changed");

    const std::vector<int> groups{1, 0, 1, 0, 1, 0}, lines{4, 0, 2, 4, 0, 2};
    const std::vector<cv::Point2d> points{{0, 18}, {0, 10}, {0, 14}, {0, 22}, {0, 10}, {0, 16}};
    const StaffLineRegression regression(groups, lines, 3);
    parallelTasks(12, [&](int iteration) {
        auto shifted = points;
        for (auto &point : shifted)
            point.y += 64. * iteration;
        const auto [centers, spacing] = regression.fit(shifted);
        require(centers == std::vector<double>({10. + 64. * iteration, 10. + 64. * iteration, 0.}),
                "prepared regression mixed staff centers or concurrent evaluations");
        require(spacing == std::vector<double>({3., 2., 0.}),
                "prepared regression changed spacing");
    });
    const std::vector<cv::Point2d> endpoints{{1, 1}, {2, 2}, {3, 3}, {4, 4}};
    const EndpointConstraints first(endpoints, {1, 1, 1, 1}, {});
    const EndpointConstraints rejected(endpoints, {1, 0, 1, 0}, {{3, 1}});
    require(first.active_indices == std::vector<int>({0, 1, 2, 3}),
            "initial endpoint order changed");
    require(rejected.active_indices == std::vector<int>({0, 2}) &&
                rejected.active_points == std::vector<cv::Point2d>({endpoints[0], endpoints[2]}) &&
                rejected.systems ==
                    std::vector<std::vector<cv::Point2d>>({{endpoints[3], endpoints[1]}}),
            "rejected endpoints were retained or system order changed");

    std::vector<dewarper::PageModel::ForwardTables> tables(12);
    parallelTasks(static_cast<int>(tables.size()), [&](int index) {
        dewarper::PageModel model(cv::Matx33d::eye(), {0, 0, 1}, 900., {500., 600.}, .21365487,
                                  .087657, 900., .8731);
        tables[index] = model.forwardTables();
    });
    for (const auto &table : tables)
        require(table.u == tables.front().u && table.s == tables.front().s &&
                    table.left_metric == tables.front().left_metric &&
                    table.right_metric == tables.front().right_metric,
                "concurrent equal-shape arc publication changed the immutable tables");
    std::cout << "statistics, immutable fit preparation, endpoint rebuild, and concurrent arc "
                 "tables pass\n";
}
