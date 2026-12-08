#pragma once
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>
namespace dewarper {
struct LeastSquaresOptions {
    int max_iterations = 160;
    std::optional<double> soft_l1_scale = std::nullopt;
};
struct LeastSquaresResult {
    std::vector<double> parameters;
    double cost = 0.;
    bool success = false;
    int evaluations = 0;
};
bool usableFit(const LeastSquaresResult &result, std::size_t parameter_count);
LeastSquaresResult
leastSquares(const std::function<std::vector<double>(const std::vector<double> &)> &residual,
             const std::vector<double> &initial, const std::vector<double> &lower,
             const std::vector<double> &upper, const LeastSquaresOptions &options = {});
} // namespace dewarper
