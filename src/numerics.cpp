#include "dewarper/numerics.hpp"
#include "parallel.hpp"
#include "fit_math.hpp"
#include <ceres/ceres.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>

namespace dewarper {
namespace {
using ResidualCallback = std::function<std::vector<double>(const std::vector<double> &)>;

class Residuals {
  public:
    Residuals(const ResidualCallback &callback, int parameter_count, int residual_count,
              std::optional<double> soft_l1_scale)
        : callback_(callback), parameter_count_(parameter_count), residual_count_(residual_count),
          soft_l1_scale_(soft_l1_scale) {}

    bool operator()(const double *parameters, double *residuals) const {
        ++evaluations_;
        const auto values =
            callback_(std::vector<double>(parameters, parameters + parameter_count_));
        if (static_cast<int>(values.size()) != residual_count_)
            return false;
        for (int i = 0; i < residual_count_; ++i) {
            double value = values[i];
            if (!std::isfinite(value))
                return false;
            if (soft_l1_scale_)
                value *= std::sqrt(2. / (fit_math::hypot(1., value / (*soft_l1_scale_)) + 1.));
            residuals[i] = value;
        }
        return true;
    }
    int evaluations() const { return evaluations_; }

  private:
    const ResidualCallback &callback_;
    int parameter_count_, residual_count_;
    std::optional<double> soft_l1_scale_;
    mutable std::atomic<int> evaluations_{0};
};

class CentralDifferenceCost final : public ceres::CostFunction {
  public:
    CentralDifferenceCost(const Residuals &residuals, int parameter_count, int residual_count)
        : residuals_(residuals) {
        mutable_parameter_block_sizes()->push_back(parameter_count);
        set_num_residuals(residual_count);
    }

    bool Evaluate(double const *const *parameters, double *residuals,
                  double **jacobians) const override {
        const double *x = parameters[0];
        const int rows = num_residuals(), columns = parameter_block_sizes()[0];
        double *jacobian = jacobians ? jacobians[0] : nullptr;
        const Evaluation *known = recall(x);
        if (known) {
            std::copy(known->residuals.begin(), known->residuals.end(), residuals);
            if (jacobian && !known->jacobian.empty()) {
                std::copy(known->jacobian.begin(), known->jacobian.end(), jacobian);
                return true;
            }
        } else if (!residuals_(x, residuals))
            return false;
        if (!jacobian) {
            if (!known)
                remember(x, residuals, nullptr);
            return true;
        }
        std::atomic<bool> valid{true};
        detail::parallelChunks(columns, 1, [&](int begin, int end) {
            std::vector<double> shifted(x, x + columns), plus(rows), minus(rows);
            for (int j = begin; j < end && valid; ++j) {
                const double delta = std::max(minimum_step, std::abs(x[j]) * relative_step);
                shifted[j] = x[j] + delta;
                bool ok = residuals_(shifted.data(), plus.data());
                shifted[j] = x[j] - delta;
                ok = ok && residuals_(shifted.data(), minus.data());
                shifted[j] = x[j];
                if (!ok) {
                    valid = false;
                    return;
                }
                double one_over_delta = 1.0 / delta;
                one_over_delta /= 2;
                for (int i = 0; i < rows; ++i)
                    jacobian[i * columns + j] = (plus[i] - minus[i]) * one_over_delta;
            }
        });
        if (valid)
            remember(x, residuals, jacobian);
        return valid;
    }

  private:
    struct Evaluation {
        std::vector<double> x, residuals, jacobian;
    };
    const Evaluation *recall(const double *x) const {
        const int columns = parameter_block_sizes()[0];
        for (const auto &evaluation : recent_)
            if (std::memcmp(evaluation.x.data(), x, sizeof(double) * columns) == 0)
                return &evaluation;
        return nullptr;
    }
    void remember(const double *x, const double *residuals, const double *jacobian) const {
        const int rows = num_residuals(), columns = parameter_block_sizes()[0];
        auto known = std::find_if(recent_.begin(), recent_.end(), [&](const Evaluation &e) {
            return std::memcmp(e.x.data(), x, sizeof(double) * columns) == 0;
        });
        if (known != recent_.end())
            recent_.erase(known);
        else if (recent_.size() == 4)
            recent_.pop_front();
        recent_.push_back({std::vector<double>(x, x + columns),
                           std::vector<double>(residuals, residuals + rows),
                           jacobian ? std::vector<double>(jacobian, jacobian + rows * columns)
                                    : std::vector<double>()});
    }

    static constexpr double relative_step = 1e-6;
    static inline const double minimum_step = std::sqrt(std::numeric_limits<double>::epsilon());
    const Residuals &residuals_;
    mutable std::deque<Evaluation> recent_;
};
} // namespace

bool usableFit(const LeastSquaresResult &result, std::size_t parameter_count) {
    return result.success && std::isfinite(result.cost) && result.cost >= 0 &&
           result.parameters.size() == parameter_count &&
           std::all_of(result.parameters.begin(), result.parameters.end(),
                       [](double value) { return std::isfinite(value); });
}

LeastSquaresResult leastSquares(const ResidualCallback &residual,
                                const std::vector<double> &initial,
                                const std::vector<double> &lower, const std::vector<double> &upper,
                                const LeastSquaresOptions &options) {
    if (initial.empty() || initial.size() != lower.size() || initial.size() != upper.size())
        throw std::invalid_argument("least squares needs matching nonempty parameter bounds");
    const auto initial_residuals = residual(initial);
    if (initial_residuals.empty())
        throw std::invalid_argument("least squares needs residuals");
    if (options.soft_l1_scale && *options.soft_l1_scale <= 0)
        throw std::invalid_argument("soft-L1 scale must be positive");
    const int parameter_count = static_cast<int>(initial.size()),
              residual_count = static_cast<int>(initial_residuals.size());

    LeastSquaresResult result;
    result.parameters = initial;
    const Residuals residuals(residual, parameter_count, residual_count, options.soft_l1_scale);
    ceres::Problem problem;
    problem.AddResidualBlock(new CentralDifferenceCost(residuals, parameter_count, residual_count),
                             nullptr, result.parameters.data());
    for (int i = 0; i < parameter_count; ++i) {
        if (lower[i] >= upper[i])
            throw std::invalid_argument("least-squares lower bound is not below its upper bound");
        if (initial[i] < lower[i] || initial[i] > upper[i])
            throw std::invalid_argument("least-squares initial value is outside its bounds");
        if (std::isfinite(lower[i]))
            problem.SetParameterLowerBound(result.parameters.data(), i, lower[i]);
        if (std::isfinite(upper[i]))
            problem.SetParameterUpperBound(result.parameters.data(), i, upper[i]);
    }

    ceres::Solver::Options solver;
    solver.max_num_iterations = options.max_iterations;
    solver.linear_solver_type = ceres::DENSE_QR;
    solver.dense_linear_algebra_library_type = ceres::EIGEN;
    solver.jacobi_scaling = true;
    solver.function_tolerance = 1e-8;
    solver.gradient_tolerance = 1e-8;
    solver.parameter_tolerance = 1e-8;
    solver.num_threads = 1;
    solver.minimizer_progress_to_stdout = false;
    solver.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    ceres::Solve(solver, &problem, &summary);

    result.cost = summary.final_cost;
    result.success = summary.IsSolutionUsable();
    if (usableFit(result, initial.size())) {
        std::vector<double> final_residuals(residual_count);
        result.success = residuals(result.parameters.data(), final_residuals.data()) &&
                         std::all_of(final_residuals.begin(), final_residuals.end(),
                                     [](double value) { return std::isfinite(value); });
    } else
        result.success = false;
    result.evaluations = residuals.evaluations();
    return result;
}
} // namespace dewarper
