#include "dewarper/page_regions.hpp"
#include "statistics.hpp"
#include "gpu_analysis.hpp"
#include "staff_signal.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace dewarper {
namespace {
constexpr int analysis_width = 1000;

bool implausibleSpreadShape(const cv::Mat &gray) {
    const double aspect = double(gray.cols) / gray.rows;
    return aspect < 1.08 || aspect > 2.35 || gray.cols < 240 || gray.rows < 160;
}

int analysisHeight(const cv::Mat &gray) {
    return static_cast<int>(std::lround(gray.rows * double(analysis_width) / gray.cols));
}

std::vector<cv::Rect> splitAtColumn(const cv::Mat &gray, int fold_column) {
    return {{0, 0, fold_column, gray.rows}, {fold_column, 0, gray.cols - fold_column, gray.rows}};
}

struct BoundarySample {
    double x = 0.;
    double top = 0.;
    double bottom = 0.;
    double top_contrast = 0.;
    double bottom_contrast = 0.;
};

struct BoundaryFit {
    double slope = 0.;
    double intercept = 0.;
    double scatter = 0.;
    double coverage = 0.;
    double contrast = 0.;
    double at(double x) const { return intercept + slope * x; }
};

void findStrongestEdge(const cv::Mat &vertical_gradient, int x, int first_row, int last_row,
                       double polarity, double &position, double &contrast) {
    for (int y = first_row; y < last_row; ++y) {
        const double response = polarity * vertical_gradient.at<float>(y, x);
        if (response > contrast) {
            position = y;
            contrast = response;
        }
    }
}

constexpr double minimum_contour_contrast = 2.5;

void findOutermostEdge(const cv::Mat &vertical_gradient, int x, int first_row, int last_row,
                       double polarity, bool downward, double &position, double &contrast) {
    const int step = downward ? 1 : -1, end = downward ? last_row : first_row - 1;
    const auto response = [&](int y) { return polarity * vertical_gradient.at<float>(y, x); };
    for (int y = downward ? first_row : last_row - 1; y != end; y += step) {
        if (response(y) <= minimum_contour_contrast)
            continue;
        position = y;
        contrast = response(y);
        for (y += step; y != end && response(y) >= contrast; y += step) {
            position = y;
            contrast = response(y);
        }
        return;
    }
}

BoundaryFit fitBoundary(const std::vector<BoundarySample> &samples, bool top_contour) {
    BoundaryFit result;
    if (samples.size() < 8)
        return result;
    std::vector<bool> accepted(samples.size(), true);
    std::vector<double> errors(samples.size());
    constexpr int iterations = 6;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        double sum_x = 0., sum_y = 0., sum_xx = 0., sum_xy = 0., count = 0.;
        for (std::size_t index = 0; index < samples.size(); ++index) {
            if (!accepted[index])
                continue;
            const auto &sample = samples[index];
            const double y = top_contour ? sample.top : sample.bottom;
            sum_x += sample.x;
            sum_y += y;
            sum_xx += sample.x * sample.x;
            sum_xy += sample.x * y;
            count += 1.;
        }
        const double denominator = count * sum_xx - sum_x * sum_x;
        if (count < 4. || denominator <= 0.)
            return {};
        result.slope = (count * sum_xy - sum_x * sum_y) / denominator;
        result.intercept = (sum_y - result.slope * sum_x) / count;
        std::vector<double> absolute_errors;
        absolute_errors.reserve(samples.size());
        for (std::size_t index = 0; index < samples.size(); ++index) {
            const auto &sample = samples[index];
            errors[index] = (top_contour ? sample.top : sample.bottom) - result.at(sample.x);
            absolute_errors.push_back(std::abs(errors[index]));
        }
        if (iteration + 1 == iterations)
            break;
        const double tolerance =
            std::max(5., 2.5 * detail::rankQuantileOrZero(absolute_errors, .5));
        for (std::size_t index = 0; index < samples.size(); ++index)
            accepted[index] = std::abs(errors[index]) < tolerance;
    }
    double sum_squared_error = 0.;
    std::vector<double> contrasts;
    for (std::size_t index = 0; index < samples.size(); ++index) {
        if (!accepted[index])
            continue;
        sum_squared_error += errors[index] * errors[index];
        contrasts.push_back(top_contour ? samples[index].top_contrast
                                        : samples[index].bottom_contrast);
    }
    if (contrasts.empty())
        return {};
    result.coverage = double(contrasts.size()) / samples.size();
    result.scatter = std::sqrt(sum_squared_error / contrasts.size());
    result.contrast = detail::rankQuantileOrZero(contrasts, .5);
    return result;
}

bool reliableBoundary(const BoundaryFit &fit, int image_height) {
    return fit.coverage > .65 && fit.scatter < .015 * image_height &&
           fit.contrast > minimum_contour_contrast;
}

double foldScore(const cv::Mat &horizontal_gradient, int first_row, int last_row, int base_x,
                 double slope, double pivot_y, std::vector<double> &contrasts) {
    contrasts.clear();
    contrasts.reserve(static_cast<std::size_t>(std::max(0, last_row - first_row)));
    double signed_count = 0.;
    for (int y = first_row; y < last_row; ++y) {
        const int x = static_cast<int>(std::lround(base_x + slope * (y - pivot_y)));
        const double value = horizontal_gradient.ptr<float>(y)[x];
        contrasts.push_back(std::abs(value));
        signed_count += (value > 0.) - (value < 0.);
    }
    return detail::rankQuantileOrZero(contrasts, .15) * std::abs(signed_count) / contrasts.size();
}

int detectLocalContourFold(const cv::Mat &gray, const cv::Mat &prepared_reduced = {}) {
    const int analysis_height = analysisHeight(gray);
    cv::Mat reduced;
    if (!prepared_reduced.empty())
        prepared_reduced.convertTo(reduced, CV_32F);
    else {
        detail::resizeArea(gray, reduced, {analysis_width, analysis_height});
        reduced.convertTo(reduced, CV_32F);
    }
    cv::GaussianBlur(reduced, reduced, {0, 0}, 2.);
    cv::Mat base_hx, base_vy;
    cv::Sobel(reduced, base_hx, CV_32F, 1, 0, 3, 1. / 8.);
    cv::Sobel(reduced, base_vy, CV_32F, 0, 1, 3, 1. / 8.);
    double best_score = 1.;
    double best_fold_center = 0.;
    for (bool bottom : {false, true}) {
        cv::Mat horizontal_gradient, vertical_gradient;
        if (bottom) {
            cv::flip(base_hx, horizontal_gradient, 0);
            cv::flip(base_vy, vertical_gradient, 0);
            vertical_gradient = -vertical_gradient;
        } else {
            horizontal_gradient = base_hx;
            vertical_gradient = base_vy;
        }
        std::vector<BoundarySample> edge(analysis_width);
        for (int x = 180; x < 850; ++x) {
            edge[x].x = x;
            findStrongestEdge(vertical_gradient, x, 1, static_cast<int>(.32 * analysis_height), 1.,
                              edge[x].top, edge[x].top_contrast);
        }
        struct Candidate {
            int x;
            double contour_y;
            int first_row, last_row;
        };
        std::vector<Candidate> candidates;
        for (int candidate_x = 270; candidate_x < 760; candidate_x += 2) {
            BoundaryFit contour_fits[2];
            for (int side = 0; side < 2; ++side) {
                std::vector<BoundarySample> samples;
                for (int offset = 15; offset <= 65; offset += 5)
                    samples.push_back(edge[candidate_x + (side == 0 ? -offset : offset)]);
                contour_fits[side] = fitBoundary(samples, true);
            }
            const auto &left = contour_fits[0];
            const auto &right = contour_fits[1];
            const double contour_step = std::abs(left.at(candidate_x) - right.at(candidate_x));
            const double contour_y = .5 * (left.at(candidate_x) + right.at(candidate_x));
            if (left.coverage < .99 || right.coverage < .99 ||
                std::max(left.scatter, right.scatter) > 3. ||
                std::min(left.contrast, right.contrast) < 2.5 ||
                std::max(std::abs(left.slope), std::abs(right.slope)) > .5 || contour_y < 0. ||
                contour_y > .30 * analysis_height || contour_step < 4. ||
                contour_step > .08 * analysis_height)
                continue;
            candidates.push_back({candidate_x, contour_y,
                                  static_cast<int>(std::lround(contour_y + .10 * analysis_height)),
                                  static_cast<int>(std::lround(.94 * analysis_height))});
        }
        std::vector<std::pair<double, double>> results(candidates.size(), {1., 0.});
        detail::parallelChunks(static_cast<int>(candidates.size()), 4, [&](int begin, int end) {
            std::vector<double> contrasts;
            for (int idx = begin; idx < end; ++idx) {
                const auto &c = candidates[idx];
                double local_best = 1., local_center = 0.;
                for (int slope_step = -12; slope_step <= 12; ++slope_step) {
                    const double slope = .01 * slope_step;
                    for (int offset = -8; offset <= 8; offset += 2) {
                        const double score = foldScore(horizontal_gradient, c.first_row, c.last_row,
                                                       c.x + offset, slope, c.contour_y, contrasts);
                        if (score > local_best) {
                            local_best = score;
                            local_center =
                                c.x + offset + slope * (.5 * analysis_height - c.contour_y);
                        }
                    }
                }
                results[idx] = {local_best, local_center};
            }
        });
        for (const auto &[score, center] : results)
            if (score > best_score) {
                best_score = score;
                best_fold_center = center;
            }
    }
    return static_cast<int>(std::lround(best_fold_center * gray.cols / analysis_width));
}

std::vector<BoundarySample> samplePaperContours(const cv::Mat &vertical_gradient,
                                                int analysis_height, int first_x, int last_x) {
    std::vector<BoundarySample> samples;
    for (int x = first_x; x <= last_x; x += 10) {
        BoundarySample sample;
        sample.x = x;
        findStrongestEdge(vertical_gradient, x, static_cast<int>(.025 * analysis_height),
                          static_cast<int>(.32 * analysis_height), 1., sample.top,
                          sample.top_contrast);
        findStrongestEdge(vertical_gradient, x, static_cast<int>(.65 * analysis_height),
                          static_cast<int>(.99 * analysis_height), -1., sample.bottom,
                          sample.bottom_contrast);
        samples.push_back(sample);
    }
    return samples;
}

std::vector<BoundarySample> sampleOuterPaperContours(const cv::Mat &vertical_gradient,
                                                     int analysis_height, int first_x, int last_x) {
    std::vector<BoundarySample> samples;
    for (int x = first_x; x <= last_x; x += 10) {
        BoundarySample sample;
        sample.x = x;
        findOutermostEdge(vertical_gradient, x, static_cast<int>(.025 * analysis_height),
                          static_cast<int>(.32 * analysis_height), 1., true, sample.top,
                          sample.top_contrast);
        findOutermostEdge(vertical_gradient, x, static_cast<int>(.65 * analysis_height),
                          static_cast<int>(.99 * analysis_height), -1., false, sample.bottom,
                          sample.bottom_contrast);
        samples.push_back(sample);
    }
    return samples;
}

struct FoldSearch {
    int analysis_height = 0;
    std::vector<BoundarySample> boundaries;
    int fold_x = 0;
    double score = 0.;
};

std::optional<FoldSearch> searchFold(const cv::Mat &gray) {
    FoldSearch search;
    const int analysis_height = search.analysis_height = analysisHeight(gray);
    cv::Mat reduced, smooth, horizontal_gradient, vertical_gradient;
    detail::resizeArea(gray, reduced, {analysis_width, analysis_height});
    reduced.convertTo(smooth, CV_32F);
    cv::GaussianBlur(smooth, smooth, {0, 0}, 4.);
    cv::Sobel(smooth, horizontal_gradient, CV_32F, 1, 0, 3, 1. / 8.);
    cv::Sobel(smooth, vertical_gradient, CV_32F, 0, 1, 3, 1. / 8.);

    const auto &boundaries = search.boundaries =
        samplePaperContours(vertical_gradient, analysis_height, 100, 900);
    std::vector<double> upper_positions, lower_positions;
    for (const auto &sample : boundaries) {
        if (sample.x < 200 || sample.x > 800)
            continue;
        upper_positions.push_back(sample.top);
        lower_positions.push_back(sample.bottom);
    }
    const double upper = detail::rankQuantileOrZero(upper_positions, .5);
    const double lower = detail::rankQuantileOrZero(lower_positions, .5);
    if (lower - upper < .50 * analysis_height)
        return std::nullopt;
    const int first_row = static_cast<int>(std::lround(upper + .08 * (lower - upper)));
    const int last_row = static_cast<int>(std::lround(lower - .03 * (lower - upper)));

    std::array<std::pair<double, int>, 25> slope_best;
    slope_best.fill({0., 0});
    detail::parallelChunks(25, 1, [&](int begin, int end) {
        std::vector<double> contrasts;
        for (int idx = begin; idx < end; ++idx) {
            const int slope_step = idx - 12;
            const double slope = slope_step * .01;
            double best_s = 0.;
            int best_x = 0;
            for (int x = 320; x <= 680; ++x) {
                const double score = foldScore(horizontal_gradient, first_row, last_row, x, slope,
                                               analysis_height / 2., contrasts);
                if (score > best_s) {
                    best_s = score;
                    best_x = x;
                }
            }
            slope_best[idx] = {best_s, best_x};
        }
    });
    for (const auto &[score, x] : slope_best)
        if (score > search.score) {
            search.score = score;
            search.fold_x = x;
        }
    return search;
}

constexpr double minimum_fold_score = 1.3;

std::vector<cv::Rect> detectPronouncedBoundPageRegions(const cv::Mat &gray) {
    if (implausibleSpreadShape(gray))
        return {};
    const auto search = searchFold(gray);
    if (!search || search->score < minimum_fold_score)
        return {};
    const int analysis_height = search->analysis_height, fold_x = search->fold_x;
    const double best_score = search->score;
    const auto &boundaries = search->boundaries;

    BoundaryFit upper_left, upper_right;
    for (int side : {-1, 1}) {
        std::vector<BoundarySample> page_samples;
        const double first_x = fold_x + (side < 0 ? -.28 : .08) * analysis_width;
        const double last_x = fold_x + (side < 0 ? -.08 : .28) * analysis_width;
        for (const auto &sample : boundaries)
            if (sample.x >= first_x && sample.x <= last_x)
                page_samples.push_back(sample);
        const auto top = fitBoundary(page_samples, true);
        const auto bottom = fitBoundary(page_samples, false);
        if (!reliableBoundary(top, analysis_height) || !reliableBoundary(bottom, analysis_height) ||
            bottom.at(fold_x) - top.at(fold_x) < .50 * analysis_height)
            return {};
        if (side < 0)
            upper_left = top;
        else
            upper_right = top;
    }
    const double contour_angle_change = std::abs(upper_left.slope - upper_right.slope);
    const double contour_height_change = std::abs(upper_left.at(fold_x) - upper_right.at(fold_x));
    const bool pronounced_contour_change =
        contour_angle_change >= .08 || contour_height_change >= .025 * analysis_height;
    const bool strong_shallow_fold = best_score >= 2.5 && contour_angle_change >= .05 &&
                                     contour_height_change >= .015 * analysis_height;
    if (!pronounced_contour_change && !strong_shallow_fold)
        return {};
    if (contour_height_change > .13 * analysis_height)
        return {};

    const int middle = static_cast<int>(std::lround(fold_x * double(gray.cols) / analysis_width));
    return splitAtColumn(gray, middle);
}

void requireGray(const cv::Mat &gray) {
    if (gray.empty() || gray.type() != CV_8UC1)
        throw std::invalid_argument("bound-page detection requires an 8-bit grayscale image");
}
} // namespace

std::vector<cv::Rect> detectBoundPageRegions(const cv::Mat &gray) {
    requireGray(gray);
    const auto pronounced = detectPronouncedBoundPageRegions(gray);
    if (!pronounced.empty())
        return pronounced;
    if (implausibleSpreadShape(gray))
        return {};
    const int middle = detectLocalContourFold(gray);
    if (middle <= 0 || middle >= gray.cols || staff_signal::stavesCrossColumn(gray, middle))
        return {};
    return splitAtColumn(gray, middle);
}

std::vector<cv::Rect> splitAtFold(const cv::Mat &gray) {
    requireGray(gray);
    if (implausibleSpreadShape(gray))
        return {};
    const auto search = searchFold(gray);
    if (!search || search->score < minimum_fold_score)
        return {};
    return splitAtColumn(
        gray, static_cast<int>(std::lround(search->fold_x * double(gray.cols) / analysis_width)));
}

bool facingLeafAtFold(const cv::Mat &gray, double fold_column, int side) {
    requireGray(gray);
    if (side != -1 && side != 1)
        throw std::invalid_argument("a facing leaf lies to the left (-1) or right (1) of its fold");
    if (implausibleSpreadShape(gray))
        return false;
    const double fold_x = fold_column * analysis_width / gray.cols;
    if (!(fold_x >= 320. && fold_x <= 680.))
        return false;
    const int analysis_height = analysisHeight(gray);
    cv::Mat reduced, smooth, vertical_gradient;
    detail::resizeArea(gray, reduced, {analysis_width, analysis_height});
    reduced.convertTo(smooth, CV_32F);
    cv::GaussianBlur(smooth, smooth, {0, 0}, 4.);
    cv::Sobel(smooth, vertical_gradient, CV_32F, 0, 1, 3, 1. / 8.);
    const auto samples = sampleOuterPaperContours(vertical_gradient, analysis_height, 20, 980);
    std::array<BoundaryFit, 2> top, bottom;
    for (int leaf : {0, 1}) {
        const double first_x = fold_x + (leaf == 0 ? -.28 : .08) * analysis_width;
        const double last_x = fold_x + (leaf == 0 ? -.08 : .28) * analysis_width;
        std::vector<BoundarySample> leaf_samples;
        for (const auto &sample : samples)
            if (sample.x >= first_x && sample.x <= last_x)
                leaf_samples.push_back(sample);
        top[leaf] = fitBoundary(leaf_samples, true);
        bottom[leaf] = fitBoundary(leaf_samples, false);
    }
    const int facing = side < 0 ? 0 : 1, other = 1 - facing;
    if (!reliableBoundary(top[facing], analysis_height) ||
        !reliableBoundary(bottom[facing], analysis_height) ||
        bottom[facing].at(fold_x) - top[facing].at(fold_x) < .50 * analysis_height)
        return false;
    const auto meets = [&](const BoundaryFit &own, const BoundaryFit &facing_contour) {
        return reliableBoundary(own, analysis_height) &&
               std::abs(own.at(fold_x) - facing_contour.at(fold_x)) <= .13 * analysis_height;
    };
    return meets(bottom[other], bottom[facing]) || meets(top[other], top[facing]);
}
} // namespace dewarper
