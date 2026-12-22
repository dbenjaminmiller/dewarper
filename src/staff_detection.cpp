#include "dewarper/staff_detection.hpp"
#include "connected_components.hpp"
#include "staff_signal.hpp"
#include "staff_small_svd.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>
#include <vector>
namespace dewarper {
namespace {
using Vec = std::vector<double>;
using Lines = std::array<double, 5>;
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

struct Observation {
    double x;
    Lines y;
    double score;
    double slope;
};
using Track = std::vector<Observation>;
using Tracks = std::vector<Track>;
using Columns = std::vector<std::pair<int, Track>>;
struct Prediction {
    Vec center, slope;
};
struct Separator {
    double x, slope, y;
};

double quantile(Vec values, double p) {
    values.erase(
        std::remove_if(values.begin(), values.end(), [](double x) { return !std::isfinite(x); }),
        values.end());
    if (values.empty())
        return NaN;
    const double position = p * (values.size() - 1);
    const size_t lower = size_t(position), upper = std::min(lower + 1, values.size() - 1);
    std::nth_element(values.begin(), values.begin() + lower, values.end());
    const double lo = values[lower];
    if (upper == lower)
        return lo;
    const double hi = *std::min_element(values.begin() + lower + 1, values.end());
    return lo + (hi - lo) * (position - lower);
}

double median(Vec values) { return quantile(std::move(values), .5); }

double mean(const Lines &lines) { return std::accumulate(lines.begin(), lines.end(), 0.) / 5; }
double mean(const Vec &values) {
    return std::accumulate(values.begin(), values.end(), 0.) / values.size();
}
std::pair<Vec, Vec> linePoints(const StaffTrace &staff, int line) {
    Vec x, y;
    for (size_t sample = 0; sample < staff.x.size(); ++sample)
        if (std::isfinite(staff.y[sample][line])) {
            x.push_back(staff.x[sample]);
            y.push_back(staff.y[sample][line]);
        }
    return {std::move(x), std::move(y)};
}

double staffSpacing(const Lines &lines) {
    double a = lines[1] - lines[0], b = lines[2] - lines[1], c = lines[3] - lines[2],
           d = lines[4] - lines[3];
    if (a > b)
        std::swap(a, b);
    if (c > d)
        std::swap(c, d);
    if (a > c)
        std::swap(a, c);
    if (b > d)
        std::swap(b, d);
    return .5 * (b + c);
}

double range(const Vec &values) {
    if (values.empty())
        return 0;
    auto extremes = std::minmax_element(values.begin(), values.end());
    return *extremes.second - *extremes.first;
}

Vec trackXs(const Track &track) {
    Vec result;
    for (auto &observation : track)
        result.push_back(observation.x);
    return result;
}

Vec trackCenters(const Track &track) {
    Vec result;
    for (auto &observation : track)
        result.push_back(mean(observation.y));
    return result;
}

double trackHeight(const Track &track) { return median(trackCenters(track)); }

void sortByHeight(Tracks &tracks) {
    std::sort(tracks.begin(), tracks.end(),
              [](auto &a, auto &b) { return trackHeight(a) < trackHeight(b); });
}

double interpolate(const Vec &xs, const Vec &ys, double query) {
    if (query <= xs.front())
        return ys.front();
    if (query >= xs.back())
        return ys.back();
    size_t upper = std::upper_bound(xs.begin(), xs.end(), query) - xs.begin(), lower = upper - 1;
    return ys[lower] + (ys[upper] - ys[lower]) * (query - xs[lower]) / (xs[upper] - xs[lower]);
}

double profileAt(const Vec &profile, double position) {
    if (position <= 0)
        return profile.front();
    if (position >= profile.size() - 1)
        return profile.back();
    size_t lower = size_t(position);
    return std::fma(profile[lower + 1] - profile[lower], position - lower, profile[lower]);
}

Vec arange(double begin, double end, double step) {
    Vec values;
    for (int i = 0; begin + i * step < end; ++i)
        values.push_back(begin + i * step);
    return values;
}

Vec orientedInkProfile(const cv::Mat &signal, double x, double slope, int halfWidth, int begin = 0,
                       int end = -1, bool parallel = true, bool multiplyReciprocal = false) {
    if (end < 0)
        end = signal.rows;
    Vec profile(signal.rows, 0.);
    if (end <= begin)
        return profile;
    struct Column {
        int left, right, rowOffset;
        float dx, fraction, fy;
    };
    const float centerX = float(x), slopeF = float(slope);
    const int width = 2 * halfWidth + 1, rows = signal.rows;
    const float invWidth = 1.f / width;
    std::vector<Column> columns(width);
    int minOffset = 0, maxOffset = 0;
    for (int j = 0; j < width; ++j) {
        const float dx = float(j - halfWidth), u = centerX + dx;
        const int left = cvFloor(u);
        const float dy = slopeF * dx;
        const int rowOffset = cvFloor(dy);
        minOffset = std::min(minOffset, rowOffset);
        maxOffset = std::max(maxOffset, rowOffset);
        columns[j] = {cv::borderInterpolate(left, signal.cols, cv::BORDER_REFLECT),
                      cv::borderInterpolate(left + 1, signal.cols, cv::BORDER_REFLECT),
                      rowOffset,
                      dx,
                      u - left,
                      dy - rowOffset};
    }
    const bool integerX = (centerX == std::floor(centerX));
    const int safeBegin = std::clamp(-minOffset + 1, begin, end);
    const int safeEnd = std::clamp(rows - 2 - maxOffset, safeBegin, end);
    const std::size_t step = signal.step1();
    const float *base = signal.ptr<float>(0);
    const auto computeRange = [&](int yStart, int yStop) {
        const auto computeBorder = [&](int from, int to) {
            for (int y = from; y < to; ++y) {
                float sum = 0;
                for (const auto &col : columns) {
                    const float v = std::fma(slopeF, col.dx, float(y));
                    const int top = cvFloor(v);
                    const bool inside = top >= 0 && top + 1 < rows;
                    const float *above =
                        base +
                        step *
                            (inside ? top : cv::borderInterpolate(top, rows, cv::BORDER_REFLECT));
                    const float *below =
                        base +
                        step * (inside ? top + 1
                                       : cv::borderInterpolate(top + 1, rows, cv::BORDER_REFLECT));
                    const float a = above[col.left], b = below[col.left];
                    const float upper = std::fma(col.fraction, above[col.right] - a, a);
                    const float lower = std::fma(col.fraction, below[col.right] - b, b);
                    sum += std::fma(v - top, lower - upper, upper);
                }
                profile[y] = multiplyReciprocal ? float(sum * invWidth) : float(sum / width);
            }
        };
        const int midBegin = std::clamp(safeBegin, yStart, yStop);
        const int midEnd = std::clamp(safeEnd, midBegin, yStop);
        if (yStart < midBegin)
            computeBorder(yStart, midBegin);
        if (integerX) {
            for (int y = midBegin; y < midEnd; ++y) {
                float sum = 0;
                for (const auto &col : columns) {
                    const float v = std::fma(slopeF, col.dx, float(y));
                    const int top = cvFloor(v);
                    const float *above = base + step * top;
                    const float a = above[col.left], b = above[step + col.left];
                    sum += std::fma(v - top, b - a, a);
                }
                profile[y] = multiplyReciprocal ? float(sum * invWidth) : float(sum / width);
            }
        } else {
            for (int y = midBegin; y < midEnd; ++y) {
                float sum = 0;
                for (const auto &col : columns) {
                    const float v = std::fma(slopeF, col.dx, float(y));
                    const int top = cvFloor(v);
                    const float *above = base + step * top;
                    const float *below = above + step;
                    const float a = above[col.left], b = below[col.left];
                    const float upper = std::fma(col.fraction, above[col.right] - a, a);
                    const float lower = std::fma(col.fraction, below[col.right] - b, b);
                    sum += std::fma(v - top, lower - upper, upper);
                }
                profile[y] = multiplyReciprocal ? float(sum * invWidth) : float(sum / width);
            }
        }
        if (midEnd < yStop)
            computeBorder(midEnd, yStop);
    };
    if (parallel)
        detail::parallelChunks(end - begin, std::max(8, 16384 / width), [&](int first, int last) {
            computeRange(begin + first, begin + last);
        });
    else
        computeRange(begin, end);
    return profile;
}

Vec localInkProfile(const cv::Mat &signal, double x, double slope, int halfWidth, double lowest,
                    double highest, double radius, bool integrateLobe) {
    if (!std::isfinite(lowest) || !std::isfinite(highest))
        return orientedInkProfile(signal, x, slope, halfWidth);
    const int reach = integrateLobe ? std::max(2, cvRound(radius * 1.5)) : 0;
    const int begin = static_cast<int>(
        std::clamp(std::floor(lowest - radius) - reach - 3., 0., double(signal.rows)));
    const int end = static_cast<int>(
        std::clamp(std::ceil(highest + radius) + reach + 4., 0., double(signal.rows)));
    return orientedInkProfile(signal, x, slope, halfWidth, begin, end);
}

double measuredInkPeak(const Vec &profile, double expected, double radius) {
    if (!std::isfinite(expected))
        return NaN;
    int first = std::max(1, int(std::ceil(expected - radius))),
        end = std::min(int(profile.size()) - 1, int(std::floor(expected + radius)) + 1);
    if (end <= first)
        return NaN;
    int peak = first;
    for (int i = first + 1; i < end; ++i)
        if (profile[i] > profile[peak])
            peak = i;
    if (profile[peak] < 5 || profile[peak] < profile[peak - 1] || profile[peak] < profile[peak + 1])
        return NaN;
    double curvature = profile[peak - 1] - 2 * profile[peak] + profile[peak + 1];
    return peak +
           std::clamp(.5 * (profile[peak - 1] - profile[peak + 1]) / std::min(-1e-6, curvature),
                      -.5, .5);
}

double measuredInkCenter(const Vec &profile, double expected, double radius) {
    const double peak = measuredInkPeak(profile, expected, radius);
    if (!std::isfinite(peak))
        return peak;
    const int middle = cvRound(peak);
    const double threshold = profile[middle] * .35;
    const int reach = std::max(2, cvRound(radius * 1.5));
    int first = middle, last = middle;
    while (first > 0 && middle - first < reach && profile[first - 1] > threshold)
        --first;
    while (last + 1 < int(profile.size()) && last - middle < reach && profile[last + 1] > threshold)
        ++last;
    if (first == 0 || last + 1 == int(profile.size()) || middle - first == reach ||
        last - middle == reach || last - first < 3 || last - first > radius * 1.8)
        return peak;
    double mass = 0, moment = 0;
    for (int y = first; y <= last; ++y) {
        const double weight = std::max(0., profile[y] - threshold);
        mass += weight;
        moment = std::fma(double(y), weight, moment);
    }
    const double center = moment / mass;
    return std::abs(center - expected) <= radius ? center : peak;
}

int inkedLines(const cv::Mat &signal, double x, double slope, int halfWidth, const Lines &lines,
               double spacing) {
    const auto bounds = std::minmax_element(lines.begin(), lines.end());
    const double radius = std::max(1.5, spacing * .3);
    auto profile =
        localInkProfile(signal, x, slope, halfWidth, *bounds.first, *bounds.second, radius, false);
    int inked = 0;
    for (double y : lines)
        inked += std::isfinite(measuredInkPeak(profile, y, radius));
    return inked;
}

Vec weightedLeastSquares(const cv::Mat &design, const Vec &values, const Vec &weights,
                         bool scaleColumns = false) {
    cv::Mat weighted = design.clone(), rhs(weighted.rows, 1, CV_64F), answer;
    for (int i = 0; i < weighted.rows; ++i) {
        rhs.at<double>(i) = values[i] * weights[i];
        for (int j = 0; j < weighted.cols; ++j)
            weighted.at<double>(i, j) *= weights[i];
    }
    Vec scale(weighted.cols, 1.);
    if (scaleColumns)
        for (int j = 0; j < weighted.cols; ++j) {
            double sumSquares = 0;
            for (int i = 0; i < weighted.rows; ++i)
                sumSquares =
                    std::fma(weighted.at<double>(i, j), weighted.at<double>(i, j), sumSquares);
            scale[j] = sumSquares > 0 ? std::sqrt(sumSquares) : 1.;
            for (int i = 0; i < weighted.rows; ++i)
                weighted.at<double>(i, j) /= scale[j];
        }
    if (weighted.rows <= staff_math::smallSvdRows)
        answer = staff_math::solveSmallLeastSquares(weighted, rhs);
    else if (!cv::solve(weighted, rhs, answer, cv::DECOMP_SVD))
        return Vec(weighted.cols, 0.);
    Vec coefficients(weighted.cols);
    for (int j = 0; j < weighted.cols; ++j)
        coefficients[j] = answer.at<double>(j) / scale[j];
    return coefficients;
}

cv::Mat vandermonde(const Vec &x, int degree) {
    cv::Mat matrix(int(x.size()), degree + 1, CV_64F);
    for (int i = 0; i < matrix.rows; ++i) {
        double power = 1;
        for (int j = 0; j < matrix.cols; ++j) {
            matrix.at<double>(i, j) = power;
            power *= x[i];
        }
    }
    return matrix;
}

double evaluatePolynomial(const Vec &coefficients, double x) {
    double y = 0;
    for (auto c = coefficients.rbegin(); c != coefficients.rend(); ++c)
        y = std::fma(y, x, *c);
    return y;
}

Vec polynomialDerivative(const Vec &coefficients) {
    Vec derivative;
    for (size_t i = 1; i < coefficients.size(); ++i)
        derivative.push_back(i * coefficients[i]);
    if (derivative.empty())
        derivative.push_back(0);
    return derivative;
}

Vec robustPolynomial(const Vec &x, const Vec &y, int degree) {
    int finiteCount = 0;
    Vec values = y, weights(y.size());
    for (size_t i = 0; i < y.size(); ++i) {
        weights[i] = std::isfinite(y[i]) ? 1 : 0;
        finiteCount += int(weights[i]);
        if (!weights[i])
            values[i] = 0;
    }
    if (!finiteCount)
        return {0};
    auto design = vandermonde(x, std::min(degree, finiteCount - 1));
    Vec coefficients = weightedLeastSquares(design, values, weights, true);
    for (int iteration = 0; iteration < 12; ++iteration) {
        for (size_t i = 0; i < y.size(); ++i)
            weights[i] =
                std::isfinite(y[i])
                    ? std::min(1., 1.2 / std::max(std::abs(values[i] -
                                                           evaluatePolynomial(coefficients, x[i])),
                                                  1e-6))
                    : 0.;
        coefficients = weightedLeastSquares(design, values, weights, true);
    }
    return coefficients;
}

struct FiveLineResponse {
    Vec score, spacing, slope;
};

void updateFiveLineResponse(FiveLineResponse &best, const float *profile, int height, double slope,
                            const Vec &spacings) {
    const auto at = [&](double position) -> double {
        if (position <= 0)
            return profile[0];
        if (position >= height - 1)
            return profile[height - 1];
        const int lower = int(position);
        return std::fma(double(profile[lower + 1]) - double(profile[lower]), position - lower,
                        double(profile[lower]));
    };
    const float slopeF = float(slope);
    for (double spacing : spacings) {
        const float spacingF = float(spacing);
        const int margin = std::min(int(std::ceil(2 * spacing)) + 1, height);
        const int last = std::max(margin, height - margin);
        const auto border = [&](int first, int stop) {
            for (int y = first; y < stop; ++y) {
                double minimum = 1e100, sum = 0;
                for (int k = -2; k <= 2; ++k) {
                    const double value = k == 0 ? double(profile[y]) : at(y + k * spacing);
                    minimum = std::min(minimum, value);
                    sum += value;
                }
                const double score = minimum + .05 * sum;
                if (score > best.score[y]) {
                    best.score[y] = float(score);
                    best.spacing[y] = spacingF;
                    best.slope[y] = slopeF;
                }
            }
        };
        border(0, margin);
        if (margin < last) {
            const double d_m2 = -2. * spacing, d_m1 = -spacing, d_p1 = spacing, d_p2 = 2. * spacing;
            const int o_m2 = int(std::floor(d_m2)), o_m1 = int(std::floor(d_m1)),
                      o_p1 = int(std::floor(d_p1)), o_p2 = int(std::floor(d_p2));
            const double f_m2 = d_m2 - o_m2, f_m1 = d_m1 - o_m1, f_p1 = d_p1 - o_p1,
                         f_p2 = d_p2 - o_p2;
            for (int y = margin; y < last; ++y) {
                const double v0 = profile[y];
                const int i_m2 = y + o_m2, i_m1 = y + o_m1, i_p1 = y + o_p1, i_p2 = y + o_p2;
                const double v_m2 = std::fma(double(profile[i_m2 + 1]) - double(profile[i_m2]),
                                             f_m2, double(profile[i_m2]));
                const double v_m1 = std::fma(double(profile[i_m1 + 1]) - double(profile[i_m1]),
                                             f_m1, double(profile[i_m1]));
                const double v_p1 = std::fma(double(profile[i_p1 + 1]) - double(profile[i_p1]),
                                             f_p1, double(profile[i_p1]));
                const double v_p2 = std::fma(double(profile[i_p2 + 1]) - double(profile[i_p2]),
                                             f_p2, double(profile[i_p2]));
                const double minimum = std::min({v_m2, v_m1, v0, v_p1, v_p2});
                const double sum = v_m2 + v_m1 + v0 + v_p1 + v_p2;
                const double score = minimum + .05 * sum;
                if (score > best.score[y]) {
                    best.score[y] = float(score);
                    best.spacing[y] = spacingF;
                    best.slope[y] = slopeF;
                }
            }
        }
        border(last, height);
    }
}

FiveLineResponse fiveLineResponse(const cv::Mat &signal, int x, int halfWidth,
                                  const Vec &spacings) {
    static const auto weights = [] {
        const cv::Mat kernel = cv::getGaussianKernel(3, .4, CV_32F);
        return std::array<float, 2>{kernel.at<float>(1), kernel.at<float>(0)};
    }();
    const int height = signal.rows;
    FiveLineResponse best{Vec(height, 0), Vec(height, 0), Vec(height, 0)};
    std::vector<float> blurred(height);
    for (int slopeIndex = 0; slopeIndex < 19; ++slopeIndex) {
        const double slope = -.45 + slopeIndex * .05;
        const Vec profile = orientedInkProfile(signal, x, slope, halfWidth, 0, -1, false, true);
        if (height <= 1) {
            for (int y = 0; y < height; ++y)
                blurred[y] = float(profile[y]);
        } else {
            const float w0 = weights[0], w1 = weights[1];
            blurred[0] =
                std::fma(float(profile[1]) + float(profile[1]), w1, float(profile[0]) * w0);
            for (int y = 1; y + 1 < height; ++y)
                blurred[y] = std::fma(float(profile[y - 1]) + float(profile[y + 1]), w1,
                                      float(profile[y]) * w0);
            blurred[height - 1] = std::fma(float(profile[height - 2]) + float(profile[height - 2]),
                                           w1, float(profile[height - 1]) * w0);
        }
        updateFiveLineResponse(best, blurred.data(), height, slope, spacings);
    }
    return best;
}

std::vector<int> separatedResponsePeaks(const FiveLineResponse &response) {
    const Vec &score = response.score, &spacings = response.spacing;
    int height = int(score.size());
    std::vector<int> peaks, selected;
    for (int y = 0; y < height; ++y)
        if (score[y] >= score[(y + height - 1) % height] && score[y] > score[(y + 1) % height] &&
            score[y] > 8)
            peaks.push_back(y);
    std::sort(peaks.begin(), peaks.end(),
              [&](int a, int b) { return score[a] == score[b] ? a > b : score[a] > score[b]; });
    for (int y : peaks) {
        double spacing = spacings[y];
        if (y < 2 * spacing + 3 || y > height - 2 * spacing - 3)
            continue;
        bool close = false;
        for (int other : selected)
            if (std::abs(y - other) < 3 * std::max(spacing, spacings[other])) {
                close = true;
                break;
            }
        if (!close)
            selected.push_back(y);
    }
    std::sort(selected.begin(), selected.end());
    return selected;
}

Track columnStaffCandidatesFromResponse(const cv::Mat &signal, int x, int halfWidth,
                                        const FiveLineResponse &response) {
    Track groups;
    for (int y : separatedResponsePeaks(response)) {
        double expectedSpacing = response.spacing[y], slope = response.slope[y];
        const double radius = std::max(1.5, expectedSpacing * .24);
        const auto profile = localInkProfile(signal, x, slope, halfWidth, y - 2 * expectedSpacing,
                                             y + 2 * expectedSpacing, radius, false);
        Lines lines;
        bool finite = true;
        for (int k = 0; k < 5; ++k) {
            lines[k] = measuredInkPeak(profile, y + (k - 2) * expectedSpacing, radius);
            finite &= std::isfinite(lines[k]);
        }
        if (finite) {
            double spacing = staffSpacing(lines), worstGapError = 0;
            for (int k = 1; k < 5; ++k)
                worstGapError =
                    std::max(worstGapError, std::abs(lines[k] - lines[k - 1] - spacing));
            if (worstGapError <= std::max(1., spacing * .23))
                groups.push_back({double(x), lines, response.score[y], slope});
        }
    }
    return groups;
}

Track columnStaffCandidates(const cv::Mat &signal, int x, int halfWidth, const Vec &spacings) {
    return columnStaffCandidatesFromResponse(signal, x, halfWidth,
                                             fiveLineResponse(signal, x, halfWidth, spacings));
}

constexpr int coarseStride = 4;

Columns scanColumns(const cv::Mat &signal, const std::vector<int> &xs, int halfWidth,
                    const Vec &spacings, const Columns &coarse = {}) {
    Columns columns(xs.size());
    std::vector<int> missingIndices, missingXs;
    missingIndices.reserve(xs.size());
    missingXs.reserve(xs.size());
    for (size_t i = 0; i < xs.size(); ++i) {
        if (!coarse.empty() && i % coarseStride == 0)
            columns[i] = coarse[i / coarseStride];
        else {
            missingIndices.push_back(int(i));
            missingXs.push_back(xs[i]);
        }
    }
    if (missingXs.empty())
        return columns;
    std::vector<float> slopes(19);
    for (int s = 0; s < 19; ++s)
        slopes[s] = float(-.45 + s * .05);
    cv::Mat gpuProfiles;
    const bool onGpu =
        detail::gpu::staffProfiles(signal, missingXs, halfWidth, slopes, gpuProfiles);
    cv::parallel_for_(cv::Range(0, int(missingIndices.size())), [&](const cv::Range &r) {
        for (int k = r.start; k < r.end; ++k) {
            const int i = missingIndices[k];
            if (onGpu) {
                FiveLineResponse best{Vec(signal.rows, 0), Vec(signal.rows, 0),
                                      Vec(signal.rows, 0)};
                for (int s = 0; s < 19; ++s)
                    updateFiveLineResponse(best, gpuProfiles.ptr<float>(k * 19 + s), signal.rows,
                                           -.45 + s * .05, spacings);
                columns[i] = {xs[i],
                              columnStaffCandidatesFromResponse(signal, xs[i], halfWidth, best)};
            } else {
                columns[i] = {xs[i], columnStaffCandidates(signal, xs[i], halfWidth, spacings)};
            }
        }
    });
    return columns;
}

Vec spacingBand(const Columns &columns, const Vec &spacings, const cv::Mat &signal, int halfWidth) {
    Vec measured;
    for (auto &column : columns)
        for (auto &observation : column.second)
            measured.push_back(staffSpacing(observation.y));
    if (measured.size() < 8)
        return spacings;
    double fundamental = median(measured);
    Vec periodicity(spacings.size(), 0);
    int count = 0;
    for (auto &column : columns)
        for (auto &observation : column.second) {
            double spacing = staffSpacing(observation.y);
            int top = std::max(0, int(observation.y[0] - spacing)),
                bottom = std::min(signal.rows - int(spacings.back()) - 1,
                                  int(observation.y[4] + spacing));
            if (bottom - top < 10)
                continue;
            const int end = bottom + int(spacings.back()) + 1;
            auto profile =
                orientedInkProfile(signal, column.first, observation.slope, halfWidth, top, end);
            for (int y = top; y < end; ++y)
                profile[y] = std::max(0., profile[y]);
            double power = 0;
            for (int y = top; y < bottom; ++y)
                power += profile[y] * profile[y];
            power /= bottom - top;
            if (power <= 1)
                continue;
            for (size_t j = 0; j < spacings.size(); ++j) {
                double total = 0;
                for (int y = top; y < bottom; ++y)
                    total += profile[y] * profileAt(profile, y + spacings[j]);
                periodicity[j] += total / (bottom - top) / power;
            }
            ++count;
        }
    if (count) {
        for (double &value : periodicity)
            value /= count;
        int best = -1;
        for (size_t i = 0; i < periodicity.size(); ++i)
            if ((i == 0 || periodicity[i] > periodicity[i - 1]) &&
                (i + 1 == periodicity.size() || periodicity[i] >= periodicity[i + 1]))
                if (best < 0 || periodicity[i] > periodicity[best])
                    best = int(i);
        if (best >= 0 && periodicity[best] > .15) {
            int directSupport = 0;
            for (double spacing : measured)
                directSupport +=
                    std::abs(spacing - spacings[best]) < std::max(.75, spacings[best] * .08);
            if (spacings[best] <= fundamental * 1.45 ||
                directSupport >= std::max(5, int(measured.size() * .10)))
                fundamental = spacings[best];
        }
    }
    Vec selected;
    for (double spacing : spacings)
        if (spacing >= fundamental * .60 && spacing <= fundamental * 1.45)
            selected.push_back(spacing);
    return selected.size() >= 3 ? selected : spacings;
}

Tracks assembleTracks(const Columns &columns, int step, int imageShortSide) {
    Tracks tracks;
    for (auto &column : columns) {
        double x = column.first;
        auto &groups = column.second;
        std::vector<std::tuple<double, size_t, size_t>> assignments;
        for (size_t trackIndex = 0; trackIndex < tracks.size(); ++trackIndex) {
            auto &track = tracks[trackIndex];
            auto &last = track.back();
            if (x - last.x > step * 4)
                continue;
            Vec slopes;
            for (size_t i = track.size() > 3 ? track.size() - 3 : 0; i < track.size(); ++i)
                slopes.push_back(track[i].slope);
            double predicted = mean(last.y) + (x - last.x) * median(slopes),
                   spacing = staffSpacing(last.y);
            for (size_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
                double error = std::abs(mean(groups[groupIndex].y) - predicted),
                       spacingError = std::abs(staffSpacing(groups[groupIndex].y) - spacing);
                if (error < spacing * 1.3 + (x - last.x) * .07 && spacingError < spacing * .25)
                    assignments.emplace_back(error + spacingError, trackIndex, groupIndex);
            }
        }
        std::sort(assignments.begin(), assignments.end());
        std::set<size_t> usedTracks, usedGroups;
        for (auto [cost, trackIndex, groupIndex] : assignments)
            if (!usedTracks.count(trackIndex) && !usedGroups.count(groupIndex)) {
                tracks[trackIndex].push_back(groups[groupIndex]);
                usedTracks.insert(trackIndex);
                usedGroups.insert(groupIndex);
            }
        for (size_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex)
            if (!usedGroups.count(groupIndex))
                tracks.push_back({groups[groupIndex]});
    }
    tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                                [&](auto &track) {
                                    return track.size() < 9 ||
                                           track.back().x - track.front().x <= imageShortSide * .15;
                                }),
                 tracks.end());
    return tracks;
}

std::pair<Vec, Vec> samplesNearGap(const Vec &xs, const Vec &centers, bool beforeGap,
                                   double midpoint) {
    const size_t begin = beforeGap && xs.size() > 6 ? xs.size() - 6 : 0;
    const size_t end = beforeGap ? xs.size() : std::min(size_t(6), xs.size());
    Vec x, y;
    for (size_t index = begin; index < end; ++index) {
        x.push_back((xs[index] - midpoint) / 100);
        y.push_back(centers[index]);
    }
    return {x, y};
}

std::optional<double> fragmentJoinError(const Track &first, const Track &second,
                                        int imageShortSide) {
    const Track *earlier = &first, *later = &second;
    if (earlier->front().x > later->front().x)
        std::swap(earlier, later);
    double gap = later->front().x - earlier->back().x;
    if (gap > imageShortSide * .18)
        return std::nullopt;
    Vec spacings;
    for (auto &observation : *earlier)
        spacings.push_back(staffSpacing(observation.y));
    for (auto &observation : *later)
        spacings.push_back(staffSpacing(observation.y));
    double spacing = median(spacings);
    if (gap <= 0) {
        Vec earlierX = trackXs(*earlier), laterX = trackXs(*later),
            earlierY = trackCenters(*earlier), laterY = trackCenters(*later), common = earlierX;
        common.insert(common.end(), laterX.begin(), laterX.end());
        std::sort(common.begin(), common.end());
        common.erase(std::unique(common.begin(), common.end()), common.end());
        Vec differences;
        for (double x : common)
            if (x >= std::max(earlierX.front(), laterX.front()) &&
                x <= std::min(earlierX.back(), laterX.back()))
                differences.push_back(
                    std::abs(interpolate(earlierX, earlierY, x) - interpolate(laterX, laterY, x)));
        if (differences.size() >= 2 && median(differences) < spacing * 2.5 &&
            quantile(differences, .9) < spacing * 3)
            return median(differences);
        return std::nullopt;
    }
    double midpoint = (earlier->back().x + later->front().x) / 2;
    Vec estimates, slopes;
    for (int side = 0; side < 2; ++side) {
        auto &fragment = side ? *later : *earlier;
        const auto [x, y] =
            samplesNearGap(trackXs(fragment), trackCenters(fragment), side == 0, midpoint);
        Vec fit = weightedLeastSquares(vandermonde(x, 1), y, Vec(y.size(), 1), true);
        estimates.push_back(fit[0]);
        slopes.push_back(fit[1] / 100);
    }
    double error = std::abs(estimates[0] - estimates[1]);
    if (error < spacing * 3 && std::abs(slopes[0] - slopes[1]) < .3)
        return error;
    return std::nullopt;
}

void absorbFragment(Track &target, const Track &source) {
    std::map<double, Observation> combined;
    for (auto &observation : target)
        combined.emplace(observation.x, observation);
    for (auto &observation : source) {
        auto existing = combined.find(observation.x);
        if (existing == combined.end() || observation.score > existing->second.score)
            combined[observation.x] = observation;
    }
    target.clear();
    for (auto &entry : combined)
        target.push_back(entry.second);
}

Tracks mergeFragments(Tracks tracks, int imageShortSide) {
    while (true) {
        std::vector<std::tuple<double, size_t, size_t>> matches;
        for (size_t i = 0; i < tracks.size(); ++i)
            for (size_t j = i + 1; j < tracks.size(); ++j)
                if (const auto error = fragmentJoinError(tracks[i], tracks[j], imageShortSide))
                    matches.emplace_back(*error, i, j);
        if (matches.empty())
            return tracks;
        auto [error, i, j] = *std::min_element(matches.begin(), matches.end());
        absorbFragment(tracks[i], tracks[j]);
        tracks.erase(tracks.begin() + j);
    }
}

double medianStep(const Vec &sortedX) {
    Vec steps;
    for (size_t i = 1; i < sortedX.size(); ++i)
        steps.push_back(sortedX[i] - sortedX[i - 1]);
    return median(steps);
}

struct BlankTrackGaps {
    std::vector<cv::Point2d> points;
    std::vector<int> owners;
    std::vector<bool> changesDirection;
};

BlankTrackGaps blankTrackGaps(const Tracks &tracks, const cv::Mat &signal, int halfWidth,
                              double step) {
    BlankTrackGaps gaps;
    for (size_t owner = 0; owner < tracks.size(); ++owner) {
        auto &track = tracks[owner];
        for (size_t i = 1; i < track.size(); ++i) {
            auto &before = track[i - 1];
            auto &after = track[i];
            if (after.x - before.x < step * 1.8)
                continue;
            double x = (before.x + after.x) / 2;
            Lines lines;
            for (int k = 0; k < 5; ++k)
                lines[k] = (before.y[k] + after.y[k]) / 2;
            if (inkedLines(signal, x, (before.slope + after.slope) / 2, halfWidth, lines,
                           staffSpacing(lines)) <= 2) {
                gaps.points.emplace_back(x, mean(lines));
                gaps.owners.push_back(int(owner));
                gaps.changesDirection.push_back(std::abs(before.slope - after.slope) > .18);
            }
        }
    }
    return gaps;
}

int continuousCrossings(const Tracks &tracks, const std::set<int> &support,
                        const cv::Point2d &anchor, double slope, double step) {
    int crossings = 0;
    for (size_t owner = 0; owner < tracks.size(); ++owner) {
        if (support.count(int(owner)))
            continue;
        const auto &track = tracks[owner];
        for (size_t index = 1; index < track.size(); ++index) {
            const auto &previous = track[index - 1];
            const auto &current = track[index];
            double previousSide = previous.x - anchor.x - slope * (mean(previous.y) - anchor.y);
            double currentSide = current.x - anchor.x - slope * (mean(current.y) - anchor.y);
            if (previousSide <= 0 && currentSide >= 0 && current.x - previous.x < step * 1.8) {
                ++crossings;
                break;
            }
        }
    }
    return crossings;
}

Separator fitSeparator(const std::vector<cv::Point2d> &points, const std::vector<bool> &selected) {
    Vec x, y;
    for (size_t i = 0; i < selected.size(); ++i)
        if (selected[i]) {
            x.push_back(points[i].x);
            y.push_back(points[i].y);
        }
    double yCenter = mean(y);
    for (double &value : y)
        value -= yCenter;
    Vec fit = weightedLeastSquares(vandermonde(y, 1), x, Vec(x.size(), 1), true);
    return {fit[0], fit[1], yCenter};
}

std::vector<Separator> gutterSeparators(const Tracks &tracks, const cv::Mat &signal,
                                        int halfWidth) {
    std::set<double> locations;
    Vec allCenters;
    for (auto &track : tracks)
        for (auto &observation : track) {
            locations.insert(observation.x);
            allCenters.push_back(mean(observation.y));
        }
    if (locations.size() < 2)
        return {};
    double step = medianStep(Vec(locations.begin(), locations.end())),
           pageHeight = range(allCenters);
    const BlankTrackGaps gaps = blankTrackGaps(tracks, signal, halfWidth, step);
    const auto &points = gaps.points;
    if (points.size() < 2)
        return {};
    int minimumSupport = std::max(3, int(std::ceil(tracks.size() * .2))), bestSupport = -1;
    double bestError = 1e100;
    std::vector<bool> best;
    for (size_t first = 0; first < points.size(); ++first)
        for (size_t second = first + 1; second < points.size(); ++second) {
            double dy = points[second].y - points[first].y;
            if (std::abs(dy) < pageHeight * .2 || dy == 0)
                continue;
            double slope = (points[second].x - points[first].x) / dy;
            if (std::abs(slope) > .3)
                continue;
            Vec residuals, ys;
            std::set<int> support, directionChanges;
            std::vector<bool> mask(points.size());
            for (size_t i = 0; i < points.size(); ++i) {
                double residual = std::abs(points[i].x - points[first].x -
                                           slope * (points[i].y - points[first].y));
                if (residual < step) {
                    mask[i] = true;
                    residuals.push_back(residual);
                    ys.push_back(points[i].y);
                    support.insert(gaps.owners[i]);
                    if (gaps.changesDirection[i])
                        directionChanges.insert(gaps.owners[i]);
                }
            }
            bool narrowFold = support.size() == 2 && directionChanges.size() == 2;
            if ((int(support.size()) < minimumSupport && !narrowFold) ||
                range(ys) < pageHeight * .3)
                continue;
            if (continuousCrossings(tracks, support, points[first], slope, step) >
                std::max(1, int(support.size() / 2)))
                continue;
            double error = median(residuals);
            if (int(support.size()) > bestSupport ||
                (int(support.size()) == bestSupport && error < bestError)) {
                bestSupport = int(support.size());
                bestError = error;
                best = std::move(mask);
            }
        }
    if (best.empty())
        return {};
    return {fitSeparator(points, best)};
}

bool runsAcross(const Track &track, double x, double step) {
    const auto after = std::partition_point(
        track.begin(), track.end(), [&](const auto &observation) { return observation.x < x; });
    if (after - track.begin() < 2 || track.end() - after < 2)
        return false;
    if (after->x - (after - 1)->x < step * 1.5)
        return true;
    const Track sides[2] = {Track(track.begin(), after), Track(after, track.end())};
    double heights[2];
    for (int side = 0; side < 2; ++side) {
        const auto [xs, ys] =
            samplesNearGap(trackXs(sides[side]), trackCenters(sides[side]), side == 0, x);
        heights[side] = weightedLeastSquares(vandermonde(xs, 1), ys, Vec(ys.size(), 1), true)[0];
    }
    return std::abs(heights[0] - heights[1]) < .25 * staffSpacing(after->y);
}

Tracks dividedAt(const Tracks &tracks, const std::vector<Separator> &separators,
                 const std::vector<PageFold> &folds) {
    if (separators.empty() && folds.empty())
        return tracks;
    Tracks result;
    for (auto &track : tracks) {
        Tracks parts(separators.size() + folds.size() + 1);
        for (auto &observation : track) {
            const double height = mean(observation.y);
            Vec bounds;
            for (auto &separator : separators)
                bounds.push_back(separator.x + separator.slope * (height - separator.y));
            for (auto &fold : folds)
                bounds.push_back(-fold.offset({0., height}));
            std::sort(bounds.begin(), bounds.end());
            size_t part =
                std::lower_bound(bounds.begin(), bounds.end(), observation.x) - bounds.begin();
            parts[part].push_back(observation);
        }
        for (auto &part : parts)
            if (part.size() >= 8)
                result.push_back(std::move(part));
    }
    return result;
}

Tracks splitMusicColumns(const Tracks &tracks, const cv::Mat &signal, int halfWidth,
                         const std::vector<PageFold> &folds) {
    if (tracks.size() < 3)
        return dividedAt(tracks, {}, folds);
    std::set<double> locations;
    for (auto &track : tracks)
        for (auto &observation : track)
            locations.insert(observation.x);
    if (locations.size() < 3)
        return dividedAt(tracks, {}, folds);
    const Vec sortedX(locations.begin(), locations.end());
    double step = medianStep(sortedX), origin = sortedX.front();
    Vec support(size_t(std::nearbyint((sortedX.back() - origin) / step)) + 1, 0);
    for (auto &track : tracks) {
        std::set<int> bins;
        for (auto &observation : track)
            bins.insert(int(std::nearbyint((observation.x - origin) / step)));
        for (int bin : bins)
            ++support[bin];
    }
    Vec occupied;
    for (double n : support)
        if (n > 0)
            occupied.push_back(n);
    double threshold = std::max(.5, quantile(occupied, .75) * .12);
    std::vector<Separator> separators;
    for (size_t runBegin = 0; runBegin < support.size();) {
        if (support[runBegin] >= threshold) {
            ++runBegin;
            continue;
        }
        size_t runEnd = runBegin + 1;
        while (runEnd < support.size() && support[runEnd] < threshold)
            ++runEnd;
        if (runEnd - runBegin >= 2 && runBegin > 0 && runEnd < support.size())
            separators.push_back({origin + (runBegin + runEnd - 1) * step / 2, 0, 0});
        runBegin = runEnd;
    }
    for (size_t begin = 1; begin < support.size();) {
        if (support[begin] > 1 || support[begin - 1] < 3) {
            ++begin;
            continue;
        }
        size_t end = begin + 1;
        while (end < support.size() && support[end] <= 1)
            ++end;
        const bool found =
            end - begin >= 2 && std::all_of(support.begin() + begin, support.begin() + end,
                                            [&](double n) { return n < threshold; });
        if (!found && end < support.size() && support[end] >= 3)
            separators.push_back({origin + (begin + end - 1) * step / 2, 0, 0});
        begin = end;
    }
    std::vector<int> ends(support.size()), starts(support.size());
    const auto binOf = [&](double x) {
        return std::clamp(int(std::nearbyint((x - origin) / step)), 0, int(support.size()) - 1);
    };
    for (const auto &track : tracks) {
        ++ends[binOf(track.back().x)];
        ++starts[binOf(track.front().x)];
    }
    for (size_t bin = 1; bin + 2 < support.size(); ++bin) {
        if (ends[bin - 1] + ends[bin] < 3 || starts[bin + 1] + starts[bin + 2] < 3)
            continue;
        const double from = origin + bin * step, to = from + step;
        int crossing = 0;
        for (const auto &track : tracks)
            crossing += track.front().x < from && track.back().x > to &&
                        runsAcross(track, (from + to) / 2, step);
        if (crossing <= std::max(2, int(tracks.size()) / 4)) {
            separators.push_back({(from + to) / 2, 0, 0});
            bin += 2;
        }
    }
    if (!signal.empty()) {
        auto gutters = gutterSeparators(tracks, signal, halfWidth);
        separators.insert(separators.end(), gutters.begin(), gutters.end());
    }
    return dividedAt(tracks, separators, folds);
}

std::vector<bool> dominantFamilyMembers(const Tracks &tracks) {
    Vec spans;
    for (auto &track : tracks)
        spans.push_back(track.back().x - track.front().x);
    double bestScore = -1;
    std::vector<bool> chosen;
    for (auto &seed : tracks) {
        std::vector<bool> mask(tracks.size());
        double score = 0, left = seed.front().x, right = seed.back().x;
        for (size_t i = 0; i < tracks.size(); ++i) {
            double overlap = std::max(0., std::min(right, tracks[i].back().x) -
                                              std::max(left, tracks[i].front().x));
            if (overlap > .48 * std::max(spans[i], right - left)) {
                mask[i] = true;
                score += spans[i];
            }
        }
        if (score > bestScore) {
            bestScore = score;
            chosen = std::move(mask);
        }
    }
    Vec lefts, rights;
    for (size_t i = 0; i < tracks.size(); ++i)
        if (chosen[i]) {
            lefts.push_back(tracks[i].front().x);
            rights.push_back(tracks[i].back().x);
        }
    double familyLeft = median(lefts), familyRight = median(rights);
    for (size_t i = 0; i < tracks.size(); ++i)
        if (std::max(0., std::min(familyRight, tracks[i].back().x) -
                             std::max(familyLeft, tracks[i].front().x)) > .8 * spans[i])
            chosen[i] = true;
    return chosen;
}

std::vector<Tracks> musicFamilies(const Tracks &tracks, const cv::Mat &signal, int halfWidth,
                                  bool onlyOne, const std::vector<PageFold> &folds) {
    Tracks remaining = splitMusicColumns(tracks, signal, halfWidth, folds);
    std::vector<Tracks> families;
    while (!remaining.empty()) {
        auto chosen = dominantFamilyMembers(remaining);
        Tracks family, next;
        for (size_t i = 0; i < remaining.size(); ++i)
            (chosen[i] ? family : next).push_back(std::move(remaining[i]));
        sortByHeight(family);
        families.push_back(std::move(family));
        if (onlyOne)
            break;
        remaining = std::move(next);
    }
    return families;
}

Tracks reliableFragments(const Tracks &tracks) {
    if (tracks.size() < 5)
        return tracks;
    Vec spans, scores, steps;
    for (auto &track : tracks) {
        spans.push_back(track.back().x - track.front().x);
        Vec trackScores;
        for (auto &observation : track)
            trackScores.push_back(observation.score);
        scores.push_back(median(trackScores));
        for (size_t i = 1; i < track.size(); ++i)
            steps.push_back(track[i].x - track[i - 1].x);
    }
    double step = std::max(1., median(steps)), typicalSpan = median(spans),
           typicalScore = median(scores);
    Tracks out;
    for (size_t i = 0; i < tracks.size(); ++i) {
        double density = tracks[i].size() / (spans[i] / step + 1);
        if (!(scores[i] < typicalScore * .4 && density < .65 && spans[i] < typicalSpan * .7))
            out.push_back(tracks[i]);
    }
    return out;
}

std::vector<std::optional<Prediction>> jointPredictions(const Tracks &tracks) {
    int trackCount = int(tracks.size());
    std::vector<std::optional<Prediction>> result(trackCount);
    if (trackCount < 5)
        return result;
    Vec sampleX, observed, heights, spacing;
    std::vector<int> owners;
    for (int i = 0; i < trackCount; ++i) {
        heights.push_back(trackHeight(tracks[i]));
        Vec spacings;
        for (auto &observation : tracks[i]) {
            sampleX.push_back(observation.x);
            observed.push_back(mean(observation.y));
            owners.push_back(i);
            spacings.push_back(staffSpacing(observation.y));
        }
        spacing.push_back(median(spacings));
    }
    double xScale = std::max(range(sampleX) / 2, 1.), xCenter = mean(sampleX),
           heightCenter = mean(heights), heightScale = std::max(range(heights) / 2, 1.);
    Vec normalizedX = sampleX, normalizedHeight = heights;
    for (double &x : normalizedX)
        x = (x - xCenter) / xScale;
    for (double &y : normalizedHeight)
        y = (y - heightCenter) / heightScale;
    cv::Mat design = cv::Mat::zeros(int(sampleX.size()), trackCount + 15, CV_64F),
            slopeDesign = design.clone();
    for (int i = 0; i < design.rows; ++i) {
        design.at<double>(i, owners[i]) = 1;
        int column = trackCount;
        for (int j = 1; j <= 5; ++j)
            for (int k = 0; k < 3; ++k, ++column) {
                double heightTerm = std::pow(normalizedHeight[owners[i]], k);
                design.at<double>(i, column) = std::pow(normalizedX[i], j) * heightTerm;
                slopeDesign.at<double>(i, column) =
                    j * std::pow(normalizedX[i], j - 1) * heightTerm / xScale;
            }
    }
    Vec weights(sampleX.size(), 1), coefficients, residual(sampleX.size());
    for (int iteration = 0; iteration < 20; ++iteration) {
        coefficients = weightedLeastSquares(design, observed, weights);
        for (int i = 0; i < design.rows; ++i) {
            double fitted = 0;
            for (int j = 0; j < design.cols; ++j)
                fitted += design.at<double>(i, j) * coefficients[j];
            residual[i] = observed[i] - fitted;
            weights[i] = std::sqrt(std::min(1., 1.2 / std::max(std::abs(residual[i]), 1e-6)));
        }
    }
    Vec agreement;
    for (int track = 0; track < trackCount; ++track) {
        Vec trackResiduals;
        for (size_t i = 0; i < owners.size(); ++i)
            if (owners[i] == track)
                trackResiduals.push_back(std::abs(residual[i]));
        agreement.push_back(median(trackResiduals) / spacing[track]);
    }
    if (median(agreement) > .2)
        return result;
    for (int track = 0; track < trackCount; ++track)
        result[track] = Prediction{};
    for (int i = 0; i < design.rows; ++i) {
        double center = 0, slope = 0;
        for (int j = 0; j < design.cols; ++j) {
            center += design.at<double>(i, j) * coefficients[j];
            slope += slopeDesign.at<double>(i, j) * coefficients[j];
        }
        result[owners[i]]->center.push_back(center);
        result[owners[i]]->slope.push_back(slope);
    }
    return result;
}

Prediction smoothTrackGuide(const Vec &x, const Vec &centers) {
    double xCenter = mean(x), xScale = std::max(1., range(x) / 2);
    Vec normalizedX = x;
    for (double &value : normalizedX)
        value = (value - xCenter) / xScale;
    Vec centerFit = robustPolynomial(normalizedX, centers, 5),
        slopeFit = polynomialDerivative(centerFit);
    Prediction guide;
    for (double value : normalizedX) {
        guide.center.push_back(evaluatePolynomial(centerFit, value));
        guide.slope.push_back(evaluatePolynomial(slopeFit, value) / xScale);
    }
    return guide;
}

Lines medianLineOffsets(const Track &track, const Vec &centers) {
    Lines offset;
    for (int k = 0; k < 5; ++k) {
        Vec lineOffsets;
        for (size_t i = 0; i < track.size(); ++i)
            lineOffsets.push_back(track[i].y[k] - centers[i]);
        offset[k] = median(lineOffsets);
    }
    return offset;
}

std::optional<double> lineInkCoverage(const cv::Mat &signal, double x, double slope, double lineY,
                                      int halfWidth, double threshold) {
    int supported = 0, sampled = 0;
    for (int offsetX = -halfWidth; offsetX <= halfWidth; ++offsetX) {
        int sampleX = cvRound(x + offsetX);
        int sampleY = cvRound(lineY + slope * offsetX);
        if (sampleX < 0 || sampleX >= signal.cols || sampleY < 1 || sampleY >= signal.rows - 1)
            continue;
        float ink = 0;
        for (int offsetY = -1; offsetY <= 1; ++offsetY)
            ink = std::max(ink, signal.at<float>(sampleY + offsetY, sampleX));
        supported += ink > threshold;
        ++sampled;
    }
    if (!sampled)
        return std::nullopt;
    return double(supported) / sampled;
}

StaffTrace remeasureStaff(const cv::Mat &signal, const Track &track, int halfWidth,
                          const std::optional<Prediction> &prediction) {
    Vec x = trackXs(track), centers = trackCenters(track), gaps;
    for (auto &observation : track)
        for (int j = 1; j < 5; ++j)
            gaps.push_back(observation.y[j] - observation.y[j - 1]);
    double spacing = median(gaps);
    Prediction guide = smoothTrackGuide(x, centers);
    Vec &predicted = guide.center, &slopes = guide.slope;
    if (prediction) {
        Vec differences;
        for (size_t i = 0; i < x.size(); ++i)
            differences.push_back(predicted[i] - prediction->center[i]);
        double typicalDifference = median(differences);
        for (double &value : differences)
            value = std::abs(value - typicalDifference);
        if (quantile(differences, .9) > spacing * .4) {
            predicted = prediction->center;
            slopes = prediction->slope;
        }
    }
    const Lines offset = medianLineOffsets(track, centers);
    StaffTrace out;
    Vec scores, inkCoverage;
    const double radius = std::max(1.5, spacing * .35);
    const bool finiteOffsets = std::all_of(offset.begin(), offset.end(),
                                           [](double value) { return std::isfinite(value); });
    const auto offsetBounds = finiteOffsets ? std::minmax_element(offset.begin(), offset.end())
                                            : std::make_pair(offset.begin(), offset.begin());
    for (size_t i = 0; i < x.size(); ++i) {
        auto profile = finiteOffsets
                           ? localInkProfile(signal, x[i], slopes[i], halfWidth,
                                             predicted[i] + *offsetBounds.first,
                                             predicted[i] + *offsetBounds.second, radius, true)
                           : orientedInkProfile(signal, x[i], slopes[i], halfWidth);
        Lines row;
        int finiteLines = 0;
        for (int k = 0; k < 5; ++k) {
            row[k] = measuredInkCenter(profile, predicted[i] + offset[k], radius);
            finiteLines += std::isfinite(row[k]);
        }
        if (finiteLines >= 3) {
            out.x.push_back(x[i]);
            out.y.push_back(row);
            for (double lineY : row) {
                if (!std::isfinite(lineY))
                    continue;
                double threshold = std::max(2., profileAt(profile, lineY) * .35);
                if (const auto coverage =
                        lineInkCoverage(signal, x[i], slopes[i], lineY, halfWidth, threshold))
                    inkCoverage.push_back(*coverage);
            }
        }
        scores.push_back(track[i].score);
    }
    if (inkCoverage.empty() || quantile(inkCoverage, .75) < .85)
        return {};
    const auto irregular = [&](const Lines &row) {
        int previous = -1;
        for (int k = 0; k < 5; ++k) {
            if (!std::isfinite(row[k]))
                continue;
            if (previous >= 0 && std::abs((row[k] - row[previous]) / (k - previous) - spacing) >
                                     std::max(2., spacing * .25))
                return true;
            previous = k;
        }
        return false;
    };
    size_t first = 0, last = out.x.size();
    while (first < last && irregular(out.y[first]))
        ++first;
    while (last > first && irregular(out.y[last - 1]))
        --last;
    if ((last - first) * 2 >= out.x.size()) {
        out.x = Vec(out.x.begin() + first, out.x.begin() + last);
        out.y = std::vector<Lines>(out.y.begin() + first, out.y.begin() + last);
    }
    out.confidence = median(scores);
    return out;
}

Vec staffCenters(const StaffTrace &staff) {
    Vec centers;
    double spacing = staff.spacing();
    for (auto &row : staff.y) {
        Vec estimates;
        for (int k = 0; k < 5; ++k)
            estimates.push_back(row[k] - (k - 2) * spacing);
        centers.push_back(median(estimates));
    }
    return centers;
}

double gapIrregularity(const StaffTrace &staff, double spacing) {
    Vec errors;
    for (auto &row : staff.y) {
        Vec gaps;
        for (int k = 1; k < 5; ++k)
            gaps.push_back(row[k] - row[k - 1]);
        double medianGap = median(gaps);
        for (double gap : gaps)
            errors.push_back(std::abs(gap - medianGap));
    }
    return quantile(errors, .75) / spacing;
}

Vec surroundingInkRatios(const std::vector<StaffTrace> &staves, const std::vector<Vec> &centers,
                         size_t index, const cv::Mat &signal, int halfWidth) {
    const auto &staff = staves[index];
    double spacing = staff.spacing();
    double centerX = mean(staff.x);
    Vec normalizedX = staff.x;
    for (double &v : normalizedX)
        v = (v - centerX) / 100;
    Vec slopeCoefficients = polynomialDerivative(robustPolynomial(normalizedX, centers[index], 3)),
        ratios;
    for (size_t n = 0; n < staff.x.size(); ++n) {
        double x = staff.x[n], center = centers[index][n];
        std::vector<bool> outsideStaff(signal.rows);
        int outsideCount = 0;
        for (int y = 0; y < signal.rows; ++y) {
            double distance = std::abs(y - center) / spacing;
            outsideStaff[y] = distance > 2.8 && distance < 5.5;
        }
        for (size_t j = 0; j < staves.size(); ++j)
            if (index != j && staves[j].x.front() <= x && x <= staves[j].x.back()) {
                double otherCenter = interpolate(staves[j].x, centers[j], x),
                       otherSpacing = staves[j].spacing();
                for (int y = 0; y < signal.rows; ++y)
                    if (std::abs(y - otherCenter) <= otherSpacing * 2.6)
                        outsideStaff[y] = false;
            }
        for (bool outside : outsideStaff)
            outsideCount += outside;
        if (outsideCount < spacing * 2)
            continue;
        const int yLo = std::max(0, int(std::floor(center - 5.5 * spacing)));
        const int yHi = std::min(signal.rows, int(std::ceil(center + 5.5 * spacing)) + 1);
        auto inkProfile = orientedInkProfile(
            signal, x, evaluatePolynomial(slopeCoefficients, normalizedX[n]) / 100, halfWidth, yLo,
            yHi);
        double outsideInk = 0, insideInk = 0;
        int insideCount = 0;
        for (int y = yLo; y < yHi; ++y) {
            double value = std::max(0., inkProfile[y]);
            if (outsideStaff[y])
                outsideInk += value;
            if (std::abs(y - center) / spacing < 2.5) {
                insideInk += value;
                ++insideCount;
            }
        }
        ratios.push_back(outsideInk / outsideCount / std::max(1., insideInk / insideCount));
    }
    return ratios;
}

std::vector<bool> validStaffEvidence(const std::vector<StaffTrace> &staves, const cv::Mat &signal,
                                     int halfWidth) {
    std::vector<bool> valid(staves.size(), true);
    if (staves.size() < 5)
        return valid;
    Vec spans, confidences, steps;
    std::vector<Vec> centers;
    for (auto &staff : staves) {
        spans.push_back(range(staff.x));
        confidences.push_back(staff.confidence);
        for (size_t i = 1; i < staff.x.size(); ++i)
            steps.push_back(staff.x[i] - staff.x[i - 1]);
        centers.push_back(staffCenters(staff));
    }
    double typicalSpan = median(spans), typicalConfidence = median(confidences),
           step = std::max(1., median(steps));
    for (size_t i = 0; i < staves.size(); ++i) {
        if (spans[i] >= typicalSpan * .7 || confidences[i] >= typicalConfidence * .4)
            continue;
        auto &staff = staves[i];
        double gapErrorRatio = gapIrregularity(staff, staff.spacing()),
               sampleCoverage = staff.x.size() / (spans[i] / step + 1);
        if (sampleCoverage < .65 || gapErrorRatio > .1) {
            valid[i] = false;
            continue;
        }
        const Vec ratios = surroundingInkRatios(staves, centers, i, signal, halfWidth);
        if (!ratios.empty() && median(ratios) > .4)
            valid[i] = false;
    }
    return valid;
}

float columnSample(const cv::Mat &signal, int x, float y) {
    if (!(y > -1 && y < signal.rows))
        return 0;
    const int top = cvFloor(y);
    const auto value = [&](int row) {
        return row >= 0 && row < signal.rows ? signal.ptr<float>(row)[x] : 0.f;
    };
    const float above = value(top);
    return std::fma(y - top, value(top + 1) - above, above);
}

bool linesLeaveCourse(const cv::Mat &signal, const std::vector<Lines> &course, int windowBegin,
                      int first, int last, int spacing) {
    const int columns = last - first, shifts = 2 * spacing - 1;
    if (columns < 3)
        return false;
    std::vector<int> run(shifts), next(shifts);
    for (int i = first; i < last; ++i) {
        const auto supports = [&](int shift) {
            if (std::abs(shift) <= 1)
                return false;
            int lines = 0, spaces = 0;
            for (int k = 0; k < 9; ++k) {
                const float y = float((course[i][k / 2] + course[i][(k + 1) / 2]) / 2 + shift);
                (k % 2 ? spaces : lines) += columnSample(signal, windowBegin + i, y) > 6;
                if (spaces > 1 || lines + (9 - k) / 2 < 4)
                    return false;
            }
            return lines >= 4;
        };
        int best = 0;
        for (int s = 0; s < shifts; ++s) {
            next[s] = supports(s - spacing + 1) +
                      std::max({run[std::max(0, s - 1)], run[s], run[std::min(shifts - 1, s + 1)]});
            best = std::max(best, next[s]);
        }
        if (best * 5 >= columns * 3)
            return true;
        if ((best + last - i - 1) * 5 < columns * 3)
            return false;
        run.swap(next);
    }
    return false;
}

std::optional<cv::Point2d> measureStaffEndpoint(const cv::Mat &signal, const StaffTrace &staff,
                                                bool left, int step,
                                                const std::vector<PageFold> &folds,
                                                std::optional<cv::Point2d> *lost = nullptr) {
    size_t begin = left ? 0 : (staff.x.size() > 8 ? staff.x.size() - 8 : 0),
           end = left ? std::min(size_t(8), staff.x.size()) : staff.x.size();
    if (end - begin < 4)
        return std::nullopt;
    Vec fitX(staff.x.begin() + begin, staff.x.begin() + end);
    double anchor = left ? staff.x.front() : staff.x.back(), xCenter = mean(fitX);
    for (double &x : fitX)
        x = (x - xCenter) / 100;
    std::array<Vec, 5> lineFits;
    for (int k = 0; k < 5; ++k) {
        Vec y;
        int finite = 0;
        for (size_t i = begin; i < end; ++i) {
            y.push_back(staff.y[i][k]);
            finite += std::isfinite(y.back());
        }
        if (finite < 3)
            return std::nullopt;
        lineFits[k] = robustPolynomial(fitX, y, 2);
    }
    int windowBegin = std::max(0, int(anchor - step * 3)),
        windowEnd = std::min(signal.cols, int(anchor + step * 3 + 1));
    const double height = evaluatePolynomial(lineFits[2], (anchor - xCenter) / 100);
    for (const auto &fold : folds) {
        const double column = -fold.offset({0., height});
        if (column <= anchor)
            windowBegin = std::max(windowBegin, int(std::ceil(column)));
        else
            windowEnd = std::min(windowEnd, int(std::floor(column)) + 1);
    }
    if (windowEnd <= windowBegin)
        return std::nullopt;
    int windowWidth = windowEnd - windowBegin;
    std::vector<Lines> expected(windowWidth);
    cv::Mat inked(1, windowWidth, CV_8U);
    std::vector<int> inkedLineCount(windowWidth);
    for (int i = 0; i < windowWidth; ++i) {
        const int x = windowBegin + i;
        for (int k = 0; k < 5; ++k) {
            const double y = evaluatePolynomial(lineFits[k], (x - xCenter) / 100);
            expected[i][k] = y;
            if (columnSample(signal, x, float(y)) > 6 ||
                columnSample(signal, x, float(y - 1)) > 6 ||
                columnSample(signal, x, float(y + 1)) > 6)
                ++inkedLineCount[i];
        }
        inked.at<unsigned char>(0, i) = inkedLineCount[i] >= 4;
    }
    const cv::Mat measured = inked.clone();
    cv::morphologyEx(inked, inked, cv::MORPH_CLOSE, cv::Mat::ones(1, 5, CV_8U));
    const int blankGap = std::max(2, 2 * int(staff.spacing() * .1));
    for (int i = 0; i < windowWidth;) {
        if (measured.at<unsigned char>(0, i)) {
            ++i;
            continue;
        }
        int j = i;
        bool blank = true;
        for (; j < windowWidth && !measured.at<unsigned char>(0, j); ++j)
            blank = blank && inkedLineCount[j] <= 1;
        if (blank && j - i >= blankGap)
            inked.colRange(i, j).setTo(0);
        i = j;
    }
    int bestRunBegin = -1, bestRunEnd = -1;
    double bestDistance = 1e100;
    for (int i = 0; i < windowWidth;) {
        if (!inked.at<unsigned char>(0, i)) {
            ++i;
            continue;
        }
        int j = i + 1;
        while (j < windowWidth && inked.at<unsigned char>(0, j))
            ++j;
        double distance =
            std::max({double(windowBegin + i) - anchor, anchor - double(windowBegin + j - 1), 0.});
        if (j - i >= 8 && distance <= step * .6 && distance < bestDistance) {
            bestRunBegin = i;
            bestRunEnd = j;
            bestDistance = distance;
        }
        i = j;
    }
    if (bestRunBegin < 0)
        return std::nullopt;
    int index = left ? bestRunBegin : bestRunEnd - 1;
    if (index == 0 || index == windowWidth - 1)
        return std::nullopt;
    const cv::Point2d endpoint(windowBegin + index, expected[index][2]);
    const int spacing = int(staff.spacing()), beyond = std::max(6, spacing),
              first = left ? std::max(0, index - beyond) : index + 1,
              last = left ? index : std::min(windowWidth, index + 1 + beyond);
    if (linesLeaveCourse(signal, expected, windowBegin, first, last, spacing)) {
        if (lost)
            *lost = endpoint;
        return std::nullopt;
    }
    return endpoint;
}

void followLines(const cv::Mat &signal, StaffTrace &staff, bool left, int step,
                 const std::vector<PageFold> &folds) {
    const int direction = left ? -1 : 1, stride = std::max(3, step / 6);
    const auto at = [&](size_t back) { return left ? back : staff.x.size() - 1 - back; };
    if (staff.x.empty())
        return;
    double x = staff.x[at(0)];
    Lines row, slope;
    for (int k = 0; k < 5; ++k) {
        std::vector<size_t> seen;
        for (size_t back = 0; back < std::min<size_t>(6, staff.x.size()) && seen.size() < 2; ++back)
            if (std::isfinite(staff.y[at(back)][k]))
                seen.push_back(at(back));
        if (seen.size() < 2)
            return;
        slope[k] =
            (staff.y[seen[0]][k] - staff.y[seen[1]][k]) / (staff.x[seen[0]] - staff.x[seen[1]]);
        row[k] = staff.y[seen[0]][k] + slope[k] * (x - staff.x[seen[0]]);
    }
    Vec xs;
    std::vector<Lines> rows;
    for (int taken = 0; taken < 4 * step; taken += stride) {
        const double next = x + direction * stride;
        if (next < 2 || next > signal.cols - 3)
            break;
        const bool folded = std::any_of(folds.begin(), folds.end(), [&](const PageFold &fold) {
            const double column = -fold.offset({0., row[2]});
            return (column - x) * (column - next) <= 0;
        });
        if (folded)
            break;
        Lines expected, measured;
        for (int k = 0; k < 5; ++k)
            expected[k] = row[k] + slope[k] * direction * stride;
        const double gap = (expected[4] - expected[0]) / 4, radius = std::max(1.5, gap * .35);
        if (!(gap > 2))
            break;
        const auto profile = localInkProfile(signal, next, mean(slope), std::max(1, stride / 2),
                                             expected[0], expected[4], radius, true);
        int found = 0;
        bool even = true;
        for (int k = 0, previous = -1; k < 5; ++k) {
            measured[k] = measuredInkCenter(profile, expected[k], radius);
            if (!std::isfinite(measured[k]))
                continue;
            if (previous >= 0)
                even = even && std::abs((measured[k] - measured[previous]) / (k - previous) -
                                        gap) <= std::max(1., gap * .25);
            previous = k;
            ++found;
        }
        if (found < 4 || !even)
            break;
        for (int k = 0; k < 5; ++k) {
            const double reached = std::isfinite(measured[k]) ? measured[k] : expected[k];
            slope[k] = (slope[k] + (reached - row[k]) / (direction * stride)) / 2;
            row[k] = reached;
        }
        x = next;
        xs.push_back(x);
        rows.push_back(measured);
    }
    if (left) {
        staff.x.insert(staff.x.begin(), xs.rbegin(), xs.rend());
        staff.y.insert(staff.y.begin(), rows.rbegin(), rows.rend());
    } else {
        staff.x.insert(staff.x.end(), xs.begin(), xs.end());
        staff.y.insert(staff.y.end(), rows.begin(), rows.end());
    }
}

bool cleanLine(const Vec &profile, double y, double gap) {
    const double ink = profileAt(profile, y) * .35;
    for (const double away : {.3, .5})
        if (profileAt(profile, y - away * gap) > ink || profileAt(profile, y + away * gap) > ink)
            return false;
    return true;
}

void traceToEnd(const cv::Mat &signal, StaffTrace &staff, bool left, int step) {
    const auto &end = left ? staff.left : staff.right;
    const int direction = left ? -1 : 1, stride = std::max(3, step / 6);
    const size_t count = std::min<size_t>(8, staff.x.size());
    if (!end || count < 4)
        return;
    const size_t begin = left ? 0 : staff.x.size() - count;
    double x = left ? staff.x.front() : staff.x.back();
    Vec fitX(staff.x.begin() + begin, staff.x.begin() + begin + count);
    for (double &value : fitX)
        value = (value - x) / 100;
    Lines row, slopes;
    for (int k = 0; k < 5; ++k) {
        Vec y;
        for (size_t i = begin; i < begin + count; ++i)
            y.push_back(staff.y[i][k]);
        if (std::count_if(y.begin(), y.end(), [](double v) { return std::isfinite(v); }) < 3)
            return;
        const Vec fit = robustPolynomial(fitX, y, 2);
        row[k] = fit[0];
        slopes[k] = fit.size() > 1 ? fit[1] / 100 : 0.;
    }
    double slope = median(Vec(slopes.begin(), slopes.end()));
    while (direction * (end->x - x) > stride + 2) {
        x += direction * stride;
        Lines expected, measured;
        for (int k = 0; k < 5; ++k)
            expected[k] = row[k] + slope * direction * stride;
        const double gap = (expected[4] - expected[0]) / 4, radius = std::max(1.5, gap * .2);
        if (!(gap > 2))
            break;
        const auto profile = localInkProfile(signal, x, slope, std::max(1, stride / 3),
                                             expected[0] - gap, expected[4] + gap, radius, true);
        Vec shifts;
        for (int k = 0; k < 5; ++k) {
            measured[k] = measuredInkCenter(profile, expected[k], radius);
            if (std::isfinite(measured[k]) && cleanLine(profile, measured[k], gap))
                shifts.push_back(measured[k] - expected[k]);
            else
                measured[k] = NaN;
        }
        row = expected;
        if (shifts.size() < 2 || range(shifts) > std::max(1., gap * .08))
            continue;
        const double shift = median(shifts);
        for (int k = 0; k < 5; ++k)
            row[k] = std::isfinite(measured[k]) ? measured[k] : expected[k] + shift;
        slope += shift / (direction * stride) / 2;
        staff.reach.x.push_back(x);
        staff.reach.y.push_back(measured);
    }
}

void checkTerminalGap(const cv::Mat &signal, StaffTrace &staff, bool left, int step,
                      const std::vector<PageFold> &folds) {
    const auto n = staff.x.size();
    if (n < 12)
        return;
    const auto index = [&](std::size_t i) { return left ? i : n - 1 - i; };
    std::size_t count = 1;
    while (count <= 4 && std::abs(staff.x[index(count)] - staff.x[index(count - 1)]) < 1.75 * step)
        ++count;
    if (count > 4)
        return;
    const double first = staff.x[index(count)], last = staff.x[index(0)];
    const double level = staff.y[index(count)][2];
    if (!std::isfinite(level) || std::abs(last - first) > 6 * step)
        return;
    for (const auto &fold : folds) {
        const double column = -fold.offset({0., level});
        if ((column - first) * (column - last) <= 0)
            return;
    }
    StaffTrace trial;
    trial.x.assign(staff.x.begin() + (left ? count : 0), staff.x.end() - (left ? 0 : count));
    trial.y.assign(staff.y.begin() + (left ? count : 0), staff.y.end() - (left ? 0 : count));
    const int stride = std::max(3, step / 6), direction = left ? -1 : 1;
    (left ? trial.left : trial.right) = cv::Point2d(last + direction * (stride + 3), level);
    traceToEnd(signal, trial, left, step);
    const auto &trace = trial.reach;
    if (trace.x.size() < 6 || std::abs(trace.x.back() - last) > stride ||
        trace.x.size() * stride < .65 * std::abs(last - first))
        return;
    const double gap = trial.spacing();
    if (gap < 4.)
        return;
    Vec shifts;
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = 0; j < trace.x.size(); ++j) {
            if (std::abs(trace.x[j] - staff.x[index(i)]) > .5 * stride)
                continue;
            for (int k = 0; k < 5; ++k) {
                const double shift = (trace.y[j][k] - staff.y[index(i)][k]) / gap;
                if (std::isfinite(shift))
                    shifts.push_back(shift);
            }
        }
    if (shifts.size() < 4 || std::abs(std::abs(median(shifts)) - 1.) > .2 || range(shifts) > .35)
        return;
    const int outer = median(shifts) > 0 ? 4 : 0;
    int support = 0;
    for (std::size_t i = 0; i < trace.x.size(); ++i)
        if (direction * (trace.x[i] - staff.x[index(count - 1)]) >= -stride &&
            std::isfinite(trace.y[i][outer]))
            ++support;
    if (support < 2)
        return;
    const int offset = outer == 4 ? 1 : -1;
    for (std::size_t i = 0; i < count; ++i) {
        auto &observed = staff.y[index(i)];
        const auto row = observed;
        for (int k = 0; k < 5; ++k) {
            const int source = k + offset;
            observed[k] = source >= 0 && source < 5 ? row[source] : NaN;
        }
    }
}
std::vector<bool> nonOverlappingStaffAliases(const Tracks &tracks) {
    std::vector<bool> keep(tracks.size(), true);
    for (size_t i = 0; i < tracks.size(); ++i) {
        for (size_t j = 0; j < tracks.size(); ++j) {
            if (i == j || tracks[j].size() <= tracks[i].size() * 1.4)
                continue;
            double left = std::max(tracks[i].front().x, tracks[j].front().x);
            double right = std::min(tracks[i].back().x, tracks[j].back().x);
            if (right - left < (tracks[i].back().x - tracks[i].front().x) * .6)
                continue;
            Vec otherX = trackXs(tracks[j]), otherY = trackCenters(tracks[j]);
            int sharedRows = 0, measuredRows = 0;
            for (const auto &row : tracks[i]) {
                if (row.x < left || row.x > right)
                    continue;
                double spacing = staffSpacing(row.y);
                double difference = std::abs(mean(row.y) - interpolate(otherX, otherY, row.x));
                ++measuredRows;
                sharedRows += difference < spacing * 3.5;
            }
            if (sharedRows > measuredRows * .8) {
                keep[i] = false;
                break;
            }
        }
    }
    return keep;
}

Tracks removeOverlappingStaffAliases(Tracks tracks) {
    const auto keep = nonOverlappingStaffAliases(tracks);
    Tracks result;
    for (size_t i = 0; i < tracks.size(); ++i)
        if (keep[i])
            result.push_back(std::move(tracks[i]));
    return result;
}

std::array<double, 5> staffRowContinuity(const StaffTrace &staff, const cv::Mat &signal) {
    std::array<double, 5> coverage{};
    const int radius = std::max(1, cvRound(staff.spacing() * .15));
    const double threshold = std::max(4., staff.confidence * .15);
    for (int line = 0; line < 5; ++line) {
        const auto [x, y] = linePoints(staff, line);
        if (x.size() < 2)
            continue;
        int supported = 0, sampled = 0;
        for (int column = std::max(0, cvRound(x.front()));
             column <= std::min(signal.cols - 1, cvRound(x.back())); column += 3) {
            const int row = cvRound(interpolate(x, y, column));
            float ink = 0;
            for (int offset = -radius; offset <= radius; ++offset)
                if (row + offset >= 0 && row + offset < signal.rows)
                    ink = std::max(ink, signal.at<float>(row + offset, column));
            supported += ink > threshold;
            ++sampled;
        }
        if (sampled)
            coverage[line] = double(supported) / sampled;
    }
    return coverage;
}

std::vector<bool> independentStaffRows(const std::vector<StaffTrace> &staves,
                                       const cv::Mat &signal) {
    std::vector<std::array<double, 5>> continuity;
    std::vector<Vec> centers;
    for (const auto &staff : staves) {
        continuity.push_back(staffRowContinuity(staff, signal));
        centers.push_back(staffCenters(staff));
    }
    std::vector<bool> keep(staves.size(), true);
    for (size_t candidate = 0; candidate < staves.size(); ++candidate) {
        const auto &staff = staves[candidate];
        int brokenRows = 0;
        for (double coverage : continuity[candidate])
            brokenRows += coverage < .85;
        if (brokenRows < 2)
            continue;
        for (size_t reference = 0; reference < staves.size(); ++reference) {
            if (candidate == reference ||
                *std::min_element(continuity[reference].begin(), continuity[reference].end()) < .86)
                continue;
            const auto &other = staves[reference];
            const double spacing = std::min(staff.spacing(), other.spacing());
            if (std::abs(staff.spacing() - other.spacing()) > spacing * .2)
                continue;
            const double left = std::max(staff.x.front(), other.x.front());
            const double right = std::min(staff.x.back(), other.x.back());
            if (right - left < std::min(range(staff.x), range(other.x)) * .6)
                continue;
            Vec separations;
            for (double x : staff.x)
                if (x >= left && x <= right)
                    separations.push_back(std::abs(interpolate(staff.x, centers[candidate], x) -
                                                   interpolate(other.x, centers[reference], x)) /
                                          spacing);
            const double separation = median(separations);
            if (!std::isfinite(separation))
                continue;
            const double sharedLineOffset = std::round(separation);
            if (sharedLineOffset < 1 || sharedLineOffset > 4 ||
                std::abs(separation - sharedLineOffset) > .25)
                continue;
            int strongerRows = 0;
            for (int line = 0; line < 5; ++line)
                strongerRows += continuity[reference][line] > continuity[candidate][line] + .12;
            if (strongerRows >= 2) {
                keep[candidate] = false;
                break;
            }
        }
    }
    return keep;
}

Vec overlapCenterDifferences(const StaffTrace &a, const StaffTrace &b, double left, double right) {
    auto aCenters = staffCenters(a), bCenters = staffCenters(b);
    Vec differences;
    for (const Vec *samples : {&a.x, &b.x})
        for (double x : *samples)
            if (x >= left && x <= right)
                differences.push_back(
                    std::abs(interpolate(a.x, aCenters, x) - interpolate(b.x, bCenters, x)));
    return differences;
}

double rowInk(const Vec &x, const Vec &y, int radius, const cv::Mat &signal) {
    Vec strongest;
    if (x.size() < 2)
        return NaN;
    for (int column = std::max(0, cvRound(x.front()));
         column <= std::min(signal.cols - 1, cvRound(x.back())); column += 3) {
        const int row = cvRound(interpolate(x, y, column));
        float ink = -std::numeric_limits<float>::infinity();
        for (int offset = -radius; offset <= radius; ++offset)
            if (row + offset >= 0 && row + offset < signal.rows)
                ink = std::max(ink, signal.at<float>(row + offset, column));
        if (std::isfinite(ink))
            strongest.push_back(ink);
    }
    return median(strongest);
}

bool ruledBeyond(const StaffTrace &staff, const cv::Mat &signal) {
    const int radius = std::max(1, cvRound(staff.spacing() * .15));
    Vec own;
    for (int line = 0; line < 5; ++line) {
        const auto [x, y] = linePoints(staff, line);
        own.push_back(rowInk(x, y, radius, signal));
    }
    Vec x, above, below;
    for (size_t sample = 0; sample < staff.x.size(); ++sample) {
        const auto &row = staff.y[sample];
        if (!std::isfinite(row[0]) || !std::isfinite(row[4]))
            continue;
        const double spacing = (row[4] - row[0]) / 4;
        x.push_back(staff.x[sample]);
        above.push_back(row[0] - spacing);
        below.push_back(row[4] + spacing);
    }
    const double ruled = median(own) * .8;
    return rowInk(x, above, radius, signal) >= ruled && rowInk(x, below, radius, signal) >= ruled;
}

std::vector<bool> separatedStaves(const std::vector<StaffTrace> &staves, std::vector<bool> keep) {
    std::vector<size_t> order(staves.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return staves[a].confidence > staves[b].confidence;
    });
    for (size_t i = 0; i < order.size(); ++i) {
        if (!keep[order[i]])
            continue;
        const auto &kept = staves[order[i]];
        for (size_t j = i + 1; j < order.size(); ++j) {
            const auto &other = staves[order[j]];
            const double spacing = std::min(kept.spacing(), other.spacing());
            const double left = std::max(kept.x.front(), other.x.front()),
                         right = std::min(kept.x.back(), other.x.back());
            if (!keep[order[j]] || std::abs(kept.spacing() - other.spacing()) > spacing * .2 ||
                right - left < std::max(range(kept.x), range(other.x)) * .6)
                continue;
            const Vec differences = overlapCenterDifferences(kept, other, left, right);
            if (differences.size() >= 4 && median(differences) < spacing * 4.5)
                keep[order[j]] = false;
        }
    }
    return keep;
}

bool continuesAcrossGap(const StaffTrace &a, const StaffTrace &b, double midpoint, double spacing,
                        const cv::Mat &signal, int halfWidth) {
    Vec estimates, slopes;
    for (const auto *staff : std::array<const StaffTrace *, 2>{&a, &b}) {
        const auto [x, y] =
            samplesNearGap(staff->x, staffCenters(*staff), staff->x.back() <= midpoint, midpoint);
        auto fit = robustPolynomial(x, y, 1);
        estimates.push_back(fit[0]);
        slopes.push_back(fit.size() > 1 ? fit[1] / 100 : 0);
    }
    if (!(std::abs(estimates[0] - estimates[1]) < spacing * .35 &&
          std::abs(slopes[0] - slopes[1]) < .12))
        return false;
    const double center = (estimates[0] + estimates[1]) / 2;
    Lines expected;
    for (int line = -2; line <= 2; ++line)
        expected[line + 2] = center + line * spacing;
    const double slope = (slopes[0] + slopes[1]) / 2;
    return inkedLines(signal, midpoint, slope, halfWidth, expected, spacing) >= 4;
}

void absorbStaff(StaffTrace &target, const StaffTrace &source) {
    std::map<double, Lines> rows;
    for (size_t index = 0; index < target.x.size(); ++index)
        rows.emplace(target.x[index], target.y[index]);
    for (size_t index = 0; index < source.x.size(); ++index) {
        auto [entry, inserted] = rows.emplace(source.x[index], source.y[index]);
        if (!inserted && source.confidence > target.confidence)
            entry->second = source.y[index];
    }
    target.x.clear();
    target.y.clear();
    for (const auto &[x, lines] : rows) {
        target.x.push_back(x);
        target.y.push_back(lines);
    }
    target.confidence = std::max(target.confidence, source.confidence);
}

void mergeRemeasuredFragments(std::vector<StaffTrace> &staves, Tracks &tracks,
                              const cv::Mat &signal, int halfWidth) {
    for (bool merged = true; merged;) {
        merged = false;
        for (size_t first = 0; first < staves.size(); ++first) {
            for (size_t second = first + 1; second < staves.size();) {
                auto &a = staves[first];
                const auto &b = staves[second];
                double left = std::max(a.x.front(), b.x.front());
                double right = std::min(a.x.back(), b.x.back());
                double spacing = std::min(a.spacing(), b.spacing());
                const bool similarSpacing = std::abs(a.spacing() - b.spacing()) < spacing * .15;
                Vec differences;
                if (right > left && similarSpacing)
                    differences = overlapCenterDifferences(a, b, left, right);
                const bool continuousGap =
                    left >= right && left - right <= halfWidth * 4 && similarSpacing &&
                    continuesAcrossGap(a, b, (left + right) / 2, spacing, signal, halfWidth);
                if (!continuousGap &&
                    (differences.size() < 4 || median(differences) > spacing * .35 ||
                     quantile(differences, .75) > spacing * .6)) {
                    ++second;
                    continue;
                }
                absorbStaff(a, b);
                tracks[first].insert(tracks[first].end(), tracks[second].begin(),
                                     tracks[second].end());
                std::sort(
                    tracks[first].begin(), tracks[first].end(),
                    [](const Observation &lhs, const Observation &rhs) { return lhs.x < rhs.x; });
                staves.erase(staves.begin() + second);
                tracks.erase(tracks.begin() + second);
                merged = true;
            }
        }
    }
}

Tracks trimFacingLeafExtensions(Tracks tracks, const cv::Mat &signal, int halfWidth, int step) {
    if (tracks.size() < 5)
        return tracks;
    Vec leftEdges, rightEdges;
    for (const auto &track : tracks) {
        leftEdges.push_back(track.front().x);
        rightEdges.push_back(track.back().x);
    }
    double leftBoundary = median(leftEdges), rightBoundary = median(rightEdges);
    double familyWidth = rightBoundary - leftBoundary;
    for (auto &track : tracks) {
        size_t begin = 0, end = track.size();
        for (size_t index = 1; index < track.size(); ++index) {
            const auto &a = track[index - 1];
            const auto &b = track[index];
            if (b.x - a.x < step * 1.8 || std::abs(a.slope - b.slope) <= .18)
                continue;
            double midpoint = (a.x + b.x) / 2;
            bool leftExtension = std::abs(midpoint - leftBoundary) <= step * 2 &&
                                 leftBoundary - track.front().x > step * 2 &&
                                 leftBoundary - track.front().x < familyWidth * .45;
            bool rightExtension = std::abs(midpoint - rightBoundary) <= step * 2 &&
                                  track.back().x - rightBoundary > step * 2 &&
                                  track.back().x - rightBoundary < familyWidth * .45;
            if (!leftExtension && !rightExtension)
                continue;
            Lines expected;
            for (int line = 0; line < 5; ++line)
                expected[line] = (a.y[line] + b.y[line]) / 2;
            if (inkedLines(signal, midpoint, (a.slope + b.slope) / 2, halfWidth, expected,
                           staffSpacing(expected)) > 2)
                continue;
            if (leftExtension)
                begin = index;
            if (rightExtension && end == track.size())
                end = index;
        }
        if (end > begin && end - begin >= 8)
            track = Track(track.begin() + begin, track.begin() + end);
    }
    return tracks;
}

std::vector<StaffTrace> measureFamily(Tracks tracks, const cv::Mat &signal, int halfWidth, int step,
                                      const std::vector<PageFold> &folds) {
    tracks = trimFacingLeafExtensions(std::move(tracks), signal, halfWidth, step);
    tracks = removeOverlappingStaffAliases(
        reliableFragments(mergeFragments(std::move(tracks), std::min(signal.rows, signal.cols))));
    sortByHeight(tracks);
    auto predictions = jointPredictions(tracks);
    std::vector<StaffTrace> staves;
    Tracks retained;
    for (size_t i = 0; i < tracks.size(); ++i) {
        auto staff = remeasureStaff(signal, tracks[i], halfWidth, predictions[i]);
        if (staff.x.size() >= 8) {
            staves.push_back(std::move(staff));
            retained.push_back(std::move(tracks[i]));
        }
    }
    mergeRemeasuredFragments(staves, retained, signal, halfWidth);
    auto valid = validStaffEvidence(staves, signal, halfWidth);
    Tracks measuredTracks;
    for (const auto &staff : staves) {
        Track track;
        for (size_t index = 0; index < staff.x.size(); ++index)
            track.push_back({staff.x[index], staff.y[index], staff.confidence, 0});
        measuredTracks.push_back(std::move(track));
    }
    auto distinct = nonOverlappingStaffAliases(measuredTracks);
    const auto independent = independentStaffRows(staves, signal);
    std::vector<bool> kept(staves.size());
    for (size_t i = 0; i < staves.size(); ++i)
        kept[i] = valid[i] && distinct[i] && independent[i] && !ruledBeyond(staves[i], signal);
    kept = separatedStaves(staves, std::move(kept));
    std::vector<StaffTrace> out;
    for (size_t i = 0; i < staves.size(); ++i)
        if (kept[i]) {
            auto &staff = staves[i];
            auto &track = retained[i];
            for (const bool left : {true, false}) {
                checkTerminalGap(signal, staff, left, step, folds);
                const double untraced =
                    left ? staff.x.front() - track.front().x : track.back().x - staff.x.back();
                if (untraced > step)
                    continue;
                std::optional<cv::Point2d> lost;
                auto &end = left ? staff.left : staff.right;
                end = measureStaffEndpoint(signal, staff, left, step, folds, &lost);
                if (lost) {
                    const auto traced = staff.x.size();
                    followLines(signal, staff, left, step, folds);
                    (left ? staff.lost_left : staff.lost_right) =
                        StaffTrace::Lost{*lost, staff.x.size() - traced};
                    end = measureStaffEndpoint(signal, staff, left, step, folds);
                }
                traceToEnd(signal, staff, left, step);
            }
            out.push_back(std::move(staff));
        }
    if (out.size() >= 4)
        for (const auto i : {std::size_t{0}, out.size() - 1})
            for (bool left : {true, false}) {
                auto &staff = out[i];
                if (left ? staff.left : staff.right)
                    continue;
                Vec ends;
                for (std::size_t k = 1; k <= 3; ++k) {
                    const auto &next = out[i ? i - k : k];
                    if (const auto &end = left ? next.left : next.right)
                        ends.push_back(end->x);
                }
                if (ends.size() < 2 || range(ends) > 1.5 * step)
                    continue;
                const double limit = median(ends), x = left ? staff.x.front() : staff.x.back();
                const double reach = (limit - x) * (left ? -1 : 1);
                if (reach < step || reach > 5 * step)
                    continue;
                const auto &row = left ? staff.y.front() : staff.y.back();
                if (!std::isfinite(row[2]) ||
                    std::any_of(folds.begin(), folds.end(), [&](const PageFold &fold) {
                        const double column = -fold.offset({0., row[2]});
                        return (column - x) * (column - limit) <= 0;
                    }))
                    continue;
                auto trial = staff;
                (left ? trial.left : trial.right) = cv::Point2d(limit, row[2]);
                const auto n = trial.reach.x.size();
                traceToEnd(signal, trial, left, step);
                if (trial.reach.x.size() >= n + 5 &&
                    std::abs(trial.reach.x.back() - x) >= .65 * reach)
                    staff.reach = std::move(trial.reach);
            }
    return out;
}

bool separateSheets(const cv::Mat &source, const StaffTrace &outer, const StaffTrace &inner,
                    bool top) {
    const double width = range(inner.x);
    if (width < .45 * source.cols || range(outer.x) > .75 * width)
        return false;
    const double a = median(staffCenters(outer)), b = median(staffCenters(inner));
    if (!std::isfinite(a + b) ||
        (top ? a : source.rows - a) > std::min(.04 * source.rows, 6 * outer.spacing()) ||
        std::abs(b - a) < std::max(.12 * source.rows, 22 * inner.spacing()))
        return false;
    const int y0 = cvRound(std::min(a, b)), y1 = cvRound(std::max(a, b));
    if (y0 < 0 || y1 > source.rows || y1 - y0 < 96)
        return false;
    cv::Mat gap;
    const cv::Range columns(cvRound(inner.x.front()), cvRound(inner.x.back()));
    cv::resize(source(cv::Range(y0, y1), columns), gap, {16, 96}, 0, 0, cv::INTER_AREA);
    std::array<int, 96> votes{};
    for (int x = 0; x < gap.cols; ++x) {
        Vec strip(gap.rows);
        for (int y = 0; y < gap.rows; ++y)
            strip[y] = gap.at<float>(y, x);
        const double paper = std::min(quantile(Vec(strip.begin() + 8, strip.begin() + 22), .65),
                                      quantile(Vec(strip.end() - 22, strip.end() - 8), .65));
        int start = 10;
        for (int y = start; y < gap.rows - 10; ++y) {
            if (strip[y] > paper - 18) {
                start = y + 1;
                continue;
            }
            if (y - start < 15 || strip[y + 1] <= paper - 18)
                continue;
            const auto first = strip.begin() + start, last = strip.begin() + y + 1;
            const double near = *std::min_element(first, first + 4);
            const double far = *std::min_element(last - 4, last);
            const Vec middle(first + 4, last - 4);
            if (first[-2] - near < 18 || last[1] - far < 18 ||
                median(middle) - std::min(near, far) < 15 ||
                quantile(middle, .9) - quantile(middle, .1) > 18)
                continue;
            for (int row = start + 4; row <= y - 4; ++row)
                if (++votes[row] >= 10)
                    return true;
        }
    }
    return false;
}

void discardOtherSheet(std::vector<StaffTrace> &staves, const cv::Mat &source) {
    if (staves.size() >= 6 && separateSheets(source, staves.front(), staves[1], true))
        staves.erase(staves.begin());
    if (staves.size() >= 6 &&
        separateSheets(source, staves.back(), staves[staves.size() - 2], false))
        staves.pop_back();
}

bool substantialPair(const std::vector<std::vector<StaffTrace>> &pages) {
    if (pages.size() != 2)
        return false;
    Vec widths, heights;
    for (auto &staves : pages) {
        Vec staffHeights, spans;
        for (auto &staff : staves) {
            Vec allLines;
            for (auto &row : staff.y)
                allLines.insert(allLines.end(), row.begin(), row.end());
            staffHeights.push_back(median(allLines));
            spans.push_back(range(staff.x));
        }
        double height = range(staffHeights), width = median(spans);
        if (height <= 0 || width <= 0)
            return false;
        widths.push_back(width);
        heights.push_back(height);
        int minimum = std::max(3, int(std::ceil(staves.size() * .35)));
        for (bool left : {true, false}) {
            Vec ends;
            for (auto &staff : staves) {
                auto &point = left ? staff.left : staff.right;
                if (point)
                    ends.push_back(point->y);
            }
            if (int(ends.size()) < minimum || range(ends) < height * .45)
                return false;
        }
    }
    return std::min(widths[0], widths[1]) >= std::max(widths[0], widths[1]) * .5 &&
           std::min(heights[0], heights[1]) >= std::max(heights[0], heights[1]) * .5;
}

bool lightRulings(const cv::Mat &gray) {
    if (gray.depth() != CV_8U || gray.rows < 100 || gray.cols < 100)
        return false;
    const int step = std::max(1, std::min(gray.cols, gray.rows) / 80);
    Vec values;
    for (int y = gray.rows / 6; y < gray.rows - gray.rows / 6; y += step) {
        const auto *row = gray.ptr<unsigned char>(y);
        for (int x = gray.cols / 6; x < gray.cols - gray.cols / 6; x += step)
            values.push_back(row[x]);
    }
    const double paper = quantile(values, .65);
    if (paper >= 110.)
        return false;
    const double bright = quantile(values, .97) - paper;
    return bright > 60. && bright > 1.75 * (paper - quantile(values, .10));
}

bool commonRulings(const Tracks &a, const Tracks &b, const cv::Mat &gray) {
    if (a.size() < 3 || b.size() < 3)
        return false;
    auto span = [](const Tracks &tracks) {
        double first = tracks.front().front().x, last = tracks.front().back().x;
        for (const auto &track : tracks) {
            first = std::min(first, double(track.front().x));
            last = std::max(last, double(track.back().x));
        }
        return std::pair{first, last};
    };
    const auto [a0, a1] = span(a);
    const auto [b0, b1] = span(b);
    if (std::min(a1, b1) - std::max(a0, b0) < .12 * gray.cols)
        return false;
    Vec joins, heights;
    const int shortSide = std::min(gray.cols, gray.rows);
    for (const auto &first : a) {
        for (const auto &second : b) {
            const auto &left = first.front().x < second.front().x ? first : second;
            const auto &right = first.front().x < second.front().x ? second : first;
            const double spacing = staffSpacing(left.back().y);
            if (left.back().x >= right.back().x || left.front().x >= right.front().x ||
                std::abs(left.back().x - right.front().x) > .14 * shortSide ||
                std::abs(mean(left.back().y) - mean(right.front().y)) > 3. * spacing ||
                std::abs(staffSpacing(right.front().y) - spacing) > .2 * spacing)
                continue;
            const auto error = fragmentJoinError(left, right, shortSide);
            if (error && *error < 1.6 * spacing) {
                joins.push_back(.5 * (left.back().x + right.front().x));
                heights.push_back(mean(left.back().y));
                break;
            }
        }
    }
    if (joins.size() < 2 || range(heights) <= .15 * gray.rows)
        return false;
    if (joins.size() == 2) {
        if (std::min(a.size(), b.size()) > 8 || range(joins) < .08 * gray.cols ||
            !staff_signal::stavesCrossColumn(gray, cvRound(joins.front())) ||
            !staff_signal::stavesCrossColumn(gray, cvRound(joins.back())))
            return false;
    } else if (3 * joins.size() < std::min(a.size(), b.size()))
        return false;
    return staff_signal::stavesCrossColumn(gray, cvRound(median(joins)));
}

bool spansBoth(const std::vector<StaffTrace> &staves, const Tracks &a, const Tracks &b) {
    const auto middle = [](const Tracks &tracks) {
        Vec x;
        for (const auto &track : tracks)
            x.push_back(.5 * (track.front().x + track.back().x));
        return median(x);
    };
    const double first = middle(a), second = middle(b);
    const double low = std::min(first, second), high = std::max(first, second);
    return std::any_of(staves.begin(), staves.end(), [&](const StaffTrace &staff) {
        return staff.x.front() < low && staff.x.back() > high;
    });
}

struct StaffScan {
    int halfWidth, columnStep;
    cv::Mat signal;
    Tracks tracks;
};

StaffScan scanStaves(const cv::Mat &source, double resolutionScale) {
    const int halfWidth = std::max(7, int(std::nearbyint(15 * resolutionScale))),
              columnStep = std::max(12, int(std::nearbyint(25 * resolutionScale)));
    cv::Mat signal = staff_signal::gaussianBlur(source, {0, 0}, std::max(3., 6 * resolutionScale),
                                                std::max(1.5, 3 * resolutionScale));
    signal -= source;
    Vec spacings = arange(std::max(2.5, 4 * resolutionScale), std::max(10., 36.1 * resolutionScale),
                          std::max(.25, .5 * resolutionScale));
    std::vector<int> sampleColumns;
    for (int x = halfWidth + 5; x < source.cols - halfWidth - 5; x += columnStep)
        sampleColumns.push_back(x);
    std::vector<int> coarseSampleColumns;
    for (size_t i = 0; i < sampleColumns.size(); i += coarseStride)
        coarseSampleColumns.push_back(sampleColumns[i]);
    auto coarse = scanColumns(signal, coarseSampleColumns, halfWidth, spacings);
    const auto selected = spacingBand(coarse, spacings, signal, halfWidth);
    if (selected != spacings)
        coarse.clear();
    const Columns columns = scanColumns(signal, sampleColumns, halfWidth, selected, coarse);
    return {halfWidth, columnStep, std::move(signal),
            assembleTracks(columns, columnStep, std::min(source.rows, source.cols))};
}

bool continuousRuling(const cv::Mat &signal, const Track &track, int center) {
    const int half = center / 2;
    const int allowance = std::max(3, center / 14);
    Vec strength;
    auto right = track.begin();
    for (int x = center - half; x <= center + half; ++x) {
        while (right != track.end() && right->x < x)
            ++right;
        if (right == track.begin() || right == track.end())
            return false;
        const auto &left = *std::prev(right);
        const double t = (x - left.x) / (right->x - left.x);
        const int radius = std::max(1, cvRound(.2 * staffSpacing(left.y)));
        float strongest = 0.f, second = 0.f;
        for (std::size_t i = 0; i < left.y.size(); ++i) {
            const int row = cvRound(left.y[i] + t * (right->y[i] - left.y[i]));
            float peak = 0.f;
            for (int y = std::max(0, row - radius); y <= std::min(signal.rows - 1, row + radius);
                 ++y)
                peak = std::max(peak, signal.at<float>(y, x));
            second = std::max(second, std::min(strongest, peak));
            strongest = std::max(strongest, peak);
        }
        strength.push_back(second);
    }
    const double least = std::max(8., .3 * median(strength));
    int gap = 0;
    for (const double value : strength) {
        gap = value > least ? 0 : gap + 1;
        if (gap > allowance)
            return false;
    }
    return true;
}
} // namespace

bool staff_signal::stavesCrossColumn(const cv::Mat &gray, int column) {
    const int radius = std::min({column, gray.cols - column, std::max(90, gray.cols / 10)});
    if (radius < 65)
        return false;
    cv::Mat source;
    gray.colRange(column - radius, column + radius).convertTo(source, CV_32F);
    const auto scan = scanStaves(source, std::max(gray.cols, gray.rows) / 3000.);
    Vec centers;
    for (const auto &track : scan.tracks) {
        if (track.front().x > .35 * radius || track.back().x < 1.65 * radius)
            continue;
        if (continuousRuling(scan.signal, track, radius))
            centers.push_back(mean(track[track.size() / 2].y));
    }
    return centers.size() >= 3 && range(centers) >= .15 * gray.rows;
}

std::vector<std::vector<StaffTrace>> detectMusicPages(const cv::Mat &gray,
                                                      std::optional<int> page_count,
                                                      const std::vector<PageFold> &folds) {
    if (page_count && *page_count != 1 && *page_count != 2)
        throw std::invalid_argument("page_count must be 1, 2 or automatic");
    if (gray.empty() || gray.channels() != 1)
        throw std::invalid_argument("staff detection requires a grayscale image");
    cv::Mat source;
    if (lightRulings(gray))
        gray.convertTo(source, CV_32F, -1., 255.);
    else
        gray.convertTo(source, CV_32F);
    auto [halfWidth, columnStep, signal, tracks] =
        scanStaves(source, std::max(source.rows, source.cols) / 3000.);
    const bool onePage = page_count == 1;
    auto families = musicFamilies(tracks, signal, halfWidth, onePage, folds);
    if (!page_count && families.size() >= 2 &&
        std::none_of(families.begin() + 2, families.end(),
                     [](const Tracks &f) { return f.size() >= 3; }) &&
        commonRulings(families[0], families[1], gray)) {
        const auto joined = measureFamily(tracks, signal, halfWidth, columnStep, folds);
        if (spansBoth(joined, families[0], families[1])) {
            families.resize(1);
            families.front() = std::move(tracks);
        }
    }
    std::vector<std::vector<StaffTrace>> pages;
    int mostDetected = 0;
    for (auto &family : families) {
        auto staves = measureFamily(std::move(family), signal, halfWidth, columnStep, folds);
        mostDetected = std::max(mostDetected, int(staves.size()));
        if (staves.size() >= 3) {
            pages.push_back(std::move(staves));
            if (pages.size() == size_t(onePage ? 1 : 2))
                break;
        }
    }
    if (pages.empty())
        throw NoMusicDetected(mostDetected);
    if (page_count == 2 && pages.size() < 2)
        throw SecondMusicPageNotDetected(mostDetected, std::move(pages.front()));
    if (pages.size() == 1)
        discardOtherSheet(pages.front(), source);
    if (!page_count && !substantialPair(pages))
        pages.resize(1);
    std::sort(pages.begin(), pages.end(), [](auto &a, auto &b) {
        Vec aCenters, bCenters;
        for (auto &staff : a)
            aCenters.push_back(median(staff.x));
        for (auto &staff : b)
            bCenters.push_back(median(staff.x));
        return median(aCenters) < median(bCenters);
    });
    return pages;
}

std::vector<StaffTrace> detectStaves(const cv::Mat &gray, const std::vector<PageFold> &folds) {
    return detectMusicPages(gray, 1, folds).front();
}

namespace {
int crossedStaves(const std::vector<StaffTrace> &staves, const std::vector<Vec> &centers, double x,
                  double spacing, int top, int bottom) {
    int crossed = 0;
    for (size_t i = 0; i < staves.size(); ++i) {
        const auto &staff = staves[i];
        if (x < staff.x.front() - spacing * 6 || x > staff.x.back() + spacing * 6)
            continue;
        double y = interpolate(staff.x, centers[i], x);
        crossed += y >= top && y <= bottom;
    }
    return crossed;
}

struct Ridge {
    Vec y, x;
};

Ridge componentRidge(const cv::Mat &labels, int id, const cv::Rect &box, int x0, int y0) {
    Ridge ridge;
    for (int y = box.y; y < box.y + box.height; ++y) {
        Vec rowXs;
        for (int x = box.x; x < box.x + box.width; ++x)
            if (labels.at<int>(y, x) == id)
                rowXs.push_back(x + x0);
        if (!rowXs.empty()) {
            ridge.y.push_back(y + y0);
            ridge.x.push_back(rowXs.back() - 2.);
        }
    }
    return ridge;
}

Vec runningMedian(const Vec &values, int half) {
    Vec result = values;
    for (size_t i = 0; i < result.size(); ++i) {
        Vec nearby;
        for (size_t j = i > size_t(half) ? i - half : 0; j < std::min(result.size(), i + half + 1);
             ++j)
            nearby.push_back(values[j]);
        result[i] = median(nearby);
    }
    return result;
}

struct RuleSamples {
    std::vector<cv::Point2d> points;
    Vec strengths;
    int attempts = 0;
};

RuleSamples sampleRuleInk(const cv::Mat &signal, const Vec &ridgeY, const Vec &guide, int half,
                          int sampleStep) {
    RuleSamples samples;
    const int width = 2 * half + 1;
    Vec profile(signal.cols, 0.);
    std::vector<int> rowIndices(width);
    for (int y = int(ridgeY.front()); y <= int(ridgeY.back()); y += sampleStep) {
        const double expected = interpolate(ridgeY, guide, y);
        const int begin =
            static_cast<int>(std::clamp(std::floor(expected - 2.5) - 3., 0., double(signal.cols)));
        const int end =
            static_cast<int>(std::clamp(std::ceil(expected + 2.5) + 4., 0., double(signal.cols)));
        for (int j = 0; j < width; ++j)
            rowIndices[j] = cv::borderInterpolate(y + j - half, signal.rows, cv::BORDER_REFLECT);
        for (int x = begin; x < end; ++x) {
            float sum = 0;
            for (int r : rowIndices)
                sum += signal.ptr<float>(r)[x];
            profile[x] = float(sum / width);
        }
        double observed = measuredInkPeak(profile, expected, 2.5);
        ++samples.attempts;
        if (!std::isfinite(observed))
            continue;
        samples.points.emplace_back(observed, y);
        samples.strengths.push_back(profileAt(profile, observed));
    }
    return samples;
}

void discardDiscontinuousSamples(RuleSamples &samples, double spacing) {
    const auto &points = samples.points;
    std::vector<cv::Point2d> continuous;
    Vec continuousStrengths;
    for (size_t i = 0; i < points.size(); ++i) {
        size_t begin = i > 5 ? i - 5 : 0;
        size_t end = std::min(points.size(), i + 6);
        Vec slopes;
        for (size_t a = begin; a < end; ++a) {
            if (a == i)
                continue;
            for (size_t b = a + 1; b < end; ++b) {
                if (b == i)
                    continue;
                slopes.push_back((points[b].x - points[a].x) / (points[b].y - points[a].y));
            }
        }
        if (slopes.empty())
            continue;
        double slope = median(slopes);
        Vec predictions;
        for (size_t j = begin; j < end; ++j)
            if (j != i)
                predictions.push_back(points[j].x + slope * (points[i].y - points[j].y));
        if (std::abs(points[i].x - median(predictions)) > std::max(1.5, spacing * .16))
            continue;
        continuous.push_back(points[i]);
        continuousStrengths.push_back(samples.strengths[i]);
    }
    samples.points = std::move(continuous);
    samples.strengths = std::move(continuousStrengths);
}

bool separatedFromStaves(const cv::Mat &source, const RuleSamples &rule,
                         const std::vector<StaffTrace> &staves, double spacing) {
    const auto &points = rule.points;
    const auto interval = [&](const cv::Point2d &p) {
        return p.y >= points.front().y - .5 * spacing && p.y <= points.back().y + .5 * spacing;
    };
    const auto column = [&](double y) {
        auto next = std::lower_bound(points.begin(), points.end(), y,
                                     [](const auto &p, double value) { return p.y < value; });
        if (next == points.begin())
            return points.front().x;
        if (next == points.end())
            return points.back().x;
        const auto &a = next[-1], &b = *next;
        return a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y);
    };
    const auto section = [&](double x, double y) {
        Vec values;
        const int a = std::max(0, cvRound(x - .13 * spacing));
        const int b = std::min(source.cols - 1, cvRound(x + .13 * spacing));
        if (b < a)
            return values;
        for (int j = std::max(0, cvRound(y - 3 * spacing));
             j <= std::min(source.rows - 1, cvRound(y + 3 * spacing)); ++j) {
            const auto *row = source.ptr<float>(j);
            values.push_back(std::accumulate(row + a, row + b + 1, 0.) / (b - a + 1));
        }
        return values;
    };
    for (const int side : {-1, 1}) {
        Vec paper, contrast;
        for (const auto &staff : staves) {
            const auto &end = side > 0 ? staff.right : staff.left;
            if (!end || !interval(*end))
                continue;
            const double x = column(end->y);
            if (side * (x - end->x) < spacing) {
                contrast.clear();
                break;
            }
            const auto gap = section(x - side * .45 * spacing, end->y);
            const auto ink = section(end->x - side * .7 * spacing, end->y);
            const double weight = quantile(ink, .75) - quantile(ink, .08);
            const double white = median(gap);
            if (!(weight > 18. && white - quantile(gap, .08) < .28 * weight)) {
                contrast.clear();
                break;
            }
            contrast.push_back(weight);
            paper.push_back(white);
        }
        if (contrast.size() < 2)
            continue;
        Vec samples;
        for (const auto &p : points)
            samples.push_back(source.at<float>(std::clamp(cvRound(p.y), 0, source.rows - 1),
                                               std::clamp(cvRound(p.x), 0, source.cols - 1)));
        if (median(paper) - median(samples) < .72 * median(contrast))
            return true;
    }
    return false;
}

std::vector<VerticalRule> independentRules(std::vector<VerticalRule> rules, double spacing) {
    const auto length = [](const VerticalRule &rule) {
        return rule.points.back().y - rule.points.front().y;
    };
    const auto medianX = [](const VerticalRule &rule) {
        Vec x;
        for (auto point : rule.points)
            x.push_back(point.x);
        return median(x);
    };
    std::sort(rules.begin(), rules.end(), [&](const auto &a, const auto &b) {
        return a.confidence * length(a) > b.confidence * length(b);
    });
    std::vector<VerticalRule> independent;
    for (auto &rule : rules) {
        double middle = medianX(rule);
        bool duplicate = false;
        for (auto &other : independent) {
            double overlap = std::min(rule.points.back().y, other.points.back().y) -
                             std::max(rule.points.front().y, other.points.front().y);
            double otherMiddle = medianX(other);
            if (std::abs(middle - otherMiddle) < spacing * 1.5 && overlap > 0) {
                double shorter = std::min(length(rule), length(other));
                if (rule.kind != other.kind ? rule.kind == "barline"
                                            : middle > otherMiddle && overlap > shorter * .8)
                    other = rule;
                duplicate = true;
                break;
            }
        }
        if (!duplicate)
            independent.push_back(std::move(rule));
    }
    return independent;
}
} // namespace

std::vector<VerticalRule> detectVerticalRules(const cv::Mat &gray,
                                              const std::vector<StaffTrace> &staves) {
    if (staves.size() < 2 || gray.empty() || gray.channels() != 1)
        return {};
    Vec spacings;
    std::vector<Vec> centers;
    double left = gray.cols, right = 0, top = gray.rows, bottom = 0;
    for (const auto &staff : staves) {
        spacings.push_back(staff.spacing());
        for (const auto &row : staff.y)
            for (double y : row) {
                if (!std::isfinite(y))
                    continue;
                top = std::min(top, y);
                bottom = std::max(bottom, y);
            }
        centers.push_back(staffCenters(staff));
        left = std::min(left, staff.left ? staff.left->x : staff.x.front());
        right = std::max(right, staff.right ? staff.right->x : staff.x.back());
    }
    const double spacing = median(spacings);
    if (!std::isfinite(spacing) || spacing <= 0)
        return {};
    const int x0 = std::max(0, int(std::floor(left - spacing * .35)));
    const int x1 = std::min(gray.cols, int(std::ceil(right + spacing * .35)) + 1);
    const int y0 = std::max(0, int(std::floor(top)));
    const int y1 = std::min(gray.rows, int(std::ceil(bottom)) + 1);
    if (x1 <= x0 || y1 <= y0)
        return {};

    cv::Mat source, signal, binary;
    gray.convertTo(source, CV_32F);
    signal = staff_signal::gaussianBlur(source, {0, 0}, std::max(1.5, spacing * .22),
                                        std::max(3., spacing * .45));
    signal -= source;
    cv::compare(signal(cv::Rect(x0, y0, x1 - x0, y1 - y0)), 6, binary, cv::CMP_GT);
    detail::dilate(binary, binary, cv::Mat::ones(1, 3, CV_8U));
    detail::morphologyEx(binary, binary, cv::MORPH_OPEN,
                         cv::Mat::ones(std::max(9, int(std::round(spacing * 1.8))), 1, CV_8U));
    detail::morphologyEx(binary, binary, cv::MORPH_CLOSE,
                         cv::Mat::ones(std::max(5, int(std::round(spacing * 2))), 1, CV_8U));
    cv::Mat labels, stats, centroids;
    int components = detail::connectedComponentsWithStats(binary, labels, stats, centroids, 8);
    const int sampleStep = std::max(4, int(std::round(spacing * .5)));
    const int half = std::max(3, int(std::round(spacing * .4)));
    std::vector<VerticalRule> result;
    for (int id = 1; id < components; ++id) {
        const cv::Rect box = detail::componentBox(stats, id);
        if (box.height < spacing * 8 || box.width > std::max(spacing * 3, box.height * .12))
            continue;
        double candidateX = x0 + centroids.at<double>(id, 0);
        if (crossedStaves(staves, centers, candidateX, spacing, y0 + box.y,
                          y0 + box.y + box.height - 1) < 2)
            continue;
        const Ridge ridge = componentRidge(labels, id, box, x0, y0);
        const Vec guide = runningMedian(ridge.x, half);
        RuleSamples samples = sampleRuleInk(signal, ridge.y, guide, half, sampleStep);
        discardDiscontinuousSamples(samples, spacing);
        if (samples.points.size() < 12 || samples.points.size() < samples.attempts * .65)
            continue;
        if (samples.points.back().y - samples.points.front().y < spacing * 8)
            continue;
        VerticalRule rule;
        if (separatedFromStaves(source, samples, staves, spacing))
            rule.kind = "binding";
        rule.points = std::move(samples.points);
        rule.confidence = median(samples.strengths) * rule.points.size() / samples.attempts;
        result.push_back(std::move(rule));
    }
    return independentRules(std::move(result), spacing);
}
} // namespace dewarper
