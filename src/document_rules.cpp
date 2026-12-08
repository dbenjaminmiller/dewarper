#include "dewarper/document_rules.hpp"
#include "statistics.hpp"
#include "document_analysis.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

namespace dewarper {
namespace {
using Points = std::vector<cv::Point2d>;
struct InkRun {
    double center = 0.;
    double width = 0.;
};
struct Trace {
    Points points;
    std::vector<double> widths;
    int attempted = 0;
    bool reaches_steep_curve = false;
};

std::optional<InkRun> narrowInkRun(const cv::Mat &contrast, const cv::Mat &interior, int x,
                                   double prediction, int minimum_contrast) {
    if (x < 2 || x >= contrast.cols - 2 || prediction < 5 || prediction >= contrast.rows - 5)
        return std::nullopt;
    const int predicted_row = cvRound(prediction);
    const int first = std::max(1, predicted_row - 5),
              last = std::min(contrast.rows - 2, predicted_row + 5);
    std::optional<InkRun> best;
    double best_score = -1e30;
    for (int y = first; y <= last; ++y) {
        if (contrast.at<unsigned char>(y, x) < minimum_contrast ||
            interior.at<unsigned char>(y, x) == 0)
            continue;
        int top = y, bottom = y;
        while (top > 0 && contrast.at<unsigned char>(top - 1, x) >= minimum_contrast)
            --top;
        while (bottom + 1 < contrast.rows &&
               contrast.at<unsigned char>(bottom + 1, x) >= minimum_contrast)
            ++bottom;
        y = bottom;
        const int width = bottom - top + 1;
        if (width > 7)
            continue;
        double mass = 0., moment = 0., maximum = 0.;
        for (int row = top; row <= bottom; ++row) {
            const double value = contrast.at<unsigned char>(row, x);
            mass += value;
            moment += row * value;
            maximum = std::max(maximum, value);
        }
        const double position = moment / mass;
        const double distance = std::abs(position - prediction);
        if (distance > 4.5 || maximum < minimum_contrast * 1.4)
            continue;
        const double score = std::min(maximum, 80.) - distance * 22.;
        if (score > best_score) {
            best_score = score;
            best = InkRun{position, static_cast<double>(width)};
        }
    }
    return best;
}
Trace followRule(const cv::Mat &contrast, const cv::Mat &interior, cv::Point2d seed,
                 double initial_slope, int direction, int minimum_contrast) {
    Trace trace;
    double previous_y = seed.y, slope = initial_slope;
    int consecutive_misses = 0;
    for (int x = cvRound(seed.x), step = 0; x > 2 && x < contrast.cols - 3;
         x += direction * 2, ++step) {
        const double prediction = step == 0 ? seed.y : previous_y + direction * 2 * slope;
        const auto run = narrowInkRun(contrast, interior, x, prediction, minimum_contrast);
        ++trace.attempted;
        if (!run) {
            previous_y = prediction;
            if (++consecutive_misses >= 4)
                break;
            continue;
        }
        if (!trace.points.empty()) {
            const auto anchor = trace.points[trace.points.size() > 6 ? trace.points.size() - 6 : 0];
            const double measured_slope = (run->center - anchor.y) / (x - anchor.x);
            if (std::abs(measured_slope) > .32) {
                trace.reaches_steep_curve = true;
                break;
            }
            slope = std::clamp(slope * .7 + measured_slope * .3, -.3, .3);
        }
        consecutive_misses = 0;
        previous_y = run->center;
        trace.points.emplace_back(x, run->center);
        trace.widths.push_back(run->width);
    }
    return trace;
}
struct TracingInputs {
    int width = 0;
    cv::Mat contrast, faint_contrast;
    cv::Mat interior;
    std::vector<cv::Vec4f> segments;
};
TracingInputs prepareTracing(const cv::Mat &gray, const cv::Mat &mask, const cv::Mat &contrast) {
    TracingInputs inputs;
    inputs.width = gray.cols;
    inputs.contrast = contrast.empty() ? detail::strokeContrast(gray) : contrast;
    cv::Mat faint, smoothed;
    cv::GaussianBlur(gray, faint, {5, 1}, 1.1, 0.);
    inputs.faint_contrast = detail::strokeContrast(faint);
    cv::erode(mask, inputs.interior, cv::Mat::ones(13, 13, CV_8U));
    cv::GaussianBlur(gray, smoothed, {0, 0}, .7);
    cv::createLineSegmentDetector(cv::LSD_REFINE_STD)->detect(smoothed, inputs.segments);
    std::sort(inputs.segments.begin(), inputs.segments.end(),
              [](auto a, auto b) { return std::abs(a[2] - a[0]) > std::abs(b[2] - b[0]); });
    return inputs;
}
std::vector<Points> traceHorizontalRules(const TracingInputs &inputs, bool supplemental,
                                         int contrast_threshold) {
    const cv::Mat &contrast = contrast_threshold < 8 ? inputs.faint_contrast : inputs.contrast;
    const cv::Mat &interior = inputs.interior;
    const int width = inputs.width;
    std::vector<Points> results;
    for (const auto &segment : inputs.segments) {
        const cv::Point2d delta(segment[2] - segment[0], segment[3] - segment[1]);
        if (std::abs(delta.x) < width * .04 || std::abs(delta.y) > std::abs(delta.x) * .28)
            continue;
        const cv::Point2d seed((segment[0] + segment[2]) * .5, (segment[1] + segment[3]) * .5);
        const double slope = delta.y / delta.x;
        auto left = followRule(contrast, interior, seed, slope, -1, contrast_threshold);
        auto right = followRule(contrast, interior, seed, slope, 1, contrast_threshold);
        if (left.reaches_steep_curve && right.reaches_steep_curve)
            continue;
        std::reverse(left.points.begin(), left.points.end());
        Points points = std::move(left.points);
        if (!points.empty() && !right.points.empty() && points.back().x == right.points.front().x) {
            points.pop_back();
            left.widths.erase(left.widths.begin());
        }
        points.insert(points.end(), right.points.begin(), right.points.end());
        if (points.size() < 40 ||
            points.back().x - points.front().x < width * (supplemental ? .045 : .16) ||
            points.size() < (left.attempted + right.attempted - 1) * (supplemental ? .83 : .93))
            continue;
        left.widths.insert(left.widths.end(), right.widths.begin(), right.widths.end());
        if (detail::rankQuantileOrZero(left.widths, .90) > 6.)
            continue;
        std::vector<double> local_errors;
        for (std::size_t i = 3; i + 3 < points.size(); ++i) {
            double sum_x = 0., sum_y = 0., sum_xx = 0., sum_xy = 0.;
            for (int offset = -3; offset <= 3; ++offset) {
                const auto &point = points[i + offset];
                const double x = point.x - points[i].x;
                sum_x += x;
                sum_y += point.y;
                sum_xx += x * x;
                sum_xy += x * point.y;
            }
            const double slope = (7 * sum_xy - sum_x * sum_y) / (7 * sum_xx - sum_x * sum_x);
            local_errors.push_back(std::abs(points[i].y - (sum_y - slope * sum_x) / 7));
        }
        if (detail::rankQuantileOrZero(local_errors, .95) > (supplemental ? 1.4 : 1.))
            continue;
        bool duplicate = false;
        for (auto existing = results.begin(); existing != results.end();) {
            const double shared_span = std::min(points.back().x, existing->back().x) -
                                       std::max(points.front().x, existing->front().x);
            const double existing_span = existing->back().x - existing->front().x;
            const double current_span = points.back().x - points.front().x;
            if (shared_span < std::min(existing_span, current_span) * .65) {
                ++existing;
                continue;
            }
            int overlap = 0, nearby = 0;
            for (const auto &point : points) {
                auto next = std::lower_bound(existing->begin(), existing->end(), point.x,
                                             [](auto p, double x) { return p.x < x; });
                if (next == existing->end() || next == existing->begin())
                    continue;
                const auto before = next - 1;
                const double fraction = (point.x - before->x) / (next->x - before->x);
                const double other_y = before->y + fraction * (next->y - before->y);
                ++overlap;
                nearby += std::abs(other_y - point.y) < 5.;
            }
            if (overlap > 0 && nearby > overlap * .85) {
                if (current_span > existing_span * 1.1) {
                    existing = results.erase(existing);
                    continue;
                }
                duplicate = true;
                break;
            }
            ++existing;
        }
        if (duplicate)
            continue;
        const std::size_t trim = std::min<std::size_t>(8, points.size() / 20);
        Points sampled;
        for (std::size_t i = trim; i + trim < points.size(); i += 3)
            sampled.push_back(points[i]);
        if (sampled.size() >= 16)
            results.push_back(std::move(sampled));
        if (results.size() >= 32)
            break;
    }
    return results;
}
} // namespace

std::vector<DocumentReferenceLine> traceDocumentRules(const cv::Mat &gray, const cv::Mat &page_mask,
                                                      const cv::Mat &stroke_contrast) {
    constexpr int pass_contrast_thresholds[] = {14, 14, 8, 5};
    std::vector<DocumentReferenceLine> result, supplemental;
    for (int axis : {1, 0}) {
        cv::Mat image, mask;
        if (axis == 1) {
            image = gray;
            mask = page_mask;
        } else {
            cv::transpose(gray, image);
            cv::transpose(page_mask, mask);
        }
        const auto inputs = prepareTracing(image, mask, axis == 1 ? stroke_contrast : cv::Mat());
        for (int pass : {0, 1, 2, 3}) {
            const bool additional = pass != 0;
            auto &destination = additional ? supplemental : result;
            for (auto &points :
                 traceHorizontalRules(inputs, additional, pass_contrast_thresholds[pass])) {
                if (axis == 0)
                    for (auto &point : points)
                        std::swap(point.x, point.y);
                destination.push_back({"", axis, std::move(points)});
            }
        }
    }
    auto span = [](const DocumentReferenceLine &line) {
        const auto delta = line.points.back() - line.points.front();
        return line.orientation == 0 ? std::abs(delta.y) : std::abs(delta.x);
    };
    auto nearIntersection = [](const DocumentReferenceLine &a, const DocumentReferenceLine &b) {
        if (a.orientation == b.orientation)
            return false;
        auto interior = [](const Points &points, std::size_t i) {
            return i > 4 && i + 5 < points.size();
        };
        for (std::size_t i = 0; i < a.points.size(); ++i)
            for (std::size_t j = 0; j < b.points.size(); ++j) {
                if (interior(a.points, i) && interior(b.points, j))
                    continue;
                if (cv::norm(a.points[i] - b.points[j]) < 24.)
                    return true;
            }
        return false;
    };
    auto parallelDistance = [&](const DocumentReferenceLine &a, const DocumentReferenceLine &b) {
        if (a.orientation != b.orientation)
            return 1e30;
        const int axis = 1 - a.orientation;
        auto along = [&](cv::Point2d point) { return axis == 0 ? point.x : point.y; };
        auto across = [&](cv::Point2d point) { return axis == 0 ? point.y : point.x; };
        const double shared = std::min(along(a.points.back()), along(b.points.back())) -
                              std::max(along(a.points.front()), along(b.points.front()));
        if (shared < std::min(span(a), span(b)) * .4)
            return 1e30;
        std::vector<double> distances;
        for (auto point : a.points) {
            auto next = std::lower_bound(b.points.begin(), b.points.end(), along(point),
                                         [&](auto p, double x) { return along(p) < x; });
            if (next == b.points.begin() || next == b.points.end())
                continue;
            const auto previous = next - 1;
            const double fraction =
                (along(point) - along(*previous)) / (along(*next) - along(*previous));
            const double value = across(*previous) + fraction * (across(*next) - across(*previous));
            distances.push_back(std::abs(across(point) - value));
        }
        return distances.empty() ? 1e30 : detail::rankQuantileOrZero(distances, .8);
    };
    auto continuesAcrossGap = [&](const DocumentReferenceLine &a, const DocumentReferenceLine &b) {
        if (a.orientation != b.orientation)
            return false;
        const int axis = 1 - a.orientation;
        auto along = [&](cv::Point2d point) { return axis == 0 ? point.x : point.y; };
        auto across = [&](cv::Point2d point) { return axis == 0 ? point.y : point.x; };
        const double extent = a.orientation == 0 ? gray.rows : gray.cols;
        if (span(a) < extent * .2 || span(b) < extent * .2 || span(a) + span(b) < extent * .45)
            return false;
        const auto &first = along(a.points.front()) < along(b.points.front()) ? a : b;
        const auto &second = &first == &a ? b : a;
        const double gap = along(second.points.front()) - along(first.points.back());
        if (gap < 0. || gap > extent * .15)
            return false;
        const double slope_a =
            (across(first.points.back()) - across(first.points.front())) / span(first);
        const double slope_b =
            (across(second.points.back()) - across(second.points.front())) / span(second);
        if (std::abs(slope_a - slope_b) > .025)
            return false;
        const double expected = across(first.points.back()) + gap * slope_a;
        return std::abs(expected - across(second.points.front())) < 12.;
    };
    const std::size_t strong_count = result.size();
    for (const auto &line : supplemental) {
        const double extent = line.orientation == 0 ? gray.rows : gray.cols;
        const double observed_density = (line.points.size() - 1) * 6. / span(line);
        bool supported = span(line) >= extent * .55 && observed_density >= .95;
        if (std::any_of(result.begin(), result.end(), [&](const auto &existing) {
                return parallelDistance(line, existing) < 5.;
            }))
            continue;
        for (std::size_t i = 0; i < strong_count; ++i)
            if (nearIntersection(line, result[i]) || parallelDistance(line, result[i]) < 22.) {
                supported = true;
                break;
            }
        if (!supported && span(line) >= extent * .2)
            for (const auto &other : supplemental) {
                const double other_extent = other.orientation == 0 ? gray.rows : gray.cols;
                if ((span(other) >= other_extent * .3 && nearIntersection(line, other)) ||
                    continuesAcrossGap(line, other)) {
                    supported = true;
                    break;
                }
            }
        if (supported)
            result.push_back(line);
    }
    for (std::size_t index = 0; index < result.size(); ++index)
        result[index].name = "traced_printed_rule_" + std::to_string(index + 1);
    return result;
}
} // namespace dewarper
