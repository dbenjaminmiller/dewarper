#include "geometry_math.hpp"
#include "fit_math.hpp"
#include "dewarper/document_detection.hpp"
#include "connected_components.hpp"
#include "document_analysis.hpp"
#include "document_observations.hpp"
#include "fit_checkpoints.hpp"
#include "statistics.hpp"
#include "dewarper/document_alignment.hpp"
#include "dewarper/document_rules.hpp"
#include "dewarper/document_stems.hpp"
#include "dewarper/document_margins.hpp"
#include "dewarper/document_ornaments.hpp"
#include "dewarper/messages.hpp"
#include "dewarper/numerics.hpp"
#include "detection_spatial_index.hpp"
#include "gpu_analysis.hpp"
#include "page_visibility.hpp"
#include "page_support.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <exception>
#include <iterator>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <set>

namespace dewarper {
namespace {
using detail::absoluteDeviations;
using detail::coordinate;
using detail::DocumentObservations;
using detail::edgeBounds;
using detail::Edges;
using detail::fragmentedRows;
using detail::gatherObservations;
using detail::hasStraightOppositeSides;
using detail::horizontalExtent;
using detail::isVerticalSide;
using detail::Json;
using detail::LineFit;
using detail::mean;
using detail::median;
using detail::nan;
using detail::paperEdges;
using detail::pointCoordinates;
using detail::Points;
using detail::printedBorders;
using detail::quadraticBaselineResiduals;
using detail::quantile;
using detail::range;
using detail::repeatedMargins;
using detail::requireGray;
using detail::robustLine;
using detail::roundedPixel;
Json quantileOrNull(const std::vector<double> &values, double q) {
    return values.empty() ? Json(nullptr) : Json(quantile(values, q));
}
std::vector<double> finiteValues(std::vector<double> values) {
    values.erase(std::remove_if(values.begin(), values.end(),
                                [](double value) { return !std::isfinite(value); }),
                 values.end());
    return values;
}
double flatMedian(const PageModel &model, const Points &points, int axis) {
    return detail::finiteInterpolatedQuantile(pointCoordinates(model.inverse(points), axis), .5);
}
std::vector<Edges> closedPanels(const cv::Mat &gray, const cv::Mat &ink, bool holes_only = false) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(ink, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    const auto isHole = [&](std::size_t i) {
        int depth = 0;
        for (int parent = hierarchy[i][3]; parent >= 0; parent = hierarchy[parent][3])
            ++depth;
        return depth % 2 == 1;
    };
    std::vector<Edges> frames;
    for (std::size_t i = 0; i < contours.size(); ++i) {
        if (holes_only && !isHole(i))
            continue;
        const auto box = cv::boundingRect(contours[i]);
        const double area = std::abs(cv::contourArea(contours[i]));
        if (box.width < gray.cols * .20 || box.height < gray.rows * .07 ||
            area < gray.total() * .012 || area < box.area() * .80)
            continue;
        std::vector<cv::Point> corners;
        cv::approxPolyDP(contours[i], corners, cv::arcLength(contours[i], true) * .02, true);
        if (corners.size() != 4 || !cv::isContourConvex(corners))
            continue;
        const cv::Rect padded = cv::Rect(box.x - 10, box.y - 10, box.width + 20, box.height + 20) &
                                cv::Rect({}, gray.size());
        cv::Mat mask = cv::Mat::zeros(padded.size(), CV_8U);
        cv::drawContours(mask, contours, static_cast<int>(i), 255, cv::FILLED, cv::LINE_8,
                         cv::noArray(), std::numeric_limits<int>::max(), -padded.tl());
        auto sides = paperEdges(mask);
        if (sides.size() == 4) {
            for (auto &[side, points] : sides)
                for (auto &point : points)
                    point += cv::Point2d(padded.x, padded.y);
            frames.push_back(std::move(sides));
        }
    }
    return frames;
}

std::vector<Edges> printedInsetBorders(const cv::Mat &gray, const cv::Mat &prepared_ink = {}) {
    const cv::Mat raw = prepared_ink.empty() ? detail::printedBorderInk(gray) : prepared_ink;
    const int closing = std::max(3, roundedPixel(std::min(gray.rows, gray.cols) * .002)) | 1;
    cv::Mat ink;
    cv::morphologyEx(raw, ink, cv::MORPH_CLOSE, cv::Mat::ones(closing, closing, CV_8U));
    auto frames = closedPanels(gray, ink);
    if (!frames.empty())
        return frames;
    const int reach = std::max(5, roundedPixel(std::min(gray.rows, gray.cols) * .012)) | 1;
    cv::Mat across, down;
    cv::morphologyEx(raw, across, cv::MORPH_CLOSE, cv::Mat::ones(1, reach, CV_8U));
    cv::morphologyEx(raw, down, cv::MORPH_CLOSE, cv::Mat::ones(reach, 1, CV_8U));
    cv::bitwise_or(across, down, ink);
    const auto hasRaggedSide = [](const Edges &frame) {
        return std::any_of(frame.begin(), frame.end(), [](const auto &side) {
            const auto &[name, points] = side;
            const auto line = robustLine(points, isVerticalSide(name) ? 0 : 1);
            return quantile(absoluteDeviations(line.error), .9) > 3.;
        });
    };
    auto joined_frames = closedPanels(gray, ink, true);
    joined_frames.erase(std::remove_if(joined_frames.begin(), joined_frames.end(), hasRaggedSide),
                        joined_frames.end());
    return joined_frames;
}
std::vector<Points> splitPrintedLine(const Points &points, int axis) {
    if (points.empty())
        return {};
    const int along = 1 - axis;
    auto ordered = points;
    std::sort(ordered.begin(), ordered.end(),
              [along](auto a, auto b) { return coordinate(a, along) < coordinate(b, along); });
    std::vector<Points> segments(1);
    for (auto p : ordered) {
        if (!segments.back().empty()) {
            const auto previous = segments.back().back();
            const double distance = coordinate(p, along) - coordinate(previous, along);
            if (std::abs(coordinate(p, axis) - coordinate(previous, axis)) > 6. + distance * .15)
                segments.emplace_back();
        }
        segments.back().push_back(p);
    }
    segments.erase(std::remove_if(segments.begin(), segments.end(),
                                  [axis, along](const auto &line) {
                                      if (line.size() < 8)
                                          return true;
                                      const double span = range(pointCoordinates(line, along));
                                      const auto fit = robustLine(line, axis);
                                      return quantile(absoluteDeviations(fit.error), .95) >
                                             std::max(1.25, span * .015);
                                  }),
                   segments.end());
    if (segments.size() == 3) {
        const auto &left = segments.front();
        const auto &right = segments.back();
        Points joined = left;
        joined.insert(joined.end(), right.begin(), right.end());
        const auto fit = robustLine(joined, axis);
        const double span = range(pointCoordinates(joined, along));
        const double left_span = range(pointCoordinates(left, along));
        const double right_span = range(pointCoordinates(right, along));
        std::vector<double> panel_offsets;
        for (auto p : segments[1])
            panel_offsets.push_back(coordinate(p, axis) - fit.intercept -
                                    fit.slope * (coordinate(p, along) - fit.center));
        if (left_span > span * .08 && right_span > span * .08 &&
            std::abs(robustLine(left, axis).slope - robustLine(right, axis).slope) < .15 &&
            quantile(absoluteDeviations(fit.error), .95) < std::max(2., span * .015) &&
            std::abs(median(panel_offsets)) > std::max(8., span * .015)) {
            Points panel = std::move(segments[1]);
            segments = {std::move(joined), std::move(panel)};
        }
    }
    return segments;
}
Edges textMargins(const std::vector<Points> &rows, cv::Size size) {
    Points left, right;
    for (const auto &row : rows) {
        if (row.size() < 8 || range(pointCoordinates(row, 0)) < size.width * .28)
            continue;
        const auto ends =
            std::minmax_element(row.begin(), row.end(), [](auto a, auto b) { return a.x < b.x; });
        left.push_back(*ends.first);
        right.push_back(*ends.second);
    }
    if (left.size() < 8)
        return {};
    Edges result;
    for (const auto &[name, points] :
         std::vector<std::pair<std::string, Points>>{{"left", left}, {"right", right}}) {
        const double tolerance = std::max(4., size.width * .007);
        Points accepted;
        double best_span = 0.;
        for (std::size_t first = 0; first < points.size(); ++first) {
            for (std::size_t last = first + 1; last < points.size(); ++last) {
                const double delta_y = points[last].y - points[first].y;
                if (std::abs(delta_y) < size.height * .10)
                    continue;
                const double slope = (points[last].x - points[first].x) / delta_y;
                if (std::abs(slope) > .4)
                    continue;
                Points consensus;
                for (auto point : points)
                    if (std::abs(point.x - points[first].x - slope * (point.y - points[first].y)) <
                        tolerance)
                        consensus.push_back(point);
                const double span = range(pointCoordinates(consensus, 1));
                if (consensus.size() > accepted.size() ||
                    (consensus.size() == accepted.size() && span > best_span)) {
                    accepted = std::move(consensus);
                    best_span = span;
                }
            }
        }
        if (accepted.size() >= 7 && accepted.size() >= points.size() * .55 &&
            best_span > size.height * .12 && !detail::inconsistentMargin(accepted, size.height))
            result.emplace(name, std::move(accepted));
    }
    return result.size() == 2 ? result : Edges{};
}
Points measuredFoldGuide(const cv::Mat &gray, int split, int inward) {
    const int band = std::max(16, roundedPixel(gray.cols * .025));
    const int step = std::max(3, roundedPixel(gray.cols * .002));
    if (gray.rows < 4 || split - band - step < 0 || split + band + step >= gray.cols)
        return {};
    cv::Mat values, smooth;
    gray.colRange(split - band - step, split + band + step + 1).convertTo(values, CV_32F);
    cv::GaussianBlur(values, smooth, {0, 0}, step);
    Points candidates;
    for (int index = 0; index < 100; ++index) {
        const int y = roundedPixel(gray.rows * (.15 + .70 * index / 99.));
        const auto *row = smooth.ptr<float>(y);
        double best_contrast = 6.;
        int best_x = -1;
        for (int x = step; x <= 2 * band + step; ++x) {
            const double contrast = inward * (row[x + step] - row[x - step]);
            if (contrast > best_contrast) {
                best_contrast = contrast;
                best_x = x;
            }
        }
        if (best_x > step + band * .08 && best_x < step + band * 1.92)
            candidates.emplace_back(split - band - step + best_x, y);
    }
    if (candidates.size() < 70)
        return {};
    const auto line = robustLine(candidates, 0);
    if (std::abs(line.slope) > .25)
        return {};
    Points accepted;
    for (std::size_t i = 0; i < candidates.size(); ++i)
        if (std::abs(line.error[i]) <= std::max(3., band * .12))
            accepted.push_back(candidates[i]);
    if (accepted.size() < 70 || range(pointCoordinates(accepted, 1)) < gray.rows * .55)
        return {};
    return accepted;
}
bool wholeFrameVisible(const PageModel &model, cv::Size size) {
    constexpr int columns = 23, rows = 29;
    Points source;
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < columns; ++x)
            source.emplace_back((size.width - 1) * x / double(columns - 1),
                                (size.height - 1) * y / double(rows - 1));
    auto flat = model.inverse(source);
    for (auto p : flat)
        if (!std::isfinite(p.x) || !std::isfinite(p.y))
            return false;
    auto roundtrip = model.forward(flat);
    for (std::size_t i = 0; i < source.size(); ++i)
        if (cv::norm(roundtrip[i] - source[i]) > .05)
            return false;
    for (int y = 0; y < rows - 1; ++y)
        for (int x = 0; x < columns - 1; ++x) {
            auto origin = flat[y * columns + x], dx = flat[y * columns + x + 1] - origin,
                 dy = flat[(y + 1) * columns + x] - origin;
            if (dx.x * dy.y - dx.y * dy.x <= 0)
                return false;
        }
    return detail::coverage(model, size) == detail::Coverage::whole;
}
std::vector<std::string> edgeNames(const Edges &edges) {
    std::vector<std::string> out;
    for (const auto &[name, _] : edges)
        out.push_back(name);
    return out;
}

Points shoulderTips(const std::vector<double> &envelope, const cv::Rect &box, double first,
                    double last) {
    const int begin = roundedPixel(box.width * first);
    const int end = roundedPixel(box.width * last);
    std::vector<double> heights;
    for (int x = begin; x < end; ++x)
        if (std::isfinite(envelope[x]))
            heights.push_back(envelope[x]);
    if (heights.size() < (end - begin) * .8)
        return {};
    const double top = *std::min_element(heights.begin(), heights.end());
    if (top > box.y + box.height * .08 ||
        quantile(heights, .30) - top > std::max(6., box.height * .008))
        return {};
    const int spacing = std::max(6, roundedPixel(box.width * .008));
    Points tips;
    for (int x = begin; x < end; x += spacing) {
        int selected = x;
        for (int candidate = x; candidate < std::min(end, x + spacing); ++candidate)
            if (std::isfinite(envelope[candidate]) &&
                (!std::isfinite(envelope[selected]) || envelope[candidate] < envelope[selected]))
                selected = candidate;
        if (envelope[selected] <= top + std::max(3., box.height * .004))
            tips.emplace_back(box.x + selected, envelope[selected]);
    }
    if (tips.size() < 6 || range(pointCoordinates(tips, 0)) < box.width * .10)
        return {};
    return tips;
}
Points pairedContentTop(const cv::Mat &ink, const cv::Rect2d &reference, int closing) {
    cv::Mat joined, labels, statistics, centers;
    cv::morphologyEx(ink, joined, cv::MORPH_CLOSE, cv::Mat::ones(closing, closing, CV_8U));
    const int count = cv::connectedComponentsWithStats(joined, labels, statistics, centers);
    Points best;
    double best_span = 0.;
    for (int component = 1; component < count; ++component) {
        const cv::Rect box = detail::componentBox(statistics, component);
        if (box.width < reference.width * .85 || box.width > reference.width * 1.15 ||
            box.height < reference.height * .75 ||
            std::abs(box.br().y - (reference.y + reference.height)) > reference.height * .04 ||
            std::abs(box.x - reference.x) > reference.width * .08)
            continue;
        std::vector<double> envelope(box.width, nan);
        for (int x = box.x; x < box.br().x; ++x)
            for (int y = box.y; y < box.br().y; ++y)
                if (labels.at<int>(y, x) == component) {
                    envelope[x - box.x] = y;
                    break;
                }
        auto left = shoulderTips(envelope, box, 0., .28),
             right = shoulderTips(envelope, box, .72, 1.);
        if (left.empty() || right.empty())
            continue;
        const double left_y = median(pointCoordinates(left, 1));
        const double right_y = median(pointCoordinates(right, 1));
        const double left_width = range(pointCoordinates(left, 0));
        const double right_width = range(pointCoordinates(right, 0));
        if (std::abs(left_y - right_y) > box.height * .05 ||
            std::min(left_width, right_width) < std::max(left_width, right_width) * .55)
            continue;
        std::vector<double> middle;
        for (int x = roundedPixel(box.width * .45); x < roundedPixel(box.width * .55); ++x)
            if (std::isfinite(envelope[x]))
                middle.push_back(envelope[x]);
        if (middle.empty() || median(middle) < (left_y + right_y) * .5 + box.height * .012)
            continue;
        const std::size_t samples = std::min<std::size_t>({left.size(), right.size(), 12});
        Points paired = detail::evenlySampled(left, samples);
        const auto right_tips = detail::evenlySampled(right, samples);
        paired.insert(paired.end(), right_tips.begin(), right_tips.end());
        const double span = range(pointCoordinates(paired, 0));
        if (span > best_span) {
            best_span = span;
            best = std::move(paired);
        }
    }
    return best;
}

Points decorativeContentTop(const cv::Mat &gray, const cv::Mat &foreground, const Edges &frame) {
    if (frame.size() < 3)
        return {};
    const auto reference = edgeBounds(frame);
    if (reference.width < gray.cols * .45 || reference.height < gray.rows * .40)
        return {};
    cv::Mat values, smooth, ink;
    gray.convertTo(values, CV_32F);
    cv::GaussianBlur(values, smooth, {0, 0}, 7.);
    cv::compare(smooth - values, 18., ink, cv::CMP_GT);
    if (!foreground.empty())
        cv::bitwise_and(ink, foreground, ink);
    const int closing = std::max(3, roundedPixel(std::min(gray.rows, gray.cols) * .0015)) | 1;
    auto tips = pairedContentTop(ink, reference, closing);
    if (tips.empty() && closing < 7)
        tips = pairedContentTop(ink, reference, closing + 2);
    return tips;
}
bool opposingBows(const Edges &edges, int image_width) {
    double top = 0.;
    for (const auto side : {"top", "bottom"}) {
        const auto it = edges.find(side);
        if (it == edges.end() || it->second.size() < 40)
            return false;
        const auto &points = it->second;
        auto xs = pointCoordinates(points, 0);
        const double width = range(xs);
        if (width < image_width * .55)
            return false;
        std::sort(xs.begin(), xs.end());
        for (std::size_t i = 1; i < xs.size(); ++i)
            if (xs[i] - xs[i - 1] > width * .045)
                return false;
        std::vector<double> errors(points.size());
        const double sag = quadraticBaselineResiduals(points, errors) / width;
        if (std::abs(sag) < .014 || std::abs(sag) > .085 ||
            quantile(absoluteDeviations(errors), .95) > width * .0035)
            return false;
        if (top != 0.)
            return sag / top < -.2 && sag / top > -5.;
        top = sag;
    }
    return false;
}
bool joinedRule(const DocumentReferenceLine &line) {
    return line.name.find("traced_printed_rule_join_") == 0;
}

Points continuedSide(const Points &points, const cv::Mat &gray, int sign) {
    std::vector<Points> runs;
    for (auto p : points) {
        if (runs.empty() || std::abs(p.x - runs.back().back().x) > .004 * gray.cols ||
            std::abs(p.y - runs.back().back().y) > .07 * gray.rows)
            runs.emplace_back();
        runs.back().push_back(p);
    }
    const auto span = [](const auto &run) { return std::abs(run.back().y - run.front().y); };
    const auto best = std::max_element(
        runs.begin(), runs.end(), [&](const auto &a, const auto &b) { return span(a) < span(b); });
    if (best == runs.end() || span(*best) < .18 * gray.rows)
        return {};
    const auto line = robustLine(*best, 0);
    if (std::abs(line.slope) > .10 ||
        quantile(absoluteDeviations(line.error), .9) > .0015 * gray.cols)
        return {};
    const int reach = std::max(6, cvRound(.008 * gray.cols));
    const int step = std::max(2, cvRound(.001 * gray.cols));
    Points measured;
    for (int y = 0; y < gray.rows; y += std::max(1, gray.rows / 160)) {
        const int center = cvRound(line.intercept + line.slope * (y - line.center));
        const auto *row = gray.ptr<uchar>(y);
        int peak = 35, at = -1;
        for (int x = std::max(step, center - reach);
             x <= std::min(gray.cols - 1 - step, center + reach); ++x) {
            const int contrast = row[x + sign * step] - row[x - sign * step];
            if (contrast > peak && row[x + sign * step] > 90) {
                peak = contrast;
                at = x;
            }
        }
        if (at >= 0)
            measured.emplace_back(at, y);
    }
    if (measured.size() < 86)
        return {};
    const auto fit = robustLine(measured, 0);
    Points inliers;
    for (std::size_t i = 0; i < measured.size(); ++i)
        if (std::abs(fit.error[i]) <= .0015 * gray.cols)
            inliers.push_back(measured[i]);
    if (inliers.size() < 86 || span(inliers) < .55 * gray.rows)
        return {};
    return inliers;
}

void eraseJaggedSides(Edges &edges, cv::Size image_size) {
    for (auto it = edges.begin(); it != edges.end();) {
        const bool vertical = isVerticalSide(it->first);
        const auto line = robustLine(it->second, vertical ? 0 : 1);
        if (quantile(absoluteDeviations(line.error), .9) >
            (vertical ? image_size.width : image_size.height) * .008)
            it = edges.erase(it);
        else
            ++it;
    }
}
bool splitInterruptedFrameRules(Edges &edges, std::vector<Points> &frame_segments) {
    bool decorative_top = false;
    for (const std::string side : {"top", "bottom"}) {
        if (!edges.count(side))
            continue;
        auto segments = splitPrintedLine(edges.at(side), 1);
        if (edges.size() == 4 && segments.size() == 1 && segments.front().size() >= 64 &&
            segments.front().size() >= .8 * edges.at(side).size() &&
            range(pointCoordinates(segments.front(), 0)) >=
                .78 * range(pointCoordinates(edges.at(side), 0))) {
            edges.at(side) = std::move(segments.front());
            continue;
        }
        if (side == "top" && segments.empty())
            decorative_top = true;
        if (segments.size() != 1 || segments.front().size() != edges.at(side).size()) {
            frame_segments.insert(frame_segments.end(), segments.begin(), segments.end());
            edges.erase(side);
        }
    }
    return decorative_top;
}
void trimToTracedBorder(Points &points, const std::vector<DocumentReferenceLine> &rules,
                        cv::Size image_size) {
    if (points.empty())
        return;
    const double x = median(pointCoordinates(points, 0));
    const auto side_ys = pointCoordinates(points, 1);
    const auto [side_top, side_bottom] = std::minmax_element(side_ys.begin(), side_ys.end());
    const DocumentReferenceLine *support = nullptr;
    double longest = 0.;
    for (const auto &rule : rules) {
        if (rule.orientation != 0 ||
            std::abs(median(pointCoordinates(rule.points, 0)) - x) > image_size.width * .035)
            continue;
        const auto ys = pointCoordinates(rule.points, 1);
        if (ys.empty())
            continue;
        const auto [top, bottom] = std::minmax_element(ys.begin(), ys.end());
        if (*bottom < *side_top || *top > *side_bottom)
            continue;
        const double span = *bottom - *top;
        if (span > longest) {
            support = &rule;
            longest = span;
        }
    }
    if (!support || longest < image_size.height * .25)
        return;
    const auto ys = pointCoordinates(support->points, 1);
    const double first = *std::min_element(ys.begin(), ys.end()),
                 last = *std::max_element(ys.begin(), ys.end());
    Points trimmed;
    std::copy_if(points.begin(), points.end(), std::back_inserter(trimmed),
                 [&](auto p) { return p.y >= first && p.y <= last; });
    if (trimmed.size() >= 10)
        points = std::move(trimmed);
}
double finiteOrClamped(double value) {
    return std::isfinite(value) ? value : (value < 0 ? -100. : 100.);
}
std::array<double, 2> documentImageResidualScales(const PageModel &model, cv::Point2d flat,
                                                  double reference_width) {
    const double u = model.unarc(flat.x);
    const auto frame = model.embedding(u, flat.y);
    const auto camera = model.rotation * frame[0] + model.translation;
    const auto along_x = model.rotation * (frame[1] / cv::norm(frame[1]));
    const auto along_y = model.rotation * frame[2];
    const auto projectDerivative = [&](cv::Vec3d direction) {
        return cv::Point2d(direction[0] * camera[2] - camera[0] * direction[2],
                           direction[1] * camera[2] - camera[1] * direction[2]) *
               (model.focal / (camera[2] * camera[2]));
    };
    const auto dx = projectDerivative(along_x), dy = projectDerivative(along_y);
    const double determinant = std::abs(dx.x * dy.y - dx.y * dy.x);
    std::array<double, 2> scales{determinant / std::max(1e-12, cv::norm(dy)),
                                 determinant / std::max(1e-12, cv::norm(dx))};
    for (double &scale : scales)
        scale = std::isfinite(scale)
                    ? std::clamp(scale, reference_width * .05, reference_width * 20.)
                    : reference_width;
    return scales;
}
std::vector<double> textRowDeviations(const PageModel &model, const std::vector<Points> &text,
                                      double reference_width) {
    std::vector<double> errors;
    for (const auto &row : text) {
        auto recovered = finiteValues(pointCoordinates(model.inverse(row), 1));
        for (double &v : recovered)
            v *= reference_width;
        auto centered = absoluteDeviations(recovered, median(recovered));
        errors.insert(errors.end(), centered.begin(), centered.end());
    }
    return errors;
}
bool distributedColumnRows(const std::vector<Points> &rows, double width, int height) {
    struct Span {
        double left, right, y;
    };
    std::vector<Span> spans;
    std::vector<double> ends;
    double support = 0.;
    for (const auto &row : rows) {
        if (row.size() < 8)
            continue;
        const auto [left, right] = horizontalExtent(row);
        if (right - left < width * .19)
            continue;
        const double relative_width = std::min(1., (right - left) / (width * .38));
        const double squared_width = relative_width * relative_width;
        support = std::fma(squared_width, squared_width, support);
        spans.push_back({left, right, mean(pointCoordinates(row, 1))});
        ends.push_back(left);
        ends.push_back(right);
    }
    if (support < 5.)
        return false;
    std::sort(ends.begin(), ends.end());
    double covered = 0.;
    for (std::size_t i = 1; i < ends.size(); ++i) {
        const double middle = (ends[i - 1] + ends[i]) * .5;
        int count = 0;
        double top = INFINITY, bottom = -INFINITY;
        for (const auto &span : spans)
            if (span.left <= middle && span.right >= middle) {
                ++count;
                top = std::min(top, span.y);
                bottom = std::max(bottom, span.y);
            }
        if (count >= 5 && bottom - top > height * .35)
            covered += ends[i] - ends[i - 1];
    }
    return covered > width * .50;
}

std::array<double, 2> physicalHorizontalErrors(const PageModel &model, const Edges &edges,
                                               double width) {
    std::array<double, 2> errors{INFINITY, INFINITY};
    int index = 0;
    for (const auto side : {"top", "bottom"}) {
        const auto found = edges.find(side);
        if (found == edges.end() || found->second.size() < 16)
            return errors;
        const auto [left, right] = horizontalExtent(found->second);
        if (right - left < width * .70)
            return errors;
        const auto flat = model.inverse(found->second);
        std::vector<double> heights, scales;
        for (const auto &point : flat) {
            if (!std::isfinite(point.y))
                return errors;
            heights.push_back(point.y);
            scales.push_back(documentImageResidualScales(model, point, width)[1]);
        }
        const double center = median(heights);
        for (std::size_t i = 0; i < heights.size(); ++i)
            heights[i] = std::abs(heights[i] - center) * scales[i];
        errors[index++] = quantile(heights, .90);
    }
    return errors;
}

bool physicalEdgesConfirmBend(const std::array<double, 2> &before,
                              const std::array<double, 2> &after) {
    for (int i = 0; i < 2; ++i)
        if (!std::isfinite(before[i]) || !std::isfinite(after[i]) || before[i] - after[i] <= .75 ||
            after[i] >= before[i] * .8)
            return false;
    return true;
}

struct DocumentReference {
    Edges edges;
    std::string name;
    bool uses_physical_edges = false, reliable_fold_sides = false;
    double boundary_weight = 1., horizontal_boundary_weight = 1.;
    std::vector<Points> frame_segments;
    Points content_top;
    std::vector<Edges> inset_frames;
    bool paired_bows = false;
};

DocumentReference chooseReference(const DocumentObservations &observed, const Edges &fold_edges,
                                  const cv::Mat &gray) {
    const int image_height = gray.rows, image_width = gray.cols;
    const auto &analysis = observed.analysis;
    const auto &physical_edges = observed.physical_edges;
    const auto &printed_edges = observed.printed_edges;
    const auto &text = observed.text;
    const auto &rules = observed.rules;
    const auto &block_margins = observed.block_margins;
    const bool reliable_paper_sides =
        !observed.physical_rectangle && hasStraightOppositeSides(physical_edges, image_width);
    auto text_edges = printed_edges.empty() && !reliable_paper_sides
                          ? textMargins(analysis.extents, gray.size())
                          : Edges{};
    if (text_edges.empty() && printed_edges.empty() && !observed.physical_rectangle &&
        fold_edges.empty() && physical_edges.size() < 2)
        text_edges = repeatedMargins(observed);
    Edges edges = !printed_edges.empty() ? printed_edges
                                         : (!text_edges.empty() ? text_edges : physical_edges);
    const std::string name = !printed_edges.empty()
                                 ? "printed border"
                                 : (!text_edges.empty() ? "text margins" : "paper edges");
    const bool uses_physical_edges = printed_edges.empty() && text_edges.empty();
    bool continued = false;
    if (uses_physical_edges) {
        eraseJaggedSides(edges, gray.size());
        if (!edges.count("left") && !edges.count("right") &&
            std::any_of(rules.begin(), rules.end(), joinedRule)) {
            for (const auto &item : physical_edges) {
                if (!isVerticalSide(item.first))
                    continue;
                auto side = continuedSide(item.second, gray, item.first == "left" ? 1 : -1);
                if (!side.empty()) {
                    edges.emplace(item.first, std::move(side));
                    continued = true;
                }
            }
        }
    }
    const bool paired_bows = uses_physical_edges && reliable_paper_sides && !text.empty() &&
                             !fragmentedRows(text) && fold_edges.empty() &&
                             (!edges.count("top") || !edges.count("bottom")) &&
                             opposingBows(physical_edges, image_width);
    if (paired_bows)
        for (const auto side : {"top", "bottom"})
            edges[side] = physical_edges.at(side);
    const bool printed_guidance = !text.empty() || !rules.empty();
    std::vector<double> broad_row_heights;
    for (const auto &row : text)
        if (row.size() >= 6 && range(pointCoordinates(row, 0)) >= image_width * .20)
            broad_row_heights.push_back(median(pointCoordinates(row, 1)));
    const bool distributed_text =
        broad_row_heights.size() >= 3 && range(broad_row_heights) >= image_height * .35;
    const bool long_printed_margin =
        std::any_of(block_margins.begin(), block_margins.end(), [&](const auto &margin) {
            return margin.points.size() >= 4 &&
                   range(pointCoordinates(margin.points, 1)) >= image_height * .35;
        });
    const bool reliable_fold_sides =
        !distributed_text && !long_printed_margin && !fold_edges.empty() && reliable_paper_sides &&
        uses_physical_edges && edges.count("left") && edges.count("right");
    const double boundary_weight =
        reliable_fold_sides || continued
            ? 1.5
            : (uses_physical_edges ? (printed_guidance ? .10 : 1.) : 1.5);
    const double horizontal_boundary_weight =
        uses_physical_edges && printed_guidance && !paired_bows ? .10 : 1.;

    std::vector<Points> frame_segments;
    const bool decorative_top =
        !uses_physical_edges && splitInterruptedFrameRules(edges, frame_segments);
    if (decorative_top)
        for (const auto side : {"left", "right"})
            if (edges.count(side))
                trimToTracedBorder(edges.at(side), rules, gray.size());
    auto content_top = decorative_top
                           ? decorativeContentTop(analysis.image, analysis.mask, printed_edges)
                           : Points{};
    std::vector<Edges> inset_frames;
    const auto reference_box =
        edges.empty() ? cv::Rect2d(0, 0, image_width, image_height) : edgeBounds(edges);
    for (auto frame : printedInsetBorders(analysis.image, observed.border_ink)) {
        const auto box = edgeBounds(frame);
        if (box.area() < reference_box.area() * .65)
            inset_frames.push_back(std::move(frame));
    }
    if (text.empty() && rules.empty() && edges.size() < 2)
        throw InsufficientDocumentGeometry("could not find enough text or visible paper boundaries "
                                           "to estimate a document projection");
    return {std::move(edges),          name,
            uses_physical_edges,       reliable_fold_sides,
            boundary_weight,           horizontal_boundary_weight,
            std::move(frame_segments), std::move(content_top),
            std::move(inset_frames),   paired_bows};
}

struct CameraObservations {
    CameraObservations(const DocumentObservations &observed, const DocumentReference &reference,
                       cv::Size size);
    const DocumentObservations &observed;
    const DocumentReference &reference;
    cv::Size size;
    bool has_opposite_sides = false;
    cv::Point2d principal;
    double focal = 0., reference_width = 0., reference_center_x = 0.;
    std::vector<Points> reference_rows;
    std::size_t printed_row_count = 0;
    struct StraightSlice {
        std::size_t begin = 0, count = 0;
        int axis = 0;
        double weight = 0., sampling = 0.;
    };
    Points observations, all_observations;
    std::vector<int> row_indices;
    std::vector<double> row_sampling;
    std::size_t row_point_count = 0;
    std::array<std::pair<std::size_t, std::size_t>, 2> opposite_slices{};
    std::array<double, 2> opposite_scales{};
    std::vector<StraightSlice> straight_slices;
    double scarcity_factor = 0.;
    bool askew_edges = false;

    PageModel model(const std::vector<double> &p) const {
        const auto rotation = geometry_math::rotationFromVector(cv::Vec3d(p[0], p[1], p[2]));
        return PageModel(rotation, {p[3], 0., fit_math::exp(p[4])}, fit_math::exp(p[7]), principal,
                         p[5], p[6], reference_width, p.size() > 8 ? p[8] : 0.);
    }
    bool isEdge(int row) const { return row >= static_cast<int>(printed_row_count); }
    double rowWeight(int row) const {
        return !isEdge(row) || askew_edges ? 1. : reference.horizontal_boundary_weight;
    }
    void levelEdges(Points &flat, const std::vector<double> &image_scales,
                    const std::vector<double> &means, const std::vector<double> &weights) const;
    std::vector<double> residuals(const std::vector<double> &p) const;
};

CameraObservations::CameraObservations(const DocumentObservations &observed,
                                       const DocumentReference &reference, cv::Size size)
    : observed(observed), reference(reference), size(size) {
    const int image_height = size.height, image_width = size.width;
    const auto &edges = reference.edges;
    has_opposite_sides = edges.count("left") && edges.count("right");
    principal = cv::Point2d(image_width / 2., image_height / 2.);
    focal = std::max(image_height, image_width);
    reference_width = image_width;
    reference_center_x = image_width / 2.;
    if (has_opposite_sides) {
        const double left_x = median(pointCoordinates(edges.at("left"), 0));
        const double right_x = median(pointCoordinates(edges.at("right"), 0));
        reference_width = std::max(image_width * .15, right_x - left_x);
        reference_center_x = (left_x + right_x) / 2.;
    }
    reference_rows = observed.text;
    for (const auto &rule : observed.rules)
        if (rule.orientation == 1)
            reference_rows.push_back(rule.points);
    reference_rows.insert(reference_rows.end(), reference.frame_segments.begin(),
                          reference.frame_segments.end());
    if (!reference.content_top.empty())
        reference_rows.push_back(reference.content_top);
    for (const auto &frame : reference.inset_frames)
        for (const auto side : {"top", "bottom"})
            reference_rows.push_back(frame.at(side));
    printed_row_count = reference_rows.size();
    for (const std::string side : {"top", "bottom"})
        if (edges.count(side))
            reference_rows.push_back(detail::evenlySampled(edges.at(side), 35));
    if (reference_rows.empty())
        throw InsufficientDocumentGeometry("visible side boundaries need text or a horizontal "
                                           "paper edge to determine orientation");
    row_sampling.resize(reference_rows.size());
    for (std::size_t i = 0; i < reference_rows.size(); ++i) {
        row_sampling[i] = std::sqrt(35. / reference_rows[i].size());
        for (auto p : reference_rows[i]) {
            observations.push_back(p);
            row_indices.push_back(i);
        }
    }
    row_point_count = observations.size();
    all_observations = observations;
    const auto pushSlice = [&](const Points &pts, int axis, double weight) {
        const std::size_t begin = all_observations.size();
        all_observations.insert(all_observations.end(), pts.begin(), pts.end());
        straight_slices.push_back({begin, pts.size(), axis, weight,
                                   std::sqrt(35. / std::max<std::size_t>(1, pts.size()))});
    };
    if (has_opposite_sides) {
        const std::array<std::string, 2> names{"left", "right"};
        for (int s = 0; s < 2; ++s) {
            const auto &pts = edges.at(names[s]);
            opposite_slices[s] = {all_observations.size(), pts.size()};
            opposite_scales[s] = reference.boundary_weight * std::sqrt(35. / pts.size());
            all_observations.insert(all_observations.end(), pts.begin(), pts.end());
        }
    } else {
        for (const auto side : {"left", "right"})
            if (edges.count(side))
                pushSlice(edges.at(side), 0, reference.boundary_weight);
    }
    for (const auto &frame : reference.inset_frames)
        for (const auto side : {"left", "right"})
            pushSlice(frame.at(side), 0, 1.5);
    for (const auto &rule : observed.rules)
        if (rule.orientation == 0)
            pushSlice(rule.points, 0, joinedRule(rule) ? 6. : 1.5);
    for (const auto &margin : observed.block_margins)
        pushSlice(margin.points, 0, .6);
    for (const auto &guide : observed.compact_guides) {
        const int axis = guide.orientation;
        const double span = range(pointCoordinates(guide.points, 1 - axis));
        const double extent = axis == 0 ? image_height : image_width;
        pushSlice(guide.points, axis, .6 * std::max(1., extent * .15 / std::max(8., span)));
    }
    const auto &stems = observed.stems;
    const double stem_factor =
        stems.empty() ? 0. : .30 * image_height * .15 / std::sqrt(double(stems.size()));
    for (const auto &stem : stems) {
        const double span = range(pointCoordinates(stem.points, 1));
        pushSlice(stem.points, 0, stem_factor / std::max(8., span));
    }
    if (!stems.empty() && !edges.count("left") && !edges.count("right") &&
        observed.block_margins.empty() && observed.ornaments.empty() && observed.rules.empty() &&
        reference.inset_frames.empty() && !observed.text.empty()) {
        double top = image_height, bottom = 0.;
        for (const auto &line : observed.text)
            for (const auto &point : line) {
                top = std::min(top, static_cast<double>(point.y));
                bottom = std::max(bottom, static_cast<double>(point.y));
            }
        double left = image_width, right = 0.;
        for (const auto &guide : observed.aligned_blocks)
            if (guide.orientation == 0)
                for (const auto &point : guide.points) {
                    left = std::min(left, static_cast<double>(point.x));
                    right = std::max(right, static_cast<double>(point.x));
                }
        const double span = std::max((bottom - top) / image_height, (right - left) / image_width);
        const double scarcity = std::clamp(.55 - span, 0., .4);
        if (scarcity > 0.)
            scarcity_factor = .035 * scarcity * image_height;
    }
}

void CameraObservations::levelEdges(Points &flat, const std::vector<double> &image_scales,
                                    const std::vector<double> &means,
                                    const std::vector<double> &weights) const {
    std::vector<double> centers(reference_rows.size(), 0.), spreads = centers, slopes = centers;
    const auto weight = [&](std::size_t i) { return image_scales[i] * image_scales[i]; };
    for (std::size_t i = 0; i < flat.size(); ++i)
        if (isEdge(row_indices[i]))
            centers[row_indices[i]] += finiteOrClamped(flat[i].x) * weight(i);
    for (std::size_t i = 0; i < reference_rows.size(); ++i)
        centers[i] /= weights[i];
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const int row = row_indices[i];
        if (!isEdge(row))
            continue;
        const double x = finiteOrClamped(flat[i].x) - centers[row];
        spreads[row] += x * x * weight(i);
        slopes[row] += x * (flat[i].y - means[row]) * weight(i);
    }
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const int row = row_indices[i];
        if (isEdge(row) && spreads[row] > 0.)
            flat[i].y -= slopes[row] / spreads[row] * (finiteOrClamped(flat[i].x) - centers[row]);
    }
}

std::vector<double> CameraObservations::residuals(const std::vector<double> &p) const {
    const auto candidate = model(p);
    auto all_flat = candidate.inverse(all_observations);
    std::vector<double> means(reference_rows.size(), 0.), weights(reference_rows.size(), 0.),
        image_scales(row_point_count), residual;
    residual.reserve(all_observations.size() + 32);
    Points row_flat(all_flat.begin(), all_flat.begin() + row_point_count);
    for (std::size_t i = 0; i < row_point_count; ++i) {
        image_scales[i] = documentImageResidualScales(candidate, row_flat[i], reference_width)[1];
        const double weight = image_scales[i] * image_scales[i];
        row_flat[i].y = finiteOrClamped(row_flat[i].y);
        means[row_indices[i]] = std::fma(row_flat[i].y, weight, means[row_indices[i]]);
        weights[row_indices[i]] += weight;
    }
    for (std::size_t i = 0; i < reference_rows.size(); ++i)
        means[i] /= weights[i];
    if (askew_edges)
        levelEdges(row_flat, image_scales, means, weights);
    for (std::size_t i = 0; i < row_point_count; ++i) {
        const int row = row_indices[i];
        residual.push_back((row_flat[i].y - means[row]) * image_scales[i] * rowWeight(row) *
                           row_sampling[row]);
    }
    if (has_opposite_sides) {
        const std::array<double, 2> targets{-.5, .5};
        for (int s = 0; s < 2; ++s) {
            const auto [begin, count] = opposite_slices[s];
            const double target = targets[s], factor = opposite_scales[s];
            for (std::size_t i = 0; i < count; ++i) {
                const auto point = all_flat[begin + i];
                residual.push_back(
                    (finiteOrClamped(point.x) - target) *
                    documentImageResidualScales(candidate, point, reference_width)[0] * factor);
            }
        }
    }
    std::vector<double> slice_scales;
    for (const auto &slice : straight_slices) {
        slice_scales.resize(slice.count);
        double weighted_sum = 0., total_weight = 0.;
        for (std::size_t i = 0; i < slice.count; ++i) {
            const auto pt = all_flat[slice.begin + i];
            const double val = slice.axis == 0 ? pt.x : pt.y;
            const double sc =
                documentImageResidualScales(candidate, pt, reference_width)[slice.axis];
            slice_scales[i] = sc;
            const double precision = sc * sc;
            weighted_sum = std::fma(finiteOrClamped(val), precision, weighted_sum);
            total_weight += precision;
        }
        const double center = weighted_sum / total_weight;
        const double factor = slice.weight * slice.sampling;
        for (std::size_t i = 0; i < slice.count; ++i) {
            const auto pt = all_flat[slice.begin + i];
            const double val = slice.axis == 0 ? pt.x : pt.y;
            residual.push_back((finiteOrClamped(val) - center) * slice_scales[i] * factor);
        }
    }
    residual.insert(residual.end(), {p[0] * .1, p[1] * .1, p[5] * .1, p[6] * .5,
                                     std::max(0., std::fma(1.5, std::abs(p[6]), -std::abs(p[5]))) *
                                         reference_width * .2,
                                     (p[7] - std::log(focal)) * .2});
    if (scarcity_factor > 0.)
        residual.insert(residual.end(), 12, p[0] * scarcity_factor);
    if (p.size() > 8)
        residual.push_back(p[8] * .03);
    return residual;
}

struct CameraFit {
    PageModel model;
    std::string mode;
    bool success = true, has_vertical_evidence = false;
};

double rowDeviation(const CameraObservations &camera, const std::vector<double> &p,
                    std::optional<int> parity = std::nullopt) {
    const auto terms = camera.residuals(p);
    std::vector<double> kept;
    for (std::size_t i = 0; i < camera.observations.size(); ++i)
        if (!parity || camera.row_indices[i] % 2 == *parity)
            kept.push_back(terms[i]);
    return kept.empty() ? 0. : median(absoluteDeviations(kept));
}
std::vector<double> withoutRows(std::vector<double> terms, const CameraObservations &camera,
                                const std::vector<bool> &rows) {
    for (std::size_t i = 0; i < camera.observations.size(); ++i)
        if (rows[camera.row_indices[i]])
            terms[i] = 0.;
    return terms;
}
double lineDeviation(const CameraObservations &camera, const std::vector<double> &p,
                     const std::vector<bool> &rows) {
    const auto terms = camera.residuals(p);
    std::vector<double> kept;
    for (std::size_t i = 0; i < camera.observations.size(); ++i)
        if (rows[camera.row_indices[i]])
            kept.push_back(std::abs(terms[i]) / camera.rowWeight(camera.row_indices[i]));
    return kept.empty() ? 0. : quantile(kept, .9);
}
std::array<std::vector<bool>, 2> longLineHalves(const CameraObservations &camera) {
    std::vector<std::pair<double, int>> lines;
    for (std::size_t i = 0; i < camera.reference_rows.size(); ++i) {
        const auto &row = camera.reference_rows[i];
        if (row.size() >= 8 && range(pointCoordinates(row, 0)) > camera.reference_width * .38)
            lines.emplace_back(mean(pointCoordinates(row, 1)), static_cast<int>(i));
    }
    std::sort(lines.begin(), lines.end());
    std::array<std::vector<bool>, 2> halves;
    if (lines.size() < 2 || lines.back().first - lines.front().first < camera.size.height * .2)
        return halves;
    for (auto &half : halves)
        half.assign(camera.reference_rows.size(), false);
    for (std::size_t i = 0; i < lines.size(); ++i)
        halves[i % 2][lines[i].second] = true;
    return halves;
}
bool bendsSheetEdges(const CameraObservations &camera, const PageModel &straight,
                     const PageModel &curled) {
    const auto &edges = camera.observed.physical_edges;
    const auto before = physicalHorizontalErrors(straight, edges, camera.reference_width);
    const auto after = physicalHorizontalErrors(curled, edges, camera.reference_width);
    for (int i = 0; i < 2; ++i)
        if (std::isfinite(before[i]) && !(after[i] <= before[i] * 1.75))
            return true;
    if (camera.observed.printed_edges.size() == 4 && camera.reference.edges.size() == 4) {
        for (const auto &[name, points] : camera.reference.edges) {
            if (points.size() < 24)
                continue;
            const int axis = isVerticalSide(name) ? 0 : 1;
            const auto spread = [axis, &camera, &edge = points](const PageModel &model) {
                const auto v = pointCoordinates(model.inverse(edge), axis);
                return quantile(absoluteDeviations(v, median(v)), .95) * camera.reference_width;
            };
            const double a = spread(straight), b = spread(curled);
            if (!std::isfinite(b) || b > std::max(a + 1.5, a * 1.5))
                return true;
        }
    }
    return false;
}
double widthDisagreement(const CameraObservations &camera, const PageModel &first,
                         const PageModel &second) {
    Points row;
    for (int i = 0; i <= 8; ++i)
        row.emplace_back(camera.reference_center_x + camera.reference_width * (i - 4) / 8.,
                         camera.principal.y);
    const auto a = first.inverse(row), b = second.inverse(row);
    double worst = 0.;
    for (std::size_t i = 0; i < row.size(); ++i)
        worst = std::max(worst, std::abs(finiteOrClamped(a[i].x) - finiteOrClamped(b[i].x)));
    return worst;
}
double proportion(const CameraObservations &camera, const PageModel &model) {
    const auto flat = model.inverse(
        Points{{camera.reference_center_x, camera.principal.y - camera.size.height * .25},
               {camera.reference_center_x, camera.principal.y + camera.size.height * .25}});
    return finiteOrClamped(flat[1].y) - finiteOrClamped(flat[0].y);
}
void fitCurlFromLongLines(const CameraObservations &seen, const std::vector<double> &plane,
                          std::vector<double> lower, std::vector<double> upper,
                          const LeastSquaresOptions &options, CameraFit &fit,
                          const detail::FitCheckpoints &check) {
    auto camera = seen;
    camera.askew_edges = true;
    const auto halves = longLineHalves(camera);
    if (halves[0].empty())
        return;
    std::vector<bool> lines(halves[0].size());
    for (std::size_t i = 0; i < lines.size(); ++i)
        lines[i] = halves[0][i] || halves[1][i];
    lower.push_back(-12.);
    upper.push_back(12.);
    const auto curled = [&](double rate, const std::vector<bool> *held) {
        auto start = plane;
        start.push_back(rate);
        start[5] = rate > 0 ? .15 : -.15;
        return leastSquares(
            [&](const std::vector<double> &p) {
                auto terms = camera.residuals(p);
                return held ? withoutRows(std::move(terms), camera, *held) : terms;
            },
            start, lower, upper, options);
    };
    const std::array<double, 4> rates{-6., -2., 2., 6.};
    std::array<LeastSquaresResult, 4> fits;
    detail::parallelTasks(static_cast<int>(rates.size()), [&](int i) {
        check();
        fits[i] = curled(rates[i], nullptr);
    });
    check();
    int best = -1;
    for (int i = 0; i < 4; ++i)
        if (usableFit(fits[i], lower.size()) && (best < 0 || fits[i].cost < fits[best].cost))
            best = i;
    if (best < 0)
        return;
    auto model = camera.model(fits[best].parameters);
    const double straight = lineDeviation(camera, plane, lines),
                 deviation = lineDeviation(camera, fits[best].parameters, lines);
    if (straight - deviation <= camera.size.width * .0002 || deviation >= straight * .6 ||
        !wholeFrameVisible(model, camera.size) ||
        bendsSheetEdges(camera, camera.model(plane), model))
        return;
    if (std::abs(proportion(camera, model) / proportion(camera, camera.model(plane)) - 1.) > .02)
        return;
    std::array<bool, 2> confirmed{};
    detail::parallelTasks(2, [&](int half) {
        check();
        const auto others = curled(rates[best], &halves[half]);
        confirmed[half] = usableFit(others, lower.size()) &&
                          lineDeviation(camera, others.parameters, halves[half]) <
                              lineDeviation(camera, plane, halves[half]) * .75 &&
                          widthDisagreement(camera, model, camera.model(others.parameters)) < .005;
    });
    check();
    if (confirmed[0] && confirmed[1]) {
        fit.model = std::move(model);
        fit.success = fits[best].success;
        fit.mode = "pinhole camera and one developable document bend toward the gutter";
    }
}
void fitGutterCurl(const CameraObservations &camera, const std::vector<double> &base,
                   double base_deviation, std::vector<double> lower, std::vector<double> upper,
                   const LeastSquaresOptions &options, CameraFit &fit,
                   const detail::FitCheckpoints &check) {
    const auto residuals = [&](const std::vector<double> &p) { return camera.residuals(p); };
    lower.push_back(-12.);
    upper.push_back(12.);
    const std::array<double, 4> rates{-6., -2., 2., 6.};
    std::array<LeastSquaresResult, 4> fits;
    detail::parallelTasks(static_cast<int>(rates.size()), [&](int i) {
        check();
        auto start = base;
        start.push_back(rates[i]);
        if (std::abs(start[5]) < .05)
            start[5] = .1;
        fits[i] = leastSquares(residuals, start, lower, upper, options);
    });
    check();
    const LeastSquaresResult *curl = nullptr;
    for (const auto &candidate : fits)
        if (usableFit(candidate, lower.size()) && (!curl || candidate.cost < curl->cost))
            curl = &candidate;
    if (!curl)
        return;
    auto model = camera.model(curl->parameters);
    const double deviation = rowDeviation(camera, curl->parameters);
    if (base_deviation - deviation <= camera.size.width * .00005 ||
        deviation >= base_deviation * .6 || !wholeFrameVisible(model, camera.size))
        return;
    if (bendsSheetEdges(camera, camera.model(base), model))
        return;
    std::array<bool, 2> confirmed{};
    detail::parallelTasks(2, [&](int held) {
        check();
        const auto others = leastSquares(
            [&](const std::vector<double> &p) {
                auto terms = camera.residuals(p);
                for (std::size_t i = 0; i < camera.observations.size(); ++i)
                    if (camera.row_indices[i] % 2 == held)
                        terms[i] = 0.;
                return terms;
            },
            curl->parameters, lower, upper, options);
        confirmed[held] =
            usableFit(others, lower.size()) &&
            rowDeviation(camera, others.parameters, held) < rowDeviation(camera, base, held) * .75;
    });
    check();
    if (confirmed[0] && confirmed[1]) {
        fit.model = std::move(model);
        fit.success = curl->success;
        fit.mode = "pinhole camera and one developable document bend toward the gutter";
    }
}
void fitBend(const CameraObservations &camera, const std::vector<double> &plane,
             const std::vector<double> &lower, const std::vector<double> &upper,
             LeastSquaresOptions options, CameraFit &fit, const detail::FitCheckpoints &check) {
    const auto &observed = camera.observed;
    const auto &text = observed.text;
    const auto &physical_edges = observed.physical_edges;
    const int image_height = camera.size.height, image_width = camera.size.width;
    const double reference_width = camera.reference_width;
    const auto residuals = [&](const std::vector<double> &p) { return camera.residuals(p); };
    std::vector<double> broad_row_y;
    for (const auto &row : text)
        if (row.size() >= 8 && range(pointCoordinates(row, 0)) > reference_width * .38)
            broad_row_y.push_back(mean(pointCoordinates(row, 1)));
    const bool rows_span_page = broad_row_y.size() >= 5 && range(broad_row_y) > image_height * .35;
    std::array<double, 2> physical_before{INFINITY, INFINITY};
    const bool column_support = !rows_span_page && !observed.physical_rectangle &&
                                observed.analysis.observed_boundary && camera.has_opposite_sides &&
                                (camera.reference.paired_bows ||
                                 distributedColumnRows(text, reference_width, image_height));
    if (column_support)
        physical_before = physicalHorizontalErrors(fit.model, physical_edges, reference_width);
    const bool column_rows = column_support && std::isfinite(physical_before[0]) &&
                             std::isfinite(physical_before[1]) &&
                             std::min(physical_before[0], physical_before[1]) > 1.;
    if (!camera.has_opposite_sides)
        return;
    if (!rows_span_page && !column_rows) {
        fitCurlFromLongLines(camera, plane, lower, upper, options, fit, check);
        return;
    }
    auto plane_residuals = residuals(plane);
    LeastSquaresResult bent;
    double best_cost = std::numeric_limits<double>::infinity();
    options.max_iterations = 180;
    const std::array<double, 2> bends{-.15, .15};
    std::array<LeastSquaresResult, 2> bend_fits;
    detail::parallelTasks(static_cast<int>(bends.size()), [&](int i) {
        check();
        auto bend_start = plane;
        bend_start[5] = bends[i];
        bend_fits[i] = leastSquares(residuals, bend_start, lower, upper, options);
    });
    check();
    for (auto &bend_fit : bend_fits) {
        if (usableFit(bend_fit, lower.size()) && bend_fit.cost < best_cost) {
            best_cost = bend_fit.cost;
            bent = std::move(bend_fit);
        }
    }
    if (bent.parameters.empty())
        return;
    auto candidate = camera.model(bent.parameters);
    auto bent_residuals = residuals(bent.parameters);
    plane_residuals.resize(camera.observations.size());
    bent_residuals.resize(camera.observations.size());
    const double before = median(absoluteDeviations(plane_residuals)),
                 after = median(absoluteDeviations(bent_residuals));
    if (before - after > std::max(.4, image_width * .00035) && after < before * .7 &&
        wholeFrameVisible(candidate, camera.size) &&
        (!column_rows || physicalEdgesConfirmBend(
                             physical_before, physicalHorizontalErrors(candidate, physical_edges,
                                                                       reference_width)))) {
        fit.model = std::move(candidate);
        fit.success = bent.success;
        fit.mode = "pinhole camera and one smooth developable document bend";
        fitGutterCurl(camera, bent.parameters, after, lower, upper, options, fit, check);
    } else {
        fitGutterCurl(camera, plane, before, lower, upper, options, fit, check);
    }
}

CameraFit fitCamera(const CameraObservations &camera, const detail::FitCheckpoints &check,
                    bool fixed_focal = false) {
    const auto &observed = camera.observed;
    const auto &edges = camera.reference.edges;
    const auto &inset_frames = camera.reference.inset_frames;
    const auto &text = observed.text;
    const auto &rules = observed.rules;
    const auto &stems = observed.stems;
    const auto &block_margins = observed.block_margins;
    const auto &compact_guides = observed.compact_guides;
    const auto &reference_rows = camera.reference_rows;
    const bool has_opposite_sides = camera.has_opposite_sides;
    const double focal = camera.focal, reference_width = camera.reference_width;
    const double initial_x = (camera.reference_center_x - camera.principal.x) / reference_width;
    const double log_distance = std::log(focal / reference_width);
    std::vector<double> initial{0., 0., 0., initial_x, log_distance, 0., 0., std::log(focal)};
    CameraFit fit;
    fit.has_vertical_evidence =
        edges.count("left") || edges.count("right") || !inset_frames.empty() || !stems.empty() ||
        !block_margins.empty() ||
        std::any_of(compact_guides.begin(), compact_guides.end(),
                    [](const auto &guide) { return guide.orientation == 0; }) ||
        std::any_of(rules.begin(), rules.end(), [](const auto &r) { return r.orientation == 0; });
    const bool only_corner =
        reference_rows.size() == 1 && edges.count("left") + edges.count("right") == 1 &&
        edges.count("top") + edges.count("bottom") == 1 && text.empty() && rules.empty() &&
        inset_frames.empty() && stems.empty() && block_margins.empty() && compact_guides.empty();
    if (only_corner)
        throw InsufficientDocumentGeometry(
            "one visible paper corner cannot establish document perspective");
    if (!fit.has_vertical_evidence) {
        std::vector<double> slopes;
        for (const auto &row : (text.empty() ? reference_rows : text))
            if (row.size() >= 3)
                slopes.push_back(robustLine(row).slope);
        initial[2] = std::atan(median(slopes));
        fit.model = camera.model(initial);
        fit.mode = "text orientation, insufficient evidence for perspective or curvature";
    } else {
        const std::vector<double> lower{
            -1., -1., -.65, initial_x - 1.5, log_distance - 1.5, -1., -.5, std::log(focal * .25)};
        const std::vector<double> upper{
            1., 1., .65, initial_x + 1.5, log_distance + 1.5, 1., .5, std::log(focal * 4.)};
        std::vector<int> free_parameters{0, 1, 2};
        if (has_opposite_sides) {
            free_parameters.insert(free_parameters.end(), {3, 4});
            if (!fixed_focal)
                free_parameters.push_back(7);
        }
        auto planeParameters = [&](const std::vector<double> &q) {
            auto p = initial;
            for (std::size_t i = 0; i < free_parameters.size(); ++i)
                p[free_parameters[i]] = q[i];
            return p;
        };
        std::vector<double> start, low, high;
        for (int i : free_parameters) {
            start.push_back(initial[i]);
            low.push_back(lower[i]);
            high.push_back(upper[i]);
        }
        LeastSquaresOptions options;
        options.max_iterations = 200;
        options.soft_l1_scale = std::max(1., camera.size.width * .0012);
        std::vector<std::vector<double>> starts{start}, limits{high};
        if (has_opposite_sides && !fixed_focal)
            for (const double tilt : {-.3, .3}) {
                starts.push_back({tilt, start[1], start[2], start[3], start[4] + std::log(2.),
                                  start[5] + std::log(2.)});
                limits.push_back(high);
                limits.back()[5] = starts.back()[5];
            }
        std::vector<LeastSquaresResult> fits(starts.size());
        detail::parallelTasks(static_cast<int>(starts.size()), [&](int i) {
            check();
            fits[i] = leastSquares(
                [&](const std::vector<double> &q) { return camera.residuals(planeParameters(q)); },
                starts[i], low, limits[i], options);
        });
        check();
        const LeastSquaresResult *best = nullptr;
        for (const auto &candidate : fits) {
            const double needed = best == &fits.front() ? .5 : 1.;
            if (usableFit(candidate, start.size()) &&
                (!best || candidate.cost < best->cost * needed))
                best = &candidate;
        }
        if (!best)
            throw Error("document evidence does not support a usable planar fit");
        const auto plane = planeParameters(best->parameters);
        fit.model = camera.model(plane);
        fit.success = best->success;
        fit.mode = has_opposite_sides
                       ? "pinhole camera and planar document"
                       : "pinhole camera constrained by horizontal and vertical lines";
        const bool partial_frame =
            camera.reference.name == "printed border" && edges.size() == 2 && has_opposite_sides;
        if ((edges.size() <= 1 || partial_frame) && std::hypot(plane[0], plane[1]) > .7) {
            const double w = camera.size.width - 1., h = camera.size.height - 1.;
            const auto flat = fit.model.inverse(Points{{0., 0.}, {w, 0.}, {w, h}, {0., h}});
            const double spread =
                range(pointCoordinates(flat, 0)) * range(pointCoordinates(flat, 1));
            const double limit = partial_frame ? 6. : 3.5;
            if (spread * reference_width * reference_width > limit * w * h) {
                std::vector<double> slopes;
                for (const auto &row : text)
                    if (row.size() >= 8 && range(pointCoordinates(row, 0)) >
                                               (partial_frame ? .08 : .22) * reference_width)
                        slopes.push_back(robustLine(row).slope);
                if (slopes.size() >= 3)
                    initial[2] = std::atan(median(slopes));
                else if (!partial_frame && slopes.empty() && text.size() <= 1 &&
                         inset_frames.empty() &&
                         std::none_of(rules.begin(), rules.end(),
                                      [](const auto &rule) { return rule.orientation == 1; }))
                    throw InsufficientDocumentGeometry(
                        "a single short line cannot establish document perspective");
                fit.model = camera.model(initial);
                fit.mode = "orientation only, unsupported perspective magnifies the frame";
                return fit;
            }
        }
        fitBend(camera, plane, lower, upper, options, fit, check);
    }
    if (!wholeFrameVisible(fit.model, camera.size))
        throw Error(
            "document evidence does not support a stable projection over the entire photograph");
    return fit;
}

void describeFit(CameraFit &fit, const CameraObservations &camera) {
    auto &model = fit.model;
    const auto &observed = camera.observed;
    const auto &reference = camera.reference;
    const auto &edges = reference.edges;
    const auto &physical_edges = observed.physical_edges;
    auto flat_observations = model.inverse(camera.observations);
    const auto flat_x = finiteValues(pointCoordinates(flat_observations, 0)),
               flat_y = finiteValues(pointCoordinates(flat_observations, 1));
    if (flat_x.empty() || flat_y.empty())
        throw Error("document evidence does not support a stable projection of the page");
    double ymin = *std::min_element(flat_y.begin(), flat_y.end()),
           ymax = *std::max_element(flat_y.begin(), flat_y.end());
    if (edges.count("top"))
        ymin = flatMedian(model, edges.at("top"), 1);
    if (edges.count("bottom"))
        ymax = flatMedian(model, edges.at("bottom"), 1);
    const double xmin =
        camera.has_opposite_sides ? -.5 : *std::min_element(flat_x.begin(), flat_x.end());
    const double xmax =
        camera.has_opposite_sides ? .5 : *std::max_element(flat_x.begin(), flat_x.end());
    if (!std::isfinite(ymin) || !std::isfinite(ymax))
        throw Error("document evidence does not support a stable projection of the page");
    model.music_bounds = {xmin, ymin, xmax, ymax};
    auto line_errors = textRowDeviations(model, observed.text, camera.reference_width);
    cv::Vec3d rotation_vector;
    cv::Rodrigues(model.rotation, rotation_vector);
    std::vector<std::string> missing;
    for (const std::string side : {"left", "right", "top", "bottom"})
        if (!physical_edges.count(side))
            missing.push_back(side);
    const bool curved = model.curvature != 0. || model.skew != 0.;
    model.diagnostics = {
        {"model", fit.mode},
        {"base_model", fit.mode},
        {"mode", "document"},
        {"staff_count", 0},
        {"text_line_count", observed.text.size()},
        {"ink_polarity", observed.analysis.light_ink ? "light" : "dark"},
        {"point_count", camera.observations.size()},
        {"observed_paper_edges", edgeNames(physical_edges)},
        {"physical_rectangle_fallback", observed.physical_rectangle},
        {"reference_boundary", reference.name},
        {"text_observation_weight", 1.0},
        {"boundary_observation_weight", reference.boundary_weight},
        {"reliable_fold_sides", reference.reliable_fold_sides},
        {"horizontal_boundary_observation_weight", reference.horizontal_boundary_weight},
        {"observed_reference_edges", edgeNames(edges)},
        {"missing_paper_edges", missing},
        {"curvature_estimated", curved},
        {"curvature", model.curvature},
        {"skew", model.skew},
        {"focal_px", model.focal},
        {"camera_translation", {model.translation[0], model.translation[1], model.translation[2]}},
        {"camera_rotation", {rotation_vector[0], rotation_vector[1], rotation_vector[2]}},
        {"principal", {model.principal.x, model.principal.y}},
        {"bend_rate", model.bend_rate},
        {"radial_distortion", model.radial},
        {"text_residual_median_px", quantileOrNull(line_errors, .5)},
        {"text_residual_p95_px", quantileOrNull(line_errors, .95)},
        {"fit_success", fit.success},
        {"confidence", fit.has_vertical_evidence
                           ? "perspective constrained by horizontal and vertical guides"
                           : "orientation only"},
        {"limitations",
         curved
             ? Json::array()
             : Json::array({"Curvature is not estimated from sparse or nearly straight text."})}};
}

struct ReliefConstraints {
    Points points;
    std::vector<int> line_ids, axes;
    std::vector<double> targets;
    std::vector<uint8_t> validation_mask;
    int next_line_id = 0;
    void append(const Points &line, int axis, double target) {
        points.insert(points.end(), line.begin(), line.end());
        line_ids.insert(line_ids.end(), line.size(), next_line_id++);
        axes.insert(axes.end(), line.size(), axis);
        targets.insert(targets.end(), line.size(), target);
        for (std::size_t i = 0; i < line.size(); ++i)
            validation_mask.push_back(i % 4 == 2);
    }
};

ReliefConstraints reliefConstraints(const PageModel &model, const CameraObservations &camera,
                                    DocumentEvidence &evidence) {
    const auto &observed = camera.observed;
    const auto &reference = camera.reference;
    const auto &content_top = reference.content_top;
    ReliefConstraints constraints;
    const bool border_only = observed.printed_edges.size() == 4;
    for (const auto &row : observed.text)
        constraints.append(row, 1, nan);
    for (const auto &rule : observed.rules) {
        constraints.append(rule.points, rule.orientation, nan);
        evidence.reference_lines.push_back(rule);
    }
    for (const auto &margin : observed.block_margins) {
        constraints.append(margin.points, 0, nan);
        evidence.reference_lines.push_back(margin);
    }
    if (!content_top.empty()) {
        constraints.append(content_top, 1, nan);
        evidence.reference_lines.push_back({"decorative_content_top", 1, content_top});
    }
    int frame_segment_index = 0;
    for (const auto &row : reference.frame_segments) {
        constraints.append(row, 1, nan);
        evidence.reference_lines.push_back(
            {"frame_segment_" + std::to_string(++frame_segment_index), 1, row});
    }
    const auto &bounds = model.music_bounds;
    const std::map<std::string, double> side_targets{
        {"left", bounds[0]}, {"right", bounds[2]}, {"top", bounds[1]}, {"bottom", bounds[3]}};
    for (const auto &[side, points] : reference.edges) {
        const bool fold_side = reference.reliable_fold_sides && isVerticalSide(side);
        constraints.append(reference.uses_physical_edges && !fold_side && !observed.text.empty()
                               ? detail::evenlySampled(points, 24)
                               : points,
                           isVerticalSide(side) ? 0 : 1, side_targets.at(side));
    }
    if (border_only) {
        const auto outer = edgeBounds(observed.printed_edges);
        int frame = 0;
        for (std::size_t i = 1; i < observed.borders.size(); ++i) {
            const auto inner = edgeBounds(observed.borders[i]);
            const bool contained = inner.x > outer.x && inner.y > outer.y &&
                                   inner.x + inner.width < outer.x + outer.width &&
                                   inner.y + inner.height < outer.y + outer.height;
            if (!contained || inner.area() < outer.area() * .5)
                continue;
            ++frame;
            for (const auto &[side, points] : observed.borders[i]) {
                const int axis = isVerticalSide(side) ? 0 : 1;
                const auto segments = splitPrintedLine(points, axis);
                if (segments.size() != 1 || segments.front().size() != points.size())
                    continue;
                const double target = flatMedian(model, points, axis);
                if (std::abs(target - side_targets.at(side)) * camera.reference_width < 1.)
                    continue;
                constraints.append(points, axis, target);
                evidence.reference_lines.push_back(
                    {"inset_frame_" + std::to_string(frame) + "_" + side, axis, points});
            }
        }
    }
    int panel = 0;
    for (const auto &frame : reference.inset_frames) {
        ++panel;
        for (const auto &[side, points] : frame) {
            const int axis = isVerticalSide(side) ? 0 : 1;
            const double target = flatMedian(model, points, axis);
            constraints.append(points, axis, target);
            evidence.reference_lines.push_back(
                {"printed_panel_" + std::to_string(panel) + "_" + side, axis, points});
        }
    }
    return constraints;
}

bool improvesFrame(const PageModel &ordinary, const PageModel &candidate,
                   const CameraObservations &camera) {
    const auto &observed = camera.observed;
    const double scale = camera.reference_width;
    const auto before = textRowDeviations(ordinary, observed.text, scale);
    const auto after = textRowDeviations(candidate, observed.text, scale);
    if (before.size() != after.size() ||
        (!before.empty() && (quantile(after, .5) > quantile(before, .5) + .1 ||
                             quantile(after, .95) > quantile(before, .95) + .15)))
        return false;
    double initial = 0., corrected = 0.;
    for (const auto &line : observed.dotted_frame) {
        const auto deviation = [&](const PageModel &model) {
            auto v = finiteValues(pointCoordinates(model.inverse(line.points), line.orientation));
            if (v.size() != line.points.size())
                return std::numeric_limits<double>::infinity();
            return quantile(absoluteDeviations(v, median(v)), .90) * scale;
        };
        const double a = deviation(ordinary), b = deviation(candidate);
        if (!std::isfinite(a) || !std::isfinite(b) || b > a + .5)
            return false;
        initial += a;
        corrected += b;
    }
    return corrected < .85 * initial;
}

void reportGeometry(PageModel &model, const std::vector<Points> &text, const Edges &edges,
                    double width) {
    const auto line_errors = textRowDeviations(model, text, width);
    model.diagnostics["text_residual_median_px"] = quantileOrNull(line_errors, .5);
    model.diagnostics["text_residual_p95_px"] = quantileOrNull(line_errors, .95);
    if (!model.height_grid.empty()) {
        model.diagnostics["curvature_estimated"] = true;
        model.diagnostics["confidence"] =
            "camera projection plus one shared 3D mesh; held-out geometry improves";
        model.diagnostics["limitations"] = {
            "Shallow crinkles use material coordinates with bounded metric strain.",
            "One image does not uniquely determine physical crinkle depth; residual bends can "
            "remain."};
    }
    model.diagnostics["reference_edge_residuals"] = Json::object();
    for (const auto &[side, points] : edges) {
        auto values =
            finiteValues(pointCoordinates(model.inverse(points), isVerticalSide(side) ? 0 : 1));
        for (double &v : values)
            v *= width;
        model.diagnostics["reference_edge_residuals"][side] = {
            {"p05_p95_range_px", detail::finiteInterpolatedQuantile(values, .95) -
                                     detail::finiteInterpolatedQuantile(values, .05)},
            {"observed_range_px", range(values)}};
    }
}

void refineAndReport(PageModel &model, DocumentEvidence &evidence, const cv::Mat &gray,
                     const ReliefConstraints &constraints, const CameraObservations &camera,
                     std::optional<bool> crinkled, const FitCheckpoint &checkpoint) {
    const auto &observed = camera.observed;
    const auto &reference = camera.reference;
    const auto &text = observed.text;
    const auto &edges = reference.edges;
    const bool border_only = observed.printed_edges.size() == 4;
    if (!observed.projecting_frame.empty()) {
        const auto r = observed.projecting_frame;
        model.diagnostics["projecting_frame"] = {r.x, r.y, r.width, r.height};
    }
    model.diagnostics["glyph_stem_guide_count"] = observed.stems.size();
    model.diagnostics["text_block_margin_guide_count"] = observed.block_margins.size();
    model.diagnostics["aligned_block_guide_count"] = observed.aligned_blocks.size();
    model.diagnostics["ornament_box_guide_count"] = observed.ornaments.size();
    model.diagnostics["decorative_content_top_points"] = reference.content_top.size();
    model.diagnostics["additional_reference_line_count"] = evidence.reference_lines.size();

    if (crinkled.value_or(true)) {
        model = fitRelief(model, constraints.points, constraints.line_ids, constraints.axes,
                          camera.size, constraints.targets, constraints.validation_mask,
                          crinkled.value_or(false), checkpoint);
        auto lines = text;
        std::vector<int> orientations(lines.size(), 1);
        if (!reference.uses_physical_edges || reference.reliable_fold_sides)
            for (const auto &[side, points] : edges) {
                if (reference.uses_physical_edges && !isVerticalSide(side))
                    continue;
                lines.push_back(points);
                orientations.push_back(isVerticalSide(side) ? 0 : 1);
            }
        for (const auto &line : evidence.reference_lines) {
            lines.push_back(line.points);
            orientations.push_back(line.orientation);
        }
        auto ordinary =
            refineDocumentAlignment(model, lines, orientations, camera.size, checkpoint);
        const auto &frame = observed.dotted_frame;
        if (frame.size() >= 2) {
            auto framed =
                refineFrameAlignment(model, frame[0].points, frame[1].points, text, camera.size);
            if (framed.diagnostics.contains("frame_alignment")) {
                for (const auto &row : frame) {
                    lines.push_back(row.points);
                    orientations.push_back(row.orientation);
                }
                auto candidate =
                    refineDocumentAlignment(framed, lines, orientations, camera.size, checkpoint);
                if (improvesFrame(ordinary, candidate, camera)) {
                    ordinary = std::move(candidate);
                }
            }
        }
        if (frame.empty() && !border_only && text.size() >= 3)
            if (auto corrected = refineRuledExamples(ordinary, gray, text))
                ordinary = std::move(*corrected);
        if (frame.empty() && text.size() >= 8 && !ordinary.diagnostics.contains("ruled_examples"))
            if (auto candidate = refinePanelRules(ordinary, gray, lines, orientations))
                ordinary = std::move(*candidate);
        if (border_only && frame.empty())
            if (auto candidate =
                    detail::refinePrintedBorder(ordinary, edges, lines, orientations, camera.size))
                ordinary = std::move(*candidate);
        model = std::move(ordinary);
    }
    if (model.diagnostics.contains("frame_alignment") ||
        (observed.physical_rectangle && observed.dotted_frame.size() >= 3)) {
        const auto &frame = observed.dotted_frame;
        evidence.reference_lines.insert(evidence.reference_lines.end(), frame.begin(), frame.end());
        model.diagnostics["additional_reference_line_count"] = evidence.reference_lines.size();
    }
    evidence.reference_lines.insert(evidence.reference_lines.end(), observed.compact_guides.begin(),
                                    observed.compact_guides.end());
    evidence.reference_lines.insert(evidence.reference_lines.end(), observed.stems.begin(),
                                    observed.stems.end());
    model.diagnostics["crinkle_mode"] =
        crinkled ? (*crinkled ? "enabled" : "disabled") : "automatic";
    model.diagnostics["relief_evidence"] =
        border_only ? "printed border" : "text and visible boundaries";
    if (border_only)
        model.diagnostics["text_validation_before"] = {
            {"median_px", model.diagnostics["text_residual_median_px"]},
            {"p95_px", model.diagnostics["text_residual_p95_px"]}};
    reportGeometry(model, text, edges, camera.reference_width);
}

void panelAspect(PageModel &model, const std::vector<Edges> &frames, cv::Size frame,
                 cv::Point2d center) {
    if (frames.size() < 2 || model.height_scale != 1. || model.curvature != 0.)
        return;
    std::vector<double> scales, focals;
    const double extent = std::max(frame.width, frame.height);
    for (const auto &panel : frames) {
        std::map<std::string, cv::Vec3d> lines;
        for (const auto &[side, points] : panel) {
            const bool vertical = isVerticalSide(side);
            if (points.size() < 12 ||
                range(pointCoordinates(points, vertical ? 1 : 0)) < .10 * extent)
                continue;
            const auto fit = robustLine(points, vertical ? 0 : 1);
            if (quantile(absoluteDeviations(fit.error), .9) > .0012 * extent)
                continue;
            const double c = fit.intercept - fit.slope * fit.center;
            lines[side] = vertical ? cv::Vec3d{-1., fit.slope, c} : cv::Vec3d{fit.slope, -1., c};
        }
        if (lines.size() != 4)
            continue;
        const auto meet = [&](const char *a, const char *b) {
            const auto v = lines.at(a).cross(lines.at(b));
            if (std::abs(v[2]) < 1e-9)
                return cv::Point2d(nan, nan);
            return cv::Point2d(v[0], v[1]) / v[2] - center;
        };
        const auto u = meet("left", "right"), v = meet("top", "bottom");
        const double square = -u.dot(v);
        if (!(square > .42 * extent * extent && square < 3.24 * extent * extent))
            continue;
        const double focal = std::sqrt(square);
        const auto ray = [&](const char *a, const char *b) {
            const auto p = meet(a, b);
            return cv::Vec3d(p.x, p.y, focal);
        };
        const auto a = ray("left", "top"), b = ray("right", "top");
        const auto c = ray("left", "bottom"), d = ray("right", "bottom");
        const auto n = a.cross(d);
        const double across = b.cross(d).dot(c), down = c.cross(d).dot(b);
        if (!(std::abs(across) > 1e-6 && std::abs(down) > 1e-6))
            continue;
        const double w = cv::norm((n.dot(c) / across) * b - a);
        const double h = cv::norm((n.dot(b) / down) * c - a);
        const double dx =
            flatMedian(model, panel.at("right"), 0) - flatMedian(model, panel.at("left"), 0);
        const double dy =
            flatMedian(model, panel.at("bottom"), 1) - flatMedian(model, panel.at("top"), 1);
        if (!(dx > 0. && dy > 0. && w > 0. && h > 0.))
            continue;
        const double scale = dx * h / (dy * w);
        if (scale > .76 && scale < 1.3) {
            scales.push_back(scale);
            focals.push_back(focal);
        }
    }
    if (scales.size() < 2 || range(focals) > .12 * median(focals) || range(scales) > .035 ||
        std::abs(1. - median(scales)) < .065)
        return;
    model.height_scale = median(scales);
    model.diagnostics["height_scale"] = model.height_scale;
    model.diagnostics["panel_aspect"] = {{"focal_px", focals}, {"height_ratios", scales}};
}

void documentAspect(PageModel &model, cv::Size frame, cv::Point2d center) {
    const double extent = std::max(frame.width, frame.height);
    if (model.height_scale != 1. || model.focal < 1.8 * extent || std::abs(model.curvature) > .15 ||
        std::abs(model.slope(0.)) > .05 || std::abs(model.slope(-.3)) > .1 ||
        std::abs(model.slope(.3)) > .1)
        return;
    const auto ray = [&](int axis, double focal) {
        const auto &r = model.rotation;
        return cv::Vec3d{r(0, axis) * model.focal + (model.principal.x - center.x) * r(2, axis),
                         r(1, axis) * model.focal + (model.principal.y - center.y) * r(2, axis),
                         r(2, axis) * focal};
    };
    const auto axes = [&](double focal) {
        const auto u = ray(0, focal), v = ray(1, focal);
        const double w = cv::norm(u), h = cv::norm(v);
        return std::pair{std::log(h / w), std::abs(u.dot(v)) / (w * h)};
    };
    const double skew = axes(model.focal).second;
    const auto [short_lens, short_skew] = axes(.9 * extent);
    const auto [long_lens, long_skew] = axes(1.5 * extent);
    if (!(skew > .03 && std::max(short_skew, long_skew) < std::min(.05, .7 * skew) &&
          short_lens * long_lens > 0. && std::abs(long_lens) > .06 && std::abs(short_lens) < .36))
        return;
    model.height_scale = std::exp(.5 * (short_lens + long_lens));
    model.diagnostics["height_scale"] = model.height_scale;
    model.diagnostics["document_aspect"] = {
        {"focal_bounds_px", {.9 * extent, 1.5 * extent}},
        {"height_range", {std::exp(short_lens), std::exp(long_lens)}}};
}

void fitSparsePrint(DocumentFit &fit, const cv::Mat &image, const FitCheckpoint &checkpoint) {
    auto &[model, evidence] = fit;
    const auto &edges = evidence.physical_page_edges;
    const auto &text = evidence.text_baselines;
    if (text.size() < 2 || text.size() > 7 || edges.size() != 1 ||
        isVerticalSide(edges.begin()->first) || evidence.reference_lines.size() > 1)
        return;
    const auto &edge = edges.begin()->second;
    if (edge.size() < 10 || range(pointCoordinates(edge, 0)) < .65 * image.cols)
        return;
    const double paper = robustLine(edge).slope;
    for (const auto &guide : evidence.reference_lines)
        if (guide.orientation != 0 || guide.points.size() < 5 ||
            std::abs(robustLine(guide.points, 0).slope + paper) > .06)
            return;
    Points group;
    std::vector<double> slopes;
    double width = 0.;
    for (const auto &row : text) {
        if (row.size() < 3)
            return;
        group.insert(group.end(), row.begin(), row.end());
        slopes.push_back(robustLine(row).slope);
        width = std::max(width, range(pointCoordinates(row, 0)));
    }
    const auto xs = pointCoordinates(group, 0), ys = pointCoordinates(group, 1);
    if (range(xs) > .3 * image.cols || range(ys) > .15 * image.rows ||
        std::abs(median(slopes) - paper) < .035)
        return;
    const cv::Rect box(cvRound(*std::min_element(xs.begin(), xs.end())),
                       cvRound(*std::min_element(ys.begin(), ys.end())), cvRound(range(xs)),
                       cvRound(range(ys)));
    const auto region = box & cv::Rect({}, image.size());
    if (region.empty())
        return;
    const auto background = cv::mean(image(region));
    cv::Mat mask;
    cv::inRange(image, cv::Scalar::all(0),
                cv::Scalar::all(.4 * std::max({background[0], background[1], background[2]})),
                mask);
    cv::bitwise_not(mask, mask);
    DocumentObservations observed;
    for (auto &row : detectTextRows(mask)) {
        if (row.size() < 12)
            continue;
        const double span = range(pointCoordinates(row, 0));
        if (span < std::max(1.4 * width, .15 * image.cols))
            continue;
        const auto line = robustLine(row);
        if (std::abs(line.slope - paper) > .025 ||
            std::abs(robustLine(model.inverse(row)).slope) < .03)
            return;
        if (detail::robustSigma(line.error) > .004 * span)
            return;
        observed.text.push_back(std::move(row));
    }
    if (observed.text.empty())
        return;
    observed.physical_edges = edges;
    observed.rules = evidence.reference_lines;
    DocumentReference reference;
    reference.name = evidence.reference_boundary;
    reference.edges = edges;
    reference.uses_physical_edges = true;
    reference.horizontal_boundary_weight = .1;
    CameraObservations camera(observed, reference, image.size());
    const detail::FitCheckpoints check(checkpoint);
    CameraFit plane;
    try {
        plane = fitCamera(camera, check, true);
        if (!plane.success || plane.model.rotation(2, 2) < .97 ||
            std::abs(robustLine(plane.model.inverse(edge)).slope) > .025)
            return;
        for (const auto &row : observed.text)
            if (std::abs(robustLine(plane.model.inverse(row)).slope) > .008)
                return;
        describeFit(plane, camera);
    } catch (const Error &) {
        return;
    }
    plane.model.diagnostics["inclined_cluster_rows"] = text.size();
    model = std::move(plane.model);
    evidence.text_baselines = std::move(observed.text);
}

} // namespace

namespace detail {
void requireGray(const cv::Mat &gray) {
    if (gray.empty() || gray.type() != CV_8UC1)
        throw std::invalid_argument("document analysis requires an 8-bit grayscale image");
}
} // namespace detail

namespace {
Points isolatedBaseline(const cv::Mat &gray) {
    cv::Mat ink;
    cv::threshold(gray, ink, 150., 255., cv::THRESH_BINARY_INV);
    const auto area = cv::boundingRect(ink);
    if (area.height < .009 * gray.rows || area.height > .04 * gray.rows ||
        area.width < .07 * gray.cols || area.width > .45 * gray.cols ||
        area.width < 4. * area.height || area.x < .05 * gray.cols ||
        area.br().x > .95 * gray.cols || area.y < .05 * gray.rows || area.br().y > .32 * gray.rows)
        return {};
    cv::Mat labels, stats, centers;
    const int n = cv::connectedComponentsWithStats(ink(area), labels, stats, centers);
    Points line;
    int tall = 0, short_letters = 0;
    for (int i = 1; i < n; ++i) {
        const auto *r = stats.ptr<int>(i);
        const cv::Rect box(area.x + r[0], area.y + r[1], r[2], r[3]);
        if (box.height < .52 * area.height)
            continue;
        if (box.width > 1.6 * box.height || box.width < .14 * box.height ||
            r[4] < .085 * box.area() || r[4] > .87 * box.area())
            return {};
        tall += box.height >= .8 * area.height;
        short_letters += box.height < .72 * area.height;
        line.emplace_back(box.x + .5 * box.width, box.br().y);
    }
    if (tall < 2 || short_letters < 2 || line.size() < 6 || line.size() > 24)
        return {};
    std::sort(line.begin(), line.end(), [](const auto &a, const auto &b) { return a.x < b.x; });
    const auto slope = robustLine(line).slope;
    if (std::abs(slope) < .006 || std::abs(slope) > .06 ||
        line.back().x - line.front().x < .8 * area.width)
        return {};
    std::vector<double> offsets;
    for (const auto &p : line)
        offsets.push_back(p.y - slope * p.x);
    if (range(offsets) > std::max(2.5, .062 * area.height))
        return {};
    return line;
}
} // namespace

std::optional<DocumentFit> detail::fitIsolatedHeading(const cv::Mat &gray,
                                                      const FitCheckpoint &checkpoint) {
    if (gray.cols < 160 || gray.rows < 160)
        return std::nullopt;
    const cv::Rect center(gray.cols / 4, gray.rows / 3, gray.cols / 2, gray.rows / 3);
    cv::Mat ink, labels, stats, centroids;
    cv::GaussianBlur(gray(center), ink, {3, 3}, 0.);
    const double paper = cv::mean(ink)[0];
    if (paper < 95.)
        return std::nullopt;
    cv::threshold(ink, ink, .68 * paper, 255., cv::THRESH_BINARY_INV);
    if (cv::countNonZero(ink) > .02 * center.area())
        return std::nullopt;
    const int n = cv::connectedComponentsWithStats(ink, labels, stats, centroids);
    std::vector<cv::Rect> letters;
    std::vector<double> heights;
    for (int i = 1; i < n; ++i) {
        const auto *row = stats.ptr<int>(i);
        const cv::Rect box(row[0] + center.x, row[1] + center.y, row[2], row[3]);
        if (box.height < std::max(8., gray.rows * .0035) || row[4] < 12)
            continue;
        if (box.height > .03 * gray.rows || box.width > 1.6 * box.height ||
            box.width < .16 * box.height || row[4] < .09 * box.area() ||
            row[4] > .85 * box.area() || letters.size() >= 24)
            return std::nullopt;
        letters.push_back(box);
        heights.push_back(box.height);
    }
    const auto fitTitle = [&](const char *name, std::vector<Points> rows,
                              std::vector<Points> baselines) {
        DocumentObservations observed;
        observed.text = std::move(rows);
        DocumentReference reference;
        reference.name = name;
        const CameraObservations camera(observed, reference, gray.size());
        auto fit = fitCamera(camera, FitCheckpoints(checkpoint));
        describeFit(fit, camera);
        DocumentEvidence evidence{std::move(baselines), {}, {}, reference.name, {}};
        return DocumentFit{std::move(fit.model), std::move(evidence)};
    };
    if (letters.empty() && paper > 240.) {
        const auto line = isolatedBaseline(gray);
        if (line.empty())
            return std::nullopt;
        return fitTitle("isolated baseline", {line}, {line});
    }
    if (letters.size() < 7)
        return std::nullopt;
    std::sort(letters.begin(), letters.end(),
              [](const auto &a, const auto &b) { return a.x < b.x; });
    const double height = median(heights);
    const double base =
        std::max_element(letters.begin(), letters.end(), [](const auto &a, const auto &b) {
            return a.y < b.y;
        })->y;
    Points top, bottom, above;
    for (const auto &box : letters) {
        const double x = box.x + .5 * box.width;
        if (box.y < base - height) {
            if (box.y < base - 4. * height || box.height < .45 * height ||
                box.height > 1.1 * height)
                return std::nullopt;
            above.emplace_back(x, box.br().y);
        } else {
            if (std::abs(box.height - height) > .12 * height ||
                (!top.empty() && x - top.back().x > 2. * height))
                return std::nullopt;
            top.emplace_back(x, box.y);
            bottom.emplace_back(x, box.br().y);
        }
    }
    if (top.size() < 5 || above.size() < 2 || above.size() > 5)
        return std::nullopt;
    const double middle = .5 * (top.front().x + top.back().x);
    const double span = top.back().x - top.front().x;
    if (span < std::max(.05 * gray.cols, 3.5 * height) ||
        std::abs(middle - .5 * gray.cols) > .12 * gray.cols ||
        std::abs(.5 * (above.front().x + above.back().x) - middle) > .12 * span ||
        above.back().x - above.front().x > .7 * span)
        return std::nullopt;
    const double slope = .5 * (robustLine(top).slope + robustLine(bottom).slope);
    if (std::abs(slope) > .08)
        return std::nullopt;
    for (const auto *row : {&above, &top, &bottom}) {
        std::vector<double> offsets;
        for (const auto &p : *row)
            offsets.push_back(p.y - slope * p.x);
        if (range(offsets) > std::max(2.5, .10 * height))
            return std::nullopt;
    }
    return fitTitle("isolated heading", {top, bottom}, {above, bottom});
}

void detail::fitMixedDirections(DocumentFit &fit, const cv::Mat &image,
                                const FitCheckpoint &checkpoint) {
    auto &[model, evidence] = fit;
    const auto &text = evidence.text_baselines;
    const auto &guides = evidence.reference_lines;
    if (image.type() != CV_8UC3 || std::min(image.cols, image.rows) < 900 ||
        evidence.reference_boundary != "paper edges" || evidence.page_edges.size() > 2 ||
        (!model.height_grid.empty() && cv::norm(model.height_grid, cv::NORM_INF) > 0.) ||
        model.curvature != 0.)
        return;
    if (guides.size() <= 1) {
        fitSparsePrint(fit, image, checkpoint);
        return;
    }
    if (text.size() < 5 || guides.size() < 10)
        return;
    std::vector<double> headings;
    for (const auto &row : text)
        if (row.size() >= 6 && row.back().x - row.front().x > .12 * image.cols)
            headings.push_back(robustLine(row).slope);
    if (headings.size() < 4 || range(headings) < .045)
        return;
    for (const auto &line : guides)
        if (line.name.find("glyph_stem_") != 0)
            return;
    auto edges = chromaticOutline(image, text);
    if (edges.empty())
        return;
    DocumentObservations observed;
    observed.physical_edges = edges;
    DocumentReference reference;
    reference.name = evidence.reference_boundary;
    reference.edges = edges;
    reference.uses_physical_edges = true;
    CameraObservations camera(observed, reference, image.size());
    const FitCheckpoints check(checkpoint);
    CameraFit plane;
    try {
        plane = fitCamera(camera, check);
        if (plane.model.focal < .5 * camera.focal || plane.model.focal > 2.5 * camera.focal)
            plane = fitCamera(camera, check, true);
    } catch (const Error &) {
        return;
    }
    if (!plane.success)
        return;
    const auto &candidate = plane.model;
    const auto error = [&](const PageModel &m) {
        double worst = 0.;
        for (const auto &[side, points] : edges)
            worst = std::max(
                worst, std::abs(robustLine(m.inverse(points), isVerticalSide(side) ? 0 : 1).slope));
        return worst;
    };
    if (!(error(candidate) < .012 && error(model) > .035))
        return;
    std::vector<double> tilted;
    for (const auto &row : text) {
        const auto flat = candidate.inverse(row);
        const double slope = robustLine(flat).slope;
        if (std::abs(slope) < .018)
            observed.text.push_back(row);
        else if (std::abs(slope) > .04)
            tilted.push_back(slope);
    }
    if (observed.text.size() < 2 || tilted.size() < 3 || robustSigma(tilted) > .015)
        return;
    const double slant = median(tilted);
    int aligned = 0, oblique = 0;
    for (const auto &guide : guides) {
        const double slope = robustLine(candidate.inverse(guide.points), 0).slope;
        aligned += std::abs(slope) < .02;
        oblique += std::abs(slope + slant) < .02;
    }
    if (aligned < 4 || oblique < 4)
        return;
    describeFit(plane, camera);
    plane.model.diagnostics["mixed_print_directions"] = {
        {"aligned_rows", observed.text.size()}, {"inclined_rows", tilted.size()}, {"slope", slant}};
    model = std::move(plane.model);
    evidence = {std::move(observed.text), edges, std::move(edges), reference.name, {}};
}

void detail::refineSheetOutline(DocumentFit &fit, const cv::Mat &image, const cv::Mat &gray,
                                std::optional<bool> crinkled, const FitCheckpoint &checkpoint) {
    auto &model = fit.first;
    const auto &evidence = fit.second;
    const auto &text = evidence.text_baselines;
    if (text.size() >= 3 && model.curvature == 0. &&
        !model.diagnostics.contains("mixed_print_directions")) {
        const auto sheet = scanBedSheet(image);
        const auto skew = [&](const PageModel &surface) {
            double worst = 0.;
            const auto &points = sheet->boundary;
            const auto count = points.size() / 4;
            for (int i = 0; i < 4; ++i) {
                const auto start = points.begin() + i * count;
                const auto edge =
                    robustLine(surface.inverse(Points(start, start + count)), i % 2 ? 0 : 1);
                const double bow =
                    quantile(absoluteDeviations(edge.error), .95) * surface.pixel_scale / gray.cols;
                worst = std::max({worst, std::abs(edge.slope), 10. * bow});
            }
            return worst;
        };
        const auto initial = sheet ? skew(model) : 0.;
        const auto rim = [&] {
            if (evidence.reference_boundary != "paper edges" ||
                !model.diagnostics.value("physical_rectangle_fallback", false) ||
                model.rotation(2, 2) >= .88)
                return false;
            const auto scan = scannedArtwork(gray);
            return scan && scan->diagnostics.value("scanner_rim", false);
        };
        if (initial > .019 || rim()) {
            DocumentObservations rows;
            std::vector<double> slopes;
            for (const auto &row : text) {
                if (row.size() < 5 || range(pointCoordinates(row, 0)) < .095 * gray.cols)
                    continue;
                const auto line = robustLine(row);
                if (std::abs(line.slope) > .025 ||
                    (sheet && quantile(absoluteDeviations(line.error), .85) > .002 * gray.cols))
                    continue;
                rows.text.push_back(row);
                slopes.push_back(line.slope);
            }
            if (rows.text.size() >= 3 &&
                (sheet ? quantile(absoluteDeviations(slopes, median(slopes)), .7) < .007
                       : range(slopes) < .012)) {
                DocumentReference reference;
                reference.name = "scan baselines";
                const CameraObservations camera(rows, reference, gray.size());
                try {
                    auto plane = fitCamera(camera, FitCheckpoints(checkpoint));
                    describeFit(plane, camera);
                    if (!sheet || skew(plane.model) < .7 * initial) {
                        plane.model.diagnostics[sheet ? "scan_bed_sheet" : "scanned_artwork"] =
                            true;
                        fit = {std::move(plane.model),
                               {std::move(rows.text), {}, {}, reference.name, {}}};
                        return;
                    }
                } catch (const Error &) {
                }
            }
        }
    }
    const bool sparse =
        text.size() >= 2 && text.size() <= 5 && evidence.page_edges.size() <= 1 &&
        evidence.reference_lines.size() <= 2 &&
        std::all_of(evidence.reference_lines.begin(), evidence.reference_lines.end(),
                    [](const auto &line) { return line.name.find("traced_printed_rule_") == 0; });
    if (evidence.reference_boundary != "paper edges" || (!sparse && text.size() < 4) ||
        !model.diagnostics.is_object() || model.diagnostics.contains("mixed_print_directions") ||
        (!sparse && model.curvature != 0.) ||
        (evidence.page_edges.size() >= 3 &&
         !model.diagnostics.value("physical_rectangle_fallback", false)))
        return;
    DocumentObservations observed;
    for (const auto &line : evidence.reference_lines) {
        if (line.name.find("glyph_stem_") == 0)
            observed.stems.push_back(line);
        else if (line.name.find("text_block_") == 0)
            observed.block_margins.push_back(line);
        else if (!sparse)
            return;
    }
    if (!sparse && observed.stems.size() < 10)
        return;
    const auto hull = measuredSheet(image, text, 0, sparse);
    if (hull.empty())
        return;
    auto &edges = observed.physical_edges;
    const std::array<std::string, 4> sides{"top", "right", "bottom", "left"};
    for (int i = 0; i < 4; ++i) {
        auto &points = edges[sides[i]];
        const cv::Point2d a = hull[i], b = hull[(i + 1) % 4];
        for (int j = 0; j <= 80; ++j)
            points.push_back(a + (b - a) * (j / 80.));
    }
    const auto disagreement = [&](const PageModel &m) {
        double worst = 0.;
        for (const auto &[name, line] : edges) {
            const auto flat = m.inverse(line);
            if (!std::all_of(flat.begin(), flat.end(),
                             [](auto p) { return std::isfinite(p.x) && std::isfinite(p.y); }))
                return std::numeric_limits<double>::infinity();
            const auto side = robustLine(flat, isVerticalSide(name) ? 0 : 1);
            worst = std::max(worst, std::abs(side.slope));
        }
        return worst;
    };
    const double initial = disagreement(model);
    if (!std::isfinite(initial) || initial < .015)
        return;
    observed.physical_rectangle = true;
    for (const auto &row : text) {
        if (sparse && (row.size() < 5 || range(pointCoordinates(row, 0)) < .18 * image.cols))
            continue;
        observed.text.push_back(row);
    }
    if (observed.text.empty())
        return;
    DocumentReference reference;
    reference.edges = edges;
    reference.name = evidence.reference_boundary;
    reference.uses_physical_edges = true;
    reference.horizontal_boundary_weight = .1;
    if (sparse)
        reference.boundary_weight = .1;
    const CameraObservations camera(observed, reference, image.size());
    const FitCheckpoints check(checkpoint);
    CameraFit plane;
    try {
        plane = fitCamera(camera, check, sparse);
        if (!sparse &&
            (plane.model.focal < .5 * camera.focal || plane.model.focal > 2.5 * camera.focal))
            plane = fitCamera(camera, check, true);
    } catch (const Error &) {
        return;
    }
    if (!plane.success)
        return;
    describeFit(plane, camera);
    DocumentEvidence fresh{text, edges, edges, reference.name, {}};
    auto &candidate = plane.model;
    if (sparse) {
        for (const auto &row : observed.text)
            if (std::abs(robustLine(candidate.inverse(row)).slope) > .012)
                return;
    } else {
        const auto constraints = reliefConstraints(candidate, camera, fresh);
        refineAndReport(candidate, fresh, gray, constraints, camera, crinkled, checkpoint);
    }
    const double corrected = disagreement(candidate);
    if (!(corrected < std::min(.012, .45 * initial)))
        return;
    const auto before = textRowDeviations(model, observed.text, model.pixel_scale);
    const auto after = textRowDeviations(candidate, observed.text, candidate.pixel_scale);
    if (before.empty() || before.size() != after.size())
        return;
    const double change = median(after) - median(before);
    const double tail = quantile(after, .95) - quantile(before, .95);
    if (tail > .35 || (change > .12 && !(sparse && change < .25 && tail < 0.)))
        return;
    if (sparse)
        candidate.diagnostics["complete_sheet"] = true;
    candidate.diagnostics["measured_sheet"] = {{"slope_before", initial},
                                               {"slope_after", corrected}};
    fit = {std::move(candidate), std::move(fresh)};
}

void detail::alignPairedFrame(DocumentFit &fit, const cv::Mat &image,
                              const FitCheckpoint &checkpoint) {
    auto &[model, evidence] = fit;
    const auto &edges = evidence.page_edges;
    const auto &text = evidence.text_baselines;
    const int unit = std::min(image.cols, image.rows);
    if (unit < 900 || image.type() != CV_8UC3 || edges.size() != 4 ||
        !model.diagnostics.value("physical_rectangle_fallback", false) ||
        evidence.reference_boundary != "paper edges" || !model.height_grid.empty() ||
        !evidence.reference_lines.empty() || text.size() >= 8)
        return;
    const auto before = textRowDeviations(model, text, model.pixel_scale);
    if (!before.empty() && quantile(before, .9) < .003 * unit)
        return;
    std::vector<Points> lines;
    std::vector<int> axes;
    std::string unpaired;
    for (const auto &[side, points] : edges) {
        if (points.size() < 16)
            return;
        const bool vertical = isVerticalSide(side);
        const int direction = side == "left" || side == "top" ? 1 : -1;
        auto paired = pairedFrameEdge(image, points, vertical, direction, false);
        axes.push_back(vertical ? 0 : 1);
        if (paired.size() < .75 * points.size()) {
            if (!unpaired.empty())
                return;
            unpaired = side;
            lines.push_back(points);
            continue;
        }
        cv::Vec4f line;
        cv::fitLine(paired, line, cv::DIST_HUBER, 0., .01, .01);
        Points inliers;
        for (const auto &p : paired)
            if (std::abs((p.x - line[2]) * line[1] - (p.y - line[3]) * line[0]) < .003 * unit)
                inliers.emplace_back(p);
        if (inliers.size() < .72 * points.size() ||
            range(pointCoordinates(inliers, 1 - axes.back())) < .55 * unit)
            return;
        lines.push_back(std::move(inliers));
    }
    auto candidate = refineDocumentAlignment(model, lines, axes, image.size(), checkpoint);
    if (candidate.height_grid.empty())
        return;
    const auto &check = candidate.diagnostics.at("document_line_alignment");
    if (check.at("selected_validation_rms_px").get<double>() >
        .65 * check.at("base_validation_rms_px").get<double>())
        return;
    const auto after = textRowDeviations(candidate, text, model.pixel_scale);
    if (before.size() != after.size() ||
        (!before.empty() &&
         (median(after) > median(before) + .5 || quantile(after, .9) > quantile(before, .9) + .75)))
        return;
    candidate.diagnostics["paired_frame_alignment"] = {
        {"supported_sides", unpaired.empty() ? 4 : 3}, {"unpaired_side", unpaired}};
    reportGeometry(candidate, text, edges, model.pixel_scale);
    model = std::move(candidate);
}

std::vector<Points> detail::alignedTextBand(const std::vector<Points> &rows, double width) {
    std::vector<LineFit> lines;
    for (const auto &row : rows)
        lines.push_back(row.size() < 6 ? LineFit{} : robustLine(row));
    std::vector<Points> best;
    for (const auto &anchor : lines) {
        std::vector<Points> group;
        std::vector<double> xs;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto &row = rows[i];
            const auto &line = lines[i];
            if (row.size() < 6 || std::abs(line.slope - anchor.slope) > .009 ||
                std::abs(line.intercept - anchor.intercept) > .08 * width ||
                quantile(absoluteDeviations(line.error), .9) > .0015 * width)
                continue;
            const auto [left, right] = horizontalExtent(row);
            if (right - left < width * .075)
                continue;
            xs.push_back(left);
            xs.push_back(right);
            group.push_back(row);
        }
        if (group.size() >= 3 && group.size() > best.size() && range(xs) >= width * .55)
            best = std::move(group);
    }
    return best;
}

static void refineFoldedSheet(PageModel &model, const CameraObservations &camera, cv::Size frame,
                              cv::Point2d origin, const cv::Mat &gray, std::optional<bool> crinkled,
                              const FitCheckpoint &checkpoint) {
    const auto &ref = camera.reference;
    const auto &obs = camera.observed;
    if (frame.width < 1.45 * gray.cols || frame.height != gray.rows ||
        model.focal > .27 * camera.focal || !ref.reliable_fold_sides || !ref.uses_physical_edges ||
        ref.edges.size() != 4 || !ref.inset_frames.empty() || !ref.frame_segments.empty() ||
        !obs.rules.empty() || !obs.stems.empty() || obs.text.size() < 4 || obs.text.size() > 14)
        return;
    const double width = camera.reference_width;
    const auto edgeError = [&](const PageModel &fit) {
        const auto errors = physicalHorizontalErrors(fit, ref.edges, width);
        return std::max(errors[0], errors[1]);
    };
    const double initial = edgeError(model);
    if (!std::isfinite(initial) || initial < width * .01)
        return;
    auto rows = detail::alignedTextBand(obs.text, width);
    if (rows.empty() || rows.size() * 2 < obs.text.size() || rows.size() == obs.text.size())
        return;
    const auto before = textRowDeviations(model, rows, width);
    if (median(before) < 1.)
        return;
    auto subset = obs;
    subset.text = std::move(rows);
    auto reference = ref;
    reference.horizontal_boundary_weight = 1.;
    CameraObservations full(subset, reference, gray.size());
    full.principal = cv::Point2d(.5 * frame.width, .5 * frame.height) - origin;
    full.focal = std::max(frame.width, frame.height);
    const detail::FitCheckpoints check(checkpoint);
    CameraFit fit;
    try {
        fit = fitCamera(full, check);
    } catch (const Error &) {
        return;
    }
    auto &candidate = fit.model;
    if (candidate.focal < full.focal * .60 || candidate.focal > full.focal * 1.75)
        return;
    describeFit(fit, full);
    DocumentEvidence evidence{subset.text, ref.edges, obs.physical_edges, ref.name, {}};
    const auto constraints = reliefConstraints(candidate, full, evidence);
    refineAndReport(candidate, evidence, gray, constraints, full, crinkled, checkpoint);
    const double corrected = edgeError(candidate);
    const auto after = textRowDeviations(candidate, subset.text, width);
    if (!(corrected < .70 * initial) || before.size() != after.size() ||
        median(after) > .55 * median(before) || quantile(after, .9) > .7 * quantile(before, .9))
        return;
    const auto old_rows = textRowDeviations(model, obs.text, width);
    const auto new_rows = textRowDeviations(candidate, obs.text, width);
    if (new_rows.size() != old_rows.size() || median(new_rows) > median(old_rows) ||
        quantile(new_rows, .95) > quantile(old_rows, .95) + .5)
        return;
    auto spread = candidate;
    spread.principal += origin;
    spread.rebuild();
    if (!wholeFrameVisible(spread, frame))
        return;
    reportGeometry(candidate, obs.text, ref.edges, width);
    candidate.diagnostics["folded_sheet_alignment"] = {{"printed_rows", subset.text.size()},
                                                       {"edge_before_px", initial},
                                                       {"edge_after_px", corrected},
                                                       {"median_before_px", median(before)},
                                                       {"median_after_px", median(after)}};
    model = std::move(candidate);
}

static DocumentFit fitDocumentWithFolds(const cv::Mat &gray, std::optional<bool> crinkled,
                                        const Edges &fold_edges, const FitCheckpoint &checkpoint,
                                        TextScript script, cv::Size frame = {},
                                        cv::Point2d origin = {}) {
    const detail::FitCheckpoints check(checkpoint);
    check();
    requireGray(gray);
    const auto observed = gatherObservations(gray, fold_edges, check, script);
    check();
    const auto reference = chooseReference(observed, fold_edges, gray);
    const CameraObservations camera(observed, reference, gray.size());
    auto fit = fitCamera(camera, check);
    describeFit(fit, camera);
    DocumentEvidence evidence{
        observed.text, reference.edges, observed.physical_edges, reference.name, {}};
    const auto constraints = reliefConstraints(fit.model, camera, evidence);
    refineAndReport(fit.model, evidence, gray, constraints, camera, crinkled, checkpoint);
    if (frame.empty())
        frame = gray.size();
    refineFoldedSheet(fit.model, camera, frame, origin, gray, crinkled, checkpoint);
    if (camera.has_opposite_sides && observed.text.size() >= 3 &&
        fit.model.focal > 2.7 * camera.focal)
        documentAspect(fit.model, frame, cv::Point2d(frame.width * .5, frame.height * .5) - origin);
    else if (!camera.has_opposite_sides && observed.text.size() >= 3)
        panelAspect(fit.model, reference.inset_frames, frame,
                    cv::Point2d(frame.width * .5, frame.height * .5) - origin);
    fit.model.diagnostics["measured_fold_guide_count"] = fold_edges.size();
    return {std::move(fit.model), std::move(evidence)};
}

DocumentFit fitDocument(const cv::Mat &gray, std::optional<bool> crinkled,
                        const FitCheckpoint &checkpoint, TextScript script) {
    return fitDocumentWithFolds(gray, crinkled, {}, checkpoint, script);
}

namespace {
bool alignedColumns(std::vector<cv::Rect2d> columns, cv::Size size) {
    if (columns.size() < 3)
        return false;
    std::sort(columns.begin(), columns.end(),
              [](const auto &a, const auto &b) { return a.x < b.x; });
    const auto &first = columns.front();
    if (columns.back().br().x - first.x < .78 * size.width || first.y < .06 * size.height)
        return false;
    for (std::size_t i = 1; i < columns.size(); ++i) {
        const auto &column = columns[i];
        if (std::abs(column.x - columns[i - 1].br().x) > .055 * first.width ||
            std::abs(column.width - first.width) > .1 * first.width ||
            std::abs(column.y - first.y) > .03 * first.height ||
            std::abs(column.br().y - first.br().y) > .03 * first.height)
            return false;
    }
    return true;
}
std::vector<cv::Rect> documentRegions(const cv::Mat &gray, bool force) {
    const int h = gray.rows, w = gray.cols;
    std::vector<cv::Rect2d> candidates;
    for (const auto &edges : printedBorders(gray, {}, .18))
        candidates.push_back(edgeBounds(edges));
    const auto borders = candidates.size();
    cv::Mat smooth, light, labels, stats, centroids;
    detail::gaussianBlur(gray, smooth, {0, 0}, std::max(2., w * .002));
    cv::threshold(smooth, light, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    int count = cv::connectedComponentsWithStats(light, labels, stats, centroids);
    for (int i = 1; i < count; ++i) {
        int x = stats.at<int>(i, cv::CC_STAT_LEFT), y = stats.at<int>(i, cv::CC_STAT_TOP),
            width = stats.at<int>(i, cv::CC_STAT_WIDTH),
            height = stats.at<int>(i, cv::CC_STAT_HEIGHT),
            area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (width > w * .18 && height > h * .55 && area > h * w * .12 &&
            area > double(width) * height * .55)
            candidates.emplace_back(x, y, width - 1, height - 1);
    }
    if (!force && candidates.size() >= borders + 3 &&
        alignedColumns({candidates.begin() + borders, candidates.end()}, gray.size()))
        return {};
    double best_area = 0.;
    int split_x = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i)
        for (std::size_t j = i + 1; j < candidates.size(); ++j) {
            auto left = candidates[i], right = candidates[j];
            if (right.x < left.x)
                std::swap(left, right);
            if (left.x + left.width >= right.x)
                continue;
            double overlap =
                std::min(left.y + left.height, right.y + right.height) - std::max(left.y, right.y);
            if (overlap < std::min(left.height, right.height) * .6)
                continue;
            if (!force &&
                (std::min(left.width, right.width) / std::max(left.width, right.width) < .55 ||
                 std::min(left.height, right.height) / std::max(left.height, right.height) < .65))
                continue;
            const double area = left.area() + right.area();
            if (area > best_area) {
                best_area = area;
                split_x = roundedPixel((left.x + left.width + right.x) / 2.);
            }
        }
    if (best_area <= 0.)
        return {};
    return {{0, 0, split_x, h}, {split_x, 0, w - split_x, h}};
}
void translatePoints(Points &points, cv::Point2d offset) {
    for (auto &point : points)
        point += offset;
}
} // namespace

DocumentFit fitDocumentRegion(const cv::Mat &gray, const cv::Rect &region,
                              std::optional<bool> crinkled, const FitCheckpoint &checkpoint,
                              TextScript script) {
    if (checkpoint)
        checkpoint();
    if (region.empty() || (region & cv::Rect({}, gray.size())) != region)
        throw std::invalid_argument("document page region must lie within the photograph");
    Edges folds;
    if (region.x > 0) {
        auto points = measuredFoldGuide(gray, region.x, 1);
        if (!points.empty())
            folds.emplace("left", std::move(points));
    }
    if (region.br().x < gray.cols) {
        auto points = measuredFoldGuide(gray, region.br().x, -1);
        if (!points.empty())
            folds.emplace("right", std::move(points));
    }
    cv::Rect observed_region = region;
    for (const auto &[side, points] : folds) {
        const auto bounds = std::minmax_element(points.begin(), points.end(),
                                                [](auto a, auto b) { return a.x < b.x; });
        const int first = std::max(0, static_cast<int>(std::floor(bounds.first->x)) - 3);
        const int last = std::min(gray.cols, static_cast<int>(std::ceil(bounds.second->x)) + 4);
        if (side == "left" && first < observed_region.x) {
            observed_region.width += observed_region.x - first;
            observed_region.x = first;
        }
        if (side == "right" && last > observed_region.br().x)
            observed_region.width = last - observed_region.x;
    }
    const cv::Point2d offset(observed_region.x, observed_region.y);
    for (auto &[side, points] : folds)
        translatePoints(points, -offset);
    auto result = fitDocumentWithFolds(gray(observed_region), crinkled, folds, checkpoint, script,
                                       gray.size(), offset);
    auto &[model, evidence] = result;
    model.principal += offset;
    model.rebuild();
    model.diagnostics["principal"] = {model.principal.x, model.principal.y};
    model.diagnostics["source_region"] = {observed_region.x, observed_region.y,
                                          observed_region.br().x, observed_region.br().y};
    for (auto &row : evidence.text_baselines)
        translatePoints(row, offset);
    for (auto &line : evidence.reference_lines)
        translatePoints(line.points, offset);
    for (Edges *edges : {&evidence.page_edges, &evidence.physical_page_edges})
        for (auto &[name, points] : *edges)
            translatePoints(points, offset);
    if (!wholeFrameVisible(model, gray.size()))
        throw Error("a document-page projection cannot cover the complete photograph");
    if (evidence.text_baselines.size() < 2 && evidence.physical_page_edges.size() < 3) {
        Points samples;
        for (double y : {.1, .5, .9})
            for (double x : {.1, .5, .9})
                samples.emplace_back(region.x + region.width * x, region.y + region.height * y);
        const auto stretches = detail::minimumStretches(model, model.inverse(samples));
        const auto [least, most] = std::minmax_element(stretches.begin(), stretches.end());
        if (!(*least > 0.) || *most > detail::kEdgeOnSpread * *least)
            throw InsufficientDocumentGeometry(
                "the visible boundaries do not support the change in page scale");
    }
    return result;
}

std::vector<DocumentFit> fitDocumentPages(const cv::Mat &gray, std::optional<int> page_count,
                                          std::optional<bool> crinkled,
                                          const FitCheckpoint &checkpoint,
                                          const DocumentRegionFallback &fallback,
                                          TextScript script) {
    if (checkpoint)
        checkpoint();
    if (page_count && *page_count != 1 && *page_count != 2)
        throw std::invalid_argument("page_count must be 1, 2 or absent");
    const auto regions =
        page_count == 1 ? std::vector<cv::Rect>{} : documentRegions(gray, page_count == 2);
    if (!regions.empty()) {
        std::vector<std::optional<DocumentFit>> candidates(regions.size());
        std::vector<std::string> failures(regions.size());
        std::vector<std::exception_ptr> region_insufficient(regions.size()),
            region_failed(regions.size()), region_rethrow(regions.size());
        detail::parallelTasks(static_cast<int>(regions.size()), [&](int index) {
            try {
                candidates[index] =
                    fitDocumentRegion(gray, regions[index], crinkled, checkpoint, script);
            } catch (const InsufficientDocumentGeometry &) {
                region_insufficient[index] = std::current_exception();
            } catch (const Error &error) {
                if (!fallback)
                    region_rethrow[index] = std::current_exception();
                else {
                    region_failed[index] = std::current_exception();
                    failures[index] = error.message().english();
                }
            }
        });
        std::exception_ptr insufficient, failed;
        std::size_t supported = 0;
        for (std::size_t index = 0; index < regions.size(); ++index) {
            if (region_rethrow[index])
                std::rethrow_exception(region_rethrow[index]);
            if (candidates[index])
                ++supported;
            if (!insufficient && region_insufficient[index])
                insufficient = region_insufficient[index];
            if (!failed && region_failed[index])
                failed = region_failed[index];
        }
        if (supported == regions.size() || (supported && fallback)) {
            std::vector<DocumentFit> fitted;
            for (std::size_t index = 0; index < regions.size(); ++index) {
                if (checkpoint)
                    checkpoint();
                if (!candidates[index]) {
                    candidates[index] = DocumentFit{fallback(regions[index]), {}};
                    if (!failures[index].empty())
                        candidates[index]->first.diagnostics["document_fit_failure"] =
                            failures[index];
                }
                candidates[index]->first.diagnostics["page_side"] = index == 0 ? "left" : "right";
                fitted.push_back(std::move(*candidates[index]));
            }
            return fitted;
        }
        if (page_count == 2 && failed)
            std::rethrow_exception(failed);
        if (page_count == 2 && insufficient)
            std::rethrow_exception(insufficient);
    }
    if (page_count == 2)
        throw InsufficientDocumentGeometry(
            "could not identify two reliable document page rectangles");
    return {fitDocument(gray, crinkled, checkpoint, script)};
}

NonMusicFlatness nonMusicFlatness(const PageModel &model, const std::vector<NonMusicLine> &lines,
                                  cv::Size image_size) {
    NonMusicFlatness flatness;
    double total = 0.;
    for (const auto &line : lines) {
        const int along = line.vertical ? 1 : 0;
        const double length = range(pointCoordinates(line.points, along));
        if (line.points.size() < 3 || !(length > 0.) || !(line.weight > 0.))
            continue;
        std::vector<cv::Point2f> flat;
        for (const auto &point : model.inverse(line.points))
            if (std::isfinite(point.x) && std::isfinite(point.y))
                flat.emplace_back(point);
        double bow = 1., lean = 0.;
        if (flat.size() >= 3 && flat.size() * 2 >= line.points.size()) {
            cv::Vec4f fitted;
            cv::fitLine(flat, fitted, cv::DIST_L2, 0., .01, .01);
            const cv::Point2d direction(fitted[0], fitted[1]), origin(fitted[2], fitted[3]);
            std::vector<double> offsets, positions;
            for (const auto &point : flat) {
                const cv::Point2d relative = cv::Point2d(point) - origin;
                offsets.push_back(std::abs(relative.cross(direction)));
                positions.push_back(relative.dot(direction));
            }
            const double flat_length = range(positions);
            if (flat_length > 0.) {
                bow = std::min(1., quantile(offsets, .9) / flat_length);
                if (line.level)
                    lean = std::atan2(std::abs(coordinate(direction, 1 - along)),
                                      std::abs(coordinate(direction, along)));
            }
        }
        const double weight = line.weight * length;
        flatness.bow += weight * bow;
        flatness.lean += weight * lean;
        total += weight;
        ++flatness.lines;
    }
    if (total > 0.) {
        flatness.bow /= total;
        flatness.lean /= total;
        flatness.support = total / std::hypot(image_size.width, image_size.height);
    }
    return flatness;
}
} // namespace dewarper
