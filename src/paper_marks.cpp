#include "statistics.hpp"
#include "connected_components.hpp"
#include "page_support.hpp"
#include "fold_material.hpp"
#include "dewarper/paper_detection.hpp"
#include "detection_spatial_index.hpp"
#include "gpu_analysis.hpp"
#include "paper_marks.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace dewarper {
namespace {
using Points = std::vector<cv::Point2d>;
using json = nlohmann::json;
using detail::componentBox;
using detail::filledPolygonMask;
using detail::grayscale;
using detail::nearestPixel;
using detail::roundedPolygon;
using detail::sampleContours;
cv::Point2d componentCentroid(const cv::Mat &centers, int label) {
    return {centers.at<double>(label, 0), centers.at<double>(label, 1)};
}

struct InkEvidence {
    cv::Mat normalized;
    cv::Mat ink;
    std::vector<double> paper_samples;
    double paper_brightness = 0.;
    bool light_ink = false;
    double noise = 0., ink_threshold = 0., fine_threshold = 0.;
};
InkEvidence extractInk(const cv::Mat &gray, const cv::Mat &allowed, const cv::Rect &paper_bounds) {
    InkEvidence result;
    auto &paper_samples = result.paper_samples;
    int sampling_step = std::max(1, std::min(gray.rows, gray.cols) / 128);
    const auto samplePaper = [&] {
        paper_samples.clear();
        for (int y = 0; y < gray.rows; y += sampling_step)
            for (int x = 0; x < gray.cols; x += sampling_step)
                if (allowed.at<uchar>(y, x))
                    paper_samples.push_back(gray.at<uchar>(y, x));
    };
    samplePaper();
    if (paper_samples.size() < 64 && sampling_step > 1) {
        sampling_step = 1;
        samplePaper();
    }
    const double paper_brightness = detail::sortedInterpolatedQuantileOrZero(paper_samples, .65);
    result.paper_brightness = paper_brightness;
    const int diameter =
        std::max(5, cvRound(std::min(paper_bounds.width, paper_bounds.height) / 100.)) | 1;
    const bool light_ink =
        paper_brightness < 110. &&
        detail::sortedInterpolatedQuantileOrZero(paper_samples, .998) > paper_brightness + 60.;
    result.light_ink = light_ink;
    cv::Mat normalized, background, contrast, ink, blurred, edge_contrast;
    if (light_ink)
        cv::bitwise_not(gray, normalized);
    else
        normalized = gray;
    detail::morphologyEx(normalized, background, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {diameter, diameter}));
    cv::subtract(background, normalized, contrast);
    detail::gaussianBlur(normalized, blurred, {0, 0},
                         std::max(1., std::min(paper_bounds.width, paper_bounds.height) / 800.));
    cv::subtract(blurred, normalized, edge_contrast);
    cv::Mat noise_smooth, noise_difference, fine_ink;
    detail::gaussianBlur(normalized, noise_smooth, {0, 0}, .8);
    cv::absdiff(normalized, noise_smooth, noise_difference);
    std::vector<double> noise_samples, background_lift_samples;
    for (int y = 0; y < gray.rows; y += sampling_step)
        for (int x = 0; x < gray.cols; x += sampling_step)
            if (allowed.at<uchar>(y, x)) {
                noise_samples.push_back(noise_difference.at<uchar>(y, x));
                background_lift_samples.push_back(contrast.at<uchar>(y, x));
            }
    const double noise = detail::sortedInterpolatedQuantileOrZero(noise_samples, .5) / .6745;
    const double ink_threshold =
        std::max(7., detail::sortedInterpolatedQuantileOrZero(background_lift_samples, .5) +
                         std::max(5., noise * 6.));
    const double fine_threshold = std::max(3., noise * 4.);
    cv::threshold(contrast, ink, ink_threshold, 255, cv::THRESH_BINARY);
    cv::threshold(edge_contrast, fine_ink, fine_threshold, 255, cv::THRESH_BINARY);
    cv::bitwise_or(ink, fine_ink, ink);
    cv::bitwise_and(ink, allowed, ink);
    result.normalized = normalized;
    result.ink = ink;
    result.noise = noise;
    result.ink_threshold = ink_threshold;
    result.fine_threshold = fine_threshold;
    return result;
}
int excludeEdgeOcclusions(const cv::Mat &image, const cv::Mat &allowed, const cv::Mat &distance,
                          const cv::Rect &paper_bounds, cv::Mat &ink) {
    int excluded_occlusions = 0;
    const cv::Mat occlusions =
        warmOcclusions(image, allowed, distance, paper_bounds, &excluded_occlusions);
    if (excluded_occlusions)
        ink.setTo(0, occlusions);
    return excluded_occlusions;
}
std::vector<cv::Rect> peripheralTraces(const cv::Mat &ink, const cv::Rect &paper_bounds,
                                       double resolution) {
    std::vector<cv::Rect> traces;
    for (const bool vertical : {false, true}) {
        cv::Mat joined, edge_labels, edge_stats, edge_centers;
        const int length = std::max(7, cvRound(100 * resolution)) | 1;
        const int thickness = std::max(3, cvRound(5 * resolution)) | 1;
        detail::morphologyEx(
            ink, joined, cv::MORPH_CLOSE,
            cv::Mat::ones(vertical ? length : thickness, vertical ? thickness : length, CV_8U));
        const int edge_count =
            detail::connectedComponentsWithStats(joined, edge_labels, edge_stats, edge_centers);
        for (int label = 1; label < edge_count; ++label) {
            const cv::Rect box = componentBox(edge_stats, label);
            const double across = vertical ? box.width : box.height;
            const double along = vertical ? box.height : box.width;
            const double page_along = vertical ? paper_bounds.height : paper_bounds.width;
            const double position =
                vertical ? (box.x + box.width / 2. - paper_bounds.x) / paper_bounds.width
                         : (box.y + box.height / 2. - paper_bounds.y) / paper_bounds.height;
            const double filled = edge_stats.at<int>(label, cv::CC_STAT_AREA) / double(box.area());
            if (along > page_along * .20 && across < along * .18 && filled < .25 &&
                (position < .18 || position > .82))
                traces.push_back(box);
        }
    }
    return traces;
}
int rejectIsolatedSpecks(int count, const cv::Mat &statistics, const cv::Mat &centers,
                         const cv::Mat &normalized, double resolution, double stock_brightness,
                         std::vector<bool> &accepted) {
    int rejected = 0;
    const double neighbor_radius = resolution * 35.;
    detail::DetectionSpatialIndex neighbors_by_position(neighbor_radius);
    for (int label = 1; label < count; ++label)
        if (accepted[label])
            neighbors_by_position.add(label, componentCentroid(centers, label));
    for (int label = 1; label < count; ++label) {
        if (!accepted[label])
            continue;
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        const cv::Rect box = componentBox(statistics, label);
        if (area >= resolution * resolution * 9. ||
            std::max(box.width, box.height) >= resolution * 8.)
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        bool nearby_letter = false;
        int neighbors = 0;
        const cv::Rect2d neighborhood(center.x - neighbor_radius, center.y - neighbor_radius,
                                      neighbor_radius * 2., neighbor_radius * 2.);
        for (const auto other_index : neighbors_by_position.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other == label || !accepted[other])
                continue;
            if (cv::norm(center - componentCentroid(centers, other)) <= neighbor_radius) {
                ++neighbors;
                nearby_letter = nearby_letter || statistics.at<int>(other, cv::CC_STAT_AREA) >=
                                                     resolution * resolution * 6.;
            }
        }
        if (nearby_letter || neighbors >= 2)
            continue;
        double darkest = 255.;
        cv::minMaxLoc(normalized(box), &darkest, nullptr);
        if (darkest > stock_brightness * .25) {
            accepted[label] = false;
            ++rejected;
        }
    }
    return rejected;
}
int rejectMarginMarks(int count, const cv::Mat &statistics, const cv::Mat &centers,
                      const cv::Mat &labels, const cv::Mat &normalized, const cv::Mat &distance,
                      const cv::Rect &paper_bounds, double resolution, double stock_brightness,
                      double touch_limit, std::vector<bool> &accepted) {
    const double band =
        std::max(resolution * 20., .08 * std::min(paper_bounds.width, paper_bounds.height));
    const double substantial = resolution * resolution * 9.;
    std::vector<double> darkness;
    for (int label = 1; label < count; ++label) {
        if (!accepted[label] || statistics.at<int>(label, cv::CC_STAT_AREA) < substantial)
            continue;
        double darkest = 255.;
        cv::minMaxLoc(normalized(componentBox(statistics, label)), &darkest, nullptr);
        darkness.push_back(darkest);
    }
    const double faint_limit =
        darkness.size() >= 8
            ? stock_brightness -
                  .5 * (stock_brightness - detail::sortedInterpolatedQuantileOrZero(darkness, .5))
            : stock_brightness * .85;
    const double neighbor_radius = resolution * 35.;
    detail::DetectionSpatialIndex neighbors_by_position(neighbor_radius);
    for (int label = 1; label < count; ++label)
        if (accepted[label] && statistics.at<int>(label, cv::CC_STAT_AREA) >= substantial)
            neighbors_by_position.add(label, componentCentroid(centers, label));
    int rejected = 0;
    for (int label = 1; label < count; ++label) {
        if (!accepted[label])
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        if (distance.at<float>(nearestPixel(center, distance.size())) > band)
            continue;
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        double darkest = 255.;
        cv::minMaxLoc(normalized(box), &darkest, nullptr);
        const bool faint = darkest > faint_limit || area < substantial;
        const bool vertical_side =
            std::min(center.x - paper_bounds.x, paper_bounds.br().x - center.x) <
            std::min(center.y - paper_bounds.y, paper_bounds.br().y - center.y);
        const double along = vertical_side ? box.height : box.width,
                     across = std::max(1, vertical_side ? box.width : box.height);
        const bool line_like =
            std::max(box.width, box.height) > 5. * std::max(1, std::min(box.width, box.height)) ||
            along > 3.5 * across;
        const bool thin =
            area <= .3 * box.area() && std::max(box.width, box.height) >= 8. * resolution;
        float nearest = std::numeric_limits<float>::infinity();
        if (touch_limit >= 0.)
            for (int y = box.y; y < box.y + box.height; ++y)
                for (int x = box.x; x < box.x + box.width; ++x)
                    if (labels.at<int>(y, x) == label)
                        nearest = std::min(nearest, distance.at<float>(y, x));
        const bool touching = nearest <= touch_limit && area < resolution * resolution * 400.;
        if (!faint && !line_like && !touching && !thin)
            continue;
        int neighbors = 0, aligned = 0;
        const bool letter = !touching && !faint && box.height >= 9. * resolution &&
                            box.height <= 100. * resolution && box.width <= 1.6 * box.height;
        const double radius =
            letter ? std::max(neighbor_radius, box.height * 2.5) : neighbor_radius;
        const cv::Rect2d neighborhood(center.x - radius, center.y - radius, radius * 2.,
                                      radius * 2.);
        for (const auto other_index : neighbors_by_position.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other == label || !accepted[other])
                continue;
            const auto delta = center - componentCentroid(centers, other);
            if (cv::norm(delta) <= neighbor_radius)
                ++neighbors;
            if (!letter || std::abs(delta.x) > radius || std::abs(delta.x) < box.height * .25)
                continue;
            const auto peer = componentBox(statistics, other);
            if (std::abs(peer.y - box.y) < box.height * .18 &&
                std::abs(peer.br().y - box.br().y) < box.height * .18 &&
                peer.width <= 1.6 * box.height)
                ++aligned;
        }
        if ((!line_like && neighbors >= 2) || aligned >= 2)
            continue;
        accepted[label] = false;
        ++rejected;
    }
    return rejected;
}
cv::Mat printLikeMarks(const cv::Mat &ink, const cv::Mat &normalized, double stock_brightness,
                       double resolution, int *count,
                       const detail::MarkComponents *precomputed = nullptr) {
    cv::Mat result = cv::Mat::zeros(ink.size(), CV_8U);
    *count = 0;
    detail::MarkComponents measured;
    if (!precomputed)
        precomputed = &(measured = detail::markComponents(ink));
    const cv::Mat &labels = precomputed->labels, &statistics = precomputed->statistics,
                  &centers = precomputed->centers;
    const int components = precomputed->count;
    const double glyph = resolution * resolution * 9.;
    const double dark_limit = stock_brightness * .6;
    std::vector<uchar> darkest_by_label(components, 255);
    for (int y = 0; y < labels.rows; ++y) {
        const auto *lp = labels.ptr<int>(y);
        const auto *np = normalized.ptr<uchar>(y);
        for (int x = 0; x < labels.cols; ++x)
            if (const int label = lp[x])
                if (np[x] < darkest_by_label[label])
                    darkest_by_label[label] = np[x];
    }
    std::vector<bool> candidate(components, false);
    const double neighbor_radius = resolution * 35.;
    detail::DetectionSpatialIndex neighbors_by_position(neighbor_radius);
    for (int label = 1; label < components; ++label) {
        if (statistics.at<int>(label, cv::CC_STAT_AREA) < glyph ||
            darkest_by_label[label] > dark_limit)
            continue;
        candidate[label] = true;
        neighbors_by_position.add(label, componentCentroid(centers, label));
    }
    std::vector<uchar> keep(components, 0);
    for (int label = 1; label < components; ++label) {
        if (!candidate[label])
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        int neighbors = 0;
        const cv::Rect2d neighborhood(center.x - neighbor_radius, center.y - neighbor_radius,
                                      neighbor_radius * 2., neighbor_radius * 2.);
        for (const auto other_index : neighbors_by_position.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other != label &&
                cv::norm(center - componentCentroid(centers, other)) <= neighbor_radius)
                ++neighbors;
        }
        if (neighbors < 3)
            continue;
        keep[label] = 255;
        ++*count;
    }
    if (*count > 0)
        detail::parallelChunks(labels.rows, 64, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *lp = labels.ptr<int>(y);
                auto *rp = result.ptr<uchar>(y);
                for (int x = 0; x < labels.cols; ++x)
                    rp[x] = keep[lp[x]];
            }
        });
    return result;
}
int rejectEdgeFleckLines(int count, const cv::Mat &centers, const cv::Rect &paper_bounds,
                         double resolution, std::vector<bool> &accepted) {
    int rejected = 0;
    for (int side = 0; side < 4; ++side) {
        const bool vertical = side % 2 == 0;
        const bool lower = side < 2;
        const double edge_origin = vertical ? paper_bounds.x : paper_bounds.y;
        const double across_span = vertical ? paper_bounds.width : paper_bounds.height;
        const double along_span = vertical ? paper_bounds.height : paper_bounds.width;
        std::vector<cv::Point2f> edge_marks;
        std::vector<int> edge_labels;
        for (int label = 1; label < count; ++label) {
            if (!accepted[label])
                continue;
            const auto center = cv::Point2f(float(centers.at<double>(label, 0)),
                                            float(centers.at<double>(label, 1)));
            const double position = ((vertical ? center.x : center.y) - edge_origin) / across_span;
            if (lower ? position < .18 : position > .82) {
                edge_marks.push_back(center);
                edge_labels.push_back(label);
            }
        }
        if (edge_marks.size() < 8)
            continue;
        cv::Vec4f line;
        cv::fitLine(edge_marks, line, cv::DIST_HUBER, 0., .01, .01);
        if (std::abs(vertical ? line[0] : line[1]) > .18)
            continue;
        std::vector<double> distances, positions;
        for (auto center : edge_marks) {
            distances.push_back(
                std::abs((center.x - line[2]) * line[1] - (center.y - line[3]) * line[0]));
            positions.push_back(vertical ? center.y : center.x);
        }
        std::vector<double> coherent_positions;
        for (std::size_t i = 0; i < distances.size(); ++i)
            if (distances[i] <= resolution * 15.)
                coherent_positions.push_back(positions[i]);
        if (coherent_positions.size() < edge_marks.size() * .70 ||
            detail::sortedInterpolatedQuantileOrZero(coherent_positions, .95) -
                    detail::sortedInterpolatedQuantileOrZero(coherent_positions, .05) <
                along_span * .25 ||
            detail::sortedInterpolatedQuantileOrZero(distances, .5) > resolution * 5.)
            continue;
        for (std::size_t i = 0; i < edge_labels.size(); ++i)
            if (distances[i] <= resolution * 15.) {
                accepted[edge_labels[i]] = false;
                ++rejected;
            }
    }
    return rejected;
}
bool onlyBlankArtifacts(int count, const cv::Mat &statistics, const std::vector<bool> &accepted,
                        const cv::Mat &distance, const PaperOutline &paper,
                        const cv::Rect &paper_bounds, double resolution) {
    std::vector<cv::Point2d> interior_marks;
    bool substantial_mark = false;
    const double edge_guard = std::max(paper.uncertainty_px * 4.,
                                       std::min(paper_bounds.width, paper_bounds.height) * .08);
    for (int label = 1; label < count; ++label) {
        if (!accepted[label])
            continue;
        const cv::Rect box = componentBox(statistics, label);
        const cv::Point center(box.x + box.width / 2, box.y + box.height / 2);
        if (distance.at<float>(center) <= edge_guard)
            continue;
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area >= resolution * resolution * 2.)
            interior_marks.emplace_back(center);
        substantial_mark =
            substantial_mark || (std::max(box.width, box.height) >= resolution * 30. &&
                                 area >= resolution * resolution * 150.);
    }
    bool compact_cluster = false;
    for (auto center : interior_marks) {
        int nearby = 0;
        for (auto other : interior_marks)
            nearby += cv::norm(center - other) < resolution * 35.;
        compact_cluster = compact_cluster || nearby >= 4;
    }
    return !substantial_mark && !compact_cluster;
}
} // namespace

namespace detail {
Points sampleContours(const cv::Mat &mask) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    Points samples;
    for (const auto &contour : contours)
        for (std::size_t i = 0; i < contour.size(); ++i) {
            const cv::Point2d first = contour[i], second = contour[(i + 1) % contour.size()];
            const int steps = std::max(1, int(std::ceil(cv::norm(second - first) / 4.)));
            for (int step = 0; step < steps; ++step)
                samples.push_back(first + (second - first) * (double(step) / steps));
        }
    return samples;
}
} // namespace detail

PrintedContent detectPrintedContent(const cv::Mat &image, const PaperOutline &paper,
                                    bool blank_page_hint) {
    const auto gray = grayscale(image);
    const auto polygon = roundedPolygon(paper.boundary);
    if (polygon.size() < 3)
        throw PaperAreaNotFound("content cropping requires a target-paper area");
    cv::Mat allowed = filledPolygonMask(gray.size(), polygon);
    const auto measured_polygon = roundedPolygon(paper.content_boundary);
    if (measured_polygon.size() >= 3) {
        const cv::Mat measured = filledPolygonMask(gray.size(), measured_polygon);
        cv::bitwise_and(allowed, measured, allowed);
    }
    const auto paper_bounds = cv::boundingRect(polygon) & cv::Rect({}, gray.size());
    if (paper_bounds.empty())
        throw PaperAreaNotFound("the target paper lies outside the image");

    auto evidence = extractInk(gray, allowed, paper_bounds);
    const cv::Mat &normalized = evidence.normalized;
    cv::Mat &ink = evidence.ink;
    const bool light_ink = evidence.light_ink;
    const double stock_brightness =
        light_ink ? 255. - evidence.paper_brightness : evidence.paper_brightness;

    const cv::Mat distance = detail::edgeDistance(allowed);
    int excluded_occlusions = 0;
    if (image.channels() == 3)
        excluded_occlusions = excludeEdgeOcclusions(image, allowed, distance, paper_bounds, ink);

    cv::Mat labels, statistics, centers;
    const int count = detail::connectedComponentsWithStats(ink, labels, statistics, centers);
    const double resolution =
        std::max(1., std::min(paper_bounds.width, paper_bounds.height) / 1600.);
    const bool bilevel = !evidence.paper_samples.empty() &&
                         std::all_of(evidence.paper_samples.begin(), evidence.paper_samples.end(),
                                     [](double value) { return value == 0. || value == 255.; });
    const int minimum_area = bilevel ? 1 : std::max(2, cvRound(resolution * resolution));
    std::vector<cv::Rect> peripheral_traces;
    if (blank_page_hint)
        peripheral_traces = peripheralTraces(ink, paper_bounds, resolution);
    const double edge_band = std::max(
        {2., resolution * 2., paper.uncertainty_px * 3.,
         std::min(paper_bounds.width, paper_bounds.height) * (blank_page_hint ? .035 : .025)});
    std::vector<int> boundary_counts(count, 0);
    for (int y = 0; y < labels.rows; ++y) {
        const auto *lp = labels.ptr<int>(y);
        const auto *dp = distance.ptr<float>(y);
        for (int x = 0; x < labels.cols; ++x)
            if (const int label = lp[x])
                if (dp[x] <= edge_band)
                    ++boundary_counts[label];
    }
    std::vector<bool> accepted(count, false);
    int marks = 0, rejected_edges = 0, rejected_holes = 0;
    for (int label = 1; label < count; ++label) {
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        const cv::Rect box = componentBox(statistics, label);
        if (area < minimum_area)
            continue;
        const int boundary_pixels = boundary_counts[label];
        const int component_pixels = area;
        const bool long_edge =
            box.height > paper_bounds.height * .15 || box.width > paper_bounds.width * .15;
        const cv::Point center(box.x + box.width / 2, box.y + box.height / 2);
        const bool peripheral_fragment =
            std::any_of(peripheral_traces.begin(), peripheral_traces.end(), [&](const auto &trace) {
                return trace.contains(center) && box.width <= trace.width &&
                       box.height <= trace.height;
            });
        const double relative_x = (center.x - paper_bounds.x) / double(paper_bounds.width);
        const double relative_y = (center.y - paper_bounds.y) / double(paper_bounds.height);
        const bool sparse_curve = area < box.area() * .25;
        const bool peripheral_crease =
            blank_page_hint && sparse_curve &&
            (((relative_x < .18 || relative_x > .82) && box.height > paper_bounds.height * .20 &&
              box.width < box.height * .18) ||
             ((relative_y < .18 || relative_y > .82) && box.width > paper_bounds.width * .20 &&
              box.height < box.width * .18));
        const bool near_physical_edge = boundary_pixels > component_pixels * .60;
        const bool tiny_edge_fragment =
            area < resolution * resolution * (blank_page_hint ? 50. : 25.) &&
            std::max(box.width, box.height) < resolution * 20.;
        const bool narrow_edge_fragment =
            std::max(box.width, box.height) > resolution * 20. &&
            std::min(box.width, box.height) <
                std::max(box.width, box.height) * (blank_page_hint ? .40 : .12);
        double darkest = 255.;
        cv::minMaxLoc(normalized(box), &darkest, nullptr);
        const bool weak_edge_fibre = box.width > box.height * 2. && box.height < resolution * 10. &&
                                     area < resolution * resolution * 70. &&
                                     darkest > stock_brightness * .55;
        const bool fragmented_photo_edge =
            !bilevel && !paper.diagnostics.value("frame_filled", false) && near_physical_edge &&
            (tiny_edge_fragment || narrow_edge_fragment || weak_edge_fibre);
        if ((long_edge && near_physical_edge) || peripheral_fragment || peripheral_crease ||
            fragmented_photo_edge) {
            ++rejected_edges;
            continue;
        }
        const double aspect = double(box.width) / box.height;
        const double solidity = double(area) / box.area();
        const double center_x = box.x + box.width / 2.;
        const bool outer_margin = center_x < paper_bounds.x + paper_bounds.width * .065 ||
                                  center_x > paper_bounds.x + paper_bounds.width * .935;
        const bool punch_hole = outer_margin && aspect > .65 && aspect < 1.5 && solidity > .64 &&
                                box.width >= paper_bounds.width * .009 &&
                                box.width <= paper_bounds.width * .045;
        if (punch_hole) {
            ++rejected_holes;
            continue;
        }
        accepted[label] = true;
        ++marks;
    }
    int rejected_margin_marks = 0;
    if (!bilevel) {
        marks -= rejectIsolatedSpecks(count, statistics, centers, normalized, resolution,
                                      stock_brightness, accepted);
        rejected_margin_marks =
            rejectMarginMarks(count, statistics, centers, labels, normalized, distance,
                              paper_bounds, resolution, stock_brightness,
                              paper.diagnostics.value("frame_filled", false)
                                  ? -1.
                                  : std::max(2., paper.uncertainty_px * 1.5),
                              accepted);
        marks -= rejected_margin_marks;
    }
    bool blank_artifacts_only = false;
    if (blank_page_hint) {
        const int fleck_lines =
            rejectEdgeFleckLines(count, centers, paper_bounds, resolution, accepted);
        marks -= fleck_lines;
        rejected_edges += fleck_lines;
        blank_artifacts_only = onlyBlankArtifacts(count, statistics, accepted, distance, paper,
                                                  paper_bounds, resolution);
        if (blank_artifacts_only) {
            std::fill(accepted.begin(), accepted.end(), false);
            marks = 0;
        }
    }
    detail::parallelChunks(ink.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y)
            for (int x = 0; x < ink.cols; ++x)
                ink.at<uchar>(y, x) = accepted[labels.at<int>(y, x)] ? 255 : 0;
    });
    int foreign_objects = 0, shiny_objects = 0, edge_objects = 0;
    bool traces_only = false;
    cv::Rect content_mark;
    std::optional<detail::MarkComponents> components;
    if (!bilevel && marks) {
        const double paper_bright =
            light_ink ? 255. - detail::sortedInterpolatedQuantileOrZero(evidence.paper_samples, .1)
                      : detail::sortedInterpolatedQuantileOrZero(evidence.paper_samples, .9);
        components = detail::markComponents(ink);
        cv::Mat objects = detail::shinyMarks(normalized, ink, stock_brightness, paper_bright,
                                             cvRound(resolution * resolution * 100.), &*components);
        if (cv::countNonZero(objects)) {
            cv::Mat object_labels;
            shiny_objects = cv::connectedComponents(objects, object_labels, 8) - 1;
        }
        if (!paper.diagnostics.value("frame_filled", false))
            objects |= detail::edgeObjects(ink, allowed, edge_band, &edge_objects, &*components,
                                           &distance);
        if (cv::countNonZero(objects)) {
            cv::Mat object_labels;
            foreign_objects = cv::connectedComponents(objects, object_labels, 8) - 1;
            ink.setTo(0, objects);
            components = detail::markComponents(ink);
        }
        traces_only = detail::tracesOnly(normalized, ink, allowed, stock_brightness, edge_band,
                                         &content_mark, &*components, &distance);
        if (traces_only) {
            ink.setTo(0);
            components.reset();
        }
    }
    json component_bounds = json::array();
    if (!components)
        components = detail::markComponents(ink);
    const int kept = components->count;
    const cv::Mat &kept_statistics = components->statistics;
    marks = kept - 1;
    for (int label = 1; label < kept; ++label) {
        const cv::Rect box = componentBox(kept_statistics, label);
        component_bounds.push_back({box.x, box.y, box.width, box.height,
                                    kept_statistics.at<int>(label, cv::CC_STAT_AREA)});
    }
    PrintedContent result;
    result.boundary = sampleContours(ink);
    const cv::Mat rules = longRules(ink, std::max(20, cvRound(.2 * paper_bounds.width)));
    if (cv::countNonZero(rules)) {
        cv::Mat notation;
        cv::bitwise_and(ink, ~rules, notation);
        result.notation_boundary = sampleContours(notation);
    }
    int print_like_marks = 0;
    if (marks && !bilevel)
        result.print_boundary = sampleContours(printLikeMarks(
            ink, normalized, stock_brightness, resolution, &print_like_marks, &*components));
    else if (marks)
        result.print_boundary = result.boundary;
    result.diagnostics = {
        {"method", "local ink contrast within target physical paper"},
        {"ink_polarity", light_ink ? "light" : "dark"},
        {"components", marks},
        {"blank", result.boundary.empty()},
        {"noise_sigma", evidence.noise},
        {"ink_threshold", evidence.ink_threshold},
        {"fine_threshold", evidence.fine_threshold},
        {"rejected_paper_edges", rejected_edges},
        {"rejected_punch_holes", rejected_holes},
        {"rejected_margin_marks", rejected_margin_marks},
        {"foreign_objects", foreign_objects},
        {"foreign_object_kinds", {{"shiny", shiny_objects}, {"at_edge", edge_objects}}},
        {"traces_only", traces_only},
        {"content_mark", content_mark.empty() ? json()
                                              : json{content_mark.x, content_mark.y,
                                                     content_mark.width, content_mark.height}},
        {"print_like_marks", bilevel ? marks : print_like_marks},
        {"long_rules", result.notation_boundary.size() > 0},
        {"excluded_edge_occlusions", excluded_occlusions},
        {"minimum_component_pixels", minimum_area},
        {"blank_assessment_hint", blank_page_hint},
        {"blank_artifacts_only", blank_artifacts_only},
        {"component_bounds", component_bounds},
        {"paper_detection", paper.diagnostics}};
    return result;
}

cv::Mat warmOcclusions(const cv::Mat &image, const cv::Mat &allowed, const cv::Mat &distance,
                       const cv::Rect &paper_bounds, int *count) {
    cv::Mat occlusions(image.size(), CV_8U, cv::Scalar(0));
    if (count)
        *count = 0;
    if (image.channels() != 3 || allowed.size() != image.size() ||
        distance.size() != image.size() || paper_bounds.empty())
        return occlusions;
    std::atomic<bool> coloured{false};
    detail::parallelChunks(image.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end && !coloured.load(std::memory_order_relaxed); ++y) {
            const auto *pixels = image.ptr<cv::Vec3b>(y);
            const auto *inside = allowed.ptr<std::uint8_t>(y);
            for (int x = 0; x < image.cols; ++x)
                if (inside[x] && (pixels[x][0] != pixels[x][1] || pixels[x][1] != pixels[x][2])) {
                    coloured.store(true, std::memory_order_relaxed);
                    break;
                }
        }
    });
    if (!coloured)
        return occlusions;
    std::array<std::vector<uchar>, 3> paper_channels;
    {
        const auto luma = [](const cv::Vec3b &color) {
            return (color[2] * 299 + color[1] * 587 + color[0] * 114) / 1000;
        };
        std::vector<uchar> luminance;
        for (int y = 0; y < image.rows; y += 4)
            for (int x = 0; x < image.cols; x += 4)
                if (allowed.at<uchar>(y, x))
                    luminance.push_back(static_cast<uchar>(luma(image.at<cv::Vec3b>(y, x))));
        if (luminance.empty())
            return occlusions;
        std::nth_element(luminance.begin(), luminance.begin() + luminance.size() / 2,
                         luminance.end());
        const uchar median_luminance = luminance[luminance.size() / 2];
        for (int y = 0; y < image.rows; y += 4)
            for (int x = 0; x < image.cols; x += 4)
                if (allowed.at<uchar>(y, x)) {
                    const auto color = image.at<cv::Vec3b>(y, x);
                    if (luma(color) >= median_luminance)
                        for (int channel = 0; channel < 3; ++channel)
                            paper_channels[channel].push_back(color[channel]);
                }
    }
    cv::Vec3d paper;
    for (int channel = 0; channel < 3; ++channel) {
        auto &values = paper_channels[channel];
        if (values.empty())
            return occlusions;
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        paper[channel] = values[values.size() / 2];
    }
    const double paper_value = std::max({paper[0], paper[1], paper[2], 1.});
    const double paper_saturation =
        (paper_value - std::min({paper[0], paper[1], paper[2]})) / paper_value;
    const double minimum_saturation = std::max(.18, paper_saturation + .10);
    cv::Mat warm_material(image.size(), CV_8U, cv::Scalar(0));
    detail::parallelChunks(image.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y)
            for (int x = 0; x < image.cols; ++x) {
                if (!allowed.at<uchar>(y, x))
                    continue;
                const auto color = image.at<cv::Vec3b>(y, x);
                const int blue = color[0], green = color[1], red = color[2];
                if (red < green || red < blue || red < .3 * paper_value)
                    continue;
                const int chroma = red - std::min(green, blue);
                if (chroma < minimum_saturation * red)
                    continue;
                if (green - blue > .58 * chroma || blue - green > .25 * chroma)
                    continue;
                warm_material.at<uchar>(y, x) = 255;
            }
    });
    if (!cv::countNonZero(warm_material))
        return occlusions;
    const int opening =
        std::max(5, cvRound(std::min(paper_bounds.width, paper_bounds.height) * .009)) | 1;
    detail::morphologyEx(warm_material, warm_material, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_RECT, {opening, opening}));
    std::vector<std::vector<cv::Point>> regions;
    cv::findContours(warm_material, regions, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    int excluded = 0;
    for (const auto &region : regions) {
        const double area = cv::contourArea(region);
        const auto bounds = cv::boundingRect(region);
        if (area < paper_bounds.area() * .0015 || area > paper_bounds.area() * .15 ||
            bounds.width > paper_bounds.width * .55 || bounds.height > paper_bounds.height * .55)
            continue;
        const bool touches_edge = std::any_of(region.begin(), region.end(), [&](auto p) {
            return p.x <= 1 || p.y <= 1 || p.x >= image.cols - 2 || p.y >= image.rows - 2 ||
                   distance.at<float>(p) < opening;
        });
        if (!touches_edge)
            continue;
        cv::drawContours(occlusions, std::vector<std::vector<cv::Point>>{region}, -1, 255,
                         cv::FILLED);
        ++excluded;
    }
    if (excluded)
        detail::dilate(occlusions, occlusions,
                       cv::getStructuringElement(cv::MORPH_RECT, {opening, opening}));
    if (count)
        *count = excluded;
    return occlusions;
}

cv::Mat longRules(const cv::Mat &ink, int length) {
    const int k = std::max(3, length) | 1;
    cv::Mat rules;
    std::atomic<bool> other_values{false};
    if (!ink.empty() && ink.type() == CV_8UC1) {
        rules = cv::Mat::zeros(ink.size(), CV_8UC1);
        detail::parallelChunks(ink.rows, 32, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *row = ink.ptr<std::uint8_t>(y);
                auto *kept = rules.ptr<std::uint8_t>(y);
                for (int x = 0; x < ink.cols;) {
                    if (!row[x]) {
                        ++x;
                        continue;
                    }
                    int stop = x;
                    for (; stop < ink.cols && row[stop]; ++stop)
                        if (row[stop] != 255)
                            other_values.store(true, std::memory_order_relaxed);
                    const int run = stop - x;
                    if (run >= k || ((x == 0 || stop == ink.cols) && run >= (k + 1) / 2) ||
                        run == ink.cols)
                        std::memcpy(kept + x, row + x, run);
                    x = stop;
                }
            }
        });
    }
    if (rules.empty() || other_values)
        cv::morphologyEx(ink, rules, cv::MORPH_OPEN, cv::Mat::ones(1, k, CV_8U));
    if (cv::countNonZero(rules))
        cv::dilate(rules, rules, cv::Mat::ones(3, 3, CV_8U));
    return rules;
}

detail::MarkComponents detail::markComponents(const cv::Mat &marks) {
    MarkComponents result;
    result.count = detail::connectedComponentsWithStats(marks, result.labels, result.statistics,
                                                        result.centers, 8);
    return result;
}
cv::Mat detail::edgeDistance(const cv::Mat &allowed) {
    cv::Mat distance;
    cv::distanceTransform(allowed, distance, cv::DIST_L2, 3);
    return distance;
}

namespace {
double paperAbout(const cv::Mat &gray, const cv::Mat &marks, const cv::Mat &labels, int label,
                  const cv::Rect &mark, int from, int to) {
    const cv::Rect box =
        cv::Rect(mark.x - to, mark.y - to, mark.width + 2 * to, mark.height + 2 * to) &
        cv::Rect({}, gray.size());
    cv::Mat component, near, far;
    cv::compare(labels(box), label, component, cv::CMP_EQ);
    cv::dilate(component, near, cv::Mat::ones(2 * from + 1, 2 * from + 1, CV_8U));
    cv::dilate(component, far, cv::Mat::ones(2 * to + 1, 2 * to + 1, CV_8U));
    far &= ~near;
    far &= ~marks(box);
    std::vector<uchar> samples;
    for (int y = 0; y < box.height; ++y)
        for (int x = 0; x < box.width; ++x)
            if (far.at<uchar>(y, x))
                samples.push_back(gray(box).at<uchar>(y, x));
    if (samples.size() < 16)
        return 0.;
    const std::size_t upper = samples.size() * 3 / 4;
    std::nth_element(samples.begin(), samples.begin() + upper, samples.end());
    return samples[upper];
}
} // namespace

cv::Mat shinyMarks(const cv::Mat &gray, const cv::Mat &marks, double paper_brightness,
                   double paper_bright, int minimum_area) {
    return detail::shinyMarks(gray, marks, paper_brightness, paper_bright, minimum_area, nullptr);
}
cv::Mat detail::shinyMarks(const cv::Mat &gray, const cv::Mat &marks, double paper_brightness,
                           double paper_bright, int minimum_area,
                           const MarkComponents *components) {
    cv::Mat result = cv::Mat::zeros(marks.size(), CV_8U);
    if (gray.empty() || gray.size() != marks.size() || !cv::countNonZero(marks))
        return result;
    const double threshold =
        std::max(paper_bright + 8., paper_brightness + .4 * (255. - paper_brightness));
    if (threshold >= 250.)
        return result;
    cv::Mat bright;
    cv::compare(gray, threshold, bright, cv::CMP_GT);
    MarkComponents measured;
    if (!components)
        components = &(measured = markComponents(marks));
    const cv::Mat &labels = components->labels, &statistics = components->statistics;
    const int count = components->count;
    const int reach = 3;
    for (int label = 1; label < count; ++label) {
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area < minimum_area)
            continue;
        cv::Rect box = componentBox(statistics, label);
        box.x = std::max(0, box.x - reach);
        box.y = std::max(0, box.y - reach);
        box.width = std::min(marks.cols - box.x, box.width + 2 * reach);
        box.height = std::min(marks.rows - box.y, box.height + 2 * reach);
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        cv::Mat around;
        cv::dilate(component, around, cv::Mat::ones(2 * reach + 1, 2 * reach + 1, CV_8U));
        around &= ~component;
        if (cv::countNonZero(around & bright(box)) < .1 * area)
            continue;
        const double lift = paperAbout(gray, marks, labels, label, componentBox(statistics, label),
                                       2 * reach, 6 * reach) -
                            paper_brightness;
        if (lift > 0. && cv::countNonZero(around & (gray(box) > threshold + lift)) < .1 * area)
            continue;
        result(box).setTo(255, component);
    }
    return result;
}

cv::Mat edgeObjects(const cv::Mat &marks, const cv::Mat &allowed, double edge_band, int *count) {
    return detail::edgeObjects(marks, allowed, edge_band, count, nullptr, nullptr);
}
cv::Mat detail::edgeObjects(const cv::Mat &marks, const cv::Mat &allowed, double edge_band,
                            int *count, const MarkComponents *labelled,
                            const cv::Mat *edge_distance) {
    cv::Mat result = cv::Mat::zeros(marks.size(), CV_8U);
    if (count)
        *count = 0;
    if (marks.empty() || allowed.size() != marks.size() || !cv::countNonZero(marks))
        return result;
    MarkComponents measured;
    if (!labelled)
        labelled = &(measured = markComponents(marks));
    const cv::Mat &labels = labelled->labels, &statistics = labelled->statistics,
                  &centers = labelled->centers;
    const int components = labelled->count;
    if (components <= 1)
        return result;
    const cv::Mat distance = edge_distance ? *edge_distance : edgeDistance(allowed);
    const cv::Rect bounds = cv::boundingRect(allowed);
    const double resolution = std::max(1., std::min(bounds.width, bounds.height) / 1600.);
    const double glyph = resolution * resolution * 25.;
    const double long_mark = .15 * std::max(bounds.width, bounds.height);
    const auto thinForItsBox = [&](const cv::Rect &box, int area) {
        return area <= .3 * box.area() && std::max(box.width, box.height) >= 8. * resolution;
    };
    const double neighbor_radius = resolution * 50.;
    detail::DetectionSpatialIndex neighbors_by_position(neighbor_radius);
    std::vector<bool> company(components, false);
    for (int label = 1; label < components; ++label) {
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area >= glyph && !thinForItsBox(componentBox(statistics, label), area)) {
            neighbors_by_position.add(label, componentCentroid(centers, label));
            company[label] = true;
        }
    }
    int objects = 0;
    cv::Mat beside_long = cv::Mat::zeros(marks.size(), CV_8U);
    for (int label = 1; label < components; ++label) {
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (std::max(box.width, box.height) < long_mark)
            continue;
        int hugging = 0;
        for (int y = box.y; y < box.y + box.height; ++y)
            for (int x = box.x; x < box.x + box.width; ++x)
                if (labels.at<int>(y, x) == label && distance.at<float>(y, x) <= edge_band)
                    ++hugging;
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        if (hugging < .6 * area) {
            beside_long(box).setTo(255, component);
            continue;
        }
        result(box).setTo(255, component);
        ++objects;
    }
    if (cv::countNonZero(beside_long))
        cv::dilate(beside_long, beside_long,
                   cv::Mat::ones(1, 2 * cvRound(neighbor_radius) + 1, CV_8U));
    for (int label = 1; label < components; ++label) {
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (std::max(box.width, box.height) >= long_mark)
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        if (distance.at<float>(nearestPixel(center, distance.size())) > 3. * edge_band)
            continue;
        const double fill = area / std::max(1., box.area() * 1.);
        const bool thin = thinForItsBox(box, area);
        const bool solid = fill >= .6 && area >= resolution * resolution * 100.;
        const bool small = area < glyph;
        float nearest = std::numeric_limits<float>::infinity();
        for (int y = box.y; y < box.y + box.height; ++y)
            for (int x = box.x; x < box.x + box.width; ++x)
                if (labels.at<int>(y, x) == label)
                    nearest = std::min(nearest, distance.at<float>(y, x));
        const bool touching = nearest <= 2.f && area < resolution * resolution * 400.;
        if (!thin && !solid && !small && !touching)
            continue;
        if (thin) {
            cv::Mat component;
            cv::compare(labels(box), label, component, cv::CMP_EQ);
            std::vector<std::vector<cv::Point>> contours;
            std::vector<cv::Vec4i> hierarchy;
            cv::findContours(component, contours, hierarchy, cv::RETR_CCOMP,
                             cv::CHAIN_APPROX_SIMPLE);
            int holes = 0;
            for (const auto &relation : hierarchy)
                holes += relation[3] >= 0;
            if (holes >= 4)
                continue;
        }
        int neighbors = 0;
        const cv::Rect2d neighborhood(center.x - neighbor_radius, center.y - neighbor_radius,
                                      neighbor_radius * 2., neighbor_radius * 2.);
        for (const auto other_index : neighbors_by_position.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other != label &&
                cv::norm(center - componentCentroid(centers, other)) <= neighbor_radius)
                ++neighbors;
        }
        if (neighbors >= 2)
            continue;
        const int reach = cvRound(neighbor_radius);
        const cv::Rect around =
            cv::Rect(box.x - reach, box.y - reach, box.width + 2 * reach, box.height + 2 * reach) &
            cv::Rect({}, labels.size());
        std::array<int, 2> beside{};
        for (int y = around.y; y < around.br().y && !beside[1]; ++y)
            for (int x = around.x; x < around.br().x && !beside[1]; ++x)
                if (const int other = labels.at<int>(y, x);
                    other && other != label && other != beside[0] && company[other])
                    beside[beside[0] ? 1 : 0] = other;
        if (beside[1])
            continue;
        cv::Mat component;
        cv::compare(labels(box), label, component, cv::CMP_EQ);
        if (!thin && !touching && cv::countNonZero(beside_long(box) & component))
            continue;
        result(box).setTo(255, component);
        ++objects;
    }
    if (count)
        *count = objects;
    return result;
}

cv::Mat detail::loneSpecks(const cv::Mat &marks, const cv::Mat &allowed,
                           const MarkComponents *labelled) {
    cv::Mat result = cv::Mat::zeros(marks.size(), CV_8U);
    if (marks.empty() || allowed.size() != marks.size() || !cv::countNonZero(marks))
        return result;
    MarkComponents measured;
    if (!labelled)
        labelled = &(measured = markComponents(marks));
    const cv::Mat &labels = labelled->labels, &statistics = labelled->statistics,
                  &centers = labelled->centers;
    const cv::Rect bounds = cv::boundingRect(allowed);
    const double resolution = std::max(1., std::min(bounds.width, bounds.height) / 1600.);
    const double glyph = resolution * resolution * 25., neighbor_radius = resolution * 50.;
    cv::Mat clear(marks.size(), CV_8U);
    std::vector<uchar> clear_lut(labelled->count, 255);
    detail::DetectionSpatialIndex specks(neighbor_radius);
    for (int label = 1; label < labelled->count; ++label) {
        if (statistics.at<int>(label, cv::CC_STAT_AREA) < glyph) {
            specks.add(label, componentCentroid(centers, label));
            continue;
        }
        clear_lut[label] = 0;
    }
    detail::parallelChunks(labels.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *lp = labels.ptr<int>(y);
            auto *cp = clear.ptr<uchar>(y);
            for (int x = 0; x < labels.cols; ++x)
                cp[x] = clear_lut[lp[x]];
        }
    });
    cv::Mat to_ink;
    cv::distanceTransform(clear, to_ink, cv::DIST_L2, 3);
    std::vector<uchar> keep(labelled->count, 0);
    bool any_speck = false;
    for (int label = 1; label < labelled->count; ++label) {
        if (statistics.at<int>(label, cv::CC_STAT_AREA) >= glyph)
            continue;
        const cv::Point2d center = componentCentroid(centers, label);
        if (to_ink.at<float>(nearestPixel(center, to_ink.size())) <= neighbor_radius)
            continue;
        int neighbors = 0;
        const cv::Rect2d neighborhood(center.x - neighbor_radius, center.y - neighbor_radius,
                                      neighbor_radius * 2., neighbor_radius * 2.);
        for (const auto other_index : specks.candidates(neighborhood)) {
            const int other = static_cast<int>(other_index);
            if (other != label &&
                cv::norm(center - componentCentroid(centers, other)) <= neighbor_radius)
                ++neighbors;
        }
        if (neighbors >= 2)
            continue;
        keep[label] = 255;
        any_speck = true;
    }
    if (any_speck)
        detail::parallelChunks(labels.rows, 64, [&](int begin, int end) {
            for (int y = begin; y < end; ++y) {
                const auto *lp = labels.ptr<int>(y);
                auto *rp = result.ptr<uchar>(y);
                for (int x = 0; x < labels.cols; ++x)
                    rp[x] = keep[lp[x]];
            }
        });
    return result;
}

bool tracesOnly(const cv::Mat &gray, const cv::Mat &marks, const cv::Mat &allowed,
                double paper_brightness, double edge_band, cv::Rect *content_mark) {
    return detail::tracesOnly(gray, marks, allowed, paper_brightness, edge_band, content_mark,
                              nullptr, nullptr);
}
bool detail::tracesOnly(const cv::Mat &gray, const cv::Mat &marks, const cv::Mat &allowed,
                        double paper_brightness, double edge_band, cv::Rect *content_mark,
                        const MarkComponents *components, const cv::Mat *edge_distance) {
    if (content_mark)
        *content_mark = {};
    if (gray.empty() || gray.size() != marks.size() || allowed.size() != gray.size())
        return false;
    MarkComponents measured;
    if (!components)
        components = &(measured = markComponents(marks));
    const cv::Mat &labels = components->labels, &statistics = components->statistics,
                  &centers = components->centers;
    const int count = components->count;
    if (count <= 1)
        return true;
    const cv::Mat distance = edge_distance ? *edge_distance : edgeDistance(allowed);
    const cv::Rect bounds = cv::boundingRect(allowed);
    const double resolution = std::max(1., std::min(bounds.width, bounds.height) / 1600.);
    const double speck = resolution * resolution * 9., small = resolution * resolution * 64.;
    const int ring = std::max(2, cvRound(resolution * 3.));
    const auto faint = [&](int label, const cv::Rect &box) {
        const cv::Rect around = cv::Rect(box.x - 4 * ring, box.y - 4 * ring, box.width + 8 * ring,
                                         box.height + 8 * ring) &
                                cv::Rect({}, gray.size());
        cv::Mat component;
        cv::compare(labels(around), label, component, cv::CMP_EQ);
        double darkest = 255.;
        cv::minMaxLoc(gray(around), &darkest, nullptr, nullptr, nullptr, component);
        cv::Mat near, far;
        cv::dilate(component, near, cv::Mat::ones(2 * ring + 1, 2 * ring + 1, CV_8U));
        cv::dilate(component, far, cv::Mat::ones(6 * ring + 1, 6 * ring + 1, CV_8U));
        cv::Mat paper_ring;
        cv::bitwise_and(far, ~near, paper_ring);
        paper_ring &= ~marks(around);
        paper_ring &= allowed(around);
        std::vector<uchar> samples;
        for (int y = 0; y < around.height; ++y)
            for (int x = 0; x < around.width; ++x)
                if (paper_ring.at<uchar>(y, x))
                    samples.push_back(gray(around).at<uchar>(y, x));
        double paper = paper_brightness;
        if (samples.size() >= 16) {
            const std::size_t upper = samples.size() * 3 / 4;
            std::nth_element(samples.begin(), samples.begin() + upper, samples.end());
            paper = samples[upper];
        }
        if (darkest <= .85 * paper)
            return false;
        cv::Mat edge;
        cv::dilate(component, edge, cv::Mat::ones(3, 3, CV_8U));
        cv::Mat horizontal, vertical, magnitude;
        cv::Sobel(gray(around), horizontal, CV_32F, 1, 0, 3);
        cv::Sobel(gray(around), vertical, CV_32F, 0, 1, 3);
        cv::magnitude(horizontal, vertical, magnitude);
        std::vector<float> steps;
        for (int y = 0; y < around.height; ++y)
            for (int x = 0; x < around.width; ++x)
                if (edge.at<uchar>(y, x))
                    steps.push_back(magnitude.at<float>(y, x) / 4.f);
        if (steps.empty())
            return true;
        const std::size_t ninetieth = steps.size() * 9 / 10;
        std::nth_element(steps.begin(), steps.begin() + ninetieth, steps.end());
        return steps[ninetieth] < .4 * (paper - darkest);
    };
    const auto at_edge = [&](int label) {
        return distance.at<float>(nearestPixel(componentCentroid(centers, label), gray.size())) <=
               3. * edge_band;
    };
    const auto thin = [&](const cv::Rect &box, int area) {
        const double longest = std::max(box.width, box.height);
        return longest >= 8. * (area / std::max(1., longest));
    };
    cv::Mat crease_zone = cv::Mat::zeros(gray.size(), CV_8U);
    bool crease = false;
    for (int label = 1; label < count; ++label) {
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area < speck || !thin(box, area))
            continue;
        const bool along_edge = std::max(box.width, box.height) >= 4. * edge_band && at_edge(label);
        const bool upright = box.height >= .25 * bounds.height && box.width <= .15 * bounds.width;
        if (!along_edge && !upright)
            continue;
        crease = true;
        const double reach = 3. * edge_band;
        const cv::Rect zone =
            cv::Rect(cvRound(box.x - reach), cvRound(box.y - reach), cvRound(box.width + 2 * reach),
                     cvRound(box.height + 2 * reach)) &
            cv::Rect({}, gray.size());
        crease_zone(zone).setTo(255);
    }
    const auto fragment = [&](int label, const cv::Rect &box, int area) {
        if (!crease || !(thin(box, area) || area < small))
            return false;
        const cv::Point center = nearestPixel(componentCentroid(centers, label), gray.size());
        return crease_zone.at<uchar>(center) || at_edge(label);
    };
    std::vector<bool> fleck(count, false);
    {
        const double glyph = resolution * resolution * 25.;
        std::array<std::vector<cv::Point2f>, 4> edge_marks;
        std::array<std::vector<int>, 4> edge_labels;
        const double breadth = std::sqrt(8. * glyph);
        for (int label = 1; label < count; ++label) {
            const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
            const cv::Point2d center = componentCentroid(centers, label);
            const std::array<double, 4> from_side{center.x - bounds.x, bounds.br().x - center.x,
                                                  center.y - bounds.y, bounds.br().y - center.y};
            const int side = static_cast<int>(std::min_element(from_side.begin(), from_side.end()) -
                                              from_side.begin());
            if (from_side[side] > .18 * (side < 2 ? bounds.width : bounds.height))
                continue;
            const cv::Rect box = componentBox(statistics, label);
            const double along = side < 2 ? box.height : box.width,
                         across = side < 2 ? box.width : box.height;
            const bool drawn_out = across <= resolution * 30. && area <= breadth * along;
            if (area < speck || (area > 8. * glyph && !drawn_out))
                continue;
            edge_marks[side].emplace_back(center);
            edge_labels[side].push_back(label);
        }
        for (int side = 0; side < 4; ++side) {
            if (edge_marks[side].size() < 6)
                continue;
            const bool vertical = side < 2;
            cv::Vec4f line;
            cv::fitLine(edge_marks[side], line, cv::DIST_HUBER, 0., .01, .01);
            if (std::abs(vertical ? line[0] : line[1]) > .18)
                continue;
            std::vector<double> distances, positions, coherent;
            for (const auto &center : edge_marks[side]) {
                distances.push_back(
                    std::abs((center.x - line[2]) * line[1] - (center.y - line[3]) * line[0]));
                positions.push_back(vertical ? center.y : center.x);
            }
            for (std::size_t i = 0; i < distances.size(); ++i)
                if (distances[i] <= resolution * 15.)
                    coherent.push_back(positions[i]);
            const double along = vertical ? bounds.height : bounds.width;
            if (coherent.size() < edge_marks[side].size() * .7 ||
                detail::sortedInterpolatedQuantileOrZero(coherent, .95) -
                        detail::sortedInterpolatedQuantileOrZero(coherent, .05) <
                    along * .25 ||
                detail::sortedInterpolatedQuantileOrZero(distances, .5) > resolution * 5.)
                continue;
            for (std::size_t i = 0; i < distances.size(); ++i)
                if (distances[i] <= resolution * 15.)
                    fleck[edge_labels[side][i]] = true;
        }
    }
    for (int label = 1; label < count; ++label) {
        const cv::Rect box = componentBox(statistics, label);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (area < speck || fleck[label] || fragment(label, box, area) || faint(label, box))
            continue;
        if (content_mark)
            *content_mark = box;
        return false;
    }
    return true;
}
} // namespace dewarper
