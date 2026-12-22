#include "pipeline_internal.hpp"
#include "render_cache.hpp"
#include "layer_crop.hpp"
#include "crop_arbiter.hpp"
#include "dewarper/flat_page.hpp"
#include "dewarper/document_alignment.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/layer_separation.hpp"
#include "dewarper/page_regions.hpp"
#include "fold_bounds.hpp"
#include "fold_material.hpp"
#include "page_boundary.hpp"
#include "page_support.hpp"
#include "paper_synthesis.hpp"
#include "parallel.hpp"
#include "source_pyramid.hpp"
#include "statistics.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <numeric>
#include <type_traits>
#include <utility>

namespace dewarper {
namespace detail {
cv::Mat outlinePageMask(cv::Size size, const std::vector<cv::Point2d> &outline) {
    cv::Mat mask = cv::Mat::zeros(size, CV_8U);
    constexpr int shift = 4;
    std::vector<cv::Point> points;
    for (const auto &point : outline)
        points.emplace_back(cvRound(point.x * (1 << shift)), cvRound(point.y * (1 << shift)));
    if (points.size() >= 3)
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{points}, 255, cv::LINE_AA, shift);
    return mask;
}
bool croppedToPage(const Canvas &canvas) {
    return !canvas.crop.is_null() && !canvas.crop.value("blank", false) &&
           !canvas.crop.value("no_op", false);
}
} // namespace detail

namespace {
using detail::outlineArea;
struct PageBound {
    cv::Point2d low, high;
    std::array<bool, 4> sides{};
};
void boundGeometry(detail::PhysicalCropGeometry &geometry, const PageBound &bound) {
    const auto clip = [&](cv::Point2d &point) {
        if (bound.sides[0])
            point.x = std::max(point.x, bound.low.x);
        if (bound.sides[1])
            point.y = std::max(point.y, bound.low.y);
        if (bound.sides[2])
            point.x = std::min(point.x, bound.high.x);
        if (bound.sides[3])
            point.y = std::min(point.y, bound.high.y);
    };
    for (auto &point : geometry.flat)
        clip(point);
    clip(geometry.low);
    clip(geometry.high);
}
std::optional<detail::ContentCropGeometry> joined(std::optional<detail::ContentCropGeometry> marks,
                                                  const detail::ContentCropGeometry *more) {
    if (!more)
        return marks;
    if (!marks)
        return *more;
    marks->protected_low = {std::min(marks->protected_low.x, more->protected_low.x),
                            std::min(marks->protected_low.y, more->protected_low.y)};
    marks->protected_high = {std::max(marks->protected_high.x, more->protected_high.x),
                             std::max(marks->protected_high.y, more->protected_high.y)};
    marks->protected_samples.insert(marks->protected_samples.end(), more->protected_samples.begin(),
                                    more->protected_samples.end());
    return marks;
}
Canvas layerCropCanvas(const Document &document, const PageResult &fit,
                       const LayerMeasurements &layers, const PaperOutline *physical,
                       const PageBound *bound, const detail::ContentCropGeometry *print_beyond,
                       Canvas canvas, const detail::PageProjection &projection,
                       const detail::Options &combined, const RenderOptions &options,
                       detail::PreparedRenderPage &prepared, const PipelineCallbacks &callbacks) {
    using namespace detail;
    if (layers.outline.size() < 3)
        throw PaperAreaNotFound("cannot auto-crop: the layer separation found no page");
    if (!physical &&
        layers.diagnostics.value("fractions", nlohmann::json::object()).value("page", 1.) <= 0.)
        throw PaperAreaNotFound("cannot auto-crop: no paper in the photograph");
    const auto measured_content = [&](bool include_handwriting) {
        return cachedMeasurement(
            prepared, prepared.layer_content[include_handwriting ? 1 : 0], [&] {
                return measureLayerContent(document, fit, layers, projection, include_handwriting,
                                           physical, bound != nullptr, callbacks, &prepared);
            });
    };
    if (contentCrop(options.crop)) {
        const auto content = measured_content(options.content_handwriting);
        canvas = contentCropCanvas(canvas, content->content, projection, document.analysis_scale,
                                   combined, content->geometry ? &*content->geometry : nullptr);
        if (!canvas.crop.is_null())
            canvas.crop["layer_page_bounded_by_paper"] = bound != nullptr;
        return canvas;
    }
    const cv::Rect bounds = cv::boundingRect(layers.outline);
    const cv::Size frame = layers.labels.size();
    const bool recovered = layers.diagnostics.contains("recovered_page_support");
    const bool tight = options.crop == "tight";
    const bool guarded = tight && !layers.tight_outline.empty();
    const bool filled =
        (physical && physical->diagnostics.value("frame_filled", false)) ||
        (!guarded && bounds.x <= 2 && bounds.y <= 2 && bounds.br().x >= frame.width - 2 &&
         bounds.br().y >= frame.height - 2 &&
         cv::countNonZero(layerPageMask(layers)) >= .99 * double(frame.width) * frame.height);
    PaperOutline paper;
    for (const auto &point : guarded && !filled ? layers.tight_outline : layers.outline)
        paper.boundary.emplace_back(point);
    paper.confidence = .8;
    paper.uncertainty_px = 2.;
    if (!tight && recovered)
        paper.uncertainty_px = std::max(
            paper.uncertainty_px,
            layers.diagnostics["recovered_page_support"].value("physical_uncertainty_pixels", 2.));
    paper.diagnostics = {{"source", "layers"},
                         {"frame_filled", filled},
                         {"layers", layers.diagnostics},
                         {"recovery_guard_applied_to_support", guarded}};
    auto &geometry_slot =
        tight && recovered ? prepared.layer_tight_geometry : prepared.layer_physical_geometry;
    const bool bounded = bound && !filled;
    const auto measured = bounded ? std::make_shared<const PhysicalCropGeometry>([&] {
        auto geometry = measurePhysicalCrop(paper, projection, callbacks);
        boundGeometry(geometry, *bound);
        return geometry;
    }())
                                  : cachedMeasurement(prepared, geometry_slot, [&] {
                                        return measurePhysicalCrop(paper, projection, callbacks);
                                    });
    const auto protected_content = tight && !filled ? measured_content(true) : nullptr;
    const auto interior =
        protected_content
            ? cachedMeasurement(
                  prepared, prepared.interior_crop,
                  [&] {
                      const auto marks = joined(protected_content->geometry, print_beyond);
                      return measureInteriorCrop(*measured, callbacks, marks ? &*marks : nullptr);
                  })
            : nullptr;
    if (protected_content)
        paper.diagnostics["protected_content"] = protected_content->content.diagnostics;
    canvas =
        cropCanvas(canvas, paper, projection, combined, measured.get(), interior.get(), callbacks);
    canvas.crop["layer_page_bounded_by_paper"] = bounded;
    return canvas;
}

struct LayerPageCheck {
    nlohmann::json report;
    bool agrees = false;
    std::optional<PageBound> bound;
    std::optional<detail::ContentCropGeometry> print_beyond;
};
cv::Rect2d pointsBox(const std::vector<cv::Point2d> &points) {
    cv::Point2d low = points.front(), high = low;
    for (const auto &point : points) {
        low = {std::min(low.x, point.x), std::min(low.y, point.y)};
        high = {std::max(high.x, point.x), std::max(high.y, point.y)};
    }
    return cv::Rect2d(low, high);
}
std::optional<detail::ContentCropGeometry> marksBeyond(const detail::ContentCropGeometry &marks,
                                                       const detail::PhysicalCropGeometry &page,
                                                       const std::array<bool, 4> &sides) {
    detail::ContentCropGeometry beyond;
    for (const auto &mark : marks.protected_samples)
        if ((sides[0] && mark.x < page.low.x) || (sides[1] && mark.y < page.low.y) ||
            (sides[2] && mark.x > page.high.x) || (sides[3] && mark.y > page.high.y))
            beyond.protected_samples.push_back(mark);
    if (beyond.protected_samples.empty())
        return std::nullopt;
    const auto box = pointsBox(beyond.protected_samples);
    beyond.protected_low = box.tl();
    beyond.protected_high = box.br();
    return beyond;
}
bool scannedPage(const Document &document, const PaperOutline *paper,
                 detail::PreparedRenderPage &prepared) {
    using namespace detail;
    if (!paper || paper->boundary.size() < 3)
        return false;
    const auto size = analysisSize(document);
    std::array<bool, 4> reached{};
    for (const auto &point : paper->boundary) {
        reached[0] = reached[0] || point.x <= 1;
        reached[1] = reached[1] || point.y <= 1;
        reached[2] = reached[2] || point.x >= size.width - 2;
        reached[3] = reached[3] || point.y >= size.height - 2;
    }
    return std::all_of(reached.begin(), reached.end(), [](bool side) { return side; }) &&
           *cachedMeasurement(prepared, prepared.bilevel_source,
                              [&] { return bilevelPixels(sourceImage(document).bgr); });
}
bool uncorrected(const PageResult &fit) {
    return fit.model.diagnostics.value("reason", "") == detail::kNoAutoCorrection;
}
std::shared_ptr<const std::vector<StaffTrace>> unfittedStaves(const Document &document,
                                                              detail::PreparedRenderPage &prepared,
                                                              const PipelineCallbacks &callbacks) {
    return cachedMeasurement(
        prepared, prepared.unfitted_staves,
        [&] {
            std::vector<StaffTrace> staves;
            try {
                for (auto &found : detectMusicPages(grayPixels(document)))
                    std::move(found.begin(), found.end(), std::back_inserter(staves));
            } catch (const NoMusicDetected &) {
            }
            return staves;
        },
        callbacks);
}
bool paperChecksLayers(const PaperOutline &physical, bool whole_scan = false) {
    return std::isfinite(physical.confidence) && physical.confidence >= .85 &&
           !physical.diagnostics.contains("target_paper_on_sheet") &&
           (whole_scan || (!physical.diagnostics.value("frame_filled", false) &&
                           physical.content_boundary.size() >= 3));
}
bool enclosingRulePair(const cv::Mat &gray, const detail::PageProjection &projection,
                       const detail::PhysicalCropGeometry &layer,
                       const std::array<double, 4> &print) {
    const cv::Rect image(0, 0, gray.cols, gray.rows);
    const cv::Point2d span = layer.high - layer.low;
    for (int side = 0; side < 4; ++side) {
        const bool vertical = side % 2 == 0;
        const auto corner = side < 2 ? layer.low : layer.high;
        const double step = side < 2 ? -print[side] : print[side];
        const cv::Point2d across = vertical ? cv::Point2d(step, 0.) : cv::Point2d(0., step);
        const cv::Point2d along = vertical ? cv::Point2d(0., span.y) : cv::Point2d(span.x, 0.);
        int supported = 0;
        for (int i = 0; i < 24; ++i) {
            const auto p = corner + along * ((side < 2 ? 1. : -1.) * (i + 4.5) / 32.);
            const auto a = projection.forward(p);
            const auto delta = projection.forward(p + across) - a;
            const double width = cv::norm(delta);
            if (!(width >= 10. && width < .12 * std::max(gray.rows, gray.cols)) ||
                !image.contains(cv::Point(a - .15 * delta)) ||
                !image.contains(cv::Point(a + 1.25 * delta)))
                continue;
            const auto sample = [&](double t) { return gray.at<uchar>(cv::Point(a + t * delta)); };
            const int paper = std::min({sample(-.15), sample(.62), sample(1.25)});
            if (paper < 90)
                continue;
            const auto rule = [&](double from, double to) {
                for (int t = cvRound(from * width); t <= cvRound(to * width); ++t)
                    if (sample(t / width) < .73 * paper)
                        return true;
                return false;
            };
            supported += rule(0., .49) && rule(.75, 1.12);
        }
        if (supported < 17)
            return false;
    }
    return true;
}
std::optional<LayerPageCheck> layerPageCheck(const Document &document, std::size_t page,
                                             const LayerMeasurements &layers,
                                             const PaperOutline *physical,
                                             detail::PreparedRenderPage &prepared,
                                             const PipelineCallbacks &callbacks) {
    using namespace detail;
    const bool whole_scan =
        uncorrected(document.pages.at(page)) && scannedPage(document, physical, prepared);
    if (!physical || layers.outline.size() < 3 || !paperChecksLayers(*physical, whole_scan))
        return std::nullopt;
    std::shared_ptr<const PreparedContentCrop> content;
    std::shared_ptr<const PhysicalCropGeometry> paper;
    try {
        content = cachedMeasurement(
            prepared, prepared.content,
            [&] {
                return measurePreparedContent(document, document.pages.at(page), *physical,
                                              *prepared.projection, callbacks);
            },
            callbacks);
        paper = cachedMeasurement(
            prepared, prepared.physical_geometry,
            [&] { return measurePhysicalCrop(*physical, *prepared.projection, callbacks); },
            callbacks);
    } catch (const PaperAreaNotFound &) {
        return std::nullopt;
    }
    if (!content->geometry)
        return std::nullopt;
    PaperOutline outline;
    for (const auto &point : layers.outline)
        outline.boundary.emplace_back(point);
    outline.confidence = .8;
    outline.uncertainty_px = 2.;
    PhysicalCropGeometry geometry;
    try {
        geometry = measurePhysicalCrop(outline, *prepared.projection, callbacks);
    } catch (const PaperAreaNotFound &) {
        return std::nullopt;
    }
    const auto &measured = *content->geometry;
    const double span =
        std::max(geometry.high.x - geometry.low.x, geometry.high.y - geometry.low.y);
    const double allowance = std::max(3 * geometry.uncertainty, .0075 * span);
    const auto beyondLayerPage = [&](const cv::Point2d &low, const cv::Point2d &high) {
        return std::array<double, 4>{geometry.low.x - low.x, geometry.low.y - low.y,
                                     high.x - geometry.high.x, high.y - geometry.high.y};
    };
    auto beyond = beyondLayerPage(measured.robust_low, measured.robust_high);
    const auto paper_beyond = beyondLayerPage(paper->low, paper->high);
    const auto print = beyondLayerPage(measured.low, measured.high);
    const auto &fit = document.pages.at(page);
    std::array<int, 2> clipped{};
    std::array<bool, 2> clipped_rows{};
    if (fit.staves.size() >= 3 && physical->confidence >= .88 &&
        *std::max_element(print.begin(), print.end()) > allowance) {
        for (const auto &staff : fit.staves) {
            if (staff.x.size() < 8 || staff.y.size() != staff.x.size())
                continue;
            const auto mid = staff.x.size() / 2;
            std::vector<cv::Point2d> anchors{{staff.x[mid], staff.y[mid][0]},
                                             {staff.x[mid], staff.y[mid][4]}};
            if (!std::isfinite(anchors[0].x) || !std::isfinite(anchors[0].y) ||
                !std::isfinite(anchors[1].y))
                continue;
            if (staff.left)
                anchors.push_back(*staff.left);
            if (staff.right)
                anchors.push_back(*staff.right);
            const auto flat = prepared.projection->inverse(anchors);
            if (flat.size() != anchors.size())
                continue;
            const double pitch = (flat[1].y - flat[0].y) * .25;
            if (!(pitch > .001 * span && pitch < .035 * span))
                continue;
            if (flat[0].y - geometry.low.y < 3. * pitch && paper_beyond[1] > 4. * pitch &&
                print[1] > 2.5 * pitch && flat[0].y > paper->low.y)
                clipped_rows[0] = true;
            if (geometry.high.y - flat[1].y < 3. * pitch && paper_beyond[3] > 4. * pitch &&
                print[3] > 2.5 * pitch && flat[1].y < paper->high.y)
                clipped_rows[1] = true;
            if (staff.left && flat[2].x - geometry.low.x < .7 * pitch &&
                paper_beyond[0] > 1.8 * pitch && print[0] > .7 * pitch)
                ++clipped[0];
            if (staff.right && geometry.high.x - flat.back().x < .7 * pitch &&
                paper_beyond[2] > 1.8 * pitch && print[2] > .7 * pitch)
                ++clipped[1];
        }
        for (std::size_t side = 0; side < 2; ++side)
            if (clipped[side] >= 3 && 2 * clipped[side] >= static_cast<int>(fit.staves.size()))
                beyond[side * 2] = std::max(beyond[side * 2], print[side * 2]);
    }
    if (!whole_scan && !document.options.boundary && !prepared.projection->hasEdits() &&
        !prepared.projection->keystone() && fit.staves.size() >= 3 && physical->confidence >= .88 &&
        !fit.folds && document.pages.size() == 1 && print[1] > allowance &&
        paper_beyond[1] > 1.5 * print[1] && paper_beyond[1] < .2 * span)
        beyond[1] = std::max(beyond[1], print[1]);
    const auto sidesBeyond = [&](const std::array<double, 4> &distances) {
        return static_cast<int>(
            std::count_if(distances.begin(), distances.end(),
                          [&](double distance) { return distance > allowance; }));
    };
    const int paper_sides_beyond = sidesBeyond(paper_beyond);
    const bool clear_print = measured.robust_samples > 0;
    const std::string spread_side =
        document.pages.at(page).model.diagnostics.value("page_side", std::string());
    const std::size_t facing = spread_side == "left" ? 2 : spread_side == "right" ? 0 : 4;
    std::array<bool, 4> short_of_print{};
    int paper_sides_unexplained = 0;
    for (std::size_t side = 0; side < paper_beyond.size(); ++side) {
        short_of_print[side] = side != facing && clear_print && beyond[side] > allowance;
        paper_sides_unexplained += paper_beyond[side] > allowance && !short_of_print[side];
    }
    const bool scan_paper = paper_sides_beyond > 2 && scannedPage(document, physical, prepared);
    const bool corroborated = paper_sides_unexplained <= 2 || scan_paper;
    const int content_sides_beyond = sidesBeyond(beyond);
    bool cut_frame = false;
    if (document.pages.size() == 1 && !fit.folds && fit.evidence &&
        fit.evidence->reference_boundary == "printed border" &&
        fit.evidence->page_edges.size() >= 3 && physical->confidence >= .88) {
        const double radius =
            .003 * std::min(analysisSize(document).width, analysisSize(document).height);
        std::vector<cv::Point2f> poly;
        for (const auto &p : physical->boundary)
            poly.emplace_back(p);
        for (const auto &[side, row] : fit.evidence->page_edges) {
            int cut = 0;
            for (const auto &p : row)
                if (cv::pointPolygonTest(layers.outline, p, true) < radius &&
                    cv::pointPolygonTest(poly, p, true) > 3 * radius)
                    ++cut;
            if (cut >= 8 && cut > .24 * row.size())
                cut_frame = true;
        }
    }
    if (!cut_frame && clear_print && document.pages.size() == 1 && fit.staves.empty() &&
        !fit.folds && !prepared.projection->hasEdits() && !prepared.projection->keystone() &&
        paper_sides_beyond == 4 && physical->confidence >= .88 && !scan_paper) {
        const auto [least, most] = std::minmax({print[0], print[1], print[2], print[3]});
        const auto [inner, outer] =
            std::minmax({paper_beyond[0], paper_beyond[1], paper_beyond[2], paper_beyond[3]});
        if (least > allowance && most < 1.6 * least && inner > 1.5 * most &&
            outer < std::min(.2 * span, 5. * least))
            cut_frame =
                enclosingRulePair(grayPixels(document), *prepared.projection, geometry, print);
    }
    const bool cut_music = corroborated && (clipped_rows[0] || clipped_rows[1]);
    const bool suspect = cut_frame || cut_music ||
                         (corroborated && clear_print &&
                          content_sides_beyond >= (scan_paper && !whole_scan ? 2 : 1));
    PageBound bound{paper->low, paper->high, {}};
    for (std::size_t side = 0; side < bound.sides.size(); ++side)
        bound.sides[side] = paper_beyond[side] < -allowance;
    std::array<bool, 4> continuous{};
    if (!suspect && !clear_print && !whole_scan && document.pages.size() == 1 && !fit.folds &&
        fit.staves.empty() && !prepared.projection->hasEdits() &&
        !prepared.projection->keystone() && physical->confidence < .9 &&
        layers.diagnostics.contains("fractions") &&
        layers.diagnostics.at("fractions").value("page", 0.) > .85) {
        for (int side = 0; side < 4; ++side) {
            const bool vertical = side % 2 == 0;
            const double extent =
                vertical ? geometry.high.x - geometry.low.x : geometry.high.y - geometry.low.y;
            if (!bound.sides[side] || paper_beyond[side] > -.32 * extent)
                continue;
            const auto corner = side < 2 ? bound.low : bound.high;
            const double sign = side < 2 ? -1. : 1.;
            const auto normal =
                vertical ? cv::Point2d(sign * extent, 0.) : cv::Point2d(0., sign * extent);
            int crossed = 0;
            for (int i = 0; i < 32; ++i) {
                const double f = (i + 4.5) / 40.;
                auto p = bound.low + (bound.high - bound.low) * f;
                if (vertical)
                    p.x = corner.x;
                else
                    p.y = corner.y;
                if (continuousPaper(analysisPixels(document), layers.labels, int(Layer::Page),
                                    prepared.projection->forward(p - .035 * normal),
                                    prepared.projection->forward(p + .10 * normal)))
                    ++crossed;
            }
            if (crossed >= 20) {
                bound.sides[side] = false;
                continuous[side] = true;
            }
        }
    }
    const int layer_sides_beyond =
        static_cast<int>(std::count(bound.sides.begin(), bound.sides.end(), true));
    bool bounded = !suspect && paper_sides_beyond <= 2 && layer_sides_beyond >= 1;
    bool separate = false;
    if (bounded && !clear_print && !whole_scan && document.pages.size() == 1 && !fit.folds &&
        !document.options.boundary && fit.staves.empty() && !prepared.projection->hasEdits() &&
        !prepared.projection->keystone() && layers.diagnostics.contains("fractions") &&
        layers.diagnostics.at("fractions").value("printed", 0.) > .003) {
        separate = adjacentSheets({geometry.low, geometry.high}, {paper->low, paper->high});
        if (separate)
            bounded = false;
    }
    LayerPageCheck check;
    check.agrees = clear_print && corroborated && !suspect && !bounded && !whole_scan &&
                   !clipped[0] && !clipped[1];
    for (std::size_t side = 0; side < 4 && check.agrees; ++side) {
        const double extent =
            side % 2 ? geometry.high.y - geometry.low.y : geometry.high.x - geometry.low.x;
        check.agrees = std::abs(paper_beyond[side]) <= .005 * extent && print[side] < -.02 * extent;
    }
    check.report = nlohmann::json{
        {"allowance_flat", allowance},
        {"clipped_staff_ends", clipped},
        {"clipped_outer_staves", clipped_rows},
        {"clipped_printed_frame", cut_frame},
        {"content_beyond_layer_page_flat", beyond},
        {"robust_content_bounds_flat", {point(measured.robust_low), point(measured.robust_high)}},
        {"robust_content_samples", measured.robust_samples},
        {"clear_print", clear_print},
        {"content_bounds_flat", {point(measured.low), point(measured.high)}},
        {"layer_outline_bounds_flat", {point(geometry.low), point(geometry.high)}},
        {"paper_outline_bounds_flat", {point(paper->low), point(paper->high)}},
        {"paper_beyond_layer_page_flat", paper_beyond},
        {"print_beyond_layer_page_sides", short_of_print},
        {"paper_sides_beyond_layer_page", paper_sides_beyond},
        {"paper_corroborates_layer_page", corroborated},
        {"bilevel_scan_paper", scan_paper},
        {"uncorrected_scan", whole_scan},
        {"content_sides_beyond_layer_page", content_sides_beyond},
        {"layer_page_sides_beyond_paper", layer_sides_beyond},
        {"layer_page_beyond_paper_sides", bound.sides},
        {"layer_page_bounded_by_paper", bounded},
        {"physical_confidence", physical->confidence},
        {"layer_page_suspect", suspect}};
    if (std::count(continuous.begin(), continuous.end(), true))
        check.report["continuous_paper_sides"] = continuous;
    if (separate)
        check.report["opposite_leaves"] = true;
    if (bounded)
        check.bound = bound;
    if (suspect && !cut_frame && !cut_music && paper_sides_beyond > 2 && !scan_paper)
        check.print_beyond = marksBeyond(measured, geometry, short_of_print);
    return check;
}
} // namespace

namespace detail {
double outlineArea(const std::vector<cv::Point2d> &outline) {
    std::vector<cv::Point2f> points;
    for (const auto &point : outline)
        points.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
    return points.size() >= 3 ? cv::contourArea(points) : 0.;
}
} // namespace detail

namespace {
const char *paperInstead(const PaperOutline *physical, const LayerMeasurements &layers,
                         const std::optional<LayerPageCheck> &check, const RenderOptions &options) {
    if (physical && layers.outline.size() < 3)
        return "the layers found no page";
    if (physical && physical->diagnostics.contains("platen_strip"))
        return "the candidate covers a narrow strip of the paper";
    if (physical && physical->diagnostics.contains("projecting_frame"))
        return "the printed rules project beyond the corners";
    if (physical && physical->diagnostics.contains("paired_frame_sides"))
        return "a double border surrounds the page";
    if (physical &&
        (physical->diagnostics.contains("textured_platen") ||
         physical->diagnostics.contains("confirmed_on_platen")) &&
        cv::contourArea(layers.outline) > 1.12 * outlineArea(physical->boundary))
        return "the layers include the scan bed";
    if (physical && !contentCrop(options.crop) &&
        physical->diagnostics.contains("target_paper_on_sheet"))
        return "a slip on a sheet";
    if (physical && physical->boundary.size() >= 3 &&
        !physical->diagnostics.contains("target_paper_on_sheet") &&
        cv::contourArea(layers.outline) < .3 * outlineArea(physical->boundary))
        return "the layers' page is far smaller than the paper";
    if (check && check->report.value("layer_page_suspect", false) &&
        !(options.crop == "tight" && check->print_beyond))
        return "the layers' page is suspect";
    return nullptr;
}
Canvas engineLayerCrop(const Document &document, std::size_t page, Canvas canvas,
                       const detail::Options &combined, const RenderOptions &options,
                       detail::PreparedRenderPage &prepared,
                       const std::shared_ptr<const PaperOutline> &physical,
                       const std::shared_ptr<const LayerMeasurements> &layers,
                       const std::optional<LayerPageCheck> &check,
                       const PipelineCallbacks &callbacks) {
    using namespace detail;
    if (const char *reason = paperInstead(physical.get(), *layers, check, options)) {
        canvas = planClassicCrop(document, page, canvas, combined, options, prepared, callbacks);
        if (!canvas.crop.is_null()) {
            canvas.crop["layer_page_rejected"] = reason;
            if (check)
                canvas.crop["layer_page_check"] = check->report;
        }
        return canvas;
    }
    canvas = layerCropCanvas(document, document.pages.at(page), *layers, physical.get(),
                             check && check->bound ? &*check->bound : nullptr,
                             check && check->print_beyond ? &*check->print_beyond : nullptr, canvas,
                             *prepared.projection, combined, options, prepared, callbacks);
    if (!canvas.crop.is_null() && check)
        canvas.crop["layer_page_check"] = check->report;
    if (croppedToPage(canvas) || canvas.crop.value("no_op", false)) {
        canvas.page_mask = *cachedMeasurement(prepared, prepared.layer_page_mask,
                                              [&] { return layerPageMask(*layers); });
        canvas.crop["page_mask"] = "layers";
        if ((contentCrop(options.crop) ||
             canvas.crop.value("layer_page_bounded_by_paper", false)) &&
            physical && physical->boundary.size() >= 3) {
            canvas.page_mask =
                *cachedMeasurement(prepared, prepared.layer_page_mask_within_paper, [&] {
                    cv::Mat within;
                    cv::bitwise_and(canvas.page_mask,
                                    outlinePageMask(analysisSize(document), physical->boundary),
                                    within);
                    return within;
                });
            canvas.crop["page_mask"] = "layers within the paper outline";
        }
    }
    return canvas;
}
std::vector<cv::Point2d> flatPoints(const detail::PageProjection &projection,
                                    const std::vector<cv::Point2d> &points) {
    std::vector<cv::Point2d> flat;
    for (const auto &point : projection.inverse(points))
        if (detail::finite(point))
            flat.push_back(point);
    return flat;
}
std::vector<cv::Point2d> flatPoints(const detail::PageProjection &projection,
                                    const std::vector<cv::Point> &points) {
    return flatPoints(projection, std::vector<cv::Point2d>(points.begin(), points.end()));
}
detail::PreparedEvidence measurePageEvidence(const Document &document, std::size_t page,
                                             const PaperOutline *physical,
                                             const std::vector<cv::Point> &outline,
                                             detail::PreparedRenderPage &prepared,
                                             const PipelineCallbacks &callbacks, bool content) {
    using namespace detail;
    const auto start = std::chrono::steady_clock::now();
    const auto &projection = *prepared.projection;
    std::vector<cv::Point2d> engines;
    if (physical)
        engines = flatPoints(projection, physical->boundary);
    const auto layer_page = flatPoints(projection, outline);
    engines.insert(engines.end(), layer_page.begin(), layer_page.end());
    PreparedEvidence result;
    if (engines.size() < 3)
        return result;
    const auto geometry = canvasGeometry(document, prepared, callbacks);
    result.view = renderEvidenceView(document, projection, *geometry,
                                     cv::Rect2d(geometry->low, geometry->high), pointsBox(engines),
                                     callbacks);
    std::vector<std::unique_ptr<EvidenceSource>> sources;
    if (pageModelsAvailable())
        sources = pageEvidenceSources(readsSurface(CropCheckRules{}));
    const std::size_t page_sources = sources.size();
    if (content && contentModelsAvailable())
        for (auto &source : contentEvidenceSources())
            sources.push_back(std::move(source));
    auto gathered = gatherEvidence(sources, result.view, callbacks);
    if (sources.size() > page_sources) {
        PreparedEvidence content_evidence;
        content_evidence.evidence.assign(
            std::make_move_iterator(gathered.begin() + static_cast<std::ptrdiff_t>(page_sources)),
            std::make_move_iterator(gathered.end()));
        gathered.resize(page_sources);
        (void)cachedMeasurement(
            prepared, prepared.content_evidence, [&] { return std::move(content_evidence); },
            callbacks);
    }
    result.evidence = std::move(gathered);
    auto folds = pageFolds(document, page, callbacks);
    if (physical && physical->diagnostics.contains("folds_within_print"))
        keepPlacedFolds(folds);
    if (!folds.empty()) {
        cv::Mat beyond = cv::Mat::zeros(analysisSize(document), CV_8U);
        for (const auto &bound : folds)
            cv::fillPoly(
                beyond, std::vector<std::vector<cv::Point>>{beyondFold(bound, beyond.size())}, 255);
        result.beyond_folds = maskOnGrid(beyond, projection, result.view.grid);
    }
    result.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}
std::shared_ptr<const detail::PreparedEvidence>
pageEvidence(const Document &document, std::size_t page, const PaperOutline *physical,
             const LayerMeasurements &layers, detail::PreparedRenderPage &prepared,
             const PipelineCallbacks &callbacks, bool content = false) {
    return detail::cachedMeasurement(
        prepared, prepared.page_evidence,
        [&] {
            return measurePageEvidence(document, page, physical, layers.outline, prepared,
                                       callbacks, content);
        },
        callbacks);
}
std::shared_ptr<const detail::PreparedEvidence>
contentEvidence(const detail::PreparedEvidence &page_evidence, detail::PreparedRenderPage &prepared,
                const PipelineCallbacks &callbacks) {
    using namespace detail;
    return cachedMeasurement(
        prepared, prepared.content_evidence,
        [&] {
            const auto start = std::chrono::steady_clock::now();
            PreparedEvidence result;
            if (contentModelsAvailable())
                result.evidence = gatherEvidence(contentEvidenceSources(), page_evidence.view,
                                                 callbacks, page_evidence.evidence);
            result.seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            return result;
        },
        callbacks);
}
Canvas movedSide(Canvas canvas, detail::CropSide side, double to) {
    using detail::CropSide;
    const bool horizontal = side == CropSide::Top || side == CropSide::Bottom;
    const double density = horizontal ? canvas.yppu : canvas.ppu;
    const double origin = horizontal ? canvas.origin.y : canvas.origin.x;
    const int count = horizontal ? canvas.size.height : canvas.size.width;
    const double index = (to - origin) * density;
    constexpr double tolerance = 1e-6;
    if (side == CropSide::Left || side == CropSide::Top) {
        const double first =
            index > 0 ? std::ceil(index - tolerance) : std::floor(index + tolerance);
        const int kept = count - int(first);
        if (kept < 1)
            return canvas;
        if (horizontal) {
            canvas.origin.y += first / density;
            canvas.size.height = kept;
        } else {
            canvas.origin.x += first / density;
            canvas.size.width = kept;
        }
    } else {
        const double last =
            index < count - 1 ? std::floor(index + tolerance) : std::ceil(index - tolerance);
        const int kept = int(last) + 1;
        if (kept < 1)
            return canvas;
        if (horizontal)
            canvas.size.height = kept;
        else
            canvas.size.width = kept;
    }
    return canvas;
}
Canvas glyphExactSides(const Document &document, const detail::PageProjection &projection,
                       const detail::CanvasGeometry &geometry, Canvas canvas,
                       const std::array<bool, 4> &trimmed, const std::array<bool, 4> &capped,
                       const std::optional<cv::Rect2d> &accepted,
                       const std::optional<cv::Rect2d> &page, nlohmann::json &moved,
                       bool tight = false, bool handwriting = false) {
    using namespace detail;
    const double native = canvasForGeometry(geometry, Options{}).ppu;
    const cv::Mat source = sourceImage(document).bgr;
    if (!(native > 0.) || source.empty() || canvas.size.width < 1 || canvas.size.height < 1)
        return canvas;
    const cv::Point2d low(canvas.origin.x - .5 / canvas.ppu, canvas.origin.y - .5 / canvas.yppu);
    const cv::Point2d high(canvas.origin.x + (canvas.size.width - .5) / canvas.ppu,
                           canvas.origin.y + (canvas.size.height - .5) / canvas.yppu);
    const bool music = tight && document.pages.size() == 1 &&
                       document.pages.front().staves.size() >= 6 && !document.pages.front().folds &&
                       !document.options.boundary && !projection.keystone() &&
                       !projection.hasEdits();
    const double page_band = (tight ? .021 : .01) * std::max(high.x - low.x, high.y - low.y);
    const double grid_band = 3. / (native * std::max(document.analysis_scale, 1e-3));
    std::optional<cv::Rect2d> within = accepted ? accepted : page;
    if (accepted && page)
        within = *accepted & *page;
    const auto index = [](CropSide side) { return static_cast<std::size_t>(side); };
    std::array<int, 4> added{};
    for (const auto side : kCropSides) {
        if (capped[index(side)] || (tight && !trimmed[index(side)]))
            continue;
        const double band =
            handwriting || trimmed[index(side)] ? page_band : std::min(page_band, grid_band);
        const int across = std::max(2, int(std::ceil(band * native)));
        const bool horizontal = horizontalSide(side);
        const bool low_side = lowSide(side);
        const double at = horizontal ? (low_side ? low.y : high.y) : (low_side ? low.x : high.x);
        Canvas strip;
        strip.ppu = strip.yppu = native;
        const int along =
            std::max(1, int(std::ceil((horizontal ? high.x - low.x : high.y - low.y) * native)));
        const double start = at - across / native;
        const cv::Point2d edge = horizontal ? cv::Point2d(low.x, start) : cv::Point2d(start, low.y);
        strip.origin = edge + cv::Point2d(.5 / native, .5 / native);
        strip.size = horizontal ? cv::Size(along, 2 * across) : cv::Size(2 * across, along);
        cv::Mat gray;
        cv::cvtColor(
            renderRows(source, projection, document.analysis_scale, strip, 0, strip.size.height),
            gray, cv::COLOR_BGR2GRAY);
        const int diameter = std::max(5, across) | 1;
        cv::Mat closed, contrast;
        cv::morphologyEx(gray, closed, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_RECT, {diameter, diameter}));
        cv::subtract(closed, gray, contrast);
        const cv::Mat ink = contrast > (music ? 46 : tight ? 68 : 32);
        cv::Mat labels, stats, centres;
        const int count = cv::connectedComponentsWithStats(ink, labels, stats, centres, 8);
        if (count <= 1)
            continue;
        std::vector<double> sums(static_cast<std::size_t>(count), 0.);
        for (int y = 0; y < labels.rows; ++y) {
            const auto *row = labels.ptr<int>(y);
            const auto *c = contrast.ptr<std::uint8_t>(y);
            for (int x = 0; x < labels.cols; ++x)
                sums[static_cast<std::size_t>(row[x])] += c[x];
        }
        const double speck = std::max(6., std::pow((music ? .0016 : .003) * along, 2.));
        const auto first = [&](int i) {
            return stats.at<int>(i, horizontal ? cv::CC_STAT_TOP : cv::CC_STAT_LEFT);
        };
        const auto extent = [&](int i) {
            return stats.at<int>(i, horizontal ? cv::CC_STAT_HEIGHT : cv::CC_STAT_WIDTH);
        };
        const auto darkness = [&](int i) {
            return sums[static_cast<std::size_t>(i)] /
                   std::max(1, stats.at<int>(i, cv::CC_STAT_AREA));
        };
        std::vector<double> print;
        for (int i = 1; i < count; ++i) {
            const bool inside = low_side ? first(i) >= across : first(i) + extent(i) <= across;
            if (inside && stats.at<int>(i, cv::CC_STAT_AREA) >= speck)
                print.push_back(darkness(i));
        }
        double print_dark = 0.;
        if (!print.empty()) {
            std::nth_element(print.begin(), print.begin() + std::ptrdiff_t(print.size() / 2),
                             print.end());
            print_dark = print[print.size() / 2];
        }
        std::vector<int> along_low(static_cast<std::size_t>(count),
                                   std::numeric_limits<int>::max()),
            along_high(static_cast<std::size_t>(count), -1);
        for (int t = low_side ? 0 : across; t < (low_side ? across : 2 * across); ++t)
            for (int a = 0; a < along; ++a) {
                const int label = horizontal ? labels.at<int>(t, a) : labels.at<int>(a, t);
                if (label <= 0)
                    continue;
                auto &lo = along_low[static_cast<std::size_t>(label)];
                auto &hi = along_high[static_cast<std::size_t>(label)];
                lo = std::min(lo, a);
                hi = std::max(hi, a);
            }
        int outermost = across;
        for (int i = 1; i < count; ++i) {
            const int from = first(i), to = from + extent(i);
            const bool cut = from < across && to > across;
            const bool beyond_band = low_side ? from == 0 : to >= 2 * across;
            const bool into_crop = low_side ? to >= 2 * across : from == 0;
            const auto label = static_cast<std::size_t>(i);
            const bool line_along =
                along_high[label] >= 0 && along_high[label] - along_low[label] + 1 > along / 3;
            if (!cut || beyond_band || stats.at<int>(i, cv::CC_STAT_AREA) < speck ||
                (line_along && !into_crop) || (print_dark > 0. && darkness(i) < .55 * print_dark))
                continue;
            if (tight) {
                const int span =
                    stats.at<int>(i, horizontal ? cv::CC_STAT_WIDTH : cv::CC_STAT_HEIGHT);
                const double coverage =
                    stats.at<int>(i, cv::CC_STAT_AREA) / static_cast<double>(extent(i) * span);
                const int inside = low_side ? to - across : across - from;
                const bool marginal = music && !into_crop && span > .002 * along &&
                                      span < (horizontal ? .036 : .17) * along &&
                                      extent(i) > .002 * along && extent(i) < .022 * along &&
                                      extent(i) - inside < .013 * along && darkness(i) >= 61.;
                if (!marginal &&
                    (into_crop || darkness(i) < 95 || span < .0025 * along || span > .032 * along ||
                     extent(i) < .004 * along || extent(i) > .033 * along ||
                     inside < .13 * extent(i) || span < .23 * extent(i) || span > 2.5 * extent(i) ||
                     coverage < .12 || coverage > .76))
                    continue;
                const int position =
                    stats.at<int>(i, horizontal ? cv::CC_STAT_LEFT : cv::CC_STAT_TOP);
                if (std::min(position, along - position - span) < .012 * along)
                    continue;
                const cv::Rect glyph(
                    stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                    stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT));
                const int pad = std::max(3, cvRound(.002 * along));
                const cv::Rect surround = glyph + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad);
                if (surround != (surround & cv::Rect({}, gray.size())))
                    continue;
                cv::Mat frame(surround.size(), CV_8U, cv::Scalar(1));
                frame(glyph - surround.tl()).setTo(0);
                cv::Scalar paper, variation;
                cv::meanStdDev(gray(surround), paper, variation, frame);
                if (paper[0] < 102. || variation[0] > .24 * paper[0] ||
                    cv::mean(gray(glyph), labels(glyph) == i)[0] >
                        (marginal ? .67 : .47) * paper[0])
                    continue;
            }
            if (within && !music) {
                const cv::Rect2d mark(edge + cv::Point2d(stats.at<int>(i, cv::CC_STAT_LEFT),
                                                         stats.at<int>(i, cv::CC_STAT_TOP)) *
                                                 (1. / native),
                                      cv::Size2d(stats.at<int>(i, cv::CC_STAT_WIDTH) / native,
                                                 stats.at<int>(i, cv::CC_STAT_HEIGHT) / native));
                if ((mark & *within).area() <= 0.) {
                    const bool brace =
                        !tight && !handwriting && side == CropSide::Left && !into_crop &&
                        darkness(i) >= 95. && mark.br().x >= within->x - .006 * within->width &&
                        mark.y >= within->y && mark.br().y <= within->br().y &&
                        mark.height > .035 * within->height && mark.height < .32 * within->height &&
                        mark.width > .003 * within->width && mark.width < .022 * within->width &&
                        mark.height > 4. * mark.width &&
                        stats.at<int>(i, cv::CC_STAT_AREA) < .68 * mark.area() * native * native;
                    if (!brace)
                        continue;
                }
            }
            outermost = low_side ? std::min(outermost, from) : std::max(outermost, to);
        }
        const double density = horizontal ? canvas.yppu : canvas.ppu;
        double reach = std::abs(outermost - across) / native;
        if (tight && reach > 0.)
            reach += .002 * along / native;
        if (handwriting && reach > 0.)
            reach += grid_band;
        if (page) {
            const double bound = horizontal
                                     ? (low_side ? page->y - grid_band : page->br().y + grid_band)
                                     : (low_side ? page->x - grid_band : page->br().x + grid_band);
            reach = std::min(reach, std::max(0., (at - bound) * (low_side ? 1. : -1.)));
        }
        added[index(side)] = reach > 0. ? int(std::ceil(reach * density - 1e-6)) : 0;
    }
    if (std::all_of(added.begin(), added.end(), [](int pixels) { return pixels == 0; }))
        return canvas;
    canvas.origin -= cv::Point2d(added[index(CropSide::Left)] / canvas.ppu,
                                 added[index(CropSide::Top)] / canvas.yppu);
    canvas.size.width += added[index(CropSide::Left)] + added[index(CropSide::Right)];
    canvas.size.height += added[index(CropSide::Top)] + added[index(CropSide::Bottom)];
    for (const auto side : kCropSides)
        if (added[index(side)])
            moved[sideName(side)] = added[index(side)];
    return canvas;
}
bool checkedCrop(const Canvas &canvas) {
    return !canvas.crop.is_null() && !canvas.crop.value("blank", false) &&
           canvas.crop.contains("bounds_flat");
}
cv::Rect2d cropRectangle(const Canvas &canvas) {
    const auto &bounds = canvas.crop.at("bounds_flat");
    return cv::Rect2d(cv::Point2d(bounds[0][0].get<double>(), bounds[0][1].get<double>()),
                      cv::Point2d(bounds[1][0].get<double>(), bounds[1][1].get<double>()));
}
bool darkCorner(const Document &document, const detail::PageProjection &projection,
                const Canvas &canvas) {
    const auto box = cropRectangle(canvas);
    const cv::Mat gray = grayPixels(document);
    for (int sx : {-1, 1})
        for (int sy : {-1, 1}) {
            const auto sample = [&](double x, double y) {
                auto p = projection.forward({box.x + (sx > 0 ? x : 1. - x) * box.width,
                                             box.y + (sy > 0 ? y : 1. - y) * box.height});
                if (!detail::finite(p) || p.x < 0 || p.y < 0 || p.x > gray.cols - 1 ||
                    p.y > gray.rows - 1)
                    return -1;
                return int(gray.at<uchar>(cvRound(p.y), cvRound(p.x)));
            };
            int contrast = 0;
            for (int i = 1; i <= 12; ++i) {
                const double t = i * .0015;
                for (int side = 0; side < 2; ++side) {
                    int out = side ? sample(.001, t) : sample(t, .001);
                    if (out >= 0 && out < 90 && sample(.025 + t, .025 + t) > out + 55)
                        ++contrast;
                }
            }
            if (contrast >= 5)
                return true;
        }
    return false;
}

bool clearMargins(const Canvas &canvas) {
    if (canvas.crop.value("content_conflict", false) ||
        canvas.crop.value("physical_page_area_retained", 0.) < .96 ||
        canvas.crop.contains("layer_page_rejected"))
        return false;
    const auto bounds = canvas.crop.value("protected_content_bounds_flat", nlohmann::json());
    if (!bounds.is_array() || bounds.size() != 2)
        return false;
    const auto box = cropRectangle(canvas);
    return bounds[0][0].get<double>() > box.x + .01 * box.width &&
           bounds[1][0].get<double>() < box.br().x - .01 * box.width &&
           bounds[0][1].get<double>() > box.y + .01 * box.height &&
           bounds[1][1].get<double>() < box.br().y - .01 * box.height;
}
double systemExtension(const std::vector<cv::Rect2d> &staves, const cv::Rect2d &box,
                       const cv::Rect2d &paper, bool above) {
    int count = 0;
    double first = paper.br().y, last = paper.y;
    for (const auto &row : staves) {
        const double middle = row.y + .5 * row.height;
        if (above ? middle >= box.y : middle <= box.br().y)
            continue;
        if (row.width < .55 * box.width || row.height < .003 * paper.height ||
            row.height > .065 * paper.height || (row & paper).area() < .97 * row.area())
            continue;
        for (const auto &other : staves) {
            const double overlap = std::min(row.br().x, other.br().x) - std::max(row.x, other.x);
            if ((other & box).area() < .8 * other.area() ||
                overlap < .82 * std::max(row.width, other.width) ||
                std::abs(other.height - row.height) > .25 * row.height)
                continue;
            first = std::min(first, middle);
            last = std::max(last, middle);
            ++count;
            break;
        }
    }
    if (count < 2 || last - first <= .02 * paper.height)
        return 0.;
    const double distance = above ? box.y - first : last - box.br().y;
    return std::min(35.,
                    100. * (distance + .085 * paper.height) / std::max(paper.width, paper.height));
}

std::vector<cv::Point2d> contentPage(const Document &document,
                                     const detail::PageProjection &projection,
                                     const LayerMeasurements &layers, const PaperOutline *physical,
                                     detail::PreparedRenderPage &prepared,
                                     bool layer_page_rejected) {
    std::vector<cv::Point2d> page;
    if (!layer_page_rejected ||
        (document.pages.size() != 2 && !scannedPage(document, physical, prepared)))
        page = flatPoints(projection, layers.outline);
    if (page.size() < 3 && physical)
        page = flatPoints(projection, physical->boundary);
    return page;
}
detail::EvidenceView contentMarksView(const Document &document,
                                      detail::PreparedRenderPage &prepared,
                                      const cv::Rect2d &page_box, const cv::Rect2d &box,
                                      const PipelineCallbacks &callbacks) {
    using namespace detail;
    EvidenceView fine;
    const double fine_scale = std::clamp(document.analysis_scale, kViewScale, 1.);
    if (fine_scale > 1.2 * kViewScale) {
        const auto &projection = *prepared.projection;
        const auto geometry = canvasGeometry(document, prepared, callbacks);
        cv::Rect2d region = page_box | box;
        const double margin = .04 * std::max(region.width, region.height);
        region = cv::Rect2d(region.x - margin, region.y - margin, region.width + 2. * margin,
                            region.height + 2. * margin) &
                 cv::Rect2d(geometry->low, geometry->high);
        if (region.area() > 0.)
            fine = renderEvidenceView(document, projection, *geometry, region, page_box, callbacks,
                                      fine_scale);
    }
    return fine;
}
Canvas sampledPaper(const Document &document, const detail::PageProjection &projection,
                    const detail::CanvasGeometry &geometry, Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 1 || !document.pages.front().staves.empty() ||
        document.pages.front().folds || projection.hasEdits() || document.options.boundary ||
        !canvas.crop.value("content_conflict", false) ||
        !canvas.crop.contains("layer_page_check") ||
        !canvas.crop.contains("protected_content_bounds_flat"))
        return canvas;
    const auto &check = canvas.crop.at("layer_page_check");
    if (!check.value("clear_print", false) ||
        !check.value("paper_corroborates_layer_page", false) ||
        !check.contains("content_bounds_flat") || check.at("content_bounds_flat").size() != 2)
        return canvas;
    const auto content = check.at("content_bounds_flat");
    const auto size = analysisSize(document);
    const double native = canvasForGeometry(geometry, Options{}).ppu * document.analysis_scale;
    for (const auto side : kCropSides) {
        const bool horizontal = horizontalSide(side), low = lowSide(side);
        const int end = low ? 0 : 1, sign = low ? 1 : -1, axis = horizontal ? 1 : 0;
        const double width = (canvas.size.width - 1.) / canvas.ppu;
        const double height = (canvas.size.height - 1.) / canvas.yppu;
        const double length = horizontal ? width : height;
        if (!(native * length >= 900. && native * length < 16000.))
            continue;
        const double edge =
            horizontal ? canvas.origin.y + end * height : canvas.origin.x + end * width;
        const double mark = content[end][axis].get<double>();
        const double gap = sign * (mark - edge);
        if (gap < length * .01)
            continue;
        const double limit = low ? 0. : (horizontal ? size.height : size.width) - 1.;
        double inset = 0.;
        for (int j = 0; j <= 64; ++j) {
            const double offset = length * j / 64.;
            const auto p =
                projection.forward(horizontal ? cv::Point2d(canvas.origin.x + offset, edge)
                                              : cv::Point2d(edge, canvas.origin.y + offset));
            if (sign * ((horizontal ? p.y : p.x) - limit) >= 0.)
                continue;
            const auto q =
                projection.inverse(horizontal ? cv::Point2d(p.x, limit) : cv::Point2d(limit, p.y));
            inset = std::max(inset, sign * ((horizontal ? q.y : q.x) - edge));
        }
        if (!(inset * native >= 4. && inset < .03 * length && inset + 8. / native < gap))
            continue;
        const int expected = cvRound(inset * native);
        const int along = cvRound(length * native) + 1;
        const double start = low ? edge : edge - (expected + 15.) / native;
        Canvas strip;
        strip.origin =
            horizontal ? cv::Point2d(canvas.origin.x, start) : cv::Point2d(start, canvas.origin.y);
        strip.size = horizontal ? cv::Size(along, expected + 16) : cv::Size(expected + 16, along);
        strip.ppu = horizontal ? (along - 1.) / length : native;
        strip.yppu = horizontal ? native : (along - 1.) / length;
        auto band =
            renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height);
        if (!horizontal)
            cv::transpose(band, band);
        if (!low)
            cv::flip(band, band, 0);
        const double density = horizontal ? canvas.yppu : canvas.ppu;
        const int trim = blankFrameInset(band, expected);
        if (!trim)
            continue;
        const int pixels = cvCeil(trim * density / native);
        if (pixels / density + 2. / native >= gap)
            continue;
        const double to = edge + sign * pixels / density;
        canvas = movedSide(std::move(canvas), side, to);
        report["unsampled_pixels"][sideName(side)] = pixels;
        auto &bounds = canvas.crop.at("protected_content_bounds_flat");
        if (sign * (to - bounds[end][axis].get<double>()) > 0.) {
            if (!report.contains("engines_protected_content_bounds_flat"))
                report["engines_protected_content_bounds_flat"] = bounds;
            bounds[end][axis] = to;
        }
    }
    return canvas;
}

Canvas pairedMusicEdges(const Document &document, std::size_t page,
                        const detail::PageProjection &projection,
                        const detail::CanvasGeometry &geometry, Canvas canvas,
                        nlohmann::json &report) {
    using namespace detail;
    const auto &fit = document.pages.at(page);
    if (document.pages.size() != 2 || fit.staves.size() < 4 || fit.folds || projection.hasEdits() ||
        !canvas.crop.contains("protected_content_bounds_flat") ||
        !canvas.crop.contains("layer_page_check") || canvas.crop.contains("layer_page_rejected"))
        return canvas;
    const auto &check = canvas.crop.at("layer_page_check");
    if (!check.value("clear_print", false) || check.value("physical_confidence", 0.) < .75)
        return canvas;
    const auto &marks = canvas.crop.at("protected_content_bounds_flat");
    const bool bounded = check.value("layer_page_bounded_by_paper", false);
    const auto &support =
        check.at(bounded ? "layer_outline_bounds_flat" : "paper_outline_bounds_flat");
    if (!bounded && !canvas.crop.value("content_conflict", false))
        return canvas;
    const double native = canvasForGeometry(geometry, Options{}).ppu * document.analysis_scale;
    const auto first = canvas.origin;
    const auto last = first + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                          (canvas.size.height - 1.) / canvas.yppu);
    const double unit = native * std::min(last.x - first.x, last.y - first.y);
    if (!(unit >= 900. && unit < 20000.))
        return canvas;
    const int edge = cvRound(.039 * unit);
    for (const auto side : kCropSides) {
        const bool horizontal = horizontalSide(side), low = lowSide(side);
        if (bounded && (horizontal || low != (page == 0)))
            continue;
        const int end = low ? 0 : 1, axis = horizontal ? 1 : 0;
        const double at = horizontal ? (low ? first.y : last.y) : (low ? first.x : last.x);
        const double mark = marks[end][axis].get<double>();
        const double extent = (support[end][axis].get<double>() - at) * (low ? -native : native);
        if (std::abs(mark - at) * native > .006 * unit || extent < .86 * edge)
            continue;
        const double length = horizontal ? last.x - first.x : last.y - first.y;
        if (!(length * native < 20000.))
            continue;
        const int along = cvRound(length * native) + 1;
        const double start = at - (low ? edge : edge - 1) / native;
        Canvas strip;
        strip.origin = horizontal ? cv::Point2d(first.x, start) : cv::Point2d(start, first.y);
        strip.size = horizontal ? cv::Size(along, 2 * edge) : cv::Size(2 * edge, along);
        strip.ppu = strip.yppu = native;
        cv::Mat gray;
        cv::cvtColor(
            renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height), gray,
            cv::COLOR_BGR2GRAY);
        if (horizontal)
            cv::transpose(gray, gray);
        if (!low)
            cv::flip(gray, gray, 1);
        const int add = clippedMusicEdge(gray, !bounded);
        if (add <= 0 || add >= extent)
            continue;
        const double density = horizontal ? canvas.yppu : canvas.ppu;
        const int pixels = cvCeil(add * density / native - 1e-6);
        const double to = at + (low ? -pixels : pixels) / density;
        canvas = movedSide(std::move(canvas), side, to);
        report["paired_print_pixels"][sideName(side)] = pixels;
    }
    return canvas;
}
Canvas preserveGutterPrint(const Document &document, std::size_t page,
                           const detail::PageProjection &projection,
                           const detail::CanvasGeometry &geometry, Canvas canvas,
                           nlohmann::json &report) {
    using namespace detail;
    const auto &fit = document.pages.at(page);
    if (document.pages.size() != 2 || fit.folds || projection.hasEdits() ||
        document.options.boundary || !canvas.crop.contains("layer_page_check") ||
        !canvas.crop.at("layer_page_check").value("clear_print", false))
        return canvas;
    const double native = canvasForGeometry(geometry, Options{}).ppu;
    const double height = canvas.size.height * native / canvas.yppu;
    if (!(height >= 600 && height < 20000))
        return canvas;
    const bool left = page == 1;
    const double at = canvas.origin.x + (left ? 0. : (canvas.size.width - 1.) / canvas.ppu);
    const int edge = cvRound(.017 * height);
    Canvas strip;
    strip.ppu = strip.yppu = native;
    strip.size = {2 * edge, cvRound(height)};
    strip.origin = {at - (left ? edge : edge - 1) / native, canvas.origin.y};
    cv::Mat gray;
    cv::cvtColor(renderRows(sourceImage(document).bgr, projection, document.analysis_scale, strip,
                            0, strip.size.height),
                 gray, cv::COLOR_BGR2GRAY);
    if (!left)
        cv::flip(gray, gray, 1);
    const int add = clippedGutterPrint(gray);
    if (!add)
        return canvas;
    const auto side = left ? CropSide::Left : CropSide::Right;
    const int pixels = cvCeil(add * canvas.ppu / native - 1e-6);
    report["gutter_print_pixels"][sideName(side)] = pixels;
    return movedSide(std::move(canvas), side, at + (left ? -pixels : pixels) / canvas.ppu);
}

int slurAtGutter(const Document &document, const detail::PageProjection &projection,
                 const Canvas &canvas, double at) {
    using namespace detail;
    const double native = canvas.ppu * document.analysis_scale;
    const int along = cvRound((canvas.size.height - 1.) * native / canvas.yppu) + 1;
    if (along < 900 || along > 10000)
        return 0;
    const int edge = cvRound(.045 * along);
    Canvas strip;
    strip.ppu = strip.yppu = native;
    strip.size = {edge + cvRound(.02 * along), along};
    strip.origin = {at - edge / native, canvas.origin.y};
    cv::Mat gray, light, labels, stats, centers;
    cv::cvtColor(renderRows(analysisPixels(document), projection, 1., strip, 0, along), gray,
                 cv::COLOR_BGR2GRAY);
    const int diameter = cvRound(.006 * along) | 1;
    cv::morphologyEx(gray, light, cv::MORPH_CLOSE, cv::Mat::ones(diameter, diameter, CV_8U));
    const int count = cv::connectedComponentsWithStats(light - gray > 48, labels, stats, centers);
    int reach = 0;
    for (int i = 1; i < count; ++i) {
        const auto *s = stats.ptr<int>(i);
        const int x = s[0], y = s[1], w = s[2], h = s[3];
        const int end = x + w - edge;
        if (x > edge / 4 || end < 3 || end > .012 * along || y < .03 * along ||
            y + h > .97 * along || h < .002 * along || h > .015 * along || w < 5 * h || s[4] < w ||
            s[4] > .5 * w * h)
            continue;
        reach = std::max(reach, end);
    }
    if (!reach)
        return 0;
    const auto margin = gray.colRange(edge, edge + reach);
    if (cv::countNonZero(margin < 145) > .12 * margin.total() ||
        cv::countNonZero(margin < 65) > .006 * margin.total())
        return 0;
    return cvCeil((reach + 1.) * canvas.ppu / native);
}

Canvas facingPrint(const Document &document, std::size_t page,
                   const detail::PageProjection &projection, const LayerMeasurements &layers,
                   Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 2 || document.pages[page].staves.size() < 4 ||
        projection.hasEdits() || document.pages[page].folds ||
        !layers.diagnostics.contains("leaf_sides"))
        return canvas;
    const bool left = page == 1;
    const auto side = left ? CropSide::Left : CropSide::Right;
    const auto &sides = layers.diagnostics.at("leaf_sides");
    const auto key = sideName(side);
    if (!sides.contains(key))
        return canvas;
    const auto &edge = sides.at(key);
    if (edge.value("beyond", "") != "facing" || edge.value("confidence", 0.) < .85 ||
        !edge.contains("line") || edge.at("line").size() < 12)
        return canvas;
    bool fold = false;
    if (layers.diagnostics.contains("folds"))
        for (const auto &v : layers.diagnostics.at("folds"))
            fold |= v.value("bounds_page", false) && v.value("support", 0.) > .75;
    if (!fold)
        return canvas;
    const double at = canvas.origin.x + (left ? 0. : (canvas.size.width - 1.) / canvas.ppu);
    const double sign = left ? -1. : 1.;
    std::vector<double> distances;
    for (const auto &p : edge.at("line")) {
        const auto flat = projection.inverse(cv::Point2d(p[0].get<double>(), p[1].get<double>()));
        const double y = (flat.y - canvas.origin.y) * canvas.yppu;
        if (std::isfinite(flat.x) && y >= 0. && y < canvas.size.height)
            distances.push_back((flat.x - at) * sign * canvas.ppu);
    }
    if (distances.size() < 12)
        return canvas;
    std::sort(distances.begin(), distances.end());
    const int span = canvas.size.width;
    const double low = distances[distances.size() / 10];
    const double high = distances[distances.size() * 9 / 10];
    if (distances.front() < 0. || low < .002 * span || high > .075 * span ||
        high - low > .018 * span)
        return canvas;
    if (!left && high < .012 * span && high - low < .008 * span) {
        const int stroke = slurAtGutter(document, projection, canvas, at);
        if (stroke > 0) {
            report["gutter_stroke_pixels"][key] = stroke;
            const double to = at + stroke / canvas.ppu;
            return movedSide(std::move(canvas), side, to);
        }
    }
    const double guard = low < .004 * span ? .001 : .0016;
    const int add = cvFloor(std::min(low - guard * span, distances.front() - 2.));
    const double native = canvas.ppu * document.analysis_scale;
    if (add < 4 || !(native > 0.))
        return canvas;
    const int across = cvRound(add * native / canvas.ppu);
    const int along = cvRound((canvas.size.height - 1.) * native / canvas.yppu) + 1;
    if (across < 3 || across > 800 || along < 600 || along > 20000)
        return canvas;
    const int inside = std::max(across, cvRound(.04 * along));
    Canvas strip;
    strip.ppu = strip.yppu = native;
    strip.size = {across + inside + 1, along};
    strip.origin = {at - (left ? across : inside) / native, canvas.origin.y};
    cv::Mat gray;
    cv::cvtColor(renderRows(analysisPixels(document), projection, 1., strip, 0, along), gray,
                 cv::COLOR_BGR2GRAY);
    if (!left)
        cv::flip(gray, gray, 1);
    if (!cutAtGutter(gray, across))
        return canvas;
    const double to = at + sign * add / canvas.ppu;
    canvas = movedSide(std::move(canvas), side, to);
    report["facing_print_pixels"][key] = add;
    return canvas;
}
Canvas folioCrop(const Document &document, const detail::PageProjection &projection,
                 const detail::CanvasGeometry &geometry, Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 1 || document.pages.front().staves.size() < 4 ||
        document.pages.front().folds || projection.hasEdits() ||
        !canvas.crop.value("content_conflict", false) ||
        !canvas.crop.contains("protected_content_bounds_flat"))
        return canvas;
    const double native = canvasForGeometry(geometry, Options{}).ppu * document.analysis_scale;
    const double width = (canvas.size.width - 1.) * native / canvas.ppu;
    const double height = (canvas.size.height - 1.) * native / canvas.yppu;
    if (!(std::min(width, height) >= 900. && std::max(width, height) < 20000.))
        return canvas;
    const int edge = cvRound(.012 * std::min(width, height));
    const auto marks = canvas.crop.at("protected_content_bounds_flat");
    for (const auto side : {CropSide::Left, CropSide::Right}) {
        const bool left = side == CropSide::Left;
        const double at = canvas.origin.x + (left ? 0. : (canvas.size.width - 1.) / canvas.ppu);
        const double mark = marks[left ? 0 : 1][0].get<double>();
        if (std::abs(at - mark) * native > .75 * edge)
            continue;
        Canvas strip;
        strip.ppu = strip.yppu = native;
        const bool bracket = left && !document.options.boundary &&
                             canvas.crop.value("layer_page_check", nlohmann::json::object())
                                 .value("clear_print", false);
        const int extra = bracket ? edge : 0;
        strip.size = {5 * edge + 1 + extra, cvRound(height) + 1};
        strip.origin = {at - (left ? edge + extra : 4 * edge) / native, canvas.origin.y};
        auto band =
            renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height);
        if (!left)
            cv::flip(band, band, 1);
        const int folio = clippedFolio(band.colRange(extra, band.cols), edge);
        const int add = bracket ? clippedBracket(band, edge) : 0;
        const int pixels = cvCeil(std::max(folio, add) * canvas.ppu / native - 1e-6);
        if (pixels > 0) {
            const double to = at + (left ? -pixels : pixels) / canvas.ppu;
            canvas = movedSide(std::move(canvas), side, to);
            report[add > folio ? "bracket_pixels" : "folio_pixels"][sideName(side)] = pixels;
        }
    }
    return canvas;
}
Canvas repairedGutter(const Document &document, const detail::PageProjection &projection,
                      const LayerMeasurements &layers, Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 1 || document.pages.front().staves.size() < 6 ||
        document.pages.front().folds || projection.hasEdits() || document.options.boundary ||
        !layers.diagnostics.contains("sides") || !canvas.crop.contains("layer_page_check"))
        return canvas;
    const auto &check = canvas.crop.at("layer_page_check");
    if (!check.value("clear_print", false) ||
        !check.value("paper_corroborates_layer_page", false) ||
        !check.contains("content_bounds_flat") || check.at("content_bounds_flat").size() != 2)
        return canvas;
    const double width = (canvas.size.width - 1.) / canvas.ppu;
    const double height = (canvas.size.height - 1.) / canvas.yppu;
    const double scale = kBindingWidth / width;
    if (!(height * scale >= 900. && height * scale < 2100.))
        return canvas;
    for (const auto side : {CropSide::Left, CropSide::Right}) {
        const auto &sides = layers.diagnostics.at("sides");
        const auto key = sideName(side);
        if (!sides.contains(key))
            continue;
        const auto &found = sides.at(key);
        if (found.value("leaf_choice", "") != "background beyond" || !found.contains("leaf"))
            continue;
        const auto &leaf = found.at("leaf");
        const double ratio = numberAt(leaf, "ratio");
        if (!(ratio >= .48 && ratio <= .85 && numberAt(leaf, "hue_step") >= 14. &&
              numberAt(leaf, "support") >= .62))
            continue;
        const bool left = side == CropSide::Left;
        Canvas view;
        view.origin = canvas.origin - cv::Point2d(left ? kBindingMargin / scale : 0., 0.);
        view.ppu = scale;
        view.size = {kBindingWidth + kBindingMargin, cvRound(height * scale) + 1};
        view.yppu = (view.size.height - 1.) / height;
        auto frame =
            renderRows(analysisPixels(document), projection, 1., view, 0, view.size.height);
        if (left)
            cv::flip(frame, frame, 1);
        const auto kept = repairedBinding(frame);
        if (kept.empty())
            continue;
        const int add = cvFloor((kept.width - kBindingWidth) * canvas.ppu / scale);
        const int top = cvCeil(kept.y * canvas.yppu / view.yppu);
        const int bottom = cvCeil((view.size.height - kept.br().y) * canvas.yppu / view.yppu);
        if (add <= 0 || top + bottom >= canvas.size.height)
            continue;
        const auto &marks = check.at("content_bounds_flat");
        if ((top && canvas.origin.y + (top + 2.) / canvas.yppu >= marks[0][1].get<double>()) ||
            (bottom &&
             canvas.origin.y + height - (bottom + 2.) / canvas.yppu <= marks[1][1].get<double>()))
            continue;
        canvas.origin += cv::Point2d(left ? -add / canvas.ppu : 0., top / canvas.yppu);
        canvas.size += cv::Size(add, -top - bottom);
        if (canvas.crop.contains("protected_content_bounds_flat")) {
            auto &bounds = canvas.crop.at("protected_content_bounds_flat");
            const double last = canvas.origin.y + (canvas.size.height - 1.) / canvas.yppu;
            if (bounds[0][1] < canvas.origin.y || bounds[1][1] > last) {
                report["engines_protected_content_bounds_flat"] = bounds;
                bounds[0][1] = std::max(bounds[0][1].get<double>(), canvas.origin.y);
                bounds[1][1] = std::min(bounds[1][1].get<double>(), last);
            }
        }
        report["binding_pixels"] = {{key, add}, {"top", -top}, {"bottom", -bottom}};
        break;
    }
    return canvas;
}
Canvas printedEdgeCrop(const Document &document, const detail::PageProjection &projection,
                       const detail::CanvasGeometry &geometry, const PaperOutline &paper,
                       Canvas canvas, nlohmann::json &report) {
    using namespace detail;
    if (document.pages.size() != 1 || projection.hasEdits() ||
        !canvas.crop.contains("interior_bounds_flat") || paper.confidence < .75)
        return canvas;
    const auto &fit = document.pages.front();
    if (!fit.evidence || fit.folds || !fit.staves.empty())
        return canvas;
    const bool frame = fit.model.diagnostics.contains("paired_frame_alignment") &&
                       paper.diagnostics.contains("paired_frame_sides");
    const double native = canvasForGeometry(geometry, Options{}).ppu * document.analysis_scale;
    const double unit = native * std::min((canvas.size.width - 1.) / canvas.ppu,
                                          (canvas.size.height - 1.) / canvas.yppu);
    const double guard = canvas.crop.value("inward_guard_flat", 0.) * native;
    if (!(unit >= 900. && unit < 20000.) || (!frame && guard < .003 * unit))
        return canvas;
    const auto marks = canvas.crop.at("protected_content_bounds_flat");
    const int width = cvRound(frame ? .006 * unit : std::min(.004 * unit, .5 * guard));
    if (width < 3 || paper.boundary.size() < 3)
        return canvas;
    const cv::Mat source = analysisPixels(document);
    std::vector<cv::Point2f> outline(paper.boundary.begin(), paper.boundary.end());
    for (const auto side : kCropSides) {
        if (frame &&
            fit.model.diagnostics.at("paired_frame_alignment").value("unpaired_side", "") ==
                sideName(side))
            continue;
        const bool horizontal = horizontalSide(side), low = lowSide(side);
        const auto first = canvas.origin;
        const auto last = first + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                              (canvas.size.height - 1.) / canvas.yppu);
        const auto edge = low ? first : last;
        const double at = horizontal ? edge.y : edge.x;
        const double length = horizontal ? last.x - first.x : last.y - first.y;
        if (!(length > 0. && length * native < 20000.))
            continue;
        if (!frame) {
            const double mark = marks[low ? 0 : 1][horizontal ? 1 : 0].get<double>();
            if (std::abs(mark - at) * native > guard + 1.)
                continue;
            const double outer = at + (low ? -width : width) / native;
            bool outside = false;
            for (int k = 0; k <= 128 && !outside; ++k) {
                const double offset = k * length / 128.;
                const cv::Point2d p = horizontal ? cv::Point2d(first.x + offset, outer)
                                                 : cv::Point2d(outer, first.y + offset);
                const auto point = projection.forward(p);
                outside = !std::isfinite(point.x) || !std::isfinite(point.y) ||
                          cv::pointPolygonTest(outline, cv::Point2f(point), true) < -1.;
            }
            if (outside)
                continue;
        }
        Canvas strip;
        const int along = cvRound(length * native) + 1;
        const double start = at - (low ? width : 2 * width - 1) / native;
        strip.origin = horizontal ? cv::Point2d(first.x, start) : cv::Point2d(start, first.y);
        strip.size = horizontal ? cv::Size(along, 3 * width) : cv::Size(3 * width, along);
        strip.ppu = horizontal ? (along - 1.) / length : native;
        strip.yppu = horizontal ? native : (along - 1.) / length;
        auto band = renderRows(source, projection, 1., strip, 0, strip.size.height);
        if (!horizontal)
            cv::transpose(band, band);
        if (!low)
            cv::flip(band, band, 0);
        const int inset = printedEdgeInset(band, frame);
        const double density = horizontal ? canvas.yppu : canvas.ppu;
        const int pixels = cvRound(inset * density / native);
        if (pixels) {
            const double to = at + (low ? pixels : -pixels) / density;
            canvas = movedSide(std::move(canvas), side, to);
            report["printed_edge_pixels"][sideName(side)] = -pixels;
            if (frame && pixels > 0) {
                auto &bounds = canvas.crop.at("protected_content_bounds_flat");
                auto &bound = bounds[low ? 0 : 1][horizontal ? 1 : 0];
                if (low ? bound.get<double>() < to : bound.get<double>() > to) {
                    report["engines_protected_content_bounds_flat"] = marks;
                    bound = to;
                }
            }
        }
    }
    return canvas;
}

Canvas evidenceCheckedCrop(const Document &document, std::size_t page, Canvas engines,
                           const std::function<std::optional<cv::Rect2d>()> &classic_crop,
                           const PaperOutline *physical, const LayerMeasurements &layers,
                           const RenderOptions &options, detail::PreparedRenderPage &prepared,
                           const PipelineCallbacks &callbacks,
                           const std::optional<cv::Rect2d> &stage1_page = std::nullopt,
                           const detail::EvidenceView *marks_view = nullptr,
                           bool for_content = false) {
    using namespace detail;
    if (!checkedCrop(engines))
        return engines;
    const bool content = contentCrop(options.crop);
    const auto evidence =
        pageEvidence(document, page, physical, layers, prepared, callbacks, content || for_content);
    const std::vector<Evidence> *models = &evidence->evidence;
    std::shared_ptr<const PreparedEvidence> content_evidence;
    std::vector<Evidence> with_content;
    if (content && !evidence->view.bgr.empty()) {
        content_evidence = contentEvidence(*evidence, prepared, callbacks);
        with_content = evidence->evidence;
        with_content.insert(with_content.end(), content_evidence->evidence.begin(),
                            content_evidence->evidence.end());
        models = &with_content;
    }
    if (evidence->view.bgr.empty())
        return engines;
    checkCancelled(callbacks);
    const auto &projection = *prepared.projection;
    const cv::Rect2d box = cropRectangle(engines);
    const bool handwriting = content && options.content_handwriting &&
                             !layers.handwriting.empty() &&
                             cv::countNonZero(layers.handwriting) > 0;
    const auto canvas_geometry = canvasGeometry(document, prepared, callbacks);
    std::vector<cv::Rect2d> staff_boxes;
    const auto &fit = document.pages.at(page);
    const auto unfitted =
        uncorrected(fit) ? unfittedStaves(document, prepared, callbacks) : nullptr;
    for (const auto &staff : unfitted ? *unfitted : fit.staves) {
        std::vector<cv::Point2d> points;
        for (std::size_t i = 0; i < staff.x.size() && i < staff.y.size(); ++i)
            for (const int line : {0, 4})
                if (std::isfinite(staff.x[i]) && std::isfinite(staff.y[i][line]))
                    points.emplace_back(staff.x[i], staff.y[i][line]);
        if (staff.left)
            points.push_back(*staff.left);
        if (staff.right)
            points.push_back(*staff.right);
        const auto flat = flatPoints(projection, points);
        if (flat.size() >= 2)
            staff_boxes.push_back(pointsBox(flat));
    }
    const auto apply = [&](const CropChecks &checks) {
        nlohmann::json report = {
            {"models", !models->empty()},
            {"sources", nlohmann::json::array()},
            {"seconds", evidence->seconds + (content_evidence ? content_evidence->seconds : 0.)},
            {"checks", checksReport(checks)}};
        for (const auto &source : *models)
            report["sources"].push_back(evidenceReport(source));
        Canvas canvas = engines;
        for (const auto &correction : checks.corrections)
            canvas = movedSide(std::move(canvas), correction.side, correction.to);
        if (content) {
            std::array<bool, 4> trimmed{}, capped{};
            for (const auto &correction : checks.corrections) {
                const auto s = static_cast<std::size_t>(correction.side);
                capped[s] = capped[s] || correction.check == "fold crossed";
                trimmed[s] = trimmed[s] || correction.to != correction.from;
            }
            std::optional<cv::Rect2d> accepted;
            const auto outlying = checks.report.value("layers", nlohmann::json::object())
                                      .value("outlying_flat", nlohmann::json());
            if (outlying.is_array() && outlying.size() == 4)
                accepted =
                    cv::Rect2d(cv::Point2d(outlying[0].get<double>(), outlying[1].get<double>()),
                               cv::Point2d(outlying[2].get<double>(), outlying[3].get<double>()));
            if (models->empty() && fit.evidence && !fit.evidence->text_baselines.empty() &&
                physical && !fit.folds && !fit.seen_by_facing && document.pages.size() == 1 &&
                !projection.hasEdits() && !projection.keystone() && !document.options.boundary) {
                std::vector<std::array<cv::Point2d, 2>> rows;
                for (const auto &line : fit.evidence->text_baselines) {
                    if (line.size() < 2)
                        continue;
                    auto a = projection.inverse(line.front()), b = projection.inverse(line.back());
                    if (finite(a) && finite(b))
                        rows.push_back({a, b});
                }
                const auto outline = flatPoints(projection, physical->boundary);
                if (outline.size() >= 3) {
                    auto sheet = pointsBox(outline);
                    if (stage1_page)
                        sheet &= *stage1_page;
                    const auto last =
                        canvas.origin + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                                    (canvas.size.height - 1.) / canvas.yppu);
                    if (const auto marks = projectedPrint(
                            evidence->view, cv::Rect2d(canvas.origin, last), sheet, rows)) {
                        for (auto side : kCropSides) {
                            if (capped[static_cast<std::size_t>(side)])
                                continue;
                            const auto point = lowSide(side) ? marks->tl() : marks->br();
                            const double to = horizontalSide(side) ? point.y : point.x;
                            const auto current = lowSide(side) ? canvas.origin : last;
                            const double at = horizontalSide(side) ? current.y : current.x;
                            if (lowSide(side) ? to < at : to > at) {
                                canvas = movedSide(std::move(canvas), side, to);
                                report["projected_print"][sideName(side)] = to;
                            }
                        }
                    }
                }
            }
            nlohmann::json added = nlohmann::json::object();
            canvas =
                glyphExactSides(document, projection, *canvas_geometry, std::move(canvas), trimmed,
                                capped, accepted, stage1_page, added, false, handwriting);
            if (!added.empty())
                report["glyph_exact_pixels"] = added;
        }
        if (options.crop == "tight" && checks.corrections.empty()) {
            const auto check = engines.crop.value("layer_page_check", nlohmann::json::object());
            const bool conflict = engines.crop.value("content_conflict", false);
            const bool single = document.pages.size() == 1 && !fit.folds &&
                                !projection.hasEdits() && !projection.keystone() &&
                                !document.options.boundary;
            const auto bounds =
                conflict ? check.value("content_bounds_flat", nlohmann::json())
                         : engines.crop.value("protected_content_bounds_flat", nlohmann::json());
            const bool music = single && fit.staves.size() >= 6;
            if ((conflict || single) && (check.value("clear_print", false) || music) &&
                bounds.is_array() && bounds.size() == 2) {
                const cv::Rect2d marks(
                    cv::Point2d(bounds[0][0].get<double>(), bounds[0][1].get<double>()),
                    cv::Point2d(bounds[1][0].get<double>(), bounds[1][1].get<double>()));
                const double guard = (music      ? .028
                                      : conflict ? 0.
                                                 : .002) *
                                     std::max(box.width, box.height);
                const std::array<bool, 4> sides{marks.x - box.x < guard, marks.y - box.y < guard,
                                                box.br().x - marks.br().x < guard,
                                                box.br().y - marks.br().y < guard};
                nlohmann::json added = nlohmann::json::object();
                canvas = glyphExactSides(document, projection, *canvas_geometry, std::move(canvas),
                                         sides, {}, marks, {}, added, true);
                if (!added.empty())
                    report["glyph_exact_pixels"] = added;
            }
        }
        if (options.crop == "tight" && !for_content) {
            if (physical && checks.corrections.empty() &&
                engines.crop.contains("layer_page_rejected") &&
                engines.crop.contains("protected_content_bounds_flat") &&
                !engines.crop.value("content_conflict", false) &&
                engines.crop.value("layer_page_check", nlohmann::json::object())
                    .value("clear_print", false))
                canvas = printedEdgeCrop(document, projection, *canvas_geometry, *physical,
                                         std::move(canvas), report);
            if (checks.corrections.empty())
                canvas = facingPrint(document, page, projection, layers, std::move(canvas), report);
            if (checks.corrections.empty() && engines.origin == canvas.origin &&
                engines.size == canvas.size)
                canvas = pairedMusicEdges(document, page, projection, *canvas_geometry,
                                          std::move(canvas), report);
            if (engines.origin.x == canvas.origin.x && engines.size.width == canvas.size.width)
                canvas =
                    folioCrop(document, projection, *canvas_geometry, std::move(canvas), report);
            if (checks.corrections.empty() && engines.origin == canvas.origin &&
                engines.size == canvas.size)
                canvas = repairedGutter(document, projection, layers, std::move(canvas), report);
            if (checks.corrections.empty() && engines.origin == canvas.origin &&
                engines.size == canvas.size)
                canvas =
                    sampledPaper(document, projection, *canvas_geometry, std::move(canvas), report);
        }
        if (!for_content && (options.crop == "tight" || content))
            canvas = preserveGutterPrint(document, page, projection, *canvas_geometry,
                                         std::move(canvas), report);

        if (!for_content && !fit.folds && !projection.hasEdits() && !projection.keystone() &&
            !document.options.boundary && !uncorrected(fit) && staff_boxes.size() >= 3) {
            std::optional<CropSide> facing;
            if (document.pages.size() == 2)
                facing = page == 0 ? CropSide::Right : CropSide::Left;
            const cv::Rect2d sheet(canvas_geometry->low, canvas_geometry->high);
            const cv::Rect2d current(canvas.origin,
                                     cv::Size2d((canvas.size.width - 1.) / canvas.ppu,
                                                (canvas.size.height - 1.) / canvas.yppu));
            const auto limits =
                staffCropLimits(current, sheet, staff_boxes, facing, !content, evidence->view);
            std::array<bool, 4> capped{true, true, true, true};
            for (const auto &limit : limits) {
                const bool across_fold = std::any_of(
                    checks.corrections.begin(), checks.corrections.end(), [&](const auto &change) {
                        return change.side == limit.side &&
                               (change.check == "other page" || change.check == "exposed backing" ||
                                change.check == "gutter" || change.check == "fold crossed");
                    });
                if (across_fold)
                    continue;
                const auto &beyond = evidence->beyond_folds;
                if (!beyond.empty() &&
                    (limit.side == CropSide::Left || limit.side == CropSide::Right)) {
                    const auto &grid = evidence->view.grid;
                    const int column = cvRound(grid.pixel({limit.to, 0.}).x);
                    if (column >= 0 && column < beyond.cols &&
                        cv::countNonZero(beyond.col(column)) > .65 * beyond.rows)
                        continue;
                }

                capped[static_cast<std::size_t>(limit.side)] =
                    limit.side == facing || limit.evidence.contains("paper_seam");
                canvas = movedSide(std::move(canvas), limit.side, limit.to);
                report["staff_limits"][sideName(limit.side)] = {
                    {"from", limit.from}, {"to", limit.to}, {"evidence", limit.evidence}};
            }
            if (report.contains("staff_limits")) {
                nlohmann::json added = nlohmann::json::object();
                canvas = glyphExactSides(document, projection, *canvas_geometry, std::move(canvas),
                                         {}, capped, {}, sheet, added, false, true);
                if (!added.empty())
                    report["staff_glyph_pixels"] = added;
            }
        }
        if (canvas.origin == engines.origin && canvas.size == engines.size) {
            Canvas kept = engines;
            kept.crop["evidence"] = report;
            return kept;
        }
        const auto last = canvas.origin + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                                      (canvas.size.height - 1.) / canvas.yppu);
        canvas.crop["bounds_flat"] = {point(canvas.origin), point(last)};
        report["engines_bounds_flat"] = engines.crop.at("bounds_flat");
        report["engines_size"] = {engines.size.width, engines.size.height};
        if (canvas.crop.contains("content_bounds_flat"))
            canvas.crop["content_bounds_flat"] = canvas.crop["bounds_flat"];
        if (canvas.crop.contains("no_op"))
            canvas.crop["no_op"] = false;
        canvas.crop["evidence"] = report;
        return canvas;
    };
    const bool rejected = engines.crop.contains("layer_page_rejected");
    const bool folds_bound_page = physical && physical->diagnostics.contains("clipped_at_folds");
    if (content) {
        ContentInputs inputs;
        inputs.page_bounds = stage1_page;
        inputs.scan_page = scannedPage(document, physical, prepared);
        inputs.page = contentPage(document, projection, layers, physical, prepared, rejected);
        inputs.classic_box = classic_crop;
        if (physical && physical->boundary.size() >= 3)
            inputs.paper = flatPoints(projection, physical->boundary);
        inputs.staves = staff_boxes;
        inputs.beyond_caps = evidence->beyond_folds.empty()
                                 ? cv::Mat::zeros(evidence->view.grid.size, CV_8U)
                                 : evidence->beyond_folds.clone();
        if (inputs.page.size() < 3)
            return apply(CropChecks{});
        bool continued = false;
        if (models->empty() && document.pages.size() == 1 && !fit.folds &&
            !document.options.boundary && inputs.paper.size() >= 3 && staff_boxes.size() >= 4) {
            const auto paper = pointsBox(inputs.paper);
            for (auto side : {CropSide::Top, CropSide::Bottom}) {
                const double extra = systemExtension(staff_boxes, box, paper, lowSide(side));
                inputs.system_extension[static_cast<std::size_t>(side)] = extra;
                continued |= extra > 0.;
            }
            if (continued)
                inputs.page = inputs.paper;
        }
        const cv::Rect2d page_box = pointsBox(inputs.page);
        CheckInputs page_inputs;
        page_inputs.page = inputs.page;
        page_inputs.beyond_folds = evidence->beyond_folds;
        page_inputs.folds_bound_page = folds_bound_page;
        page_inputs.tight = false;
        page_inputs.staves = staff_boxes;
        CropCheckRules caps_only;
        caps_only.background_inside = caps_only.print_cut = caps_only.better_engine = false;
        const auto caps = checkCrop(evidence->view, page_box, page_inputs, *models, caps_only);
        const auto &grid = evidence->view.grid;
        for (const auto &correction : caps.corrections) {
            const int column = int(std::lround(grid.pixel({correction.to, 0.}).x));
            if (correction.side == CropSide::Left)
                inputs.beyond_caps.colRange(0, std::clamp(column, 0, grid.size.width)).setTo(255);
            else if (correction.side == CropSide::Right)
                inputs.beyond_caps
                    .colRange(std::clamp(column + 1, 0, grid.size.width), grid.size.width)
                    .setTo(255);
        }
        const EvidenceView fine =
            marks_view && !continued
                ? *marks_view
                : contentMarksView(document, prepared, page_box, box, callbacks);
        inputs.handwriting = handwriting;
        return apply(checkContent(evidence->view, fine, box, inputs, *models));
    }
    CheckInputs inputs;
    if (engines.crop.contains("physical_boundary_flat"))
        for (const auto &point : engines.crop["physical_boundary_flat"])
            if (point.is_array() && point.size() == 2 && point[0].is_number() &&
                point[1].is_number())
                inputs.page.emplace_back(point[0].get<double>(), point[1].get<double>());
    if (physical)
        inputs.classic = flatPoints(projection, physical->boundary);
    if (!rejected)
        inputs.layer = flatPoints(projection, layers.outline);
    inputs.classic_crop = classic_crop;
    inputs.beyond_folds = evidence->beyond_folds;
    inputs.folds_bound_page = folds_bound_page;
    inputs.tight = options.crop == "tight";
    inputs.uncorrected = withoutAutoCorrection(document.pages.at(page));
    inputs.clipped_cover = !for_content && document.pages.size() == 1 && !fit.folds &&
                           fit.evidence && !projection.hasEdits() && !projection.keystone() &&
                           engines.crop.value("content_conflict", false);
    inputs.staves = staff_boxes;
    inputs.marks = [&]() -> std::vector<cv::Point2d> {
        try {
            const auto marks =
                rejected && physical
                    ? cachedMeasurement(
                          prepared, prepared.content,
                          [&] {
                              return measurePreparedContent(document, document.pages.at(page),
                                                            *physical, projection, callbacks);
                          },
                          callbacks)
                    : cachedMeasurement(
                          prepared, prepared.layer_content[1],
                          [&] {
                              return measureLayerContent(
                                  document, document.pages.at(page), layers, projection, true,
                                  physical,
                                  engines.crop.value("layer_page_check", nlohmann::json::object())
                                      .value("layer_page_bounded_by_paper", false),
                                  callbacks, &prepared);
                          },
                          callbacks);
            if (marks->geometry)
                return marks->geometry->protected_samples;
        } catch (const PaperAreaNotFound &) {
        }
        return {};
    };
    CropCheckRules rules;
    if (rejected && physical &&
        (physical->diagnostics.contains("paired_frame_sides") ||
         physical->diagnostics.contains("projecting_frame"))) {
        rules.background_inside = false;
        rules.other_page = false;
        rules.better_engine = false;
    }
    if (!rejected && layers.diagnostics.contains("page_support") &&
        layers.diagnostics.at("page_support").contains("document_frame"))
        rules.other_page = false;
    return apply(checkCrop(evidence->view, box, inputs, *models, rules));
}
} // namespace

namespace detail {
namespace {
Canvas recoverPrintedRows(const cv::Mat &gray, const PageProjection &projection, Canvas crop,
                          const RenderOptions &options) {
    const int w = gray.cols, h = gray.rows;
    if (w < 500 || w >= h || cv::countNonZero(gray > 238) < .65 * gray.total())
        return crop;
    const cv::Mat paper = gray > 232;
    const auto inset = [&](int side) {
        const bool vertical = side < 2;
        const int depth = vertical ? h : w;
        const int length = vertical ? w : h;
        const int run = std::max(3, depth / 300);
        int count = 0;
        for (int j = 0; j < depth / 8; ++j) {
            const int i = side % 2 ? depth - 1 - j : j;
            const auto band = vertical ? paper.row(i) : paper.col(i);
            count = cv::countNonZero(band) > .64 * length ? count + 1 : 0;
            if (count == run)
                return j + 1 == run ? 0 : j + 1;
        }
        return depth;
    };
    const int top = inset(0), bottom = inset(1), left = inset(2), right = inset(3);
    if (top + bottom >= h / 5 || left + right >= w / 5 ||
        (top + bottom < h / 50 && left + right < w / 50))
        return crop;
    const cv::Rect sheet(left, top, w - left - right, h - top - bottom);
    const auto box = cropRectangle(crop);
    const auto start = projection.forward(box.tl()), end = projection.forward(box.br());
    if (!finite(start) || !finite(end))
        return crop;
    const cv::Mat ink = gray(sheet) < 160;
    int lost = 0;
    for (int y = 0; y < ink.rows; ++y) {
        if (y + top >= start.y && y + top <= end.y)
            continue;
        const auto dark = cv::countNonZero(ink.row(y));
        lost += dark > .23 * w && dark < .92 * w;
    }
    if (lost < std::max(3, h / 600))
        return crop;
    const bool content = contentCrop(options.crop);
    cv::Rect kept = sheet;
    if (content) {
        const auto marks = cv::boundingRect(ink);
        if (marks.width < .55 * w || marks.height < .55 * h)
            return crop;
        kept &= marks + sheet.tl() - cv::Point(2, 2) + cv::Size(4, 4);
    }
    const auto lo = projection.inverse(cv::Point2d(kept.tl()));
    const auto hi = projection.inverse(cv::Point2d(kept.br() - cv::Point(1, 1)));
    crop.origin = lo;
    crop.size = {cvFloor((hi.x - lo.x) * crop.ppu) + 1, cvFloor((hi.y - lo.y) * crop.yppu) + 1};
    crop.page_mask = cv::Mat::zeros(gray.size(), CV_8U);
    crop.page_mask(sheet).setTo(255);
    crop.crop_footprint.reset();
    crop.crop = {{"algorithm", "printed rows inside the scan border"},
                 {"bounds_flat", {point(lo), point(hi)}},
                 {"no_op", false}};
    if (content)
        crop.crop["content_bounds_flat"] = crop.crop["bounds_flat"];
    return crop;
}

int pencilClearance(const cv::Mat &contrast, const cv::Mat &paper, int edge, int supported,
                    CropSide side) {
    cv::Mat labels, stats, centers;
    const int n = cv::connectedComponentsWithStats(contrast >= 18, labels, stats, centers, 8);
    int marks = 0, beyond = -10, high = 0, tall = 0, farthest = 0;
    bool ascender = false;
    for (int i = 1; i < n; ++i) {
        const auto *s = stats.ptr<int>(i);
        const cv::Rect r(s[cv::CC_STAT_LEFT], s[cv::CC_STAT_TOP], s[cv::CC_STAT_WIDTH],
                         s[cv::CC_STAT_HEIGHT]);
        const int area = s[cv::CC_STAT_AREA];
        if (r.x < 18 || r.br().x > paper.cols - 18 || r.y < edge - 36 || r.y > edge + 8 ||
            r.height < 18 || r.width < 6 || r.width > 105 || area < 80 || area < .06 * r.area() ||
            area > .78 * r.area())
            continue;
        const cv::Mat ink = labels(r) == i;
        if (cv::mean(paper(r), ink)[0] < 125.)
            continue;
        if (side == CropSide::Left) {
            if (r.x < .08 * paper.cols && r.y < edge - 8 && r.y >= edge - 22 && r.width >= 24 &&
                r.br().y > edge + 14 && area >= 140 && cv::mean(contrast(r), ink)[0] >= 25.)
                beyond = std::max(beyond, edge - r.y);
            if (r.y >= edge || r.y < edge - 14 || r.br().y < paper.rows - 3 || r.width < 16 ||
                r.width > 64 || area < 160 || area > .34 * r.area())
                continue;
            const auto m = cv::moments(ink, true);
            if (m.mu11 * m.mu11 > .82 * m.mu20 * m.mu02 && std::abs(m.mu11) > .18 * m.mu02)
                beyond = std::max(beyond, edge - r.y);
            continue;
        }
        if (r.y < edge - 4 && r.br().y > edge + 8) {
            const double density = cv::mean(contrast(r), ink)[0];
            if (density >= 24.) {
                if (r.y < edge - 8) {
                    ++high;
                    ascender |= density >= 32.;
                }
                farthest = std::max(farthest, edge - r.y);
                if (r.br().y > edge + 32 && area > 200 && density >= 36.)
                    tall += r.height >= 80 && area > 450 && density >= 42. ? 2 : 1;
            }
        }
        if (r.y < edge - 8)
            continue;
        ++marks;
        beyond = std::max(beyond, edge - r.y);
    }
    if (side == CropSide::Left)
        return beyond > 0 ? std::min(supported, beyond + 4) : 0;
    const bool writing = (marks >= 3 && (high >= 2 || ascender)) || tall >= 2;
    if (!writing) {
        if (supported > 18)
            return marks >= 2 && beyond > 0 ? beyond + 6 : 0;
        if (beyond < (supported >= 6 ? -6 : -4))
            return 0;
        if (supported >= 3)
            return std::min(6, supported);
        if (marks < 2)
            return 0;
    }
    const int target = writing ? farthest + 1 : std::clamp(beyond + 1, 3, 6);
    for (int add = target; add >= 2; --add) {
        const auto row = paper.row(edge - add);
        if (cv::mean(row)[0] >= 100. &&
            cv::countNonZero(row < 65) < (writing ? .34 : .32) * paper.cols)
            return add;
    }
    return 0;
}

int marginInkReach(const cv::Mat &gray, int edge, CropSide side, bool gutter) {
    cv::Mat paper, contrast;
    cv::morphologyEx(gray, paper, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {11, 11}));
    int supported = 0;
    const auto *inside = paper.ptr<uchar>(edge + 25);
    const double level = cv::mean(paper.row(edge))[0];
    for (int y = edge - 1; y >= 0; --y) {
        const auto *row = paper.ptr<uchar>(y);
        int dark = 0;
        for (int x = 0; x < gray.cols; ++x)
            dark += row[x] < 62 || row[x] < .70 * inside[x];
        const double brightness = cv::mean(paper.row(y))[0];
        const bool crease = dark > .04 * gray.cols && side == CropSide::Right && !gutter &&
                            supported >= 48 && dark < .12 * gray.cols && brightness > level - 12. &&
                            cv::countNonZero(paper.row(y) < 62) < .01 * gray.cols;
        if ((dark > .04 * gray.cols && !crease) || brightness > level + 16. ||
            (horizontalSide(side) && brightness < .97 * level))
            break;
        ++supported;
    }
    cv::subtract(paper, gray, contrast);
    int pencil = 0;
    if ((side == CropSide::Top && level > 120.) ||
        (side == CropSide::Left && !gutter && supported >= 10 && level > 155.))
        pencil = pencilClearance(contrast, paper, edge, supported, side);
    if (supported < 6)
        return pencil;
    int clearance = 0;
    cv::Mat labels, stats, centers;
    const int n = cv::connectedComponentsWithStats(contrast >= 32, labels, stats, centers, 8);
    std::vector<cv::Rect> letters, marks, headings, names, cues, anchors;
    int reach = 0, close_systems = 0;
    bool strong = false, long_brace = false;
    for (int i = 1; i < n; ++i) {
        const auto *s = stats.ptr<int>(i);
        const cv::Rect r(s[cv::CC_STAT_LEFT], s[cv::CC_STAT_TOP], s[cv::CC_STAT_WIDTH],
                         s[cv::CC_STAT_HEIGHT]);
        const int area = s[cv::CC_STAT_AREA], beyond = edge - r.y;
        if (side == CropSide::Left && !gutter && r.x > .88 * gray.cols &&
            r.br().x < gray.cols - 5 && beyond > -3 && beyond <= 42 && r.width >= 12 &&
            r.width < 65 && r.height >= 8 && r.height <= 55 && area >= 95 &&
            area < .77 * r.area() && cv::mean(contrast(r), labels(r) == i)[0] > 80. &&
            cv::mean(paper(r), labels(r) == i)[0] > 155.)
            names.push_back(r);
        if (side == CropSide::Bottom && beyond > 34 && beyond < 98 && beyond <= supported + 4 &&
            r.x > .1 * gray.cols && r.br().x < .9 * gray.cols && r.width >= 24 && r.width <= 125 &&
            r.height >= 23 && r.height <= 70 && area > .16 * r.area() && area < .68 * r.area() &&
            cv::mean(contrast(r), labels(r) == i)[0] > 75. &&
            cv::mean(paper(r), labels(r) == i)[0] > 155.)
            cues.push_back(r);
        if (side == CropSide::Bottom && beyond > 0 && beyond < 36 && r.br().y > edge + 30 &&
            r.width >= 14 && r.width <= 70 && r.height >= 50 && area >= 200 &&
            area < .4 * r.area() && cv::mean(contrast(r), labels(r) == i)[0] >= 55. &&
            cv::mean(paper(r), labels(r) == i)[0] >= 125.)
            reach = std::max(reach, beyond + 5);
        if (r.x < 5 || r.br().x > gray.cols - 20 || r.y < 3 || beyond > supported + 4 ||
            beyond < -16 || area < 18 || r.width < 3 || r.height < 7)
            continue;
        if (side == CropSide::Left && beyond <= 6 && r.br().y == gray.rows && area > 2200 &&
            r.width > 185 && r.width < .60 * gray.cols) {
            ++close_systems;
            long_brace |= !gutter && r.width > .25 * gray.cols && beyond >= -6;
        }
        if (side == CropSide::Right && beyond >= -14 && beyond <= 5 && r.br().y == gray.rows &&
            area > 2000 && r.width > 180) {
            close_systems += r.width > .65 * gray.cols ? 2 : 1;
        }
        if (!gutter && !horizontalSide(side) && beyond >= -10 && beyond <= 12 &&
            r.br().y == gray.rows && r.width > 32 && r.width < 144 && area > 100 &&
            area < .36 * r.area()) {
            const cv::Mat ink = labels(r) == i;
            if (cv::mean(contrast(r), ink)[0] >= 48. && cv::mean(paper(r), ink)[0] >= 135.) {
                if (beyond > 0 && area < .18 * r.area()) {
                    const auto m = cv::moments(ink, true);
                    if (m.mu11 * m.mu11 > .90 * m.mu20 * m.mu02)
                        clearance = std::max(clearance, beyond + 3);
                } else if (beyond <= 0 && area > 220 && supported >= 18)
                    clearance = std::max(clearance, 6);
            }
        }
        if (r.width > 125 || r.height > 75 || r.br().y == gray.rows || area > .80 * r.area() ||
            area < .065 * r.area())
            continue;
        const cv::Mat component = labels(r) == i;
        const double density = cv::mean(contrast(r), component)[0];
        const double light = cv::mean(paper(r), component)[0];
        if (!gutter && side == CropSide::Right && r.x < .085 * gray.cols && r.width <= 50 &&
            r.height <= 54 && area >= 38 && density >= 43. && light > 145.)
            headings.push_back(r);
        if (r.x < 20 || density < 51. || light < 118.)
            continue;
        if (r.width > 95) {
            if (!gutter && side == CropSide::Left && beyond > 0 && beyond <= 16 && r.height > 35 &&
                area > 500 && density >= 55.)
                clearance = std::max(clearance, beyond + 5);
            continue;
        }
        if (side == CropSide::Bottom && beyond >= r.height && beyond < 34 && r.height >= 9 &&
            r.height < 25 && r.width <= 23)
            letters.push_back(r);
        if (area < 80 || r.width < 6 || r.width < .18 * r.height || r.height < 10 ||
            (density < 58. && area < 160))
            continue;
        if (side == CropSide::Bottom && beyond >= -6 && beyond <= 16 && r.br().y > edge + 6 &&
            density > 75.)
            anchors.push_back(r);
        if (gutter && density >= 60.)
            marks.push_back(r);
        if (beyond < r.height && beyond <= 33) {
            strong |= density >= (beyond < 0 ? .35 : .39) * light;
            if (beyond >= -9)
                reach = std::max(reach, beyond + (beyond > 0 ? 9 : 16));
            else if (area >= 220 && density >= 60.)
                reach = std::max(reach, beyond + 21);
        }
    }
    // Sewing holes can resemble a line of faint type.
    if (!horizontalSide(side) && !strong)
        reach = 0;
    if (close_systems >= 2)
        reach = std::max(reach, long_brace && supported >= 36 ? 24 : 14);
    for (const auto &cut : marks) {
        if (cut.y >= edge || cut.br().y <= edge)
            continue;
        int first = edge, count = 0;
        for (const auto &r : marks)
            if (std::abs(cut.x - r.x) < 155) {
                first = std::min(first, r.y);
                ++count;
            }
        if (count >= 5 && first > 24)
            reach = std::max(reach, edge - first + 9);
    }
    if (headings.size() >= 3 && headings.size() <= 12) {
        for (const auto &anchor : headings) {
            if (anchor.y > edge + 3 || anchor.br().y < edge - 10)
                continue;
            int first = edge, count = 0;
            for (const auto &r : headings)
                if (std::abs(anchor.x - r.x) <= 110) {
                    first = std::min(first, r.y);
                    ++count;
                }
            if (count >= 3 && first >= 30 && edge - first + 12 <= supported)
                reach = std::max(reach, edge - first + 12);
        }
    }
    reach = std::min(std::max(reach, clearance), supported);
    for (const auto &letter : letters) {
        const int neighbors = std::count_if(letters.begin(), letters.end(), [&](const cv::Rect &r) {
            return std::abs(letter.x - r.x) < 80 && std::abs(letter.y - r.y) <= 3 &&
                   std::abs(letter.height - r.height) <= 3;
        });
        if (neighbors >= 4)
            reach = std::max(reach, edge - letter.y + 1);
    }
    for (const auto &first : names)
        for (const auto &next : names)
            if (first.br().y <= edge + 1 && next.y <= edge + 2 && next.br().y > edge + 6 &&
                next.y >= first.y + 5 && next.y <= first.br().y + 7 &&
                std::min(first.br().x, next.br().x) - std::max(first.x, next.x) >= 6 &&
                edge - first.y + 8 <= supported)
                reach = std::max(reach, edge - first.y + 8);
    for (const auto &cue : cues)
        if (reach >= 12 && cue.br().y >= edge - 42 &&
            cv::countNonZero(paper.row(cue.y) > .8 * level) > .80 * gray.cols &&
            std::any_of(anchors.begin(), anchors.end(), [&](const cv::Rect &r) {
                return r.x < cue.br().x + 20 && r.br().x > cue.x - 20;
            }))
            reach = std::max(reach, edge - cue.y);
    return std::max(reach, pencil);
}

Canvas recoverMarginInk(const Document &document, std::size_t page,
                        const PageProjection &projection, Canvas crop) {
    if (!checkedCrop(crop) || document.pages[page].staves.size() < 6 ||
        std::min(crop.size.width, crop.size.height) < 500)
        return crop;
    const double width = (crop.size.width - 1.) / crop.ppu;
    const double height = (crop.size.height - 1.) / crop.yppu;
    const double unit = std::min(width, height);
    if (!(unit > 0.) || std::max(width, height) > 2.2 * unit)
        return crop;
    // Component thresholds are independent of the output DPI.
    const double scale = 1800. / unit;
    const auto first = crop.origin, last = first + cv::Point2d(width, height);
    for (const auto side : kCropSides) {
        const bool horizontal = horizontalSide(side), low = lowSide(side);
        const double at = horizontal ? (low ? first.y : last.y) : (low ? first.x : last.x);
        const int along = cvRound((horizontal ? width : height) * scale) + 1;
        const bool gutter = document.pages.size() == 2 && !horizontal && low == (page == 1);
        if (gutter && !low)
            continue;
        const int outside =
            side == CropSide::Bottom || gutter || side == CropSide::Right ? 144 : 64;
        const int inside = 64;
        const double offset = at - (low ? outside : inside - 1) / scale;
        Canvas strip;
        strip.ppu = strip.yppu = scale;
        strip.size =
            horizontal ? cv::Size(along, outside + inside) : cv::Size(outside + inside, along);
        strip.origin = horizontal ? cv::Point2d(first.x, offset) : cv::Point2d(offset, first.y);
        cv::Mat gray;
        cv::cvtColor(
            renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height), gray,
            cv::COLOR_BGR2GRAY);
        if (!horizontal)
            cv::transpose(gray, gray);
        if (!low)
            cv::flip(gray, gray, 0);
        int reach = marginInkReach(gray, outside, side, gutter);
        if (!reach && side == CropSide::Top &&
            cv::countNonZero(gray.row(outside) < 140) > .22 * gray.cols) {
            const cv::Mat light = gray.row(outside) > 174;
            int run = 0;
            for (int i = 1; i <= 18; ++i) {
                const auto row = gray.row(outside + i);
                if (cv::countNonZero(light & (row < 140)) > .003 * gray.cols)
                    break;
                run = cv::countNonZero(row > 182) > .98 * gray.cols ? run + 1 : 0;
                if (run == 3) {
                    reach = -i;
                    break;
                }
            }
        }
        if (reach == 0)
            continue;
        const double density = horizontal ? crop.yppu : crop.ppu;
        const int pixels = cvCeil(reach * density / scale - 1e-6);
        crop = movedSide(std::move(crop), side, at + (low ? -pixels : pixels) / density);
        crop.crop["margin_pixels"][sideName(side)] = pixels;
    }
    if (crop.crop.contains("margin_pixels")) {
        const auto end = crop.origin + cv::Point2d((crop.size.width - 1.) / crop.ppu,
                                                   (crop.size.height - 1.) / crop.yppu);
        crop.crop["bounds_flat"] = {point(crop.origin), point(end)};
        crop.crop["no_op"] = false;
    }
    return crop;
}

Canvas keepStaffOpenings(const cv::Mat &gray, const PageResult &page,
                         const PageProjection &projection, Canvas crop) {
    if (page.staves.size() < 8 || crop.size.width < 500 || crop.size.height < 500)
        return crop;
    const double width = (crop.size.width - 1.) / crop.ppu;
    int near = 0, paper = 0;
    for (const auto &staff : page.staves) {
        if (staff.x.empty())
            continue;
        const auto start = projection.inverse({staff.x.front(), staff.y.front()[2]});
        const auto end = projection.inverse({staff.x.back(), staff.y.back()[2]});
        if (!finite(start) || !finite(end) || end.x - start.x < .72 * width ||
            std::abs(start.x - crop.origin.x) > .012 * width)
            continue;
        ++near;
        const auto q = projection.forward({crop.origin.x - .015 * width, start.y});
        if (finite(q) && q.x >= 2 && q.y >= 2 && q.x < gray.cols - 3 && q.y < gray.rows - 3 &&
            cv::mean(gray(cv::Rect(cvRound(q.x) - 2, cvRound(q.y) - 2, 5, 5)))[0] > 125.)
            ++paper;
    }
    if (near < 5 || near < .4 * page.staves.size() || paper < .85 * near)
        return crop;
    const int extra = cvCeil(.015 * (crop.size.width - 1.));
    crop.origin.x -= extra / crop.ppu;
    crop.size.width += extra;
    const auto last = crop.origin + cv::Point2d((crop.size.width - 1.) / crop.ppu,
                                                (crop.size.height - 1.) / crop.yppu);
    crop.crop["bounds_flat"] = {point(crop.origin), point(last)};
    crop.crop["no_op"] = false;
    crop.crop["staff_opening_pixels"] = extra;
    return crop;
}

bool plateAtFold(const Document &document, const PageProjection &projection, const Canvas &crop,
                 double fold) {
    const double width = (crop.size.width - 1.) / crop.ppu;
    const double height = (crop.size.height - 1.) / crop.yppu;
    const double scale = 1800. / width;
    const int cut = cvRound((crop.origin.x - fold) * scale);
    if (cut < 4 || cut > 48 || height < width || height > 2.2 * width)
        return false;
    Canvas strip;
    strip.ppu = strip.yppu = scale;
    strip.origin = {fold, crop.origin.y + .84 * height};
    strip.size = {cut + 120, cvRound(.15 * height * scale)};
    cv::Mat gray, light, labels, stats, centers;
    cv::cvtColor(renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height),
                 gray, cv::COLOR_BGR2GRAY);
    cv::morphologyEx(gray, light, cv::MORPH_CLOSE, cv::Mat::ones(13, 13, CV_8U));
    if (cv::countNonZero(light < 110) > .025 * gray.total())
        return false;
    cv::Mat ink;
    cv::dilate(light - gray > 44, ink, cv::Mat::ones(3, 3, CV_8U));
    const int count = cv::connectedComponentsWithStats(ink, labels, stats, centers);
    std::vector<cv::Rect> glyphs;
    for (int i = 1; i < count; ++i) {
        const auto *s = stats.ptr<int>(i);
        if (s[2] >= 4 && s[2] <= 30 && s[3] >= 10 && s[3] <= 36 && s[4] >= .1 * s[2] * s[3] &&
            s[4] <= .94 * s[2] * s[3])
            glyphs.emplace_back(s[0], s[1], s[2], s[3]);
    }
    for (const auto &start : glyphs) {
        if (start.x >= cut || start.br().x + 2.5 * start.height < cut)
            continue;
        int inside = 0;
        for (const auto &next : glyphs)
            if (next.x >= cut && next.x < start.br().x + 5 * start.height &&
                std::abs(next.br().y - start.br().y) < .45 * start.height &&
                next.height > .6 * start.height && next.height < 1.6 * start.height)
                ++inside;
        if (inside >= 2)
            return true;
    }
    return false;
}

bool threadAtFold(const Document &document, const PageProjection &projection, const Canvas &crop,
                  double print, double fold) {
    const double width = (crop.size.width - 1.) / crop.ppu;
    const double height = (crop.size.height - 1.) / crop.yppu;
    const double scale = 1400. / width;
    const int edge = cvRound((fold - print) * scale);
    if (edge < 22 || edge > 115 || height > 2.2 * width || height < .5 * width)
        return false;
    Canvas strip;
    strip.ppu = strip.yppu = scale;
    strip.origin = {print, crop.origin.y};
    strip.size = {edge + 44, cvRound(height * scale)};
    const auto band =
        renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height);
    cv::Mat hsv, colour, labels, stats, centers;
    cv::cvtColor(band, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 63, 25), cv::Scalar(180, 255, 172), colour);
    cv::morphologyEx(colour, colour, cv::MORPH_CLOSE, cv::Mat::ones(3, 5, CV_8U));
    const int count = cv::connectedComponentsWithStats(colour, labels, stats, centers);
    for (int i = 1; i < count; ++i) {
        const auto *s = stats.ptr<int>(i);
        if (s[0] >= 3 && s[0] < edge - 16 && s[0] + s[2] > edge + 10 && s[2] > 2.5 * s[3] &&
            s[3] >= 5 && s[4] >= 2 * s[2])
            return true;
    }
    return false;
}

bool paperChangeAtEnds(const Document &document, const PageProjection &projection,
                       const Canvas &crop, double edge, double span, double sign) {
    const auto &image = analysisPixels(document);
    if (image.type() != CV_8UC3 || image.cols < 500)
        return false;
    const int d = image.cols / 180;
    int warmer = 0, cooler = 0;
    for (int i = 1; i < 24; ++i) {
        const double y = crop.origin.y + i * (crop.size.height - 1.) / (24. * crop.yppu);
        double step = 0.;
        for (int j : {-1, 1}) {
            const auto p = projection.forward({edge + sign * j * .054 * span, y});
            if (!finite(p) || p.x < d || p.y < d || p.x >= image.cols - d || p.y >= image.rows - d)
                return false;
            const auto ink =
                cv::mean(image(cv::Rect(cvRound(p.x) - d, cvRound(p.y) - d, 2 * d, 2 * d)));
            step += j * (ink[2] - ink[0]);
        }
        warmer += step > 7.;
        cooler += step < -7.;
    }
    return std::max(warmer, cooler) >= 18;
}

double tapedOpening(const Document &document, const PageProjection &projection,
                    const Canvas &crop) {
    const auto checks = crop.crop.value("evidence", nlohmann::json::object())
                            .value("checks", nlohmann::json::object());
    bool trimmed = false;
    for (const auto &change : checks.value("corrections", nlohmann::json::array()))
        trimmed |= change.value("side", "") == "left" &&
                   change.value("check", "") == "other page" &&
                   change.value("from_flat", 0.) < change.value("to_flat", 0.);
    if (!trimmed)
        return 0.;
    const double width = (crop.size.width - 1.) / crop.ppu;
    const double height = (crop.size.height - 1.) / crop.yppu;
    const double scale = 1800. / width;
    if (height < .7 * width || height > 2.2 * width)
        return 0.;
    constexpr int cut = 234;
    Canvas strip;
    strip.ppu = strip.yppu = scale;
    strip.origin = {crop.origin.x - cut / scale, crop.origin.y};
    strip.size = {cut + 72, cvRound(height * scale)};
    const auto band =
        renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height);
    cv::Mat hsv, colour, gray, ink, labels, stats, centers;
    cv::cvtColor(band, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 155, 75), cv::Scalar(180, 255, 255), colour);
    const auto outside = colour.colRange(68, cut - 14),
               inside = colour.colRange(cut + 14, cut + 70);
    if (cv::countNonZero(outside) < .7 * outside.total() ||
        cv::countNonZero(inside) > .25 * inside.total())
        return 0.;
    cv::cvtColor(band.colRange(0, cut), gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, {5, 5}, 1.);
    cv::morphologyEx(gray, ink, cv::MORPH_BLACKHAT, cv::Mat::ones(11, 11, CV_8U));
    cv::morphologyEx(ink > 24, ink, cv::MORPH_CLOSE, cv::Mat::ones(9, 3, CV_8U));
    const int count = cv::connectedComponentsWithStats(ink, labels, stats, centers);
    int braces = 0, top = band.rows, bottom = 0, first = cut;
    for (int i = 1; i < count; ++i) {
        const auto *s = stats.ptr<int>(i);
        const int x = s[0], y = s[1], w = s[2], h = s[3];
        if (x >= cut - 84 && w >= 6 && h >= 110 && h <= 340 && h > 4 * w) {
            ++braces;
            top = std::min(top, y);
            bottom = std::max(bottom, y + h);
            first = std::min(first, x);
        } else if (x >= 52 && x + w >= cut - 84 && w >= 18 && h >= 40 && w <= 170 && h <= 200 &&
                   h < 4 * w && w < 2 * h)
            first = std::min(first, x);
    }
    return braces >= 3 && bottom - top > .4 * band.rows ? (cut - first + 8) / scale : 0.;
}

bool paperAfterStaff(const Document &document, const PageProjection &projection, const Canvas &crop,
                     const nlohmann::json &folds) {
    const int cols = analysisPixels(document).cols;
    bool beyond = false, near = false;
    for (const auto &f : folds) {
        if (!f.value("bounds_page", false) || !f.contains("print_offsets") ||
            f["print_offsets"].size() != 2 || !f.contains("print_shares") ||
            f["print_shares"].size() != 2 || f["print_shares"][0].get<double>() < .995)
            continue;
        const double offset = f["print_offsets"][1].get<double>();
        const double support = f.value("support", 0.);
        beyond |= support >= .94 && offset < -.04 * cols;
        near |= support < .86 && std::abs(offset) < .012 * cols;
    }
    if (!beyond || !near)
        return false;
    const double width = (crop.size.width - 1.) / crop.ppu;
    const double height = (crop.size.height - 1.) / crop.yppu;
    if (height < .7 * width || height > 2.2 * width)
        return false;
    Canvas strip;
    strip.ppu = strip.yppu = 1800. / width;
    strip.size = {36, cvRound(height * strip.ppu)};
    strip.origin = {crop.origin.x + width, crop.origin.y};
    cv::Mat gray;
    cv::cvtColor(renderRows(analysisPixels(document), projection, 1., strip, 0, strip.size.height),
                 gray, cv::COLOR_BGR2GRAY);
    return cv::countNonZero(gray < 145) < .05 * gray.total() &&
           cv::countNonZero(gray < 100) < .001 * gray.total();
}

Canvas measuredBinding(const Document &document, const PageResult &page,
                       const PageProjection &projection, Canvas crop) {
    if (page.staves.size() < 8 || crop.size.width < 500 || crop.size.height < 500 ||
        !crop.crop.contains("detection") || crop.crop.value("mode", "") != "tight" ||
        !crop.crop["detection"].contains("layers"))
        return crop;
    const auto &layers = crop.crop["detection"]["layers"];
    if (!layers.contains("core") || !layers["core"].contains("observed") ||
        layers["core"]["observed"].size() != 4 || !layers.contains("folds"))
        return crop;
    const auto &core = layers["core"]["observed"];
    const double width = (crop.size.width - 1.) / crop.ppu;
    const double span = core[2].get<double>() - core[0].get<double>();
    if (span < .4 * width || span > width)
        return crop;
    for (bool left : {false, true}) {
        const double sign = left ? -1. : 1.;
        const double edge = crop.origin.x + (left ? 0. : width);
        const double print = core[left ? 0 : 2].get<double>();
        const double extend = (edge - print) * sign;
        bool strong = false, at_staff = false;
        for (const auto &f : layers["folds"]) {
            if (f.value("support", 0.) < .86 || !f.contains("print_shares") ||
                f["print_shares"].size() != 2 ||
                f["print_shares"][left ? 1 : 0].get<double>() < .995)
                continue;
            strong |= f.value("bounds_page", false);
            if (f.contains("print_offsets") && f["print_offsets"].size() == 2 &&
                std::abs(f["print_offsets"][left ? 0 : 1].get<double>()) <
                    .012 * analysisPixels(document).cols)
                at_staff = true;
        }
        const bool sheet = strong && extend > .105 * width && extend < .50 * width &&
                           width - span - extend < .08 * span &&
                           paperChangeAtEnds(document, projection, crop, print, span, sign);
        const double opening = left && !strong && !at_staff && std::abs(extend) < .012 * width
                                   ? tapedOpening(document, projection, crop)
                                   : 0.;
        if (!strong && !at_staff && !sheet && opening <= 0.)
            continue;
        double at = edge;
        const char *reason = nullptr;
        if (opening > 0.) {
            at -= opening;
            reason = "braces on binding tape";
        } else if (sheet) {
            at = print + sign * .031 * span;
            reason = "colour change beside staff ends";
        } else if (at_staff && extend > .18 * width && extend < .54 * width &&
                   width - span - extend < .16 * span &&
                   crop.crop.value("content_conflict", false)) {
            at = print + sign * .024 * span;
            reason = "fold at staff ends";
        } else if (strong && layers.contains("leaf_sides") &&
                   layers["leaf_sides"].contains(left ? "left" : "right")) {
            const auto &side = layers["leaf_sides"][left ? "left" : "right"];
            if (side.value("beyond", "") != "facing" || side.value("confidence", 0.) < .9 ||
                !side.contains("line"))
                continue;
            std::vector<double> crease;
            for (const auto &p : side["line"]) {
                const auto flat = projection.inverse({p[0].get<double>(), p[1].get<double>()});
                if (finite(flat))
                    crease.push_back(flat.x);
            }
            if (crease.size() < 12)
                continue;
            std::sort(crease.begin(), crease.end());
            const double low = crease[crease.size() / 10], high = crease[crease.size() * 9 / 10];
            const double middle = crease[crease.size() / 2];
            if (!left && extend >= 0. && extend < .008 * width && low > edge &&
                high < edge + .012 * width && high - low < .003 * width &&
                paperAfterStaff(document, projection, crop, layers["folds"])) {
                at = middle + .008 * width;
                reason = "paper beyond staff ends";
            } else if (left && high < edge && high - low < .012 * width && extend > .065 * width &&
                       plateAtFold(document, projection, crop, low)) {
                at = low;
                reason = "plate at fold";
            } else if (!left && edge > high + .012 * width && high - low < .012 * width &&
                       threadAtFold(document, projection, crop, print, middle)) {
                at = print + .011 * span;
                reason = "binding thread";
            } else if (!left && high - low > .035 * width && high - low < .09 * width &&
                       edge > low + .025 * width && low > print && low < print + .024 * width &&
                       crop.crop.value("content_conflict", false)) {
                at = std::max(low, print + .021 * span);
                reason = "slanting facing leaf";
            }
        }
        if (!reason)
            continue;
        if ((edge - at) * sign > 0.) {
            int aligned = 0;
            bool crossed = false;
            for (const auto &staff : page.staves) {
                if (staff.x.empty())
                    continue;
                const auto j = left ? 0 : staff.x.size() - 1;
                const auto end = projection.inverse({staff.x[j], staff.y[j][2]});
                if (finite(end)) {
                    aligned += std::abs(end.x - print) < .05 * span;
                    if (at_staff && extend > .18 * width && (end.x - print) * sign < .065 * span &&
                        (end.x - at) * sign > -.004 * span)
                        at = end.x + sign * .004 * span;
                    crossed |= (end.x - at) * sign >= 0.;
                }
            }
            if (aligned < .4 * page.staves.size() || crossed)
                continue;
        } else {
            const auto &image = analysisPixels(document);
            bool covered = true;
            for (int i = 0; i <= 32; ++i) {
                const double y = crop.origin.y + i * (crop.size.height - 1.) / (32 * crop.yppu);
                const auto p = projection.forward({at - 1. / crop.ppu, y});
                covered &= finite(p) && p.x >= 0. && p.y >= 0. && p.x <= image.cols - 1. &&
                           p.y <= image.rows - 1.;
            }
            if (!covered)
                continue;
        }
        const auto side = left ? CropSide::Left : CropSide::Right;
        auto bounds = movedSide(crop, side, at);
        if ((edge - at) * sign > 0.)
            crop = croppedWithin(std::move(crop), bounds);
        else {
            crop = std::move(bounds);
            auto last = crop.origin + cv::Point2d((crop.size.width - 1.) / crop.ppu,
                                                  (crop.size.height - 1.) / crop.yppu);
            crop.crop["bounds_flat"] = {point(crop.origin), point(last)};
        }
        crop.crop["measured_binding"] = reason;
        break;
    }
    return crop;
}

Canvas limitFacingLeaf(const Document &document, const PageResult &page,
                       const PageProjection &projection, Canvas crop) {
    crop = measuredBinding(document, page, projection, std::move(crop));
    if (crop.crop.contains("measured_binding"))
        return crop;
    const auto &gray = grayPixels(document);
    const int w = gray.cols, h = gray.rows;
    if (page.staves.size() < 6 || w < 400 || h < 400 || std::abs(page.model.curvature) < .18)
        return crop;
    const int d = w / 100;
    const bool steep = std::abs(page.model.curvature) > .28 && page.staves.size() >= 12;
    for (int sign : {-1, 1}) {
        std::vector<double> margin, printed;
        const int edge = sign < 0 ? w - 1 : 0;
        for (const auto &staff : page.staves) {
            if (staff.x.empty() || staff.x.back() - staff.x.front() < (steep ? .4 : .55) * w)
                continue;
            const auto i = sign < 0 ? staff.x.size() - 1 : 0;
            const double x = staff.x[i], y = staff.y[i][2];
            const auto p = projection.inverse({x, y});
            if (!finite(p) || y < 4 * d || y >= h - 4 * d || (x - edge) * sign < 5 * d ||
                (x - edge) * sign > (steep ? 46 : 21) * d)
                continue;
            const auto mean = [&](int u) {
                return cv::mean(gray(cv::Rect(u - d / 2, cvRound(y) - 3 * d, d, 6 * d)))[0];
            };
            double best = 0.;
            int fold = 0;
            for (int gap = -d; gap <= 4 * d; gap += std::max(1, d / 4)) {
                const int u = cvRound(x) - gap * sign;
                if (u < 5 * d || u >= w - 5 * d)
                    continue;
                const double valley = mean(u);
                const double rise = mean(u - 3 * d * sign) - valley;
                const double depth = mean(u + 4 * d * sign) - valley;
                if (rise >= 17. && depth >= 7. && rise + depth > best) {
                    best = rise + depth;
                    fold = u;
                }
            }
            if (!fold)
                continue;
            const auto q = projection.inverse({double(fold), y});
            if (!finite(q))
                continue;
            margin.push_back(q.x);
            printed.push_back(p.x);
        }
        if (margin.size() < 5 || margin.size() < page.staves.size() * .45)
            continue;
        std::sort(margin.begin(), margin.end());
        std::sort(printed.begin(), printed.end());
        const auto lo = margin.size() / 8, hi = margin.size() - 1 - lo;
        const double width = (crop.size.width - 1.) / crop.ppu;
        if (margin[hi] - margin[lo] > .06 * width)
            continue;
        const double ink = sign < 0 ? printed[hi] : printed[lo];
        const double at = sign < 0 ? std::max(margin[lo], ink + .003 * width)
                                   : std::min(margin[hi], ink - .003 * width);
        double excess = (at - crop.origin.x - (sign < 0 ? width : 0.)) * sign;
        if (excess < .075 * width || excess > .44 * width)
            continue;
        if (sign > 0 && crop.crop.value("mode", "") == "tight" && crop.crop.contains("detection")) {
            const auto &detection = crop.crop["detection"];
            if (detection.contains("layers") && detection["layers"].contains("sides") &&
                detection["layers"]["sides"].contains("left")) {
                const auto &side = detection["layers"]["sides"]["left"];
                if (side.value("leaf_choice", "") == "background beyond" && side.contains("leaf") &&
                    side["leaf"].value("print_beyond_rows", -1) == 0 &&
                    std::abs(side["leaf"].value("tilt", 0.)) > .04)
                    excess -= .03 * width;
            }
        }
        Canvas bounds = crop;
        const int cut = cvCeil(excess * crop.ppu);
        if (sign > 0)
            bounds.origin.x += cut / crop.ppu;
        bounds.size.width -= cut;
        crop = croppedWithin(std::move(crop), bounds);
        crop.crop["facing_leaf_at_staff_ends"] = true;
        break;
    }
    return crop;
}

} // namespace
Canvas planLayerCrop(const Document &document, std::size_t page, Canvas canvas,
                     const detail::Options &combined, const RenderOptions &options,
                     detail::PreparedRenderPage &prepared, const PipelineCallbacks &given,
                     bool stage1) {
    using namespace detail;
    Canvas planned;
    runIsolated([&] {
        std::mutex callback_mutex;
        const auto callbacks = serializedCallbacks(given, callback_mutex);
        const bool content = contentCrop(options.crop);
        std::shared_ptr<const PaperOutline> physical;
        std::shared_ptr<const LayerMeasurements> layers;
        std::optional<EvidenceView> marks_view;
        std::atomic<bool> ended{false};
        auto beside_callbacks = callbacks;
        beside_callbacks.cancelled = [&] {
            return ended.load() || (callbacks.cancelled && callbacks.cancelled());
        };
        TasksBeside beside;
        const struct End {
            std::atomic<bool> &ended;
            TasksBeside &beside;
            ~End() {
                ended = true;
                beside.wait();
            }
        } end{ended, beside};
        try {
            physical = cachedMeasurement(
                prepared, prepared.paper,
                [&] { return measureCropPaper(document, page, callbacks); }, callbacks);
        } catch (const PaperAreaNotFound &) {
        }
        auto unframed_combined = combined;
        unframed_combined.extra_crop_margin = 0;
        auto unframed = options;
        unframed.extra_crop_margin = 0;
        if (physical && (physical->diagnostics.contains("light_print_scan") ||
                         physical->diagnostics.contains("scan_bed_sheet") ||
                         physical->diagnostics.contains("scanned_artwork") ||
                         physical->diagnostics.contains("complete_sheet") ||
                         physical->diagnostics.contains("dark_sheet") ||
                         physical->diagnostics.contains("labeled_cover") ||
                         physical->diagnostics.contains("label_on_backing"))) {
            planned = planClassicCrop(document, page, canvas, unframed_combined, unframed, prepared,
                                      callbacks);
            if (!planned.crop.is_null()) {
                const char *reason = "light print on a black scan";
                if (physical->diagnostics.contains("scan_bed_sheet"))
                    reason = "continuous paper edges above neutral backing";
                if (physical->diagnostics.contains("scanned_artwork"))
                    reason = "continuous artwork inside scan margins";
                if (physical->diagnostics.contains("complete_sheet"))
                    reason = "four continuous paper edges around sparse type";
                if (physical->diagnostics.contains("dark_sheet"))
                    reason = "light print inside independently measured dark paper";
                if (physical->diagnostics.contains("labeled_cover"))
                    reason = "light lettering outside the label";
                if (physical->diagnostics.contains("label_on_backing"))
                    reason = "outer cover extends past the label";
                planned.crop["layer_page_rejected"] = reason;
            }
            return;
        }
        if (!stage1 && physical && paperChecksLayers(*physical))
            beside.run([&] {
                prefetchMeasurement(prepared, prepared.content, [&] {
                    return measurePreparedContent(document, document.pages.at(page), *physical,
                                                  *prepared.projection, beside_callbacks);
                });
            });
        const auto &fit = document.pages.at(page);
        const bool may_agree = !stage1 && options.crop == "tight" && document.pages.size() == 1 &&
                               physical && paperChecksLayers(*physical) && !fit.folds &&
                               !fit.seen_by_facing && !document.options.boundary &&
                               !prepared.projection->hasEdits() && !prepared.projection->keystone();
        bool started = false;
        const auto outlineReady = [&](const std::vector<cv::Point> &outline) {
            if (stage1 || (!physical && outline.size() < 3))
                return;
            if (may_agree && outline.size() >= 3 && !physical->boundary.empty()) {
                const auto paper = pointsBox(physical->boundary);
                const auto layer = cv::boundingRect(outline);
                const double tolerance = .01 * std::max(layer.width, layer.height);
                if (cv::norm(paper.tl() - cv::Point2d(layer.tl())) < tolerance &&
                    cv::norm(paper.br() - cv::Point2d(layer.br())) < tolerance)
                    return;
            }
            started = true;
            beside.run([&, outline] {
                prefetchMeasurement(prepared, prepared.page_evidence, [&] {
                    return measurePageEvidence(document, page, physical.get(), outline, prepared,
                                               beside_callbacks, content);
                });
            });
        };
        layers = cachedLayers(prepared, callbacks, [&] {
            return measureLayersWithPaper(document, page, physical.get(), callbacks, outlineReady);
        });
        checkCancelled(callbacks);
        if (!started)
            outlineReady(layers->outline);
        const Canvas uncropped = canvas;
        const auto check =
            layerPageCheck(document, page, *layers, physical.get(), prepared, callbacks);
        if (!stage1 && content && !paperInstead(physical.get(), *layers, check, options)) {
            const bool within_paper = check && check->bound;
            for (const bool handwriting : {true, false})
                if (handwriting || !options.content_handwriting)
                    beside.run([&, handwriting, within_paper] {
                        prefetchMeasurement(
                            prepared, prepared.layer_content[handwriting ? 1 : 0], [&] {
                                return measureLayerContent(
                                    document, document.pages.at(page), *layers,
                                    *prepared.projection, handwriting, physical.get(), within_paper,
                                    beside_callbacks, &prepared);
                            });
                    });
        }
        canvas = engineLayerCrop(document, page, canvas, unframed_combined, unframed, prepared,
                                 physical, layers, check, callbacks);
        if (boundedCanvas(document, prepared, callbacks))
            canvas = croppedWithin(std::move(canvas), uncropped);
        if (may_agree && !started && check && check->agrees && checkedCrop(canvas) &&
            clearMargins(canvas) && !darkCorner(document, *prepared.projection, canvas)) {
            canvas.crop["layer_page_check"]["print_interior"] = true;
            planned = std::move(canvas);
            return;
        }
        const bool rejected = canvas.crop.contains("layer_page_rejected");
        const auto classic_crop = [&, rejected]() -> std::optional<cv::Rect2d> {
            if (!physical || rejected)
                return std::nullopt;
            try {
                const auto classic = planClassicCrop(document, page, uncropped, unframed_combined,
                                                     unframed, prepared, callbacks);
                if (classic.crop.contains("bounds_flat") && !classic.crop.value("no_op", false) &&
                    !classic.crop.value("blank", false))
                    return cropRectangle(classic);
            } catch (const PaperAreaNotFound &) {
            }
            return std::nullopt;
        };
        std::optional<cv::Rect2d> stage1_page;
        if (content) {
            if (checkedCrop(canvas))
                if (const auto points = contentPage(document, *prepared.projection, *layers,
                                                    physical.get(), prepared, rejected);
                    points.size() >= 3)
                    beside.run([&, page_box = pointsBox(points), box = cropRectangle(canvas)] {
                        try {
                            marks_view = contentMarksView(document, prepared, page_box, box,
                                                          beside_callbacks);
                        } catch (...) {
                        }
                    });
            std::array<bool, 4> facing{};
            if (document.pages.size() == 2)
                facing[static_cast<std::size_t>(page == 0 ? CropSide::Right : CropSide::Left)] =
                    true;
            const std::array<const char *, 2> modes{"tight", "loose"};
            std::array<std::optional<Canvas>, 2> crops;
            parallelTasks(2, [&](int m) {
                auto mode_options = options;
                mode_options.crop = modes[static_cast<std::size_t>(m)];
                mode_options.extra_crop_margin = 0;
                crops[static_cast<std::size_t>(m)] =
                    unrotatedPlan(document, page, mode_options, prepared, callbacks, false);
            });
            std::optional<cv::Rect2d> together;
            for (const auto &crop : crops) {
                if (!crop || !crop->crop.contains("bounds_flat"))
                    continue;
                const cv::Rect2d rect = cropRectangle(*crop);
                together = together ? (*together | rect) : rect;
                const auto checks = crop->crop.value("evidence", nlohmann::json::object())
                                        .value("checks", nlohmann::json::object());
                for (const auto &correction : checks.value("corrections", nlohmann::json::array()))
                    if (correction.value("check", "") == "other page" ||
                        correction.value("check", "") == "exposed backing")
                        for (const auto side : kCropSides)
                            if (correction.value("side", "") == sideName(side))
                                facing[static_cast<std::size_t>(side)] = true;
            }
            if (together && std::any_of(facing.begin(), facing.end(), [](bool f) { return f; })) {
                const cv::Point2d low = uncropped.origin,
                                  high = uncropped.origin +
                                         cv::Point2d((uncropped.size.width - 1.) / uncropped.ppu,
                                                     (uncropped.size.height - 1.) / uncropped.yppu);
                const auto faces = [&](CropSide side) {
                    return facing[static_cast<std::size_t>(side)];
                };
                stage1_page = cv::Rect2d(
                    cv::Point2d(faces(CropSide::Left) ? together->x : std::min(low.x, together->x),
                                faces(CropSide::Top) ? together->y : std::min(low.y, together->y)),
                    cv::Point2d(faces(CropSide::Right) ? together->br().x
                                                       : std::max(high.x, together->br().x),
                                faces(CropSide::Bottom) ? together->br().y
                                                        : std::max(high.y, together->br().y)));
            }
            beside.wait();
        }
        planned = evidenceCheckedCrop(document, page, std::move(canvas), classic_crop,
                                      physical.get(), *layers, options, prepared, callbacks,
                                      stage1_page, marks_view ? &*marks_view : nullptr, stage1);
    });
    const auto &fit = document.pages.at(page);
    if (document.pages.size() == 1 && !document.options.boundary && !fit.folds &&
        !fit.custom_crop_active && !prepared.projection->hasEdits() &&
        !prepared.projection->keystone()) {
        if (fit.model.diagnostics.value("mode", "") == "passthrough") {
            planned = recoverPrintedRows(grayPixels(document), *prepared.projection,
                                         std::move(planned), options);
        } else {
            planned = limitFacingLeaf(document, fit, *prepared.projection, std::move(planned));
            if (options.crop == "tight" || options.crop == "loose")
                planned = keepStaffOpenings(grayPixels(document), fit, *prepared.projection,
                                            std::move(planned));
        }
    }
    if ((options.crop == "tight" || options.crop == "loose") && !document.options.boundary &&
        !fit.folds && !fit.model.diagnostics.value("low_resolution_print", false) &&
        !fit.custom_crop_active && !prepared.projection->hasEdits() &&
        !prepared.projection->keystone() && fit.model.diagnostics.value("mode", "") == "music")
        planned = recoverMarginInk(document, page, *prepared.projection, std::move(planned));
    if (fit.model.diagnostics.value("low_resolution_print", false) &&
        document.analysis_scale == 1. &&
        (document.pages.size() == 1 || fit.model.diagnostics.contains("source_region")) &&
        !prepared.projection->hasEdits() && !prepared.projection->keystone() &&
        !document.options.boundary) {
        const auto gray = grayPixels(document);
        const bool content = contentCrop(options.crop);
        const auto &projection = *prepared.projection;
        const cv::Rect whole({}, gray.size());
        auto print = content ? cv::boundingRect(gray < 215) : whole;
        if (document.pages.size() == 2) {
            const auto &region = fit.model.diagnostics.at("source_region");
            const int x0 = region[0], x1 = region[2], w = x1 - x0, h = gray.rows;
            if (x0 < 0 || x1 > gray.cols || w < 10 || h < 14)
                throw PaperAreaNotFound("cannot auto-crop: invalid scan region");
            const cv::Point2d center = projection.inverse({.5 * (x0 + x1), .5 * h});
            cv::Mat marks = cv::Mat::zeros(h, w, CV_8U);
            for (int y = h / 14; y < h - h / 14; ++y)
                for (int x = x0 + 2; x < x1 - 2; ++x) {
                    if (std::abs(gray.at<uchar>(y + 1, x) - gray.at<uchar>(y, x)) < 25)
                        continue;
                    const auto q = projection.inverse({double(x), double(y)}) - center;
                    const int u = cvRound(q.x + w * .5), v = cvRound(q.y + h * .5);
                    if (u >= 0 && u < w && v >= 0 && v < h)
                        marks.at<uchar>(v, u) = 255;
                }
            for (int x = 0; x < w; ++x)
                if (cv::countNonZero(marks.col(x)) < .075 * h)
                    marks.col(x).setTo(0);
            for (int y = 0; y < h; ++y)
                if (cv::countNonZero(marks.row(y)) < .05 * w)
                    marks.row(y).setTo(0);
            const auto ink = cv::boundingRect(marks);
            if (ink.width > .48 * w && ink.height > .48 * h) {
                const int pad = content ? 2 : options.crop == "tight" ? 4 : 7;
                auto part =
                    (ink + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) & cv::Rect(0, 0, w, h);
                if (ink.width < .72 * w || ink.height < .73 * h) {
                    const int margin = std::max(1, w / 10 - pad);
                    part |= cv::Rect(margin, margin, w - 2 * margin, h - 2 * margin);
                }
                print = {cvRound(center.x + .5 * (gray.cols - w)) + part.x,
                         cvRound(center.y) + part.y, part.width, part.height};
            } else
                print = {};
        }
        if (!print.empty()) {
            const cv::Point2d lo(print.x - .5 * gray.cols, print.y - .5 * gray.rows);
            const auto hi = lo + cv::Point2d(print.width - 1., print.height - 1.);
            planned.origin = lo;
            planned.size = {cvRound((hi.x - lo.x) * planned.ppu) + 1,
                            cvRound((hi.y - lo.y) * planned.yppu) + 1};
            planned.crop = {{"bounds_flat", {point(lo), point(hi)}},
                            {"algorithm", "small scan"},
                            {"no_op", print == whole}};
            if (content) {
                planned.crop["blank"] = false;
                planned.crop["content_bounds_flat"] = planned.crop["bounds_flat"];
            }
        }
    }
    return expandedCropCanvas(std::move(planned), options.extra_crop_margin);
}
} // namespace detail
} // namespace dewarper
