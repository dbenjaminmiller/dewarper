#include "pipeline_internal.hpp"
#include "render_cache.hpp"
#include "layer_crop.hpp"
#include "layer_sides.hpp"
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
namespace {
void validateRenderOptions(const RenderOptions &options) {
    if (options.width && *options.width < 8)
        throw std::invalid_argument("width must be at least 8");
    if (!std::isfinite(options.height) || options.height <= 0)
        throw std::invalid_argument("height must be a finite number greater than zero");
    if (!std::isfinite(options.scale) || options.scale <= 0)
        throw std::invalid_argument("scale must be a finite number greater than zero");
    if (!validCrop(options.crop))
        throw std::invalid_argument("crop must be empty, tight, loose, content or content-layer");
    if (!validCropBackground(options.crop_background))
        throw std::invalid_argument(
            "crop background must be transparent, paper, white, photographed or #RRGGBB");
}
} // namespace

bool singlePixelTiff(const Document &document) {
    if (sourceSize(document) != cv::Size(1, 1) || document.source_frame_count != 1)
        return false;
    std::ifstream input(document.source_path, std::ios::binary);
    unsigned char header[4]{};
    input.read(reinterpret_cast<char *>(header), 4);
    return input.gcount() == 4 && ((header[0] == 'I' && header[1] == 'I' &&
                                    (header[2] == 42 || header[2] == 43) && header[3] == 0) ||
                                   (header[0] == 'M' && header[1] == 'M' && header[2] == 0 &&
                                    (header[3] == 42 || header[3] == 43)));
}

namespace {
bool pageCropped(const PageResult &page, const RenderOptions &options) {
    return page.custom_crop_active ? page.custom_crop.has_value() : !options.crop.empty();
}
bool passthroughGrid(const Document &document) {
    return singlePixelTiff(document) ||
           (document.pages.size() == 1 &&
            document.pages.front().model.diagnostics.value("mode", "") == "passthrough" &&
            !PageProjection(document.pages.front()).hasEdits());
}
bool directPassthrough(const Document &document, const RenderOptions &options) {
    return singlePixelTiff(document) ||
           (passthroughGrid(document) && !pageCropped(document.pages.front(), options));
}
Canvas passthroughCanvas(const Document &document, const Options &options) {
    Canvas canvas;
    const auto source = sourceSize(document);
    canvas.size = scaledSize(options, source);
    const auto &model = document.pages.front().model;
    canvas.minimum = model.inverse(cv::Point2d(0, 0));
    canvas.maximum =
        model.inverse(cv::Point2d(source.width - 1, source.height - 1) * document.analysis_scale);
    const auto footprint =
        model.inverse(cv::Point2d(source.width, source.height) * document.analysis_scale) -
        canvas.minimum;
    canvas.ppu = canvas.size.width / footprint.x;
    canvas.yppu = canvas.size.height / footprint.y;
    canvas.origin = model.inverse(cv::Point2d(.5 * source.width / canvas.size.width - .5,
                                              .5 * source.height / canvas.size.height - .5) *
                                  document.analysis_scale);
    canvas.height_ratio = options.height;
    canvas.output_scale = options.scale;
    canvas.conservative_ppu = 1. / document.analysis_scale;
    canvas.explicit_width = bool(options.width);
    return canvas;
}
} // namespace

std::shared_ptr<const CanvasGeometry> canvasGeometry(const Document &document,
                                                     PreparedRenderPage &prepared,
                                                     const PipelineCallbacks &callbacks) {
    return cachedMeasurement(
        prepared, prepared.canvas_geometry,
        [&] {
            return measureCanvasGeometry(*prepared.projection, sourceSize(document),
                                         document.analysis_scale, callbacks);
        },
        callbacks);
}

namespace {
Canvas uncroppedCanvas(const Document &document, std::size_t page, const Options &options,
                       const PipelineCallbacks &callbacks) {
    if (passthroughGrid(document))
        return passthroughCanvas(document, options);
    const auto prepared = preparedPage(*document.render_cache, document, page, callbacks);
    return canvasForGeometry(*canvasGeometry(document, *prepared, callbacks), options);
}
} // namespace

bool boundedCanvas(const Document &document, PreparedRenderPage &prepared,
                   const PipelineCallbacks &callbacks) {
    return !passthroughGrid(document) && canvasGeometry(document, prepared, callbacks)->bounded;
}

namespace {
cv::Rect2d canvasFootprint(const Canvas &canvas) {
    return {canvas.origin.x - .5 / canvas.ppu, canvas.origin.y - .5 / canvas.yppu,
            canvas.size.width / canvas.ppu, canvas.size.height / canvas.yppu};
}
} // namespace

Canvas croppedWithin(Canvas crop, const Canvas &uncropped) {
    if (!crop.crop.is_null() && crop.crop.value("blank", false))
        return crop;
    const auto bounds = canvasFootprint(uncropped);
    constexpr double tolerance = 1e-6;
    const double left = std::max(0., std::ceil((bounds.x - crop.origin.x) * crop.ppu - tolerance)),
                 top = std::max(0., std::ceil((bounds.y - crop.origin.y) * crop.yppu - tolerance)),
                 right =
                     std::min(crop.size.width - 1.,
                              std::floor((bounds.br().x - crop.origin.x) * crop.ppu + tolerance)),
                 bottom =
                     std::min(crop.size.height - 1.,
                              std::floor((bounds.br().y - crop.origin.y) * crop.yppu + tolerance));
    if (left <= 0. && top <= 0. && right >= crop.size.width - 1. && bottom >= crop.size.height - 1.)
        return crop;
    if (!(right >= left && bottom >= top))
        throw PaperAreaNotFound("cannot auto-crop: the page lies beyond its bounded canvas");
    crop.origin += cv::Point2d(left / crop.ppu, top / crop.yppu);
    crop.size = {int(right - left) + 1, int(bottom - top) + 1};
    if (crop.crop_footprint)
        crop.crop_footprint = *crop.crop_footprint & bounds;
    if (!crop.crop.is_null()) {
        const auto last = crop.origin + cv::Point2d((crop.size.width - 1.) / crop.ppu,
                                                    (crop.size.height - 1.) / crop.yppu);
        crop.crop["bounds_flat"] = {point(crop.origin), point(last)};
        crop.crop["within_bounded_canvas"] = true;
    }
    return crop;
}

namespace {
Canvas customCropCanvas(Canvas canvas, const std::array<double, 4> &bounds,
                        const RenderOptions &options) {
    const cv::Point2d low(bounds[0], bounds[1]), high(bounds[2], bounds[3]);
    double requested_width = 0;
    if (options.width) {
        requested_width = std::ceil(*options.width * options.scale);
        const double intervals =
            requested_width > 1 ? requested_width - 1 : (*options.width - 1) * options.scale;
        canvas.ppu = intervals / (high.x - low.x);
        canvas.yppu = canvas.ppu * options.height;
    }
    constexpr double whole_pixel_tolerance = 1e-6;
    const double width =
        options.width ? requested_width
                      : std::floor((high.x - low.x) * canvas.ppu + whole_pixel_tolerance) + 1;
    const double height = std::floor((high.y - low.y) * canvas.yppu + whole_pixel_tolerance) + 1;
    if (!std::isfinite(width) || !std::isfinite(height) || width < 1 || height < 1 ||
        width > 2147483646 || height > 2147483646)
        throw Error("custom crop dimensions exceed integer limits");
    canvas.origin = low;
    canvas.size = {int(width), int(height)};
    canvas.crop = {{"mode", "manual"},
                   {"algorithm", "custom rectangle"},
                   {"bounds_flat", json::array({point(low), point(high)})}};
    return expandedCropCanvas(canvas, options.extra_crop_margin);
}
} // namespace

PreparedContentCrop measurePreparedContent(const Document &document, const PageResult &fit,
                                           const PaperOutline &paper,
                                           const PageProjection &projection,
                                           const PipelineCallbacks &callbacks) {
    auto source_paper = paper;
    source_paper.observed_mask.release();
    for (auto &point : source_paper.boundary)
        point /= document.analysis_scale;
    for (auto &point : source_paper.content_boundary)
        point /= document.analysis_scale;
    source_paper.uncertainty_px /= document.analysis_scale;
    const bool blank_hint = assessedBlankForContentCrop(fit, document);
    PreparedContentCrop result;
    if (paper.diagnostics.contains("labeled_cover") ||
        paper.diagnostics.contains("scanned_artwork")) {
        result.content.boundary = source_paper.content_boundary;
        result.content.print_boundary = result.content.boundary;
        result.content.diagnostics = source_paper.diagnostics;
    } else
        result.content = detectPrintedContent(sourceImage(document).bgr, source_paper, blank_hint);
    if (paper.diagnostics.contains("margin_type")) {
        for (const auto &box : paper.diagnostics.at("margin_type")) {
            const auto [x, y, w, h] = box.get<std::array<int, 4>>();
            for (const auto &p :
                 perimeter({double(x), double(y), double(x + w), double(y + h)}, 4)) {
                result.content.boundary.push_back(p / document.analysis_scale);
                result.content.print_boundary.push_back(p / document.analysis_scale);
                if (!result.content.notation_boundary.empty())
                    result.content.notation_boundary.push_back(p / document.analysis_scale);
            }
        }
        result.content.diagnostics["blank"] = false;
    }
    checkCancelled(callbacks);
    if (!result.content.boundary.empty()) {
        result.geometry = measureContentCrop(result.content, projection, document.analysis_scale);
        std::vector<cv::Point2d>().swap(result.content.boundary);
        std::vector<cv::Point2d>().swap(result.content.notation_boundary);
        std::vector<cv::Point2d>().swap(result.content.print_boundary);
    }
    result.content.diagnostics.erase("component_bounds");
    return result;
}
} // namespace detail

namespace {
using detail::exportPages;
using detail::keepPlacedFolds;
using detail::outlinePageMask;
std::optional<cv::Vec3b> cropColour(const std::string &background) {
    if (background == "white")
        return cv::Vec3b(255, 255, 255);
    if (background.size() != 7 || background[0] != '#' ||
        !std::all_of(background.begin() + 1, background.end(),
                     [](unsigned char c) { return std::isxdigit(c); }))
        return std::nullopt;
    const auto channel = [&](int at) {
        return static_cast<std::uint8_t>(std::stoi(background.substr(at, 2), nullptr, 16));
    };
    return cv::Vec3b(channel(5), channel(3), channel(1));
}
} // namespace

bool validCrop(const std::string &crop) {
    return crop.empty() || crop == "tight" || crop == "loose" || contentCrop(crop);
}
bool validCropBackground(const std::string &background) {
    return background == "transparent" || background == "paper" || background == "photographed" ||
           cropColour(background).has_value();
}

namespace detail {
namespace {
cv::Vec3b paperColour(const cv::Mat &bgr, const cv::Mat &page) {
    std::array<std::array<std::size_t, 256>, 3> channels{};
    std::array<std::size_t, 256> lightness{};
    const auto each = [&](const auto &visit) {
        for (int y = 0; y < bgr.rows; y += 2) {
            const auto *pixel = bgr.ptr<cv::Vec3b>(y);
            const auto *inside = page.ptr<std::uint8_t>(y);
            for (int x = 0; x < bgr.cols; x += 2)
                if (inside[x] == 255)
                    visit(pixel[x]);
        }
    };
    const auto light = [](const cv::Vec3b &p) { return (p[0] * 29 + p[1] * 150 + p[2] * 77) >> 8; };
    std::size_t count = 0;
    each([&](const cv::Vec3b &p) { ++lightness[light(p)], ++count; });
    if (!count)
        return {255, 255, 255};
    int middle = 0;
    for (std::size_t below = 0; middle < 255 && (below += lightness[middle]) < count / 2;)
        ++middle;
    std::size_t lighter = 0;
    each([&](const cv::Vec3b &p) {
        if (light(p) >= middle) {
            for (int c = 0; c < 3; ++c)
                ++channels[c][p[c]];
            ++lighter;
        }
    });
    cv::Vec3b colour;
    for (int c = 0; c < 3; ++c) {
        int value = 0;
        for (std::size_t below = 0;
             value < 255 && (below += channels[c][value]) < (lighter + 1) / 2;)
            ++value;
        colour[c] = static_cast<std::uint8_t>(value);
    }
    return colour;
}
} // namespace

std::optional<CropBackdrop> cropBackdrop(const Document &document, const PageProjection &projection,
                                         const Canvas &planned, const Canvas &canvas,
                                         const RenderOptions &options, std::size_t page) {
    const bool whole = canvas.crop.is_null() || canvas.crop.value("mode", "") != "content-layer";
    const bool blank = !canvas.crop.is_null() && canvas.crop.value("blank", false);
    if (((canvas.page_mask.empty() || whole) && !canvas.crop_footprint) || blank ||
        options.crop_background == "photographed")
        return std::nullopt;
    const auto prepared = preparedPage(*document.render_cache, document, page);
    CropBackdrop backdrop;
    backdrop.whole = whole;
    backdrop.page =
        canvas.page_mask.empty()
            ? *cachedMeasurement(
                  *prepared, prepared->full_page_mask,
                  [&] { return cv::Mat(analysisSize(document), CV_8U, cv::Scalar(255)); })
            : canvas.page_mask;
    if (canvas.crop_footprint) {
        const auto &area = *canvas.crop_footprint;
        const auto edge = [](double value, int limit) {
            return static_cast<int>(std::clamp(std::ceil(value - 1e-7), 0., double(limit)));
        };
        const auto size = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
        const int left = edge((area.x - canvas.origin.x) * canvas.ppu, size.width),
                  top = edge((area.y - canvas.origin.y) * canvas.yppu, size.height),
                  right = edge((area.br().x - canvas.origin.x) * canvas.ppu, size.width),
                  bottom = edge((area.br().y - canvas.origin.y) * canvas.yppu, size.height);
        backdrop.retained =
            rotatedRect({left, top, right - left, bottom - top}, canvas.quarter_turns, size);
    }
    backdrop.report = {{"background", options.crop_background}};
    if (options.crop_background == "transparent")
        return backdrop;
    backdrop.transparent = false;
    if (options.crop_background == "paper") {
        backdrop.colour = cachedPaperColour(*prepared, backdrop.page, [&] {
            const auto analysis = analysisPixels(document);
            return analysis.size() == backdrop.page.size() ? paperColour(analysis, backdrop.page)
                                                           : cv::Vec3b(255, 255, 255);
        });
        if (options.synthesize_paper) {
            auto paper_plan = planned;
            if (paper_plan.page_mask.empty())
                paper_plan.page_mask = backdrop.page;
            backdrop.paper = PaperSynthesis::make(document, projection, paper_plan, canvas,
                                                  backdrop.colour, &backdrop.report["synthesis"],
                                                  prepared->paper_synthesis.get());
        }
    } else if (const auto colour = cropColour(options.crop_background))
        backdrop.colour = *colour;
    std::vector<std::vector<cv::Point>> outer;
    cv::findContours(backdrop.page, outer, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::Mat filled = cv::Mat::zeros(backdrop.page.size(), CV_8U);
    cv::fillPoly(filled, outer, cv::Scalar(255));
    cv::Mat trimmed;
    cv::erode(filled, trimmed, cv::Mat(), {-1, -1}, 2, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::Mat painted;
    cv::bitwise_and(backdrop.page, trimmed, painted);
    backdrop.page = painted;
    backdrop.report["colour"] = {backdrop.colour[2], backdrop.colour[1], backdrop.colour[0]};
    return backdrop;
}
} // namespace detail

namespace {
void grownToFold(cv::Mat &mask, const BoundingFold &bound) {
    if (!bound.fold.vertical) {
        cv::Mat turned = mask.t();
        grownToFold(turned, {detail::transposed(bound.fold), bound.page_side, {}});
        cv::transpose(turned, mask);
        return;
    }
    for (int y = 0; y < mask.rows; ++y) {
        auto *row = mask.ptr<std::uint8_t>(y);
        double at = detail::foldColumn(bound.fold, y + .5);
        if (!std::isfinite(at))
            continue;
        at = std::clamp(at, -1., double(mask.cols));
        if (bound.page_side < 0) {
            int edge = mask.cols - 1;
            while (edge >= 0 && !row[edge])
                --edge;
            const int to = static_cast<int>(std::min<double>(mask.cols - 1, std::floor(at)));
            for (int x = edge + 1; edge >= 0 && x <= to; ++x)
                row[x] = 255;
        } else {
            int edge = 0;
            while (edge < mask.cols && !row[edge])
                ++edge;
            const int from = static_cast<int>(std::max(0., std::ceil(at)));
            for (int x = from; edge < mask.cols && x < edge; ++x)
                row[x] = 255;
        }
    }
}

struct CutShort {
    std::array<double, 3> polynomial{};
    double center = 0., normalizer = 1., uncertainty = 2.;
    double x(double y) const {
        const double t = (y - center) / normalizer;
        return polynomial[0] + polynomial[1] * t + polynomial[2] * t * t;
    }
};

std::optional<CutShort> cutShortOfFold(const PaperOutline &outline, const BoundingFold &bound,
                                       const std::vector<cv::Point> &print, const cv::Mat &gray) {
    const auto bindings = outline.diagnostics.find("bindings");
    if (bindings == outline.diagnostics.end() || !bindings->is_array() || gray.empty() ||
        print.size() < 3)
        return std::nullopt;
    const double middle_row = (gray.rows - 1) / 2.;
    const double fold = detail::foldColumn(bound.fold, middle_row);
    if (!std::isfinite(fold))
        return std::nullopt;
    double print_edge = bound.page_side < 0 ? -1e9 : 1e9;
    for (const auto &point : print)
        print_edge = bound.page_side < 0 ? std::max(print_edge, double(point.x))
                                         : std::min(print_edge, double(point.x));
    for (const auto &binding : *bindings) {
        if (!binding.is_object() ||
            binding.value("side", "") != (bound.page_side < 0 ? "right" : "left"))
            continue;
        const std::string trigger = binding.value("trigger", "");
        if (trigger != "nearer persistent sheet edge" && trigger != "ambiguous shaded side")
            continue;
        const auto polynomial = binding.find("image_x_polynomial");
        CutShort cut;
        cut.center = detail::numberAt(binding, "center_y");
        cut.normalizer = detail::numberAt(binding, "y_normalizer");
        if (polynomial == binding.end() || !polynomial->is_array() || polynomial->size() != 3 ||
            !std::all_of(polynomial->begin(), polynomial->end(),
                         [](const nlohmann::json &value) { return value.is_number(); }) ||
            !std::isfinite(cut.center) || !(cut.normalizer > 0))
            continue;
        for (int k = 0; k < 3; ++k)
            cut.polynomial[k] = (*polynomial)[k].get<double>();
        const double uncertainty = detail::numberAt(binding, "uncertainty_px");
        cut.uncertainty = std::isfinite(uncertainty) ? std::clamp(uncertainty, 2., 20.) : 2.;
        const double at_middle = cut.x(middle_row);
        const double beyond = (fold - at_middle) * -bound.page_side;
        if (!std::isfinite(beyond) || beyond < .005 * gray.cols || beyond > .1 * gray.cols ||
            std::abs(at_middle - print_edge) > .0075 * gray.cols)
            continue;
        std::vector<std::uint8_t> strip, inside;
        for (int y = 0; y < gray.rows; y += 2) {
            const double at = detail::foldColumn(bound.fold, y + .5), edge = cut.x(y + .5);
            if (!std::isfinite(at) || !std::isfinite(edge))
                continue;
            const int from = cvRound(std::min(at, edge)) + 2, to = cvRound(std::max(at, edge)) - 2;
            const int width = to - from + 1;
            if (width < 2)
                continue;
            const int inside_from = bound.page_side < 0 ? from - width : to + 1;
            const auto *row = gray.ptr<std::uint8_t>(y);
            for (int x = from; x <= to; ++x)
                if (x >= 0 && x < gray.cols)
                    strip.push_back(row[x]);
            for (int x = inside_from; x < inside_from + width; ++x)
                if (x >= 0 && x < gray.cols)
                    inside.push_back(row[x]);
        }
        if (strip.size() < 64 || inside.size() < 64)
            continue;
        const auto brighter = [](std::vector<std::uint8_t> &values) {
            const auto at = values.begin() + values.size() * 7 / 10;
            std::nth_element(values.begin(), at, values.end());
            return double(*at);
        };
        const double strip_paper = brighter(strip), inside_paper = brighter(inside);
        if (strip_paper < .8 * inside_paper)
            continue;
        return cut;
    }
    return std::nullopt;
}

void grownPastCut(cv::Mat &mask, const BoundingFold &bound, const CutShort &cut) {
    const double tolerance = std::max(4., 2. * cut.uncertainty);
    for (int y = 0; y < mask.rows; ++y) {
        auto *row = mask.ptr<std::uint8_t>(y);
        double at = detail::foldColumn(bound.fold, y + .5);
        const double edge_at = cut.x(y + .5);
        if (!std::isfinite(at) || !std::isfinite(edge_at))
            continue;
        at = std::clamp(at, -1., double(mask.cols));
        if (bound.page_side < 0) {
            int edge = mask.cols - 1;
            while (edge >= 0 && !row[edge])
                --edge;
            if (edge < 0 || std::abs(edge - edge_at) > tolerance)
                continue;
            const int to = static_cast<int>(std::min<double>(mask.cols - 1, std::floor(at)));
            for (int x = edge + 1; x <= to; ++x)
                row[x] = 255;
        } else {
            int edge = 0;
            while (edge < mask.cols && !row[edge])
                ++edge;
            if (edge >= mask.cols || std::abs(edge - edge_at) > tolerance)
                continue;
            const int from = static_cast<int>(std::max(0., std::ceil(at)));
            for (int x = from; x < edge; ++x)
                row[x] = 255;
        }
    }
}

bool placedByUser(const BoundingFold &bound) { return bound.diagnostics.value("user", false); }
} // namespace

namespace detail {
void keepPlacedFolds(std::vector<BoundingFold> &folds) {
    folds.erase(std::remove_if(folds.begin(), folds.end(),
                               [](const BoundingFold &bound) { return !placedByUser(bound); }),
                folds.end());
}
} // namespace detail

namespace {
PaperOutline clippedAtFolds(const Document &document, std::size_t page, const cv::Mat &analysis,
                            PaperOutline outline, const PipelineCallbacks &callbacks) {
    if (outline.boundary.size() < 3 || analysis.empty())
        return outline;
    const auto &fit = document.pages.at(page);
    const bool own = fit.folds.has_value();
    const auto found = own ? std::vector<PageFold>{} : *detail::foundPageFolds(document);
    const auto print = detail::targetInkOutline(fit, found, .01 * analysis.cols);
    nlohmann::json measured;
    const auto bounding =
        boundingFolds(document, page, found, print, .005 * analysis.cols, &measured, callbacks);
    outline.diagnostics["folds"] = measured;
    if (bounding.empty())
        return outline;
    const auto placed = [own](const BoundingFold &bound) { return own || placedByUser(bound); };
    if ((outline.diagnostics.contains("paired_frame_sides") ||
         outline.diagnostics.contains("projecting_frame") ||
         outline.diagnostics.contains("platen_strip")) &&
        std::none_of(bounding.begin(), bounding.end(), placed))
        return outline;
    std::vector<std::optional<CutShort>> cuts;
    for (const auto &bound : bounding)
        cuts.push_back(placed(bound) ? std::nullopt
                                     : cutShortOfFold(outline, bound, print, grayPixels(document)));
    const auto grown =
        std::count_if(cuts.begin(), cuts.end(), [](const auto &cut) { return cut.has_value(); });
    const double inset_most = analysis.cols / 60., past_print = .0025 * analysis.cols;
    auto inset_bounding = bounding;
    for (auto &bound : inset_bounding) {
        double inset = inset_most;
        if (print.size() >= 3) {
            const auto relation = detail::measureFoldPrint(bound.fold, print, 0.);
            const double nearest = bound.page_side < 0 ? -relation.most : relation.least;
            if (relation.valid_geometry && std::isfinite(nearest))
                inset = std::clamp(nearest - past_print, 0., inset_most);
        }
        for (auto &point : bound.fold.points)
            (bound.fold.vertical ? point.x : point.y) += bound.page_side * inset;
    }
    const auto clip = [&](const std::vector<cv::Point2d> &polygon,
                          const std::vector<BoundingFold> &bounds) {
        cv::Mat mask = cv::Mat::zeros(analysis.size(), CV_8U);
        std::vector<cv::Point> points;
        for (const auto &point : polygon)
            points.emplace_back(cvRound(point.x), cvRound(point.y));
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{points}, 255);
        for (std::size_t i = 0; i < bounds.size(); ++i) {
            const auto &bound = bounds[i];
            if (placed(bound))
                grownToFold(mask, bound);
            else if (cuts[i])
                grownPastCut(mask, bound, *cuts[i]);
            cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{beyondFold(bound, mask.size())},
                         0);
        }
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        const auto largest =
            std::max_element(contours.begin(), contours.end(), [](const auto &a, const auto &b) {
                return cv::contourArea(a) < cv::contourArea(b);
            });
        std::vector<cv::Point2d> clipped;
        if (largest != contours.end()) {
            std::vector<cv::Point> simplified;
            cv::approxPolyDP(*largest, simplified, 1., true);
            for (const auto &point : simplified)
                clipped.emplace_back(point);
        }
        return clipped;
    };
    auto boundary = clip(outline.boundary, bounding);
    if (boundary.size() < 3) {
        if (document.options.boundary)
            throw PaperAreaNotFound("cannot auto-crop: no paper on this side of the boundary");
        return outline;
    }
    if (!own && !document.options.boundary && document.pages.size() == 1 && fit.staves.empty() &&
        fit.evidence && fit.evidence->reference_boundary == "paper edges" && bounding.size() >= 2 &&
        std::none_of(bounding.begin(), bounding.end(), placed) &&
        outline.diagnostics.value("foreground_fraction", 0.) > .46) {
        bool left = false, right = false;
        for (const auto &bound : bounding)
            if (bound.fold.vertical) {
                left |= bound.page_side > 0;
                right |= bound.page_side < 0;
            }
        if (left && right && detail::supportBehindLabel(outline, boundary, grayPixels(document))) {
            outline.diagnostics["folds_inside_cover"] = bounding.size();
            return outline;
        }
    }
    const auto printWithin = [&](const std::vector<cv::Point2d> &polygon) {
        cv::Mat inside = cv::Mat::zeros(analysis.size(), CV_8U), printed = inside.clone();
        std::vector<cv::Point> points;
        for (const auto &point : polygon)
            points.emplace_back(cvRound(point.x), cvRound(point.y));
        cv::fillPoly(inside, std::vector<std::vector<cv::Point>>{points}, 255);
        cv::fillPoly(printed, std::vector<std::vector<cv::Point>>{print}, 255);
        return cv::countNonZero(inside & printed);
    };
    if (!own && print.size() >= 3) {
        auto certain = bounding;
        keepPlacedFolds(certain);
        auto uncut = certain.empty() ? outline.boundary : clip(outline.boundary, certain);
        if (printWithin(boundary) < .75 * printWithin(uncut)) {
            outline.diagnostics["folds_within_print"] = bounding.size();
            if (certain.empty())
                return outline;
            boundary = std::move(uncut);
            keepPlacedFolds(inset_bounding);
        }
    }
    auto content =
        clip(outline.content_boundary.size() >= 3 ? outline.content_boundary : outline.boundary,
             inset_bounding);
    if (content.size() >= 3)
        outline.content_boundary = std::move(content);
    const cv::Mat found_mask = outlinePageMask(analysis.size(), outline.boundary) > 127,
                  clipped_mask = outlinePageMask(analysis.size(), boundary) > 127;
    const double found_area = cv::countNonZero(found_mask),
                 changed = cv::countNonZero(found_mask != clipped_mask);
    if (changed <= .005 * found_area && !document.options.boundary)
        return outline;
    outline.boundary = std::move(boundary);
    if (!outline.observed_mask.empty())
        outline.observed_mask =
            outline.observed_mask & outlinePageMask(analysis.size(), outline.boundary);
    outline.diagnostics["clipped_at_folds"] = bounding.size();
    if (grown > 0)
        outline.diagnostics["grown_to_folds"] = grown;
    outline.diagnostics["frame_filled"] = false;
    return outline;
}

std::optional<int> straightPaperEdge(const cv::Mat &gray, detail::CropSide side,
                                     bool faint = false) {
    const bool horizontal = detail::horizontalSide(side), low = detail::lowSide(side);
    const int length = horizontal ? gray.rows : gray.cols;
    const int across = horizontal ? gray.cols : gray.rows;
    std::vector<int> votes(length / 4), separated(votes.size());
    constexpr int samples = 96;
    for (int i = 0; i < samples; ++i) {
        const int at = across / 5 + (2 * i + 1) * 3 * across / (10 * samples);
        const auto read = [&](int d) -> int {
            const int n = low ? d : length - 1 - d;
            return horizontal ? gray.ptr<uchar>(n)[at] : gray.ptr<uchar>(at)[n];
        };
        const auto contrast = [&](int k) {
            return read(k) + read(k + 1) + read(k + 2) - read(k - 1) - read(k - 2) - read(k - 3);
        };
        for (int k = 5; k < length / 4; ++k) {
            const int jump = contrast(k);
            if (jump < (faint ? 18 : 30) || jump < contrast(k + 1) || jump <= contrast(k - 1))
                continue;
            const int paper = (read(k + 2) + read(k + 3) + read(k + 4)) / 3;
            const int surround = (read(k - 3) + read(k - 4) + read(k - 5)) / 3;
            if (paper < 115 || paper - surround < (faint ? 8 : 16) || read(k + 7) < paper - 15 ||
                read(k - 4) > paper - (faint ? 6 : 10) || read(k - 5) > paper - (faint ? 6 : 10))
                continue;

            ++votes[k];
            if (k >= 12 && read(k - 8) < paper - 18 && read(k - 10) < paper - 18 &&
                read(k - 12) < paper - 10 && read(k + 10) >= paper - 12)
                ++separated[k];
        }
    }
    int edge = -1, best = 0;
    for (int k = 5; k + 1 < int(votes.size()); ++k) {
        const int support = votes[k] + votes[k - 1] + votes[k + 1];
        if (support >= (faint ? .82 : .61) * samples &&
            (edge < 0 || (k <= edge + 2 && votes[k] > best) ||
             (k > edge + 3 && ((k - edge < .028 * length && votes[k] >= .6 * samples) ||
                               (k - edge < .12 * length && separated[k] >= .85 * samples))))) {
            edge = k;
            best = votes[k];
        }
    }
    if (edge < 0)
        return std::nullopt;
    std::array<int, 10> inner{};
    for (int i = 0; i < samples; ++i) {
        const int at = across / 5 + (2 * i + 1) * 3 * across / (10 * samples);
        const auto read = [&](int d) -> int {
            const int n = low ? edge + d : length - 1 - (edge + d);
            return horizontal ? gray.ptr<uchar>(n)[at] : gray.ptr<uchar>(at)[n];
        };
        const int rim = read(1);
        const int page = std::min(read(12), read(15));
        if (rim < read(-3) + 20 || page < rim + 24)
            continue;
        for (int k = 2; k < int(inner.size()); ++k) {
            if (2 * read(k) < rim + page)
                continue;
            if (read(k + 2) >= page - 12 && read(k + 2) - read(k - 2) >= 24)
                ++inner[k];
            break;
        }
    }
    for (int k = 3; k + 1 < int(inner.size()); ++k)
        if (inner[k] >= inner[k - 1] && inner[k] >= inner[k + 1] &&
            inner[k - 1] + inner[k] + inner[k + 1] >= .8 * samples) {
            edge += k;
            break;
        }
    return low ? edge : length - edge;
}

std::optional<cv::Rect> rectangularSheet(const cv::Mat &gray) {
    std::array<int, 4> edges{};
    std::optional<detail::CropSide> faint;
    for (auto side : detail::kCropSides) {
        if (const auto edge = straightPaperEdge(gray, side))
            edges[static_cast<std::size_t>(side)] = *edge;
        else if (faint)
            return std::nullopt;
        else
            faint = side;
    }
    if (faint) {
        const auto edge = straightPaperEdge(gray, *faint, true);
        if (!edge)
            return std::nullopt;
        edges[static_cast<std::size_t>(*faint)] = *edge;
    }
    const cv::Rect page(edges[0], edges[1], edges[2] - edges[0], edges[3] - edges[1]);
    if (page.width < .65 * gray.cols || page.height < .65 * gray.rows)
        return std::nullopt;
    int confirmed = 0;
    for (auto side : detail::kCropSides) {
        const bool horizontal = detail::horizontalSide(side), low = detail::lowSide(side);
        const int start = horizontal ? page.x : page.y;
        const int span = horizontal ? page.width : page.height;
        const int edge = edges[static_cast<std::size_t>(side)];
        const int outside = low ? edge : (horizontal ? gray.rows : gray.cols) - edge;
        int votes = 0, steps = 0;
        for (int i = 1; i <= 48; ++i) {
            const int at = start + i * span / 49;
            const auto read = [&](int d) -> int {
                const int n = low ? edge + d : edge - 1 - d;
                return horizontal ? gray.ptr<uchar>(n)[at] : gray.ptr<uchar>(at)[n];
            };
            const int paper = read(3);
            if (side == faint) {
                if (paper - read(-4) >= 8 && paper - read(-outside / 2) >= 7 &&
                    paper - read(1 - outside) >= 6)
                    ++steps;
                continue;
            }
            if (paper - read(-4) >= 13)
                ++steps;
            if (paper - read(-4) >= 15 && paper - read(-outside / 2) >= 15 &&
                paper - read(1 - outside) >= 12)
                ++votes;
        }
        if (steps < (side == faint ? 41 : 33))
            return std::nullopt;
        if (votes >= 34)
            ++confirmed;
    }
    if (confirmed < 3)
        return std::nullopt;
    return page;
}

cv::Rect scannerMargin(const cv::Mat &ink) {
    cv::Rect sheet(0, 0, ink.cols, ink.rows);
    for (const auto side : detail::kCropSides) {
        const bool horizontal = detail::horizontalSide(side);
        const bool low = detail::lowSide(side);
        const int extent = horizontal ? ink.rows : ink.cols;
        const int across = horizontal ? ink.cols : ink.rows;
        const int limit = extent / 24;
        if (limit < 12)
            continue;
        cv::Mat band = horizontal
                           ? (low ? ink.rowRange(0, limit) : ink.rowRange(extent - limit, extent))
                           : (low ? ink.colRange(0, limit) : ink.colRange(extent - limit, extent));
        if (cv::countNonZero(band) < 4 * across)
            continue;
        std::vector<std::vector<cv::Point>> objects;
        cv::findContours(band, objects, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto &object : objects) {
            const auto box = cv::boundingRect(object);
            const int start = horizontal ? box.y : box.x;
            const int thickness = horizontal ? box.height : box.width;
            const int width = horizontal ? box.width : box.height;
            const int gap = low ? start : limit - start - thickness;
            if (gap > .005 * extent || thickness + gap >= limit - 1 || width < .73 * across ||
                thickness < std::max(7., .002 * extent) || cv::contourArea(object) < 3. * width)
                continue;
            const int trim = gap + thickness;
            const int clear = std::min(limit - trim, std::max(3, extent / 100));
            const int next = low ? trim : limit - trim - clear;
            const cv::Mat after =
                horizontal ? band.rowRange(next, next + clear) : band.colRange(next, next + clear);
            if (cv::countNonZero(after) > .0005 * after.total())
                continue;
            if (horizontal) {
                sheet.y += low ? trim : 0;
                sheet.height -= trim;
            } else {
                sheet.x += low ? trim : 0;
                sheet.width -= trim;
            }
            break;
        }
    }
    return sheet;
}

bool followsStaff(const cv::Mat &ink, bool vertical, double at) {
    cv::Mat density;
    cv::reduce(ink, density, vertical ? 0 : 1, cv::REDUCE_AVG, CV_32F);
    const int span = vertical ? ink.cols : ink.rows;
    const float *profile = density.ptr<float>();
    std::vector<int> lines;
    for (int i = 0; i < span;) {
        if (profile[i] < .30f * 255.f) {
            ++i;
            continue;
        }
        const int start = i++;
        while (i < span && profile[i] >= .30f * 255.f)
            ++i;
        if (i - start < .012 * span)
            lines.push_back((i + start - 1) / 2);
    }
    int groups = 0;
    bool near = false;
    for (std::size_t i = 4; i < lines.size(); ++i) {
        const int first = lines[i - 4];
        const double pitch = (lines[i] - first) * .25;
        if (pitch < std::max(3., .002 * span) || pitch > .025 * span)
            continue;
        if (std::abs(lines[i - 3] - first - pitch) > .16 * pitch ||
            std::abs(lines[i - 2] - first - 2 * pitch) > .16 * pitch ||
            std::abs(lines[i - 1] - first - 3 * pitch) > .16 * pitch)
            continue;
        ++groups;
        near |= at >= first - 2 * pitch && at <= lines[i] + 2 * pitch;
        i += 4;
    }
    return near && groups >= 2;
}

std::optional<PaperOutline> isolatedPrint(const Document &document, const cv::Mat &gray) {
    using namespace detail;
    if (std::min(gray.cols, gray.rows) < 480)
        return std::nullopt;
    cv::Rect sheet(0, 0, gray.cols, gray.rows);

    cv::Mat ink;
    double scale = 1.;
    bool binary = true;
    const auto source = sourceImage(document).bgr;
    if (source.empty() || source.depth() != CV_8U)
        return std::nullopt;
    const int step = std::max(1, source.cols / 64);
    for (int y = step / 2; binary && y < source.rows; y += step)
        for (int x = step / 2; x < source.cols; x += step) {
            const auto v = source.ptr<uchar>(y)[x * source.channels()];
            if (v != 255 && v != 0) {
                binary = false;
                break;
            }
        }
    binary = binary && bilevelPixels(source);
    const auto rectangle = binary ? std::optional<cv::Rect>{} : rectangularSheet(gray);
    if (!binary) {
        if (!rectangle) {
            const double level = cv::mean(
                gray(cv::Rect(gray.cols / 4, gray.rows / 4, gray.cols / 2, gray.rows / 2)))[0];
            const int band = std::max(3, std::min(gray.rows, gray.cols) / 160);
            int shaded = 0;
            for (const auto side : kCropSides) {
                const bool horizontal = horizontalSide(side);
                const int extent = horizontal ? gray.rows : gray.cols;
                const auto strip = [&](int offset) {
                    const int start = lowSide(side) ? offset : extent - offset - band;
                    return horizontal ? gray.rowRange(start, start + band)
                                      : gray.colRange(start, start + band);
                };
                cv::Scalar mean, dev;
                cv::meanStdDev(strip(0), mean, dev);
                if (mean[0] < 156. || dev[0] > 16.)
                    return std::nullopt;
                if (mean[0] < level - 15.) {
                    if (++shaded > 1 || mean[0] < .68 * level ||
                        cv::norm(strip(0), strip(band), cv::NORM_L1) > 10. * strip(0).total() ||
                        cv::norm(strip(0), strip(3 * band), cv::NORM_L1) > 14. * strip(0).total())
                        return std::nullopt;
                }
            }
        }
        if (rectangle)
            sheet = *rectangle;
        const auto inside = sheet - cv::Size(4, 4) + cv::Point(2, 2);
        const cv::Mat paper = gray(inside);
        const double level = cv::mean(paper)[0];
        if (level < 150.)
            return std::nullopt;
        const int stride = std::max(16, std::min(paper.rows, paper.cols) / 24);
        ink.create(paper.size(), CV_8U);
        for (int y = 0; y < paper.rows; y += stride)
            for (int x = 0; x < paper.cols; x += stride) {
                const cv::Rect block(x, y, std::min(stride, paper.cols - x),
                                     std::min(stride, paper.rows - y));
                const auto near =
                    (block + cv::Size(stride, stride) - cv::Point(stride / 2, stride / 2)) &
                    cv::Rect(cv::Point(), paper.size());
                double peak;
                cv::minMaxLoc(paper(near), nullptr, &peak);
                const double threshold = std::clamp(.67 * peak, .48 * level, .78 * level);
                cv::threshold(paper(block), ink(block), threshold, 255, cv::THRESH_BINARY_INV);
            }
        if (cv::mean(paper, ink)[0] > level * .43)
            return std::nullopt;
    } else {
        cv::inRange(source, cv::Scalar::all(0), cv::Scalar::all(0), ink);
        scale = document.analysis_scale;
        const auto visible = scannerMargin(ink);
        if (visible.size() != ink.size()) {
            const cv::Rect pixels(
                cv::Point(cvRound(visible.x * scale), cvRound(visible.y * scale)),
                cv::Point(cvRound(visible.br().x * scale), cvRound(visible.br().y * scale)));
            sheet &= pixels;
            ink = ink(visible);
        }
    }
    const int count = cv::countNonZero(ink);
    if (count < .0005 * ink.total() || count > .24 * ink.total())
        return std::nullopt;
    const auto bounds = cv::boundingRect(ink);
    const int border = binary ? 0 : 3;
    if (bounds.width < .16 * ink.cols || bounds.height < .23 * ink.rows || bounds.x < border ||
        bounds.y < border || bounds.br().x + border > ink.cols || bounds.br().y + border > ink.rows)
        return std::nullopt;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(ink, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty() || contours.size() > 24000)
        return std::nullopt;
    cv::Rect body, frame;
    for (const auto &contour : contours) {
        const auto item = cv::boundingRect(contour);
        if (rectangle && item.width > .8 * ink.cols && item.height > .8 * ink.rows &&
            cv::contourArea(contour) > .98 * item.area()) {
            std::vector<cv::Point> corners;
            cv::approxPolyDP(contour, corners, .004 * std::min(ink.rows, ink.cols), true);
            if (corners.size() == 4 && cv::isContourConvex(corners))
                frame = item + sheet.tl() + cv::Point(2, 2);
        }
        if (item.area() >= .000006 * ink.total() &&
            std::max(item.width, item.height) >= .003 * std::min(ink.cols, ink.rows))
            body |= item;
    }
    if (body.empty() ||
        (binary &&
         (body.x == 0 || body.y == 0 || body.br().x == ink.cols || body.br().y == ink.rows)) ||
        (contours.size() < 5 && (body.width < .65 * ink.cols || body.height < .65 * ink.rows)))
        return std::nullopt;
    cv::Rect print = bounds;
    if (!rectangle && (bounds.width - body.width > (binary ? .008 : .025) * ink.cols ||
                       bounds.height - body.height > (binary ? .008 : .025) * ink.rows)) {
        if (!binary || body.x < 1 || body.y < 1 || body.br().x >= ink.cols ||
            body.br().y >= ink.rows || body.width < .55 * ink.cols || body.height < .6 * ink.rows)
            return std::nullopt;
        print = body;
        const int gap = std::max(3, int(.008 * std::min(ink.cols, ink.rows)));
        const auto near = body + cv::Size(2 * gap, 2 * gap) - cv::Point(gap, gap);
        for (const auto &contour : contours) {
            const auto r = cv::boundingRect(contour);
            if ((r & near).area() > 0 ||
                (r.area() > .000004 * ink.total() && r.x > gap && r.y > gap &&
                 r.br().x < ink.cols - gap && r.br().y < ink.rows - gap))
                print |= r;
        }
        if (count - cv::countNonZero(ink(print)) > .001 * count)
            return std::nullopt;
    }
    const auto folds = foundPageFolds(document);
    const double short_side = std::min(sheet.width, sheet.height);
    const double inset = std::max(2., (rectangle ? .006 : .003) * short_side);
    for (const auto &fold : *folds) {
        const int low = fold.vertical ? sheet.x : sheet.y;
        const int high = fold.vertical ? sheet.br().x : sheet.br().y;
        const int first = fold.vertical ? frame.x : frame.y;
        const int last = fold.vertical ? frame.br().x : frame.br().y;
        if (binary && !fold.points.empty()) {
            const auto &middle = fold.points[fold.points.size() / 2];
            const double at = (fold.vertical ? middle.x : middle.y) - low;
            if (at > inset && at < high - low - inset &&
                followsStaff(ink, fold.vertical, at / scale))
                continue;
        }
        for (const auto &point : fold.points) {
            const double at = fold.vertical ? point.x : point.y;
            if (at <= low + inset || at >= high - inset)
                continue;
            if (frame.empty() ||
                std::min(std::abs(at - first), std::abs(at - last)) > .015 * short_side)
                return std::nullopt;
        }
    }
    const int margin = binary ? 0 : 2;
    const auto start = sheet.tl() + cv::Point(margin, margin);
    const int pad = margin;
    PaperOutline paper;
    paper.boundary =
        perimeter({double(sheet.x), double(sheet.y), sheet.br().x - 1., sheet.br().y - 1.}, 128);
    paper.content_boundary =
        perimeter({start.x + scale * print.x - pad, start.y + scale * print.y - pad,
                   start.x + scale * print.br().x + pad, start.y + scale * print.br().y + pad},
                  32);
    paper.confidence = .95;
    paper.uncertainty_px = rectangle ? 1. : 0.;
    paper.diagnostics = {
        {"source", rectangle ? "four straight paper edges" : "continuous scan margins"},
        {"scanned_artwork", true},
        {"frame_filled", sheet.size() == gray.size()}};
    return paper;
}

PaperOutline detectedPaper(const Document &document, std::size_t page, const cv::Mat &analysis,
                           const PipelineCallbacks &callbacks) {
    const auto &fit = document.pages.at(page);
    if (document.pages.size() == 1 && fit.staves.empty() &&
        (!fit.evidence || fit.evidence->reference_boundary == "isolated baseline"))
        return detectPhysicalPage(analysis);
    std::vector<PageModel> other_pages;
    for (std::size_t i = 0; i < document.pages.size(); ++i)
        if (i != page && !detail::pagesStacked(document))
            other_pages.push_back(detail::pageSeenFrom(document, page, i).model);
    auto target = fit.model;
    for (const auto &end : target.inverse(detail::mixedTextEnds(target)))
        if (detail::finite(end))
            target.music_bounds = {
                std::min(target.music_bounds[0], end.x), std::min(target.music_bounds[1], end.y),
                std::max(target.music_bounds[2], end.x), std::max(target.music_bounds[3], end.y)};
    return detectPhysicalPage(analysis, target, other_pages,
                              [&] { detail::checkCancelled(callbacks); });
}

std::optional<PaperOutline> customCropPaper(const Document &document, std::size_t page,
                                            const detail::PageProjection &projection,
                                            const PipelineCallbacks &callbacks) {
    try {
        auto paper = detectedPaper(document, page, analysisPixels(document), callbacks);
        (void)detail::measurePhysicalCrop(paper, projection, callbacks);
        if (paper.diagnostics.value("frame_filled", false))
            return std::nullopt;
        return paper;
    } catch (const PaperAreaNotFound &) {
        return std::nullopt;
    }
}
Canvas planCustomCrop(const Document &document, std::size_t page, Canvas canvas,
                      const RenderOptions &options, detail::PreparedRenderPage &prepared,
                      const PipelineCallbacks &callbacks) {
    using namespace detail;
    auto bounds = *document.pages.at(page).custom_crop;
    if (boundedCanvas(document, prepared, callbacks)) {
        const cv::Point2d first = canvas.origin,
                          last =
                              canvas.origin + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                                          (canvas.size.height - 1.) / canvas.yppu);
        const std::array<double, 4> within{
            std::max(bounds[0], first.x), std::max(bounds[1], first.y), std::min(bounds[2], last.x),
            std::min(bounds[3], last.y)};
        bounds = within[0] <= within[2] && within[1] <= within[3]
                     ? within
                     : std::array<double, 4>{first.x, first.y, last.x, last.y};
    }
    canvas = customCropCanvas(canvas, bounds, options);
    if (options.crop_background == "photographed" || canvas.crop.value("blank", false))
        return canvas;
    checkCancelled(callbacks);
    const auto paper = cachedMeasurement(prepared, prepared.custom_crop_paper, [&] {
        return customCropPaper(document, page, *prepared.projection, callbacks);
    });
    checkCancelled(callbacks);
    if (*paper) {
        canvas.page_mask = *cachedMeasurement(prepared, prepared.custom_page_mask, [&] {
            return outlinePageMask(analysisSize(document), (*paper)->boundary);
        });
        canvas.crop["page_mask"] = "paper outline";
    }
    return canvas;
}
} // namespace

namespace detail {
Canvas planClassicCrop(const Document &document, std::size_t page, Canvas canvas,
                       const detail::Options &combined, const RenderOptions &options,
                       detail::PreparedRenderPage &prepared, const PipelineCallbacks &callbacks) {
    using namespace detail;
    const auto &projection = *prepared.projection;
    const auto paper = cachedMeasurement(
        prepared, prepared.paper, [&] { return measureCropPaper(document, page, callbacks); });
    checkCancelled(callbacks);
    if (contentCrop(options.crop)) {
        const auto content = cachedMeasurement(prepared, prepared.content, [&] {
            return measurePreparedContent(document, document.pages.at(page), *paper, projection,
                                          callbacks);
        });
        canvas = contentCropCanvas(canvas, content->content, projection, document.analysis_scale,
                                   combined, content->geometry ? &*content->geometry : nullptr);
    } else {
        const auto measured = cachedMeasurement(prepared, prepared.physical_geometry, [&] {
            return measurePhysicalCrop(*paper, projection, callbacks);
        });
        const bool interior_tight =
            options.crop == "tight" && !paper->diagnostics.value("frame_filled", false);
        const char *enclosing = nullptr;
        std::shared_ptr<const InteriorCrop> interior;
        std::shared_ptr<const PreparedContentCrop> content;
        if (interior_tight) {
            try {
                content = cachedMeasurement(prepared, prepared.content, [&] {
                    return measurePreparedContent(document, document.pages.at(page), *paper,
                                                  projection, callbacks);
                });
            } catch (const PaperAreaNotFound &) {
            }
            interior = cachedMeasurement(prepared, prepared.classic_interior_crop, [&] {
                return measureInteriorCrop(*measured, callbacks,
                                           content && content->geometry ? &*content->geometry
                                                                        : nullptr);
            });
            const double area = interior->rectangle.area();
            if (!(area > 0.) || (interior->filled_area > 0 && area < .7 * interior->filled_area))
                enclosing = "the rectangle inside the paper would keep less than 70% of it";
            else if (interior->content_conflict)
                enclosing = "no rectangle inside the paper holds all of its marks";
        }
        if (interior_tight && !enclosing) {
            canvas = cropCanvas(canvas, *paper, projection, combined, measured.get(),
                                interior.get(), callbacks);
            if (content)
                canvas.crop["detection"]["protected_content"] = content->content.diagnostics;
        } else {
            canvas =
                classicCropCanvas(canvas, *paper, projection, combined, measured.get(), callbacks);
            if (enclosing)
                canvas.crop["enclosing_because"] = enclosing;
        }
    }
    if (paper->diagnostics.contains("light_print_scan") && !canvas.crop.is_null())
        canvas.crop["light_print_scan"] = true;
    if (croppedToPage(canvas)) {
        canvas.page_mask = *cachedMeasurement(prepared, prepared.page_mask, [&] {
            return outlinePageMask(analysisSize(document), paper->boundary);
        });
        canvas.crop["page_mask"] = "paper outline";
    }
    return canvas;
}
namespace {

void excludeBacking(const Document &document, const PageProjection &projection, Canvas &canvas) {
    if (document.pages.size() != 1 || projection.hasEdits() || projection.keystone() ||
        document.options.boundary || document.pages.front().staves.size() < 6 ||
        std::min(canvas.size.width, canvas.size.height) < 500 ||
        document.pages.front().model.diagnostics.value("mode", "") != "music")
        return;
    const auto &gray = grayPixels(document);
    const auto dx = (canvas.size.width - 1) / canvas.ppu,
               dy = (canvas.size.height - 1) / canvas.yppu;
    const double unit = std::min(dx, dy) / 760.;
    if (!(unit > 0.) || std::max(dx, dy) > 1600 * unit)
        return;
    std::array<int, 2> trims{};
    for (int side : {0, 2}) {
        const double extent = dx;
        const int n = cvFloor(dy / unit);
        auto value = [&](int i, int j) {
            double along = i * unit, normal = side < 2 ? j * unit : extent - j * unit;
            auto p = projection.forward(canvas.origin + cv::Point2d(normal, along));
            return p.x >= 0. && p.x <= gray.cols - 1 && p.y >= 0. && p.y <= gray.rows - 1
                       ? int(gray.at<uchar>(cvRound(p.y), cvRound(p.x)))
                       : -1;
        };
        int depth = 0, run = 0;
        for (int i = 0; i <= n; i += 3) {
            int j = 0;
            for (; j < 84; j += 2) {
                int g = value(i, j);
                if (g < 0 || g > 80)
                    break;
            }
            if (j >= 4 && j < 84 && value(i, j + 3) > 105) {
                if (++run >= 4)
                    depth = std::max(depth, j);
            } else
                run = 0;
        }
        if (!depth)
            continue;
        ++depth;
        double spare = extent;
        std::vector<cv::Point2d> staff_pts;
        for (const auto &staff : document.pages.front().staves)
            for (std::size_t i = 0; i < staff.x.size(); ++i)
                staff_pts.emplace_back(staff.x[i], staff.y[i][2]);
        for (const auto &fp : projection.inverse(staff_pts)) {
            const auto p = fp - canvas.origin;
            if (!finite(p))
                continue;
            const double d = p.x;
            spare = std::min(spare, side < 2 ? d : extent - d);
        }
        depth = std::min(depth, cvFloor(spare / unit) - 4);
        if (depth < 2)
            continue;
        bool binding = false;
        if (depth > 16) {
            int peak = 0, at = depth;
            for (int j = std::max(4, depth - 6);
                 j <= std::min(depth + 12, cvFloor(spare / unit) + 2); ++j) {
                int support = 0;
                for (int i = n / 8; i < 7 * n / 8; i += 4) {
                    const int a = value(i, j - 2), b = value(i, j + 2);
                    if (a >= 0 && b >= 0 && std::abs(a - b) > 9)
                        ++support;
                }
                if (support > peak) {
                    peak = support;
                    at = j;
                }
            }
            if (peak < n * .065)
                continue;
            depth = std::min(at + 2, cvFloor(spare / unit) - 3);
            binding = true;
        }
        const int cols_needed = depth + 3;
        const int rows_needed = std::max(0, n - 1);
        std::vector<cv::Point2d> grid_pts;
        grid_pts.reserve(static_cast<std::size_t>(rows_needed) * cols_needed);
        for (int i = 1; i < n; ++i) {
            const double along = i * unit;
            for (int j = 0; j < cols_needed; ++j) {
                const double normal = side < 2 ? j * unit : extent - j * unit;
                grid_pts.push_back(canvas.origin + cv::Point2d(normal, along));
            }
        }
        const auto mapped = projection.forward(grid_pts);
        const auto gridValue = [&](int i, int j) {
            const auto &p = mapped[static_cast<std::size_t>(i - 1) * cols_needed + j];
            return p.x >= 0. && p.x <= gray.cols - 1 && p.y >= 0. && p.y <= gray.rows - 1
                       ? int(gray.at<uchar>(cvRound(p.y), cvRound(p.x)))
                       : -1;
        };
        int marks = 0;
        for (int i = 4; i < n - 4 && marks < 4; ++i)
            for (int j = 0; j <= depth + 2; ++j) {
                const int g = gridValue(i, j);
                if (g < 0 || (g < 80 && (gridValue(i, 0) < 80 || gridValue(i, 2) < 80)))
                    continue;
                if (g + 34 < std::min(gridValue(i - 3, j), gridValue(i + 3, j)) &&
                    (!binding || j >= depth - 4)) {
                    ++marks;
                    break;
                }
            }
        if (marks >= 4)
            continue;
        trims[side / 2] = cvCeil(depth * unit * canvas.ppu);
    }
    if (trims[0] + trims[1] == 0)
        return;
    canvas.origin.x += trims[0] / canvas.ppu;
    canvas.size.width -= trims[0] + trims[1];
    canvas.crop["backing_inset"] = trims;
}

// A curved edge can leave the photograph between two valid corners.
Canvas withinPhotograph(const Document &document, const PageProjection &projection, Canvas canvas,
                        const PipelineCallbacks &callbacks) {
    const auto source = sourceSize(document);
    const double scale = document.analysis_scale;
    const double right = (source.width - 1.) * scale, bottom = (source.height - 1.) * scale;
    const auto original = canvas.size;
    for (;;) {
        checkCancelled(callbacks);
        const int w = canvas.size.width, h = canvas.size.height;
        std::array<int, 4> inset{};
        struct BorderSample {
            int x, y;
            cv::Point2d flat;
        };
        std::vector<BorderSample> border;
        std::vector<cv::Point2d> flat_pts;
        const std::size_t perim =
            static_cast<std::size_t>(2) * w + (h > 2 ? static_cast<std::size_t>(2) * (h - 2) : 0);
        border.reserve(perim);
        flat_pts.reserve(perim);
        const auto addBorder = [&](int x, int y) {
            const cv::Point2d p = canvas.origin + cv::Point2d(x / canvas.ppu, y / canvas.yppu);
            border.push_back({x, y, p});
            flat_pts.push_back(p);
        };
        for (int x = 0; x < w; ++x) {
            addBorder(x, 0);
            addBorder(x, h - 1);
        }
        for (int y = 1; y < h - 1; ++y) {
            addBorder(0, y);
            addBorder(w - 1, y);
        }
        const auto forward_pts = projection.forward(flat_pts);
        std::vector<std::size_t> miss_indices;
        std::vector<cv::Point2d> nearest_pts;
        for (std::size_t idx = 0; idx < forward_pts.size(); ++idx) {
            const auto &q = forward_pts[idx];
            if (!finite(q))
                throw PaperAreaNotFound("cannot auto-crop: invalid projection");
            const cv::Point2d nearest(std::clamp(q.x, 0., right), std::clamp(q.y, 0., bottom));
            if (std::abs(q.x - nearest.x) < 1e-6 && std::abs(q.y - nearest.y) < 1e-6)
                continue;
            miss_indices.push_back(idx);
            nearest_pts.push_back(nearest);
        }
        if (!nearest_pts.empty()) {
            const auto inv_pts = projection.inverse(nearest_pts);
            for (std::size_t k = 0; k < inv_pts.size(); ++k) {
                const auto &b = border[miss_indices[k]];
                const auto delta = inv_pts[k] - b.flat;
                if (!finite(delta))
                    throw PaperAreaNotFound("cannot auto-crop: invalid photograph edge");
                const double dx = delta.x * canvas.ppu, dy = delta.y * canvas.yppu;
                const int horizontal = dx > 0. ? b.x : w - 1 - b.x;
                const int vertical = dy > 0. ? b.y : h - 1 - b.y;
                if ((horizontal + 1.) * h * std::abs(dy) < (vertical + 1.) * w * std::abs(dx)) {
                    int &cut = inset[dx > 0. ? 0 : 2];
                    cut = std::max(cut, horizontal +
                                            std::max(1, cvCeil(std::min<double>(w, std::abs(dx)))));
                } else {
                    int &cut = inset[dy > 0. ? 1 : 3];
                    cut = std::max(cut, vertical +
                                            std::max(1, cvCeil(std::min<double>(h, std::abs(dy)))));
                }
            }
        }
        if (canvas.size == original && (inset[0] || inset[2]) && document.pages.size() == 1 &&
            document.pages.front().staves.size() >= 6 && !projection.hasEdits() &&
            !projection.keystone()) {
            double minX = w, maxX = 0., maxY = 0.;
            for (const auto &staff : document.pages.front().staves) {
                for (std::size_t k = 0; k < staff.x.size(); ++k) {
                    const auto point =
                        projection.inverse({staff.x[k], staff.y[k][2]}) - canvas.origin;
                    minX = std::min(minX, point.x * canvas.ppu);
                    maxX = std::max(maxX, point.x * canvas.ppu);
                    maxY = std::max(maxY, point.y * canvas.yppu);
                }
            }
            const bool crowded = (inset[0] > 0 && minX < inset[0] + .013 * w) ||
                                 (inset[2] > 0 && maxX > w - inset[2] - .013 * w);
            if (crowded && maxY > .7 * h && maxY < .94 * h) {
                const int last = std::max(cvCeil(maxY + .027 * h), cvCeil(.92 * h));
                const int x =
                    minX - inset[0] < w - inset[2] - maxX ? inset[0] + 1 : w - 2 - inset[2];
                const auto q = projection.forward(canvas.origin +
                                                  cv::Point2d(x / canvas.ppu, last / canvas.yppu));
                const auto end = projection.forward(
                    canvas.origin + cv::Point2d(x / canvas.ppu, (h - 1) / canvas.yppu));
                if (last + 1 < h && finite(q) && finite(end) &&
                    std::min(q.x, right - q.x) > std::min(end.x, right - end.x) + .004 * right) {
                    canvas.size.height = last + 1;
                    continue;
                }
            }
        }
        const cv::Size kept(w - inset[0] - inset[2], h - inset[1] - inset[3]);
        if (kept == canvas.size) {
            if (!canvas.crop.contains("backing_inset")) {
                excludeBacking(document, projection, canvas);
                if (canvas.size != kept)
                    continue;
            }
            break;
        }
        if (kept.empty())
            throw PaperAreaNotFound("cannot auto-crop: no interior photograph area");
        canvas.origin += cv::Point2d(inset[0] / canvas.ppu, inset[1] / canvas.yppu);
        canvas.size = kept;
    }
    if (canvas.size != original) {
        const auto last = canvas.origin + cv::Point2d((canvas.size.width - 1.) / canvas.ppu,
                                                      (canvas.size.height - 1.) / canvas.yppu);
        if (canvas.crop_footprint)
            canvas.crop_footprint = *canvas.crop_footprint & canvasFootprint(canvas);
        canvas.crop["bounds_flat"] = {point(canvas.origin), point(last)};
        canvas.crop["within_photograph"] = true;
        canvas.crop["no_op"] = false;
    }
    return canvas;
}
} // namespace

std::optional<Canvas> unrotatedPlan(const Document &document, std::size_t page,
                                    const RenderOptions &options,
                                    detail::PreparedRenderPage &prepared,
                                    const PipelineCallbacks &callbacks, bool asked) {
    using namespace detail;
    auto inputs = planInputs(options);
    inputs.height *= document.pages.at(page).model.height_scale;
    return cachedPlan(
        prepared, planKey(document, page, inputs), asked, [&]() -> std::optional<Canvas> {
            const auto combined = combinedOptions(document, inputs);
            const auto &fit = document.pages.at(page);
            auto canvas = uncroppedCanvas(document, page, combined, callbacks);
            checkCancelled(callbacks);
            if (fit.custom_crop_active && fit.custom_crop)
                return planCustomCrop(document, page, canvas, inputs, prepared, callbacks);
            if (fit.custom_crop_active || inputs.crop.empty())
                return canvas;
            try {
                checkCancelled(callbacks);
                if (inputs.layer_crops &&
                    (inputs.extra_crop_margin || inputs.crop_background != "photographed" ||
                     (inputs.content_handwriting && !contentCrop(inputs.crop))) &&
                    !boundedCanvas(document, prepared, callbacks)) {
                    auto measurement = options;
                    measurement.extra_crop_margin = 0;
                    measurement.crop_background = "photographed";
                    if (!contentCrop(inputs.crop))
                        measurement.content_handwriting = false;
                    auto crop =
                        unrotatedPlan(document, page, measurement, prepared, callbacks, false);
                    if (!crop)
                        return std::nullopt;
                    return expandedCropCanvas(std::move(*crop), inputs.extra_crop_margin);
                }
                auto cropped = inputs.layer_crops
                                   ? planLayerCrop(document, page, canvas, combined, inputs,
                                                   prepared, callbacks)
                                   : planClassicCrop(document, page, canvas, combined, inputs,
                                                     prepared, callbacks);
                if (boundedCanvas(document, prepared, callbacks))
                    cropped = croppedWithin(std::move(cropped), canvas);
                if (inputs.crop == "tight" && !inputs.extra_crop_margin)
                    cropped = passthroughGrid(document)
                                  ? croppedWithin(std::move(cropped), canvas)
                                  : withinPhotograph(document, *prepared.projection,
                                                     std::move(cropped), callbacks);
                return cropped;
            } catch (const PaperAreaNotFound &) {
                return std::nullopt;
            }
        });
}
} // namespace detail

PaperOutline detail::measureCropPaper(const Document &document, std::size_t page,
                                      const PipelineCallbacks &callbacks) {
    const auto analysis = analysisPixels(document);
    const auto &fit = document.pages.at(page);
    const bool check_bed = document.pages.size() == 1 && fit.staves.empty() && !fit.folds &&
                           !fit.seen_by_facing && !fit.custom_crop_active && !fit.keystone &&
                           std::none_of(fit.controls.begin(), fit.controls.end(),
                                        [](const auto &point) { return point.edited; });
    cv::Rect frame;
    const auto &model = fit.model.diagnostics;
    if (check_bed && !document.options.boundary)
        if (auto sheet = isolatedPrint(document, grayPixels(document)))
            return std::move(*sheet);
    if (check_bed && lightPrintOnBlack(grayPixels(document)) &&
        bilevelPixels(sourceImage(document).bgr)) {
        PaperOutline paper;
        paper.boundary = perimeter({0., 0., analysis.cols - 1., analysis.rows - 1.}, 128);
        paper.confidence = 1.;
        paper.uncertainty_px = 0.;
        paper.diagnostics = {{"frame_filled", true}, {"light_print_scan", true}};
        return paper;
    }
    if (check_bed && !document.options.boundary) {
        if (auto scanned = scannedArtwork(grayPixels(document)))
            return std::move(*scanned);
        if (auto sheet = scanBedSheet(analysis)) {
            protectMarginType(analysis, *sheet);
            return std::move(*sheet);
        }
        if (auto frame = framedPrint(grayPixels(document)))
            return std::move(*frame);
        if (auto artwork = colorArtwork(analysis))
            return std::move(*artwork);
        if (auto plate = printedPlate(grayPixels(document));
            plate && bilevelPixels(sourceImage(document).bgr))
            return std::move(*plate);
    }
    if (check_bed && fit.evidence && !document.options.boundary &&
        fit.evidence->reference_boundary == "paper edges") {
        if (model.value("complete_sheet", false)) {
            PaperOutline paper;
            const auto &edges = fit.evidence->physical_page_edges;
            for (const auto *side : {"top", "right", "bottom", "left"}) {
                const auto &points = edges.at(side);
                paper.boundary.insert(paper.boundary.end(), points.begin(), points.end());
            }
            paper.confidence = .9;
            paper.uncertainty_px = .003 * std::min(analysis.cols, analysis.rows);
            paper.diagnostics = {{"source", "four measured paper edges"}, {"complete_sheet", true}};
            protectMarginType(analysis, paper);
            return paper;
        }
        if (model.value("ink_polarity", "") == "light")
            if (auto sheet = darkSheet(grayPixels(document), fit.model, *fit.evidence))
                return std::move(*sheet);
        if (auto cover = labeledCover(analysis, grayPixels(document), fit.model))
            return std::move(*cover);
    }
    if (check_bed && model.contains("projecting_frame")) {
        const auto box = model.at("projecting_frame").get<std::array<int, 4>>();
        frame = {box[0], box[1], box[2], box[3]};
    }
    const auto finish = [&](PaperOutline paper) {
        auto clipped = clippedAtFolds(document, page, analysis, std::move(paper), callbacks);
        if (check_bed && clipped.diagnostics.contains("clipped_at_folds") &&
            !clipped.diagnostics.contains("platen_strip") && clipped.boundary.size() >= 3 &&
            outlineArea(clipped.boundary) < .17 * analysis.total())
            checkPlatenOutline(analysis, clipped, frame);
        return clipped;
    };
    PaperOutline outline;
    try {
        outline = detectedPaper(document, page, analysis, callbacks);
    } catch (const PaperAreaNotFound &) {
        if (!check_bed)
            throw;
        checkPlatenOutline(analysis, outline, frame);
        if (outline.boundary.empty())
            throw;
        return finish(std::move(outline));
    }
    if (check_bed) {
        checkPlatenOutline(analysis, outline, frame);
        if (fit.evidence && fit.evidence->reference_boundary == "paper edges")
            checkPairedFrame(analysis, fit.evidence->page_edges, outline);
        if (fit.evidence && fit.evidence->reference_boundary == "printed border" &&
            fit.evidence->page_edges.size() == 4 && outline.boundary.size() >= 3) {
            auto mask = outlinePageMask(analysis.size(), outline.boundary);
            const bool frame_included = includePrintedFrame(fit, mask);
            const bool text_included = !document.options.boundary &&
                                       includeFrameText(*fit.evidence, grayPixels(document), mask);
            if (frame_included || text_included) {
                if (text_included)
                    outline.diagnostics["exterior_print"] = true;
                const auto points = regionOutline(mask);
                outline.boundary.assign(points.begin(), points.end());
                outline.diagnostics["printed_frame"] = true;
            }
        }
    }
    return finish(std::move(outline));
}

Canvas planCanvas(const Document &document, std::size_t page, const RenderOptions &options,
                  const PipelineCallbacks &callbacks) {
    using namespace detail;
    checkCancelled(callbacks);
    validateRenderOptions(options);
    if (singlePixelTiff(document))
        return passthroughCanvas(document, combinedOptions(document, RenderOptions{}));
    const auto combined = combinedOptions(document, options);
    if (directPassthrough(document, options))
        return rotatedCanvas(passthroughCanvas(document, combined), options.quarter_turns);
    const auto prepared = preparedPage(*document.render_cache, document, page, callbacks);
    auto canvas = unrotatedPlan(document, page, options, *prepared, callbacks, true);
    if (!canvas) {
        auto uncropped = options;
        uncropped.crop.clear();
        uncropped.quarter_turns = 0;
        canvas = planCanvas(document, page, uncropped, callbacks);
        if (options.crop == "tight" && !options.extra_crop_margin && !passthroughGrid(document))
            *canvas =
                withinPhotograph(document, *prepared->projection, std::move(*canvas), callbacks);
        canvas->warnings.push_back(Message("No page area could be identified for auto-crop."));
        canvas->crop_failure_code = "NO_PAGE_AREA";
    }
    checkCancelled(callbacks);
    return rotatedCanvas(*canvas, options.quarter_turns);
}
cv::Size customCropSize(const Canvas &uncropped, const std::array<double, 4> &bounds,
                        const RenderOptions &options) {
    using namespace detail;
    Canvas canvas;
    canvas.ppu = uncropped.ppu;
    canvas.yppu = uncropped.yppu;
    return rotatedCanvas(customCropCanvas(canvas, bounds, options), options.quarter_turns).size;
}
Canvas pageCanvas(const Document &document, std::size_t page) {
    using namespace detail;
    return uncroppedCanvas(document, page, combinedOptions(document, RenderOptions{}), {});
}

namespace {
void reportWarnings(const Canvas &canvas, const PipelineCallbacks &callbacks) {
    for (const auto &message : canvas.warnings)
        if (callbacks.warning)
            callbacks.warning(message);
}
cv::Mat passthroughRegion(const Document &document, const RenderOptions &options, cv::Size full,
                          cv::Rect region, cv::Size size, const PipelineCallbacks &callbacks) {
    using namespace detail;
    const auto image = sourceImage(document);
    const auto pixels =
        rotatedPixels(image.bgr, singlePixelTiff(document) ? 0 : options.quarter_turns);
    return resizedRegion(pixels, full, region, size, callbacks, keptPyramid(image, pixels));
}
cv::Mat takeAlpha(cv::Mat &pixels) {
    cv::Mat alpha;
    if (pixels.channels() == 4) {
        cv::extractChannel(pixels, alpha, 3);
        cv::cvtColor(pixels, pixels, cv::COLOR_BGRA2BGR);
    }
    return alpha;
}
} // namespace

Preview renderPreview(const Document &document, std::size_t page, const RenderOptions &options,
                      cv::Size maximum, const PipelineCallbacks &callbacks) {
    using namespace detail;
    if (maximum.width < 1 || maximum.height < 1)
        throw std::invalid_argument("preview size must be positive");
    checkCancelled(callbacks);
    const auto &fit = document.pages.at(page);
    auto canvas = planCanvas(document, page, options, callbacks);
    const auto prepared = preparedProjection(document, page);
    const auto &projection = *prepared;
    reportWarnings(canvas, callbacks);
    cv::Mat pixels;
    cv::Size output_size = canvas.size;
    if (directPassthrough(document, options)) {
        const auto planned = canvas;
        canvas = reducedCanvas(planned, maximum.width, maximum.height);
        pixels = passthroughRegion(document, options, planned.size, {{0, 0}, planned.size},
                                   canvas.size, callbacks);
    } else if (options.diagnostic && canvas.crop.is_null()) {
        auto annotated = overlay(grayPixels(document), fit.staves, projection, fit.evidence);
        canvas.size = scaledSize(combinedOptions(document, options), sourceSize(document));
        canvas = rotatedCanvas(canvas, options.quarter_turns);
        output_size = canvas.size;
        annotated = rotatedPixels(annotated, options.quarter_turns);
        canvas = reducedCanvas(canvas, maximum.width, maximum.height);
        cv::resize(annotated, pixels, canvas.size, 0, 0, cv::INTER_AREA);
    } else {
        const auto planned = canvas;
        canvas = reducedCanvas(canvas, maximum.width, maximum.height);
        if (options.diagnostic) {
            auto annotated = overlay(grayPixels(document), fit.staves, projection, fit.evidence);
            pixels = render(annotated, projection, 1., canvas, callbacks, nullptr, options.gpu);
        } else {
            const auto backdrop =
                cropBackdrop(document, projection, planned, canvas, options, page);
            const auto image = sourceImage(document);
            pixels = render(image.bgr, projection, document.analysis_scale, canvas, callbacks,
                            backdrop ? &*backdrop : nullptr, options.gpu, image.pyramid.get());
        }
    }
    checkCancelled(callbacks);
    auto warnings = canvas.warnings;
    auto alpha = takeAlpha(pixels);
    return {std::move(pixels), std::move(alpha), std::move(canvas), std::move(warnings),
            output_size};
}
Preview renderRegion(const Document &document, std::size_t page, const RenderOptions &options,
                     cv::Rect region, double density, const PipelineCallbacks &callbacks) {
    using namespace detail;
    if (!(density > 0. && density <= 1.))
        throw std::invalid_argument("region density must be above 0 and at most 1");
    if (options.diagnostic)
        throw std::invalid_argument("diagnostic renders have no regions");
    checkCancelled(callbacks);
    const auto canvas = planCanvas(document, page, options, callbacks);
    reportWarnings(canvas, callbacks);
    region &= cv::Rect({0, 0}, canvas.size);
    if (region.empty())
        throw std::invalid_argument("the region lies outside the output");
    auto part = regionCanvas(canvas, region, density);
    cv::Mat pixels;
    if (directPassthrough(document, options)) {
        pixels = passthroughRegion(document, options, canvas.size, region, part.size, callbacks);
    } else {
        const auto projection = preparedProjection(document, page);
        const auto backdrop = cropBackdrop(document, *projection, canvas, part, options, page);
        const auto image = sourceImage(document);
        pixels = render(image.bgr, *projection, document.analysis_scale, part, callbacks,
                        backdrop ? &*backdrop : nullptr, options.gpu, image.pyramid.get());
    }
    checkCancelled(callbacks);
    auto alpha = takeAlpha(pixels);
    return {std::move(pixels), std::move(alpha), part, canvas.warnings, canvas.size};
}
PageRender renderPage(const Document &document, std::size_t page, const RenderOptions &options,
                      const PipelineCallbacks &callbacks) {
    using namespace detail;
    if (options.diagnostic)
        throw std::invalid_argument("diagnostic renders are not pages");
    checkCancelled(callbacks);
    PageRender result;
    result.canvas = planCanvas(document, page, options, callbacks);
    const auto &canvas = result.canvas;
    reportWarnings(canvas, callbacks);
    const auto image = sourceImage(document);
    if (directPassthrough(document, options)) {
        result.bgr = passthroughRegion(document, options, canvas.size, {{0, 0}, canvas.size},
                                       canvas.size, callbacks);
        result.report = passthroughReport(image, combinedOptions(document, options),
                                          document.assessment, canvas.size);
    } else {
        const auto &fit = document.pages.at(page);
        auto projection = *preparedProjection(document, page);
        if (!canvas.crop.is_null())
            projection.diagnostics["paper_crop"] = canvas.crop;
        if (!projection.diagnostics.contains("content_assessment"))
            projection.diagnostics["content_assessment"] = document.assessment;
        const auto &requested = document.options;
        projection.diagnostics["requested_modes"] = {
            {"pages", requested.page_count ? json(*requested.page_count) : json(nullptr)},
            {"music", requested.music ? json(*requested.music) : json(nullptr)},
            {"crinkled", requested.crinkled ? json(*requested.crinkled) : json(nullptr)},
            {"correction", correctionName(requested.correction)}};
        projection.diagnostics["output_kind"] = "dewarped";
        const auto backdrop = cropBackdrop(document, projection, canvas, canvas, options, page);
        if (backdrop)
            projection.diagnostics["crop_background"] = backdrop->report;
        result.bgr = render(image.bgr, projection, document.analysis_scale, canvas, callbacks,
                            backdrop ? &*backdrop : nullptr, options.gpu, image.pyramid.get());
        result.report =
            pageReport(fit.staves, projection, canvas, fit.evidence, document.analysis_scale);
    }
    checkCancelled(callbacks);
    result.alpha = takeAlpha(result.bgr);
    result.metadata =
        exportMetadata(image.metadata, canvasMagnification(canvas), options.quarter_turns);
    return result;
}
nlohmann::json staffObservations(const Document &document, std::size_t page) {
    const auto &staves = document.pages.at(page).staves;
    if (staves.empty())
        return nullptr;
    return detail::staffObservations(staves, sourceSize(document), document.analysis_scale);
}
std::filesystem::path tiffOutputPath(const std::filesystem::path &output) {
    if (detail::tiffSuffixLength(output))
        return output;
    auto path = output;
    return path.replace_extension(".tif");
}
std::filesystem::path defaultOutputPath(const std::filesystem::path &input) {
    auto filename = input.stem();
    filename += ".dewarped.tif";
    return input.parent_path() / filename;
}

namespace {
std::vector<ExportedPage> exportPassthrough(const Document &document, const RenderOptions &options,
                                            const detail::Options &export_options,
                                            const std::filesystem::path &output,
                                            const PipelineCallbacks &callbacks) {
    using namespace detail;
    const auto report_path =
        passthrough(sourceImage(document), export_options, document.assessment, callbacks);
    if (singlePixelTiff(document)) {
        writeOutputFile(
            output, [&](const auto &temporary) { fs::copy_file(document.source_path, temporary); },
            true, {document.source_path});
        if (!report_path.empty()) {
            auto report = json::parse(std::ifstream(report_path));
            report["original_file_preserved"] = true;
            writeFileWhole(report_path, report.dump(2) + "\n");
        }
    }
    const auto reason =
        document.assessment.is_object() ? document.assessment.value("reason", json()) : json();
    return {{output,
             "single",
             planCanvas(document, 0, options).size,
             reason.is_string() ? reason.get<std::string>() : std::string(),
             {}}};
}

struct RenderedPage {
    cv::Mat preview;
    cv::Mat detail_preview;
    cv::Size size;
    nlohmann::json background;
};

RenderedPage writePageImage(const Document &document, const PageResult &fit,
                            const detail::PageProjection &projection, const Canvas &canvas,
                            const detail::Options &page_options, const std::filesystem::path &path,
                            const PipelineCallbacks &callbacks, std::size_t page, bool staged) {
    using namespace detail;
    const auto image = sourceImage(document);
    const auto gray = grayPixels(document);
    const double scale = document.analysis_scale;
    const auto metadata =
        exportMetadata(image.metadata, canvasMagnification(canvas), page_options.quarter_turns);
    const auto writeRows = [&](CanvasRows &rows, int channels) {
        const auto write = staged ? writeTiffRowsUnpublished : writeTiffRows;
        write(
            path, canvas.size, metadata,
            [&](int row, int count) {
                checkCancelled(callbacks);
                return rows.rows(row, count);
            },
            channels);
    };
    RenderedPage rendered;
    rendered.size = canvas.size;
    if (page_options.diagnostic) {
        auto annotated = overlay(gray, fit.staves, projection, fit.evidence);
        if (canvas.crop.is_null()) {
            const auto [pixels, size] =
                writeUnwarped(annotated, image, page_options, path, callbacks, staged);
            rendered.size = size;
            rendered.preview = resizedPreview(pixels, size);
        } else {
            CanvasRows rows(annotated, projection, 1, canvas, nullptr, page_options.gpu, callbacks);
            writeRows(rows, 3);
            rendered.preview = render(annotated, projection, 1, reducedCanvas(canvas, 1400, 1700),
                                      callbacks, nullptr, page_options.gpu);
        }
    } else {
        const auto backdrop =
            cropBackdrop(document, projection, canvas, canvas, page_options, page);
        if (backdrop)
            rendered.background = backdrop->report;
        CanvasRows rows(image.bgr, projection, scale, canvas, backdrop ? &*backdrop : nullptr,
                        page_options.gpu, callbacks, image.pyramid.get());
        writeRows(rows, backdrop && backdrop->transparent ? 4 : 3);
        if (!page_options.diagnostics.empty()) {
            rendered.preview =
                render(image.bgr, projection, scale, reducedCanvas(canvas, 1400, 1700), callbacks,
                       nullptr, page_options.gpu, image.pyramid.get());
            rendered.detail_preview =
                render(image.bgr, projection, scale, detailCanvas(canvas, projection, gray.size()),
                       callbacks, nullptr, page_options.gpu, image.pyramid.get());
        }
    }
    return rendered;
}

Message renderingProgress(int side, bool cropped) {
    if (!cropped)
        return side == 0   ? Message("Rendering single page over the complete photograph…")
               : side == 1 ? Message("Rendering left page over the complete photograph…")
                           : Message("Rendering right page over the complete photograph…");
    return side == 0   ? Message("Rendering single page with physical-paper cropping…")
           : side == 1 ? Message("Rendering left page with physical-paper cropping…")
                       : Message("Rendering right page with physical-paper cropping…");
}

} // namespace

namespace detail {
std::vector<ExportedPage>
exportPages(const Document &document, const std::filesystem::path &requested_output,
            const std::vector<RenderOptions> &render_options,
            const std::vector<AnalysisOptions> &analysis_options,
            const std::filesystem::path &diagnostics, const PipelineCallbacks &callbacks,
            const std::vector<bool> &enabled, bool staged, const std::filesystem::path &published) {
    using namespace detail;
    checkCancelled(callbacks);
    const auto output = tiffOutputPath(requested_output);
    if (document.pages.empty() || render_options.size() != document.pages.size() ||
        analysis_options.size() != document.pages.size() ||
        (!enabled.empty() && enabled.size() != document.pages.size()))
        throw std::invalid_argument("page settings do not match the document");
    std::vector<std::size_t> enabled_pages;
    for (std::size_t page = 0; page < document.pages.size(); ++page)
        if (enabled.empty() || enabled[page])
            enabled_pages.push_back(page);
    if (enabled_pages.empty())
        return {};
    for (const auto page : enabled_pages)
        validateRenderOptions(render_options[page]);
    const auto &options = render_options.front();
    const auto export_options = combinedOptions(
        document, singlePixelTiff(document) ? RenderOptions{} : options, output, diagnostics);
    if (sameFile(output, document.source_path))
        throw Error("input and output must be different files");
    checkCancelled(callbacks);
    if (directPassthrough(document, options))
        return exportPassthrough(document, options, export_options, output, callbacks);
    const auto &fits = document.pages;
    const bool dual = fits.size() == 2;
    const auto reported = [&](const fs::path &path) {
        return (published.empty() ? path : published / path.filename()).u8string();
    };
    std::vector<std::optional<Canvas>> plans(enabled_pages.size());
    std::vector<std::exception_ptr> plan_failures(enabled_pages.size());
    {
        std::mutex callback_mutex;
        const auto shared = serializedCallbacks(callbacks, callback_mutex);
        parallelTasks(static_cast<int>(enabled_pages.size()), [&](int k) {
            const auto index = static_cast<std::size_t>(k);
            const auto i = enabled_pages[index];
            try {
                plans[index] = planCanvas(document, i, render_options[i], shared);
            } catch (...) {
                plan_failures[index] = std::current_exception();
            }
        });
    }
    std::vector<fs::path> outputs;
    std::vector<Canvas> canvases;
    std::vector<PageProjection> projections;
    for (std::size_t k = 0; k < enabled_pages.size(); ++k) {
        const auto i = enabled_pages[k];
        const auto path = detail::pageOutputPath(export_options.output, dual, i);
        if (sameFile(path, export_options.input))
            throw Error("input and output must be different files");
        outputs.push_back(path);
        if (plan_failures[k])
            std::rethrow_exception(plan_failures[k]);
        canvases.push_back(std::move(*plans[k]));
        reportWarnings(canvases.back(), callbacks);
        projections.push_back(*preparedProjection(document, i));
        if (!canvases.back().crop.is_null())
            projections.back().diagnostics["paper_crop"] = canvases.back().crop;
    }
    for (const auto &canvas : canvases)
        if (canvas.size.width > maximum_export_side || canvas.size.height > maximum_export_side)
            throw ExportTooLarge();
    json pages = json::array();
    std::vector<ExportedPage> result;
    for (std::size_t output_index = 0; output_index < enabled_pages.size(); ++output_index) {
        const auto i = enabled_pages[output_index];
        const auto &fit = fits[i];
        auto page_options = combinedOptions(document, render_options[i], output, diagnostics);
        static_cast<AnalysisOptions &>(page_options) = analysis_options[i];
        auto &projection = projections[output_index];
        const auto &canvas = canvases[output_index];
        const char *side = dual ? (i ? "right" : "left") : "single";
        if (!projection.diagnostics.contains("content_assessment"))
            projection.diagnostics["content_assessment"] = document.assessment;
        projection.diagnostics["requested_modes"] = {
            {"pages", page_options.page_count ? json(*page_options.page_count) : json(nullptr)},
            {"music", page_options.music ? json(*page_options.music) : json(nullptr)},
            {"crinkled", page_options.crinkled ? json(*page_options.crinkled) : json(nullptr)},
            {"correction", correctionName(page_options.correction)}};
        const bool cropped = !canvas.crop.is_null();
        projection.diagnostics["output_kind"] =
            page_options.diagnostic ? (cropped ? "annotated_dewarped" : "annotated_source")
                                    : "dewarped";
        progress(callbacks, renderingProgress(dual ? (i ? 2 : 1) : 0, cropped));
        const auto rendered = writePageImage(document, fit, projection, canvas, page_options,
                                             outputs[output_index], callbacks, i, staged);
        if (!rendered.background.is_null())
            projection.diagnostics["crop_background"] = rendered.background;
        if (!page_options.diagnostics.empty()) {
            const auto folder =
                dual ? page_options.diagnostics / (i ? "b" : "a") : page_options.diagnostics;
            const auto report_path = saveDiagnostics(
                folder, document.source_path, grayPixels(document), fit.staves, projection, canvas,
                rendered.preview, fit.evidence, sourceSize(document), document.analysis_scale,
                page_options.diagnostic, rendered.detail_preview);
            if (page_options.diagnostic) {
                auto report = json::parse(std::ifstream(report_path));
                report["diagnostic_image"]["size"] = {rendered.size.width, rendered.size.height};
                if (cropped)
                    report["diagnostic_image"]["coordinate_space"] = "cropped dewarped page";
                writeFileWhole(report_path, report.dump(2) + "\n");
            }
        }
        pages.push_back({{"side", side},
                         {"diagnostics", dual ? (i ? "b" : "a") : "."},
                         {"output", reported(outputs[output_index])}});
        result.push_back({outputs[output_index], side, rendered.size, {}, canvas.warnings});
    }
    if (dual && !export_options.diagnostics.empty()) {
        json paths = json::array();
        for (const auto &path : outputs)
            paths.push_back(reported(path));
        const json report = {{"page_count", 2},
                             {"mode", "two-page"},
                             {"outputs", paths},
                             {"pages", pages},
                             {"each_output_preserves_entire_source",
                              std::all_of(canvases.begin(), canvases.end(), [](const auto &canvas) {
                                  return canvas.crop.is_null();
                              })}};
        writeDiagnosticText(export_options.diagnostics, document.source_path, "report.json",
                            report.dump(2) + "\n");
    }
    return result;
}
} // namespace detail

std::vector<ExportedPage> exportDocument(const Document &document,
                                         const std::filesystem::path &output,
                                         const RenderOptions &options,
                                         const std::filesystem::path &diagnostics,
                                         const PipelineCallbacks &callbacks) {
    return exportPages(document, output, std::vector<RenderOptions>(document.pages.size(), options),
                       std::vector<AnalysisOptions>(document.pages.size(), document.options),
                       diagnostics, callbacks);
}
} // namespace dewarper
