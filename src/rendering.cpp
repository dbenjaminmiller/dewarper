#include "statistics.hpp"
#include "pipeline_internal.hpp"
#include "dewarper/image_io.hpp"
#include "gpu_render.hpp"
#include "paper_synthesis.hpp"
#include "parallel.hpp"
#include "interior_crop.hpp"
#include "page_visibility.hpp"
#include "source_pyramid.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <atomic>
#include <cmath>
#include <numeric>
#include <limits>
#include <stdexcept>

namespace dewarper {
namespace {
const char *const kCropCutsContent =
    N_("A background-free page crop would cut into detected content. Review the crop.");
const char *const kSamplingLosesContent = N_("Output sampling cannot preserve all detected "
                                             "content in this background-free crop. Review the "
                                             "crop.");
} // namespace

bool isCropReviewWarning(std::string_view english) {
    return english == kCropCutsContent || english == kSamplingLosesContent;
}

namespace detail {
namespace {
std::vector<double> linspace(double first, double last, int count) {
    std::vector<double> values(count);
    for (int i = 0; i < count; ++i)
        values[i] = first + (last - first) * i / (count - 1);
    return values;
}

double maximumStretch(cv::Point2d dx, cv::Point2d dy) {
    double xx = dx.dot(dx), yy = dy.dot(dy), xy = dx.dot(dy);
    return std::sqrt(.5 * (xx + yy + std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)));
}

std::pair<cv::Point2d, cv::Point2d> jacobian(const PageProjection &model, double x, double y) {
    const double step = 1e-5;
    return {(model.forward(cv::Point2d(x + step, y)) - model.forward(cv::Point2d(x - step, y))) /
                (2 * step),
            (model.forward(cv::Point2d(x, y + step)) - model.forward(cv::Point2d(x, y - step))) /
                (2 * step)};
}

constexpr double kCanvasPixels = 16., kCanvasSide = 8.;

cv::Size2d canvasSides(cv::Point2d low, cv::Point2d high, double ppu) {
    return {std::ceil((high.x - low.x) * ppu + 4) + 1, std::ceil((high.y - low.y) * ppu + 4) + 1};
}

double photographedStretch(const PageProjection &model, const cv::Rect2d &region, cv::Size2d size,
                           double sampling_guard, const PipelineCallbacks &callbacks) {
    double largest = 0.;
    for (double y : linspace(region.y, region.y + region.height, 129)) {
        checkCancelled(callbacks);
        for (double x : linspace(region.x, region.x + region.width, 129)) {
            const auto at = model.forward(cv::Point2d(x, y));
            if (!finite(at) || at.x < 0 || at.y < 0 || at.x > size.width - 1 ||
                at.y > size.height - 1)
                continue;
            const auto [dx, dy] = jacobian(model, x, y);
            if (finite(dx) && finite(dy))
                largest = std::max(largest, sampling_guard * maximumStretch(dx, dy));
        }
    }
    return largest;
}

void boundGeometry(CanvasGeometry &geometry, const PageProjection &model, cv::Size source,
                   double scale, double sampling_guard, const PipelineCallbacks &callbacks) {
    const double most_pixels = kCanvasPixels * double(source.width) * source.height,
                 longest_side = kCanvasSide * std::max(source.width, source.height);
    const auto fits = [&](cv::Point2d low, cv::Point2d high, double ppu) {
        const auto sides = canvasSides(low, high, ppu);
        return sides.width * sides.height <= most_pixels &&
               std::max(sides.width, sides.height) <= longest_side;
    };
    if (fits(geometry.low, geometry.high, geometry.conservative))
        return;
    const auto whole = canvasSides(geometry.low, geometry.high, geometry.conservative);
    if (!(whole.width <= 2147483646. && whole.height <= 2147483646.))
        throw ExportTooLarge();
    geometry.bounded = true;
    const cv::Rect2d extent(geometry.low, geometry.high);
    const auto &bounds = model.music_bounds;
    cv::Rect2d core =
        cv::Rect2d(cv::Point2d(bounds[0], bounds[1]), cv::Point2d(bounds[2], bounds[3])) & extent;
    if (core.empty()) {
        const cv::Point2d centre((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2);
        core = cv::Rect2d(std::clamp(centre.x, extent.x, extent.br().x),
                          std::clamp(centre.y, extent.y, extent.br().y), 0., 0.);
    }
    const cv::Size2d photograph((source.width - 1) * scale + 1, (source.height - 1) * scale + 1);
    double stretch = core.area() > 0.
                         ? photographedStretch(model, core, photograph, sampling_guard, callbacks)
                         : 0.;
    if (!(stretch > 0.))
        stretch = photographedStretch(model, extent, photograph, sampling_guard, callbacks);
    double ppu = geometry.conservative;
    if (stretch > 0. && std::isfinite(stretch))
        ppu = std::min(ppu, stretch / scale);
    const auto around = [&](double margin) {
        const cv::Point2d low(std::max(extent.x, core.x - margin),
                              std::max(extent.y, core.y - margin)),
            high(std::min(extent.br().x, core.br().x + margin),
                 std::min(extent.br().y, core.br().y + margin));
        return std::make_pair(low, high);
    };
    if (fits(extent.tl(), extent.br(), ppu)) {
        geometry.conservative = ppu;
        return;
    }
    auto [low, high] = around(0.);
    if (fits(low, high, ppu)) {
        double fitting = 0.,
               beyond = std::max({core.x - extent.x, core.y - extent.y, extent.br().x - core.br().x,
                                  extent.br().y - core.br().y});
        for (int step = 0; step < 64; ++step) {
            const double middle = (fitting + beyond) / 2;
            const auto [from, to] = around(middle);
            (fits(from, to, ppu) ? fitting : beyond) = middle;
        }
        std::tie(low, high) = around(fitting);
    } else {
        double fitting = 0., beyond = ppu;
        for (int step = 0; step < 64; ++step) {
            const double middle = (fitting + beyond) / 2;
            (fits(low, high, middle) ? fitting : beyond) = middle;
        }
        ppu = fitting;
    }
    geometry.low = low;
    geometry.high = high;
    geometry.conservative = ppu;
}
} // namespace

json point(cv::Point2d value) { return json::array({value.x, value.y}); }
json points(const std::vector<cv::Point2d> &values) {
    json array = json::array();
    for (auto value : values)
        array.push_back(point(value));
    return array;
}
bool finite(cv::Point2d value) { return std::isfinite(value.x) && std::isfinite(value.y); }

MusicSampling musicSampling(const PageProjection &model, const PipelineCallbacks &callbacks) {
    double conservative = std::max(model.pixel_scale, model.sampling_floor),
           least_music_stretch = 1e100;
    const double sampling_guard = model.diagnostics.value("geometry", "") == "identity" ? 1. : 1.01;
    auto bounds = model.music_bounds;
    for (double y : linspace(bounds[1], bounds[3], 129)) {
        checkCancelled(callbacks);
        for (double x : linspace(bounds[0], bounds[2], 129)) {
            const auto [dx, dy] = jacobian(model, x, y);
            if (!finite(dx) || !finite(dy))
                throw Error("nonfinite music sampling scale");
            conservative = std::max(conservative, sampling_guard * maximumStretch(dx, dy));
            least_music_stretch = std::min(least_music_stretch, minimumStretch(dx, dy));
        }
    }
    return {conservative, least_music_stretch, sampling_guard};
}

CanvasGeometry measureCanvasGeometry(const PageProjection &model, cv::Size source, double scale,
                                     const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    switch (coverage(model, scaledAnalysisSize(source, scale))) {
    case Coverage::partial:
        throw Error("fitted surface cannot cover the complete photograph without folding");
    case Coverage::folded:
        throw Error("fitted surface would fold the photograph over itself");
    case Coverage::whole:
        break;
    }
    double width = (source.width - 1) * scale + 1, height = (source.height - 1) * scale + 1;
    constexpr int grid_size = 41;
    std::vector<cv::Point2d> samples;
    for (double x : linspace(0, width - 1, std::max(2, static_cast<int>(width / 2) + 1))) {
        samples.emplace_back(x, 0);
        samples.emplace_back(x, height - 1);
    }
    for (double y : linspace(0, height - 1, std::max(2, static_cast<int>(height / 2) + 1))) {
        samples.emplace_back(0, y);
        samples.emplace_back(width - 1, y);
    }
    for (double y : linspace(0, height - 1, grid_size))
        for (double x : linspace(0, width - 1, grid_size))
            samples.emplace_back(x, y);
    auto flat = model.inverse(samples);
    checkCancelled(callbacks);
    const auto sampling = musicSampling(model, callbacks);
    double conservative = sampling.conservative;
    const auto stretches = minimumStretches(model, flat);
    cv::Point2d low(1e100, 1e100), high(-1e100, -1e100);
    bool trimmed = false;
    for (bool every : {false, true}) {
        for (size_t i = 0; i < flat.size(); ++i) {
            if (!every && stretches[i] * kEdgeOnSpread < sampling.least_stretch) {
                trimmed = true;
                continue;
            }
            low.x = std::min(low.x, flat[i].x);
            low.y = std::min(low.y, flat[i].y);
            high.x = std::max(high.x, flat[i].x);
            high.y = std::max(high.y, flat[i].y);
        }
        if (low.x <= high.x)
            break;
    }
    conservative /= scale;
    CanvasGeometry geometry{low, high, conservative, trimmed};
    boundGeometry(geometry, model, source, scale, sampling.guard, callbacks);
    return geometry;
}
Canvas canvasForImage(const PageProjection &model, cv::Size source, double scale,
                      const Options &options) {
    return canvasForGeometry(measureCanvasGeometry(model, source, scale), options);
}
Canvas canvasForGeometry(const CanvasGeometry &geometry, const Options &options) {
    const auto low = geometry.low, high = geometry.high;
    const double conservative = geometry.conservative;
    double ppu = options.width ? (*options.width - 5) / (high.x - low.x) : conservative;
    if (!(ppu > 0))
        throw Error("invalid output pixel scale");
    double width = std::ceil((high.x - low.x) * ppu + 4) + 1,
           height = std::ceil((high.y - low.y) * ppu + 4) + 1;
    if (options.width)
        width = *options.width;
    cv::Point2d origin = low - cv::Point2d(2 / ppu, 2 / ppu);
    width = std::ceil(width * options.scale);
    height = std::nearbyint(std::ceil(height * options.scale) * options.height);
    if (!std::isfinite(width) || !std::isfinite(height) || width > 2147483646 ||
        height > 2147483646)
        throw ExportTooLarge();
    Canvas canvas;
    canvas.origin = origin;
    canvas.minimum = low;
    canvas.maximum = high;
    canvas.ppu = ppu * options.scale;
    canvas.yppu = ppu * options.scale * options.height;
    canvas.height_ratio = options.height;
    canvas.output_scale = options.scale;
    canvas.conservative_ppu = conservative;
    canvas.explicit_width = bool(options.width);
    canvas.size = {static_cast<int>(width), std::max(1, static_cast<int>(height))};
    return canvas;
}

PhysicalCropGeometry measurePhysicalCrop(const PaperOutline &paper, const PageProjection &model,
                                         const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    if (paper.boundary.size() < 4)
        throw PaperAreaNotFound("cannot auto-crop: physical paper boundary is incomplete");
    constexpr std::size_t maximum_samples = 1024 * 1024, batch_size = 1024;
    if (paper.boundary.size() > maximum_samples)
        throw PaperAreaNotFound(
            "cannot auto-crop: physical outline exceeds crop preparation complexity");
    if (!std::isfinite(paper.uncertainty_px) || paper.uncertainty_px < 0)
        throw PaperAreaNotFound("cannot auto-crop: invalid physical-edge uncertainty");
    const auto edgeSamples = [&](std::size_t i) {
        const auto start = paper.boundary[i], end = paper.boundary[(i + 1) % paper.boundary.size()];
        if (!finite(start) || !finite(end))
            throw PaperAreaNotFound("cannot auto-crop: nonfinite physical paper boundary");
        const double samples = std::max(1., std::ceil(cv::norm(end - start) / 2.));
        if (!std::isfinite(samples) || samples > maximum_samples)
            throw PaperAreaNotFound(
                "cannot auto-crop: physical outline exceeds crop preparation complexity");
        return static_cast<std::size_t>(samples);
    };
    std::size_t total = 0;
    for (std::size_t i = 0; i < paper.boundary.size(); ++i) {
        if (i % 1024 == 0)
            checkCancelled(callbacks);
        const auto samples = edgeSamples(i);
        if (samples > maximum_samples - total)
            throw PaperAreaNotFound(
                "cannot auto-crop: physical outline exceeds crop preparation complexity");
        total += samples;
    }
    std::vector<cv::Point2d> flat, dense;
    flat.reserve(total);
    dense.reserve(std::min(total, batch_size));
    cv::Point2d low(1e100, 1e100), high(-1e100, -1e100);
    double uncertainty = 0;
    const auto projectBatch = [&] {
        if (dense.empty())
            return;
        checkCancelled(callbacks);
        const auto projected = model.inverse(dense);
        checkCancelled(callbacks);
        for (std::size_t i = 0; i < projected.size(); ++i) {
            if (i % 64 == 0)
                checkCancelled(callbacks);
            const auto flat_point = projected[i];
            if (!finite(flat_point))
                throw PaperAreaNotFound(
                    "cannot auto-crop: physical edge is outside the usable surface");
            low.x = std::min(low.x, flat_point.x);
            low.y = std::min(low.y, flat_point.y);
            high.x = std::max(high.x, flat_point.x);
            high.y = std::max(high.y, flat_point.y);
            if ((flat.size() + i) % 8 == 0) {
                auto dx = model.inverse(dense[i] + cv::Point2d(1, 0)) - flat_point;
                auto dy = model.inverse(dense[i] + cv::Point2d(0, 1)) - flat_point;
                if (!finite(dx) || !finite(dy))
                    throw PaperAreaNotFound("cannot auto-crop: unstable physical-edge uncertainty");
                uncertainty = std::max(uncertainty, maximumStretch(dx, dy) * paper.uncertainty_px);
            }
        }
        flat.insert(flat.end(), projected.begin(), projected.end());
        dense.clear();
    };
    for (std::size_t i = 0; i < paper.boundary.size(); ++i) {
        auto start = paper.boundary[i], end = paper.boundary[(i + 1) % paper.boundary.size()];
        const int steps = static_cast<int>(edgeSamples(i));
        for (int step = 0; step < steps; ++step) {
            dense.push_back(start + (end - start) * (double(step) / steps));
            if (dense.size() == batch_size)
                projectBatch();
        }
    }
    projectBatch();
    checkCancelled(callbacks);
    return {std::move(flat), low, high, uncertainty};
}
bool cutsMarks(const cv::Rect2d &rectangle, const std::vector<cv::Point2d> &samples,
               double tolerance) {
    for (const auto &sample : samples)
        if (sample.x < rectangle.x - tolerance || sample.y < rectangle.y - tolerance ||
            sample.x > rectangle.br().x + tolerance || sample.y > rectangle.br().y + tolerance)
            return true;
    return false;
}
double reachBeyond(const std::vector<cv::Point2d> &outline, const cv::Rect2d &rectangle) {
    std::vector<cv::Point2f> polygon;
    for (const auto &point : outline)
        polygon.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
    constexpr int samples = 256;
    double reach = 0.;
    for (int i = 0; i <= samples; ++i) {
        const double x = rectangle.x + rectangle.width * i / samples,
                     y = rectangle.y + rectangle.height * i / samples;
        for (const cv::Point2d &point :
             {cv::Point2d(x, rectangle.y), cv::Point2d(x, rectangle.br().y),
              cv::Point2d(rectangle.x, y), cv::Point2d(rectangle.br().x, y)})
            reach = std::max(reach, -cv::pointPolygonTest(polygon,
                                                          cv::Point2f(static_cast<float>(point.x),
                                                                      static_cast<float>(point.y)),
                                                          true));
    }
    return reach;
}
InteriorCrop measureInteriorCrop(const PhysicalCropGeometry &geometry,
                                 const PipelineCallbacks &callbacks,
                                 const ContentCropGeometry *protected_content) {
    const double span =
        std::max(geometry.high.x - geometry.low.x, geometry.high.y - geometry.low.y);
    if (!finite(geometry.low) || !finite(geometry.high) || !(span > 0 && std::isfinite(span)))
        throw PaperAreaNotFound("cannot auto-crop: physical page has zero or nonfinite area");
    const auto resolution = [span](double extent) {
        return int(std::clamp(std::ceil(1536 * (extent / span)), 32., 1536.));
    };
    try {
        const cv::Size grid(resolution(geometry.high.x - geometry.low.x),
                            resolution(geometry.high.y - geometry.low.y));
        const auto checkpoint = [&] { checkCancelled(callbacks); };
        auto result = interiorCrop(geometry.flat, geometry.uncertainty, grid, checkpoint);
        if (!protected_content)
            return result;
        const cv::Rect2d marks(protected_content->protected_low, protected_content->protected_high);
        const double padding = std::max(result.precision.width, result.precision.height);
        const cv::Rect2d required(marks.tl() - cv::Point2d(padding, padding),
                                  marks.br() + cv::Point2d(padding, padding));
        const auto contains = [](const cv::Rect2d &outer, const cv::Rect2d &inner) {
            return outer.x <= inner.x && outer.y <= inner.y && outer.br().x >= inner.br().x &&
                   outer.br().y >= inner.br().y;
        };
        if (!contains(result.rectangle, required)) {
            auto constrained =
                interiorCrop(geometry.flat, geometry.uncertainty, grid, checkpoint, &required);
            if (constrained.rectangle.empty()) {
                constrained =
                    interiorCrop(geometry.flat, geometry.uncertainty, grid, checkpoint, &marks);
            }
            const double band = 2 * padding * (result.rectangle.width + result.rectangle.height);
            const bool costs_page = constrained.rectangle.area() < result.rectangle.area() - band;
            const bool padding_costs_page = contains(result.rectangle, marks) && costs_page;
            const cv::Rect2d reaching = result.rectangle | required;
            if (costs_page && !padding_costs_page &&
                reachBeyond(geometry.flat, reaching) <= geometry.uncertainty + padding)
                result.rectangle = reaching;
            else if (!padding_costs_page && constrained.rectangle.width > 0 &&
                     constrained.rectangle.height > 0 &&
                     !(result.filled_area > 0 &&
                       constrained.rectangle.area() < .7 * result.filled_area))
                result = std::move(constrained);
            else if (cutsMarks(result.rectangle, protected_content->protected_samples, 0.)) {
                result.rectangle |= required;
                result.beyond_page =
                    reachBeyond(geometry.flat, result.rectangle) > geometry.uncertainty + padding;
                result.content_conflict = result.beyond_page;
            }
        }
        result.protected_area = marks;
        result.protected_samples = protected_content->protected_samples;
        result.has_protected_content = true;
        return result;
    } catch (const std::invalid_argument &error) {
        throw PaperAreaNotFound(std::string("cannot auto-crop: ") + error.what());
    }
}
namespace {
struct PhysicalCrop {
    PhysicalCrop(const Canvas &canvas, const PaperOutline &paper, const PageProjection &model,
                 const PhysicalCropGeometry *prepared, const PipelineCallbacks &callbacks)
        : measured(prepared ? PhysicalCropGeometry{}
                            : measurePhysicalCrop(paper, model, callbacks)),
          geometry(prepared ? *prepared : measured), low(geometry.low), high(geometry.high),
          span(std::max(high.x - low.x, high.y - low.y)),
          page_fills_frame(paper.diagnostics.value("frame_filled", false)) {
        if (page_fills_frame) {
            low = canvas.origin;
            high = low + cv::Point2d((canvas.size.width - 1) / canvas.ppu,
                                     (canvas.size.height - 1) / canvas.yppu);
        }
    }
    void loosen(const Options &options, double outline_margin) {
        if (options.crop != "loose" || page_fills_frame)
            return;
        margin = outline_margin;
        low -= cv::Point2d(margin, margin);
        high += cv::Point2d(margin, margin);
    }

    const PhysicalCropGeometry measured;
    const PhysicalCropGeometry &geometry;
    cv::Point2d low, high;
    const double span;
    const bool page_fills_frame;
    double margin = 0, inward_guard = 0;
};
void checkCropSize(double width, double height) {
    if (!std::isfinite(width) || !std::isfinite(height) || width > 2147483646 ||
        height > 2147483646 || width < 1 || height < 1)
        throw ExportTooLarge();
}
json physicalCropReport(const PhysicalCrop &crop, const PaperOutline &paper, const Options &options,
                        cv::Point2d low, cv::Point2d high, const char *algorithm) {
    return {
        {"mode", options.crop},
        {"physical_boundary_source", points(paper.boundary)},
        {"physical_boundary_flat", points(crop.geometry.flat)},
        {"bounds_flat", json::array({point(low), point(high)})},
        {"outline_bounds_flat", json::array({point(crop.geometry.low), point(crop.geometry.high)})},
        {"no_op", crop.page_fills_frame},
        {"confidence", paper.confidence},
        {"uncertainty_analysis_pixels", paper.uncertainty_px},
        {"margin_flat", crop.margin},
        {"inward_guard_flat", crop.inward_guard},
        {"algorithm", algorithm},
        {"detection", paper.diagnostics}};
}
} // namespace
Canvas classicCropCanvas(Canvas canvas, const PaperOutline &paper, const PageProjection &model,
                         const Options &options, const PhysicalCropGeometry *prepared,
                         const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    PhysicalCrop crop(canvas, paper, model, prepared, callbacks);
    if (!(crop.span > 0) && !crop.page_fills_frame)
        throw PaperAreaNotFound("cannot auto-crop: physical page has zero area");
    crop.loosen(options, crop.geometry.uncertainty);
    canvas.origin = crop.low;
    double width = (crop.high.x - crop.low.x) * canvas.ppu,
           height = (crop.high.y - crop.low.y) * canvas.yppu;
    width = std::ceil(width - 1e-5) + 1;
    height = std::ceil(height - 1e-5) + 1;
    checkCropSize(width, height);
    if (!crop.page_fills_frame)
        canvas.size = {int(width), int(height)};
    canvas.crop = physicalCropReport(crop, paper, options, crop.low, crop.high,
                                     options.crop == "tight"
                                         ? "physical outline bounding box"
                                         : "physical outline bounding box plus uncertainty");
    return expandedCropCanvas(std::move(canvas), options.extra_crop_margin);
}
Canvas cropCanvas(Canvas canvas, const PaperOutline &paper, const PageProjection &model,
                  const Options &options, const PhysicalCropGeometry *prepared,
                  const InteriorCrop *prepared_interior, const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    PhysicalCrop crop(canvas, paper, model, prepared, callbacks);
    const double uncertainty = crop.geometry.uncertainty;
    if (!(canvas.ppu > 0 && canvas.yppu > 0) || !std::isfinite(canvas.ppu) ||
        !std::isfinite(canvas.yppu) || !std::isfinite(uncertainty) || uncertainty < 0)
        throw PaperAreaNotFound("cannot auto-crop: invalid physical-edge sampling or uncertainty");
    if (!(crop.span > 0 && std::isfinite(crop.span)) && !crop.page_fills_frame)
        throw PaperAreaNotFound("cannot auto-crop: physical page has zero area");
    crop.loosen(options, uncertainty);
    const bool inward = options.crop == "tight" && !crop.page_fills_frame;
    InteriorCrop interior;
    if (inward) {
        crop.inward_guard = uncertainty;
        interior =
            prepared_interior ? *prepared_interior : measureInteriorCrop(crop.geometry, callbacks);
        if (!(interior.rectangle.width > 0 && interior.rectangle.height > 0))
            throw PaperAreaNotFound("cannot auto-crop: no usable rectangle inside physical page");
        crop.low = interior.rectangle.tl();
        crop.high = interior.rectangle.br();
    }
    constexpr double tolerance = 1e-5;
    const auto first = [&](double value, double origin, double density) {
        const double index = (value - origin) * density;
        return inward ? std::ceil(index + .5 - tolerance) : std::floor(index + tolerance);
    };
    const auto last = [&](double value, double origin, double density) {
        const double index = (value - origin) * density;
        return inward ? std::floor(index - .5 + tolerance) : std::ceil(index - tolerance);
    };
    double left = first(crop.low.x, canvas.origin.x, canvas.ppu);
    double top = first(crop.low.y, canvas.origin.y, canvas.yppu);
    double right = last(crop.high.x, canvas.origin.x, canvas.ppu);
    double bottom = last(crop.high.y, canvas.origin.y, canvas.yppu);
    if (inward && interior.has_protected_content) {
        const auto &marks = interior.protected_area;
        const auto wholeMark = [](double &side, double mark, double outward) {
            const double cut = outward * (mark - side) - .5;
            if (cut > 1e-6 && cut <= 1 + 1e-6)
                side += outward;
        };
        wholeMark(left, (marks.x - canvas.origin.x) * canvas.ppu, -1);
        wholeMark(top, (marks.y - canvas.origin.y) * canvas.yppu, -1);
        wholeMark(right, (marks.br().x - canvas.origin.x) * canvas.ppu, 1);
        wholeMark(bottom, (marks.br().y - canvas.origin.y) * canvas.yppu, 1);
    }
    const double width = right - left + 1, height = bottom - top + 1;
    if (inward && std::isfinite(width) && std::isfinite(height) && (width < 1 || height < 1))
        throw PaperAreaNotFound("cannot auto-crop: physical page has no usable output pixel");
    checkCropSize(width, height);
    if (!crop.page_fills_frame) {
        canvas.origin += cv::Point2d(left / canvas.ppu, top / canvas.yppu);
        canvas.size = {int(width), int(height)};
    }
    const auto low = canvas.origin;
    const auto high = low + cv::Point2d((canvas.size.width - 1) / canvas.ppu,
                                        (canvas.size.height - 1) / canvas.yppu);
    canvas.crop = physicalCropReport(
        crop, paper, options, low, high,
        options.crop == "tight" ? "maximum interior rectangle with uncertainty guard"
                                : "physical outline bounding box plus measured uncertainty");
    canvas.crop["uncertainty_flat"] = uncertainty;
    if (inward) {
        canvas.crop["interior_bounds_flat"] = {point(interior.rectangle.tl()),
                                               point(interior.rectangle.br())};
        canvas.crop["interior_search_grid"] = {interior.grid.width, interior.grid.height};
        canvas.crop["interior_search_precision_flat"] = {interior.precision.width,
                                                         interior.precision.height};
        if (interior.filled_area > 0)
            canvas.crop["physical_page_area_retained"] =
                (width / canvas.ppu) * (height / canvas.yppu) / interior.filled_area;
        canvas.crop["physical_page_fill"] = "even-odd";
        if (interior.has_protected_content) {
            const cv::Point2d half_pixel(.5 / canvas.ppu, .5 / canvas.yppu);
            const auto &content = interior.protected_area;
            const cv::Rect2d footprint(low - half_pixel, high + half_pixel);
            const bool sampling_conflict = cutsMarks(footprint, interior.protected_samples,
                                                     1e-6 / std::min(canvas.ppu, canvas.yppu));
            canvas.crop["protected_content_bounds_flat"] = {point(content.tl()),
                                                            point(content.br())};
            canvas.crop["content_sampling_conflict"] = sampling_conflict;
            if (interior.content_conflict)
                canvas.warnings.push_back(Message::fromTable(kCropCutsContent));
            else if (sampling_conflict)
                canvas.warnings.push_back(Message::fromTable(kSamplingLosesContent));
            canvas.crop["content_constraint"] =
                interior.beyond_page
                    ? "no fully contained rectangle can preserve detected content: the rectangle "
                      "reaches beyond the page to keep it"
                : interior.content_conflict
                    ? "no fully contained rectangle can preserve detected content"
                : sampling_conflict
                    ? "output sampling cannot preserve all detected content inside the page"
                    : "detected content retained inside the page";
            interior.content_conflict = interior.content_conflict || sampling_conflict;
            canvas.crop["content_conflict"] = interior.content_conflict;
            canvas.crop["reaches_beyond_page"] = interior.beyond_page;
        }
    }
    return expandedCropCanvas(std::move(canvas), options.extra_crop_margin);
}
Canvas expandedCropCanvas(Canvas canvas, int extra_margin_pixels) {
    if (canvas.crop.is_null())
        return canvas;
    canvas.crop["extra_margin_pixels"] = extra_margin_pixels;
    if (canvas.crop.value("blank", false) || extra_margin_pixels == 0)
        return canvas;
    const double width = canvas.size.width + 2. * extra_margin_pixels;
    const double height = canvas.size.height + 2. * extra_margin_pixels;
    if (width > 2147483646. || height > 2147483646.)
        throw ExportTooLarge();
    if (width < 1. || height < 1.) {
        canvas.size = {1, 1};
        canvas.crop["blank"] = true;
        canvas.crop["emptied_by_margin"] = true;
        canvas.crop["bounds_flat"] = {point(canvas.origin), point(canvas.origin)};
        if (canvas.crop.contains("no_op"))
            canvas.crop["no_op"] = false;
        canvas.page_mask.release();
        canvas.crop_footprint.reset();
        canvas.warnings.clear();
        return canvas;
    }
    if (extra_margin_pixels > 0)
        canvas.crop_footprint =
            cv::Rect2d(canvas.origin.x - .5 / canvas.ppu, canvas.origin.y - .5 / canvas.yppu,
                       canvas.size.width / canvas.ppu, canvas.size.height / canvas.yppu);
    canvas.origin -=
        cv::Point2d(extra_margin_pixels / canvas.ppu, extra_margin_pixels / canvas.yppu);
    canvas.size = {int(width), int(height)};
    const auto last =
        canvas.origin + cv::Point2d((width - 1.) / canvas.ppu, (height - 1.) / canvas.yppu);
    canvas.crop["bounds_flat"] = {point(canvas.origin), point(last)};
    if (canvas.crop.contains("no_op"))
        canvas.crop["no_op"] = false;
    return canvas;
}
namespace {
std::vector<cv::Point2d> flattenedContent(const std::vector<cv::Point2d> &boundary,
                                          const PageProjection &model, double analysis_scale) {
    std::vector<cv::Point2d> observed;
    observed.reserve(boundary.size());
    for (const auto &point : boundary)
        observed.push_back(point * analysis_scale);
    auto flattened = model.inverse(observed);
    for (const auto &point : flattened)
        if (!finite(point))
            throw PaperAreaNotFound("printed content lies outside the usable projection");
    return flattened;
}
std::optional<std::pair<cv::Point2d, cv::Point2d>>
boundsOf(const std::vector<cv::Point2d> &points) {
    if (points.empty())
        return std::nullopt;
    cv::Point2d low(std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity());
    cv::Point2d high(-low.x, -low.y);
    for (const auto &point : points) {
        low.x = std::min(low.x, point.x);
        low.y = std::min(low.y, point.y);
        high.x = std::max(high.x, point.x);
        high.y = std::max(high.y, point.y);
    }
    return std::make_pair(low, high);
}
} // namespace
ContentCropGeometry measureContentCrop(const PrintedContent &content, const PageProjection &model,
                                       double analysis_scale) {
    const auto flattened = flattenedContent(content.boundary, model, analysis_scale);
    const auto bounds = boundsOf(flattened);
    if (!bounds)
        throw PaperAreaNotFound("printed content lies outside the usable projection");
    ContentCropGeometry geometry;
    geometry.low = bounds->first;
    geometry.high = bounds->second;
    const auto print_points = flattenedContent(content.print_boundary, model, analysis_scale);
    const auto print_bounds = boundsOf(print_points);
    if (print_bounds) {
        geometry.robust_low = print_bounds->first;
        geometry.robust_high = print_bounds->second;
        geometry.robust_samples = print_points.size();
    } else {
        geometry.robust_low = geometry.low;
        geometry.robust_high = geometry.high;
    }
    const auto protected_points =
        content.notation_boundary.empty()
            ? flattened
            : flattenedContent(content.notation_boundary, model, analysis_scale);
    const auto protected_bounds = boundsOf(protected_points);
    if (protected_bounds) {
        geometry.protected_low = protected_bounds->first;
        geometry.protected_high = protected_bounds->second;
    } else {
        geometry.protected_low = geometry.low;
        geometry.protected_high = geometry.high;
    }
    constexpr std::size_t most_samples = 4096;
    const std::size_t stride = std::max<std::size_t>(1, protected_points.size() / most_samples);
    for (std::size_t i = 0; i < protected_points.size(); i += stride)
        geometry.protected_samples.push_back(protected_points[i]);
    if (stride > 1) {
        const auto byX = [](const cv::Point2d &a, const cv::Point2d &b) { return a.x < b.x; };
        const auto byY = [](const cv::Point2d &a, const cv::Point2d &b) { return a.y < b.y; };
        const auto [left, right] =
            std::minmax_element(protected_points.begin(), protected_points.end(), byX);
        const auto [top, bottom] =
            std::minmax_element(protected_points.begin(), protected_points.end(), byY);
        geometry.protected_samples.insert(geometry.protected_samples.end(),
                                          {*left, *right, *top, *bottom});
    }
    return geometry;
}
Canvas contentCropCanvas(Canvas canvas, const PrintedContent &content, const PageProjection &model,
                         double analysis_scale, const Options &options,
                         const ContentCropGeometry *prepared) {
    if (content.boundary.empty() && !prepared) {
        canvas.size = {1, 1};
        canvas.crop = {{"mode", options.crop},
                       {"blank", true},
                       {"bounds_flat", {point(canvas.origin), point(canvas.origin)}},
                       {"margin_pixels", options.extra_crop_margin},
                       {"detection", content.diagnostics}};
        return expandedCropCanvas(std::move(canvas), options.extra_crop_margin);
    }
    const auto measured =
        prepared ? ContentCropGeometry{} : measureContentCrop(content, model, analysis_scale);
    const auto &geometry = prepared ? *prepared : measured;
    const auto low = geometry.low, high = geometry.high;
    constexpr double rounding_tolerance = 1e-5;
    const double left = std::floor((low.x - canvas.origin.x) * canvas.ppu + rounding_tolerance);
    const double top = std::floor((low.y - canvas.origin.y) * canvas.yppu + rounding_tolerance);
    const double right = std::ceil((high.x - canvas.origin.x) * canvas.ppu - rounding_tolerance);
    const double bottom = std::ceil((high.y - canvas.origin.y) * canvas.yppu - rounding_tolerance);
    const double width = right - left + 1., height = bottom - top + 1.;
    if (!std::isfinite(width) || !std::isfinite(height) || width < 1. || height < 1. ||
        width > 2147483646. || height > 2147483646.)
        throw Error("content crop dimensions exceed integer limits");
    canvas.origin += cv::Point2d(left / canvas.ppu, top / canvas.yppu);
    canvas.size = {int(width), int(height)};
    const auto last =
        canvas.origin + cv::Point2d((width - 1.) / canvas.ppu, (height - 1.) / canvas.yppu);
    canvas.crop = {{"mode", options.crop},
                   {"blank", false},
                   {"margin_pixels", options.extra_crop_margin},
                   {"bounds_flat", {point(canvas.origin), point(last)}},
                   {"content_bounds_flat", {point(low), point(high)}},
                   {"algorithm", "bounding rectangle of all target-page ink"},
                   {"detection", content.diagnostics}};
    return expandedCropCanvas(std::move(canvas), options.extra_crop_margin);
}

Canvas rotatedCanvas(Canvas canvas, int turns) {
    canvas.quarter_turns = (turns % 4 + 4) % 4;
    canvas.unrotated_size = canvas.size;
    if (canvas.quarter_turns % 2)
        std::swap(canvas.size.width, canvas.size.height);
    return canvas;
}
cv::Mat rotatedPixels(const cv::Mat &source, int turns) {
    turns = (turns % 4 + 4) % 4;
    if (!turns)
        return source;
    cv::Mat result;
    cv::rotate(source, result,
               turns == 1   ? cv::ROTATE_90_COUNTERCLOCKWISE
               : turns == 2 ? cv::ROTATE_180
                            : cv::ROTATE_90_CLOCKWISE);
    return result;
}
ImageMetadata rotatedMetadata(ImageMetadata metadata, int turns) {
    if (turns % 2)
        std::swap(metadata.x_dpi, metadata.y_dpi);
    return metadata;
}
double canvasMagnification(const Canvas &canvas) {
    return canvas.explicit_width ? canvas.ppu / canvas.conservative_ppu : canvas.output_scale;
}
ImageMetadata exportMetadata(ImageMetadata metadata, double magnification, int turns) {
    if (std::isfinite(magnification) && magnification > 0) {
        metadata.x_dpi *= magnification;
        metadata.y_dpi *= magnification;
    }
    return rotatedMetadata(std::move(metadata), turns);
}

double pyramidLevel(double footprint) { return .5 * std::log2((footprint * footprint + 3) / 4); }

namespace {
std::vector<cv::Mat> pyramidOf(const cv::Mat &source, int last, SourcePyramid *kept) {
    if (kept)
        return kept->levels(source, last);
    std::vector<cv::Mat> pyramid;
    cv::buildPyramid(source, pyramid, last);
    return pyramid;
}
constexpr int kLevelBlock = 16;
cv::Mat blockLevels(const PageProjection &model, double scale, const Canvas &canvas) {
    const double reduction = canvas.conservative_ppu / std::min(canvas.ppu, canvas.yppu);
    if (!(reduction > 1))
        return {};
    const auto unrotated = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
    cv::Mat levels((canvas.size.height + kLevelBlock - 1) / kLevelBlock,
                   (canvas.size.width + kLevelBlock - 1) / kLevelBlock, CV_32F);
    parallelChunks(levels.rows, 1, [&](int begin, int end) {
        for (int j = begin; j < end; ++j)
            for (int i = 0; i < levels.cols; ++i) {
                const auto centre = [](int block, int extent) {
                    const int first = block * kLevelBlock;
                    return first + .5 * (std::min(kLevelBlock, extent - first) - 1);
                };
                const auto pixel =
                    unrotatedPixel(centre(i, canvas.size.width), centre(j, canvas.size.height),
                                   canvas.quarter_turns, unrotated);
                const auto [dx, dy] = jacobian(model, canvas.origin.x + pixel.x / canvas.ppu,
                                               canvas.origin.y + pixel.y / canvas.yppu);
                const double footprint =
                    maximumStretch(dx / (scale * canvas.ppu), dy / (scale * canvas.yppu));
                levels.at<float>(j, i) = static_cast<float>(pyramidLevel(
                    std::isfinite(footprint) ? std::clamp(footprint, 1., reduction) : reduction));
            }
    });
    return levels;
}
cv::Mat pixelLevels(const cv::Mat &block_levels, int row, int count, int width) {
    if (block_levels.empty())
        return {};
    const int top = std::max(0, row / kLevelBlock - 1),
              bottom = std::min(block_levels.rows, (row + count - 1) / kLevelBlock + 2);
    cv::Mat levels;
    cv::resize(block_levels.rowRange(top, bottom), levels,
               {block_levels.cols * kLevelBlock, (bottom - top) * kLevelBlock}, 0, 0,
               cv::INTER_LINEAR);
    return levels(cv::Rect(0, row - top * kLevelBlock, width, count));
}
std::pair<int, int> levelRange(const cv::Mat &levels) {
    double low = 0, high = 0;
    if (!levels.empty())
        cv::minMaxLoc(levels, &low, &high);
    return {static_cast<int>(std::floor(low)), static_cast<int>(std::ceil(high))};
}
cv::Mat blended(const cv::Mat &lower, const cv::Mat &upper, const cv::Mat &levels,
                int upper_level) {
    const cv::Mat weight = cv::min(cv::max(levels - (upper_level - 1), 0.), 1.);
    cv::Mat result;
    cv::blendLinear(lower, upper, 1. - weight, weight, result);
    return result;
}

struct RenderScratch {
    cv::Mat map_x, map_y, page_x, page_y, level_x, level_y, sample;
};
void sampleLevels(const std::vector<cv::Mat> &pyramid, const cv::Mat &levels, const cv::Mat &map_x,
                  const cv::Mat &map_y, cv::Mat out, RenderScratch &scratch, int outside) {
    const auto [first, last] = levelRange(levels);
    for (int level = first; level <= last; ++level) {
        if (level) {
            map_x.convertTo(scratch.level_x, CV_32F, std::ldexp(1., -level));
            map_y.convertTo(scratch.level_y, CV_32F, std::ldexp(1., -level));
        }
        cv::Mat &sample = level == first ? out : scratch.sample;
        cv::remap(pyramid[level], sample, level ? scratch.level_x : map_x,
                  level ? scratch.level_y : map_y, cv::INTER_CUBIC, cv::BORDER_CONSTANT,
                  cv::Scalar::all(outside));
        if (level > first)
            blended(out, sample, levels, level).copyTo(out);
    }
}
void renderInto(const std::vector<cv::Mat> &pyramid, const cv::Mat &levels,
                const PageProjection &model, double scale, const Canvas &canvas, int row,
                cv::Mat out, RenderScratch &scratch, const cv::Mat &page_mask = {},
                cv::Mat page = {}) {
    const auto &source = pyramid.front();
    if (std::max(source.rows, source.cols) >= 32767)
        throw Error("OpenCV renderer requires source dimensions below 32767 pixels");
    if (!canvas.crop.is_null() && canvas.crop.value("blank", false)) {
        out.setTo(cv::Scalar::all(255));
        if (!page.empty())
            page.setTo(255);
        return;
    }
    const int count = out.rows;
    const auto unrotated = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
    constexpr int tile_width = 4096, tile_height = 1024;
    scratch.map_x.create(std::min(tile_height, count), std::min(tile_width, canvas.size.width),
                         CV_32F);
    scratch.map_y.create(scratch.map_x.size(), CV_32F);
    for (int band = 0; band < count; band += tile_height) {
        const int rows = std::min(tile_height, count - band);
        for (int column = 0; column < canvas.size.width; column += tile_width) {
            const int width = std::min(tile_width, canvas.size.width - column);
            const cv::Rect tile(column, band, width, rows);
            auto tile_map_x = scratch.map_x(cv::Rect(0, 0, width, rows));
            auto tile_map_y = scratch.map_y(cv::Rect(0, 0, width, rows));
            parallelChunks(rows, 1, [&](int begin, int end) {
                for (int y = begin; y < end; ++y) {
                    auto *map_x = tile_map_x.ptr<float>(y), *map_y = tile_map_y.ptr<float>(y);
                    for (int x = 0; x < width; ++x) {
                        const auto pixel = unrotatedPixel(column + x, row + band + y,
                                                          canvas.quarter_turns, unrotated);
                        const auto analysis_point =
                            model.forward(cv::Point2d(canvas.origin.x + pixel.x / canvas.ppu,
                                                      canvas.origin.y + pixel.y / canvas.yppu));
                        const bool known = finite(analysis_point);
                        map_x[x] = known ? static_cast<float>(analysis_point.x / scale) : -1e6f;
                        map_y[x] = known ? static_cast<float>(analysis_point.y / scale) : -1e6f;
                    }
                }
            });
            sampleLevels(pyramid, levels.empty() ? levels : levels(tile), tile_map_x, tile_map_y,
                         out(tile), scratch, canvas.crop.contains("light_print_scan") ? 0 : 255);
            if (!page_mask.empty()) {
                tile_map_x.convertTo(scratch.page_x, CV_32F, scale);
                tile_map_y.convertTo(scratch.page_y, CV_32F, scale);
                cv::remap(page_mask, page(tile), scratch.page_x, scratch.page_y, cv::INTER_LINEAR,
                          cv::BORDER_CONSTANT, 0);
            }
        }
    }
}
} // namespace
cv::Mat backdropped(const cv::Mat &bgr, const cv::Mat &page, const CropBackdrop &backdrop,
                    int first_row) {
    cv::Mat coverage = page;
    if (backdrop.retained) {
        coverage = cv::Mat(page.size(), page.type(), cv::Scalar(0));
        const cv::Rect band(0, first_row, page.cols, page.rows);
        auto kept = *backdrop.retained & band;
        kept.y -= first_row;
        if (!kept.empty() && backdrop.whole)
            coverage(kept).setTo(255);
        else if (!kept.empty())
            page(kept).copyTo(coverage(kept));
    }
    if (backdrop.transparent) {
        cv::Mat bgra;
        cv::merge(std::vector<cv::Mat>{bgr, coverage}, bgra);
        return bgra;
    }
    if (backdrop.paper)
        return backdrop.paper->painted(bgr, coverage, first_row);
    cv::Mat out(bgr.size(), CV_8UC3);
    const cv::Vec3i fill(backdrop.colour);
    parallelChunks(bgr.rows, 8, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *pixel = bgr.ptr<cv::Vec3b>(y);
            const auto *alpha = coverage.ptr<std::uint8_t>(y);
            auto *result = out.ptr<cv::Vec3b>(y);
            for (int x = 0; x < bgr.cols; ++x) {
                const int a = alpha[x];
                for (int c = 0; c < 3; ++c)
                    result[x][c] = static_cast<std::uint8_t>(
                        (pixel[x][c] * a + fill[c] * (255 - a) + 127) / 255);
            }
        }
    });
    return out;
}
namespace {
bool gpuRenders(const cv::Mat &source, const Canvas &canvas) {
    constexpr double kSmallestGpuRender = 512. * 512.;
    return std::max(source.rows, source.cols) < 32767 &&
           static_cast<double>(canvas.size.width) * canvas.size.height >= kSmallestGpuRender &&
           (canvas.crop.is_null() || !canvas.crop.value("blank", false));
}
cv::Mat backdroppedGpuRows(const cv::Mat &rows, const CropBackdrop *backdrop, int first_row) {
    if (!backdrop || (backdrop->transparent && !backdrop->retained))
        return rows;
    cv::Mat bgr(rows.size(), CV_8UC3), page(rows.size(), CV_8U);
    std::vector<cv::Mat> parts{bgr, page};
    cv::mixChannels(std::vector<cv::Mat>{rows}, parts, {0, 0, 1, 1, 2, 2, 3, 3});
    return backdropped(bgr, page, *backdrop, first_row);
}
void noteCpuRender(const PipelineCallbacks &callbacks, const GpuUnavailable &reason) {
    static std::atomic<bool> absence_noted{false};
    if (!callbacks.note || (reason.lasting && absence_noted.exchange(true)))
        return;
    callbacks.note(
        reason.lasting
            ? Message("GPU acceleration is unavailable (%s); rendering on the CPU.",
                      reason.message())
            : Message("The GPU could not render (%s); rendering on the CPU.", reason.message()));
}
cv::Mat sampledRows(const std::vector<cv::Mat> &pyramid, const cv::Mat &levels,
                    const PageProjection &model, double scale, const Canvas &canvas, int row,
                    int count, const CropBackdrop *backdrop) {
    cv::Mat out(count, canvas.size.width, CV_8UC3);
    thread_local RenderScratch scratch;
    if (!backdrop) {
        renderInto(pyramid, levels, model, scale, canvas, row, out, scratch);
        return out;
    }
    cv::Mat page(count, canvas.size.width, CV_8U);
    renderInto(pyramid, levels, model, scale, canvas, row, out, scratch, backdrop->page, page);
    return backdropped(out, page, *backdrop, row);
}
} // namespace
cv::Mat warpedRows(const cv::Mat &source, const PageProjection &model, double scale,
                   const Canvas &canvas, int row, int count, const cv::Mat &page_mask) {
    cv::Mat out(count, canvas.size.width, CV_8UC3);
    thread_local RenderScratch scratch;
    if (page_mask.empty()) {
        renderInto({source}, {}, model, scale, canvas, row, out, scratch);
        return out;
    }
    cv::Mat page(count, canvas.size.width, CV_8U), both;
    renderInto({source}, {}, model, scale, canvas, row, out, scratch, page_mask, page);
    cv::merge(std::vector<cv::Mat>{out, page}, both);
    return both;
}
cv::Mat renderRows(const cv::Mat &source, const PageProjection &model, double scale,
                   const Canvas &canvas, int row, int count, const CropBackdrop *backdrop) {
    return sampledRows({source}, {}, model, scale, canvas, row, count, backdrop);
}
cv::Mat render(const cv::Mat &source, const PageProjection &model, double scale,
               const Canvas &canvas, const PipelineCallbacks &callbacks,
               const CropBackdrop *backdrop, bool gpu, SourcePyramid *kept) {
    CanvasRows rows(source, model, scale, canvas, backdrop, gpu, callbacks, kept);
    cv::Mat out;
    for (int y = 0; y < canvas.size.height; y += 32) {
        checkCancelled(callbacks);
        out.push_back(rows.rows(y, std::min(32, canvas.size.height - y)));
    }
    return out;
}
CanvasRows::CanvasRows(const cv::Mat &source, const PageProjection &projection, double scale,
                       const Canvas &canvas, const CropBackdrop *backdrop, bool gpu,
                       const PipelineCallbacks &callbacks, SourcePyramid *kept)
    : projection_(projection), scale_(scale), canvas_(canvas), backdrop_(backdrop),
      callbacks_(callbacks), block_levels_(blockLevels(projection, scale, canvas)) {
    const auto [first, last] = levelRange(block_levels_);
    first_level_ = first;
    pyramid_ = pyramidOf(source, last, kept);
    if (gpu && gpuRenders(source, canvas)) {
        try {
            for (int level = first; level <= last; ++level)
                gpu_.push_back(std::make_unique<GpuRender>(
                    pyramid_[level], projection, std::ldexp(scale, level), canvas, backdrop));
        } catch (const GpuUnavailable &reason) {
            gpu_.clear();
            noteCpuRender(callbacks, reason);
        }
    }
}
CanvasRows::~CanvasRows() = default;
cv::Mat CanvasRows::rows(int first_row, int row_count) {
    const auto levels = pixelLevels(block_levels_, first_row, row_count, canvas_.size.width);
    if (!gpu_.empty()) {
        try {
            if (bands_.empty() || first_row < band_row_ ||
                first_row + row_count > band_row_ + bands_.front().rows) {
                const int count = std::min(canvas_.size.height - first_row,
                                           std::max(row_count, gpu_.front()->passRows()));
                bands_.clear();
                for (const auto &level : gpu_)
                    bands_.push_back(level->rows(first_row, count, callbacks_));
                band_row_ = first_row;
            }
            const cv::Range range(first_row - band_row_, first_row - band_row_ + row_count);
            cv::Mat rows = bands_.front().rowRange(range);
            for (std::size_t i = 1; i < bands_.size(); ++i)
                rows = blended(rows, bands_[i].rowRange(range), levels,
                               first_level_ + static_cast<int>(i));
            return backdroppedGpuRows(rows, backdrop_, first_row);
        } catch (const GpuUnavailable &reason) {
            noteCpuRender(callbacks_, reason);
            gpu_.clear();
            bands_.clear();
        }
    }
    return sampledRows(pyramid_, levels, projection_, scale_, canvas_, first_row, row_count,
                       backdrop_);
}
Canvas reducedCanvas(Canvas canvas, int width, int height) {
    const double ratio =
        std::min({1., double(width) / canvas.size.width, double(height) / canvas.size.height});
    return regionCanvas(canvas, {{0, 0}, canvas.size}, ratio);
}
Canvas regionCanvas(Canvas canvas, cv::Rect region, double density) {
    const cv::Size size{std::max(1, cvRound(region.width * density)),
                        std::max(1, cvRound(region.height * density))};
    return resizedRegionCanvas(canvas, region, size);
}
Canvas detailCanvas(Canvas canvas, const PageProjection &model, cv::Size analysis_size) {
    const int turns = canvas.quarter_turns;
    if (!canvas.unrotated_size.empty())
        canvas.size = canvas.unrotated_size;
    canvas.quarter_turns = 0;
    auto bounds = model.music_bounds;
    if (model.diagnostics.value("mode", "") == "document") {
        std::array<double, 4> region{0., 0., double(analysis_size.width - 1),
                                     double(analysis_size.height - 1)};
        if (model.diagnostics.contains("source_region")) {
            region = model.diagnostics.at("source_region").get<std::array<double, 4>>();
            region[2] -= 1;
            region[3] -= 1;
        }
        for (double fraction : linspace(0., 1., 65)) {
            const double x = region[0] + fraction * (region[2] - region[0]);
            const double y = region[1] + fraction * (region[3] - region[1]);
            for (const auto &point : {cv::Point2d(x, region[1]), cv::Point2d(x, region[3]),
                                      cv::Point2d(region[0], y), cv::Point2d(region[2], y)}) {
                const auto flat = model.inverse(point);
                if (!finite(flat))
                    continue;
                bounds[0] = std::min(bounds[0], flat.x);
                bounds[1] = std::min(bounds[1], flat.y);
                bounds[2] = std::max(bounds[2], flat.x);
                bounds[3] = std::max(bounds[3], flat.y);
            }
        }
    }
    double margin = .04 * (bounds[2] - bounds[0]);
    cv::Point2d low(bounds[0] - margin, bounds[1] - margin),
        high(bounds[2] + margin, bounds[3] + margin);
    low.x = std::max(low.x, canvas.origin.x);
    low.y = std::max(low.y, canvas.origin.y);
    high.x = std::min(high.x, canvas.origin.x + (canvas.size.width - 1) / canvas.ppu);
    high.y = std::min(high.y, canvas.origin.y + (canvas.size.height - 1) / canvas.yppu);
    canvas.origin = low;
    canvas.size = {std::max(1, int(std::ceil((high.x - low.x) * canvas.ppu))),
                   std::max(1, int(std::ceil((high.y - low.y) * canvas.yppu)))};
    return reducedCanvas(rotatedCanvas(canvas, turns), 1600, 2000);
}

namespace {
json straightness(const PageProjection &model, const std::vector<StaffTrace> &staves,
                  const Canvas &canvas) {
    json lines = json::array(), sides = json::object();
    std::vector<double> line_errors;
    for (size_t staff_index = 0; staff_index < staves.size(); ++staff_index) {
        const auto &staff = staves[staff_index];
        for (int line = 0; line < 5; ++line) {
            std::vector<cv::Point2d> observed;
            for (size_t column = 0; column < staff.x.size(); ++column)
                if (std::isfinite(staff.y[column][line]))
                    observed.emplace_back(staff.x[column], staff.y[column][line]);
            if (observed.size() < 8)
                continue;
            auto flat = model.inverse(observed);
            std::vector<double> deviations, absolute_deviations;
            for (auto flat_point : flat)
                deviations.push_back(flat_point.y);
            double median = detail::sortedInterpolatedQuantileOrZero(deviations, .5),
                   sum_squares = 0;
            for (auto &value : deviations) {
                value = (value - median) * canvas.yppu;
                absolute_deviations.push_back(std::abs(value));
                sum_squares += value * value;
            }
            double p90 = detail::sortedInterpolatedQuantileOrZero(absolute_deviations, .9);
            line_errors.push_back(p90);
            lines.push_back({{"staff", staff_index},
                             {"line", line},
                             {"coordinate_flat", median},
                             {"x_range_flat", {flat.front().x, flat.back().x}},
                             {"observations", observed.size()},
                             {"rms_pixels", std::sqrt(sum_squares / deviations.size())},
                             {"p90_absolute_pixels", p90},
                             {"range_p05_p95_pixels",
                              detail::sortedInterpolatedQuantileOrZero(deviations, .95) -
                                  detail::sortedInterpolatedQuantileOrZero(deviations, .05)},
                             {"observed_range_pixels",
                              detail::sortedInterpolatedQuantileOrZero(deviations, 1) -
                                  detail::sortedInterpolatedQuantileOrZero(deviations, 0)}});
        }
    }
    for (int side = 0; side < 2; ++side) {
        std::vector<cv::Point2d> observed;
        for (const auto &staff : staves) {
            auto endpoint = side ? staff.right : staff.left;
            if (endpoint)
                observed.push_back(*endpoint);
        }
        if (observed.empty())
            continue;
        auto flat = model.inverse(observed);
        std::vector<double> offsets, accepted;
        int indented = 0, rejected = 0;
        for (size_t i = 0; i < flat.size(); ++i) {
            double offset = (flat[i].x - model.music_bounds[side ? 2 : 0]) * canvas.ppu;
            offsets.push_back(offset);
            bool rejected_by_fit = false;
            if (model.diagnostics.contains("rejected_endpoints"))
                for (auto excluded : model.diagnostics["rejected_endpoints"])
                    if (cv::norm(observed[i] - cv::Point2d(excluded[0].get<double>(),
                                                           excluded[1].get<double>())) < .01)
                        rejected_by_fit = true;
            bool is_indented =
                side == 0 &&
                offset > .04 * (model.music_bounds[2] - model.music_bounds[0]) * canvas.ppu;
            rejected += rejected_by_fit;
            indented += is_indented;
            if (!rejected_by_fit && !is_indented)
                accepted.push_back(offset);
        }
        sides[side ? "right" : "left"] = {
            {"coordinate_flat", model.music_bounds[side ? 2 : 0]},
            {"observations", observed.size()},
            {"indented", indented},
            {"rejected", rejected},
            {"offset_pixels", offsets},
            {"accepted_range_pixels",
             accepted.empty() ? json(nullptr)
                              : json(detail::sortedInterpolatedQuantileOrZero(accepted, 1) -
                                     detail::sortedInterpolatedQuantileOrZero(accepted, 0))}};
    }
    return {{"individual_lines", lines},
            {"music_sides", sides},
            {"median_line_p90_pixels",
             line_errors.empty() ? json(nullptr)
                                 : json(detail::sortedInterpolatedQuantileOrZero(line_errors, .5))},
            {"worst_line_p90_pixels",
             line_errors.empty() ? json(nullptr)
                                 : json(detail::sortedInterpolatedQuantileOrZero(line_errors, 1))},
            {"top_line", lines.empty() ? json(nullptr) : lines.front()},
            {"bottom_line", lines.empty() ? json(nullptr) : lines.back()}};
}
json ruleStraightness(const PageProjection &model, const Canvas &canvas,
                      const std::vector<cv::Point2d> &observed, int axis) {
    auto flat = model.inverse(observed);
    std::vector<double> values;
    for (auto flat_point : flat)
        if (finite(flat_point))
            values.push_back(axis ? flat_point.y : flat_point.x);
    if (values.empty())
        return {{"observations", 0}};
    double center = detail::sortedInterpolatedQuantileOrZero(values, .5),
           ppu = axis ? canvas.yppu : canvas.ppu, sum_squares = 0;
    std::vector<double> absolute;
    for (double value : values) {
        double deviation = (value - center) * ppu;
        sum_squares += deviation * deviation;
        absolute.push_back(std::abs(deviation));
    }
    return {{"observations", values.size()},
            {"orientation", axis ? "horizontal" : "vertical"},
            {"coordinate_flat", center},
            {"rms_pixels", std::sqrt(sum_squares / values.size())},
            {"p90_absolute_pixels", detail::sortedInterpolatedQuantileOrZero(absolute, .9)},
            {"range_p05_p95_pixels", (detail::sortedInterpolatedQuantileOrZero(values, .95) -
                                      detail::sortedInterpolatedQuantileOrZero(values, .05)) *
                                         ppu},
            {"observed_range_pixels", (detail::sortedInterpolatedQuantileOrZero(values, 1) -
                                       detail::sortedInterpolatedQuantileOrZero(values, 0)) *
                                          ppu}};
}
void polyline(cv::Mat &image, const std::vector<cv::Point2d> &points, cv::Scalar color,
              int thickness) {
    std::vector<cv::Point> pixels;
    for (auto value : points)
        if (finite(value) && std::abs(value.x) < 1e7 && std::abs(value.y) < 1e7)
            pixels.emplace_back(cvRound(value.x), cvRound(value.y));
    if (pixels.size() > 1)
        cv::polylines(image, pixels, false, color, thickness, cv::LINE_AA);
}
void flatRectangle(cv::Mat &image, const PageProjection &model,
                   const std::array<cv::Point2d, 5> &corners, int samples, cv::Scalar color) {
    for (int i = 0; i < 4; ++i) {
        std::vector<cv::Point2d> side;
        for (double t : linspace(0, 1, samples))
            side.push_back(corners[i] + t * (corners[i + 1] - corners[i]));
        polyline(image, model.forward(side), color, 2);
    }
}
cv::Mat thumbnail(const cv::Mat &source, int width, int height) {
    double ratio = std::min({1., double(width) / source.cols, double(height) / source.rows});
    if (ratio == 1)
        return source;
    cv::Mat out;
    cv::resize(
        source, out,
        {std::max(1, cvRound(source.cols * ratio)), std::max(1, cvRound(source.rows * ratio))}, 0,
        0, cv::INTER_AREA);
    return out;
}
std::vector<cv::Point2d> jsonPoints(const json &values) {
    std::vector<cv::Point2d> result;
    for (const auto &value : values)
        result.emplace_back(value[0].get<double>(), value[1].get<double>());
    return result;
}
json projectionScale(const PageProjection &model, const Canvas &canvas, double scale) {
    if (!canvas.crop.contains("physical_boundary_source") || !(scale > 0.))
        return nullptr;
    const auto paper = jsonPoints(canvas.crop.at("physical_boundary_source"));
    if (paper.size() < 4)
        return nullptr;
    auto lo = paper.front(), hi = lo;
    for (auto p : paper) {
        if (!finite(p))
            return nullptr;
        lo.x = std::min(lo.x, p.x);
        lo.y = std::min(lo.y, p.y);
        hi.x = std::max(hi.x, p.x);
        hi.y = std::max(hi.y, p.y);
    }
    if (hi.x - lo.x < 32. || hi.y - lo.y < 32.)
        return nullptr;
    std::vector<double> ratios;
    const auto size =
        canvas.quarter_turns % 2 ? cv::Size(canvas.size.height, canvas.size.width) : canvas.size;
    for (int j = -5; j <= 5; ++j)
        for (int i = -5; i <= 5; ++i) {
            const cv::Point2d p{lo.x + (.5 + i * .0475) * (hi.x - lo.x),
                                lo.y + (.5 + j * .0475) * (hi.y - lo.y)};
            const auto q = model.inverse(p);
            if (!finite(q) || q.x < canvas.origin.x || q.y < canvas.origin.y ||
                (q.x - canvas.origin.x) * canvas.ppu >= size.width ||
                (q.y - canvas.origin.y) * canvas.yppu >= size.height)
                continue;
            const auto [dx, dy] = jacobian(model, q.x, q.y);
            const double area = dx.cross(dy) / (canvas.ppu * canvas.yppu);
            if (area > 0. && std::isfinite(area))
                ratios.push_back(std::sqrt(area) / scale);
        }
    if (ratios.size() < 60)
        return nullptr;
    const double median = detail::selectedInterpolatedQuantileOrZero(ratios, .5);
    const double spread = detail::selectedInterpolatedQuantileOrZero(ratios, .9) -
                          detail::selectedInterpolatedQuantileOrZero(ratios, .1);
    return {{"source_per_flat", median}, {"spread", spread / median}, {"samples", ratios.size()}};
}
} // namespace

cv::Mat overlay(const cv::Mat &gray, const std::vector<StaffTrace> &staves,
                const PageProjection &model, const std::optional<DocumentEvidence> &evidence) {
    cv::Mat out;
    cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);
    for (size_t staff_index = 0; staff_index < staves.size(); ++staff_index) {
        const auto &staff = staves[staff_index];
        cv::Scalar color((103 + staff_index * 47) % 200 + 30, (23 + staff_index * 109) % 200 + 30,
                         (59 + staff_index * 73) % 200 + 30);
        for (size_t column = 0; column < staff.x.size(); ++column)
            for (int line = 0; line < 5; ++line)
                if (std::isfinite(staff.y[column][line]))
                    cv::circle(out, {cvRound(staff.x[column]), cvRound(staff.y[column][line])}, 1,
                               color, -1);
    }
    if (evidence) {
        for (const auto &baseline : evidence->text_baselines)
            polyline(out, baseline, {80, 180, 40}, 2);
        for (const auto &[side, edge] : evidence->page_edges)
            polyline(out, edge, {255, 130, 30}, 2);
        for (const auto &line : evidence->reference_lines)
            polyline(out, line.points, {200, 160, 20}, 2);
    }
    if (model.diagnostics.contains("vertical_rules"))
        for (const auto &rule : model.diagnostics["vertical_rules"])
            polyline(out, jsonPoints(rule["points"]), {220, 40, 220}, 2);
    if (model.diagnostics.contains("paper_crop")) {
        auto crop = model.diagnostics["paper_crop"];
        std::vector<cv::Point2d> physical;
        if (crop.contains("physical_boundary_source"))
            physical = jsonPoints(crop["physical_boundary_source"]);
        if (!physical.empty())
            physical.push_back(physical.front());
        polyline(out, physical, {40, 240, 40}, 3);
        auto low = crop["bounds_flat"][0], high = crop["bounds_flat"][1];
        double x0 = low[0], y0 = low[1], x1 = high[0], y1 = high[1];
        flatRectangle(out, model, {cv::Point2d(x0, y0), {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}},
                      100, {0, 220, 255});
    }
    auto bounds = model.music_bounds;
    flatRectangle(out, model,
                  {cv::Point2d(bounds[0], bounds[1]),
                   {bounds[2], bounds[1]},
                   {bounds[2], bounds[3]},
                   {bounds[0], bounds[3]},
                   {bounds[0], bounds[1]}},
                  200, {40, 40, 255});
    return out;
}
json pageReport(const std::vector<StaffTrace> &staves, const PageProjection &model,
                const Canvas &canvas, const std::optional<DocumentEvidence> &evidence,
                double scale) {
    json report = straightness(model, staves, canvas);
    report["model"] = model.diagnostics;
    report["canvas"] = canvas.report();
    report["analysis_scale"] = scale;
    if (auto local = projectionScale(model, canvas, scale); !local.is_null())
        report["projection_scale"] = std::move(local);
    if (model.diagnostics.contains("vertical_rules")) {
        report["vertical_lines"] = json::array();
        for (const auto &rule : model.diagnostics["vertical_rules"]) {
            auto metric = ruleStraightness(model, canvas, jsonPoints(rule["points"]), 0);
            double x = metric.value("coordinate_flat", 0.);
            double fraction =
                (x - model.music_bounds[0]) / (model.music_bounds[2] - model.music_bounds[0]);
            metric["region"] = fraction < .25 ? "left" : fraction > .75 ? "right" : "interior";
            metric["kind"] = rule["kind"];
            report["vertical_lines"].push_back(metric);
        }
    }
    if (evidence) {
        report["document_lines"] = json::object();
        for (const auto &[name, measured] : evidence->page_edges)
            report["document_lines"][name] =
                ruleStraightness(model, canvas, measured, name == "top" || name == "bottom");
        for (const auto &line : evidence->reference_lines)
            report["document_lines"][line.name] =
                ruleStraightness(model, canvas, line.points, line.orientation);
    }
    return report;
}
json staffObservations(const std::vector<StaffTrace> &staves, cv::Size source, double scale) {
    json observations = json::array();
    for (const auto &staff : staves) {
        json line_heights = json::array();
        for (const auto &column : staff.y) {
            json heights = json::array();
            for (double height : column)
                heights.push_back(std::isfinite(height) ? json(height) : json(nullptr));
            line_heights.push_back(heights);
        }
        observations.push_back({{"x", staff.x},
                                {"y", line_heights},
                                {"left", staff.left ? point(*staff.left) : json(nullptr)},
                                {"right", staff.right ? point(*staff.right) : json(nullptr)},
                                {"confidence", staff.confidence}});
    }
    return {{"source_size", {source.width, source.height}},
            {"analysis_scale", scale},
            {"staves", observations}};
}
fs::path saveDiagnostics(const fs::path &folder, const fs::path &source_path, const cv::Mat &gray,
                         const std::vector<StaffTrace> &staves, const PageProjection &model,
                         const Canvas &canvas, const cv::Mat &preview,
                         const std::optional<DocumentEvidence> &evidence, cv::Size source,
                         double scale, bool diagnostic, const cv::Mat &rendered_detail) {
    fs::create_directories(folder);
    dewarper::writeDiagnosticImage(folder, source_path,
                                   evidence ? "detected-document.png" : "detected-music.png",
                                   overlay(gray, staves, model, evidence));
    dewarper::writeDiagnosticImage(folder, source_path, "full-preview.jpg",
                                   thumbnail(preview, 1400, 1700), {cv::IMWRITE_JPEG_QUALITY, 92});
    dewarper::writeDiagnosticImage(
        folder, source_path, evidence ? "document-detail.png" : "music-detail.png",
        thumbnail(rendered_detail.empty() ? preview : rendered_detail, 1600, 2000));
    auto report = pageReport(staves, model, canvas, evidence, scale);
    if (diagnostic)
        report["diagnostic_image"] = {{"size", {preview.cols, preview.rows}},
                                      {"coordinate_space", "source photograph"}};
    const auto write_json = [&](const std::string &name, const json &value) {
        return dewarper::writeDiagnosticText(folder, source_path, name, value.dump(2) + "\n");
    };
    const auto report_path = write_json("report.json", report);
    if (!staves.empty())
        write_json("staff-observations.json", staffObservations(staves, source, scale));
    if (evidence)
        write_json("document-observations.json", evidence->toJson());
    if (model.diagnostics.contains("vertical_rules"))
        write_json("vertical-observations.json", {{"source_size", {source.width, source.height}},
                                                  {"analysis_scale", scale},
                                                  {"rules", model.diagnostics["vertical_rules"]}});
    return report_path;
}

cv::Size scaledSize(const Options &options, cv::Size source) {
    double width = std::nearbyint(options.width.value_or(source.width) * options.scale);
    double height = std::nearbyint(double(source.height) * options.width.value_or(source.width) /
                                   source.width * options.scale);
    height = std::nearbyint(height * options.height);
    if (!std::isfinite(width) || !std::isfinite(height) || width > 2147483646 ||
        height > 2147483646)
        throw ExportTooLarge();
    return {std::max(1, int(width)), std::max(1, int(height))};
}
namespace {
double resizedLevel(cv::Size source, cv::Size full, cv::Rect region, cv::Size size) {
    return pyramidLevel(
        std::max({1., double(region.width) / size.width * source.width / full.width,
                  double(region.height) / size.height * source.height / full.height}));
}
std::vector<cv::Mat> resizedPyramid(const cv::Mat &source, cv::Size full, cv::Rect region,
                                    cv::Size size, SourcePyramid *kept) {
    const double level = resizedLevel(source.size(), full, region, size);
    return pyramidOf(source, static_cast<int>(std::ceil(level)), kept);
}
cv::Mat resizedRegion(const std::vector<cv::Mat> &pyramid, cv::Size full, cv::Rect region,
                      cv::Size size, const PipelineCallbacks &callbacks) {
    const auto &source = pyramid.front();
    if (source.empty() || full.empty() || region.empty() || size.empty() ||
        (region & cv::Rect({0, 0}, full)) != region)
        throw std::invalid_argument("invalid pass-through sampling region");
    if (source.size() == full && region.size() == size)
        return source(region);
    cv::Mat out(size, source.type()), sample;
    const double level = resizedLevel(source.size(), full, region, size);
    const int first = static_cast<int>(level), last = static_cast<int>(std::ceil(level));
    constexpr int rows = 128, columns = 4096;
    for (int top = 0; top < size.height; top += rows) {
        checkCancelled(callbacks);
        const int height = std::min(rows, size.height - top);
        for (int left = 0; left < size.width; left += columns) {
            const int width = std::min(columns, size.width - left);
            cv::Mat tile = out(cv::Rect(left, top, width, height));
            for (int k = first; k <= last; ++k) {
                const double shrink = std::ldexp(1., -k);
                cv::Mat map_x(height, width, CV_32F), map_y(height, width, CV_32F);
                for (int y = 0; y < height; ++y)
                    for (int x = 0; x < width; ++x) {
                        map_x.at<float>(y, x) =
                            float(((region.x + (left + x + .5) * region.width / size.width) *
                                       source.cols / full.width -
                                   .5) *
                                  shrink);
                        map_y.at<float>(y, x) =
                            float(((region.y + (top + y + .5) * region.height / size.height) *
                                       source.rows / full.height -
                                   .5) *
                                  shrink);
                    }
                cv::Mat &target = k == first ? tile : sample;
                cv::remap(pyramid.at(k), target, map_x, map_y, cv::INTER_LANCZOS4,
                          cv::BORDER_REPLICATE);
                if (k > first)
                    cv::addWeighted(tile, k - level, sample, level - first, 0, tile);
            }
        }
    }
    return out;
}
} // namespace
cv::Mat resizedRegion(const cv::Mat &source, cv::Size full, cv::Rect region, cv::Size size,
                      const PipelineCallbacks &callbacks, SourcePyramid *kept) {
    return resizedRegion(resizedPyramid(source, full, region, size, kept), full, region, size,
                         callbacks);
}
cv::Mat resizedRows(const std::vector<cv::Mat> &pyramid, cv::Size size, int row, int count) {
    return resizedRegion(pyramid, size, {0, row, size.width, count}, {size.width, count}, {});
}
Canvas resizedRegionCanvas(const Canvas &full, cv::Rect region, cv::Size size) {
    auto result = full;
    const auto unrotated = full.unrotated_size.empty() ? full.size : full.unrotated_size;
    const auto part = unrotatedRect(region, full.quarter_turns, unrotated);
    result.origin += cv::Point2d(part.x / full.ppu, part.y / full.yppu);
    const auto old = part.size();
    const auto next = result.quarter_turns % 2 ? cv::Size(size.height, size.width) : size;
    const double rx = double(next.width) / old.width, ry = double(next.height) / old.height;
    result.origin +=
        cv::Point2d((1. / rx - 1.) / (2. * result.ppu), (1. / ry - 1.) / (2. * result.yppu));
    result.ppu *= rx;
    result.yppu *= ry;
    result.unrotated_size = next;
    result.size = size;
    return result;
}
cv::Mat resizedPreview(const cv::Mat &source, cv::Size full) {
    double ratio = std::min({1., 1400. / full.width, 1700. / full.height});
    cv::Size size(std::max(1, cvRound(full.width * ratio)),
                  std::max(1, cvRound(full.height * ratio)));
    return resizedRegion(source, size, {{0, 0}, size}, size, {});
}
std::pair<cv::Mat, cv::Size> writeUnwarped(const cv::Mat &pixels, const InputImage &image,
                                           const Options &options, const fs::path &path,
                                           const PipelineCallbacks &callbacks, bool staged) {
    auto size = scaledSize(options, image.bgr.size());
    const double magnification =
        options.width ? double(size.width) / image.bgr.cols : options.scale;
    auto turned = rotatedPixels(pixels, options.quarter_turns);
    if (options.quarter_turns % 2)
        std::swap(size.width, size.height);
    const auto pyramid =
        resizedPyramid(turned, size, {{0, 0}, size}, size, keptPyramid(image, turned));
    (staged ? writeTiffRowsUnpublished : writeTiffRows)(
        path, size, exportMetadata(image.metadata, magnification, options.quarter_turns),
        [&](int y, int count) {
            checkCancelled(callbacks);
            return resizedRows(pyramid, size, y, count);
        },
        3);
    return {turned, size};
}
fs::path passthrough(const InputImage &image, const Options &options, const json &assessment,
                     const PipelineCallbacks &callbacks) {
    const auto [pixels, size] = writeUnwarped(image.bgr, image, options, options.output, callbacks);
    if (!options.diagnostics.empty()) {
        fs::create_directories(options.diagnostics);
        dewarper::writeDiagnosticImage(options.diagnostics, options.input, "full-preview.jpg",
                                       resizedPreview(pixels, size));
        const auto report = passthroughReport(image, options, assessment, size);
        return dewarper::writeDiagnosticText(options.diagnostics, options.input, "report.json",
                                             report.dump(2) + "\n");
    }
    return {};
}
json passthroughReport(const InputImage &image, const Options &options, const json &assessment,
                       cv::Size size) {
    return {{"model",
             {{"mode", "passthrough"},
              {"input_quarter_turns", image.automatic_quarter_turns},
              {"reason",
               assessment.is_object() ? assessment.value("reason", json(nullptr)) : json(nullptr)},
              {"content_assessment", assessment},
              {"staff_count", 0},
              {"output_kind", options.diagnostic ? "annotated_source" : "dewarped"}}},
            {"canvas",
             {{"size", {size.width, size.height}},
              {"quarter_turns", (options.quarter_turns % 4 + 4) % 4},
              {"source_size", {image.bgr.cols, image.bgr.rows}},
              {"height_ratio", options.height},
              {"output_scale", options.scale}}},
            {"individual_lines", json::array()},
            {"music_sides", json::object()},
            {"median_line_p90_pixels", nullptr},
            {"worst_line_p90_pixels", nullptr}};
}
PageResult unwarpedFit(cv::Size size) {
    PageModel model(cv::Matx33d::eye(), {0, 0, 1}, 1, {size.width * .5, size.height * .5}, 0, 0, 1);
    model.music_bounds = {-size.width * .5, -size.height * .5, size.width * .5 - 1,
                          size.height * .5 - 1};
    model.diagnostics = {{"mode", "passthrough"},
                         {"geometry", "identity"},
                         {"staff_count", 0},
                         {"camera_rotation", {0., 0., 0.}},
                         {"camera_translation", {0., 0., 1.}},
                         {"focal_px", 1.},
                         {"principal", point(model.principal)},
                         {"curvature", 0.},
                         {"skew", 0.},
                         {"music_bounds", model.music_bounds},
                         {"model", "identity projection for physical-paper cropping"}};
    return {{}, std::move(model), std::nullopt, {}, std::nullopt, std::nullopt};
}
PageResult uncorrectedFit(cv::Size size) {
    auto page = unwarpedFit(size);
    auto &model = page.model;
    model.music_bounds = {-size.width * .25, -size.height * .25, size.width * .25,
                          size.height * .25};
    model.diagnostics["music_bounds"] = model.music_bounds;
    model.diagnostics["reason"] = kNoAutoCorrection;
    return page;
}
} // namespace detail
nlohmann::json Canvas::report() const {
    using json = nlohmann::json;
    json result = {
        {"origin", detail::point(origin)},
        {"pixels_per_unit", ppu},
        {"vertical_pixels_per_unit", yppu},
        {"height_ratio", height_ratio},
        {"output_scale", output_scale},
        {"conservative_pixels_per_unit", conservative_ppu},
        {"scale_source", explicit_width ? "explicit width" : "conservative music sampling"},
        {"source_bounds_flat", json::array({detail::point(minimum), detail::point(maximum)})},
        {"size", {size.width, size.height}},
        {"quarter_turns", quarter_turns},
        {"unrotated_size", {unrotated_size.width, unrotated_size.height}},
        {"crop", crop}};
    if (!warnings.empty()) {
        auto &written = result["warnings"] = json::array();
        for (const auto &warning : warnings)
            written.push_back(warning.englishLine());
    }
    if (!crop_failure_code.empty())
        result["crop_failure_code"] = crop_failure_code;
    return result;
}
} // namespace dewarper
