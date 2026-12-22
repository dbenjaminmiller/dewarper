#include "../src/pipeline_internal.hpp"
#include "../src/interior_crop.hpp"
#include "../src/layer_crop.hpp"
#include "../src/paper_marks.hpp"
#include "../src/render_cache.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <tuple>

using namespace dewarper;
using namespace dewarper::detail;

namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
PaperOutline fullFrame(cv::Size size) {
    return {{{0., 0.},
             {double(size.width - 1), 0.},
             {double(size.width - 1), double(size.height - 1)},
             {0., double(size.height - 1)}},
            1.,
            0.,
            {{"frame_filled", true}}};
}
ContentCropGeometry inkBounds(cv::Point2d low, cv::Point2d high) {
    ContentCropGeometry ink;
    ink.low = ink.robust_low = ink.protected_low = low;
    ink.high = ink.robust_high = ink.protected_high = high;
    ink.robust_samples = 4;
    ink.protected_samples = {low, {high.x, low.y}, high, {low.x, high.y}};
    return ink;
}
cv::Rect outlineBounds(const PaperOutline &page) {
    std::vector<cv::Point> boundary;
    for (auto point : page.boundary)
        boundary.emplace_back(cvRound(point.x), cvRound(point.y));
    return cv::boundingRect(boundary);
}
double innerEdge(const PaperOutline &page, const std::string &side, double width) {
    const bool toward_right = side == "right";
    double inner = toward_right ? 0. : width;
    for (const auto &point : page.boundary)
        inner = toward_right ? std::max(inner, point.x) : std::min(inner, point.x);
    return inner;
}
std::string described(const cv::Rect2d &rectangle) {
    return std::to_string(rectangle.x) + "," + std::to_string(rectangle.y) + " to " +
           std::to_string(rectangle.br().x) + "," + std::to_string(rectangle.br().y);
}
void checkContentBounds() {
    const cv::Size size(600, 800);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(255));
    cv::rectangle(image, {160, 220}, {440, 570}, cv::Scalar::all(0), 2);
    image.at<cv::Vec3b>(11, 7) = cv::Vec3b::all(0);
    cv::rectangle(image, {580, 776}, {582, 780}, cv::Scalar::all(0), cv::FILLED);
    const auto content = detectPrintedContent(image, fullFrame(size));
    require(!content.boundary.empty(), "small marks/large printed rectangle disappeared");
    PageProjection projection(unwarpedFit(size));
    Options options;
    options.crop = "content";
    const auto base = canvasForImage(projection, size, 1., options);
    const auto crop = contentCropCanvas(base, content, projection, 1., options);
    const auto first = projection.forward(crop.origin);
    require(cv::norm(first - cv::Point2d(7, 11)) < 1e-7,
            "content crop did not start at the outer marginal mark");
    require(crop.size == cv::Size(576, 770), "content crop did not include every outer mark");
    require(crop.ppu == base.ppu && crop.yppu == base.yppu,
            "content crop changed the established output sampling");
    for (const auto width : {0, 380}) {
        options.width = width ? std::optional<int>(width) : std::nullopt;
        options.scale = 1.3;
        options.height = 1.2;
        const auto scaled = canvasForImage(projection, size, 1., options);
        const auto without = contentCropCanvas(scaled, content, projection, 1., options);
        options.extra_crop_margin = 17;
        const auto with = contentCropCanvas(scaled, content, projection, 1., options);
        require(with.size == without.size + cv::Size(34, 34),
                "content margin is not measured in final output pixels");
        require(cv::norm((without.origin - with.origin) -
                         cv::Point2d(17. / with.ppu, 17. / with.yppu)) < 1e-9,
                "content margin shifted the sample grid");
        options.extra_crop_margin = 0;
    }
}
void checkDarkSheet() {
    cv::Mat source(900, 700, CV_8UC3, cv::Scalar(42, 58, 78));
    source.rowRange(0, 90).setTo(cv::Scalar(27, 104, 182));
    source(cv::Rect(628, 90, 72, 810)).setTo(cv::Scalar(28, 70, 113));
    cv::rectangle(source, {534, 232, 9, 200}, cv::Scalar::all(18), cv::FILLED);
    for (int turn = 0; turn < 4; ++turn) {
        const auto page = detectPhysicalPage(source);
        const auto box = outlineBounds(page);
        require(page.diagnostics.value("dark_sheet", false) &&
                    std::abs(box.area() / (628. * 810) - 1) < .04 &&
                    box.contains(cv::Point(source.cols / 2, source.rows / 2)),
                "The supporting surface displaced a dark sheet");
        cv::rotate(source, source, cv::ROTATE_90_CLOCKWISE);
    }
    for (const auto &stock :
         {cv::Scalar::all(245), cv::Scalar(156, 192, 208), cv::Scalar(27, 104, 182)}) {
        cv::Mat strip(900, 700, CV_8UC3, cv::Scalar(42, 58, 78));
        strip.rowRange(0, 90).setTo(stock);
        const auto paper = detectPhysicalPage(strip);
        require(!paper.diagnostics.contains("dark_sheet") && outlineBounds(paper).height < 150,
                "A narrow slip became the whole background");
    }
}
void checkBlankAndPhysicalFrame() {
    const cv::Size size(600, 800);
    const cv::Mat white(size, CV_8UC3, cv::Scalar::all(255));
    const auto page = detectPhysicalPage(white);
    require(page.diagnostics.value("frame_filled", false), "frame-filled paper was not detected");
    cv::Mat slanted(size, CV_8UC3, cv::Scalar::all(30));
    const std::vector<cv::Point> corners{{60, 80}, {500, 30}, {550, 730}, {100, 780}};
    cv::fillPoly(slanted, std::vector<std::vector<cv::Point>>{corners}, cv::Scalar::all(235));
    const auto measured = outlineBounds(detectPhysicalPage(slanted));
    const auto expected = cv::boundingRect(corners);
    require(std::abs(measured.x - expected.x) <= 2 && std::abs(measured.y - expected.y) <= 2 &&
                std::abs(measured.br().x - expected.br().x) <= 2 &&
                std::abs(measured.br().y - expected.br().y) <= 2,
            "unfitted blank page lost its small projecting corners");
    const auto content = detectPrintedContent(white, page);
    require(content.boundary.empty(), "empty white sheet acquired printed content");
    PageProjection projection(unwarpedFit(size));
    Options options;
    const auto base = canvasForImage(projection, size, 1., options);
    for (const std::string mode : {"tight", "loose"}) {
        options.crop = mode;
        const auto crop = cropCanvas(base, page, projection, options);
        require(crop.size == base.size && crop.crop.value("no_op", false),
                "physical crop failed to preserve frame-filled paper");
        options.extra_crop_margin = 17;
        const auto expanded = cropCanvas(base, page, projection, options);
        require(expanded.size == crop.size + cv::Size(34, 34) &&
                    cv::norm(expanded.origin - crop.origin +
                             cv::Point2d(17. / base.ppu, 17. / base.yppu)) < 1e-9,
                "physical extra margin did not expand by final output pixels");
        options.extra_crop_margin = 0;
    }
    options.crop = "content";
    options.extra_crop_margin = 10000;
    const auto crop = contentCropCanvas(base, content, projection, 1., options);
    require(crop.size == cv::Size(1, 1), "empty content margin expanded a blank page");
    const cv::Mat texture(size, CV_8UC3, cv::Scalar(180, 190, 200));
    const auto output = renderRows(texture, projection, 1., crop, 0, 1);
    require(output.size() == cv::Size(1, 1) && output.at<cv::Vec3b>(0, 0) == cv::Vec3b::all(255),
            "empty content crop did not render an empty white pixel");
    auto manual = base;
    manual.crop = {{"mode", "manual"}};
    const auto expanded_manual = expandedCropCanvas(manual, 17);
    require(expanded_manual.size == manual.size + cv::Size(34, 34),
            "manual crop did not use the shared final-pixel margin");
}
void checkPhysicalCropPreparation() {
    const cv::Size size(1600, 2100);
    PaperOutline paper;
    paper.boundary = {{80, 71}, {1513, 98}, {1489, 2009}, {101, 2021}};
    paper.uncertainty_px = 1.75;
    for (const bool curved : {false, true}) {
        auto fit = unwarpedFit(size);
        if (curved) {
            fit.model.focal = 1600.;
            fit.model.pixel_scale = 1600.;
            fit.model.music_bounds = {-.5, -.65625, .5, .65625};
            fit.model.curvature = .025;
            fit.model.twist = .005;
            fit.model.axis_tilt = .035;
            fit.model.rebuild();
        }
        const PageProjection projection(fit);
        std::vector<cv::Point2d> dense;
        for (std::size_t i = 0; i < paper.boundary.size(); ++i) {
            const auto start = paper.boundary[i],
                       end = paper.boundary[(i + 1) % paper.boundary.size()];
            const int steps = std::max(1, int(std::ceil(cv::norm(end - start) / 2.)));
            for (int step = 0; step < steps; ++step)
                dense.push_back(start + (end - start) * (double(step) / steps));
        }
        PhysicalCropGeometry expected;
        expected.flat = projection.inverse(dense);
        require(std::all_of(expected.flat.begin(), expected.flat.end(),
                            [](cv::Point2d point) { return finite(point); }),
                "physical preparation parity fixture has an unusable reference surface");
        expected.low = {1e100, 1e100};
        expected.high = {-1e100, -1e100};
        for (std::size_t i = 0; i < expected.flat.size(); ++i) {
            const auto point = expected.flat[i];
            expected.low.x = std::min(expected.low.x, point.x);
            expected.low.y = std::min(expected.low.y, point.y);
            expected.high.x = std::max(expected.high.x, point.x);
            expected.high.y = std::max(expected.high.y, point.y);
            if (i % 8 == 0) {
                const auto dx = projection.inverse(dense[i] + cv::Point2d(1, 0)) - point;
                const auto dy = projection.inverse(dense[i] + cv::Point2d(0, 1)) - point;
                const double xx = dx.dot(dx), yy = dy.dot(dy), xy = dx.dot(dy);
                const double stretch =
                    std::sqrt(.5 * (xx + yy + std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)));
                expected.uncertainty =
                    std::max(expected.uncertainty, stretch * paper.uncertainty_px);
            }
        }
        int polls = 0;
        PipelineCallbacks callbacks;
        callbacks.cancelled = [&] {
            ++polls;
            return false;
        };
        const auto actual = measurePhysicalCrop(paper, projection, callbacks);
        const auto equal = [&](const PhysicalCropGeometry &value) {
            return value.flat == expected.flat && value.low == expected.low &&
                   value.high == expected.high && value.uncertainty == expected.uncertainty;
        };
        require(equal(actual) && polls > 10,
                "batched physical geometry changed sample order, values, bounds or uncertainty");
        for (const int stop : {1, 2, 4, 10, polls - 1, polls}) {
            int calls = 0;
            callbacks.cancelled = [&] { return ++calls == stop; };
            PreparedRenderPage prepared;
            prepared.residency = CacheResidency::track([] { return false; });
            bool canceled = false;
            try {
                cachedMeasurement(prepared, prepared.physical_geometry, [&] {
                    return measurePhysicalCrop(paper, projection, callbacks);
                });
            } catch (const OperationCancelled &) {
                canceled = true;
            }
            require(
                canceled && calls == stop && !prepared.physical_geometry,
                "canceled physical preparation published partial geometry or ignored cancellation");
            const auto retry = cachedMeasurement(prepared, prepared.physical_geometry, [&] {
                return measurePhysicalCrop(paper, projection);
            });
            require(equal(*retry), "physical preparation cancellation changed a subsequent retry");
        }
        callbacks.cancelled = [] { return true; };
        Options options;
        options.crop = "tight";
        bool canceled = false;
        try {
            classicCropCanvas({}, paper, projection, options, nullptr, callbacks);
        } catch (const OperationCancelled &) {
            canceled = true;
        }
        require(canceled, "uncached classic crop ignored physical preparation cancellation");
    }
    const PageProjection projection(unwarpedFit(size));
    for (const auto boundary :
         {std::vector<cv::Point2d>{{0, 0}, {4000000, 0}, {4000000, 10}, {0, 10}},
          std::vector<cv::Point2d>{{0, 0}, {600000, 0}, {600000, 600000}, {0, 600000}},
          std::vector<cv::Point2d>{{0, 0}, {1e300, 0}, {1e300, 10}, {0, 10}},
          std::vector<cv::Point2d>{
              {0, 0}, {std::numeric_limits<double>::quiet_NaN(), 0}, {10, 10}, {0, 10}}}) {
        auto excessive = paper;
        excessive.boundary = boundary;
        bool rejected = false;
        try {
            measurePhysicalCrop(excessive, projection);
        } catch (const PaperAreaNotFound &) {
            rejected = true;
        }
        require(rejected, "unbounded or nonfinite physical outline reached allocation/projection");
    }
    const auto tiny = measurePhysicalCrop(fullFrame({1, 1}), projection);
    require(tiny.flat.size() == 4 && tiny.low == tiny.high,
            "physical preparation limit changed one-pixel full-frame geometry");
}
void checkInteriorCropGrid() {
    const std::vector<cv::Point2d> boundary{{50, 0}, {100, 50}, {50, 100}, {0, 50}};
    const PhysicalCropGeometry geometry{boundary, {0, 0}, {100, 100}, .85};
    PaperOutline paper;
    paper.boundary = boundary;
    paper.confidence = 1.;
    paper.uncertainty_px = .85;
    const PageProjection projection(unwarpedFit({200, 200}));
    Canvas base;
    base.origin = {-1.125, -2.375};
    base.ppu = 3.25;
    base.yppu = 5.1;
    base.size = {400, 600};
    Options options;
    for (const std::string mode : {"tight", "loose"}) {
        options.crop = mode;
        const auto crop = cropCanvas(base, paper, projection, options, &geometry);
        require(crop.ppu == base.ppu && crop.yppu == base.yppu,
                "physical crop changed anisotropic sampling density");
        const auto offset = crop.origin - base.origin;
        require(std::abs(offset.x * base.ppu - std::round(offset.x * base.ppu)) < 1e-8 &&
                    std::abs(offset.y * base.yppu - std::round(offset.y * base.yppu)) < 1e-8,
                "physical crop moved off the established sample lattice");
        const auto first = crop.origin - cv::Point2d(.5 / crop.ppu, .5 / crop.yppu);
        const auto last = crop.origin + cv::Point2d((crop.size.width - .5) / crop.ppu,
                                                    (crop.size.height - .5) / crop.yppu);
        if (mode == "tight") {
            for (const auto point :
                 {first, last, cv::Point2d(first.x, last.y), cv::Point2d(last.x, first.y)})
                require(std::abs(point.x - 50) + std::abs(point.y - 50) <=
                            50 - 2 * geometry.uncertainty + 1e-7,
                        "tight output pixel footprint includes uncertain exterior paper");
            require(crop.crop.at("physical_page_area_retained").get<double>() < .5,
                    "tight crop failed to report unavoidable rotated-corner loss");
        } else {
            require(first.x <= -geometry.uncertainty && first.y <= -geometry.uncertainty &&
                        last.x >= 100 + geometry.uncertainty &&
                        last.y >= 100 + geometry.uncertainty,
                    "loose crop stopped enclosing the physical outline and its uncertainty");
            require(crop.crop.at("margin_flat") == geometry.uncertainty &&
                        crop.crop.at("uncertainty_flat") == geometry.uncertainty,
                    "loose crop did not use one measured uncertainty band");
        }
        options.extra_crop_margin = 17;
        const auto expanded = cropCanvas(base, paper, projection, options, &geometry);
        require(expanded.size == crop.size + cv::Size(34, 34) &&
                    cv::norm(expanded.origin - crop.origin +
                             cv::Point2d(17. / base.ppu, 17. / base.yppu)) < 1e-9,
                "tight/loose margin changed its final-pixel contract");
        require(expanded.crop_footprint == cv::Rect2d(first.x, first.y, crop.size.width / crop.ppu,
                                                      crop.size.height / crop.yppu),
                "expanded physical crop did not preserve its synthesis footprint");
        options.extra_crop_margin = 0;
    }
    options.crop = "loose";
    for (const double extent : {10., 1000.}) {
        for (const double uncertainty : {0., .1, 25.}) {
            const PhysicalCropGeometry measured{
                {{0, 0}, {extent, 0}, {extent, extent}, {0, extent}},
                {0, 0},
                {extent, extent},
                uncertainty};
            const auto crop = cropCanvas(base, paper, projection, options, &measured);
            const auto snapped = [&](double low, double origin, double density) {
                return origin + std::floor((low - origin) * density + 1e-5) / density;
            };
            require(crop.crop.at("margin_flat") == uncertainty &&
                        std::abs(crop.origin.x - snapped(-uncertainty, base.origin.x, base.ppu)) <
                            1e-10 &&
                        std::abs(crop.origin.y - snapped(-uncertainty, base.origin.y, base.yppu)) <
                            1e-10,
                    "loose crop added an unmeasured size floor or uncertainty multiplier");
        }
    }
    options.crop = "tight";
    const auto reference = cropCanvas(base, paper, projection, options, &geometry);
    const auto interior = measureInteriorCrop(geometry);
    int checkpoints = 0;
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&] { return ++checkpoints > 1; };
    const auto cached =
        cropCanvas(base, paper, projection, options, &geometry, &interior, callbacks);
    require(checkpoints == 1 && cached.origin == reference.origin && cached.size == reference.size,
            "prepared interior was recomputed or changed the crop");
    checkpoints = 0;
    bool cancelled = false;
    try {
        cropCanvas(base, paper, projection, options, &geometry, nullptr, callbacks);
    } catch (const OperationCancelled &) {
        cancelled = true;
    }
    require(cancelled, "interior crop swallowed pipeline cancellation");
    PreparedRenderPage prepared;
    prepared.residency = CacheResidency::track([] { return false; });
    auto &slot = prepared.interior_crop;
    checkpoints = 0;
    cancelled = false;
    try {
        cachedMeasurement(prepared, slot, [&] { return measureInteriorCrop(geometry, callbacks); });
    } catch (const OperationCancelled &) {
        cancelled = true;
    }
    require(cancelled && !slot, "canceled interior search published a partial cached result");
    const auto recovered =
        cachedMeasurement(prepared, slot, [&] { return measureInteriorCrop(geometry); });
    const auto reused = cachedMeasurement(prepared, slot, [&]() -> InteriorCrop {
        throw std::runtime_error("a completed interior search was recomputed");
    });
    require(recovered == reused && recovered->rectangle == interior.rectangle,
            "interior cache failed cancellation retry or immutable reuse");
    for (const cv::Point2d density : {cv::Point2d(.2, .25), cv::Point2d(1.3, 2.5)}) {
        auto changed = base;
        changed.ppu *= density.x;
        changed.yppu *= density.y;
        const auto crop = cropCanvas(changed, paper, projection, options, &geometry, &interior);
        require(crop.crop.at("interior_bounds_flat") == reference.crop.at("interior_bounds_flat") &&
                    crop.crop.at("interior_search_grid") ==
                        reference.crop.at("interior_search_grid"),
                "output scale/height changed the underlying physical crop");
    }
    auto huge = base;
    huge.ppu = huge.yppu = 1e20;
    bool rejected = false;
    try {
        cropCanvas(huge, paper, projection, options, &geometry);
    } catch (const ExportTooLarge &) {
        rejected = true;
    }
    require(rejected, "physical crop bypassed the canvas dimension limit");
    options.crop = "tight";
    auto tiny = base;
    tiny.ppu = tiny.yppu = 1.;
    const std::vector<cv::Point2d> narrow{{0, 0}, {.4, 0}, {.4, 5}, {0, 5}};
    const PhysicalCropGeometry narrow_geometry{narrow, {0, 0}, {.4, 5}, 0};
    rejected = false;
    try {
        cropCanvas(tiny, paper, projection, options, &narrow_geometry);
    } catch (const PaperAreaNotFound &) {
        rejected = true;
    }
    require(rejected, "subpixel physical page was not reported as unavailable crop geometry");
    const std::vector<cv::Point2d> crossed{{0, 0}, {10, 10}, {0, 10}, {10, 0}};
    const PhysicalCropGeometry crossed_geometry{crossed, {0, 0}, {10, 10}, 0};
    const auto crossed_crop = cropCanvas(base, paper, projection, options, &crossed_geometry);
    const auto first = crossed_crop.origin - cv::Point2d(.5 / base.ppu, .5 / base.yppu);
    const auto last =
        crossed_crop.origin + cv::Point2d((crossed_crop.size.width - .5) / base.ppu,
                                          (crossed_crop.size.height - .5) / base.yppu);
    require(last.y <= 5 || first.y >= 5,
            "crossed physical contour bridged the exterior between filled lobes");
    for (const auto point :
         {first, last, cv::Point2d(first.x, last.y), cv::Point2d(last.x, first.y)}) {
        const double left = std::min(point.y, 10 - point.y);
        require(point.y >= 0 && point.y <= 10 && point.x >= left && point.x <= 10 - left,
                "crossed physical contour crop entered exterior background");
    }
    require(crossed_crop.crop.at("physical_page_area_retained").get<double>() <= .25,
            "crossed physical contour reported a signed rather than filled support area");
    auto frame = fullFrame({1, 1});
    tiny.size = {1, 1};
    const auto unchanged = cropCanvas(tiny, frame, projection, options, &narrow_geometry);
    require(unchanged.size == tiny.size && unchanged.origin == tiny.origin,
            "full-frame one-pixel image lost its no-op crop behavior");
}
void checkClippedPaperAndSeparateLeaves() {
    const cv::Size size(1000, 800);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(40));
    cv::rectangle(image, {0, 45}, {970, 799}, cv::Scalar::all(230), cv::FILLED);
    cv::line(image, {500, 45}, {500, 799}, cv::Scalar::all(65), 3);
    cv::putText(image, "A", {120, 175}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar::all(0), 3);
    cv::putText(image, "B", {720, 655}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar::all(0), 3);
    auto left = unwarpedFit(size).model;
    auto right = left;
    auto region = [&](PageModel &model, int x0, int x1) {
        auto low = model.inverse({double(x0 + 70), 140.});
        auto high = model.inverse({double(x1 - 70), 710.});
        model.music_bounds = {low.x, low.y, high.x, high.y};
        model.diagnostics["source_region"] = {x0, 0, x1, size.height};
    };
    region(left, 0, 500);
    region(right, 500, 1000);
    const auto left_paper = detectPhysicalPage(image, left, {right});
    const auto right_paper = detectPhysicalPage(image, right, {left});
    for (const auto point : left_paper.boundary)
        require(point.x < 510., "left physical outline crossed into its facing leaf");
    for (const auto point : right_paper.boundary)
        require(point.x > 490., "right physical outline crossed into its facing leaf");
    const auto left_ink = detectPrintedContent(image, left_paper);
    const auto right_ink = detectPrintedContent(image, right_paper);
    require(!left_ink.boundary.empty() && !right_ink.boundary.empty(),
            "one facing page lost its content");
    for (const auto point : left_ink.boundary)
        require(point.x < 510., "left content crop included right-page ink");
    for (const auto point : right_ink.boundary)
        require(point.x > 490., "right content crop included left-page ink");
}
void checkFeaturelessGutter() {
    const cv::Size size(2500, 1700);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(40));
    cv::rectangle(image, {90, 110}, {2410, 1590}, cv::Scalar::all(232), cv::FILLED);
    for (int staff = 0; staff < 8; ++staff)
        for (int line = 0; line < 5; ++line) {
            const int y = 230 + staff * 160 + line * 12;
            cv::line(image, {260, y}, {1080, y}, cv::Scalar::all(30), 2);
        }
    auto music = unwarpedFit(size).model;
    const auto low = music.inverse({260., 230.}), high = music.inverse({1080., 1398.});
    music.music_bounds = {low.x, low.y, high.x, high.y};
    music.diagnostics["mode"] = "music";
    auto blank = unwarpedFit(size).model;
    const auto inner = blank.inverse({1250. + 1250. * .2, 1700. * .2}),
               outer = blank.inverse({1250. + 1250. * .8, 1700. * .8});
    blank.music_bounds = {inner.x, inner.y, outer.x, outer.y};
    blank.diagnostics["mode"] = "passthrough";
    const auto page = detectPhysicalPage(image, music, {blank});
    require(page.diagnostics.value("method", "") ==
                "observed paper foreground and physical binding",
            "a featureless gutter cost the page its measured outline");
    const auto &bindings = page.diagnostics.at("bindings");
    require(bindings.size() == 1 && bindings[0].at("side") == "right" &&
                bindings[0].value("trigger", "") == "midline of the gap between facing pages",
            "the page was not ended in the gap toward its facing page");
    double left = size.width, right = 0., top = size.height, bottom = 0.;
    for (const auto &point : page.boundary) {
        left = std::min(left, point.x);
        right = std::max(right, point.x);
        top = std::min(top, point.y);
        bottom = std::max(bottom, point.y);
    }
    require(std::abs(right - 1290.) < 12., "the featureless gutter was not divided at its middle");
    require(std::abs(left - 90.) < 6. && std::abs(top - 110.) < 6. && std::abs(bottom - 1590.) < 6.,
            "the page beside a featureless gutter lost its observed sides");
    music.diagnostics["source_region"] = {0, 0, 1250, size.height};
    blank.diagnostics["source_region"] = {1250, 0, size.width, size.height};
    for (const auto &[target, other, side] :
         {std::tuple{music, blank, "right"}, std::tuple{blank, music, "left"}}) {
        const auto divided = detectPhysicalPage(image, target, {other});
        const auto &cuts = divided.diagnostics.at("bindings");
        require(divided.diagnostics.value("method", "") ==
                        "observed paper foreground and physical binding" &&
                    cuts.size() == 1 && cuts[0].at("side") == side &&
                    cuts[0].value("trigger", "") == "side of the page's region of the spread",
                "a page of a divided spread was not ended at its region");
        require(std::abs(innerEdge(divided, side, size.width) - 1250.) < 6.,
                "a featureless gutter was not divided where the spread was");
    }
}
PageModel spreadPage(cv::Size size, double left, double right) {
    auto model = unwarpedFit(size).model;
    const auto low = model.inverse({left, 200.}), high = model.inverse({right, 1298.});
    model.music_bounds = {low.x, low.y, high.x, high.y};
    model.diagnostics["mode"] = "music";
    return model;
}
void drawSpreadStaves(cv::Mat &image) {
    for (int staff = 0; staff < 8; ++staff)
        for (int line = 0; line < 5; ++line) {
            const int y = 200 + staff * 150 + line * 12;
            cv::line(image, {250, y}, {1350, y}, cv::Scalar::all(30), 2);
            cv::line(image, {1650, y}, {2750, y}, cv::Scalar::all(30), 2);
        }
}
void checkBraceBesideGutter() {
    const cv::Size size(3000, 2000);
    const auto left = spreadPage(size, 250., 1350.), right = spreadPage(size, 1650., 2750.);
    for (const int gutter : {0, 1, 2, 3}) {
        cv::Mat image(size, CV_8UC3, cv::Scalar::all(40));
        cv::rectangle(image, {100, 80, 2800, 1840}, cv::Scalar::all(230), cv::FILLED);
        if (gutter == 1)
            cv::line(image, {1500, 80}, {1500, 1919}, cv::Scalar::all(205), 3);
        if (gutter == 2)
            for (int x = 1350; x <= 1650; ++x)
                cv::line(
                    image, {x, 80}, {x, 1919},
                    cv::Scalar::all(230. - 40. * std::exp(-.5 * std::pow((x - 1500) / 30., 2))), 1);
        if (gutter == 3)
            cv::line(image, {1500, 80}, {1500, 1919}, cv::Scalar::all(120), 3);
        drawSpreadStaves(image);
        for (int system = 0; system < 4; ++system)
            cv::rectangle(image, {1600, 200 + system * 300, 6, 198}, cv::Scalar::all(30),
                          cv::FILLED);
        for (const auto &[target, other, side] :
             {std::tuple{left, right, "right"}, std::tuple{right, left, "left"}}) {
            const auto page = detectPhysicalPage(image, target, {other});
            require(page.diagnostics.value("method", "") ==
                        "observed paper foreground and physical binding",
                    "a page facing a braced page lost its measured outline");
            const auto &bindings = page.diagnostics.at("bindings");
            require(bindings.size() == 1 && bindings[0].at("side") == side &&
                        bindings[0].contains("print_passed_over"),
                    "a page facing a braced page was not ended toward it, past the brace");
            if (gutter == 0)
                require(bindings[0].value("trigger", "") ==
                                "midline of the gap between facing pages" &&
                            page.uncertainty_px < 10.,
                        "a featureless gutter beside a brace was not divided in the gap, "
                        "uncertain on that side alone");
            else
                require(!bindings[0].contains("trigger"),
                        "a gutter running through the margins was not measured as the binding");
            require(std::abs(innerEdge(page, side, size.width) - 1500.) < 6.,
                    "a page's paper did not end at the gutter");
        }
        if (gutter != 0)
            continue;
        for (const double division : {1500., 1620.}) {
            auto left_region = left, right_region = right;
            left_region.diagnostics["source_region"] = {0., 0., division, double(size.height)};
            right_region.diagnostics["source_region"] = {division, 0., double(size.width),
                                                         double(size.height)};
            for (const auto &[target, other, side] :
                 {std::tuple{left_region, right_region, "right"},
                  std::tuple{right_region, left_region, "left"}}) {
                const auto page = detectPhysicalPage(image, target, {other});
                const auto &bindings = page.diagnostics.at("bindings");
                require(bindings.size() == 1 &&
                            bindings[0].value("trigger", "") ==
                                (division == 1500. ? "side of the page's region of the spread"
                                                   : "midline of the gap between facing pages"),
                        "a page divided from a braced page did not keep the brace with it");
                require(std::abs(innerEdge(page, side, size.width) - 1500.) < 6.,
                        "a page divided past a brace did not end at the gutter");
            }
        }
    }
}
void checkDarkerFacingLeaf() {
    const cv::Size size(3000, 2000);
    const auto left = spreadPage(size, 250., 1350.), right = spreadPage(size, 1650., 2750.);
    for (const int channels : {1, 3})
        for (const int tone : {120, 150}) {
            cv::Mat image(size, channels == 3 ? CV_8UC3 : CV_8U, cv::Scalar::all(30));
            cv::rectangle(image, {100, 80, 1400, 1840}, cv::Scalar::all(tone), cv::FILLED);
            cv::rectangle(image, {1500, 80, 1400, 1840}, cv::Scalar::all(235), cv::FILLED);
            cv::line(image, {1500, 80}, {1500, 1919}, cv::Scalar::all(20), 3);
            drawSpreadStaves(image);
            for (const bool facing : {true, false}) {
                const auto page = facing ? detectPhysicalPage(image, left, {right})
                                         : detectPhysicalPage(image, left);
                require(page.diagnostics.value("method", "") ==
                                "observed paper foreground and physical binding" &&
                            !page.content_boundary.empty(),
                        "a leaf darker than the leaf facing it lost its measured outline");
                double low = size.width, high = 0., top = size.height, bottom = 0.;
                for (const auto &point : page.boundary) {
                    low = std::min(low, point.x);
                    high = std::max(high, point.x);
                    top = std::min(top, point.y);
                    bottom = std::max(bottom, point.y);
                }
                require(std::abs(low - 100.) < 6. && std::abs(high - 1500.) < 6. &&
                            std::abs(top - 80.) < 6. && std::abs(bottom - 1919.) < 6.,
                        "a leaf darker than the leaf facing it was not measured to its edges");
            }
        }
}
void checkPassthroughCropScale() {
    Document document;
    document.image.bgr = cv::Mat(1600, 1200, CV_8UC3, cv::Scalar::all(255));
    document.analysis_bgr = cv::Mat(800, 600, CV_8UC3, cv::Scalar::all(255));
    cv::cvtColor(document.analysis_bgr, document.gray, cv::COLOR_BGR2GRAY);
    document.analysis_scale = .5;
    document.pages.push_back(unwarpedFit(document.gray.size()));
    document.assessment = {{"action", "passthrough"}, {"reason", "blank"}};
    for (const int width : {0, 380}) {
        RenderOptions options;
        options.width = width ? std::optional<int>(width) : std::nullopt;
        options.scale = 1.3;
        options.height = 1.2;
        const auto original = planCanvas(document, 0, options);
        for (const std::string mode : {"tight", "loose", "content"}) {
            options.crop = mode;
            const auto crop = planCanvas(document, 0, options);
            require(crop.ppu == original.ppu && crop.yppu == original.yppu,
                    "blank/sparse automatic crop changed passthrough sampling");
            if (mode != "content")
                require(crop.size == original.size,
                        "full-frame physical crop changed passthrough dimensions");
        }
    }
}
struct OutlinedPage {
    Document document;
    std::shared_ptr<PaperOutline> paper = std::make_shared<PaperOutline>();
    std::shared_ptr<PreparedRenderPage> prepared;
    OutlinedPage(cv::Size size, const std::vector<cv::Point> &outline, double uncertainty = 2.,
                 int brightness = 235) {
        document.image.bgr = cv::Mat(size, CV_8UC3, cv::Scalar::all(brightness));
        document.analysis_bgr = document.image.bgr;
        cv::cvtColor(document.analysis_bgr, document.gray, cv::COLOR_BGR2GRAY);
        document.analysis_scale = 1.;
        document.pages.push_back(unwarpedFit(size));
        document.assessment = {{"action", "passthrough"}, {"reason", "identity fixture"}};
        document.render_cache = makeDocumentRenderCache();
        for (const auto point : outline)
            paper->boundary.emplace_back(point);
        paper->confidence = 1.;
        paper->uncertainty_px = uncertainty;
        prepared = preparedPage(*document.render_cache, document, 0);
        prepared->paper = paper;
    }
    void draw(const std::function<void(cv::Mat &)> &painter) {
        painter(document.image.bgr);
        document.analysis_bgr = document.image.bgr;
        cv::cvtColor(document.analysis_bgr, document.gray, cv::COLOR_BGR2GRAY);
    }
    Canvas plan(const std::string &crop, int extra = 0, int turn = 0) {
        RenderOptions options;
        options.layer_crops = false;
        options.crop = crop;
        options.extra_crop_margin = extra;
        options.quarter_turns = turn;
        return planCanvas(document, 0, options);
    }
};
cv::Rect2d canvasBounds(const Canvas &canvas, const PageProjection &projection) {
    const auto size = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
    const auto low = projection.forward(canvas.origin);
    const auto high =
        projection.forward(canvas.origin + cv::Point2d((size.width - 1) / canvas.ppu,
                                                       (size.height - 1) / canvas.yppu));
    return {low, high};
}
void checkTightPhotographCoverage() {
    const cv::Size size(740, 960);
    for (double tilt : {-.105, .071}) {
        OutlinedPage fixture(size, {{0, 0}, {739, 0}, {739, 959}, {0, 959}}, 0.);
        auto &doc = fixture.document;
        auto &model = doc.pages.front().model;
        model.axis_tilt = tilt;
        model.diagnostics["mode"] = "music";
        model.music_bounds = {-255., -380., 255., 313.};
        model.rebuild();
        doc.render_cache = makeDocumentRenderCache();
        auto prepared = preparedPage(*doc.render_cache, doc, 0);
        prepared->paper = fixture.paper;
        const PageProjection projection(doc.pages.front());
        fixture.draw([&](cv::Mat &image) {
            for (int y = -380; y < 380; y += 95) {
                StaffTrace trace;
                trace.confidence = 1.;
                const auto left = projection.forward({-255., double(y + 14)});
                const auto right = projection.forward({255., double(y + 14)});
                for (int x = cvCeil(left.x) + 4; x < cvFloor(right.x) - 3; x += 8) {
                    trace.x.push_back(x);
                    std::array<double, 5> lines{};
                    for (int i = 0; i < 5; ++i) {
                        const double flat = y + 7 * i;
                        auto a = projection.forward({-255., flat});
                        auto b = projection.forward({255., flat});
                        lines[i] = a.y + (x - a.x) * (b.y - a.y) / (b.x - a.x);
                    }
                    trace.y.push_back(lines);
                }
                doc.pages.front().staves.push_back(std::move(trace));
                for (int line = 0; line < 5; ++line) {
                    double at = y + 7 * line;
                    cv::line(image, projection.forward({-255., at}), projection.forward({255., at}),
                             cv::Scalar::all(32), 1);
                }
                for (int x = -220; x < 240; x += 36)
                    cv::circle(
                        image,
                        projection.forward({double(x), double(y + 7 * ((x + 220) / 36 % 4))}), 4,
                        cv::Scalar::all(18), cv::FILLED);
            }
        });
        const auto whole = planCanvas(doc, 0);
        for (bool layers : {false, true}) {
            RenderOptions options;
            options.crop = "tight";
            options.layer_crops = layers;
            options.quarter_turns = layers ? 1 : 0;
            const auto canvas = planCanvas(doc, 0, options);
            auto kept = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
            const auto end = canvas.origin + cv::Point2d((kept.width - 1) / canvas.ppu,
                                                         (kept.height - 1) / canvas.yppu);
            require(canvas.crop_failure_code.empty() && kept.area() < whole.size.area() &&
                        canvas.origin.x <= -255 && canvas.origin.y <= -380 && end.x >= 255 &&
                        end.y >= 313,
                    "Tight lost a staff or kept the rotated frame");
            options.crop_background = "transparent";
            const auto preview = renderPreview(doc, 0, options, {300, 300});
            require(!preview.bgr.empty() &&
                        (preview.alpha.empty() || cv::countNonZero(preview.alpha != 255) == 0),
                    "Transparent pixels in the tilted Tight preview");
            const auto inside = [&](int x, int y) {
                const auto p = projection.forward(canvas.origin +
                                                  cv::Point2d(x / canvas.ppu, y / canvas.yppu));
                require(p.x >= -1e-5 && p.y >= -1e-5 && p.x <= size.width - 1. + 1e-5 &&
                            p.y <= size.height - 1. + 1e-5,
                        "Tight retained a corner outside the source");
            };
            for (int x = 0; x < kept.width; ++x) {
                inside(x, 0);
                inside(x, kept.height - 1);
            }
            for (int y = 1; y < kept.height - 1; ++y) {
                inside(0, y);
                inside(kept.width - 1, y);
            }
        }
    }
}

void checkReversedPrint() {
    OutlinedPage page({1200, 1650}, {}, 0., 0);
    page.draw([](cv::Mat &image) {
        for (int y : {148, 390, 920, 1410})
            cv::putText(image, "Concert", {80, y}, cv::FONT_HERSHEY_SIMPLEX, 4.,
                        cv::Scalar::all(255), 8);
        cv::putText(image, "Co.", {980, 1530}, cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar::all(255),
                    3);
        cv::threshold(image, image, 127., 255., cv::THRESH_BINARY);
    });
    page.prepared->paper.reset();
    const auto ink = cv::boundingRect(page.document.gray);
    require(bilevelPixels(page.document.image.bgr) && ink.br().y > 1500,
            "the reversed scan needs a separate bilevel imprint");
    RenderOptions options;
    options.layer_crops = true;
    for (const std::string mode : {"content", "tight", "loose"}) {
        for (int extra : {0, 13}) {
            options.crop = mode;
            options.extra_crop_margin = extra;
            const auto result = planCanvas(page.document, 0, options);
            const auto classic = page.plan(mode, extra);
            require(result.crop.value("light_print_scan", false) && result.size == classic.size &&
                        result.origin == classic.origin && !result.crop.contains("evidence"),
                    "the crop reinterpreted reversed lettering as a pale page");
            const auto box = canvasBounds(result, PageProjection(page.document.pages[0]));
            require(box.x <= ink.x + 1e-5 && box.y <= ink.y + 1e-5 &&
                        box.br().x >= ink.br().x - 1.00001 && box.br().y >= ink.br().y - 1.00001,
                    "the small reversed imprint was clipped");
        }
    }
}
void checkClassicTightAndLoose() {
    const cv::Size size(320, 280);
    const std::vector<cv::Point> outline{{80, 20},  {280, 20}, {280, 220}, {80, 220},
                                         {80, 140}, {20, 140}, {20, 100},  {80, 100}};
    OutlinedPage page(size, outline);
    const auto &prepared = page.prepared;
    const PageProjection projection(page.document.pages[0]);
    const auto physical = measurePhysicalCrop(*page.paper, projection);
    for (const int extra : {0, 17})
        for (const int turn : {0, 1, 2, 3}) {
            RenderOptions options;
            options.scale = 1.3;
            options.layer_crops = false;
            const auto base = planCanvas(page.document, 0, options);
            options.crop = "loose";
            options.extra_crop_margin = extra;
            options.quarter_turns = turn;
            const auto actual = planCanvas(page.document, 0, options);
            const double margin = physical.uncertainty;
            const auto low = physical.low - cv::Point2d(margin, margin);
            const auto high = physical.high + cv::Point2d(margin, margin);
            Canvas expected = base;
            expected.origin = low;
            expected.size = {int(std::ceil((high.x - low.x) * base.ppu - 1e-5) + 1),
                             int(std::ceil((high.y - low.y) * base.yppu - 1e-5) + 1)};
            if (extra) {
                expected.origin -= cv::Point2d(extra / base.ppu, extra / base.yppu);
                expected.size += cv::Size(2 * extra, 2 * extra);
            }
            expected = rotatedCanvas(expected, turn);
            require(actual.origin == expected.origin && actual.size == expected.size &&
                        actual.ppu == expected.ppu && actual.yppu == expected.yppu,
                    "the Loose crop is not the outline's bounding box plus its uncertainty");
            require(actual.crop.at("margin_flat") == margin &&
                        actual.crop.at("algorithm") ==
                            "physical outline bounding box plus uncertainty" &&
                        !actual.crop.contains("content_constraint") && actual.warnings.empty(),
                    "the Loose crop acquired constraints or warnings");
        }
    require(!prepared->classic_interior_crop && !prepared->interior_crop,
            "the Loose crop measured an interior rectangle");
    const auto tight = page.plan("tight");
    const auto bounds = canvasBounds(tight, projection);
    require(tight.crop.at("algorithm") == "maximum interior rectangle with uncertainty guard" &&
                !tight.crop.contains("enclosing_because") && tight.warnings.empty(),
            "the Tight crop of a notched outline is not its interior rectangle");
    require(bounds.x >= 80. && bounds.y >= 20. && bounds.br().x <= 280. && bounds.br().y <= 220. &&
                bounds.width >= 190. && bounds.height >= 190.,
            ("the Tight crop's interior rectangle is not the square without the notch: " +
             described(bounds))
                .c_str());
    require(prepared->classic_interior_crop && !prepared->interior_crop,
            "the classic Tight crop did not keep its own interior measurement");
    const auto repeated = page.plan("tight");
    require(repeated.origin == tight.origin && repeated.size == tight.size,
            "the classic Tight crop is not reproducible from the cache");
    OutlinedPage ell(size, {{20, 20}, {300, 20}, {300, 80}, {80, 80}, {80, 260}, {20, 260}});
    const auto enclosing = ell.plan("tight");
    const auto ell_bounds = canvasBounds(enclosing, PageProjection(ell.document.pages[0]));
    require(enclosing.crop.at("algorithm") == "physical outline bounding box" &&
                enclosing.crop.value("enclosing_because", "") ==
                    "the rectangle inside the paper would keep less than 70% of it" &&
                std::abs(ell_bounds.x - 20.) < 1e-6 && std::abs(ell_bounds.y - 20.) < 1e-6 &&
                std::abs(ell_bounds.br().x - 300.) < 1e-6 &&
                std::abs(ell_bounds.br().y - 260.) < 1e-6,
            "an L of paper was not enclosed whole by its Tight crop");
    OutlinedPage lettered(size, outline);
    lettered.draw([](cv::Mat &image) {
        cv::putText(image, "note", {24, 126}, cv::FONT_HERSHEY_SIMPLEX, .5, cv::Scalar::all(20), 1);
        cv::putText(image, "The first line of text", {100, 50}, cv::FONT_HERSHEY_SIMPLEX, .5,
                    cv::Scalar::all(20), 1);
    });
    const auto held = lettered.plan("tight");
    require(held.crop.at("algorithm") == "physical outline bounding box" &&
                held.crop.value("enclosing_because", "") ==
                    "no rectangle inside the paper holds all of its marks" &&
                held.warnings.empty(),
            "print in a notch and in the square did not make the Tight crop enclose both");
    OutlinedPage noted(size, outline);
    noted.draw([](cv::Mat &image) {
        cv::putText(image, "note", {24, 126}, cv::FONT_HERSHEY_SIMPLEX, .5, cv::Scalar::all(20), 1);
    });
    const auto noted_tight = noted.plan("tight");
    const auto noted_bounds = canvasBounds(noted_tight, PageProjection(noted.document.pages[0]));
    require(noted_tight.crop.value("algorithm", "") == "physical outline bounding box" &&
                noted_tight.crop.value("enclosing_because", "") ==
                    "no rectangle inside the paper holds all of its marks" &&
                std::abs(noted_bounds.x - 20.) < 1e-6 && std::abs(noted_bounds.y - 20.) < 1e-6 &&
                std::abs(noted_bounds.br().x - 280.) < 1e-6 &&
                std::abs(noted_bounds.br().y - 220.) < 1e-6,
            ("print in the notch alone, which only a strip could hold, did not make the Tight "
             "crop enclose the paper: " +
             described(noted_bounds) + " by " + noted_tight.crop.value("algorithm", ""))
                .c_str());

    Document &document = page.document;
    auto layers = std::make_shared<LayerMeasurements>();
    layers->outline = outline;
    layers->labels = cv::Mat(size, CV_8U, cv::Scalar(int(Layer::Background)));
    cv::fillPoly(layers->labels, std::vector<std::vector<cv::Point>>{outline},
                 cv::Scalar(int(Layer::Page)));
    prepared->layers = layers;
    auto content = std::make_shared<PreparedContentCrop>();
    content->content.boundary = {{32, 112}, {39, 123}, {232, 112}, {239, 123}};
    content->geometry = measureContentCrop(content->content, projection, 1.);
    prepared->layer_content[1] = content;
    RenderOptions options;
    options.crop = "tight";
    options.layer_crops = false;
    const auto classic = planCanvas(document, 0, options);
    options.layer_crops = true;
    const auto interior = planCanvas(document, 0, options);
    const auto layer_bounds = canvasBounds(interior, projection);
    require(
        interior.crop.at("algorithm") == "maximum interior rectangle with uncertainty guard" &&
            interior.crop.contains("protected_content_bounds_flat") &&
            interior.crop.value("content_conflict", false) &&
            interior.crop.value("reaches_beyond_page", false) && interior.warnings.size() == 1 &&
            layer_bounds.x <= 33. && layer_bounds.br().x >= 238. && classic.warnings.empty() &&
            prepared->interior_crop && prepared->interior_crop != prepared->classic_interior_crop,
        "the layer Tight policy did not keep its own interior measurement");
    options.layer_crops = false;
    prepared->interior_crop.reset();
    const auto again = planCanvas(document, 0, options);
    require(again.origin == classic.origin && again.size == classic.size &&
                again.crop == classic.crop && !prepared->interior_crop,
            "layer cropping contaminated the cached classic crop contract");
}
void checkBlankHintsAndRuledPaper() {
    const cv::Size size(800, 1100);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(235));
    cv::rectangle(image, {390, 700}, {392, 702}, cv::Scalar::all(90), cv::FILLED);
    require(detectPrintedContent(image, fullFrame(size), true).boundary.empty(),
            "blank-page hint retained an isolated dust speck");
    for (int letter = 0; letter < 6; ++letter)
        cv::rectangle(image, {260 + letter * 15, 180}, {267 + letter * 15, 194},
                      cv::Scalar::all(216), 1);
    require(!detectPrintedContent(image, fullFrame(size), true).boundary.empty(),
            "blank-page hint discarded a faint compact stamp");
    image.setTo(cv::Scalar::all(255));
    for (int staff = 0; staff < 9; ++staff)
        for (int line = 0; line < 5; ++line)
            cv::line(image, {70, 90 + staff * 110 + line * 8}, {730, 90 + staff * 110 + line * 8},
                     cv::Scalar::all(0), 1);
    const auto ruled = detectPrintedContent(image, fullFrame(size));
    int top = image.rows, bottom = 0;
    for (auto point : ruled.boundary) {
        top = std::min(top, cvRound(point.y));
        bottom = std::max(bottom, cvRound(point.y));
    }
    require(top == 90 && bottom == 1002, "content crop removed peripheral blank staves");
}
void checkPhotographicFlecksAndBinding() {
    const cv::Size size(800, 1100);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(235));
    cv::putText(image, "TITLE", {260, 270}, cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar::all(20), 2);
    cv::rectangle(image, {640, 900}, {641, 901}, cv::Scalar::all(130), cv::FILLED);
    cv::rectangle(image, {190, 650}, {191, 651}, cv::Scalar::all(0), cv::FILLED);
    const auto content = detectPrintedContent(image, fullFrame(size));
    bool isolated_black_mark = false;
    for (auto point : content.boundary) {
        require(point.y < 800., "isolated photographic fleck enlarged content crop");
        isolated_black_mark = isolated_black_mark || point.y == 650.;
    }
    require(isolated_black_mark, "isolated high-contrast printed point disappeared");

    image.setTo(cv::Scalar::all(235));
    for (int y = 150; y < 1030; y += 25) {
        const int x = 85 + cvRound(.000025 * (y - 550) * (y - 550));
        cv::line(image, {x, y}, {x + 1, y + 7}, cv::Scalar::all(200), 1);
    }
    require(detectPrintedContent(image, fullFrame(size), true).boundary.empty(),
            "broken peripheral binding was mistaken for a printed stamp");

    image.setTo(cv::Scalar::all(235));
    for (int letter = 0; letter < 6; ++letter)
        cv::rectangle(image, {260 + letter * 15, 180}, {267 + letter * 15, 194},
                      cv::Scalar::all(216), 1);
    cv::rectangle(image, {80, 1084}, {109, 1090}, cv::Scalar::all(70), 1);
    auto paper = fullFrame(size);
    paper.diagnostics["frame_filled"] = false;
    paper.boundary = {{3., 3.}, {797., 3.}, {797., 1096.}, {3., 1096.}};
    const auto stamp = detectPrintedContent(image, paper, true);
    require(!stamp.boundary.empty(), "faint stamp disappeared beside a book-edge fragment");
    for (auto point : stamp.boundary)
        require(point.y < 300., "book-edge fragment enlarged the faint-stamp crop");
}
void checkLightLettering() {
    cv::Mat image(500, 400, CV_8UC3, cv::Scalar::all(35));
    cv::putText(image, "TITLE", {80, 200}, cv::FONT_HERSHEY_SIMPLEX, 1.5, cv::Scalar::all(235), 2);
    const auto content = detectPrintedContent(image, fullFrame(image.size()));
    require(!content.boundary.empty() && content.diagnostics.at("ink_polarity") == "light",
            "light lettering on dark paper disappeared");
    cv::Mat cover(1150, 950, CV_8UC3, cv::Scalar::all(40));
    for (int y : {220, 370, 500})
        cv::putText(cover, "VOLUME", {350, y}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar::all(240),
                    4);
    for (int x : {749, 795, 841, 887})
        cv::putText(cover, "Y", {x, 800}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar::all(220), 1);
    cv::line(cover, {941, 190}, {941, 240}, cv::Scalar::all(210), 2);
    auto sheet = fullFrame(cover.size());
    sheet.boundary = {{3, 3}, {946, 3}, {946, 1146}, {3, 1146}};
    sheet.diagnostics["frame_filled"] = false;
    const auto title = detectPrintedContent(cover, sheet);
    double right = 0.;
    for (const auto &p : title.boundary)
        right = std::max(right, p.x);
    require(right > 910 && right < 936, "thin final letter confused with a margin streak");
    image.setTo(cv::Scalar(55, 65, 75));
    cv::putText(image, "TITLE", {80, 200}, cv::FONT_HERSHEY_SIMPLEX, 1.5, cv::Scalar::all(10), 2);
    const auto dark_print = detectPrintedContent(image, fullFrame(image.size()));
    require(!dark_print.boundary.empty() && dark_print.diagnostics.at("ink_polarity") == "dark",
            "black lettering on dark brown paper was inverted");
}
void checkColoredForegroundOnDesk() {
    const cv::Size size(800, 1100);
    for (const auto color : {cv::Scalar(215, 225, 235), cv::Scalar(65, 75, 85)}) {
        cv::Mat image(size, CV_8UC3, cv::Scalar(60, 140, 210));
        cv::rectangle(image, {120, 140}, {690, 970}, color, cv::FILLED);
        auto model = unwarpedFit(size).model;
        const auto top = model.inverse({220., 220.});
        const auto bottom = model.inverse({590., 890.});
        model.music_bounds = {top.x, top.y, bottom.x, bottom.y};
        const auto bounds = outlineBounds(detectPhysicalPage(image, model));
        require(bounds.x >= 115 && bounds.y >= 135 && bounds.br().x <= 696 && bounds.br().y <= 976,
                "physical crop selected the coloured desk around its seeded page");
    }
}
void checkFaintEdgeOnLightBackground() {
    const cv::Size size(1000, 1300);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(232));
    cv::rectangle(image, {150, 150}, {850, 1150}, cv::Scalar::all(222), cv::FILLED);
    cv::rectangle(image, {150, 150}, {850, 1150}, cv::Scalar::all(165), 2);
    for (int staff = 0; staff < 6; ++staff)
        for (int line = 0; line < 5; ++line) {
            const int y = 300 + staff * 140 + line * 12;
            cv::line(image, {250, y}, {750, y}, cv::Scalar::all(40), 2);
        }
    cv::putText(image, "SCENA PRIMA", {330, 245}, cv::FONT_HERSHEY_SIMPLEX, 1.2,
                cv::Scalar::all(30), 3);
    auto model = unwarpedFit(size).model;
    const auto top = model.inverse({250., 300.});
    const auto bottom = model.inverse({750., 1048.});
    model.music_bounds = {top.x, top.y, bottom.x, bottom.y};
    const auto page = detectPhysicalPage(image, model);
    const auto bounds = outlineBounds(page);
    require(std::abs(bounds.x - 150) < 12 && std::abs(bounds.y - 150) < 12 &&
                std::abs(bounds.br().x - 851) < 12 && std::abs(bounds.br().y - 1151) < 12,
            "a page on an equally light background was not ended at its edge line");
    require(!page.diagnostics.value("frame_filled", true),
            "a page on an equally light background was taken to fill the frame");
}
double outlineArea(const PaperOutline &page) {
    std::vector<cv::Point2f> boundary(page.boundary.begin(), page.boundary.end());
    return boundary.size() >= 3 ? cv::contourArea(boundary) : 0.;
}
cv::Mat underFallingLight(cv::Mat image) {
    for (int y = 0; y < image.rows; ++y)
        image.row(y) *= 1. - .4 * y / (image.rows - 1.);
    return image;
}
void checkRuledPageUnderFallingLight() {
    const cv::Size size(1500, 2000);
    cv::Mat image(size, CV_8UC3, cv::Scalar(140, 150, 155));
    const cv::Rect sheet({70, 60}, cv::Point(1430, 1940));
    cv::rectangle(image, sheet, cv::Scalar(200, 215, 222), cv::FILLED);
    for (int staff = 0; staff < 17; ++staff) {
        const int top = 120 + staff * 105;
        for (int line = 0; line < 5; ++line)
            cv::line(image, {95, top + line * 11}, {1405, top + line * 11}, cv::Scalar(85, 95, 100),
                     2);
        for (int x = 95; x <= 1405; x += 218)
            cv::line(image, {x, top}, {x, top + 44}, cv::Scalar(60, 65, 70), 3);
    }
    underFallingLight(image);
    auto model = unwarpedFit(size).model;
    const auto top = model.inverse({95., 120.});
    const auto bottom = model.inverse({1405., 1848.});
    model.music_bounds = {top.x, top.y, bottom.x, bottom.y};
    const auto page = detectPhysicalPage(image, model);
    const auto bounds = outlineBounds(page);
    require(std::abs(bounds.x - sheet.x) < 12 && std::abs(bounds.y - sheet.y) < 12 &&
                std::abs(bounds.br().x - sheet.br().x) < 12 &&
                std::abs(bounds.br().y - sheet.br().y) < 12,
            "a ruled page in fading light did not keep its edges");
    require(outlineArea(page) > .97 * sheet.area(),
            "a ruled page in fading light was cut along its staff lines");
}
void checkSlipOnSheet() {
    const cv::Size size(1500, 2000);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(40));
    const cv::Rect sheet({150, 100}, cv::Point(1400, 1900));
    cv::rectangle(image, sheet, cv::Scalar(175, 205, 220), cv::FILLED);
    const cv::Rect slip({520, 1300}, cv::Point(1020, 1550));
    cv::rectangle(image, slip, cv::Scalar(248, 246, 244), cv::FILLED);
    for (int line = 0; line < 4; ++line)
        cv::putText(image, "No. of MS ........", {550, 1360 + line * 50}, cv::FONT_HERSHEY_SIMPLEX,
                    1., cv::Scalar::all(40), 2);
    auto model = unwarpedFit(size).model;
    const auto top = model.inverse({550., 1330.});
    const auto bottom = model.inverse({990., 1520.});
    model.music_bounds = {top.x, top.y, bottom.x, bottom.y};
    const auto page = detectPhysicalPage(image, model);
    const auto bounds = outlineBounds(page);
    require(std::abs(bounds.x - sheet.x) < 15 && std::abs(bounds.y - sheet.y) < 15 &&
                std::abs(bounds.br().x - sheet.br().x) < 15 &&
                std::abs(bounds.br().y - sheet.br().y) < 15,
            "the page under a slip was not taken for the page");

    image.setTo(cv::Scalar(165, 190, 205));
    const cv::Rect card({600, 800}, cv::Point(1000, 1150));
    cv::rectangle(image, card, cv::Scalar(245, 245, 245), cv::FILLED);
    for (int line = 0; line < 4; ++line)
        cv::putText(image, "Programme", {630, 870 + line * 70}, cv::FONT_HERSHEY_SIMPLEX, 1.,
                    cv::Scalar::all(40), 2);
    const auto card_top = model.inverse({630., 840.});
    const auto card_bottom = model.inverse({970., 1100.});
    model.music_bounds = {card_top.x, card_top.y, card_bottom.x, card_bottom.y};
    const auto card_bounds = outlineBounds(detectPhysicalPage(image, model));
    require(card_bounds.x >= card.x - 15 && card_bounds.y >= card.y - 15 &&
                card_bounds.br().x <= card.br().x + 15 && card_bounds.br().y <= card.br().y + 15,
            "a small card on a pale desk grew to the desk");
}
void checkLetteredPageOnPaleDesk() {
    const cv::Size size(1500, 2000);
    cv::Mat image(size, CV_8UC3, cv::Scalar(150, 170, 185));
    const cv::Rect sheet({250, 250}, cv::Point(1250, 1750));
    cv::rectangle(image, sheet, cv::Scalar(225, 225, 225), cv::FILLED);
    for (int line = 0; line < 6; ++line)
        cv::putText(image, "ENJOLEMENT", {310, 450 + line * 220}, cv::FONT_HERSHEY_SIMPLEX, 3.,
                    cv::Scalar(120, 40, 20), 18);
    underFallingLight(image);
    auto model = unwarpedFit(size).model;
    const auto top = model.inverse({310., 360.});
    const auto bottom = model.inverse({1190., 1560.});
    model.music_bounds = {top.x, top.y, bottom.x, bottom.y};
    const auto bounds = outlineBounds(detectPhysicalPage(image, model));
    require(bounds.x >= sheet.x - 15 && bounds.y >= sheet.y - 15 &&
                bounds.br().x <= sheet.br().x + 15 && bounds.br().y <= sheet.br().y + 15,
            "a lettered page in fading light took in the pale desk around it");
}
cv::Mat outlineInside(const PaperOutline &page, cv::Size size) {
    cv::Mat inside = cv::Mat::zeros(size, CV_8U);
    std::vector<cv::Point> boundary;
    for (auto point : page.boundary)
        boundary.emplace_back(cvRound(point.x), cvRound(point.y));
    cv::fillPoly(inside, std::vector<std::vector<cv::Point>>{boundary}, 255);
    return inside;
}
PageModel stavesOnPage(cv::Mat &image) {
    for (int staff = 0; staff < 12; ++staff)
        for (int line = 0; line < 5; ++line) {
            const int y = 220 + staff * 130 + line * 11;
            cv::line(image, {250, y}, {1350, y}, cv::Scalar::all(30), 2);
        }
    auto model = unwarpedFit(image.size()).model;
    const auto top = model.inverse({250., 220.});
    const auto bottom = model.inverse({1350., 1694.});
    model.music_bounds = {top.x, top.y, bottom.x, bottom.y};
    return model;
}
void checkDecorativeFrameInsidePaper() {
    const cv::Size size(1500, 2000);
    const cv::Rect sheet({100, 80}, cv::Point(1400, 1920));
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(40));
    cv::rectangle(image, sheet, cv::Scalar(200, 215, 225), cv::FILLED);
    for (int y = 330; y <= 1610; y += 110)
        for (int line = 0; line < 5; ++line)
            cv::line(image, {350, y + 8 * line}, {1160, y + 8 * line}, cv::Scalar::all(40), 1);
    for (const int inset : {0, 6})
        cv::rectangle(image, {250 + inset, 200 + inset}, {1270 - inset, 1810 - inset},
                      cv::Scalar::all(35), 1);
    cv::putText(image, "PRINTED HEADING", {370, 165}, cv::FONT_HERSHEY_SIMPLEX, 1.2,
                cv::Scalar::all(30), 2);
    auto model = unwarpedFit(size).model;
    const auto first = model.inverse({350., 330.}), last = model.inverse({1160., 1642.});
    model.music_bounds = {first.x, first.y, last.x, last.y};
    const auto paper = detectPhysicalPage(image, model);
    const auto bounds = outlineBounds(paper);
    const bool whole_sheet =
        std::abs(bounds.x - sheet.x) < 15 && std::abs(bounds.y - sheet.y) < 15 &&
        std::abs(bounds.br().x - sheet.br().x) < 15 && std::abs(bounds.br().y - sheet.br().y) < 15;
    if (!whole_sheet)
        std::cerr << "Decorative frame bounds " << bounds << '\n'
                  << paper.diagnostics.dump(2) << '\n';
    require(whole_sheet, "A persistent decorative frame became the sheet's physical boundary");
    require(paper.diagnostics.contains("rejected_nearer_leaf_edges"),
            "The decorative-frame regression did not exercise nearer-edge rejection");
    const auto inside = outlineInside(paper, size);
    require(inside.at<unsigned char>(165, 500) && inside.at<unsigned char>(1000, 1320),
            "A heading or paper margin outside the decorative frame was discarded");
}
void checkPaperLeavingPhotograph() {
    const cv::Size size(1500, 2000);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(40));
    const std::vector<cv::Point> sheet{{100, 210},  {470, 0},     {1030, 0},
                                       {1400, 210}, {1400, 1900}, {100, 1900}};
    cv::fillPoly(image, std::vector<std::vector<cv::Point>>{sheet}, cv::Scalar::all(230));
    for (int y = 230; y < 1750; y += 120)
        for (int line = 0; line < 5; ++line)
            cv::line(image, {200, y + 10 * line}, {1300, y + 10 * line}, cv::Scalar::all(40), 2);
    cv::circle(image, {600, 190}, 12, cv::Scalar::all(40), cv::FILLED);
    auto model = unwarpedFit(size).model;
    const auto top = model.inverse({200., 350.}), bottom = model.inverse({1300., 1710.});
    model.music_bounds = {top.x, top.y, bottom.x, bottom.y};
    const auto page = detectPhysicalPage(image, model);
    require(outlineInside(page, size).at<std::uint8_t>(190, 600),
            "a staff became the edge of paper that leaves the photograph");
}
void checkFrameJoinedToPaperEdge() {
    const cv::Size size(1500, 2000);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(40));
    const cv::Rect sheet({100, 80}, cv::Point(1400, 1900));
    cv::rectangle(image, sheet, cv::Scalar::all(230), cv::FILLED);
    cv::rectangle(image, {240, 240}, {1260, 1740}, cv::Scalar::all(150), 3);
    cv::line(image, {1260, 1000}, {1400, 1000}, cv::Scalar::all(150), 3);
    auto model = unwarpedFit(size).model;
    const auto top = model.inverse({240., 240.}), bottom = model.inverse({1260., 1740.});
    model.music_bounds = {top.x, top.y, bottom.x, bottom.y};
    const auto page = detectPhysicalPage(image, model);
    require(page.confidence >= .85 && outlineArea(page) > .98 * sheet.area(),
            "a printed frame with a rule to the sheet's edge was taken for the sheet");
}
void checkStackedLeafEdges() {
    const cv::Size size(1500, 2000);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(245));
    cv::rectangle(image, cv::Rect({1420, 0}, cv::Point(size.width, size.height)),
                  cv::Scalar::all(120), cv::FILLED);
    cv::rectangle(image, cv::Rect({0, 0}, cv::Point(34, size.height)), cv::Scalar::all(90),
                  cv::FILLED);
    cv::rectangle(image, cv::Rect({34, 0}, cv::Point(82, size.height)), cv::Scalar::all(185),
                  cv::FILLED);
    cv::rectangle(image, cv::Rect({82, 0}, cv::Point(96, size.height)), cv::Scalar::all(238),
                  cv::FILLED);
    for (const int from : {300, 1200})
        cv::rectangle(image, cv::Rect({82, from}, cv::Point(96, from + 400)), cv::Scalar::all(185),
                      cv::FILLED);
    for (const int edge : {96, 80, 64, 48})
        cv::rectangle(image, cv::Rect({edge, 0}, cv::Point(edge + 2, size.height)),
                      cv::Scalar::all(150), cv::FILLED);
    auto model = stavesOnPage(image);
    const auto stacked = outlineInside(detectPhysicalPage(image, model), size);
    for (const int y : {3, 100, 400, 800, 1200, 1600, 1900, 1996}) {
        int left = size.width;
        for (int x = 0; x < size.width && left == size.width; ++x)
            if (stacked.at<std::uint8_t>(y, x))
                left = x;
        require(left >= 93 && left <= 101,
                "a page's edge before the leaf edges stacked beyond it was not followed");
    }

    for (int rotation = 1; rotation < 4; ++rotation) {
        cv::Mat rotated;
        cv::rotate(image, rotated,
                   rotation == 1   ? cv::ROTATE_90_CLOCKWISE
                   : rotation == 2 ? cv::ROTATE_180
                                   : cv::ROTATE_90_COUNTERCLOCKWISE);
        const auto transform = [&](cv::Point2d p) {
            if (rotation == 1)
                return cv::Point2d(size.height - 1 - p.y, p.x);
            if (rotation == 2)
                return cv::Point2d(size.width - 1 - p.x, size.height - 1 - p.y);
            return cv::Point2d(p.y, size.width - 1 - p.x);
        };
        auto rotated_model = unwarpedFit(rotated.size()).model;
        const auto a = rotated_model.inverse(transform({250., 220.}));
        const auto b = rotated_model.inverse(transform({1350., 1694.}));
        rotated_model.music_bounds = {std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x),
                                      std::max(a.y, b.y)};
        const auto rotated_inside =
            outlineInside(detectPhysicalPage(rotated, rotated_model), rotated.size());
        for (const int original_y : {3, 100, 400, 800, 1200, 1600, 1900, 1996}) {
            int first = size.width;
            for (int original_x = 0; original_x < size.width; ++original_x) {
                const auto point = transform({double(original_x), double(original_y)});
                if (rotated_inside.at<unsigned char>(int(point.y), int(point.x))) {
                    first = original_x;
                    break;
                }
            }
            if (first < 93 || first > 101)
                std::cerr << "Rotated stacked edge " << rotation << " at " << original_y
                          << " measured " << first << '\n';
            require(first >= 93 && first <= 101, "a rotated stacked-leaf edge was not followed");
        }
    }

    {
        cv::Mat bowed(size, CV_8UC3, cv::Scalar::all(245));
        cv::rectangle(bowed, cv::Rect({1420, 0}, cv::Point(size.width, size.height)),
                      cv::Scalar::all(120), cv::FILLED);
        for (int y = 0; y < size.height; ++y) {
            const int bow = cvRound(12. * std::sin(CV_PI * y / (size.height - 1)));
            const auto fill = [&](int from, int to, int value) {
                bowed.row(y).colRange(from + bow, to + bow).setTo(cv::Scalar::all(value));
            };
            fill(0, 34, 90);
            fill(34, 82, 185);
            fill(82, 96, (y >= 300 && y < 650) || (y >= 1200 && y < 1550) ? 185 : 238);
            for (const int edge : {96, 80, 64, 48})
                fill(edge, edge + 2, 150);
        }
        const auto page = detectPhysicalPage(bowed, stavesOnPage(bowed));
        double leaf = 0.;
        for (const auto &binding : page.diagnostics.at("bindings"))
            if (binding.value("trigger", "") == "nearest of the leaf edges stacked beyond")
                leaf = binding.at("uncertainty_px").get<double>();
        if (!(leaf > 3.5 && page.uncertainty_px >= leaf))
            std::cerr << "Bowed stacked edge: outline uncertainty " << page.uncertainty_px
                      << ", leaf edge's " << leaf << '\n';
        require(leaf > 3.5 && page.uncertainty_px >= leaf,
                "a stacked-leaf edge's uncertainty did not reach the page outline's");
    }

    image.setTo(cv::Scalar::all(40));
    cv::rectangle(image, cv::Rect({100, 80}, cv::Point(1400, 1900)), cv::Scalar::all(240),
                  cv::FILLED);
    cv::rectangle(image, cv::Rect({100, 1880}, cv::Point(1400, 1900)), cv::Scalar::all(200),
                  cv::FILLED);
    const std::vector<cv::Point> folded{{1180, 1901}, {1401, 1901}, {1401, 1680}};
    cv::fillPoly(image, std::vector<std::vector<cv::Point>>{folded}, cv::Scalar::all(40));
    model = stavesOnPage(image);
    const auto curled = outlineInside(detectPhysicalPage(image, model), size);
    for (const int x : {200, 500, 800, 1100})
        require(curled.at<std::uint8_t>(1894, x),
                "a page's edge curled away from the camera was taken for its edge's crease");
}
void checkPrintedRulesTouchingScanEdges() {
    const cv::Size size(1500, 2000);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(255));
    for (int y = 250; y < 1800; y += 150)
        cv::line(image, {0, y}, {size.width - 1, y}, cv::Scalar::all(0), 6);
    for (int x = 230; x < 1400; x += 250)
        cv::line(image, {x, 0}, {x, size.height - 1}, cv::Scalar::all(0), 6);
    const auto page = detectPhysicalPage(image, unwarpedFit(size).model);
    require(page.diagnostics.value("frame_filled", false),
            "thick edge-touching rules split one scanned sheet into components");
    const cv::Mat tiny(1, 1, CV_8UC3, cv::Scalar::all(255));
    const auto tiny_page = detectPhysicalPage(tiny);
    require(tiny_page.diagnostics.value("frame_filled", false) &&
                detectPrintedContent(tiny, tiny_page).boundary.empty(),
            "one-pixel white scan was not identified as empty full-frame paper");
}
void checkProtectedInkWithoutSearchPadding() {
    const PhysicalCropGeometry page{
        {{0, 0}, {10, 0}, {10, 10}, {0, 10}, {0, 6}, {-3, 6}, {-3, 4}, {0, 4}},
        {-3, 0},
        {10, 10},
        0};
    const PhysicalCropGeometry deep{
        {{0, 0}, {10, 0}, {10, 10}, {0, 10}, {0, 8.5}, {-3, 8.5}, {-3, 1.5}, {0, 1.5}},
        {-3, 0},
        {10, 10},
        0};
    const auto ordinary = measureInteriorCrop(page), ordinary_deep = measureInteriorCrop(deep);
    auto ink = inkBounds({-3, 1.6}, {7.5, 8.4});
    const auto selected = measureInteriorCrop(deep, {}, &ink);
    require(ordinary_deep.rectangle.x >= 0 && !selected.content_conflict &&
                selected.rectangle.x <= ink.low.x && selected.rectangle.y <= ink.low.y &&
                selected.rectangle.br().x >= ink.high.x && selected.rectangle.br().y >= ink.high.y,
            "optional search padding discarded a feasible protected-ink rectangle");
    require(selected.rectangle.area() < ordinary_deep.rectangle.area() &&
                selected.rectangle.y >= 1.5 && selected.rectangle.br().y <= 8.5,
            "ink preservation expanded the crop across the page's exterior notch");
    const auto holds = [](const cv::Rect2d &rectangle, const ContentCropGeometry &marks) {
        return rectangle.x <= marks.protected_low.x && rectangle.y <= marks.protected_low.y &&
               rectangle.br().x >= marks.protected_high.x &&
               rectangle.br().y >= marks.protected_high.y;
    };
    ink = inkBounds({-3, 4.1}, {7.5, 5.9});
    const auto shallow = measureInteriorCrop(page, {}, &ink);
    require(shallow.content_conflict && shallow.beyond_page && holds(shallow.rectangle, ink) &&
                (shallow.rectangle & ordinary.rectangle) == ordinary.rectangle,
            "a Tight crop cut the ink across a shallow notch instead of reaching out to it");
    require(shallow.rectangle.y <= ordinary.rectangle.y + 1e-9 &&
                shallow.rectangle.br().y >= ordinary.rectangle.br().y - 1e-9 &&
                shallow.rectangle.x < 0.,
            "a Tight crop reaching out to the ink took more background than it needs");
    ink = inkBounds({-3, 1}, {7.5, 5.9});
    const auto impossible = measureInteriorCrop(page, {}, &ink);
    require(impossible.content_conflict && impossible.beyond_page &&
                holds(impossible.rectangle, ink),
            "ink no rectangle on the page can hold was cut by the Tight crop");
    const PhysicalCropGeometry unsure{{{0, 0}, {10, 0}, {10, 10}, {0, 10}}, {0, 0}, {10, 10}, .2};
    ink = inkBounds({.05, 2}, {9, 8});
    const auto within = measureInteriorCrop(unsure, {}, &ink);
    require(!within.content_conflict && !within.beyond_page && holds(within.rectangle, ink),
            "marks inside the page, within its edge's uncertainty, were cut or made a conflict");
    ink = inkBounds({-.5, 2}, {9, 8});
    const auto past = measureInteriorCrop(unsure, {}, &ink);
    require(past.content_conflict && past.beyond_page && holds(past.rectangle, ink),
            "marks beyond the page's edge and its uncertainty made no conflict");
    const PhysicalCropGeometry stepped{
        {{.04, 0}, {10, 0}, {10, 10}, {0, 10}, {0, 1.5}, {.04, 1.5}}, {0, 0}, {10, 10}, .05};
    ink = inkBounds({.06, 3}, {9, 8});
    const auto full = measureInteriorCrop(stepped, {}, &ink);
    require(!full.content_conflict && !full.beyond_page && holds(full.rectangle, ink) &&
                full.rectangle.y <= .1 && full.rectangle.br().y >= 9.9,
            "marks within the uncertainty of an edge that steps in cost the Tight crop the "
            "page beside the step");
    ContentCropGeometry corners;
    corners.low = corners.robust_low = corners.protected_low = {-3, 4.5};
    corners.high = corners.robust_high = corners.protected_high = {9, 9};
    corners.protected_samples = {{-2.5, 4.5}, {-2.5, 5.5}, {8, 8}, {9, 9}};
    const auto reaching = measureInteriorCrop(page, {}, &corners);
    require(!reaching.content_conflict || reaching.beyond_page ||
                cutsMarks(reaching.rectangle, corners.protected_samples, 0.),
            "a rectangle cutting only the corner of the marks' box reported a conflict");
    require(cutsMarks({0, 0, 10, 10}, {{-2.5, 5}}, 0.) &&
                !cutsMarks({0, 0, 10, 10}, {{0, 5}}, 0.) &&
                !cutsMarks({0, 0, 10, 10}, {{-.5, 5}}, 1.),
            "cutsMarks does not tell a sample outside the rectangle from one on its edge");
    const PhysicalCropGeometry slanted{{{.3, 0}, {10, 0}, {10, 10}, {0, 10}}, {0, 0}, {10, 10}, 0};
    const auto whole = measureInteriorCrop(slanted);
    ink = inkBounds({whole.rectangle.x, 8.}, {7., 9.5});
    const auto touching = measureInteriorCrop(slanted, {}, &ink);
    require(!touching.content_conflict && holds(touching.rectangle, ink) &&
                touching.rectangle.area() >= whole.rectangle.area() - 1e-9,
            "search padding around ink at a slanting page edge cost the crop part of the page");
}
void checkPeripheralOcclusionAndColoredInk() {
    const cv::Size size(800, 1100);
    cv::Mat image(size, CV_8UC3, cv::Scalar::all(235));
    cv::putText(image, "TITLE", {200, 220}, cv::FONT_HERSHEY_SIMPLEX, 1.5, cv::Scalar::all(20), 3);
    cv::putText(image, "note", {70, 450}, cv::FONT_HERSHEY_SIMPLEX, 1., cv::Scalar(100, 130, 230),
                3);
    cv::ellipse(image, {450, 1090}, {85, 240}, 0., 0., 360., cv::Scalar(120, 155, 215), cv::FILLED);
    cv::ellipse(image, {450, 965}, {30, 60}, 0., 0., 360., cv::Scalar(110, 130, 180), 3);
    const auto content = detectPrintedContent(image, fullFrame(size));
    require(content.diagnostics.at("excluded_edge_occlusions") == 1,
            "large peripheral holder was mistaken for printed content");
    bool colored_note = false;
    for (auto point : content.boundary) {
        require(point.y < 600., "peripheral holder enlarged the content crop");
        colored_note = colored_note || (point.x < 170. && point.y > 400.);
    }
    require(colored_note, "colored marginal annotation was removed with an occlusion");
    image.setTo(cv::Scalar(120, 155, 215));
    cv::putText(image, "AGED PAPER", {170, 250}, cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar::all(20),
                3);
    const auto warm_stock = detectPrintedContent(image, fullFrame(size));
    require(!warm_stock.boundary.empty() &&
                warm_stock.diagnostics.at("excluded_edge_occlusions") == 0,
            "warm-coloured paper was mistaken for a holder");
}
void checkObjectsAndTraces() {
    const cv::Size size(800, 1100);
    cv::Mat allowed = cv::Mat::zeros(size, CV_8U);
    allowed(cv::Rect(3, 3, 794, 1094)).setTo(255);
    const double edge_band = .025 * 794;
    {
        cv::Mat marks = cv::Mat::zeros(size, CV_8U), kept = cv::Mat::zeros(size, CV_8U);
        cv::ellipse(marks, {120, 60}, {18, 55}, 0., 0., 360., cv::Scalar(255), 2);
        cv::circle(marks, {700, 60}, 30, cv::Scalar(255), cv::FILLED);
        cv::putText(kept, "Page 12", {330, 40}, cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar(255), 2);
        cv::line(kept, {0, 1060}, {620, 1060}, cv::Scalar(255), 2);
        cv::putText(kept, "WASP", {300, 560}, cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(255), 2);
        marks |= kept;
        int count = 0;
        const auto objects = edgeObjects(marks, allowed, edge_band, &count);
        require(count == 2 && objects.at<uchar>(60, 138) == 255 &&
                    objects.at<uchar>(60, 700) == 255,
                ("a clip's wire and a weight at the page's edge were not objects: " +
                 std::to_string(count) + " objects, the wire " +
                 std::to_string(objects.at<uchar>(60, 138)) + ", the weight " +
                 std::to_string(objects.at<uchar>(60, 700)))
                    .c_str());
        require(cv::countNonZero(objects & kept) == 0,
                "a folio at the edge, a staff line running off it or the text were objects");
    }
    {
        cv::Mat image(size, CV_8UC3, cv::Scalar(140, 150, 157));
        cv::ellipse(image, {400, 1090}, {120, 160}, 0., 0., 360., cv::Scalar(65, 67, 128),
                    cv::FILLED);
        cv::putText(image, "RECEIVED", {200, 500}, cv::FONT_HERSHEY_SIMPLEX, 1.5,
                    cv::Scalar(50, 50, 200), 3);
        cv::Mat distance;
        cv::distanceTransform(allowed, distance, cv::DIST_L2, 3);
        int count = 0;
        const auto skin = warmOcclusions(image, allowed, distance, cv::Rect({}, size), &count);
        require(count == 1 && skin.at<uchar>(1050, 400) == 255 && skin.at<uchar>(490, 300) == 0,
                "a finger in a dim photograph was not an occlusion, or a red stamp was");
    }
    {
        cv::Mat gray(size, CV_8U, cv::Scalar(235));
        cv::Mat marks = cv::Mat::zeros(size, CV_8U);
        cv::circle(gray, {300, 400}, 20, cv::Scalar(80), cv::FILLED);
        cv::circle(gray, {300, 400}, 22, cv::Scalar(255), 3);
        cv::circle(marks, {300, 400}, 20, cv::Scalar(255), cv::FILLED);
        cv::circle(gray, {500, 700}, 20, cv::Scalar(80), cv::FILLED);
        cv::circle(marks, {500, 700}, 20, cv::Scalar(255), cv::FILLED);
        const auto shiny = shinyMarks(gray, marks, 235., 238., 100);
        require(shiny.at<uchar>(400, 300) == 255 && shiny.at<uchar>(700, 500) == 0,
                "a mark ringed with highlights was not an object, or one without was");
    }
    {
        cv::Mat gray(size, CV_8U, cv::Scalar(186));
        gray(cv::Rect(0, 0, 220, size.height)).setTo(216);
        cv::Mat marks = cv::Mat::zeros(size, CV_8U);
        cv::putText(marks, "Tenor", {40, 500}, cv::FONT_HERSHEY_SIMPLEX, 1.4, cv::Scalar(255), 4);
        cv::circle(marks, {100, 800}, 20, cv::Scalar(255), cv::FILLED);
        gray.setTo(60, marks);
        cv::circle(gray, {100, 800}, 22, cv::Scalar(255), 3);
        const auto shiny = shinyMarks(gray, marks, 186., 203., 100);
        require(cv::countNonZero(shiny(cv::Rect(0, 440, 220, 100))) == 0,
                "print on the brighter side of an unevenly lit page was an object");
        require(shiny.at<uchar>(800, 100) == 255,
                "a mark ringed with highlights on the brighter side was not an object");
    }
    {
        const auto marksOf = [](const cv::Mat &gray) {
            cv::Mat marks;
            cv::compare(gray, 228, marks, cv::CMP_LT);
            return marks;
        };
        cv::Mat gray(size, CV_8U, cv::Scalar(235));
        cv::putText(gray, "GNOS", {200, 500}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar(205), 4);
        cv::GaussianBlur(gray, gray, {0, 0}, 4.);
        auto marks = marksOf(gray);
        require(cv::countNonZero(marks) > 0 && tracesOnly(gray, marks, allowed, 235., edge_band),
                "show-through, faint and soft, was taken for content");
        gray.setTo(235);
        for (int letter = 0; letter < 6; ++letter)
            cv::rectangle(gray, {260 + letter * 15, 180}, {267 + letter * 15, 194}, cv::Scalar(216),
                          1);
        marks = marksOf(gray);
        cv::Rect content_mark;
        require(!tracesOnly(gray, marks, allowed, 235., edge_band, &content_mark) &&
                    content_mark.y >= 170 && content_mark.y <= 200,
                "a faint stamp, sharp, was taken for a trace");
        gray.setTo(235);
        cv::line(gray, {40, 100}, {44, 900}, cv::Scalar(150), 2);
        for (int y = 915; y < 1000; y += 25)
            cv::line(gray, {44, y}, {44, y + 12}, cv::Scalar(150), 2);
        marks = marksOf(gray);
        require(cv::connectedComponents(marks, marks, 8) > 3 &&
                    tracesOnly(gray, marksOf(gray), allowed, 235., edge_band),
                "a crease along the edge and its fragments were taken for content");
        gray.setTo(235);
        cv::line(gray, {400, 200}, {402, 700}, cv::Scalar(150), 2);
        require(tracesOnly(gray, marksOf(gray), allowed, 235., edge_band),
                "an upright crease through the page was taken for content");
        gray.setTo(235);
        cv::putText(gray, "GNOS", {200, 500}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar(20), 4);
        require(!tracesOnly(gray, marksOf(gray), allowed, 235., edge_band),
                "dark print was taken for a trace");
    }
    {
        cv::Mat image(size, CV_8UC3, cv::Scalar::all(235));
        cv::putText(image, "GNOS", {200, 500}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar::all(205),
                    4);
        cv::GaussianBlur(image, image, {0, 0}, 4.);
        cv::line(image, {40, 100}, {44, 900}, cv::Scalar::all(150), 2);
        auto paper = fullFrame(size);
        paper.diagnostics["frame_filled"] = false;
        paper.boundary = {{3., 3.}, {797., 3.}, {797., 1096.}, {3., 1096.}};
        const auto blank = detectPrintedContent(image, paper);
        require(blank.boundary.empty() && blank.diagnostics.value("blank", false),
                ("a page with nothing but show-through and a crease was not blank: " +
                 blank.diagnostics.dump())
                    .c_str());
    }
    {
        cv::Mat image(size, CV_8UC3, cv::Scalar::all(235));
        for (int line = 0; line < 6; ++line)
            cv::putText(image, "The quick brown fox", {120, 300 + line * 50},
                        cv::FONT_HERSHEY_SIMPLEX, .9, cv::Scalar::all(20), 2);
        const auto text = detectPrintedContent(image, fullFrame(size));
        require(text.diagnostics.value("print_like_marks", 0) >= 60 && !text.print_boundary.empty(),
                "lines of text were not print beyond doubt");
        image.setTo(cv::Scalar::all(235));
        for (int i = 0; i < 12; ++i)
            cv::circle(image, {100 + (i % 4) * 200, 150 + (i / 4) * 350}, 3, cv::Scalar::all(120),
                       cv::FILLED);
        const auto specks = detectPrintedContent(image, fullFrame(size));
        require(specks.diagnostics.value("print_like_marks", 0) == 0 &&
                    specks.print_boundary.empty(),
                "scattered specks were print beyond doubt");
    }
    {
        cv::Mat gray(size, CV_8U, cv::Scalar(235));
        for (int i = 0; i < 12; ++i)
            cv::rectangle(gray, {90 + i * 3, 150 + i * 65}, {93 + i * 3, 158 + i * 65},
                          cv::Scalar(120), cv::FILLED);
        cv::Mat marks;
        cv::compare(gray, 228, marks, cv::CMP_LT);
        require(tracesOnly(gray, marks, allowed, 235., edge_band),
                "a line of flecks along the gutter was taken for content");
        cv::Mat image(size, CV_8UC3, cv::Scalar::all(235));
        for (int i = 0; i < 12; ++i)
            cv::rectangle(image, {90 + i * 3, 150 + i * 65}, {93 + i * 3, 158 + i * 65},
                          cv::Scalar::all(120), cv::FILLED);
        auto paper = fullFrame(size);
        paper.diagnostics["frame_filled"] = false;
        paper.boundary = {{3., 3.}, {797., 3.}, {797., 1096.}, {3., 1096.}};
        require(detectPrintedContent(image, paper).boundary.empty(),
                "a page with nothing but a line of flecks along the gutter was not blank");
    }
    {
        cv::Mat marks = cv::Mat::zeros(size, CV_8U), kept = cv::Mat::zeros(size, CV_8U);
        cv::line(marks, {6, 100}, {8, 600}, cv::Scalar(255), 2);
        cv::rectangle(marks, {4, 950}, {11, 957}, cv::Scalar(255), cv::FILLED);
        cv::line(kept, {0, 700}, {600, 700}, cv::Scalar(255), 2);
        marks |= kept;
        int count = 0;
        const auto objects = edgeObjects(marks, allowed, edge_band, &count);
        require(count == 2 && objects.at<uchar>(500, 7) == 255 &&
                    objects.at<uchar>(953, 7) == 255 && cv::countNonZero(objects & kept) == 0,
                ("an edge-hugging line and a chunk touching the edge were not objects, or a "
                 "staff line into the edge was: " +
                 std::to_string(count))
                    .c_str());
    }
    {
        cv::Mat marks = cv::Mat::zeros(size, CV_8U), numeral = cv::Mat::zeros(size, CV_8U);
        cv::rectangle(numeral, {4, 500}, {14, 512}, cv::Scalar(255), cv::FILLED);
        cv::rectangle(marks, {30, 498}, {150, 512}, cv::Scalar(255), cv::FILLED);
        cv::rectangle(marks, {30, 520}, {150, 534}, cv::Scalar(255), cv::FILLED);
        marks |= numeral;
        int count = 0;
        const auto objects = edgeObjects(marks, allowed, edge_band, &count);
        require(cv::countNonZero(objects & numeral) == 0,
                "a numeral at the page's edge beside two long words was an object");
    }
    {
        cv::Mat marks = cv::Mat::zeros(size, CV_8U), labels = cv::Mat::zeros(size, CV_8U),
                strays = cv::Mat::zeros(size, CV_8U);
        for (const int top : {300, 420}) {
            for (int line = 0; line < 5; ++line)
                cv::line(marks, {50, top + line * 8}, {740, top + line * 8}, cv::Scalar(255), 1);
            cv::line(marks, {50, top}, {50, top + 32}, cv::Scalar(255), 1);
            cv::rectangle(labels, {24, top + 9}, {33, top + 22}, cv::Scalar(255), cv::FILLED);
            cv::rectangle(labels, {37, top + 20}, {39, top + 22}, cv::Scalar(255), cv::FILLED);
        }
        cv::rectangle(strays, {24, 809}, {33, 822}, cv::Scalar(255), cv::FILLED);
        cv::rectangle(strays, {37, 820}, {39, 822}, cv::Scalar(255), cv::FILLED);
        marks |= labels | strays;
        int count = 0;
        const auto objects = edgeObjects(marks, allowed, edge_band, &count);
        require(cv::countNonZero(objects & labels) == 0,
                "the labels before two staves at the page's edge were objects");
        require(count == 2 && cv::countNonZero(objects & strays) == cv::countNonZero(strays),
                ("the same marks at the edge beside no staff were not objects: " +
                 std::to_string(count))
                    .c_str());
    }
    {
        cv::Mat marks = cv::Mat::zeros(size, CV_8U), kept = cv::Mat::zeros(size, CV_8U);
        for (int line = 0; line < 5; ++line)
            cv::line(kept, {100, 300 + line * 8}, {600, 300 + line * 8}, cv::Scalar(255), 1);
        cv::rectangle(kept, {620, 310}, {622, 312}, cv::Scalar(255), cv::FILLED);
        for (int dot = 0; dot < 6; ++dot)
            cv::rectangle(kept, {200 + dot * 14, 250}, {202 + dot * 14, 252}, cv::Scalar(255),
                          cv::FILLED);
        cv::rectangle(marks, {730, 800}, {733, 803}, cv::Scalar(255), cv::FILLED);
        const int fleck = cv::countNonZero(marks);
        marks |= kept;
        const auto lone = loneSpecks(marks, allowed, nullptr);
        require(cv::countNonZero(lone) == fleck && lone.at<uchar>(801, 731) == 255,
                ("a fleck far from any ink was not a lone speck, or a dot beside a staff or a "
                 "dotted line was: " +
                 std::to_string(cv::countNonZero(lone)) + " pixels")
                    .c_str());
    }
}
std::shared_ptr<LayerMeasurements> pageLayers(cv::Size size, const std::vector<cv::Point> &outline,
                                              Layer outside = Layer::Background) {
    auto layers = std::make_shared<LayerMeasurements>();
    layers->outline = outline;
    layers->labels = cv::Mat(size, CV_8U, cv::Scalar(int(outside)));
    cv::fillPoly(layers->labels, std::vector<std::vector<cv::Point>>{outline},
                 cv::Scalar(int(Layer::Page)));
    layers->printed = cv::Mat::zeros(size, CV_8U);
    layers->handwriting = cv::Mat::zeros(size, CV_8U);
    layers->ambiguous_print = cv::Mat::zeros(size, CV_8U);
    return layers;
}
void checkLayerPageCheck() {
    const cv::Size size(600, 800);
    const std::vector<cv::Point> sheet{{50, 50}, {550, 50}, {550, 750}, {50, 750}};
    const std::vector<cv::Point> shortened{{50, 50}, {550, 50}, {550, 600}, {50, 600}};
    const auto lettered = [](OutlinedPage &page) {
        page.draw([](cv::Mat &image) {
            for (int line = 0; line < 12; ++line)
                cv::putText(image, "Reflect my child", {90, 120 + line * 52},
                            cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar::all(20), 2);
        });
        page.paper->confidence = .9;
        page.paper->content_boundary = page.paper->boundary;
    };
    const auto withLayers = [&](OutlinedPage &page, const std::vector<cv::Point> &outline) {
        page.prepared->layers = pageLayers(size, outline);
    };
    RenderOptions options;
    options.crop = "tight";
    options.layer_crops = true;
    OutlinedPage page(size, sheet);
    lettered(page);
    withLayers(page, shortened);
    const auto suspect = planCanvas(page.document, 0, options);
    const auto check = suspect.crop.value("layer_page_check", nlohmann::json::object());
    require(suspect.crop.value("layer_page_rejected", "") == "the layers' page is suspect" &&
                check.value("layer_page_suspect", false) && check.value("clear_print", false) &&
                check.value("paper_corroborates_layer_page", false) &&
                check.value("paper_sides_beyond_layer_page", 0) == 1 &&
                suspect.crop.value("algorithm", "") != "maximum interior rectangle" &&
                suspect.warnings.empty(),
            "a layers' page short of the print at its bottom was not suspect");
    OutlinedPage wide(size, {{20, 20}, {580, 20}, {580, 780}, {20, 780}});
    lettered(wide);
    withLayers(wide, shortened);
    const auto unchecked = planCanvas(wide.document, 0, options);
    const auto wide_check = unchecked.crop.value("layer_page_check", nlohmann::json::object());
    require(!unchecked.crop.contains("layer_page_rejected") &&
                !wide_check.value("paper_corroborates_layer_page", true) &&
                wide_check.value("paper_sides_beyond_layer_page", 0) == 4 &&
                !wide_check.value("layer_page_suspect", true),
            "a paper reaching beyond the layers' page all round was taken for a reference");
    for (int sides : {0, 3, 4}) {
        OutlinedPage cover(size, sheet);
        cover.paper->confidence = .9;
        cover.paper->content_boundary = cover.paper->boundary;
        cover.draw([&](cv::Mat &image) {
            for (int y = 160; y <= 640; y += 60)
                cv::putText(image, "Overture", {145, y}, cv::FONT_HERSHEY_SIMPLEX, .9,
                            cv::Scalar::all(20), 2);
            cv::rectangle(image, {83, 83}, {517, 717}, cv::Scalar::all(44), 1);
            if (sides) {
                cv::rectangle(image, {101, 101}, {499, 699}, cv::Scalar::all(40), 3);
                if (sides == 3)
                    image(cv::Rect(96, 690, 410, 16)).setTo(cv::Scalar::all(235));
            }
        });
        withLayers(cover, {{105, 105}, {495, 105}, {495, 695}, {105, 695}});
        const auto planned = planCanvas(cover.document, 0, options);
        const auto check = planned.crop.value("layer_page_check", nlohmann::json::object());
        const auto bounds = canvasBounds(planned, PageProjection(cover.document.pages[0]));
        require(check.value("clipped_printed_frame", false) == (sides == 4) &&
                    (sides < 4 || (bounds.x < 83. && bounds.y < 83. && bounds.br().x > 517. &&
                                   bounds.br().y > 717.)),
                ("the double border of a photographed cover was misread " + check.dump()).c_str());
    }
    OutlinedPage whole(size, sheet);
    lettered(whole);
    withLayers(whole, sheet);
    const auto interior = std::make_shared<PreparedContentCrop>();
    const PageProjection projection(whole.document.pages[0]);
    interior->geometry = inkBounds(projection.inverse(cv::Point2d{90., 100.}),
                                   projection.inverse(cv::Point2d{350., 700.}));
    whole.prepared->layer_content[1] = interior;
    const auto trusted = planCanvas(whole.document, 0, options);
    const auto whole_check = trusted.crop.value("layer_page_check", nlohmann::json::object());
    require(!trusted.crop.contains("layer_page_rejected") &&
                !whole_check.value("layer_page_suspect", true) &&
                whole_check.value("paper_sides_beyond_layer_page", 1) == 0,
            "a layers' page holding all the print was suspect");
    require(whole_check.value("print_interior", false) && !whole.prepared->page_evidence,
            "a sheet with matching edges and clear margins ran the page models");
    require(page.prepared->page_evidence != nullptr,
            "conflicting outlines skipped the crop checks");
    OutlinedPage specks(size, sheet);
    specks.draw([](cv::Mat &image) {
        for (int i = 0; i < 5; ++i)
            cv::circle(image, {100 + i * 100, 700}, 3, cv::Scalar::all(120), cv::FILLED);
    });
    specks.paper->confidence = .9;
    specks.paper->content_boundary = specks.paper->boundary;
    withLayers(specks, shortened);
    const auto unclear = planCanvas(specks.document, 0, options);
    const auto specks_check = unclear.crop.value("layer_page_check", nlohmann::json::object());
    require(!unclear.crop.contains("layer_page_rejected") &&
                (specks_check.empty() || (!specks_check.value("clear_print", true) &&
                                          !specks_check.value("layer_page_suspect", true))),
            "specks beyond the layers' page made it suspect");
    OutlinedPage tall(size, sheet);
    lettered(tall);
    withLayers(tall, {{50, 0}, {550, 0}, {550, 750}, {50, 750}});
    const auto bounded = planCanvas(tall.document, 0, options);
    const auto tall_check = bounded.crop.value("layer_page_check", nlohmann::json::object());
    const auto bounded_bounds = canvasBounds(bounded, PageProjection(tall.document.pages[0]));
    require(bounded.crop.value("layer_page_bounded_by_paper", false) &&
                tall_check.value("layer_page_sides_beyond_paper", 0) == 1 &&
                !bounded.crop.contains("layer_page_rejected") && bounded_bounds.y >= 49. &&
                bounded_bounds.br().y <= 751. && bounded_bounds.height >= 600.,
            ("a layers' page running above the sheet was not bounded by it: " +
             described(bounded_bounds))
                .c_str());
    OutlinedPage slanted(size, {{50, 50}, {550, 50}, {530, 750}, {50, 750}});
    lettered(slanted);
    withLayers(slanted, {{50, 0}, {550, 0}, {550, 750}, {50, 750}});
    const auto clipped = planCanvas(slanted.document, 0, options);
    const auto clipped_bounds = canvasBounds(clipped, PageProjection(slanted.document.pages[0]));
    require(clipped.crop.value("layer_page_bounded_by_paper", false) && clipped_bounds.y >= 49. &&
                clipped_bounds.br().y <= 751. && clipped_bounds.br().x >= 545. &&
                clipped_bounds.width >= 490.,
            ("a sheet's slanted side cut the layers' page where the sheet corroborates it: " +
             described(clipped_bounds))
                .c_str());
    OutlinedPage patch(size, sheet);
    lettered(patch);
    withLayers(patch, {{200, 300}, {300, 300}, {300, 400}, {200, 400}});
    const auto patched = planCanvas(patch.document, 0, options);
    const auto patch_bounds = canvasBounds(patched, PageProjection(patch.document.pages[0]));
    require(patched.crop.value("layer_page_rejected", "") ==
                    "the layers' page is far smaller than the paper" &&
                patch_bounds.width >= 400. && patch_bounds.height >= 600.,
            "a layers' page a thirtieth of the paper did not take the paper");
}
void checkSheetOnBacking(int brightness, int rim = 0) {
    const cv::Rect sheet(93, 148, 824, 1120);
    OutlinedPage page({1000, 1400}, {}, 0., brightness);
    page.draw([&](cv::Mat &image) {
        if (rim)
            image(sheet + cv::Size(2 * rim, 2 * rim) - cv::Point(rim, rim))
                .setTo(cv::Scalar::all(124));
        for (int x = sheet.x; x < sheet.br().x; ++x) {
            const auto t = (x - sheet.x) / 91.;
            image(cv::Rect(x, sheet.y, 1, sheet.height))
                .setTo(cv::Scalar::all(222 - 42 * std::exp(-t * t)));
        }
        for (int i = 0; i < 15; ++i)
            cv::putText(image, "Letters and figures", {180, 270 + i * 61}, cv::FONT_HERSHEY_SIMPLEX,
                        1.4, cv::Scalar::all(25), 3);
        cv::putText(image, "3", {860, 197}, cv::FONT_HERSHEY_SIMPLEX, .9, cv::Scalar::all(25), 2);
    });
    page.prepared->paper.reset();
    const PageProjection projection(page.document.pages[0]);
    const auto printed = cv::boundingRect(page.document.gray < 40);
    for (const std::string crop : {"loose", "content", "tight"}) {
        RenderOptions options;
        options.crop = crop;
        const auto plan = planCanvas(page.document, 0, options);
        const auto area = canvasBounds(plan, projection);
        const auto target = crop == "content" ? printed : sheet;
        require(cv::norm(area.tl() - cv::Point2d(target.tl())) <= 6. &&
                    cv::norm(area.br() - cv::Point2d(target.br())) <= 6.,
                "The crop missed a sheet edge or the isolated page number");
        for (const int extra : {-7, 12}) {
            options.extra_crop_margin = extra;
            const auto changed = planCanvas(page.document, 0, options);
            require(changed.size == plan.size + cv::Size(2 * extra, 2 * extra) &&
                        cv::norm(changed.origin - plan.origin +
                                 cv::Point2d(extra / plan.ppu, extra / plan.yppu)) < 1e-8,
                    "The output margin changed the sheet measurement");
        }
    }
}

void checkBilevelScanPaper() {
    const cv::Size size(600, 800);
    const std::vector<cv::Point> frame{{0, 0}, {599, 0}, {599, 799}, {0, 799}};
    const std::vector<cv::Point> inside{{70, 70}, {530, 70}, {530, 730}, {70, 730}};
    const auto scanned = [](cv::Mat &image, int grey = 0) {
        cv::threshold(image, image, 127, 255, cv::THRESH_BINARY);
        if (grey)
            image.setTo(cv::Scalar::all(grey), image == 0);
    };
    const auto framed = [&](OutlinedPage &page, int grey) {
        page.draw([&](cv::Mat &image) {
            for (const int inset : {60, 66})
                cv::rectangle(image, {inset, inset}, {599 - inset, 799 - inset}, cv::Scalar::all(0),
                              2);
            for (int line = 0; line < 11; ++line)
                cv::putText(image, "Reflect my", {100, 130 + line * 52}, cv::FONT_HERSHEY_SIMPLEX,
                            .8, cv::Scalar::all(0), 2);
            scanned(image, grey);
        });
        page.paper->confidence = .9;
        page.paper->content_boundary = page.paper->boundary;
    };
    const auto withLayers = [&](OutlinedPage &page, const std::vector<cv::Point> &outline) {
        page.prepared->layers = pageLayers(size, outline, Layer::Foreground);
    };
    require(bilevelPixels(cv::Mat(4, 4, CV_8UC3, cv::Scalar::all(255))) &&
                !bilevelPixels(cv::Mat(4, 4, CV_8UC3, cv::Scalar(255, 255, 0))) &&
                !bilevelPixels(cv::Mat(4, 4, CV_8UC3, cv::Scalar::all(254))),
            "black-and-white pixels told wrongly");
    RenderOptions options;
    options.layer_crops = true;
    for (const char *crop : {"tight", "content"}) {
        options.crop = crop;
        OutlinedPage scan(size, frame, 2., 255);
        framed(scan, 0);
        withLayers(scan, inside);
        const auto planned = planCanvas(scan.document, 0, options);
        const auto check = planned.crop.value("layer_page_check", nlohmann::json::object());
        require(check.value("bilevel_scan_paper", false) &&
                    check.value("paper_corroborates_layer_page", false) &&
                    check.value("content_sides_beyond_layer_page", 0) >= 2 &&
                    planned.crop.value("layer_page_rejected", "") == "the layers' page is suspect",
                (std::string(crop) +
                 ": a scan's printed frame taken for its page's edge was "
                 "not suspect: " +
                 planned.crop.dump())
                    .c_str());
        const auto evidence = planned.crop.value("evidence", nlohmann::json::object());
        const auto engines = evidence.value("engines_bounds_flat", planned.crop.at("bounds_flat"));
        const PageProjection projection(scan.document.pages[0]);
        const auto low = projection.forward(
            cv::Point2d(engines[0][0].get<double>(), engines[0][1].get<double>()));
        const auto high = projection.forward(
            cv::Point2d(engines[1][0].get<double>(), engines[1][1].get<double>()));
        const auto bounds = canvasBounds(planned, projection);
        require(low.x <= 59. && low.y <= 59. && high.x >= 540. && high.y >= 739. &&
                    bounds.x <= 59. && bounds.y <= 59. && bounds.br().x >= 540. &&
                    bounds.br().y >= 739.,
                (std::string(crop) + ": the crop cut a scan's printed frame: " + described(bounds) +
                 ": " + planned.crop.dump())
                    .c_str());
        require(std::string(crop) != "content" ||
                    evidence.value("checks", nlohmann::json::object()).value("scan_page", false),
                "the content of a scan's page was checked in the models' page");
    }
    options.crop = "tight";
    OutlinedPage beside(size, frame, 2., 255);
    beside.draw([&](cv::Mat &image) {
        for (int line = 0; line < 12; ++line) {
            cv::putText(image, "Reflect", {40, 120 + line * 52}, cv::FONT_HERSHEY_SIMPLEX, .8,
                        cv::Scalar::all(0), 2);
            cv::putText(image, "my child", {340, 120 + line * 52}, cv::FONT_HERSHEY_SIMPLEX, .8,
                        cv::Scalar::all(0), 2);
        }
        scanned(image);
    });
    beside.paper->confidence = .9;
    beside.paper->content_boundary = beside.paper->boundary;
    withLayers(beside, {{20, 20}, {290, 20}, {290, 780}, {20, 780}});
    const auto one_side = planCanvas(beside.document, 0, options);
    const auto one_side_check = one_side.crop.value("layer_page_check", nlohmann::json::object());
    require(one_side_check.value("bilevel_scan_paper", false) &&
                one_side_check.value("content_sides_beyond_layer_page", 0) == 1 &&
                !one_side.crop.contains("layer_page_rejected"),
            "print beyond one side of a scan's layers' page made it suspect");
    OutlinedPage lid(size, frame, 2., 255);
    lid.draw([&](cv::Mat &image) {
        for (int line = 0; line < 11; ++line)
            cv::putText(image, "Reflect my child", {100, 130 + line * 52}, cv::FONT_HERSHEY_SIMPLEX,
                        .8, cv::Scalar::all(0), 2);
        scanned(image);
    });
    lid.paper->confidence = .9;
    lid.paper->content_boundary = lid.paper->boundary;
    withLayers(lid, inside);
    const auto sheet = planCanvas(lid.document, 0, options);
    require(!sheet.crop.contains("layer_page_rejected") &&
                !sheet.crop.value("layer_page_check", nlohmann::json::object())
                     .value("layer_page_suspect", true),
            "a sheet on a scanner's lid lost its page");
    OutlinedPage grey(size, frame, 2., 255);
    framed(grey, 40);
    withLayers(grey, inside);
    const auto photograph = planCanvas(grey.document, 0, options);
    const auto grey_check = photograph.crop.value("layer_page_check", nlohmann::json::object());
    require(!grey_check.value("bilevel_scan_paper", true) &&
                grey_check.value("content_sides_beyond_layer_page", 4) == 0 &&
                !grey_check.value("paper_corroborates_layer_page", true) &&
                !photograph.crop.contains("layer_page_rejected"),
            "a grey page's paper reaching beyond the layers' page all round was a reference");
}
void checkFaintStampFromPaperDetection() {
    const cv::Size size(600, 800);
    const std::vector<cv::Point> sheet{{50, 50}, {550, 50}, {550, 750}, {50, 750}};
    OutlinedPage page(size, sheet);
    page.draw([](cv::Mat &image) {
        for (int letter = 0; letter < 6; ++letter)
            cv::rectangle(image, {260 + letter * 15, 180}, {267 + letter * 15, 194},
                          cv::Scalar::all(216), 1);
    });
    page.paper->confidence = .9;
    page.paper->content_boundary = page.paper->boundary;
    const auto layers = pageLayers(size, sheet);
    const PageProjection projection(page.document.pages[0]);
    const auto content = measureLayerContent(page.document, page.document.pages[0], *layers,
                                             projection, false, page.paper.get(), false, {});
    const auto from_paper =
        content.content.diagnostics.value("content_from_paper_detection", nlohmann::json::object());
    const cv::Point2d low = content.geometry ? projection.forward(content.geometry->low)
                                             : cv::Point2d(),
                      high = content.geometry ? projection.forward(content.geometry->high)
                                              : cv::Point2d();
    require(from_paper.value("taken", false) && content.geometry && low.x <= 261. &&
                high.x >= 341. && low.y <= 181. && high.y >= 193.,
            ("a faint stamp the layers see nothing of was not the content: " + from_paper.dump() +
             " box " + std::to_string(low.x) + "," + std::to_string(low.y) + " to " +
             std::to_string(high.x) + "," + std::to_string(high.y))
                .c_str());
    OutlinedPage blank(size, sheet);
    blank.paper->confidence = .9;
    blank.paper->content_boundary = blank.paper->boundary;
    const auto nothing = measureLayerContent(blank.document, blank.document.pages[0], *layers,
                                             PageProjection(blank.document.pages[0]), false,
                                             blank.paper.get(), false, {});
    require(nothing.content.boundary.empty() && !nothing.geometry,
            "a blank page took content from the paper detection");
}
void checkContentWithinBoundingPaper() {
    const cv::Size size(600, 800);
    const std::vector<cv::Point> sheet{{50, 50}, {550, 50}, {550, 750}, {50, 750}};
    OutlinedPage page(size, sheet);
    page.draw([](cv::Mat &image) {
        cv::rectangle(image, {100, 10}, {300, 40}, cv::Scalar::all(20), cv::FILLED);
        cv::rectangle(image, {100, 300}, {400, 500}, cv::Scalar::all(20), cv::FILLED);
    });
    page.paper->confidence = .9;
    page.paper->content_boundary = page.paper->boundary;
    const std::vector<cv::Point> outline{{50, 0}, {550, 0}, {550, 750}, {50, 750}};
    const auto layers = pageLayers(size, outline);
    cv::rectangle(layers->printed, {100, 10}, {300, 40}, cv::Scalar(255), cv::FILLED);
    cv::rectangle(layers->printed, {100, 300}, {400, 500}, cv::Scalar(255), cv::FILLED);
    const PageProjection projection(page.document.pages[0]);
    const auto top = [&](bool within_paper) {
        const auto content =
            measureLayerContent(page.document, page.document.pages[0], *layers, projection, false,
                                page.paper.get(), within_paper, {});
        return content.geometry ? projection.forward(content.geometry->low).y : -1.;
    };
    const double unbounded = top(false), bounded = top(true);
    require(
        unbounded <= 11. && bounded >= 299. && bounded <= 301.,
        ("a mark above the sheet stayed content on a page bounded by the sheet: the box's top " +
         std::to_string(unbounded) + " unbounded, " + std::to_string(bounded) + " bounded")
            .c_str());
}
void checkLoneSpeckUnprotected() {
    const cv::Size size(600, 800);
    const std::vector<cv::Point> sheet{{50, 50}, {550, 50}, {550, 750}, {50, 750}};
    OutlinedPage page(size, sheet);
    const auto layers = pageLayers(size, sheet);
    for (int line = 0; line < 8; ++line)
        cv::putText(layers->printed, "Reflect my child", {120, 200 + line * 40},
                    cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar(255), 2);
    cv::rectangle(layers->printed, {470, 660}, {472, 662}, cv::Scalar(255), cv::FILLED);
    page.draw([&](cv::Mat &image) { image.setTo(cv::Scalar::all(20), layers->printed); });
    const PageProjection projection(page.document.pages[0]);
    const auto content = measureLayerContent(page.document, page.document.pages[0], *layers,
                                             projection, true, page.paper.get(), false, {});
    require(content.geometry && projection.forward(content.geometry->high).x >= 470. &&
                projection.forward(content.geometry->protected_high).x < 450. &&
                projection.forward(content.geometry->protected_low).x <= 125.,
            "a fleck far from a page's text was among the marks its Tight crop protects, or "
            "left out of its content");
}
void checkNonFiniteOutlinePoints() {
    cv::Mat image(800, 600, CV_8UC3, cv::Scalar::all(240));
    cv::putText(image, "PAGE", {220, 420}, cv::FONT_HERSHEY_SIMPLEX, 1.5, cv::Scalar::all(20), 3);
    cv::rectangle(image, {8, 8}, {30, 30}, cv::Scalar::all(20), cv::FILLED);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const PaperOutline page{
        {{100., 100.}, {500., 100.}, {500., 700.}, {100., 700.}}, 1., 0., json::object()};
    auto altered = page;
    altered.boundary.insert(altered.boundary.begin() + 2, cv::Point2d(nan, nan));
    require(detectPrintedContent(image, altered).boundary ==
                detectPrintedContent(image, page).boundary,
            "a non-finite outline point became a vertex of the content search");
    altered.boundary = {{100., 100.}, {nan, 300.}, {500., 700.}, {nan, nan}};
    bool refused = false;
    try {
        (void)detectPrintedContent(image, altered);
    } catch (const PaperAreaNotFound &) {
        refused = true;
    }
    require(refused, "an outline of two finite points was searched for content");
}
void checkSliverBetweenSamples() {
    cv::Mat image(1024, 1024, CV_8UC3, cv::Scalar::all(200));
    image.at<cv::Vec3b>(500, 12) = cv::Vec3b::all(40);
    const PaperOutline sliver{
        {{9., 100.}, {15., 100.}, {15., 900.}, {9., 900.}}, 1., 0., json::object()};
    const auto content = detectPrintedContent(image, sliver);
    require(content.diagnostics.at("minimum_component_pixels") == 2 && content.boundary.empty(),
            "a sliver between the sampling grid's points was taken for a bilevel scan");
}
} // namespace
int main() {
    try {
        checkTightPhotographCoverage();
        checkContentBounds();
        checkBlankAndPhysicalFrame();
        checkDarkSheet();
        checkPhysicalCropPreparation();
        checkInteriorCropGrid();
        checkProtectedInkWithoutSearchPadding();
        checkClippedPaperAndSeparateLeaves();
        checkFeaturelessGutter();
        checkBraceBesideGutter();
        checkDarkerFacingLeaf();
        checkPassthroughCropScale();
        checkReversedPrint();
        checkClassicTightAndLoose();
        checkLightLettering();
        checkBlankHintsAndRuledPaper();
        checkPhotographicFlecksAndBinding();
        checkPrintedRulesTouchingScanEdges();
        checkColoredForegroundOnDesk();
        checkFaintEdgeOnLightBackground();
        checkPeripheralOcclusionAndColoredInk();
        checkRuledPageUnderFallingLight();
        checkSlipOnSheet();
        checkLetteredPageOnPaleDesk();
        checkDecorativeFrameInsidePaper();
        checkPaperLeavingPhotograph();
        checkFrameJoinedToPaperEdge();
        checkStackedLeafEdges();
        checkObjectsAndTraces();
        checkLayerPageCheck();
        checkSheetOnBacking(48);
        checkSheetOnBacking(168);
        checkSheetOnBacking(45, 4);
        checkBilevelScanPaper();
        checkFaintStampFromPaperDetection();
        checkContentWithinBoundingPaper();
        checkLoneSpeckUnprotected();
        checkNonFiniteOutlinePoints();
        checkSliverBetweenSamples();
        std::cout << "PASS: content bounds, exact pixel margins, blank output, physical frame, "
                     "clipped facing leaves, a brace beside the gutter, a darker leaf facing a "
                     "brighter one, light lettering and faint edges on light "
                     "backgrounds, ruled pages in fading light, slips on sheets, leaf edges "
                     "stacked beyond a page, the Tight rectangle inside and the Loose box "
                     "around the paper, objects and traces, the layers' page checked against "
                     "the paper's print (a black-and-white scan's paper too), non-finite "
                     "outline points, slivers between samples\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
