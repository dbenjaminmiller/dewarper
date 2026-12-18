#include "../src/pipeline_internal.hpp"
#include "../src/interior_crop.hpp"
#include "../src/render_cache.hpp"
#include <iostream>

using namespace dewarper;
using namespace dewarper::detail;

namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
ContentCropGeometry inkBounds(cv::Point2d low, cv::Point2d high) {
    ContentCropGeometry ink;
    ink.low = ink.robust_low = ink.protected_low = low;
    ink.high = ink.robust_high = ink.protected_high = high;
    ink.robust_samples = 4;
    ink.protected_samples = {low, {high.x, low.y}, high, {low.x, high.y}};
    return ink;
}

Canvas sampledCrop(const PhysicalCropGeometry &geometry, const InteriorCrop &interior,
                   double x_density, double y_density) {
    const PageModel model(cv::Matx33d::eye(), {0., 0., 1.}, 1., {0., 0.}, 0., 0., 1.);
    const PageProjection projection(model);
    PaperOutline paper;
    paper.boundary = geometry.flat;
    paper.uncertainty_px = 0.;
    Canvas canvas;
    canvas.origin = {0., 0.};
    canvas.ppu = x_density;
    canvas.yppu = y_density;
    canvas.size = {int(10 * x_density) + 1, int(10 * y_density) + 1};
    Options options;
    options.crop = "tight";
    return cropCanvas(canvas, paper, projection, options, &geometry, &interior);
}
Document layerFixture(bool recovered, bool guarded, bool fills_frame = true) {
    Document document;
    document.assessment = nlohmann::json::object();
    document.image.bgr = cv::Mat(100, 100, CV_8UC3, cv::Scalar::all(255));
    document.analysis_bgr = document.image.bgr;
    document.gray = cv::Mat(100, 100, CV_8U, cv::Scalar(255));
    document.analysis_scale = 1.;
    document.pages.push_back(unwarpedFit(document.gray.size()));
    const auto prepared = preparedPage(*document.render_cache, document, 0);
    auto paper = std::make_shared<PaperOutline>();
    paper->boundary = {{0, 0}, {99, 0}, {99, 99}, {0, 99}};
    paper->confidence = 1.;
    prepared->paper = paper;
    auto layers = std::make_shared<LayerMeasurements>();
    layers->labels = cv::Mat(100, 100, CV_8U, cv::Scalar(static_cast<int>(Layer::Background)));
    const cv::Rect page = fills_frame ? cv::Rect(0, 0, 100, 100) : cv::Rect(10, 10, 80, 80);
    layers->labels(page).setTo(static_cast<int>(Layer::Page));
    layers->printed = cv::Mat::zeros(100, 100, CV_8U);
    layers->handwriting = cv::Mat::zeros(100, 100, CV_8U);
    layers->ambiguous_print = cv::Mat::zeros(100, 100, CV_8U);
    layers->outline = {{page.x, page.y},
                       {page.br().x - 1, page.y},
                       {page.br().x - 1, page.br().y - 1},
                       {page.x, page.br().y - 1}};
    if (guarded)
        layers->tight_outline = {{0, 0}, {80, 0}, {80, 99}, {0, 99}};
    if (recovered)
        layers->diagnostics["recovered_page_support"] = {{"physical_uncertainty_pixels", 20.},
                                                         {"tight_added_pixels", 0}};
    prepared->layers = layers;
    return document;
}

void checkLayerSupportIntegration() {
    const auto crop = [](const Document &document, const std::string &mode) {
        RenderOptions options;
        options.crop = mode;
        options.layer_crops = true;
        const auto result = planCanvas(document, 0, options);
        require(result.crop_failure_code.empty(), "prepared layer crop unexpectedly failed");
        return result;
    };
    for (const bool loose_first : {false, true}) {
        const auto document = layerFixture(true, true);
        const auto first = crop(document, loose_first ? "loose" : "tight");
        const auto second = crop(document, loose_first ? "tight" : "loose");
        const auto &tight = loose_first ? second : first;
        const auto &loose = loose_first ? first : second;
        require(!tight.crop.at("no_op").get<bool>() && tight.size.width < 80 &&
                    tight.crop.at("physical_boundary_source").at(1).at(0) == 80. &&
                    tight.crop.at("detection").at("recovery_guard_applied_to_support").get<bool>(),
                "full recovered labels bypassed their separate guarded Tight contour");
        require(loose.crop.at("no_op").get<bool>() && loose.size == cv::Size(100, 100),
                "guarded Tight support changed full-frame Loose cropping");
        for (const auto *previous : {&tight, &loose}) {
            const auto repeated = crop(document, previous->crop.at("mode").get<std::string>());
            require(repeated.origin == previous->origin && repeated.size == previous->size &&
                        repeated.crop == previous->crop,
                    "switching crop modes reused incompatible cached layer geometry");
        }
    }
    for (const bool recovered : {false, true}) {
        const auto document = layerFixture(recovered, false);
        for (const auto *mode : {"tight", "loose"}) {
            const auto result = crop(document, mode);
            require(result.crop.at("no_op").get<bool>() && result.size == cv::Size(100, 100),
                    "unchanged full-frame support stopped being a no-op");
        }
    }
    for (const bool loose_first : {false, true}) {
        const auto document = layerFixture(true, false, false);
        const auto first = crop(document, loose_first ? "loose" : "tight");
        const auto second = crop(document, loose_first ? "tight" : "loose");
        const auto &tight = loose_first ? second : first;
        const auto &loose = loose_first ? first : second;
        require(tight.crop.at("uncertainty_analysis_pixels") == 2. &&
                    loose.crop.at("uncertainty_analysis_pixels") == 20. &&
                    tight.crop.at("uncertainty_flat").get<double>() <
                        loose.crop.at("uncertainty_flat").get<double>() / 9.,
                "recovery without a distinct contour mixed Tight and Loose uncertainty caches");
        const auto prepared = preparedPage(*document.render_cache, document, 0);
        require(prepared->layer_tight_geometry && prepared->layer_physical_geometry &&
                    prepared->layer_tight_geometry != prepared->layer_physical_geometry,
                "recovered geometry with different guards shared one measurement slot");
    }
}
} // namespace

int main() {
    try {
        const PhysicalCropGeometry page{{{0, 0}, {10, 0}, {10, 10}, {0, 10}}, {0, 0}, {10, 10}, 0.};
        const auto ink = inkBounds({.01, 4.}, {.02, 6.});
        const auto interior = measureInteriorCrop(page, {}, &ink);
        require(interior.has_protected_content && !interior.content_conflict,
                "fixture failed to preserve continuous content geometry");
        require(interior.protected_area == cv::Rect2d(ink.low, ink.high),
                "reported content bounds still include search-grid padding");
        const auto coarse = sampledCrop(page, interior, 1., 1.);
        require(coarse.origin == cv::Point2d(0., 1.) && coarse.size == cv::Size(10, 9),
                "a side cutting a mark by under a pixel did not move out by one pixel alone");
        require(!coarse.crop.at("content_sampling_conflict").get<bool>() &&
                    !coarse.crop.at("content_conflict").get<bool>() && coarse.warnings.empty(),
                "a mark made whole by one output pixel still warned");
        const auto beside = inkBounds({-.003, 4.}, {.02, 6.});
        const auto close = measureInteriorCrop(page, {}, &beside);
        const auto detailed = sampledCrop(page, close, 1000., 1000.);
        require(detailed.origin.x - .0005 <= beside.low.x &&
                    !detailed.crop.at("content_sampling_conflict").get<bool>(),
                "search-grid tolerance discarded a mark spanning several output pixels");
        auto far = interior;
        far.protected_area = cv::Rect2d(cv::Point2d(-1.2, 4.), cv::Point2d(.02, 6.));
        far.protected_samples = {far.protected_area.tl(), far.protected_area.br()};
        const auto lossy = sampledCrop(page, far, 1., 1.);
        require(lossy.origin == cv::Point2d(1., 1.) &&
                    lossy.crop.at("content_sampling_conflict").get<bool>() &&
                    lossy.crop.at("content_conflict").get<bool>() && lossy.warnings.size() == 1 &&
                    lossy.warnings.front().english().find("Output sampling cannot preserve") == 0,
                "a mark cut by more than a pixel was lost without a warning");
        const auto fine = sampledCrop(page, interior, 100., 100.);
        require(!fine.crop.at("content_sampling_conflict").get<bool>() &&
                    !fine.crop.at("content_conflict").get<bool>() && fine.warnings.empty(),
                "a coarse render poisoned density-independent interior reuse");
        require(!interior.content_conflict,
                "canvas sampling mutated its cached immutable interior measurement");

        const PageModel flat(cv::Matx33d::eye(), {0., 0., 1.}, 1., {0., 0.}, 0., 0., 1.);
        PrintedContent dense;
        for (int i = 0; i < 3 * 4096; ++i)
            dense.notation_boundary.emplace_back(5. + (i % 7) * .1, 5. + (i % 5) * .1);
        dense.notation_boundary[1] = {.01, 5.};
        dense.boundary = dense.notation_boundary;
        const auto many = measureContentCrop(dense, PageProjection(flat), 1.);
        const cv::Rect2d beside_outermost(many.protected_low + cv::Point2d(.001, -1.),
                                          many.protected_high + cv::Point2d(1., 1.));
        require(cutsMarks(beside_outermost, many.protected_samples, 0.),
                "the samples of many marks lost the outermost mark");

        const auto horizontal = inkBounds({4., .01}, {6., .02});
        const auto wide = measureInteriorCrop(page, {}, &horizontal);
        const auto short_output = sampledCrop(page, wide, 100., 1.);
        require(short_output.origin.y == 0. &&
                    !short_output.crop.at("content_sampling_conflict").get<bool>(),
                "height-adjusted sampling cut a mark at the top");

        const auto point = inkBounds({.01, 5.}, {.01, 5.});
        const auto point_interior = measureInteriorCrop(page, {}, &point);
        const auto point_crop = sampledCrop(page, point_interior, 1., 1.);
        require(point_interior.has_protected_content && point_crop.origin.x == 0. &&
                    !point_crop.crop.at("content_sampling_conflict").get<bool>(),
                "zero-area content bounds were confused with absent content");

        const auto outside = inkBounds({-1., 4.}, {1., 6.});
        const auto impossible = measureInteriorCrop(page, {}, &outside);
        const auto conflict = sampledCrop(page, impossible, 100., 100.);
        require(impossible.content_conflict && impossible.beyond_page &&
                    impossible.rectangle.x <= -1. && conflict.warnings.size() == 1 &&
                    conflict.warnings.front().english().find("A background-free page crop") == 0 &&
                    conflict.crop.value("reaches_beyond_page", false),
                "content beyond the page was cut, or its conflict mislabeled as a sampling issue");
        const auto plain = sampledCrop(page, measureInteriorCrop(page), 1., 1.);
        require(!plain.crop.contains("content_constraint") && plain.warnings.empty(),
                "unconstrained physical cropping acquired content warnings");
        checkLayerSupportIntegration();
        std::cout << "interior content sampling checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
