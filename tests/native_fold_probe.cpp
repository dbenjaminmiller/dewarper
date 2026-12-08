#include "dewarper/image_io.hpp"
#include "dewarper/layer_separation.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/paper_detection.hpp"
#include "dewarper/pipeline.hpp"
#include "../src/fold_material.hpp"
#include "../src/layer_crop.hpp"
#include "../src/page_boundary.hpp"
#include "../src/pipeline_internal.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <iostream>
#include <string>

using nlohmann::json;
using namespace dewarper;

namespace {
json points(const std::vector<cv::Point2d> &values) {
    json result = json::array();
    for (auto p : values)
        result.push_back({p.x, p.y});
    return result;
}
json points(const std::vector<cv::Point> &values) {
    json result = json::array();
    for (auto p : values)
        result.push_back({p.x, p.y});
    return result;
}
json componentBoxes(const cv::Mat &mask, std::size_t limit = 4000) {
    cv::Mat labels, statistics, centers;
    const int count = cv::connectedComponentsWithStats(mask, labels, statistics, centers, 8);
    std::vector<std::array<int, 5>> boxes;
    for (int label = 1; label < count; ++label)
        boxes.push_back({statistics.at<int>(label, cv::CC_STAT_LEFT),
                         statistics.at<int>(label, cv::CC_STAT_TOP),
                         statistics.at<int>(label, cv::CC_STAT_WIDTH),
                         statistics.at<int>(label, cv::CC_STAT_HEIGHT),
                         statistics.at<int>(label, cv::CC_STAT_AREA)});
    std::sort(boxes.begin(), boxes.end(), [](const auto &a, const auto &b) { return a[4] > b[4]; });
    if (boxes.size() > limit)
        boxes.resize(limit);
    json result = json::array();
    for (const auto &box : boxes)
        result.push_back(box);
    return result;
}
json flatRectangle(const detail::PageProjection &projection, cv::Point2d low, cv::Point2d high) {
    std::vector<cv::Point2d> flat;
    for (int k = 0; k < 40; ++k) {
        const double t = k / 40.;
        flat.emplace_back(low.x + (high.x - low.x) * t, low.y);
        flat.emplace_back(high.x, low.y + (high.y - low.y) * t);
        flat.emplace_back(high.x - (high.x - low.x) * t, high.y);
        flat.emplace_back(low.x, high.y - (high.y - low.y) * t);
    }
    std::vector<cv::Point2d> ordered;
    for (int side = 0; side < 4; ++side)
        for (int k = 0; k < 40; ++k)
            ordered.push_back(flat[4 * k + side]);
    return points(projection.forward(ordered));
}
json cropPlan(const Document &document, std::size_t page, const detail::PageProjection &projection,
              const std::string &mode, bool layer_crops) {
    RenderOptions options;
    options.crop = mode;
    options.layer_crops = layer_crops;
    options.crop_background = "transparent";
    json result = {{"mode", mode}, {"layer_crops", layer_crops}};
    try {
        const auto canvas = planCanvas(document, page, options);
        auto report = canvas.report();
        const auto &crop = report["crop"];
        if (crop.is_object() && crop.contains("bounds_flat") && !crop.value("blank", false)) {
            const auto &bounds = crop["bounds_flat"];
            result["outline"] = flatRectangle(projection, {bounds[0][0], bounds[0][1]},
                                              {bounds[1][0], bounds[1][1]});
        }
        if (crop.is_object()) {
            result["blank"] = crop.value("blank", false);
            result["no_op"] = crop.value("no_op", false);
            if (crop.contains("physical_boundary_source"))
                result["physical_boundary"] = crop["physical_boundary_source"];
            if (crop.contains("detection") && crop["detection"].is_object()) {
                const auto &detection = crop["detection"];
                for (const auto key :
                     {"folds", "bindings", "clipped_at_folds", "folds_within_print", "frame_filled",
                      "method", "confidence", "layers"})
                    if (detection.contains(key)) {
                        if (std::string(key) == "layers")
                            result["detection"]["layers_folds"] =
                                detection["layers"].value("folds", json());
                        else
                            result["detection"][key] = detection[key];
                    }
                if (detection.contains("ownership"))
                    result["detection"]["ownership"] = detection["ownership"];
            }
        }
        if (report.contains("warnings"))
            result["warnings"] = report["warnings"];
    } catch (const std::exception &error) {
        result["error"] = error.what();
    }
    return result;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 2)
            throw std::runtime_error(
                "usage: dewarper-fold-probe IMAGE [--analysis-size N] [--1 | --2] [--no-layers | "
                "--folds-only | --split]");
        AnalysisOptions options;
        bool layers = true, folds_only = false, split = false;
        for (int i = 2; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--analysis-size" && i + 1 < argc)
                options.analysis_size = std::stoi(argv[++i]);
            else if (argument == "--1")
                options.page_count = 1;
            else if (argument == "--2")
                options.page_count = 2;
            else if (argument == "--no-layers")
                layers = false;
            else if (argument == "--folds-only")
                folds_only = true;
            else if (argument == "--split")
                split = true;
            else
                throw std::runtime_error("unknown argument " + argument);
        }
        if (folds_only) {
            const auto image = readImage(argv[1], 0, std::nullopt);
            const double scale = detail::analysisScale(image.bgr.size(), options.analysis_size);
            cv::Mat analysis, gray;
            detail::analysisImages(image.bgr, scale, analysis, gray);
            json result = {{"source", argv[1]},
                           {"analysis_size", {analysis.cols, analysis.rows}},
                           {"analysis_scale", scale},
                           {"folds", json::array()}};
            for (const auto &fold : findPageFolds(analysis))
                result["folds"].push_back({{"points", points(fold.points)},
                                           {"support", fold.support},
                                           {"diagnostics", fold.diagnostics}});
            std::cout << result.dump() << '\n';
            return 0;
        }
        const auto document = openDocument(argv[1], options);
        const auto analysis = analysisPixels(document);
        json result = {{"source", argv[1]},
                       {"analysis_size", {analysis.cols, analysis.rows}},
                       {"analysis_scale", document.analysis_scale},
                       {"assessment", document.assessment},
                       {"page_count", document.pages.size()}};
        const auto found = detail::foundPageFolds(document);
        result["folds"] = json::array();
        for (const auto &fold : *found)
            result["folds"].push_back({{"points", points(fold.points)},
                                       {"support", fold.support},
                                       {"strong", detail::stronglyObservedFold(fold)},
                                       {"diagnostics", fold.diagnostics}});
        if (split) {
            result["quarter_turns"] = document.image.automatic_quarter_turns;
            result["pages"] = json::array();
            for (std::size_t page = 0; page < document.pages.size(); ++page) {
                const auto &fit = document.pages[page];
                json entry = {{"mode", fit.model.diagnostics.value("mode", "")},
                              {"staves", fit.staves.size()},
                              {"division", fit.model.diagnostics.value("spread_division", "")}};
                if (fit.model.diagnostics.contains("source_region"))
                    entry["source_region"] = fit.model.diagnostics["source_region"];
                json ends = json::array();
                for (const auto &staff : fit.staves)
                    if (!staff.x.empty())
                        ends.push_back({staff.left ? staff.left->x : staff.x.front(),
                                        staff.right ? staff.right->x : staff.x.back(),
                                        staff.left ? staff.left->y : 0.});
                entry["staff_ends"] = ends;
                entry["folds"] = json::array();
                for (const auto &bound : automaticPageFolds(document, page))
                    entry["folds"].push_back(
                        {{"page_side", bound.page_side}, {"points", points(bound.fold.points)}});
                if (document.pages.size() == 2)
                    entry["meeting"] = points(detail::meetingLine(document, page).points);
                result["pages"].push_back(std::move(entry));
            }
            std::cout << result.dump() << '\n';
            return 0;
        }
        result["pages"] = json::array();
        for (std::size_t page = 0; page < document.pages.size(); ++page) {
            const auto &fit = document.pages[page];
            json entry = {{"mode", fit.model.diagnostics.value("mode", "")},
                          {"page_side", fit.model.diagnostics.value("page_side", "")},
                          {"staves", fit.staves.size()},
                          {"music_bounds", fit.model.music_bounds}};
            if (fit.model.diagnostics.contains("source_region"))
                entry["source_region"] = fit.model.diagnostics["source_region"];
            const auto projection = detail::preparedProjection(document, page);
            entry["reference"] =
                flatRectangle(*projection, {fit.model.music_bounds[0], fit.model.music_bounds[1]},
                              {fit.model.music_bounds[2], fit.model.music_bounds[3]});
            const auto print = detail::targetInkOutline(fit, *found, .01 * analysis.cols);
            entry["print_outline"] = points(print);
            json measured;
            const auto bounding =
                boundingFolds(document, page, *found, print, .005 * analysis.cols, &measured, {});
            entry["fold_ownership"] = measured;
            entry["bounding_folds"] = json::array();
            for (const auto &bound : bounding)
                entry["bounding_folds"].push_back(
                    {{"page_side", bound.page_side}, {"points", points(bound.fold.points)}});
            try {
                std::vector<PageModel> others;
                for (std::size_t i = 0; i < document.pages.size(); ++i)
                    if (i != page)
                        others.push_back(document.pages[i].model);
                const auto detected =
                    document.pages.size() == 1 && fit.staves.empty() && !fit.evidence
                        ? detectPhysicalPage(analysis)
                        : detectPhysicalPage(analysis, fit.model, others);
                entry["paper_detected"] = {{"boundary", points(detected.boundary)},
                                           {"confidence", detected.confidence},
                                           {"diagnostics", detected.diagnostics}};
                entry["paper_detected"]["diagnostics"].erase("boundary_refinement");
            } catch (const PaperAreaNotFound &error) {
                entry["paper_detected"] = {{"error", error.what()}};
            }
            std::optional<PaperOutline> paper;
            try {
                paper = detail::measureCropPaper(document, page);
                entry["paper"] = {{"boundary", points(paper->boundary)},
                                  {"confidence", paper->confidence},
                                  {"diagnostics", paper->diagnostics}};
                entry["paper"]["diagnostics"].erase("boundary_refinement");
                auto source_paper = *paper;
                source_paper.observed_mask.release();
                for (auto &point : source_paper.boundary)
                    point /= document.analysis_scale;
                for (auto &point : source_paper.content_boundary)
                    point /= document.analysis_scale;
                source_paper.uncertainty_px /= document.analysis_scale;
                const auto content =
                    detectPrintedContent(sourceImage(document).bgr, source_paper,
                                         detail::assessedBlank(fit, document).value_or(false));
                json boxes = json::array();
                for (const auto &box : content.diagnostics.value("component_bounds", json::array()))
                    boxes.push_back({box[0].get<double>() * document.analysis_scale,
                                     box[1].get<double>() * document.analysis_scale,
                                     box[2].get<double>() * document.analysis_scale,
                                     box[3].get<double>() * document.analysis_scale});
                entry["content"] = {{"components", content.diagnostics.value("components", 0)},
                                    {"blank", content.diagnostics.value("blank", true)},
                                    {"boxes", boxes}};
            } catch (const PaperAreaNotFound &error) {
                entry["paper"] = {{"error", error.what()}};
            }
            if (layers) {
                try {
                    const auto measured_layers =
                        detail::measureLayersWithPaper(document, page, paper ? &*paper : nullptr);
                    entry["layers"] = {
                        {"outline", points(measured_layers.outline)},
                        {"tight_outline", points(measured_layers.tight_outline)},
                        {"folds", measured_layers.diagnostics.value("folds", json())}};
                    const auto content = detail::layerContentCropMask(
                        document, fit, measured_layers, false, paper ? &*paper : nullptr);
                    entry["layers"]["content_boxes"] = componentBoxes(content);
                    entry["layers"]["page_boxes"] =
                        componentBoxes(detail::layerPageMask(measured_layers), 16);
                } catch (const std::exception &error) {
                    entry["layers"] = {{"error", error.what()}};
                }
            }
            entry["crops"] = json::array();
            for (const bool layer_crops : {false, true}) {
                if (layer_crops && !layers)
                    continue;
                for (const auto mode : {"tight", "loose", "content", "content-layer"})
                    entry["crops"].push_back(
                        cropPlan(document, page, *projection, mode, layer_crops));
            }
            result["pages"].push_back(std::move(entry));
        }
        std::cout << result.dump() << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
