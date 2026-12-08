#include "dewarper/pipeline.hpp"
#include "../src/pipeline_internal.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
double difference(const cv::Mat &a, const cv::Mat &b) {
    if (a.size() != b.size() || a.type() != b.type())
        return -1;
    return a.empty() ? 0 : cv::norm(a, b, cv::NORM_INF);
}
std::string text(const cv::Size &size) {
    return std::to_string(size.width) + "x" + std::to_string(size.height);
}
cv::Point2d flat(const Canvas &canvas, cv::Point2d pixel) {
    const auto size = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
    switch (canvas.quarter_turns) {
    case 1:
        pixel = {size.width - 1. - pixel.y, pixel.x};
        break;
    case 2:
        pixel = {size.width - 1. - pixel.x, size.height - 1. - pixel.y};
        break;
    case 3:
        pixel = {pixel.y, size.height - 1. - pixel.x};
        break;
    }
    return canvas.origin + cv::Point2d(pixel.x / canvas.ppu, pixel.y / canvas.yppu);
}
template <typename Function> bool refused(Function function) {
    try {
        function();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-region-check";
        fs::create_directories(folder);
        cv::Mat image(1000, 760, CV_8UC3, cv::Scalar(40, 45, 50));
        cv::rectangle(image, {80, 60}, {680, 940}, cv::Scalar(200, 220, 235), cv::FILLED);
        for (int row = 0; row < 16; ++row)
            cv::putText(image, "REGION TEXT " + std::to_string(row), {130, 130 + row * 50},
                        cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar::all(25), 2, cv::LINE_AA);
        const auto source = folder / "region.tif";
        writeTiff(source, image, {});
        AnalysisOptions analysis;
        analysis.page_count = 1;
        analysis.music = false;
        analysis.crinkled = false;
        const auto document = openDocument(source, analysis);

        for (const bool cropped : {false, true})
            for (int turns = 0; turns < 4; ++turns) {
                RenderOptions options;
                options.quarter_turns = turns;
                if (cropped) {
                    options.crop = "loose";
                    options.crop_background = "transparent";
                    options.extra_crop_margin = 24;
                }
                const std::string name = std::string(cropped ? "cropped" : "uncropped") +
                                         ", turned " + std::to_string(turns);
                const auto output = planCanvas(document, 0, options).size;
                const auto whole = renderPreview(document, 0, options, {4000, 4000});
                require(whole.bgr.size() == output && whole.output_size == output,
                        name + ": a full-resolution preview is not the output's size");
                require(whole.alpha.empty() != cropped,
                        name + ": the transparent crop's alpha is missing or extra");
                const auto reduced = renderPreview(document, 0, options, {200, 200});
                require(reduced.output_size == output && reduced.bgr.cols <= 200 &&
                            reduced.bgr.rows <= 200,
                        name + ": a reduced preview does not know its output's size");

                const cv::Rect region(output.width / 5, output.height / 3, output.width / 2,
                                      output.height / 4);
                const auto part = renderRegion(document, 0, options, region, 1.);
                require(part.output_size == output && part.canvas.size == region.size(),
                        name + ": a region is " + text(part.bgr.size()) + ", not " +
                            text(region.size()));
                const double pixels = difference(part.bgr, whole.bgr(region));
                const double alpha = cropped ? difference(part.alpha, whole.alpha(region))
                                             : double(!part.alpha.empty());
                require(pixels >= 0 && pixels <= 1 && alpha >= 0 && alpha <= 1,
                        name + ": a region differs from the whole output by " +
                            std::to_string(pixels) + " (alpha " + std::to_string(alpha) + ")");
                for (const cv::Point corner :
                     {cv::Point(0, 0), cv::Point(part.canvas.size.width - 1, 0),
                      cv::Point(0, part.canvas.size.height - 1)}) {
                    const auto a = flat(part.canvas, corner);
                    const auto b =
                        flat(whole.canvas, cv::Point2d(corner) + cv::Point2d(region.tl()));
                    require(cv::norm(a - b) < 1e-6 * (1. + cv::norm(b)),
                            name + ": a region's canvas places its pixels elsewhere");
                }

                const double half = double(output.height / 2) / output.height;
                const auto low = renderRegion(document, 0, options, {{0, 0}, output}, half);
                const auto preview =
                    renderPreview(document, 0, options, {output.width, output.height / 2});
                require(low.bgr.size() == preview.bgr.size() &&
                            difference(low.bgr, preview.bgr) <= 1,
                        name + ": a half-density region is not the half-size preview");
                const auto corner =
                    renderRegion(document, 0, options, {output.width - 10, -20, 50, 40}, 1.);
                require(corner.bgr.size() == cv::Size(10, 20) &&
                            difference(corner.bgr, whole.bgr({output.width - 10, 0, 10, 20})) <= 1,
                        name + ": a region beyond the output is not clipped to it");
                const auto fifth = renderRegion(document, 0, options, region, .2);
                require(fifth.bgr.size() ==
                            cv::Size(cvRound(region.width * .2), cvRound(region.height * .2)),
                        name + ": a reduced region is " + text(fifth.bgr.size()));
            }

        RenderOptions options;
        require(refused([&] { renderRegion(document, 0, options, {0, 0, 10, 10}, 0.); }) &&
                    refused([&] { renderRegion(document, 0, options, {0, 0, 10, 10}, 1.5); }),
                "a region's density must be above 0 and at most 1");
        require(refused([&] { renderRegion(document, 0, options, {-50, -50, 20, 20}, 1.); }),
                "a region outside the output was rendered");
        options.diagnostic = true;
        require(refused([&] { renderRegion(document, 0, options, {0, 0, 10, 10}, 1.); }),
                "a diagnostic render gave a region");

        cv::Mat blank(600, 440, CV_8UC3);
        cv::randn(blank, cv::Scalar::all(235), cv::Scalar::all(4));
        const auto blank_source = folder / "blank.tif";
        writeTiff(blank_source, blank, {});
        const auto passed = openDocument(blank_source, analysis);
        require(passed.pages.front().model.diagnostics.value("mode", "") == "passthrough",
                "the blank page was not passed through");
        for (int sizing = 0; sizing < 4; ++sizing)
            for (int turns = 0; turns < 4; ++turns) {
                RenderOptions turned;
                turned.quarter_turns = turns;
                turned.scale = sizing == 1 ? .63 : sizing == 2 ? 1.7 : 1.;
                if (sizing == 3) {
                    turned.width = 317;
                    turned.height = 1.35;
                }
                const std::string label = "passthrough sizing " + std::to_string(sizing) +
                                          ", rotation " + std::to_string(turns);
                const auto whole = renderPreview(passed, 0, turned, {4000, 4000});
                const cv::Rect region(whole.bgr.cols / 4, whole.bgr.rows / 3, whole.bgr.cols / 2,
                                      whole.bgr.rows / 3);
                const auto part = renderRegion(passed, 0, turned, region, 1.);
                const double pixels = difference(part.bgr, whole.bgr(region));
                require(whole.output_size == whole.bgr.size() && pixels >= 0 && pixels <= 1,
                        label + ": a region differs from its whole output");
                const auto path = folder / ("passthrough-" + std::to_string(sizing) + "-" +
                                            std::to_string(turns) + ".tif");
                exportDocument(passed, path, turned);
                require(difference(readImage(path, 0, 0).bgr, whole.bgr) <= 1,
                        label + ": preview and exported TIFF disagree");
                const double density = double(whole.bgr.rows / 2) / whole.bgr.rows;
                const auto low =
                    renderRegion(passed, 0, turned, {{0, 0}, whole.bgr.size()}, density);
                const auto preview =
                    renderPreview(passed, 0, turned, {whole.bgr.cols, whole.bgr.rows / 2});
                require(difference(low.bgr, preview.bgr) >= 0 &&
                            difference(low.bgr, preview.bgr) <= 1,
                        label + ": reduced region and preview disagree");
                const auto small = renderRegion(passed, 0, turned, region, .37);
                const auto photo = detail::rotatedPixels(blank, turns);
                cv::Mat x(small.bgr.size(), CV_32F), y(small.bgr.size(), CV_32F), reference;
                const double across = double(region.width) / x.cols * photo.cols / whole.bgr.cols,
                             down = double(region.height) / x.rows * photo.rows / whole.bgr.rows;
                const double level = detail::pyramidLevel(std::max({1., across, down}));
                std::vector<cv::Mat> pyramid;
                cv::buildPyramid(photo, pyramid, int(std::ceil(level)));
                for (int k = int(level); k < int(pyramid.size()); ++k) {
                    for (int row = 0; row < x.rows; ++row)
                        for (int col = 0; col < x.cols; ++col) {
                            x.at<float>(row, col) =
                                float(((region.x + (col + .5) * region.width / x.cols) *
                                           photo.cols / whole.bgr.cols -
                                       .5) /
                                      (1 << k));
                            y.at<float>(row, col) =
                                float(((region.y + (row + .5) * region.height / x.rows) *
                                           photo.rows / whole.bgr.rows -
                                       .5) /
                                      (1 << k));
                        }
                    cv::Mat sample;
                    cv::remap(pyramid[k], sample, x, y, cv::INTER_LANCZOS4, cv::BORDER_REPLICATE);
                    if (reference.empty())
                        reference = sample;
                    else
                        cv::addWeighted(reference, k - level, sample, 1 - (k - level), 0,
                                        reference);
                }
                for (const cv::Point corner :
                     {cv::Point(0, 0), cv::Point(x.cols - 1, x.rows - 1)}) {
                    const cv::Point2d at(region.x + (corner.x + .5) * region.width / x.cols - .5,
                                         region.y + (corner.y + .5) * region.height / x.rows - .5);
                    require(cv::norm(flat(small.canvas, corner) - flat(whole.canvas, at)) < 1e-6,
                            label + ": reduced region reports different pixel coordinates");
                }
                require(difference(reference, small.bgr) <= 1,
                        label + ": reduced region samples a different source footprint");
            }
        Document missing_paper;
        missing_paper.image.bgr = cv::Mat(40, 1, CV_8UC3, cv::Scalar::all(0));
        missing_paper.analysis_bgr = missing_paper.image.bgr;
        cv::cvtColor(missing_paper.analysis_bgr, missing_paper.gray, cv::COLOR_BGR2GRAY);
        missing_paper.analysis_scale = 1.;
        missing_paper.pages.push_back(detail::unwarpedFit(missing_paper.gray.size()));
        RenderOptions no_paper;
        no_paper.crop = "loose";
        std::vector<Message> warnings;
        PipelineCallbacks callbacks;
        callbacks.warning = [&](const Message &warning) { warnings.push_back(warning); };
        const auto fallback =
            renderRegion(missing_paper, 0, no_paper, {0, 0, 1, 20}, 1., callbacks);
        require(fallback.warnings.size() == 1 && fallback.warnings == warnings &&
                    fallback.warnings == fallback.canvas.warnings,
                "a region hid its automatic-crop fallback warning");
        std::cout << "preview regions: ok\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "preview regions: " << error.what() << '\n';
        return 1;
    }
}
