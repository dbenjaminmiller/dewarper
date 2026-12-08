#include "../src/paper_synthesis.hpp"
#include "dewarper/image_io.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;
using namespace dewarper::detail;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
bool identical(const cv::Mat &a, const cv::Mat &b) {
    return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0;
}

cv::Mat pagePhotograph(bool covered = false) {
    const cv::Size size(1100, 1400);
    const cv::Rect page(110, 100, 880, 1180);
    cv::RNG random(7);
    cv::Mat photo(size, CV_32FC3, cv::Scalar(52, 58, 64));
    cv::Mat table(size, CV_32FC3);
    random.fill(table, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(3));
    photo += table;
    cv::Mat mottle(size, CV_32F), grain(size, CV_32F), tint(size, CV_32FC3);
    random.fill(mottle, cv::RNG::NORMAL, 0, 60);
    cv::GaussianBlur(mottle, mottle, cv::Size(), 14);
    random.fill(grain, cv::RNG::NORMAL, 0, 3.5);
    cv::GaussianBlur(grain, grain, cv::Size(), .7);
    random.fill(tint, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(1.2));
    for (int y = page.y; y < page.br().y; ++y)
        for (int x = page.x; x < page.br().x; ++x) {
            const double across = double(x - page.x) / page.width,
                         down = double(y - page.y) / page.height;
            const double fade = .55 * across + .45 * down;
            const cv::Vec3f paper(float(200 - 38 * fade), float(214 - 26 * fade),
                                  float(224 - 16 * fade));
            const float texture = mottle.at<float>(y, x) + grain.at<float>(y, x);
            photo.at<cv::Vec3f>(y, x) = paper + cv::Vec3f::all(texture) + tint.at<cv::Vec3f>(y, x);
        }
    cv::Mat out;
    photo.convertTo(out, CV_8UC3);
    if (covered) {
        const cv::Mat coverage = cv::imread(DEWARPER_COVERED_PRINT_FIXTURE, cv::IMREAD_GRAYSCALE);
        require(coverage.size() == page.size(), "the covered page's print fixture is missing");
        cv::Mat print = out(page);
        for (int y = 0; y < print.rows; ++y)
            for (int x = 0; x < print.cols; ++x) {
                const float ink = coverage.at<uchar>(y, x) / 255.f;
                auto &pixel = print.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; ++c)
                    pixel[c] = cv::saturate_cast<uchar>(pixel[c] + (22 - pixel[c]) * ink);
            }
        return out;
    }
    cv::Mat print = out(cv::Rect(280, 300, 540, 780));
    for (int row = 0; row * 60 < print.rows + 60; ++row)
        cv::putText(print, "PAPER SYNTHESIS", {10, 30 + row * 60}, cv::FONT_HERSHEY_SIMPLEX, 1.1,
                    cv::Scalar::all(22), 3, cv::LINE_AA);
    return out;
}

struct Rendered {
    cv::Mat bgr, page;
    CropBackdrop backdrop;
};
Rendered rendered(const Document &document, const Canvas &planned, const Canvas &canvas,
                  const RenderOptions &options) {
    const auto projection = preparedProjection(document, 0);
    const auto backdrop = cropBackdrop(document, *projection, planned, canvas, options, 0);
    require(bool(backdrop), "a paper crop has no backdrop");
    const auto source = sourceImage(document).bgr;
    auto pixels = render(source, *projection, document.analysis_scale, canvas, {}, &*backdrop);
    CropBackdrop transparent;
    transparent.page = backdrop->page;
    transparent.retained = backdrop->retained;
    transparent.whole = backdrop->whole;
    const auto alpha =
        render(source, *projection, document.analysis_scale, canvas, {}, &transparent);
    cv::Mat page;
    cv::extractChannel(alpha, page, 3);
    return {pixels, page, *backdrop};
}

double luminance(const cv::Vec3b &p) { return .114 * p[0] + .587 * p[1] + .299 * p[2]; }
double robustDeviation(std::vector<double> values) {
    if (values.empty())
        return 0;
    std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
    const double median = values[values.size() / 2];
    for (auto &value : values)
        value = std::abs(value - median);
    std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
    return 1.4826 * values[values.size() / 2];
}

std::pair<double, double> besideThePage(const Rendered &image) {
    cv::Mat light(image.bgr.size(), CV_32F), fill = image.page == 0, on = image.page == 255;
    for (int y = 0; y < light.rows; ++y)
        for (int x = 0; x < light.cols; ++x)
            light.at<float>(y, x) = static_cast<float>(luminance(image.bgr.at<cv::Vec3b>(y, x)));
    cv::Mat detail, out_of_page, into_page;
    cv::GaussianBlur(light, detail, cv::Size(), 3);
    detail = light - detail;
    cv::distanceTransform(fill, out_of_page, cv::DIST_L2, 3);
    cv::distanceTransform(on, into_page, cv::DIST_L2, 3);
    double worst = 0;
    std::vector<double> ratios;
    constexpr int tile = 80;
    for (int y = 0; y + tile <= light.rows; y += tile)
        for (int x = 0; x + tile <= light.cols; x += tile) {
            std::vector<double> fill_light, fill_grain, paper_light, paper_grain;
            for (int j = y; j < y + tile; ++j)
                for (int i = x; i < x + tile; ++i) {
                    const float out = out_of_page.at<float>(j, i), in = into_page.at<float>(j, i);
                    if (out >= 2 && out <= 20) {
                        fill_light.push_back(light.at<float>(j, i));
                        fill_grain.push_back(detail.at<float>(j, i));
                    } else if (in >= 6 && in <= 30) {
                        paper_light.push_back(light.at<float>(j, i));
                        paper_grain.push_back(detail.at<float>(j, i));
                    }
                }
            if (fill_light.size() < 300 || paper_light.size() < 300)
                continue;
            const auto mean = [](const std::vector<double> &values) {
                double sum = 0;
                for (const double value : values)
                    sum += value;
                return sum / values.size();
            };
            worst = std::max(worst, std::abs(mean(fill_light) - mean(paper_light)));
            const double paper = robustDeviation(paper_grain);
            if (paper > .5)
                ratios.push_back(robustDeviation(fill_grain) / paper);
        }
    require(!ratios.empty(), "no tiles along the page's edge");
    std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
    return {worst, ratios[ratios.size() / 2]};
}

cv::Mat strips(const Document &document, const Canvas &canvas, const CropBackdrop &backdrop,
               int height) {
    const auto projection = preparedProjection(document, 0);
    const auto source = sourceImage(document).bgr;
    cv::Mat out(canvas.size, CV_8UC3);
    for (int row = 0; row < canvas.size.height; row += height) {
        const int count = std::min(height, canvas.size.height - row);
        renderRows(source, *projection, document.analysis_scale, canvas, row, count, &backdrop)
            .copyTo(out.rowRange(row, row + count));
    }
    return out;
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-paper-check";
        fs::create_directories(folder);
        const auto source = folder / "paper.tif";
        writeTiff(source, pagePhotograph(), {});
        AnalysisOptions analysis;
        analysis.page_count = 1;
        analysis.music = false;
        analysis.crinkled = false;
        const auto document = openDocument(source, analysis);
        RenderOptions options;
        options.crop = "tight";
        options.extra_crop_margin = 48;
        options.crop_background = "paper";
        require(options.synthesize_paper, "paper is not synthesized by default");
        const auto planned = planCanvas(document, 0, options);
        require(!planned.page_mask.empty(), "the crop has no page mask");

        const auto start = std::chrono::steady_clock::now();
        const auto synthesized = rendered(document, planned, planned, options);
        const double took =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        require(synthesized.backdrop.paper &&
                    synthesized.backdrop.report.at("synthesis").value("synthesized", false) &&
                    synthesized.backdrop.report.at("synthesis").contains("grain_window"),
                "a page with blank paper was not given synthesized paper: " +
                    synthesized.backdrop.report.dump());
        const auto [difference, grain] = besideThePage(synthesized);
        require(difference <= 7, "the synthesized fill's tone is " + std::to_string(difference) +
                                     " from the paper beside it");
        require(grain >= .5 && grain <= 1.6,
                "the synthesized fill's grain is " + std::to_string(grain) + " of the paper's");

        auto huge = planned;
        huge.ppu *= 50000. / huge.size.width;
        huge.yppu *= 50000. / huge.size.height;
        huge.size = huge.unrotated_size = {50000, 50000};
        nlohmann::json huge_report;
        const auto huge_paper =
            PaperSynthesis::make(document, *preparedProjection(document, 0), huge, huge,
                                 synthesized.backdrop.colour, &huge_report);
        require(huge_paper && huge_report.value("synthesized", false),
                "a valid large canvas lost its synthesized paper: " + huge_report.dump());

        auto flat_options = options;
        flat_options.synthesize_paper = false;
        const auto flat = rendered(document, planned, planned, flat_options);
        require(!flat.backdrop.paper && !flat.backdrop.report.contains("synthesis"),
                "paper was synthesized with the option off");
        cv::Mat flat_fill = flat.page == 0;
        std::vector<cv::Mat> channels;
        cv::split(flat.bgr, channels);
        for (int c = 0; c < 3; ++c)
            require(cv::countNonZero((channels[c] != flat.backdrop.colour[c]) & flat_fill) == 0,
                    "the flat fill is not the paper's colour");
        require(besideThePage(flat).first > 10, "the check cannot tell a flat fill from paper");

        for (const int turns : {0, 1}) {
            auto turned = options;
            turned.quarter_turns = turns;
            const auto canvas = planCanvas(document, 0, turned);
            const auto whole = rendered(document, canvas, canvas, turned);
            for (const int height : {1, 7, 64, 129})
                require(identical(strips(document, canvas, whole.backdrop, height), whole.bgr),
                        "strips of " + std::to_string(height) + " rows paint the paper otherwise");
        }

        {
            const cv::Rect region(20, 700, 300, 400);
            auto part = planned;
            part.origin += cv::Point2d(region.x / part.ppu, region.y / part.yppu);
            part.size = part.unrotated_size = region.size();
            const auto alone = rendered(document, planned, part, options);
            const cv::Mat fill = alone.page == 0, whole = synthesized.bgr(region);
            cv::Mat differs;
            cv::compare(alone.bgr, whole, differs, cv::CMP_NE);
            cv::cvtColor(differs, differs, cv::COLOR_BGR2GRAY);
            require(cv::countNonZero(fill) > 1000 && cv::countNonZero(differs & fill) == 0,
                    "a part painted alone differs from the whole canvas's paper");
        }

        {
            const auto preview = renderPreview(document, 0, options, {400, 500});
            cv::Mat reduced;
            cv::resize(synthesized.bgr, reduced, preview.bgr.size(), 0, 0, cv::INTER_AREA);
            cv::Mat corner_preview = preview.bgr(cv::Rect(0, 0, 10, 10)),
                    corner_export = reduced(cv::Rect(0, 0, 10, 10));
            require(std::abs(cv::mean(corner_preview)[1] - cv::mean(corner_export)[1]) <= 4,
                    "a preview's paper differs from its export's");
        }

        require(identical(rendered(document, planned, planned, options).bgr, synthesized.bgr),
                "synthesized paper is not the same twice");
        const auto first = folder / "first.tif", second = folder / "second.tif";
        exportDocument(document, first, options);
        exportDocument(openDocument(source, analysis), second, options);
        require(identical(readImage(first).bgr, readImage(second).bgr),
                "two exports of one page differ");

        int textured_crops = 0;
        for (const std::string mode : {"content", "tight", "loose", "custom"}) {
            auto crop_document = document;
            if (mode == "custom") {
                const auto full = pageCanvas(crop_document, 0);
                const auto low = full.origin + cv::Point2d(300 / full.ppu, 350 / full.yppu);
                const auto high = low + cv::Point2d(450 / full.ppu, 650 / full.yppu);
                setCustomCrop(crop_document, 0,
                              std::array<double, 4>{low.x, low.y, high.x, high.y});
            }
            for (int turns = 0; turns < 4; ++turns) {
                RenderOptions crop;
                crop.crop = mode == "custom" ? "" : mode;
                crop.crop_background = "photographed";
                crop.gpu = false;
                crop.quarter_turns = turns;
                const auto inner = planCanvas(crop_document, 0, crop);
                crop.extra_crop_margin = 24;
                const auto canvas = planCanvas(crop_document, 0, crop);
                require(canvas.size == inner.size + cv::Size(48, 48),
                        mode + " margin changed the original crop dimensions");
                const cv::Rect kept(24, 24, inner.size.width, inner.size.height);
                const auto photographed = renderPreview(crop_document, 0, crop, canvas.size);
                crop.extra_crop_margin = 0;
                const auto original = renderPreview(crop_document, 0, crop, inner.size);
                require(identical(photographed.bgr(kept), original.bgr),
                        mode + " As Photographed resampled the retained crop");
                crop.extra_crop_margin = 24;
                crop.crop_background = "transparent";
                const auto clear = renderPreview(crop_document, 0, crop, canvas.size);
                cv::Mat margin(canvas.size, CV_8U, cv::Scalar(255));
                margin(kept).setTo(0);
                require(cv::countNonZero(clear.alpha & margin) == 0,
                        mode + " has source pixels in its transparent margin");
                crop.crop_background = "paper";
                crop.synthesize_paper = false;
                const auto paper_canvas = planCanvas(crop_document, 0, crop);
                const auto filled = rendered(crop_document, paper_canvas, paper_canvas, crop);
                cv::Mat expected(canvas.size, CV_8UC3, cv::Scalar(filled.backdrop.colour));
                cv::Mat difference;
                cv::absdiff(filled.bgr, expected, difference);
                cv::cvtColor(difference, difference, cv::COLOR_BGR2GRAY);
                require(cv::countNonZero(difference & margin) == 0,
                        mode + " retains photograph pixels outside the original crop");
                const cv::Rect region(0, 0, std::min(96, canvas.size.width),
                                      std::min(120, canvas.size.height));
                const auto detail = renderRegion(crop_document, 0, crop, region);
                require(identical(detail.bgr, filled.bgr(region)),
                        mode + " detail and whole margin disagree");
                crop.synthesize_paper = true;
                const auto textured = rendered(crop_document, paper_canvas, paper_canvas, crop);
                textured_crops += bool(textured.backdrop.paper);
                require(textured.backdrop.paper ||
                            textured.backdrop.report.at("synthesis").contains("reason"),
                        mode + " silently lost its paper texture");
                cv::Mat light;
                cv::cvtColor(textured.bgr, light, cv::COLOR_BGR2GRAY);
                require(cv::countNonZero((light < 100) & margin) == 0,
                        mode + " retains ink or table pixels in its synthesized margin");
                require(identical(strips(crop_document, paper_canvas, textured.backdrop, 73),
                                  textured.bgr),
                        mode + " streamed synthesized margin differs from the whole render");
                require(identical(renderRegion(crop_document, 0, crop, region).bgr,
                                  textured.bgr(region)),
                        mode + " synthesized detail and whole margin disagree");
            }
        }

        require(textured_crops > 0, "no crop exercised a textured paper margin");

        {
            auto holed = planned;
            holed.crop["mode"] = "content-layer";
            holed.page_mask = planned.page_mask.clone();
            const cv::Point centre(200, 900);
            cv::circle(holed.page_mask, centre, 30, 0, cv::FILLED);
            const auto image = rendered(document, holed, holed, options);
            const auto projection = preparedProjection(document, 0);
            const auto flat_point =
                projection->inverse(cv::Point2d(centre) * document.analysis_scale);
            const cv::Point at(cvRound((flat_point.x - holed.origin.x) * holed.ppu),
                               cvRound((flat_point.y - holed.origin.y) * holed.yppu));
            const cv::Rect inner(at - cv::Point(15, 15), cv::Size(30, 30)),
                ring(at - cv::Point(60, 60), cv::Size(120, 120));
            require(cv::countNonZero(image.page(inner) == 0) == inner.area(),
                    "the hole is not where it was made");
            cv::Mat around = image.page(ring) == 255;
            const double hole = cv::mean(image.bgr(inner))[1],
                         paper = cv::mean(image.bgr(ring), around)[1];
            require(std::abs(hole - paper) <= 6, "the paper through a hole is " +
                                                     std::to_string(hole) + ", beside it " +
                                                     std::to_string(paper));
        }

        {
            const auto covered_source = folder / "covered.tif";
            writeTiff(covered_source, pagePhotograph(true), {});
            const auto covered = openDocument(covered_source, analysis);
            const auto canvas = planCanvas(covered, 0, options);
            require(!canvas.page_mask.empty(), "the covered page has no page mask");
            const auto image = rendered(covered, canvas, canvas, options);
            const auto &report = image.backdrop.report.at("synthesis");
            require(!image.backdrop.paper && !report.value("synthesized", true) &&
                        report.contains("reason"),
                    "a page black with print was given synthesized paper: " + report.dump());
            cv::Mat fill = image.page == 0;
            std::vector<cv::Mat> parts;
            cv::split(image.bgr, parts);
            for (int c = 0; c < 3; ++c)
                require(cv::countNonZero((parts[c] != image.backdrop.colour[c]) & fill) == 0,
                        "a page with no blank paper was not given the flat colour");
        }
        std::cout << "Paper synthesis checks passed (" << planned.size.width << "x"
                  << planned.size.height << ": synthesized in " << took
                  << " ms with its render; tone within " << difference << ", grain " << grain
                  << " of the paper's).\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "paper synthesis check failed: " << error.what() << '\n';
        return 1;
    }
}
