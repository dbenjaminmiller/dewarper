#include "dewarper/pipeline.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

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
nlohmann::json written(const fs::path &path) { return nlohmann::json::parse(std::ifstream(path)); }

void compare(const Document &document, const RenderOptions &options, const fs::path &folder,
             const std::string &name) {
    const auto output = folder / (name + ".tif"), diagnostics = folder / (name + "-report");
    fs::remove_all(diagnostics);
    exportDocument(document, output, options, diagnostics);
    const auto page = renderPage(document, 0, options);
    const auto report = diagnostics / (document.source_path.filename().u8string() + ".report.json");
    const auto exported = readImage(output, 0, 0);
    require(difference(page.bgr, exported.bgr) == 0,
            name + ": the page in memory differs from the exported TIFF");
    require(page.canvas.size == page.bgr.size(), name + ": the canvas is not the page's size");
    require(std::abs(page.metadata.x_dpi - exported.metadata.x_dpi) < 1e-6 &&
                std::abs(page.metadata.y_dpi - exported.metadata.y_dpi) < 1e-6,
            name + ": the page's resolution differs from the exported TIFF's");
    require(page.report == written(report),
            name + ": the report in memory differs from report.json");
    const auto observations =
        diagnostics / (document.source_path.filename().u8string() + ".staff-observations.json");
    const auto staves = staffObservations(document, 0);
    require(fs::exists(observations) ? staves == written(observations) : staves.is_null(),
            name + ": the staff observations differ from staff-observations.json");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-page-render";
        fs::create_directories(folder);
        cv::Mat image(1000, 760, CV_8UC3, cv::Scalar(40, 45, 50));
        cv::rectangle(image, {80, 60}, {680, 940}, cv::Scalar(200, 220, 235), cv::FILLED);
        for (int row = 0; row < 16; ++row)
            cv::putText(image, "PAGE TEXT " + std::to_string(row), {130, 130 + row * 50},
                        cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar::all(25), 2, cv::LINE_AA);
        const auto source = folder / "page.tif";
        writeTiff(source, image, {300, 300, {}, {}});
        AnalysisOptions analysis;
        analysis.page_count = 1;
        analysis.music = false;
        analysis.crinkled = false;
        const auto document = openDocument(source, analysis);
        RenderOptions options;
        compare(document, options, folder, "uncropped");
        options.crop = "tight";
        options.extra_crop_margin = 12;
        options.quarter_turns = 1;
        compare(document, options, folder, "cropped");
        require(!renderPage(document, 0, options).report.at("canvas").at("crop").is_null(),
                "the cropped page's report has no crop");

        cv::Mat blank(600, 440, CV_8UC3);
        cv::randn(blank, cv::Scalar::all(235), cv::Scalar::all(4));
        const auto blank_source = folder / "blank.tif";
        writeTiff(blank_source, blank, {});
        const auto passed = openDocument(blank_source, analysis);
        RenderOptions scaled;
        scaled.scale = .63;
        compare(passed, scaled, folder, "passthrough");
        cv::Mat score(1400, 1000, CV_8UC3, cv::Scalar::all(238));
        for (int staff = 0; staff < 9; ++staff)
            for (int line = 0; line < 5; ++line) {
                const int y = 120 + staff * 135 + line * 14;
                cv::line(score, {70, y}, {930, y + 3}, cv::Scalar::all(30), 2, cv::LINE_AA);
            }
        const auto score_source = folder / "music.tif";
        writeTiff(score_source, score, {300, 300, {}, {}});
        AnalysisOptions music;
        music.page_count = 1;
        music.music = true;
        const auto scored = openDocument(score_source, music);
        require(!scored.pages.at(0).staves.empty(), "no staves found on the score");
        compare(scored, options, folder, "score");
        require(staffObservations(scored, 0).at("staves").size() == scored.pages[0].staves.size(),
                "the staff observations miss staves");
        std::cout << "page renders match their exports\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "page-render check failed: " << error.what() << '\n';
        return 1;
    }
}
