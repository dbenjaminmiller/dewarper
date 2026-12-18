#include "../src/pipeline_internal.hpp"
#include "../src/geometry_math.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace dewarper;
using namespace dewarper::detail;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

constexpr double kPaper = 240, kInk = 30;

struct LinedPage {
    PageProjection projection;
    cv::Mat photograph;
    std::vector<double> lines;
};
LinedPage linedPage() {
    PageModel model(geometry_math::rotationFromVector({.35, -.15, .03}), {0, 0, 2.4}, 1800.,
                    {750., 1000.}, .2, 0., 850.);
    model.music_bounds = {-.5, -.75, .5, .75};
    model.rebuild();
    LinedPage page{
        PageProjection(model), cv::Mat(2000, 1500, CV_8UC3, cv::Scalar::all(kPaper)), {}};
    for (double y = -.72; y < .72; y += .0123) {
        std::vector<cv::Point> line;
        for (double x = -.48; x <= .48; x += .001) {
            const auto point = page.projection.forward(cv::Point2d(x, y)) * 16;
            line.emplace_back(cvRound(point.x), cvRound(point.y));
        }
        cv::polylines(page.photograph, line, false, cv::Scalar::all(kInk), 1, cv::LINE_AA, 4);
        page.lines.push_back(y);
    }
    return page;
}

std::pair<double, double> continuity(const cv::Mat &rendered, const Canvas &canvas,
                                     const std::vector<double> &lines) {
    cv::Mat gray;
    cv::cvtColor(rendered, gray, cv::COLOR_BGR2GRAY);
    const int left = cvRound((-.46 - canvas.origin.x) * canvas.ppu),
              right = cvRound((.46 - canvas.origin.x) * canvas.ppu);
    double least = 1;
    std::vector<double> medians;
    for (const double y : lines) {
        const double row = (y - canvas.origin.y) * canvas.yppu;
        const cv::Range rows(int(std::floor(row)) - 1, int(std::ceil(row)) + 2);
        cv::Mat darkest;
        cv::reduce(gray(rows, cv::Range(left, right)), darkest, 0, cv::REDUCE_MIN);
        std::vector<double> dark;
        for (int x = 0; x < darkest.cols; ++x)
            dark.push_back(kPaper - darkest.at<std::uint8_t>(0, x));
        std::sort(dark.begin(), dark.end());
        const double median = dark[dark.size() / 2];
        least = std::min(least, median > 0 ? dark.front() / median : 0.);
        medians.push_back(median);
    }
    std::sort(medians.begin(), medians.end());
    return {least, medians[medians.size() / 2]};
}

void reducedLinesStayWhole(const LinedPage &page) {
    const bool gpu = gpuStatus().available;
    for (const double scale : {.5, .36, .25}) {
        Options options;
        options.scale = scale;
        const auto canvas = canvasForImage(page.projection, page.photograph.size(), 1., options);
        for (const bool on_gpu : {false, true}) {
            if (on_gpu && !gpu)
                continue;
            std::vector<std::string> notes;
            PipelineCallbacks callbacks;
            callbacks.note = [&](const Message &note) { notes.push_back(note.english()); };
            const auto rendered =
                render(page.photograph, page.projection, 1., canvas, callbacks, nullptr, on_gpu);
            const std::string name =
                std::string(on_gpu ? "GPU" : "CPU") + " at scale " + std::to_string(scale);
            require(notes.empty(), name + ": " + (notes.empty() ? "" : notes.front()));
            const auto [least, darkness] = continuity(rendered, canvas, page.lines);
            std::cout << "  " << name << ": lines keep " << std::fixed << std::setprecision(2)
                      << least << " of their darkness everywhere, " << std::setprecision(0)
                      << darkness << " of " << kPaper - kInk << " levels\n";
            require(least >= .65, name + ": hairlines break up");
            require(darkness >= .25 * (kPaper - kInk), name + ": hairlines fade away");
        }
    }
}

void scanBorder(const LinedPage &page) {
    Canvas canvas;
    canvas.origin = {-1.9, -.45};
    canvas.ppu = canvas.yppu = 520.;
    canvas.size = {1040, 520};
    for (const bool light : {false, true}) {
        if (light)
            canvas.crop = {{"light_print_scan", true}};
        for (const bool on_gpu : {false, true}) {
            if (on_gpu && !gpuStatus().available)
                continue;
            std::vector<std::string> notes;
            PipelineCallbacks callbacks;
            callbacks.note = [&](const Message &note) { notes.push_back(note.english()); };
            const auto pixels =
                render(page.photograph, page.projection, 1., canvas, callbacks, nullptr, on_gpu);
            require(notes.empty(), "GPU scan border fell back to CPU");
            const auto outside = pixels.colRange(0, 12);
            require(
                cv::norm(outside,
                         cv::Mat(outside.size(), outside.type(), cv::Scalar::all(light ? 0 : 255)),
                         cv::NORM_INF) == 0,
                "the area outside a scan disagrees with its background");
            require(cv::mean(pixels.colRange(1024, 1040))[0] > 100., "lost the scanned page");
        }
    }
}

void fullSizeUnchanged(const LinedPage &page) {
    for (const double scale : {1., 1.5}) {
        Options options;
        options.scale = scale;
        const auto whole = canvasForImage(page.projection, page.photograph.size(), 1., options);
        const auto canvas =
            regionCanvas(whole, {whole.size.width / 3, whole.size.height / 3, 500, 400}, 1.);
        const cv::Mat sampled =
            renderRows(page.photograph, page.projection, 1., canvas, 0, canvas.size.height);
        require(cv::norm(render(page.photograph, page.projection, 1., canvas), sampled,
                         cv::NORM_INF) == 0,
                "a render at scale " + std::to_string(scale) + " is no longer sampled once");
    }
}

void previewFootprints() {
    Canvas full;
    full.size = {1001, 803};
    full.origin = {-1.5, 2.};
    full.ppu = 80.;
    full.yppu = 70.;
    const auto edges = [](const Canvas &c) {
        const auto low = c.origin - cv::Point2d(.5 / c.ppu, .5 / c.yppu);
        return std::make_pair(low, low + cv::Point2d(c.unrotated_size.width / c.ppu,
                                                     c.unrotated_size.height / c.yppu));
    };
    const auto same = [&](const Canvas &a, const Canvas &b) {
        const auto [low, high] = edges(a);
        const auto [other_low, other_high] = edges(b);
        require(cv::norm(low - other_low) < 1e-10 && cv::norm(high - other_high) < 1e-10,
                "reduction shifted the footprint of the dewarped page");
    };
    for (int i = 0; i < 4; ++i) {
        const auto page = rotatedCanvas(full, i);
        same(page, reducedCanvas(page, 347, 273));
        const cv::Rect box(12, 43, 574, 713);
        same(regionCanvas(page, box, 1.), regionCanvas(page, box, .31));
    }
}

void passthroughLinesStayWhole() {
    cv::Mat photograph(1600, 1200, CV_8UC3, cv::Scalar::all(kPaper));
    std::vector<double> lines;
    for (int y = 20; y < 1500; y += 13) {
        cv::line(photograph, {0, y * 16}, {1199 * 16, (y + 60) * 16}, cv::Scalar::all(kInk), 1,
                 cv::LINE_AA, 4);
        lines.push_back(y);
    }
    const cv::Size output(300, 400);
    const auto reduced = resizedRegion(photograph, output, {{0, 0}, output}, output);
    cv::Mat gray;
    cv::cvtColor(reduced, gray, cv::COLOR_BGR2GRAY);
    double least = 1;
    for (const double y : lines)
        for (int x = 0; x < output.width; ++x) {
            const double row = (y + 60. * (x * 4 + 1.5) / 1199 + .5) / 4 - .5;
            const cv::Range rows(int(std::floor(row)) - 1, int(std::ceil(row)) + 2);
            if (rows.end > output.height)
                continue;
            double darkest = 0;
            cv::minMaxLoc(gray(rows, cv::Range(x, x + 1)), &darkest);
            least = std::min(least, (kPaper - darkest) / (kPaper - kInk));
        }
    std::cout << "  pass-through at a quarter: lines keep " << std::fixed << std::setprecision(2)
              << least << " of their contrast everywhere\n";
    require(least >= .1, "pass-through hairlines break up");
}
} // namespace

int main() {
    try {
        const auto page = linedPage();
        std::cout << "Reduced renders of hairlines:\n";
        reducedLinesStayWhole(page);
        fullSizeUnchanged(page);
        scanBorder(page);
        previewFootprints();
        passthroughLinesStayWhole();
        std::cout << "reduced renders: ok\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "reduced renders: " << error.what() << '\n';
        return 1;
    }
}
