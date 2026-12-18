#include "../src/gpu_analysis.hpp"
#include "dewarper/image_io.hpp"
#include "dewarper/layer_separation.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/paper_detection.hpp"
#include "dewarper/pipeline.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

fs::path testWorkRoot(const char *program) {
    if (const char *configured = std::getenv("DEWARPER_TEST_WORK"); configured && *configured)
        return fs::u8path(configured);
    return fs::absolute(fs::u8path(program)).parent_path() / "checks";
}

bool same(const cv::Mat &a, const cv::Mat &b) {
    return a.size() == b.size() && a.type() == b.type() &&
           (a.empty() || cv::norm(a, b, cv::NORM_INF) == 0);
}
std::string describe(const cv::Mat &image) {
    return std::to_string(image.cols) + "x" + std::to_string(image.rows) + " type " +
           std::to_string(image.type());
}

int compared = 0, on_gpu = 0;

cv::Mat randomImage(cv::Size size, std::uint64_t seed, bool binary = false) {
    cv::RNG random(seed);
    cv::Mat image(size, CV_8UC1);
    random.fill(image, cv::RNG::UNIFORM, 0, 256);
    if (size.width > 4 && size.height > 4) {
        cv::Mat smooth;
        cv::GaussianBlur(image, smooth, {0, 0}, 1 + seed % 4);
        cv::addWeighted(image, .3, smooth, .7, 0, image);
    }
    const int marks = 2 + static_cast<int>(size.area() / 4000);
    for (int i = 0; i < std::min(marks, 400); ++i) {
        const cv::Point at(random.uniform(0, size.width), random.uniform(0, size.height));
        if (i % 3)
            cv::circle(image, at, random.uniform(1, 1 + std::max(size.width, size.height) / 8),
                       cv::Scalar(random.uniform(0, 256)), cv::FILLED);
        else
            cv::line(image, at, {random.uniform(0, size.width), random.uniform(0, size.height)},
                     cv::Scalar(random.uniform(0, 256)), random.uniform(1, 4));
    }
    if (binary)
        cv::threshold(image, image, 127, 255, cv::THRESH_BINARY);
    return image;
}

bool checkBlur(const std::string &name, const cv::Mat &image, cv::Size ksize, double sigma_x,
               double sigma_y, int border) {
    cv::Mat expected, found;
    cv::GaussianBlur(image, expected, ksize, sigma_x, sigma_y, border);
    ++compared;
    if (!detail::gpu::gaussianBlur(image, found, ksize, sigma_x, sigma_y, border))
        return false;
    ++on_gpu;
    require(same(expected, found),
            name + ": the GPU's Gaussian blur of a " + describe(image) + " image (ksize " +
                std::to_string(ksize.width) + "x" + std::to_string(ksize.height) + ", sigma " +
                std::to_string(sigma_x) + "/" + std::to_string(sigma_y) + ", border " +
                std::to_string(border) + ") differs from OpenCV's");
    return true;
}
bool checkMorphology(const std::string &name, const cv::Mat &image, int op, const cv::Mat &kernel) {
    cv::Mat expected, found;
    cv::morphologyEx(image, expected, op, kernel);
    ++compared;
    if (!detail::gpu::morphology(image, found, op, kernel))
        return false;
    ++on_gpu;
    require(same(expected, found), name + ": the GPU's morphology (op " + std::to_string(op) +
                                       ", kernel " + std::to_string(kernel.cols) + "x" +
                                       std::to_string(kernel.rows) + ") of a " + describe(image) +
                                       " image differs from OpenCV's");
    return true;
}

std::vector<std::pair<std::string, cv::Mat>> structuringElements(std::uint64_t seed) {
    std::vector<std::pair<std::string, cv::Mat>> elements;
    for (const auto &size : std::vector<cv::Size>{{1, 2},
                                                  {2, 1},
                                                  {3, 3},
                                                  {9, 4},
                                                  {4, 9},
                                                  {13, 13},
                                                  {25, 1},
                                                  {1, 25},
                                                  {27, 27},
                                                  {51, 51},
                                                  {101, 101},
                                                  {225, 225}})
        elements.push_back(
            {"rect " + std::to_string(size.width) + "x" + std::to_string(size.height),
             cv::Mat::ones(size, CV_8U)});
    for (const auto &size : std::vector<cv::Size>{{3, 3},
                                                  {5, 5},
                                                  {6, 9},
                                                  {9, 6},
                                                  {7, 7},
                                                  {11, 11},
                                                  {17, 17},
                                                  {21, 21},
                                                  {31, 31},
                                                  {61, 61}})
        elements.push_back(
            {"ellipse " + std::to_string(size.width) + "x" + std::to_string(size.height),
             cv::getStructuringElement(cv::MORPH_ELLIPSE, size)});
    for (const auto &size : std::vector<cv::Size>{{3, 3}, {7, 4}, {9, 9}})
        elements.push_back(
            {"cross " + std::to_string(size.width) + "x" + std::to_string(size.height),
             cv::getStructuringElement(cv::MORPH_CROSS, size)});
    cv::RNG random(seed);
    for (int i = 0; i < 4; ++i) {
        cv::Mat kernel(random.uniform(2, 12), random.uniform(2, 16), CV_8U);
        random.fill(kernel, cv::RNG::UNIFORM, 0, 2);
        kernel.at<std::uint8_t>(kernel.rows / 2, kernel.cols / 2) = 1;
        elements.push_back({"irregular " + std::to_string(i), kernel});
    }
    cv::Mat line = cv::Mat::zeros(11, 31, CV_8U);
    cv::line(line, {0, 3}, {30, 8}, 1, 1);
    elements.push_back({"slanted line", line});
    return elements;
}

int borderIndex(int p, int n, int border) {
    border &= ~cv::BORDER_ISOLATED;
    if (p >= 0 && p < n)
        return p;
    if (border == cv::BORDER_REPLICATE)
        return std::clamp(p, 0, n - 1);
    if (border == cv::BORDER_REFLECT || border == cv::BORDER_REFLECT_101) {
        if (n == 1)
            return 0;
        const int delta = border == cv::BORDER_REFLECT_101;
        do
            p = p < 0 ? -p - 1 + delta : n - 1 - (p - n) - delta;
        while (p < 0 || p >= n);
        return p;
    }
    return -1;
}
cv::Mat methodBlur(const cv::Mat &src, const std::vector<std::uint32_t> &across,
                   const std::vector<std::uint32_t> &down, int border) {
    const int ax = static_cast<int>(across.size()) / 2, ay = static_cast<int>(down.size()) / 2;
    cv::Mat sums(src.size(), CV_32S), out(src.size(), CV_8U);
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x) {
            std::uint32_t sum = 0;
            for (int k = 0; k < static_cast<int>(across.size()); ++k)
                if (const int at = borderIndex(x + k - ax, src.cols, border); at >= 0)
                    sum += across[k] * src.at<std::uint8_t>(y, at);
            sums.at<std::int32_t>(y, x) = static_cast<std::int32_t>(sum);
        }
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x) {
            std::uint32_t sum = 0;
            for (int k = 0; k < static_cast<int>(down.size()); ++k)
                if (const int at = borderIndex(y + k - ay, src.rows, border); at >= 0)
                    sum += down[k] * static_cast<std::uint32_t>(sums.at<std::int32_t>(at, x));
            out.at<std::uint8_t>(y, x) =
                static_cast<std::uint8_t>(std::min(255u, (sum + 32768) >> 16));
        }
    return out;
}
cv::Mat methodExtreme(const cv::Mat &src, bool erode, const cv::Mat &kernel) {
    const cv::Point anchor(kernel.cols / 2, kernel.rows / 2);
    const auto extreme = [erode](int a, int b) { return erode ? std::min(a, b) : std::max(a, b); };
    const int neutral = erode ? 255 : 0;
    cv::Mat out(src.size(), CV_8U);
    if (cv::countNonZero(kernel) == kernel.rows * kernel.cols) {
        cv::Mat across(src.size(), CV_8U);
        for (int y = 0; y < src.rows; ++y)
            for (int x = 0; x < src.cols; ++x) {
                int value = neutral;
                for (int dx = -anchor.x; dx < kernel.cols - anchor.x; ++dx)
                    if (x + dx >= 0 && x + dx < src.cols)
                        value = extreme(value, src.at<std::uint8_t>(y, x + dx));
                across.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(value);
            }
        for (int y = 0; y < src.rows; ++y)
            for (int x = 0; x < src.cols; ++x) {
                int value = neutral;
                for (int dy = -anchor.y; dy < kernel.rows - anchor.y; ++dy)
                    if (y + dy >= 0 && y + dy < src.rows)
                        value = extreme(value, across.at<std::uint8_t>(y + dy, x));
                out.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(value);
            }
        return out;
    }
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x) {
            int value = neutral;
            for (int i = 0; i < kernel.rows; ++i)
                for (int j = 0; j < kernel.cols; ++j)
                    if (kernel.at<std::uint8_t>(i, j)) {
                        const int yy = y + i - anchor.y, xx = x + j - anchor.x;
                        if (yy >= 0 && yy < src.rows && xx >= 0 && xx < src.cols)
                            value = extreme(value, src.at<std::uint8_t>(yy, xx));
                    }
            out.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(value);
        }
    return out;
}
cv::Mat methodMorphology(const cv::Mat &src, int op, const cv::Mat &kernel) {
    switch (op) {
    case cv::MORPH_ERODE:
        return methodExtreme(src, true, kernel);
    case cv::MORPH_DILATE:
        return methodExtreme(src, false, kernel);
    case cv::MORPH_OPEN:
        return methodExtreme(methodExtreme(src, true, kernel), false, kernel);
    default:
        return methodExtreme(methodExtreme(src, false, kernel), true, kernel);
    }
}
void checkMethod() {
    int blurs = 0, morphologies = 0;
    std::uint64_t seed = 100;
    for (const auto &size :
         std::vector<cv::Size>{{3, 7}, {17, 5}, {61, 43}, {160, 121}, {333, 250}}) {
        const auto image = randomImage(size, seed++);
        for (const double sigma : {.8, 1.3, 2.9, 7.5, 21.})
            for (const int border : {cv::BORDER_REFLECT_101, cv::BORDER_REPLICATE,
                                     cv::BORDER_REFLECT, cv::BORDER_CONSTANT})
                for (const double ratio : {1., .6}) {
                    std::vector<std::uint32_t> across, down;
                    if (!detail::gpu::fixedPointKernels(image, {}, sigma, sigma * ratio, border,
                                                        across, down))
                        continue;
                    cv::Mat expected;
                    cv::GaussianBlur(image, expected, {}, sigma, sigma * ratio, border);
                    require(same(expected, methodBlur(image, across, down, border)),
                            "the GPU's method of Gaussian blur does not reproduce OpenCV's (" +
                                describe(image) + ", sigma " + std::to_string(sigma) + ", border " +
                                std::to_string(border) + ")");
                    ++blurs;
                }
        cv::Mat binary;
        cv::threshold(image, binary, 127, 255, cv::THRESH_BINARY);
        for (const auto &[kind, kernel] : structuringElements(seed))
            if (kernel.total() <= 61 * 61)
                for (const int op :
                     {cv::MORPH_ERODE, cv::MORPH_DILATE, cv::MORPH_OPEN, cv::MORPH_CLOSE})
                    for (const cv::Mat *input : {&image, static_cast<const cv::Mat *>(&binary)}) {
                        cv::Mat expected;
                        cv::morphologyEx(*input, expected, op, kernel);
                        require(same(expected, methodMorphology(*input, op, kernel)),
                                "the GPU's method of morphology (" + kind +
                                    ") does not reproduce OpenCV's (" + describe(*input) + ")");
                        ++morphologies;
                    }
    }
    require(blurs >= 60, "too few Gaussian blurs take OpenCV's fixed-point arithmetic");
    std::cout << "The GPU's method reproduces OpenCV " << CV_VERSION << ": " << blurs
              << " Gaussian blurs and " << morphologies << " erosions, dilations, openings and "
              << "closings\n";
}

void checkOperations(const std::string &name, const cv::Mat &gray, std::uint64_t seed,
                     bool all = true) {
    const std::vector<int> borders =
        all ? std::vector<int>{cv::BORDER_REFLECT_101, cv::BORDER_REPLICATE, cv::BORDER_REFLECT,
                               cv::BORDER_CONSTANT, cv::BORDER_REFLECT_101 | cv::BORDER_ISOLATED}
            : std::vector<int>{cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT};
    for (const double sigma : all ? std::vector<double>{.3, .8, 1., 1.7, 3., 8., 15., 29.25, 61.}
                                  : std::vector<double>{1.7, 8., 29.25})
        for (const int border : borders)
            checkBlur(name, gray, {0, 0}, sigma, 0, border);
    if (!all) {
        cv::Mat binary;
        cv::threshold(gray, binary, 127, 255, cv::THRESH_BINARY);
        for (const auto &kernel :
             {cv::getStructuringElement(cv::MORPH_ELLIPSE, {17, 17}),
              cv::getStructuringElement(cv::MORPH_ELLIPSE, {6, 9}),
              cv::Mat(cv::Mat::ones(27, 27, CV_8U)), cv::Mat(cv::Mat::ones(1, 25, CV_8U))})
            for (const int op : {cv::MORPH_ERODE, cv::MORPH_CLOSE})
                for (const cv::Mat *image : {&gray, static_cast<const cv::Mat *>(&binary)})
                    checkMorphology(name, *image, op, kernel);
        return;
    }
    for (const auto &[ksize, sigma_x, sigma_y] :
         std::vector<std::tuple<cv::Size, double, double>>{{{3, 3}, 1., 0.},
                                                           {{5, 1}, 1.1, 0.},
                                                           {{1, 7}, 2., 0.},
                                                           {{7, 3}, 2., 1.},
                                                           {{31, 31}, 4., 4.},
                                                           {{0, 0}, 6., 3.},
                                                           {{0, 0}, 3., 6.},
                                                           {{45, 0}, 5., 9.}})
        for (const int border : borders)
            checkBlur(name, gray, ksize, sigma_x, sigma_y, border);
    cv::Mat binary;
    cv::threshold(gray, binary, 127, 255, cv::THRESH_BINARY);
    for (const auto &[kind, kernel] : structuringElements(seed))
        for (const int op : {cv::MORPH_ERODE, cv::MORPH_DILATE, cv::MORPH_OPEN, cv::MORPH_CLOSE})
            for (const cv::Mat *image : {&gray, static_cast<const cv::Mat *>(&binary)})
                checkMorphology(name + " " + kind, *image, op, kernel);
}

void checkFloatBlur() {
    cv::RNG random(231);
    for (const int type : {CV_32FC1, CV_32FC3}) {
        cv::Mat input(197, 269, type), found, expected;
        random.fill(input, cv::RNG::UNIFORM, -.5, 1.);
        for (const int width : {11, 241, 1793}) {
            const double sigma = (width - 1) / 8.;
            const auto kernel = cv::getGaussianKernel(width, sigma, CV_32F);
            cv::sepFilter2D(input, expected, -1, kernel, kernel);
            require(detail::gpu::gaussianBlur(input, found, {width, width}, sigma, sigma,
                                              cv::BORDER_REFLECT_101),
                    "floating-point Gaussian blur unavailable");
            require(cv::norm(found, expected, cv::NORM_INF) <= 2e-5,
                    "floating-point Gaussian blur differs");
        }
        require(
            !detail::gpu::gaussianBlur(input, found, {1795, 1795}, 200, 0, cv::BORDER_REFLECT_101),
            "the Gaussian exceeded workgroup storage");
    }
}

void checkRefusals() {
    const cv::Mat gray = randomImage({300, 200}, 7);
    cv::Mat colour, wide, floating, result;
    cv::merge(std::vector<cv::Mat>{gray, gray.t().t(), 255 - gray}, colour);
    gray.convertTo(wide, CV_16U, 257);
    gray.convertTo(floating, CV_32F, 1. / 255);
    const cv::Mat part = gray(cv::Rect(10, 20, 200, 150));
    const auto kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {9, 9});
    for (const cv::Mat *image : std::vector<const cv::Mat *>{&colour, &wide, &floating, &part}) {
        require(!detail::gpu::gaussianBlur(*image, result, {0, 0}, 5, 0, cv::BORDER_REFLECT_101) &&
                    !detail::gpu::morphology(*image, result, cv::MORPH_DILATE, kernel),
                "the GPU took an operation it cannot compute as OpenCV does (" + describe(*image) +
                    ")");
        cv::Mat expected, found;
        cv::GaussianBlur(*image, expected, {0, 0}, 5);
        detail::gaussianBlur(*image, found, {0, 0}, 5);
        require(same(expected, found), "the analysis's Gaussian blur differs from OpenCV's");
        cv::dilate(*image, expected, kernel);
        detail::dilate(*image, found, kernel);
        require(same(expected, found), "the analysis's dilation differs from OpenCV's");
    }
}

void checkDispatch(const cv::Mat &gray) {
    cv::Mat expected, found;
    for (const double sigma : {3., 8., 29.25}) {
        cv::GaussianBlur(gray, expected, {0, 0}, sigma);
        detail::gaussianBlur(gray, found, {0, 0}, sigma);
        require(same(expected, found), "the analysis's Gaussian blur differs from OpenCV's");
        found = gray.clone();
        detail::gaussianBlur(found, found, {0, 0}, sigma);
        require(same(expected, found), "the analysis's Gaussian blur in place differs");
    }
    for (const auto &kernel :
         {cv::getStructuringElement(cv::MORPH_ELLIPSE, {31, 31}),
          cv::Mat(cv::Mat::ones(225, 225, CV_8U)), cv::Mat(cv::Mat::ones(1, 61, CV_8U))})
        for (const int op : {cv::MORPH_ERODE, cv::MORPH_DILATE, cv::MORPH_OPEN, cv::MORPH_CLOSE}) {
            cv::morphologyEx(gray, expected, op, kernel);
            detail::morphologyEx(gray, found, op, kernel);
            require(same(expected, found), "the analysis's morphology differs from OpenCV's");
            found = gray.clone();
            detail::morphologyEx(found, found, op, kernel);
            require(same(expected, found), "the analysis's morphology in place differs");
        }
    cv::Mat larger(gray.rows + 10, gray.cols + 10, CV_8UC1, cv::Scalar(7));
    cv::Mat part = larger(cv::Rect(5, 5, gray.cols, gray.rows));
    cv::GaussianBlur(gray, expected, {0, 0}, 29.25);
    detail::gaussianBlur(gray, part, {0, 0}, 29.25);
    require(same(expected, larger(cv::Rect(5, 5, gray.cols, gray.rows))),
            "the analysis's Gaussian blur into part of an image did not fill it");
}

std::string pointsText(const std::vector<cv::Point2d> &points) {
    std::ostringstream out;
    out << std::hexfloat;
    for (const auto &point : points)
        out << point.x << "," << point.y << ";";
    return out.str();
}
std::string matText(const cv::Mat &image) {
    if (image.empty())
        return "empty";
    std::uint64_t hash = 1469598103934665603ULL;
    for (int y = 0; y < image.rows; ++y) {
        const auto *row = image.ptr<unsigned char>(y);
        for (std::size_t i = 0; i < image.cols * image.elemSize(); ++i)
            hash = (hash ^ row[i]) * 1099511628211ULL;
    }
    return describe(image) + " " + std::to_string(hash);
}
std::string fileText(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::map<std::string, std::string> outcomes(const fs::path &photograph, const fs::path &scratch) {
    std::map<std::string, std::string> found;
    const auto document = openDocument(photograph);
    const auto session = scratch / "session.dewarper";
    saveSession(session, document);
    const auto saved = readProjectJson(session);
    found["geometry"] = saved.at("pages").dump() + saved.at("assessment").dump();
    for (std::size_t page = 0; page < document.pages.size(); ++page) {
        const auto key = " " + std::to_string(page);
        const auto layers = separateLayers(document, page);
        found["layers" + key] = matText(layers.labels) + matText(layers.printed) +
                                matText(layers.handwriting) + matText(layers.paper) +
                                layers.diagnostics.dump();
        std::vector<PageModel> others;
        for (std::size_t other = 0; other < document.pages.size(); ++other)
            if (other != page)
                others.push_back(document.pages[other].model);
        try {
            const auto paper =
                detectPhysicalPage(analysisPixels(document), document.pages[page].model, others);
            found["paper" + key] = pointsText(paper.boundary);
        } catch (const std::exception &problem) {
            found["paper" + key] = std::string("none: ") + problem.what();
        }
        for (const auto &line : pageFoldLines(document, page, automaticPageFolds(document, page)))
            found["folds" + key] += pointsText(line) + "|";
    }
    RenderOptions options;
    options.crop = "content";
    options.layer_crops = true;
    std::string written;
    for (const auto &page : exportDocument(document, scratch / "export.tif", options))
        written += fileText(page.output);
    found["export"] = written;
    return found;
}

void checkAnalysis(const fs::path &photograph, const fs::path &scratch) {
    fs::create_directories(scratch);
    setGpuAnalysis(false);
    const auto cpu = outcomes(photograph, scratch);
    setGpuAnalysis(true);
    const auto gpu = outcomes(photograph, scratch);
    for (const auto &[what, text] : cpu)
        require(gpu.count(what) && gpu.at(what) == text,
                photograph.u8string() + ": " + what + " differs with the GPU's help");
    std::cout << "  " << (photograph.parent_path().filename() / photograph.filename()).u8string()
              << ": " << cpu.size() << " outcomes identical\n";
}

std::vector<fs::path> photographs() {
    const std::vector<std::pair<std::string, std::string>> chosen{
        {"bl-zoo-autograph", "2026-04-27 14.41.53.jpg"},
        {"strauss-more", "1eb7-Violas/p-062.jpg"},
        {"hungarian-folk-music", "IMG_9485.tif"},
        {"grimace-se-zephirus-scan", "b_008.png"},
        {"schumer-patience-fs", "IMG_2019.jpg"}};
    std::vector<fs::path> found;
    std::ifstream manifest_file(fs::u8path(DEWARPER_REAL_IMAGES));
    if (manifest_file) {
        const auto manifest = nlohmann::json::parse(manifest_file);
        for (const auto &[collection, name] : chosen)
            if (manifest.contains(collection)) {
                const auto path =
                    fs::u8path(manifest.at(collection).at("root").get<std::string>()) /
                    fs::u8path(name);
                if (fs::exists(path))
                    found.push_back(path);
            }
    }
    if (const char *more = std::getenv("DEWARPER_GPU_ANALYSIS_PHOTOS"); more && *more) {
        std::ifstream list(fs::u8path(more));
        for (std::string line; std::getline(list, line);)
            if (!line.empty())
                found.push_back(fs::u8path(line));
    }
    return found;
}
} // namespace

int main(int, char **argv) {
    try {
        checkMethod();
        Message reason;
        if (!detail::gpu::available(&reason)) {
            std::cout << "No GPU serves the analysis here (" << reason.english()
                      << "): the GPU's checks are skipped.\n";
            return 77;
        }
        std::cout << "GPU: " << gpuStatus().description.english() << "\n";
        const auto work = testWorkRoot(argv[0]);
        const auto scratch = work / "gpu-analysis";
        fs::create_directories(scratch);

        std::uint64_t seed = 1;
        for (const auto &size : std::vector<cv::Size>{{2, 2},
                                                      {3, 7},
                                                      {17, 5},
                                                      {64, 64},
                                                      {97, 131},
                                                      {255, 257},
                                                      {640, 480},
                                                      {1021, 769},
                                                      {2250, 3000}}) {
            const auto name =
                "random " + std::to_string(size.width) + "x" + std::to_string(size.height);
            checkOperations(name, randomImage(size, seed), seed, size.area() < 3000000);
            ++seed;
        }
        std::cout << "Random images: " << compared << " operations compared, " << on_gpu
                  << " on the GPU, all identical\n";
        checkRefusals();
        checkFloatBlur();
        std::vector<fs::path> inputs;
        for (const auto *fixture :
             {"synthetic/flat_perspective/input.tif", "synthetic/convex_indented/input.tif",
              "synthetic/concave_cropped/input.tif", "facing/both_full/input.tif"}) {
            const auto path = work / fixture;
            require(fs::exists(path), "generate the fixtures (tests/make_physical_fixtures.py, "
                                      "tests/make_facing_fixtures.py) before this check");
            inputs.push_back(path);
        }
        const auto photos = photographs();
        inputs.insert(inputs.end(), photos.begin(), photos.end());
        for (const auto &input : inputs) {
            const auto document = openDocument(input);
            const auto gray = grayPixels(document);
            checkOperations(input.filename().u8string(), gray, seed++, false);
            checkDispatch(gray);
        }
        std::cout << "With the fixtures and photographs: " << compared << " operations compared, "
                  << on_gpu << " on the GPU, all identical\n";

        std::cout << "Whole analyses, with the GPU and without:\n";
        for (const auto &input : inputs)
            checkAnalysis(input, scratch / input.stem());
        if (photos.empty())
            std::cout << "(none of the photographs is on this machine: fixtures only)\n";
        std::cout << "GPU analysis check passed.\n";
        return 0;
    } catch (const std::exception &problem) {
        std::cerr << "GPU analysis check failed: " << problem.what() << "\n";
        return 1;
    }
}
