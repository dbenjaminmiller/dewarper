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
#include <cstring>
#include <limits>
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

void checkColorBlur() {
    cv::RNG random(187);
    for (int width : {2048, 2049, 2050, 2051}) {
        cv::Mat input(1103, width, CV_8UC3), expected;
        random.fill(input, cv::RNG::UNIFORM, 0, 256);
        input.row(0).setTo(cv::Scalar(255, 0, 127));
        input.col(width - 1).setTo(cv::Scalar(0, 119, 255));
        const double sigma = width % 2 ? 6.638 : 8.006;
        cv::GaussianBlur(input, expected, {}, sigma);
        cv::Mat storage(input.rows, width + 2, input.type(), cv::Scalar::all(0));
        auto part = storage.colRange(1, width + 1);
        require(detail::gpu::gaussianBlur(input, part, {}, sigma, 0, cv::BORDER_REFLECT_101) &&
                    same(expected, part),
                "the packed color blur differs");
        require(cv::norm(storage.col(0), cv::NORM_INF) == 0 &&
                    cv::norm(storage.col(width + 1), cv::NORM_INF) == 0,
                "the color blur wrote outside its region");
        require(!detail::gpu::gaussianBlur(part, part, {}, sigma, 0, cv::BORDER_REFLECT_101) &&
                    !detail::gpu::gaussianBlur(input, part, {}, sigma, sigma + 1,
                                               cv::BORDER_REFLECT_101) &&
                    !detail::gpu::gaussianBlur(input, part, {}, sigma, 0, cv::BORDER_REPLICATE),
                "the color blur took an unsupported input");
        require(detail::gpu::gaussianBlur(input, input, {}, sigma, sigma, cv::BORDER_REFLECT_101) &&
                    same(expected, input),
                "the color blur in place differs");
    }
}

void checkGain() {
    cv::Mat src(77, 1025, CV_8UC3), gain(src.rows, 2, CV_32FC3), columns(1, src.cols, CV_32FC3),
        out;
    cv::RNG random(79);
    random.fill(src, cv::RNG::UNIFORM, 0, 256);
    src.row(0).setTo(cv::Scalar::all(255));
    src.col(5).setTo(cv::Scalar(17, 255, 73));
    gain.col(0).setTo(cv::Scalar(.5, .875, 1.25));
    gain.col(1).setTo(cv::Scalar(1.5, 1.125, .75));
    cv::Mat expected = src.clone();
    for (int x = 0; x < src.cols; ++x) {
        const float r = x / 1024.f;
        columns.at<cv::Vec3f>(0, x) = cv::Vec3f(0, 1 - r, r);
        for (int y = 0; y < src.rows; ++y) {
            auto &v = expected.at<cv::Vec3b>(y, x);
            if (v == cv::Vec3b(255, 255, 255))
                continue;
            for (int c = 0; c < 3; ++c) {
                const float w =
                    gain.at<cv::Vec3f>(y, 0)[c] * (1 - r) + gain.at<cv::Vec3f>(y, 1)[c] * r;
                const float lift = std::min(std::max(w - 1, 0.f) * v[c], .85f * (255 - v[c]));
                v[c] = cv::saturate_cast<std::uint8_t>(std::min(w, 1.f) * v[c] + lift);
            }
        }
    }
    require(detail::gpu::applyGain(src, gain, columns, .85f, out) && same(expected, out),
            "gain differs");
    columns.at<cv::Vec3f>(0, 1)[0] = 2;
    require(!detail::gpu::applyGain(src, gain, columns, .85f, out), "invalid gain column");
}

void checkFloatBlur() {
    cv::RNG random(231);
    for (const int type : {CV_32FC1, CV_32FC3}) {
        cv::Mat input(197, 269, type), found, expected;
        random.fill(input, cv::RNG::UNIFORM, -.5, 1.);
        for (const int width : {11, 241, 1793, 1795, 5531, 6145}) {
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
            !detail::gpu::gaussianBlur(input, found, {6147, 6147}, 200, 0, cv::BORDER_REFLECT_101),
            "the Gaussian exceeded its supported width");
    }
}

void checkSymmetricBlur() {
    cv::RNG random(876);
    cv::Mat input(577, 421, CV_32F), expected, found;
    random.fill(input, cv::RNG::UNIFORM, -.5, 1.);
    if (!detail::gpu::gaussianBlur(input, found, {}, 230.4, 0, cv::BORDER_REFLECT_101)) {
        std::cout << "OpenCV's floating-point blur stays on the CPU on this device.\n";
        return;
    }
    cv::GaussianBlur(input, expected, {}, 230.4);
    require(!std::memcmp(expected.data, found.data, input.total() * input.elemSize()),
            "the symmetric blur differs from OpenCV's");
    cv::Mat color(2347, 2423, CV_32FC3);
    random.fill(color, cv::RNG::UNIFORM, 0., 1.);
    cv::GaussianBlur(color, expected, {}, 8.);
    require(detail::gpu::gaussianBlur(color, color, {}, 8., 0, cv::BORDER_REFLECT_101) &&
                !std::memcmp(expected.data, color.data, color.total() * color.elemSize()),
            "the striped blur differs from OpenCV's");
    require(!detail::gpu::gaussianBlur(input.rowRange(0, 500), found, {}, 700., 0,
                                       cv::BORDER_REFLECT_101),
            "the symmetric blur accepted a submatrix");
}

void checkAreaStripes() {
    cv::Mat src(3857, 2783, CV_32FC3), expected, found;
    cv::RNG rng(193);
    rng.fill(src, cv::RNG::UNIFORM, 0., 1.);
    const cv::Size size(943, 1249);
    require(detail::gpu::sampleArea(src, double(size.width) / src.cols,
                                    double(size.height) / src.rows, found),
            "GPU refused striped area sampling");
    cv::resize(src, expected, size, 0, 0, cv::INTER_AREA);
    require(found.size() == expected.size() && found.type() == expected.type() &&
                !std::memcmp(found.data, expected.data, found.total() * found.elemSize()),
            "striped area sample differs");
}

void checkResizeDispatch() {
    const bool enabled = gpuAnalysis();
    cv::Mat src(2129, 2361, CV_8UC3), expected;
    cv::RNG random(109);
    random.fill(src, cv::RNG::UNIFORM, 0., 256.);
    for (const bool use_gpu : {false, true}) {
        setGpuAnalysis(use_gpu);
        const cv::Size size(943, 1041);
        cv::Mat larger(size.height + 2, size.width + 2, src.type(), cv::Scalar::all(19));
        const cv::Rect region(1, 1, size.width, size.height);
        cv::Mat part = larger(region);
        cv::resize(src, expected, size, 0, 0, cv::INTER_AREA);
        detail::resizeArea(src, part, size);
        require(same(expected, larger(region)), "area resize missed its destination");
        cv::Mat found = src.clone();
        cv::resize(src, expected, {}, .36, .36, cv::INTER_AREA);
        detail::resizeArea(found, found, {}, .36);
        require(same(expected, found), "area resize in place differs");
        cv::resize(src, expected, {}, .5, .5, cv::INTER_AREA);
        detail::resizeArea(src, found, {}, .5);
        require(same(expected, found), "integer area resize differs");
        const auto slice = src.colRange(9, 2120);
        cv::resize(slice, expected, size, 0, 0, cv::INTER_AREA);
        detail::resizeArea(slice, found, size);
        require(same(expected, found), "area resize of part of an image differs");
    }
    setGpuAnalysis(enabled);
}

void checkMaskedPair() {
    cv::RNG rng(724);
    for (const int channels : {1, 3}) {
        cv::Mat src(343, 419, CV_MAKETYPE(CV_32F, channels)), mask(src.size(), CV_8U), found;
        rng.fill(src, cv::RNG::UNIFORM, -3., 2.);
        rng.fill(mask, cv::RNG::UNIFORM, 0, 4);
        std::vector<std::vector<float>> columns(channels);
        for (int i = 0; i < int(src.total()); ++i)
            if (mask.data[i])
                for (int j = 0; j < channels; ++j)
                    columns[j].push_back(src.ptr<float>()[i * channels + j]);
        const int count = int(columns[0].size());
        for (auto &column : columns)
            std::sort(column.begin(), column.end());
        for (int first : {-1, 0, count / 3, count - 2}) {
            const int last = first < 0 ? -1 : first + 1;
            require(detail::gpu::maskedPair(src, mask, first, last, found),
                    "GPU refused a masked selection");
            for (int j = 0; j < channels; ++j)
                require(found.at<float>(0, j) == columns[j][first < 0 ? (count - 1) / 2 : first] &&
                            found.at<float>(1, j) == columns[j][last < 0 ? count / 2 : last],
                        "GPU masked selection differs");
        }
        require(!detail::gpu::maskedPair(src, mask, count - 1, count, found),
                "GPU accepted an out-of-range rank");
        mask.setTo(0);
        require(!detail::gpu::maskedPair(src, mask, -1, -1, found),
                "GPU accepted an empty selection");
        mask.data[0] = 1;
        src.ptr<float>()[0] = std::numeric_limits<float>::quiet_NaN();
        require(!detail::gpu::maskedPair(src, mask, -1, -1, found), "GPU accepted a selected NaN");
    }
}

void checkDecodeBgr() {
    cv::RNG rng(709);
    cv::Mat levels(1, 256, CV_32F);
    rng.fill(levels, cv::RNG::UNIFORM, -0.5, 1.0);
    for (const auto size : {cv::Size(1, 1), cv::Size(779, 515), cv::Size(3201, 3001)}) {
        cv::Mat src(size, CV_8UC3), dst(size, CV_32FC3);
        rng.fill(src, cv::RNG::UNIFORM, 0, 256);
        require(detail::gpu::decodeBgr(src, levels, dst), "GPU refused BGR decoding");
        for (std::size_t i = 0; i < src.total(); ++i)
            for (int j = 0; j < 3; ++j)
                if (dst.ptr<float>()[3 * i + j] != levels.ptr<float>()[src.data[3 * i + 2 - j]])
                    require(false, "GPU BGR decoding differs");
        require(!detail::gpu::decodeBgr(src, levels.colRange(0, 255), dst),
                "GPU accepted a short decoding table");
        require(!detail::gpu::decodeBgr(src, levels, src), "GPU accepted a byte destination");
    }
}

void checkContourBand() {
    cv::Mat base(19, 127, CV_32F, cv::Scalar(.21)), margin(base.size(), CV_32F, cv::Scalar(1.));
    cv::Mat field(base.size(), CV_32F, cv::Scalar(11.)),
        quality(base.size(), CV_32F, cv::Scalar(1.));
    cv::Mat weights = cv::Mat::zeros(1024, 20, CV_32F), xs(1, 127, CV_32F), ys(19, 1, CV_32F),
            result;
    weights.at<float>(0, 5) = 1.f;
    weights.at<float>(0, 16) = 1.f;
    for (int x = 0; x < xs.cols; ++x)
        xs.at<float>(0, x) = float(x);
    for (int y = 0; y < ys.rows; ++y)
        ys.at<float>(y, 0) = float(y);
    field.col(12).setTo(0.);
    field.col(19).setTo(-20.);
    margin.row(7).setTo(0.);
    require(detail::gpu::contourBand(base, margin, field, quality, weights, xs, ys, true, result),
            "GPU refused contour sampling");
    for (int y = 0; y < base.rows; ++y)
        for (int x = 0; x < base.cols; ++x)
            require(result.at<uchar>(y, x) == (y == 7 || x == 19 ? 0
                                               : x == 12         ? 2
                                                                 : 1),
                    "GPU contour or uncertainty mask differs");
    require(!detail::gpu::contourBand(base, margin, field, quality, weights, xs, ys.row(0), true,
                                      result),
            "GPU accepted a short contour grid");
}

void checkComponentStats() {
    cv::RNG rng(78401);
    for (const cv::Size size :
         {cv::Size(189, 234), cv::Size(784, 513), cv::Size(175, 291), cv::Size(64, 30)}) {
        cv::Mat src(size, CV_8U), labels(size, CV_32S), stats, reference, expected, centers;
        for (auto threshold : {0, 11, 76, 118, 219, 256}) {
            rng.fill(src, cv::RNG::UNIFORM, 0, 256);
            src = src < threshold;
            cv::connectedComponentsWithStats(src, reference, expected, centers, 8);
            require(detail::gpu::componentStats(src, labels, stats),
                    "GPU refused component labels");
            require(same(reference, labels) && same(expected, stats),
                    "GPU label order or bounds differ");
        }
        cv::Mat row = labels.row(0);
        require(!detail::gpu::componentStats(src, row, stats), "accepted short component output");
        require(!detail::gpu::componentStats(labels, labels, stats), "accepted integer mask");
    }
}

void checkFinishLight() {
    cv::Mat levels(1, 258, CV_32F), src(3, 255, CV_32FC3), expected(3, 255, CV_8UC3), found;
    cv::Mat gain(src.size(), CV_32F, cv::Scalar(2));
    for (int i = 0; i < 255; ++i) {
        const float cut = (i + 1) / 256.f;
        levels.at<float>(0, i) = cut;
        for (int y = 0; y < src.rows; ++y) {
            src.at<cv::Vec3f>(y, i) = {cut - .001f, cut * .5f, (cut + .001f) * .25f};
            expected.at<cv::Vec3b>(y, i) = cv::Vec3b(i, i + 1, i + 1);
        }
    }
    levels.at<float>(0, 255) = .5f;
    levels.at<float>(0, 256) = 1.f;
    levels.at<float>(0, 257) = 2.f;
    require(detail::gpu::finishLight(src, gain, levels, found) && same(found, expected),
            "incorrect lighting at a transition");
    require(!detail::gpu::finishLight(src, gain, levels.colRange(0, 257), found),
            "accepted incomplete exposure");
    require(!detail::gpu::finishLight(src, gain.row(0), levels, found),
            "accepted short gain field");
    gain.at<float>(2, 254) = std::numeric_limits<float>::quiet_NaN();
    require(!detail::gpu::finishLight(src, gain, levels, found) && same(found, expected),
            "accepted non-finite lighting");
}

void checkQuantize() {
    cv::Mat levels(1, 255, CV_32F), src(1, 255, CV_32FC3), expected(1, 255, CV_8UC3), found;
    for (int i = 0; i < 255; ++i) {
        const float cut = (i + 1) / 256.f;
        levels.at<float>(0, i) = cut;
        src.at<cv::Vec3f>(0, i) = {cut - .001f, cut, cut + .001f};
        expected.at<cv::Vec3b>(0, i) = cv::Vec3b(i, i + 1, i + 1);
    }
    require(detail::gpu::quantize(src, levels, found) && same(found, expected),
            "incorrect quantization at a transition");
    levels.at<float>(0, 2) = -1;
    require(!detail::gpu::quantize(src, levels, found), "accepted unsorted levels");
    require(!detail::gpu::quantize(src, levels.colRange(0, 254), found),
            "accepted incomplete levels");
}

void checkSampleArea() {
    for (const int type : {CV_8UC1, CV_8UC3, CV_32FC1, CV_32FC3}) {
        cv::Mat src(549, 750, type), found, expected;
        cv::RNG rng(729);
        rng.fill(src, cv::RNG::UNIFORM, 0, 256);
        for (const auto size :
             {cv::Size(500, 366), cv::Size(500, 183), cv::Size(250, 366), cv::Size(431, 319)}) {
            const double fx = double(size.width) / src.cols, fy = double(size.height) / src.rows;
            require(detail::gpu::sampleArea(src, fx, fy, found), "GPU refused area sampling");
            cv::resize(src, expected, size, 0, 0, cv::INTER_AREA);
            require(found.size() == expected.size() && found.type() == expected.type() &&
                        !std::memcmp(found.data, expected.data, found.total() * found.elemSize()),
                    "incorrect area sample");
        }
        src.setTo(cv::Scalar::all(196));
        require(detail::gpu::sampleArea(src, .231, .231, found), "GPU refused fractional scale");
        if (src.depth() == CV_32F)
            cv::resize(src, expected, {}, .231, .231, cv::INTER_AREA);
        else
            expected = cv::Mat(found.size(), type, cv::Scalar::all(196));
        require(same(found, expected), "changed flat field");
        require(!detail::gpu::sampleArea(src, .5, .5, found), "accepted integer decimation");
        require(!detail::gpu::sampleArea(src, .1, 1., found), "accepted same height");
        require(!detail::gpu::sampleArea(src.colRange(1, 30), .47, .3, found),
                "accepted strided source");
    }
}

void checkBinaryRuns() {
    cv::RNG rng(8871);
    for (int width : {1, 47, 511, 512, 513, 1031}) {
        cv::Mat src(519, width, CV_8U), found;
        rng.fill(src, cv::RNG::UNIFORM, 0, 13);
        src &= 1;
        src.row(7).setTo(1);
        src.col(width - 1).setTo(1);
        for (const auto sizes :
             {cv::Size(1, 1), cv::Size(5, 43), cv::Size(11, 69), cv::Size(15, 243)}) {
            const int close = sizes.width, open = sizes.height;
            cv::Mat across, down;
            cv::morphologyEx(src, across, cv::MORPH_CLOSE, cv::Mat::ones(1, close, CV_8U));
            cv::morphologyEx(across, across, cv::MORPH_OPEN, cv::Mat::ones(1, open, CV_8U));
            cv::morphologyEx(src, down, cv::MORPH_CLOSE, cv::Mat::ones(close, 1, CV_8U));
            cv::morphologyEx(down, down, cv::MORPH_OPEN, cv::Mat::ones(open, 1, CV_8U));
            require(detail::gpu::binaryRuns(src, close, open, found), "GPU refused binary runs");
            require(same(found, across | down), "binary runs differ");
        }
        require(!detail::gpu::binaryRuns(src, 4, 11, found), "accepted even run kernel");
        require(!detail::gpu::binaryRuns(src, 17, 243, found), "accepted oversized halo");
        src.at<unsigned char>(0, 0) = 2;
        require(!detail::gpu::binaryRuns(src, 3, 7, found), "accepted nonbinary image");
    }
}

void checkMaskMorphology() {
    cv::RNG rng(1943);
    for (int width : {1824, 1825, 1826, 1827, 1855}) {
        cv::Mat mask(904, width, CV_8UC1), expected, actual;
        rng.fill(mask, cv::RNG::UNIFORM, 0, 256);
        cv::compare(mask, 251, mask, cv::CMP_GT);
        mask(cv::Rect(0, 7, 80, 110)).setTo(255);
        if (width % 2)
            mask /= 255;
        for (auto shape : {cv::MORPH_ELLIPSE, cv::MORPH_RECT}) {
            auto kernel = cv::getStructuringElement(shape, {39, 27});
            for (int op : {cv::MORPH_DILATE, cv::MORPH_ERODE, cv::MORPH_OPEN, cv::MORPH_CLOSE}) {
                cv::Mat source;
                if (op == cv::MORPH_ERODE || op == cv::MORPH_OPEN)
                    cv::subtract(cv::Scalar::all(width % 2 ? 1 : 255), mask, source);
                else
                    source = mask;
                cv::morphologyEx(source, expected, op, kernel);
                require(detail::gpu::morphology(source, actual, op, kernel),
                        "GPU refused binary morphology");
                require(same(actual, expected), "binary morphology differs");
            }
            auto mixed = mask.clone();
            mixed.at<unsigned char>(30, 36) = width % 2 ? 255 : 1;
            mixed.at<unsigned char>(mixed.rows - 1, width - 1) = 115;
            cv::morphologyEx(mixed, expected, cv::MORPH_DILATE, kernel);
            require(detail::gpu::morphology(mixed, mixed, cv::MORPH_DILATE, kernel),
                    "GPU refused mixed input");
            require(same(mixed, expected), "mixed mask lost a value");
        }
    }
}

void checkRowMedians() {
    cv::RNG rng(184);
    cv::Mat image(39, 474, CV_32F), result;
    for (int width : {24, 25, 32, 51, 64, 75, 76, 127, 128}) {
        rng.fill(image, cv::RNG::UNIFORM, 0., 1.);
        image.row(2).setTo(.375f);
        require(detail::gpu::rowMedians(image, width, result), "GPU refused row medians");
        const int step = width / 2;
        require(result.cols == image.rows && result.rows == 1 + (image.cols - width) / step,
                "row median extent");
        for (int y = 0; y < image.rows; ++y)
            for (int j = 0; j < result.rows; ++j) {
                auto p = image.ptr<float>(y) + j * step;
                std::vector<float> v(p, p + width);
                std::sort(v.begin(), v.end());
                require(result.at<float>(j, y) == (v[(width - 1) / 2] + v[width / 2]) * .5f,
                        "row median differs");
            }
    }
    require(!detail::gpu::rowMedians(image, 129, result), "accepted wide window");
    require(!detail::gpu::rowMedians(image, 0, result), "accepted empty window");
    image.at<float>(1, 11) = -.001f;
    require(!detail::gpu::rowMedians(image, 76, result), "accepted negative luminance");
    image.at<float>(1, 11) = std::numeric_limits<float>::quiet_NaN();
    require(!detail::gpu::rowMedians(image, 76, result), "accepted invalid luminance");
}

void checkGlareSample() {
    cv::RNG rng(452);
    for (auto size : std::vector<cv::Size>{{12, 12}, {37, 53}, {719, 300}}) {
        cv::Mat gray(size, CV_8U), solid(size, CV_8U), grain(size, CV_8U);
        rng.fill(gray, cv::RNG::UNIFORM, 0, 256);
        rng.fill(solid, cv::RNG::UNIFORM, 234, 256);
        rng.fill(grain, cv::RNG::UNIFORM, 0, 45);
        cv::Mat indices(1, 259, CV_32S), sums;
        rng.fill(indices, cv::RNG::UNIFORM, 0, size.area());
        indices.at<int>(0) = 0;
        indices.at<int>(1) = size.area() - 1;
        require(detail::gpu::glareSample(gray, solid, grain, indices, sums),
                "GPU refused glare samples");
        for (int i = 0; i < indices.cols; ++i) {
            const int index = indices.at<int>(i);
            int count = 0, total = 0, texture = 0;
            for (int j = -5; j <= 5; ++j) {
                const int y = cv::borderInterpolate(index / size.width + j, size.height,
                                                    cv::BORDER_REFLECT_101);
                for (int k = -5; k <= 5; ++k) {
                    const int x = cv::borderInterpolate(index % size.width + k, size.width,
                                                        cv::BORDER_REFLECT_101);
                    if (solid.at<unsigned char>(y, x) >= 245) {
                        ++count;
                        total += gray.at<unsigned char>(y, x);
                        texture += std::min<int>(18, grain.at<unsigned char>(y, x));
                    }
                }
            }
            require(sums.at<int>(0, i) == count && sums.at<int>(1, i) == (total | (texture << 16)),
                    "glare sample differs");
        }
        indices.at<int>(1) = size.area();
        require(!detail::gpu::glareSample(gray, solid, grain, indices, sums),
                "accepted invalid glare position");
        indices.at<int>(1) = -1;
        require(!detail::gpu::glareSample(gray, solid, grain, indices, sums),
                "accepted negative glare position");
    }
}

void checkLineRidges() {
    cv::Mat kernels = cv::Mat::zeros(8 * 9, 9, CV_32F);
    for (int i = 4; i < kernels.rows; i += 9)
        kernels.row(i).colRange(1, 8).setTo(1.f / 7);
    const cv::Vec4f limits(.035f, .08f, .09f, .18f);
    cv::Mat src = cv::Mat::zeros(31, 173, CV_32F), found;
    src.col(8).rowRange(5, 8).setTo(.75f);
    require(!detail::gpu::lineRidges(src, kernels, limits, found), "accepted tied line ridges");
    require(detail::gpu::lineCandidates(src, kernels, limits, found),
            "GPU refused line candidates");
    require(!cv::checkRange(found, true, nullptr, 0., 4.) &&
                cv::checkRange(found, true, nullptr, 0., 8.),
            "missing line tie flags");
    src.setTo(0);
    src.row(0).setTo(.15f);
    src.row(15).setTo(.75f);
    src.row(30).setTo(.1f);
    require(detail::gpu::lineRidges(src, kernels, limits, found), "GPU refused line ridges");
    require(found.type() == CV_8UC1 && found.size() == src.size(), "wrong line ridge shape");
    cv::Mat expected = cv::Mat::zeros(src.size(), CV_8U);
    expected.row(0).setTo(1);
    expected.row(15).setTo(3);
    expected.row(30).setTo(1);
    require(same(found, expected), "line ridge decisions differ");
    src.at<float>(3, 4) = std::numeric_limits<float>::infinity();
    require(!detail::gpu::lineRidges(src, kernels, limits, found), "accepted nonfinite samples");
    src.at<float>(3, 4) = 0;
    kernels.at<float>(4, 1) = .12f;
    require(!detail::gpu::lineRidges(src, kernels, limits, found), "accepted unequal line weights");
}

void checkRidges() {
    cv::RNG rng(2191);
    for (const auto size :
         {cv::Size(1, 1), cv::Size(3, 29), cv::Size(517, 421), cv::Size(11111, 1101)}) {
        cv::Mat src(size, CV_32F), found;
        rng.fill(src, cv::RNG::UNIFORM, -.5, 1.);
        constexpr float threshold = .125f;
        src.at<float>(0, 0) = threshold;
        require(detail::gpu::ridges(src, found, threshold), "the GPU refused the ridge mask");
        require(found.type() == CV_8UC1 && found.size() == size, "wrong ridge mask shape");
        const auto at = [&](int y, int x) {
            return src.at<float>(std::clamp(y, 0, size.height - 1),
                                 std::clamp(x, 0, size.width - 1));
        };
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x) {
                const float v = at(y, x);
                bool expected = false;
                for (const auto d :
                     {cv::Point(1, 0), cv::Point(0, 1), cv::Point(1, 1), cv::Point(-1, 1)}) {
                    if (v >= at(y - d.y, x - d.x) && v >= at(y + d.y, x + d.x) &&
                        v - .5f * (at(y - 2 * d.y, x - 2 * d.x) + at(y + 2 * d.y, x + 2 * d.x)) >
                            threshold) {
                        expected = true;
                        break;
                    }
                }
                if (found.at<std::uint8_t>(y, x) != expected)
                    throw std::runtime_error("ridge mask differs");
            }
    }
}

void checkFloatMorphology() {
    cv::RNG random(845);
    for (const auto size : {cv::Size{2, 1}, cv::Size{197, 93}, cv::Size{1013, 773}}) {
        cv::Mat input(size, CV_32FC1), expected, found;
        random.fill(input, cv::RNG::UNIFORM, -2., 3.);
        input.at<float>(0, 0) = std::numeric_limits<float>::denorm_min();
        input.at<float>(0, 1) = -std::numeric_limits<float>::denorm_min();
        for (const auto &kernel : {cv::getStructuringElement(cv::MORPH_ELLIPSE, {25, 25}),
                                   cv::getStructuringElement(cv::MORPH_CROSS, {6, 9})})
            for (const int op :
                 {cv::MORPH_OPEN, cv::MORPH_CLOSE, cv::MORPH_ERODE, cv::MORPH_DILATE}) {
                cv::morphologyEx(input, expected, op, kernel);
                input.copyTo(found);
                require(detail::gpu::morphology(found, found, op, kernel),
                        "floating-point morphology unavailable");
                require(same(expected, found) && !std::memcmp(found.data, expected.data,
                                                              found.total() * found.elemSize()),
                        "floating-point morphology differs");
            }
    }
    cv::Mat input(128, 191, CV_32FC1, cv::Scalar(1)), result;
    const auto disk = cv::getStructuringElement(cv::MORPH_ELLIPSE, {25, 25});
    require(!detail::gpu::morphology(input.rowRange(1, 93), result, cv::MORPH_OPEN, disk),
            "the GPU accepted part of a floating-point image");
    for (const auto value :
         {-0.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        input.at<float>(1, 1) = value;
        require(!detail::gpu::morphology(input, result, cv::MORPH_CLOSE, disk),
                "the GPU accepted an ambiguous floating-point value");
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
                    (image->type() == CV_32FC1 ||
                     !detail::gpu::morphology(*image, result, cv::MORPH_DILATE, kernel)),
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
        checkColorBlur();
        checkGain();
        checkFloatBlur();
        checkFloatMorphology();
        checkSymmetricBlur();
        checkRidges();
        checkSampleArea();
        checkAreaStripes();
        checkResizeDispatch();
        checkMaskedPair();
        checkDecodeBgr();
        checkContourBand();
        checkComponentStats();
        checkFinishLight();
        checkQuantize();
        checkBinaryRuns();
        checkMaskMorphology();
        checkRowMedians();
        checkGlareSample();
        checkLineRidges();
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
