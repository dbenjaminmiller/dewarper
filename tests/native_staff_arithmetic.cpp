#include "../src/staff_signal.hpp"
#include "../src/staff_small_svd.hpp"
#include "../src/pipeline_internal.hpp"
#include "dewarper/staff_detection.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using Json = nlohmann::json;

Json describe(const cv::Mat &image) {
    uint64_t hash = UINT64_C(14695981039346656037);
    Json samples = Json::array();
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x) {
            uint32_t word;
            const float value = image.at<float>(y, x);
            std::memcpy(&word, &value, sizeof(word));
            hash = (hash ^ word) * UINT64_C(1099511628211);
            if (samples.size() < 12)
                samples.push_back(word);
        }
    return {
        {"rows", image.rows}, {"cols", image.cols}, {"word_hash", hash}, {"first_words", samples}};
}

Json difference(const cv::Mat &a, const cv::Mat &b) {
    int count = 0;
    double maximum = 0;
    Json first = nullptr;
    for (int y = 0; y < a.rows; ++y)
        for (int x = 0; x < a.cols; ++x) {
            const float av = a.at<float>(y, x), bv = b.at<float>(y, x);
            if (av != bv) {
                ++count;
                maximum = std::max(maximum, std::abs(double(av) - bv));
                if (first.is_null())
                    first = {{"x", x}, {"y", y}, {"native", av}, {"explicit_fma", bv}};
            }
        }
    return {{"count", count}, {"maximum_absolute", maximum}, {"first", first}};
}

Json check(const cv::Mat &source, cv::Size size, double sigmaX, double sigmaY) {
    cv::Mat original;
    cv::GaussianBlur(source, original, size, sigmaX, sigmaY);
    auto controlled = dewarper::staff_signal::gaussianBlur(source, size, sigmaX, sigmaY);
    return {{"source", describe(source)},
            {"native", describe(original)},
            {"explicit_fma", describe(controlled)},
            {"difference", difference(original, controlled)}};
}

Json checkRemap(const cv::Mat &source, int border, cv::Size size = {79, 47}) {
    cv::Mat mapX(size, CV_32F), mapY(mapX.size(), CV_32F);
    for (int y = 0; y < mapX.rows; ++y)
        for (int x = 0; x < mapX.cols; ++x) {
            mapX.at<float>(y, x) = std::fma(float(x), .91f, -3.25f);
            mapY.at<float>(y, x) = std::fma(float(y), .97f, -2.375f);
        }
    cv::Mat original;
    cv::remap(source, original, mapX, mapY, cv::INTER_LINEAR, border);
    const auto controlled = dewarper::staff_signal::remapLinear(source, mapX, mapY, border);
    return {{"native", describe(original)},
            {"explicit_fma", describe(controlled)},
            {"difference", difference(original, controlled)}};
}

cv::Mat fixture(int rows, int cols) {
    cv::Mat image(rows, cols, CV_32F);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x)
            image.at<float>(y, x) = float((x * 97 + y * 53 + x * y * 13) % 1021) / 4.f;
    return image;
}

Json checkSmallSvd() {
    Json result = {{"cases", Json::array()}, {"exact_count", 0}};
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int sample = 0; sample < 48; ++sample) {
        const int rows = sample < 32 ? 8 : 4 + (sample % 3) * 10;
        const int cols = sample < 32 ? 3 : 1 + sample % std::min(rows, 6);
        cv::Mat design(rows, cols, CV_64F), rhs(rows, 1, CV_64F), original;
        for (int row = 0; row < rows; ++row) {
            const double x = sample == 31 || sample == 46 ? 0. : (row - (rows - 1) * .5) / 4.;
            const double weight = sample == 47      ? 0.
                                  : sample % 3 == 0 ? 1.
                                                    : 1. / (1. + (row + sample) % 5 / 4.);
            double power = 1.;
            for (int col = 0; col < cols; ++col) {
                design.at<double>(row, col) = weight * power;
                power *= x;
            }
            rhs.at<double>(row) = weight * (200 + sample * 37 + x * 7 + .25 * x * x +
                                            ((row * 17 + sample) % 9 - 4) * .0625);
        }
        for (int col = 0; col < cols; ++col) {
            double norm = 0.;
            for (int row = 0; row < rows; ++row)
                norm = std::fma(design.at<double>(row, col), design.at<double>(row, col), norm);
            norm = norm > 0 ? std::sqrt(norm) : 1.;
            for (int row = 0; row < rows; ++row)
                design.at<double>(row, col) /= norm;
        }
        if (!cv::solve(design, rhs, original, cv::DECOMP_SVD))
            throw std::runtime_error("native small SVD failed");
        const auto controlled = dewarper::staff_math::solveSmallLeastSquares(design, rhs);
        Json native = Json::array(), portable = Json::array();
        for (int col = 0; col < cols; ++col) {
            native.push_back(original.at<double>(col));
            portable.push_back(controlled.at<double>(col));
            uint64_t word;
            const double value = controlled.at<double>(col);
            std::memcpy(&word, &value, sizeof(word));
            hash = (hash ^ word) * UINT64_C(1099511628211);
        }
        const bool exact = native == portable;
        result["exact_count"] = result["exact_count"].get<int>() + int(exact);
        result["cases"].push_back({{"rows", rows},
                                   {"cols", cols},
                                   {"native", native},
                                   {"portable", portable},
                                   {"exact", exact}});
    }
    result["word_hash"] = hash;
    if (hash != UINT64_C(498119995566655777))
        throw std::runtime_error("small staff least-squares arithmetic drift");
    return result;
}

Json observations(const cv::Mat &gray) {
    const auto families = dewarper::detectMusicPages(gray);
    Json pages = Json::array();
    for (const auto &staves : families) {
        Json page = {{"staves", Json::array()}, {"rules", Json::array()}};
        for (const auto &staff : staves) {
            Json item = {{"x", staff.x}, {"y", staff.y}, {"confidence", staff.confidence}};
            for (const auto &[name, point] :
                 {std::make_pair("left", staff.left), std::make_pair("right", staff.right)})
                item[name] = point ? Json::array({point->x, point->y}) : Json(nullptr);
            page["staves"].push_back(std::move(item));
        }
        const auto rules = dewarper::detectVerticalRules(gray, staves);
        for (const auto &rule : rules) {
            Json points = Json::array();
            for (const auto &point : rule.points)
                points.push_back({point.x, point.y});
            page["rules"].push_back(
                {{"points", points}, {"confidence", rule.confidence}, {"kind", rule.kind}});
        }
        pages.push_back(std::move(page));
    }
    return pages;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--detect") {
            const auto source = dewarper::readImage(argv[2], 0, 0);
            const double scale = dewarper::detail::analysisScale(source.bgr.size(), 3000);
            cv::Mat analysis, gray, grayFloat;
            dewarper::detail::analysisImages(source.bgr, scale, analysis, gray);
            gray.convertTo(grayFloat, CV_32F);
            std::cout << Json({{"gray", describe(grayFloat)},
                               {"analysis_scale", scale},
                               {"pages", observations(gray)}})
                             .dump(2)
                      << '\n';
            return 0;
        }
        Json report;
        report["wide"] = check(fixture(43, 67), {0, 0}, 6., 3.);
        report["vertical"] = check(fixture(43, 67), {0, 0}, 2.31, 4.725);
        report["profile"] = check(fixture(83, 1), {1, 3}, .4, 0.);
        report["single_row"] = check(fixture(1, 67), {0, 0}, 6., 3.);
        report["single_pixel"] = check(fixture(1, 1), {1, 3}, .4, 0.);
        const auto remapSource =
            dewarper::staff_signal::gaussianBlur(fixture(43, 67), {0, 0}, 6., 3.);
        report["remap_reflect"] = checkRemap(remapSource, cv::BORDER_REFLECT);
        report["remap_constant"] = checkRemap(remapSource, cv::BORDER_CONSTANT);
        report["parallel_wide"] = check(fixture(97, 513), {0, 0}, 6., 3.);
        report["parallel_remap"] = checkRemap(fixture(97, 513), cv::BORDER_REFLECT, {513, 97});
        report["small_svd"] = checkSmallSvd();
        const std::pair<const char *, uint64_t> golden[] = {
            {"wide", UINT64_C(2566596221222968652)},
            {"vertical", UINT64_C(1672558665888682345)},
            {"profile", UINT64_C(16639618403998446944)},
            {"single_row", UINT64_C(5586141217279282130)},
            {"single_pixel", UINT64_C(12638153115695167455)},
            {"remap_reflect", UINT64_C(14810191939405304295)},
            {"remap_constant", UINT64_C(14124831676694752792)},
            {"parallel_wide", UINT64_C(2496344873717069524)},
            {"parallel_remap", UINT64_C(1631422715521380070)},
        };
        for (const auto &entry : golden)
            if (report[entry.first]["explicit_fma"]["word_hash"].get<uint64_t>() != entry.second)
                throw std::runtime_error(std::string("staff arithmetic drift: ") + entry.first);
        report["arm_golden_exact"] = true;
        auto larger = fixture(49, 73);
        auto roi = larger(cv::Rect(3, 3, 67, 43));
        auto isolated = dewarper::staff_signal::gaussianBlur(roi, {0, 0}, 6., 3.);
        auto copied = dewarper::staff_signal::gaussianBlur(roi.clone(), {0, 0}, 6., 3.);
        if (difference(isolated, copied)["count"] != 0)
            throw std::runtime_error("staff filter reads outside its image view");
        report["roi_isolated"] = true;
        if (argc != 1)
            throw std::runtime_error(
                "usage: dewarper-staff-arithmetic-check [--detect source-image]");
        std::cout << report.dump(2) << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
