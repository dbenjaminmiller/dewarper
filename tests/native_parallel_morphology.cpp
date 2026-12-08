#include "../src/gpu_analysis.hpp"
#include "../src/parallel_morphology.hpp"
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
int checked = 0, failed = 0;
void require(bool same, const std::string &name) {
    ++checked;
    if (!same && ++failed <= 20)
        std::cerr << name << ": not what OpenCV's one call computes\n";
}
bool same(const cv::Mat &a, const cv::Mat &b) {
    return a.size() == b.size() && a.type() == b.type() && !cv::countNonZero(a != b);
}
void opencv(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel) {
    if (op == cv::MORPH_ERODE)
        cv::erode(src, dst, kernel);
    else if (op == cv::MORPH_DILATE)
        cv::dilate(src, dst, kernel);
    else
        cv::morphologyEx(src, dst, op, kernel);
}
cv::Mat opencv(const cv::Mat &src, int op, const cv::Mat &kernel) {
    cv::Mat dst;
    opencv(src, dst, op, kernel);
    return dst;
}
cv::Mat image(std::mt19937 &random, cv::Size size, bool mask) {
    cv::Mat result(size, CV_8U, cv::Scalar(0));
    if (!mask) {
        cv::randu(result, 0, 256);
        cv::GaussianBlur(result, result, {5, 5}, 2.);
        return result;
    }
    for (int i = 0; i < 400; ++i) {
        const cv::Point at(int(random() % std::uint32_t(size.width)),
                           int(random() % std::uint32_t(size.height)));
        if (i % 3)
            cv::circle(result, at, 1 + int(random() % 40), cv::Scalar(255), cv::FILLED);
        else
            cv::line(result, at,
                     at + cv::Point(int(random() % 400) - 200, int(random() % 400) - 200),
                     cv::Scalar(255), 1 + int(random() % 4));
    }
    result.row(0).setTo(255);
    result.col(size.width - 1).setTo(255);
    return result;
}
} // namespace

int main() {
    using dewarper::detail::cpuMorphology;
    std::mt19937 random(11);
    cv::Mat scattered(9, 7, CV_8U);
    cv::randu(scattered, 0, 2);
    const std::vector<std::pair<std::string, cv::Mat>> kernels = {
        {"empty", cv::Mat()},
        {"1 x 1", cv::Mat::ones(1, 1, CV_8U)},
        {"3 x 3", cv::Mat::ones(3, 3, CV_8U)},
        {"4 x 2", cv::Mat::ones(2, 4, CV_8U)},
        {"81 x 81", cv::getStructuringElement(cv::MORPH_RECT, {81, 81})},
        {"1 x 301", cv::Mat::ones(1, 301, CV_8U)},
        {"301 x 1", cv::Mat::ones(301, 1, CV_8U)},
        {"ellipse 31", cv::getStructuringElement(cv::MORPH_ELLIPSE, {31, 31})},
        {"cross 9 x 15", cv::getStructuringElement(cv::MORPH_CROSS, {9, 15})},
        {"scattered", scattered}};
    const std::vector<std::pair<std::string, int>> operations = {{"erode", cv::MORPH_ERODE},
                                                                 {"dilate", cv::MORPH_DILATE},
                                                                 {"open", cv::MORPH_OPEN},
                                                                 {"close", cv::MORPH_CLOSE},
                                                                 {"gradient", cv::MORPH_GRADIENT}};
    for (const cv::Size size : {cv::Size(1300, 1100), cv::Size(997, 2203), cv::Size(400, 300)})
        for (const bool mask : {true, false}) {
            const cv::Mat src = image(random, size, mask);
            for (const auto &[kernel_name, kernel] : kernels)
                for (const auto &[op_name, op] : operations) {
                    const std::string name =
                        op_name + " " + kernel_name + " " + std::to_string(size.width) + " x " +
                        std::to_string(size.height) + (mask ? " mask" : " image");
                    const cv::Mat expected = opencv(src, op, kernel);
                    cv::Mat dst;
                    cpuMorphology(src, dst, op, kernel);
                    require(same(dst, expected), name);
                    cv::Mat in_place = src.clone();
                    cpuMorphology(in_place, in_place, op, kernel);
                    require(same(in_place, expected), name + ", in place");
                    cv::Mat larger(size.height + 20, size.width + 30, CV_8U, cv::Scalar(7)),
                        reference = larger.clone();
                    cv::Mat part = larger(cv::Rect({10, 5}, size)),
                            reference_part = reference(cv::Rect({10, 5}, size));
                    cpuMorphology(src, part, op, kernel);
                    opencv(src, reference_part, op, kernel);
                    require(same(larger, reference) && part.data == larger.ptr(5, 10),
                            name + ", into part of an image");
                }
            const cv::Mat part = src(cv::Rect(5, 7, size.width - 40, size.height - 30));
            for (const auto &[op_name, op] : operations) {
                cv::Mat dst;
                cpuMorphology(part, dst, op, kernels[4].second);
                require(same(dst, opencv(part, op, kernels[4].second)), op_name + " of a part");
            }
        }
    {
        const cv::Mat src = image(random, {1500, 1200}, true);
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {41, 41});
        cv::Mat eroded, dilated, closed;
        dewarper::detail::erode(src, eroded, kernel);
        dewarper::detail::dilate(src, dilated, kernel);
        dewarper::detail::morphologyEx(src, closed, cv::MORPH_CLOSE, kernel);
        require(same(eroded, opencv(src, cv::MORPH_ERODE, kernel)), "detail::erode");
        require(same(dilated, opencv(src, cv::MORPH_DILATE, kernel)), "detail::dilate");
        require(same(closed, opencv(src, cv::MORPH_CLOSE, kernel)), "detail::morphologyEx");
    }
    std::cout << (checked - failed) << '/' << checked << " parallel morphology checks passed\n";
    return failed ? 1 : 0;
}
