#include "dewarper/paper_detection.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
cv::Mat opened(const cv::Mat &ink, int length) {
    cv::Mat rules;
    cv::morphologyEx(ink, rules, cv::MORPH_OPEN, cv::Mat::ones(1, std::max(3, length) | 1, CV_8U));
    if (cv::countNonZero(rules))
        cv::dilate(rules, rules, cv::Mat::ones(3, 3, CV_8U));
    return rules;
}
int checked = 0, failed = 0;
void compare(const std::string &name, const cv::Mat &ink, int length) {
    ++checked;
    const cv::Mat actual = dewarper::longRules(ink, length), expected = opened(ink, length);
    if (actual.size() == expected.size() && actual.type() == expected.type() &&
        !cv::countNonZero(actual != expected))
        return;
    if (++failed <= 10)
        std::cerr << name << ": " << ink.cols << " x " << ink.rows << ", length " << length
                  << ": the rules differ from the opening's\n";
}
template <class Value>
cv::Mat runs(std::mt19937 &random, int width, int height, int longest, Value value) {
    cv::Mat ink = cv::Mat::zeros(height, width, CV_8U);
    for (int y = 0; y < height; ++y)
        for (int x = int(random() % 3) - 1; x < width;) {
            x += int(random() % 40);
            const int run = int(random() % std::uint32_t(longest + 1));
            const auto shade = static_cast<std::uint8_t>(value());
            for (int i = 0; i < run && x < width; ++i, ++x)
                if (x >= 0)
                    ink.at<std::uint8_t>(y, x) = shade;
        }
    return ink;
}
} // namespace

int main() {
    std::mt19937 random(7);
    for (int trial = 0; trial < 20000; ++trial) {
        const int width = 1 + int(random() % 320), height = 1 + int(random() % 20);
        const auto ink = runs(random, width, height, 120, [] { return 255; });
        compare("mask of 0 and 255", ink, int(random() % 160));
    }
    for (const int width : {1, 2, 5, 40, 200})
        for (const int length : {0, 3, 4, width, width + 1, 2 * width, 500}) {
            compare("rows all ink", cv::Mat(3, width, CV_8U, cv::Scalar(255)), length);
            compare("no ink", cv::Mat::zeros(3, width, CV_8U), length);
        }
    for (int trial = 0; trial < 2000; ++trial) {
        const int width = 1 + int(random() % 320), height = 1 + int(random() % 20);
        const auto ink = runs(random, width, height, 120, [&] { return 1 + random() % 255; });
        compare("other values", ink, int(random() % 160));
    }
    {
        cv::Mat page = cv::Mat::zeros(3000, 2200, CV_8U);
        for (int staff = 0; staff < 12; ++staff)
            for (int line = 0; line < 5; ++line) {
                const int y = 150 + staff * 230 + line * 22, inset = staff % 3 == 0 ? 0 : 90;
                cv::line(page, {inset, y}, {2199 - inset / 2, y + staff % 2}, cv::Scalar(255), 3);
            }
        for (int word = 0; word < 4000; ++word) {
            const cv::Point at(int(random() % 2200), int(random() % 3000));
            cv::rectangle(page, at, at + cv::Point(int(random() % 60), int(random() % 25)),
                          cv::Scalar(255), cv::FILLED);
        }
        for (const int length : {20, 440, 2199, 2200, 2201, 4000})
            compare("page", page, length);
    }
    bool refused = false;
    try {
        dewarper::longRules(cv::Mat(), 20);
    } catch (const cv::Exception &) {
        refused = true;
    }
    ++checked;
    if (!refused) {
        ++failed;
        std::cerr << "an empty mask was not refused\n";
    }
    std::cout << (checked - failed) << '/' << checked << " long-rule checks passed\n";
    return failed ? 1 : 0;
}
