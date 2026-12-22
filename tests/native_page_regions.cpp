#include "dewarper/page_regions.hpp"
#include <opencv2/imgproc.hpp>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

cv::Mat textColumns(bool border, bool separator, bool rotated) {
    cv::Mat image(1000, 1500, CV_8U, cv::Scalar(80));
    cv::rectangle(image, {80, 80}, {1420, 940}, 235, cv::FILLED);
    for (int x : {150, 810})
        for (int y = 170; y < 850; y += 55)
            cv::putText(image, "TEXT COLUMN CONTENT", {x, y}, cv::FONT_HERSHEY_SIMPLEX, .65, 20, 2,
                        cv::LINE_AA);
    if (border)
        cv::rectangle(image, {110, 110}, {1390, 910}, 20, 2);
    if (separator)
        cv::line(image, {750, 80}, {750, 940}, 20, 6);
    if (rotated) {
        cv::Mat transformed;
        const double angle = 5. * CV_PI / 180.;
        const double cosine = std::cos(angle), sine = std::sin(angle);
        const cv::Matx23d transform(cosine, sine, (1. - cosine) * 750. - sine * 500., -sine, cosine,
                                    sine * 750. + (1. - cosine) * 500.);
        cv::warpAffine(image, transformed, transform, image.size(), cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, 80);
        image = transformed;
    }
    return image;
}

cv::Mat boundSpread(bool print_left = true, bool print_right = true, bool shallow_fold = false) {
    cv::Mat image(680, 1000, CV_8U, cv::Scalar(70));
    const std::vector<cv::Point> contour =
        shallow_fold
            ? std::vector<cv::Point>{{80, 110},  {470, 90},  {500, 100}, {530, 103}, {930, 109},
                                     {950, 610}, {510, 600}, {480, 615}, {70, 610}}
            : std::vector<cv::Point>{{80, 130},  {470, 80},  {500, 105}, {530, 92}, {930, 105},
                                     {950, 610}, {510, 600}, {480, 615}, {70, 610}};
    cv::fillPoly(image, std::vector<std::vector<cv::Point>>{contour}, 230);
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x)
            if (image.at<uchar>(y, x) == 230 && x < 500)
                image.at<uchar>(y, x) = static_cast<uchar>(230 - 60 * std::exp(-(500. - x) / 22.));
    for (int x : {145, 590}) {
        if ((x == 145 && !print_left) || (x == 590 && !print_right))
            continue;
        for (int y = 180; y < 530; y += 45)
            cv::putText(image, "SAMPLE PAGE", {x, y}, cv::FONT_HERSHEY_SIMPLEX, .5, 35, 1,
                        cv::LINE_AA);
    }
    return image;
}
cv::Mat levelLeavesWithFold() {
    cv::Mat image(680, 1000, CV_8U, cv::Scalar(70));
    cv::rectangle(image, {80, 100}, {930, 610}, 230, cv::FILLED);
    for (int y = 100; y <= 610; ++y)
        for (int x = 400; x < 600; ++x)
            image.at<uchar>(y, x) =
                static_cast<uchar>(230 - 70 * std::exp(-std::abs(500. - x) / 18.));
    for (int x : {145, 590})
        for (int y = 180; y < 530; y += 45)
            cv::putText(image, "SAMPLE PAGE", {x, y}, cv::FONT_HERSHEY_SIMPLEX, .5, 35, 1,
                        cv::LINE_AA);
    return image;
}
cv::Mat pageAlone(int table) {
    cv::Mat image(680, 1000, CV_8U, cv::Scalar(table));
    cv::rectangle(image, {80, 100}, {500, 610}, 232, cv::FILLED);
    for (int y = 180; y < 530; y += 45)
        cv::putText(image, "SAMPLE PAGE", {145, y}, cv::FONT_HERSHEY_SIMPLEX, .5, 35, 1,
                    cv::LINE_AA);
    return image;
}
cv::Mat flatSpreadWithWeakFold() {
    cv::Mat image(680, 1000, CV_8U, cv::Scalar(150));
    cv::rectangle(image, {0, 640}, {999, 679}, 30, cv::FILLED);
    cv::rectangle(image, {100, 96}, {500, 600}, 225, cv::FILLED);
    cv::rectangle(image, {500, 89}, {910, 597}, 225, cv::FILLED);
    for (int y = 97; y < 597; ++y)
        for (int x = 480; x < 500; ++x)
            image.at<uchar>(y, x) = static_cast<uchar>(225 - 18 * std::exp(-(500. - x) / 5.));
    cv::putText(image, "TITLE", {640, 220}, cv::FONT_HERSHEY_SIMPLEX, .8, 20, 2);
    return image;
}
} // namespace

int main() {
    try {
        for (const auto &settings :
             {std::array<bool, 3>{false, false, false}, std::array<bool, 3>{true, false, false},
              std::array<bool, 3>{true, true, false}, std::array<bool, 3>{true, true, true}})
            require(
                dewarper::detectBoundPageRegions(textColumns(settings[0], settings[1], settings[2]))
                    .empty(),
                "printed columns or their separator were mistaken for a bound spread");
        const auto spread = boundSpread();
        const auto regions = dewarper::detectBoundPageRegions(spread);
        require(regions.size() == 2, "observed bound spread was not detected");
        require(std::abs(regions[0].width - 500) < 15, "split did not follow the observed fold");
        require(regions[0].area() + regions[1].area() == spread.rows * spread.cols,
                "analysis regions did not retain the whole source frame");
        const auto shallow_regions =
            dewarper::detectBoundPageRegions(boundSpread(true, true, true));
        require(shallow_regions.size() == 2 && std::abs(shallow_regions[0].width - 500) < 15,
                "strong fold with a subtle physical contour was not detected");
        for (const auto &printed :
             {std::array<bool, 2>{false, true}, std::array<bool, 2>{true, false},
              std::array<bool, 2>{false, false}}) {
            const auto blank_leaf_regions =
                dewarper::detectBoundPageRegions(boundSpread(printed[0], printed[1]));
            require(blank_leaf_regions.size() == 2 &&
                        std::abs(blank_leaf_regions[0].width - 500) < 15,
                    "blank leaves prevented physical spread detection");
        }
        const auto flat = dewarper::detectBoundPageRegions(flatSpreadWithWeakFold());
        require(flat.size() == 2 && std::abs(flat[0].width - 500) < 15,
                "nearly flat blank/title spread with a weak fold was missed");
        for (int gap : {0, 45, 9}) {
            auto sheet = flatSpreadWithWeakFold();
            for (int y = 150; y < 540; y += 74)
                for (int line = 0; line < 5; ++line) {
                    const int row = y + line * 8;
                    cv::line(sheet, {140, row}, {500 - gap, row}, 20);
                    cv::line(sheet, {500 + gap, row}, {860, row}, 20);
                }
            for (double scale : {1., 2.}) {
                cv::Mat resized;
                cv::resize(sheet, resized, {}, scale, scale, cv::INTER_LINEAR);
                const auto leaves = dewarper::detectBoundPageRegions(resized);
                require(gap ? leaves.size() == 2 : leaves.empty(),
                        gap ? "aligned staves hid a real fold"
                            : "a weak fold divided continuous staves");
            }
        }
        for (bool flipped : {false, true}) {
            cv::Mat clipped = boundSpread(true, false)(cv::Rect(0, 0, 800, 680)).clone();
            if (flipped)
                cv::flip(clipped, clipped, 1);
            const auto clipped_regions = dewarper::detectBoundPageRegions(clipped);
            const int expected_middle = flipped ? 300 : 500;
            require(clipped_regions.size() == 2 &&
                        std::abs(clipped_regions[0].width - expected_middle) < 15,
                    "substantial blank facing leaf with a clipped outer edge was missed");
        }
        for (double scale : {.5, 2.}) {
            cv::Mat resized;
            cv::resize(spread, resized, {}, scale, scale, cv::INTER_LINEAR);
            const auto scaled_regions = dewarper::detectBoundPageRegions(resized);
            require(scaled_regions.size() == 2 &&
                        std::abs(scaled_regions[0].width / scale - 500.) < 15.,
                    "physical spread detection changed with input resolution");
            require(scaled_regions[0].x == 0 && scaled_regions[1].x == scaled_regions[0].width &&
                        scaled_regions[1].x + scaled_regions[1].width == resized.cols &&
                        scaled_regions[0].height == resized.rows &&
                        scaled_regions[1].height == resized.rows,
                    "scaled regions lost source pixels or overlap");
        }
        require(dewarper::detectBoundPageRegions(spread(cv::Rect(0, 0, 620, 680))).empty(),
                "one page and a facing sliver were mistaken for two complete pages");
        require(
            dewarper::detectBoundPageRegions(cv::Mat(680, 1000, CV_8U, cv::Scalar(230))).empty(),
            "blank landscape image was mistaken for a bound spread");
        const auto level = levelLeavesWithFold();
        require(dewarper::detectBoundPageRegions(level).empty(),
                "a fold without a paper-contour change was taken as a spread");
        const auto fold_regions = dewarper::splitAtFold(level);
        require(fold_regions.size() == 2 && std::abs(fold_regions[0].width - 500) < 15 &&
                    fold_regions[0].area() + fold_regions[1].area() == level.rows * level.cols,
                "the fold of two level leaves did not divide them");
        require(dewarper::splitAtFold(boundSpread()).size() == 2,
                "the fold of a bound spread did not divide it");
        require(dewarper::splitAtFold(cv::Mat(680, 1000, CV_8U, cv::Scalar(230))).empty(),
                "a blank image without a fold was divided");
        require(dewarper::facingLeafAtFold(boundSpread(true, false), 500., 1) &&
                    dewarper::facingLeafAtFold(boundSpread(false, true), 500., -1),
                "a blank leaf facing a printed one was not found beside the fold");
        require(dewarper::facingLeafAtFold(level, 500., 1),
                "a leaf level with the printed one was not found beside the fold");
        for (const int table : {90, 200})
            require(!dewarper::facingLeafAtFold(pageAlone(table), 500., 1),
                    "the table beside a page photographed alone was taken for a facing leaf");
        require(!dewarper::facingLeafAtFold(cv::Mat(680, 1000, CV_8U, cv::Scalar(230)), 500., 1),
                "paper filling the photograph was taken for a facing leaf");
        require(!dewarper::facingLeafAtFold(boundSpread(true, false), 250., 1),
                "a leaf was found beside a fold far from the middle");
        std::cout << "Bound spread, fold split, facing leaf, text-column negatives, sliver and "
                     "blank checks passed.\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
