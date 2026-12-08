#include "dewarper/document_ornaments.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
void squareOrnament(cv::Mat &image, cv::Point center, int radius) {
    for (int i : {-1, 1})
        for (int j : {-1, 1})
            cv::circle(image, center + cv::Point(i, j) * radius, radius - 5, 30, 10, cv::LINE_AA);
    const int size = radius / 3;
    const std::vector<cv::Point> diamond{center + cv::Point(0, -size), center + cv::Point(size, 0),
                                         center + cv::Point(0, size), center + cv::Point(-size, 0)};
    cv::fillConvexPoly(image, diamond, 30, cv::LINE_AA);
}
cv::Mat blankPage() { return cv::Mat(1400, 1100, CV_8U, cv::Scalar(235)); }
auto guides(const cv::Mat &image) {
    return dewarper::ornamentBoxGuides(image, cv::Mat(image.size(), CV_8U, cv::Scalar(255)), {});
}
} // namespace
int main() {
    try {
        cv::Mat page = blankPage();
        squareOrnament(page, {550, 500}, 70);
        cv::warpAffine(page, page, cv::Mat(cv::Matx23d(1., .03, -.03 * 500., 0., 1., 0.)),
                       page.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, 235);
        const auto sides = guides(page);
        require(sides.size() == 4, "a square decoration did not yield four box sides");
        const char *names[] = {"ornament_box_1_left", "ornament_box_1_top", "ornament_box_1_right",
                               "ornament_box_1_bottom"};
        for (int side = 0; side < 4; ++side) {
            const auto &line = sides[side];
            require(line.name == names[side] && line.orientation == side % 2,
                    "box sides are misnamed or misoriented");
            require(line.points.size() >= 8 && line.points.size() <= 24,
                    "a box side has too few or too many samples");
            const auto delta = line.points.back() - line.points.front();
            const double slope = line.orientation ? delta.y / delta.x : delta.x / delta.y;
            require(std::abs(slope - (line.orientation ? 0. : .03)) < .008,
                    "a box side does not follow the sheared decoration");
        }
        cv::Mat vase = blankPage();
        for (int i : {-1, 1})
            cv::circle(vase, cv::Point(550 + 70 * i, 430), 65, 30, 10, cv::LINE_AA);
        cv::rectangle(vase, cv::Point(410, 485), cv::Point(535, 630), 30, cv::FILLED);
        cv::rectangle(vase, cv::Point(565, 485), cv::Point(690, 630), 30, cv::FILLED);
        const auto upright = guides(vase);
        require(upright.size() == 2 && upright[0].name == "ornament_box_1_left" &&
                    upright[1].name == "ornament_box_1_right",
                "a decoration symmetric about one centre line confirmed the wrong sides");
        cv::Mat medallion = blankPage();
        cv::circle(medallion, {550, 500}, 135, 30, 12, cv::LINE_AA);
        cv::circle(medallion, {550, 500}, 40, 30, cv::FILLED, cv::LINE_AA);
        require(guides(medallion).empty(), "a round medallion was treated as a box");
        cv::Mat diamond = blankPage();
        const std::vector<cv::Point> corners{{550, 360}, {690, 500}, {550, 640}, {410, 500}};
        cv::polylines(diamond, corners, true, 30, 12, cv::LINE_AA);
        cv::fillConvexPoly(diamond,
                           std::vector<cv::Point>{{550, 440}, {610, 500}, {550, 560}, {490, 500}},
                           30, cv::LINE_AA);
        require(guides(diamond).empty(), "a diamond was treated as an upright box");
        cv::Mat picture = blankPage();
        cv::rectangle(picture, {410, 360}, {690, 640}, 30, 4);
        cv::circle(picture, {480, 430}, 60, 30, cv::FILLED, cv::LINE_AA);
        cv::fillConvexPoly(picture, std::vector<cv::Point>{{560, 630}, {685, 630}, {685, 520}}, 30,
                           cv::LINE_AA);
        require(guides(picture).empty(), "an asymmetric picture was treated as a decoration");
        cv::Mat text = blankPage();
        for (int row = 0; row < 12; ++row)
            for (int x = 410; x < 680; x += 16) {
                const int baseline = 380 + row * 22;
                cv::line(text, {x, baseline - 12}, {x, baseline}, 25, 2);
                cv::line(text, {x + 6, baseline - 12}, {x + 6, baseline}, 25, 2);
                cv::line(text, {x, baseline - 6}, {x + 6, baseline - 6}, 25, 2);
            }
        require(guides(text).empty(), "a square block of text was treated as a decoration");
        cv::Mat noise(1400, 1100, CV_8U);
        cv::RNG random(7815);
        random.fill(noise, cv::RNG::NORMAL, 230., 12.);
        require(guides(noise).empty(), "paper texture manufactured a decoration");
        std::cout << "Square decoration sides under shear, sides confirmed by one symmetry, and "
                     "round, diamond, asymmetric, textual and texture exclusions passed.\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
