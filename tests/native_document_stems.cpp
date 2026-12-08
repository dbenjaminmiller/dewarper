#include "dewarper/document_stems.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
struct Fixture {
    cv::Mat image;
    std::vector<std::vector<cv::Point2d>> rows;
};
Fixture fixture(double shear, bool mixed = false) {
    Fixture result{cv::Mat(1000, 1100, CV_8U, cv::Scalar(240)), {}};
    for (int index = 0; index < 7; ++index) {
        const int y = 140 + index * 95;
        cv::putText(result.image, "THE PRINTED LETTERS ON THIS PAGE", {150, y},
                    cv::FONT_HERSHEY_SIMPLEX, 1., 20, 2, cv::LINE_AA);
        std::vector<cv::Point2d> row;
        for (int x = 150; x < 785; x += 10)
            row.emplace_back(x, y);
        result.rows.push_back(std::move(row));
    }
    const cv::Matx23d transform(1., shear, -shear * 500., 0., 1., 0.);
    cv::warpAffine(result.image, result.image, transform, result.image.size(), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, 240);
    for (auto &row : result.rows)
        for (auto &point : row)
            point.x += shear * (point.y - 500.);
    if (mixed) {
        cv::Mat italic(120, 1000, CV_8U, cv::Scalar(240));
        cv::putText(italic, "Supplementary italic type", {30, 65}, cv::FONT_HERSHEY_SIMPLEX, 1., 20,
                    2, cv::LINE_AA);
        cv::warpAffine(italic, italic, cv::Matx23d(1., -.28, 30., 0., 1., 0.), italic.size(),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, 240);
        italic.copyTo(result.image(cv::Rect(50, 820, 1000, 120)));
        std::vector<cv::Point2d> row;
        for (int x = 50; x < 580; x += 10)
            row.emplace_back(x, 885);
        result.rows.push_back(std::move(row));
    }
    return result;
}
} // namespace
int main() {
    try {
        for (double shear : {0., -.06, .06}) {
            for (bool mixed : {false, true}) {
                const auto page = fixture(shear, mixed);
                const auto guides = dewarper::documentStemGuides(
                    page.image, cv::Mat(page.image.size(), CV_8U, cv::Scalar(255)), page.rows);
                require(guides.size() >= 12, "coherent Roman glyph stems were missed");
                std::vector<double> slopes;
                for (const auto &guide : guides) {
                    const auto delta = guide.points.back() - guide.points.front();
                    slopes.push_back(delta.x / delta.y);
                    require(guide.orientation == 0, "stem has wrong orientation");
                }
                std::sort(slopes.begin(), slopes.end());
                require(std::abs(slopes[slopes.size() / 2] - shear) < .012,
                        "stem consensus was biased by curves or italic type");
            }
        }
        const auto italic = fixture(-.28);
        require(dewarper::documentStemGuides(
                    italic.image, cv::Mat(italic.image.size(), CV_8U, cv::Scalar(255)), italic.rows)
                    .empty(),
                "deliberately oblique type was treated as a page vertical");
        auto single_row = fixture(.06);
        single_row.rows.resize(1);
        require(dewarper::documentStemGuides(
                    single_row.image, cv::Mat(single_row.image.size(), CV_8U, cv::Scalar(255)),
                    single_row.rows)
                    .empty(),
                "one row supplied unsupported vertical constraints");
        std::cout
            << "Glyph stem consensus, shallow shear, mixed fonts and oblique exclusions passed.\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
