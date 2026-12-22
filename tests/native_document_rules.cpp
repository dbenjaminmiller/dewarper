#include "dewarper/document_rules.hpp"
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
double curve(double x) { return 300. + 18. * std::sin((x - 100.) * CV_PI / 1100.); }
int seedColumn(const cv::Mat &image) {
    cv::Mat smoothed;
    cv::GaussianBlur(image, smoothed, {0, 0}, .7);
    std::vector<cv::Vec4f> segments;
    cv::createLineSegmentDetector(cv::LSD_REFINE_STD)->detect(smoothed, segments);
    require(!segments.empty(), "the rule has no line segment to seed its trace");
    const auto longest = *std::max_element(segments.begin(), segments.end(), [](auto a, auto b) {
        return std::abs(a[2] - a[0]) < std::abs(b[2] - b[0]);
    });
    return cvRound((longest[0] + longest[2]) * .5);
}
} // namespace
int main() {
    try {
        cv::Mat paper(850, 1300, CV_8U, cv::Scalar(240));
        for (int x = 100; x < 1200; ++x)
            cv::line(paper, {x, cvRound(curve(x))}, {x + 1, cvRound(curve(x + 1))}, 30, 2,
                     cv::LINE_AA);
        for (bool vertical : {false, true}) {
            cv::Mat image;
            if (vertical)
                cv::transpose(paper, image);
            else
                image = paper;
            const auto original = image.clone();
            auto lines =
                dewarper::traceDocumentRules(image, cv::Mat(image.size(), CV_8U, cv::Scalar(255)));
            require(cv::norm(original, image, cv::NORM_INF) == 0.,
                    "rule analysis modified the input pixels");
            require(lines.size() == 1, "continuous bent rule was missed or duplicated");
            const auto &line = lines.front();
            require(line.orientation == (vertical ? 0 : 1), "rule axis is wrong");
            double first = 1e30, last = -1e30, largest_error = 0.;
            for (auto point : line.points) {
                if (vertical)
                    std::swap(point.x, point.y);
                first = std::min(first, point.x);
                last = std::max(last, point.x);
                largest_error = std::max(largest_error, std::abs(point.y - curve(point.x)));
            }
            require(last - first > 1000., "curved rule did not cover its real extent");
            require(largest_error < .8, "rule observations replaced real curvature by a line");
        }
        for (int extent : {3200, 4600}) {
            cv::Mat sheet(1200, extent, CV_8U, cv::Scalar(240));
            cv::Mat mask(sheet.size(), CV_8U, cv::Scalar(255));
            for (int y : {160, 980}) {
                const int width = extent / 450;
                cv::rectangle(sheet, {500, y, extent - 1000, width}, 30, cv::FILLED);
                const auto lines = dewarper::traceDocumentRules(sheet, mask);
                require(lines.size() == (y == 160 ? 0U : 2U),
                        "wide rules must have independent support across the page");
            }
        }
        cv::Mat gapped(850, 1300, CV_8U, cv::Scalar(240));
        cv::line(gapped, {100, 300}, {1200, 300}, 30, 2);
        const int seed = seedColumn(gapped);
        gapped.col(seed).setTo(240);
        require(seedColumn(gapped) == seed, "the gap no longer holds the trace's starting column");
        const auto gapped_lines =
            dewarper::traceDocumentRules(gapped, cv::Mat(gapped.size(), CV_8U, cv::Scalar(255)));
        require(gapped_lines.size() == 1 && gapped_lines.front().orientation == 1,
                "a rule with a one-pixel gap was missed or duplicated");
        const auto &gapped_points = gapped_lines.front().points;
        for (std::size_t i = 1; i < gapped_points.size(); ++i)
            require(gapped_points[i].x - gapped_points[i - 1].x <= 8.,
                    "a trace that starts in a column without ink dropped a measured column");
        cv::Mat arch(1400, 1300, CV_8U, cv::Scalar(240));
        cv::ellipse(arch, {650, 550}, {400, 350}, 0., 180., 360., 25, 2, cv::LINE_AA);
        cv::line(arch, {250, 550}, {250, 1200}, 25, 2);
        cv::line(arch, {1050, 550}, {1050, 1200}, 25, 2);
        auto arch_lines =
            dewarper::traceDocumentRules(arch, cv::Mat(arch.size(), CV_8U, cv::Scalar(255)));
        require(std::none_of(arch_lines.begin(), arch_lines.end(),
                             [](const auto &line) { return line.orientation == 1; }),
                "a decorative arch tangent was mistaken for a horizontal rule");
        cv::Mat text(850, 1300, CV_8U, cv::Scalar(240));
        for (int y = 100; y < 750; y += 40) {
            cv::putText(text, "The little birds fly above the old field", {90, y},
                        cv::FONT_HERSHEY_SIMPLEX, .65, 25, 1, cv::LINE_AA);
            for (int x = 710; x < 1180; x += 11)
                cv::circle(text, {x, y}, 1, 25, cv::FILLED);
        }
        require(dewarper::traceDocumentRules(text, cv::Mat(text.size(), CV_8U, cv::Scalar(255)))
                    .empty(),
                "text or dotted leaders were mistaken for a continuous rule");
        for (bool connected : {true, false}) {
            cv::Mat score(2400, 1600, CV_8U, cv::Scalar(235));
            for (int top : {480, 635})
                for (int line = 0; line < 5; ++line)
                    cv::line(score, {connected ? 300 : 445, top + line * 10},
                             {1400, top + line * 10}, 25, 2);
            cv::line(score, {300, 480}, {300, 675}, 25, 3);
            const auto rules =
                dewarper::traceDocumentRules(score, cv::Mat(score.size(), CV_8U, cv::Scalar(255)));
            const int joins = std::count_if(rules.begin(), rules.end(), [](const auto &line) {
                return line.orientation == 0 && std::abs(line.points.front().x - 300) < 3.;
            });
            require(joins == (connected ? 1 : 0),
                    "A short vertical must connect both bands of ruled lines");
        }
        cv::Mat noise(text.size(), CV_8U);
        cv::RNG random(7182);
        random.fill(noise, cv::RNG::NORMAL, 230., 12.);
        require(dewarper::traceDocumentRules(noise, cv::Mat(noise.size(), CV_8U, cv::Scalar(255)))
                    .empty(),
                "paper texture was mistaken for a rule");
        cv::Mat mask = cv::Mat::zeros(paper.size(), CV_8U);
        cv::rectangle(mask, {80, 80, 1150, 700}, 255, cv::FILLED);
        cv::Mat physical(mask.size(), CV_8U, cv::Scalar(240));
        cv::rectangle(physical, {80, 80, 1150, 700}, 25, 2);
        require(dewarper::traceDocumentRules(physical, mask).empty(),
                "physical paper edge entered the printed rule evidence");
        std::cout << "Measured horizontal/vertical curved rules and non-rule exclusions passed.\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
