#include "dewarper/document_margins.hpp"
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
void row(cv::Mat &image, int left, int right, int baseline) {
    const int glyphs = std::max(12, (right - left) / 16);
    for (int i = 0; i < glyphs; ++i) {
        const int x = cvRound(left + (right - left - 7.) * i / (glyphs - 1));
        cv::line(image, {x, baseline - 12}, {x, baseline}, 25, 2);
        cv::line(image, {x + 6, baseline - 12}, {x + 6, baseline}, 25, 2);
        cv::line(image, {x, baseline - 6}, {x + 6, baseline - 6}, 25, 2);
    }
}
void smallRow(cv::Mat &image, int left, int right, int baseline) {
    for (int x = left; x + 5 <= right; x += 8) {
        cv::line(image, {x, baseline - 6}, {x, baseline}, 25, 1);
        cv::line(image, {x + 4, baseline - 6}, {x + 4, baseline}, 25, 1);
        cv::line(image, {x, baseline - 3}, {x + 4, baseline - 3}, 25, 1);
    }
}
auto margins(const cv::Mat &image,
             std::vector<dewarper::DocumentReferenceLine> *aligned_blocks = nullptr) {
    return dewarper::textBlockMarginGuides(image, cv::Mat(image.size(), CV_8U, cv::Scalar(255)), {},
                                           aligned_blocks);
}
bool hasSide(const std::vector<dewarper::DocumentReferenceLine> &lines, const char *side) {
    return std::any_of(lines.begin(), lines.end(),
                       [&](const auto &line) { return line.name.find(side) != std::string::npos; });
}
} // namespace
int main() {
    try {
        cv::Mat gap(1400, 1100, CV_8U, cv::Scalar(240));
        for (int i = 0; i < 6; ++i) {
            row(gap, 180, 940, 200 + 24 * i);
            row(gap, 180, 940, 1060 + 24 * i);
        }
        cv::Mat sheared;
        cv::warpAffine(gap, sheared, cv::Mat(cv::Matx23d(1., .035, 0., .02, 1., 0.)), gap.size(),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, 240);
        std::vector<dewarper::DocumentReferenceLine> blocks;
        auto guides = margins(sheared, &blocks);
        require(hasSide(guides, "left") && hasSide(guides, "right"),
                "separated text blocks lost a shared printed margin");
        require(blocks.empty(), "rows of a column margin also formed short aligned blocks");
        for (const auto &guide : guides) {
            require(guide.points.size() >= 10, "gap margin has too little row support");
            require(guide.points.back().y - guide.points.front().y > 900.,
                    "margin did not span both blocks");
        }
        cv::Mat offset(1400, 1100, CV_8U, cv::Scalar(240));
        for (int i = 0; i < 6; ++i) {
            row(offset, 140, 850, 200 + 24 * i);
            row(offset, 210, 920, 1060 + 24 * i);
        }
        for (const auto &guide : margins(offset))
            require(guide.points.back().y - guide.points.front().y < 700.,
                    "different indentations manufactured a sloping margin");
        cv::Mat hanging(1400, 1100, CV_8U, cv::Scalar(240));
        for (int i = 0; i < 40; ++i) {
            const int y = 190 + i * 25;
            row(hanging, 230, 960, y);
            if (i % 3 == 0)
                cv::putText(hanging, "12", {160, y}, cv::FONT_HERSHEY_SIMPLEX, .45, 25, 1,
                            cv::LINE_AA);
        }
        guides = margins(hanging);
        require(hasSide(guides, "left") && hasSide(guides, "right"),
                "hanging notes obscured the paragraph margins");
        cv::Mat ragged(1400, 1100, CV_8U, cv::Scalar(240));
        for (int i = 0; i < 30; ++i)
            row(ragged, 180, 540 + ((i * 137) % 410), 210 + i * 30);
        guides = margins(ragged, &blocks);
        require(hasSide(guides, "left"), "ragged prose lost its aligned left edge");
        require(!hasSide(guides, "right"), "ragged right ends manufactured a margin");
        require(blocks.empty(), "ragged prose manufactured a short aligned block");
        cv::Mat imprint(1400, 1100, CV_8U, cv::Scalar(240));
        for (int i = 0; i < 4; ++i)
            row(imprint, 380, 720, 900 + 26 * i);
        row(imprint, 470, 630, 1004);
        cv::warpAffine(imprint, imprint, cv::Mat(cv::Matx23d(1., .03, -.03 * 950., 0., 1., 0.)),
                       imprint.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, 240);
        require(margins(imprint, &blocks).empty(), "a short imprint formed a column margin");
        require(blocks.size() == 2 && blocks[0].name == "aligned_block_1_left" &&
                    blocks[1].name == "aligned_block_1_right",
                "a justified imprint lost its invisible verticals");
        for (const auto &edge : blocks) {
            require(edge.orientation == 0 && edge.points.size() == 4,
                    "the shorter centred last line joined a justified edge");
            const auto delta = edge.points.back() - edge.points.front();
            require(std::abs(delta.x / delta.y - .03) < .01,
                    "a justified edge did not follow the sheared rows");
        }
        cv::Mat flush(1400, 1100, CV_8U, cv::Scalar(240));
        for (int i = 0; i < 5; ++i)
            row(flush, 380, 600 + (i * 83) % 140, 900 + 26 * i);
        margins(flush, &blocks);
        require(blocks.size() == 1 && blocks[0].name == "aligned_block_1_left" &&
                    blocks[0].points.size() == 5,
                "a flush-left block lost its edge or gained a ragged one");
        cv::Mat centred(1400, 1100, CV_8U, cv::Scalar(240));
        for (int i = 0; i < 5; ++i) {
            const int half = 90 + (i * 53) % 110;
            row(centred, 550 - half, 550 + half, 900 + 30 * i);
        }
        margins(centred, &blocks);
        require(blocks.empty(), "centred lines manufactured an invisible vertical");
        cv::Mat isolated(1400, 1100, CV_8U, cv::Scalar(240));
        for (int y : {210, 240, 1130})
            row(isolated, 180, 940, y);
        require(margins(isolated, &blocks).empty() && blocks.empty(),
                "isolated rows invented a margin across a gap");
        cv::Mat noise(1400, 1100, CV_8U);
        cv::RNG random(7815);
        random.fill(noise, cv::RNG::NORMAL, 230., 12.);
        require(margins(noise, &blocks).empty() && blocks.empty(),
                "paper texture manufactured a text margin");
        cv::Mat small(3000, 2000, CV_8U, cv::Scalar(240));
        for (int i = 0; i < 6; ++i) {
            const int left = 620 + 53 * i % 200;
            row(small, left, left + 400 + 37 * i % 150, 400 + 80 * i);
        }
        std::vector<double> small_baselines;
        for (int i = 0; i < 10; ++i) {
            small_baselines.push_back(1300 + 42 * i);
            smallRow(small, 500, 1500, 1300 + 42 * i);
        }
        const auto evidence = dewarper::fitDocument(small, false).second;
        require(evidence.reference_boundary == "text margins" && evidence.page_edges.size() == 2,
                "a block of small type lost its text margins");
        for (const auto &[side, ends] : evidence.page_edges) {
            std::vector<double> heights;
            for (const auto &end : ends)
                heights.push_back(end.y);
            std::sort(heights.begin(), heights.end());
            require(heights == small_baselines,
                    "a text margin did not take one end from each row of small type");
        }
        std::cout << "Text margins across gaps, hanging notes, ragged-side exclusions, short "
                     "justified and flush blocks and small type passed.\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
