#include "../src/content_occlusion.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>

using namespace dewarper;
using namespace dewarper::detail;
using json = nlohmann::json;

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

void materialOwnership() {
    cv::Mat image(800, 600, CV_8UC3, cv::Scalar::all(50));
    cv::Mat paper(image.size(), CV_8U, cv::Scalar(0));
    paper(cv::Rect(60, 60, 440, 680)).setTo(255);
    image.setTo(cv::Scalar::all(220), paper);
    cv::Mat content(image.size(), CV_8U, cv::Scalar(0));
    const cv::Rect finger(430, 300, 170, 200), crease(461, 369, 7, 18), printed(200, 300, 80, 10),
        artwork(170, 170, 80, 80), numeral(290, 700, 3, 5);
    const cv::Scalar material(100, 150, 210);
    image(finger).setTo(material);
    image(crease).setTo(cv::Scalar(70, 110, 140));
    image(printed).setTo(cv::Scalar::all(30));
    image(artwork).setTo(material);
    image(numeral).setTo(cv::Scalar(170, 170, 170));
    for (const auto region : {crease, printed, artwork, numeral})
        content(region).setTo(255);
    const auto original = content.clone();
    json diagnostics;
    const auto result = removeExteriorColorContent(image, content, paper, paper, diagnostics);
    require(cv::countNonZero(result(crease)) == 0,
            "colored exterior material retained a falsely classified crease");
    for (const auto region : {printed, artwork, numeral})
        require(cv::countNonZero(result(region)) == region.area(),
                "interior artwork, text or a faint small numeral was discarded");
    require(diagnostics.at("rejected_pixels") == crease.area() &&
                cv::norm(content, original, cv::NORM_INF) == 0,
            "exterior-content diagnostics or source immutability failed");

    cv::Mat complete_page(image.size(), CV_8U, cv::Scalar(255));
    const auto full =
        removeExteriorColorContent(image, content, complete_page, complete_page, diagnostics);
    require(cv::norm(full, original, cv::NORM_INF) == 0,
            "frame-filled colored content was treated as external material");

    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    require(cv::norm(removeExteriorColorContent(gray, content, paper, paper, diagnostics), original,
                     cv::NORM_INF) == 0,
            "grayscale input invented chromatic ownership evidence");
}

void crossingMarksAndInternalHoles() {
    cv::Mat image(600, 600, CV_8UC3, cv::Scalar::all(220));
    cv::Mat paper(image.size(), CV_8U, cv::Scalar(0));
    paper(cv::Rect(50, 50, 450, 500)).setTo(255);
    image(cv::Rect(450, 150, 150, 300)).setTo(cv::Scalar(100, 150, 210));
    cv::Mat content(image.size(), CV_8U, cv::Scalar(0));
    const cv::Rect rule(100, 250, 390, 2);
    content(rule).setTo(255);
    image(rule).setTo(cv::Scalar::all(40));
    json diagnostics;
    const auto result = removeExteriorColorContent(image, content, paper, paper, diagnostics);
    require(cv::countNonZero(result) == rule.area(),
            "an exterior-color overlap clipped a connected target rule");

    image.setTo(cv::Scalar::all(220));
    image(cv::Rect(170, 170, 200, 200)).setTo(cv::Scalar(100, 150, 210));
    paper(cv::Rect(220, 220, 100, 100)).setTo(0);
    content.setTo(0);
    content(cv::Rect(200, 200, 5, 8)).setTo(255);
    require(cv::countNonZero(
                removeExteriorColorContent(image, content, paper, paper, diagnostics)) == 40,
            "an internal mask hole supplied exterior ownership evidence");
}

void cancellationAndValidation() {
    cv::Mat image(100, 100, CV_8UC3, cv::Scalar::all(200));
    cv::Mat mask(image.size(), CV_8U, cv::Scalar(255));
    json diagnostics;
    PipelineCallbacks callbacks;
    callbacks.cancelled = [] { return true; };
    bool canceled = false;
    try {
        removeExteriorColorContent(image, mask, mask, mask, diagnostics, callbacks);
    } catch (const OperationCancelled &) {
        canceled = true;
    }
    require(canceled, "exterior content filtering ignored cancellation");
    bool invalid = false;
    try {
        removeExteriorColorContent(image, mask.row(0), mask, mask, diagnostics);
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    require(invalid, "exterior content filtering accepted mismatched geometry");
}
} // namespace

int main() {
    try {
        materialOwnership();
        crossingMarksAndInternalHoles();
        cancellationAndValidation();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
