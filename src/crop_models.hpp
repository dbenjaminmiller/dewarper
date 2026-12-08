#pragma once
#include <opencv2/core.hpp>
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dewarper::detail::models {
struct Availability {
    bool available = false;
    std::string because;
    bool wanted = true;
};
Availability docAlignerAvailability();
Availability samAvailability();
Availability textAvailability();
void prepareModels(bool text, const std::function<bool()> &stopping);

// TL, TR, BR, BL
struct PageCorners {
    std::array<std::optional<cv::Point2d>, 4> corners;
    std::array<double, 4> peaks{};
    std::array<double, 4> areas{};
    std::array<int, 4> blobs{};
    double seconds = 0.;
    bool complete() const;
};
PageCorners cornersFromHeatmaps(const std::vector<cv::Mat> &heatmaps, cv::Size size,
                                double threshold = .3);
std::optional<PageCorners> pageCorners(const cv::Mat &bgr);

struct SamImage {
    cv::Size size;
    std::vector<cv::Mat> features;
    double seconds = 0.;
};
struct SamPrompt {
    std::vector<cv::Point2f> points;
    std::vector<int> labels;
    std::optional<cv::Rect2f> box;
};
struct SamMasks {
    std::vector<cv::Mat> logits;
    std::vector<float> scores;
    double seconds = 0.;
};
std::shared_ptr<const SamImage> samEncode(const cv::Mat &bgr);
std::optional<SamMasks> samDecode(const SamImage &image, const SamPrompt &prompt);
cv::Mat samMask(const cv::Mat &logits, cv::Size size);

struct TextLine {
    std::vector<cv::Point2f> polygon;
    float score = 0.f;
};
std::vector<TextLine> textLinesFromProbability(const cv::Mat &probability, cv::Size size);
struct TextLines {
    std::vector<TextLine> lines;
    cv::Mat probability;
    cv::Size input;
    double seconds = 0.;
};
std::optional<TextLines> textLines(const cv::Mat &bgr, int long_side);
} // namespace dewarper::detail::models
