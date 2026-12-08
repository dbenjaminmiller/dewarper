#pragma once
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <cstddef>
#include <vector>

namespace dewarper {
inline constexpr std::size_t kMaximumPageFolds = 8;
inline constexpr std::size_t kMaximumFoldPoints = 4096;
struct PageFold {
    std::vector<cv::Point2d> points;
    std::vector<std::size_t> editable_points;
    bool vertical = true;
    double support = 0.;
    nlohmann::json diagnostics = nlohmann::json::object();
    double offset(cv::Point2d point) const;
};

struct PageBoundary {
    std::vector<cv::Point2d> points;
    std::vector<std::size_t> editable_points;
    bool operator==(const PageBoundary &other) const {
        return points == other.points && editable_points == other.editable_points;
    }
    bool operator!=(const PageBoundary &other) const { return !(*this == other); }
};

std::vector<PageFold> findPageFolds(const cv::Mat &bgr);

PageFold meetingBetweenPrint(const cv::Mat &gray, double column);

struct BoundingFold {
    PageFold fold;
    int page_side = 0;
    nlohmann::json diagnostics = nlohmann::json::object();
};
std::vector<BoundingFold> foldsBoundingPrint(const std::vector<PageFold> &folds,
                                             const std::vector<cv::Point> &print, double clearance,
                                             nlohmann::json *diagnostics = nullptr);
std::vector<cv::Point> beyondFold(const BoundingFold &bound, cv::Size size, double scale = 1.);
} // namespace dewarper
