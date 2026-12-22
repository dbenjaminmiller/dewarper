#pragma once
#include "dewarper/paper_detection.hpp"
#include <opencv2/core.hpp>
#include <vector>

namespace dewarper::detail {
struct MarkComponents {
    cv::Mat labels, statistics, centers;
    int count = 0;
};
MarkComponents markComponents(const cv::Mat &marks);
cv::Mat edgeDistance(const cv::Mat &allowed);
cv::Mat shinyMarks(const cv::Mat &gray, const cv::Mat &marks, double paper_brightness,
                   double paper_bright, int minimum_area, const MarkComponents *components);
cv::Mat edgeObjects(const cv::Mat &marks, const cv::Mat &allowed, double edge_band, int *count,
                    const MarkComponents *components, const cv::Mat *distance);
cv::Mat loneSpecks(const cv::Mat &marks, const cv::Mat &allowed, const MarkComponents *components);
bool tracesOnly(const cv::Mat &gray, const cv::Mat &marks, const cv::Mat &allowed,
                double paper_brightness, double edge_band, cv::Rect *content_mark,
                const MarkComponents *components, const cv::Mat *distance);
using Points = std::vector<cv::Point2d>;
cv::Point nearestPixel(cv::Point2d p, cv::Size size);
std::vector<cv::Point> roundedPolygon(const Points &points);
cv::Mat filledPolygonMask(cv::Size size, const std::vector<cv::Point> &polygon);
cv::Mat grayscale(const cv::Mat &image);
Points sampleContours(const cv::Mat &mask);
} // namespace dewarper::detail
