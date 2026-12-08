#pragma once
#include "dewarper/messages.hpp"
#include "dewarper/page_geometry.hpp"
#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>
#include <stdexcept>
namespace dewarper {
struct PaperAreaNotFound : Error {
    explicit PaperAreaNotFound(const std::string &reason) : Error(Message::verbatim(reason)) {}
    explicit PaperAreaNotFound(Message reason) : Error(std::move(reason)) {}
};
struct PaperOutline {
    std::vector<cv::Point2d> boundary;
    double confidence = 0.;
    double uncertainty_px = 2.;
    nlohmann::json diagnostics = nlohmann::json::object();
    std::vector<cv::Point2d> content_boundary;
    cv::Mat observed_mask;
};
struct PrintedContent {
    std::vector<cv::Point2d> boundary;
    std::vector<cv::Point2d> notation_boundary;
    std::vector<cv::Point2d> print_boundary;
    nlohmann::json diagnostics;
};
PrintedContent detectPrintedContent(const cv::Mat &image, const PaperOutline &paper,
                                    bool blank_page_hint = false);

cv::Mat longRules(const cv::Mat &ink, int length);
cv::Mat shinyMarks(const cv::Mat &gray, const cv::Mat &marks, double paper_brightness,
                   double paper_bright, int minimum_area);
cv::Mat warmOcclusions(const cv::Mat &bgr, const cv::Mat &allowed, const cv::Mat &distance,
                       const cv::Rect &paper_bounds, int *count = nullptr);
cv::Mat edgeObjects(const cv::Mat &marks, const cv::Mat &allowed, double edge_band,
                    int *count = nullptr);
bool tracesOnly(const cv::Mat &gray, const cv::Mat &marks, const cv::Mat &allowed,
                double paper_brightness, double edge_band, cv::Rect *content_mark = nullptr);

PaperOutline detectPhysicalPage(const cv::Mat &image, const PageModel &target,
                                const std::vector<PageModel> &other_pages = {},
                                const FitCheckpoint &checkpoint = {});
PaperOutline detectPhysicalPage(const cv::Mat &image);
} // namespace dewarper
