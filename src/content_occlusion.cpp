#include "content_occlusion.hpp"
#include "pipeline_internal.hpp"
#include "statistics.hpp"
#include "fit_math.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace dewarper::detail {
namespace {
cv::Mat exteriorMaterial(const cv::Mat &image, const cv::Mat &content, const cv::Mat &page,
                         const cv::Mat &physical_page, json &diagnostics,
                         const PipelineCallbacks &callbacks) {
    const double scale = std::min(1., 1000. / std::max(image.cols, image.rows));
    const cv::Size size(std::max(1, cvRound(image.cols * scale)),
                        std::max(1, cvRound(image.rows * scale)));
    cv::Mat color, small_page, small_physical, ink;
    cv::resize(image, color, size, 0, 0, cv::INTER_AREA);
    color.convertTo(color, CV_32FC3);
    cv::resize(page, small_page, size, 0, 0, cv::INTER_AREA);
    cv::resize(physical_page, small_physical, size, 0, 0, cv::INTER_AREA);
    cv::resize(content, ink, size, 0, 0, cv::INTER_AREA);
    ink = ink != 0;
    const int short_side = std::min(size.width, size.height);
    cv::GaussianBlur(color, color, {}, std::max(1., short_side / 400.));
    const int ink_radius = std::max(1, cvRound(4 * scale));
    cv::dilate(ink, ink,
               cv::getStructuringElement(cv::MORPH_RECT, {2 * ink_radius + 1, 2 * ink_radius + 1}));
    cv::Mat unmarked = (small_page == 255) & ~ink;
    cv::Mat chroma(size, CV_32FC2);
    std::vector<double> green, red;
    for (int y = 0; y < size.height; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < size.width; ++x) {
            const auto rgb = color.at<cv::Vec3f>(y, x);
            const float total = std::max(1.f, rgb[0] + rgb[1] + rgb[2]);
            const cv::Vec2f value(rgb[1] / total, rgb[2] / total);
            chroma.at<cv::Vec2f>(y, x) = value;
            if (unmarked.at<uchar>(y, x)) {
                green.push_back(value[0]);
                red.push_back(value[1]);
            }
        }
    }
    if (green.empty())
        return {};
    const cv::Point2d reference(upperMedianOrZero(std::move(green)),
                                upperMedianOrZero(std::move(red)));
    cv::Mat difference(size, CV_32F);
    std::vector<double> scatter;
    for (int y = 0; y < size.height; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < size.width; ++x) {
            const auto value = chroma.at<cv::Vec2f>(y, x);
            const double distance =
                1000 * fit_math::hypot(value[0] - reference.x, value[1] - reference.y);
            difference.at<float>(y, x) = static_cast<float>(distance);
            if (unmarked.at<uchar>(y, x))
                scatter.push_back(distance);
        }
    }
    const double threshold = std::max(25., 6 * upperMedianOrZero(std::move(scatter)));
    cv::Mat material = difference > threshold;
    const int radius = std::max(1, cvRound(short_side / 300.));
    cv::morphologyEx(material, material, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, {2 * radius + 1, 2 * radius + 1}));
    cv::Mat outside;
    cv::copyMakeBorder(small_physical == 0, outside, 1, 1, 1, 1, cv::BORDER_CONSTANT, 255);
    cv::floodFill(outside, {0, 0}, 128, nullptr, 0, 0, 4);
    outside = outside(cv::Rect(1, 1, size.width, size.height)) == 128;
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(material, labels, stats, centers, 8);
    std::vector<int> exterior(count), interior(count);
    for (int y = 0; y < size.height; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < size.width; ++x)
            if (const int label = labels.at<int>(y, x)) {
                exterior[label] += outside.at<uchar>(y, x) != 0;
                interior[label] += small_page.at<uchar>(y, x) != 0;
            }
    }
    std::vector<uchar> selected(count, 0);
    int regions = 0;
    for (int label = 1; label < count; ++label)
        if (interior[label] && exterior[label] >= .25 * stats.at<int>(label, cv::CC_STAT_AREA)) {
            selected[label] = 255;
            ++regions;
        }
    diagnostics["material_regions"] = regions;
    diagnostics["chroma_threshold"] = threshold;
    diagnostics["working_size"] = {size.width, size.height};
    if (!regions)
        return {};
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
            material.at<uchar>(y, x) = selected[labels.at<int>(y, x)];
    cv::Mat full;
    cv::resize(material, full, image.size(), 0, 0, cv::INTER_NEAREST);
    return full;
}
} // namespace

cv::Mat removeExteriorColorContent(const cv::Mat &image, const cv::Mat &content,
                                   const cv::Mat &page, const cv::Mat &physical_page,
                                   json &diagnostics, const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    if (content.type() != CV_8UC1 || page.type() != CV_8UC1 || physical_page.type() != CV_8UC1 ||
        content.size() != image.size() || page.size() != image.size() ||
        physical_page.size() != image.size() ||
        (image.type() != CV_8UC1 && image.type() != CV_8UC3))
        throw std::invalid_argument("exterior color evidence requires matching analysis images");
    diagnostics = {{"method", "broad colored material continuing outside the measured sheet"},
                   {"rejected_components", 0},
                   {"rejected_pixels", 0}};
    if (image.channels() != 3 || !cv::countNonZero(content) || !cv::countNonZero(physical_page))
        return content;
    const auto material =
        exteriorMaterial(image, content, page, physical_page, diagnostics, callbacks);
    if (material.empty())
        return content;
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(content, labels, stats, centers, 8);
    std::vector<int> overlap(count);
    for (int y = 0; y < content.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < content.cols; ++x)
            if (material.at<uchar>(y, x))
                ++overlap[labels.at<int>(y, x)];
    }
    std::vector<uchar> keep(count, 255);
    keep[0] = 0;
    int rejected = 0, pixels = 0;
    for (int label = 1; label < count; ++label) {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (overlap[label] >= .8 * area) {
            keep[label] = 0;
            ++rejected;
            pixels += area;
        }
    }
    diagnostics["rejected_components"] = rejected;
    diagnostics["rejected_pixels"] = pixels;
    if (!rejected)
        return content;
    cv::Mat result(content.size(), CV_8U);
    for (int y = 0; y < content.rows; ++y) {
        if (y % 64 == 0)
            checkCancelled(callbacks);
        for (int x = 0; x < content.cols; ++x)
            result.at<uchar>(y, x) = keep[labels.at<int>(y, x)];
    }
    return result;
}
} // namespace dewarper::detail
