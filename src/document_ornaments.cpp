#include "dewarper/document_ornaments.hpp"
#include "connected_components.hpp"
#include "document_analysis.hpp"
#include "gpu_analysis.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace dewarper {
namespace {
using Points = std::vector<cv::Point2d>;
constexpr std::array<const char *, 4> side_names{"left", "top", "right", "bottom"};
struct Support {
    cv::Point2d a, b;
    double length() const { return cv::norm(b - a); }
};
std::optional<Support> supportingEdge(const std::vector<cv::Point> &hull, cv::Point2d center,
                                      int side) {
    const bool vertical = side % 2 == 0;
    std::optional<Support> best;
    for (std::size_t i = 0; i < hull.size(); ++i) {
        const cv::Point2d a = hull[i], b = hull[(i + 1) % hull.size()];
        const auto delta = b - a, offset = (a + b) * .5 - center;
        const double along = std::abs(vertical ? delta.y : delta.x);
        const double across = std::abs(vertical ? delta.x : delta.y);
        if (across > along * std::tan(12. * CV_PI / 180.) ||
            ((vertical ? offset.x : offset.y) < 0.) != (side < 2))
            continue;
        if (!best || cv::norm(delta) > best->length())
            best = Support{a, b};
    }
    return best;
}
cv::Point2d sideDirection(const Support &support, bool vertical) {
    auto direction = (support.b - support.a) / support.length();
    if ((vertical ? direction.y : direction.x) < 0.)
        direction = -direction;
    return direction;
}
double mirrorSymmetry(const cv::Mat &patch, cv::Point2d center, cv::Point2d axis,
                      cv::Point2d across) {
    const cv::Point2d normal(-axis.y, axis.x);
    const double k = 2. / normal.dot(across);
    const cv::Matx23d reflection(1. - k * across.x * normal.x, -k * across.x * normal.y,
                                 k * across.x * normal.dot(center), -k * across.y * normal.x,
                                 1. - k * across.y * normal.y, k * across.y * normal.dot(center));
    cv::Mat mirrored;
    cv::warpAffine(patch, mirrored, reflection, patch.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   0);
    const double norm = std::sqrt(patch.dot(patch) * mirrored.dot(mirrored));
    return norm > 0. ? patch.dot(mirrored) / norm : 0.;
}
} // namespace

std::vector<DocumentReferenceLine>
ornamentBoxGuides(const cv::Mat &gray, const cv::Mat &page_mask,
                  const std::vector<std::vector<cv::Point2d>> &text_baselines,
                  const cv::Mat &printed_ink) {
    const int shorter = std::min(gray.rows, gray.cols);
    cv::Mat ink = printed_ink.empty() ? detail::printedBorderInk(gray) : printed_ink.clone();
    cv::Mat interior;
    const int margin = std::max(3, cvRound(shorter * .02)) | 1;
    detail::erode(page_mask, interior, cv::Mat::ones(margin, margin, CV_8U));
    ink.setTo(0, interior == 0);
    const int reach = std::max(2, cvRound(shorter * .003));
    cv::Mat joined, labels, statistics, centers;
    detail::dilate(ink, joined,
                   cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * reach + 1, 2 * reach + 1}));
    const int count = detail::connectedComponentsWithStats(joined, labels, statistics, centers);
    std::vector<DocumentReferenceLine> result;
    int number = 0;
    for (int cluster = 1; cluster < count; ++cluster) {
        const cv::Rect box = detail::componentBox(statistics, cluster);
        const double width = box.width - 2. * reach, height = box.height - 2. * reach;
        if (std::min(width, height) < std::max(30., shorter * .04) ||
            std::max(width, height) > gray.cols * .6 ||
            std::max(width, height) > std::min(width, height) * 4.)
            continue;
        const bool holds_text =
            std::any_of(text_baselines.begin(), text_baselines.end(), [&](const auto &row) {
                return std::any_of(row.begin(), row.end(), [&](cv::Point2d point) {
                    return box.contains(cv::Point(cvRound(point.x), cvRound(point.y)));
                });
            });
        if (holds_text)
            continue;
        cv::Mat own = labels(box) == cluster;
        own &= ink(box);
        const int ink_area = cv::countNonZero(own);
        cv::Mat mark_labels, marks, mark_centers;
        const int mark_count =
            cv::connectedComponentsWithStats(own, mark_labels, marks, mark_centers, 8, CV_32S);
        int large = 0;
        for (int mark = 1; mark < mark_count; ++mark)
            if (std::max(marks.at<int>(mark, cv::CC_STAT_WIDTH),
                         marks.at<int>(mark, cv::CC_STAT_HEIGHT)) >= std::min(width, height) * .2)
                large += marks.at<int>(mark, cv::CC_STAT_AREA);
        if (large < ink_area * .6)
            continue;
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(own, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
        std::vector<cv::Point> outline, hull;
        for (const auto &contour : contours)
            outline.insert(outline.end(), contour.begin(), contour.end());
        cv::convexHull(outline, hull);
        const double hull_area = cv::contourArea(hull);
        if (ink_area < hull_area * .15)
            continue;
        const auto moments = cv::moments(hull);
        const cv::Point2d center(moments.m10 / moments.m00, moments.m01 / moments.m00);
        std::array<Support, 4> sides;
        bool supported = true;
        for (int side = 0; side < 4 && supported; ++side) {
            const auto support = supportingEdge(hull, center, side);
            supported = support && support->length() >= (side % 2 ? width : height) * .25 &&
                        support->length() >= std::max(gray.rows, gray.cols) * .02;
            if (supported)
                sides[side] = *support;
        }
        if (!supported)
            continue;
        std::vector<cv::Point2f> corners;
        for (int side = 0; side < 4; ++side)
            corners.push_back(detail::lineIntersection(sides[side], sides[(side + 1) % 4]));
        if (!cv::isContourConvex(corners) || hull_area < std::abs(cv::contourArea(corners)) * .8)
            continue;
        auto vertical = sideDirection(sides[0], true) + sideDirection(sides[2], true);
        auto horizontal = sideDirection(sides[1], false) + sideDirection(sides[3], false);
        vertical /= cv::norm(vertical);
        horizontal /= cv::norm(horizontal);
        cv::Point2d middle(0., 0.);
        for (const auto &corner : corners)
            middle += cv::Point2d(corner) * .25;
        cv::Mat patch;
        own.convertTo(patch, CV_32F, 1. / 255.);
        cv::GaussianBlur(patch, patch, {0, 0}, std::max(1., std::min(width, height) * .006));
        const bool symmetric_sides = mirrorSymmetry(patch, middle, vertical, horizontal) >= .8;
        const bool symmetric_ends = mirrorSymmetry(patch, middle, horizontal, vertical) >= .8;
        if (!symmetric_sides && !symmetric_ends)
            continue;
        ++number;
        for (int side = 0; side < 4; ++side) {
            if (!(side % 2 ? symmetric_ends : symmetric_sides))
                continue;
            const auto direction = sideDirection(sides[side], side % 2 == 0);
            const cv::Point2d normal(-direction.y, direction.x);
            Points points;
            for (const auto &point : outline)
                if (std::abs(normal.dot(cv::Point2d(point) - sides[side].a)) <= 1.)
                    points.emplace_back(point.x + box.x, point.y + box.y);
            std::sort(points.begin(), points.end(),
                      [&](auto a, auto b) { return direction.dot(a) < direction.dot(b); });
            result.push_back({"ornament_box_" + std::to_string(number) + "_" + side_names[side],
                              side % 2, detail::evenlySampled(points, 24)});
        }
    }
    return result;
}
} // namespace dewarper
