#pragma once
#include "dewarper/layer_separation.hpp"
#include "dewarper/page_geometry.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <algorithm>
#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace dewarper::detail {
using json = nlohmann::json;

struct Surface {
    double scale = 1.; // working pixels per analysis pixel
    cv::Mat luminance;
    cv::Mat red, green;
    cv::Mat texture;
    cv::Mat marks;
    cv::Mat all_marks;
    cv::Mat raw;
};

struct FlatRect {
    double x0, y0, x1, y1;
    double width() const { return x1 - x0; }
    double height() const { return y1 - y0; }
};

struct SideEdge {
    int side = 0; // 0 left, 1 right, 2 top, 3 bottom
    double step = 0.;
    std::vector<double> along, across;
    double at(double a) const {
        if (a <= along.front())
            return across.front();
        if (a >= along.back())
            return across.back();
        const auto next = std::upper_bound(along.begin(), along.end(), a) - along.begin();
        const double t = (a - along[next - 1]) / (along[next] - along[next - 1]);
        return across[next - 1] + (across[next] - across[next - 1]) * t;
    }
    bool inside(cv::Point2d flat) const {
        const double a = side < 2 ? flat.y : flat.x, c = side < 2 ? flat.x : flat.y;
        const double edge = at(a);
        return side == 0 || side == 2 ? c > edge : c < edge;
    }
    void endAt(double from, double to) {
        const double first = at(from), last = at(to);
        for (std::size_t i = 0; i < along.size(); ++i)
            across[i] = along[i] < from ? first : along[i] > to ? last : across[i];
    }
};
constexpr std::array<const char *, 4> kSideNames{"left", "right", "top", "bottom"};

struct FineSurface {
    cv::Mat luminance, red, green, marks;
    cv::Mat content, core_print;
    cv::Mat ink, glyphs, paper;
};

cv::Mat printLikeMarks(const cv::Mat &marks);
SideEdge findSide(int side, const FlatRect &core, const PageModel &model, const Surface &surface,
                  const cv::Mat &blocked, const cv::Mat &other_paper, const cv::Mat &discount,
                  json &diagnostics, std::optional<std::pair<double, double>> span = std::nullopt);
FineSurface fineSurface(const cv::Mat &bgr, const cv::Mat &gray, const cv::Mat &marks);
SideEdge refineSide(const SideEdge &coarse, const FlatRect &observed, const PageModel &model,
                    const FineSurface &fine, const cv::Mat &blocked, bool faces_page,
                    json &diagnostics);
std::pair<std::optional<SideEdge>, LeafEdge>
leafSide(const SideEdge &found, const FlatRect &observed, const FlatRect &grown,
         const PageModel &model, const std::vector<StaffTrace> &staves, const FineSurface &fine,
         const cv::Mat &blocked, bool slip, json &record);
std::array<cv::Point2d, 4> pageCorners(const std::vector<SideEdge> &sides);
std::vector<cv::Point> pageOutline(const std::vector<SideEdge> &sides, const PageModel &model);
std::vector<cv::Point> regionOutline(const cv::Mat &region);
bool includePrintedFrame(const PageResult &fit, cv::Mat &mask, const cv::Mat &blocked = {});
std::vector<cv::Point> workingOutline(const FlatRect &rect, const PageModel &model, double scale);
} // namespace dewarper::detail
