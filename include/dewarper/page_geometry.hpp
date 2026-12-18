#pragma once
#include <functional>
#include "dewarper/types.hpp"
#include <nlohmann/json.hpp>
#include <memory>
#include <cstdint>
#include <utility>
namespace dewarper {
using FitCheckpoint = std::function<void()>;
class PageModel {
  public:
    cv::Matx33d rotation = cv::Matx33d::eye();
    cv::Vec3d translation{0., 0., 3.};
    double focal = 1.; // pixels
    cv::Point2d principal{0., 0.};
    double curvature = 0., skew = 0., pixel_scale = 1.;
    double bend_rate = 0., radial = 0., aspect = 1., camera_skew = 0.;
    double twist = 0., taper = 0., axis_tilt = 0.;
    double sampling_floor = 0.;
    double height_scale = 1.; // output height over the flat page's
    std::array<double, 4> music_bounds{0., 0., 1., 1.};
    nlohmann::json diagnostics = nlohmann::json::object();
    cv::Mat height_grid; // rows v, columns u
    cv::Mat offset_grid;
    std::optional<std::array<double, 4>> height_bounds;
    PageModel();
    PageModel(cv::Matx33d rotation, cv::Vec3d translation, double focal, cv::Point2d principal,
              double curvature, double skew, double pixel_scale, double bend_rate = 0.,
              double radial = 0., double axis_tilt = 0.);
    void rebuild();
    std::vector<cv::Point2d> forward(const std::vector<cv::Point2d> &points) const;
    std::vector<cv::Point2d> inverse(const std::vector<cv::Point2d> &points) const;
    std::pair<std::vector<cv::Point2d>, std::vector<cv::Point2d>>
    inverseWithSurface(const std::vector<cv::Point2d> &points) const;
    cv::Point2d forward(cv::Point2d point) const;
    cv::Point2d inverse(cv::Point2d point) const;
    std::vector<cv::Point2d> surfaceToImage(const std::vector<cv::Point2d> &points) const;
    std::vector<cv::Point2d> imageToSurface(const std::vector<cv::Point2d> &points) const;
    cv::Point2d surfaceToImage(cv::Point2d point) const;
    cv::Point2d imageToSurface(cv::Point2d point) const;
    double depth(double u) const;
    double slope(double u) const;
    std::array<double, 2> cross(double u) const;
    cv::Vec3d surface(double u, double v) const;
    std::array<cv::Vec3d, 3> embedding(double u, double v) const;
    double arc(double u) const;
    double unarc(double s) const;
    struct ForwardTables {
        std::vector<double> u, s;
        double left_metric = 1., right_metric = 1.;
        std::vector<double> z, dx, dy;
        int series_terms = 0;
        std::array<double, 8> coefficients{}, edges{};
        double cosh_half = 0., sinh_half = 0., k2 = 0., k3 = 0.;
    };
    ForwardTables forwardTables() const;

  private:
    cv::Vec3d position(double u, double v) const;
    cv::Point2d flattenSurface(cv::Point2d point) const;
    std::array<double, 2> profile(double u) const;
    struct Cache;
    std::shared_ptr<const Cache> cache_;
};
PageModel flatPage(const PageModel &model);
PageModel fitPage(const std::vector<StaffTrace> &staves, cv::Size image_size,
                  std::optional<bool> crinkled = std::nullopt,
                  std::optional<cv::Point2d> camera_center = std::nullopt,
                  std::optional<double> focal_prior = std::nullopt,
                  const FitCheckpoint &checkpoint = {}, double bend_rate_limit = 12.,
                  bool detailed = false, std::optional<double> lens = std::nullopt);
PageModel fitRelief(const PageModel &base, const std::vector<cv::Point2d> &points,
                    const std::vector<int> &line_ids, const std::vector<int> &axes,
                    cv::Size image_size, const std::vector<double> &target_coordinates = {},
                    const std::vector<uint8_t> &validation_mask = {}, bool force = false,
                    const FitCheckpoint &checkpoint = {}, bool detailed = false);
PageModel refinePageWithRules(const PageModel &model, const std::vector<StaffTrace> &staves,
                              const std::vector<std::vector<cv::Point2d>> &rules,
                              cv::Size image_size, std::optional<bool> crinkled = std::nullopt,
                              const FitCheckpoint &checkpoint = {},
                              const std::vector<std::vector<cv::Point2d>> &text_rows = {},
                              bool detailed = false);
PageModel refinePageWithTextRows(const PageModel &model, const std::vector<StaffTrace> &staves,
                                 const std::vector<std::vector<cv::Point2d>> &rows,
                                 cv::Size image_size, std::optional<bool> crinkled = std::nullopt,
                                 const FitCheckpoint &checkpoint = {}, bool detailed = false);
} // namespace dewarper
