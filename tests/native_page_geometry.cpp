#include "../src/fit_math.hpp"
#include "../src/geometry_math.hpp"
#include "../src/page_visibility.hpp"
#include "dewarper/page_geometry.hpp"
#include "dewarper/staff_detection.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
bool finite(cv::Point2d point) { return std::isfinite(point.x) && std::isfinite(point.y); }

const cv::Size photograph(1500, 2000);

void checkArcTable() {
    for (const double bend : {0., -.001, .099, -.1, .35}) {
        PageModel model(cv::Matx33d::eye(), {0., 0., 2.}, 2300., {760., 1010.}, .3, -.2, 1300.,
                        bend);
        const auto table = model.forwardTables();
        const auto &u = table.u;
        const auto center = std::find(u.begin(), u.end(), 0.);
        require(center != u.end(), "arc table omitted the origin");
        std::vector<double> distance(u.size());
        double last = fit_math::hypot(1., model.slope(u.front()));
        require(table.left_metric == last, "left edge slope changed");
        for (size_t i = 1; i < u.size(); ++i) {
            const double metric = fit_math::hypot(1., model.slope(u[i]));
            distance[i] = std::fma((last + metric) * .5, u[i] - u[i - 1], distance[i - 1]);
            last = metric;
        }
        require(table.right_metric == last, "right edge slope changed");
        const double origin = distance[center - u.begin()];
        for (size_t i = 0; i < u.size(); ++i)
            require(table.s[i] == distance[i] - origin,
                    "arc table disagrees with the surface slope");
    }
}

PageModel roughPage(std::uint32_t seed, double roughness, bool offsets) {
    PageModel model(geometry_math::rotationFromVector({.08, -.05, .02}), {.02, -.01, 2.2}, 2300.,
                    {760., 1010.}, .3, .2, 1300., .2);
    model.music_bounds = {-.5, -.7, .5, .7};
    model.height_bounds = std::array<double, 4>{-.55, -.75, .55, .75};
    model.height_grid = cv::Mat(6, 8, CV_64F);
    if (offsets)
        model.offset_grid = cv::Mat(6, 8, CV_64FC2);
    std::uint32_t state = seed;
    const auto next = [&state] {
        state = state * 1664525u + 1013904223u;
        return (state >> 8) / double(1 << 24) * 2. - 1.;
    };
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 8; ++x) {
            model.height_grid.at<double>(y, x) = roughness * next();
            const double dx = next(), dy = next();
            if (offsets)
                model.offset_grid.at<cv::Vec2d>(y, x) = {roughness * .5 * dx, roughness * .5 * dy};
        }
    model.rebuild();
    return model;
}

void checkRoughInversion() {
    for (const auto &[seed, offsets] : {std::make_pair(7u, true), std::make_pair(13u, false)}) {
        const auto model = roughPage(seed, .04, offsets);
        for (int y = 0; y < 40; ++y)
            for (int x = 0; x < 36; ++x) {
                const cv::Point2d pixel((photograph.width - 1.) * x / 35.,
                                        (photograph.height - 1.) * y / 39.);
                const auto surface = model.imageToSurface(pixel);
                require(finite(surface), "a rough relief left pixel (" + std::to_string(pixel.x) +
                                             ", " + std::to_string(pixel.y) + ") uninverted");
                const auto back = model.surfaceToImage(surface);
                require(finite(back) && cv::norm(back - pixel) < .05,
                        "a rough relief inverted a pixel to a point elsewhere");
            }
    }
}

void checkUnprojectedNotVisible() {
    const cv::Size size(100, 100);
    PageModel near(cv::Matx33d::eye(), {0., 0., 1e-6}, 1e-4, {50., 50.}, 0., 0., 1.);
    require(finite(near.inverse(cv::Point2d(10., 10.))) &&
                !finite(near.forward(near.inverse(cv::Point2d(10., 10.)))),
            "the camera-plane sheet no longer has the shape this check needs");
    require(!detail::visible(near, size), "a sheet that projects back to NaN counted as visible");
    PageModel seen(cv::Matx33d::eye(), {0., 0., 1.}, 100., {50., 50.}, 0., 0., 1.);
    require(detail::visible(seen, size), "a sheet seen face on did not count as visible");
}

void checkInsufficientGeometry() {
    std::vector<StaffTrace> staves(3);
    for (int row = 0; row < 3; ++row) {
        for (int i = 0; i < 24; ++i) {
            const double y = 200. + 190. * row;
            staves[row].x.push_back(240. + 20. * i);
            staves[row].y.push_back({y, y + 9., y + 18., y + 27., y + 36.});
        }
    }
    try {
        fitPage(staves, photograph);
    } catch (const NoMusicDetected &error) {
        require(error.detected_count == 3, "lost the number of candidate staves");
        return;
    }
    throw std::runtime_error("unsupported fragments produced a music surface");
}

void checkBoundsNoted() {
    for (const double tilt : {.3, .1}) {
        const PageModel truth(geometry_math::rotationFromVector({.06, -.04, .02}), {0., 0., 2.},
                              2300., {750., 1000.}, .3, .15, 1300., .3, 0., tilt);
        std::vector<StaffTrace> staves;
        for (int g = 0; g < 6; ++g) {
            StaffTrace staff;
            const double centre = -.6 + 1.2 * g / 5.;
            for (int c = 0; c <= 30; ++c) {
                std::array<double, 5> lines;
                double x = 0.;
                for (int line = 0; line < 5; ++line) {
                    const auto point =
                        truth.forward(cv::Point2d(-.5 + c / 30., centre + (line - 2) * .012));
                    lines[line] = point.y;
                    x += point.x / 5;
                }
                staff.x.push_back(x);
                staff.y.push_back(lines);
            }
            staff.left = truth.forward(cv::Point2d(-.5, centre));
            staff.right = truth.forward(cv::Point2d(.5, centre));
            staff.confidence = 1.;
            staves.push_back(staff);
        }
        const auto fit = fitPage(staves, photograph, false);
        const auto &noted = fit.diagnostics.at("parameters_at_bounds");
        require(noted.is_object(), "the fit's diagnostics do not note parameters at their bounds");
        if (tilt > .15)
            require(std::abs(fit.axis_tilt - .15) <= 1e-9 &&
                        noted.value("axis_tilt", "") == "upper",
                    "an axis tilt fitted on its bound was not noted");
        else
            require(!noted.contains("axis_tilt"), "an axis tilt within its bounds was noted");
    }
}

void checkShortAndIndentedSystems() {
    const PageModel truth(geometry_math::rotationFromVector({.06, -.04, .02}), {0., 0., 2.}, 2300.,
                          {750., 1000.}, .3, .15, 1300., .3, 0., 0.);
    struct System {
        double first, last;
        std::array<double, 4> centres;
    };
    const std::array<std::pair<const char *, std::array<System, 2>>, 2> pages{
        {{"a short last system",
          {{{-.5, .5, {-.6, -.5, -.4, -.3}}, {-.5, -.2, {0., .15, .3, .45}}}}},
         {"an indented first system",
          {{{-.2, .5, {-.6, -.45, -.3, -.15}}, {-.5, .5, {.15, .25, .35, .45}}}}}}};
    for (const auto &[label, systems] : pages) {
        std::vector<StaffTrace> staves;
        for (const auto &system : systems)
            for (const double centre : system.centres) {
                StaffTrace staff;
                for (int c = 0; c <= 30; ++c) {
                    const double u = system.first + (system.last - system.first) * c / 30.;
                    std::array<double, 5> lines;
                    double x = 0.;
                    for (int line = 0; line < 5; ++line) {
                        const auto point =
                            truth.forward(cv::Point2d(u, centre + (line - 2) * .012));
                        lines[line] = point.y;
                        x += point.x / 5;
                    }
                    staff.x.push_back(x);
                    staff.y.push_back(lines);
                }
                staff.left = truth.forward(cv::Point2d(system.first, centre));
                staff.right = truth.forward(cv::Point2d(system.last, centre));
                staff.confidence = 1.;
                staves.push_back(staff);
            }
        const auto fit = fitPage(staves, photograph, false);
        const std::string page = label;
        for (std::size_t g = 0; g < staves.size(); ++g) {
            const auto &system = systems[g / 4];
            const double left = fit.inverse(*staves[g].left).x,
                         right = fit.inverse(*staves[g].right).x;
            require(std::abs(left - system.first) < .02 && std::abs(right - system.last) < .02,
                    "with " + page + ", staff " + std::to_string(g) + " flattens to " +
                        std::to_string(left) + ".." + std::to_string(right) + " instead of " +
                        std::to_string(system.first) + ".." + std::to_string(system.last));
        }
        const double middle = (fit.music_bounds[1] + fit.music_bounds[3]) / 2,
                     width = cv::norm(fit.forward(cv::Point2d(.5, middle)) -
                                      fit.forward(cv::Point2d(-.5, middle)));
        require(std::abs(fit.pixel_scale / width - 1.) < .1,
                "with " + page + ", the model's unit (" + std::to_string(fit.pixel_scale) +
                    " pixels) is not the width between its sides (" + std::to_string(width) + ")");
    }
}

void checkSlightRelief() {
    const auto truth = roughPage(7, .004, false);
    std::vector<StaffTrace> staves;
    for (int g = 0; g < 10; ++g) {
        StaffTrace staff;
        const double centre = -.6 + 1.2 * g / 9.;
        for (int c = 0; c <= 40; ++c) {
            std::array<double, 5> lines;
            double x = 0.;
            for (int line = 0; line < 5; ++line) {
                const auto point =
                    truth.forward(cv::Point2d(-.45 + .9 * c / 40., centre + (line - 2) * .012));
                lines[line] = point.y;
                x += point.x / 5;
            }
            staff.x.push_back(x);
            staff.y.push_back(lines);
        }
        staff.left = truth.forward(cv::Point2d(-.45, centre));
        staff.right = truth.forward(cv::Point2d(.45, centre));
        staff.confidence = 1.;
        staves.push_back(staff);
    }
    const auto fit = fitPage(staves, photograph);
    const auto &relief = fit.diagnostics.at("crinkle_selection");
    require(relief.value("selected", false),
            "a slight relief that the staves show was left out of the fit (held-out spread " +
                std::to_string(relief.value("base_validation_rms_px", 0.)) + " pixels)");
}

void checkCurlAtStaffEnds() {
    PageModel truth(geometry_math::rotationFromVector({.05, -.03, .01}), {.01, -.01, 1.}, 1050.,
                    {755., 1005.}, .2, .1, 1050., .2);
    truth.music_bounds = {-.45, -.7, .45, .7};
    truth.height_bounds = std::array<double, 4>{-.45, -.75, .55, .75};
    truth.height_grid = cv::Mat(4, 41, CV_64F);
    truth.offset_grid = cv::Mat(4, 41, CV_64FC2);
    const double depth = .006, reach = .04;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 41; ++x) {
            const double fall = std::exp(-x * .025 / reach), deep = depth * y / 3.;
            truth.height_grid.at<double>(y, x) = deep * fall;
            truth.offset_grid.at<cv::Vec2d>(y, x) = {deep * deep / (4 * reach) * fall * fall, 0.};
        }
    truth.rebuild();
    std::vector<StaffTrace> staves;
    for (int g = 0; g < 12; ++g) {
        StaffTrace staff;
        const double centre = -.66 + 1.32 * g / 11.;
        for (int c = 0; c <= 90; ++c) {
            std::array<double, 5> lines;
            double x = 0.;
            for (int line = 0; line < 5; ++line) {
                const auto point =
                    truth.forward(cv::Point2d(-.45 + .01 * c, centre + (line - 2) * .012));
                lines[line] = point.y;
                x += point.x / 5;
            }
            staff.x.push_back(x);
            staff.y.push_back(lines);
        }
        staff.left = truth.forward(cv::Point2d(-.45, centre));
        staff.right = truth.forward(cv::Point2d(.45, centre));
        staff.confidence = 1.;
        staves.push_back(staff);
    }
    const auto bent = [&](const PageModel &fit) {
        double worst = 0.;
        for (const auto &staff : staves)
            for (int line = 0; line < 5; ++line) {
                std::vector<double> level;
                for (std::size_t c = 30; c <= 60; ++c)
                    level.push_back(fit.inverse(cv::Point2d(staff.x[c], staff.y[c][line])).y);
                std::nth_element(level.begin(), level.begin() + 15, level.end());
                worst = std::max(
                    worst,
                    std::abs(fit.inverse(cv::Point2d(staff.x[0], staff.y[0][line])).y - level[15]) *
                        fit.pixel_scale);
            }
        return worst;
    };
    const double coarse = bent(fitPage(staves, photograph)),
                 detailed = bent(fitPage(staves, photograph, std::nullopt, std::nullopt,
                                         std::nullopt, {}, 12., true));
    require(coarse > 1.5 && detailed < .8,
            "staves curling over their last twentieth end " + std::to_string(coarse) +
                " px off their lines, and " + std::to_string(detailed) +
                " px with the detailed relief");
}
} // namespace

int main() {
    try {
        checkArcTable();
        checkRoughInversion();
        checkUnprojectedNotVisible();
        checkInsufficientGeometry();
        checkBoundsNoted();
        checkShortAndIndentedSystems();
        checkSlightRelief();
        checkCurlAtStaffEnds();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "page geometry: " << error.what() << '\n';
        return 1;
    }
}
