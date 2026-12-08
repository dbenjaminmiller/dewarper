#include "../src/geometry_math.hpp"
#include "dewarper/page_geometry.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace dewarper;
namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
bool finite(cv::Point2d point) { return std::isfinite(point.x) && std::isfinite(point.y); }

const cv::Size frame(1500, 2000);

PageModel model(double radial) {
    return PageModel(geometry_math::rotationFromVector(cv::Vec3d(.06, -.04, .02)),
                     cv::Vec3d(0., 0., 2.), 2300., cv::Point2d(760., 1010.), .25, .15, 1300., .3,
                     radial);
}

std::vector<double> samples(int size, int step) {
    std::vector<double> values{-1.};
    for (int value = 0; value < size; value += step)
        values.push_back(value);
    values.push_back(size - 1.);
    values.push_back(size);
    return values;
}
double worstRoundTrip(const PageModel &page) {
    double worst = 0.;
    for (const double y : samples(frame.height, 21))
        for (const double x : samples(frame.width, 17)) {
            const cv::Point2d pixel(x, y);
            const auto flat = page.inverse(pixel);
            require(finite(flat), "a pixel of the frame has no flat point");
            worst = std::max(worst, cv::norm(page.forward(flat) - pixel));
        }
    return worst;
}

void checkRoundTrips() {
    for (const double radial : {-.30, -.32, -.35, .5, .02, -.04}) {
        const double worst = worstRoundTrip(model(radial));
        std::cout << "radial " << radial << ": worst round trip " << worst << " px\n";
        require(worst < 1e-5, "the frame does not round-trip at radial " + std::to_string(radial));
    }
}

void checkFold() {
    const auto page = model(-.5);
    for (const cv::Point2d corner :
         {cv::Point2d(-1, -1), cv::Point2d(frame.width, -1), cv::Point2d(frame.width, frame.height),
          cv::Point2d(-1, frame.height)})
        require(!finite(page.inverse(corner)), "a pixel past the distortion's fold was inverted");
    const cv::Point2d middle(760., 1010.);
    const auto flat = page.inverse(middle);
    require(finite(flat) && cv::norm(page.forward(flat) - middle) < 1e-6,
            "the middle of a strongly distorted frame did not invert");
}

void checkFit() {
    auto truth = model(-.32);
    truth.principal = {750., 1000.};
    truth.rebuild();
    std::vector<StaffTrace> staves;
    for (int index = 0; index < 10; ++index) {
        StaffTrace staff;
        const double centre = -.6 + 1.2 * index / 9.;
        for (int column = 0; column <= 60; ++column) {
            const double x = -.5 + column / 60.;
            std::array<double, 5> rows;
            double mean_x = 0.;
            for (int line = 0; line < 5; ++line) {
                const auto point = truth.forward(cv::Point2d(x, centre + (line - 2) * .012));
                require(finite(point) && point.x >= 0 && point.y >= 0 &&
                            point.x <= frame.width - 1 && point.y <= frame.height - 1,
                        "a synthetic staff left the frame");
                rows[line] = point.y;
                mean_x += point.x / 5;
            }
            staff.x.push_back(mean_x);
            staff.y.push_back(rows);
        }
        staff.left = truth.forward(cv::Point2d(-.5, centre));
        staff.right = truth.forward(cv::Point2d(.5, centre));
        staff.confidence = 1.;
        staves.push_back(std::move(staff));
    }
    const auto fit = fitPage(staves, frame, false);
    const auto &diagnostics = fit.diagnostics;
    const double residual = diagnostics.value("line_residual_median_px", 1e9);
    std::cout << "fitted radial " << fit.radial << ", line residual median " << residual << " px\n";
    require(!diagnostics.value("planar_visibility_recovery", true),
            "a strongly distorted page was flattened to a plane");
    require(fit.radial < -.25 && fit.curvature > .1,
            "the fit lost the lens distortion or the page's curvature");
    require(residual < .2, "the strongly distorted page's staves were not straightened");
}
} // namespace

int main() {
    try {
        checkRoundTrips();
        checkFold();
        checkFit();
        std::cout << "lens distortion: strong barrel round trips, its fold and its fit passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "lens distortion check: " << error.what() << '\n';
        return 1;
    }
}
