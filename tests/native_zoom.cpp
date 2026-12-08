#include "../src/gui/zoom.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>

using namespace dewarper::gui;
namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
bool near(double a, double b) { return std::abs(a - b) < 1e-9 * (1. + std::abs(b)); }
} // namespace

int main() {
    try {
        const DisplayScale windows_200{2., 1.}, windows_150{1.5, 1.}, retina{1., 2.},
            standard{1., 1.};
        for (const auto &[name, display, device_per_dip] :
             {std::tuple{"Windows at 200%", windows_200, 2.},
              std::tuple{"Windows at 150%", windows_150, 1.5},
              std::tuple{"a 2x Mac or GTK display", retina, 2.},
              std::tuple{"a display at 100%", standard, 1.}}) {
            const std::string where = std::string(" on ") + name;
            require(near(devicePixels(1., display), device_per_dip),
                    "at 100% an output pixel does not take a DIP" + where);
            require(near(windowPixels(1., display) * display.device, device_per_dip),
                    "window and display pixels disagree" + where);
            require(near(zoomForWindowPixels(windowPixels(.37, display), display), .37),
                    "a zoom does not survive window pixels" + where);
            require(near(windowPixels(fittingZoom(6000, 9000, 1200, 900, display), display),
                         900. / 9000.),
                    "the fitting zoom does not fit the window" + where);
            require(near(fittingZoom(10, 10, 1000, 1000, display), kMaximumZoom),
                    "a small output is fitted beyond 800%" + where);
            require(near(detailDensity(1., display), 1.),
                    "detail at 100% is not the output's own pixels" + where);
            require(near(detailDensity(.25, display), std::min(1., .25 * device_per_dip)),
                    "detail at 25% is not the display's density" + where);
        }
        for (const double zoom : {.05, .5, 1., 3.})
            require(near(devicePixels(zoom, windows_200), devicePixels(zoom, retina)) &&
                        near(detailDensity(zoom, windows_200), detailDensity(zoom, retina)),
                    "Windows at 200% and a Retina display disagree at " + std::to_string(zoom));

        for (double start : {.037, .15, .6, .9}) {
            double zoom = start;
            while (zoom < 1.)
                zoom = steppedZoom(zoom, true);
            require(zoom == 1., "Zoom In passes 100% from " + std::to_string(start));
        }
        for (double start : {7.5, 2.2, 1.1}) {
            double zoom = start;
            while (zoom > 1.)
                zoom = steppedZoom(zoom, false);
            require(zoom == 1., "Zoom Out passes 100% from " + std::to_string(start));
        }
        require(near(steppedZoom(1., true), kZoomStep) && near(steppedZoom(1., false), .8),
                "Zoom In and Zoom Out do not step on from 100%");

        for (const double fit : {.02, .0625, .1, .37, 1., 3., 7.5}) {
            require(zoomSliderPosition(fit, fit) == kZoomSliderFit &&
                        zoomAtSliderPosition(kZoomSliderFit, fit) == fit,
                    "the slider centre does not select the exact fitting zoom");
            require(zoomSliderPosition(kMinimumZoom, fit) == 0 &&
                        zoomSliderPosition(kMaximumZoom, fit) == kZoomSliderPositions &&
                        near(zoomAtSliderPosition(0, fit), kMinimumZoom) &&
                        near(zoomAtSliderPosition(kZoomSliderPositions, fit), kMaximumZoom),
                    "centering Fit changed the normal zoom limits");
            require(zoomSliderPosition(.001, fit) == 0 &&
                        zoomSliderPosition(100., fit) == kZoomSliderPositions &&
                        near(zoomAtSliderPosition(-20, fit), kMinimumZoom) &&
                        near(zoomAtSliderPosition(kZoomSliderPositions + 20, fit), kMaximumZoom),
                    "slider input outside its range was not clamped");
            double previous = 0.;
            for (int position = 0; position <= kZoomSliderPositions; ++position) {
                const double zoom = zoomAtSliderPosition(position, fit);
                require(std::isfinite(zoom) && zoom > previous,
                        "the slider is not continuously increasing through Fit");
                require(zoomSliderPosition(zoom, fit) == position,
                        "slider position " + std::to_string(position) +
                            " does not survive its zoom at Fit=" + std::to_string(fit));
                previous = zoom;
            }
            const double lower_step = zoomAtSliderPosition(1, fit) / zoomAtSliderPosition(0, fit);
            const double upper_step = zoomAtSliderPosition(kZoomSliderFit + 1, fit) / fit;
            require(near(lower_step, fit / zoomAtSliderPosition(kZoomSliderFit - 1, fit)) &&
                        near(upper_step,
                             kMaximumZoom / zoomAtSliderPosition(kZoomSliderPositions - 1, fit)),
                    "equal slider steps do not have equal zoom ratios within each half");
        }
        const DisplayScale display;
        const double fit_before = fittingZoom(6000, 9000, 1200, 900, display);
        const double fit_after = fittingZoom(6000, 9000, 2400, 1800, display);
        require(zoomSliderPosition(fit_before, fit_before) == kZoomSliderFit &&
                    zoomSliderPosition(fit_after, fit_after) == kZoomSliderFit &&
                    zoomAtSliderPosition(kZoomSliderFit, fit_after) == fit_after &&
                    zoomSliderPosition(fit_before, fit_after) < kZoomSliderFit,
                "the Fit preset does not follow a resized viewport");

        for (const double fit : {1e-8, .001, kMinimumZoom, kMaximumZoom}) {
            double previous = 0.;
            for (int position = 0; position <= kZoomSliderPositions; ++position) {
                const double zoom = zoomAtSliderPosition(position, fit);
                require(std::isfinite(zoom) && zoom >= previous && zoom > 0.,
                        "a range-edge fitting zoom makes the slider invalid or decreasing");
                const bool collapsed = (fit <= kMinimumZoom && position <= kZoomSliderFit) ||
                                       (fit == kMaximumZoom && position >= kZoomSliderFit);
                if (collapsed)
                    require(zoom == fit && zoomSliderPosition(zoom, fit) == kZoomSliderFit,
                            "a collapsed half does not resolve to the exact Fit preset");
                else
                    require(zoomSliderPosition(zoom, fit) == position,
                            "the remaining slider half loses its position at a range edge");
                previous = zoom;
            }
        }
        std::cout << "preview zoom: ok\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "preview zoom: " << error.what() << '\n';
        return 1;
    }
}
