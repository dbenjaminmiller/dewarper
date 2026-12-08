#pragma once

#include <algorithm>
#include <cmath>

namespace dewarper::gui {
constexpr double kMinimumZoom = 1. / 64, kMaximumZoom = 8.;

struct DisplayScale {
    double dip = 1.;    // window pixels per DIP
    double device = 1.; // display pixels per window pixel
};

inline double windowPixels(double zoom, const DisplayScale &display) { return zoom * display.dip; }
inline double devicePixels(double zoom, const DisplayScale &display) {
    return zoom * display.dip * display.device;
}
inline double zoomForWindowPixels(double window_pixels, const DisplayScale &display) {
    return window_pixels / display.dip;
}

inline double fittingZoom(double width, double height, double available_width,
                          double available_height, const DisplayScale &display) {
    return std::min({kMaximumZoom, available_width / width / display.dip,
                     available_height / height / display.dip});
}

inline double detailDensity(double zoom, const DisplayScale &display) {
    return std::min(1., devicePixels(zoom, display));
}

constexpr double kZoomStep = 1.25;

inline double steppedZoom(double zoom, bool in) {
    const double next = in ? zoom * kZoomStep : zoom / kZoomStep;
    return (in ? zoom < .999 && next > 1.001 : zoom > 1.001 && next < .999) ? 1. : next;
}

constexpr int kZoomSliderPositions = 900;
constexpr int kZoomSliderFit = kZoomSliderPositions / 2;

inline int zoomSliderPosition(double zoom, double fit) {
    const double minimum = std::min(kMinimumZoom, fit);
    zoom = std::clamp(zoom, minimum, kMaximumZoom);
    if (zoom == fit)
        return kZoomSliderFit;
    const double fraction = zoom < fit ? std::log(zoom / minimum) / std::log(fit / minimum)
                                       : 1. + std::log(zoom / fit) / std::log(kMaximumZoom / fit);
    return std::clamp(static_cast<int>(std::lround(kZoomSliderFit * fraction)), 0,
                      kZoomSliderPositions);
}

inline double zoomAtSliderPosition(int position, double fit) {
    position = std::clamp(position, 0, kZoomSliderPositions);
    if (position == kZoomSliderFit)
        return fit;
    const double minimum = std::min(kMinimumZoom, fit);
    return position < kZoomSliderFit
               ? minimum * std::pow(fit / minimum, double(position) / kZoomSliderFit)
               : fit * std::pow(kMaximumZoom / fit,
                                double(position - kZoomSliderFit) / kZoomSliderFit);
}
} // namespace dewarper::gui
