#pragma once
#include <cmath>

namespace dewarper::detail {
struct CropMarkEvidence {
    bool print_known = false;
    double width_analysis_px = 0.;
    double blur_sigma_analysis_px = 0.;
    double pigment_distance = 0.;
};

inline bool unresolvedPrintProfile(const CropMarkEvidence &evidence) {
    return evidence.print_known && std::isfinite(evidence.width_analysis_px) &&
           evidence.width_analysis_px > 0. && std::isfinite(evidence.blur_sigma_analysis_px) &&
           evidence.blur_sigma_analysis_px > 0. &&
           evidence.width_analysis_px <= std::fma(2.355, evidence.blur_sigma_analysis_px, .5);
}

inline bool unresolvedOriginalInk(const CropMarkEvidence &evidence) {
    return unresolvedPrintProfile(evidence) && std::isfinite(evidence.pigment_distance) &&
           evidence.pigment_distance >= 0. && evidence.pigment_distance <= 2.;
}
} // namespace dewarper::detail
