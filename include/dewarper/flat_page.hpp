#pragma once
#include "dewarper/document_detection.hpp"
#include "dewarper/page_geometry.hpp"
#include "dewarper/types.hpp"
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

namespace dewarper {
struct FlatPageEvidence {
    std::vector<StaffTrace> staves;
    std::vector<NonMusicLine> lines;
    std::vector<std::vector<cv::Point2d>> marks; // outlines of round dots
};
struct Flatness {
    enum class Verdict { Unknown, Flat, Doubtful, Curved };
    double bend = 0., bend_error = 0.; // sagitta over length
    Verdict verdict = Verdict::Unknown;
};
const char *flatnessName(Flatness::Verdict verdict);
std::vector<std::vector<cv::Point2d>> detectRoundMarks(const cv::Mat &gray, double spacing);
PageModel fitFlatPage(const PageModel &start, const FlatPageEvidence &evidence, cv::Size image_size,
                      std::optional<double> focal_prior = std::nullopt, bool rotation_only = false);
Flatness measureFlatness(const PageModel &model, const FlatPageEvidence &evidence);
Flatness pageFlatness(const PageModel &model);
} // namespace dewarper
