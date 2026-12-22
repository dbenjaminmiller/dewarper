#pragma once
#include "crop_evidence.hpp"
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace dewarper::detail {
struct CropCheckRules {
    double low_peak = .5;
    double least_area = .5;
    bool background_inside = true;
    bool background_inside_tight = true;
    double band = 2.;
    double trim_most = 6.;
    bool print_cut = false;
    double extend_most = 5.;
    bool fold_capped = false;
    bool gutter = false;
    bool other_page = true;
    double cap_most = 15.;
    bool better_engine = false;
    bool better_engine_tight = false;
    double engines_agree = 1.;
    double paper_page = .85;
    double paper_not = .4;
    double engines_most = 15.;
    bool surface = true;
    double surface_alike = .85;
    double surface_unlike = .7;
};
inline bool checksBetterEngine(const CropCheckRules &rules, bool tight) {
    return rules.better_engine && (!tight || rules.better_engine_tight);
}
inline bool readsSurface(const CropCheckRules &rules) {
    return rules.better_engine && rules.surface;
}

struct CheckInputs {
    std::vector<cv::Point2d> page, classic, layer;
    std::function<std::optional<cv::Rect2d>()> classic_crop;
    cv::Mat beyond_folds;
    bool folds_bound_page = false;
    std::function<std::vector<cv::Point2d>()> marks;
    bool tight = true;
    bool clipped_cover = false;
    bool uncorrected = false;
    std::vector<cv::Rect2d> staves;
};

struct SideCorrection {
    CropSide side = CropSide::Left;
    std::string check;
    double from = 0., to = 0.;
    std::string because;
    nlohmann::json evidence = nlohmann::json::object();
};
struct CropChecks {
    std::vector<SideCorrection> corrections;
    nlohmann::json diagnostics = nlohmann::json::array();
    nlohmann::json report = nlohmann::json::object();
};
std::vector<SideCorrection> staffCropLimits(const cv::Rect2d &box, const cv::Rect2d &page,
                                            const std::vector<cv::Rect2d> &staves,
                                            std::optional<CropSide> facing, bool tight,
                                            const EvidenceView &view = {});
CropChecks checkCrop(const EvidenceView &view, const cv::Rect2d &box, const CheckInputs &inputs,
                     const std::vector<Evidence> &models, const CropCheckRules &rules = {});
struct ContentRules {
    bool fold_crossed = true;
    double cap_most = 30.;
    bool model = true;
    double model_trim_most = 30.;
    double model_extend_most = 6.;
    double dense = .02;
    bool better_engine = true;
    double engines_agree = .5;
    double faint = .55;
};
struct ContentInputs {
    std::vector<cv::Point2d> page;
    std::function<std::optional<cv::Rect2d>()> classic_box;
    cv::Mat beyond_caps;
    std::vector<cv::Rect2d> staves;
    std::vector<cv::Point2d> paper;
    std::optional<cv::Rect2d> page_bounds;
    bool scan_page = false;
    bool handwriting = false;
    std::array<double, 4> system_extension{};
};
std::optional<cv::Rect2d> projectedPrint(const EvidenceView &view, const cv::Rect2d &crop,
                                         const cv::Rect2d &sheet,
                                         const std::vector<std::array<cv::Point2d, 2>> &rows);
CropChecks checkContent(const EvidenceView &coarse, const EvidenceView &fine, const cv::Rect2d &box,
                        const ContentInputs &inputs, const std::vector<Evidence> &models,
                        const ContentRules &rules = {});
nlohmann::json checksReport(const CropChecks &checks);
} // namespace dewarper::detail
