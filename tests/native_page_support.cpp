#include "../src/page_support.hpp"
#include "../src/fold_material.hpp"
#include "../src/pipeline_internal.hpp"
#include "dewarper/layer_separation.hpp"

namespace dewarper {
using json = nlohmann::json;
cv::Mat contiguousPageExtension(const cv::Mat &page, const cv::Mat &measured,
                                const cv::Mat &outward, double span, json &diagnostics,
                                const FitCheckpoint &checkpoint, const cv::Mat &blocked = {}) {
    cv::Mat core;
    cv::erode(page, core, cv::Mat::ones(21, 21, CV_8U));
    return detail::measuredPageExtension(page, measured, outward, core, blocked, span, diagnostics,
                                         checkpoint);
}
} // namespace dewarper
#include <iostream>

int main() {
    const auto require = [](bool condition, const char *message) {
        if (!condition)
            throw std::runtime_error(message);
    };
    cv::Mat attached_band(200, 160, CV_8U, cv::Scalar(0));
    attached_band.colRange(0, 20).setTo(255);
    cv::Mat content_band = attached_band.clone();
    cv::putText(content_band, "SONGS", {55, 25}, cv::FONT_HERSHEY_SIMPLEX, .45, 255, 1);
    cv::putText(content_band, "BOOSEY", {55, 190}, cv::FONT_HERSHEY_SIMPLEX, .45, 255, 1);
    const auto endpoints = [](const cv::Mat &band) {
        std::vector<int> result(band.rows, -1);
        for (int row = 0; row < band.rows; ++row)
            for (int column = band.cols - 1; column >= 0; --column)
                if (band.at<unsigned char>(row, column)) {
                    result[row] = column;
                    break;
                }
        return result;
    };
    std::vector<int> band_rows;
    for (int row = 0; row < content_band.rows; ++row)
        band_rows.push_back(row);
    const auto attached_end = endpoints(attached_band), content_end = endpoints(content_band);
    require(
        dewarper::detail::sideCandidatePreservesContent(45., 0., 99.5, band_rows, attached_end) &&
            !dewarper::detail::sideCandidatePreservesContent(45., 0., 99.5, band_rows, content_end),
        "A final music edge cut detached heading/imprint measured beyond the staff core");
    require(dewarper::detail::sideCandidatePreservesContent(145., 0., 99.5, band_rows, content_end),
            "A farther measured edge preserving all detached content was rejected");
    for (const double edge : {45., 60., 75.})
        require(dewarper::detail::sideCandidatePreservesContent(edge, 0., 99.5, band_rows,
                                                                attached_end),
                "The content veto disabled a genuine nearer stacked-leaf edge");
    require(
        !dewarper::detail::sideCandidatePreservesContent(120., -.3, 99.5, band_rows, content_end),
        "A tilted final edge clipped end-row content");

    using dewarper::detail::weakLayerBoundary;
    require(weakLayerBoundary(1.25, .8, true, .004, .6, 90, 100),
            "A supported stroke across unchanged paper was mistaken for a material edge");
    require(!weakLayerBoundary(1.25, .8, true, .2, .6, 90, 100),
            "A real luminance step was weakened by line support");
    require(!weakLayerBoundary(1.25, .8, true, .004, 20., 90, 100),
            "A real chromatic material boundary was weakened");
    require(!weakLayerBoundary(1.25, .8, false, .004, .6, 90, 100),
            "An explicitly selected nearer sheet edge was overridden");
    require(!weakLayerBoundary(1.25, .8, true, .004, .6, 20, 100) &&
                !weakLayerBoundary(1.25, .8, true, .004, .6, 0, 0) &&
                !weakLayerBoundary(1.25, .8, true, std::nan(""), .6, 90, 100) &&
                !weakLayerBoundary(1.25, .8, true, .004, std::nan(""), 90, 100),
            "Missing or invalid strip measurements were treated as unchanged material");
    require(!weakLayerBoundary(2.5, .8, true, .004, .6, 90, 100),
            "A strongly measured layer side was weakened");
    dewarper::json side = {
        {"observations", 90}, {"inlier_fraction", .9}, {"scatter_analysis_px", 1.}};
    dewarper::json physical = {{"boundary_refinement", {{"left", side}}}};
    require(dewarper::detail::hasMeasuredPaperSide(physical, "left", {200, 240}),
            "Valid physical side measurements were rejected");
    for (auto malformed : {dewarper::json(), dewarper::json("wrong"), dewarper::json::array()}) {
        physical["boundary_refinement"]["left"] = malformed;
        require(!dewarper::detail::hasMeasuredPaperSide(physical, "left", {200, 240}),
                "Malformed side diagnostics were accepted");
        physical["boundary_refinement"] = malformed;
        require(!dewarper::detail::hasMeasuredPaperSide(physical, "left", {200, 240}),
                "Malformed boundary diagnostics were accepted");
        physical = {{"boundary_refinement", {{"left", side}}}};
    }
    for (const char *key : {"observations", "inlier_fraction", "scatter_analysis_px"}) {
        physical["boundary_refinement"]["left"][key] = "wrong";
        require(!dewarper::detail::hasMeasuredPaperSide(physical, "left", {200, 240}),
                "Nonnumeric physical side measurements were accepted");
        physical["boundary_refinement"]["left"] = side;
    }
    dewarper::PageFold material_fold;
    material_fold.points = {{104, 0}, {104, 239}};
    material_fold.support = .95;
    material_fold.diagnostics = {{"first_end", .95}, {"last_end", .95}, {"in_margins", .95}};
    {
        dewarper::PageFold ridge;
        ridge.points = {{600., 40.}, {600., 559.}};
        ridge.support = .72;
        ridge.diagnostics = {{"first_end", .4}, {"last_end", .8}, {"in_margins", .6}};
        cv::Mat ruled(600, 800, CV_8U, cv::Scalar(220));
        for (int y = 90; y < 520; y += 55)
            for (int line = 0; line < 5; ++line)
                cv::line(ruled, {120, y + 6 * line}, {600, y + 6 * line}, 40, 1);
        cv::line(ruled, {600, 70}, {600, 540}, 35, 1);
        dewarper::json profile;
        require(dewarper::detail::narrowDarkRidgeOnPaper(ruled, ridge, profile),
                "A hairline end barline across similar paper was not recognized");
        auto decorated = cv::Mat(600, 800, CV_8U, cv::Scalar(220));
        cv::rectangle(decorated, {100, 70}, {600, 540}, 35, 1);
        require(dewarper::detail::narrowDarkRidgeOnPaper(decorated, ridge, profile),
                "A decorative frame was mistaken for a material step");
        cv::Mat adjacent_rule(600, 800, CV_8U, cv::Scalar(220));
        adjacent_rule.col(603).setTo(25);
        require(!dewarper::detail::narrowDarkRidgeOnPaper(adjacent_rule, ridge, profile),
                "A nearby ink rule was attributed to the candidate fold itself");
        cv::Mat changing_light = ruled.clone();
        for (int y = 0; y < changing_light.rows; ++y)
            for (int x = 0; x < changing_light.cols; ++x)
                changing_light.at<unsigned char>(y, x) = cv::saturate_cast<unsigned char>(
                    changing_light.at<unsigned char>(y, x) * (.65 + .3 * y / 600.));
        require(dewarper::detail::narrowDarkRidgeOnPaper(changing_light, ridge, profile),
                "Smooth illumination hid an otherwise identical printed ridge");
        cv::Mat sheet_edge(600, 800, CV_8U, cv::Scalar(220));
        sheet_edge.colRange(600, 800).setTo(145);
        require(!dewarper::detail::narrowDarkRidgeOnPaper(sheet_edge, ridge, profile),
                "A true sheet brightness step was identified as a thin ink rule");
        cv::Mat dark_art(600, 800, CV_8U, cv::Scalar(220));
        dark_art(cv::Rect(400, 40, 201, 520)).setTo(35);
        require(!dewarper::detail::narrowDarkRidgeOnPaper(dark_art, ridge, profile),
                "A broad dark artwork edge supplied a narrow-ridge verdict");
        cv::Mat gutter(600, 800, CV_8U);
        for (int y = 0; y < gutter.rows; ++y)
            for (int x = 0; x < gutter.cols; ++x)
                gutter.at<unsigned char>(y, x) = cv::saturate_cast<unsigned char>(
                    220. - 75. * std::exp(-std::abs(x - 600.) / 12.));
        require(!dewarper::detail::narrowDarkRidgeOnPaper(gutter, ridge, profile),
                "A broad similar-stock gutter shadow was rejected as an ink rule");

        dewarper::Document page;
        page.gray = ruled;
        page.pages.push_back(dewarper::detail::unwarpedFit(ruled.size()));
        const std::vector<cv::Point> inside{{120, 90}, {570, 90}, {570, 540}, {120, 540}};
        require(!dewarper::foldsBoundingPrint({ridge}, inside, 10.).empty() &&
                    dewarper::boundingFolds(page, 0, {ridge}, inside, 10.).empty(),
                "Hull clearance alone allowed an ink barline to exclude continuous paper");
        auto strong_gutter = ridge;
        strong_gutter.support = .95;
        strong_gutter.diagnostics = {{"first_end", .95}, {"last_end", .95}, {"in_margins", .95}};
        require(dewarper::boundingFolds(page, 0, {strong_gutter}, inside, 10.).size() == 1,
                "The ink-profile check overrode independently strong fold observations");
        page.gray = gutter;
        require(dewarper::boundingFolds(page, 0, {ridge}, inside, 10.).size() == 1,
                "A non-ink-shaped weak shadow lost its existing automatic ownership");
        page.gray = sheet_edge.clone();
        page.gray.col(600).setTo(20);
        require(dewarper::boundingFolds(page, 0, {ridge}, inside, 10.).size() == 1,
                "A genuine sheet step with a crisp dark edge was rejected");
        auto adjacent_to_material = ridge;
        adjacent_to_material.points = {{603., 40.}, {603., 559.}};
        int corroborated_ink_profiles = 0;
        for (const int outside_level : {145, 160, 175, 190, 250}) {
            page.gray = cv::Mat(600, 800, CV_8U, cv::Scalar(220));
            page.gray.colRange(600, 800).setTo(outside_level);
            page.gray.col(603).setTo(20);
            dewarper::json step_profile;
            const bool nearby_ink =
                dewarper::detail::narrowDarkRidgeOnPaper(page.gray, adjacent_to_material, profile);
            const bool nearby_material = dewarper::detail::sustainedFoldMaterialStep(
                page.gray, adjacent_to_material, step_profile);
            const auto nearby_bounds =
                dewarper::boundingFolds(page, 0, {adjacent_to_material}, inside, 10.);
            if (!nearby_material || nearby_bounds.size() != 1)
                std::cerr << "Nearby-ink material level=" << outside_level << " ink=" << nearby_ink
                          << " material=" << nearby_material << " bounds=" << nearby_bounds.size()
                          << '\n'
                          << profile.dump(2) << '\n'
                          << step_profile.dump(2) << '\n';
            require(nearby_material && nearby_bounds.size() == 1,
                    "Material evidence was lost beside an ink-shaped contrast endpoint");
            corroborated_ink_profiles += nearby_ink;
        }
        require(corroborated_ink_profiles > 0,
                "Nearby-ink controls never exercised material precedence over an ink profile");
        page.gray = ruled;
        page.pages[0].folds = std::vector<dewarper::BoundingFold>{{ridge, -1, {{"user", true}}}};
        require(dewarper::boundingFolds(page, 0, {}, inside, 10.).size() == 1,
                "Automatic ridge classification changed an explicit manual fold");
        bool stopped = false;
        try {
            dewarper::detail::narrowDarkRidgeOnPaper(
                ruled, ridge, profile, [] { throw std::runtime_error("cancel ridge scan"); });
        } catch (const std::runtime_error &error) {
            stopped = std::string(error.what()) == "cancel ridge scan";
        }
        require(stopped, "Ridge-profile sampling swallowed cancellation");
        auto malformed = ridge;
        malformed.points[0].x = std::nan("");
        require(!dewarper::detail::narrowDarkRidgeOnPaper(ruled, malformed, profile),
                "A nonfinite ridge path was sampled");
        malformed.points = {{600., 100.}, {600., 100.}};
        require(!dewarper::detail::narrowDarkRidgeOnPaper(ruled, malformed, profile),
                "A zero-span ridge acquired material evidence");
    }
    cv::Mat material(240, 200, CV_8U, cv::Scalar(220));
    material.colRange(104, 200).setTo(155);
    dewarper::json material_evidence;
    require(dewarper::detail::sustainedFoldMaterialStep(material, material_fold, material_evidence),
            "Differently lit facing paper did not corroborate a sustained observed fold");
    auto repeated_endpoint = material_fold;
    repeated_endpoint.points.push_back(repeated_endpoint.points.back());
    require(
        dewarper::detail::sustainedFoldMaterialStep(material, repeated_endpoint, material_evidence),
        "A duplicate final detector sample disabled valid material corroboration");
    repeated_endpoint.points.back().x += 1.;
    require(!dewarper::detail::sustainedFoldMaterialStep(material, repeated_endpoint,
                                                         material_evidence),
            "Two different fold columns at the same row were accepted");
    cv::Mat barline(240, 200, CV_8U, cv::Scalar(220));
    barline.colRange(103, 106).setTo(30);
    require(!dewarper::detail::sustainedFoldMaterialStep(barline, material_fold, material_evidence),
            "A printed barline on unchanged paper became independent material evidence");
    cv::Mat ramp(240, 200, CV_8U), crease(240, 200, CV_8U);
    for (int y = 0; y < ramp.rows; ++y)
        for (int x = 0; x < ramp.cols; ++x) {
            ramp.at<unsigned char>(y, x) = 80 + x / 2;
            crease.at<unsigned char>(y, x) =
                cv::saturate_cast<unsigned char>(220. - 90. * std::exp(-std::abs(x - 104.) / 8.));
        }
    require(
        !dewarper::detail::sustainedFoldMaterialStep(ramp, material_fold, material_evidence) &&
            !dewarper::detail::sustainedFoldMaterialStep(crease, material_fold, material_evidence),
        "A continuous illumination gradient or internal crease became a sheet boundary");
    cv::Mat isolated(240, 200, CV_8U, cv::Scalar(220));
    isolated(cv::Rect(104, 90, 96, 40)).setTo(155);
    require(
        !dewarper::detail::sustainedFoldMaterialStep(isolated, material_fold, material_evidence),
        "A short dark mark provided sustained material support");
    cv::Mat conflicting = material.clone();
    for (int y = 0; y < conflicting.rows; ++y)
        if ((y / 30) % 2)
            conflicting.row(y).colRange(104, 200).setTo(250);
    require(
        !dewarper::detail::sustainedFoldMaterialStep(conflicting, material_fold, material_evidence),
        "Contradictory material transitions formed one consistent seam");
    dewarper::Document folded;
    folded.analysis_scale = 1.;
    folded.gray = material;
    cv::cvtColor(material, folded.image.bgr, cv::COLOR_GRAY2BGR);
    folded.analysis_bgr = folded.image.bgr;
    folded.pages.push_back(dewarper::detail::unwarpedFit(material.size()));
    const std::vector<cv::Point> touching_ink{{20, 20}, {100, 20}, {100, 220}, {20, 220}};
    require(dewarper::foldsBoundingPrint({material_fold}, touching_ink, 10.).empty() &&
                dewarper::boundingFolds(folded, 0, {material_fold}, touching_ink, 10.).size() == 1,
            "Measured material did not resolve sub-clearance contact at a real fold");
    folded.gray = barline;
    require(dewarper::boundingFolds(folded, 0, {material_fold}, touching_ink, 10.).empty(),
            "A near-staff printed barline acquired page ownership");
    folded.gray = material;
    const std::vector<cv::Point> interior_ink{{20, 20}, {180, 20}, {180, 220}, {20, 220}};
    require(dewarper::boundingFolds(folded, 0, {material_fold}, interior_ink, 10.).empty(),
            "Material corroboration cut a fold through the target's interior");
    auto weak_fold = material_fold;
    weak_fold.diagnostics["last_end"] = .4;
    require(dewarper::boundingFolds(folded, 0, {weak_fold}, touching_ink, 10.).empty(),
            "Weak observed fold geometry was promoted by material evidence alone");
    bool material_canceled = false;
    try {
        dewarper::detail::sustainedFoldMaterialStep(material, material_fold, material_evidence, [] {
            throw std::runtime_error("cancel material scan");
        });
    } catch (const std::runtime_error &error) {
        material_canceled = std::string(error.what()) == "cancel material scan";
    }
    require(material_canceled, "Material-fold cancellation was swallowed");
    dewarper::PageModel left_model(cv::Matx33d::eye(), {0., 0., 1.}, 1., {0., 0.}, 0., 0., 1.);
    left_model.music_bounds = {20, 20, 80, 180};
    auto right_model = left_model;
    right_model.music_bounds = {120, 40, 180, 200};
    const std::vector<cv::Point> left_ink{{20, 20}, {80, 20}, {80, 180}, {20, 180}},
        right_ink{{120, 40}, {180, 40}, {180, 200}, {120, 200}};
    const auto assignment = dewarper::detail::facingPageAssignment(left_model, right_model);
    const auto assigned =
        dewarper::detail::assignedPageMask(assignment, {200, 240}, left_ink, right_ink, 5.);
    const auto opposite = dewarper::detail::assignedPageMask(
        dewarper::detail::facingPageAssignment(right_model, left_model), {200, 240}, right_ink,
        left_ink, 5.);
    require(!assigned.empty() && !opposite.empty() && !cv::countNonZero(assigned & opposite) &&
                cv::countNonZero(assigned | opposite) == assigned.total() &&
                assigned.at<unsigned char>(100, 80) && !assigned.at<unsigned char>(100, 110),
            "Two fitted pages did not receive complementary ownership of their gap");
    auto crossing_ink = left_ink;
    crossing_ink[1].x = crossing_ink[2].x = 102;
    require(dewarper::detail::assignedPageMask(assignment, {200, 240}, crossing_ink, right_ink, 5.)
                .empty(),
            "A page-assignment separator sacrificed observed target ink");
    auto overlapping = right_model;
    overlapping.music_bounds = {70, 40, 180, 200};
    require(
        dewarper::detail::facingPageAssignment(left_model, overlapping).points.empty() &&
            dewarper::detail::assignedPageMask(assignment, {200, 240}, {}, right_ink, 5.).empty(),
        "Overlapping or unsupported fits invented a page assignment");
    dewarper::PaperOutline blank;
    blank.confidence = .92;
    blank.diagnostics = {{"method", "observed paper foreground and physical binding"},
                         {"color_evidence", true},
                         {"printed_area_added", false},
                         {"frame_filled", false},
                         {"target_reference_coverage", 1.}};
    blank.observed_mask = cv::Mat::zeros(240, 200, CV_8U);
    blank.observed_mask(cv::Rect(20, 20, 150, 200)).setTo(255);
    blank.observed_mask(cv::Rect(35, 35, 10, 10)).setTo(0);
    cv::Mat blank_blocked = cv::Mat::zeros(blank.observed_mask.size(), CV_8U);
    blank_blocked(cv::Rect(140, 0, 60, 240)).setTo(255);
    const auto blank_candidate = [&](const dewarper::PaperOutline &proposal, bool assessed = true,
                                     bool ink = false, bool classic_empty = true,
                                     std::size_t count = 1) {
        return dewarper::detail::observedBlankPage(proposal, blank.observed_mask.size(), {90, 120},
                                                   blank_blocked, assessed, ink, classic_empty,
                                                   count);
    };
    const auto blank_selected = blank_candidate(blank);
    require(!blank_selected.empty() && !cv::countNonZero(blank_selected & ~blank.observed_mask) &&
                !cv::countNonZero(blank_selected & blank_blocked) &&
                !blank_selected.at<unsigned char>(40, 40),
            "Blank physical selection filled a hole or crossed excluded fold ownership");
    require(blank_candidate(blank, false).empty() && blank_candidate(blank, true, true).empty() &&
                blank_candidate(blank, true, false, false).empty() &&
                blank_candidate(blank, true, false, true, 2).empty(),
            "Blank replacement ignored content, assessment or another fitted page");
    auto disconnected_blank = blank;
    disconnected_blank.observed_mask = blank.observed_mask.clone();
    disconnected_blank.observed_mask(cv::Rect(180, 40, 10, 20)).setTo(255);
    require(blank_candidate(disconnected_blank).empty(),
            "Disconnected observed sheets were accepted as one blank target");
    auto frame_blank = blank;
    frame_blank.diagnostics["frame_filled"] = true;
    require(blank_candidate(frame_blank).empty(), "Frame-filled blank behavior changed");
    auto weak_blank = blank;
    weak_blank.confidence = .7;
    require(blank_candidate(weak_blank).empty(), "A fallback silhouette replaced a blank fit");
    weak_blank = blank;
    weak_blank.diagnostics["color_evidence"] = false;
    require(blank_candidate(weak_blank).empty(), "Missing independent color evidence was accepted");
    weak_blank = blank;
    weak_blank.diagnostics["target_reference_coverage"] = nullptr;
    require(blank_candidate(weak_blank).empty(), "Invalid target coverage was accepted");
    weak_blank = blank;
    weak_blank.diagnostics["printed_area_added"] = true;
    require(blank_candidate(weak_blank).empty(),
            "Borrowed printed-area geometry established a blank sheet");
    const auto blank_document = [](bool faint_content) {
        dewarper::Document document;
        document.assessment = {{"action", "passthrough"}, {"reason", "blank"}};
        document.image.bgr = cv::Mat(320, 256, CV_8UC3, cv::Scalar::all(60));
        document.image.bgr(cv::Rect(25, 25, 206, 270)).setTo(cv::Scalar::all(235));
        if (faint_content)
            for (int y : {110, 155, 200})
                cv::putText(document.image.bgr, "Faint text", {45, y}, cv::FONT_HERSHEY_SIMPLEX, .6,
                            cv::Scalar::all(180), 1, cv::LINE_AA);
        document.analysis_bgr = document.image.bgr;
        cv::cvtColor(document.image.bgr, document.gray, cv::COLOR_BGR2GRAY);
        document.analysis_scale = 1.;
        document.pages.push_back(dewarper::detail::unwarpedFit(document.gray.size()));
        return document;
    };
    const auto blank_document_paper = [&] {
        auto proposal = blank;
        proposal.observed_mask = cv::Mat::zeros(320, 256, CV_8U);
        proposal.observed_mask(cv::Rect(25, 25, 206, 270)).setTo(255);
        proposal.boundary = {{25, 25}, {230, 25}, {230, 294}, {25, 294}};
        return proposal;
    }();
    const auto genuinely_blank = blank_document(false);
    const auto blank_layers =
        dewarper::detail::measureLayersWithPaper(genuinely_blank, 0, &blank_document_paper, {});
    require(blank_layers.diagnostics.at("page_support")
                .at("blank_physical_selection")
                .at("selected")
                .get<bool>(),
            "A measured connected blank sheet was not selected by the complete producer");
    const auto misassessed_blank = blank_document(true);
    const auto faint_layers =
        dewarper::detail::measureLayersWithPaper(misassessed_blank, 0, &blank_document_paper, {});
    require(!faint_layers.diagnostics.at("page_support")
                    .at("blank_physical_selection")
                    .at("classic_content_empty")
                    .get<bool>() &&
                !faint_layers.diagnostics.at("page_support")
                     .at("blank_physical_selection")
                     .at("selected")
                     .get<bool>(),
            "A blank assessment erased independently detected faint text");
    cv::Mat page = cv::Mat::zeros(240, 200, CV_8U);
    page(cv::Rect(40, 90, 120, 110)).setTo(255);
    cv::Mat measured = page.clone();
    measured(cv::Rect(40, 40, 120, 50)).setTo(255);
    cv::Mat outward = cv::Mat::zeros(page.size(), CV_8U);
    outward(cv::Rect(0, 0, 200, 90)).setTo(255);
    dewarper::json diagnostics;
    auto extension =
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, {});
    require(cv::countNonZero(extension) == 6000,
            "Continuous paper beyond a weak side was not recovered");
    require(cv::countNonZero(extension & page) == 0, "Recovery modified existing page membership");
    auto inset = measured.clone();
    inset(cv::Rect(40, 160, 120, 40)).setTo(0);
    require(dewarper::contiguousPageExtension(page, inset, outward, 120., diagnostics, {}).empty(),
            "A conflicting physical detector was allowed to replace the layer page");
    auto remote = page.clone();
    remote(cv::Rect(40, 10, 120, 50)).setTo(255);
    require(dewarper::contiguousPageExtension(page, remote, outward, 120., diagnostics, {}).empty(),
            "Detached remote paper was allowed to enlarge the page");
    auto point_touch = page.clone();
    point_touch(cv::Rect(0, 0, 40, 90)).setTo(255);
    require(dewarper::contiguousPageExtension(page, point_touch, outward, 120., diagnostics, {})
                .empty(),
            "Paper meeting only at one corner was treated as a continuous sheet");
    auto thin_bridge = page.clone();
    thin_bridge(cv::Rect(40, 40, 120, 40)).setTo(255);
    thin_bridge(cv::Rect(99, 80, 2, 10)).setTo(255);
    require(dewarper::contiguousPageExtension(page, thin_bridge, outward, 120., diagnostics, {})
                .empty(),
            "A narrow bridge to remote paper was treated as sustained sheet support");
    auto fragmented = measured.clone();
    fragmented(cv::Rect(0, 0, 30, 80)).setTo(255);
    const auto without_remote =
        dewarper::contiguousPageExtension(page, fragmented, outward, 120., diagnostics, {});
    require(cv::countNonZero(without_remote) == 6000 &&
                !cv::countNonZero(without_remote(cv::Rect(0, 0, 30, 80))),
            "Detached paper was retained alongside the continuous extension");
    auto wrong_side = page.clone();
    wrong_side(cv::Rect(40, 200, 120, 35)).setTo(255);
    require(
        dewarper::contiguousPageExtension(page, wrong_side, outward, 120., diagnostics, {}).empty(),
        "Strongly observed sides were overridden by the optional detector");
    auto almost_outward = measured.clone();
    almost_outward(cv::Rect(39, 40, 1, 160)).setTo(255);
    const auto clipped =
        dewarper::contiguousPageExtension(page, almost_outward, outward, 120., diagnostics, {});
    require(!clipped.empty() && cv::countNonZero(clipped & ~outward) == 0,
            "A tolerated wrong-side sliver was restored outside the eligible extension");
    cv::Mat blocked = cv::Mat::zeros(page.size(), CV_8U);
    blocked(cv::Rect(40, 40, 30, 50)).setTo(255);
    const auto beside_fold =
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, {}, blocked);
    require(cv::countNonZero(beside_fold) == 4500 && cv::countNonZero(beside_fold & blocked) == 0,
            "Recovery restored paper beyond an existing fold exclusion");
    blocked.setTo(0);
    blocked(cv::Rect(40, 85, 120, 5)).setTo(255);
    require(
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, {}, blocked)
            .empty(),
        "Recovery crossed a fold separating the added surface from the page");
    blocked.setTo(0);
    blocked(cv::Rect(40, 60, 120, 5)).setTo(255);
    const auto split_by_fold =
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, {}, blocked);
    require(cv::countNonZero(split_by_fold) == 3000 &&
                !cv::countNonZero(split_by_fold(cv::Rect(40, 40, 120, 20))),
            "Fold clipping left a detached island in the recovered page");
    auto alias = page.clone();
    alias(cv::Rect(40, 89, 120, 1)).setTo(255);
    require(dewarper::contiguousPageExtension(page, alias, outward, 120., diagnostics, {}).empty(),
            "Substantial recovery was inferred from boundary rasterization noise");
    auto two_sides = measured.clone();
    two_sides(cv::Rect(10, 90, 30, 110)).setTo(255);
    auto both_outward = outward.clone();
    both_outward(cv::Rect(0, 90, 40, 150)).setTo(255);
    require(cv::countNonZero(dewarper::contiguousPageExtension(page, two_sides, both_outward, 110.,
                                                               diagnostics, {})) == 9300,
            "Two independently supported weak sides were not recovered");
    auto hole_page = page.clone();
    hole_page(cv::Rect(70, 120, 20, 20)).setTo(0);
    cv::Mat all_allowed(page.size(), CV_8U, cv::Scalar(255));
    const auto hole_extension =
        dewarper::contiguousPageExtension(hole_page, measured, all_allowed, 120., diagnostics, {});
    require(!hole_extension.empty() && !cv::countNonZero(hole_extension(cv::Rect(70, 120, 20, 20))),
            "Independent exterior support filled an existing enclosed hole");
    auto cut_measured = measured.clone();
    cut_measured(cv::Rect(80, 40, 4, 25)).setTo(0);
    const auto notched =
        dewarper::contiguousPageExtension(page, cut_measured, outward, 120., diagnostics, {});
    require(!notched.empty() && !cv::countNonZero(notched(cv::Rect(80, 40, 4, 25))),
            "A genuine notch in the measured extension was filled");
    auto uncertain_measurement = measured.clone();
    uncertain_measurement(cv::Rect(160, 90, 30, 110)).setTo(255);
    cv::Mat extra = uncertain_measurement & ~page;
    cv::Mat owners = cv::Mat::zeros(page.size(), CV_8U);
    owners(cv::Rect(40, 40, 120, 50)).setTo(1 << 2);
    owners(cv::Rect(160, 90, 30, 110)).setTo(1 << 1);
    const auto guarded = dewarper::detail::guardedPageExtension(uncertain_measurement, extra,
                                                                owners, {2., 30., 2., 2.});
    cv::Mat tight = page | guarded;
    require(!cv::countNonZero(page & ~tight),
            "An uncertain distant recovered side shrank the original layer page");
    require(cv::countNonZero(guarded(cv::Rect(40, 40, 120, 50))) == 6000,
            "Right-side uncertainty was applied to unrelated top recovery");
    require(!cv::countNonZero(guarded(cv::Rect(162, 90, 28, 110))) &&
                cv::countNonZero(guarded(cv::Rect(160, 120, 2, 20))) > 0,
            "New right-side support did not retain its measured uncertainty inset");
    require(tight.at<unsigned char>(199, 159) && tight.at<unsigned char>(90, 40),
            "Unchanged original top or bottom shrank from added-side uncertainty");
    const dewarper::json uncertain_binding = {
        {"bindings", {{{"side", "right"}, {"uncertainty_px", 30.}}}}};
    require(dewarper::detail::measuredSupportUncertainty(uncertain_binding, "right", {200, 240},
                                                         30.) == 30. &&
                dewarper::detail::measuredSupportUncertainty(uncertain_binding, "top", {200, 240},
                                                             30.) == 2.,
            "A known right binding propagated its uncertainty to another side");
    require(dewarper::detail::measuredSupportUncertainty(uncertain_binding, "top", {200, 240},
                                                         40.) == 40.,
            "Unexplained physical uncertainty was discarded");
    int polls = 0;
    bool canceled = false;
    try {
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, [&] {
            if (++polls == 3)
                throw std::runtime_error("cancel measured support");
        });
    } catch (const std::runtime_error &error) {
        canceled = std::string(error.what()) == "cancel measured support";
    }
    require(canceled && polls == 3, "Page-support cancellation was swallowed or delayed");
    std::cout << "connected paper-support contracts passed\n";
}
