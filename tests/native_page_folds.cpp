#include "dewarper/layer_separation.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/pipeline.hpp"
#include "../src/pipeline_internal.hpp"
#include "../src/fold_bounds.hpp"
#include "../src/sheet_fold.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
void checkMeasuredArtworkSheet() {
    PaperOutline paper;
    paper.confidence = .95;
    paper.uncertainty_px = 2.;
    paper.observed_mask = cv::Mat(800, 600, CV_8U, cv::Scalar(0));
    paper.observed_mask(cv::Rect(60, 60, 440, 680)).setTo(255);
    for (const auto edge : {"left", "right"})
        paper.diagnostics["boundary_refinement"][edge] = {
            {"observations", 100}, {"inlier_fraction", 1.}, {"scatter_analysis_px", 1.}};
    PageFold fold;
    fold.points = {{60., 0.}, {60., 800.}};
    fold.support = .95;
    fold.diagnostics = {{"first_end", .99}, {"last_end", .99}, {"in_margins", .99}};
    const std::vector<cv::Point> core{{150, 150}, {400, 150}, {400, 650}, {150, 650}};
    const auto exterior = detail::measureSheetFold(fold, paper, core, 3.);
    require(exterior.page_side == 1 && exterior.matched_rows == 680 &&
                exterior.opposite_pixels == 0 && exterior.core_coverage == 1.,
            "A measured artwork sheet lost its true outside seam");
    auto repeated = fold;
    repeated.points.push_back(repeated.points.back());
    const auto repeated_result = detail::measureSheetFold(repeated, paper, core, 3.);
    require(repeated_result.page_side == exterior.page_side &&
                repeated_result.matched_rows == exterior.matched_rows,
            "A fold ending in a repeated point lost its measured sheet");
    repeated.points.back().x += 1.;
    require(detail::measureSheetFold(repeated, paper, core, 3.).page_side == 0,
            "A fold turning sideways at its end acquired ownership");
    const std::vector<cv::Point> near_crossing{{50, 150}, {400, 150}, {400, 650}, {50, 650}};
    require(detail::measureFoldPrint(fold, near_crossing, 3.).page_side == 1,
            "Near-edge artwork fixture does not exercise majority-owned crossing");
    const auto near_result = detail::measureSheetFold(fold, paper, near_crossing, 3.);
    require(near_result.page_side == 0 &&
                std::string(near_result.reason) == "target core touches or crosses fold clearance",
            "A small artwork-core crossing passed through the majority ownership loophole");
    auto bowed = fold;
    bowed.points = {{60., 0.}, {60., 300.}, {160., 400.5}, {60., 500.}, {60., 800.}};
    auto curved_sheet = paper;
    curved_sheet.observed_mask = cv::Mat(paper.observed_mask.size(), CV_8U, cv::Scalar(0));
    for (int y = 60; y < 740; ++y) {
        const int first = int(std::ceil(-bowed.offset({0., double(y)})));
        curved_sheet.observed_mask.row(y).colRange(first, 500).setTo(255);
    }
    require(cv::countNonZero(paper.observed_mask) == 440 * 680,
            "The curved sheet fixture changed the measured sheet's mask");
    require(detail::measureFoldPrint(bowed, core, 3.).page_side == 1,
            "Bowed-fold artwork fixture does not hide crossing between polygon vertices");
    const auto bowed_result = detail::measureSheetFold(bowed, curved_sheet, core, 3.);
    require(bowed_result.page_side == 0 &&
                std::string(bowed_result.reason) == "target core touches or crosses fold clearance",
            "A curved fold entered the artwork core between its polygon vertices");
    auto right = fold;
    right.points = {{499., 0.}, {499., 800.}};
    require(detail::measureSheetFold(right, paper, core, 3.).page_side == -1,
            "Measured artwork ownership changed on the opposite sheet edge");
    auto crease = fold;
    crease.points = {{300., 0.}, {300., 800.}};
    require(detail::measureSheetFold(crease, paper, core, 3.).page_side == 0,
            "A fold crossing the target artwork core gained ownership");
    const std::vector<cv::Point> one_sided_core{{350, 150}, {450, 150}, {450, 650}, {350, 650}};
    require(detail::measureSheetFold(crease, paper, one_sided_core, 3.).page_side == 0,
            "An interior crease became an outside seam from one-sided artwork alone");
    auto continued = paper;
    continued.observed_mask = paper.observed_mask.clone();
    continued.observed_mask(cv::Rect(40, 350, 20, 50)).setTo(255);
    const auto crossed = detail::measureSheetFold(fold, continued, core, 3.);
    require(crossed.page_side == 0 && crossed.opposite_pixels > 0,
            "A protruding target-sheet region was cut away by a nearby fold");
    auto end_bounded = fold;
    end_bounded.points = {{60., 60.}, {60., 739.}};
    auto island = paper;
    island.observed_mask = paper.observed_mask.clone();
    island.observed_mask(cv::Rect(30, 770, 5, 5)).setTo(255);
    const auto beyond_end = detail::measureSheetFold(end_bounded, island, core, 3.);
    require(beyond_end.page_side == 0 && beyond_end.opposite_pixels == 25,
            "An opposite-side sheet island beyond the fold endpoint escaped ownership checks");
    auto short_fold = fold;
    short_fold.points = {{60., 100.}, {60., 120.}};
    require(detail::measureSheetFold(short_fold, paper, core, 3.).page_side == 0,
            "A short line supplied whole-page ownership");
    for (const auto defect : {"missing mask", "unmeasured side", "nonfinite confidence",
                              "broad uncertainty", "frame filled", "underlying sheet"}) {
        auto invalid = paper;
        if (std::string(defect) == "missing mask")
            invalid.observed_mask.release();
        else if (std::string(defect) == "unmeasured side")
            invalid.diagnostics["boundary_refinement"]["left"] = nullptr;
        else if (std::string(defect) == "nonfinite confidence")
            invalid.confidence = std::numeric_limits<double>::quiet_NaN();
        else if (std::string(defect) == "broad uncertainty")
            invalid.uncertainty_px = 100.;
        else if (std::string(defect) == "frame filled")
            invalid.diagnostics["frame_filled"] = true;
        else
            invalid.diagnostics["target_paper_on_sheet"] = nlohmann::json::object();
        require(detail::measureSheetFold(fold, invalid, core, 3.).page_side == 0,
                "Unproven physical sheet supplied artwork ownership");
    }
    auto malformed = fold;
    malformed.points[1].y = -1.;
    require(detail::measureSheetFold(malformed, paper, core, 3.).page_side == 0,
            "Unordered fold observations acquired ownership");
    malformed.points.resize(1);
    require(detail::measureSheetFold(malformed, paper, core, 3.).page_side == 0,
            "A single fold point acquired ownership");
    bool cancelled = false;
    try {
        detail::measureSheetFold(fold, paper, core, 3., [] { throw OperationCancelled(); });
    } catch (const OperationCancelled &) {
        cancelled = true;
    }
    require(cancelled, "Measured-sheet ownership swallowed cancellation");
}

void checkInkRidgeOwnership() {
    Document document;
    document.gray = cv::Mat(1200, 1000, CV_8U, cv::Scalar(225));
    document.gray.col(600).setTo(0);
    document.pages.resize(1);
    const std::vector<cv::Point> print{{100, 100}, {400, 100}, {400, 1100}, {100, 1100}};
    PageFold line;
    line.points = {{600., 0.}, {600., 1199.}};
    line.support = .7;
    nlohmann::json diagnostics;
    require(!foldsBoundingPrint({line}, print, 5.).empty(),
            "Ink-ridge fixture does not exercise otherwise accepted fold geometry");
    require(boundingFolds(document, 0, {line}, print, 5., &diagnostics).empty() &&
                diagnostics.at(0).at("ink_ridge").at("supported") == true &&
                diagnostics.at(0).at("material_corroboration").at("supported") == false,
            "A weak printed rule became a page boundary on continuous paper");
    auto observed = line;
    observed.support = .95;
    observed.diagnostics = {{"first_end", .99}, {"last_end", .99}, {"in_margins", .99}};
    require(boundingFolds(document, 0, {observed}, print, 5.).size() == 1,
            "The ink-ridge veto overrode an independently observed fold");
    auto framed = document;
    auto &page = framed.pages.front();
    page.model.diagnostics["physical_rectangle_fallback"] = true;
    auto &lines = page.evidence.emplace().reference_lines;
    lines.push_back({"dotted_frame_right", 0, {}});
    for (int y = 100; y < 1100; y += 30)
        lines.back().points.emplace_back(603., static_cast<double>(y));
    require(boundingFolds(framed, 0, {observed}, print, 5.).empty(),
            "A column of printed dashes became a fold");
    auto beside = observed;
    beside.points = {{664., 0.}, {664., 1199.}};
    require(boundingFolds(framed, 0, {beside}, print, 5.).size() == 1,
            "An independent fold beside a printed frame was ignored");
    page.evidence->reference_boundary = "printed border";
    lines.clear();
    lines.push_back({"traced_printed_rule_1", 0, {}});
    for (int y = 100; y <= 1100; y += 10)
        lines.back().points.emplace_back(620., y);
    lines.push_back({"traced_printed_rule_2", 1, {}});
    for (int x = 100; x <= 620; x += 10)
        lines.back().points.emplace_back(x, 1100.);
    framed.gray = cv::Mat(1200, 1000, CV_8U, cv::Scalar(225));
    require(boundingFolds(framed, 0, {line}, print, 5.).empty(),
            "A weak seam cut through the measured corner of a printed border");
    auto exterior = line;
    exterior.points = {{657., 0.}, {657., 1199.}};
    require(boundingFolds(framed, 0, {exterior}, print, 5.).size() == 1,
            "The border vetoed a seam outside the print");
    require(boundingFolds(framed, 0, {observed}, print, 5.).size() == 1,
            "A traced rule overrode an independently observed fold");
    lines.clear();
    auto &edges = page.evidence->page_edges;
    for (int y = 100; y <= 1100; y += 10) {
        edges["left"].emplace_back(60., y);
        edges["right"].emplace_back(620., y);
    }
    for (int x = 60; x <= 620; x += 10) {
        edges["top"].emplace_back(x, 100.);
        edges["bottom"].emplace_back(x, 1100.);
    }
    auto left = line;
    left.points = {{85., 0.}, {85., 1199.}};
    require(boundingFolds(framed, 0, {left, line}, print, 5.).empty(),
            "The inner rules cut away the outer printed frame");
    require(boundingFolds(framed, 0, {exterior}, print, 5.).size() == 1 &&
                boundingFolds(framed, 0, {observed}, print, 5.).size() == 1,
            "A printed frame displaced an exterior or independently confirmed fold");
    edges["bottom"].resize(50);
    require(boundingFolds(framed, 0, {line}, print, 5.).empty(),
            "A short interruption near one corner allowed the frame to be trimmed");
    edges.erase("top");
    require(boundingFolds(framed, 0, {line}, print, 5.).size() == 1,
            "An incomplete frame overrode the fold geometry");
    page.folds = std::vector<BoundingFold>{{observed, -1, {{"user", true}}}};
    require(boundingFolds(framed, 0, {}, print, 5.).size() == 1,
            "A printed frame overrode a user fold");
    document.pages[0].folds = std::vector<BoundingFold>{{line, -1, {{"user", true}}}};
    require(boundingFolds(document, 0, {}, print, 5.).size() == 1,
            "The automatic ink-ridge veto overrode a manual fold");
    document.pages[0].folds.reset();
    document.gray.colRange(601, document.gray.cols).setTo(170);
    const auto material = boundingFolds(document, 0, {line}, print, 5., &diagnostics);
    require(material.size() == 1 && material.front().page_side == -1 &&
                diagnostics.at(0).at("ink_ridge").at("supported") == true &&
                diagnostics.at(0).at("material_corroboration").at("supported") == true,
            "An ink-like fold with independent material continuation lost ownership");
}

void checkCanonicalFoldOwnership() {
    Document document;
    document.pages.resize(2);
    const PageModel identity(cv::Matx33d::eye(), {0., 0., 1.}, 1., {0., 0.}, 0., 0., 1.);
    document.pages[0].model = identity;
    document.pages[0].model.music_bounds = {40., 20., 180., 180.};
    document.pages[1].model = identity;
    document.pages[1].model.music_bounds = {240., 20., 380., 180.};
    for (std::size_t page = 0; page < document.pages.size(); ++page)
        for (const double top : {20., 160.}) {
            StaffTrace staff;
            const double left = page ? 240. : 40., right = page ? 380. : 180.;
            staff.x = {left + 10., right - 10.};
            staff.y = {{{top, top + 5., top + 10., top + 15., top + 20.}},
                       {{top, top + 5., top + 10., top + 15., top + 20.}}};
            staff.left = {left, top + 10.};
            staff.right = {right, top + 10.};
            document.pages[page].staves.push_back(std::move(staff));
        }
    PageFold near_staff;
    near_staff.points = {{188., 0.}, {188., 200.}};
    near_staff.support = .71;
    const std::vector<cv::Point> shrunken_core{{40, 20}, {170, 20}, {170, 180}, {40, 180}};
    require(!foldsBoundingPrint({near_staff}, shrunken_core, 10.).empty(),
            "Near-staff fixture does not expose a shrunken-core false fold");
    const auto reference = detail::targetInkOutline(document.pages[0]);
    const auto near_relation = detail::measureFoldPrint(near_staff, reference, 10.);
    require(
        near_relation.valid_geometry && near_relation.least == -148. && near_relation.most == -8. &&
            near_relation.shares == std::array<double, 2>{1., 0.} && near_relation.page_side == 0,
        "Typed fold geometry changed the canonical near-staff measurement");
    PageFold incomplete;
    auto single = near_staff;
    single.points.resize(1);
    auto nonfinite = near_staff;
    nonfinite.points[0].x = std::numeric_limits<double>::quiet_NaN();
    nlohmann::json rejected;
    require(
        foldsBoundingPrint({incomplete, single, nonfinite}, reference, 10., &rejected).empty() &&
            rejected.size() == 3 &&
            std::all_of(rejected.begin(), rejected.end(),
                        [](const auto &entry) { return entry.at("bounds_page") == false; }),
        "Incomplete or nonfinite public fold input was indexed or accepted");
    require(boundingFolds(document, 0, {near_staff}, reference, 10.).empty(),
            "A near-staff line incorrectly bounds the canonical printed reference");
    auto across_music = near_staff;
    across_music.points = {{168., 0.}, {168., 200.}};
    require(detail::measureFoldPrint(across_music, reference, 10.).page_side == -1 &&
                boundingFolds(document, 0, {across_music}, reference, 10.).empty(),
            "A weak fold cut the last bar from two staves");
    PageFold gutter;
    gutter.points = {{210., 0.}, {210., 200.}};
    gutter.support = 1.;
    const auto gutter_relation = detail::measureFoldPrint(gutter, reference, 10.);
    require(gutter_relation.valid_geometry && gutter_relation.least == -170. &&
                gutter_relation.most == -30. && gutter_relation.page_side == -1,
            "Typed fold geometry changed true-gutter ownership");
    const auto left = boundingFolds(document, 0, {gutter}, reference, 10.);
    const auto right =
        boundingFolds(document, 1, {gutter}, detail::targetInkOutline(document.pages[1]), 10.);
    require(left.size() == 1 && left[0].page_side == -1 && right.size() == 1 &&
                right[0].page_side == 1,
            "Canonical reference lost ownership on either side of a true spread gutter");
    document.pages[0].folds = std::vector<BoundingFold>{{near_staff, -1, {{"user", true}}}};
    const auto manual = boundingFolds(document, 0, {}, reference, 10.);
    require(manual.size() == 1 && manual[0].fold.points == near_staff.points &&
                manual[0].page_side == -1,
            "A user-defined fold was rejected by automatic near-staff clearance");

    Document blank_document;
    blank_document.pages.resize(1);
    blank_document.assessment = {{"reason", "blank"}};
    auto &blank_page = blank_document.pages[0];
    blank_page.model = identity;
    blank_page.model.music_bounds = {0., 0., 400., 400.};
    PageFold blank_gutter;
    blank_gutter.points = {{380., 0.}, {380., 400.}};
    blank_gutter.support = .99;
    blank_gutter.diagnostics = {{"first_end", .99}, {"last_end", .99}, {"in_margins", .99}};
    const auto blank_bounds = boundingFolds(blank_document, 0, {blank_gutter}, {}, 2.);
    require(blank_bounds.size() == 1 && blank_bounds[0].page_side == -1 &&
                blank_bounds[0].diagnostics.at("ownership_reference") ==
                    "assessed blank page region",
            "An ink-free blank leaf lost its independently observed gutter ownership");
    const auto blank_outside = beyondFold(blank_bounds[0], {400, 400});
    require(cv::pointPolygonTest(blank_outside, cv::Point2f(395.f, 200.f), false) >= 0 &&
                cv::pointPolygonTest(blank_outside, cv::Point2f(200.f, 200.f), false) < 0,
            "Blank ownership did not exclude the facing strip while retaining the leaf");
    auto weak_gutter = blank_gutter;
    weak_gutter.support = .7;
    require(boundingFolds(blank_document, 0, {weak_gutter}, {}, 2.).empty(),
            "A weak crease gained ownership solely from blank assessment");
    auto central_crease = blank_gutter;
    central_crease.points = {{200., 0.}, {200., 400.}};
    require(boundingFolds(blank_document, 0, {central_crease}, {}, 2.).empty(),
            "A central crease divided an otherwise unobserved blank leaf");
    blank_document.assessment = {{"reason", "insufficient_geometry"}};
    require(boundingFolds(blank_document, 0, {blank_gutter}, {}, 2.).empty(),
            "An empty nonblank reference was silently replaced by fitted paper geometry");
    blank_document.assessment = {{"reason", "blank"}};
    blank_page.evidence.emplace();
    blank_page.evidence->text_baselines = {{{360., 100.}, {395., 100.}},
                                           {{360., 300.}, {395., 300.}}};
    const auto faint_reference = detail::targetInkOutline(blank_page);
    const auto faint_relation = detail::measureFoldPrint(blank_gutter, faint_reference, 2.);
    const auto faint_bounds = boundingFolds(blank_document, 0, {blank_gutter}, faint_reference, 2.);
    require(faint_reference.size() >= 3 && faint_relation.page_side == 0 && faint_bounds.empty(),
            "Blank assessment overrode independently observed faint text ownership");
    blank_page.folds = std::vector<BoundingFold>{{central_crease, 1, {{"user", true}}}};
    const auto blank_manual = boundingFolds(blank_document, 0, {}, {}, 2.);
    require(blank_manual.size() == 1 && blank_manual.front().page_side == 1,
            "Blank ownership replaced an authoritative manually defined fold");

    Document spread_document;
    spread_document.pages.resize(2);
    auto &marked = spread_document.pages[0];
    marked.model = identity;
    marked.model.music_bounds = {80., 80., 320., 320.};
    marked.model.diagnostics = {
        {"mode", "passthrough"},
        {"reason", "insufficient_foreground_geometry"},
        {"content_assessment",
         {{"action", "passthrough"}, {"reason", "insufficient_foreground_geometry"}}}};
    spread_document.pages[1].model = identity;
    PageFold spread_gutter;
    spread_gutter.points = {{400., 0.}, {400., 400.}};
    spread_gutter.support = .99;
    spread_gutter.diagnostics = {{"first_end", .99}, {"last_end", .99}, {"in_margins", .99}};
    const auto marked_bounds = boundingFolds(spread_document, 0, {spread_gutter}, {}, 2.);
    require(marked_bounds.size() == 1 && marked_bounds[0].page_side == -1 &&
                marked_bounds[0].diagnostics.at("ownership_reference") ==
                    "region of a page passed through",
            "A marked page passed through lost the fold of its spread");
    auto weak_spread_gutter = spread_gutter;
    weak_spread_gutter.support = .7;
    auto crease_through = spread_gutter;
    crease_through.points = {{200., 0.}, {200., 400.}};
    require(boundingFolds(spread_document, 0, {weak_spread_gutter}, {}, 2.).empty() &&
                boundingFolds(spread_document, 0, {crease_through}, {}, 2.).empty(),
            "A weak fold, or a crease through its reference, bounded a page passed through");
    spread_document.pages.resize(1);
    require(boundingFolds(spread_document, 0, {spread_gutter}, {}, 2.).empty(),
            "The reference of a marked page alone in its photograph took a fold");

    PageResult text_page;
    text_page.model = identity;
    text_page.model.music_bounds = {205., 10., 980., 980.};
    text_page.evidence.emplace();
    auto &evidence = *text_page.evidence;
    evidence.reference_boundary = "paper edges";
    evidence.page_edges = {{"left", {{205., 10.}, {205., 980.}}},
                           {"right", {{980., 10.}, {980., 980.}}}};
    evidence.physical_page_edges = evidence.page_edges;
    evidence.text_baselines = {{{300., 200.}, {850., 200.}}, {{300., 800.}, {850., 800.}}};
    PageFold text_gutter;
    text_gutter.points = {{200., 0.}, {200., 1000.}};
    require(foldsBoundingPrint({text_gutter}, detail::printOutline(text_page), 10.).empty(),
            "Paper-reference fixture does not expose gutter rejection");
    const auto target = detail::targetInkOutline(text_page);
    const auto text_bounds = foldsBoundingPrint({text_gutter}, target, 10.);
    require(text_bounds.size() == 1 && text_bounds.front().page_side == 1,
            "Paper-edge fitting geometry masqueraded as target ink beside a true gutter");
    evidence.reference_lines = {
        {"traced_printed_rule_1", 0, {{200., 10.}, {200., 400.}, {200., 980.}}}};
    const auto without_shadow = detail::targetInkOutline(text_page, {text_gutter}, 12.);
    require(foldsBoundingPrint({text_gutter}, without_shadow, 10.).size() == 1 &&
                cv::boundingRect(without_shadow).x == 300,
            "A gutter shadow traced as a rule prevented independently observed text ownership");
    evidence.reference_lines.clear();
    evidence.text_baselines.clear();
    require(detail::targetInkOutline(text_page).empty() &&
                foldsBoundingPrint({text_gutter}, detail::targetInkOutline(text_page), 10.).empty(),
            "Missing ink observations silently used a paper reference for automatic ownership");
    evidence.reference_boundary = "printed border";
    require(!detail::targetInkOutline(text_page).empty() &&
                foldsBoundingPrint({text_gutter}, detail::targetInkOutline(text_page), 10.).empty(),
            "An actual printed border near a candidate fold was not protected");
    evidence.reference_boundary = "paper edges";
    evidence.reference_lines = {{"printed_panel_left", 0, {{320., 100.}, {320., 900.}}},
                                {"printed_panel_right", 0, {{820., 100.}, {820., 900.}}}};
    require(foldsBoundingPrint({text_gutter}, detail::targetInkOutline(text_page), 10.).size() == 1,
            "Measured printed lines failed to establish target ownership without text rows");
}

void grain(cv::Mat &image, int seed) {
    cv::Mat noise(image.size(), CV_16SC3), noisy;
    cv::RNG random(seed);
    random.fill(noise, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(2.));
    image.convertTo(noisy, CV_16SC3);
    noisy += noise;
    noisy.convertTo(image, CV_8UC3);
}
void text(cv::Mat &image, int left, int right, int top, int bottom) {
    for (int y = top; y < bottom; y += 46)
        for (int x = left; x + 150 < right; x += 170)
            cv::putText(image, "fold page", {x, y}, cv::FONT_HERSHEY_SIMPLEX, .8,
                        cv::Scalar::all(35), 2, cv::LINE_AA);
}
void fold(cv::Mat &image, int x, int top, int bottom, double fading = 1.) {
    for (int y = top; y < bottom; ++y) {
        const double along = double(y - top) / (bottom - top),
                     strength = std::clamp(1. - (along - fading) / .03, 0., 1.);
        for (int dx = -2; dx <= 2; ++dx) {
            auto &pixel = image.at<cv::Vec3b>(y, x + dx);
            const double shade = 1. - .09 * strength * (1. - std::abs(dx) / 3.);
            for (int c = 0; c < 3; ++c)
                pixel[c] = cv::saturate_cast<std::uint8_t>(pixel[c] * shade);
        }
    }
}
double foldAt(const std::vector<PageFold> &folds, int width, double x) {
    double best = 1e9;
    for (const auto &found : folds)
        best = std::min(best, std::abs(found.points[found.points.size() / 2].x - x) / width);
    return best;
}

std::pair<double, double> paperSpan(const Document &document) {
    RenderOptions tight;
    tight.crop = "tight";
    tight.layer_crops = false;
    const auto canvas = planCanvas(document, 0, tight);
    double low = 1e9, high = -1e9;
    for (const auto &point : canvas.crop.at("physical_boundary_source")) {
        low = std::min(low, point.at(0).get<double>());
        high = std::max(high, point.at(0).get<double>());
    }
    return {low / document.analysis_scale, high / document.analysis_scale};
}
double foldColumn(const Document &document, double y) {
    const auto folds = pageFolds(document, 0);
    require(folds.size() == 1, "the page does not have one fold");
    const double scale = document.analysis_scale;
    return -folds[0].fold.offset({0., y * scale}) / scale;
}
template <class Edit> bool refused(Edit edit) {
    try {
        edit();
    } catch (const std::invalid_argument &) {
        return true;
    } catch (const Error &) {
        return true;
    }
    return false;
}

void checkOwnFolds(const fs::path &folder, const Document &document) {
    const auto at = [&](double x, double y) { return sourceToPage(document, 0, {x, y}); };
    const auto within = [](double value, double low, double high) {
        return value >= low && value <= high;
    };
    const auto automatic = automaticPageFolds(document, 0);
    require(automatic.size() == 1 && automatic[0].page_side == 1 &&
                within(foldColumn(document, 800), 185, 195) && !document.pages[0].folds,
            "the fold found is not the page's fold");
    const auto found = paperSpan(document);
    require(within(found.first, 185, 197) && !pageFoldsResettable(document, 0),
            "the crop does not end at the fold found");
    const auto lines = pageFoldLines(document, 0, automatic);
    require(lines.size() == 1 && lines[0].size() > 64 && lines[0].back().y > lines[0].front().y,
            "the fold's line on the page does not run down it");
    for (const auto &point : lines[0]) {
        const auto photographed = pageToSource(document, 0, point);
        require(std::abs(photographed.x - foldColumn(document, photographed.y)) < .5,
                "the fold's line on the page is not the fold");
    }

    auto bent = document;
    for (double y : {300., 800., 1200.})
        addPageFoldPoint(bent, 0, 0, at(190, y));
    const auto anchored = pageFolds(bent, 0).front().fold;
    require(anchored.editable_points.size() == 3 &&
                std::abs(foldColumn(bent, 650) - foldColumn(document, 650)) < 1e-6,
            "adding fold handles changed the detected fold");
    const auto handle = anchored.editable_points[1];
    const auto left = anchored.editable_points.front(), right = anchored.editable_points.back();
    const auto before = anchored.points;
    movePageFoldPoint(bent, 0, 0, handle, at(290, 850));
    const auto after = pageFolds(bent, 0).front().fold;
    require(after.points[left] == before[left] && after.points[right] == before[right] &&
                within(foldColumn(bent, 850), 288, 292),
            "moving a fold point missed the pointer or moved adjacent handles");
    require(std::is_sorted(after.points.begin(), after.points.end(),
                           [](const auto &a, const auto &b) { return a.y < b.y; }),
            "moving a fold point reversed its sample order");
    const auto handles = pageFoldControlPoints(bent, 0, pageFolds(bent, 0));
    require(
        handles.size() == 1 && handles.front().size() == 3 && handles.front()[1].first == handle &&
            cv::norm(pageToSource(bent, 0, handles.front()[1].second) - cv::Point2d(290, 850)) < 1.,
        "fold handles did not map back to their photographed positions");
    const auto sampled = pageFoldLines(bent, 0, pageFolds(bent, 0)).front();
    require(std::any_of(sampled.begin(), sampled.end(),
                        [&](const auto &point) {
                            return cv::norm(point - handles.front()[1].second) < 1e-9;
                        }),
            "the displayed fold skipped an editing handle");
    const auto cutoff = beyondFold(pageFolds(bent, 0).front(), analysisSize(bent));
    require(cv::pointPolygonTest(cutoff, cv::Point2d(240, 850) * bent.analysis_scale, false) >= 0 &&
                cv::pointPolygonTest(cutoff, cv::Point2d(330, 850) * bent.analysis_scale, false) <
                    0,
            "a bent fold did not bound the page through its edited point");
    const auto handles_session = folder / "fold-handles.dewarper";
    saveSession(handles_session, bent);
    const auto reopened_handles = loadSession(handles_session);
    require(reopened_handles.pages[0].folds->front().fold.editable_points ==
                    after.editable_points &&
                reopened_handles.pages[0].folds->front().fold.points == after.points,
            "fold handles or their shape did not survive save and reopen");
    auto straight = bent;
    straightenPageFold(straight, 0, 0);
    const auto aligned = pageFolds(straight, 0).front().fold;
    require(aligned.points.size() == 2 && aligned.editable_points.empty() &&
                aligned.points.front() == after.points.front() &&
                aligned.points.back() == after.points.back(),
            "straightening a fold did not retain exactly its two endpoints");
    const auto middle = (aligned.points.front() + aligned.points.back()) * .5;
    require(std::abs(aligned.offset(middle)) < 1e-9 &&
                pageFoldControlPoints(straight, 0, pageFolds(straight, 0)).front().empty(),
            "straightened fold retained a bend or an interior handle");
    const auto straight_session = folder / "straight-fold.dewarper";
    saveSession(straight_session, straight);
    const auto reopened_straight = loadSession(straight_session);
    const auto restored_line = pageFolds(reopened_straight, 0).front().fold;
    require(restored_line.points == aligned.points && restored_line.editable_points.empty(),
            "save and reopen restored removed fold points");
    addPageFoldPoint(straight, 0, 0, at(190, 800));
    require(pageFolds(straight, 0).front().fold.editable_points.size() == 1,
            "a straightened fold could not receive a new point");
    straightenPageFold(straight, 0, 0);
    require(pageFolds(straight, 0).front().fold.points == aligned.points &&
                pageFolds(straight, 0).front().fold.editable_points.empty(),
            "straightening a fold again changed its endpoints or retained an added point");
    auto deleted = bent;
    removePageFoldPoint(deleted, 0, 0, handle);
    require(pageFolds(deleted, 0).front().fold.editable_points.size() == 2 &&
                within(foldColumn(deleted, 850), 185, 195),
            "removing a fold handle did not restore the span between its neighbours");
    auto shifted_handles = bent;
    movePageFold(shifted_handles, 0, 0, at(290, 850), at(310, 850));
    tiltPageFold(shifted_handles, 0, 0, at(190, 1500), at(190, 100), at(210, 100));
    require(pageFolds(shifted_handles, 0).front().fold.editable_points == after.editable_points,
            "moving or tilting a fold lost its handles");
    auto invalid_handles = pageFolds(bent, 0);
    invalid_handles.front().fold.editable_points = {0};
    require(refused([&] { setPageFolds(straight, 0, invalid_handles); }) &&
                refused([&] { movePageFoldPoint(straight, 0, 0, 0, at(200, 800)); }),
            "an endpoint was accepted as an interior fold handle");
    auto &invalid_line = invalid_handles.front().fold;
    invalid_line.points = {{190, 0}, {190, 0}, {190, 1600}};
    invalid_line.editable_points = {1};
    require(refused([&] { setPageFolds(straight, 0, invalid_handles); }),
            "a fold handle shared its endpoint's height");
    invalid_line.points = {{190, 0}, {190, 800}, {190, 800}, {190, 1600}};
    invalid_line.editable_points = {1, 2};
    require(refused([&] { setPageFolds(straight, 0, invalid_handles); }),
            "two fold handles shared a height");

    auto removed = document;
    removePageFold(removed, 0, 0);
    require(removed.pages[0].folds && pageFolds(removed, 0).empty() &&
                pageFoldsResettable(removed, 0) && paperSpan(removed).first < 60,
            "a removed fold still ends the page");
    auto moved = document;
    movePageFold(moved, 0, 0, at(190, 800), at(290, 800));
    require(within(foldColumn(moved, 800), 285, 295) && within(paperSpan(moved).first, 284, 297) &&
                pageFoldsResettable(moved, 0),
            "a fold moved into the page does not end it there");
    auto out = document;
    movePageFold(out, 0, 0, at(190, 800), at(120, 800));
    require(within(paperSpan(out).first, 114, 126), "a fold moved out over the strip is not kept");
    auto past = document;
    movePageFold(past, 0, 0, at(190, 800), at(12, 800));
    require(paperSpan(past).first < 25, "the page does not reach a fold placed past its paper");
    auto added = removed;
    addPageFold(added, 0, at(1060, 700));
    const auto added_folds = pageFolds(added, 0);
    const auto added_span = paperSpan(added);
    require(added_folds.size() == 1 && added_folds[0].page_side == -1 &&
                within(added_span.second, 1053, 1066) && added_span.first < 60,
            "an added fold does not end the page");
    auto tilted = document;
    tiltPageFold(tilted, 0, 0, at(190, 1500), at(190, 100), at(230, 100));
    require(within(foldColumn(tilted, 100), 226, 234) &&
                std::abs(foldColumn(tilted, 1500) - foldColumn(document, 1500)) < 1.5,
            "a tilted fold does not turn about its pivot");
    require(refused([&] {
                auto leaning = document;
                tiltPageFold(leaning, 0, 0, at(190, 1500), at(190, 1300), at(700, 1300));
            }),
            "a fold was tilted far from running down the photograph");
    auto reset = moved;
    resetPageFolds(reset, 0);
    require(!reset.pages[0].folds && !pageFoldsResettable(reset, 0) &&
                within(paperSpan(reset).first, 185, 197),
            "a reset page does not take the fold found again");
    const auto own = pageFolds(moved, 0);
    auto upward = own;
    std::reverse(upward[0].fold.points.begin(), upward[0].fold.points.end());
    auto single = own;
    single[0].fold.points.resize(1);
    auto sideless = own;
    sideless[0].page_side = 0;
    for (const auto &invalid : {upward, single, sideless})
        require(refused([&] {
                    auto edited = document;
                    setPageFolds(edited, 0, invalid);
                }),
                "an invalid fold was accepted");

    const cv::Rect strip(60, 300, 110, 1000), inside(220, 300, 50, 1000);
    const auto page_share = [](const LayerSeparation &layers, const cv::Rect &area) {
        return (cv::countNonZero(layers.labels(area) == static_cast<int>(Layer::Page)) +
                cv::countNonZero(layers.labels(area) == static_cast<int>(Layer::Printed))) /
               double(area.area());
    };
    require(page_share(separateLayers(removed, 0), strip) > .5,
            "the layers keep a page from its strip without a fold");
    const auto moved_layers = separateLayers(moved, 0);
    require(page_share(moved_layers, inside) < .1 &&
                moved_layers.diagnostics.at("folds").at(0).value("user", false),
            "the layers do not keep to a fold the user moved");

    const auto session = folder / "own-folds.dewarper";
    saveSession(session, moved);
    const auto restored = loadSession(session);
    require(restored.pages[0].folds && restored.pages[0].folds->size() == 1 &&
                restored.pages[0].folds->front().fold.points == own[0].fold.points &&
                restored.pages[0].folds->front().page_side == own[0].page_side &&
                paperSpan(restored) == paperSpan(moved),
            "a page's own folds did not round-trip");
    const auto plain = folder / "found-folds.dewarper";
    saveSession(plain, document);
    require(!readProjectJson(plain).at("pages").at(0).contains("folds") &&
                !loadSession(plain).pages[0].folds,
            "a page without folds of its own saved some");
    Project project;
    RenderOptions tight;
    tight.crop = "tight";
    project.images.push_back({std::make_shared<Document>(moved), tight, 0});
    const auto project_path = folder / "own-folds-project.dewarper";
    saveProject(project_path, project);
    const auto reopened = loadProject(project_path);
    const auto output = folder / "own-folds.tif";
    exportProjectImage(reopened.images.at(0), output);
    const cv::Mat exported = cv::imread(output.string(), cv::IMREAD_UNCHANGED);
    const auto expected = planCanvas(moved, 0, tight).size;
    require(exported.size() == expected && expected != planCanvas(document, 0, tight).size,
            "the project's export does not end at the page's own fold");
    ProjectImage image(std::make_shared<Document>(moved));
    auto options = image.analysisOptions(0);
    options.crinkled = true;
    reanalyzeProjectPage(image, 0, options);
    require(image.document->pages[0].folds &&
                image.document->pages[0].folds->front().fold.points == own[0].fold.points,
            "a new analysis of the page lost its own folds");
    options.orientation = options.orientation ? std::nullopt : std::optional<int>(0);
    reanalyzeProjectPage(image, 0, options);
    require(!image.document->pages[0].folds,
            "a page's own folds were kept through a change of orientation");
}

void checkCustomCropsIgnoreFolds(const Document &document) {
    const auto at = [&](double x, double y) { return sourceToPage(document, 0, {x, y}); };
    auto custom = document;
    const auto low = at(100, 250), high = at(800, 1350);
    setCustomCrop(custom, 0, std::array<double, 4>{low.x, low.y, high.x, high.y});
    RenderOptions options;
    options.crop_background = "transparent";
    options.extra_crop_margin = 40;
    const auto render = [&](const Document &page) {
        return renderPreview(page, 0, options, {600, 900});
    };
    const auto first = render(custom);
    require(!first.canvas.page_mask.empty() && !first.alpha.empty(),
            "a custom crop has no page cut-out to compare");
    const auto same = [&](const Preview &other) {
        const auto equal = [](const cv::Mat &a, const cv::Mat &b) {
            return a.size() == b.size() && a.type() == b.type() &&
                   (a.empty() || cv::norm(a, b, cv::NORM_INF) == 0.);
        };
        return other.canvas.origin == first.canvas.origin &&
               other.canvas.size == first.canvas.size &&
               equal(other.canvas.page_mask, first.canvas.page_mask) &&
               equal(other.bgr, first.bgr) && equal(other.alpha, first.alpha);
    };
    auto moved = custom;
    movePageFold(moved, 0, 0, at(190, 800), at(290, 800));
    auto tilted = custom;
    tiltPageFold(tilted, 0, 0, at(190, 1500), at(190, 100), at(230, 100));
    auto removed = custom;
    removePageFolds(removed, 0);
    auto added = removed;
    addPageFold(added, 0, at(600, 700));
    auto reset = moved;
    resetPageFolds(reset, 0);
    for (const auto *edited : {&moved, &tilted, &removed, &added, &reset}) {
        require(edited->pages[0].custom_crop == custom.pages[0].custom_crop,
                "a fold edit changed a custom crop's rectangle");
        require(same(render(*edited)), "a fold edit changed a custom crop's output");
    }
    RenderOptions tight;
    tight.crop = "tight";
    auto automatic = document, automatic_moved = document;
    movePageFold(automatic_moved, 0, 0, at(190, 800), at(290, 800));
    require(planCanvas(automatic, 0, tight).size != planCanvas(automatic_moved, 0, tight).size,
            "a moved fold did not change the automatic crop");
}

void checkPrintPastTheMiddle(const fs::path &folder) {
    cv::Mat image(1400, 2000, CV_8UC3, cv::Scalar(60, 70, 85));
    image(cv::Rect(100, 150, 900, 1100)).setTo(cv::Scalar(212, 225, 234));
    image(cv::Rect(1000, 150, 900, 1100)).setTo(cv::Scalar(205, 218, 227));
    for (const auto &[left, right] : {std::pair(160, 780), std::pair(1040, 1830)})
        for (int top = 220; top < 1150; top += 130) {
            for (int line = 0; line < 5; ++line)
                cv::line(image, {left, top + line * 13}, {right, top + line * 13},
                         cv::Scalar::all(40), 2);
            for (int bar = 0; bar <= 4; ++bar)
                cv::line(image, {left + bar * (right - left) / 4, top},
                         {left + bar * (right - left) / 4, top + 52}, cv::Scalar::all(40), 2);
        }
    cv::ellipse(image, {850, 720}, {120, 30}, 0, 180, 360, cv::Scalar::all(35), 5, cv::LINE_AA);
    const cv::Rect past_middle(925, 685, 50, 40);
    fold(image, 1000, 150, 1250);
    grain(image, 3);
    const auto source = folder / "print-past-middle.png";
    cv::imwrite(source.string(), image);
    AnalysisOptions analysis;
    analysis.page_count = 2;
    analysis.music = true;
    analysis.crinkled = false;
    const auto document = openDocument(source, analysis);
    require(cv::countNonZero(separateLayers(document, 0).printed(past_middle)) > 150,
            "print between a page's staves and the fold was cut midway to the facing page's");
    require(cv::countNonZero(separateLayers(document, 1).printed(past_middle)) == 0,
            "print short of the fold was given to the facing page");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-folds-check";
        fs::create_directories(folder);
        checkCanonicalFoldOwnership();
        checkMeasuredArtworkSheet();
        checkInkRidgeOwnership();
        const cv::Scalar table(60, 70, 85), paper(212, 225, 234), lit_otherwise(185, 200, 214);

        cv::Mat spread(1400, 2000, CV_8UC3, table);
        spread(cv::Rect(100, 150, 900, 1100)).setTo(paper);
        spread(cv::Rect(1000, 150, 900, 1100)).setTo(paper * .97);
        text(spread, 180, 900, 260, 1180);
        text(spread, 1100, 1830, 260, 1180);
        fold(spread, 1000, 150, 1250);
        grain(spread, 3);
        cv::imwrite((folder / "spread.png").string(), spread);
        const auto spread_folds = findPageFolds(spread);
        require(foldAt(spread_folds, spread.cols, 1000) < .01,
                "the fold of an open book was not found");

        cv::Mat curved(1400, 2000, CV_8UC3, table);
        curved(cv::Rect(100, 150, 1800, 1100)).setTo(paper);
        for (int x = 800; x < 1016; ++x) {
            const double t = x < 1000 ? std::min(1., (x - 800) / 160.) : (x - 1000) / 16.;
            cv::Mat column = curved(cv::Rect(x, 150, 1, 1100));
            column *= x < 1000 ? 1. - .2 * t * t : .9 - .1 * std::cos(CV_PI * t);
        }
        text(curved, 180, 880, 260, 1180);
        text(curved, 1100, 1830, 260, 1180);
        grain(curved, 11);
        cv::imwrite((folder / "curved-spread.png").string(), curved);
        const auto curved_folds = findPageFolds(curved);
        require(foldAt(curved_folds, curved.cols, 1000) < .01,
                "the fold of a page curving down into it was not found");

        cv::Mat single(1600, 1150, CV_8UC3, table);
        single(cv::Rect(40, 60, 150, 1480)).setTo(lit_otherwise);
        single(cv::Rect(190, 100, 900, 1400)).setTo(paper);
        text(single, 45, 185, 200, 1450);
        text(single, 290, 1010, 220, 1420);
        fold(single, 190, 60, 1540);
        grain(single, 5);
        const auto single_folds = findPageFolds(single);
        require(foldAt(single_folds, single.cols, 190) < .01,
                "the seam before a facing page's strip was not found");
        const auto source = folder / "facing-strip.png";
        cv::imwrite(source.string(), single);
        AnalysisOptions analysis;
        analysis.page_count = 1;
        analysis.music = false;
        analysis.crinkled = false;
        const auto document = openDocument(source, analysis);
        const auto layers = separateLayers(document, 0);
        const cv::Rect strip(60, 300, 110, 1000);
        const double strip_page =
            cv::countNonZero(layers.labels(strip) == static_cast<int>(Layer::Page)) +
            cv::countNonZero(layers.labels(strip) == static_cast<int>(Layer::Printed));
        require(strip_page < .02 * strip.area(),
                "the facing page's strip, beyond the fold, was taken for the page");
        require(cv::countNonZero(layers.labels(cv::Rect(400, 400, 500, 800)) ==
                                 static_cast<int>(Layer::Foreground)) == 0,
                "the page itself was cut at its fold");
        cv::Mat excluded = cv::Mat::zeros(layers.labels.size(), CV_8U);
        for (const auto &bound : pageFolds(document, 0))
            cv::fillPoly(excluded,
                         std::vector<std::vector<cv::Point>>{beyondFold(bound, excluded.size())},
                         255);
        require(cv::countNonZero(excluded) > 0 &&
                    cv::countNonZero(layers.printed & excluded) == 0 &&
                    cv::countNonZero(layers.handwriting & excluded) == 0 &&
                    cv::countNonZero(layers.ambiguous_print & excluded) == 0,
                "Layer classification leaked across an accepted fold at analysis resolution");
        checkOwnFolds(folder, document);
        checkCustomCropsIgnoreFolds(document);
        checkPrintPastTheMiddle(folder);

        cv::Mat fading(1600, 1150, CV_8UC3, table);
        for (int y = 60; y < 1540; ++y) {
            const double light = .82 + .18 * std::min(1., (y - 60) / (.85 * 1480));
            fading(cv::Rect(40, y, 150, 1)).setTo(cv::Scalar(180, 222, 250) * light);
        }
        fading(cv::Rect(190, 100, 900, 1400)).setTo(paper);
        text(fading, 290, 1010, 220, 1420);
        fold(fading, 190, 60, 1540, .85);
        grain(fading, 5);
        cv::imwrite((folder / "fading-strip.png").string(), fading);
        const auto fading_folds = findPageFolds(fading);
        require(foldAt(fading_folds, fading.cols, 190) < .01,
                "the seam before a facing page's strip, fading out at one end, was not found");

        const auto booklet = [&](bool facing_print) {
            cv::Mat image(1600, 1150, CV_8UC3, table);
            image(cv::Rect(60, 100, 1030, 1400)).setTo(paper);
            for (int y = 100; y < 1500; ++y) {
                const double along = (y - 100) / 1400.;
                const double strength = std::clamp(std::min(along, 1. - along) / .12, 0., 1.);
                for (int x = 790; x < 1090; ++x) {
                    cv::Mat pixel = image(cv::Rect(x, y, 1, 1));
                    pixel *= 1. - .08 * strength * std::min(1., (x - 790) / 8.);
                }
            }
            for (int staff = 0; staff < 11; ++staff)
                for (int line = 0; line < 5; ++line)
                    cv::line(image, {120, 190 + staff * 115 + line * 12},
                             {770, 190 + staff * 115 + line * 12}, cv::Scalar::all(40), 2);
            if (facing_print)
                for (int staff = 0; staff < 16; ++staff)
                    for (int line = 0; line < 5; ++line)
                        cv::line(image, {800, 170 + staff * 80 + line * 8},
                                 {1080, 195 + staff * 80 + line * 8}, cv::Scalar::all(40), 2);
            grain(image, 13);
            return image;
        };
        const auto raised = booklet(true);
        cv::imwrite((folder / "raised-facing-page.png").string(), raised);
        const auto raised_folds = findPageFolds(raised);
        require(foldAt(raised_folds, raised.cols, 790) < .01,
                "the soft fold before a raised facing page, fading at both ends, was not found");
        {
            AnalysisOptions one_page;
            one_page.page_count = 1;
            one_page.crinkled = false;
            const auto booklet_document = openDocument(folder / "raised-facing-page.png", one_page);
            const auto bounds = pageFolds(booklet_document, 0);
            require(bounds.size() == 1 && bounds[0].page_side == -1,
                    "the soft fold before a raised facing page does not bound the page");
            const double scale = booklet_document.analysis_scale;
            const auto projection = detail::preparedProjection(booklet_document, 0);
            for (const bool layer_crops : {false, true})
                for (const auto mode : {"tight", "content"}) {
                    RenderOptions options;
                    options.crop = mode;
                    options.layer_crops = layer_crops;
                    const auto canvas = planCanvas(booklet_document, 0, options);
                    const auto &bounds_flat = canvas.crop.at("bounds_flat");
                    const double right = projection
                                             ->forward({bounds_flat[1][0].get<double>(),
                                                        (bounds_flat[0][1].get<double>() +
                                                         bounds_flat[1][1].get<double>()) /
                                                            2.})
                                             .x /
                                         scale;
                    const double most = std::string(mode) == "tight" ? 800. : 785.;
                    require(right <= most && right >= 740.,
                            std::string(layer_crops ? "the layer " : "the ") + mode +
                                " crop does not end at the soft fold: " + std::to_string(right));
                }
        }
        const auto shadowed = booklet(false);
        cv::imwrite((folder / "shadow-edge.png").string(), shadowed);
        require(foldAt(findPageFolds(shadowed), shadowed.cols, 790) > .01,
                "a shadow's edge on a page, with no print ending at it, was taken for a fold");

        cv::Mat score(1600, 1150, CV_8UC3, table);
        score(cv::Rect(80, 60, 990, 1480)).setTo(paper);
        for (int staff = 0; staff < 12; ++staff)
            for (int line = 0; line < 5; ++line)
                cv::line(score, {150, 140 + staff * 115 + line * 12},
                         {1000, 140 + staff * 115 + line * 12}, cv::Scalar::all(40), 2);
        for (int x = 150; x <= 1000; x += 170)
            cv::line(score, {x, 140}, {x, 140 + 11 * 115 + 48}, cv::Scalar::all(40), 3);
        grain(score, 7);
        cv::imwrite((folder / "score.png").string(), score);
        const auto score_folds = findPageFolds(score);
        for (int x = 150; x <= 1000; x += 170)
            require(foldAt(score_folds, score.cols, x) > .01,
                    "a printed barline was taken for a fold");

        cv::Mat facing(1400, 2000, CV_8UC3, table);
        facing(cv::Rect(100, 150, 900, 1100)).setTo(paper * .8);
        facing(cv::Rect(1000, 150, 900, 1100)).setTo(paper);
        for (int staff = 0; staff < 8; ++staff) {
            const int top = 230 + staff * 125;
            for (int line = 0; line < 5; ++line) {
                cv::line(facing, {160, top + line * 12}, {992, top + line * 12},
                         cv::Scalar::all(40), 2);
                cv::line(facing, {1008, top + line * 12}, {1840, top + line * 12},
                         cv::Scalar::all(40), 2);
            }
            cv::line(facing, {992, top}, {992, top + 48}, cv::Scalar::all(40), 3);
            cv::line(facing, {1008, top}, {1008, top + 48}, cv::Scalar::all(40), 3);
        }
        grain(facing, 13);
        cv::imwrite((folder / "facing-music.png").string(), facing);
        require(foldAt(findPageFolds(facing), facing.cols, 1000) < .005,
                "the fold between facing pages of music was not found");

        const auto facing_staves = [&](const cv::Scalar &left_paper, int left, int left_end) {
            cv::Mat pages(1400, 2000, CV_8UC3, table);
            pages(cv::Rect(left, 150, 1000 - left, 1100)).setTo(left_paper);
            pages(cv::Rect(1000, 150, 900, 1100)).setTo(paper);
            for (int staff = 0; staff < 8; ++staff)
                for (int line = 0; line < 5; ++line) {
                    const int y = 230 + staff * 125 + line * 12;
                    cv::line(pages, {left + 60, y}, {left_end, y}, cv::Scalar::all(40), 3);
                    cv::line(pages, {1012, y}, {1840, y}, cv::Scalar::all(40), 3);
                }
            return pages;
        };
        cv::Mat reaching = facing_staves(paper * .8, 100, 997);
        grain(reaching, 14);
        cv::imwrite((folder / "facing-music-reaching.png").string(), reaching);
        require(foldAt(findPageFolds(reaching), reaching.cols, 1000) < .005,
                "the fold that a facing page's staves reach was not found");
        cv::Mat alike = facing_staves({190, 222, 245}, 600, 988);
        fold(alike, 1000, 150, 1250);
        grain(alike, 15);
        cv::imwrite((folder / "facing-music-alike.png").string(), alike);
        require(foldAt(findPageFolds(alike), alike.cols, 1000) < .005,
                "the fold between facing pages of music of like brightness was not found");

        cv::Mat labelled = facing_staves(paper * .8, 100, 960);
        const std::array label_rows{360, 860};
        for (const int y : label_rows)
            for (const int x : {990, 1002})
                cv::circle(labelled, {x, y + 7}, 6, cv::Scalar::all(40), 2, cv::LINE_AA);
        for (int staff = 0; staff < 8; staff += 2)
            cv::line(labelled, {1013, 230 + staff * 125}, {1013, 403 + staff * 125},
                     cv::Scalar::all(40), 4);
        grain(labelled, 16);
        cv::imwrite((folder / "facing-music-labelled.png").string(), labelled);
        const auto labelled_folds = findPageFolds(labelled);
        require(foldAt(labelled_folds, labelled.cols, 1000) < .01,
                "the fold beside a facing page's labels was not found");
        for (const auto &found : labelled_folds)
            for (const int y : label_rows) {
                const double x = -found.offset({0., y + 7.});
                require(x < 982., "a fold cut the labels at a facing page's inner edge");
            }

        cv::Mat banded(1600, 1150, CV_8UC3, table);
        banded(cv::Rect(40, 60, 150, 1480)).setTo(lit_otherwise);
        banded(cv::Rect(190, 100, 900, 1400)).setTo(paper);
        for (int x = 190; x < 204; ++x)
            banded(cv::Rect(x, 100, 1, 1400)) *= .8 + .2 * (x - 190) / 14.;
        banded(cv::Rect(198, 700, 892, 90)).setTo(paper);
        text(banded, 290, 1010, 220, 1420);
        grain(banded, 17);
        cv::imwrite((folder / "banded-seam.png").string(), banded);
        const auto banded_folds = findPageFolds(banded);
        require(foldAt(banded_folds, banded.cols, 190) < .01,
                "the seam beside a shadowed band was not found");
        for (const auto &found : banded_folds)
            if (std::abs(found.points[found.points.size() / 2].x - 190) < .01 * banded.cols)
                for (const auto &point : found.points)
                    require(point.y < 120 || point.y > 1480 || std::abs(point.x - 190) <= 4,
                            "a seam left its edge for a stretch of its shadow's");

        std::cout << "page fold checks passed (" << spread_folds.size() << ", "
                  << curved_folds.size() << ", " << single_folds.size() << ", "
                  << fading_folds.size() << ", " << raised_folds.size() << ", "
                  << score_folds.size() << " folds)\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "page fold check failed: " << error.what() << '\n';
        return 1;
    }
}
