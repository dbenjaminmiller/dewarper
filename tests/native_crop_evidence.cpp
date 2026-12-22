#include "../src/crop_arbiter.hpp"
#include "../src/crop_models.hpp"
#include "../src/pipeline_internal.hpp"
#include <opencv2/imgproc.hpp>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <thread>

using namespace dewarper::detail;

namespace {
int failures = 0;
void check(bool condition, const std::string &what) {
    if (!condition) {
        ++failures;
        std::cerr << "FAILED: " << what << '\n';
    }
}

EvidenceView testView(const cv::Rect &page) {
    EvidenceView view;
    view.grid.origin = {0., 0.};
    view.grid.ppu = 100.;
    view.grid.size = {400, 500};
    view.bgr = cv::Mat(view.grid.size, CV_8UC3, cv::Scalar(60, 60, 60));
    view.bgr(page).setTo(cv::Scalar(220, 220, 220));
    view.photo = cv::Mat(view.grid.size, CV_8U, cv::Scalar(255));
    view.engines_box = page;
    cv::Mat gray;
    cv::cvtColor(view.bgr, gray, cv::COLOR_BGR2GRAY);
    cv::morphologyEx(gray, view.closed, cv::MORPH_CLOSE, cv::Mat::ones(5, 5, CV_8U));
    view.marks = cv::Mat::zeros(view.grid.size, CV_8U);
    return view;
}
std::vector<cv::Point2d> rectangle(double x0, double y0, double x1, double y1) {
    return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
}
EvidenceView whitePage(cv::Size size) {
    EvidenceView view;
    view.grid.origin = {0., 0.};
    view.grid.ppu = 100.;
    view.grid.size = size;
    view.bgr = cv::Mat(size, CV_8UC3, cv::Scalar(255, 255, 255));
    view.photo = cv::Mat(size, CV_8U, cv::Scalar(255));
    view.engines_box = {0, 0, size.width, size.height};
    return view;
}
void printInk(EvidenceView &view, const cv::Mat &ink) {
    view.bgr.setTo(cv::Scalar(0, 0, 0), ink);
    cv::Mat gray;
    cv::cvtColor(view.bgr, gray, cv::COLOR_BGR2GRAY);
    cv::morphologyEx(gray, view.closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {7, 7}));
    cv::Mat contrast;
    cv::subtract(view.closed, gray, contrast);
    view.marks = (contrast > 32) & view.photo;
}

void staffLimits() {
    const cv::Rect2d crop(1., 1., 5., 7.);
    const cv::Rect2d sheet(0., 0., 7., 9.);
    std::vector<cv::Rect2d> rows;
    for (int i = 0; i < 10; ++i)
        rows.emplace_back(1.2, .7 + .7 * i, 4.3, .22);
    const auto top = staffCropLimits(crop, sheet, rows, {}, false);
    check(top.size() == 1 && top[0].side == CropSide::Top && top[0].to < .7,
          "Content lost a top staff separated by a blank gap");
    rows[0].y = 1.1;
    rows.front().width = 5.4;
    check(staffCropLimits(crop, sheet, rows, {}, true).empty(),
          "An isolated endpoint widened the music page");
    rows.back().width = 5.42;
    const auto right = staffCropLimits(crop, sheet, rows, {}, true);
    check(right.size() == 1 && right[0].side == CropSide::Right && right[0].to > 6.62 &&
              right[0].to <= 7.,
          "Two matching staff ends were cut at a double bar");
    check(staffCropLimits(crop, sheet, rows, CropSide::Right, false).empty(),
          "Staff ends extended a crop through the gutter");
    auto view = whitePage({700, 900});
    view.bgr.colRange(600, 700).setTo(cv::Scalar(70, 112, 173));
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    printInk(view, ink);
    check(staffCropLimits(crop, sheet, rows, {}, true, view).empty(),
          "A projected staff endpoint pulled the backing into a tight crop");
    for (int y : {112, 182})
        for (int i = 0; i < 5; ++i)
            cv::line(ink, {120, y + i * 5}, {662, y + i * 5}, 255, 2);
    printInk(view, ink);
    check(staffCropLimits(crop, sheet, rows, {}, true, view).size() == 1,
          "A dark strip hid the end of printed music");
    rows.front().width = 4.3;
    rows.back().width = 4.82;
    view = whitePage({700, 900});
    ink.setTo(0);
    for (int line = 0; line < 5; ++line)
        cv::line(ink, {130, 700 + line * 5}, {602, 700 + line * 5}, 255);
    printInk(view, ink);
    const auto near_fold = staffCropLimits(crop, sheet, rows, CropSide::Right, true, view);
    check(near_fold.size() == 1 && near_fold.front().to > 6.02 && near_fold.front().to < 6.06,
          "Verified rules were clipped just before the fold");
    for (auto &row : rows)
        row.width = 4.79;
    rows.back().width = 4.84;
    const auto soft = staffCropLimits(crop, sheet, rows, CropSide::Right, false, view);
    check(soft.size() == 1 && soft.front().to > 6.04,
          "The opening lines near a soft fold lost their ends");
    view.marks.setTo(0);
    check(staffCropLimits(crop, sheet, rows, CropSide::Right, true, view).empty(),
          "An unsupported endpoint reached across the fold");
    for (auto &row : rows)
        row.width = 4.3;
    rows.back().y = 7.79;
    const auto bottom = staffCropLimits(crop, sheet, rows, {}, true);
    check(bottom.size() == 1 && bottom[0].side == CropSide::Bottom && bottom[0].to > 8.01,
          "The bottom rule was cut by the page crop");
    rows.back().width = 1.45;
    check(!staffCropLimits(crop, sheet, rows, {}, true).empty(),
          "A short final staff was discarded");
    rows.back().width = 4.3;
    rows.back().x = 5.8;
    check(staffCropLimits(crop, sheet, rows, {}, true).empty(),
          "A staff on a different page moved the crop");
}

void outerMarks() {
    auto view = whitePage({900, 1000});
    const cv::Rect2d crop(1., 1., 6., 8.), sheet(0., 0., 9., 10.);
    std::vector<cv::Rect2d> rows;
    for (int i = 0; i < 7; ++i)
        rows.emplace_back(1.2, 1.4 + 1.14 * i, 5.7, .4);
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    cv::rectangle(ink, cv::Rect(186, 86, 9, 18), 255, 1);
    cv::rectangle(ink, cv::Rect(261, 901, 10, 12), 255, 1);
    cv::rectangle(ink, cv::Rect(295, 955, 15, 16), 255, 1);
    ink(cv::Rect(412, 82, 2, 2)).setTo(255);
    printInk(view, ink);
    for (bool tight : {true, false}) {
        const auto result = staffCropLimits(crop, sheet, rows, {}, tight, view);
        check(result.size() == 2 && result.front().side == CropSide::Top &&
                  result.front().to < .86 && result.front().to > .8 &&
                  result.back().side == CropSide::Bottom && result.back().to > 9.13 &&
                  result.back().to < 9.25,
              "Outer notes were clipped or unrelated marks were included");
    }
    view = whitePage({900, 1000});
    ink.setTo(0);
    cv::ellipse(ink, {325, 105}, {114, 20}, 0., 180., 360., 255, 2);
    printInk(view, ink);
    const auto slur = staffCropLimits(crop, sheet, rows, {}, true, view);
    check(slur.size() == 1 && slur.front().side == CropSide::Top && slur.front().to < .85 &&
              slur.front().to > .75,
          "The arc above the opening staff was clipped");
    cv::rectangle(ink, cv::Rect(95, 44, 11, 18), 255, 2);
    printInk(view, ink);
    for (bool tight : {true, false}) {
        const auto folio = staffCropLimits(crop, sheet, rows, {}, tight, view);
        check(folio.size() == 1 && folio.front().side == CropSide::Top && folio.front().to < .44 &&
                  folio.front().to > .35,
              "The page number aligned with the opening staff was clipped");
    }
    view.closed.rowRange(0, 43).setTo(50);
    const auto backing = staffCropLimits(crop, sheet, rows, {}, true, view);
    check(backing.size() == 1 && !slur.empty() && backing.front().to == slur.front().to,
          "A mark on the backing moved the top crop");
}

void projectedText() {
    auto view = whitePage({900, 1000});
    const cv::Rect2d crop(1.6, 1., 5., 8.), sheet(0., 0., 9., 10.);
    std::vector<std::array<cv::Point2d, 2>> rows;
    rows.push_back({cv::Point2d(1.23, 2.19), cv::Point2d(3.6, 2.19)});
    check(!projectedPrint(view, crop, sheet, rows), "A baseline alone cannot extend the crop");
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    cv::putText(ink, "CONCERT", {104, 220}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar(255), 3);
    printInk(view, ink);
    const auto shown = projectedPrint(view, crop, sheet, rows);
    check(shown && shown->x < 1.15, "The crop includes the opening letter of a confirmed row");
    auto paper = whitePage({1400, 1800});
    cv::Mat title = cv::Mat::zeros(paper.grid.size, CV_8U);
    cv::putText(title, "SOLOS", {420, 315}, cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar(255), 2);
    cv::putText(title, "VOICE", {420, 390}, cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar(255), 2);
    cv::line(title, {420, 320}, {490, 320}, cv::Scalar(255), 2);
    printInk(paper, title);
    const cv::Rect2d body(1., 4.5, 10., 10.), leaf(0., 0., 14., 18.);
    const std::vector<std::array<cv::Point2d, 2>> labels = {
        {cv::Point2d(4.14, 3.90), cv::Point2d(5.18, 3.90)}};
    const auto protected_title = projectedPrint(paper, body, leaf, labels);
    check(protected_title && protected_title->y < 3.02,
          "A nearby underlined heading above a verified row remains visible");
    rows.front()[1].y = 2.9;
    check(!projectedPrint(view, crop, sheet, rows),
          "A tilted mark cannot confirm a horizontal row");
    rows.front()[0].y = 2.9;
    check(!projectedPrint(view, crop, sheet, rows), "A displaced baseline cannot confirm a row");
}

void marginText() {
    auto view = whitePage({900, 1000});
    const cv::Rect2d crop(1., 1., 6., 8.), sheet(0., 0., 9., 10.);
    std::vector<cv::Rect2d> rows;
    for (int i = 0; i < 7; ++i)
        rows.emplace_back(2.4, 1.5 + 1.1 * i, 4.4, .4);
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    for (int i = 0; i < 2; ++i) {
        cv::putText(ink, "Solo", {82, 457 + i * 30}, cv::FONT_HERSHEY_SIMPLEX, .65, cv::Scalar(255),
                    2);
        printInk(view, ink);
        const auto limits = staffCropLimits(crop, sheet, rows, {}, true, view);
        if (!i)
            check(limits.empty(), "A lone marginal mark changed the boundary");
        else
            check(limits.size() == 1 && limits[0].side == CropSide::Left && limits[0].to < .85,
                  "Repeated lettering was cropped in the left margin");
    }
}

void incompleteStaff() {
    auto view = whitePage({900, 1000});
    const cv::Rect2d crop(1., 1., 6., 8.), sheet(0., 0., 9., 10.);
    std::vector<cv::Rect2d> rows;
    for (int i = 0; i < 7; ++i)
        rows.emplace_back(1.2, 1.4 + 1.1 * i, 5.7, .4);
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    for (int i = 0; i < 3; ++i) {
        cv::line(ink, {120, 68 + i * 10}, {684, 68 + i * 10}, 255);
        printInk(view, ink);
        const auto result = staffCropLimits(crop, sheet, rows, {}, true, view);
        if (i < 2)
            check(result.empty(), "A single or double border was treated as a staff");
        else
            check(result.size() == 1 && result[0].side == CropSide::Top && result[0].to < .68 &&
                      result[0].to > .59,
                  "Partial staff above fitted systems was cut");
    }
}

void isolatedEnd() {
    auto view = whitePage({900, 1000});
    const cv::Rect2d crop(1., 1., 6., 8.);
    const cv::Rect2d sheet(0., 0., 9., 10.);
    std::vector<cv::Rect2d> rows;
    for (int i = 0; i < 7; ++i)
        rows.emplace_back(1.2, 1.4 + i, 5.7, .4);
    rows[3].width = 6.6;
    for (bool light : {false, true}) {
        view.bgr.setTo(cv::Scalar::all(light ? 57 : 237));
        view.marks = cv::Mat::zeros(view.grid.size, CV_8U);
        for (int i = 0; i < 5; ++i)
            view.bgr(cv::Rect(120, 439 + i * 10, 661, 3)).setTo(cv::Scalar::all(light ? 205 : 40));
        const auto extended = staffCropLimits(crop, sheet, rows, {}, true, view);
        const auto content = staffCropLimits(crop, sheet, rows, {}, false, view);
        check(content.size() == 1 && content.front().to > 7.8, "Content lost an isolated bar");
        check(extended.size() == 1 && extended.front().side == CropSide::Right &&
                  extended.front().to > 7.8,
              "A continuous staff was clipped beyond the other ends");
        view.bgr(cv::Rect(712, 430, 10, 65)).setTo(cv::Scalar::all(light ? 57 : 237));
        check(staffCropLimits(crop, sheet, rows, {}, true, view).empty(),
              "A blank gutter joined two separate staves");
    }
}

void instrumentNames() {
    auto view = whitePage({700, 900});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    const cv::Rect2d crop(1.1, .5, 5.1, 7.5);
    const cv::Rect2d sheet(0., 0., 7., 9.);
    std::vector<cv::Rect2d> rows;
    for (int i = 0; i < 8; ++i) {
        const int top = 100 + i * 85;
        rows.emplace_back(1.15, top / 100., 4.65, .34);
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(115, top + 8 * line, 465, 2)).setTo(255);
        cv::putText(ink, "Vln", {69, top + 22}, cv::FONT_HERSHEY_SIMPLEX, .5, cv::Scalar(255), 1);
    }
    printInk(view, ink);
    const auto left = staffCropLimits(crop, sheet, rows, {}, true, view);
    check(left.size() == 1 && left.front().side == CropSide::Left && left.front().to < .69 &&
              left.front().to > .5,
          "Tight crop lost the instrument labels");
    view.marks.rowRange(170, 900).setTo(0);
    check(staffCropLimits(crop, sheet, rows, {}, true, view).empty(),
          "A stray word moved the side of a score");
    ink(cv::Rect(108, 100, 6, 630)).setTo(255);
    printInk(view, ink);
    const auto opening = staffCropLimits(crop, sheet, rows, {}, true, view);
    check(opening.size() == 1 && opening.front().to < .69,
          "An opening bar line hid the instrument names");
    view = whitePage({700, 900});
    ink.setTo(0);
    cv::ellipse(ink, {113, 147}, {9, 57}, 0., 92., 268., 255, 2);
    printInk(view, ink);
    const auto bracket = staffCropLimits(crop, sheet, rows, {}, true, view);
    check(bracket.size() == 1 && bracket.front().to < 1.04, "The crop cut the opening brace");
}

void sharedInstrumentNames() {
    auto view = whitePage({700, 900});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    const cv::Rect2d crop(1.3, .5, 5.1, 7.5);
    const cv::Rect2d sheet(0., 0., 7., 9.);
    std::vector<cv::Rect2d> rows;
    for (int i = 0; i < 8; ++i) {
        const int top = 100 + i * 85;
        rows.emplace_back(1.45, top / 100., 4.65, .34);
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(145, top + 8 * line, 465, 2)).setTo(255);
        if (i % 2 == 0)
            cv::putText(ink, "Harp", {78, top + 65}, cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(255),
                        2);
    }
    printInk(view, ink);
    for (bool tight : {true, false}) {
        const auto limits = staffCropLimits(crop, sheet, rows, {}, tight, view);
        check(limits.size() == 1 && limits[0].side == CropSide::Left && limits[0].to < .78 &&
                  limits[0].to > .6,
              "The crop cut names between paired staves");
        check(staffCropLimits(crop, sheet, rows, CropSide::Left, tight, view).empty(),
              "A label on the facing page widened the crop");
    }
    view.marks.rowRange(200, 900).setTo(0);
    check(staffCropLimits(crop, sheet, rows, {}, false, view).empty(),
          "A single marginal word became a column of labels");
}

void shortPrintedLine() {
    auto view = whitePage({700, 900});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    inputs.page = inputs.paper = rectangle(0., 0., 6.99, 8.99);
    for (int top : {100, 300, 500, 740}) {
        inputs.staves.emplace_back(1., top / 100., 5., .32);
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(100, top + 8 * line, 500, 2)).setTo(255);
    }
    for (int i = 0; i < 5; ++i)
        cv::putText(ink, std::to_string(i + 3), {310 + 16 * i, 894}, cv::FONT_HERSHEY_SIMPLEX, .66,
                    cv::Scalar(255), 2);
    printInk(view, ink);
    const auto checks = checkContent(view, {}, {0., 0., 6.99, 8.99}, inputs, {});
    check(checks.report.value("text_lines", 0) > 0, "The plate number was not recognized");
    for (const auto &correction : checks.corrections)
        if (correction.side == CropSide::Bottom)
            check(correction.to >= 8.95, "The bottom crop cut the plate number");
}

void modelStaffEdges() {
    auto view = whitePage({700, 900});
    printInk(view, cv::Mat::zeros(view.grid.size, CV_8U));
    ContentInputs inputs;
    inputs.page = inputs.paper = rectangle(.05, .05, 6.95, 8.95);
    for (int i = 0; i < 10; ++i)
        inputs.staves.emplace_back(1., .6 + .8 * i, 5., .24);
    const cv::Rect2d crop(.9, .3, 5.2, 8.);
    Evidence aligner;
    aligner.available = true;
    aligner.source = "docaligner";
    aligner.report["least_peak"] = .9;
    Evidence sam;
    sam.available = true;
    sam.source = "sam2";
    RegionEvidence page;
    page.kind = "page";
    page.mask = cv::Mat::zeros(view.grid.size, CV_8U);
    page.mask(cv::Rect(10, 177, 680, 715)).setTo(255);
    sam.regions.push_back(page);
    const auto clipped = checkContent(view, {}, crop, inputs, {aligner, sam});
    check(clipped.report.value("model_sure", false) &&
              clipped.report.value("region", "") == "SAM 2's page",
          "The partial model page did not exercise the content trim");
    for (const auto &c : clipped.corrections)
        check(c.side != CropSide::Top || c.to <= .6,
              "A partial page mask cut off the first system");
    const auto extends = [&]() {
        const auto checks = checkContent(view, {}, crop, inputs, {});
        return std::any_of(checks.corrections.begin(), checks.corrections.end(),
                           [](const auto &c) { return c.side == CropSide::Right && c.to > 6.4; });
    };
    inputs.staves[4].width = 5.5;
    check(!extends(), "One stray staff trace pulled the crop across the gutter");
    inputs.staves[5].width = 5.5;
    check(extends(), "Repeated staff ends could not extend the crop");
}

void profiles() {
    cv::Mat mask = cv::Mat::zeros(10, 20, CV_8U);
    mask(cv::Rect(3, 2, 10, 5)).setTo(255);
    const auto left = sideProfile(mask, CropSide::Left), right = sideProfile(mask, CropSide::Right),
               top = sideProfile(mask, CropSide::Top), bottom = sideProfile(mask, CropSide::Bottom);
    check(left.size() == 10 && left[4] == 3.f && std::isnan(left[0]), "left profile");
    check(right[4] == 13.f, "right profile: just past the last pixel");
    check(top.size() == 20 && top[5] == 2.f && std::isnan(top[0]), "top profile");
    check(bottom[5] == 7.f, "bottom profile: just past the last pixel");
}

void coverBorders() {
    auto view = testView({40, 40, 320, 420});
    CheckInputs inputs;
    inputs.page = rectangle(.96, .44, 3.04, 4.);
    inputs.clipped_cover = true;
    const cv::Rect2d box(.96, .44, 2.08, 3.56);
    const auto outline = rectangle(.4, .4, 3.6, 4.6);
    auto doc = outlineEvidence("docaligner", outline, view.grid, .9, "");
    const auto sam = outlineEvidence("sam2", outline, view.grid, .9, "");
    doc.report["least_peak"] = .84;
    const auto count = [&] { return checkCrop(view, box, inputs, {doc, sam}).corrections.size(); };
    check(!count(), "two models enlarged an empty margin");
    for (int x : {48, 80, 310, 342})
        cv::rectangle(view.bgr, {x, 160, 11, 220}, cv::Scalar(90, 48, 30), cv::FILLED);
    check(count() >= 3, "matching bands on a printed cover were clipped");
    doc.report["least_peak"] = .58;
    check(!count(), "an uncertain model recovered a printed cover");
    doc.report["least_peak"] = .84;
    view.bgr.colRange(308, 360).setTo(cv::Scalar::all(220));
    check(!count(), "an unmatched border widened a cover");
}

void narrowText() {
    auto view = testView({45, 40, 310, 420});
    CheckInputs inputs;
    inputs.page = rectangle(1.1, .4, 2.9, 4.6);
    const cv::Rect2d box(1.1, .4, 1.8, 4.2);
    const auto outline = rectangle(.45, 2., 3.55, 4.6);
    auto doc = outlineEvidence("docaligner", outline, view.grid, .9, "");
    const auto sam = outlineEvidence("sam2", outline, view.grid, .9, "");
    doc.report["least_peak"] = .84;
    const auto count = [&] { return checkCrop(view, box, inputs, {doc, sam}).corrections.size(); };
    for (int y = 212; y < 367; y += 18)
        for (int x = 75; x < 240; x += 5)
            cv::rectangle(view.marks, {x, y, 2, 6}, 255, cv::FILLED);
    check(!count(), "unrelated paper across a clear margin widened the crop");
    for (int y = 212; y < 367; y += 18)
        for (int x = 240; x < 325; x += 5)
            cv::rectangle(view.marks, {x, y, 2, 6}, 255, cv::FILLED);
    check(count() == 2, "narrow crop clipped both ends of the text");
    inputs.folds_bound_page = true;
    check(!count(), "widened text across a fold");
    inputs.folds_bound_page = false;
    inputs.staves.push_back({1.3, 2.4, 1.4, .16});
    check(!count(), "text changed the width of a music page");
}

void isolatedSheets() {
    const auto fits = [](const std::vector<cv::Point2d> &points, const cv::Rect &target) {
        if (points.empty())
            return false;
        cv::Point2d low = points.front(), high = low;
        for (auto p : points) {
            low.x = std::min(low.x, p.x);
            low.y = std::min(low.y, p.y);
            high.x = std::max(high.x, p.x);
            high.y = std::max(high.y, p.y);
        }
        return cv::norm(low - cv::Point2d(target.tl())) < 5. &&
               cv::norm(high - cv::Point2d(target.br())) < 5.;
    };
    for (const bool scan : {false, true}) {
        dewarper::Document document;
        document.pages.emplace_back();
        auto &gray = document.gray;
        gray = cv::Mat(1500, 1160, CV_8U, cv::Scalar(86));
        const cv::Rect page =
            scan ? cv::Rect(0, 0, gray.cols, gray.rows) : cv::Rect(88, 105, 963, 1308);
        gray(page).setTo(scan ? 255 : 231);
        const auto mark = [&](const cv::Rect &r) { gray(r + page.tl()).setTo(scan ? 0 : 18); };
        for (int y = 200; y <= 980; y += 195) {
            for (int i = 0; i < 5; ++i)
                mark({170, y + 10 * i, 704, 2});
            for (int x = 60; x < 145; x += 16)
                mark({x, y + 10, 9, 22});
        }
        mark({840, 58, 11, 17});
        mark({462, 1210, 9, 14});
        if (!scan) {
            gray(cv::Rect(page.br().x + 12, page.y, 60, page.height)).setTo(218);
            for (int y = 250; y < 1120; y += 104)
                gray(cv::Rect(page.br().x + 26, y, 40, 4)).setTo(22);
            for (int x = 0; x < 160; ++x)
                gray(page).col(x) *= .68 + .002 * x;
        }
        cv::cvtColor(gray, document.image.bgr, cv::COLOR_GRAY2BGR);
        document.analysis_bgr = document.image.bgr;
        const auto paper = measureCropPaper(document, 0, {});
        check(fits(paper.boundary, page), "a flat sheet ends at its own edges");
        check(fits(paper.content_boundary, cv::Rect(60, 58, 814, 1166) + page.tl()),
              "labels, header and isolated folio bound print independently of paper");
        if (!scan) {
            dewarper::Document framed;
            framed.pages.emplace_back();
            framed.gray = gray.clone();
            const auto rule = page + cv::Point(29, 29) - cv::Size(58, 58);
            cv::rectangle(framed.gray, rule, cv::Scalar(17), 2);
            cv::rectangle(framed.gray, rule + cv::Point(9, 9) - cv::Size(18, 18), cv::Scalar(17),
                          2);
            cv::cvtColor(framed.gray, framed.image.bgr, cv::COLOR_GRAY2BGR);
            framed.analysis_bgr = framed.image.bgr;
            const auto cover = measureCropPaper(framed, 0, {});
            check(fits(cover.boundary, page), "a printed frame does not replace the paper edge");
            check(fits(cover.content_boundary, rule),
                  "the outer printed rule is part of the cover");
            continue;
        }
        dewarper::Document rim;
        rim.pages.emplace_back();
        rim.gray = gray.clone();
        rim.gray(cv::Rect(3, 0, gray.cols - 6, 17)).setTo(0);
        rim.gray(cv::Rect(55, 17, 145, 5)).setTo(0);
        rim.gray.at<uchar>(34, 11) = 0;
        rim.gray(cv::Rect(1134, 51, 9, 23)).setTo(0);
        rim.gray(cv::Rect(1147, 51, 10, 23)).setTo(0);
        cv::cvtColor(rim.gray, rim.image.bgr, cv::COLOR_GRAY2BGR);
        rim.analysis_bgr = rim.image.bgr;
        const auto edged = measureCropPaper(rim, 0, {});
        check(fits(edged.boundary, {0, 22, gray.cols, gray.rows - 22}),
              "a scanner rim lies outside the sheet");
        check(fits(edged.content_boundary, {60, 51, 1097, 1173}),
              "keep corner digits close to the edge without counting dust");
    }
}

void shadowAndPaperEdges() {
    for (const int scale : {1, 2, 4}) {
        auto view = whitePage({400 * scale, 500 * scale});
        view.grid.ppu *= scale;
        view.engines_box = {50 * scale, 50 * scale, 300 * scale, 400 * scale};
        CheckInputs inputs;
        inputs.page = rectangle(.5, .5, 3.5, 4.5);
        const auto outline = rectangle(.5, .68, 3.5, 4.5);
        auto doc = outlineEvidence("docaligner", outline, view.grid, .9, "");
        const auto sam = outlineEvidence("sam2", outline, view.grid, .9, "");
        doc.report["least_peak"] = .85;
        const auto corrected = [&] {
            const auto result = checkCrop(view, {.5, .5, 3., 4.}, inputs, {doc, sam});
            for (const auto &change : result.corrections)
                if (change.side == CropSide::Top)
                    return true;
            return false;
        };
        view.marks = cv::Mat::zeros(view.grid.size, CV_8U);
        for (const bool shadow : {true, false}) {
            for (int y = 0; y < view.bgr.rows; ++y) {
                const double t = double(y) / scale - 68;
                const double level = shadow ? 150 + 60 * std::tanh(t / 9.) : t < 0 ? 90 : 210;
                view.bgr.row(y).setTo(cv::Scalar::all(level));
            }
            cv::cvtColor(view.bgr, view.closed, cv::COLOR_BGR2GRAY);
            const auto plain = checkCrop(view, {.5, .5, 3., 4.}, inputs, {});
            bool top = false;
            for (const auto &change : plain.corrections)
                if (change.side == CropSide::Top && std::abs(change.to - .68) < .025)
                    top = true;
            check(shadow ? plain.corrections.empty() : top,
                  "Paper and a soft shadow were confused without the models");
            if (shadow)
                check(!corrected(), "a soft shadow became a top edge");
            else
                check(corrected(), "a sharp paper edge was missed");
        }
    }
}

void darkBacking() {
    for (const bool tight : {false, true}) {
        auto view = testView({42, 72, 316, 356});
        view.engines_box = {0, 0, 400, 500};
        view.bgr.setTo(cv::Scalar::all(24));
        view.bgr(cv::Rect(42, 72, 316, 356)).setTo(cv::Scalar::all(216));
        cv::cvtColor(view.bgr, view.closed, cv::COLOR_BGR2GRAY);
        CheckInputs inputs;
        inputs.page = rectangle(0., 0., 4., 5.);
        inputs.tight = tight;
        const auto run = [&] { return checkCrop(view, {0., 0., 4., 5.}, inputs, {}).corrections; };
        const auto changes = run();
        check(changes.size() == 4, "The surrounding backing hid a page edge");
        for (const auto &change : changes) {
            const std::array<double, 4> bounds{.42, .72, 3.58, 4.28};
            check(std::abs(change.to - bounds[static_cast<std::size_t>(change.side)]) < .025,
                  "The paper edge moved away from the backing");
        }
        inputs.staves.emplace_back(.18, 1., 2.8, .1);
        for (const auto &change : run())
            check(change.side != CropSide::Left, "A dark panel clipped a staff");
    }
}
void printedFrameMargins() {
    for (int scale : {1, 2, 3}) {
        auto view = whitePage({600 * scale, 800 * scale});
        view.grid.ppu *= scale;
        const cv::Rect paper(50 * scale, 60 * scale, 500 * scale, 680 * scale);
        const cv::Rect border(110 * scale, 135 * scale, 380 * scale, 530 * scale);
        view.bgr.setTo(cv::Scalar(60, 115, 175));
        view.bgr(paper).setTo(cv::Scalar(170, 196, 224));
        for (int y : {280, 400, 515})
            cv::circle(view.bgr, {45 * scale, y * scale}, scale * 20, cv::Scalar(50, 75, 147),
                       cv::FILLED);
        cv::Mat ink = cv::Mat::zeros(view.bgr.size(), CV_8U);
        cv::rectangle(ink, border, 255, 2 * scale);
        cv::rectangle(ink,
                      border - cv::Size(12 * scale, 12 * scale) + cv::Point(6 * scale, 6 * scale),
                      255, scale);
        printInk(view, ink);
        view.engines_box = border;
        CheckInputs inputs;
        inputs.page = rectangle(1.1, 1.35, 4.9, 6.65);
        const cv::Rect2d proposed(1.1, 1.35, 3.8, 5.3);
        for (bool tight : {true, false}) {
            inputs.tight = tight;
            const auto checks = checkCrop(view, proposed, inputs, {});
            for (const auto side : kCropSides) {
                const std::array<double, 4> edges{.50, .60, 5.50, 7.40};
                const double edge = edges[static_cast<std::size_t>(side)];
                const auto found = std::find_if(
                    checks.corrections.begin(), checks.corrections.end(), [&](const auto &change) {
                        return change.side == side && std::abs(change.to - edge) < .115;
                    });
                check(found != checks.corrections.end(),
                      "Printed frame mistaken for the paper edge");
            }
        }
        if (scale == 1) {
            ContentInputs content;
            content.page = content.paper = inputs.page;
            content.handwriting = true;
            for (bool note : {false, true}) {
                if (note) {
                    cv::putText(ink, "15", {503, 258}, cv::FONT_HERSHEY_SIMPLEX, .95, 255, 2);
                    printInk(view, ink);
                }
                const auto result = checkContent(view, {}, {1.1, 1.35, 4.6, 5.3}, content, {});
                double right = 5.7;
                for (const auto &change : result.corrections)
                    if (change.side == CropSide::Right)
                        right = change.to;
                check(right >= (note ? 5.35 : 4.9) && right < (note ? 5.6 : 5.),
                      "Framed content lost a margin note or retained the backing");
            }
        }
        view.bgr.setTo(cv::Scalar(170, 196, 224));
        printInk(view, ink);
        check(checkCrop(view, proposed, inputs, {}).corrections.empty(),
              "A printed frame alone invented a paper edge");
    }
}

void slantedPaper() {
    auto view = whitePage({960, 1280});
    view.bgr.setTo(cv::Scalar(63, 127, 176));
    const std::vector<cv::Point> paper{{40, 142}, {920, 108}, {920, 1220}, {40, 1220}};
    cv::fillConvexPoly(view.bgr, paper, cv::Scalar(135, 165, 202));
    printInk(view, cv::Mat::zeros(view.bgr.size(), CV_8U));
    view.engines_box = {50, 80, 860, 1120};
    CheckInputs inputs;
    inputs.page = rectangle(.50, .80, 9.10, 12.);
    inputs.marks = [] { return std::vector<cv::Point2d>{{8.35, 1.09}}; };
    const auto run = [&] { return checkCrop(view, {.5, .8, 8.6, 11.2}, inputs, {}); };
    const auto result = run();
    check(std::any_of(result.corrections.begin(), result.corrections.end(),
                      [](const auto &change) {
                          return change.side == CropSide::Top && change.to > 1.39 &&
                                 change.to < 1.49;
                      }),
          "Tight missed the slope of a paper edge");
    inputs.marks = [] { return std::vector<cv::Point2d>{{8.35, 1.32}}; };
    const auto guarded = run();
    check(std::none_of(
              guarded.corrections.begin(), guarded.corrections.end(),
              [](const auto &change) { return change.side == CropSide::Top && change.to > 1.32; }),
          "Tight cut through ink on the sloping paper");
}

void coloredBacking() {
    const cv::Rect page(44, 91, 312, 366);
    auto view = testView(page);
    view.bgr.setTo(cv::Scalar(91, 142, 185));
    view.bgr(page).setTo(cv::Scalar(150, 171, 194));
    cv::cvtColor(view.bgr, view.closed, cv::COLOR_BGR2GRAY);
    CheckInputs inputs;
    inputs.page = rectangle(0., 0., 3.99, 4.99);
    const auto run = [&] { return checkCrop(view, {0., 0., 3.99, 4.99}, inputs, {}).corrections; };
    for (const bool tight : {true, false}) {
        inputs.tight = tight;
        const auto changes = run();
        check(changes.size() == 4, "A colored backing hid a paper edge");
        for (const auto &change : changes) {
            const std::array<double, 4> sides{.44, .91, 3.56, 4.57};
            const double shift = change.to - sides[static_cast<std::size_t>(change.side)];
            const double inset = lowSide(change.side) ? shift : -shift;
            check(tight ? inset >= 0. && inset < .055 : inset <= 0. && inset > -.065,
                  "The crop missed the sheet on a colored backing");
        }
    }
    inputs.tight = true;
    inputs.classic = rectangle(.44, .91, 3.56, 4.57);
    for (double y : {1.2, 2.4, 3.6})
        inputs.staves.emplace_back(.9, y, 2., .12);
    const auto near = checkCrop(view, {.42, .89, 3.15, 3.69}, inputs, {});
    check(near.corrections.size() == 4, "A narrow strip of backing survived a tight fallback");
    inputs.classic.clear();
    inputs.staves.clear();
    inputs.staves.emplace_back(1., .68, 2., .12);
    for (const auto &change : run())
        check(change.side != CropSide::Top, "A background transition cut a staff");
    inputs.staves.clear();
    cv::putText(view.marks, "TITLE", {120, 61}, cv::FONT_HERSHEY_SIMPLEX, .8, cv::Scalar(255), 2);
    for (const auto &change : run())
        check(change.side != CropSide::Top, "A colored band cost the page its title");
}

void facingLeaf() {
    for (const bool left : {true, false}) {
        auto view = testView({0, 80, 400, 340});
        CheckInputs inputs;
        inputs.page = rectangle(0., .8, 3.99, 4.19);
        const auto side = left ? CropSide::Left : CropSide::Right;
        const auto split = [&] {
            const auto checks = checkCrop(view, {0., .8, 3.99, 3.39}, inputs, {});
            for (const auto &change : checks.corrections)
                if (change.side == side && change.check == "other page")
                    return change.to;
            return 0.;
        };
        for (int x = 0; x < 60; ++x) {
            const int column = left ? x : 399 - x;
            view.closed.col(column).rowRange(20 + x, 80).setTo(174);
        }
        check(split() == 0., "One sloping corner became a facing page");
        for (int x = 0; x < 60; ++x) {
            const int column = left ? x : 399 - x;
            view.closed.col(column).rowRange(420, 480 - x).setTo(174);
        }
        check(std::abs(split() - (left ? .6 : 3.39)) < .05, "Missed the fold of a blank leaf");
        inputs.staves.emplace_back(.2, 1.1, 3.6, .2);
        check(split() == 0., "A fold crossed the target staff");
    }
}

void headingAboveMusic() {
    auto view = whitePage({700, 900});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    inputs.page = inputs.paper = rectangle(0., 0., 6.99, 8.99);
    for (int top : {220, 380, 540, 700}) {
        inputs.staves.emplace_back(.5, top / 100., 6., .32);
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(50, top + 8 * line, 600, 2)).setTo(255);
    }
    const auto top = [&] {
        printInk(view, ink);
        auto fine = whitePage({700, 770});
        fine.grid.origin.y = 1.3;
        printInk(fine, ink.rowRange(130, 900));
        const auto checks = checkContent(view, fine, {.48, 1.5, 6.04, 6.}, inputs, {});
        double y = 1.5;
        for (const auto &change : checks.corrections)
            if (change.side == CropSide::Top)
                y = change.to;
        return y;
    };
    cv::circle(ink, {350, 89}, 2, cv::Scalar(255), -1);
    check(top() >= 1.4, "A speck became a heading");
    const auto title = [&](const char *line, int y) {
        const int width = cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX, 1.15, 2, nullptr).width;
        cv::putText(ink, line, {350 - width / 2, y}, cv::FONT_HERSHEY_SIMPLEX, 1.15,
                    cv::Scalar(255), 2);
    };
    title("A", 125);
    title("SONG OF FREEDOM", 161);
    const auto edge = top();
    check(edge > .93 && edge < 1.2 && !cv::countNonZero(ink.rowRange(95, cvCeil(100 * edge))),
          "A single letter above the title was cropped");
}

void marginPrint() {
    auto view = testView({0, 0, 400, 500});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    CheckInputs inputs;
    inputs.tight = true;
    inputs.page = rectangle(0., 0., 3.99, 4.99);
    for (int y : {48, 210, 410}) {
        inputs.staves.emplace_back(.29, y / 100., 3.42, .16);
        for (int i = 0; i < 5; ++i)
            cv::line(ink, {29, y + i * 4}, {371, y + i * 4}, cv::Scalar(255));
    }
    for (int x : {20, 380}) {
        cv::line(ink, {x - 3, 49}, {x + 3, 49}, cv::Scalar(255), 2);
        cv::line(ink, {x - 3, 49}, {x - 3, 56}, cv::Scalar(255), 2);
    }
    printInk(view, ink);
    const auto changes = checkCrop(view, {.2, .15, 3.6, 4.7}, inputs, {});
    double left = .2, right = 3.8;
    for (const auto &c : changes.corrections) {
        if (c.side == CropSide::Left)
            left = c.to;
        if (c.side == CropSide::Right)
            right = c.to;
    }
    check(left < .16 && right > 3.84, "Cut letterforms next to a staff");
}

void marginBesideFold() {
    auto view = testView({0, 0, 400, 500});
    for (bool left : {false, true}) {
        CheckInputs inputs;
        inputs.tight = true;
        inputs.page = rectangle(.2, .1, 3.79, 4.89);
        inputs.beyond_folds = cv::Mat::zeros(view.grid.size, CV_8U);
        for (int y = 0; y < 500; ++y) {
            const int seam = 8 + y / 100;
            inputs.beyond_folds.row(y)
                .colRange(left ? 0 : 400 - seam, left ? seam : 400)
                .setTo(255);
        }
        for (int y : {50, 200, 400})
            inputs.staves.emplace_back(.36, y / 100., 3.28, .16);
        const auto side = left ? CropSide::Left : CropSide::Right;
        const auto edge = [&] {
            double at = left ? .31 : 3.68;
            for (const auto &c : checkCrop(view, {.31, .1, 3.37, 4.79}, inputs, {}).corrections)
                if (c.side == side)
                    at = c.to;
            return left ? at : 3.99 - at;
        };
        const double margin = edge();
        check(margin >= .12 && margin < .2, "Tight lost the blank margin beside the fold");
        inputs.beyond_folds.setTo(0);
        check(edge() > .25, "Invented a fold beyond the music");
    }
}

void scannerSheet() {
    const cv::Rect paper(18, 14, 362, 470);
    auto view = testView(paper);
    view.bgr.setTo(cv::Scalar(235, 232, 231));
    view.bgr(paper).setTo(cv::Scalar(166, 194, 216));
    cv::cvtColor(view.bgr, view.closed, cv::COLOR_BGR2GRAY);
    CheckInputs inputs;
    inputs.page = rectangle(0., 0., 3.99, 4.99);
    for (bool tight : {true, false}) {
        inputs.tight = tight;
        std::array<double, 4> edges{0., 0., 3.99, 4.99};
        for (const auto &c : checkCrop(view, {0., 0., 3.99, 4.99}, inputs, {}).corrections)
            edges[static_cast<std::size_t>(c.side)] = c.to;
        const std::array<double, 4> expected{.18, .14, 3.8, 4.84};
        for (std::size_t i = 0; i < 4; ++i)
            check(std::abs(edges[i] - expected[i]) < .035,
                  "Missed the warm sheet against a light scanner bed");
    }
    inputs.tight = true;
    view.bgr(cv::Rect(18, 14, 18, 5)).setTo(cv::Scalar(235, 232, 231));
    cv::cvtColor(view.bgr, view.closed, cv::COLOR_BGR2GRAY);
    double top = 0.;
    for (const auto &c : checkCrop(view, {0., 0., 3.99, 4.99}, inputs, {}).corrections)
        if (c.side == CropSide::Top)
            top = c.to;
    check(top >= .19 && top < .23, "Tight included the scanner bed at a short corner");
    view.bgr.setTo(cv::Scalar(244, 244, 244));
    view.closed.setTo(244);
    check(checkCrop(view, {0., 0., 3.99, 4.99}, inputs, {}).corrections.empty(),
          "Imagined a scanner bed on uniform paper");
}

void smallScans() {
    using namespace dewarper;
    const auto open = [](const cv::Mat &gray, const AnalysisOptions &options = {}) {
        InputImage image;
        cv::cvtColor(gray, image.bgr, cv::COLOR_GRAY2BGR);
        return openDocument(std::move(image), {}, options);
    };
    cv::Mat gray(200, 135, CV_8U, cv::Scalar(253));
    for (int y = 14; y < 184; y += 13)
        for (int i = 0; i < 5; ++i)
            cv::line(gray, {9, y + i * 2}, {126, y + i * 2}, cv::Scalar(80));
    auto doc = open(gray);
    check(doc.pages.size() == 1, "Split a single small scan");
    RenderOptions options;
    options.crop = "tight";
    const auto tight = planCanvas(doc, 0, options);
    check(tight.size == gray.size(), "Clipped or stretched a flat small scan");
    options.crop = "content";
    const auto content = planCanvas(doc, 0, options);
    check(content.size.width >= 118 && content.size.height >= 165, "Lost the ends of small staves");
    cv::Mat spread(165, 200, CV_8U, cv::Scalar(220));
    for (int y = 15; y < 150; y += 12)
        for (int i = 0; i < 4; ++i)
            for (int x : {12, 109})
                cv::line(spread, {x, y + i * 2 + 2}, {x + 79, y + i * 2 - 2}, cv::Scalar(90));
    spread.col(99).setTo(65);
    auto book = open(spread);
    check(book.pages.size() == 2, "Missed a dark fold between two small pages");
    options.crop = "tight";
    for (std::size_t i = 0; i < book.pages.size(); ++i) {
        const PageProjection projection(book.pages[i]);
        const auto crop = planCanvas(book, i, options);
        check(crop.size.width >= 76 && crop.size.width < 115,
              "Small page crossed the fold or cut into print");
        const auto end = projection.inverse({91. + 97. * i, 13.});
        const auto start = projection.inverse({12. + 97. * i, 17.});
        check(std::abs(end.y - start.y) * crop.yppu < 1., "Left tilted staves on a small spread");
        bool valid = true;
        for (int y = 0; y < crop.size.height; ++y)
            for (int x = 0; x < crop.size.width; ++x) {
                const auto p =
                    projection.forward(crop.origin + cv::Point2d(x / crop.ppu, y / crop.yppu));
                valid &= p.x >= -1.e-6 && p.y >= -1.e-6 && p.x <= spread.cols - 1. + 1.e-6 &&
                         p.y <= spread.rows - 1. + 1.e-6;
            }
        check(valid, "Tight included pixels outside the photograph");
        options.crop_background = "transparent";
        const auto preview = renderPreview(book, i, options, {200, 200});
        check(!preview.bgr.empty() &&
                  (preview.alpha.empty() || cv::countNonZero(preview.alpha != 255) == 0),
              "Tight left transparent pixels in a rendered page");
    }
    cv::Mat score(1024, 800, CV_8U, cv::Scalar(255));
    for (int y = 66; y < 990; y += 75) {
        for (int i = 0; i < 5; ++i)
            cv::line(score, {20, y + 6 * i}, {794, y + 6 * i + (y / 75) % 3}, cv::Scalar(20));
        for (int x = 45; x < 780; x += 50)
            cv::circle(score, {x, y + 12}, 3, cv::Scalar(10), -1);
    }
    cv::putText(score, "Title", {340, 17}, cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar(0), 2);
    cv::putText(score, "134", {735, 1019}, cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(0), 2);
    const auto scan = open(score);
    const auto sheet = planCanvas(scan, 0, options);
    check(scan.pages.size() == 1 && sheet.size.width >= 790 && sheet.size.height >= 1014,
          "Stripped the outer staves, title or folio from a close scan");
    cv::Mat skew(1024, 800, CV_8U, cv::Scalar(255));
    for (int y = 40; y < 970; y += 75) {
        for (int i = 0; i < 5; ++i)
            cv::line(skew, {24, y + 6 * i}, {772, y + 6 * i + 7}, cv::Scalar(10));
        for (int x = 58; x < 760; x += 65)
            cv::circle(skew, {x, y + 12 + x / 110}, 3, cv::Scalar(10), -1);
    }
    cv::putText(skew, "27", {6, 25}, cv::FONT_HERSHEY_SIMPLEX, .7, cv::Scalar(0), 2);
    cv::putText(skew, "Printed edition", {325, 1021}, cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(0),
                2);
    const auto printed = open(skew);
    const auto close = planCanvas(printed, 0, options);
    check(close.size == skew.size(), "Minor deskew removed print from a scan with no spare margin");
    cv::Mat framed(1100, 856, CV_8U, cv::Scalar(32));
    score.copyTo(framed(cv::Rect(56, 38, score.cols, score.rows)));
    for (int y = 90; y < 990; y += 75)
        for (int line = 0; line < 5; ++line)
            cv::line(framed, {0, y + line * 6}, {43, y + 5 + line * 6}, cv::Scalar(0));
    AnalysisOptions flat;
    flat.correction = Correction::None;
    const auto bordered = open(framed, flat);
    const auto kept = planCanvas(bordered, 0, options);
    check(kept.size.width >= 785 && kept.size.width <= 804 && kept.size.height >= 1000 &&
              kept.size.height <= 1028,
          "The scan border must exclude the backing and retain the outer rows of print");
    AnalysisOptions one;
    one.page_count = 1;
    check(open(spread, one).pages.size() == 1, "Ignored an explicit page count");
    spread.colRange(0, 100).setTo(220);
    check(open(spread).pages.size() == 1, "Split a quiet margin from a small score");
}

void leafOnWood() {
    auto view = testView({0, 80, 400, 340});
    view.bgr.setTo(cv::Scalar(121, 153, 189));
    view.bgr(cv::Rect(0, 80, 400, 340)).setTo(cv::Scalar(171, 181, 186));
    const auto corner = [&](int width, bool top) {
        for (int x = 0; x < width; ++x) {
            const int n = (width - x) * 2 / 3;
            view.bgr.col(x)
                .rowRange(top ? 80 - n : 420, top ? 80 : 420 + n)
                .setTo(cv::Scalar(171, 181, 186));
        }
        cv::cvtColor(view.bgr, view.closed, cv::COLOR_BGR2GRAY);
    };
    CheckInputs inputs;
    inputs.page = rectangle(0., 0., 3.99, 4.99);
    const auto split = [&] {
        const auto checks = checkCrop(view, {0., 0., 3.99, 4.99}, inputs, {});
        for (const auto &change : checks.corrections)
            if (change.side == CropSide::Left && change.check == "other page")
                return change.to;
        return 0.;
    };
    corner(74, true);
    corner(50, false);
    check(split() == 0., "Different corners suggested a common fold");
    corner(74, false);
    check(std::abs(split() - .74) < .06, "Missed a raised leaf on a light table");
}

void crossingPrint() {
    auto view = testView({40, 40, 320, 420});
    CheckInputs inputs;
    inputs.page = rectangle(.4, .4, 3.6, 4.6);
    const auto outline = rectangle(.8, .4, 3.6, 4.6);
    auto doc = outlineEvidence("docaligner", outline, view.grid, .9, "");
    const auto sam = outlineEvidence("sam2", outline, view.grid, .9, "");
    doc.report["least_peak"] = .85;
    const auto trimmed = [&] {
        const auto result = checkCrop(view, {.4, .4, 3.2, 4.2}, inputs, {doc, sam});
        for (const auto &change : result.corrections)
            if (change.side == CropSide::Left)
                return true;
        return false;
    };
    for (int y = 60; y < 440; y += 18) {
        cv::rectangle(view.marks, {50, y, 16, 11}, 255, cv::FILLED);
        cv::rectangle(view.marks, {112, y, 16, 11}, 255, cv::FILLED);
    }
    check(trimmed(), "separate print on a facing page prevented trimming");
    for (int y = 75; y <= 390; y += 90)
        cv::rectangle(view.marks, {62, y, 58, 2}, 255, cv::FILLED);
    check(!trimmed(), "a proposed gutter severed continuous printed lines");
}

void noModelsNoCorrections() {
    const auto view = testView({50, 50, 300, 400});
    CheckInputs inputs;
    inputs.page = rectangle(.5, .5, 3.5, 4.5);
    const auto checks = checkCrop(view, cv::Rect2d(.5, .5, 3., 4.), inputs, {});
    check(checks.corrections.empty(), "no models, no corrections: the engines' crop as it is");
}

class RecordingSource : public EvidenceSource {
  public:
    RecordingSource(std::string name, std::vector<std::string> reads, std::atomic<int> &clock)
        : name_(std::move(name)), reads_(std::move(reads)), clock_(clock) {}
    std::string name() const override { return name_; }
    std::vector<std::string> reads() const override { return reads_; }
    Evidence gather(const EvidenceRequest &request) const override {
        Evidence evidence;
        evidence.source = name_;
        evidence.available = true;
        std::vector<std::string> given;
        for (const auto &earlier : request.earlier)
            given.push_back(earlier.source);
        evidence.report["given"] = given;
        evidence.report["started"] = ++clock_;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        evidence.report["ended"] = ++clock_;
        return evidence;
    }

  private:
    std::string name_;
    std::vector<std::string> reads_;
    std::atomic<int> &clock_;
};

void gatheringOrder() {
    const auto view = testView({50, 50, 300, 400});
    std::atomic<int> clock{0};
    std::vector<std::unique_ptr<EvidenceSource>> sources;
    sources.push_back(
        std::make_unique<RecordingSource>("docaligner", std::vector<std::string>{}, clock));
    sources.push_back(
        std::make_unique<RecordingSource>("sam2", std::vector<std::string>{"docaligner"}, clock));
    sources.push_back(std::make_unique<RecordingSource>(
        "ppocrv5", std::vector<std::string>{"docaligner"}, clock));
    const auto gathered = gatherEvidence(sources, view);
    const auto given = [](const Evidence &evidence) {
        return evidence.report.at("given").get<std::vector<std::string>>();
    };
    const auto at = [](const Evidence &evidence, const char *when) {
        return evidence.report.at(when).get<int>();
    };
    check(gathered.size() == 3 && gathered[0].source == "docaligner" &&
              gathered[1].source == "sam2" && gathered[2].source == "ppocrv5",
          "the evidence in the sources' order");
    if (gathered.size() == 3) {
        check(given(gathered[0]).empty() &&
                  given(gathered[1]) == std::vector<std::string>{"docaligner"} &&
                  given(gathered[2]) == std::vector<std::string>{"docaligner"},
              "each source given the evidence it reads, and only that");
        check(at(gathered[1], "started") > at(gathered[0], "ended") &&
                  at(gathered[2], "started") > at(gathered[0], "ended"),
              "a source gathered after the sources it reads");
    }
    std::vector<std::unique_ptr<EvidenceSource>> text;
    text.push_back(std::make_unique<RecordingSource>(
        "ppocrv5", std::vector<std::string>{"docaligner"}, clock));
    const auto later = gatherEvidence(text, view, {}, gathered);
    check(later.size() == 1 && given(later[0]) == std::vector<std::string>{"docaligner"},
          "a source gathered later given the earlier evidence it reads");
    dewarper::PipelineCallbacks cancelled;
    cancelled.cancelled = [] { return true; };
    bool stopped = false;
    try {
        (void)gatherEvidence(sources, view, cancelled);
    } catch (const dewarper::OperationCancelled &) {
        stopped = true;
    }
    check(stopped, "a cancelled gathering stops");
}

void heatmapCorners() {
    std::vector<cv::Mat> maps;
    const cv::Point2d centres[4] = {{20, 30}, {100, 28}, {104, 96}, {18, 100}};
    for (const auto &centre : centres) {
        cv::Mat map(128, 128, CV_32F);
        for (int y = 0; y < 128; ++y)
            for (int x = 0; x < 128; ++x)
                map.at<float>(y, x) = float(.9 * std::exp(-((x - centre.x) * (x - centre.x) +
                                                            (y - centre.y) * (y - centre.y)) /
                                                          18.));
        maps.push_back(map);
    }
    const auto corners = models::cornersFromHeatmaps(maps, {512, 256});
    check(corners.complete(), "four corners found");
    for (int k = 0; k < 4; ++k) {
        const cv::Point2d expected((centres[k].x + .5) * 4 - .5, (centres[k].y + .5) * 2 - .5);
        check(cv::norm(*corners.corners[k] - expected) < 1.5,
              "corner " + std::to_string(k) + " at its blob's centre");
        check(std::abs(corners.peaks[k] - .9) < .02, "the corner's peak");
    }
    maps[2].setTo(0.f);
    check(!models::cornersFromHeatmaps(maps, {512, 256}).complete(),
          "a heatmap without a blob leaves its corner missing");
}

void textBoxes() {
    cv::Mat map = cv::Mat::zeros(64, 160, CV_32F);
    map(cv::Rect(40, 20, 60, 10)).setTo(.9f);
    map(cv::Rect(5, 50, 2, 2)).setTo(.9f);
    const auto lines = models::textLinesFromProbability(map, {320, 128});
    check(lines.size() == 1, "one line of text, the speck none");
    if (lines.size() == 1) {
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for (const auto &point : lines[0].polygon) {
            x0 = std::min(x0, point.x);
            y0 = std::min(y0, point.y);
            x1 = std::max(x1, point.x);
            y1 = std::max(y1, point.y);
        }
        const double grow = 59. * 9. * 1.5 / 136.;
        check(std::abs((x1 - x0) - 2 * (59 + 2 * grow)) < 1. &&
                  std::abs((y1 - y0) - 2 * (9 + 2 * grow)) < 1.,
              "the line's box unclipped and scaled to the image");
        check(std::abs(lines[0].score - .9f) < .01f, "the line's score");
    }
}

void scanPageMargins() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    std::vector<std::vector<cv::Point2f>> text_lines;
    const auto lineAround = [&](const cv::Rect &rect) {
        const float grow = 8.f;
        text_lines.push_back({{float(rect.x) - grow, float(rect.y) - grow},
                              {float(rect.br().x) + grow, float(rect.y) - grow},
                              {float(rect.br().x) + grow, float(rect.br().y) + grow},
                              {float(rect.x) - grow, float(rect.br().y) + grow}});
    };
    int labels_left = 0;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(150, top + 8 * line, 410, 2)).setTo(255);
        ink(cv::Rect(150, top, 2, 34)).setTo(255);
        ink(cv::Rect(558, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {190 + 45 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(1.5, top / 100., 4.1, .34));
        int baseline = 0;
        const cv::Size size = cv::getTextSize("Vln", cv::FONT_HERSHEY_SIMPLEX, .5, 1, &baseline);
        labels_left = 146 - size.width;
        cv::putText(ink, "Vln", {labels_left, top + 23}, cv::FONT_HERSHEY_SIMPLEX, .5,
                    cv::Scalar(255), 1);
        lineAround({labels_left, top + 23 - size.height, size.width, size.height + baseline});
    }
    for (const int y : {160, 400, 640}) {
        cv::circle(ink, {25, y}, 18, cv::Scalar(255), 3);
        ink(cv::Rect(20, y - 6, 3, 3)).setTo(255);
        ink(cv::Rect(28, y + 4, 3, 3)).setTo(255);
        lineAround({5, y - 20, 41, 41});
    }
    int baseline = 0;
    const cv::Size footer =
        cv::getTextSize("The Sorcerer", cv::FONT_HERSHEY_SIMPLEX, .6, 1, &baseline);
    const int footer_bottom = 798, footer_left = 300 - footer.width / 2;
    cv::putText(ink, "The Sorcerer", {footer_left, footer_bottom}, cv::FONT_HERSHEY_SIMPLEX, .6,
                cv::Scalar(255), 1);
    lineAround({footer_left, footer_bottom - footer.height, footer.width, footer.height});
    ink = ink > 127;
    printInk(view, ink);
    Evidence docaligner;
    docaligner.source = "docaligner";
    docaligner.available = true;
    docaligner.report["least_peak"] = .9;
    Evidence sam;
    sam.source = "sam2";
    sam.available = true;
    sam.report["parts"] = 1;
    RegionEvidence page;
    page.kind = "page";
    page.mask = cv::Mat::zeros(view.grid.size, CV_8U);
    page.mask(cv::Rect(146, 60, 434, 680)).setTo(255);
    sam.regions.push_back(page);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    RegionEvidence found;
    found.kind = "text";
    found.shapes = text_lines;
    text.regions.push_back(found);
    inputs.page = rectangle(.04, .04, 5.96, 7.96);
    inputs.paper = inputs.page;
    inputs.scan_page = true;
    const auto checks = checkContent(view, EvidenceView{}, cv::Rect2d(0., .5, 5.85, 7.5), inputs,
                                     {docaligner, sam, text});
    double left = 0., bottom = 8.;
    for (const auto &correction : checks.corrections)
        if (correction.side == CropSide::Left)
            left = correction.to;
        else if (correction.side == CropSide::Bottom)
            bottom = correction.to;
    check(checks.report.value("region", "") == "the engines' page and SAM 2's",
          "a scan's page: the content's region is the two pages together");
    check(left > .45, "the punch holes cut off: left side at " + std::to_string(left));
    check(left <= labels_left / 100.,
          "the systems' labels kept: left side at " + std::to_string(left));
    check(bottom >= footer_bottom / 100.,
          "the footer's letters whole at the scan's edge: bottom side at " +
              std::to_string(bottom));
}

void scanPageNumberAtEdge() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(60, top + 8 * line, 480, 2)).setTo(255);
        ink(cv::Rect(60, top, 2, 34)).setTo(255);
        ink(cv::Rect(538, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {100 + 55 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.6, top / 100., 4.8, .34));
    }
    int baseline = 0;
    const cv::Size number = cv::getTextSize("14-34", cv::FONT_HERSHEY_SIMPLEX, .6, 1, &baseline);
    cv::putText(ink, "14-34", {1, 40}, cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(255), 1);
    ink = ink > 127;
    cv::Rect first_digit;
    {
        cv::Mat labels, stats, centres;
        const int count = cv::connectedComponentsWithStats(ink(cv::Rect(0, 0, 60, 60)), labels,
                                                           stats, centres, 8);
        for (int i = 1; i < count; ++i)
            if (!first_digit.area() || stats.at<int>(i, cv::CC_STAT_LEFT) < first_digit.x)
                first_digit = {
                    stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                    stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT)};
    }
    printInk(view, ink);
    Evidence docaligner;
    docaligner.source = "docaligner";
    docaligner.available = true;
    docaligner.report["least_peak"] = .9;
    Evidence sam;
    sam.source = "sam2";
    sam.available = true;
    sam.report["parts"] = 1;
    RegionEvidence page;
    page.kind = "page";
    page.mask = cv::Mat::zeros(view.grid.size, CV_8U);
    page.mask(cv::Rect(50, 80, 500, 660)).setTo(255);
    sam.regions.push_back(page);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    RegionEvidence found;
    found.kind = "text";
    const float grow = 14.f;
    found.shapes.push_back({{0.f, 40.f - number.height - grow},
                            {1.f + number.width + grow, 40.f - number.height - grow},
                            {1.f + number.width + grow, 40.f + baseline + grow},
                            {0.f, 40.f + baseline + grow}});
    text.regions.push_back(found);
    inputs.page = rectangle(.04, .04, 5.96, 7.96);
    inputs.paper = inputs.page;
    inputs.scan_page = true;
    const auto checks = checkContent(view, EvidenceView{}, cv::Rect2d(0., 0., 6., 7.5), inputs,
                                     {docaligner, sam, text});
    double left = 0.;
    for (const auto &correction : checks.corrections)
        if (correction.side == CropSide::Left)
            left = correction.to;
    check(left <= first_digit.x / 100.,
          "the page number's first digit whole at the scan's edge: left side at " +
              std::to_string(left));
}
void labelsBeforeSystems() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    const int labels_left = 8;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(40, top + 8 * line, 540, 2)).setTo(255);
        ink(cv::Rect(578, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {90 + 60 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.42, top / 100., 5.38, .34));
        cv::ellipse(ink, {labels_left + 8, top + 17}, {8, 10}, 0., 0., 360., cv::Scalar(255), 3);
        ink(cv::Rect(labels_left + 20, top + 24, 3, 3)).setTo(255);
    }
    ink(cv::Rect(40, 100, 2, 554)).setTo(255);
    ink = ink > 127;
    printInk(view, ink);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    inputs.page = rectangle(0., 0., 5.99, 7.99);
    inputs.paper = inputs.page;
    const auto checks =
        checkContent(view, EvidenceView{}, cv::Rect2d(0., 0., 5.99, 7.99), inputs, {text});
    double left = 0.;
    bool trimmed = false;
    for (const auto &correction : checks.corrections) {
        trimmed = trimmed || correction.to != correction.from;
        if (correction.side == CropSide::Left)
            left = correction.to;
    }
    check(trimmed, "the empty margins around the systems trimmed");
    check(left <= labels_left / 100.,
          "labels no line of text, before the systems at the page's edge: left side at " +
              std::to_string(left));
}
void oblongPageNumber() {
    auto view = whitePage({800, 500});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    for (int system = 0; system < 3; ++system) {
        const int top = 150 + 110 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(60, top + 8 * line, 680, 2)).setTo(255);
        ink(cv::Rect(60, top, 2, 34)).setTo(255);
        ink(cv::Rect(738, top, 2, 34)).setTo(255);
        for (int note = 0; note < 10; ++note)
            cv::circle(ink, {110 + 60 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.6, top / 100., 6.8, .34));
    }
    const int number_top = 104;
    cv::putText(ink, "8", {62, number_top + 14}, cv::FONT_HERSHEY_SIMPLEX, .6, cv::Scalar(255), 2);
    ink = ink > 127;
    printInk(view, ink);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    inputs.page = rectangle(0., 0., 7.99, 4.99);
    inputs.paper = inputs.page;
    const auto checks =
        checkContent(view, EvidenceView{}, cv::Rect2d(.55, 1.45, 6.9, 2.65), inputs, {text});
    double top = 1.45;
    for (const auto &correction : checks.corrections)
        if (correction.side == CropSide::Top)
            top = correction.to;
    check(top <= (number_top + 2) / 100.,
          "an oblong page's number, over 6% of its height above the engines' box: top side at " +
              std::to_string(top));
}
void separatorAtEdge() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(80, top + 8 * line, 500, 2)).setTo(255);
        ink(cv::Rect(578, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {130 + 55 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.82, top / 100., 4.98, .34));
    }
    ink(cv::Rect(80, 100, 2, 554)).setTo(255);
    cv::line(ink, {3, 205}, {27, 160}, cv::Scalar(255), 5);
    cv::line(ink, {23, 205}, {55, 160}, cv::Scalar(255), 5);
    ink = ink > 127;
    printInk(view, ink);
    Evidence text;
    text.source = "ppocrv5";
    text.available = true;
    RegionEvidence found;
    found.kind = "text";
    found.shapes.push_back({{14.f, 156.f}, {62.f, 156.f}, {62.f, 209.f}, {14.f, 209.f}});
    text.regions.push_back(found);
    inputs.page = rectangle(0., 0., 5.99, 7.99);
    inputs.paper = inputs.page;
    const auto checks =
        checkContent(view, EvidenceView{}, cv::Rect2d(0., 0., 5.99, 7.99), inputs, {text});
    double left = 0.;
    bool trimmed = false;
    for (const auto &correction : checks.corrections) {
        trimmed = trimmed || correction.to != correction.from;
        if (correction.side == CropSide::Left)
            left = correction.to;
    }
    check(trimmed, "the empty margins around the systems trimmed");
    check(left <= .01, "a separator's stroke at the page's edge cut through: left side at " +
                           std::to_string(left));
}
void punchHoleAtEdge() {
    auto view = whitePage({600, 800});
    cv::Mat ink = cv::Mat::zeros(view.grid.size, CV_8U);
    ContentInputs inputs;
    for (int system = 0; system < 5; ++system) {
        const int top = 100 + 130 * system;
        for (int line = 0; line < 5; ++line)
            ink(cv::Rect(80, top + 8 * line, 500, 2)).setTo(255);
        ink(cv::Rect(578, top, 2, 34)).setTo(255);
        for (int note = 0; note < 8; ++note)
            cv::circle(ink, {130 + 55 * note, top + 4 * (note % 5) + 4}, 4, cv::Scalar(255),
                       cv::FILLED);
        inputs.staves.push_back(cv::Rect2d(.82, top / 100., 4.98, .34));
    }
    ink(cv::Rect(80, 100, 2, 554)).setTo(255);
    cv::circle(ink, {24, 180}, 10, cv::Scalar(255), cv::FILLED);
    for (int lobe = 0; lobe < 8; ++lobe)
        cv::circle(ink,
                   {24 + cvRound(13 * std::cos(lobe * CV_PI / 4)),
                    180 + cvRound(13 * std::sin(lobe * CV_PI / 4))},
                   4, cv::Scalar(255), cv::FILLED);
    ink = ink > 127;
    printInk(view, ink);
    inputs.page = rectangle(0., 0., 5.99, 7.99);
    inputs.paper = inputs.page;
    const auto checks =
        checkContent(view, EvidenceView{}, cv::Rect2d(0., 0., 5.99, 7.99), inputs, {});
    double left = 0.;
    for (const auto &correction : checks.corrections)
        if (correction.side == CropSide::Left)
            left = correction.to;
    check(left >= .5,
          "a ragged blot at the sheet's edge held the trim: left side at " + std::to_string(left));
    inputs.handwriting = true;
    inputs.classic_box = [] { return cv::Rect2d(.8, .95, 5., 5.79); };
    const auto guarded =
        checkContent(view, EvidenceView{}, cv::Rect2d(0., 0., 5.99, 7.99), inputs, {});
    for (const auto &correction : guarded.corrections)
        check(correction.side != CropSide::Left || correction.to <= correction.from,
              "print evidence trimmed the handwriting layer");
}
} // namespace

int main() {
    staffLimits();
    outerMarks();
    projectedText();
    marginText();
    incompleteStaff();
    isolatedEnd();
    instrumentNames();
    sharedInstrumentNames();
    shortPrintedLine();
    modelStaffEdges();
    profiles();
    coverBorders();
    narrowText();
    isolatedSheets();
    shadowAndPaperEdges();
    darkBacking();
    printedFrameMargins();
    slantedPaper();
    coloredBacking();
    facingLeaf();
    leafOnWood();
    marginBesideFold();
    marginPrint();
    scannerSheet();
    smallScans();
    headingAboveMusic();
    crossingPrint();
    noModelsNoCorrections();
    gatheringOrder();
    heatmapCorners();
    textBoxes();
    scanPageMargins();
    scanPageNumberAtEdge();
    labelsBeforeSystems();
    separatorAtEdge();
    punchHoleAtEdge();
    oblongPageNumber();
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "crop evidence checks passed\n";
    return 0;
}
