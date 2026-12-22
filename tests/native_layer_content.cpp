#include "../src/layer_crop.hpp"
#include "../src/layer_marks.hpp"
#include "../src/content_material.hpp"
#include "../src/crop_mark_evidence.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <iostream>
#include <limits>
#include <random>

using namespace dewarper;
using namespace dewarper::detail;

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
struct Scene {
    cv::Mat image{cv::Size(600, 800), CV_8UC3, cv::Scalar::all(220)};
    cv::Mat paper{image.size(), CV_8U, cv::Scalar(0)};
    cv::Mat ink{image.size(), CV_8U, cv::Scalar(0)};
    cv::Mat classic{image.size(), CV_8U, cv::Scalar(0)};
    Scene() { paper(cv::Rect(60, 60, 480, 680)).setTo(255); }
    void mark(cv::Rect rectangle, cv::Scalar color, bool corroborated = false) {
        image(rectangle).setTo(color);
        ink(rectangle).setTo(255);
        if (corroborated)
            classic(rectangle).setTo(255);
    }
    cv::Mat refine(json &report, bool frame_filled = false,
                   const PipelineCallbacks &callbacks = {}) const {
        return refineLayerContent(image, ink, paper, classic, frame_filled, report, callbacks);
    }
};

void outsideFrame() {
    for (int scale : {1, 2}) {
        DocumentEvidence evidence;
        evidence.reference_boundary = "printed border";
        for (int i = 0; i <= 20; ++i) {
            const double x = scale * (60. + 24 * i), y = scale * (70. + 30 * i);
            evidence.page_edges["left"].emplace_back(60. * scale, y);
            evidence.page_edges["right"].emplace_back(540. * scale, y);
            evidence.page_edges["top"].emplace_back(x, 70. * scale);
            evidence.page_edges["bottom"].emplace_back(x, 670. * scale);
        }
        cv::Mat gray(800 * scale, 600 * scale, CV_8U, cv::Scalar(205));
        cv::Mat page(gray.size(), CV_8U, cv::Scalar(255)),
            marks = cv::Mat::zeros(gray.size(), CV_8U);
        std::vector<cv::Point2d> row;
        for (int i = 0; i < 12; ++i) {
            const int x = (190 + 20 * i) * scale;
            cv::rectangle(gray, {x, 712 * scale, 10 * scale, 14 * scale}, cv::Scalar(96),
                          2 * scale);
            row.emplace_back(x + 5 * scale, 725 * scale);
        }
        evidence.text_baselines.push_back(row);
        cv::rectangle(gray, {64 * scale, 700 * scale, 58 * scale, 60 * scale}, cv::Scalar(65), -1);
        require(recoverFrameText(evidence, gray, page, marks) == 1 && cv::countNonZero(marks) > 0 &&
                    !cv::countNonZero(marks.colRange(0, 150 * scale)),
                "a line of print below a frame was lost or restored edge clutter");
        marks.setTo(0);
        page.rowRange(680 * scale, page.rows).setTo(0);
        require(!recoverFrameText(evidence, gray, page, marks) && !cv::countNonZero(marks),
                "a caption on another sheet was included");
        const cv::Mat blocked = ~page;
        require(!includeFrameText(evidence, gray, page, blocked), "printed text crossed a fold");
        require(includeFrameText(evidence, gray, page) &&
                    page.at<uchar>(720 * scale, 200 * scale) &&
                    !page.at<uchar>(740 * scale, 65 * scale),
                "a frame hid its imprint or expanded to an unrelated object");
        page.rowRange(680 * scale, page.rows).setTo(0);
        cv::Mat gap = cv::Mat::zeros(gray.size(), CV_8U);
        gap.rowRange(690 * scale, 700 * scale).setTo(255);
        require(!includeFrameText(evidence, gray, page, gap), "a blocked strip was bridged");
        cv::Mat separated = gray.clone();
        separated.setTo(35, gap);
        require(!includeFrameText(evidence, separated, page),
                "print across a dark gutter was included");
        for (auto &p : evidence.text_baselines.front())
            p.y += 70 * scale;
        require(!includeFrameText(evidence, gray, page), "a distant baseline expanded the sheet");
    }
}

void exteriorTraceAndDetachedMarks() {
    Scene scene;
    const cv::Rect trace(60, 300, 5, 18);
    scene.image(cv::Rect(55, 150, 10, 450)).setTo(cv::Scalar::all(100));
    scene.ink(trace).setTo(255);
    const cv::Rect page_number(95, 680, 6, 10);
    const cv::Rect faint_annotation(310, 670, 3, 9);
    const cv::Rect edge_punctuation(66, 90, 2, 3);
    const cv::Rect blue_print(66, 650, 6, 12);
    scene.mark(page_number, cv::Scalar::all(25));
    scene.mark(faint_annotation, cv::Scalar::all(197));
    scene.mark(edge_punctuation, cv::Scalar::all(50));
    scene.mark(blue_print, cv::Scalar(170, 55, 30));
    json report;
    const auto result = scene.refine(report);
    require(cv::countNonZero(result(trace)) == 0,
            "exterior-connected boundary trace remained content");
    for (const auto mark : {page_number, faint_annotation, edge_punctuation, blue_print})
        require(cv::countNonZero(result(mark)) == mark.area(),
                "detached original print or faint isolated annotation was discarded");
    require(report.at("rejected_components") == 1 && report.at("rejected_pixels") == trace.area(),
            "rejection diagnostics do not describe the exact changed pixels");
    require(cv::countNonZero(scene.ink(trace)) == trace.area(),
            "crop ownership mutated the original layer measurement");
}

void classicCorroborationAndFrameProtection() {
    Scene scene;
    const cv::Rect trace(60, 300, 5, 18);
    scene.image(cv::Rect(55, 150, 10, 450)).setTo(cv::Scalar::all(100));
    scene.ink(trace).setTo(255);
    scene.classic(trace).setTo(255);
    json report;
    require(cv::countNonZero(scene.refine(report)(trace)) == trace.area(),
            "classic-corroborated edge print was discarded");
    scene.classic.setTo(0);
    require(cv::countNonZero(scene.refine(report, true)(trace)) == trace.area(),
            "frame-filled scan lost clipped punctuation");
    scene.paper.setTo(0);
    require(cv::countNonZero(scene.refine(report)(trace)) == trace.area(),
            "missing physical evidence was treated as negative content evidence");
}

void detachedStampAndEdgeRule() {
    Scene scene;
    const cv::Rect stamp(66, 180, 8, 40);
    const cv::Rect rule(65, 300, 2, 300);
    scene.mark(stamp, cv::Scalar::all(190));
    scene.mark(rule, cv::Scalar::all(120));
    json report;
    require(cv::countNonZero(scene.refine(report)) == cv::countNonZero(scene.ink),
            "unconnected stamp or printed rule was mistaken for a sheet edge");
    require(report.at("rejected_components") == 0,
            "retained isolated marks acquired a rejection report");
}

void partiallyFrameClippedPaper() {
    Scene scene;
    scene.paper.setTo(0);
    scene.paper(cv::Rect(0, 60, 540, 680)).setTo(255);
    const std::vector<cv::Point> edge{{0, 80}, {8, 260}, {8, 400}, {0, 620}};
    cv::polylines(scene.image, edge, false, cv::Scalar::all(100), 5);
    const cv::Rect trace(6, 300, 5, 18);
    scene.ink(trace).setTo(255);
    json report;
    require(cv::countNonZero(scene.refine(report)(trace)) == 0,
            "partial frame clipping hid the photograph boundary from ownership evidence");
    scene.classic(trace).setTo(255);
    require(cv::countNonZero(scene.refine(report)(trace)) == trace.area(),
            "frame-clipped classic-supported print was discarded");
    scene.classic.setTo(0);
    require(cv::countNonZero(scene.refine(report, true)(trace)) == trace.area(),
            "full-frame photography lost original edge ink");
}

void cancellationAndInvalidEvidence() {
    Scene scene;
    scene.mark({100, 100, 10, 10}, cv::Scalar::all(0));
    PipelineCallbacks callbacks;
    callbacks.cancelled = [] { return true; };
    json report;
    bool cancelled = false;
    try {
        scene.refine(report, false, callbacks);
    } catch (const OperationCancelled &) {
        cancelled = true;
    }
    require(cancelled, "content ownership ignored cancellation");
    bool invalid = false;
    try {
        refineLayerContent(scene.image, scene.ink, scene.paper, cv::Mat(1, 1, CV_8U, cv::Scalar(0)),
                           false, report);
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    require(invalid, "mismatched evidence size was accepted");
}

void materialMajorityEquivalence() {
    std::mt19937 random(42719);
    for (int iteration = 0; iteration < 2000; ++iteration) {
        const std::size_t size = iteration < 20 ? iteration : random() % 4097;
        std::vector<int> labels(size);
        for (auto &label : labels)
            label = random() % 9;
        if (iteration % 3 && !labels.empty()) {
            const std::size_t planted = std::min(size, (4 * size + 4) / 5);
            std::fill_n(labels.begin(), planted, 3);
            if (iteration % 3 == 2 && planted)
                labels[planted - 1] = 0;
        }
        std::shuffle(labels.begin(), labels.end(), random);
        ContentMaterial material;
        for (const int label : labels)
            material.observe(label);
        for (const int label : labels)
            material.verify(label);

        std::sort(labels.begin(), labels.end());
        int reference = 0, overlap = 0;
        for (auto first = labels.begin(); first != labels.end();) {
            const auto last = std::upper_bound(first, labels.end(), *first);
            if (*first && last - first > overlap) {
                reference = *first;
                overlap = static_cast<int>(last - first);
            }
            first = last;
        }
        const bool expected = reference && overlap >= .8 * size;
        const bool actual = material.candidate && material.overlap >= .8 * size;
        require(actual == expected, "bounded material count changed the exterior decision");
        if (expected)
            require(material.candidate == reference && material.overlap == overlap,
                    "bounded material count changed the accepted material or pixel count");
    }
}

void nonfinitePaperEvidencePreservesContent() {
    Document document;
    document.assessment = json::object();
    PageResult fit;
    LayerMeasurements layers;
    layers.labels = cv::Mat(8, 8, CV_8U, cv::Scalar(static_cast<int>(Layer::Page)));
    layers.printed = cv::Mat(8, 8, CV_8U, cv::Scalar(255));
    layers.handwriting = cv::Mat::zeros(8, 8, CV_8U);
    PaperOutline valid;
    valid.confidence = .95;
    valid.boundary = {{0, 0}, {7, 0}, {7, 7}, {0, 7}};
    valid.diagnostics["target_reference_coverage"] = 1.;
    for (const auto side : {"left", "right", "top", "bottom"})
        valid.diagnostics["boundary_refinement"][side] = {
            {"observations", 100}, {"inlier_fraction", 1.}, {"scatter_analysis_px", 1.}};
    for (const auto missing : {"refinement", "side", "side key"}) {
        auto paper = valid;
        if (std::string(missing) == "refinement")
            paper.diagnostics["boundary_refinement"] = nullptr;
        else if (std::string(missing) == "side")
            paper.diagnostics["boundary_refinement"]["left"] = nullptr;
        else
            paper.diagnostics["boundary_refinement"].erase("left");
        const auto content = layerContentCropMask(document, fit, layers, false, &paper);
        require(cv::countNonZero(content != layers.printed) == 0,
                "absent physical side observations changed original content");
    }
    for (const double invalid :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()}) {
        for (const auto field :
             {"target_reference_coverage", "inlier_fraction", "scatter_analysis_px"}) {
            auto paper = valid;
            if (std::string(field) == "target_reference_coverage")
                paper.diagnostics[field] = invalid;
            else
                paper.diagnostics["boundary_refinement"]["left"][field] = invalid;
            const auto content = layerContentCropMask(document, fit, layers, false, &paper);
            require(cv::countNonZero(content != layers.printed) == 0,
                    "nonfinite paper evidence changed original content");
        }
    }
}

void unresolvedOriginalInkEvidence() {
    const CropMarkEvidence fine_print{true, 2.2, .9, .5};
    require(unresolvedOriginalInk(fine_print),
            "blur-limited original ink lost its ambiguity evidence");
    auto broad_pencil = fine_print;
    broad_pencil.width_analysis_px = 4.;
    require(!unresolvedOriginalInk(broad_pencil),
            "resolved broad pencil became original-print evidence");
    auto blue_over_black = fine_print;
    blue_over_black.pigment_distance = 12.;
    require(!unresolvedOriginalInk(blue_over_black),
            "different-pigment annotation became original-print evidence");
    auto no_original_reference = fine_print;
    no_original_reference.print_known = false;
    require(!unresolvedOriginalInk(no_original_reference),
            "absent original-ink reference became corroboration");
    auto invalid = fine_print;
    invalid.width_analysis_px = std::numeric_limits<double>::quiet_NaN();
    require(!unresolvedOriginalInk(invalid), "nonfinite width became original-print evidence");
    const CropMarkEvidence same_ink_fine_annotation = fine_print;
    require(unresolvedOriginalInk(same_ink_fine_annotation),
            "identical source evidence acquired an invented semantic distinction");
}

void componentCorroborationAndInteriorOwnership() {
    Scene scene;
    cv::Mat ambiguous = cv::Mat::zeros(scene.paper.size(), CV_8U);
    const cv::Rect original(110, 160, 6, 12), incidental(220, 300, 6, 12), boundary(58, 420, 6, 12),
        unsupported(330, 600, 6, 12);
    for (const auto box : {original, incidental, boundary, unsupported})
        ambiguous(box).setTo(255);
    scene.classic(original).setTo(255);
    scene.classic(boundary).setTo(255);
    scene.classic.at<uchar>(incidental.y, incidental.x) = 255;
    json report;
    const auto before = ambiguous.clone();
    const auto recovered =
        corroboratedAmbiguousPrint(ambiguous, scene.paper, scene.paper, scene.classic, report);
    require(cv::countNonZero(recovered(original)) == original.area(),
            "corroborated interior original-print evidence was not recovered");
    for (const auto box : {incidental, boundary, unsupported})
        require(cv::countNonZero(recovered(box)) == 0,
                "incidental classic contact or unproven paper ownership admitted a mark");
    require(report.at("admitted_components") == 1 &&
                report.at("admitted_pixels") == original.area(),
            "positive content evidence diagnostics disagree with admitted pixels");
    require(cv::countNonZero(before != ambiguous) == 0,
            "crop recovery mutated the original ambiguity measurement");
}

void exteriorColorOnEveryReturn() {
    Document document;
    document.assessment = json::object();
    document.analysis_bgr = cv::Mat(800, 600, CV_8UC3, cv::Scalar::all(50));
    PageResult fit;
    LayerMeasurements layers;
    layers.labels = cv::Mat(800, 600, CV_8U, cv::Scalar(static_cast<int>(Layer::Foreground)));
    const cv::Rect sheet(60, 60, 440, 680), crease(461, 369, 7, 18), print(200, 300, 80, 10);
    layers.labels(sheet).setTo(static_cast<int>(Layer::Page));
    document.analysis_bgr(sheet).setTo(cv::Scalar::all(220));
    document.analysis_bgr(cv::Rect(430, 300, 170, 200)).setTo(cv::Scalar(100, 150, 210));
    document.analysis_bgr(crease).setTo(cv::Scalar(70, 110, 140));
    document.analysis_bgr(print).setTo(cv::Scalar::all(30));
    layers.printed = cv::Mat(800, 600, CV_8U, cv::Scalar(0));
    layers.handwriting = cv::Mat(800, 600, CV_8U, cv::Scalar(0));
    layers.printed(crease).setTo(255);
    layers.printed(print).setTo(255);
    PaperOutline paper;
    paper.confidence = .95;
    paper.boundary = {{60, 60}, {500, 60}, {500, 740}, {60, 740}};
    paper.observed_mask = layerPageMask(layers);
    json report;
    const auto result = layerContentCropMask(document, fit, layers, false, &paper, {}, &report);
    require(cv::countNonZero(result(crease)) == 0 &&
                cv::countNonZero(result(print)) == print.area(),
            "early content return bypassed independently observed exterior material");
    require(report.at("exterior_color").at("rejected_pixels") == crease.area(),
            "integrated exterior-color diagnostics lost the exact excluded pixels");
    for (const auto protection :
         {"frame", "confidence", "missing observed mask", "underlying sheet"}) {
        auto protected_paper = paper;
        if (std::string(protection) == "frame")
            protected_paper.diagnostics["frame_filled"] = true;
        else if (std::string(protection) == "confidence")
            protected_paper.confidence = std::numeric_limits<double>::quiet_NaN();
        else if (std::string(protection) == "missing observed mask")
            protected_paper.observed_mask.release();
        else
            protected_paper.diagnostics["target_paper_on_sheet"] = json::object();
        Document unavailable;
        unavailable.assessment = json::object();
        const auto kept = layerContentCropMask(unavailable, fit, layers, false, &protected_paper);
        require(cv::norm(kept, layers.printed, cv::NORM_INF) == 0,
                "absent or unreliable exterior evidence changed original content");
    }
}

void handwritingAfterFinalPrintRejection() {
    Document document;
    document.assessment = json::object();
    document.analysis_bgr = cv::Mat(800, 600, CV_8UC3, cv::Scalar::all(50));
    PageResult fit;
    LayerMeasurements layers;
    layers.labels = cv::Mat(800, 600, CV_8U, cv::Scalar(static_cast<int>(Layer::Foreground)));
    const cv::Rect sheet(60, 60, 440, 680), false_print(461, 369, 7, 18), writing(180, 270, 90, 10),
        false_writing(470, 425, 7, 18), outside(530, 600, 7, 18), true_print(200, 170, 20, 10),
        dust(300, 650, 3, 3);
    layers.labels(sheet).setTo(static_cast<int>(Layer::Page));
    layers.labels(writing).setTo(static_cast<int>(Layer::Handwriting));
    document.analysis_bgr(sheet).setTo(cv::Scalar::all(220));
    document.analysis_bgr(cv::Rect(430, 300, 170, 200)).setTo(cv::Scalar(100, 150, 210));
    for (const auto mark : {false_print, false_writing})
        document.analysis_bgr(mark).setTo(cv::Scalar(70, 110, 140));
    document.analysis_bgr(writing).setTo(cv::Scalar::all(70));
    layers.printed = cv::Mat::zeros(800, 600, CV_8U);
    layers.handwriting = cv::Mat::zeros(800, 600, CV_8U);
    layers.printed(false_print).setTo(255);
    for (const auto mark : {writing, false_writing, outside})
        layers.handwriting(mark).setTo(255);
    const auto printed_before = layers.printed.clone(),
               handwriting_before = layers.handwriting.clone();
    PaperOutline paper;
    paper.confidence = .95;
    paper.boundary = {{60, 60}, {500, 60}, {500, 740}, {60, 740}};
    paper.observed_mask = layerPageMask(layers);
    json report;
    const auto result = layerContentCropMask(document, fit, layers, false, &paper, {}, &report);
    require(cv::countNonZero(result(writing)) == writing.area() &&
                cv::countNonZero(result) == writing.area(),
            "last rejected print suppressed valid handwriting or restored foreign marks");
    require(report.at("exterior_color").at("rejected_pixels") == false_print.area() &&
                report.at("handwriting_fallback").at("exterior_color").at("rejected_pixels") ==
                    false_writing.area() &&
                report.at("handwriting_fallback").at("page_ownership").at("excluded_pixels") ==
                    outside.area(),
            "fallback diagnostics lost the independent print and handwriting exclusions");
    require(cv::norm(layers.printed, printed_before, cv::NORM_INF) == 0 &&
                cv::norm(layers.handwriting, handwriting_before, cv::NORM_INF) == 0,
            "post-filter fallback mutated original classification");

    layers.printed(true_print).setTo(255);
    const auto surviving = layerContentCropMask(document, fit, layers, false, &paper, {}, &report);
    require(cv::countNonZero(surviving) == true_print.area() &&
                !report.contains("handwriting_fallback"),
            "surviving real print no longer excludes handwriting");
    const auto explicit_handwriting = layerContentCropMask(document, fit, layers, true, &paper);
    require(cv::countNonZero(explicit_handwriting) == true_print.area() + writing.area(),
            "explicit handwriting selection changed or bypassed ownership");

    layers.printed.setTo(0);
    layers.printed(outside).setTo(255);
    layers.handwriting(false_writing).setTo(0);
    const auto hard_boundary = layerContentCropMask(document, fit, layers, false, nullptr);
    require(cv::countNonZero(hard_boundary) == writing.area(),
            "hard fold ownership lost fallback or readmitted other-page handwriting");

    layers.printed.setTo(0);
    layers.printed(false_print).setTo(255);
    layers.handwriting(outside).setTo(0);
    layers.handwriting(dust).setTo(255);
    document.assessment["reason"] = "blank";
    const auto blank_assessed =
        layerContentCropMask(document, fit, layers, false, &paper, {}, &report);
    require(cv::countNonZero(blank_assessed) == writing.area() &&
                report.at("handwriting_fallback").at("input_pixels_after_blank_traces") ==
                    writing.area(),
            "fallback readmitted blank-page dust or suppressed substantial handwriting");
    PipelineCallbacks callbacks;
    callbacks.cancelled = [] { return true; };
    bool cancelled = false;
    try {
        layerContentCropMask(document, fit, layers, false, &paper, callbacks);
    } catch (const OperationCancelled &) {
        cancelled = true;
    }
    require(cancelled, "handwriting fallback ignored cancellation");
}

void newStandalonePrintConfidence() {
    Scene scene;
    const std::vector<cv::Point> original{{60, 60}, {539, 60}, {539, 399}, {60, 399}};
    cv::Mat unresolved(scene.ink.size(), CV_8U, cv::Scalar(0));
    const cv::Rect old_faint(150, 240, 4, 10), new_faint(150, 640, 4, 10),
        new_speck(300, 640, 3, 9), established(100, 220, 15, 20), artwork(350, 580, 60, 60),
        crossing(200, 390, 5, 30), sheet_edge(61, 650, 2, 9);
    for (const auto box :
         {old_faint, new_faint, new_speck, established, artwork, crossing, sheet_edge})
        scene.ink(box).setTo(255);
    for (const auto box : {old_faint, new_faint, new_speck, crossing, sheet_edge})
        unresolved(box).setTo(255);
    unresolved(cv::Rect(350, 580, 30, 60)).setTo(255);
    scene.classic.at<uchar>(old_faint.tl()) = 255;
    scene.classic.at<uchar>(new_faint.tl()) = 255;
    const auto before = scene.ink.clone(), evidence_before = unresolved.clone();
    json report;
    const auto refine = [&](bool light = false, const PipelineCallbacks &callbacks = {}) {
        return corroborateNewStandalonePrint(scene.ink, scene.ink, unresolved, scene.paper,
                                             scene.paper, scene.classic, original, light, report,
                                             callbacks);
    };
    const auto result = refine();
    require(cv::countNonZero(result(new_speck)) == 0,
            "uncorroborated new standalone unresolved print extended the crop");
    for (const auto box : {old_faint, new_faint, established, artwork, crossing, sheet_edge})
        require(
            cv::countNonZero(result(box)) == box.area(),
            "new-print confidence removed established, partially supported or uncertain content");
    require(report.at("rejected_components") == 1 &&
                report.at("rejected_pixels") == new_speck.area(),
            "new-print diagnostics disagree with the actual removed mask");
    require(cv::norm(refine(true), before, cv::NORM_INF) == 0,
            "light original ink used a dark-ink negative witness");
    scene.classic.setTo(0);
    require(cv::norm(refine(), before, cv::NORM_INF) == 0 &&
                report.at("preserved_reason") == "classic misses established unresolved print",
            "classic-missed faint original survived while its identical new glyph was removed");
    require(cv::norm(scene.ink, before, cv::NORM_INF) == 0 &&
                cv::norm(unresolved, evidence_before, cv::NORM_INF) == 0,
            "crop-only confidence changed exported classifications or evidence");
    PipelineCallbacks callbacks;
    callbacks.cancelled = [] { return true; };
    bool cancelled = false;
    try {
        refine(false, callbacks);
    } catch (const OperationCancelled &) {
        cancelled = true;
    }
    require(cancelled, "new-print confidence ignored cancellation");
    scene.classic.at<uchar>(old_faint.tl()) = 255;
    require(cv::norm(corroborateNewStandalonePrint(scene.ink, scene.ink, unresolved, scene.paper,
                                                   scene.paper, scene.classic, {}, false, report),
                     before, cv::NORM_INF) == 0,
            "missing original page was interpreted as newly recovered content");
}

void actualStandaloneFaintPrint() {
    const auto image = cv::imread(DEWARPER_LAYER_CONTENT_FIXTURE);
    require(!image.empty() && image.size() == cv::Size(1400, 1400),
            "faint standalone-print fixture is missing or has the wrong size");
    const auto size = image.size();
    cv::Mat page(size, CV_8U, cv::Scalar(0));
    page(cv::Rect(20, 20, 1360, 1360)).setTo(255);
    std::vector<cv::Rect> marks;
    for (const int x : {320, 460, 600})
        for (const int y : {680, 1180})
            marks.emplace_back(x - 8, y - 42, 48, 52);
    PageResult fit;
    json measurements;
    const auto layers = separateMarks(image, page, fit, .5, measurements, false, {});
    PaperOutline paper;
    paper.boundary = {{20, 20}, {1379, 20}, {1379, 1379}, {20, 1379}};
    const auto classic = detectPrintedContent(image, paper, false);
    cv::Mat support(size, CV_8U, cv::Scalar(0));
    for (const auto &box : classic.diagnostics.at("component_bounds"))
        support(
            cv::Rect(box[0].get<int>(), box[1].get<int>(), box[2].get<int>(), box[3].get<int>()))
            .setTo(255);
    json report;
    const auto content = corroborateNewStandalonePrint(
        layers.printed, layers.printed, layers.ambiguous_print, page, page, support,
        {{20, 20}, {1379, 20}, {1379, 900}, {20, 900}}, false, report);
    for (const auto box : marks) {
        require(cv::countNonZero(layers.printed(box)) > 100 &&
                    cv::norm(layers.printed(box), layers.ambiguous_print(box), cv::NORM_INF) == 0,
                "faint-print control did not exercise actual standalone unresolved Print");
        require(cv::norm(content(box), layers.printed(box), cv::NORM_INF) == 0,
                "new-print corroboration lost a real classified faint numeral");
    }
}

void finalPageOwnership() {
    Document document;
    document.assessment = json::object();
    PageResult fit;
    const cv::Size size(600, 800);
    LayerMeasurements layers;
    layers.labels = cv::Mat(size, CV_8U, cv::Scalar(static_cast<int>(Layer::Foreground)));
    layers.labels(cv::Rect(100, 40, 460, 720)).setTo(static_cast<int>(Layer::Page));
    layers.printed = cv::Mat::zeros(size, CV_8U);
    layers.handwriting = cv::Mat::zeros(size, CV_8U);
    layers.ambiguous_print = cv::Mat::zeros(size, CV_8U);
    const cv::Rect print(300, 200, 12, 20), foreign_print(70, 200, 12, 20),
        handwriting(300, 300, 12, 20), foreign_handwriting(70, 300, 12, 20),
        ambiguous(300, 400, 12, 20), foreign_ambiguous(70, 400, 12, 20);
    for (const auto box : {print, foreign_print})
        layers.printed(box).setTo(255);
    for (const auto box : {handwriting, foreign_handwriting})
        layers.handwriting(box).setTo(255);
    for (const auto box : {ambiguous, foreign_ambiguous})
        layers.ambiguous_print(box).setTo(255);
    const auto original_printed = layers.printed.clone(),
               original_handwriting = layers.handwriting.clone(),
               original_ambiguous = layers.ambiguous_print.clone(),
               original_labels = layers.labels.clone();
    for (const bool include_handwriting : {false, true}) {
        json report;
        const auto content =
            layerContentCropMask(document, fit, layers, include_handwriting, nullptr, {}, &report);
        require(cv::countNonZero(content(print)) == print.area(),
                "hard page ownership removed target-page print without classic evidence");
        require(cv::countNonZero(content(foreign_print)) == 0 &&
                    cv::countNonZero(content(foreign_handwriting)) == 0,
                "no-paper return restored content across the accepted page boundary");
        require(cv::countNonZero(content(handwriting)) ==
                    (include_handwriting ? handwriting.area() : 0),
                "hard page ownership changed the handwriting inclusion policy");
        require(report.at("page_ownership").at("excluded_pixels") ==
                    foreign_print.area() + (include_handwriting ? foreign_handwriting.area() : 0),
                "hard page ownership diagnostics lost excluded pixels");
    }
    auto no_print = layers;
    no_print.printed = cv::Mat(size, CV_8U, cv::Scalar(0));
    const auto fallback = layerContentCropMask(document, fit, no_print, false, nullptr);
    require(cv::countNonZero(fallback(handwriting)) == handwriting.area() &&
                cv::countNonZero(fallback(foreign_handwriting)) == 0,
            "handwriting fallback bypassed accepted page ownership");

    document.analysis_bgr = cv::Mat(size, CV_8UC3, cv::Scalar::all(240));
    for (const auto box : {print, foreign_print})
        document.analysis_bgr(box).setTo(cv::Scalar::all(15));
    auto recovery_layers = layers;
    recovery_layers.ambiguous_print = cv::Mat(size, CV_8U, cv::Scalar(0));
    for (const auto box : {ambiguous, foreign_ambiguous}) {
        cv::rectangle(document.analysis_bgr, box, cv::Scalar::all(15), 1);
        cv::rectangle(recovery_layers.ambiguous_print, box, cv::Scalar(255), 1);
    }
    const auto recovery_before = recovery_layers.ambiguous_print.clone();
    PaperOutline paper;
    paper.confidence = .8;
    paper.boundary = {{40, 40}, {560, 40}, {560, 760}, {40, 760}};
    json report;
    const auto recovered =
        layerContentCropMask(document, fit, recovery_layers, false, &paper, {}, &report);
    if (cv::countNonZero(recovered(ambiguous)) != cv::countNonZero(recovery_before(ambiguous)))
        std::cerr << "Positive ownership fixture: " << report.dump() << '\n';
    require(cv::countNonZero(recovered(ambiguous)) == cv::countNonZero(recovery_before(ambiguous)),
            "classic-corroborated positive recovery did not exercise the final ownership path");
    require(cv::countNonZero(recovered(foreign_print)) == 0 &&
                cv::countNonZero(recovered(foreign_ambiguous)) == 0,
            "classic corroboration restored another page's printed or ambiguous content");
    require(report.at("ambiguous_print_recovery").at("admitted_components") == 1,
            "far-side ambiguous component was reported as an accepted recovery");
    require(cv::countNonZero(layers.printed != original_printed) == 0 &&
                cv::countNonZero(layers.handwriting != original_handwriting) == 0 &&
                cv::countNonZero(layers.ambiguous_print != original_ambiguous) == 0 &&
                cv::countNonZero(recovery_layers.ambiguous_print != recovery_before) == 0 &&
                cv::countNonZero(layers.labels != original_labels) == 0,
            "content ownership mutated the published layer measurements");
}
} // namespace

int main() {
    try {
        outsideFrame();
        exteriorTraceAndDetachedMarks();
        classicCorroborationAndFrameProtection();
        detachedStampAndEdgeRule();
        partiallyFrameClippedPaper();
        cancellationAndInvalidEvidence();
        materialMajorityEquivalence();
        nonfinitePaperEvidencePreservesContent();
        unresolvedOriginalInkEvidence();
        componentCorroborationAndInteriorOwnership();
        finalPageOwnership();
        exteriorColorOnEveryReturn();
        handwritingAfterFinalPrintRejection();
        newStandalonePrintConfidence();
        actualStandaloneFaintPrint();
        std::cout << "Layer content ownership checks passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
