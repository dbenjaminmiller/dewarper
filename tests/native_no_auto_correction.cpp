#include "dewarper/pipeline.hpp"
#include "dewarper/project_batch.hpp"
#include "../src/pipeline_internal.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;
using json = nlohmann::json;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

struct Photograph {
    fs::path path;
    std::array<cv::Point2d, 4> corners, print;
};
Photograph photographedPage(const fs::path &path, int shift = 0) {
    cv::Mat flat(800, 600, CV_8UC3, cv::Scalar(232, 238, 240));
    cv::Rect printed;
    for (int row = 0; row < 18; ++row) {
        const auto line = "The little birds fly above the old field " + std::to_string(row);
        const cv::Point origin(60, 100 + row * 36);
        int baseline = 0;
        const auto size = cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX, .62, 2, &baseline);
        const cv::Rect box(origin.x, origin.y - size.height, size.width, size.height + baseline);
        printed = row ? printed | box : box;
        cv::putText(flat, line, origin, cv::FONT_HERSHEY_SIMPLEX, .62, cv::Scalar::all(30), 2,
                    cv::LINE_AA);
    }
    const std::array<cv::Point2f, 4> page{{{0, 0}, {599, 0}, {599, 799}, {0, 799}}};
    const auto x0 = static_cast<float>(printed.x), y0 = static_cast<float>(printed.y),
               x1 = static_cast<float>(printed.br().x), y1 = static_cast<float>(printed.br().y);
    const std::array<cv::Point2f, 4> print{{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}};
    const auto dx = static_cast<float>(shift);
    const std::array<cv::Point2f, 4> placed{
        {{180 + dx, 150}, {740 + dx, 190}, {780 + dx, 1050}, {130 + dx, 1080}}};
    const cv::Mat homography = cv::getPerspectiveTransform(page.data(), placed.data());
    cv::Mat photo(1200, 900, CV_8UC3, cv::Scalar(60, 70, 80));
    cv::warpPerspective(flat, photo, homography, photo.size(), cv::INTER_LINEAR,
                        cv::BORDER_TRANSPARENT);
    cv::imwrite(path.string(), photo);
    Photograph photograph{path, {}, {}};
    std::vector<cv::Point2f> mapped;
    cv::perspectiveTransform(std::vector<cv::Point2f>(print.begin(), print.end()), mapped,
                             homography);
    for (std::size_t corner = 0; corner < 4; ++corner) {
        photograph.corners[corner] = placed[corner];
        photograph.print[corner] = mapped[corner];
    }
    return photograph;
}
fs::path spread(const fs::path &path) {
    cv::Mat pixels(400, 640, CV_8UC3, cv::Scalar(45, 42, 40));
    for (const int left : {30, 325}) {
        pixels(cv::Rect(left, 30, 286, 341)).setTo(cv::Scalar(232, 238, 240));
        for (int y = 60; y < 350; y += 14)
            pixels(cv::Rect(left + 20, y, 246, 5)).setTo(cv::Scalar(30, 30, 30));
    }
    cv::imwrite(path.string(), pixels);
    return path;
}

AnalysisOptions noAutoCorrection() {
    AnalysisOptions options;
    options.correction = Correction::None;
    options.orientation = 0;
    return options;
}

bool asPhotographed(const Document &document, std::size_t page = 0) {
    const auto scale = document.analysis_scale;
    const auto origin = sourceToPage(document, page, {0., 0.});
    for (const cv::Point2d source : {cv::Point2d(899., 0.), cv::Point2d(450., 600.),
                                     cv::Point2d(0., 1199.), cv::Point2d(123.5, 987.25)}) {
        const auto flat = sourceToPage(document, page, source);
        if (cv::norm(flat - origin - source * scale) > 1e-6 ||
            cv::norm(pageToSource(document, page, flat) - source) > 1e-6)
            return false;
    }
    return true;
}
std::array<cv::Point2d, 4> referenceCorners(const PageModel &model) {
    const auto b = model.music_bounds;
    return {cv::Point2d(b[0], b[1]), {b[2], b[1]}, {b[2], b[3]}, {b[0], b[3]}};
}
void placeRectangle(Document &document, const std::array<cv::Point2d, 4> &corners) {
    addPerspectiveRectangle(document, 0);
    for (int corner = 0; corner < 4; ++corner) {
        std::uint64_t id = 0;
        for (const auto &control : document.pages[0].controls)
            if (control.music_corner == corner)
                id = control.id;
        require(id != 0, "the perspective rectangle has no corner " + std::to_string(corner));
        moveControlPoint(document, 0, id, sourceToPage(document, 0, corners[corner]));
    }
}
bool onReferenceCorners(const Document &document, const std::array<cv::Point2d, 4> &points,
                        double tolerance) {
    const auto reference = referenceCorners(document.pages[0].model);
    for (std::size_t corner = 0; corner < 4; ++corner)
        if (cv::norm(sourceToPage(document, 0, points[corner]) - reference[corner]) > tolerance)
            return false;
    return true;
}
bool samePixels(const cv::Mat &a, const cv::Mat &b) {
    return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0;
}
void forget(json &value, const char *key) {
    if (value.is_object()) {
        value.erase(key);
        for (auto &item : value.items())
            forget(item.value(), key);
    } else if (value.is_array())
        for (auto &item : value)
            forget(item, key);
}

void asReleased(json &value) {
    if (value.is_object()) {
        if (const auto found = value.find("correction"); found != value.end()) {
            if (found->is_string())
                value["auto_correction"] = *found != "none";
            else if (*found == 2)
                value["music"] = 3;
            value.erase("correction");
        }
        for (auto &item : value.items())
            asReleased(item.value());
    } else if (value.is_array())
        for (auto &item : value)
            asReleased(item);
}

void checkOpened(const fs::path &folder) {
    const auto photo = photographedPage(folder / "askew.png");
    auto options = noAutoCorrection();
    options.page_count = 2;
    std::vector<Message> warnings;
    PipelineCallbacks callbacks;
    callbacks.warning = [&warnings](const Message &message) { warnings.push_back(message); };
    const auto document = openDocument(photo.path, options, callbacks);
    require(warnings.empty(), "an image opened with No Auto-Correction warned");
    require(document.pages.size() == 1, "No Auto-Correction did not make one page");
    const auto &page = document.pages[0];
    require(detail::withoutAutoCorrection(page) &&
                page.model.diagnostics.value("mode", "") == "passthrough" && page.staves.empty() &&
                !page.evidence && !page.automatic_model,
            "an image opened with No Auto-Correction was analysed");
    require(page.controls.empty(), "a page with No Auto-Correction has handles it did not observe");
    require(document.assessment.value("reason", "") == "no_auto_correction",
            "No Auto-Correction was not the document's reason to pass the photograph through");
    require(!corrects(document.options) && document.options.page_count == 2,
            "the document did not keep its options");
    require(asPhotographed(document), "a page with No Auto-Correction is not the photograph");
    const auto size = analysisSize(document);
    const auto reference = referenceCorners(page.model);
    require(std::abs(reference[2].x - reference[0].x - size.width * .5) < 1e-9 &&
                std::abs(reference[2].y - reference[0].y - size.height * .5) < 1e-9 &&
                cv::norm(pageToSource(document, 0, (reference[0] + reference[2]) * .5) -
                         cv::Point2d(size.width * .5, size.height * .5) / document.analysis_scale) <
                    1e-6,
            "the reference area of a page with No Auto-Correction is not the photograph's middle");
    require(automaticControlPoints(document, 0) && !controlPointsClearable(document, 0) &&
                !perspectiveRectangleShown(document, 0) &&
                !perspectiveRectangleResettable(document, 0),
            "a page with No Auto-Correction has corrections to reset or clear");

    const auto blank = folder / "blank.png";
    cv::imwrite(blank.string(), cv::Mat(600, 450, CV_8UC3, cv::Scalar(238, 240, 241)));
    AnalysisOptions music;
    music.music = true;
    music.orientation = 0;
    bool refused = false;
    try {
        (void)openDocument(blank, music);
    } catch (const std::exception &) {
        refused = true;
    }
    require(refused, "the analysis took music on a blank photograph");
    music.correction = Correction::None;
    const auto uncorrected = openDocument(blank, music);
    require(uncorrected.pages.size() == 1 && detail::withoutAutoCorrection(uncorrected.pages[0]),
            "No Auto-Correction failed where the analysis would have");
    require(uncorrected.assessment.value("reason", "") != "blank",
            "No Auto-Correction took a blank photograph for a blank page");

    const auto written = exportDocument(document, folder / "as-is.tif");
    require(written.size() == 1 && written[0].passthrough_reason == "no_auto_correction",
            "an image with No Auto-Correction did not export as it is");
    require(samePixels(cv::imread(written[0].output.string(), cv::IMREAD_COLOR),
                       cv::imread(photo.path.string(), cv::IMREAD_COLOR)),
            "the export of an image with No Auto-Correction is not the photograph");
}

void checkCrops(const fs::path &folder) {
    const auto photo = photographedPage(folder / "cropped.png");
    const auto document = openDocument(photo.path, noAutoCorrection());
    std::vector<cv::Point2f> page;
    for (const auto &corner : photo.corners) {
        const auto flat = sourceToPage(document, 0, corner);
        page.emplace_back(static_cast<float>(flat.x), static_cast<float>(flat.y));
    }
    const auto inside = [&page](cv::Point2d point) {
        return cv::pointPolygonTest(
            page, cv::Point2f(static_cast<float>(point.x), static_cast<float>(point.y)), true);
    };
    for (const std::string crop : {"tight", "loose", "content", "content-layer"}) {
        RenderOptions rendering;
        rendering.crop = crop;
        const auto canvas = planCanvas(document, 0, rendering);
        require(canvas.crop_failure_code.empty() && !canvas.crop.is_null(),
                "the " + crop + " crop of a page with No Auto-Correction found no page");
        const cv::Point2d low = canvas.origin,
                          high =
                              canvas.origin + cv::Point2d((canvas.size.width - 1) / canvas.ppu,
                                                          (canvas.size.height - 1) / canvas.yppu);
        const std::array<cv::Point2d, 4> box{low, {high.x, low.y}, high, {low.x, high.y}};
        std::cout << crop << " crop: " << low << " to " << high << '\n';
        constexpr double outline = 10.;
        if (crop == "loose") {
            for (const auto &corner : page)
                require(corner.x >= low.x - outline && corner.y >= low.y - outline &&
                            corner.x <= high.x + outline && corner.y <= high.y + outline,
                        "the loose crop of a page with No Auto-Correction cut into its page");
            continue;
        }
        for (const auto &corner : box)
            require(inside(corner) >= -outline,
                    "the " + crop + " crop of a page with No Auto-Correction took in the table");
        for (const auto &corner : photo.print) {
            const auto flat = sourceToPage(document, 0, corner);
            require(flat.x >= low.x - 8 && flat.y >= low.y - 8 && flat.x <= high.x + 8 &&
                        flat.y <= high.y + 8,
                    "the " + crop + " crop of a page with No Auto-Correction cut its print");
        }
    }
}

void checkCorrections(const fs::path &folder) {
    const auto photo = photographedPage(folder / "corrected.png");
    const auto document = openDocument(photo.path, noAutoCorrection());
    auto corrected = document;
    addPerspectiveRectangle(corrected, 0);
    require(perspectiveRectangleShown(corrected, 0) && asPhotographed(corrected) &&
                automaticControlPoints(corrected, 0),
            "a perspective rectangle added to a page with No Auto-Correction corrected it");
    {
        const auto reference = referenceCorners(corrected.pages[0].model);
        for (const auto &control : corrected.pages[0].controls)
            require(control.music_corner >= 0 &&
                        cv::norm(control.position - reference[control.music_corner]) < 1e-9,
                    "the perspective rectangle does not start on the reference rectangle");
    }
    removePerspectiveRectangle(corrected, 0);
    placeRectangle(corrected, photo.corners);
    require(onReferenceCorners(corrected, photo.corners, .05),
            "the perspective rectangle did not correct the page's corners onto a rectangle");
    require(!controlPointsClearable(corrected, 0) && automaticControlPoints(corrected, 0),
            "a page corrected by its rectangle alone has points to delete or reset");
    const auto written = exportDocument(corrected, folder / "rectangle.tif");
    const auto exported = cv::imread(written.at(0).output.string(), cv::IMREAD_COLOR);
    require(written[0].passthrough_reason.empty() &&
                !samePixels(exported, cv::imread(photo.path.string(), cv::IMREAD_COLOR)),
            "a page corrected by its rectangle exported as the photograph");

    auto pointed = corrected;
    const auto middle = sourceToPage(pointed, 0, {450., 600.});
    const auto id = addControlPoint(pointed, 0, middle);
    moveControlPoint(pointed, 0, id, middle + cv::Point2d(12., 8.));
    require(!automaticControlPoints(pointed, 0) &&
                cv::norm(sourceToPage(pointed, 0, {450., 600.}) - middle) > 5.,
            "a control point did not correct a page with No Auto-Correction");
    const auto top = sourceToPage(pointed, 0, {300., 400.}),
               bottom = sourceToPage(pointed, 0, {320., 800.});
    addGuide(pointed, 0, top, bottom, 0);
    auto reset = pointed;
    resetControlPoints(reset, 0);
    require(automaticControlPoints(reset, 0) && perspectiveRectangleShown(reset, 0) &&
                onReferenceCorners(reset, photo.corners, .05) &&
                detail::withoutAutoCorrection(reset.pages[0]) && !reset.pages[0].automatic_model,
            "Reset Staff Points did not return a page with No Auto-Correction to its rectangle");
    auto cleared = pointed;
    clearControlPoints(cleared, 0);
    require(cleared.pages[0].controls.size() == 4 && perspectiveRectangleShown(cleared, 0) &&
                onReferenceCorners(cleared, photo.corners, .05) &&
                !cleared.pages[0].automatic_model &&
                detail::withoutAutoCorrection(cleared.pages[0]) &&
                !controlPointsClearable(cleared, 0) && automaticControlPoints(cleared, 0),
            "Delete All Staff Points did not leave the page corrected by its rectangle alone");
    {
        auto alone = document;
        const auto added = addControlPoint(alone, 0, middle);
        moveControlPoint(alone, 0, added, middle + cv::Point2d(-10., 6.));
        resetControlPoints(alone, 0);
        require(alone.pages[0].controls.empty() && asPhotographed(alone),
                "Reset Staff Points left a point on a page with No Auto-Correction");
    }

    const auto session = folder / "corrected.dewarper";
    saveSession(session, corrected);
    const auto saved = readProjectJson(session);
    require(saved.value("version", 0) == 7 &&
                saved.at("analysis").value("correction", "") == "none",
            "a session did not record Correction type None");
    const auto restored = loadSession(session);
    require(!corrects(restored.options) && restored.pages.size() == 1 &&
                detail::withoutAutoCorrection(restored.pages[0]) &&
                restored.pages[0].controls.size() == corrected.pages[0].controls.size() &&
                onReferenceCorners(restored, photo.corners, .05),
            "a session did not keep a page with No Auto-Correction and its rectangle");
    const auto plain_session = folder / "as-is.dewarper";
    saveSession(plain_session, document);
    const auto plain = loadSession(plain_session);
    require(!corrects(plain.options) && plain.pages[0].controls.empty() &&
                detail::withoutAutoCorrection(plain.pages[0]) && asPhotographed(plain) &&
                automaticControlPoints(plain, 0) && !controlPointsClearable(plain, 0),
            "a session did not keep a page with No Auto-Correction as it is");
}

void checkProjects(const fs::path &folder) {
    const auto photo = photographedPage(folder / "project-uncorrected.png");
    const auto other = photographedPage(folder / "project-automatic.png", 20);
    auto uncorrected = openDocument(photo.path, noAutoCorrection());
    placeRectangle(uncorrected, photo.corners);
    AnalysisOptions automatic_options;
    automatic_options.orientation = 0;
    const auto automatic = openDocument(other.path, automatic_options);
    require(!detail::withoutAutoCorrection(automatic.pages[0]),
            "an image corrected automatically was made without its correction");
    BatchProject project;
    project.images.emplace_back(std::make_shared<Document>(uncorrected), RenderOptions{});
    project.images.emplace_back(std::make_shared<Document>(automatic), RenderOptions{});
    PendingImage waiting;
    waiting.source = fs::absolute(photographedPage(folder / "project-waiting.png", -20).path);
    waiting.applied_settings = settingsDraftOf(noAutoCorrection(), RenderOptions{});
    require(waiting.applied_settings->correction == 2 && waiting.applied_settings->music == 0 &&
                !corrects(draftAnalysis(*waiting.applied_settings)),
            "No Auto-Correction is not the Correction choice 2");
    project.pending_images.push_back(waiting);
    project.storePendingImages();
    ProjectDefaults defaults;
    defaults.analysis = noAutoCorrection();
    initializeProjectDefaults(project, defaults);
    require(project.gui_state.at("import_defaults").value("correction", -1) == 2 &&
                project.gui_state.at("import_defaults").value("music", -1) == 0,
            "the import defaults did not record Correction type None");
    const auto file = folder / "uncorrected.dewarper";
    saveProject(file, project);
    const auto saved = readProjectJson(file);
    require(saved.value("version", 0) == 7, "a project was not saved as version 7");
    const BatchProject loaded(loadProject(file));
    require(!corrects(loaded.images.at(0).analysisOptions(0)) &&
                !corrects(loaded.images[0].document->options) &&
                corrects(loaded.images.at(1).analysisOptions(0)),
            "a project did not keep its images' Content");
    require(onReferenceCorners(*loaded.images[0].document, photo.corners, .05),
            "a project did not keep the rectangle of an image with No Auto-Correction");
    require(loaded.pending_images.size() == 1 && loaded.pending_images[0].applied_settings &&
                loaded.pending_images[0].applied_settings->correction == 2,
            "a project did not keep a waiting image's No Auto-Correction");
    require(!corrects(importSettings(loaded, loaded.pending_images[0]).analysis),
            "a waiting image is not corrected with its No Auto-Correction");
    {
        BatchProject defaults_only;
        defaults_only.gui_state = loaded.gui_state;
        PendingImage plain;
        plain.source = waiting.source;
        require(!corrects(importSettings(defaults_only, plain).analysis),
                "the import defaults' No Auto-Correction is not taken");
    }

    auto released = saved;
    asReleased(released);
    released["version"] = 5;
    const auto released_file = folder / "released.dewarper";
    writeProjectJson(released_file, released);
    const BatchProject reopened(loadProject(released_file));
    require(!corrects(reopened.images.at(0).analysisOptions(0)) &&
                corrects(reopened.images.at(1).analysisOptions(0)) &&
                reopened.images[1].analysisOptions(0).correction == Correction::Full,
            "a project of 1.0 did not keep its images' No Auto-Correction as Correction type None");
    require(reopened.pending_images.size() == 1 &&
                reopened.pending_images[0].applied_settings->correction == 2 &&
                reopened.pending_images[0].applied_settings->music == 0 &&
                !corrects(importSettings(reopened, reopened.pending_images[0]).analysis),
            "a waiting image's Content No Auto-Correction of 1.0 is not Correction type None");
    {
        BatchProject defaults_only;
        defaults_only.gui_state = reopened.gui_state;
        PendingImage plain;
        plain.source = waiting.source;
        const auto taken = importSettings(defaults_only, plain).analysis;
        require(!corrects(taken) && !taken.music,
                "the import defaults' Content No Auto-Correction of 1.0 is not Correction type "
                "None and Content Automatic");
    }

    auto older = saved;
    forget(older, "correction");
    forget(older, "auto_correction");
    older["version"] = 3;
    const auto older_file = folder / "older.dewarper";
    writeProjectJson(older_file, older);
    SettingDefaults uncorrecting;
    uncorrecting.analysis = noAutoCorrection();
    const auto opened = loadProject(older_file, {}, uncorrecting);
    require(corrects(opened.images.at(1).analysisOptions(0)) &&
                corrects(opened.images[1].document->options),
            "an image of a project saved before No Auto-Correction lost its correction");
    auto unrecorded = older;
    forget(unrecorded["images"][1], "music");
    writeProjectJson(older_file, unrecorded);
    const auto defaulted = loadProject(older_file, {}, uncorrecting);
    require(!corrects(defaulted.images.at(1).analysisOptions(0)),
            "a Content a project does not record did not take the default");
}

void checkProjectChanges(const fs::path &folder) {
    const auto photo = photographedPage(folder / "changed.png");
    AnalysisOptions automatic;
    automatic.orientation = 0;
    const auto fresh = openDocument(photo.path, automatic);
    ProjectImage image(std::make_shared<Document>(fresh));
    {
        auto document = std::make_shared<Document>(*image.document);
        cv::Point2d low(1e300, 1e300), high(-1e300, -1e300);
        for (const auto &corner : photo.corners) {
            const auto flat = sourceToPage(*document, 0, corner);
            low = {std::min(low.x, flat.x), std::min(low.y, flat.y)};
            high = {std::max(high.x, flat.x), std::max(high.y, flat.y)};
        }
        setCustomCrop(*document, 0, std::array<double, 4>{low.x, low.y, high.x, high.y});
        image.document = document;
    }
    const auto cropCorners = [](const Document &document) {
        const auto crop = *document.pages[0].custom_crop;
        std::array<cv::Point2d, 4> corners;
        const std::array<cv::Point2d, 4> flat{cv::Point2d(crop[0], crop[1]),
                                              {crop[2], crop[1]},
                                              {crop[2], crop[3]},
                                              {crop[0], crop[3]}};
        for (std::size_t corner = 0; corner < 4; ++corner)
            corners[corner] = pageToSource(document, 0, flat[corner]);
        return corners;
    };
    const auto framed = cropCorners(*image.document);
    auto options = image.analysisOptions(0);
    options.correction = Correction::None;
    reanalyzeProjectPage(image, 0, options);
    const auto &uncorrected = *image.document;
    require(uncorrected.pages.size() == 1 && detail::withoutAutoCorrection(uncorrected.pages[0]) &&
                !corrects(uncorrected.options) && !corrects(image.analysisOptions(0)) &&
                asPhotographed(uncorrected),
            "an image given No Auto-Correction is not the photograph");
    require(uncorrected.pages[0].custom_crop && uncorrected.pages[0].custom_crop_active,
            "an image given No Auto-Correction lost its custom crop");
    {
        const auto crop = *uncorrected.pages[0].custom_crop;
        for (const auto &corner : framed) {
            const auto flat = sourceToPage(uncorrected, 0, corner);
            require(flat.x >= crop[0] - 1. && flat.y >= crop[1] - 1. && flat.x <= crop[2] + 1. &&
                        flat.y <= crop[3] + 1.,
                    "the custom crop of an image given No Auto-Correction lost its content");
        }
    }
    options.correction = Correction::Full;
    reanalyzeProjectPage(image, 0, options);
    const auto &again = *image.document;
    require(again.pages.size() == 1 && !detail::withoutAutoCorrection(again.pages[0]) &&
                corrects(again.options) && corrects(image.analysisOptions(0)),
            "an image was not corrected automatically after No Auto-Correction");
    for (const cv::Point2d source : {cv::Point2d(300., 300.), cv::Point2d(600., 900.)})
        require(cv::norm(sourceToPage(again, 0, source) - sourceToPage(fresh, 0, source)) < 1e-6,
                "an image corrected automatically again is not as its analysis corrects it");
    require(again.pages[0].custom_crop && again.pages[0].custom_crop_active,
            "an image corrected automatically again lost its custom crop");

    AnalysisOptions two;
    two.page_count = 2;
    two.orientation = 0;
    ProjectImage facing(
        std::make_shared<Document>(openDocument(spread(folder / "spread.png"), two)));
    require(facing.document->pages.size() == 2, "the spread is not two pages");
    facing.renderOptions(1).quarter_turns = 1;
    facing.setPageEnabled(0, false);
    const auto spread_before = facing.document;
    auto uncorrect = facing.analysisOptions(1);
    uncorrect.correction = Correction::None;
    require(!correctsWholeImage(facing, 1, uncorrect),
            "No Auto-Correction of a page of a spread is the whole image's");
    reanalyzeProjectPage(facing, 1, uncorrect);
    const auto &region = facing.document->pages[1].model.diagnostics.at("source_region");
    require(facing.document->pages.size() == 2 && facing.page_analysis.size() == 2 &&
                facing.renderOptions(1).quarter_turns == 1 && !facing.pageEnabled(0) &&
                detail::withoutAutoCorrection(facing.document->pages[1]) &&
                !corrects(facing.analysisOptions(1)) && corrects(facing.analysisOptions(0)) &&
                corrects(facing.document->options) &&
                region == spread_before->pages[1].model.diagnostics.at("source_region"),
            "a page of a spread given No Auto-Correction is not that page's own region as it is");
    require(sameRenderedPage(*spread_before, *facing.document, 0) &&
                facing.document->pages[0].model.diagnostics ==
                    spread_before->pages[0].model.diagnostics,
            "No Auto-Correction of a page of a spread changed the page facing it");
    {
        const auto &bounds = facing.document->pages[1].model.music_bounds;
        const auto low = pageToSource(*facing.document, 1, {bounds[0], bounds[1]}) *
                         facing.document->analysis_scale,
                   high = pageToSource(*facing.document, 1, {bounds[2], bounds[3]}) *
                          facing.document->analysis_scale;
        require(low.x >= region.at(0).get<double>() && high.x <= region.at(2).get<double>(),
                "a page of a spread given No Auto-Correction looks for its paper beyond its "
                "region");
    }
    auto correct = facing.analysisOptions(1);
    correct.correction = Correction::Full;
    reanalyzeProjectPage(facing, 1, correct);
    require(facing.document->pages.size() == 2 && facing.page_analysis.size() == 2 &&
                facing.renderOptions(1).quarter_turns == 1 &&
                !detail::withoutAutoCorrection(facing.document->pages[1]) &&
                sameRenderedPage(*spread_before, *facing.document, 0),
            "a page of a spread corrected automatically again is not fitted alone");

    auto turned = image.analysisOptions(0);
    turned.correction = Correction::None;
    turned.orientation.reset();
    reanalyzeProjectPage(image, 0, turned);
    require(image.document->pages.size() == 1 && !image.document->options.orientation &&
                detail::withoutAutoCorrection(image.document->pages[0]),
            "No Auto-Correction with another orientation is not the photograph");
}

void writeBatchProjects(const fs::path &folder) {
    const auto work = folder / "batch-projects";
    fs::remove_all(work);
    fs::create_directories(work);
    const auto as_is = photographedPage(work / "as-is.png");
    const auto rectangle = photographedPage(work / "rectangle.png", 15);
    const auto waiting = photographedPage(work / "waiting.png", -15);
    BatchProject project;
    project.images.emplace_back(
        std::make_shared<Document>(openDocument(as_is.path, noAutoCorrection())), RenderOptions{});
    auto corrected = openDocument(rectangle.path, noAutoCorrection());
    placeRectangle(corrected, rectangle.corners);
    const auto written = exportDocument(corrected, work / "rectangle-reference.tif");
    require(written.size() == 1, "the rectangle's reference was not written");
    project.images.emplace_back(std::make_shared<Document>(corrected), RenderOptions{});
    PendingImage pending;
    pending.source = fs::absolute(waiting.path);
    pending.applied_settings = settingsDraftOf(noAutoCorrection(), RenderOptions{});
    project.pending_images.push_back(pending);
    project.storePendingImages();
    saveProject(work / "no-auto-correction.dewarper", project);
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder = argc > 1
                                    ? fs::u8path(argv[1])
                                    : fs::temp_directory_path() / "dewarper-no-auto-correction";
        fs::create_directories(folder);
        if (argc > 2 && std::string(argv[2]) == "--batch-projects") {
            writeBatchProjects(folder);
            std::cout << "No Auto-Correction projects written.\n";
            return 0;
        }
        checkOpened(folder);
        checkCrops(folder);
        checkCorrections(folder);
        checkProjects(folder);
        checkProjectChanges(folder);
        std::cout << "No Auto-Correction checks passed.\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "No Auto-Correction check failed: " << error.what() << '\n';
        return 1;
    }
}
