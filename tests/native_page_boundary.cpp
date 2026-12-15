#include "dewarper/layer_separation.hpp"
#include "dewarper/pipeline.hpp"
#include "dewarper/project_batch.hpp"
#include "../src/page_boundary.hpp"
#include "../src/pipeline_internal.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

fs::path fixtures(const char *program) {
    if (const char *configured = std::getenv("DEWARPER_TEST_WORK"); configured && *configured)
        return fs::u8path(configured) / "facing";
    return fs::absolute(fs::u8path(program)).parent_path() / "checks" / "facing";
}
struct Spreads {
    fs::path music, blank, folder;
};

PageBoundary at(double top, double bottom) { return {{{top, 0.}, {bottom, 1.}}, {}}; }
AnalysisOptions dividedAt(const PageBoundary &boundary) {
    AnalysisOptions options;
    setPagesChoice(options, kManualPages, boundary);
    options.crinkled = false;
    return options;
}

void requireDivided(const Document &document, const std::string &name, bool crops = false) {
    require(document.pages.size() == 2, name + ": not two pages");
    const auto size = analysisSize(document);
    for (std::size_t page = 0; page < 2; ++page) {
        const auto bound = *detail::userBoundary(document, page);
        const auto run = bound.fold.points.back() - bound.fold.points.front();
        for (const auto &staff : document.pages[page].staves) {
            const double parted = 1. + 4. * staff.spacing() * std::abs(run.x / run.y);
            for (std::size_t i = 0; i < staff.x.size(); ++i)
                for (const double y : staff.y[i])
                    require(!std::isfinite(y) ||
                                bound.page_side * bound.fold.offset({staff.x[i], y}) >= -parted,
                            name + ": a staff was traced across the boundary");
        }
        if (!crops)
            continue;
        cv::Mat beyond = cv::Mat::zeros(size, CV_8U);
        cv::fillPoly(beyond, std::vector<std::vector<cv::Point>>{beyondFold(bound, size)}, 255);
        const auto layers = separateLayers(document, page);
        require(cv::countNonZero(layers.printed & beyond) == 0 &&
                    cv::countNonZero(layers.labels(cv::Rect({}, size)) ==
                                     static_cast<int>(Layer::Page)) > 0,
                name + ": the layers pass the boundary");
        for (const char *crop : {"tight", "loose", "content-layer"}) {
            RenderOptions options;
            options.crop = crop;
            const auto canvas = planCanvas(document, page, options);
            require(!canvas.page_mask.empty(), name + ": no page for the " + crop + " crop");
            cv::Mat inside = canvas.page_mask > 127;
            cv::erode(inside, inside, cv::Mat::ones(5, 5, CV_8U));
            require(cv::countNonZero(inside & beyond) == 0,
                    name + ": the " + crop + " crop's page passes the boundary");
        }
    }
}
double middleColumn(const Document &document) {
    return detail::foldColumn(detail::userBoundary(document, 0)->fold,
                              (analysisSize(document).height - 1) / 2.) /
           (analysisSize(document).width - 1);
}

void checkDivision(const Spreads &spreads) {
    cv::Mat wide(1400, 2000, CV_8UC3, cv::Scalar(212, 225, 234));
    for (int top = 220; top < 1150; top += 130) {
        for (int line = 0; line < 5; ++line)
            cv::line(wide, {160, top + line * 13}, {1830, top + line * 13}, cv::Scalar::all(40), 2);
        for (int bar = 0; bar <= 4; ++bar)
            cv::line(wide, {160 + bar * 417, top}, {160 + bar * 417, top + 52}, cv::Scalar::all(40),
                     2);
    }
    const auto one = spreads.folder / "one.png";
    cv::imwrite(one.string(), wide);
    require(openDocument(one).pages.size() == 1, "the wide page is not one page by itself");
    requireDivided(openDocument(one, dividedAt(at(.5, .5))), "a page taken for one", true);

    for (const int analysis_size : {1500, 2300}) {
        auto options = dividedAt(at(.48, .48));
        options.analysis_size = analysis_size;
        const auto document = openDocument(spreads.music, options);
        requireDivided(document, "a pair divided elsewhere", true);
        require(std::abs(middleColumn(document) - .48) < 1e-9 &&
                    !document.pages[0].staves.empty() && !document.pages[1].staves.empty(),
                "a pair divided elsewhere lost its music or its boundary");
    }
    requireDivided(openDocument(spreads.music, dividedAt(at(.52, .48))), "a tilted boundary", true);
    requireDivided(openDocument(spreads.music, dividedAt(at(.35, .65))), "a steep boundary");

    for (const auto music : {std::optional<bool>(), std::optional<bool>(true)}) {
        auto options = dividedAt(at(.5, .5));
        options.music = music;
        const auto document = openDocument(spreads.blank, options);
        requireDivided(document, "a blank side", true);
        require(!document.pages[0].staves.empty() && document.pages[1].staves.empty(),
                "a blank side's staves are wrong");
    }
    const auto empty = spreads.folder / "empty.png";
    cv::imwrite(empty.string(), cv::Mat(700, 1000, CV_8UC3, cv::Scalar(212, 225, 234)));
    auto music = dividedAt(at(.5, .5));
    music.music = true;
    require(openDocument(empty, music).pages.size() == 2, "two blank sides are not two pages");
    require(openDocument(spreads.music, dividedAt(at(0., 0.))).pages.size() == 2,
            "a boundary at the photograph's edge is not two pages");

    auto uncorrected = dividedAt(at(.49, .49));
    uncorrected.correction = Correction::None;
    const auto plain = openDocument(spreads.music, uncorrected);
    requireDivided(plain, "No Auto-Correction");
    require(detail::withoutAutoCorrection(plain.pages[0]) &&
                detail::withoutAutoCorrection(plain.pages[1]) && plain.pages[1].controls.empty(),
            "No Auto-Correction corrected a side");

    const auto placed = openDocument(spreads.music, dividedAt({}));
    requireDivided(placed, "a boundary placed by the analysis");
    require(std::abs(middleColumn(placed) - .5) < .01, "the boundary did not start at the fold");
}

void checkTurns(const Spreads &spreads) {
    const auto &facing = spreads.music;
    for (const int turns : {-1, 1, 2}) {
        cv::Mat stored;
        cv::rotate(cv::imread(facing.string()), stored,
                   turns == 1    ? cv::ROTATE_90_CLOCKWISE
                   : turns == -1 ? cv::ROTATE_90_COUNTERCLOCKWISE
                                 : cv::ROTATE_180);
        const auto path = spreads.folder / ("turned" + std::to_string(turns) + ".png");
        cv::imwrite(path.string(), stored);
        const auto upright = openDocument(facing, dividedAt(at(.49, .5)));
        auto probe = upright;
        probe.image.automatic_quarter_turns = turns;
        const auto boundary = detail::boundaryAt(probe, detail::userBoundary(upright, 0)->fold);
        ProjectImage image(std::make_shared<Document>(
            openDocument(readImage(path, 0, turns), path, dividedAt(boundary))));
        const auto &turned = *image.document;
        requireDivided(turned, "a turned photograph");
        const auto expected = detail::userBoundary(upright, 0)->fold.points;
        const auto line = detail::userBoundary(turned, 0)->fold;
        require(line.vertical && cv::norm(line.points.front() - expected.front()) < 1e-6 &&
                    cv::norm(line.points.back() - expected.back()) < 1e-6,
                "the boundary did not turn with the photograph");
        require(turned.pages[0].staves.size() == upright.pages[0].staves.size(),
                "a turned photograph's pages differ");
        auto options = image.analysisOptions(0);
        options.orientation = 0;
        reanalyzeProjectPage(image, 0, options);
        const auto &unturned = *image.document;
        requireDivided(unturned, "an unturned photograph", true);
        require(unturned.image.automatic_quarter_turns == 0 &&
                    unturned.options.boundary == boundary &&
                    detail::pagesStacked(unturned) == (turns != 2),
                "the boundary did not turn back with the photograph");
        auto edited = unturned;
        const auto fold = detail::userBoundary(unturned, 0)->fold;
        const auto middle = (fold.points.front() + fold.points.back()) / 2.;
        const auto step = fold.vertical ? cv::Point2d(20., 0.) : cv::Point2d(0., 20.);
        const auto page_point = [&](cv::Point2d point) {
            return sourceToPage(edited, 0, point / edited.analysis_scale);
        };
        const auto from = page_point(middle), to = page_point(middle + step);
        movePageFold(edited, 0, shownPageFolds(edited, 0).boundary.value(), from, to);
        const auto moved = detail::userBoundary(edited, 1)->fold;
        require(cv::norm(moved.points.front() - fold.points.front() - step) < .5 &&
                    cv::norm(moved.points.back() - fold.points.back() - step) < .5,
                "a turned boundary did not follow its drag");
    }
}

void checkEdits(const Spreads &spreads) {
    AnalysisOptions automatic;
    automatic.crinkled = false;
    ProjectImage image(std::make_shared<Document>(openDocument(spreads.music, automatic)));
    const auto original = image.document;
    require(original->pages.size() == 2, "the spread is not a pair by itself");
    const auto shown = shownPageFolds(*original, 0), facing = shownPageFolds(*original, 1);
    require(shown.boundary && facing.boundary &&
                shown.folds[*shown.boundary].fold.points ==
                    facing.folds[*facing.boundary].fold.points,
            "an automatic pair does not show one boundary on both pages");

    const auto point = [&](const Document &document, double x) {
        return sourceToPage(document, 0, {x, 700});
    };
    const auto dragged = [&](const Document &document, double from, double to) {
        auto edited = document;
        movePageFold(edited, 0, shownPageFolds(document, 0).boundary.value(), point(document, from),
                     point(document, to));
        require(edited.options.page_count == 2 && edited.options.boundary &&
                    !edited.pages[0].folds == !document.pages[0].folds,
                "a drag of the boundary did not record it");
        return *edited.options.boundary;
    };
    auto edited = std::make_shared<Document>(*original);
    const auto control =
        std::find_if(edited->pages[0].controls.begin(), edited->pages[0].controls.end(),
                     [](const ControlPoint &candidate) { return candidate.music_corner < 0; });
    moveControlPoint(*edited, 0, control->id, control->position + cv::Point2d(0., .02));
    image.document = edited;

    const auto over_paper = dragged(*edited, 1150, 1120);
    require(boundaryMovesFreely(*edited, over_paper), "blank paper was taken for print");
    divideImage(image, over_paper);
    require(pagesChoice(image.document->options) == kManualPages && image.two_page &&
                pagesChoice(image.analysisOptions(1)) == kManualPages,
            "dragging an automatic pair's boundary did not set it to manual");
    require(image.document->pages[0].controls.size() == edited->pages[0].controls.size() &&
                std::any_of(image.document->pages[0].controls.begin(),
                            image.document->pages[0].controls.end(),
                            [](const ControlPoint &kept) { return kept.edited; }),
            "a move over blank paper lost an edited point");
    requireDivided(*image.document, "a boundary moved over blank paper", true);
    for (std::size_t page = 0; page < 2; ++page)
        require(shownPageFolds(*image.document, page).folds.back().fold.points ==
                    detail::boundaryLine(*image.document, over_paper).points,
                "the boundary did not move on both pages");

    const auto across = dragged(*image.document, 1120, 800);
    require(!boundaryMovesFreely(*image.document, across), "staves were taken for blank paper");
    const auto manual = image;
    divideImage(image, across);
    requireDivided(*image.document, "a boundary moved across staves");
    require(std::none_of(image.document->pages[0].controls.begin(),
                         image.document->pages[0].controls.end(),
                         [](const ControlPoint &kept) { return kept.edited; }),
            "a move across staves did not correct the page again");

    image = manual;
    switchImagePageMode(image, 1);
    require(image.document->pages.size() == 1 && image.manual_pages &&
                !image.document->options.boundary,
            "a manual pair did not become one page");
    switchImagePageMode(image, 2);
    require(image.document->pages[0].controls.size() == edited->pages[0].controls.size() &&
                !image.document->options.boundary && !image.analysisOptions(0).boundary,
            "the automatic pair was not kept beside the manual one");
    divideImage(image, {});
    require(image.document->options.boundary == over_paper, "the manual pair was not kept");
    auto removed = *image.document;
    removePageFold(removed, 1, shownPageFolds(removed, 1).boundary.value());
    require(pagesChoice(removed.options) == 0, "deleting the boundary did not set Automatic");

    auto options = image.analysisOptions(1);
    options.analysis_size = 1200;
    options.music = false;
    reanalyzeProjectPage(image, 1, options);
    requireDivided(*image.document, "one page corrected again");
    require(image.document->options.boundary == over_paper &&
                image.analysisOptions(1).boundary == over_paper,
            "correcting one page again lost the boundary");

    auto deleted = manual;
    deleteBoundary(deleted);
    require(pagesChoice(deleted.document->options) == 0 && !deleted.manual_pages &&
                deleted.document->pages[0].controls.size() == edited->pages[0].controls.size(),
            "a deleted boundary was not forgotten");
    {
        Project project;
        project.images = {deleted};
        const auto path = spreads.folder / "deleted.dewarper";
        saveProject(path, project);
        require(readProjectJson(path).dump().find("page_boundary") == std::string::npos,
                "a project saved a deleted boundary");
        auto reopened = loadProject(path).images.at(0);
        for (auto *image : {&deleted, &reopened}) {
            divideImage(*image, {});
            require(image->document->options.boundary &&
                        image->document->options.boundary != over_paper &&
                        std::abs(middleColumn(*image->document) - .5) < .01,
                    "choosing manual after a deletion did not start afresh");
        }
    }

    ProjectImage fresh(original);
    divideImage(fresh, {});
    require(fresh.document->pages[0].staves.size() == original->pages[0].staves.size() &&
                std::abs(middleColumn(*fresh.document) - .5) < .01,
            "choosing manual did not start at the pair's boundary");
    auto split = *original;
    const auto through = [&](double x, double y) {
        return std::abs(
            detail::userBoundary(split, 0)->fold.offset(cv::Point2d(x, y) * split.analysis_scale));
    };
    splitPages(split, 0, point(*original, 1000));
    require(through(1000, 700) < 1., "Split into Two Pages did not divide the page where asked");
    splitPages(split, 0, std::nullopt);
    require(through(1149.5, 779.5) < 1., "Split into Two Pages missed the middle");

    AnalysisOptions single = automatic;
    single.page_count = 1;
    ProjectImage whole(std::make_shared<Document>(reanalyzeDocument(*original, single)));
    whole.renderOptions(0).scale = .5;
    divideImage(whole, at(.49, .49));
    requireDivided(*whole.document, "one page split");
    require(whole.one_page && whole.renderOptions(1).scale == .5,
            "splitting one page lost its settings");
}

void checkSaving(const Spreads &spreads) {
    const auto &folder = spreads.folder;
    ProjectImage image(
        std::make_shared<Document>(openDocument(spreads.music, dividedAt(at(.5, .49)))));
    image.document = std::make_shared<Document>(*image.document);
    addPageFoldPoint(*image.document, 0, 0, sourceToPage(*image.document, 0, {1140, 700}));
    require(image.document->options.boundary->editable_points.size() == 1,
            "the boundary took no point");
    divideImage(image, *image.document->options.boundary);
    image.renderOptions(0).crop = image.renderOptions(1).crop = "tight";
    auto automatic = image;
    switchImagePageMode(automatic, std::nullopt);
    Project project;
    project.images = {image, automatic};
    const auto path = folder / "divided.dewarper";
    saveProject(path, project);
    const auto json = readProjectJson(path);
    require(json.at("version") == 6 &&
                !json.at("images")[1].at("document").at("analysis").contains("page_boundary"),
            "an automatic pair saved a boundary");
    const auto reopened = loadProject(path);
    require(reopened.images.at(0).document->options.boundary == image.document->options.boundary &&
                reopened.images.at(1).manual_pages &&
                reopened.images.at(1).manual_pages->document->options.boundary ==
                    image.document->options.boundary,
            "the boundary was not saved");
    const auto pixels = [&](const ProjectImage &exported, const char *name) {
        std::vector<cv::Mat> pages;
        for (const auto &page : exportProjectImage(exported, folder / name))
            pages.push_back(cv::imread(page.output.string(), cv::IMREAD_UNCHANGED));
        return pages;
    };
    const auto before = pixels(image, "before.tif"),
               after = pixels(reopened.images[0], "after.tif");
    require(before.size() == 2 && after.size() == 2, "a divided image did not export two pages");
    for (std::size_t page = 0; page < 2; ++page)
        require(!before[page].empty() && before[page].size() == after[page].size() &&
                    cv::norm(before[page], after[page], cv::NORM_INF) == 0.,
                "a reopened division exports other pixels");

    BatchProject batch(loadProject(path));
    returnToWaiting(batch, 0);
    const auto waiting = pendingImageFromJson(pendingImageJson(batch.pending_images.back()));
    const auto settings = importSettings(batch, waiting);
    require(settings.analysis.boundary == image.document->options.boundary,
            "a waiting image lost its boundary");
    auto damaged = json;
    damaged["images"][0]["document"]["analysis"]["page_boundary"]["points"] = {{0, 0}};
    damaged["images"][0]["modes"] = {{"one", nullptr}, {"two", nullptr}};
    writeProjectJson(path, damaged);
    const BatchProject recovered(loadProject(path));
    require(recovered.images.size() == 1 && recovered.pending_images.size() == 1 &&
                recovered.pending_images[0].applied_settings->pages == kManualPages,
            "a damaged boundary lost its image");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const auto facing = fixtures(argc > 0 ? argv[0] : "");
        const Spreads spreads{
            facing / "music_music" / "input.tif", facing / "music_blank" / "input.tif",
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-boundary-check"};
        fs::create_directories(spreads.folder);
        checkDivision(spreads);
        checkTurns(spreads);
        checkEdits(spreads);
        checkSaving(spreads);
        std::cout << "PASS: pages divided by the user\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
