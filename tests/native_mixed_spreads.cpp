#include "dewarper/pipeline.hpp"
#include "../src/pipeline_internal.hpp"
#include "../src/render_cache.hpp"
#include <opencv2/core.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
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
fs::path testWorkRoot(const char *program) {
    if (const char *configured = std::getenv("DEWARPER_TEST_WORK"); configured && *configured)
        return fs::u8path(configured);
    return fs::absolute(fs::u8path(program)).parent_path() / "checks";
}

struct Spread {
    std::string name;
    fs::path source;
    std::vector<std::string> modes;
    std::vector<cv::Point2d> fold;
    double fold_x = 0., width = 0.;
    double foldAt(double y) const {
        const auto next = std::lower_bound(
            fold.begin(), fold.end(), y, [](cv::Point2d point, double at) { return point.y < at; });
        if (next == fold.begin())
            return fold.front().x;
        if (next == fold.end())
            return fold.back().x;
        const auto previous = next - 1;
        return previous->x + (next->x - previous->x) * (y - previous->y) / (next->y - previous->y);
    }
};

Spread readSpread(const fs::path &work, const std::string &name) {
    const auto folder = work / "facing" / name;
    require(fs::exists(folder / "input.tif") && fs::exists(folder / "ground_truth.json"),
            "make the facing fixtures again (scripts/test.sh --fixtures) for the " + name +
                " spread");
    std::ifstream file(folder / "ground_truth.json");
    const auto truth = json::parse(file);
    Spread spread{name,
                  folder / "input.tif",
                  truth.at("expected_modes").get<std::vector<std::string>>(),
                  {},
                  truth.at("fold_x_at_middle_row").get<double>(),
                  truth.at("width").get<double>()};
    for (const auto &point : truth.at("fold"))
        spread.fold.emplace_back(point.at(0).get<double>(), point.at(1).get<double>());
    return spread;
}

void checkSpread(const Spread &spread, const std::string &label, const AnalysisOptions &options,
                 bool crops) {
    const std::string what = spread.name + " (" + label + ")";
    const auto document = openDocument(spread.source, options);
    require(document.pages.size() == 2, what + ": not divided into two pages");
    const double scale = document.analysis_scale, tolerance = .01 * spread.width;
    for (std::size_t page = 0; page < 2; ++page) {
        const std::string which = what + ": page " + std::to_string(page);
        const auto &diagnostics = document.pages[page].model.diagnostics;
        require(diagnostics.value("mode", "") == spread.modes[page],
                which + " is " + diagnostics.value("mode", "") + ", not " + spread.modes[page]);
        require(diagnostics.value("page_side", "") == (page == 0 ? "left" : "right"),
                which + " is not on its side");
        const auto &region = diagnostics.at("source_region");
        const double inner = (page == 0 ? region.at(2) : region.at(0)).get<double>() / scale;
        require(std::abs(inner - spread.fold_x) < tolerance,
                which + " was divided at " + std::to_string(inner) + ", not at the fold (" +
                    std::to_string(spread.fold_x) + ")");
    }
    if (!crops)
        return;
    for (std::size_t page = 0; page < 2; ++page) {
        const std::string which = what + ": page " + std::to_string(page);
        const double toward = page == 0 ? 1. : -1.;
        const auto past = [&](cv::Point2d source) {
            return toward * (source.x - spread.foldAt(source.y));
        };
        bool bounded = false;
        for (const auto &bound : automaticPageFolds(document, page)) {
            const double y = analysisSize(document).height / 2.;
            bounded =
                bounded ||
                (bound.page_side == -toward &&
                 std::abs(past(cv::Point2d(-bound.fold.offset({0., y}), y) / scale)) < tolerance);
        }
        require(bounded, which + " is not bounded by the fold");
        const auto paper = detail::measureCropPaper(document, page);
        double reach = -1e18;
        for (const auto &point : paper.boundary)
            reach = std::max(reach, past(point / scale));
        require(reach < tolerance && reach > -2. * tolerance,
                which + "'s paper does not end at the fold (it reaches " + std::to_string(reach) +
                    " pixels past it)");
        RenderOptions render;
        render.crop = "tight";
        render.layer_crops = false;
        const auto canvas = planCanvas(document, page, render);
        require(!canvas.crop.is_null(), which + " has no tight crop");
        const cv::Point2d low = canvas.origin,
                          high =
                              canvas.origin + cv::Point2d((canvas.size.width - 1) / canvas.ppu,
                                                          (canvas.size.height - 1) / canvas.yppu);
        const auto [fold_left, fold_right] = std::minmax_element(
            spread.fold.begin(), spread.fold.end(),
            [](cv::Point2d first, cv::Point2d second) { return first.x < second.x; });
        for (int k = 0; k <= 20; ++k) {
            const cv::Point2d flat(page == 0 ? high.x : low.x, low.y + (high.y - low.y) * k / 20.);
            const double x = pageToSource(document, page, flat).x;
            require(x > fold_left->x - tolerance && x < fold_right->x + tolerance,
                    which + "'s tight crop does not end at the fold (at " + std::to_string(x) +
                        ")");
        }
    }
}
void checkFailedMusicFit(const Spread &spread, const std::string &label,
                         const AnalysisOptions &options) {
    const std::string what = spread.name + " (" + label + ", one music fit failing)";
    std::atomic<bool> failed{false};
    PipelineCallbacks callbacks;
    callbacks.progress = [&](const Message &message) {
        if (message.english().rfind("Fitting one 3D page surface", 0) == 0 &&
            !failed.exchange(true))
            throw Error("could not obtain a usable page surface fit");
    };
    const auto document = openDocument(spread.source, options, callbacks);
    require(document.pages.size() == 2, what + ": the other page was not kept");
    int unfitted = 0;
    for (std::size_t page = 0; page < 2; ++page) {
        const auto &diagnostics = document.pages[page].model.diagnostics;
        const auto mode = diagnostics.value("mode", "");
        const std::string which = what + ": page " + std::to_string(page);
        if (diagnostics.contains("music_fit_failure")) {
            ++unfitted;
            require(mode != "music", which + " kept the music fit that failed");
        } else {
            require(mode == spread.modes[page],
                    which + " is " + mode + ", not " + spread.modes[page]);
        }
    }
    require(unfitted == 1,
            what + ": " + std::to_string(unfitted) + " pages record the failed music fit");
}
void checkCorrectedAgain(const Spread &spread, const std::string &label,
                         const AnalysisOptions &options) {
    const std::string what = spread.name + " (" + label + ", corrected again)";
    ProjectImage image(std::make_shared<Document>(openDocument(spread.source, options)));
    const auto imported = image.document;
    const std::size_t other = spread.modes[0] == "music" ? 1 : 0, music = 1 - other;
    reanalyzeProjectPage(image, other, image.analysisOptions(other));
    const auto &before = imported->pages[other].model.diagnostics;
    const auto &after = image.document->pages[other].model.diagnostics;
    require(after.contains("music_not_found") && after.value("mode", "") == spread.modes[other] &&
                after.at("source_region") == before.at("source_region"),
            what + ": the page without staves did not come out as at its import");
    require(image.document->pages[music].model.diagnostics ==
                    imported->pages[music].model.diagnostics &&
                image.document->pages[music].controls.size() ==
                    imported->pages[music].controls.size(),
            what + ": the music page changed");
}
void checkStaffFamilies(const Spread &spread, const AnalysisOptions &options) {
    const std::string what = spread.name + " (two families of staves)";
    ProjectImage image(std::make_shared<Document>(openDocument(spread.source, options)));
    const auto imported = image.document;
    for (std::size_t page = 0; page < 2; ++page)
        require(imported->pages[page].model.diagnostics.value("spread_division", "") ==
                    "staff_families",
                what + ": page " + std::to_string(page) + " was not divided between the families");
    const auto sameFit = [](const PageResult &one, const PageResult &other) {
        return one.staves.size() == other.staves.size() && one.model.focal == other.model.focal &&
               one.model.principal == other.model.principal &&
               one.model.translation == other.model.translation &&
               one.model.music_bounds == other.model.music_bounds;
    };
    const auto samePage = [&](const PageResult &one, const PageResult &other) {
        return sameFit(one, other) && one.model.diagnostics == other.model.diagnostics &&
               one.controls.size() == other.controls.size();
    };
    for (std::size_t page = 0; page < 2; ++page) {
        auto again = image;
        reanalyzeProjectPage(again, page, again.analysisOptions(page));
        require(samePage(again.document->pages[page], imported->pages[page]) &&
                    samePage(again.document->pages[1 - page], imported->pages[1 - page]),
                what + ": Correct Again of page " + std::to_string(page) +
                    " did not give back its import, or changed the facing page");
    }
    auto non_music = image.analysisOptions(1);
    non_music.music = false;
    auto changed = image;
    reanalyzeProjectPage(changed, 1, non_music);
    const auto &without = changed.document->pages[1].model.diagnostics;
    require(changed.document->pages[1].staves.empty() && without.value("mode", "") != "music" &&
                without.value("spread_division", "") == "staff_families" &&
                samePage(changed.document->pages[0], imported->pages[0]),
            what + ": Non-music on page 1 was not analysed within its region alone");
    auto automatic = changed.analysisOptions(1);
    automatic.music = std::nullopt;
    reanalyzeProjectPage(changed, 1, automatic);
    require(sameFit(changed.document->pages[1], imported->pages[1]) &&
                samePage(changed.document->pages[0], imported->pages[0]),
            what + ": Automatic after Non-music did not give back the import's page 1");
    auto smaller = image.analysisOptions(0);
    smaller.analysis_size = 2048;
    auto resized = image;
    reanalyzeProjectPage(resized, 0, smaller);
    require(resized.document->pages[0].model.diagnostics.value("mode", "") == "music" &&
                samePage(resized.document->pages[1], imported->pages[1]),
            what + ": analysis dimension 2048 on page 0 changed page 1");
    auto saved = image;
    auto stripped = std::make_shared<Document>(*imported);
    for (auto &page : stripped->pages)
        for (const char *key : {"source_region", "page_side", "spread_division"})
            page.model.diagnostics.erase(key);
    saved.document = stripped;
    reanalyzeProjectPage(saved, 1, non_music);
    require(samePage(saved.document->pages[0], stripped->pages[0]) &&
                sameRenderedPage(*saved.document, *stripped, 0),
            what + ": Non-music on page 1 of a project saved without regions changed page 0");
    require(saved.document->pages[1].staves.empty() &&
                saved.document->pages[1].model.diagnostics.value("spread_division", "") ==
                    "staff_families" &&
                saved.document->pages[1].model.diagnostics.at("facing_region") ==
                    imported->pages[0].model.diagnostics.at("source_region"),
            what + ": a project saved without regions was not divided as its import is");
    reanalyzeProjectPage(saved, 0, saved.analysisOptions(0));
    require(sameFit(saved.document->pages[0], imported->pages[0]) &&
                saved.document->pages[0].model.diagnostics.at("source_region") ==
                    imported->pages[0].model.diagnostics.at("source_region"),
            what + ": page 0 of a project saved without regions did not take the rest of the "
                   "photograph as its import divided it");
}

void checkIndependentPages(const Spread &spread, const AnalysisOptions &options,
                           std::size_t changed, const fs::path &scratch) {
    const std::string what = spread.name + " (page " + std::to_string(changed) + " changed)";
    const auto other = 1 - changed;
    ProjectImage image(std::make_shared<Document>(openDocument(spread.source, options)));
    for (std::size_t page = 0; page < 2; ++page)
        image.renderOptions(page).crop = "tight";
    RenderOptions tight;
    tight.crop = "tight";
    const auto plan = [&](const Document &document) {
        return planCanvas(document, other, tight).report();
    };
    const auto planned = plan(*image.document);
    const auto sameSettings = [](const ProjectImage &a, const ProjectImage &b, std::size_t page) {
        const auto &x = a.analysisOptions(page), &y = b.analysisOptions(page);
        const auto &r = a.renderOptions(page), &s = b.renderOptions(page);
        return x.music == y.music && x.crinkled == y.crinkled &&
               x.analysis_size == y.analysis_size && x.auto_correction == y.auto_correction &&
               x.orientation == y.orientation && r.crop == s.crop &&
               r.extra_crop_margin == s.extra_crop_margin && r.quarter_turns == s.quarter_turns &&
               r.scale == s.scale && r.height == s.height && r.width == s.width &&
               a.pageEnabled(page) == b.pageEnabled(page);
    };
    const auto unchanged = [&](const ProjectImage &before, const ProjectImage &after,
                               const std::string &change) {
        const auto &x = before.document->pages[other], &y = after.document->pages[other];
        require(after.document != before.document && x.model.diagnostics == y.model.diagnostics &&
                    x.staves.size() == y.staves.size() && x.controls.size() == y.controls.size() &&
                    x.custom_crop == y.custom_crop &&
                    detail::renderIdentity(*before.document, other) ==
                        detail::renderIdentity(*after.document, other) &&
                    sameRenderedPage(*before.document, *after.document, other) &&
                    sameRenderedPage(*after.document, *before.document, other) &&
                    sameSettings(before, after, other),
                what + ": " + change + " changed the other page");
    };
    const auto change = [&](ProjectImage state, const std::string &label, auto &&edit) {
        const auto before = state;
        edit(state);
        unchanged(before, state, label);
        return state;
    };
    const auto analysed = [&](auto &&set) {
        return [&, set](ProjectImage &state) {
            auto settings = state.analysisOptions(changed);
            set(settings);
            reanalyzeProjectPage(state, changed, settings);
        };
    };
    auto state = change(image, "Non-Music", analysed([](AnalysisOptions &o) { o.music = false; }));
    require(plan(*state.document) == planned, what + ": Non-Music changed the other page's crop");
    state = change(state, "Music", analysed([](AnalysisOptions &o) { o.music = true; }));
    state = change(state, "No Auto-Correction",
                   analysed([](AnalysisOptions &o) { o.auto_correction = false; }));
    require(state.document->pages.size() == 2 &&
                detail::withoutAutoCorrection(state.document->pages[changed]) &&
                !state.analysisOptions(changed).auto_correction &&
                state.analysisOptions(other).auto_correction,
            what + ": No Auto-Correction was not the page's alone");
    require(plan(*state.document) == planned,
            what + ": No Auto-Correction changed the other page's crop");
    {
        Project project;
        project.images.push_back(state);
        saveProject(scratch, project);
        const auto opened = loadProject(scratch);
        require(opened.images.size() == 1 &&
                    detail::renderIdentity(*opened.images[0].document, other) ==
                        detail::renderIdentity(*image.document, other),
                what + ": a project saved and opened again changed the other page");
    }
    state = change(state, "Automatic after No Auto-Correction", analysed([](AnalysisOptions &o) {
                       o.auto_correction = true;
                       o.music = std::nullopt;
                   }));
    require(!detail::withoutAutoCorrection(state.document->pages[changed]),
            what + ": the page was not corrected automatically again");
    state = change(state, "Crinkles", analysed([](AnalysisOptions &o) { o.crinkled = true; }));
    state = change(state, "the analysis dimension",
                   analysed([](AnalysisOptions &o) { o.analysis_size = 2048; }));
    state = change(state, "Correct Again", [&](ProjectImage &target) {
        reanalyzeProjectPage(target, changed, target.analysisOptions(changed));
    });
    state = change(state, "settings copied", [&](ProjectImage &target) {
        auto settings = target.analysisOptions(changed);
        settings.music = false;
        settings.crinkled = false;
        settings.analysis_size = 2500;
        reanalyzeProjectPage(target, changed, settings);
        auto &rendering = target.renderOptions(changed);
        rendering.crop = "loose";
        rendering.extra_crop_margin = 12;
        rendering.quarter_turns = 1;
    });
    state = change(state, "its correction cleared", [&](ProjectImage &target) {
        auto document = std::make_shared<Document>(*target.document);
        clearControlPoints(*document, changed);
        target.document = document;
    });
    state = change(state, "its correction reset", [&](ProjectImage &target) {
        auto document = std::make_shared<Document>(*target.document);
        resetControlPoints(*document, changed);
        target.document = document;
    });
    unchanged(state, image, "an undo");
    require(plan(*state.document) == planned, what + ": the changes changed the other page's crop");
    auto turned = image.analysisOptions(changed);
    turned.orientation = turned.orientation ? std::nullopt : std::optional<int>(0);
    require(correctsWholeImage(image, changed, turned),
            what + ": another orientation is not the whole image's");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path work = fs::weakly_canonical(testWorkRoot(argc > 0 ? argv[0] : ""));
        const auto music_blank = readSpread(work, "music_blank");
        const auto text_music = readSpread(work, "text_music");
        const auto music_music = readSpread(work, "music_music");
        AnalysisOptions automatic;
        automatic.crinkled = false;
        auto two = automatic;
        two.page_count = 2;
        auto music = automatic;
        music.music = true;
        auto two_music = two;
        two_music.music = true;
        checkSpread(music_blank, "two pages", two, true);
        checkSpread(text_music, "two pages", two, true);
        checkSpread(music_blank, "automatic", automatic, false);
        checkSpread(text_music, "automatic", automatic, false);
        checkSpread(music_blank, "music, two pages", two_music, false);
        checkSpread(text_music, "music", music, false);
        checkCorrectedAgain(music_blank, "music, two pages", two_music);
        checkCorrectedAgain(text_music, "music", music);
        checkFailedMusicFit(text_music, "automatic", automatic);
        checkSpread(music_music, "automatic", automatic, true);
        checkStaffFamilies(music_music, automatic);
        checkFailedMusicFit(music_music, "automatic", automatic);
        const auto scratch = work / "independent-pages.dewarper";
        for (std::size_t page = 0; page < 2; ++page) {
            checkIndependentPages(music_music, automatic, page, scratch);
            checkIndependentPages(text_music, automatic, page, scratch);
        }
        std::cout << "Music facing a blank page and prose facing music: divided at the fold "
                     "with two pages asked for, automatically and with music asked for, each "
                     "page of its kind, its paper and crop ending at the fold; the page "
                     "without staves corrected again as at its import. Music facing music: "
                     "two families of staves divided at the fold, each page refitted "
                     "alone. A change of one page of a spread changes nothing of the "
                     "other, and a page whose music fit fails leaves the other kept.\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
