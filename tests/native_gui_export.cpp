#include "dewarper/export_policy.hpp"
#include "dewarper/project_batch.hpp"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#ifndef _WIN32
#include <sys/resource.h>
#endif
using namespace dewarper;
namespace fs = std::filesystem;
namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::string bytes(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
bool isTiff(const std::string &data) {
    return data.rfind("II", 0) == 0 || data.rfind("MM", 0) == 0;
}

void pendingCropOverrides(const Document &document) {
    std::vector<std::string> failures;
    const auto check = [&](bool condition, const std::string &message) {
        if (!condition)
            failures.push_back(message);
    };
    {
        BatchProject project;
        ProjectDefaults defaults;
        defaults.rendering.crop = "loose";
        defaults.rendering.extra_crop_margin = 5;
        defaults.rendering.crop_background = "white";
        initializeProjectDefaults(project, defaults);
        PendingImage waiting;
        waiting.extra_crop_margin = 17;
        waiting.crop_background = "#102030";
        waiting.applied_settings = SettingsDraft{};
        waiting.applied_settings->height = "1.25";
        const auto overridden = importSettings(project, waiting);
        check(overridden.rendering.crop == "loose" &&
                  overridden.rendering.extra_crop_margin == 17 &&
                  overridden.rendering.crop_background == "#102030" &&
                  overridden.rendering.height == 1.25,
              "initial rendering lost independently copied margin/background or applied settings");
        waiting.extra_crop_margin = 0;
        waiting.crop_mode = 4;
        waiting.automatic_crop_mode = 1;
        auto rendering = importSettings(project, waiting).rendering;
        check(rendering.crop == "content" && rendering.extra_crop_margin == 0,
              "initial rendering ignored an explicit crop or zero margin");
        waiting.crop_mode = 0;
        check(importSettings(project, waiting).rendering.crop.empty(),
              "initial rendering ignored an explicitly disabled automatic crop");
        waiting.crop_mode = 3;
        check(importSettings(project, waiting).rendering.crop == "tight",
              "initial rendering lost the automatic crop behind Custom");
        waiting.crop_mode.reset();
        check(importSettings(project, waiting).rendering.crop == "tight",
              "initial rendering lost an independent automatic crop override");
    }
    const auto run = [&](const char *name, PendingImage waiting, bool custom_default,
                         const CropSettings &before, const CropSettings &expected) {
        waiting.source = document.source_path;
        waiting.inspected = true;
        BatchProject project;
        ProjectDefaults defaults;
        defaults.rendering.crop = "loose";
        defaults.rendering.extra_crop_margin = 5;
        defaults.rendering.crop_background = "white";
        initializeProjectDefaults(project, defaults);
        check(!project.gui_state["import_defaults"].contains("custom_crop"),
              std::string(name) + ": a new project recorded a Custom crop default");
        if (custom_default)
            project.gui_state["import_defaults"]["custom_crop"] = true;
        project.pending_images.push_back(waiting);
        ProjectImage corrected(std::make_shared<Document>(document), defaults.rendering);
        applyPageCrop(corrected, 0, before);
        const auto original_crop = pageCrop(corrected, 0);
        const bool merged = mergeCorrectedImage(project, corrected, std::nullopt);
        check(merged && project.pending_images.empty(), std::string(name) + ": merge failed");
        if (!merged)
            return;
        const auto result = pageCrop(project.images.back(), 0);
        check(result.automatic == expected.automatic && result.custom == expected.custom &&
                  result.bounds == expected.bounds &&
                  result.extra_crop_margin == expected.extra_crop_margin &&
                  result.background == expected.background,
              std::string(name) + ": waiting crop overrides were lost or changed other choices");
        const auto unchanged = pageCrop(corrected, 0);
        check(unchanged.automatic == original_crop.automatic &&
                  unchanged.custom == original_crop.custom &&
                  unchanged.bounds == original_crop.bounds &&
                  unchanged.extra_crop_margin == original_crop.extra_crop_margin &&
                  unchanged.background == original_crop.background,
              std::string(name) + ": merge changed the worker's shared snapshot");
    };
    const CropSettings automatic{2, false, std::nullopt, 5, "white"};
    PendingImage waiting;
    for (const int margin : {17, 0}) {
        waiting.extra_crop_margin = margin;
        auto expected = automatic;
        expected.extra_crop_margin = margin;
        run("margin alone", waiting, false, automatic, expected);
    }
    waiting = {};
    waiting.crop_background = "#102030";
    auto expected = automatic;
    expected.background = "#102030";
    run("background alone", waiting, false, automatic, expected);
    waiting = {};
    waiting.automatic_crop_mode = 1;
    expected = automatic;
    expected.automatic = 1;
    run("automatic crop alone", waiting, false, automatic, expected);
    for (const int mode : {0, 1, 2, 4}) {
        waiting.crop_mode = mode;
        expected.automatic = mode;
        run("explicit automatic crop overrides retained automatic crop", waiting, true, automatic,
            expected);
    }
    waiting = {};
    waiting.crop_mode = 3;
    waiting.automatic_crop_mode = 1;
    expected = automatic;
    expected.custom = true;
    expected.automatic = 1;
    run("custom crop retains automatic choice", waiting, false, automatic, expected);
    waiting = {};
    waiting.extra_crop_margin = 17;
    expected = automatic;
    expected.custom = true;
    expected.extra_crop_margin = 17;
    run("an earlier release's Custom default with margin override", waiting, true, automatic,
        expected);
    const CropSettings custom{4, true, std::array<double, 4>{0.1, 0.2, 0.8, 0.9}, 5, "paper"};
    waiting.crop_background = "transparent";
    expected = custom;
    expected.extra_crop_margin = 17;
    expected.background = "transparent";
    run("margin and background preserve existing custom rectangle", waiting, false, custom,
        expected);
    if (!failures.empty()) {
        std::string message = "Pending crop regression failures:";
        for (const auto &failure : failures)
            message += "\n  " + failure;
        throw std::runtime_error(message);
    }
}

void spoilPage(const fs::path &path, std::uint32_t index) {
    auto data = bytes(path);
    require(data.compare(0, 2, "II") == 0, "the TIFF fixture is not little-endian");
    const auto number = [&](std::size_t offset, int length) {
        std::uint32_t value = 0;
        for (int byte = 0; byte < length; ++byte)
            value |= std::uint32_t(static_cast<unsigned char>(data.at(offset + byte)))
                     << (8 * byte);
        return value;
    };
    auto directory = number(4, 4);
    for (std::uint32_t page = 0; page < index; ++page)
        directory = number(directory + 2 + 12 * number(directory, 2), 4);
    for (std::uint32_t entry = 0; entry < number(directory, 2); ++entry) {
        const auto at = directory + 2 + 12 * entry;
        if (number(at, 2) != 259)
            continue;
        data[at + 8] = static_cast<char>(65000 & 0xff);
        data[at + 9] = static_cast<char>(65000 >> 8);
        std::ofstream(path, std::ios::binary) << data;
        return;
    }
    throw std::runtime_error("the TIFF fixture has no compression tag");
}

void undecodablePages(const fs::path &root) {
    const auto source = root / "second-page-spoiled.tif";
    const cv::Mat page(90, 120, CV_8UC3, cv::Scalar::all(255));
    require(cv::imwritemulti(source.string(), std::vector<cv::Mat>{page, page}),
            "cannot write the two-page fixture");
    spoilPage(source, 1);
    const auto everything = [](const SourceKey &) { return true; };
    for (const bool with_first_page : {false, true}) {
        BatchProject project;
        for (std::size_t frame = with_first_page ? 0 : 1; frame < 2; ++frame) {
            PendingImage waiting;
            waiting.source = comparablePath(source);
            waiting.frame = frame;
            waiting.frame_count = 2;
            waiting.inspected = true;
            project.pending_images.push_back(waiting);
        }
        project.gui_state["export_destination"] =
            static_cast<int>(ExportDestination::SelectedFolder);
        project.output_directory =
            root / (with_first_page ? "spoiled-both-pages" : "spoiled-second-page");
        fs::remove_all(project.output_directory);
        project.gui_state["export_despite_warnings"] = true;
        const auto plan = planExport(project, everything, {});
        require(plan.jobs.size() == project.pending_images.size(),
                "a waiting page was not planned for recovery");
        std::vector<std::string> warnings;
        PipelineCallbacks warned;
        warned.warning = [&](const Message &warning) { warnings.push_back(warning.englishLine()); };
        const auto outcome = exportPlannedImage(project, plan, plan.jobs.back(), warned);
        const auto said = [&](const std::string &text) {
            return std::any_of(warnings.begin(), warnings.end(), [&](const std::string &warning) {
                return warning.find(text) != std::string::npos;
            });
        };
        if (!with_first_page) {
            require(!outcome.skipped && outcome.files.size() == 1 &&
                        bytes(outcome.files[0]) == bytes(source) &&
                        said("exported an unchanged copy in its own format"),
                    "an undecodable page alone in an export was not copied unchanged");
            require(outcome.files[0].filename() ==
                        "second-page-spoiled.page-2.dewarped.original.tif",
                    "an undecodable page's copy did not take its original's name");
        } else
            require(outcome.skipped && outcome.files.empty() &&
                        said("TIFF page 2 could not be decoded, so it was not exported."),
                    "an undecodable later page vanished from an export without a warning");
    }
}

void cropReviews(const Document &document) {
    const std::string cuts =
        "A background-free page crop would cut into detected content. Review the crop.";
    const std::string sampling = "Output sampling cannot preserve all detected content in this "
                                 "background-free crop. Review the crop.";
    const std::string other = "kept warning";
    require(isCropReviewWarning(cuts) && isCropReviewWarning(sampling) &&
                !isCropReviewWarning(other),
            "the warnings asking for a crop review were not told apart");
    BatchProject project;
    ProjectImage image(std::make_shared<Document>(document));
    project.images.push_back(image);
    const auto key = cropModeKey(image, 0);
    project.gui_state["processing_warnings"][key] = nlohmann::json::array({cuts, other});
    require(!cropReviewed(project, key) &&
                processingWarnings(project, image, 0) == std::vector<std::string>{cuts, other},
            "a page not reviewed lost its warnings");
    markCropReviewed(project, key);
    require(cropReviewed(project, key) &&
                processingWarnings(project, image, 0) == std::vector<std::string>{other},
            "a reviewed page still asked for a review, or lost its other warnings");
    project.gui_state["reviewed_crops"][key] = "yes";
    require(!cropReviewed(project, key), "a malformed review counted");
    project.gui_state["reviewed_crops"] = nlohmann::json::array();
    require(!cropReviewed(project, key), "a malformed review record counted");
    markCropReviewed(project, key);
    require(cropReviewed(project, key), "a review over a malformed record was lost");
    project.images.clear();
    PendingImage waiting;
    waiting.source = document.source_path;
    waiting.inspected = true;
    project.pending_images.push_back(waiting);
    require(mergeCorrectedImage(project, ProjectImage(std::make_shared<Document>(document)),
                                std::nullopt) &&
                !cropReviewed(project, key),
            "a new import kept the review of the earlier one");
}

void clearedCorrection(const fs::path &root, const fs::path &source, const cv::Mat &pixels) {
    ProjectImage image(std::make_shared<Document>(openDocument(source)));
    image.document->assessment = {{"action", "analyze"}, {"reason", nullptr}};
    clearControlPoints(*image.document, 0);
    require(image.document->pages[0].controls.empty(), "the control points were not cleared");
    std::vector<std::string> warnings;
    PipelineCallbacks callbacks;
    callbacks.warning = [&](const Message &warning) { warnings.push_back(warning.englishLine()); };
    BatchProject exporting;
    exporting.images.push_back(image);
    ExportNames names(exporting, true);
    const auto original = root / "cleared-original.tif";
    for (const std::string crop : {"", "loose", "content"}) {
        image.rendering.crop = crop;
        const auto output = root / ("cleared-" + (crop.empty() ? "uncropped" : crop) + ".tif");
        ExportOutcome outcome;
        const auto result =
            exportWithRecovery(image, output, {}, original, false, {}, names, outcome, callbacks);
        require(result.size() == 1 && result[0].output == output &&
                    result[0].passthrough_reason.empty() && warnings.empty() &&
                    !fs::exists(original) && outcome.pages.size() == 1 &&
                    outcome.pages[0].status == ExportPageOutcome::Status::Written,
                "a page whose correction was cleared was not exported as corrected, or warned");
        if (crop.empty()) {
            const auto written = cv::imread(output.string(), cv::IMREAD_COLOR);
            require(written.size() == pixels.size() && cv::norm(written, pixels, cv::NORM_INF) == 0,
                    "an uncropped page whose correction was cleared is not the photograph");
        }
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path root = argc > 1 ? fs::u8path(argv[1])
                                       : fs::temp_directory_path() / "dewarper-gui-export-policy";
        fs::create_directories(root);
        cv::Mat pixels(600, 420, CV_8UC3, cv::Scalar::all(255));
        cv::putText(pixels, "Title", {80, 210}, cv::FONT_HERSHEY_SIMPLEX, 1.2, {0, 0, 0}, 2);
        const auto source = root / "input.png";
        cv::imwrite(source.string(), pixels);
        const auto original_bytes = bytes(source);
        ProjectImage image(std::make_shared<Document>(openDocument(source)));
        pendingCropOverrides(*image.document);
        cropReviews(*image.document);
        undecodablePages(root);
        clearedCorrection(root, source, pixels);
        image.rendering.crop = "content";
        const auto output = root / "corrected.tif", original = root / "original.tif";
        std::vector<std::string> warnings;
        PipelineCallbacks callbacks;
        callbacks.warning = [&](const Message &warning) {
            warnings.push_back(warning.englishLine());
        };
        BatchProject exporting;
        exporting.images.push_back(image);
        ExportNames names(exporting, true);
        ExportOutcome outcome;
        auto result = exportWithRecovery(image, output, {}, original, false, {"preview failed"},
                                         names, outcome, callbacks);
        require(result.empty(), "warning gate did not block export");
        result = exportWithRecovery(image, output, {}, original, true, {"preview failed"}, names,
                                    outcome, callbacks);
        require(result.size() == 1 && result[0].size.width < 300,
                "opt-in did not preserve successful crop");
        image.rendering.scale = std::numeric_limits<double>::quiet_NaN();
        result =
            exportWithRecovery(image, output, {}, original, true, {}, names, outcome, callbacks);
        require(result.size() == 1 && result[0].size.width < 300,
                "sizing fallback lost successful crop");
        image.rendering.scale = 1.;
        const auto blocked = root / "blocked-diagnostics";
        std::ofstream(blocked) << "ordinary file";
        const auto previous = bytes(output);
        bool stopped = false;
        try {
            exportWithRecovery(image, output, blocked / "report", original, false, {}, names,
                               outcome, callbacks);
        } catch (const WriteError &) {
            stopped = true;
        }
        require(stopped && bytes(output) == previous,
                "strict export replaced output after diagnostics failure");
        result = exportWithRecovery(image, output, blocked / "report", original, true, {}, names,
                                    outcome, callbacks);
        require(result.size() == 1 && !warnings.empty(),
                "diagnostics failure lost completed image");
        image.document->pages[0].model.diagnostics["mode"] = "document";
        callbacks.progress = [](const Message &) {
            throw std::runtime_error("injected processing failure");
        };
        result =
            exportWithRecovery(image, output, {}, original, true, {}, names, outcome, callbacks);
        const auto recovered = cv::imread(original.string(), cv::IMREAD_COLOR);
        require(result.size() == 1 && result[0].output == original && isTiff(bytes(original)) &&
                    recovered.size() == pixels.size() &&
                    cv::norm(recovered, pixels, cv::NORM_INF) == 0,
                "complete failure did not export the unprocessed original as a TIFF");
        image.rendering.crop.clear();
        image.rendering.quarter_turns = 1;
        fs::remove(original);
        result =
            exportWithRecovery(image, output, {}, original, true, {}, names, outcome, callbacks);
        cv::Mat rotated;
        cv::rotate(pixels, rotated, cv::ROTATE_90_COUNTERCLOCKWISE);
        const auto unwarped = cv::imread(output.string(), cv::IMREAD_COLOR);
        require(result.size() == 1 && result[0].output == output && !fs::exists(original) &&
                    unwarped.size() == rotated.size() &&
                    cv::norm(unwarped, rotated, cv::NORM_INF) == 0,
                "a rotated page whose dewarping failed lost its rotation");
        image.rendering.quarter_turns = 0;
        const auto everything = [](const SourceKey &) { return true; };
        {
            BatchProject project;
            project.images.emplace_back(std::make_shared<Document>(openDocument(source)));
            project.images.back().setPageEnabled(0, false);
            project.gui_state["export_destination"] =
                static_cast<int>(ExportDestination::SourceSubfolder);
            fs::remove_all(root / "dewarper_out");
            const auto plan = planExport(project, everything, {});
            require(plan.jobs.empty() && !plan.skipped && !fs::exists(root / "dewarper_out"),
                    "an image with every page disabled was planned for export");
        }
        {
            BatchProject project;
            PendingImage waiting;
            waiting.source = comparablePath(source);
            waiting.inspected = true;
            project.pending_images.push_back(waiting);
            std::vector<std::string> warnings;
            PipelineCallbacks warned;
            warned.warning = [&](const Message &warning) {
                warnings.push_back(warning.englishLine());
            };
            const auto plan = planExport(project, everything, warned);
            require(plan.jobs.empty() && plan.skipped == 1 && warnings.size() == 1 &&
                        warnings[0].find(source.filename().u8string()) != std::string::npos,
                    "a waiting image was skipped without a warning");
        }
        {
            BatchProject project;
            for (const std::size_t frame : {0, 1}) {
                PendingImage waiting;
                waiting.source = comparablePath(source);
                waiting.frame = frame;
                waiting.frame_count = 2;
                waiting.inspected = true;
                project.pending_images.push_back(waiting);
            }
            SourceKey asked;
            std::vector<SourceKey> warned_about;
            PipelineCallbacks warned;
            warned.warning = [&](const Message &) { warned_about.push_back(asked); };
            const auto plan = planExport(
                project,
                [&](const SourceKey &image) {
                    asked = image;
                    return true;
                },
                warned);
            require(plan.skipped == 2 &&
                        warned_about == std::vector<SourceKey>{project.pending_images[0].key(),
                                                               project.pending_images[1].key()},
                    "an export warned of an image before it was asked whether to include it");
        }
#ifndef _WIN32
        {
            const auto broken = root / "broken.png", missing = root / "missing.png";
            std::ofstream(broken, std::ios::binary) << std::string(64 * 1024, 'x');
            fs::remove(missing);
            BatchProject project;
            for (const auto &path : {broken, missing}) {
                PendingImage waiting;
                waiting.source = comparablePath(path);
                waiting.inspected = true;
                project.pending_images.push_back(waiting);
            }
            project.gui_state["export_destination"] =
                static_cast<int>(ExportDestination::SourceFolder);
            project.gui_state["export_despite_warnings"] = true;
            std::vector<std::string> warnings;
            PipelineCallbacks warned;
            warned.warning = [&](const Message &warning) {
                warnings.push_back(warning.englishLine());
            };
            const auto plan = planExport(project, everything, warned);
            require(plan.jobs.size() == 1 && plan.skipped == 1 && warnings.size() == 1,
                    "a waiting image was not planned for recovery, or a missing one was");
            const auto previous_signal = std::signal(SIGXFSZ, SIG_IGN);
            rlimit previous_limit{};
            getrlimit(RLIMIT_FSIZE, &previous_limit);
            auto limit = previous_limit;
            limit.rlim_cur = 4096;
            setrlimit(RLIMIT_FSIZE, &limit);
            const auto failed_write = exportPlannedImage(project, plan, plan.jobs[0], {});
            setrlimit(RLIMIT_FSIZE, &previous_limit);
            std::signal(SIGXFSZ, previous_signal);
            require(failed_write.skipped && failed_write.write_failure,
                    "a failed copy of an undecodable image did not stop the export");
        }
#endif
        {
            BatchProject project;
            ProjectDefaults defaults;
            defaults.rendering.crop = "loose";
            defaults.rendering.crop_background = "paper";
            initializeProjectDefaults(project, defaults);
            PendingImage waiting;
            waiting.source = source;
            waiting.inspected = true;
            require(importSettings(project, waiting).rendering.crop_background == "paper",
                    "an import lost the project's default crop background");
            waiting.crop_mode = 1;
            waiting.crop_background = "#102030";
            const auto restored = pendingImageFromJson(pendingImageJson(waiting));
            require(restored.crop_background == waiting.crop_background,
                    "a waiting image lost its crop background");
            auto invalid = pendingImageJson(waiting);
            invalid["crop_background"] = "blue";
            bool refused = false;
            try {
                pendingImageFromJson(invalid);
            } catch (const std::runtime_error &) {
                refused = true;
            }
            require(refused, "an invalid waiting crop background was accepted");
            project.pending_images.push_back(waiting);
            ProjectImage corrected(std::make_shared<Document>(openDocument(source)),
                                   importSettings(project, waiting).rendering);
            require(mergeCorrectedImage(project, corrected, std::nullopt) &&
                        project.images.back().renderOptions(0).crop == "tight" &&
                        project.images.back().renderOptions(0).crop_background == "#102030",
                    "a corrected image lost its waiting crop background");
            auto older = project.gui_state.at("import_defaults");
            older.erase("crop_background");
            RenderOptions application;
            application.crop_background = "white";
            require(importDefaultsRendering(older).crop_background == "photographed" &&
                        importDefaultsRendering(older, application).crop_background == "white",
                    "an older project's crops did not take the default background");
            BatchProject earlier;
            earlier.gui_state["import_defaults"] = older;
            earlier.gui_state["import_defaults"]["crop"] = "content";
            ProjectDefaults now;
            now.rendering.crop = "tight";
            now.rendering.crop_background = "white";
            initializeProjectDefaults(earlier, now);
            const auto &filled = earlier.gui_state.at("import_defaults");
            require(filled.at("crop_background") == "white" && filled.at("crop") == "content",
                    "an older project's recorded defaults were not completed with the defaults");
        }
        callbacks.cancelled = [] { return true; };
        bool cancelled = false;
        try {
            exportWithRecovery(image, output, {}, root / "cancelled.tif", true, {}, names, outcome,
                               callbacks);
        } catch (const OperationCancelled &) {
            cancelled = true;
        }
        require(cancelled && !fs::exists(root / "cancelled.tif"),
                "cancellation triggered recovery");
        require(bytes(source) == original_bytes, "source was changed");
        for (const auto &entry : fs::directory_iterator(root))
            require(entry.path().filename().string().find(".dewarper-export-") != 0,
                    "export staging leaked");
        {
            const auto left = root / "left";
            const auto stage = [&](const char *name, std::chrono::hours age) {
                fs::create_directories(left / name);
                std::ofstream(left / name / "partial.tif") << "part of a page";
                fs::last_write_time(left / name, fs::file_time_type::clock::now() - age);
            };
            stage(".dewarper-export-1-1", std::chrono::hours(48));
            stage(".dewarper-write-1-2", std::chrono::hours(48));
            stage(".dewarper-export-1-3", std::chrono::hours(1));
            OutputStage beside(left, OutputStage::Export);
            require(!fs::exists(left / ".dewarper-export-1-1") &&
                        !fs::exists(left / ".dewarper-write-1-2"),
                    "staging folders a copy left after it ended were kept");
            require(fs::exists(left / ".dewarper-export-1-3"),
                    "a staging folder that may be a running copy's was removed");
        }
        {
            OutputStage running(root, OutputStage::Export);
            std::ofstream(running.path() / "partial.tif") << "part of a page";
            removeExportStages();
            require(!fs::exists(running.path()), "a running export's staging folder was left");
            bool refused = false;
            try {
                OutputStage later(root, OutputStage::Export);
            } catch (const OperationCancelled &) {
                refused = true;
            }
            require(refused, "an export began staging after the staging folders were removed");
            const auto saved = root / "saved-after-quitting.txt";
            writeFileWhole(saved, "saved");
            require(bytes(saved) == "saved",
                    "a file was refused after the export stages were removed");
        }
        for (const auto &entry : fs::directory_iterator(root))
            require(entry.path().filename().string().find(".dewarper-export-") != 0,
                    "a staging folder was left after quitting");
        std::cout << "GUI export policy checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
