#include "acknowledgments.hpp"
#include "cli_options.hpp"
#include "dewarper/concurrency.hpp"
#include "dewarper/export_policy.hpp"
#include "dewarper/project_batch.hpp"
#include <nlohmann/json.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace dewarper;
namespace {
struct BatchOptions {
    cli::ProcessingOptions processing;
    fs::path output_dir;
    bool overwrite = false, export_despite_warnings = false;
    int jobs = 4;
    std::vector<fs::path> files;
};

std::string usage() {
    auto options = cli::processing_options_help;
    options.insert(
        options.end(),
        {{"--output-dir DIRECTORY",
          N_("Export images into this folder (default: each input's folder).")},
         {"--overwrite", N_("Replace existing exports (default: number new names -2, -3...).")},
         {"--export-despite-warnings",
          N_("Export pages whose processing warned, and the available\n"
             "processing (or the unprocessed image) when it fails.")},
         {"--jobs X", N_("Number of jobs to run simultaneously (default: 4).")},
         {"--acknowledgments", cli::acknowledgments_option_description},
         {"--help", N_("Show this help.")}});
    return Message("Usage: %s", "autodewarp-batch [options] FILE...").text() + "\n" +
           translate(
               "Correct and export images, and export Dewarper projects, as the Dewarper\n"
               "application does. Each image is corrected with the options below and exported\n"
               "as NAME.dewarped.tif (RGB TIFF, LZW) beside it, or into --output-dir; frames of\n"
               "a multi-page TIFF export as NAME.page-N.dewarped.tif. A Dewarper project\n"
               "(.dewarper) is exported with its own settings: the options do not apply to it,\n"
               "but --gpu and --no-gpu. Files that are not images are skipped with a warning.\n"
               "On Windows, input filenames may use * and ?; quote patterns containing spaces.\n"
               "Patterns match files, not directories, and an unmatched pattern is an error.\n"
               "Wildcards in directory names are not supported.") +
           "\n\n" + cli::formatOptions(options);
}

BatchOptions parse(const std::vector<std::string> &arguments) {
    BatchOptions options;
    bool literal = false;
    for (std::size_t i = 1; i < arguments.size(); ++i) {
        std::string argument = arguments[i];
        auto value = [&]() {
            if (i + 1 >= arguments.size())
                throw Error("missing value for %s", argument);
            return arguments[++i];
        };
        if (!literal && argument == "--") {
            literal = true;
            continue;
        }
        if (literal || argument.empty() || argument[0] != '-') {
            options.files.push_back(fs::u8path(argument));
            continue;
        }
        if (argument == "--help" || argument == "-h") {
            std::cout << usage();
            std::exit(0);
        }
        if (argument == "--version") {
            std::cout << "autodewarp-batch " << releaseVersion() << '\n';
            std::exit(0);
        }
        if (argument == "--acknowledgments") {
            std::cout << kLibraryAcknowledgments;
            std::exit(0);
        }
        if (argument == "--output-dir")
            options.output_dir = fs::u8path(value());
        else if (argument == "--overwrite")
            options.overwrite = true;
        else if (argument == "--export-despite-warnings")
            options.export_despite_warnings = true;
        else if (argument == "--jobs") {
            options.jobs = cli::integerValue(argument, value());
            if (options.jobs < 1)
                throw Error("--jobs must be at least 1");
        } else if (!cli::parseProcessingOption(argument, value, options.processing))
            throw Error("unknown option: %s", argument);
    }
    if (options.files.empty())
        throw Error("supply one or more files; use --help for usage");
    cli::validateProcessingOptions(options.processing);
    std::vector<fs::path> files;
    for (const auto &input : options.files) {
        auto matches = cli::expandInputPattern(input);
        files.insert(files.end(), matches.begin(), matches.end());
    }
    options.files = std::move(files);
    return options;
}

std::mutex output_mutex;
bool show_notes = false;
void progress(const Message &message) {
    std::lock_guard<std::mutex> lock(output_mutex);
    std::cerr << message.line() << '\n';
}
void warn(const Message &message) {
    const auto line = Message("WARNING: %s", message).text();
    std::lock_guard<std::mutex> lock(output_mutex);
    std::cerr << line << '\n';
}
PipelineCallbacks reportingCallbacks() {
    PipelineCallbacks callbacks;
    callbacks.progress = [](const Message &message) { progress(message); };
    callbacks.warning = [](const Message &message) { warn(message); };
    return callbacks;
}

std::size_t exportProject(const BatchProject &project, int jobs, bool gpu,
                          std::size_t skipped_files) {
    PipelineCallbacks plan_callbacks;
    plan_callbacks.warning = [](const Message &message) { warn(message); };
    auto plan = planExport(project, [](const SourceKey &) { return true; }, plan_callbacks);
    plan.gpu = gpu;
    std::size_t pages = 0, skipped = plan.skipped;
    std::vector<fs::path> files;
    auto callbacks = reportingCallbacks();
    if (show_notes)
        callbacks.note = [](const Message &message) { progress(message); };
    const auto record = [&](const ExportJob &job, const ExportOutcome &outcome) {
        if (outcome.too_large)
            warn(Message::fromTable(cli::oversized_output_warning).about(job.name()));
        if (outcome.write_failure)
            warn(outcome.write_message.about(job.name()));
        if (!outcome.skipped)
            pages += outcome.files.size();
        skipped += outcome.skipped;
        files.insert(files.end(), outcome.files.begin(), outcome.files.end());
        std::lock_guard<std::mutex> output(output_mutex);
        for (const auto &file : outcome.files)
            std::cout << Message("Wrote %s", json(file.u8string()).dump()).text() << '\n';
    };
    exportPlannedImages(project, plan, jobs, callbacks, record);
    progress(exportSummary(pages, skipped + skipped_files, files));
    return skipped;
}

std::size_t processProject(BatchProject &project, int jobs, bool skip_non_images,
                           bool ignore_thumbnails, bool gpu,
                           const RenderOptions *command_line = nullptr,
                           std::size_t skipped_files = 0) {
    const auto [problems, skipped] = correctPendingImages(project, jobs, skip_non_images,
                                                          ignore_thumbnails, reportingCallbacks());
    if (project.images.empty() && project.pending_images.empty())
        return problems;
    if (command_line)
        for (auto &image : project.images)
            for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
                auto &rendering = image.renderOptions(page);
                rendering.content_handwriting = command_line->content_handwriting;
                rendering.synthesize_paper = command_line->synthesize_paper;
            }
    return problems + exportProject(project, jobs, gpu, skipped_files + skipped);
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    keepLargeBlocksMapped();
    const SchedulerScope scheduler;
    const struct GpuStop {
        ~GpuStop() { stopGpu(); }
    } gpu_stop;
    const struct CropPreparationStop {
        ~CropPreparationStop() { stopCropPreparation(); }
    } crop_preparation_stop;
    cli::chooseMessageLanguage();
    raiseOpenFileLimit();
    try {
        const auto options = parse(cli::commandLineArguments(argc, argv));
        const bool gpu = options.processing.render.gpu;
        show_notes = options.processing.gpu_requested;
        setGpuAnalysis(gpu);
        std::size_t problems = 0;
        BatchProject images;
        ProjectDefaults defaults;
        defaults.analysis = options.processing.analysis;
        defaults.rendering = options.processing.render;
        defaults.destination = options.output_dir.empty() ? ExportDestination::SourceFolder
                                                          : ExportDestination::SelectedFolder;
        defaults.overwrite_existing = options.overwrite;
        defaults.export_despite_warnings = options.export_despite_warnings;
        defaults.diagnostics_directory = options.processing.diagnostics;
        if (!options.output_dir.empty()) {
            fs::create_directories(options.output_dir);
            images.output_directory = fs::absolute(options.output_dir);
        }
        std::vector<fs::path> projects;
        std::set<fs::path> named;
        std::size_t skipped_files = 0;
        for (const auto &file : options.files) {
            if (!named.insert(comparablePath(file)).second)
                continue;
            std::error_code status;
            const bool regular = fs::is_regular_file(file, status);
            const bool missing = status == std::errc::no_such_file_or_directory ||
                                 status == std::errc::not_a_directory;
            if (!regular || !std::ifstream(file, std::ios::binary)) {
                const bool unreadable = regular || (status && !missing);
                warn(unreadable ? Message("File appears unreadable.").about(file.u8string())
                                : notAnImageWarning(file));
                problems += !unreadable;
                ++skipped_files;
                continue;
            }
            if (isProjectFile(file)) {
                projects.push_back(file);
                continue;
            }
            PendingImage pending;
            pending.source = comparablePath(file);
            images.pending_images.push_back(std::move(pending));
        }
        const bool images_crop =
            !images.pending_images.empty() && !options.processing.render.crop.empty();
        if (images_crop || !projects.empty())
            prepareCrops(!projects.empty() || contentCrop(options.processing.render.crop));
        if (!images.pending_images.empty()) {
            initializeProjectDefaults(images, defaults);
            images.layer_crops = true;
            problems +=
                processProject(images, options.jobs, true, options.processing.ignore_thumbnails,
                               gpu, &options.processing.render, skipped_files);
        }
        for (const auto &path : projects) {
            progress(Message("Opening project %s…", path.u8string()));
            try {
                BatchProject project(loadProject(path));
                for (const auto &warning : project.load_warnings)
                    warn(Message("%s: %s", path.u8string(), warning));
                problems += project.corrections_lost;
                initializeProjectDefaults(project, ProjectDefaults{});
                problems += processProject(project, options.jobs, false,
                                           options.processing.ignore_thumbnails, gpu);
            } catch (const json::exception &) {
                warn(Message("Project file appears invalid.").about(path.u8string()));
                ++problems;
            } catch (const std::exception &error) {
                warn(describe(error).about(path.u8string()));
                ++problems;
            }
        }
        return problems ? 1 : 0;
    } catch (const std::exception &error) {
        std::cerr << Message("error: %s", describe(error)).text() << '\n';
        return 1;
    }
}
