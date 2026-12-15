#include "acknowledgments.hpp"
#include "cli_options.hpp"
#include "dewarper/concurrency.hpp"
#include "dewarper/layer_separation.hpp"
#include "dewarper/pipeline.hpp"
#include <nlohmann/json.hpp>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace dewarper;
namespace {
struct Options {
    fs::path input, output;
    cli::ProcessingOptions processing;
    bool separate_layers = false;
    std::optional<double> handwriting_caution;
};

std::string usage() {
    auto options = cli::processing_options_help;
    options.push_back({"--separate-layers",
                       N_("Experimental: write the photograph's layers instead of dewarping:\n"
                          "print, handwriting, stamps, the page, foreign objects, background\n"
                          "(default OUTPUT: NAME.layers.tif; with --diagnostics, each layer).")});
    options.push_back({"--handwriting-caution X",
                       N_("With --separate-layers: how sure to be before taking a mark\n"
                          "for handwriting rather than print, 0 to 1 (default: 0.5).")});
    options.push_back({"--acknowledgments", cli::acknowledgments_option_description});
    options.push_back({"--help", N_("Show this help.")});
    return Message("Usage: %s", "autodewarp [options] INPUT [OUTPUT]").text() + "\n" +
           translate(
               "Estimate a shared 3D page surface; preserve the complete photograph by default.\n"
               "Output is RGB TIFF with LZW compression; existing 1x1 TIFF inputs stay unchanged.\n"
               "OUTPUT is always a TIFF: any other extension becomes .tif. If OUTPUT is omitted,\n"
               "write NAME.dewarped.tif beside the input (photo.jpg -> photo.dewarped.tif);\n"
               "if OUTPUT is a folder, write NAME.dewarped.tif in it.\n"
               "On Windows, INPUT may use * and ? in its filename and must match one file;\n"
               "use autodewarp-batch for multiple files. Output paths are never expanded.") +
           "\n\n" + cli::formatOptions(options);
}

Options parse(const std::vector<std::string> &arguments) {
    Options options;
    std::vector<std::string> paths;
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
            paths.push_back(argument);
            continue;
        }
        if (argument == "--help" || argument == "-h") {
            std::cout << usage();
            std::exit(0);
        }
        if (argument == "--version") {
            std::cout << "autodewarp " << releaseVersion() << '\n';
            std::exit(0);
        }
        if (argument == "--acknowledgments") {
            std::cout << kLibraryAcknowledgments;
            std::exit(0);
        }
        if (argument == "--separate-layers") {
            options.separate_layers = true;
            continue;
        }
        if (argument == "--handwriting-caution") {
            options.handwriting_caution = cli::numberValue(value());
            if (*options.handwriting_caution < 0 || *options.handwriting_caution > 1)
                throw Error("--handwriting-caution must be between 0 and 1");
            continue;
        }
        if (!cli::parseProcessingOption(argument, value, options.processing))
            throw Error("unknown option: %s", argument);
    }
    if (options.handwriting_caution && !options.separate_layers)
        throw Error("--handwriting-caution needs --separate-layers");
    if (paths.empty() || paths.size() > 2)
        throw Error("supply an input and optional output filename; use --help for usage");
    const auto inputs = cli::expandInputPattern(fs::u8path(paths[0]));
    if (inputs.size() != 1)
        throw Error(
            "input pattern matches multiple files; use autodewarp-batch to process them: %s",
            paths[0]);
    options.input = inputs.front();
    auto name = defaultOutputPath(options.input).filename();
    if (options.separate_layers) {
        name = options.input.stem();
        name += ".layers.tif";
    }
    if (paths.size() == 2) {
        options.output = fs::u8path(paths[1]);
        const auto given = options.output.filename().u8string();
        std::error_code error;
        if (given.empty() || fs::is_directory(options.output, error))
            options.output /= name;
        else if (given.front() == '.' && given.find('.', 1) == std::string::npos)
            options.output.replace_filename(name);
    } else
        options.output = options.input.parent_path() / name;
    if (sameFile(options.input, tiffOutputPath(options.output)))
        throw Error("input and output must be different files");
    cli::validateProcessingOptions(options.processing);
    return options;
}
} // namespace
#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    const SchedulerScope scheduler;
    const struct GpuStop {
        ~GpuStop() { stopGpu(); }
    } gpu_stop;
    const struct CropPreparationStop {
        ~CropPreparationStop() { stopCropPreparation(); }
    } crop_preparation_stop;
    cli::chooseMessageLanguage();
    raiseOpenFileLimit();
    std::string input_name;
    try {
        const Options options = parse(cli::commandLineArguments(argc, argv));
        input_name = options.input.filename().u8string();
        const auto toStderr = [](const Message &message) { std::cerr << message.line() << '\n'; };
        PipelineCallbacks callbacks;
        callbacks.progress = toStderr;
        callbacks.warning = toStderr;
        const auto &processing = options.processing;
        if (processing.gpu_requested)
            callbacks.note = toStderr;
        setGpuAnalysis(processing.render.gpu);
        if (!processing.render.crop.empty())
            prepareCrops(contentCrop(processing.render.crop));
        auto document = openDocument(options.input, processing.analysis, callbacks);
        if (options.separate_layers) {
            LayerOptions layer_options;
            layer_options.handwriting_caution = options.handwriting_caution.value_or(.5);
            const auto size = analysisSize(document);
            for (const auto &map : exportLayers(document, tiffOutputPath(options.output),
                                                layer_options, processing.diagnostics))
                std::cout << Message("Wrote %s (%d × %d, TIFF LZW layer map)",
                                     json(map.u8string()).dump(), size.width, size.height)
                                 .text()
                          << '\n';
            return 0;
        }
        const auto outputs = exportDocument(document, options.output, processing.render,
                                            processing.diagnostics, callbacks);
        for (const auto &output : outputs) {
            const auto file = json(output.output.u8string()).dump();
            std::cout << (output.passthrough_reason.empty()
                              ? Message("Wrote %s (%d × %d, TIFF LZW)", file, output.size.width,
                                        output.size.height)
                              : Message("Wrote %s (%d × %d, TIFF LZW; %s)", file, output.size.width,
                                        output.size.height, json(output.passthrough_reason).dump()))
                             .text()
                      << '\n';
        }
        return 0;
    } catch (const ExportTooLarge &) {
        std::cerr << Message::fromTable(cli::oversized_output_warning).about(input_name).line()
                  << '\n';
        return 1;
    } catch (const std::exception &error) {
        std::cerr << Message("error: %s", describe(error)).text() << '\n';
        return 1;
    }
}
