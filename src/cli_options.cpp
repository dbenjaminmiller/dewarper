#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "cli_options.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

namespace dewarper::cli {
const std::vector<OptionHelp> processing_options_help = {
    {"--1 / --2", N_("Force one or two pages (default: automatic).\n"
                     "Two pages write OUTPUT_a and OUTPUT_b before its extension.")},
    {"--music / --non-music",
     N_("Force music-based or document-based dewarping mode (default: automatic).")},
    {"--correction X", N_("How to correct each page: full (default, its shape and\n"
                          "perspective), perspective (as a flat page, perspective only)\n"
                          "or none (keep the photograph as it is, as one page).")},
    {"--no-auto-correction", N_("The same as --correction none.")},
    {"--crinkled / --non-crinkled",
     N_("Enable/disable local relief for crinkled pages (default: automatic).")},
    {"--scale X", N_("Multiply scale of default output resolution.")},
    {"--width X", N_("Set output image width to X pixels.")},
    {"--height X", N_("Set the height:width ratio to be X times the default.")},
    {"--orientation X", N_("Turn the input image first, after its metadata's orientation:\n"
                           "auto (default, until its text is upright), or 0, 90, 180 or 270\n"
                           "degrees clockwise.")},
    {"--ignore-thumbnails", N_("Leave out a TIFF's thumbnails: a second page showing the first\n"
                               "scaled down, or a page marked as a reduced-resolution image.")},
    {"--analysis-size X", N_("Maximum analysis dimension in pixels (default: 5000).")},
    {"--auto-crop-tight", N_("Crop to the largest rectangle inside the targeted physical page\n"
                             "that keeps its marks: no background shows.")},
    {"--auto-crop-loose", N_("Crop around that whole page, widened by the uncertainty of its\n"
                             "edges.")},
    {"--auto-crop-content",
     N_("Crop to all printed content on the targeted page: the smallest\n"
        "rectangle holding it, shown whole as photographed (a content box).")},
    {"--extra-crop-margin X", N_("Add X output pixels on every side of any auto-crop, or take -X\n"
                                 "off every side where X is negative. A crop left with no pixel\n"
                                 "becomes 1x1, as empty content crops do; input 1x1 TIFFs stay\n"
                                 "unchanged.")},
    {"--crop-background X", N_("What an auto-crop shows in the margin added to it: photographed\n"
                               "(default, the photograph as it is), transparent (an alpha\n"
                               "channel), paper (its color), white or #RRGGBB.")},
    {"--flat-paper-color", N_("With --crop-background paper, paint the paper's one color\n"
                              "instead of paper continuing the page's own (its shading, grain).")},
    {"--layer-crops", N_("Accepted and ignored: auto-crops always come from the\n"
                         "photograph's layers, checked against its paper.")},
    {"--content-handwriting", N_("Content crops keep handwriting as well as print and stamps.")},
    {"--diagnostic", N_("Write annotated source geometry instead of dewarped pixels.")},
    {"--diagnostics DIRECTORY", N_("Save observations, overlays, previews and JSON reports.")},
    {"--gpu / --no-gpu", N_("Use GPU acceleration (default: enabled).")},
};

std::string formatOptions(const std::vector<OptionHelp> &options) {
    std::size_t width = 0;
    for (const auto &option : options)
        width = std::max(width, std::string(option.option).size());
    const std::string indent(2 + width + 2, ' ');
    std::string text;
    for (const auto &option : options) {
        std::string line = "  " + std::string(option.option);
        line.resize(indent.size(), ' ');
        std::string description = translate(option.description);
        for (std::size_t start = 0;;) {
            const auto end = description.find('\n', start);
            text += (start == 0 ? line : indent) + description.substr(start, end - start) + '\n';
            if (end == std::string::npos)
                break;
            start = end + 1;
        }
    }
    return text;
}

double numberValue(const std::string &text) {
    const auto invalid = [&] { return Error("invalid numeric value: %s", text); };
    size_t parsed = 0;
    double value = 0.;
    try {
        value = std::stod(text, &parsed);
    } catch (const std::invalid_argument &) {
        throw invalid();
    } catch (const std::out_of_range &) {
        throw invalid();
    }
    if (parsed != text.size() || !std::isfinite(value))
        throw invalid();
    return value;
}

int integerValue(const std::string &option, const std::string &text) {
    double parsed = numberValue(text);
    if (parsed != std::floor(parsed) || parsed > std::numeric_limits<int>::max() ||
        parsed < std::numeric_limits<int>::min())
        throw Error("expected integer for %s", option);
    return static_cast<int>(parsed);
}

bool parseProcessingOption(const std::string &argument, const std::function<std::string()> &value,
                           ProcessingOptions &options) {
    auto &analysis = options.analysis;
    auto &render = options.render;
    if (argument == "--width")
        render.width = integerValue(argument, value());
    else if (argument == "--height")
        render.height = numberValue(value());
    else if (argument == "--scale")
        render.scale = numberValue(value());
    else if (argument == "--analysis-size")
        analysis.analysis_size = integerValue(argument, value());
    else if (argument == "--diagnostics")
        options.diagnostics = std::filesystem::u8path(value());
    else if (argument == "--orientation") {
        const std::array<std::string, 5> choices{"auto", "0", "90", "180", "270"};
        const auto choice = std::find(choices.begin(), choices.end(), value());
        if (choice == choices.end())
            throw Error("--orientation must be auto, 0, 90, 180 or 270");
        setOrientationChoice(analysis, static_cast<int>(choice - choices.begin()));
    } else if (argument == "--ignore-thumbnails")
        options.ignore_thumbnails = true;
    else if (argument == "--diagnostic")
        render.diagnostic = true;
    else if (argument == "--gpu") {
        render.gpu = true;
        options.gpu_requested = true;
    } else if (argument == "--no-gpu") {
        render.gpu = false;
        options.gpu_requested = false;
    } else if (argument == "--auto-crop-tight" || argument == "--auto-crop-loose" ||
               argument == "--auto-crop-content" || argument == "--auto-crop-content-layer") {
        const std::string mode = argument == "--auto-crop-tight"   ? "tight"
                                 : argument == "--auto-crop-loose" ? "loose"
                                                                   : "content";
        if (!render.crop.empty())
            throw Error("auto-crop options are mutually exclusive");
        render.crop = mode;
    } else if (argument == "--layer-crops") {
    } else if (argument == "--content-handwriting") {
        render.content_handwriting = true;
    } else if (argument == "--crop-background") {
        auto background = value();
        std::transform(background.begin(), background.end(), background.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (!validCropBackground(background))
            throw Error("--crop-background must be transparent, paper, white, photographed or "
                        "a color #RRGGBB");
        render.crop_background = background;
    } else if (argument == "--flat-paper-color") {
        render.synthesize_paper = false;
    } else if (argument == "--extra-crop-margin") {
        render.extra_crop_margin = integerValue(argument, value());
    } else if (argument == "--1" || argument == "--2") {
        int page_count = argument == "--1" ? 1 : 2;
        if (analysis.page_count && *analysis.page_count != page_count)
            throw Error("--1 and --2 are mutually exclusive");
        analysis.page_count = page_count;
    } else if (argument == "--correction") {
        const auto correction = namedCorrection(value());
        if (!correction || *correction == Correction::Rotation)
            throw Error("--correction must be full, perspective or none");
        analysis.correction = *correction;
    } else if (argument == "--no-auto-correction") {
        analysis.correction = Correction::None;
    } else if (argument == "--music" || argument == "--non-music") {
        bool music = argument == "--music";
        if (analysis.music && *analysis.music != music)
            throw Error("--music and --non-music are mutually exclusive");
        analysis.music = music;
    } else if (argument == "--crinkled" || argument == "--non-crinkled") {
        bool crinkled = argument == "--crinkled";
        if (analysis.crinkled && *analysis.crinkled != crinkled)
            throw Error("--crinkled and --non-crinkled are mutually exclusive");
        analysis.crinkled = crinkled;
    } else
        return false;
    return true;
}

void validateProcessingOptions(const ProcessingOptions &options) {
    if (options.render.width && *options.render.width < 8)
        throw Error("--width must be at least 8");
    if (options.render.height <= 0)
        throw Error("--height must be a finite number greater than zero");
    if (options.render.scale <= 0)
        throw Error("--scale must be a finite number greater than zero");
    if (options.analysis.analysis_size < 512)
        throw Error("--analysis-size must be at least 512");
    if (const auto &analysis = options.analysis; analysis.correction != Correction::Full) {
        std::string other;
        if (analysis.crinkled)
            other = *analysis.crinkled ? "--crinkled" : "--non-crinkled";
        else if (analysis.correction == Correction::None && analysis.music)
            other = *analysis.music ? "--music" : "--non-music";
        else if (analysis.correction == Correction::None && analysis.page_count == 2)
            other = "--2";
        if (!other.empty())
            throw Error("--correction %s and %s are mutually exclusive",
                        correctionName(analysis.correction), other);
    }
    if (options.render.content_handwriting && !contentCrop(options.render.crop))
        throw Error("--content-handwriting needs --auto-crop-content");
    if (!options.render.synthesize_paper && options.render.crop_background != "paper")
        throw Error("--flat-paper-color needs --crop-background paper");
}

std::vector<std::filesystem::path> expandInputPattern(const std::filesystem::path &input) {
#ifdef _WIN32
    const auto &pattern = input.native();
    const std::size_t start = pattern.compare(0, 4, L"\\\\?\\") == 0 ? 4 : 0;
    const auto wildcard = pattern.find_first_of(L"*?", start);
    if (wildcard == std::wstring::npos)
        return {input};
    const auto separator = pattern.find_last_of(L"/\\");
    if (separator != std::wstring::npos && wildcard < separator)
        throw Error("wildcards are supported only in the input filename, not its directories: %s",
                    input.u8string());

    const auto no_match = [&] {
        return Error("no files match input pattern: %s", input.u8string());
    };
    WIN32_FIND_DATAW found{};
    const HANDLE handle = FindFirstFileW(pattern.c_str(), &found);
    if (handle == INVALID_HANDLE_VALUE) {
        const DWORD error = GetLastError();
        if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND)
            throw no_match();
        throw Error("cannot expand input pattern: %1$s: %2$s", input.u8string(),
                    std::system_category().message(static_cast<int>(error)));
    }
    const struct Search {
        HANDLE handle;
        ~Search() { FindClose(handle); }
    } search{handle};
    std::vector<std::filesystem::path> files;
    do {
        if (!(found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
            files.push_back(input.parent_path() / found.cFileName);
    } while (FindNextFileW(handle, &found));
    const DWORD error = GetLastError();
    if (error != ERROR_NO_MORE_FILES)
        throw Error("cannot finish expanding input pattern: %1$s: %2$s", input.u8string(),
                    std::system_category().message(static_cast<int>(error)));
    if (files.empty())
        throw no_match();
    std::sort(files.begin(), files.end());
    return files;
#else
    return {input};
#endif
}

#ifdef _WIN32
std::vector<std::string> commandLineArguments(int argc, wchar_t **argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> arguments;
    for (int index = 0; index < argc; ++index)
        arguments.push_back(std::filesystem::path(argv[index]).u8string());
    return arguments;
}
#else
std::vector<std::string> commandLineArguments(int argc, char **argv) {
    return std::vector<std::string>(argv, argv + argc);
}
#endif

void chooseMessageLanguage() {
#ifdef _WIN32
    if (const wchar_t *folder = _wgetenv(L"DEWARPER_LOCALEDIR"); folder && *folder)
        setCatalogFolder(std::filesystem::path(folder));
#else
    if (const char *folder = std::getenv("DEWARPER_LOCALEDIR"); folder && *folder)
        setCatalogFolder(std::filesystem::u8path(folder));
#endif
    setMessageLanguage(preferredMessageLanguage());
}
} // namespace dewarper::cli
