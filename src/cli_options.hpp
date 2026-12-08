#pragma once

#include "dewarper/pipeline.hpp"
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace dewarper::cli {
inline RenderOptions commandLineRenderOptions() {
    RenderOptions render;
    render.gpu = true;
    return render;
}

struct ProcessingOptions {
    AnalysisOptions analysis;
    RenderOptions render = commandLineRenderOptions();
    std::filesystem::path diagnostics;
    bool ignore_thumbnails = false;
    bool gpu_requested = false;
};

inline constexpr const char *oversized_output_warning =
    N_("Output image resolution goes beyond maximum allowable dimensions. File not written. "
       "Check parameters.");

inline constexpr const char *acknowledgments_option_description =
    N_("Show the notices of the open-source libraries\nthis program includes.");

struct OptionHelp {
    const char *option, *description;
};
extern const std::vector<OptionHelp> processing_options_help;
std::string formatOptions(const std::vector<OptionHelp> &options);

double numberValue(const std::string &text);
int integerValue(const std::string &option, const std::string &text);

bool parseProcessingOption(const std::string &argument, const std::function<std::string()> &value,
                           ProcessingOptions &options);
void validateProcessingOptions(const ProcessingOptions &options);

std::vector<std::filesystem::path> expandInputPattern(const std::filesystem::path &input);

#ifdef _WIN32
std::vector<std::string> commandLineArguments(int argc, wchar_t **argv);
#else
std::vector<std::string> commandLineArguments(int argc, char **argv);
#endif

void chooseMessageLanguage();
} // namespace dewarper::cli
