#pragma once

#include "dewarper/pipeline.hpp"
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace dewarper {
inline void exportCheckCancelled(const PipelineCallbacks &callbacks) {
    if (callbacks.cancelled && callbacks.cancelled())
        throw OperationCancelled();
}
inline void exportWarning(const PipelineCallbacks &callbacks, const Message &message) {
    if (callbacks.warning)
        callbacks.warning(message);
}

inline std::filesystem::path comparablePath(const std::filesystem::path &path) {
    std::error_code error;
    auto canonical = std::filesystem::weakly_canonical(path, error);
    if (!error)
        return canonical;
    auto absolute = std::filesystem::absolute(path, error);
    return (error ? path : absolute).lexically_normal();
}

class ExportNames;
struct ExportOutcome;

ProjectImage unwarpedExportImage(const Document &source, std::size_t page, RenderOptions rendering);

void exportUnprocessedTiff(const InputImage &source, const std::filesystem::path &target,
                           const PipelineCallbacks &callbacks, ExportNames &names);

std::vector<ExportedPage>
exportWithRecovery(const ProjectImage &image, const std::filesystem::path &destination,
                   const std::filesystem::path &diagnostics,
                   const std::filesystem::path &original_copy, bool allow_warnings,
                   const std::vector<std::string> &prior_warnings, ExportNames &names,
                   ExportOutcome &outcome, const PipelineCallbacks &callbacks = {},
                   const std::set<std::size_t> &reviewed_crops = {});
} // namespace dewarper
