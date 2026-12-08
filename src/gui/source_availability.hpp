#pragma once
#include "dewarper/project_batch.hpp"
#include <set>
#include <vector>

namespace dewarper::gui {
struct SourceAvailability {
    std::set<std::filesystem::path> missing, unchecked;
    std::vector<Message> warnings;

    static std::set<std::filesystem::path> sources(const BatchProject &project) {
        std::set<std::filesystem::path> result;
        for (const auto &image : project.images)
            result.insert(image.document->source_path);
        for (const auto &image : project.pending_images)
            result.insert(image.source);
        return result;
    }

    static SourceAvailability selectedFirst(const BatchProject &project,
                                            const std::filesystem::path &selected) {
        SourceAvailability result;
        result.unchecked = sources(project);
        if (!selected.empty()) {
            const auto check = checkSourceReadable(selected);
            if (!check.present())
                result.missing.insert(selected);
            if (check.state == SourceCheck::State::Unexaminable)
                result.warnings.push_back(unavailableSourceWarning(selected, check));
            result.unchecked.erase(selected);
        }
        return result;
    }
};
} // namespace dewarper::gui
