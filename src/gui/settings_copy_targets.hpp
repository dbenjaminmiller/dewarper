#pragma once

#include "dewarper/project_batch.hpp"
#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace dewarper::gui {
struct SettingsCopyTarget {
    SourceKey source;
    std::size_t page = 0;
    bool waiting = false;
    bool whole_file = false;
};

struct ResolvedSettingsCopyTargets {
    std::vector<std::pair<std::size_t, std::size_t>> pages;
    std::vector<SourceKey> waiting;
};

inline ResolvedSettingsCopyTargets
resolveSettingsCopyTargets(const BatchProject &project,
                           const std::vector<SettingsCopyTarget> &choices,
                           const std::optional<SourceKey> &waiting_source = std::nullopt) {
    std::map<SourceKey, std::size_t> corrected;
    std::set<SourceKey> pending;
    for (std::size_t index = 0; index < project.images.size(); ++index)
        if (const auto &document = project.images[index].document)
            corrected.emplace(sourceKey(*document), index);
    for (const auto &image : project.pending_images)
        pending.insert(image.key());

    ResolvedSettingsCopyTargets result;
    std::set<std::pair<std::size_t, std::size_t>> seen_pages;
    std::set<SourceKey> seen_waiting;
    const auto add_pages = [&](std::size_t index, const SettingsCopyTarget &choice) {
        const auto &image = project.images[index];
        const auto count = image.document->pages.size();
        if (!count || (waiting_source && sourceKey(*image.document) == *waiting_source))
            return;
        const bool all_pages = choice.waiting || choice.whole_file;
        const auto first = all_pages ? 0 : std::min(choice.page, count - 1);
        const auto end = all_pages ? count : first + 1;
        for (std::size_t page = first; page < end; ++page) {
            if (!waiting_source && index == project.active_image && page == image.page)
                continue;
            const auto target = std::make_pair(index, page);
            if (seen_pages.insert(target).second)
                result.pages.push_back(target);
        }
    };
    const auto add_waiting = [&](const SourceKey &source) {
        if (source != waiting_source && !corrected.count(source) &&
            seen_waiting.insert(source).second)
            result.waiting.push_back(source);
    };
    for (const auto &choice : choices) {
        if (choice.whole_file) {
            const SourceKey first{choice.source.first, 0};
            for (auto it = corrected.lower_bound(first);
                 it != corrected.end() && it->first.first == choice.source.first; ++it)
                add_pages(it->second, choice);
            for (auto it = pending.lower_bound(first);
                 it != pending.end() && it->first == choice.source.first; ++it)
                add_waiting(*it);
        } else if (const auto found = corrected.find(choice.source); found != corrected.end())
            add_pages(found->second, choice);
        else if (pending.count(choice.source))
            add_waiting(choice.source);
    }
    return result;
}
} // namespace dewarper::gui
