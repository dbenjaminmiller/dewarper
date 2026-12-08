#pragma once

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <system_error>
#include <vector>

namespace dewarper::gui {
struct FilesInFolder {
    std::filesystem::path folder;
    std::vector<std::filesystem::path> files;
};

inline std::vector<FilesInFolder> filesByFolder(const std::vector<std::filesystem::path> &paths) {
    std::vector<FilesInFolder> folders;
    for (const auto &file : paths) {
        std::error_code error;
        if (!std::filesystem::exists(file, error))
            continue;
        const auto folder = file.parent_path();
        const auto same = std::find_if(folders.begin(), folders.end(), [&](const auto &entry) {
            std::error_code ignored;
            return entry.folder == folder ||
                   std::filesystem::equivalent(entry.folder, folder, ignored);
        });
        if (same == folders.end())
            folders.push_back({folder, {file}});
        else if (std::find(same->files.begin(), same->files.end(), file) == same->files.end())
            same->files.push_back(file);
    }
    return folders;
}

inline std::vector<std::filesystem::path> filesToShow(const std::vector<FilesInFolder> &folders,
                                                      std::size_t windows, bool whole_folders) {
    std::vector<std::filesystem::path> shown;
    for (std::size_t i = 0; i < folders.size() && i < windows; ++i) {
        const auto &files = folders[i].files;
        if (whole_folders)
            shown.insert(shown.end(), files.begin(), files.end());
        else if (!files.empty())
            shown.push_back(files.front());
    }
    return shown;
}
} // namespace dewarper::gui
