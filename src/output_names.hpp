#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <string>

namespace dewarper::detail {
inline std::size_t tiffSuffixLength(const std::filesystem::path &path) {
    auto name = path.filename().u8string();
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const std::string suffix : {".tif", ".tiff"})
        if (name.size() >= suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
            return suffix.size();
    return 0;
}

inline std::filesystem::path withStemSuffix(const std::filesystem::path &path,
                                            const std::string &suffix) {
    const auto name = path.filename().u8string();
    const auto tiff = tiffSuffixLength(path);
    const auto stem_length = name.size() - (tiff ? tiff : path.extension().u8string().size());
    return path.parent_path() /
           std::filesystem::u8path(name.substr(0, stem_length) + suffix + name.substr(stem_length));
}

inline std::filesystem::path pageOutputPath(const std::filesystem::path &output, bool dual,
                                            std::size_t page) {
    return dual ? withStemSuffix(output, page ? "_b" : "_a") : output;
}

inline std::filesystem::path numberedPath(const std::filesystem::path &wanted,
                                          std::size_t attempt) {
    return attempt ? withStemSuffix(wanted, "-" + std::to_string(attempt + 1)) : wanted;
}
} // namespace dewarper::detail
