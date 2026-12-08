#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

namespace dewarper::gui {
inline bool hasProjectExtension(const std::filesystem::path &file) {
    static constexpr char kExtension[] = ".dewarper";
    const auto extension = file.extension().u8string();
    if (extension.size() != sizeof kExtension - 1)
        return false;
    for (std::size_t index = 0; index < extension.size(); ++index) {
        const char character = extension[index];
        const char lower = character >= 'A' && character <= 'Z'
                               ? static_cast<char>(character - 'A' + 'a')
                               : character;
        if (lower != kExtension[index])
            return false;
    }
    return true;
}

inline std::filesystem::path withProjectExtension(const std::filesystem::path &chosen) {
    if (chosen.filename().empty() || hasProjectExtension(chosen))
        return chosen;
    auto file = chosen;
    file += ".dewarper";
    return file;
}
} // namespace dewarper::gui
