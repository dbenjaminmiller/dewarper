#pragma once

#include <cstdint>

namespace dewarper::gui {
inline std::uint64_t &settingsRevision() {
    static std::uint64_t revision = 1;
    return revision;
}
inline void settingsChanged() { ++settingsRevision(); }

template <typename Read> auto cachedSetting(Read read) {
    using Value = decltype(read());
    static std::uint64_t revision = 0;
    static Value value{};
    if (revision != settingsRevision()) {
        value = read();
        revision = settingsRevision();
    }
    return value;
}
} // namespace dewarper::gui
