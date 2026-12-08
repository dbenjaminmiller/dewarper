#include "update_feeds.hpp"

#include <windows.h>

namespace dewarper::gui::updates {
namespace {
std::string resourceText(const wchar_t *name) {
    HRSRC found = FindResourceW(nullptr, name, L"APPCAST");
    HGLOBAL loaded = found ? LoadResource(nullptr, found) : nullptr;
    const auto *data = loaded ? static_cast<const char *>(LockResource(loaded)) : nullptr;
    if (!data)
        return {};
    std::string text(data, SizeofResource(nullptr, found));
    text.erase(text.find_last_not_of('\0') + 1);
    return text;
}
} // namespace

std::string feed(bool prereleases) {
    static const std::string release = resourceText(L"FeedURL"),
                             prerelease = resourceText(L"PrereleaseFeedURL");
    return prereleases ? prerelease : release;
}
} // namespace dewarper::gui::updates
