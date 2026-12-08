#pragma once

#include "settings_cache.hpp"
#include <wx/config.h>
#include <algorithm>

namespace dewarper::gui {
constexpr long kDefaultSimultaneousImages = 4;
constexpr long kMaximumSimultaneousImages = 9999;
inline const wxString kSimultaneousImagesKey = "SimultaneousImages";

inline int loadSimultaneousImages() {
    return cachedSetting([] {
        const long value =
            wxConfigBase::Get()->ReadLong(kSimultaneousImagesKey, kDefaultSimultaneousImages);
        return static_cast<int>(std::clamp(value, 1L, kMaximumSimultaneousImages));
    });
}
} // namespace dewarper::gui
