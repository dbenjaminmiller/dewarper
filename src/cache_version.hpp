#pragma once

#include <string_view>
#include <vector>

namespace dewarper::detail {
const char *renderCacheVersion();
const char *backendValidationVersion();
const std::vector<std::string_view> &compatibleRenderCacheVersions();
} // namespace dewarper::detail
