#pragma once
#include <string>
#include <string_view>

namespace dewarper::detail {
std::string cacheDigest(std::string_view bytes);
}
