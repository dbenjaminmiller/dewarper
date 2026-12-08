#pragma once
#include "dewarper/pipeline.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace dewarper::detail {
struct GpuAdapter {
    std::string name, driver;
    std::uint32_t vendor = 0, device = 0;
    bool software = false;
};
std::vector<ListedGpu> listedGpus(const std::vector<GpuAdapter> &adapters, bool software);
} // namespace dewarper::detail
