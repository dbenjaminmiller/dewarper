#include "gpu_choice.hpp"
#include <algorithm>
#include <cstdio>

namespace dewarper {
namespace detail {
std::vector<ListedGpu> listedGpus(const std::vector<GpuAdapter> &adapters, bool software) {
    const auto same_ids = [](const GpuAdapter &a, const GpuAdapter &b) {
        return a.vendor == b.vendor && a.device == b.device;
    };
    const auto same_model = [&](const GpuAdapter &a, const GpuAdapter &b) {
        return same_ids(a, b) || a.name == b.name;
    };
    std::vector<ListedGpu> gpus;
    for (std::size_t rank = 0; rank < adapters.size(); ++rank) {
        const auto &adapter = adapters[rank];
        if (adapter.software && !software)
            continue;
        const auto offered =
            std::count_if(adapters.begin(), adapters.begin() + rank, [&](const GpuAdapter &other) {
                return other.driver == adapter.driver && same_model(other, adapter);
            });
        const auto listed = std::count_if(gpus.begin(), gpus.end(), [&](const ListedGpu &gpu) {
            return same_model(adapters[gpu.rank], adapter);
        });
        if (offered < listed)
            continue;
        const auto twins = std::count_if(gpus.begin(), gpus.end(), [&](const ListedGpu &gpu) {
            return same_ids(adapters[gpu.rank], adapter);
        });
        char id[40];
        std::snprintf(id, sizeof id, "%04x:%04x:%d", static_cast<unsigned>(adapter.vendor),
                      static_cast<unsigned>(adapter.device), static_cast<int>(twins) + 1);
        gpus.push_back({id, adapter.name, rank});
    }
    for (auto &gpu : gpus) {
        const auto &name = adapters[gpu.rank].name;
        int number = 0, alike = 0;
        for (const auto &other : gpus)
            if (adapters[other.rank].name == name) {
                ++alike;
                if (other.rank <= gpu.rank)
                    ++number;
            }
        if (alike > 1)
            gpu.name += " (" + std::to_string(number) + ")";
    }
    return gpus;
}
} // namespace detail

int chosenGpu(const std::vector<ListedGpu> &gpus, const std::string &id) {
    auto found =
        std::find_if(gpus.begin(), gpus.end(), [&](const auto &gpu) { return gpu.id == id; });
    if (found == gpus.end())
        found = std::find_if(gpus.begin(), gpus.end(), [](const auto &gpu) { return !gpu.rank; });
    return found == gpus.end() ? -1 : static_cast<int>(found - gpus.begin());
}
} // namespace dewarper
