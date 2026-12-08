#include "../src/gpu_choice.hpp"
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dewarper;
using detail::GpuAdapter;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

const GpuAdapter geforce{"NVIDIA GeForce RTX 3060", "Vulkan NVIDIA", 0x10de, 0x2504};
const GpuAdapter intel{"Intel(R) UHD Graphics 770", "Vulkan Intel", 0x8086, 0x4680};
const GpuAdapter software{"llvmpipe", "Vulkan llvmpipe", 0x10005, 0, true};

GpuAdapter through(GpuAdapter adapter, const std::string &driver) {
    adapter.driver = driver;
    return adapter;
}

void expect(const std::string &what, const std::vector<GpuAdapter> &adapters,
            const std::vector<std::string> &names, const std::vector<std::size_t> &ranks,
            bool allow_software = false) {
    const auto gpus = detail::listedGpus(adapters, allow_software);
    require(gpus.size() == names.size(), what + ": " + std::to_string(gpus.size()) + " listed");
    for (std::size_t i = 0; i < gpus.size(); ++i) {
        require(gpus[i].name == names[i], what + ": listed as " + gpus[i].name);
        require(gpus[i].rank == ranks[i], what + ": another adapter for " + gpus[i].name);
        for (std::size_t j = 0; j < i; ++j)
            require(gpus[i].id != gpus[j].id, what + ": two GPUs share an id");
    }
}
} // namespace

int main() {
    try {
        const std::string geforce_name = geforce.name, intel_name = intel.name;
        expect("no adapter", {}, {}, {});
        expect("one GPU", {geforce}, {geforce_name}, {0});
        expect("two GPUs", {geforce, intel}, {geforce_name, intel_name}, {0, 1});
        expect("Vulkan and Direct3D",
               {geforce, intel, through(intel, "D3D12"), through(geforce, "D3D12")},
               {geforce_name, intel_name}, {0, 1});
        expect("one GPU only in Direct3D",
               {geforce, through(geforce, "D3D12"), through(intel, "D3D12")},
               {geforce_name, intel_name}, {0, 2});
        expect("two alike", {geforce, intel, geforce},
               {geforce_name + " (1)", intel_name, geforce_name + " (2)"}, {0, 1, 2});
        expect("two alike in Vulkan and Direct3D",
               {geforce, geforce, through(geforce, "D3D12"), through(geforce, "D3D12")},
               {geforce_name + " (1)", geforce_name + " (2)"}, {0, 1});
        expect("two alike, one only in Direct3D",
               {geforce, through(geforce, "D3D12"), through(geforce, "D3D12")},
               {geforce_name + " (1)", geforce_name + " (2)"}, {0, 2});
        auto named_alike = geforce;
        named_alike.device = 0x2503;
        expect("two models of one name", {geforce, named_alike},
               {geforce_name + " (1)", geforce_name + " (2)"}, {0, 1});
        auto other_ids = through(intel, "D3D12");
        other_ids.vendor = 0x4d4f4351;
        expect("one GPU under two ids", {intel, other_ids}, {intel_name}, {0});
        expect("two Vulkan drivers", {geforce, through(geforce, "Vulkan NVK")}, {geforce_name},
               {0});
        expect("a software renderer", {intel, software}, {intel_name}, {0});
        expect("only a software renderer", {software}, {}, {});
        expect("a software renderer allowed", {intel, software}, {intel_name, "llvmpipe"}, {0, 1},
               true);

        const auto gpus = detail::listedGpus({geforce, intel}, false);
        require(chosenGpu(gpus, "") == 0, "no choice: not the default GPU");
        require(chosenGpu(gpus, gpus[1].id) == 1, "a choice: another GPU");
        require(chosenGpu(gpus, "1002:73df:1") == 0, "a missing choice: not the default GPU");
        require(chosenGpu({}, "") == -1, "no GPU: one chosen");
        require(chosenGpu(detail::listedGpus({intel, geforce}, false), gpus[1].id) == 0,
                "a choice does not follow its GPU");
        const auto hidden_default = detail::listedGpus({software, intel}, false);
        require(chosenGpu(hidden_default, "") == -1, "a refused default: another GPU chosen");
        require(chosenGpu(hidden_default, gpus[1].id) == 0, "a refused default: no choice");
        std::cout << "OK\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "GPU choice check: " << error.what() << "\n";
        return 1;
    }
}
