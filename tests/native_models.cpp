#include "../src/model_runtime.hpp"
#include "dewarper/pipeline.hpp"
#ifndef DEWARPER_GPU
#define DEWARPER_GPU 0
#endif
#if DEWARPER_GPU
#include "../src/gpu_device.hpp"
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#elif defined(_WIN32)
#include <windows.h>
#include <tlhelp32.h>
#else
#include <filesystem>
#endif
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace dewarper;
namespace models = dewarper::detail::models;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

int threadCount() {
#ifdef __APPLE__
    thread_act_array_t threads;
    mach_msg_type_number_t count = 0;
    if (task_threads(mach_task_self(), &threads, &count) != KERN_SUCCESS)
        return -1;
    for (mach_msg_type_number_t i = 0; i < count; ++i)
        mach_port_deallocate(mach_task_self(), threads[i]);
    vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads),
                  count * sizeof(thread_act_t));
    return static_cast<int>(count);
#elif defined(_WIN32)
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE)
        return -1;
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    int count = 0;
    for (bool more = Thread32First(snapshot, &entry); more; more = Thread32Next(snapshot, &entry))
        count += entry.th32OwnerProcessID == GetCurrentProcessId();
    CloseHandle(snapshot);
    return count;
#else
    std::error_code error;
    int count = 0;
    for (std::filesystem::directory_iterator task("/proc/self/task", error), end;
         !error && task != end; task.increment(error))
        ++count;
    return error ? -1 : count;
#endif
}

cv::Mat pattern(const std::vector<int> &shape, float low, float high, int seed) {
    cv::Mat tensor(static_cast<int>(shape.size()), shape.data(), CV_32F);
    auto *values = tensor.ptr<float>();
    for (std::size_t i = 0; i < tensor.total(); ++i) {
        const double phase = 0.000173 * static_cast<double>(i) * (seed + 1) + seed;
        values[i] = low + (high - low) * static_cast<float>(0.5 + 0.5 * std::sin(phase) *
                                                                      std::cos(0.37 * phase));
    }
    return tensor;
}
cv::Mat filled(const std::vector<int> &shape, float value) {
    cv::Mat tensor(static_cast<int>(shape.size()), shape.data(), CV_32F);
    tensor.setTo(value);
    return tensor;
}

using Inputs = std::vector<std::pair<std::string, cv::Mat>>;
struct Case {
    std::string model;
    Inputs inputs;
};

std::pair<double, double> difference(const std::vector<cv::Mat> &a, const std::vector<cv::Mat> &b,
                                     const std::string &name) {
    require(a.size() == b.size(), name + ": another number of outputs");
    double largest = 0, range = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        require(a[i].dims == b[i].dims && a[i].total() == b[i].total() &&
                    a[i].type() == b[i].type(),
                name + ": an output of another shape");
        for (int d = 0; d < a[i].dims; ++d)
            require(a[i].size[d] == b[i].size[d], name + ": an output of another shape");
        const auto *x = a[i].ptr<float>();
        const auto *y = b[i].ptr<float>();
        for (std::size_t k = 0; k < a[i].total(); ++k) {
            require(std::isfinite(x[k]) && std::isfinite(y[k]), name + ": a value not finite");
            largest = std::max(largest, std::abs(double(x[k]) - double(y[k])));
            range = std::max(range, std::abs(double(x[k])));
        }
    }
    return {largest, range};
}
bool same(const std::vector<cv::Mat> &a, const std::vector<cv::Mat> &b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].total() != b[i].total() ||
            !std::equal(a[i].ptr<float>(), a[i].ptr<float>() + a[i].total(), b[i].ptr<float>()))
            return false;
    return true;
}

std::vector<cv::Mat> run(const Case &c) {
    const auto &loaded = models::network(c.model);
    require(loaded.network != nullptr, c.model + ": " + loaded.error);
    return loaded.network->run(c.inputs);
}
} // namespace

int main() {
    try {
        setGpuAnalysis(true);
        const auto &probe = models::network("docaligner-lcnet100");
        if (!probe.network) {
            std::cout << "No models here (" << probe.error << "): skipped.\n";
            return 77;
        }
        for (const char *name :
             {"ppocrv5-mobile-det", "efficienttam-ti-encoder", "efficienttam-ti-decoder"})
            require(models::network(name).network != nullptr,
                    std::string(name) + ": " + models::network(name).error);
        setGpuAnalysis(false);
        const int threads_before = threadCount();
        std::vector<Case> cases{
            {"docaligner-lcnet100", {{"img", pattern({1, 3, 256, 256}, 0, 1, 1)}}},
            {"ppocrv5-mobile-det", {{"x", pattern({1, 3, 320, 256}, -2, 2, 2)}}},
            {"efficienttam-ti-encoder", {{"image", pattern({1, 3, 1024, 1024}, -2, 2, 3)}}},
        };
        std::vector<std::vector<cv::Mat>> cpu;
        for (const auto &c : cases) {
            cpu.push_back(run(c));
            std::cout << "  " << c.model << " on the CPU: " << cpu.back().size() << " outputs\n";
        }
        const auto &encoded = cpu.back();
        require(encoded.size() == 3, "efficienttam-ti-encoder: not three outputs");
        cv::Mat box = filled({1, 2, 2}, 0);
        box.ptr<float>()[0] = 200, box.ptr<float>()[1] = 150;
        box.ptr<float>()[2] = 820, box.ptr<float>()[3] = 900;
        cv::Mat labels = filled({1, 2}, 2);
        labels.ptr<float>()[1] = 3;
        cases.push_back({"efficienttam-ti-decoder",
                         {{"image_embed", encoded[2]},
                          {"high_res_feats_0", encoded[0]},
                          {"high_res_feats_1", encoded[1]},
                          {"point_coords", box},
                          {"point_labels", labels},
                          {"mask_input", filled({1, 1, 256, 256}, 0)},
                          {"has_mask_input", filled({1}, 0)}}});
        cpu.push_back(run(cases.back()));
        std::cout << "  efficienttam-ti-decoder on the CPU: " << cpu.back().size() << " outputs\n";
        for (std::size_t i = 0; i < cases.size(); ++i)
            require(same(run(cases[i]), cpu[i]), cases[i].model + ": the CPU's runs differ");
        const int threads_after = threadCount();
        std::cout << "  threads: " << threads_before << " before the CPU's runs, " << threads_after
                  << " after\n";
        require(threads_after <= threads_before, "ONNX Runtime started threads of its own");

        setGpuAnalysis(true);
        const auto status = gpuStatus();
        if (!status.available) {
            std::cout << "No GPU here (" << status.description.english()
                      << "): the GPU's runs skipped.\n";
            return 0;
        }
        std::cout << "GPU: " << status.description.english() << "\n";
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const auto gpu = run(cases[i]);
            const auto [largest, range] = difference(cpu[i], gpu, cases[i].model);
            const double tolerance = 1e-3 * std::max(1.0, range);
            std::cout << "  " << cases[i].model << " on the GPU: largest difference " << largest
                      << " (outputs up to " << range << ")"
                      << (largest == 0 ? ": the same as the CPU's (the CPU ran it?)" : "") << "\n";
            require(largest <= tolerance,
                    cases[i].model + ": the GPU's outputs differ by " + std::to_string(largest));
#ifdef __APPLE__
            require(largest != 0, cases[i].model + ": the CPU ran it, not Metal");
#endif
        }

#if DEWARPER_GPU
        detail::withGpuDevice(
            [](const detail::GpuDevice &device) { wgpuDeviceDestroy(device.device); });
        for (std::size_t i = 0; i < cases.size(); ++i)
            require(same(run(cases[i]), cpu[i]),
                    cases[i].model + ": after the GPU's loss, not the CPU's outputs");
        std::cout << "  the device lost: every run the CPU's\n";
#endif
        std::cout << "OK\n";
        stopGpu();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "models check: " << error.what() << "\n";
        stopGpu();
        return 1;
    }
}
