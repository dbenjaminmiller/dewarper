#include "model_runtime.hpp"
#include "model_data.hpp"
#include "dewarper/pipeline.hpp"
#ifndef DEWARPER_GPU
#define DEWARPER_GPU 0
#endif
#if DEWARPER_GPU
#include "gpu_device.hpp"
#endif
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_session_options_config_keys.h>
#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <climits>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef DEWARPER_MODELS_DIR
#define DEWARPER_MODELS_DIR ""
#endif

namespace dewarper::detail::models {
namespace {
std::optional<std::filesystem::path> environmentFolder() {
#ifdef _WIN32
    if (const wchar_t *named = _wgetenv(L"DEWARPER_MODELS"))
        return std::filesystem::path(named);
#else
    if (const char *named = std::getenv("DEWARPER_MODELS"))
        return std::filesystem::u8path(named);
#endif
    return std::nullopt;
}

std::filesystem::path bundleFolder() {
#ifdef __APPLE__
    CFBundleRef bundle = CFBundleGetMainBundle();
    if (!bundle || !CFBundleGetIdentifier(bundle))
        return {};
    CFURLRef resources = CFBundleCopyResourcesDirectoryURL(bundle);
    if (!resources)
        return {};
    char path[PATH_MAX];
    const bool found = CFURLGetFileSystemRepresentation(resources, true,
                                                        reinterpret_cast<UInt8 *>(path), PATH_MAX);
    CFRelease(resources);
    if (!found)
        return {};
    auto folder = std::filesystem::u8path(path) / "models";
    std::error_code error;
    return std::filesystem::is_directory(folder, error) ? folder : std::filesystem::path();
#else
    return {};
#endif
}

std::filesystem::path installedFolder() {
#if defined(__linux__)
    std::error_code error;
    const auto program = std::filesystem::read_symlink("/proc/self/exe", error);
    if (error)
        return {};
    auto folder = program.parent_path().parent_path() / "share/dewarper/models";
    return std::filesystem::is_directory(folder, error) ? folder : std::filesystem::path();
#elif defined(_WIN32)
    std::wstring program(32768, L'\0');
    program.resize(GetModuleFileNameW(nullptr, program.data(), static_cast<DWORD>(program.size())));
    if (program.empty())
        return {};
    auto folder = std::filesystem::path(program).parent_path() / L"models";
    std::error_code error;
    return std::filesystem::is_directory(folder, error) ? folder : std::filesystem::path();
#else
    return {};
#endif
}
} // namespace

std::filesystem::path folder() {
    if (auto named = environmentFolder())
        return *named;
    if (auto bundled = bundleFolder(); !bundled.empty())
        return bundled;
    if (auto installed = installedFolder(); !installed.empty())
        return installed;
    return std::filesystem::u8path(DEWARPER_MODELS_DIR);
}

namespace {
void quiet(void *, OrtLoggingLevel, const char *, const char *, const char *, const char *) {}

Ort::Env &environment() {
    static auto *const env = [] {
        auto *made = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "dewarper", quiet, nullptr);
        made->DisableTelemetryEvents();
        return made;
    }();
    return *env;
}

struct Source {
    ModelData embedded;
    std::filesystem::path file;
};

Ort::SessionOptions sessionOptions() {
    environment();
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.AddConfigEntry(kOrtSessionOptionsConfigAllowIntraOpSpinning, "0");
    options.AddConfigEntry(kOrtSessionOptionsConfigAllowInterOpSpinning, "0");
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return options;
}

Ort::Session open(const Source &source, const Ort::SessionOptions &options) {
    if (source.embedded.data)
        return Ort::Session(environment(), source.embedded.data, source.embedded.size, options);
    return Ort::Session(environment(), source.file.c_str(), options);
}

std::vector<std::int64_t> shapeFor(const cv::Mat &tensor, std::int64_t rank) {
    std::vector<std::int64_t> shape;
    for (int i = 0; i < tensor.dims; ++i)
        shape.push_back(tensor.size[i]);
    if (rank < 0)
        return shape;
    while (static_cast<std::int64_t>(shape.size()) > rank && shape.front() == 1)
        shape.erase(shape.begin());
    while (static_cast<std::int64_t>(shape.size()) > rank && shape.back() == 1)
        shape.pop_back();
    while (static_cast<std::int64_t>(shape.size()) < rank)
        shape.insert(shape.begin(), 1);
    return shape;
}

struct Signature {
    std::map<std::string, std::int64_t> input_ranks;
    std::vector<std::string> outputs;
};
Signature signatureOf(Ort::Session &session) {
    Signature signature;
    Ort::AllocatorWithDefaultOptions allocator;
    for (std::size_t i = 0; i < session.GetInputCount(); ++i) {
        const auto name = session.GetInputNameAllocated(i, allocator);
        const auto info = session.GetInputTypeInfo(i);
        std::int64_t rank = -1;
        if (info.GetONNXType() == ONNX_TYPE_TENSOR)
            rank = static_cast<std::int64_t>(info.GetTensorTypeAndShapeInfo().GetDimensionsCount());
        signature.input_ranks[name.get()] = rank;
    }
    for (std::size_t i = 0; i < session.GetOutputCount(); ++i)
        signature.outputs.emplace_back(session.GetOutputNameAllocated(i, allocator).get());
    return signature;
}

std::vector<cv::Mat> runSession(Ort::Session &session, const Signature &signature,
                                const std::vector<std::pair<std::string, cv::Mat>> &inputs,
                                const std::vector<std::string> &outputs) {
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<cv::Mat> held;
    std::vector<Ort::Value> values;
    std::vector<const char *> input_names;
    for (const auto &[name, tensor] : inputs) {
        if (tensor.channels() != 1)
            throw std::runtime_error("the input " + name + " has more than one channel");
        cv::Mat data = tensor;
        if (data.depth() != CV_32F)
            data.convertTo(data, CV_32F);
        if (!data.isContinuous())
            data = data.clone();
        const auto rank = signature.input_ranks.find(name);
        if (rank == signature.input_ranks.end())
            throw std::runtime_error("the network has no input " + name);
        const auto shape = shapeFor(data, rank->second);
        held.push_back(data);
        values.push_back(Ort::Value::CreateTensor<float>(memory, data.ptr<float>(), data.total(),
                                                         shape.data(), shape.size()));
        input_names.push_back(name.c_str());
    }
    const auto &wanted = outputs.empty() ? signature.outputs : outputs;
    std::vector<const char *> output_names;
    for (const auto &name : wanted)
        output_names.push_back(name.c_str());
    auto produced = session.Run(Ort::RunOptions{nullptr}, input_names.data(), values.data(),
                                values.size(), output_names.data(), output_names.size());
    std::vector<cv::Mat> result;
    for (std::size_t i = 0; i < produced.size(); ++i) {
        const auto info = produced[i].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("the output " + wanted[i] + " is not of 32-bit floats");
        std::vector<int> sizes;
        for (const auto extent : info.GetShape())
            sizes.push_back(static_cast<int>(extent));
        if (sizes.empty())
            sizes.push_back(1);
        cv::Mat output(static_cast<int>(sizes.size()), sizes.data(), CV_32F);
        const auto count = info.GetElementCount();
        if (count != output.total())
            throw std::runtime_error("the output " + wanted[i] + " is not a dense tensor");
        std::copy_n(produced[i].GetTensorData<float>(), count, output.ptr<float>());
        result.push_back(std::move(output));
    }
    return result;
}

#if DEWARPER_GPU
bool agree(const std::vector<cv::Mat> &gpu, const std::vector<cv::Mat> &cpu) {
    if (gpu.size() != cpu.size())
        return false;
    for (std::size_t i = 0; i < gpu.size(); ++i) {
        const cv::Mat &found = gpu[i], &expected = cpu[i];
        if (found.type() != CV_32F || expected.type() != CV_32F ||
            found.total() != expected.total() || !found.isContinuous() || !expected.isContinuous())
            return false;
        const float *x = found.ptr<float>(), *y = expected.ptr<float>();
        double low = std::numeric_limits<double>::infinity(), high = -low;
        for (std::size_t j = 0; j < expected.total(); ++j) {
            low = std::min(low, double(y[j]));
            high = std::max(high, double(y[j]));
        }
        const double tolerance = 1e-3 * std::max(1.0, high - low);
        for (std::size_t j = 0; j < found.total(); ++j)
            if (!(std::abs(double(x[j]) - double(y[j])) <= tolerance))
                return false;
    }
    return true;
}
#endif

class OrtNetwork final : public Network {
  public:
    OrtNetwork(const std::string &name, Source source)
        : name_("model " + name), source_(std::move(source)) {}

    bool prepare(std::string &failure) {
#if DEWARPER_GPU
        if (gpuAnalysis() && openOnGpu())
            return true;
#endif
        try {
            cpu();
            return true;
        } catch (const std::exception &error) {
            failure = error.what();
            return false;
        }
    }

    void openSessions() override {
        try {
            (void)cpu();
        } catch (const std::exception &) {
        }
    }

    std::vector<cv::Mat> run(const std::vector<std::pair<std::string, cv::Mat>> &inputs,
                             const std::vector<std::string> &outputs) override {
#if DEWARPER_GPU
        const auto gpu = currentGpu();
        auto &on_gpu = onGpu(gpu);
        if (gpuAnalysis() && !on_gpu.failed)
            if (auto result = runOnGpu(gpu, inputs, outputs)) {
                if (on_gpu.checked)
                    return std::move(*result);
                auto expected = runOnCpu(inputs, outputs);
                if (!agree(*result, expected)) {
                    on_gpu.failed = true;
                    return expected;
                }
                on_gpu.checked = true;
                return std::move(*result);
            }
#endif
        return runOnCpu(inputs, outputs);
    }

  private:
    std::vector<cv::Mat> runOnCpu(const std::vector<std::pair<std::string, cv::Mat>> &inputs,
                                  const std::vector<std::string> &outputs) {
        try {
            auto &session = cpu();
            return runSession(session.session, session.signature, inputs, outputs);
        } catch (const Ort::Exception &error) {
            throw std::runtime_error(error.what());
        }
    }

    struct Session {
        Ort::Session session;
        Signature signature;
    };

    Session &cpu() {
        std::lock_guard<std::mutex> lock(cpu_mutex_);
        if (!cpu_) {
            auto session = open(source_, sessionOptions());
            auto signature = signatureOf(session);
            cpu_.emplace(Session{std::move(session), std::move(signature)});
        }
        return *cpu_;
    }

#if DEWARPER_GPU
    struct OnGpu {
        std::optional<Session> session;
        std::atomic<bool> failed{false}, checked{false};
    };
    OnGpu &onGpu(const std::shared_ptr<Gpu> &gpu) { return gpuState<OnGpu>(*gpu, name_); }

    Session &gpuSession(const GpuDevice &device) {
        auto &opened = onGpu(device.gpu).session;
        if (!opened) {
            auto options = sessionOptions();
            const std::unordered_map<std::string, std::string> provider{
                {"deviceId", std::to_string(device.number)},
                {"webgpuInstance",
                 std::to_string(reinterpret_cast<std::uintptr_t>(device.instance))},
                {"webgpuDevice", std::to_string(reinterpret_cast<std::uintptr_t>(device.device))},
            };
            options.AppendExecutionProvider("WebGPU", provider);
            auto session = open(source_, options);
            auto signature = signatureOf(session);
            opened.emplace(Session{std::move(session), std::move(signature)});
            device.check();
        }
        return *opened;
    }
    bool openOnGpu() {
        const auto gpu = currentGpu();
        bool opened = false;
        withGpuDevice(gpu, [&](const GpuDevice &device) {
            try {
                gpuSession(device);
                opened = true;
            } catch (const std::exception &) {
            }
        });
        if (!opened)
            onGpu(gpu).failed = true;
        return opened;
    }
    std::optional<std::vector<cv::Mat>>
    runOnGpu(const std::shared_ptr<Gpu> &gpu,
             const std::vector<std::pair<std::string, cv::Mat>> &inputs,
             const std::vector<std::string> &outputs) {
        std::optional<std::vector<cv::Mat>> result;
        withGpuDevice(gpu, [&](const GpuDevice &device) {
            try {
                auto &session = gpuSession(device);
                result = runSession(session.session, session.signature, inputs, outputs);
                device.check();
            } catch (const std::exception &) {
                result.reset();
            }
        });
        if (!result)
            onGpu(gpu).failed = true;
        return result;
    }
#endif

    const std::string name_;
    const Source source_;
    std::mutex cpu_mutex_;
    std::optional<Session> cpu_;
};

LoadedNetwork load(const std::string &name) {
    LoadedNetwork loaded;
    const auto file = name + ".onnx";
    Source source;
    if (auto named = environmentFolder()) {
        if (named->empty()) {
            loaded.error = "no models (DEWARPER_MODELS is empty)";
            loaded.wanted = false;
            return loaded;
        }
        source.file = *named / std::filesystem::u8path(file);
    } else {
        source.embedded = embeddedModel(name);
        if (!source.embedded.data) {
            const auto where = folder();
            if (where.empty()) {
                loaded.error = "the program carries no model " + name;
                return loaded;
            }
            source.file = where / std::filesystem::u8path(file);
        }
    }
    std::error_code missing;
    if (!source.embedded.data && !std::filesystem::is_regular_file(source.file, missing)) {
        loaded.error = "no model " + source.file.u8string();
        return loaded;
    }
    auto network = std::make_shared<OrtNetwork>(name, std::move(source));
    if (!network->prepare(loaded.error))
        return loaded;
    loaded.network = std::move(network);
    return loaded;
}
} // namespace

const LoadedNetwork &network(const std::string &name) {
    static auto *const mutex = new std::mutex;
    static auto *const networks = new std::map<std::string, LoadedNetwork>;
    std::lock_guard<std::mutex> lock(*mutex);
    auto found = networks->find(name);
    if (found == networks->end())
        found = networks->emplace(name, load(name)).first;
    return found->second;
}
} // namespace dewarper::detail::models
