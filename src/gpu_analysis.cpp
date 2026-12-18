#include "gpu_analysis.hpp"
#include "dewarper/pipeline.hpp"
#include "gpu_device.hpp"
#include "gpu_mapping.hpp"
#include "gpu_resources.hpp"
#include "cache_memory.hpp"
#include "initialization_job.hpp"
#include "parallel_morphology.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace dewarper {
namespace {
std::atomic<bool> gpu_analysis{false};
}

namespace detail {
#if DEWARPER_GPU
const char *gpuAnalysisShaderSource();
#endif

namespace {
std::vector<std::uint32_t> fixedPointKernel(int size, double sigma, bool down) {
    static auto *const mutex = new std::mutex;
    static auto *const kernels =
        new std::map<std::tuple<int, double, bool>, std::vector<std::uint32_t>>;
    const auto key = std::make_tuple(size, sigma, down);
    {
        std::lock_guard<std::mutex> lock(*mutex);
        if (const auto found = kernels->find(key); found != kernels->end())
            return found->second;
    }
    const int length = 3 * size, centre = length / 2, anchor = size / 2;
    cv::Mat line = cv::Mat::zeros(down ? length : 1, down ? 1 : length, CV_8U), blurred;
    line.at<std::uint8_t>(centre) = 255;
    cv::GaussianBlur(line, blurred, down ? cv::Size(1, size) : cv::Size(size, 1), sigma, sigma,
                     cv::BORDER_REFLECT_101);
    std::vector<std::uint32_t> kernel(static_cast<std::size_t>(size));
    std::uint32_t sum = 0;
    for (int k = 0; k < size; ++k) {
        kernel[k] = blurred.at<std::uint8_t>(centre + anchor - k);
        sum += kernel[k];
    }
    if (sum != 256 || *std::max_element(kernel.begin(), kernel.end()) >= 128)
        kernel.clear();
    std::lock_guard<std::mutex> lock(*mutex);
    if (kernels->size() > 256)
        kernels->clear();
    return (*kernels)[key] = kernel;
}

int gpuBorder(int border) {
    border &= ~cv::BORDER_ISOLATED;
    return border == cv::BORDER_CONSTANT || border == cv::BORDER_REPLICATE ||
                   border == cv::BORDER_REFLECT || border == cv::BORDER_REFLECT_101
               ? border
               : -1;
}

bool fixedPointBlur(const cv::Mat &src, cv::Size ksize, double sigma_x, double sigma_y, int border,
                    std::vector<std::uint32_t> &across, std::vector<std::uint32_t> &down) {
    if (src.type() != CV_8UC1 || src.rows < 2 || src.cols < 2 || gpuBorder(border) < 0 ||
        (src.isSubmatrix() && !(border & cv::BORDER_ISOLATED)))
        return false;
#if CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 11)
    if (cv::getDefaultAlgorithmHint() == cv::ALGO_HINT_APPROX)
        return false;
#endif
    if (sigma_y <= 0)
        sigma_y = sigma_x;
    if (!(sigma_x > 0) || !(sigma_y > 0) || !std::isfinite(sigma_x) || !std::isfinite(sigma_y))
        return false;
    if (ksize.width <= 0)
        ksize.width = cvRound(sigma_x * 3 * 2 + 1) | 1;
    if (ksize.height <= 0)
        ksize.height = cvRound(sigma_y * 3 * 2 + 1) | 1;
    if (ksize.width % 2 == 0 || ksize.height % 2 == 0 || ksize.width > 1793 ||
        ksize.height > 1793 || ksize.width >= src.cols || ksize.height >= src.rows)
        return false;
    across = fixedPointKernel(ksize.width, sigma_x, false);
    if (ksize.height == ksize.width && std::abs(sigma_x - sigma_y) < DBL_EPSILON)
        down = across;
    else
        down = fixedPointKernel(ksize.height, sigma_y, true);
    return !across.empty() && !down.empty();
}

#if DEWARPER_GPU
struct Runs {
    std::vector<std::uint32_t> words;
    int count = 0, longest = 0, taps = 0;
};
Runs structuringRuns(const cv::Mat &kernel) {
    Runs runs;
    const cv::Point anchor(kernel.cols / 2, kernel.rows / 2);
    for (int y = 0; y < kernel.rows; ++y) {
        const auto *row = kernel.ptr<std::uint8_t>(y);
        for (int x = 0; x < kernel.cols;) {
            if (!row[x]) {
                ++x;
                continue;
            }
            const int first = x;
            while (x < kernel.cols && row[x])
                ++x;
            runs.words.push_back(static_cast<std::uint32_t>(y - anchor.y));
            runs.words.push_back(static_cast<std::uint32_t>(first - anchor.x));
            runs.words.push_back(static_cast<std::uint32_t>(x - 1 - anchor.x));
            ++runs.count;
            runs.longest = std::max(runs.longest, x - first);
            runs.taps += x - first;
        }
    }
    return runs;
}
int levelsFor(int length) {
    int levels = 0;
    while ((2 << levels) <= length)
        ++levels;
    return levels;
}
bool gpuMorphology(const cv::Mat &src, int op, const cv::Mat &kernel) {
    return src.type() == CV_8UC1 && !src.empty() && !src.isSubmatrix() &&
           kernel.type() == CV_8UC1 && kernel.total() >= 2 &&
           (op == cv::MORPH_ERODE || op == cv::MORPH_DILATE || op == cv::MORPH_OPEN ||
            op == cv::MORPH_CLOSE);
}

bool blurGains(cv::Size size, std::size_t taps) {
    const double pixels = static_cast<double>(size.width) * size.height;
    return pixels >= 1e6 && pixels * static_cast<double>(taps) >= 4e8;
}
bool morphologyGains(cv::Size size, const cv::Mat &kernel, const Runs &runs, int steps) {
    const double pixels = static_cast<double>(size.width) * size.height;
    const bool rectangle = runs.taps == kernel.rows * kernel.cols;
    const double cpu =
        steps * pixels * (rectangle ? 1.3e-11 * (kernel.rows + kernel.cols) : 2e-12 * runs.taps);
    const double gpu =
        2.5e-3 + steps * pixels *
                     (rectangle ? 2.5e-11 * (levelsFor(kernel.cols) + levelsFor(kernel.rows) + 2)
                                : 2.2e-11 * runs.count);
    return pixels >= 4e6 && cpu >= 5e-3 && cpu >= 1.5 * gpu;
}

struct Params {
    std::uint32_t width = 0, height = 0, words = 0, border = 0;
    std::uint32_t ksize_x = 0, anchor_x = 0, ksize_y = 0, anchor_y = 0;
    std::uint32_t off_x = 0, off_y = 0, op = 0, level = 0;
    std::uint32_t runs = 0, off_runs = 0, in_step = 0, pad0 = 0;
};
static_assert(sizeof(Params) == 64, "Params must match gpu_analysis.wgsl");

enum Kernel {
    kBlurRows,
    kBlurColumns,
    kMorphLevel,
    kMorphLevelDown,
    kMorphApply,
    kMorphApplyDown,
    kFloatRows,
    kFloatColumns,
    kKernelCount
};
constexpr const char *kEntryPoints[kKernelCount] = {
    "blur_rows",   "blur_columns",     "morph_level", "morph_level_down",
    "morph_apply", "morph_apply_down", "float_rows",  "float_columns"};

WGPUStringView view(const char *text) { return {text, std::strlen(text)}; }

struct Kernels {
    GpuOwned<WGPUBindGroupLayout> layout;
    std::array<GpuOwned<WGPUComputePipeline>, kKernelCount> pipelines;
};

struct Pool {
    struct Kept {
        GpuOwned<WGPUBuffer> buffer;
        std::uint64_t size;
        WGPUBufferUsage usage;
        std::uint64_t used;
    };
    std::vector<Kept> free;
    std::shared_ptr<CacheResidency> residency;
    void account() {
        std::size_t retained = 0;
        for (const auto &buffer : free)
            retained += buffer.size;
        residency->setBytes(retained);
    }
    std::uint64_t bytes = 0, clock = 0;
    static constexpr std::uint64_t kLimit = std::uint64_t{256} << 20;
};

struct Readiness {
    enum class State { Unchecked, Checking, Ready, Failed };
    std::mutex mutex;
    std::condition_variable changed;
    State state = State::Unchecked;
    Message reason;
};

struct Analysis {
    explicit Analysis(const std::weak_ptr<Gpu> &gpu) {
        pool.residency = CacheResidency::track([this, gpu] {
            return tryCleanupGpuDevice(gpu, [this](const GpuDevice &) {
                for (const auto &buffer : pool.free)
                    pool.bytes -= buffer.size;
                pool.free.clear();
                pool.account();
            });
        });
    }
    Readiness readiness;
    Kernels kernels;
    Pool pool;
};
Analysis &analysis(const std::shared_ptr<Gpu> &gpu) {
    return gpuState<Analysis>(*gpu, "analysis", std::weak_ptr<Gpu>(gpu));
}

class Work {
  public:
    explicit Work(const GpuDevice &device) : d_(device), analysis_(analysis(device.gpu)) {}
    ~Work() {
        auto &kept = analysis_.pool;
        try {
            kept.free.reserve(kept.free.size() + taken_.size());
            for (auto &taken : taken_) {
                taken.used = ++kept.clock;
                kept.free.push_back(std::move(taken));
            }
        } catch (...) {
            for (const auto &taken : taken_)
                if (taken.buffer)
                    kept.bytes -= taken.size;
        }
        while (kept.bytes > Pool::kLimit && !kept.free.empty()) {
            const auto oldest =
                std::min_element(kept.free.begin(), kept.free.end(),
                                 [](const auto &a, const auto &b) { return a.used < b.used; });
            kept.bytes -= oldest->size;
            kept.free.erase(oldest);
        }
        kept.account();
    }
    Work(const Work &) = delete;
    Work &operator=(const Work &) = delete;

    WGPUBuffer buffer(std::uint64_t bytes, WGPUBufferUsage usage) {
        bytes = (std::max<std::uint64_t>(bytes, 16) + 3) / 4 * 4;
        auto &kept = analysis_.pool;
        auto best = kept.free.end();
        for (auto it = kept.free.begin(); it != kept.free.end(); ++it)
            if (it->usage == usage && it->size >= bytes && it->size <= 2 * bytes + 65536 &&
                (best == kept.free.end() || it->size < best->size))
                best = it;
        if (best != kept.free.end()) {
            taken_.push_back(std::move(*best));
            kept.free.erase(best);
            kept.account();
            kept.residency->touch();
            return taken_.back().buffer;
        }
        const std::uint64_t largest = std::min(d_.max_buffer, d_.max_binding);
        if (bytes > largest)
            throw GpuUnavailable(pluralMessage("the GPU cannot hold %zu bytes in one buffer",
                                               "the GPU cannot hold %zu bytes in one buffer", bytes,
                                               bytes),
                                 false);
        WGPUBufferDescriptor descriptor{};
        descriptor.size = std::min(largest, (bytes + 65535) / 65536 * 65536);
        descriptor.usage = usage;
        WGPUBuffer made = d_.api.DeviceCreateBuffer(d_.device, &descriptor);
        if (!made)
            throw GpuUnavailable(pluralMessage("the GPU could not hold %zu bytes",
                                               "the GPU could not hold %zu bytes", descriptor.size,
                                               descriptor.size),
                                 false);
        auto owner = ownGpuBuffer(d_.api, made);
        d_.check();
        taken_.push_back({std::move(owner), descriptor.size, usage, 0});
        kept.bytes += descriptor.size;
        return made;
    }
    void write(WGPUBuffer buffer, const void *data, std::size_t bytes) {
        const std::size_t whole = bytes / 4 * 4;
        if (whole)
            d_.api.QueueWriteBuffer(d_.queue, buffer, 0, data, whole);
        if (whole < bytes) {
            std::uint32_t last = 0;
            std::memcpy(&last, static_cast<const unsigned char *>(data) + whole, bytes - whole);
            d_.api.QueueWriteBuffer(d_.queue, buffer, whole, &last, 4);
        }
    }
    WGPUBuffer table(const std::vector<std::uint32_t> &words) {
        WGPUBuffer made =
            buffer(words.size() * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
        write(made, words.data(), words.size() * 4);
        return made;
    }
    WGPUBuffer image(const cv::Mat &image, std::uint32_t &step) {
        WGPUBuffer made = buffer(image.total(), kImageUsage);
        step = static_cast<std::uint32_t>(image.cols);
        if (image.isContinuous()) {
            write(made, image.data, image.total());
        } else {
            std::vector<unsigned char> packed(image.total());
            for (int y = 0; y < image.rows; ++y)
                std::memcpy(packed.data() + std::size_t{step} * y, image.ptr(y), image.cols);
            write(made, packed.data(), packed.size());
        }
        return made;
    }
    WGPUBuffer image(cv::Size size) {
        return buffer(imageRow(size.width) * size.height, kImageUsage);
    }
    static std::size_t imageRow(int columns) {
        return (static_cast<std::size_t>(columns) + 3) / 4 * 4;
    }

    void run(Kernel kernel, const Params &params, WGPUBuffer table, WGPUBuffer src, WGPUBuffer work,
             WGPUBuffer dst, std::array<std::uint32_t, 2> groups) {
        if (groups[0] > d_.max_groups || groups[1] > d_.max_groups)
            throw GpuUnavailable(Message("the image is too large for the GPU"), false);
        passes_.push_back({kernel, params, {table, src, work, dst}, groups});
    }
    void read(WGPUBuffer result, std::uint64_t bytes,
              const std::function<void(const unsigned char *)> &take) {
        const auto &api = d_.api;
        constexpr std::uint64_t slot = 256;
        std::vector<unsigned char> slots(slot * passes_.size());
        for (std::size_t i = 0; i < passes_.size(); ++i)
            std::memcpy(slots.data() + slot * i, &passes_[i].params, sizeof(Params));
        WGPUBuffer uniforms =
            buffer(slots.size(), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
        write(uniforms, slots.data(), slots.size());
        bytes = (bytes + 3) / 4 * 4;
        WGPUBuffer readable = buffer(bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
        GpuCommands commands(api, d_.device, d_.queue);
        const auto pass = commands.pass();
        for (std::size_t i = 0; i < passes_.size(); ++i) {
            const auto &queued = passes_[i];
            std::array<WGPUBindGroupEntry, 5> entries{};
            for (std::uint32_t b = 0; b < entries.size(); ++b) {
                entries[b].binding = b;
                entries[b].buffer = b == 0 ? uniforms : queued.buffers[b - 1];
                entries[b].offset = b == 0 ? slot * i : 0;
                entries[b].size = b == 0 ? sizeof(Params) : WGPU_WHOLE_SIZE;
            }
            WGPUBindGroupDescriptor descriptor{};
            descriptor.layout = analysis_.kernels.layout;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            WGPUBindGroup group = api.DeviceCreateBindGroup(d_.device, &descriptor);
            groups_.push_back(ownGpu(group, api.BindGroupRelease));
            api.ComputePassEncoderSetPipeline(pass, analysis_.kernels.pipelines[queued.kernel]);
            api.ComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
            api.ComputePassEncoderDispatchWorkgroups(pass, queued.groups[0], queued.groups[1], 1);
        }
        commands.copy(result, 0, readable, 0, bytes);
        commands.submit(d_.check);
        passes_.clear();
        GpuReadMapping mapping(api, d_.instance, d_.device, readable, d_.lost);
        const auto *data = mapping.read(bytes);
        d_.check();
        take(data);
    }
    void read(WGPUBuffer result, cv::Size size, cv::Mat &out) {
        const std::size_t row = imageRow(size.width);
        read(result, row * size.height, [&](const unsigned char *data) {
            out.create(size, CV_8UC1);
            for (int y = 0; y < size.height; ++y)
                std::memcpy(out.ptr(y), data + row * y, size.width);
        });
    }

  private:
    static constexpr WGPUBufferUsage kImageUsage =
        WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
    struct Pass {
        Kernel kernel;
        Params params;
        std::array<WGPUBuffer, 4> buffers;
        std::array<std::uint32_t, 2> groups;
    };
    const GpuDevice &d_;
    Analysis &analysis_;
    std::vector<Pool::Kept> taken_;
    std::vector<GpuOwned<WGPUBindGroup>> groups_;
    std::vector<Pass> passes_;
};

Message compile(const GpuDevice &d) {
    auto &k = analysis(d.gpu).kernels;
    const auto &api = d.api;
    std::array<WGPUBindGroupLayoutEntry, 5> entries{};
    for (std::uint32_t i = 0; i < entries.size(); ++i) {
        entries[i].binding = i;
        entries[i].visibility = WGPUShaderStage_Compute;
        entries[i].buffer.type = i == 0   ? WGPUBufferBindingType_Uniform
                                 : i >= 3 ? WGPUBufferBindingType_Storage
                                          : WGPUBufferBindingType_ReadOnlyStorage;
    }
    entries[0].buffer.minBindingSize = sizeof(Params);
    WGPUBindGroupLayoutDescriptor group_descriptor{};
    group_descriptor.entryCount = entries.size();
    group_descriptor.entries = entries.data();
    k.layout = {api.DeviceCreateBindGroupLayout(d.device, &group_descriptor),
                api.BindGroupLayoutRelease};
    const WGPUBindGroupLayout group = k.layout;
    WGPUPipelineLayoutDescriptor layout_descriptor{};
    layout_descriptor.bindGroupLayoutCount = 1;
    layout_descriptor.bindGroupLayouts = &group;
    WGPUPipelineLayout layout = api.DeviceCreatePipelineLayout(d.device, &layout_descriptor);
    WGPUShaderSourceWGSL wgsl{};
    wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    wgsl.code = view(gpuAnalysisShaderSource());
    WGPUShaderModuleDescriptor module_descriptor{};
    module_descriptor.nextInChain = &wgsl.chain;
    WGPUShaderModule module = api.DeviceCreateShaderModule(d.device, &module_descriptor);
    bool made = group && layout && module;
    for (int i = 0; made && i < kKernelCount; ++i) {
        WGPUComputePipelineDescriptor descriptor{};
        descriptor.layout = layout;
        descriptor.compute.module = module;
        descriptor.compute.entryPoint = view(kEntryPoints[i]);
        k.pipelines[i] = {api.DeviceCreateComputePipeline(d.device, &descriptor),
                          api.ComputePipelineRelease};
        made = k.pipelines[i].get() != nullptr;
    }
    if (module)
        api.ShaderModuleRelease(module);
    if (layout)
        api.PipelineLayoutRelease(layout);
    try {
        d.check();
    } catch (const GpuUnavailable &problem) {
        return Message("the GPU could not compile the analysis's kernels: %s", problem.message());
    }
    return made ? Message() : Message("the GPU could not compile the analysis's kernels");
}

void blurOnGpu(const GpuDevice &d, const cv::Mat &src, cv::Mat &dst,
               const std::vector<std::uint32_t> &across, const std::vector<std::uint32_t> &down,
               int border) {
    Work work(d);
    Params p;
    p.width = static_cast<std::uint32_t>(src.cols);
    p.height = static_cast<std::uint32_t>(src.rows);
    p.words = static_cast<std::uint32_t>(Work::imageRow(src.cols) / 4);
    p.border = static_cast<std::uint32_t>(gpuBorder(border));
    p.ksize_x = static_cast<std::uint32_t>(across.size());
    p.anchor_x = p.ksize_x / 2;
    p.ksize_y = static_cast<std::uint32_t>(down.size());
    p.anchor_y = p.ksize_y / 2;
    p.off_x = 0;
    p.off_y = p.ksize_x;
    std::vector<std::uint32_t> taps = across;
    taps.insert(taps.end(), down.begin(), down.end());
    WGPUBuffer table = work.table(taps), in = work.image(src, p.in_step),
               sums =
                   work.buffer(std::uint64_t{p.words} * 4 * p.height * 4, WGPUBufferUsage_Storage),
               out = work.image(src.size());
    work.run(kBlurRows, p, table, in, sums, out, {(p.width + 255) / 256, p.height});
    work.run(kBlurColumns, p, table, in, sums, out, {(p.words + 63) / 64, p.height});
    work.read(out, src.size(), dst);
}

void floatBlurOnGpu(const GpuDevice &d, const cv::Mat &src, cv::Mat &dst, int size, double sigma) {
    const auto taps = cv::getGaussianKernel(size, sigma, CV_32F);
    const std::size_t bytes = src.total() * src.elemSize();
    Work work(d);
    Params p;
    p.width = static_cast<std::uint32_t>(src.cols);
    p.height = static_cast<std::uint32_t>(src.rows);
    p.border = cv::BORDER_REFLECT_101;
    p.ksize_x = static_cast<std::uint32_t>(size);
    p.anchor_x = p.ksize_x / 2;
    p.in_step = static_cast<std::uint32_t>(src.channels());
    p.words = p.width * p.in_step;
    constexpr auto upload = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
    const auto table = work.buffer(taps.total() * sizeof(float), upload);
    work.write(table, taps.data, taps.total() * sizeof(float));
    const auto in = work.buffer(bytes, upload);
    work.write(in, src.data, bytes);
    const auto sums = work.buffer(bytes, WGPUBufferUsage_Storage);
    const auto out = work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    work.run(kFloatRows, p, table, in, sums, out, {(p.width + 255) / 256, p.height * p.in_step});
    work.run(kFloatColumns, p, table, in, sums, out, {(p.height + 255) / 256, p.words});
    work.read(out, bytes, [&](const unsigned char *data) {
        dst.create(src.size(), src.type());
        const std::size_t row = src.cols * src.elemSize();
        for (int y = 0; y < src.rows; ++y)
            std::memcpy(dst.ptr(y), data + row * y, row);
    });
}

void morphologyOnGpu(const GpuDevice &d, const cv::Mat &src, cv::Mat &dst, int op,
                     const cv::Mat &kernel, const Runs &runs) {
    std::vector<std::uint32_t> steps;
    if (op == cv::MORPH_ERODE || op == cv::MORPH_OPEN)
        steps.push_back(0);
    if (op == cv::MORPH_DILATE || op == cv::MORPH_OPEN || op == cv::MORPH_CLOSE)
        steps.push_back(1);
    if (op == cv::MORPH_CLOSE)
        steps.push_back(0);
    const bool rectangle = runs.taps == kernel.rows * kernel.cols;
    std::vector<std::pair<std::uint32_t, int>> stages;
    for (const auto step : steps)
        if (rectangle)
            stages.insert(stages.end(), {{step, 1}, {step, 2}});
        else
            stages.push_back({step, 0});
    const cv::Point anchor(kernel.cols / 2, kernel.rows / 2);
    const auto table_words =
        rectangle
            ? std::vector<std::uint32_t>{0, static_cast<std::uint32_t>(-anchor.x),
                                         static_cast<std::uint32_t>(kernel.cols - 1 - anchor.x)}
            : runs.words;
    const int across = levelsFor(rectangle ? kernel.cols : runs.longest),
              down = rectangle ? levelsFor(kernel.rows) : 0;

    Work work(d);
    Params p;
    p.width = static_cast<std::uint32_t>(src.cols);
    p.height = static_cast<std::uint32_t>(src.rows);
    p.words = static_cast<std::uint32_t>(Work::imageRow(src.cols) / 4);
    p.ksize_y = static_cast<std::uint32_t>(kernel.rows);
    p.anchor_y = static_cast<std::uint32_t>(anchor.y);
    p.runs = rectangle ? 1 : static_cast<std::uint32_t>(runs.count);
    const std::uint64_t plane = std::uint64_t{p.words} * 4 * p.height;
    std::uint32_t from_step = 0;
    WGPUBuffer table = work.table(table_words), from = work.image(src, from_step),
               stack = work.buffer(plane * std::max({across, down, 1}), WGPUBufferUsage_Storage),
               out = work.image(src.size());
    std::array<WGPUBuffer, 2> between{};
    for (std::size_t i = 0; i + 1 < stages.size() && i < 2; ++i)
        between[i] = work.image(src.size());
    const std::array<std::uint32_t, 2> groups{(p.words + 63) / 64, p.height};
    for (std::size_t i = 0; i < stages.size(); ++i) {
        const auto [step, direction] = stages[i];
        WGPUBuffer to = i + 1 == stages.size() ? out : between[i % 2];
        p.op = step;
        p.in_step = from_step;
        for (int level = 1; level <= (direction == 2 ? down : across); ++level) {
            p.level = static_cast<std::uint32_t>(level);
            work.run(direction == 2 ? kMorphLevelDown : kMorphLevel, p, table, from, stack, to,
                     groups);
        }
        work.run(direction == 2 ? kMorphApplyDown : kMorphApply, p, table, from, stack, to, groups);
        from = to;
        from_step = p.words * 4;
    }
    work.read(out, src.size(), dst);
}

cv::Mat testImage(cv::Size size, std::uint64_t seed) {
    cv::RNG random(seed);
    cv::Mat image(size, CV_8UC1);
    random.fill(image, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(image, image, {0, 0}, 2.5);
    for (int i = 0; i < 40; ++i) {
        const cv::Point centre(random.uniform(0, size.width), random.uniform(0, size.height));
        cv::circle(image, centre, random.uniform(1, 30), cv::Scalar(random.uniform(0, 256)),
                   cv::FILLED);
        cv::line(image, centre, {random.uniform(0, size.width), random.uniform(0, size.height)},
                 cv::Scalar(random.uniform(0, 256)), random.uniform(1, 4));
    }
    return image;
}

Message selfTest(const GpuDevice &d) {
    const auto differs = [](const cv::Mat &a, const cv::Mat &b) {
        return a.size() != b.size() || a.type() != b.type() || cv::norm(a, b, cv::NORM_INF) != 0;
    };
    for (const auto &[size, seed] :
         std::vector<std::pair<cv::Size, int>>{{{257, 131}, 1}, {{130, 97}, 2}}) {
        const cv::Mat image = testImage(size, static_cast<std::uint64_t>(seed));
        for (const double sigma : {1.3, 6.1})
            for (const int border : {cv::BORDER_REFLECT_101, cv::BORDER_REPLICATE,
                                     cv::BORDER_REFLECT, cv::BORDER_CONSTANT}) {
                std::vector<std::uint32_t> across, down;
                if (!fixedPointBlur(image, {}, sigma, sigma * .7, border, across, down))
                    return Message("the GPU cannot take OpenCV's fixed-point Gaussian kernels");
                cv::Mat expected, found;
                cv::GaussianBlur(image, expected, {}, sigma, sigma * .7, border);
                blurOnGpu(d, image, found, across, down, border);
                if (differs(expected, found))
                    return Message("the GPU's Gaussian blur differs from OpenCV's");
            }
        for (const cv::Mat &kernel : std::vector<cv::Mat>{
                 cv::Mat::ones(4, 9, CV_8U), cv::getStructuringElement(cv::MORPH_ELLIPSE, {11, 11}),
                 cv::getStructuringElement(cv::MORPH_ELLIPSE, {6, 9}),
                 cv::getStructuringElement(cv::MORPH_CROSS, {7, 4})})
            for (const int op : {cv::MORPH_OPEN, cv::MORPH_CLOSE}) {
                cv::Mat expected, found;
                cv::morphologyEx(image, expected, op, kernel);
                morphologyOnGpu(d, image, found, op, kernel, structuringRuns(kernel));
                if (differs(expected, found))
                    return Message("the GPU's morphology differs from OpenCV's");
            }
    }
    return {};
}

void checkInBackground(const std::shared_ptr<Gpu> &gpu) {
    auto &ready = analysis(gpu).readiness;
    {
        std::lock_guard<std::mutex> lock(ready.mutex);
        if (ready.state != Readiness::State::Unchecked)
            return;
        ready.state = Readiness::State::Checking;
    }
    const auto start = std::make_shared<GpuStart>(gpu);
    startInitialization(
        [start] {
            Message reason;
            const bool served = withGpuDevice(start->gpu(), [&](const GpuDevice &d) {
                reason = compile(d);
                if (reason.empty() && GpuStart::stopping())
                    reason = Message("the program is closing");
                if (reason.empty())
                    reason = selfTest(d);
            });
            if (!served) {
                reason = gpuStatus(start->gpu()).description;
                if (reason.empty())
                    reason = Message("the GPU is unavailable");
            }
            return reason;
        },
        [&ready, start](Message reason) {
            {
                std::lock_guard<std::mutex> lock(ready.mutex);
                ready.state = reason.empty() ? Readiness::State::Ready : Readiness::State::Failed;
                ready.reason = std::move(reason);
            }
            ready.changed.notify_all();
        });
}

bool onGpu(const std::function<void(const GpuDevice &)> &operation, bool wait,
           Message *reason = nullptr) {
    const auto gpu = currentGpu();
    auto &ready = analysis(gpu).readiness;
    checkInBackground(gpu);
    {
        std::unique_lock<std::mutex> lock(ready.mutex);
        if (wait)
            ready.changed.wait(lock, [&] {
                return ready.state == Readiness::State::Ready ||
                       ready.state == Readiness::State::Failed;
            });
        if (ready.state != Readiness::State::Ready) {
            if (reason)
                *reason = ready.reason;
            return false;
        }
    }
    bool done = false;
    const bool served = withGpuDevice(
        gpu,
        [&](const GpuDevice &d) {
            try {
                operation(d);
                done = true;
            } catch (const std::exception &problem) {
                if (reason)
                    *reason = describe(problem);
            }
        },
        wait);
    if (!served && reason && reason->empty())
        *reason = Message("the GPU was lost");
    return served && done;
}

bool blurOnGpuIfGains(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x,
                      double sigma_y, int border) {
    std::vector<std::uint32_t> across, down;
    return gpu_analysis && fixedPointBlur(src, ksize, sigma_x, sigma_y, border, across, down) &&
           blurGains(src.size(), across.size() + down.size()) &&
           onGpu([&](const GpuDevice &d) { blurOnGpu(d, src, dst, across, down, border); }, false);
}
bool morphologyOnGpuIfGains(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel) {
    if (!gpu_analysis || !gpuMorphology(src, op, kernel))
        return false;
    const auto runs = structuringRuns(kernel);
    return runs.count > 0 &&
           morphologyGains(src.size(), kernel, runs,
                           op == cv::MORPH_OPEN || op == cv::MORPH_CLOSE ? 2 : 1) &&
           onGpu([&](const GpuDevice &d) { morphologyOnGpu(d, src, dst, op, kernel, runs); },
                 false);
}
#else
bool blurOnGpuIfGains(const cv::Mat &, cv::Mat &, cv::Size, double, double, int) { return false; }
bool morphologyOnGpuIfGains(const cv::Mat &, cv::Mat &, int, const cv::Mat &) { return false; }
#endif
} // namespace

namespace gpu {
bool fixedPointKernels(const cv::Mat &src, cv::Size ksize, double sigma_x, double sigma_y,
                       int border, std::vector<std::uint32_t> &across,
                       std::vector<std::uint32_t> &down) {
    return fixedPointBlur(src, ksize, sigma_x, sigma_y, border, across, down);
}

bool gaussianBlur(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x, double sigma_y,
                  int border) {
#if DEWARPER_GPU
    if ((src.type() == CV_32FC1 || src.type() == CV_32FC3) && src.isContinuous() &&
        !src.isSubmatrix() && !src.empty() && src.total() * src.elemSize() <= (64u << 20) &&
        border == cv::BORDER_REFLECT_101 && sigma_x > 0 && (sigma_y == 0 || sigma_y == sigma_x) &&
        ksize.width == ksize.height && ksize.width > 1 && ksize.width <= 1793 && ksize.width % 2)
        return onGpu([&](const GpuDevice &d) { floatBlurOnGpu(d, src, dst, ksize.width, sigma_x); },
                     true);
    std::vector<std::uint32_t> across, down;
    return fixedPointBlur(src, ksize, sigma_x, sigma_y, border, across, down) &&
           onGpu([&](const GpuDevice &d) { blurOnGpu(d, src, dst, across, down, border); }, true);
#else
    (void)src, (void)dst, (void)ksize, (void)sigma_x, (void)sigma_y, (void)border;
    return false;
#endif
}

bool morphology(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel) {
#if DEWARPER_GPU
    if (!gpuMorphology(src, op, kernel))
        return false;
    const auto runs = structuringRuns(kernel);
    return runs.count > 0 &&
           onGpu([&](const GpuDevice &d) { morphologyOnGpu(d, src, dst, op, kernel, runs); }, true);
#else
    (void)src, (void)dst, (void)op, (void)kernel;
    return false;
#endif
}

bool available(Message *reason) {
#if DEWARPER_GPU
    Message why;
    const bool served = onGpu([](const GpuDevice &) {}, true, &why);
    if (reason)
        *reason = why;
    return served;
#else
    if (reason)
        *reason = Message("this build has no GPU acceleration");
    return false;
#endif
}
} // namespace gpu

void gaussianBlur(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x, double sigma_y,
                  int border) {
    if (!blurOnGpuIfGains(src, dst, ksize, sigma_x, sigma_y, border))
        cv::GaussianBlur(src, dst, ksize, sigma_x, sigma_y, border);
}
void erode(const cv::Mat &src, cv::Mat &dst, const cv::Mat &kernel) {
    if (!morphologyOnGpuIfGains(src, dst, cv::MORPH_ERODE, kernel))
        cpuMorphology(src, dst, cv::MORPH_ERODE, kernel);
}
void dilate(const cv::Mat &src, cv::Mat &dst, const cv::Mat &kernel) {
    if (!morphologyOnGpuIfGains(src, dst, cv::MORPH_DILATE, kernel))
        cpuMorphology(src, dst, cv::MORPH_DILATE, kernel);
}
void morphologyEx(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel) {
    if (!morphologyOnGpuIfGains(src, dst, op, kernel))
        cpuMorphology(src, dst, op, kernel);
}
} // namespace detail

void setGpuAnalysis(bool enabled) {
    gpu_analysis = enabled;
#if DEWARPER_GPU
    if (enabled) {
        prepareGpu();
        detail::checkInBackground(detail::currentGpu());
    }
#endif
}
bool gpuAnalysis() { return gpu_analysis; }

void stopGpu() {
#if DEWARPER_GPU
    detail::stopGpuStart();
#endif
}
} // namespace dewarper
