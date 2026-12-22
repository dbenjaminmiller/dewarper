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
    kFloatLevel,
    kFloatApply,
    kRidgeMask,
    kColorRows,
    kColorColumns,
    kApplyGain,
    kLineBounds,
    kLineRidges,
    kBinaryRuns,
    kSampleArea,
    kQuantize,
    kGatherBins,
    kChooseBins,
    kDecode,
    kContours,
    kFinish,
    kInitLabel,
    kUnionLabel,
    kReadLabel,
    kGlareSample,
    kPackMask,
    kGrowMask,
    kApplyMask,
    kUnpackMask,
    kMaskRange,
    kRowMedians,
    kPickPlate,
    kComponentPeaks,
    kInkGate,
    kStaffProfiles,
    kKernelCount
};
constexpr const char *kEntryPoints[kKernelCount] = {
    "blur_rows",        "blur_columns", "morph_level",    "morph_level_down", "morph_apply",
    "morph_apply_down", "float_rows",   "float_columns",  "float_level",      "float_apply",
    "ridge_mask",       "color_rows",   "color_columns",  "apply_gain",       "line_bounds",
    "line_ridges",      "binary_runs",  "sample_area",    "quantize",         "gather_bins",
    "choose_bins",      "decode_bgr",   "print_contours", "finish_light",     "init_labels",
    "join_labels",      "read_labels",  "glare_sample",   "pack_mask",        "grow_mask",
    "apply_mask",       "unpack_mask",  "mask_range",     "row_medians",      "pick_plate",
    "component_peaks",  "ink_gate",     "staff_profiles"};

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
    std::array<std::once_flag, 2> check_area;
    std::array<bool, 2> area_ready{};
    std::once_flag check_symmetric;
    bool symmetric = false;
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
    void write(WGPUBuffer buffer, const void *data, std::size_t bytes, std::size_t offset = 0) {
        const std::size_t whole = bytes / 4 * 4;
        if (whole)
            d_.api.QueueWriteBuffer(d_.queue, buffer, offset, data, whole);
        if (whole < bytes) {
            std::uint32_t last = 0;
            std::memcpy(&last, static_cast<const unsigned char *>(data) + whole, bytes - whole);
            d_.api.QueueWriteBuffer(d_.queue, buffer, offset + whole, &last, 4);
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
    void readFloat(WGPUBuffer result, const cv::Mat &src, cv::Mat &dst) {
        const std::size_t row = src.cols * src.elemSize();
        read(result, row * src.rows, [&](const unsigned char *data) {
            dst.create(src.size(), src.type());
            if (dst.isContinuous())
                std::memcpy(dst.data, data, row * src.rows);
            else
                for (int y = 0; y < src.rows; ++y)
                    std::memcpy(dst.ptr(y), data + row * y, row);
        });
    }
    void read(WGPUBuffer result, cv::Size size, cv::Mat &out) {
        const std::size_t row = imageRow(size.width);
        read(result, row * size.height, [&](const unsigned char *data) {
            out.create(size, CV_8UC1);
            if (out.isContinuous() && row == static_cast<std::size_t>(size.width))
                std::memcpy(out.data, data, row * size.height);
            else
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
                   work.buffer(std::uint64_t{p.words} * 2 * p.height * 4, WGPUBufferUsage_Storage),
               out = work.image(src.size());
    work.run(kBlurRows, p, table, in, sums, out, {(p.width + 255) / 256, p.height});
    work.run(kBlurColumns, p, table, in, sums, out, {(p.height + 255) / 256, p.words});
    work.read(out, src.size(), dst);
}

void floatBlurOnGpu(const GpuDevice &d, const cv::Mat &src, cv::Mat &dst, int size_x,
                    double sigma_x, int size_y, double sigma_y, bool symmetric = false) {
    const auto taps_x = cv::getGaussianKernel(size_x, sigma_x, CV_32F);
    const auto taps_y = (size_y == size_x && std::abs(sigma_y - sigma_x) < DBL_EPSILON)
                            ? cv::Mat()
                            : cv::getGaussianKernel(size_y, sigma_y, CV_32F);
    const std::size_t bytes = src.total() * src.elemSize();
    Work work(d);
    Params p;
    p.width = static_cast<std::uint32_t>(src.cols);
    p.height = static_cast<std::uint32_t>(src.rows);
    p.border = cv::BORDER_REFLECT_101;
    p.ksize_x = static_cast<std::uint32_t>(size_x);
    p.anchor_x = p.ksize_x / 2;
    p.ksize_y = static_cast<std::uint32_t>(size_y);
    p.anchor_y = p.ksize_y / 2;
    p.off_x = 0;
    p.off_y = taps_y.empty() ? 0 : p.ksize_x;
    p.op = symmetric ? 1 : 0;
    p.in_step = static_cast<std::uint32_t>(src.channels());
    p.words = p.width * p.in_step;
    constexpr auto upload = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
    const std::size_t tap_count =
        static_cast<std::size_t>(size_x) + (taps_y.empty() ? 0 : static_cast<std::size_t>(size_y));
    const auto table = work.buffer(tap_count * sizeof(float), upload);
    work.write(table, taps_x.data, static_cast<std::size_t>(size_x) * sizeof(float));
    if (!taps_y.empty())
        work.write(table, taps_y.data, static_cast<std::size_t>(size_y) * sizeof(float),
                   static_cast<std::size_t>(size_x) * sizeof(float));
    const auto in = work.buffer(bytes, upload);
    work.write(in, src.data, bytes);
    const auto sums = work.buffer(bytes, WGPUBufferUsage_Storage);
    const auto out = work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    work.run(kFloatRows, p, table, in, sums, out, {(p.width + 255) / 256, p.height * p.in_step});
    work.run(kFloatColumns, p, table, in, sums, out, {(p.height + 255) / 256, p.words});
    work.readFloat(out, src, dst);
}
void floatBlurOnGpu(const GpuDevice &d, const cv::Mat &src, cv::Mat &dst, int size, double sigma,
                    bool symmetric = false) {
    floatBlurOnGpu(d, src, dst, size, sigma, size, sigma, symmetric);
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

void floatMorphologyOnGpu(const GpuDevice &d, const cv::Mat &src, cv::Mat &dst, int op,
                          const Runs &runs) {
    Work work(d);
    Params p;
    p.width = static_cast<std::uint32_t>(src.cols);
    p.height = static_cast<std::uint32_t>(src.rows);
    p.runs = static_cast<std::uint32_t>(runs.count);
    const auto bytes = src.total() * sizeof(float);
    constexpr auto storage = WGPUBufferUsage_Storage;
    const auto table = work.table(runs.words);
    const auto in = work.buffer(bytes, storage | WGPUBufferUsage_CopyDst);
    work.write(in, src.data, bytes);
    const int levels = levelsFor(runs.longest);
    const auto stack = work.buffer(bytes * std::max(levels, 1), storage);
    const auto out = work.buffer(bytes, storage | WGPUBufferUsage_CopySrc);
    const std::array<std::uint32_t, 2> groups{(p.width + 63) / 64, p.height};
    auto pass = [&](WGPUBuffer a, WGPUBuffer b, bool dilate) {
        p.op = dilate ? 1 : 0;
        for (int i = 1; i <= levels; ++i) {
            p.level = i;
            work.run(kFloatLevel, p, table, a, stack, b, groups);
        }
        work.run(kFloatApply, p, table, a, stack, b, groups);
    };
    if (op == cv::MORPH_CLOSE || op == cv::MORPH_OPEN) {
        const auto between = work.buffer(bytes, storage);
        pass(in, between, op == cv::MORPH_CLOSE);
        pass(between, out, op == cv::MORPH_OPEN);
    } else {
        pass(in, out, op == cv::MORPH_DILATE);
    }
    work.readFloat(out, src, dst);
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
        cv::Mat levels, expected_levels, found_levels;
        image.convertTo(levels, CV_32F, 1. / 128, -.75);
        const auto disk = cv::getStructuringElement(cv::MORPH_ELLIPSE, {21, 21});
        cv::morphologyEx(levels, expected_levels, cv::MORPH_CLOSE, disk);
        floatMorphologyOnGpu(d, levels, found_levels, cv::MORPH_CLOSE, structuringRuns(disk));
        if (differs(expected_levels, found_levels))
            return Message("the GPU's floating-point morphology differs from OpenCV's");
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

bool floatMorphology(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel, bool force) {
    if (src.type() != CV_32FC1 || src.dims != 2 || src.empty() || src.isSubmatrix() ||
        !src.isContinuous() || kernel.dims != 2 || kernel.type() != CV_8UC1 || kernel.total() < 2 ||
        kernel.total() > 65536 ||
        (op != cv::MORPH_CLOSE && op != cv::MORPH_OPEN && op != cv::MORPH_ERODE &&
         op != cv::MORPH_DILATE))
        return false;
    if (!force && (kernel.total() < 245 || src.total() * kernel.total() < 120000000))
        return false;
    const auto runs = structuringRuns(kernel);
    if (runs.count == 0 || runs.count > 512 ||
        src.total() * sizeof(float) * std::max(1, levelsFor(runs.longest)) > (128u << 20))
        return false;
    if (!force &&
        (runs.taps == static_cast<int>(kernel.total()) || src.total() * runs.taps < 120000000 ||
         runs.taps < 245 || runs.taps < 8 * runs.count))
        return false;
    std::uint32_t invalid = 0;
    for (std::size_t i = 0; i < src.total(); ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, src.data + i * sizeof(float), sizeof(bits));
        invalid |= (bits & 0x7fffffffu) >= 0x7f800000u || bits == 0x80000000u;
    }
    if (invalid)
        return false;
    return onGpu([&](const GpuDevice &d) { floatMorphologyOnGpu(d, src, dst, op, runs); }, force);
}

bool colorBlur(const cv::Mat &src, cv::Mat &dst, double sigma, bool wait) {
    if (src.dims != 2 || src.isSubmatrix() || !src.isContinuous() || !(sigma >= 5 && sigma <= 64) ||
        src.rows > 65535 / 3 || src.cols > 65535 * 4 / 3 || src.total() < 1000000)
        return false;
    const auto stride = 3u * ((src.cols + 1u) / 2u);
    if (std::uint64_t{stride} * 4 * src.rows > (128u << 20))
        return false;
    const auto packed = src.reshape(1);
    std::vector<std::uint32_t> across, down;
    if (!fixedPointBlur(packed, {}, sigma, 0, cv::BORDER_REFLECT_101, across, down) ||
        across.size() >= static_cast<std::size_t>(src.cols) ||
        !blurGains(src.size(), 6 * across.size()))
        return false;
    return onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            Params p;
            p.width = static_cast<std::uint32_t>(src.cols);
            p.height = static_cast<std::uint32_t>(src.rows);
            p.words = static_cast<std::uint32_t>(Work::imageRow(packed.cols) / 4);
            p.off_y = stride;
            p.ksize_x = static_cast<std::uint32_t>(across.size());
            p.anchor_x = p.ksize_x / 2;
            p.border = cv::BORDER_REFLECT_101;
            WGPUBuffer table = work.table(across), in = work.image(packed, p.in_step),
                       sums = work.buffer(std::uint64_t{stride} * 4 * p.height,
                                          WGPUBufferUsage_Storage),
                       out = work.image(packed.size());
            work.run(kColorRows, p, table, in, sums, out, {(p.width + 255) / 256, p.height * 3});
            work.run(kColorColumns, p, table, in, sums, out, {(p.height + 127) / 128, p.words});
            dst.create(src.size(), src.type());
            cv::Mat plane = dst.reshape(1);
            work.read(out, packed.size(), plane);
        },
        wait);
}

bool symmetricBlur(const cv::Mat &src, cv::Mat &dst, double sigma, bool wait) {
    if (src.dims != 2 || src.empty() || src.isSubmatrix() || !src.isContinuous() ||
        (src.type() != CV_32FC1 && src.type() != CV_32FC3) || !(sigma > 0 && sigma <= 768))
        return false;
    const int size = cvRound(sigma * 8 + 1) | 1;
    if (size < 57 || src.total() * src.channels() * size < 400000000)
        return false;
    const auto rows = static_cast<int>((64u << 20) / (src.cols * src.elemSize()));
    const int step = rows - size + 1;
    if (src.rows > rows && step < 128)
        return false;
    if (!cv::checkRange(src))
        return false;
    bool matched = false;
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            auto &state = analysis(d.gpu);
            std::call_once(state.check_symmetric, [&] {
                cv::Mat test(37, 71, CV_32FC3), expected, found;
                cv::RNG random(93);
                random.fill(test, cv::RNG::UNIFORM, -.5, 1.);
                for (const double s : {8., 230.4}) {
                    cv::GaussianBlur(test, expected, {}, s);
                    floatBlurOnGpu(d, test, found, cvRound(s * 8 + 1) | 1, s, true);
                    if (std::memcmp(expected.data, found.data, test.total() * test.elemSize()))
                        return;
                }
                state.symmetric = true;
            });
            if (!state.symmetric)
                return;
            matched = true;
            if (src.rows <= rows) {
                floatBlurOnGpu(d, src, dst, size, sigma, true);
                return;
            }
            const bool in_place = dst.data == src.data;
            if (!in_place) {
                dst.create(src.size(), src.type());
                cv::Mat part;
                for (int top = 0; top < src.rows; top += step) {
                    const int first = std::max(0, top - size / 2);
                    const int end = std::min(src.rows, top + step);
                    const int last = std::min(src.rows, end + size / 2);
                    floatBlurOnGpu(d, src.rowRange(first, last), part, size, sigma, true);
                    part.rowRange(top - first, end - first).copyTo(dst.rowRange(top, end));
                }
                return;
            }
            if (step >= size / 2) {
                cv::Mat part, prev_out;
                int prev_top = 0, prev_end = 0;
                for (int top = 0; top < src.rows; top += step) {
                    const int first = std::max(0, top - size / 2);
                    const int end = std::min(src.rows, top + step);
                    const int last = std::min(src.rows, end + size / 2);
                    floatBlurOnGpu(d, src.rowRange(first, last), part, size, sigma, true);
                    if (!prev_out.empty())
                        prev_out.copyTo(dst.rowRange(prev_top, prev_end));
                    prev_out = part.rowRange(top - first, end - first).clone();
                    prev_top = top;
                    prev_end = end;
                }
                if (!prev_out.empty())
                    prev_out.copyTo(dst.rowRange(prev_top, prev_end));
                return;
            }
            cv::Mat out(src.size(), src.type()), part;
            for (int top = 0; top < src.rows; top += step) {
                const int first = std::max(0, top - size / 2);
                const int end = std::min(src.rows, top + step);
                const int last = std::min(src.rows, end + size / 2);
                floatBlurOnGpu(d, src.rowRange(first, last), part, size, sigma, true);
                part.rowRange(top - first, end - first).copyTo(out.rowRange(top, end));
            }
            out.copyTo(dst);
        },
        wait);
    return done && matched;
}

void areaOnGpu(const GpuDevice &d, const cv::Mat &src, double sx, double sy, cv::Mat &result) {
    const int width = result.cols, height = result.rows;
    const bool floating = src.depth() == CV_32F;
    Params p;
    p.width = width;
    p.ksize_x = src.channels();
    p.level = floating;
    p.words = floating ? p.ksize_x * width : (p.ksize_x * width + 3) / 4;
    p.in_step = src.cols * src.channels();
    std::vector<std::uint32_t> weights(width + height + 2);
    auto append = [&](double value) {
        const float coefficient = static_cast<float>(value);
        std::uint32_t bits;
        std::memcpy(&bits, &coefficient, sizeof(bits));
        weights.push_back(bits);
    };
    auto axis = [&](int base, int length, int count, double step) {
        for (int i = 0; i < count; ++i) {
            const double a = i * step, b = a + step;
            const double span = std::min(step, length - a);
            const int end = std::min(cvFloor(b), length - 1);
            const int start = std::min(cvCeil(a), end);
            const bool partial = start - a > .001;
            weights[base + i] = static_cast<std::uint32_t>(weights.size());
            weights.push_back(partial ? start - 1 : start);
            if (partial)
                append((start - a) / span);
            for (int j = start; j < end; ++j)
                append(1. / span);
            if (b - end > .001)
                append(std::min({1., b - end, span}) / span);
        }
        weights[base + count] = static_cast<std::uint32_t>(weights.size());
    };
    axis(0, src.cols, width, sx);
    axis(width + 1, src.rows, height, sy);

    const auto stride = src.cols * src.elemSize();
    const int rows = static_cast<int>(125000000 / stride);
    const auto firstRow = [&](int i) { return weights[weights[width + 1 + i]]; };
    const auto pastRow = [&](int i) {
        return firstRow(i) + weights[width + 2 + i] - weights[width + 1 + i] - 1;
    };
    for (int begin = 0; begin < height;) {
        Work work(d);
        const auto first = firstRow(begin);
        int end = begin + 1;
        while (end < height && pastRow(end) <= first + rows)
            ++end;
        p.off_y = begin;
        p.anchor_y = first;
        p.height = end - begin;
        const auto size = (pastRow(end - 1) - first) * stride;
        const std::size_t bytes = std::size_t(p.words) * p.height * 4;
        auto in = work.buffer(size, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
        work.write(in, src.ptr(first), size);
        auto table = work.table(weights);
        auto scratch = work.buffer(16, WGPUBufferUsage_Storage);
        auto out = work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        work.run(kSampleArea, p, table, in, scratch, out,
                 {(p.words + 31) / 32, (p.height + 1) / 2});
        work.read(out, bytes, [&](const unsigned char *data) {
            for (int y = begin; y < end; ++y)
                std::memcpy(result.ptr(y), data + (y - begin) * p.words * 4,
                            width * src.elemSize());
        });
        begin = end;
    }
}

bool compatibleArea(const GpuDevice &d, bool floating) {
    auto &state = analysis(d.gpu);
    std::call_once(state.check_area[floating], [&] {
        for (const int channels : {1, 3}) {
            const int type = CV_MAKETYPE(floating ? CV_32F : CV_8U, channels);
            cv::Mat test(193, 250, type), expected;
            cv::RNG random(989);
            random.fill(test, cv::RNG::UNIFORM, 0., floating ? 1. : 256.);
            for (const cv::Size size : {cv::Size(141, 109), cv::Size(89, 53), cv::Size(125, 97)}) {
                if (!floating && size.width == 125) {
                    test.setTo(cv::Scalar::all(98));
                    for (int x = 0; x < test.cols; x += 2)
                        test.col(x).setTo(cv::Scalar::all(99));
                }
                cv::Mat found(size, type);
                areaOnGpu(d, test, 1. / (double(size.width) / test.cols),
                          1. / (double(size.height) / test.rows), found);
                cv::resize(test, expected, size, 0, 0, cv::INTER_AREA);
                if (std::memcmp(found.data, expected.data, found.total() * found.elemSize()))
                    return;
            }
        }
        state.area_ready[floating] = true;
    });
    return state.area_ready[floating];
}

bool sampleAreaOnGpu(const cv::Mat &src, double fx, double fy, cv::Mat &dst, bool force) {
    const bool floating = src.depth() == CV_32F;
    if ((!floating && src.depth() != CV_8U) || (src.channels() != 1 && src.channels() != 3) ||
        src.dims != 2 || src.empty() || !src.isContinuous() ||
        src.total() * src.elemSize() > (floating ? 512000000 : 125000000) || src.rows > 32768 ||
        src.cols > 32768 || !(fx >= 1. / 32 && fx <= .75) || !(fy >= 1. / 32 && fy <= .75))
        return false;
    const int width = cvRound(src.cols * fx), height = cvRound(src.rows * fy);
    const double sx = 1. / fx, sy = 1. / fy;
    if (width < 1 || height < 1 ||
        (std::abs(sx - cvRound(sx)) < 1e-6 && std::abs(sy - cvRound(sy)) < 1e-6))
        return false;
    cv::Mat result;
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            if (!force && !compatibleArea(d, floating))
                return;
            result.create(height, width, src.type());
            areaOnGpu(d, src, sx, sy, result);
        },
        force);
    if (!done || result.empty())
        return false;
    if (!force && dst.size() == result.size() && dst.type() == result.type())
        result.copyTo(dst);
    else
        dst = std::move(result);
    return true;
}

bool blurOnGpuIfGains(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x,
                      double sigma_y, int border) {
    std::vector<std::uint32_t> across, down;
    if (ksize == cv::Size() && src.type() == CV_8UC3 && border == cv::BORDER_REFLECT_101 &&
        (sigma_y == 0 || sigma_x == sigma_y))
        return gpu_analysis && colorBlur(src, dst, sigma_x, false);
    if (ksize == cv::Size() && src.depth() == CV_32F && border == cv::BORDER_REFLECT_101 &&
        (sigma_y == 0 || sigma_x == sigma_y))
        return gpu_analysis && symmetricBlur(src, dst, sigma_x, false);
    return gpu_analysis && fixedPointBlur(src, ksize, sigma_x, sigma_y, border, across, down) &&
           blurGains(src.size(), across.size() + down.size()) &&
           onGpu([&](const GpuDevice &d) { blurOnGpu(d, src, dst, across, down, border); }, false);
}
bool packedMorphology(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel,
                      const Runs &runs, bool wait) {
    if (src.dims != 2 || src.cols > 32768 || src.rows > 32768 || src.total() > 75000000 ||
        kernel.cols > 511 || kernel.rows > 511 || runs.count > 512 ||
        !kernel.at<unsigned char>(kernel.rows / 2, kernel.cols / 2))
        return false;
    if (runs.count < 1)
        return false;
    Params p;
    p.width = src.cols;
    p.height = src.rows;
    p.ksize_x = (p.width + 31) / 32;
    p.anchor_x = (kernel.cols / 2 + 31) / 32;
    p.words = p.ksize_x + 2 * p.anchor_x + 1;
    p.off_x = (p.width + 3) / 4;
    p.runs = runs.count;
    const auto levels = static_cast<unsigned>(levelsFor(runs.longest));
    const std::size_t stack = std::size_t(p.words) * p.height * 4 * (levels + 1);
    if (stack > (120u << 20))
        return false;
    std::vector<std::uint32_t> windows;
    for (std::size_t i = 0; i < runs.words.size(); i += 3) {
        auto start = runs.words[i + 1] + 32 * p.anchor_x;
        auto end = runs.words[i + 2] + 32 * p.anchor_x + 1;
        auto level = levelsFor(end - start);
        windows.insert(windows.end(),
                       {runs.words[i], start, end - (1u << level), level * p.height * p.words});
    }
    bool valid = false;
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            auto table = work.table(windows), input = work.image(src, p.in_step);
            auto levels_buffer = work.buffer(stack, WGPUBufferUsage_Storage);
            const auto bytes = p.ksize_x * p.height * 4;
            const auto size = p.off_x * p.height * 4;
            auto range = work.table(std::vector<std::uint32_t>(p.height + 1, 0));
            auto output = work.buffer(size + 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
            const int passes = (op == cv::MORPH_OPEN || op == cv::MORPH_CLOSE) ? 2 : 1;
            p.op = op == cv::MORPH_ERODE || op == cv::MORPH_OPEN ? ~0u : 0u;
            for (int i = 0; i < passes; ++i) {
                auto result = work.buffer(bytes, WGPUBufferUsage_Storage);
                p.level = i;
                work.run(kPackMask, p, table, input, range, levels_buffer,
                         {(p.words + 127) / 128, p.height});
                for (p.level = 0; p.level < levels; ++p.level)
                    work.run(kGrowMask, p, table, input, levels_buffer, result,
                             {(p.words + 127) / 128, p.height});
                work.run(kApplyMask, p, table, input, levels_buffer, result,
                         {(p.ksize_x + 127) / 128, p.height});
                input = result;
                p.op = ~p.op;
            }
            work.run(kMaskRange, p, table, input, range, output, {(p.height + 127) / 128, 1});
            work.run(kUnpackMask, p, table, input, range, output,
                     {(p.off_x + 127) / 128, p.height});
            work.read(output, size + 4, [&](const unsigned char *data) {
                std::uint32_t flags;
                std::memcpy(&flags, data + size, sizeof(flags));
                if (flags > 2)
                    return;
                valid = true;
                dst.create(src.size(), CV_8UC1);
                for (int y = 0; y < src.rows; ++y)
                    std::memcpy(dst.ptr(y), data + y * p.off_x * 4, src.cols);
            });
        },
        wait);
    return done && valid;
}

bool preferPacked(const cv::Mat &src, const cv::Mat &kernel, const Runs &runs, bool native) {
    const auto size = src.total();
    if (size < 1500000 || size > 75000000 || src.dims != 2 || runs.count < 1 || runs.count > 512)
        return false;
    if (runs.taps == kernel.rows * kernel.cols) {
        if (kernel.cols + kernel.rows < (native ? 72 : 48) ||
            std::min(kernel.cols, kernel.rows) < 8)
            return false;
    } else if (runs.taps < (native ? 285 : (size >= 8000000 ? 85 : 245)))
        return false;
    for (int y = 0; y < src.rows; y += std::max(1, src.rows / 16)) {
        const auto *row = src.ptr<unsigned char>(y);
        for (int x = 0; x < src.cols; x += std::max(1, src.cols / 23))
            if (row[x] != 0 && row[x] != 1 && row[x] != 255)
                return false;
    }
    return true;
}
bool morphologyOnGpuIfGains(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel) {
    if (gpu_analysis && src.type() == CV_32FC1)
        return floatMorphology(src, dst, op, kernel, false);
    if (!gpu_analysis || !gpuMorphology(src, op, kernel))
        return false;
    const auto runs = structuringRuns(kernel);
    if (preferPacked(src, kernel, runs, true) &&
        packedMorphology(src, dst, op, kernel, runs, false))
        return true;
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
    if (ksize == cv::Size() && src.type() == CV_8UC3 && border == cv::BORDER_REFLECT_101 &&
        (sigma_y == 0 || sigma_x == sigma_y))
        return colorBlur(src, dst, sigma_x, true);
    if (ksize == cv::Size() && src.depth() == CV_32F && border == cv::BORDER_REFLECT_101 &&
        (sigma_y == 0 || sigma_x == sigma_y))
        return symmetricBlur(src, dst, sigma_x, true);
    if ((src.type() == CV_32FC1 || src.type() == CV_32FC3) && src.isContinuous() &&
        !src.isSubmatrix() && !src.empty() && src.total() * src.elemSize() <= (64u << 20) &&
        border == cv::BORDER_REFLECT_101 && sigma_x > 0 && (sigma_y == 0 || sigma_y == sigma_x) &&
        ksize.width == ksize.height && ksize.width > 1 && ksize.width <= 6145 && ksize.width % 2)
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

bool separableFloatBlur(const cv::Mat &src, cv::Mat &dst, cv::Size ksize, double sigma_x,
                        double sigma_y) {
#if DEWARPER_GPU
    if (!gpu_analysis || src.type() != CV_32FC1 || src.dims != 2 || src.empty() ||
        src.isSubmatrix() || !src.isContinuous() || src.cols < 2 || src.rows < 2 ||
        src.cols > 65535 || src.rows > 65535 || ksize.width < 1 || ksize.height < 1 ||
        ksize.width > 1793 || ksize.height > 1793 || ksize.width % 2 == 0 ||
        ksize.height % 2 == 0 || !(sigma_x > 0) || !(sigma_y > 0) ||
        src.total() * sizeof(float) > (64u << 20) ||
        src.total() * (ksize.width + ksize.height) < 120000000)
        return false;
    return onGpu(
        [&](const GpuDevice &d) {
            floatBlurOnGpu(d, src, dst, ksize.width, sigma_x, ksize.height, sigma_y, true);
        },
        false);
#else
    (void)src, (void)dst, (void)ksize, (void)sigma_x, (void)sigma_y;
    return false;
#endif
}

bool staffProfiles(const cv::Mat &signal, const std::vector<int> &xs, int half_width,
                   const std::vector<float> &slopes, cv::Mat &profiles) {
#if DEWARPER_GPU
    if (!gpu_analysis || signal.type() != CV_32FC1 || signal.dims != 2 || signal.cols < 2 ||
        signal.rows < 3 || signal.cols > 65535 || signal.rows > 65535 || !signal.isContinuous() ||
        xs.empty() || slopes.empty() || half_width < 1 || half_width > 256 ||
        signal.total() * sizeof(float) > (128u << 20))
        return false;
    const std::size_t total_work =
        xs.size() * slopes.size() * static_cast<std::size_t>(signal.rows) * (2 * half_width + 1);
    if (total_work < 8000000)
        return false;
    const cv::Mat kernel = cv::getGaussianKernel(3, .4, CV_32F);
    const float w0 = kernel.at<float>(1), w1 = kernel.at<float>(0);
    const float inv_w = 1.f / (2 * half_width + 1);
    cv::Mat result(static_cast<int>(xs.size() * slopes.size()), signal.rows, CV_32F);
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            const std::size_t src_bytes = signal.total() * sizeof(float);
            const auto in =
                work.buffer(src_bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
            work.write(in, signal.data, src_bytes);
            const auto scratch = work.buffer(16, WGPUBufferUsage_Storage);
            const std::size_t max_rows = std::max<std::size_t>(
                slopes.size(),
                std::min<std::size_t>(d.max_groups,
                                      (32u << 20) /
                                          (static_cast<std::size_t>(signal.rows) * sizeof(float))));
            const std::size_t batch_cols = std::max<std::size_t>(1, max_rows / slopes.size());
            const auto y_groups = static_cast<std::uint32_t>((signal.rows + 63) / 64);
            for (std::size_t begin = 0; begin < xs.size(); begin += batch_cols) {
                const std::size_t count = std::min(batch_cols, xs.size() - begin);
                std::vector<std::uint32_t> table_words(count + slopes.size());
                for (std::size_t c = 0; c < count; ++c)
                    table_words[c] = static_cast<std::uint32_t>(xs[begin + c]);
                std::memcpy(table_words.data() + count, slopes.data(),
                            slopes.size() * sizeof(float));
                Params p;
                p.width = static_cast<std::uint32_t>(signal.cols);
                p.height = static_cast<std::uint32_t>(signal.rows);
                p.ksize_x = static_cast<std::uint32_t>(half_width);
                p.words = static_cast<std::uint32_t>(count);
                p.runs = static_cast<std::uint32_t>(slopes.size());
                std::memcpy(&p.off_x, &w0, sizeof(w0));
                std::memcpy(&p.off_y, &w1, sizeof(w1));
                std::memcpy(&p.pad0, &inv_w, sizeof(inv_w));
                const std::size_t out_rows = count * slopes.size();
                const std::size_t out_bytes =
                    out_rows * static_cast<std::size_t>(signal.rows) * sizeof(float);
                const auto table = work.table(table_words);
                const auto out =
                    work.buffer(out_bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
                work.run(kStaffProfiles, p, table, in, scratch, out,
                         {y_groups, static_cast<std::uint32_t>(out_rows)});
                work.read(out, out_bytes, [&](const unsigned char *data) {
                    std::memcpy(result.ptr(static_cast<int>(begin * slopes.size())), data,
                                out_bytes);
                });
            }
        },
        false);
    if (!done)
        return false;
    profiles = std::move(result);
    return true;
#else
    (void)signal, (void)xs, (void)half_width, (void)slopes, (void)profiles;
    return false;
#endif
}

bool morphology(const cv::Mat &src, cv::Mat &dst, int op, const cv::Mat &kernel) {
#if DEWARPER_GPU
    if (src.type() == CV_32FC1)
        return floatMorphology(src, dst, op, kernel, true);
    if (!gpuMorphology(src, op, kernel))
        return false;
    const auto runs = structuringRuns(kernel);
    if (preferPacked(src, kernel, runs, false) &&
        packedMorphology(src, dst, op, kernel, runs, true))
        return true;
    return runs.count > 0 &&
           onGpu([&](const GpuDevice &d) { morphologyOnGpu(d, src, dst, op, kernel, runs); }, true);
#else
    (void)src, (void)dst, (void)op, (void)kernel;
    return false;
#endif
}

bool maskedPair(const cv::Mat &src, const cv::Mat &mask, int first, int last, cv::Mat &dst) {
#if DEWARPER_GPU
    if (src.dims != 2 || src.empty() || !src.isContinuous() || !mask.isContinuous() ||
        (src.type() != CV_32FC1 && src.type() != CV_32FC3) || mask.type() != CV_8UC1 ||
        src.size() != mask.size() || src.total() > 62000000 ||
        src.total() * src.elemSize() > 512000000 || first < -1 || first > last ||
        (first < 0) != (last < 0) || last >= int(src.total()))
        return false;
    const auto channels = static_cast<std::uint32_t>(src.channels());
    const auto pixels = static_cast<std::uint32_t>(src.total());
    const auto groups = (pixels + 4095) / 4096;
    cv::Mat result(2, src.channels(), CV_32F);
    bool valid = false;
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            const auto scratch = work.buffer(groups * 513 * channels * 4, WGPUBufferUsage_Storage);
            const auto bytes = 6 * channels * 4;
            const auto state =
                work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
            std::vector<WGPUBuffer> data, selection;
            const auto batch = 4096 * (30000000 / (4096 * channels));
            for (std::uint32_t offset = 0; offset < pixels; offset += batch) {
                const auto n = std::min(batch, pixels - offset);
                const auto usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
                const auto in = work.buffer(n * channels * 4, usage);
                work.write(in, src.ptr<float>() + offset * channels, n * channels * 4);
                data.push_back(in);
                const auto sel = work.buffer(n, usage);
                work.write(sel, mask.data + offset, n);
                selection.push_back(sel);
            }
            Params p;
            p.off_x = static_cast<std::uint32_t>(first);
            p.off_y = static_cast<std::uint32_t>(last);
            p.anchor_x = groups;
            p.ksize_y = channels;
            for (const int shift : {24, 16, 8, 0}) {
                p.ksize_x = shift;
                for (std::uint32_t offset = 0; offset < pixels; offset += batch) {
                    p.width = std::min(batch, pixels - offset);
                    p.border = offset / 4096;
                    work.run(kGatherBins, p, selection[offset / batch], data[offset / batch],
                             scratch, state, {(p.width + 4095) / 4096, channels});
                }
                work.run(kChooseBins, p, selection[0], data[0], scratch, state, {1, channels});
            }
            work.read(state, bytes, [&](const unsigned char *buf) {
                std::uint32_t raw[18];
                std::memcpy(raw, buf, bytes);
                for (int j = 0; j < src.channels(); ++j) {
                    const auto *a = raw + j * 6;
                    if (!a[4] || a[5] || last >= int(a[4]))
                        return;
                    for (int i = 0; i < 2; ++i) {
                        const auto bits = a[i] ^ ((a[i] >> 31) ? 0x80000000u : 0xffffffffu);
                        std::memcpy(&result.at<float>(i, j), &bits, sizeof(bits));
                    }
                }
                valid = true;
            });
        },
        true);
    if (!done || !valid)
        return false;
    dst = std::move(result);
    return true;
#else
    (void)src, (void)mask, (void)first, (void)last, (void)dst;
    return false;
#endif
}

bool decodeBgr(const cv::Mat &src, const cv::Mat &levels, cv::Mat &dst) {
#if DEWARPER_GPU
    if (src.dims != 2 || src.empty() || !src.isContinuous() || src.type() != CV_8UC3 ||
        src.total() > 75000000 || levels.type() != CV_32FC1 || levels.total() != 256 ||
        !levels.isContinuous() || dst.type() != CV_32FC3 || !dst.isContinuous() ||
        dst.size() != src.size() || (src.datastart < dst.dataend && dst.datastart < src.dataend))
        return false;
    std::vector<std::uint32_t> values(256);
    std::memcpy(values.data(), levels.ptr(), 256 * sizeof(float));
    return onGpu(
        [&](const GpuDevice &d) {
            constexpr std::size_t batch = 9600000;
            for (std::size_t i = 0; i < src.total(); i += batch) {
                Work work(d);
                Params p;
                p.width = static_cast<std::uint32_t>(std::min(src.total() - i, batch));
                const auto table = work.table(values);
                const auto in =
                    work.buffer(p.width * 3, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
                work.write(in, src.ptr() + i * 3, p.width * 3);
                const auto scratch = work.buffer(16, WGPUBufferUsage_Storage);
                const auto out =
                    work.buffer(p.width * 12, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
                work.run(kDecode, p, table, in, scratch, out, {(p.width + 255) / 256, 1});
                work.read(out, p.width * 12, [&](const unsigned char *data) {
                    std::memcpy(dst.ptr<float>() + i * 3, data, p.width * 12);
                });
            }
        },
        true);
#else
    (void)src, (void)levels, (void)dst;
    return false;
#endif
}

bool contourBand(const cv::Mat &base, const cv::Mat &margin, const cv::Mat &field,
                 const cv::Mat &quality, const cv::Mat &coefficients, const cv::Mat &xs,
                 const cv::Mat &ys, bool dirty, cv::Mat &dst, int reach, int top, float bias) {
#if DEWARPER_GPU
    const bool packed = reach != 0;
    for (const auto *m : {&field, &quality, &coefficients, &xs, &ys})
        if (m->dims != 2 || m->empty() || !m->isContinuous() || m->type() != CV_32FC1)
            return false;
    if (base.dims != 2 || base.empty() || !base.isContinuous() || base.total() > 10000000 ||
        field.size() != quality.size() || field.total() > 10000000 ||
        coefficients.size() != cv::Size(20, 1024) || xs.total() != std::size_t(base.cols) ||
        ys.total() > std::size_t(base.rows) || xs.total() * ys.total() > 9000000 ||
        !cv::checkRange(xs, true, nullptr, -2, field.cols + 2) ||
        !cv::checkRange(ys, true, nullptr, -2, field.rows + 2))
        return false;
    if (packed) {
        if (reach < 1 || reach > 4 || top < 0 || top > base.rows - int(ys.total()) ||
            base.type() != CV_8UC1 || !std::isfinite(bias) || std::abs(bias) > .5f)
            return false;
    } else if (base.type() != CV_32FC1 || margin.type() != CV_32FC1 || !margin.isContinuous() ||
               base.size() != margin.size() || ys.total() != std::size_t(base.rows) || top ||
               bias != 0.f)
        return false;
    cv::Mat result(int(ys.total()), base.cols, CV_8U);
    std::vector<std::uint32_t> grid(coefficients.total() + xs.total() + ys.total() +
                                    (packed ? 5 : 0));
    std::memcpy(grid.data(), coefficients.data, coefficients.total() * sizeof(float));
    std::size_t i = coefficients.total();
    for (const auto *axis : {&xs, &ys})
        for (std::size_t j = 0; j < axis->total(); ++j)
            grid[i++] = static_cast<std::uint32_t>(cvRound(axis->ptr<float>()[j] * 32.f));
    if (packed) {
        const auto kernel = cv::getGaussianKernel(5, bias != 0.f ? .81 : .62, CV_32F);
        std::memcpy(grid.data() + i, kernel.data, 5 * sizeof(float));
    }
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            Params p;
            p.width = base.cols;
            p.height = result.rows;
            p.ksize_x = field.cols;
            p.ksize_y = field.rows;
            p.words = static_cast<std::uint32_t>((result.total() + 3) / 4);
            p.op = dirty;
            const auto table = work.table(grid);
            auto pair = [&](const cv::Mat &a, const cv::Mat &b) {
                const auto bytes = a.total() * sizeof(float);
                const auto buffer =
                    work.buffer(bytes * 2, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
                work.write(buffer, a.data, bytes);
                d.api.QueueWriteBuffer(d.queue, buffer, bytes, b.data, bytes);
                return buffer;
            };
            const auto data = pair(field, quality);
            WGPUBuffer masks;
            if (packed) {
                p.border = cv::BORDER_REFLECT_101;
                p.level = reach;
                p.in_step = base.rows;
                p.off_y = top;
                std::memcpy(&p.off_x, &bias, sizeof(bias));
                masks =
                    work.buffer(base.total(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
                work.write(masks, base.data, base.total());
            } else
                masks = pair(base, margin);
            const auto out =
                work.buffer(p.words * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
            work.run(kContours, p, table, data, masks, out, {(p.words + 127) / 128, 1});
            work.read(out, p.words * 4,
                      [&](const unsigned char *v) { std::memcpy(result.data, v, result.total()); });
        },
        true);
    if (done)
        dst = std::move(result);
    return done;
#else
    (void)base, (void)margin, (void)field, (void)quality, (void)coefficients, (void)xs, (void)ys,
        (void)dirty, (void)dst, (void)reach, (void)top, (void)bias;
    return false;
#endif
}

bool pickPlate(const std::vector<cv::Mat> &costs, int top, int rows, cv::Mat &dst) {
#if DEWARPER_GPU
    if (costs.size() < 2 || costs.size() > 16 || top < 0 || rows <= 0)
        return false;
    const cv::Mat &first = costs.front();
    if (first.empty() || first.dims != 2 || rows > first.rows || top > first.rows - rows ||
        first.total() > 12000000 / costs.size() || first.cols > 16000 || first.total() > 2000000)
        return false;
    for (const auto &layer : costs)
        if (layer.dims != 2 || layer.type() != CV_32FC1 || layer.size() != first.size() ||
            !layer.isContinuous())
            return false;
    cv::Mat result(rows * 2, first.cols * 2, CV_8U);
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            Params p;
            p.width = result.cols;
            p.height = result.rows;
            p.in_step = first.rows;
            p.off_y = 2 * top;
            p.level = static_cast<std::uint32_t>(costs.size());
            p.words = static_cast<std::uint32_t>(result.total() / 4);
            const auto dummy = work.buffer(4, WGPUBufferUsage_Storage);
            const auto scratch = work.buffer(4, WGPUBufferUsage_Storage);
            const auto bytes = first.total() * sizeof(float);
            const auto data = work.buffer(bytes * costs.size(),
                                          WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
            const auto out =
                work.buffer(result.total(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
            for (std::size_t i = 0; i < costs.size(); i++)
                d.api.QueueWriteBuffer(d.queue, data, i * bytes, costs[i].data, bytes);
            work.run(kPickPlate, p, dummy, data, scratch, out, {(p.words + 127) / 128, 1});
            work.read(out, result.total(), [&](const unsigned char *ptr) {
                std::memcpy(result.data, ptr, result.total());
            });
        },
        true);
    if (done)
        dst = std::move(result);
    return done;
#else
    (void)costs, (void)top, (void)rows, (void)dst;
    return false;
#endif
}

bool inkGate(const cv::Mat &ink, const cv::Mat &levels, const cv::Mat &region,
             const cv::Mat &kernel, float blur, float floor, cv::Mat &dst) {
#if DEWARPER_GPU
    if (ink.empty() || ink.dims != 2 || ink.type() != CV_32F || ink.total() > 32000000 ||
        !ink.isContinuous() || levels.dims != 2 || levels.type() != CV_32F ||
        levels.size() != ink.size() || !levels.isContinuous() || region.dims != 2 ||
        region.type() != CV_8U || region.size() != ink.size() || !region.isContinuous() ||
        kernel.dims != 2 || kernel.type() != CV_8U || kernel.cols != kernel.rows ||
        (kernel.cols != 3 && kernel.cols != 5) ||
        !kernel.at<std::uint8_t>(kernel.rows / 2, kernel.cols / 2) || !(blur >= 0 && blur <= 3) ||
        !(floor >= 0 && floor <= 1))
        return false;
    cv::Mat result(ink.size(), CV_8U);
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            Params p;
            p.width = ink.cols;
            p.height = ink.rows;
            p.words = static_cast<std::uint32_t>(ink.total());
            p.ksize_x = kernel.cols / 2;
            for (int y = 0; y < kernel.rows; y++)
                for (int x = 0; x < kernel.cols; x++)
                    if (kernel.at<std::uint8_t>(y, x))
                        p.op |= 1u << (y * kernel.cols + x);
            std::memcpy(&p.level, &blur, sizeof(blur));
            std::memcpy(&p.border, &floor, sizeof(floor));
            auto load = [&](const cv::Mat &image) {
                auto bytes = image.total() * image.elemSize();
                auto buffer = work.buffer((bytes + 3) / 4 * 4,
                                          WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
                work.write(buffer, image.data, bytes);
                return buffer;
            };
            const auto input = load(ink);
            const auto map = load(levels);
            const auto flags = load(region);
            const auto out = work.buffer((p.words + 3) / 4 * 4,
                                         WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
            work.run(kInkGate, p, map, input, flags, out, {(p.words + 511) / 512, 1});
            work.read(out, p.words,
                      [&](const unsigned char *ptr) { std::memcpy(result.data, ptr, p.words); });
        },
        true);
    if (done)
        dst = std::move(result);
    return done;
#else
    (void)ink, (void)levels, (void)region, (void)kernel, (void)blur, (void)floor, (void)dst;
    return false;
#endif
}

bool componentPeaks(const cv::Mat &ink, const cv::Mat &gradient, const cv::Mat &labels,
                    const cv::Mat &nearby, const cv::Mat &heads, cv::Mat &peaks) {
#if DEWARPER_GPU
    const auto matches = [&](const cv::Mat &image, int type) {
        return image.dims == 2 && image.type() == type && image.isContinuous() &&
               image.size() == ink.size();
    };
    if (ink.empty() || ink.total() > 32000000 || !matches(ink, CV_32F) ||
        !matches(gradient, CV_32F) || !matches(labels, CV_32S) || !matches(nearby, CV_8U) ||
        (!heads.empty() && !matches(heads, CV_8U)) || peaks.dims != 2 || peaks.rows != 3 ||
        peaks.cols < 1 || peaks.cols > 1000000 || !peaks.isContinuous() || peaks.type() != CV_32S)
        return false;
    bool ok = false;
    return onGpu(
               [&](const GpuDevice &d) {
                   Work work(d);
                   Params p;
                   const auto groups = static_cast<std::uint32_t>(peaks.cols);
                   p.runs = groups;
                   p.op = !heads.empty();
                   constexpr auto upload = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
                   std::vector<std::uint32_t> values(3 * groups + 1);
                   const auto bytes = values.size() * sizeof(std::uint32_t);
                   const auto out = work.buffer(bytes, upload | WGPUBufferUsage_CopySrc);
                   work.write(out, values.data(), bytes);
                   constexpr std::uint32_t batch = 16000000;
                   const auto count = static_cast<std::uint32_t>(ink.total());
                   for (std::uint32_t begin = 0; begin < count; begin += batch) {
                       p.words = std::min(batch, count - begin);
                       const auto span = p.words * sizeof(float);
                       const auto offset = begin * sizeof(float);
                       const auto padded = (p.words + 3) / 4 * 4;
                       const auto data = work.buffer(span * 2, upload);
                       const auto ids = work.buffer(span, upload);
                       const auto flags = work.buffer(heads.empty() ? padded : 2 * padded, upload);
                       work.write(data, ink.data + offset, span);
                       work.write(data, gradient.data + offset, span, span);
                       work.write(ids, labels.data + offset, span);
                       work.write(flags, nearby.data + begin, p.words);
                       if (!heads.empty())
                           work.write(flags, heads.data + begin, p.words, padded);
                       work.run(kComponentPeaks, p, ids, data, out, flags,
                                {(p.words + 1023) / 1024, 1});
                   }
                   work.read(out, bytes, [&](const unsigned char *ptr) {
                       std::memcpy(values.data(), ptr, bytes);
                       if (values.back())
                           return;
                       for (std::uint32_t i = 0; i < 2 * groups; ++i) {
                           const auto v = values[i];
                           if (v)
                               values[i] = (v & 0x80000000u) ? v ^ 0x80000000u : ~v;
                       }
                       std::memcpy(peaks.data, values.data(),
                                   peaks.total() * sizeof(std::uint32_t));
                       ok = true;
                   });
               },
               true) &&
           ok;
#else
    (void)ink, (void)gradient, (void)labels, (void)nearby, (void)heads, (void)peaks;
    return false;
#endif
}

bool componentStats(const cv::Mat &src, cv::Mat &labels, cv::Mat &stats, cv::Mat *centroids) {
#if DEWARPER_GPU
    if (src.type() != CV_8UC1 || src.dims != 2 || src.cols < 2 || src.rows < 2 ||
        src.cols > 32768 || src.rows > 32768 || src.total() > 63000000 || !src.isContinuous() ||
        labels.type() != CV_32S || labels.size() != src.size() || !labels.isContinuous() ||
        labels.data == src.data)
        return false;
    const int w = src.cols, h = src.rows;
    const std::uint32_t nx = (w + 1) / 2, ny = (h + 1) / 2, count = nx * ny;
    bool valid = false;
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            Params p;
            p.width = w;
            p.height = h;
            p.words = count;
            p.in_step = nx;
            auto data = work.buffer(src.total(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
            work.write(data, src.data, src.total());
            auto table = work.buffer(16, WGPUBufferUsage_Storage);
            auto parents = work.buffer((count + 1) * 4, WGPUBufferUsage_Storage);
            auto out = work.buffer(count * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
            for (Kernel k : {kInitLabel, kUnionLabel, kReadLabel})
                work.run(k, p, table, data, parents, out, {(count + 255) / 256, 1});
            work.read(out, count * 4, [&](const unsigned char *v) {
                const auto *blocks = reinterpret_cast<const std::uint32_t *>(v);
                auto *lab = labels.ptr<int>();
                std::memset(lab, 0, src.total() * sizeof(int));
                std::vector<int> ids(count, 0);
                std::vector<std::array<int, 5>> boxes(1);
                std::vector<std::array<double, 2>> sums;
                if (centroids)
                    sums.resize(1, {0., 0.});
                std::uint32_t i = 0;
                for (int y0 = 0; y0 < h; y0 += 2) {
                    auto *row0 = lab + static_cast<std::size_t>(y0) * w;
                    auto *row1 = y0 + 1 < h ? row0 + w : nullptr;
                    for (int x0 = 0; x0 < w; x0 += 2, ++i) {
                        const auto value = blocks[i];
                        if (!value)
                            continue;
                        const auto root = value >> 4;
                        if (root > i || (root != i && !ids[root]))
                            return;
                        if ((x0 == w - 1 && (value & 10)) || (y0 == h - 1 && (value & 12)) ||
                            !(value & 15))
                            return;
                        if (i == root) {
                            if (boxes.size() >= 1000000)
                                return;
                            ids[i] = static_cast<int>(boxes.size());
                            boxes.push_back({w, h, -1, -1, 0});
                            if (centroids)
                                sums.push_back({0., 0.});
                        }
                        const int id = ids[root];
                        auto &box = boxes[id];
                        double sx = 0., sy = 0.;
                        int added = 0;
                        if (value & 1) {
                            row0[x0] = id;
                            box[0] = std::min(box[0], x0);
                            box[1] = std::min(box[1], y0);
                            box[2] = std::max(box[2], x0);
                            box[3] = std::max(box[3], y0);
                            sx += x0;
                            sy += y0;
                            ++added;
                        }
                        if (value & 2) {
                            const int x = x0 + 1;
                            row0[x] = id;
                            box[0] = std::min(box[0], x);
                            box[1] = std::min(box[1], y0);
                            box[2] = std::max(box[2], x);
                            box[3] = std::max(box[3], y0);
                            sx += x;
                            sy += y0;
                            ++added;
                        }
                        if (value & 4) {
                            const int y = y0 + 1;
                            row1[x0] = id;
                            box[0] = std::min(box[0], x0);
                            box[1] = std::min(box[1], y);
                            box[2] = std::max(box[2], x0);
                            box[3] = std::max(box[3], y);
                            sx += x0;
                            sy += y;
                            ++added;
                        }
                        if (value & 8) {
                            const int x = x0 + 1, y = y0 + 1;
                            row1[x] = id;
                            box[0] = std::min(box[0], x);
                            box[1] = std::min(box[1], y);
                            box[2] = std::max(box[2], x);
                            box[3] = std::max(box[3], y);
                            sx += x;
                            sy += y;
                            ++added;
                        }
                        box[4] += added;
                        if (centroids) {
                            sums[id][0] += sx;
                            sums[id][1] += sy;
                        }
                    }
                }
                int background = w * h;
                double fg_x = 0., fg_y = 0.;
                for (std::size_t k = 1; k < boxes.size(); ++k) {
                    auto &box = boxes[k];
                    box[2] += 1 - box[0];
                    box[3] += 1 - box[1];
                    background -= box[4];
                    if (centroids) {
                        fg_x += sums[k][0];
                        fg_y += sums[k][1];
                    }
                }
                if (!background)
                    boxes[0] = {-1, std::numeric_limits<int>::max(), 0, 0, 0};
                else {
                    int left = w, right = -1;
                    for (int y = 0; y < h && (left > 0 || right < w - 1); ++y) {
                        int x = 0;
                        while (x < left && lab[y * w + x])
                            ++x;
                        left = x;
                        x = w - 1;
                        while (x > right && lab[y * w + x])
                            --x;
                        right = x;
                    }
                    int first = 0, last = h * w - 1;
                    while (lab[first])
                        ++first;
                    while (lab[last])
                        --last;
                    boxes[0] = {left, first / w, right - left + 1, last / w + 1 - first / w,
                                background};
                }
                stats = cv::Mat(static_cast<int>(boxes.size()), 5, CV_32S, boxes.data(),
                                sizeof(boxes[0]))
                            .clone();
                if (centroids) {
                    centroids->create(static_cast<int>(boxes.size()), 2, CV_64F);
                    if (background) {
                        const double total_x = 0.5 * double(h) * double(w) * double(w - 1);
                        const double total_y = 0.5 * double(w) * double(h) * double(h - 1);
                        centroids->at<double>(0, 0) = (total_x - fg_x) / background;
                        centroids->at<double>(0, 1) = (total_y - fg_y) / background;
                    } else {
                        centroids->at<double>(0, 0) = std::numeric_limits<double>::quiet_NaN();
                        centroids->at<double>(0, 1) = std::numeric_limits<double>::quiet_NaN();
                    }
                    for (std::size_t k = 1; k < boxes.size(); ++k) {
                        centroids->at<double>(static_cast<int>(k), 0) = sums[k][0] / boxes[k][4];
                        centroids->at<double>(static_cast<int>(k), 1) = sums[k][1] / boxes[k][4];
                    }
                }
                valid = true;
            });
        },
        true);
    return done && valid;
#else
    (void)src, (void)labels, (void)stats, (void)centroids;
    return false;
#endif
}

bool finishLight(const cv::Mat &src, const cv::Mat &gain, const cv::Mat &levels, cv::Mat &dst) {
#if DEWARPER_GPU
    if (src.type() != CV_32FC3 || src.dims != 2 || src.empty() || !src.isContinuous() ||
        src.total() > 75000000 || gain.type() != CV_32FC1 || gain.size() != src.size() ||
        !gain.isContinuous() || levels.type() != CV_32FC1 || levels.total() != 258 ||
        !levels.isContinuous())
        return false;
    const auto *cuts = levels.ptr<float>();
    if (!std::is_sorted(cuts, cuts + 255) || !cv::checkRange(levels) || cuts[0] < 1e-8f ||
        !std::all_of(cuts + 255, cuts + 258, [](float v) { return v >= .01f && v <= 16.f; }))
        return false;
    cv::Mat result(src.size(), CV_8UC3);
    std::vector<std::uint32_t> thresholds(258);
    std::memcpy(thresholds.data(), cuts, 258 * sizeof(float));
    bool valid = true;
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            constexpr std::size_t stripe = 9600000;
            for (std::size_t i = 0; i < src.total() && valid; i += stripe) {
                Work work(d);
                Params p;
                const auto n = static_cast<std::uint32_t>(std::min(src.total() - i, stripe));
                p.width = n * 3;
                p.words = (p.width + 3) / 4;
                const auto groups = (p.words + 127) / 128;
                const auto bytes = (p.words + groups) * 4;
                auto table = work.table(thresholds);
                const auto usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
                auto data = work.buffer(n * 12, usage);
                work.write(data, src.ptr<float>() + i * 3, n * 12);
                auto factors = work.buffer(n * 4, usage);
                work.write(factors, gain.ptr<float>() + i, n * 4);
                auto out = work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
                work.run(kFinish, p, table, data, factors, out, {groups, 1});
                work.read(out, bytes, [&](const unsigned char *v) {
                    valid = std::all_of(v + p.words * 4, v + bytes,
                                        [](unsigned char a) { return a == 0; });
                    if (valid)
                        std::memcpy(result.ptr() + i * 3, v, p.width);
                });
            }
        },
        true);
    if (done && valid)
        dst = std::move(result);
    return done && valid;
#else
    (void)src, (void)gain, (void)levels, (void)dst;
    return false;
#endif
}

bool quantize(const cv::Mat &src, const cv::Mat &levels, cv::Mat &dst) {
#if DEWARPER_GPU
    if (src.depth() != CV_32F || src.dims != 2 || src.empty() || !src.isContinuous() ||
        (src.channels() != 1 && src.channels() != 3) || src.total() > 75000000 ||
        levels.type() != CV_32FC1 || levels.total() != 255 || !levels.isContinuous())
        return false;
    const auto *cuts = levels.ptr<float>();
    if (!std::is_sorted(cuts, cuts + 255) || !cv::checkRange(levels))
        return false;
    std::vector<std::uint32_t> thresholds(255);
    std::memcpy(thresholds.data(), cuts, 255 * sizeof(float));
    cv::Mat result(src.size(), CV_MAKETYPE(CV_8U, src.channels()));
    const auto count = src.total() * src.channels();
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            constexpr std::size_t stripe = 1u << 24;
            for (std::size_t i = 0; i < count; i += stripe) {
                Work work(d);
                Params p;
                p.width = static_cast<std::uint32_t>(std::min(count - i, stripe));
                p.words = (p.width + 3) / 4;
                auto in =
                    work.buffer(p.width * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
                work.write(in, src.ptr<float>() + i, p.width * 4);
                auto table = work.table(thresholds);
                auto scratch = work.buffer(16, WGPUBufferUsage_Storage);
                auto out =
                    work.buffer(p.words * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
                work.run(kQuantize, p, table, in, scratch, out, {(p.words + 127) / 128, 1});
                work.read(out, p.words * 4, [&](const unsigned char *data) {
                    std::memcpy(result.ptr() + i, data, p.width);
                });
            }
        },
        true);
    if (done)
        dst = std::move(result);
    return done;
#else
    (void)src, (void)levels, (void)dst;
    return false;
#endif
}

bool sampleArea(const cv::Mat &src, double fx, double fy, cv::Mat &dst) {
#if DEWARPER_GPU
    return sampleAreaOnGpu(src, fx, fy, dst, true);
#else
    (void)src, (void)fx, (void)fy, (void)dst;
    return false;
#endif
}

bool binaryRuns(const cv::Mat &src, int close, int open, cv::Mat &dst) {
#if DEWARPER_GPU
    if (src.type() != CV_8UC1 || src.dims != 2 || src.empty() || !src.isContinuous() ||
        src.cols > 65535 || src.rows > 65535 || src.total() > 75000000 || close < 1 || open < 1 ||
        close % 2 == 0 || open % 2 == 0 || close / 2 + open / 2 > 128 ||
        !cv::checkRange(src, true, nullptr, 0., 2.))
        return false;
    cv::Mat result(src.size(), CV_8UC1);
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            Params p;
            p.width = src.cols;
            p.height = src.rows;
            p.in_step = src.cols;
            p.words = (p.width + 3) / 4;
            p.ksize_x = close / 2;
            p.ksize_y = open / 2;
            const std::size_t bytes = std::size_t(p.words) * p.height * 4;
            auto in = work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
            work.write(in, src.ptr(), src.total());
            auto table = work.buffer(16, WGPUBufferUsage_Storage);
            auto scratch = work.buffer(16, WGPUBufferUsage_Storage);
            auto across = work.buffer(bytes, WGPUBufferUsage_Storage);
            auto out = work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
            work.run(kBinaryRuns, p, table, in, scratch, across, {(p.width + 511) / 512, p.height});
            p.op = 1;
            work.run(kBinaryRuns, p, table, in, across, out, {(p.height + 511) / 512, p.words});
            work.read(out, bytes, [&](const unsigned char *data) {
                for (int y = 0; y < src.rows; ++y)
                    std::memcpy(result.ptr(y), data + y * p.words * 4, src.cols);
            });
        },
        true);
    if (done)
        dst = std::move(result);
    return done;
#else
    (void)src, (void)close, (void)open, (void)dst;
    return false;
#endif
}

bool rowMedians(const cv::Mat &src, int width, cv::Mat &dst) {
#if DEWARPER_GPU
    if (src.type() != CV_32FC1 || src.dims != 2 || !src.isContinuous() || src.rows < 1 ||
        src.rows > 4096 || src.cols < width || src.cols > 4096 || width < 24 || width > 128 ||
        !cv::checkRange(src, true, nullptr, 0., 65536.))
        return false;
    const int step = width / 2, columns = (src.cols - width) / step + 1;
    cv::Mat result(columns, src.rows, CV_32F);
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            Params p;
            p.width = src.cols;
            p.height = src.rows;
            p.ksize_x = width;
            p.in_step = step;
            p.words = columns;
            const auto bytes = src.total() * sizeof(float);
            const auto count = result.total();
            auto dummy = work.buffer(4, WGPUBufferUsage_Storage);
            auto scratch = work.buffer(4, WGPUBufferUsage_Storage);
            auto data = work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
            auto out = work.buffer(count * 2 * sizeof(float),
                                   WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
            work.write(data, src.data, bytes);
            work.run(kRowMedians, p, dummy, data, scratch, out, {p.words, p.height});
            work.read(out, count * 2 * sizeof(float), [&](const unsigned char *ptr) {
                auto *values = result.ptr<float>();
                for (std::size_t j = 0; j < count; ++j) {
                    float pair[2];
                    std::memcpy(pair, ptr + j * sizeof(pair), sizeof(pair));
                    values[j] = (pair[0] + pair[1]) * .5f;
                }
            });
        },
        true);
    if (done)
        dst = std::move(result);
    return done;
#else
    (void)src, (void)width, (void)dst;
    return false;
#endif
}

bool glareSample(const cv::Mat &gray, const cv::Mat &solid, const cv::Mat &grain,
                 const cv::Mat &indices, cv::Mat &sums) {
#if DEWARPER_GPU
    if (gray.type() != CV_8UC1 || gray.dims != 2 || gray.cols < 12 || gray.rows < 12 ||
        gray.cols > 32768 || gray.rows > 32768 || gray.total() > 32000000 ||
        solid.type() != CV_8UC1 || solid.size() != gray.size() || grain.type() != CV_8UC1 ||
        grain.size() != gray.size() || indices.type() != CV_32SC1 || indices.rows != 1 ||
        indices.empty() || indices.cols > 8000000 ||
        !cv::checkRange(indices, true, nullptr, 0., static_cast<double>(gray.total())))
        return false;
    return onGpu(
        [&](const GpuDevice &d) {
            Work work(d);
            Params p;
            p.width = gray.cols;
            p.height = gray.rows;
            p.border = cv::BORDER_REFLECT_101;
            p.words = indices.cols;
            auto pixels = work.image(gray, p.in_step);
            auto support = work.image(solid, p.in_step);
            auto texture = work.image(grain, p.in_step);
            const auto bytes = indices.total() * sizeof(std::uint32_t);
            auto out = work.buffer(2 * bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst |
                                                  WGPUBufferUsage_CopySrc);
            work.write(out, indices.data, bytes);
            work.run(kGlareSample, p, pixels, support, texture, out, {(p.words + 127) / 128, 1});
            work.read(out, 2 * bytes, [&](const unsigned char *ptr) {
                sums.create(2, p.words, CV_32S);
                std::memcpy(sums.ptr(0), ptr, bytes);
                std::memcpy(sums.ptr(1), ptr + bytes, bytes);
            });
        },
        true);
#else
    (void)gray, (void)solid, (void)grain, (void)indices, (void)sums;
    return false;
#endif
}

bool lineRidges(const cv::Mat &src, const cv::Mat &kernels, const cv::Vec4f &limits, cv::Mat &dst) {
    cv::Mat result;
    if (!lineCandidates(src, kernels, limits, result) ||
        !cv::checkRange(result, true, nullptr, 0., 4.))
        return false;
    dst = std::move(result);
    return true;
}

bool lineCandidates(const cv::Mat &src, const cv::Mat &kernels, const cv::Vec4f &limits,
                    cv::Mat &dst) {
#if DEWARPER_GPU
    const int length = kernels.cols;
    if (length < 9 || length > 31 || length % 2 == 0 || kernels.rows != 8 * length ||
        kernels.type() != CV_32FC1 || src.type() != CV_32FC1 || src.dims != 2 ||
        src.rows < length || src.cols < length || src.cols > 65536 || src.rows > 65536 ||
        !src.isContinuous() || !cv::checkRange(src, true, nullptr, -4., 4.))
        return false;
    std::vector<std::uint32_t> table;
    for (const float value : limits.val) {
        if (!(value >= 1.e-6f && value <= 16.f))
            return false;
        table.push_back(0);
        std::memcpy(&table.back(), &value, sizeof(value));
    }
    const int radius = length / 2;
    for (int row = 0; row < kernels.rows; row += length) {
        const auto kernel = kernels.rowRange(row, row + length);
        const int count = cv::countNonZero(kernel);
        if (count < radius || count > length)
            return false;
        const float weight = 1.f / count;
        table.push_back(count);
        table.push_back(0);
        std::memcpy(&table.back(), &weight, sizeof(weight));
        for (int y = 0; y < length; ++y)
            for (int x = 0; x < length; ++x) {
                const float v = kernel.at<float>(y, x);
                if (v == 0)
                    continue;
                if (v != weight)
                    return false;
                table.push_back(static_cast<std::uint32_t>(x - radius));
                table.push_back(static_cast<std::uint32_t>(y - radius));
            }
    }
    cv::Mat result(src.size(), CV_8UC1);
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            const int pad = radius + 2;
            const int step = std::min(32768, 10000000 / src.cols - 2 * pad);
            for (int top = 0; top < src.rows; top += step) {
                const int end = std::min(top + step, src.rows), first = std::max(0, top - pad),
                          last = std::min(src.rows, end + pad);
                Work work(d);
                Params p;
                p.width = src.cols;
                p.height = last - first;
                p.border = cv::BORDER_REFLECT;
                p.ksize_x = radius;
                const std::size_t bytes = std::size_t(p.width) * p.height * sizeof(float);
                auto in = work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
                work.write(in, src.ptr(first), bytes);
                auto weights = work.table(table);
                auto scratch = work.buffer(16, WGPUBufferUsage_Storage);
                auto bounds = work.buffer(2 * bytes, WGPUBufferUsage_Storage);
                work.run(kLineBounds, p, weights, in, scratch, bounds,
                         {(p.width + 127) / 128, p.height});
                p.words = (p.width + 3) / 4;
                p.off_y = top - first;
                const auto rows = static_cast<std::uint32_t>(end - top);
                auto out = work.buffer(p.words * rows * 4,
                                       WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
                work.run(kLineRidges, p, weights, bounds, scratch, out,
                         {(p.words + 127) / 128, rows});
                work.read(out, p.words * rows * 4, [&](const unsigned char *data) {
                    for (int y = top; y < end; ++y)
                        std::memcpy(result.ptr(y), data + (y - top) * p.words * 4, src.cols);
                });
            }
        },
        true);
    if (!done)
        return false;
    dst = std::move(result);
    return true;
#else
    (void)src, (void)kernels, (void)limits, (void)dst;
    return false;
#endif
}

bool ridges(const cv::Mat &src, cv::Mat &dst, float threshold) {
#if DEWARPER_GPU
    if (src.type() != CV_32FC1 || src.dims != 2 || src.empty() || !src.isContinuous() ||
        src.cols > 65536 || !(threshold >= 1.e-6f && threshold <= 16.f) ||
        !cv::checkRange(src, true, nullptr, -256., 256.))
        return false;
    cv::Mat result(src.size(), CV_8UC1);
    const bool done = onGpu(
        [&](const GpuDevice &d) {
            const int step = std::min(32768, 12000000 / src.cols - 4);
            for (int top = 0; top < src.rows; top += step) {
                const int end = std::min(top + step, src.rows), first = std::max(0, top - 2),
                          last = std::min(src.rows, end + 2);
                Work work(d);
                Params p;
                p.width = src.cols;
                p.height = last - first;
                p.off_y = top - first;
                std::memcpy(&p.op, &threshold, sizeof(threshold));
                const std::size_t bytes = std::size_t(p.width) * p.height * sizeof(float);
                const std::size_t pixels = std::size_t(p.width) * (end - top);
                p.words = static_cast<std::uint32_t>((pixels + 3) / 4);
                auto in = work.buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
                work.write(in, src.ptr(first), bytes);
                auto table = work.buffer(16, WGPUBufferUsage_Storage);
                auto scratch = work.buffer(16, WGPUBufferUsage_Storage);
                auto out =
                    work.buffer(p.words * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
                work.run(kRidgeMask, p, table, in, scratch, out, {(p.words + 127) / 128, 1});
                work.read(out, p.words * 4, [&](const unsigned char *data) {
                    std::memcpy(result.ptr(top), data, pixels);
                });
            }
        },
        true);
    if (done)
        dst = std::move(result);
    return done;
#else
    (void)src;
    (void)dst;
    (void)threshold;
    return false;
#endif
}
bool applyGain(const cv::Mat &src, const cv::Mat &gain, const cv::Mat &columns, float limit,
               cv::Mat &dst) {
#if DEWARPER_GPU
    if (src.dims != 2 || src.type() != CV_8UC3 || src.empty() || src.cols > 32768 ||
        src.rows > 32768 || gain.type() != CV_32FC3 || gain.rows != src.rows || gain.cols < 1 ||
        gain.cols > src.cols || !gain.isContinuous() || columns.type() != CV_32FC3 ||
        columns.rows != 1 || columns.cols != src.cols || !(limit >= 0 && limit <= 1) ||
        !cv::checkRange(gain, true, nullptr, 0., 8.))
        return false;
    for (int i = 0; i < src.cols; ++i) {
        const auto &v = columns.at<cv::Vec3f>(0, i);
        if (!(v[0] >= 0 && v[0] < gain.cols && std::floor(v[0]) == v[0] && v[1] >= 0 && v[2] >= 0 &&
              v[1] + v[2] == 1))
            return false;
    }
    cv::Mat result(src.size(), src.type());
    const bool ok = onGpu(
        [&](const GpuDevice &d) {
            const int step = std::min(32768, 16000000 / (3 * src.cols));
            for (int top = 0; top < src.rows; top += step) {
                const int end = std::min(top + step, src.rows);
                Work work(d);
                Params p;
                p.width = src.cols;
                p.height = end - top;
                p.words = static_cast<std::uint32_t>(Work::imageRow(src.cols * 3) / 4);
                p.ksize_x = gain.cols;
                p.off_y = p.width * 3;
                std::memcpy(&p.level, &limit, sizeof(limit));
                const std::size_t count = std::size_t{p.height} * p.ksize_x * 3;
                std::vector<std::uint32_t> values(p.off_y + count);
                std::memcpy(values.data(), columns.data, p.off_y * sizeof(float));
                std::memcpy(values.data() + p.off_y, gain.ptr(top), count * sizeof(float));
                const auto input = src.rowRange(top, end).reshape(1);
                auto output = result.rowRange(top, end).reshape(1);
                auto table = work.table(values), in = work.image(input, p.in_step),
                     scratch = work.buffer(16, WGPUBufferUsage_Storage),
                     out = work.image(input.size());
                work.run(kApplyGain, p, table, in, scratch, out, {(p.words + 127) / 128, p.height});
                work.read(out, input.size(), output);
            }
        },
        true);
    if (ok)
        dst = std::move(result);
    return ok;
#else
    (void)src, (void)gain, (void)columns, (void)limit, (void)dst;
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

void resizeArea(const cv::Mat &src, cv::Mat &dst, cv::Size size, double scale) {
#if DEWARPER_GPU
    if (gpu_analysis && src.total() >= 4000000) {
        const double fx = size.empty() ? scale : double(size.width) / src.cols;
        const double fy = size.empty() ? scale : double(size.height) / src.rows;
        if (sampleAreaOnGpu(src, fx, fy, dst, false))
            return;
    }
#endif
    cv::resize(src, dst, size, scale, scale, cv::INTER_AREA);
}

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
int connectedComponentsWithStats(const cv::Mat &src, cv::Mat &labels, cv::Mat &stats,
                                 cv::Mat &centroids, int connectivity) {
#if DEWARPER_GPU
    if (gpu_analysis && connectivity == 8 && src.type() == CV_8UC1 && src.isContinuous() &&
        src.total() >= 4000000 && src.total() <= 63000000 && src.cols >= 2 && src.rows >= 2) {
        labels.create(src.size(), CV_32S);
        if (gpu::componentStats(src, labels, stats, &centroids) && !stats.empty())
            return stats.rows;
    }
#endif
    return cv::connectedComponentsWithStats(src, labels, stats, centroids, connectivity, CV_32S);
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
