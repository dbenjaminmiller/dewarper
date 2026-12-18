#include "gpu_render.hpp"
#include "gpu_choice.hpp"
#include "gpu_device.hpp"
#include "gpu_mapping.hpp"
#include "gpu_resources.hpp"
#include "cache_memory.hpp"
#include "initialization_job.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#ifndef DEWARPER_GPU
#define DEWARPER_GPU 0
#endif
#if DEWARPER_GPU
#include <webgpu/webgpu.h>
#include "gpu_dawn.hpp"
#endif

namespace dewarper {
namespace detail {
#if DEWARPER_GPU
const char *gpuShaderSource();
#endif

namespace {
#if DEWARPER_GPU
void loadWebGpu(WebGpu &api) {
    useDawnProcs();
#define DEWARPER_WEBGPU_LOAD(name) api.name = &wgpu##name;
    DEWARPER_WEBGPU_FUNCTIONS(DEWARPER_WEBGPU_LOAD)
#undef DEWARPER_WEBGPU_LOAD
}

WGPUStringView view(const char *text) { return {text, std::strlen(text)}; }
std::string text(WGPUStringView view) {
    if (!view.data)
        return {};
    return view.length == WGPU_STRLEN ? std::string(view.data)
                                      : std::string(view.data, view.length);
}

enum Constant : std::uint32_t {
    kCosT,
    kSinT,
    kSFront,
    kSBack,
    kUFront,
    kUBack,
    kLeftMetric,
    kRightMetric,
    kEdgeDepthLeft,
    kEdgeSlopeLeft,
    kEdgeDepthRight,
    kEdgeSlopeRight,
    kTwist,
    kTaper,
    kCurvature,
    kSkew,
    kBend,
    kCoshHalf,
    kSinhHalf,
    kK2,
    kK3,
    kCoefficients,
    kEdges = kCoefficients + 8,
    kBounds = kEdges + 8,
    kHuZ = kBounds + 4,
    kHvZ,
    kHuD,
    kHvD,
    kReachU,
    kReachV,
    kRotation,
    kTranslation = kRotation + 9,
    kFocal = kTranslation + 3,
    kAspect,
    kCameraSkew,
    kRadial,
    kPrincipalX,
    kPrincipalY,
    kNormalizer,
    kKeystone,
    kTpsCx = kKeystone + 9,
    kTpsCy,
    kTpsScale,
    kAffineX,
    kAffineY = kAffineX + 3,
    kScale = kAffineY + 3,
    kMinDepth,
    kConstantCount
};
static_assert(kMinDepth == 85, "Constant must match gpu_render.wgsl's C_ constants");

struct Params {
    std::uint32_t out_width = 0, band_rows = 0, row0 = 0, turns = 0;
    std::uint32_t unrot_w = 0, unrot_h = 0, out_words = 0, out_mode = 0;
    std::uint32_t cubic_variant = 1, linear_variant = 1, fused = 0;
    std::uint32_t zero = 0;
    std::uint32_t src_w = 0, src_h = 0, src_step = 0, win_row0 = 0;
    std::uint32_t win_rows = 0;
    float scale = 1;
    std::uint32_t has_mask = 0, test_count = 0;
    std::uint32_t mask_w = 0, mask_h = 0, mask_step = 0, outside = 255;
    std::uint32_t n_table = 0, grid_n = 0;
    float grid_first = 0, grid_scale = 0;
    std::uint32_t series_terms = 0, has_z = 0, has_d = 0, has_keystone = 0;
    std::uint32_t z_nx = 0, z_ny = 0, d_nx = 0, d_ny = 0;
    std::uint32_t tps_count = 0, pad1 = 0, pad2 = 0, pad3 = 0;
    std::uint32_t off_s = 0, off_u = 0, off_grid = 0, off_z = 0;
    std::uint32_t off_dx = 0, off_dy = 0, off_sites = 0, off_weights = 0;
    std::uint32_t off_colx = 0, off_rowy = 0, off_cubic = 0, off_linear = 0;
    std::uint32_t off_test = 0, pad4 = 0, pad5 = 0, pad6 = 0;
    float consts[88 * 2] = {};
    void set(Constant k, double value) {
        const auto high = static_cast<float>(value);
        consts[2 * k] = high;
        consts[2 * k + 1] = static_cast<float>(value - high);
    }
};
static_assert(kConstantCount <= 88, "Params holds 88 constants");
static_assert(sizeof(Params) == (56 + 176) * 4, "Params must match gpu_render.wgsl");

std::vector<float> fixedPointWeights(int size) {
    constexpr int fractions = 32, one = 1 << 15;
    std::vector<float> taps(fractions * size);
    for (int i = 0; i < fractions; ++i) {
        const float x = i * (1.f / fractions);
        float *c = &taps[i * size];
        if (size == 2) {
            c[0] = 1.f - x;
            c[1] = x;
        } else {
            const float a = -0.75f;
            c[0] = ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a;
            c[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
            c[2] = ((a + 2) * (1 - x) - (a + 3)) * (1 - x) * (1 - x) + 1;
            c[3] = 1.f - c[0] - c[1] - c[2];
        }
    }
    const int cell = size * size;
    std::vector<int> table((fractions * fractions + 1) * cell, 0);
    for (int i = 0; i < fractions; ++i)
        for (int j = 0; j < fractions; ++j) {
            int *weights = &table[(i * fractions + j) * cell];
            int sum = 0;
            for (int k1 = 0; k1 < size; ++k1)
                for (int k2 = 0; k2 < size; ++k2)
                    sum += weights[k1 * size + k2] =
                        cv::saturate_cast<short>(taps[i * size + k1] * taps[j * size + k2] * one);
            if (sum == one)
                continue;
            const int difference = sum - one, middle = size / 2;
            int high1 = middle, high2 = middle, low1 = middle, low2 = middle;
            for (int k1 = middle; k1 < middle + 2; ++k1)
                for (int k2 = middle; k2 < middle + 2; ++k2) {
                    if (weights[k1 * size + k2] < weights[low1 * size + low2])
                        low1 = k1, low2 = k2;
                    else if (weights[k1 * size + k2] > weights[high1 * size + high2])
                        high1 = k1, high2 = k2;
                }
            if (difference < 0)
                weights[high1 * size + high2] =
                    static_cast<short>(weights[high1 * size + high2] - difference);
            else
                weights[low1 * size + low2] =
                    static_cast<short>(weights[low1 * size + low2] - difference);
        }
    return std::vector<float>(table.begin(), table.end() - cell);
}

struct Random {
    std::uint64_t state;
    std::uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 33);
    }
    double uniform() { return next() / 2147483648.; }
};

struct Agreement {
    double max_difference = 0.;
    double differing = 0., beyond_one = 0.;
};
Agreement agreement(const cv::Mat &a, const cv::Mat &b) {
    cv::Mat difference;
    cv::absdiff(a, b, difference);
    difference = difference.reshape(1);
    Agreement result;
    cv::minMaxLoc(difference, nullptr, &result.max_difference);
    const double total = std::max<double>(1., difference.total());
    result.differing = cv::countNonZero(difference) / total;
    result.beyond_one = cv::countNonZero(difference > 1) / total;
    return result;
}

void copyRows(unsigned char *to, std::size_t to_step, const unsigned char *from,
              std::size_t from_step, int rows, std::size_t bytes) {
    parallelChunks(rows,
                   std::max<int>(1, static_cast<int>((1 << 22) / std::max<std::size_t>(bytes, 1))),
                   [&](int begin, int end) {
                       for (int y = begin; y < end; ++y)
                           std::memcpy(to + y * to_step, from + y * from_step, bytes);
                   });
}

#endif
} // namespace

#if DEWARPER_GPU
class Gpu : public std::enable_shared_from_this<Gpu> {
  public:
    explicit Gpu(std::string choice) : choice(std::move(choice)) {}
    void prepare() { begin(true); }
    bool ready() {
        begin(false);
        std::unique_lock<std::mutex> lock(state_mutex_);
        state_changed_.wait(lock, [&] { return state_ != State::Starting; });
        return state_ == State::Ready && !lost;
    }
    bool readyNow() {
        begin(true);
        std::lock_guard<std::mutex> lock(state_mutex_);
        return state_ == State::Ready && !lost;
    }
    bool started() {
        std::lock_guard<std::mutex> lock(state_mutex_);
        return state_ == State::Ready || state_ == State::Failed;
    }
    GpuStatus status() {
        const bool available = ready();
        std::lock_guard<std::mutex> lock(state_mutex_);
        return {available, lost && state_ == State::Ready
                               ? Message("the GPU was lost (%s)", description_)
                               : description_};
    }

    void *state(const std::string &name, const std::function<std::shared_ptr<void>()> &make) {
        std::lock_guard<std::mutex> lock(states_mutex_);
        auto &state = states_[name];
        if (!state)
            state = make();
        return state.get();
    }

    const std::string choice;
    std::mutex work;
    std::atomic<bool> lost{false};
    std::string error;
    WebGpu api;
    GpuOwned<WGPUInstance> instance;
    GpuOwned<WGPUDevice> device;
    GpuOwned<WGPUQueue> queue;
    GpuOwned<WGPUBindGroupLayout> group_layout;
    GpuOwned<WGPUComputePipeline> render_pipeline, calibrate_pipeline;
    std::uint32_t cubic_variant = 1, linear_variant = 1;
    bool fused = false;
    std::uint64_t max_binding = 0, max_buffer = 0;
    std::uint32_t max_groups = 0;

    bool failed() const { return lost || !error.empty(); }
    GpuOwned<WGPUBuffer> created(const WGPUBufferDescriptor &descriptor) {
        WGPUBuffer made = api.DeviceCreateBuffer(device, &descriptor);
        if (!failed() && made)
            return ownGpuBuffer(api, made);
        if (made)
            api.BufferRelease(made);
        if (lost)
            throw GpuUnavailable(Message("the GPU was lost"), true);
        error.clear();
        throw GpuUnavailable(pluralMessage("the GPU could not hold %zu bytes",
                                           "the GPU could not hold %zu bytes", descriptor.size,
                                           descriptor.size),
                             false);
    }
    template <class Fill>
    WGPUBuffer buffer(std::uint64_t size, WGPUBufferUsage usage, const Fill &fill) {
        WGPUBufferDescriptor descriptor{};
        descriptor.size = (std::max<std::uint64_t>(size, 16) + 3) / 4 * 4;
        descriptor.usage = usage;
        descriptor.mappedAtCreation = true;
        auto owner = created(descriptor);
        void *mapped = api.BufferGetMappedRange(owner, 0, descriptor.size);
        if (!mapped)
            throw GpuUnavailable(pluralMessage("the GPU could not hold %zu bytes",
                                               "the GPU could not hold %zu bytes", descriptor.size,
                                               descriptor.size),
                                 false);
        std::memset(mapped, 0, descriptor.size);
        fill(static_cast<unsigned char *>(mapped));
        api.BufferUnmap(owner);
        return owner.release();
    }
    WGPUBuffer buffer(std::uint64_t size, WGPUBufferUsage usage, const void *data = nullptr,
                      std::size_t bytes = 0) {
        if (data)
            return buffer(size, usage,
                          [&](unsigned char *mapped) { std::memcpy(mapped, data, bytes); });
        WGPUBufferDescriptor descriptor{};
        descriptor.size = (std::max<std::uint64_t>(size, 16) + 3) / 4 * 4;
        descriptor.usage = usage;
        return created(descriptor).release();
    }
    template <class... Args> GpuOwned<WGPUBuffer> ownedBuffer(Args &&...args) {
        return ownGpuBuffer(api, buffer(std::forward<Args>(args)...));
    }
    void release(WGPUBuffer &buffer) {
        if (buffer) {
            api.BufferDestroy(buffer);
            api.BufferRelease(buffer);
            buffer = nullptr;
        }
    }
    void check() {
        if (!failed())
            return;
        if (lost)
            throw GpuUnavailable(Message("the GPU was lost"), true);
        throw GpuUnavailable(Message("the GPU reported: %s", std::exchange(error, {})), false);
    }
    GpuDevice borrowed() {
        const auto checked = [this] { check(); };
        return {shared_from_this(), number_,    api,        instance, device, queue,
                max_binding,        max_buffer, max_groups, lost,     checked};
    }
    WGPUBindGroup group(const std::array<WGPUBuffer, 6> &buffers) {
        std::array<WGPUBindGroupEntry, 6> entries{};
        for (std::uint32_t i = 0; i < buffers.size(); ++i) {
            entries[i].binding = i;
            entries[i].buffer = buffers[i];
            entries[i].size = WGPU_WHOLE_SIZE;
        }
        WGPUBindGroupDescriptor descriptor{};
        descriptor.layout = group_layout;
        descriptor.entryCount = entries.size();
        descriptor.entries = entries.data();
        return api.DeviceCreateBindGroup(device, &descriptor);
    }
    using Copy = std::tuple<WGPUBuffer, std::uint64_t, WGPUBuffer, std::uint64_t, std::uint64_t>;
    void run(WGPUComputePipeline pipeline, WGPUBindGroup group, std::array<std::uint32_t, 2> groups,
             const std::vector<Copy> &copies) {
        GpuCommands commands(api, device, queue);
        const auto pass = commands.pass();
        api.ComputePassEncoderSetPipeline(pass, pipeline);
        api.ComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
        api.ComputePassEncoderDispatchWorkgroups(pass, groups[0], groups[1], 1);
        for (const auto &[from, from_offset, to, to_offset, bytes] : copies)
            commands.copy(from, from_offset, to, to_offset, bytes);
        commands.submit([this] { check(); });
    }

    struct Photograph {
        cv::Mat image;
        GpuOwned<WGPUBuffer> buffer;
        std::shared_ptr<CacheResidency> residency;
    };
    std::shared_ptr<Photograph> photograph(const cv::Mat &image, std::uint32_t step) {
        releaseUnheldPhotograph();
        const auto &kept = kept_photograph_;
        if (kept && kept->image.data == image.data && kept->image.size() == image.size() &&
            kept->image.step == image.step && kept->image.type() == image.type()) {
            kept->residency->touch();
            return kept_photograph_;
        }
        auto made = std::make_shared<Photograph>();
        made->buffer = ownedBuffer(
            std::uint64_t{step} * image.rows + 16,
            WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, [&](unsigned char *mapped) {
                copyRows(mapped, step, image.data, image.step, image.rows, step);
            });
        made->residency = CacheResidency::track(
            [weak_gpu = weak_from_this(), weak = std::weak_ptr<Photograph>(made)] {
                const auto gpu = weak_gpu.lock();
                auto photo = weak.lock();
                if (!gpu || !photo)
                    return false;
                std::unique_lock<std::mutex> lock(gpu->work, std::try_to_lock);
                if (!lock || photo != gpu->kept_photograph_ || photo.use_count() > 2)
                    return false;
                gpu->kept_photograph_.reset();
                photo->buffer.reset();
                photo->image.release();
                photo->residency->setBytes(0);
                return true;
            });
        made->residency->setBytes(std::size_t(step) * image.rows + 16 +
                                  image.total() * image.elemSize());
        if (image.u) {
            made->image = image;
            kept_photograph_ = made;
        }
        return made;
    }

    void releaseUnheldPhotograph() {
        if (kept_photograph_ &&
            __atomic_load_n(&kept_photograph_->image.u->refcount, __ATOMIC_RELAXED) <= 1)
            kept_photograph_.reset();
    }

  private:
    std::shared_ptr<Photograph> kept_photograph_;
    enum class State { Idle, Starting, Ready, Failed };
    void begin(bool background) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (state_ != State::Idle)
                return;
            state_ = State::Starting;
        }
        const auto start = std::make_shared<GpuStart>(shared_from_this());
        startInitialization([start] { return start->gpu()->open(); },
                            [this, start](Message failure) {
                                {
                                    std::lock_guard<std::mutex> lock(state_mutex_);
                                    state_ = failure.empty() ? State::Ready : State::Failed;
                                    if (!failure.empty())
                                        description_ = std::move(failure);
                                }
                                state_changed_.notify_all();
                            },
                            background);
    }
    Message open();
    GpuOwned<WGPUAdapter> chosenAdapter();
    GpuOwned<WGPUAdapter> defaultAdapter(WGPUBackendType backend);
    Message calibrate(bool native_half);
    Message selfTest();

    std::mutex state_mutex_;
    std::condition_variable state_changed_;
    State state_ = State::Idle;
    Message description_;
    inline static std::atomic<int> devices_{0};
    const int number_ = ++devices_;
    std::mutex states_mutex_;
    std::map<std::string, std::shared_ptr<void>> states_;
};

namespace {
class Job {
  public:
    Job(std::shared_ptr<Gpu> owner, const cv::Mat &source, const PageProjection &projection,
        double scale, const Canvas &canvas, const CropBackdrop *backdrop,
        std::size_t max_source_bytes);
    ~Job();
    Job(const Job &) = delete;
    Job &operator=(const Job &) = delete;
    cv::Mat rows(int first, int count, const PipelineCallbacks &callbacks = {});
    int passRows() const { return pass_rows_; }

  private:
    void tables(const PageProjection &projection);
    void release();
    void pass(int first, int count, cv::Mat destination, const PipelineCallbacks &callbacks);
    void cpu(int first, int count, cv::Mat destination) const;
    void resolveRounding(int first, cv::Mat destination,
                         const std::vector<std::uint32_t> &positions) const;
    static constexpr std::size_t status_bytes = 4096;
    std::pair<int, int> footprint(int first, int count) const;

    const std::shared_ptr<Gpu> owner_;
    Gpu &gpu_;
    cv::Mat source_;
    PageProjection projection_;
    double scale_;
    Canvas canvas_;
    std::optional<CropBackdrop> backdrop_;
    Params params_;
    std::vector<float> tables_;
    int channels_ = 3, pass_rows_ = 1, window_capacity_ = 0, window_row0_ = 0, window_rows_ = 0;
    std::size_t row_bytes_ = 0;
    GpuOwned<WGPUBuffer> params_buffer_, tables_buffer_, owned_source_, mask_buffer_,
        output_buffer_, status_buffer_, read_buffer_;
    WGPUBuffer source_buffer_ = nullptr;
    std::shared_ptr<Gpu::Photograph> photograph_;
    GpuOwned<WGPUBindGroup> group_;
};

void Job::tables(const PageProjection &projection) {
    auto &p = params_;
    const auto push_pairs = [&](const std::vector<double> &values) {
        const auto offset = static_cast<std::uint32_t>(tables_.size());
        for (const double value : values) {
            const auto high = static_cast<float>(value);
            tables_.insert(tables_.end(), {high, static_cast<float>(value - high)});
        }
        return offset;
    };
    const auto push = [&](const std::vector<double> &values) {
        const auto offset = static_cast<std::uint32_t>(tables_.size());
        for (const double value : values)
            tables_.push_back(static_cast<float>(value));
        return offset;
    };
    const auto forward = projection.forwardTables();
    const auto &u = forward.u, &s = forward.s;
    p.n_table = static_cast<std::uint32_t>(u.size());
    p.off_s = push_pairs(s);
    p.off_u = push_pairs(u);
    p.set(kSFront, s.front());
    p.set(kSBack, s.back());
    p.set(kUFront, u.front());
    p.set(kUBack, u.back());
    p.set(kLeftMetric, forward.left_metric);
    p.set(kRightMetric, forward.right_metric);
    std::vector<double> grid(4 * (s.size() - 1));
    const double grid_scale = (grid.size() - 1) / (s.back() - s.front());
    for (std::size_t g = 0, cell = 0; g < grid.size(); ++g) {
        const double x = s.front() + g / grid_scale;
        while (cell + 2 < s.size() && s[cell + 1] <= x)
            ++cell;
        grid[g] = static_cast<double>(cell);
    }
    p.grid_n = static_cast<std::uint32_t>(grid.size());
    p.grid_first = static_cast<float>(s.front());
    p.grid_scale = static_cast<float>(grid_scale);
    p.off_grid = push(grid);
    p.set(kEdgeDepthLeft, projection.depth(-.5));
    p.set(kEdgeSlopeLeft, projection.slope(-.5));
    p.set(kEdgeDepthRight, projection.depth(.5));
    p.set(kEdgeSlopeRight, projection.slope(.5));
    p.set(kCurvature, projection.curvature);
    p.set(kSkew, projection.skew);
    p.set(kBend, projection.bend_rate);
    p.series_terms = static_cast<std::uint32_t>(forward.series_terms);
    for (int i = 0; i < 8; ++i) {
        p.set(static_cast<Constant>(kCoefficients + i), forward.coefficients[i]);
        p.set(static_cast<Constant>(kEdges + i), forward.edges[i]);
    }
    p.set(kCoshHalf, forward.cosh_half);
    p.set(kSinhHalf, forward.sinh_half);
    p.set(kK2, forward.k2);
    p.set(kK3, forward.k3);
    p.set(kCosT, std::cos(projection.axis_tilt));
    p.set(kSinT, std::sin(projection.axis_tilt));
    p.set(kTwist, projection.twist);
    p.set(kTaper, projection.taper);
    if (projection.height_bounds) {
        const auto &b = *projection.height_bounds;
        for (int i = 0; i < 4; ++i)
            p.set(static_cast<Constant>(kBounds + i), b[i]);
        p.set(kReachU, .15 * (b[2] - b[0]));
        p.set(kReachV, .15 * (b[3] - b[1]));
        if (!forward.z.empty()) {
            p.has_z = 1;
            p.z_nx = static_cast<std::uint32_t>(projection.height_grid.cols);
            p.z_ny = static_cast<std::uint32_t>(projection.height_grid.rows);
            p.set(kHuZ, (b[2] - b[0]) / (p.z_nx - 1));
            p.set(kHvZ, (b[3] - b[1]) / (p.z_ny - 1));
            p.off_z = push_pairs(forward.z);
        }
        if (!forward.dx.empty()) {
            p.has_d = 1;
            p.d_nx = static_cast<std::uint32_t>(projection.offset_grid.cols);
            p.d_ny = static_cast<std::uint32_t>(projection.offset_grid.rows);
            p.set(kHuD, (b[2] - b[0]) / (p.d_nx - 1));
            p.set(kHvD, (b[3] - b[1]) / (p.d_ny - 1));
            p.off_dx = push_pairs(forward.dx);
            p.off_dy = push_pairs(forward.dy);
        }
    }
    for (int i = 0; i < 9; ++i)
        p.set(static_cast<Constant>(kRotation + i), projection.rotation(i / 3, i % 3));
    for (int i = 0; i < 3; ++i)
        p.set(static_cast<Constant>(kTranslation + i), projection.translation[i]);
    p.set(kFocal, projection.focal);
    p.set(kAspect, projection.aspect);
    p.set(kCameraSkew, projection.camera_skew);
    p.set(kRadial, projection.radial);
    p.set(kPrincipalX, projection.principal.x);
    p.set(kPrincipalY, projection.principal.y);
    p.set(kNormalizer, std::max(1., 2 * std::max(projection.principal.x, projection.principal.y)));
    p.set(kMinDepth, 1e-5);
    p.set(kScale, scale_);
    if (const auto &keystone = projection.keystone()) {
        p.has_keystone = 1;
        for (int i = 0; i < 9; ++i)
            p.set(static_cast<Constant>(kKeystone + i), (*keystone)(i / 3, i % 3));
    }
    if (const auto spline = projection.edits().spline()) {
        p.tps_count = static_cast<std::uint32_t>(spline->sites.size());
        p.set(kTpsCx, spline->center.x);
        p.set(kTpsCy, spline->center.y);
        p.set(kTpsScale, spline->scale);
        for (int i = 0; i < 3; ++i) {
            p.set(static_cast<Constant>(kAffineX + i), spline->affine[i].x);
            p.set(static_cast<Constant>(kAffineY + i), spline->affine[i].y);
        }
        std::vector<double> sites, weights;
        for (std::size_t i = 0; i < spline->sites.size(); ++i) {
            sites.insert(sites.end(), {spline->sites[i].x, spline->sites[i].y});
            weights.insert(weights.end(), {spline->weights[i].x, spline->weights[i].y});
        }
        p.off_sites = push_pairs(sites);
        p.off_weights = push_pairs(weights);
    }
    std::vector<double> columns(p.unrot_w), rows(p.unrot_h);
    for (std::uint32_t x = 0; x < p.unrot_w; ++x)
        columns[x] = canvas_.origin.x + x / canvas_.ppu;
    for (std::uint32_t y = 0; y < p.unrot_h; ++y)
        rows[y] = canvas_.origin.y + y / canvas_.yppu;
    p.off_colx = push_pairs(columns);
    p.off_rowy = push_pairs(rows);
    const auto cubic = fixedPointWeights(4), linear = fixedPointWeights(2);
    p.off_cubic = static_cast<std::uint32_t>(tables_.size());
    tables_.insert(tables_.end(), cubic.begin(), cubic.end());
    p.off_linear = static_cast<std::uint32_t>(tables_.size());
    tables_.insert(tables_.end(), linear.begin(), linear.end());
}

Job::Job(std::shared_ptr<Gpu> owner, const cv::Mat &source, const PageProjection &projection,
         double scale, const Canvas &canvas, const CropBackdrop *backdrop,
         std::size_t max_source_bytes)
    : owner_(std::move(owner)), gpu_(*owner_), source_(source), projection_(projection),
      scale_(scale), canvas_(canvas) {
    auto &gpu = gpu_;
    if (source.type() != CV_8UC3 || source.empty() || canvas.size.empty())
        throw GpuUnavailable(Message("the GPU renders only 8-bit color photographs"), false);
    if (backdrop)
        backdrop_ = *backdrop;
    auto &p = params_;
    const auto unrotated = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
    p.outside = canvas.crop.contains("light_print_scan") ? 0 : 255;
    p.out_width = static_cast<std::uint32_t>(canvas.size.width);
    p.turns = static_cast<std::uint32_t>((canvas.quarter_turns % 4 + 4) % 4);
    p.unrot_w = static_cast<std::uint32_t>(unrotated.width);
    p.unrot_h = static_cast<std::uint32_t>(unrotated.height);
    p.src_w = static_cast<std::uint32_t>(source.cols);
    p.src_h = static_cast<std::uint32_t>(source.rows);
    p.src_step = p.src_w * 3;
    p.scale = static_cast<float>(scale);
    p.cubic_variant = gpu.cubic_variant;
    p.linear_variant = gpu.linear_variant;
    p.fused = gpu.fused;
    if (backdrop_) {
        if (backdrop_->page.type() != CV_8UC1 || backdrop_->page.empty())
            throw GpuUnavailable(Message("the crop's page mask is not 8-bit"), false);
        p.has_mask = 1;
        p.mask_w = static_cast<std::uint32_t>(backdrop_->page.cols);
        p.mask_h = static_cast<std::uint32_t>(backdrop_->page.rows);
        p.mask_step = p.mask_w;
        p.out_mode = 1;
    }
    channels_ = p.out_mode == 1 ? 4 : 3;
    p.out_words = channels_ == 4 ? p.out_width : (p.out_width + 3) / 4 * 3;
    row_bytes_ = std::size_t{p.out_words} * 4;
    tables(projection);

    const std::uint64_t binding = std::min(gpu.max_binding, gpu.max_buffer) - 64;
    const std::uint64_t capacity =
        max_source_bytes ? std::min<std::uint64_t>(binding, max_source_bytes) : binding;
    const std::uint64_t step = p.src_step;
    window_capacity_ = static_cast<int>(std::min<std::uint64_t>(capacity / step, source.rows));
    if (window_capacity_ < 8)
        throw GpuUnavailable(Message("the photograph's rows are too long for the GPU"), false);
    const std::uint64_t pass_bytes = std::min<std::uint64_t>(binding, std::uint64_t{64} << 20);
    const std::uint64_t groups_across = ((std::uint64_t{p.out_width} + 3) / 4 + 15) / 16;
    if (row_bytes_ > pass_bytes || groups_across > gpu.max_groups)
        throw GpuUnavailable(Message("the canvas's rows are too long for the GPU"), false);
    pass_rows_ = static_cast<int>(
        std::clamp<std::uint64_t>(pass_bytes / row_bytes_, 1, 8 * std::uint64_t{gpu.max_groups}));
    const double pixel_work = 1 + .2 * p.tps_count;
    pass_rows_ = std::min(pass_rows_, static_cast<int>(8e6 / pixel_work / canvas.size.width) + 1);
    pass_rows_ = std::min(pass_rows_, canvas.size.height);
    if (pass_rows_ < 1)
        throw GpuUnavailable(Message("the canvas's rows are too long for the GPU"), false);

    std::lock_guard<std::mutex> lock(gpu.work);
    try {
        gpu.check();
        params_buffer_ =
            gpu.ownedBuffer(sizeof(Params), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
                            &params_, sizeof(Params));
        tables_buffer_ = gpu.ownedBuffer(tables_.size() * 4, WGPUBufferUsage_Storage,
                                         tables_.data(), tables_.size() * 4);
        window_rows_ = window_capacity_;
        if (window_capacity_ == source.rows) {
            photograph_ = gpu.photograph(source, p.src_step);
            source_buffer_ = photograph_->buffer;
        } else {
            owned_source_ = gpu.ownedBuffer(
                std::uint64_t{step} * window_capacity_ + 16,
                WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, [&](unsigned char *mapped) {
                    copyRows(mapped, step, source.data, source.step, window_capacity_, step);
                });
            source_buffer_ = owned_source_;
        }
        if (backdrop_) {
            const auto &page = backdrop_->page;
            mask_buffer_ = gpu.ownedBuffer(
                page.total() + 16, WGPUBufferUsage_Storage, [&](unsigned char *mapped) {
                    copyRows(mapped, page.cols, page.data, page.step, page.rows, page.cols);
                });
        } else
            mask_buffer_ = gpu.ownedBuffer(16, WGPUBufferUsage_Storage);
        const std::uint64_t output_bytes = row_bytes_ * pass_rows_;
        output_buffer_ =
            gpu.ownedBuffer(output_bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        status_buffer_ =
            gpu.ownedBuffer(status_bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst |
                                              WGPUBufferUsage_CopySrc);
        read_buffer_ = gpu.ownedBuffer(output_bytes + status_bytes,
                                       WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
        group_ = ownGpu(gpu.group({params_buffer_, tables_buffer_, source_buffer_, mask_buffer_,
                                   output_buffer_, status_buffer_}),
                        gpu.api.BindGroupRelease);
        gpu.check();
    } catch (...) {
        release();
        throw;
    }
}

Job::~Job() {
    std::lock_guard<std::mutex> lock(gpu_.work);
    release();
}

void Job::release() {
    group_.reset();
    source_buffer_ = nullptr;
    photograph_.reset();
    for (auto *buffer : {&params_buffer_, &tables_buffer_, &owned_source_, &mask_buffer_,
                         &output_buffer_, &status_buffer_, &read_buffer_})
        buffer->reset();
}

cv::Mat Job::rows(int first, int count, const PipelineCallbacks &callbacks) {
    cv::Mat out(count, canvas_.size.width, channels_ == 4 ? CV_8UC4 : CV_8UC3);
    for (int done = 0; done < count;) {
        const int rows = std::min(pass_rows_, count - done);
        pass(first + done, rows, out.rowRange(done, done + rows), callbacks);
        done += rows;
    }
    return out;
}

std::pair<int, int> Job::footprint(int first, int count) const {
    const auto unrotated = canvas_.unrotated_size.empty() ? canvas_.size : canvas_.unrotated_size;
    double low = std::numeric_limits<double>::infinity(), high = -low;
    const int columns = canvas_.size.width, step = 16;
    for (int y = first;; y = std::min(y + step, first + count - 1)) {
        for (int x = 0;; x = std::min(x + step, columns - 1)) {
            const auto pixel = unrotatedPixel(x, y, static_cast<int>(params_.turns), unrotated);
            const auto point =
                projection_.forward(cv::Point2d(canvas_.origin.x + pixel.x / canvas_.ppu,
                                                canvas_.origin.y + pixel.y / canvas_.yppu));
            if (!std::isfinite(point.y))
                return {0, source_.rows};
            low = std::min(low, point.y / scale_);
            high = std::max(high, point.y / scale_);
            if (x == columns - 1)
                break;
        }
        if (y == first + count - 1)
            break;
    }
    const double margin = 8 + .02 * (high - low);
    return {std::clamp(static_cast<int>(std::floor(low - margin)) - 2, 0, source_.rows),
            std::clamp(static_cast<int>(std::ceil(high + margin)) + 3, 0, source_.rows)};
}

void Job::cpu(int first, int count, cv::Mat destination) const {
    warpedRows(source_, projection_, scale_, canvas_, first, count,
               backdrop_ ? backdrop_->page : cv::Mat())
        .copyTo(destination);
}

void Job::resolveRounding(int first, cv::Mat destination,
                          const std::vector<std::uint32_t> &positions) const {
    const auto unrotated = canvas_.unrotated_size.empty() ? canvas_.size : canvas_.unrotated_size;
    cv::Mat mx(1, static_cast<int>(positions.size()), CV_32F), my(mx.size(), CV_32F), colors, mask;
    for (int i = 0; i < mx.cols; ++i) {
        const int pos = static_cast<int>(positions[i]);
        const auto pixel = unrotatedPixel(pos % destination.cols, first + pos / destination.cols,
                                          canvas_.quarter_turns, unrotated);
        const auto point = projection_.forward(cv::Point2d(
            canvas_.origin.x + pixel.x / canvas_.ppu, canvas_.origin.y + pixel.y / canvas_.yppu));
        const bool known = std::isfinite(point.x) && std::isfinite(point.y);
        mx.at<float>(0, i) = known ? static_cast<float>(point.x / scale_) : -1e6f;
        my.at<float>(0, i) = known ? static_cast<float>(point.y / scale_) : -1e6f;
    }
    cv::remap(source_, colors, mx, my, cv::INTER_CUBIC, cv::BORDER_CONSTANT,
              cv::Scalar::all(params_.outside));
    if (backdrop_) {
        mx.convertTo(mx, CV_32F, scale_);
        my.convertTo(my, CV_32F, scale_);
        cv::remap(backdrop_->page, mask, mx, my, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
    }
    for (int i = 0; i < mx.cols; ++i) {
        const int pos = static_cast<int>(positions[i]);
        auto *to = destination.ptr<unsigned char>(pos / destination.cols) +
                   (pos % destination.cols) * channels_;
        std::memcpy(to, colors.at<cv::Vec3b>(0, i).val, 3);
        if (backdrop_)
            to[3] = mask.at<std::uint8_t>(0, i);
    }
}

void Job::pass(int first, int count, cv::Mat destination, const PipelineCallbacks &callbacks) {
    checkCancelled(callbacks);
    std::pair<int, int> needed{0, source_.rows};
    if (window_capacity_ < source_.rows) {
        needed = footprint(first, count);
        if (needed.second - needed.first > window_capacity_) {
            if (count == 1)
                return cpu(first, count, destination);
            const int half = count / 2;
            pass(first, half, destination.rowRange(0, half), callbacks);
            pass(first + half, count - half, destination.rowRange(half, count), callbacks);
            return;
        }
    }
    std::vector<std::uint32_t> held;
    bool outside_window = false;
    {
        std::lock_guard<std::mutex> lock(gpu_.work);
        gpu_.check();
        auto &p = params_;
        if (needed.first < window_row0_ || needed.second > window_row0_ + window_rows_) {
            window_row0_ = std::min(needed.first, source_.rows - window_capacity_);
            window_rows_ = window_capacity_;
            std::vector<unsigned char> packed(std::size_t{p.src_step} * window_rows_ + 4);
            copyRows(packed.data(), p.src_step, source_.ptr(window_row0_), source_.step,
                     window_rows_, p.src_step);
            gpu_.api.QueueWriteBuffer(gpu_.queue, source_buffer_, 0, packed.data(),
                                      packed.size() / 4 * 4);
        }
        p.row0 = static_cast<std::uint32_t>(first);
        p.band_rows = static_cast<std::uint32_t>(count);
        p.win_row0 = static_cast<std::uint32_t>(window_row0_);
        p.win_rows = static_cast<std::uint32_t>(window_rows_);
        gpu_.api.QueueWriteBuffer(gpu_.queue, params_buffer_, 0, &p, sizeof(Params));
        const std::uint32_t zero[4] = {};
        gpu_.api.QueueWriteBuffer(gpu_.queue, status_buffer_, 0, zero, sizeof zero);
        const std::uint64_t bytes = row_bytes_ * count, status_at = row_bytes_ * pass_rows_;
        gpu_.run(gpu_.render_pipeline, group_,
                 {(((p.out_width + 3) / 4) + 15) / 16, (static_cast<std::uint32_t>(count) + 7) / 8},
                 {{output_buffer_, 0, read_buffer_, 0, bytes},
                  {status_buffer_, 0, read_buffer_, status_at, status_bytes}});
        GpuReadMapping mapping(gpu_.api, gpu_.instance, gpu_.device, read_buffer_, gpu_.lost);
        const auto *data = mapping.read(status_at + status_bytes);
        copyRows(destination.data, destination.step, data, row_bytes_, count,
                 std::size_t{p.out_width} * channels_);
        std::uint32_t missed = 0;
        std::memcpy(&missed, data + status_at, 4);
        gpu_.check();
        std::uint32_t n = 0;
        std::memcpy(&n, data + status_at + 4, 4);
        outside_window = missed != 0 || n > status_bytes / sizeof(n) - 2;
        if (!outside_window && n != 0) {
            held.resize(n);
            std::memcpy(held.data(), data + status_at + 8, n * sizeof(n));
            for (auto pos : held)
                if (pos >= destination.total())
                    outside_window = true;
        }
    }
    if (outside_window)
        cpu(first, count, destination);
    else if (!held.empty())
        resolveRounding(first, destination, held);
}

#ifdef __APPLE__
constexpr WGPUBackendType kBackends[] = {WGPUBackendType_Metal};
#elif defined(_WIN32)
constexpr WGPUBackendType kBackends[] = {WGPUBackendType_Vulkan, WGPUBackendType_D3D12};
#else
constexpr WGPUBackendType kBackends[] = {WGPUBackendType_Vulkan};
#endif

GpuOwned<WGPUInstance> openInstance(const WebGpu &api) {
    static const WGPUInstanceFeatureName features[] = {WGPUInstanceFeatureName_TimedWaitAny};
    WGPUInstanceDescriptor descriptor{};
    descriptor.requiredFeatureCount = 1;
    descriptor.requiredFeatures = features;
    return {createDawnInstance(descriptor), api.InstanceRelease};
}

WGPURequestAdapterOptions adapterOptions(WGPUBackendType backend) {
    WGPURequestAdapterOptions options{};
    options.powerPreference = WGPUPowerPreference_HighPerformance;
    options.backendType = backend;
    static const char *adapter_toggles[] = {"use_dxc", "allow_unsafe_apis",
                                            "decompose_uniform_buffers"};
    static auto toggles = [] {
        WGPUDawnTogglesDescriptor descriptor{};
        descriptor.chain.sType = WGPUSType_DawnTogglesDescriptor;
        descriptor.enabledToggleCount = 3;
        descriptor.enabledToggles = adapter_toggles;
        return descriptor;
    }();
    options.nextInChain = &toggles.chain;
    return options;
}

bool softwareAllowed() {
    const char *software = std::getenv("DEWARPER_GPU_SOFTWARE");
    return software && std::string(software) == "1";
}

std::string adapterName(const WGPUAdapterInfo &info) {
    return text(info.device).empty() ? text(info.description) : text(info.device);
}

struct ListedAdapters {
    std::vector<GpuOwned<WGPUAdapter>> adapters;
    std::vector<ListedGpu> gpus;
};
ListedAdapters listAdapters(const WebGpu &api, WGPUInstance instance) {
    ListedAdapters listed;
    std::vector<GpuAdapter> found;
    for (const auto backend : kBackends)
        for (const auto adapter : dawnAdapters(instance, adapterOptions(backend))) {
            listed.adapters.push_back({adapter, api.AdapterRelease});
            WGPUAdapterInfo info{};
            api.AdapterGetInfo(adapter, &info);
            const auto name = adapterName(info);
            found.push_back({name.empty() ? "GPU" : name,
                             std::to_string(backend) + " " + text(info.description), info.vendorID,
                             info.deviceID, info.adapterType == WGPUAdapterType_CPU});
            api.AdapterInfoFreeMembers(info);
        }
    listed.gpus = listedGpus(found, softwareAllowed());
    return listed;
}
} // namespace

GpuOwned<WGPUAdapter> Gpu::chosenAdapter() {
    if (choice.empty())
        return {};
    auto listed = listAdapters(api, instance);
    for (const auto &gpu : listed.gpus)
        if (gpu.id == choice)
            return std::move(listed.adapters[gpu.rank]);
    return {};
}

GpuOwned<WGPUAdapter> Gpu::defaultAdapter(WGPUBackendType backend) {
    struct Result {
        bool done = false;
        WGPUAdapter adapter = nullptr;
    } result;
    const auto options = adapterOptions(backend);
    WGPURequestAdapterCallbackInfo callback{};
    callback.mode = WGPUCallbackMode_AllowProcessEvents;
    callback.callback = [](WGPURequestAdapterStatus status, WGPUAdapter found, WGPUStringView,
                           void *data, void *) {
        auto *request = static_cast<Result *>(data);
        if (status == WGPURequestAdapterStatus_Success)
            request->adapter = found;
        request->done = true;
    };
    callback.userdata1 = &result;
    api.InstanceRequestAdapter(instance, &options, callback);
    while (!result.done)
        api.InstanceProcessEvents(instance);
    return {result.adapter, api.AdapterRelease};
}

namespace {
Message backendName(WGPUBackendType backend) {
    switch (backend) {
    case WGPUBackendType_Metal:
        return Message::verbatim("Metal");
    case WGPUBackendType_D3D12:
        return Message::verbatim("Direct3D 12");
    case WGPUBackendType_D3D11:
        return Message::verbatim("Direct3D 11");
    case WGPUBackendType_Vulkan:
        return Message::verbatim("Vulkan");
    case WGPUBackendType_OpenGL:
        return Message::verbatim("OpenGL");
    case WGPUBackendType_OpenGLES:
        return Message::verbatim("OpenGL ES");
    default:
        return Message("an unknown interface");
    }
}
} // namespace

Message Gpu::open() {
    if (GpuStart::stopping())
        return Message("the program is closing");
    loadWebGpu(api);
    instance = openInstance(api);
    if (!instance)
        return Message("WebGPU could not start");
    auto adapter = chosenAdapter();
    for (const auto backend : kBackends)
        if (!adapter)
            adapter = defaultAdapter(backend);
    if (!adapter)
        return Message("no GPU was found");
    WGPUAdapterInfo info{};
    api.AdapterGetInfo(adapter, &info);
    const auto name = adapterName(info);
    const auto type = info.adapterType;
    const auto named = name.empty() ? Message("a GPU") : Message::verbatim(name);
    description_ = Message("%s, %s", named, backendName(info.backendType));
    api.AdapterInfoFreeMembers(info);
    if (type == WGPUAdapterType_CPU && !softwareAllowed())
        return Message("only a software renderer was found: %s", description_);
    WGPULimits supported = WGPU_LIMITS_INIT;
    if (api.AdapterGetLimits(adapter, &supported) != WGPUStatus_Success)
        return Message("the GPU's limits are unknown (%s)", description_);
    WGPULimits required = WGPU_LIMITS_INIT;
    required.maxStorageBufferBindingSize = supported.maxStorageBufferBindingSize;
    required.maxBufferSize = supported.maxBufferSize;
    std::vector<WGPUFeatureName> features;
    for (const auto feature :
         {WGPUFeatureName_ChromiumExperimentalTimestampQueryInsidePasses,
          WGPUFeatureName_ImplicitDeviceSynchronization,
          WGPUFeatureName_ChromiumExperimentalSubgroupMatrix, WGPUFeatureName_TimestampQuery,
          WGPUFeatureName_ShaderF16, WGPUFeatureName_Subgroups, WGPUFeatureName_SubgroupSizeControl,
          WGPUFeatureName_BufferMapExtendedUsages})
        if (api.AdapterHasFeature(adapter, feature))
            features.push_back(feature);
    required.maxBindGroups = supported.maxBindGroups;
    required.maxComputeWorkgroupStorageSize = supported.maxComputeWorkgroupStorageSize;
    required.maxComputeWorkgroupsPerDimension = supported.maxComputeWorkgroupsPerDimension;
    required.maxStorageBuffersPerShaderStage = supported.maxStorageBuffersPerShaderStage;
    required.maxComputeInvocationsPerWorkgroup = supported.maxComputeInvocationsPerWorkgroup;
    required.maxComputeWorkgroupSizeX = supported.maxComputeWorkgroupSizeX;
    required.maxComputeWorkgroupSizeY = supported.maxComputeWorkgroupSizeY;
    required.maxComputeWorkgroupSizeZ = supported.maxComputeWorkgroupSizeZ;
    struct Result {
        bool done = false;
        WGPUDevice device = nullptr;
        std::string message;
    } result;
    WGPUDeviceDescriptor descriptor{};
    descriptor.label = view("Dewarper");
    descriptor.requiredLimits = &required;
    descriptor.requiredFeatureCount = features.size();
    descriptor.requiredFeatures = features.data();
    descriptor.uncapturedErrorCallbackInfo.callback =
        [](WGPUDevice const *, WGPUErrorType, WGPUStringView message, void *data, void *) {
            auto *gpu = static_cast<Gpu *>(data);
            if (gpu->error.empty())
                gpu->error = text(message);
        };
    descriptor.uncapturedErrorCallbackInfo.userdata1 = this;
    descriptor.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
    descriptor.deviceLostCallbackInfo.callback = [](WGPUDevice const *, WGPUDeviceLostReason reason,
                                                    WGPUStringView, void *data, void *) {
        if (reason != WGPUDeviceLostReason_CallbackCancelled)
            static_cast<Gpu *>(data)->lost = true;
    };
    descriptor.deviceLostCallbackInfo.userdata1 = this;
    WGPURequestDeviceCallbackInfo callback{};
    callback.mode = WGPUCallbackMode_AllowProcessEvents;
    callback.callback = [](WGPURequestDeviceStatus status, WGPUDevice found, WGPUStringView message,
                           void *data, void *) {
        auto *request = static_cast<Result *>(data);
        if (status == WGPURequestDeviceStatus_Success)
            request->device = found;
        request->message = text(message);
        request->done = true;
    };
    callback.userdata1 = &result;
    api.AdapterRequestDevice(adapter, &descriptor, callback);
    while (!result.done)
        api.InstanceProcessEvents(instance);
    if (!result.device)
        return Message("the GPU could not be used (%s): %s", description_, result.message);
    device = {result.device, api.DeviceRelease};
    queue = {api.DeviceGetQueue(device), api.QueueRelease};
    WGPULimits limits = WGPU_LIMITS_INIT;
    if (api.DeviceGetLimits(device, &limits) != WGPUStatus_Success)
        return Message("the GPU's limits are unknown (%s)", description_);
    max_binding = limits.maxStorageBufferBindingSize;
    max_buffer = limits.maxBufferSize;
    max_groups = limits.maxComputeWorkgroupsPerDimension;

    std::array<WGPUBindGroupLayoutEntry, 6> entries{};
    for (std::uint32_t i = 0; i < entries.size(); ++i) {
        entries[i].binding = i;
        entries[i].visibility = WGPUShaderStage_Compute;
        entries[i].buffer.type = i == 0   ? WGPUBufferBindingType_Uniform
                                 : i >= 4 ? WGPUBufferBindingType_Storage
                                          : WGPUBufferBindingType_ReadOnlyStorage;
    }
    WGPUBindGroupLayoutDescriptor group_descriptor{};
    group_descriptor.entryCount = entries.size();
    group_descriptor.entries = entries.data();
    group_layout = {api.DeviceCreateBindGroupLayout(device, &group_descriptor),
                    api.BindGroupLayoutRelease};
    const WGPUBindGroupLayout group = group_layout;
    WGPUPipelineLayoutDescriptor layout_descriptor{};
    layout_descriptor.bindGroupLayoutCount = 1;
    layout_descriptor.bindGroupLayouts = &group;
    WGPUPipelineLayout layout = api.DeviceCreatePipelineLayout(device, &layout_descriptor);
    WGPUShaderSourceWGSL wgsl{};
    wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    const bool native_half = api.AdapterHasFeature(adapter, WGPUFeatureName_ShaderF16);
    std::string source =
        native_half ? "enable f16;\nalias CubicScalar = f16;\n" : "alias CubicScalar = f32;\n";
    source += gpuShaderSource();
    wgsl.code = view(source.c_str());
    WGPUShaderModuleDescriptor module_descriptor{};
    module_descriptor.nextInChain = &wgsl.chain;
    WGPUShaderModule module = api.DeviceCreateShaderModule(device, &module_descriptor);
    const auto pipeline = [&](const char *entry) -> GpuOwned<WGPUComputePipeline> {
        WGPUComputePipelineDescriptor pipeline_descriptor{};
        pipeline_descriptor.layout = layout;
        pipeline_descriptor.compute.module = module;
        pipeline_descriptor.compute.entryPoint = view(entry);
        return {api.DeviceCreateComputePipeline(device, &pipeline_descriptor),
                api.ComputePipelineRelease};
    };
    render_pipeline = pipeline("render");
    calibrate_pipeline = pipeline("calibrate");
    api.ShaderModuleRelease(module);
    api.PipelineLayoutRelease(layout);
    if (!render_pipeline || !calibrate_pipeline || !error.empty())
        return Message("the GPU could not compile the renderer (%s): %s", description_,
                       std::exchange(error, {}));
    if (GpuStart::stopping())
        return Message("the program is closing");
    if (auto problem = calibrate(native_half); !problem.empty())
        return problem;
    if (GpuStart::stopping())
        return Message("the program is closing");
    return selfTest();
}

Message Gpu::calibrate(bool native_half) {
    Random random{20260930};
    const cv::Size size(61, 37);
    cv::Mat image(size, CV_8UC3), mask(size, CV_8UC1);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            for (int c = 0; c < 3; ++c)
                image.at<cv::Vec3b>(y, x)[c] = static_cast<std::uint8_t>(random.next() & 255);
            mask.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(random.next() & 255);
        }
    constexpr int samples = 8192, phases = 32;
    constexpr int count = samples + phases * phases;
    cv::Mat map_x(1, count, CV_32F), map_y(1, count, CV_32F);
    for (int i = 0; i < count; ++i) {
        double x = -6 + random.uniform() * (size.width + 12),
               y = -6 + random.uniform() * (size.height + 12);
        if (i >= samples) {
            x = 3 + (i - samples) % phases / double(phases);
            y = 4 + (i - samples) / phases / double(phases);
        } else if (i % 4 == 1) {
            x = std::floor(x) + (random.next() % 3) * .5;
            y = std::floor(y) + (random.next() % 3) * .5;
        } else if (i % 4 == 2) {
            x = (std::floor(x * 32) + .5) / 32 + ((random.next() & 1) ? 1e-4 : -1e-4);
            y = (std::floor(y * 32) + .5) / 32 + ((random.next() & 1) ? 1e-4 : -1e-4);
        }
        map_x.at<float>(i) = static_cast<float>(x);
        map_y.at<float>(i) = static_cast<float>(y);
    }
    cv::Mat cubic, linear;
    cv::remap(image, cubic, map_x, map_y, cv::INTER_CUBIC, cv::BORDER_CONSTANT,
              cv::Scalar::all(255));
    cv::remap(mask, linear, map_x, map_y, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);

    Params params;
    params.src_w = params.mask_w = static_cast<std::uint32_t>(size.width);
    params.src_h = params.mask_h = params.win_rows = static_cast<std::uint32_t>(size.height);
    params.src_step = params.src_w * 3;
    params.mask_step = params.src_w;
    params.test_count = count;
    std::vector<float> tables = fixedPointWeights(4);
    const auto linear_weights = fixedPointWeights(2);
    params.off_linear = static_cast<std::uint32_t>(tables.size());
    tables.insert(tables.end(), linear_weights.begin(), linear_weights.end());
    params.off_test = static_cast<std::uint32_t>(tables.size());
    for (int i = 0; i < count; ++i)
        tables.insert(tables.end(), {map_x.at<float>(i), map_y.at<float>(i)});
    tables.push_back(1.f + 1.f / 4096);
    std::array<WGPUBuffer, 7> buffers{};
    WGPUBindGroup bind_group = nullptr;
    Message failure;
    try {
        buffers[0] = buffer(sizeof(Params), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
                            &params, sizeof(Params));
        buffers[1] =
            buffer(tables.size() * 4, WGPUBufferUsage_Storage, tables.data(), tables.size() * 4);
        buffers[2] =
            buffer(image.total() * 3 + 16, WGPUBufferUsage_Storage, image.data, image.total() * 3);
        buffers[3] = buffer(mask.total() + 16, WGPUBufferUsage_Storage, mask.data, mask.total());
        buffers[4] = buffer(count * 4 + 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        buffers[5] = buffer(16, WGPUBufferUsage_Storage);
        buffers[6] = buffer(count * 4 + 4, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
        bind_group =
            group({buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5]});
        check();
        const std::uint32_t variants = native_half ? 4 : 3;
        std::array<std::pair<Agreement, Agreement>, 4> results;
        for (std::uint32_t variant = 0; variant < variants; ++variant) {
            params.cubic_variant = variant;
            params.linear_variant = std::min(variant, 1u);
            api.QueueWriteBuffer(queue, buffers[0], 0, &params, sizeof(Params));
            run(calibrate_pipeline, bind_group, {(count + 63) / 64, 1},
                {{buffers[4], 0, buffers[6], 0, count * 4 + 4}});
            GpuReadMapping mapping(api, instance, device, buffers[6], lost);
            const auto *words = mapping.read(count * 4 + 4);
            cv::Mat gpu_cubic(1, count, CV_8UC3), gpu_linear(1, count, CV_8UC1);
            for (int i = 0; i < count; ++i) {
                for (int c = 0; c < 3; ++c)
                    gpu_cubic.at<cv::Vec3b>(i)[c] = words[i * 4 + c];
                gpu_linear.at<std::uint8_t>(i) = words[i * 4 + 3];
            }
            float rest = 0;
            std::memcpy(&rest, words + count * 4, 4);
            fused = rest == 1.f / (1 << 24);
            check();
            results[variant] = {agreement(gpu_cubic, cubic), agreement(gpu_linear, linear)};
        }
        const auto closer = [](const Agreement &a, const Agreement &b) {
            return std::make_pair(a.max_difference, a.differing) <
                   std::make_pair(b.max_difference, b.differing);
        };
        std::uint32_t best_cubic = 0, best_linear = 0;
        for (std::uint32_t variant = 1; variant < variants; ++variant) {
            if (closer(results[variant].first, results[best_cubic].first))
                best_cubic = variant;
            if (variant < 2 && closer(results[variant].second, results[best_linear].second))
                best_linear = variant;
        }
        cubic_variant = best_cubic;
        linear_variant = best_linear;
        const auto &cubic_result = results[best_cubic].first;
        const auto &linear_result = results[best_linear].second;
        if (cubic_result.max_difference > 1 || cubic_result.differing > .02 ||
            linear_result.max_difference > 1 || linear_result.differing > .02) {
            const double apart =
                std::max(cubic_result.max_difference, linear_result.max_difference);
            failure = pluralMessage("the GPU does not resample as the CPU does (%s; up to %g "
                                    "levels apart)",
                                    "the GPU does not resample as the CPU does (%s; up to %g "
                                    "levels apart)",
                                    static_cast<unsigned long long>(apart), description_, apart);
        }
    } catch (const GpuUnavailable &problem) {
        failure = problem.message();
    }
    if (bind_group)
        api.BindGroupRelease(bind_group);
    for (auto &each : buffers)
        release(each);
    return failure;
}

Message Gpu::selfTest() {
    Random random{1982};
    cv::Mat photograph(300, 400, CV_8UC3);
    for (int y = 0; y < photograph.rows; ++y)
        for (int x = 0; x < photograph.cols; ++x)
            photograph.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<std::uint8_t>(60 + x / 3),
                                                       static_cast<std::uint8_t>(90 + y / 2),
                                                       static_cast<std::uint8_t>(200 - x / 4));
    for (int block = 0; block < 60; ++block) {
        const cv::Point corner(static_cast<int>(random.next() % 380),
                               static_cast<int>(random.next() % 280));
        cv::rectangle(
            photograph, cv::Rect(corner, cv::Size(4 + random.next() % 24, 3 + random.next() % 16)),
            cv::Scalar(random.next() & 255, random.next() & 255, random.next() & 255), cv::FILLED);
        cv::line(photograph, corner, corner + cv::Point(40, 7), cv::Scalar::all(20), 1);
    }
    constexpr double scale = .5;
    const auto turn = [](int axis, double angle) {
        const double c = std::cos(angle), s = std::sin(angle);
        return axis == 0   ? cv::Matx33d(1, 0, 0, 0, c, -s, 0, s, c)
               : axis == 1 ? cv::Matx33d(c, 0, s, 0, 1, 0, -s, 0, c)
                           : cv::Matx33d(c, -s, 0, s, c, 0, 0, 0, 1);
    };
    const cv::Matx33d rotation = turn(2, .05) * turn(1, -.09) * turn(0, .14);
    PageModel model(rotation, {.02, -.01, 2.4}, 380, {100, 75}, .16, .1, 160, 1.4, .04, .03);
    model.twist = .02;
    model.taper = -.015;
    model.camera_skew = .002;
    model.aspect = 1.003;
    model.height_bounds = std::array<double, 4>{-.6, -.45, .6, .45};
    model.height_grid = cv::Mat(5, 6, CV_64F);
    model.offset_grid = cv::Mat(5, 6, CV_64FC2);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 6; ++x) {
            model.height_grid.at<double>(y, x) = (random.uniform() - .5) * .02;
            model.offset_grid.at<cv::Vec2d>(y, x) =
                cv::Vec2d((random.uniform() - .5) * .006, (random.uniform() - .5) * .006);
        }
    model.music_bounds = {-.45, -.3, .45, .3};
    model.rebuild();
    PageResult page;
    page.model = model;
    page.controls = {{1, {-.3, -.2}, {-.285, -.212}, true},
                     {2, {.25, .1}, {.262, .086}, true},
                     {3, {-.1, .25}, {-.1, .25}, false},
                     {4, {.3, -.25}, {.3, -.25}, false},
                     {5, {0, 0}, {0, 0}, false}};
    page.keystone = std::array<cv::Point2d, 4>{cv::Point2d(-.46, -.31), cv::Point2d(.44, -.3),
                                               cv::Point2d(.455, .31), cv::Point2d(-.45, .295)};
    const PageProjection projection(page);
    Canvas canvas;
    canvas.origin = {-.62, -.44};
    canvas.ppu = canvas.yppu = 240;
    canvas.size = {300, 212};
    canvas = rotatedCanvas(canvas, 1);
    cv::Mat mask = cv::Mat::zeros(150, 200, CV_8U);
    cv::ellipse(mask, cv::Point(100 * 16, 75 * 16), cv::Size(70 * 16, 50 * 16), 10, 0, 360, 255,
                cv::FILLED, cv::LINE_AA, 4);
    CropBackdrop backdrop;
    backdrop.page = mask;
    const cv::Mat expected = render(photograph, projection, scale, canvas, {}, &backdrop);
    cv::Mat rendered;
    try {
        rendered = Job(shared_from_this(), photograph, projection, scale, canvas, &backdrop, 0)
                       .rows(0, canvas.size.height);
    } catch (const GpuUnavailable &problem) {
        return problem.message();
    }
    const auto result = agreement(rendered, expected);
    if (result.beyond_one > .0005 || result.differing > .02) {
        return Message("the GPU's test render does not match the CPU's (%s; %g%% of samples "
                       "differ, %g%% by more than a level)",
                       description_, result.differing * 100, result.beyond_one * 100);
    }
    return {};
}

namespace {
struct Current {
    std::mutex mutex;
    std::shared_ptr<Gpu> gpu = std::make_shared<Gpu>(std::string());
};
Current &current() {
    static auto *const shared = new Current;
    return *shared;
}

struct Starts {
    std::mutex mutex;
    std::condition_variable ended;
    int running = 0;
    bool stopping = false;
};
Starts &starts() {
    static auto *const shared = new Starts;
    return *shared;
}
} // namespace

GpuStart::GpuStart(std::shared_ptr<Gpu> gpu) : gpu_(std::move(gpu)) {
    std::lock_guard<std::mutex> lock(starts().mutex);
    ++starts().running;
}
GpuStart::~GpuStart() {
    gpu_.reset();
    {
        std::lock_guard<std::mutex> lock(starts().mutex);
        --starts().running;
    }
    starts().ended.notify_all();
}
bool GpuStart::stopping() {
    std::lock_guard<std::mutex> lock(starts().mutex);
    return starts().stopping;
}
void stopGpuStart() {
    std::unique_lock<std::mutex> lock(starts().mutex);
    starts().stopping = true;
    starts().ended.wait(lock, [] { return starts().running == 0; });
}

std::shared_ptr<Gpu> currentGpu() {
    std::lock_guard<std::mutex> lock(current().mutex);
    return current().gpu;
}
GpuStatus gpuStatus(const std::shared_ptr<Gpu> &gpu) { return gpu->status(); }
void *gpuState(Gpu &gpu, const std::string &name,
               const std::function<std::shared_ptr<void>()> &make) {
    return gpu.state(name, make);
}

struct GpuRender::State : Job {
    using Job::Job;
};

GpuRender::GpuRender(const cv::Mat &source, const PageProjection &projection, double scale,
                     const Canvas &canvas, const CropBackdrop *backdrop,
                     std::size_t max_source_bytes) {
    const auto gpu = currentGpu();
    if (!gpu->ready())
        throw GpuUnavailable(gpu->status().description, true);
    state_ =
        std::make_unique<State>(gpu, source, projection, scale, canvas, backdrop, max_source_bytes);
}
cv::Mat GpuRender::rows(int first_row, int row_count, const PipelineCallbacks &callbacks) {
    auto rows = state_->rows(first_row, row_count, callbacks);
    CacheMemory::instance().trim();
    return rows;
}
int GpuRender::passRows() const { return state_->passRows(); }
GpuResampling gpuResampling() {
    const auto gpu = currentGpu();
    if (!gpu->ready())
        return GpuResampling::Unknown;
    return gpu->cubic_variant == 0   ? GpuResampling::FixedPoint
           : gpu->cubic_variant >= 2 ? GpuResampling::Half
                                     : GpuResampling::Float;
}
bool withGpuDevice(const std::shared_ptr<Gpu> &gpu,
                   const std::function<void(const GpuDevice &)> &work, bool wait) {
    if (!(wait ? gpu->ready() : gpu->readyNow()))
        return false;
    {
        std::lock_guard<std::mutex> lock(gpu->work);
        work(gpu->borrowed());
    }
    CacheMemory::instance().trim();
    return true;
}
bool withGpuDevice(const std::function<void(const GpuDevice &)> &work, bool wait) {
    return withGpuDevice(currentGpu(), work, wait);
}
void releaseUnheldGpuPhotograph() noexcept {
    try {
        const auto gpu = currentGpu();
        if (!gpu->started())
            return;
        std::unique_lock<std::mutex> lock(gpu->work, std::try_to_lock);
        if (lock)
            gpu->releaseUnheldPhotograph();
    } catch (...) {
    }
}
bool tryCleanupGpuDevice(const std::weak_ptr<Gpu> &owner,
                         const std::function<void(const GpuDevice &)> &work) {
    const auto gpu = owner.lock();
    if (!gpu || !gpu->started())
        return false;
    std::unique_lock<std::mutex> lock(gpu->work, std::try_to_lock);
    if (!lock || !gpu->device)
        return false;
    work(gpu->borrowed());
    return true;
}
#else
struct GpuRender::State {};
GpuRender::GpuRender(const cv::Mat &, const PageProjection &, double, const Canvas &,
                     const CropBackdrop *, std::size_t) {
    throw GpuUnavailable(Message("this build has no GPU acceleration"), true);
}
cv::Mat GpuRender::rows(int, int, const PipelineCallbacks &) { return {}; }
int GpuRender::passRows() const { return 1; }
GpuResampling gpuResampling() { return GpuResampling::Unknown; }
void releaseUnheldGpuPhotograph() noexcept {}
#endif
GpuRender::~GpuRender() = default;
} // namespace detail

bool gpuSupported() { return DEWARPER_GPU; }
void prepareGpu() {
#if DEWARPER_GPU
    detail::currentGpu()->prepare();
#endif
}
GpuStatus gpuStatus() {
#if DEWARPER_GPU
    return detail::currentGpu()->status();
#else
    return {false, Message("this build has no GPU acceleration")};
#endif
}
std::vector<ListedGpu> listGpus() {
#if DEWARPER_GPU
    detail::WebGpu api;
    detail::loadWebGpu(api);
    if (const auto instance = detail::openInstance(api); instance.get())
        return detail::listAdapters(api, instance).gpus;
#endif
    return {};
}
void chooseGpu(const std::string &id) {
#if DEWARPER_GPU
    std::shared_ptr<detail::Gpu> replaced;
    auto &current = detail::current();
    std::lock_guard<std::mutex> lock(current.mutex);
    if (current.gpu->choice != id)
        replaced = std::exchange(current.gpu, std::make_shared<detail::Gpu>(id));
#else
    (void)id;
#endif
}
} // namespace dewarper
