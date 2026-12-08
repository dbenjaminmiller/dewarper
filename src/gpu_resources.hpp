#pragma once
#include "gpu_device.hpp"
#include <functional>
#include <utility>

#if DEWARPER_GPU
namespace dewarper::detail {
template <class Handle> class GpuOwned {
  public:
    using Release = void (*)(Handle);
    GpuOwned() = default;
    GpuOwned(Handle handle, Release release, Release destroy = nullptr)
        : handle_(handle), release_(release), destroy_(destroy) {}
    ~GpuOwned() { reset(); }
    GpuOwned(const GpuOwned &) = delete;
    GpuOwned &operator=(const GpuOwned &) = delete;
    GpuOwned(GpuOwned &&other) noexcept { swap(other); }
    GpuOwned &operator=(GpuOwned &&other) noexcept {
        if (this != &other) {
            reset();
            swap(other);
        }
        return *this;
    }
    Handle get() const { return handle_; }
    operator Handle() const { return handle_; }
    Handle release() { return std::exchange(handle_, nullptr); }
    void reset() {
        if (!handle_)
            return;
        if (destroy_)
            destroy_(handle_);
        release_(std::exchange(handle_, nullptr));
    }

  private:
    void swap(GpuOwned &other) noexcept {
        std::swap(handle_, other.handle_);
        std::swap(release_, other.release_);
        std::swap(destroy_, other.destroy_);
    }
    Handle handle_ = nullptr;
    Release release_ = nullptr, destroy_ = nullptr;
};

template <class Handle> GpuOwned<Handle> ownGpu(Handle handle, void (*release)(Handle)) {
    if (!handle)
        throw GpuUnavailable(Message("the GPU could not create a resource"), false);
    return {handle, release};
}
inline GpuOwned<WGPUBuffer> ownGpuBuffer(const WebGpu &api, WGPUBuffer buffer) {
    if (!buffer)
        throw GpuUnavailable(Message("the GPU could not allocate a buffer"), false);
    return {buffer, api.BufferRelease, api.BufferDestroy};
}

class GpuCommands {
  public:
    GpuCommands(const WebGpu &api, WGPUDevice device, WGPUQueue queue)
        : api_(api), queue_(queue), encoder_(ownGpu(api.DeviceCreateCommandEncoder(device, nullptr),
                                                    api.CommandEncoderRelease)),
          pass_(ownGpu(api.CommandEncoderBeginComputePass(encoder_, nullptr),
                       api.ComputePassEncoderRelease)) {}
    WGPUComputePassEncoder pass() const { return pass_; }
    void endPass() {
        if (pass_) {
            api_.ComputePassEncoderEnd(pass_);
            pass_.reset();
        }
    }
    void copy(WGPUBuffer from, std::uint64_t from_offset, WGPUBuffer to, std::uint64_t to_offset,
              std::uint64_t bytes) {
        endPass();
        api_.CommandEncoderCopyBufferToBuffer(encoder_, from, from_offset, to, to_offset,
                                              (bytes + 3) / 4 * 4);
    }
    void submit(const std::function<void()> &check) {
        endPass();
        auto commands =
            ownGpu(api_.CommandEncoderFinish(encoder_, nullptr), api_.CommandBufferRelease);
        check();
        const auto handle = commands.get();
        api_.QueueSubmit(queue_, 1, &handle);
    }

  private:
    const WebGpu &api_;
    WGPUQueue queue_;
    GpuOwned<WGPUCommandEncoder> encoder_;
    GpuOwned<WGPUComputePassEncoder> pass_;
};
} // namespace dewarper::detail
#endif
