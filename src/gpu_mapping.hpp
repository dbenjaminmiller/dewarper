#pragma once
#include "gpu_device.hpp"
#include <memory>

#if DEWARPER_GPU
namespace dewarper::detail {
class GpuReadMapping {
  public:
    GpuReadMapping(const WebGpu &api, WGPUInstance instance, WGPUDevice device, WGPUBuffer buffer,
                   const std::atomic<bool> &lost)
        : api_(api), instance_(instance), device_(device), buffer_(buffer), lost_(lost) {}
    ~GpuReadMapping() {
        if (requested_)
            api_.BufferUnmap(buffer_);
    }
    GpuReadMapping(const GpuReadMapping &) = delete;
    GpuReadMapping &operator=(const GpuReadMapping &) = delete;

    const unsigned char *read(std::size_t bytes) {
        struct Completion {
            std::atomic<bool> done{false};
            WGPUMapAsyncStatus status = WGPUMapAsyncStatus_Error;
        };
        auto completion = std::make_shared<Completion>();
        WGPUBufferMapCallbackInfo callback{};
        callback.mode = WGPUCallbackMode_AllowProcessEvents;
        callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *data, void *) {
            std::unique_ptr<std::shared_ptr<Completion>> owner(
                static_cast<std::shared_ptr<Completion> *>(data));
            (*owner)->status = status;
            (*owner)->done.store(true, std::memory_order_release);
        };
        callback.userdata1 = new std::shared_ptr<Completion>(completion);
        bytes = (bytes + 3) / 4 * 4;
        requested_ = true;
        const WGPUFuture future =
            api_.BufferMapAsync(buffer_, WGPUMapMode_Read, 0, bytes, callback);
        while (!completion->done.load(std::memory_order_acquire) && !lost_) {
            WGPUFutureWaitInfo wait{};
            wait.future = future;
            if (api_.InstanceWaitAny(instance_, 1, &wait, 100000000) == WGPUWaitStatus_Error)
                api_.InstanceProcessEvents(instance_);
        }
        if (lost_ || completion->status != WGPUMapAsyncStatus_Success)
            throw GpuUnavailable(lost_ ? Message("the GPU was lost")
                                       : Message("the GPU's results could not be read"),
                                 lost_);
        const auto *data =
            static_cast<const unsigned char *>(api_.BufferGetConstMappedRange(buffer_, 0, bytes));
        if (!data)
            throw GpuUnavailable(Message("the GPU's mapped results are unavailable"), false);
        return data;
    }

  private:
    const WebGpu &api_;
    WGPUInstance instance_;
    WGPUDevice device_;
    WGPUBuffer buffer_;
    const std::atomic<bool> &lost_;
    bool requested_ = false;
};
} // namespace dewarper::detail
#endif
