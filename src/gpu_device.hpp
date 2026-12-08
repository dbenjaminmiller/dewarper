#pragma once
#include "gpu_render.hpp"
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#ifndef DEWARPER_GPU
#define DEWARPER_GPU 0
#endif
#if DEWARPER_GPU
#include <webgpu/webgpu.h>

#define DEWARPER_WEBGPU_FUNCTIONS(X)                                                               \
    X(InstanceRelease)                                                                             \
    X(InstanceRequestAdapter)                                                                      \
    X(InstanceProcessEvents)                                                                       \
    X(AdapterGetInfo)                                                                              \
    X(AdapterInfoFreeMembers)                                                                      \
    X(AdapterGetLimits)                                                                            \
    X(AdapterHasFeature)                                                                           \
    X(AdapterRelease)                                                                              \
    X(AdapterRequestDevice)                                                                        \
    X(DeviceRelease)                                                                               \
    X(DeviceGetLimits)                                                                             \
    X(DeviceGetQueue)                                                                              \
    X(DeviceCreateBuffer)                                                                          \
    X(DeviceCreateShaderModule)                                                                    \
    X(DeviceCreateBindGroupLayout)                                                                 \
    X(DeviceCreatePipelineLayout)                                                                  \
    X(DeviceCreateComputePipeline)                                                                 \
    X(DeviceCreateBindGroup)                                                                       \
    X(DeviceCreateCommandEncoder)                                                                  \
    X(InstanceWaitAny)                                                                             \
    X(QueueRelease)                                                                                \
    X(QueueWriteBuffer)                                                                            \
    X(QueueSubmit)                                                                                 \
    X(CommandEncoderBeginComputePass)                                                              \
    X(CommandEncoderCopyBufferToBuffer)                                                            \
    X(CommandEncoderFinish)                                                                        \
    X(CommandEncoderRelease)                                                                       \
    X(CommandBufferRelease)                                                                        \
    X(ComputePassEncoderSetPipeline)                                                               \
    X(ComputePassEncoderSetBindGroup)                                                              \
    X(ComputePassEncoderDispatchWorkgroups)                                                        \
    X(ComputePassEncoderEnd)                                                                       \
    X(ComputePassEncoderRelease)                                                                   \
    X(BufferMapAsync)                                                                              \
    X(BufferGetConstMappedRange)                                                                   \
    X(BufferGetMappedRange)                                                                        \
    X(BufferUnmap)                                                                                 \
    X(BufferDestroy)                                                                               \
    X(BufferRelease)                                                                               \
    X(BindGroupLayoutRelease)                                                                      \
    X(ComputePipelineRelease)                                                                      \
    X(BindGroupRelease)                                                                            \
    X(PipelineLayoutRelease)                                                                       \
    X(ShaderModuleRelease)

namespace dewarper::detail {
struct WebGpu {
#define DEWARPER_WEBGPU_POINTER(name) decltype(&wgpu##name) name = nullptr;
    DEWARPER_WEBGPU_FUNCTIONS(DEWARPER_WEBGPU_POINTER)
#undef DEWARPER_WEBGPU_POINTER
};

class Gpu;
struct GpuDevice {
    std::shared_ptr<Gpu> gpu;
    int number;
    const WebGpu &api;
    WGPUInstance instance;
    WGPUDevice device;
    WGPUQueue queue;
    std::uint64_t max_binding, max_buffer;
    std::uint32_t max_groups;
    const std::atomic<bool> &lost;
    std::function<void()> check;
};
std::shared_ptr<Gpu> currentGpu();
GpuStatus gpuStatus(const std::shared_ptr<Gpu> &gpu);
bool withGpuDevice(const std::shared_ptr<Gpu> &gpu,
                   const std::function<void(const GpuDevice &)> &work, bool wait = true);
bool withGpuDevice(const std::function<void(const GpuDevice &)> &work, bool wait = true);
bool tryCleanupGpuDevice(const std::weak_ptr<Gpu> &gpu,
                         const std::function<void(const GpuDevice &)> &work);

void *gpuState(Gpu &gpu, const std::string &name,
               const std::function<std::shared_ptr<void>()> &make);
template <class State, class... Arguments>
State &gpuState(Gpu &gpu, const std::string &name, const Arguments &...arguments) {
    return *static_cast<State *>(gpuState(gpu, name, [&]() -> std::shared_ptr<void> {
        return std::make_shared<State>(arguments...);
    }));
}

class GpuStart {
  public:
    explicit GpuStart(std::shared_ptr<Gpu> gpu);
    ~GpuStart();
    GpuStart(const GpuStart &) = delete;
    GpuStart &operator=(const GpuStart &) = delete;
    const std::shared_ptr<Gpu> &gpu() const { return gpu_; }
    static bool stopping();

  private:
    std::shared_ptr<Gpu> gpu_;
};
void stopGpuStart();
} // namespace dewarper::detail
#endif
