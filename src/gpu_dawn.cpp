#include "gpu_dawn.hpp"
#if !DEWARPER_DAWN_SHARED
#include <dawn/dawn_proc.h>
#endif
#include <dawn/native/DawnNative.h>
#include <dawn/platform/DawnPlatform.h>
#include <memory>

namespace dewarper::detail {
namespace {
class Done final : public dawn::platform::WaitableEvent {
  public:
    void Wait() override {}
    bool IsComplete() override { return true; }
};

class TaskPool final : public dawn::platform::WorkerTaskPool {
  public:
    std::unique_ptr<dawn::platform::WaitableEvent>
    PostWorkerTask(dawn::platform::PostWorkerTaskCallback callback, void *userdata) override {
        callback(userdata);
        return std::make_unique<Done>();
    }
};

class Platform final : public dawn::platform::Platform {
  public:
    std::unique_ptr<dawn::platform::WorkerTaskPool> CreateWorkerTaskPool() override {
        return std::make_unique<TaskPool>();
    }
};
} // namespace

void useDawnProcs() {
#if !DEWARPER_DAWN_SHARED
    static const bool set = (dawnProcSetProcs(&dawn::native::GetProcs()), true);
    (void)set;
#endif
}

WGPUInstance createDawnInstance(const WGPUInstanceDescriptor &descriptor) {
    static auto *const platform = new Platform();
    dawn::native::DawnInstanceDescriptor dawn_descriptor{};
    dawn_descriptor.platform = platform;
    dawn_descriptor.nextInChain =
        reinterpret_cast<const wgpu::ChainedStruct *>(descriptor.nextInChain);
    WGPUInstanceDescriptor chained = descriptor;
    chained.nextInChain = reinterpret_cast<WGPUChainedStruct *>(&dawn_descriptor);
    return wgpuCreateInstance(&chained);
}

std::vector<WGPUAdapter> dawnAdapters(WGPUInstance instance,
                                      const WGPURequestAdapterOptions &options) {
    const dawn::native::Instance native(reinterpret_cast<dawn::native::InstanceBase *>(instance));
    std::vector<WGPUAdapter> adapters;
    for (const auto &adapter : native.EnumerateAdapters(&options)) {
        wgpuAdapterAddRef(adapter.Get());
        adapters.push_back(adapter.Get());
    }
    return adapters;
}
} // namespace dewarper::detail
