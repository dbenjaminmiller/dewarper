#include "../src/gpu_mapping.hpp"
#include "../src/gpu_resources.hpp"
#include <iostream>
#include <stdexcept>

using namespace dewarper::detail;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
struct Fake {
    WGPUBufferMapCallbackInfo callback{};
    std::atomic<bool> lost{false};
    bool delayed = false, failed = false, null_range = false;
    int unmapped = 0;
    unsigned char bytes[8] = {12, 34};
    void complete(WGPUMapAsyncStatus status) {
        const auto pending = callback;
        callback = {};
        require(pending.callback != nullptr, "no pending map callback");
        pending.callback(status, {}, pending.userdata1, pending.userdata2);
    }
} *fake;
WebGpu api() {
    WebGpu value{};
    value.BufferMapAsync = [](WGPUBuffer, WGPUMapMode, size_t, size_t,
                              WGPUBufferMapCallbackInfo callback) -> WGPUFuture {
        fake->callback = callback;
        return {};
    };
    value.InstanceWaitAny = [](WGPUInstance, size_t, WGPUFutureWaitInfo *,
                               uint64_t) -> WGPUWaitStatus {
        if (fake->delayed)
            fake->lost = true;
        else
            fake->complete(fake->failed ? WGPUMapAsyncStatus_Error : WGPUMapAsyncStatus_Success);
        return WGPUWaitStatus_Success;
    };
    value.InstanceProcessEvents = [](WGPUInstance) {
        if (!fake->delayed)
            fake->complete(fake->failed ? WGPUMapAsyncStatus_Error : WGPUMapAsyncStatus_Success);
    };
    value.BufferGetConstMappedRange = [](WGPUBuffer, size_t, size_t) -> const void * {
        return fake->null_range ? nullptr : fake->bytes;
    };
    value.BufferUnmap = [](WGPUBuffer) { ++fake->unmapped; };
    return value;
}
} // namespace
struct OwnedCounters {
    int destroyed = 0, released = 0;
};
int main() {
    try {
        OwnedCounters counters;
        const auto handle = reinterpret_cast<WGPUBuffer>(&counters);
        const auto release =
            +[](WGPUBuffer value) { ++reinterpret_cast<OwnedCounters *>(value)->released; };
        const auto destroy =
            +[](WGPUBuffer value) { ++reinterpret_cast<OwnedCounters *>(value)->destroyed; };
        {
            GpuOwned<WGPUBuffer> first(handle, release, destroy);
            auto second = std::move(first);
            require(first.get() == nullptr && second.get() == handle,
                    "move duplicated GPU ownership");
            second.reset();
            second.reset();
        }
        require(counters.destroyed == 1 && counters.released == 1,
                "GPU buffer freed twice or leaked");
        try {
            GpuOwned<WGPUBuffer> unwinding(handle, release, destroy);
            throw std::runtime_error("injected GPU preparation failure");
        } catch (const std::runtime_error &) {
        }
        require(counters.destroyed == 2 && counters.released == 2,
                "GPU resource leaked on exception");
        const auto functions = api();
        for (int scenario = 0; scenario < 5; ++scenario) {
            Fake state;
            fake = &state;
            state.delayed = scenario == 1;
            state.failed = scenario == 2;
            state.null_range = scenario == 3;
            bool refused = false;
            try {
                GpuReadMapping mapped(functions, nullptr, nullptr, nullptr, state.lost);
                const auto *bytes = mapped.read(5);
                require(bytes[0] == 12 && bytes[1] == 34, "read returned different mapped bytes");
                if (scenario == 4)
                    throw std::runtime_error("caller stopped processing the result");
            } catch (const GpuUnavailable &) {
                refused = true;
            } catch (const std::runtime_error &) {
                if (scenario != 4)
                    throw;
            }
            require(refused == (scenario >= 1 && scenario <= 3), "unexpected map outcome");
            require(state.unmapped == 1, "the map was not released exactly once");
            if (state.delayed)
                state.complete(WGPUMapAsyncStatus_Aborted);
            require(state.callback.callback == nullptr, "callback did not finish");
        }
        std::cout << "GPU mapping lifetime: ok\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "GPU mapping lifetime: " << error.what() << '\n';
        return 1;
    }
}
