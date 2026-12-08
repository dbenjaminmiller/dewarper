#pragma once
#include <webgpu/webgpu.h>
#include <vector>

namespace dewarper::detail {
void useDawnProcs();
WGPUInstance createDawnInstance(const WGPUInstanceDescriptor &descriptor);
std::vector<WGPUAdapter> dawnAdapters(WGPUInstance instance,
                                      const WGPURequestAdapterOptions &options);
} // namespace dewarper::detail
