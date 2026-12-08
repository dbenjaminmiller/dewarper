#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#if defined(__APPLE__)
#include <malloc/malloc.h>
#include <sys/sysctl.h>
#elif defined(_WIN32)
#include <wx/msw/wrapwin.h>
#include <malloc.h>
#else
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

namespace dewarper::gui {
inline std::size_t physicalMemory() {
#if defined(__APPLE__)
    std::uint64_t bytes = 0;
    std::size_t size = sizeof(bytes);
    return sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) == 0 ? bytes : 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? static_cast<std::size_t>(status.ullTotalPhys) : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? std::size_t(pages) * std::size_t(page) : 0;
#endif
}

inline void returnFreedMemory() noexcept {
#if defined(__APPLE__)
    malloc_zone_pressure_relief(nullptr, 0);
#elif defined(_WIN32)
    _heapmin();
#elif defined(__GLIBC__)
    malloc_trim(0);
#endif
}

inline std::size_t pixelMemoryBudget() {
    constexpr std::size_t megabyte = std::size_t(1) << 20;
    const auto memory = physicalMemory();
    return memory ? std::clamp(memory / 32, 128 * megabyte, 512 * megabyte) : 256 * megabyte;
}
} // namespace dewarper::gui
