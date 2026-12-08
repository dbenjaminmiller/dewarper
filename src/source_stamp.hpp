#pragma once

#include "dewarper/image_io.hpp"
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <system_error>
#include <string>
#include <mutex>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#define DEWARPER_SOURCE_RESTORE_WINDOWS_HEADERS
#endif
#include <windows.h>
#ifdef DEWARPER_SOURCE_RESTORE_WINDOWS_HEADERS
#undef WIN32_LEAN_AND_MEAN
#undef DEWARPER_SOURCE_RESTORE_WINDOWS_HEADERS
#endif
#else
#include <sys/stat.h>
#endif

namespace dewarper::detail {
struct SourceStamp {
    std::uintmax_t size = 0;
    std::filesystem::file_time_type modified;
    std::array<std::uint64_t, 4> changed{};
    bool operator==(const SourceStamp &other) const {
        return size == other.size && modified == other.modified && changed == other.changed;
    }
    bool operator!=(const SourceStamp &other) const { return !(*this == other); }
};
struct SourceIdentity {
    std::filesystem::path path;
    SourceStamp stamp;
    std::size_t frame = 0;
    mutable std::mutex mutex;
    mutable std::string fingerprint, content, verified;
};

inline std::array<std::uint64_t, 4> sourceChangeStamp(const std::filesystem::path &path) {
#ifdef _WIN32
    const auto file = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        throw std::filesystem::filesystem_error(
            "cannot inspect source", path, std::error_code(GetLastError(), std::system_category()));
    BY_HANDLE_FILE_INFORMATION identity{};
    FILE_BASIC_INFO times{};
    const bool read = GetFileInformationByHandle(file, &identity) &&
                      GetFileInformationByHandleEx(file, FileBasicInfo, &times, sizeof(times));
    const auto error = GetLastError();
    CloseHandle(file);
    if (!read)
        throw std::filesystem::filesystem_error("cannot inspect source", path,
                                                std::error_code(error, std::system_category()));
    return {identity.dwVolumeSerialNumber,
            (std::uint64_t(identity.nFileIndexHigh) << 32) | identity.nFileIndexLow,
            static_cast<std::uint64_t>(times.ChangeTime.QuadPart),
            static_cast<std::uint64_t>(times.LastWriteTime.QuadPart)};
#else
    struct stat status{};
    if (stat(path.c_str(), &status) != 0)
        throw std::filesystem::filesystem_error("cannot inspect source", path,
                                                std::error_code(errno, std::generic_category()));
#ifdef __APPLE__
    const auto changed = status.st_ctimespec;
#else
    const auto changed = status.st_ctim;
#endif
    return {static_cast<std::uint64_t>(status.st_dev), static_cast<std::uint64_t>(status.st_ino),
            static_cast<std::uint64_t>(changed.tv_sec),
            static_cast<std::uint64_t>(changed.tv_nsec)};
#endif
}
inline SourceStamp sourceStamp(const std::filesystem::path &path) {
    return {std::filesystem::file_size(path), std::filesystem::last_write_time(path),
            sourceChangeStamp(path)};
}

template <class Read> auto readSteadily(const Read &read) -> decltype(read()) {
    constexpr int attempts = 3;
    for (int attempt = 1;; ++attempt) {
        try {
            return read();
        } catch (const SourceChanged &) {
            if (attempt == attempts)
                throw;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(250 * attempt));
    }
}
} // namespace dewarper::detail
