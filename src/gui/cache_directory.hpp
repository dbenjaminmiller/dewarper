#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace dewarper::gui {
class CacheFileLock {
  public:
    explicit CacheFileLock(const std::filesystem::path &path) {
#ifdef _WIN32
        file_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE)
            throw std::system_error(GetLastError(), std::system_category());
#else
        file_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (file_ < 0)
            throw std::system_error(errno, std::generic_category());
#endif
    }
    CacheFileLock(const CacheFileLock &) = delete;
    ~CacheFileLock() {
#ifdef _WIN32
        CloseHandle(file_);
#else
        ::close(file_);
#endif
    }
    bool lock(bool exclusive, bool wait = true) {
#ifdef _WIN32
        OVERLAPPED offset{};
        const DWORD flags =
            (exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0) | (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY);
        if (LockFileEx(file_, flags, 0, 1, 0, &offset))
            return true;
        const auto error = GetLastError();
        if (!wait && error == ERROR_LOCK_VIOLATION)
            return false;
        throw std::system_error(error, std::system_category());
#else
        while (::flock(file_, (exclusive ? LOCK_EX : LOCK_SH) | (wait ? 0 : LOCK_NB)) != 0) {
            if (errno == EINTR)
                continue;
            if (!wait && (errno == EWOULDBLOCK || errno == EAGAIN))
                return false;
            throw std::system_error(errno, std::generic_category());
        }
        return true;
#endif
    }
    void unlock() noexcept {
#ifdef _WIN32
        OVERLAPPED offset{};
        UnlockFileEx(file_, 0, 1, 0, &offset);
#else
        ::flock(file_, LOCK_UN);
#endif
    }

  private:
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    int file_ = -1;
#endif
};

class CacheDirectory {
    struct State {
        State(const std::filesystem::path &base, std::string identity)
            : identity(std::move(identity)), owners(suffixed(base, ".owners")),
              mutation(suffixed(base, ".mutation")) {
            owners.lock(false);
        }
        static std::filesystem::path suffixed(std::filesystem::path path, const char *suffix) {
            path += suffix;
            return path;
        }
        const std::string identity;
        std::mutex mutex;
        CacheFileLock owners, mutation;
        std::atomic<std::size_t> clients{0};
    };

  public:
    class Guard {
      public:
        explicit Guard(std::shared_ptr<State> state)
            : state_(std::move(state)), lock_(state_->mutex) {
            state_->mutation.lock(true);
        }
        Guard(const Guard &) = delete;
        ~Guard() {
            if (exclusive_owner_) {
                state_->owners.unlock();
                try {
                    state_->owners.lock(false);
                } catch (...) {
                }
            }
            state_->mutation.unlock();
        }
        bool onlyOwner() {
            if (state_->clients != 1)
                return false;
            state_->owners.unlock();
            exclusive_owner_ = state_->owners.lock(true, false);
            if (!exclusive_owner_)
                state_->owners.lock(false);
            return exclusive_owner_;
        }

      private:
        std::shared_ptr<State> state_;
        std::unique_lock<std::mutex> lock_;
        bool exclusive_owner_ = false;
    };

    explicit CacheDirectory(const std::filesystem::path &path) {
        for (;;) {
            auto state = stateFor(path);
            std::lock_guard<std::mutex> lock(state->mutex);
            try {
                if (directoryIdentity(path) != state->identity)
                    continue;
            } catch (const std::system_error &) {
                std::error_code error;
                if (std::filesystem::exists(path, error) || error)
                    throw;
                continue;
            }
            ++state->clients;
            state_ = std::move(state);
            break;
        }
    }
    ~CacheDirectory() { --state_->clients; }
    Guard lock() const { return Guard(state_); }

  private:
    friend struct CacheDirectoryTestAccess;
    static std::string directoryIdentity(const std::filesystem::path &path) {
#ifdef _WIN32
        const auto file = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            throw std::system_error(GetLastError(), std::system_category());
        BY_HANDLE_FILE_INFORMATION identity{};
        const bool read = GetFileInformationByHandle(file, &identity);
        const auto error = GetLastError();
        CloseHandle(file);
        if (!read)
            throw std::system_error(error, std::system_category());
        return std::to_string(identity.dwVolumeSerialNumber) + "-" +
               std::to_string((std::uint64_t(identity.nFileIndexHigh) << 32) |
                              identity.nFileIndexLow);
#else
        struct stat identity{};
        if (::stat(path.c_str(), &identity) != 0)
            throw std::system_error(errno, std::generic_category());
        return std::to_string(identity.st_dev) + "-" + std::to_string(identity.st_ino);
#endif
    }
    static std::filesystem::path coordinationDirectory() {
#ifdef _WIN32
        wchar_t folder[MAX_PATH]{};
        if (FAILED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA | CSIDL_FLAG_CREATE, nullptr,
                                    SHGFP_TYPE_CURRENT, folder)))
            throw std::runtime_error("cannot locate cache coordination folder");
        const auto directory = std::filesystem::path(folder) / L"Dewarper" / L"CacheLocks";
#else
        const auto directory =
            std::filesystem::path("/tmp") / ("dewarper-cache-locks-" + std::to_string(getuid()));
#endif
        std::filesystem::create_directories(directory);
#ifndef _WIN32
        struct stat status{};
        if (lstat(directory.c_str(), &status) || !S_ISDIR(status.st_mode) ||
            status.st_uid != getuid())
            throw std::runtime_error("cache coordination folder has an unexpected owner");
        std::filesystem::permissions(directory, std::filesystem::perms::owner_all);
#endif
        return directory;
    }
    static std::shared_ptr<State> stateFor(const std::filesystem::path &path) {
        static std::mutex mutex;
        static std::map<std::string, std::weak_ptr<State>> states;
        std::filesystem::create_directories(path);
        const auto key = directoryIdentity(path);
        std::lock_guard<std::mutex> lock(mutex);
        auto &entry = states[key];
        if (auto state = entry.lock())
            return state;
        const auto directory = coordinationDirectory();
        std::uint64_t hash = 14695981039346656037ull;
        for (const unsigned char byte : key) {
            hash ^= byte;
            hash *= 1099511628211ull;
        }
        std::ostringstream name;
        name << std::hex << hash;
        auto state = std::make_shared<State>(directory / name.str(), key);
        entry = state;
        return state;
    }
    std::shared_ptr<State> state_;
};
} // namespace dewarper::gui
