#pragma once

#include "dewarper/image_io.hpp"
#include "dewarper/pipeline.hpp"
#include <nlohmann/json.hpp>
#include <wx/stdpaths.h>
#include <wx/translation.h>
#include <wx/utils.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>
#ifdef _WIN32
#include <wx/msw/wrapwin.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace dewarper::gui {
inline std::filesystem::path recoveryFolder() {
#if defined(__WXGTK__) || (defined(__unix__) && !defined(__APPLE__))
    const char *data = std::getenv("XDG_DATA_HOME");
    const auto base = data && *data ? std::filesystem::u8path(data)
                                    : std::filesystem::u8path(wxGetHomeDir().ToUTF8().data()) /
                                          ".local" / "share";
    return base / "Dewarper" / "Recovery";
#else
    return std::filesystem::u8path(wxStandardPaths::Get().GetUserLocalDataDir().ToUTF8().data()) /
           "Recovery";
#endif
}

class SessionLock {
  public:
    SessionLock() = default;
    SessionLock(const SessionLock &) = delete;
    SessionLock &operator=(const SessionLock &) = delete;
    ~SessionLock() { release(); }
    bool take(const std::filesystem::path &path) {
        release();
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
        return handle_ != INVALID_HANDLE_VALUE;
#else
        descriptor_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (descriptor_ < 0)
            return false;
        if (::flock(descriptor_, LOCK_EX | LOCK_NB) == 0)
            return true;
        ::close(descriptor_);
        descriptor_ = -1;
        return false;
#endif
    }
    void release() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE)
            CloseHandle(handle_);
        handle_ = INVALID_HANDLE_VALUE;
#else
        if (descriptor_ >= 0)
            ::close(descriptor_);
        descriptor_ = -1;
#endif
    }

  private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int descriptor_ = -1;
#endif
};

struct Recovery {
    std::filesystem::path file;
    std::filesystem::path original;
    std::string name;
};

class RecoverySession {
  public:
    void open(const std::filesystem::path &root = recoveryFolder()) {
        std::error_code error;
        std::filesystem::create_directories(root, error);
        const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count();
        folder_ =
            root / ("session-" + std::to_string(wxGetProcessId()) + "-" + std::to_string(stamp));
        if (!std::filesystem::create_directories(folder_, error) ||
            !lock_.take(folder_ / "session.lock"))
            folder_.clear();
    }
    std::filesystem::path file(const std::string &name) const {
        return folder_.empty() ? std::filesystem::path() : folder_ / (name + ".dewarper");
    }
    bool active() const { return !folder_.empty(); }
    void close() {
        if (folder_.empty())
            return;
        lock_.release();
        std::error_code error;
        std::filesystem::remove(folder_ / "session.lock", error);
        std::filesystem::remove(folder_, error);
        folder_.clear();
    }

    std::vector<Recovery> abandoned(const std::filesystem::path &root = recoveryFolder()) {
        std::vector<Recovery> found;
        std::error_code error;
        for (std::filesystem::directory_iterator entry(root, error), end; !error && entry != end;
             entry.increment(error)) {
            const auto folder = entry->path();
            if (folder == folder_ || !entry->is_directory() ||
                folder.filename().u8string().rfind("session-", 0) != 0)
                continue;
            auto lock = std::make_unique<SessionLock>();
            if (!lock->take(folder / "session.lock"))
                continue;
            std::vector<Recovery> recoveries;
            std::error_code inner;
            for (std::filesystem::directory_iterator file(folder, inner), last;
                 !inner && file != last; file.increment(inner)) {
                const auto path = file->path();
                if (path.extension() != ".dewarper" ||
                    !std::filesystem::is_regular_file(path, inner))
                    continue;
                Recovery recovery;
                recovery.file = path;
                recovery.name = path.stem().u8string();
                auto described = path;
                described.replace_extension(".json");
                try {
                    const auto about =
                        nlohmann::json::parse(readProjectText(described, std::size_t(1) << 20));
                    recovery.original = std::filesystem::u8path(about.value("project", ""));
                    recovery.name = about.value("name", std::string(wxTRANSLATE("Untitled")));
                } catch (const std::exception &) {
                    recovery.original.clear();
                    recovery.name = path.stem().u8string();
                }
                recoveries.push_back(std::move(recovery));
            }
            if (recoveries.empty()) {
                lock->release();
                if (!inner) {
                    std::filesystem::remove(folder / "session.lock", inner);
                    if (!inner)
                        std::filesystem::remove(folder, inner);
                }
                continue;
            }
            found.insert(found.end(), recoveries.begin(), recoveries.end());
            held_.push_back({folder, std::move(lock), !inner});
        }
        return found;
    }
    void discardAbandoned(const std::vector<std::filesystem::path> &kept = {}) {
        for (auto &[folder, lock, complete] : held_) {
            lock->release();
            if (!complete || std::find(kept.begin(), kept.end(), folder) != kept.end())
                continue;
            std::error_code error;
            std::filesystem::remove_all(folder, error);
        }
        held_.clear();
    }

  private:
    std::filesystem::path folder_;
    SessionLock lock_;
    struct HeldSession {
        std::filesystem::path folder;
        std::unique_ptr<SessionLock> lock;
        bool complete;
    };
    std::vector<HeldSession> held_;
};

inline nlohmann::json recoveryAbout(const std::filesystem::path &original,
                                    const std::string &name) {
    return {{"format", "dewarper-recovery"},
            {"version", 1},
            {"project", original.generic_u8string()},
            {"name", name},
            {"release", releaseVersion()}};
}
} // namespace dewarper::gui
