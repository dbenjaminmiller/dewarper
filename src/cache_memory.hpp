#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace dewarper::detail {
class CacheMemory;

class CacheResidency {
  public:
    static std::shared_ptr<CacheResidency> track(std::function<bool()> evict);
    void setBytes(std::size_t bytes) { bytes_.store(bytes); }
    std::size_t bytes() const { return bytes_.load(); }
    void touch();

  private:
    friend class CacheMemory;
    explicit CacheResidency(std::function<bool()> evict) : evict_(std::move(evict)) {}
    std::atomic<std::size_t> bytes_{0};
    std::atomic<std::uint64_t> last_use_{0};
    std::function<bool()> evict_;
};

class CacheMemory {
  public:
    static CacheMemory &instance() {
        static CacheMemory memory;
        return memory;
    }
    void setBudget(std::size_t bytes) {
        budget_.store(bytes);
        trim();
    }
    std::size_t budget() const { return budget_.load(); }
    std::size_t retainedBytes() {
        std::size_t total = 0;
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto &entry : entries_)
            if (auto live = entry.lock())
                total += live->bytes();
        return total;
    }
    void trim(const CacheResidency *keep = nullptr) {
        std::unique_lock<std::mutex> trimming(trim_mutex_, std::try_to_lock);
        if (!trimming)
            return;
        struct Snapshot {
            std::shared_ptr<CacheResidency> entry;
            std::uint64_t last_use;
            std::size_t bytes;
        };
        std::vector<Snapshot> live;
        std::size_t total = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto &weak : entries_)
                if (auto entry = weak.lock()) {
                    const auto bytes = entry->bytes();
                    if (!bytes)
                        continue;
                    total += bytes;
                    live.push_back({entry, entry->last_use_.load(), bytes});
                }
        }
        const auto limit = budget_.load();
        if (total <= limit)
            return;
        std::stable_sort(live.begin(), live.end(),
                         [](const auto &a, const auto &b) { return a.last_use < b.last_use; });
        for (const auto &item : live) {
            if (total <= limit)
                break;
            if (item.entry.get() == keep)
                continue;
            try {
                if (!item.entry->evict_())
                    continue;
            } catch (...) {
                continue;
            }
            total -= item.bytes - std::min(item.bytes, item.entry->bytes());
        }
    }

  private:
    friend class CacheResidency;
    void add(const std::shared_ptr<CacheResidency> &entry) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (++registrations_ >= 64) {
            entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                          [](const auto &weak) { return weak.expired(); }),
                           entries_.end());
            registrations_ = 0;
        }
        entries_.push_back(entry);
        entry->last_use_.store(++clock_);
    }
    std::mutex mutex_, trim_mutex_;
    std::vector<std::weak_ptr<CacheResidency>> entries_;
    std::atomic<std::size_t> budget_{std::size_t(2) << 30};
    std::atomic<std::uint64_t> clock_{0};
    unsigned registrations_ = 0;
};
inline std::shared_ptr<CacheResidency> CacheResidency::track(std::function<bool()> evict) {
    auto entry = std::shared_ptr<CacheResidency>(new CacheResidency(std::move(evict)));
    CacheMemory::instance().add(entry);
    return entry;
}
inline void CacheResidency::touch() { last_use_.store(++CacheMemory::instance().clock_); }
} // namespace dewarper::detail
