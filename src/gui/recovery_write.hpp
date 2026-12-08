#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

namespace dewarper::gui {
class RecoveryWriteState {
  public:
    struct Ticket {
        std::uint64_t generation, revision;
    };
    bool ready(std::uint64_t revision) const {
        return revision != recovered_ && (!pending_ || pending_->revision != revision);
    }
    std::optional<Ticket> begin(std::uint64_t revision) {
        if (!ready(revision))
            return std::nullopt;
        pending_ = Ticket{++generation_, revision};
        return pending_;
    }
    bool finish(Ticket ticket, bool saved) {
        if (!pending_ || ticket.generation != pending_->generation ||
            ticket.revision != pending_->revision)
            return false;
        pending_.reset();
        if (saved) {
            recovered_ = ticket.revision;
            failures_ = 0;
        } else
            failures_ = std::min(failures_ + 1, 5u);
        return true;
    }
    void discard(std::uint64_t revision) {
        ++generation_;
        pending_.reset();
        recovered_ = revision;
        failures_ = 0;
    }
    unsigned failures() const { return failures_; }
    int retryDelayMilliseconds() const {
        return std::min(60000, 5000 << (failures_ ? failures_ - 1 : 0));
    }

  private:
    std::uint64_t generation_ = 0, recovered_ = 0;
    std::optional<Ticket> pending_;
    unsigned failures_ = 0;
};
} // namespace dewarper::gui
