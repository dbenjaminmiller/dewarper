#pragma once
#include "background_job.hpp"
#include "../cache_memory.hpp"

namespace dewarper::gui {
class PreviewRetention {
  public:
    PreviewRetention(wxEvtHandler *owner, int event_id) : state_(std::make_shared<State>()) {
        state_->channel = std::make_shared<WorkerChannel>(owner);
        const std::weak_ptr<State> weak = state_;
        residency_ = detail::CacheResidency::track([weak, event_id] {
            const auto state = weak.lock();
            if (!state)
                return false;
            std::unique_lock<std::mutex> lock(state->mutex, std::try_to_lock);
            if (lock && !state->requested) {
                state->requested =
                    state->channel->post(std::make_unique<wxThreadEvent>(wxEVT_THREAD, event_id));
            }
            return false;
        });
    }
    ~PreviewRetention() { disconnect(); }
    void disconnect() { state_->channel->disconnect(); }
    bool accepts(const wxThreadEvent &event) {
        if (!state_->channel->accepts(event))
            return false;
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->requested = false;
        return true;
    }
    void setBytes(std::size_t bytes) {
        residency_->setBytes(bytes);
        residency_->touch();
        detail::CacheMemory::instance().trim();
    }

  private:
    struct State {
        std::mutex mutex;
        bool requested = false;
        std::shared_ptr<WorkerChannel> channel;
    };
    std::shared_ptr<State> state_;
    std::shared_ptr<detail::CacheResidency> residency_;
};
} // namespace dewarper::gui
