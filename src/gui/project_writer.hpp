#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace dewarper::gui {
class ProjectWriter {
  public:
    ProjectWriter() : state_(std::make_shared<State>()) {}
    ProjectWriter(const ProjectWriter &) = delete;
    ProjectWriter &operator=(const ProjectWriter &) = delete;

    void enqueue(std::function<void()> task) { enqueue(std::move(task), false); }

    void enqueueRecovery(std::function<void()> task) { enqueue(std::move(task), true); }

    static void waitForAll() {
        auto &all = registry();
        std::unique_lock<std::mutex> lock(all.mutex);
        all.idle.wait(lock, [&] { return all.outstanding == 0; });
    }

  private:
    struct QueuedWrite {
        std::function<void()> work;
        bool recovery;
    };
    void enqueue(std::function<void()> task, bool recovery) {
        bool start = false;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (recovery && !state_->tasks.empty() && state_->tasks.back().recovery) {
                state_->tasks.back().work = std::move(task);
                return;
            }
            state_->tasks.push_back({std::move(task), recovery});
            {
                std::lock_guard<std::mutex> all_lock(registry().mutex);
                ++registry().outstanding;
            }
            start = !state_->running;
            state_->running = true;
        }
        if (!start)
            return;
        try {
            std::thread([state = state_] { drain(*state); }).detach();
        } catch (...) {
            drain(*state_);
        }
    }

    struct State {
        std::mutex mutex;
        std::deque<QueuedWrite> tasks;
        bool running = false;
    };
    struct Registry {
        std::mutex mutex;
        std::condition_variable idle;
        std::size_t outstanding = 0;
    };
    static Registry &registry() {
        static auto *all = new Registry;
        return *all;
    }
    static void drain(State &state) {
        for (;;) {
            std::function<void()> task;
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                if (state.tasks.empty()) {
                    state.running = false;
                    return;
                }
                task = std::move(state.tasks.front().work);
                state.tasks.pop_front();
            }
            try {
                task();
            } catch (...) {
            }
            auto &all = registry();
            std::lock_guard<std::mutex> lock(all.mutex);
            if (--all.outstanding == 0)
                all.idle.notify_all();
        }
    }
    std::shared_ptr<State> state_;
};
} // namespace dewarper::gui
