#pragma once

#include <wx/event.h>
#include "dewarper/pipeline.hpp"
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/info.h>
#include <oneapi/tbb/task_arena.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace dewarper::gui {
class WorkerChannel {
  public:
    explicit WorkerChannel(wxEvtHandler *target)
        : target_(target), generation_(++next_generation_) {}
    WorkerChannel(const WorkerChannel &) = delete;
    WorkerChannel &operator=(const WorkerChannel &) = delete;

    bool post(std::unique_ptr<wxThreadEvent> event) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!target_ || !event)
            return false;
        event->SetExtraLong(generation_);
        wxQueueEvent(target_, event.release());
        return true;
    }
    bool accepts(const wxThreadEvent &event) const noexcept {
        return !disconnected_.load() && event.GetExtraLong() == generation_;
    }

    void cancel() noexcept { cancelled_.store(true); }
    bool isCancelled() const noexcept { return cancelled_.load(); }
    void disconnect() {
        std::lock_guard<std::mutex> lock(mutex_);
        disconnected_.store(true);
        cancelled_.store(true);
        target_ = nullptr;
    }

  private:
    std::mutex mutex_;
    wxEvtHandler *target_ = nullptr;
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> disconnected_{false};
    inline static std::atomic<long> next_generation_{0};
    const long generation_;
};

enum class JobPlace {
    Thread,
    Images,
    Pictures,
};

class BackgroundJobs {
  public:
    struct LatestJob {
        std::mutex mutex;
        std::shared_ptr<WorkerChannel> active;
        std::shared_ptr<WorkerChannel> pending_channel;
        std::function<void()> pending;
        bool running = false;
    };

    BackgroundJobs()
        : state_(std::make_shared<State>()), reaper_([state = state_] { reap(*state); }) {}
    BackgroundJobs(const BackgroundJobs &) = delete;
    BackgroundJobs &operator=(const BackgroundJobs &) = delete;
    ~BackgroundJobs() {
        shutdown();
        {
            std::unique_lock<std::mutex> lock(state_->mutex);
            state_->finished.wait(lock, [&] { return state_->idle(); });
            for (auto &arena : state_->arenas)
                arena.second->terminate();
            state_->workers.reset();
        }
        reaper_.join();
    }

    void setImagesAtOnce(int count) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->images_at_once = std::max(1, count);
        auto workers = std::make_unique<tbb::global_control>(
            tbb::global_control::max_allowed_parallelism,
            std::max(tbb::info::default_concurrency(), 2 * state_->images_at_once + 1));
        state_->workers.swap(workers);
    }

    void launch(std::shared_ptr<WorkerChannel> channel, std::function<void()> work,
                JobPlace place = JobPlace::Thread) {
        if (!channel || !work)
            throw std::invalid_argument("a background job needs a channel and callable");
        if (place != JobPlace::Thread) {
            enqueue(std::move(channel), std::move(work), place);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            registerChannel(channel);
            state_->queued.emplace_back();
            const auto job = state_->launched + 1;
            try {
                state_->unfinished.insert(job);
                state_->queued.back() =
                    std::thread([state = state_, job, channel = std::move(channel),
                                 work = std::move(work)]() mutable {
                        runAndRelease(work);
                        ended(*state, job);
                    });
            } catch (...) {
                state_->unfinished.erase(job);
                state_->queued.pop_back();
                throw;
            }
            state_->launched = job;
        }
        state_->ready.notify_one();
    }

    void launchLatest(const std::shared_ptr<LatestJob> &slot,
                      std::shared_ptr<WorkerChannel> channel, std::function<void()> work) {
        if (!slot || !channel || !work)
            throw std::invalid_argument("a latest job needs a slot, channel and callable");
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            registerChannel(channel);
        }
        bool start = false;
        {
            std::lock_guard<std::mutex> lock(slot->mutex);
            if (slot->active)
                slot->active->cancel();
            if (slot->pending_channel)
                slot->pending_channel->disconnect();
            slot->pending_channel = channel;
            slot->pending = std::move(work);
            start = !slot->running;
            slot->running = true;
        }
        if (!start)
            return;
        try {
            launch(channel, [slot] {
                for (;;) {
                    std::function<void()> next;
                    std::shared_ptr<WorkerChannel> next_channel;
                    {
                        std::lock_guard<std::mutex> lock(slot->mutex);
                        if (!slot->pending) {
                            slot->active.reset();
                            slot->running = false;
                            return;
                        }
                        next = std::move(slot->pending);
                        slot->pending = {};
                        next_channel = std::move(slot->pending_channel);
                        slot->active = next_channel;
                    }
                    runAndRelease(next, !next_channel->isCancelled());
                }
            });
        } catch (...) {
            std::lock_guard<std::mutex> lock(slot->mutex);
            slot->running = false;
            slot->pending = {};
            slot->pending_channel.reset();
            throw;
        }
    }

    void shutdown() {
        std::vector<std::shared_ptr<WorkerChannel>> channels;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->stopping = true;
            for (const auto &weak : state_->channels)
                if (auto channel = weak.lock())
                    channels.push_back(std::move(channel));
        }
        for (const auto &channel : channels)
            channel->disconnect();
        state_->ready.notify_one();
    }

    bool waitUntilIdle(std::chrono::milliseconds limit) {
        std::unique_lock<std::mutex> lock(state_->mutex);
        return state_->finished.wait_for(lock, limit, [&] { return state_->idle(); });
    }

    void afterRunningJobs(std::function<void()> then) {
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (!state_->unfinished.empty()) {
                state_->after.emplace_back(state_->launched, std::move(then));
                return;
            }
        }
        then();
    }

  private:
    void enqueue(std::shared_ptr<WorkerChannel> channel, std::function<void()> work,
                 JobPlace place) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        registerChannel(channel);
        auto &arena = state_->arenas[{place, state_->images_at_once}];
        if (!arena)
            arena = std::make_unique<tbb::task_arena>(state_->images_at_once, 0);
        struct Job {
            std::shared_ptr<WorkerChannel> channel;
            std::function<void()> work;
        };
        auto job = std::make_shared<Job>(Job{std::move(channel), std::move(work)});
        const auto number = state_->launched + 1;
        state_->unfinished.insert(number);
        try {
            arena->enqueue([state = state_, job, number] {
                try {
                    runAndRelease(job->work);
                } catch (...) {
                    std::terminate();
                }
                ended(*state, number);
            });
        } catch (...) {
            state_->unfinished.erase(number);
            throw;
        }
        state_->launched = number;
    }

    static void runAndRelease(std::function<void()> &work, bool run = true) {
        struct Cleanup {
            std::function<void()> &work;
            ~Cleanup() {
                work = {};
                releaseIdlePixels();
            }
        } cleanup{work};
        if (run)
            work();
    }

    struct State {
        std::mutex mutex;
        std::condition_variable ready, finished;
        std::list<std::thread> queued;
        std::vector<std::weak_ptr<WorkerChannel>> channels;
        std::uint64_t launched = 0;
        std::set<std::uint64_t> unfinished;
        std::vector<std::pair<std::uint64_t, std::function<void()>>> after;
        int calling = 0;
        bool stopping = false;
        int images_at_once = 1;
        std::map<std::pair<JobPlace, int>, std::unique_ptr<tbb::task_arena>> arenas;
        std::unique_ptr<tbb::global_control> workers;
        bool idle() const { return unfinished.empty() && calling == 0; }
    };

    static void ended(State &state, std::uint64_t job) {
        std::vector<std::function<void()>> due;
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            state.unfinished.erase(job);
            const auto oldest =
                state.unfinished.empty() ? state.launched + 1 : *state.unfinished.begin();
            for (auto waiting = state.after.begin(); waiting != state.after.end();)
                if (waiting->first < oldest) {
                    due.push_back(std::move(waiting->second));
                    waiting = state.after.erase(waiting);
                } else
                    ++waiting;
            if (!due.empty())
                ++state.calling;
            state.finished.notify_all();
        }
        if (due.empty())
            return;
        for (auto &call : due)
            call();
        std::lock_guard<std::mutex> lock(state.mutex);
        --state.calling;
        state.finished.notify_all();
    }

    static void reap(State &state) {
        for (;;) {
            std::thread worker;
            {
                std::unique_lock<std::mutex> lock(state.mutex);
                state.ready.wait(lock, [&] { return state.stopping || !state.queued.empty(); });
                if (state.queued.empty())
                    break;
                worker = std::move(state.queued.front());
                state.queued.pop_front();
            }
            worker.join();
        }
    }

    void registerChannel(const std::shared_ptr<WorkerChannel> &channel) {
        if (state_->stopping)
            throw std::logic_error("the background job registry is shutting down");
        auto &channels = state_->channels;
        channels.erase(std::remove_if(channels.begin(), channels.end(),
                                      [](const auto &entry) { return entry.expired(); }),
                       channels.end());
        const bool registered =
            std::any_of(channels.begin(), channels.end(), [&](const auto &entry) {
                return !entry.owner_before(channel) && !channel.owner_before(entry);
            });
        if (!registered)
            channels.push_back(channel);
    }

    std::shared_ptr<State> state_;
    std::thread reaper_;
};
} // namespace dewarper::gui
