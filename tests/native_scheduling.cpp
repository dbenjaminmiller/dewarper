#include "../src/gui/background_job.hpp"
#include "../src/parallel.hpp"
#include "dewarper/concurrency.hpp"
#include <oneapi/tbb/info.h>
#include <wx/init.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

using namespace std::chrono_literals;
using dewarper::gui::BackgroundJobs;
using dewarper::gui::JobPlace;
using dewarper::gui::WorkerChannel;

namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}

class Events {
  public:
    template <class Condition> bool waitFor(Condition condition, std::chrono::seconds limit) {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, limit, condition);
    }
    void notify() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
        }
        changed_.notify_all();
    }

  private:
    std::mutex mutex_;
    std::condition_variable changed_;
};

double work(int seed) {
    double value = seed;
    for (int i = 0; i < 20000; ++i)
        value = value * 0.999 + 1.;
    return value;
}

std::shared_ptr<WorkerChannel> channel() { return std::make_shared<WorkerChannel>(nullptr); }

void queueAheadOfLoops() {
    const int images = tbb::info::default_concurrency() / 2 + 1;
    BackgroundJobs jobs;
    jobs.setImagesAtOnce(images);
    std::atomic<bool> stop_loops{false}, loop_ended{false}, started_in_loop{false};
    std::atomic<bool> release{false}, displayed{false};
    std::atomic<long> loop_items{0};
    std::atomic<int> started{0};
    Events events;
    jobs.launch(channel(), [&] {
        const dewarper::WorkPriorityScope priority(dewarper::WorkPriority::Background);
        dewarper::detail::runOnWorkers(1 << 26, [&](int item) {
            if (stop_loops)
                return;
            (void)work(item);
            if (++loop_items % 64 == 0)
                events.notify();
        });
        loop_ended = true;
        events.notify();
    });
    const bool loop_ran = events.waitFor([&] { return loop_items > 1000; }, 120s);
    for (int i = 0; i < 2 * images; ++i)
        jobs.launch(
            channel(),
            [&] {
                if (++started == 2 * images)
                    started_in_loop = !loop_ended;
                events.notify();
                events.waitFor([&] { return release.load(); }, 600s);
            },
            i < images ? JobPlace::Images : JobPlace::Pictures);
    const bool all_started = events.waitFor([&] { return started == 2 * images; }, 300s);
    jobs.launch(channel(), [&] {
        const dewarper::WorkPriorityScope priority(dewarper::WorkPriority::Display);
        std::vector<double> rows(256);
        dewarper::detail::parallelChunks(256, 1, [&](int begin, int end) {
            for (int row = begin; row < end; ++row)
                rows[row] = work(row);
        });
        displayed = true;
        events.notify();
    });
    const bool display_ended = events.waitFor([&] { return displayed.load(); }, 300s);
    release = true;
    stop_loops = true;
    events.notify();
    require(jobs.waitUntilIdle(300s), "the queue's work did not end once released");
    require(loop_ran, "the loop did not run");
    require(all_started, "the queue's images and pictures did not all start");
    require(started_in_loop, "the queue's images and pictures waited for the loop to end");
    require(display_ended, "the page on display waited behind the queue's images and pictures");
}

void displayAheadOfQueue() {
    const int workers = tbb::info::default_concurrency();
    if (workers < 3)
        return;
    BackgroundJobs jobs;
    jobs.setImagesAtOnce(1);
    std::atomic<bool> release{false};
    std::atomic<int> background_items{0};
    Events events;
    jobs.launch(
        channel(),
        [&] {
            const dewarper::WorkPriorityScope priority(dewarper::WorkPriority::Background);
            while (!release)
                dewarper::detail::parallelChunks(256, 1, [&](int begin, int end) {
                    for (int item = begin; item < end; ++item)
                        (void)work(item);
                    ++background_items;
                    events.notify();
                });
        },
        JobPlace::Images);
    const bool queue_ran = events.waitFor([&] { return background_items > 1000; }, 120s);
    std::atomic<bool> helped{false}, displayed{false};
    std::thread::id display_thread;
    jobs.launch(channel(), [&] {
        const dewarper::WorkPriorityScope priority(dewarper::WorkPriority::Display);
        display_thread = std::this_thread::get_id();
        dewarper::detail::parallelChunks(64, 1, [&](int begin, int end) {
            if (std::this_thread::get_id() != display_thread) {
                helped = true;
                events.notify();
            } else {
                events.waitFor([&] { return helped.load(); }, 120s);
            }
            for (int item = begin; item < end; ++item)
                (void)work(item);
        });
        displayed = true;
        events.notify();
    });
    const bool ended = events.waitFor([&] { return displayed.load(); }, 600s);
    release = true;
    require(jobs.waitUntilIdle(300s), "the queue's image did not end once released");
    require(queue_ran, "the queue's loop did not run");
    require(ended, "the page on display's loop did not end");
    require(helped, "no oneTBB worker came to the page on display while the queue's loop ran");
}

void queueCounts() {
    if (tbb::info::default_concurrency() < 4)
        return;
    BackgroundJobs jobs;
    jobs.setImagesAtOnce(2);
    std::atomic<bool> release{false};
    std::atomic<int> running{0}, most{0}, ended{0};
    Events events;
    for (int i = 0; i < 6; ++i)
        jobs.launch(
            channel(),
            [&] {
                const int now = ++running;
                for (int seen = most.load(); now > seen && !most.compare_exchange_weak(seen, now);)
                    ;
                events.notify();
                events.waitFor([&] { return release.load(); }, 300s);
                --running;
                ++ended;
                events.notify();
            },
            JobPlace::Images);
    const bool two = events.waitFor([&] { return running == 2; }, 120s);
    std::atomic<bool> pictured{false};
    jobs.launch(
        channel(),
        [&] {
            pictured = true;
            events.notify();
        },
        JobPlace::Pictures);
    const bool picture_beside = events.waitFor([&] { return pictured.load(); }, 120s);
    const bool images_held = ended == 0;
    release = true;
    events.notify();
    require(jobs.waitUntilIdle(300s), "the queue's images did not end once released");
    require(two, "the queue never ran two images at once");
    require(most == 2, "the queue ran more images at once than its setting");
    require(ended == 6, "an image of the queue did not run");
    require(picture_beside && images_held, "a picture waited for the queue's images");
}
} // namespace

int main() {
    try {
        wxInitializer initialized;
        require(bool(initialized), "wx initialization failed");
        queueAheadOfLoops();
        displayAheadOfQueue();
        queueCounts();
        std::cout << "PASS: the queue's images and pictures start ahead of loops, beyond the "
                     "cores; the page on display ends while they hold their workers and gets "
                     "workers ahead of the loops; the queue runs its images at once with "
                     "pictures beside them\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "scheduling check: " << error.what() << '\n';
        return 1;
    }
}
