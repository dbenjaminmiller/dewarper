#include "parallel.hpp"
#define TBB_PREVIEW_WAITING_FOR_WORKERS 1
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/info.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/parallel_pipeline.h>
#include <oneapi/tbb/partitioner.h>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_group.h>
#include <opencv2/core/parallel/parallel_backend.hpp>
#include <memory>
#include <optional>

namespace dewarper {
namespace {
constexpr int kReservedSlots = 64;
struct PriorityArenas {
    const int workers = tbb::info::default_concurrency();
    tbb::task_arena display{workers + kReservedSlots, kReservedSlots,
                            tbb::task_arena::priority::high};
    tbb::task_arena background{workers + kReservedSlots, kReservedSlots,
                               tbb::task_arena::priority::low};
};
PriorityArenas &priorityArenas() {
    static auto *const value = new PriorityArenas;
    return *value;
}
thread_local tbb::task_arena *loop_arena = nullptr;

void runRanges(int count, bool single, const std::function<void(int, int)> &body) {
    const auto run = [&](const tbb::blocked_range<int> &range) {
        body(range.begin(), range.end());
    };
    detail::runIsolated([&] {
        if (single)
            tbb::parallel_for(tbb::blocked_range<int>(0, count, 1), run, tbb::simple_partitioner());
        else
            tbb::parallel_for(tbb::blocked_range<int>(0, count), run);
    });
}

class OpenCvLoops final : public cv::parallel::ParallelForAPI {
  public:
    void parallel_for(int tasks, FN_parallel_for_body_cb_t body, void *data) override {
        if (tasks > 0)
            runRanges(tasks, false, [&](int begin, int end) { body(begin, end, data); });
    }
    int getThreadNum() const override {
        return std::max(0, tbb::this_task_arena::current_thread_index());
    }
    int getNumThreads() const override {
        const int threads = threads_.load();
        return threads > 0 ? threads : tbb::info::default_concurrency();
    }
    int setNumThreads(int threads) override { return threads_.exchange(threads); }
    const char *getName() const override { return "dewarper"; }

  private:
    std::atomic<int> threads_{0};
};

std::optional<tbb::task_scheduler_handle> &scheduler() {
    static auto *const value = new std::optional<tbb::task_scheduler_handle>;
    return *value;
}
} // namespace

WorkPriorityScope::WorkPriorityScope(WorkPriority priority) : previous_(loop_arena) {
    auto &arenas = priorityArenas();
    loop_arena = priority == WorkPriority::Display ? &arenas.display : &arenas.background;
}
WorkPriorityScope::~WorkPriorityScope() { loop_arena = static_cast<tbb::task_arena *>(previous_); }

SchedulerScope::SchedulerScope() {
#if TBB_INTERFACE_VERSION >= 12060
    scheduler().emplace(tbb::attach{});
#else
    scheduler().emplace(tbb::task_scheduler_handle::get());
#endif
    cv::parallel::setParallelForBackend(std::make_shared<OpenCvLoops>(), false);
}
SchedulerScope::~SchedulerScope() {
    priorityArenas().display.terminate();
    priorityArenas().background.terminate();
    if (scheduler())
        tbb::finalize(*scheduler(), std::nothrow);
    scheduler().reset();
}

void forEachConcurrently(std::size_t count, int limit,
                         const std::function<void(std::size_t)> &task) {
    if (count == 0)
        return;
    const auto tokens = static_cast<int>(
        std::min<std::size_t>(count, static_cast<std::size_t>(std::max(1, limit))));
    const tbb::global_control workers(tbb::global_control::max_allowed_parallelism,
                                      std::max(tbb::info::default_concurrency(), tokens + 1));
    tbb::task_arena arena(tokens + 1, 1, tbb::task_arena::priority::normal);
    std::vector<std::exception_ptr> failures(count);
    std::atomic<bool> stop{false};
    std::size_t next = 0;
    const auto indices = [&](tbb::flow_control &control) -> std::size_t {
        if (next == count || stop.load()) {
            control.stop();
            return 0;
        }
        return next++;
    };
    const auto run = [&](std::size_t i) {
        const WorkPriorityScope priority(WorkPriority::Background);
        try {
            task(i);
        } catch (...) {
            failures[i] = std::current_exception();
            stop.store(true);
        }
    };
    arena.execute([&] {
        tbb::parallel_pipeline(
            static_cast<std::size_t>(tokens),
            tbb::make_filter<void, std::size_t>(tbb::filter_mode::serial_in_order, indices) &
                tbb::make_filter<std::size_t, void>(tbb::filter_mode::parallel, run));
    });
    for (const auto &failure : failures)
        if (failure)
            std::rethrow_exception(failure);
}

namespace detail {
void runOnWorkers(int count, const std::function<void(int)> &task) {
    if (count <= 0)
        return;
    if (count == 1) {
        task(0);
        return;
    }
    runRanges(count, true, [&](int begin, int end) {
        for (int i = begin; i < end; ++i)
            task(i);
    });
}

int workerCount() { return tbb::info::default_concurrency(); }

struct TasksBeside::Group {
    tbb::task_group tasks;
};
TasksBeside::TasksBeside() : group_(std::make_unique<Group>()) {}
TasksBeside::~TasksBeside() { wait(); }
void TasksBeside::run(std::function<void()> task) { group_->tasks.run(std::move(task)); }
void TasksBeside::wait() { group_->tasks.wait(); }

void runIsolated(const std::function<void()> &work) {
    if (loop_arena)
        loop_arena->execute([&] { tbb::this_task_arena::isolate(work); });
    else
        tbb::this_task_arena::isolate(work);
}
} // namespace detail
} // namespace dewarper
