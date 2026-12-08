#pragma once
#include "dewarper/concurrency.hpp"
#include <algorithm>
#include <atomic>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace dewarper::detail {
void runOnWorkers(int count, const std::function<void(int)> &task);
int workerCount();
void runIsolated(const std::function<void()> &work);

template <class Body> void parallelChunks(int count, int min_chunk, const Body &body) {
    if (count <= 0)
        return;
    const int chunks = std::min(count / std::max(1, min_chunk), 4 * workerCount());
    if (chunks < 2) {
        body(0, count);
        return;
    }
    std::exception_ptr failure;
    std::once_flag record;
    std::atomic<bool> failed{false};
    runOnWorkers(chunks, [&](int chunk) {
        if (failed.load(std::memory_order_relaxed))
            return;
        const int begin = static_cast<int>(static_cast<long long>(count) * chunk / chunks),
                  end = static_cast<int>(static_cast<long long>(count) * (chunk + 1) / chunks);
        try {
            body(begin, end);
        } catch (...) {
            std::call_once(record, [&] { failure = std::current_exception(); });
            failed = true;
        }
    });
    if (failure)
        std::rethrow_exception(failure);
}

class TasksBeside {
  public:
    TasksBeside();
    ~TasksBeside();
    TasksBeside(const TasksBeside &) = delete;
    TasksBeside &operator=(const TasksBeside &) = delete;
    void run(std::function<void()> task);
    void wait();

  private:
    struct Group;
    std::unique_ptr<Group> group_;
};

template <class Task> void parallelTasks(int count, const Task &task) {
    if (count <= 1) {
        if (count == 1)
            task(0);
        return;
    }
    std::vector<std::exception_ptr> failures(count);
    runOnWorkers(count, [&](int i) {
        try {
            task(i);
        } catch (...) {
            failures[i] = std::current_exception();
        }
    });
    for (const auto &failure : failures)
        if (failure)
            std::rethrow_exception(failure);
}
} // namespace dewarper::detail
