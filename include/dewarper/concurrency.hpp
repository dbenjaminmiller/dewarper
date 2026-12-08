#pragma once

#include <cstddef>
#include <functional>

namespace dewarper {
class SchedulerScope {
  public:
    SchedulerScope();
    ~SchedulerScope();
    SchedulerScope(const SchedulerScope &) = delete;
    SchedulerScope &operator=(const SchedulerScope &) = delete;
};

enum class WorkPriority { Background, Display };
class WorkPriorityScope {
  public:
    explicit WorkPriorityScope(WorkPriority priority);
    ~WorkPriorityScope();
    WorkPriorityScope(const WorkPriorityScope &) = delete;
    WorkPriorityScope &operator=(const WorkPriorityScope &) = delete;

  private:
    void *previous_;
};

void forEachConcurrently(std::size_t count, int limit,
                         const std::function<void(std::size_t)> &task);
} // namespace dewarper
