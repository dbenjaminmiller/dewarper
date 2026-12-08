#pragma once

#include "background_job.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <variant>

namespace dewarper::gui {
struct ExportBatch;
struct SettingsCopy;
using TaskBatch =
    std::variant<std::monostate, std::shared_ptr<ExportBatch>, std::shared_ptr<SettingsCopy>>;
enum class TaskKind {
    Inspect,
    SourcePreview,
    Correction,
    Preview,
    Export,
    ApplySettings,
};
enum class TaskState { Queued, Running, Cancelled, Failed };

struct Task {
    std::uint64_t id = 0;
    TaskKind kind = TaskKind::Correction;
    std::filesystem::path source;
    std::size_t frame = 0, page = 0;
    int priority = 0;
    bool requested = false;
    TaskState state = TaskState::Queued;
    std::string error;
    std::shared_ptr<WorkerChannel> channel;
    bool foreground = false;
    bool requeue = false;
    TaskBatch batch;
    bool after_corrections = false;
    std::set<std::pair<std::filesystem::path, std::size_t>> images;
    std::uint64_t correction = 0;

    bool active() const { return state == TaskState::Queued || state == TaskState::Running; }
    bool listed() const { return kind != TaskKind::ApplySettings; }
};

class TaskQueue {
  public:
    std::uint64_t add(Task task) {
        const auto key = workKey(task);
        if (const auto known = work_.find(key); known != work_.end()) {
            auto &existing = *find(known->second);
            if (task.priority > existing.priority)
                priority_order_.clear();
            existing.priority = std::max(existing.priority, task.priority);
            existing.requested = existing.requested || task.requested;
            if (!existing.active()) {
                existing.state = TaskState::Queued;
                existing.error.clear();
            } else if (existing.state == TaskState::Running && existing.channel &&
                       existing.channel->isCancelled()) {
                existing.requeue = true;
            }
            return existing.id;
        }
        task.id = next_id_++;
        task.state = TaskState::Queued;
        task.channel.reset();
        task.foreground = false;
        work_.emplace(key, task.id);
        tasks_.push_back(std::move(task));
        priority_order_.clear();
        return tasks_.back().id;
    }
    Task *find(std::uint64_t id) {
        const auto index = position(id);
        return index < tasks_.size() ? &tasks_[index] : nullptr;
    }
    const Task *find(std::uint64_t id) const {
        const auto index = position(id);
        return index < tasks_.size() ? &tasks_[index] : nullptr;
    }
    const Task *findWork(TaskKind kind, const std::filesystem::path &source, std::size_t frame,
                         std::size_t page = 0) const {
        const auto found = work_.find(WorkKey{kind, source.native(), frame, page, 0});
        return found == work_.end() ? nullptr : find(found->second);
    }
    const std::vector<Task> &tasks() const { return tasks_; }

    bool awaitsCorrections(const Task &task) const {
        return awaitsCorrections(task, correctionIndex());
    }
    std::vector<std::uint64_t> displayOrder() const {
        std::vector<std::uint64_t> order;
        order.reserve(tasks_.size());
        for (const auto &task : tasks_)
            if (task.state == TaskState::Running && task.listed())
                order.push_back(task.id);
        for (auto id : priorityOrder())
            if (const auto *task = find(id); task->state == TaskState::Queued && task->listed())
                order.push_back(id);
        for (const auto &task : tasks_)
            if (!task.active() && task.listed())
                order.push_back(task.id);
        return order;
    }

    std::vector<std::uint64_t> runnable(int limit, bool settling = false, bool yielding = false,
                                        std::optional<std::uint64_t> foreground = std::nullopt,
                                        const std::function<bool(const Task &)> &held = {}) const {
        std::vector<std::uint64_t> start;
        int running = 0, previews = 0;
        std::vector<SourceKey> copying;
        const auto changing = correctionIndex();
        for (const auto &task : tasks_) {
            if (task.state == TaskState::Running) {
                if (!task.foreground && (!foreground || task.id != *foreground))
                    ++(isPreview(task.kind) ? previews : running);
                if (task.kind == TaskKind::ApplySettings)
                    copying.emplace_back(task.source, task.frame);
            }
        }
        for (auto id : priorityOrder()) {
            const auto *task = find(id);
            if (task->state != TaskState::Queued)
                continue;
            const bool in_foreground = foreground && task->id == *foreground;
            auto &slots = isPreview(task->kind) ? previews : running;
            if (slots >= limit && !in_foreground)
                continue;
            if (!task->requested && (yielding || (paused_ && !in_foreground)))
                continue;
            if (task->after_corrections && (settling || awaitsCorrections(*task, changing)))
                continue;
            if (task->kind == TaskKind::Correction && !task->requested) {
                const auto *preview = findWork(TaskKind::SourcePreview, task->source, task->frame);
                if (preview && preview->active() && preview->priority > task->priority)
                    continue;
            }
            if (task->kind == TaskKind::ApplySettings) {
                if (settling || (held && held(*task)))
                    continue;
                const SourceKey image{task->source, task->frame};
                if (std::find(copying.begin(), copying.end(), image) != copying.end())
                    continue;
                copying.push_back(image);
            }
            start.push_back(task->id);
            if (!in_foreground)
                ++slots;
        }
        return start;
    }
    void started(std::uint64_t id, std::shared_ptr<WorkerChannel> channel,
                 bool foreground = false) {
        if (auto *task = find(id)) {
            task->state = TaskState::Running;
            task->channel = std::move(channel);
            task->foreground = foreground;
            task->requeue = false;
        }
    }
    void completed(std::uint64_t id) {
        if (const auto *task = find(id); task && task->listed())
            ++completed_;
        erase(id);
        resetProgressWhenIdle();
    }
    void stopped(std::uint64_t id) {
        if (auto *task = find(id)) {
            task->state = task->requeue ? TaskState::Queued : TaskState::Cancelled;
            task->requeue = false;
            task->channel.reset();
            task->foreground = false;
        }
        resetProgressWhenIdle();
    }
    void failed(std::uint64_t id, std::string error) {
        if (auto *task = find(id)) {
            task->state = TaskState::Failed;
            task->error = std::move(error);
            task->channel.reset();
            task->foreground = false;
        }
        resetProgressWhenIdle();
    }

    void cancel(std::uint64_t id) {
        auto *task = find(id);
        if (!task)
            return;
        if (task->state == TaskState::Queued)
            task->state = TaskState::Cancelled;
        else if (task->state == TaskState::Running && task->channel) {
            task->requeue = false;
            task->channel->cancel();
        }
        resetProgressWhenIdle();
    }
    void resume(std::uint64_t id) {
        auto *task = find(id);
        if (task && !task->active()) {
            task->state = TaskState::Queued;
            task->error.clear();
        }
    }
    void setPriority(std::uint64_t id, int priority) {
        if (auto *task = find(id); task && task->priority != priority) {
            task->priority = priority;
            priority_order_.clear();
        }
    }
    void yieldPreviewsTo(const std::filesystem::path &source, std::size_t frame, std::size_t page) {
        for (auto &task : tasks_) {
            const bool selected = task.source == source && task.frame == frame &&
                                  (task.kind == TaskKind::SourcePreview || task.page == page);
            const bool foreground_source =
                selected && task.kind == TaskKind::SourcePreview && task.foreground;
            if (isPreview(task.kind) && !foreground_source && !task.requested)
                requeueRunning(task);
        }
    }
    void setPaused(bool paused) {
        paused_ = paused;
        if (!paused)
            return;
        for (auto &task : tasks_)
            if (!task.requested && !task.foreground)
                requeueRunning(task);
    }
    bool paused() const { return paused_; }
    template <class Predicate> void removeIf(Predicate remove) {
        for (auto &task : tasks_)
            if (remove(task)) {
                if (task.channel)
                    task.channel->disconnect();
                work_.erase(workKey(task));
            }
        const auto size = tasks_.size();
        tasks_.erase(std::remove_if(tasks_.begin(), tasks_.end(), remove), tasks_.end());
        if (size != tasks_.size())
            priority_order_.clear();
        resetProgressWhenIdle();
    }
    void clear() {
        removeIf([](const Task &) { return true; });
    }

    bool active() const {
        return std::any_of(tasks_.begin(), tasks_.end(),
                           [](const Task &task) { return task.active(); });
    }
    std::size_t listedRemaining() const {
        return static_cast<std::size_t>(
            std::count_if(tasks_.begin(), tasks_.end(),
                          [](const Task &task) { return task.listed() && task.active(); }));
    }
    std::size_t completedCount() const { return completed_; }
    std::size_t progressTotal() const { return completed_ + listedRemaining(); }

  private:
    using SourceKey = std::pair<std::filesystem::path, std::size_t>;
    using WorkKey = std::tuple<TaskKind, std::filesystem::path::string_type, std::size_t,
                               std::size_t, std::uintptr_t>;
    static WorkKey workKey(const Task &task) {
        return {task.kind, task.source.native(), task.frame, task.page,
                std::visit(
                    [](const auto &batch) -> std::uintptr_t {
                        using T = std::decay_t<decltype(batch)>;
                        if constexpr (std::is_same_v<T, std::monostate>)
                            return 0;
                        else
                            return reinterpret_cast<std::uintptr_t>(batch.get());
                    },
                    task.batch)};
    }
    std::size_t position(std::uint64_t id) const {
        const auto found =
            std::lower_bound(tasks_.begin(), tasks_.end(), id,
                             [](const Task &task, std::uint64_t id) { return task.id < id; });
        return found != tasks_.end() && found->id == id
                   ? static_cast<std::size_t>(found - tasks_.begin())
                   : tasks_.size();
    }

    static bool isPreview(TaskKind kind) {
        return kind == TaskKind::SourcePreview || kind == TaskKind::Preview;
    }
    static void requeueRunning(Task &task) {
        if (task.state == TaskState::Running && task.channel && !task.channel->isCancelled()) {
            task.requeue = true;
            task.channel->cancel();
        }
    }
    static bool changesImage(TaskKind kind) {
        return kind == TaskKind::Inspect || kind == TaskKind::Correction ||
               kind == TaskKind::ApplySettings;
    }
    void erase(std::uint64_t id) {
        const auto index = position(id);
        if (index == tasks_.size())
            return;
        priority_order_.clear();
        work_.erase(workKey(tasks_[index]));
        tasks_.erase(tasks_.begin() + static_cast<std::ptrdiff_t>(index));
    }
    void resetProgressWhenIdle() {
        if (!listedRemaining())
            completed_ = 0;
    }

    struct CorrectionIndex {
        std::set<SourceKey> images;
        std::set<std::filesystem::path> inspections;
    };
    CorrectionIndex correctionIndex() const {
        CorrectionIndex index;
        for (const auto &task : tasks_) {
            if (!task.active())
                continue;
            if (task.kind == TaskKind::Inspect)
                index.inspections.insert(task.source);
            else if (changesImage(task.kind))
                index.images.emplace(task.source, task.frame);
        }
        return index;
    }
    static bool awaitsCorrections(const Task &task, const CorrectionIndex &index) {
        const auto changes = [&](const SourceKey &key) {
            return index.inspections.count(key.first) || index.images.count(key);
        };
        if (!task.images.empty())
            return std::any_of(task.images.begin(), task.images.end(), changes);
        return task.source.empty() ? (!index.images.empty() || !index.inspections.empty())
                                   : changes({task.source, task.frame});
    }
    const std::vector<std::uint64_t> &priorityOrder() const {
        if (priority_order_.size() == tasks_.size())
            return priority_order_;
        priority_order_.clear();
        std::vector<const Task *> order;
        order.reserve(tasks_.size());
        for (const auto &task : tasks_)
            order.push_back(&task);
        std::stable_sort(order.begin(), order.end(),
                         [](const Task *a, const Task *b) { return a->priority > b->priority; });
        for (const auto *task : order)
            priority_order_.push_back(task->id);
        return priority_order_;
    }
    mutable std::vector<std::uint64_t> priority_order_;
    std::vector<Task> tasks_;
    std::map<WorkKey, std::uint64_t> work_;
    std::uint64_t next_id_ = 1;
    bool paused_ = false;
    std::size_t completed_ = 0;
};
} // namespace dewarper::gui
