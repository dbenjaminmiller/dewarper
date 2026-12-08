#include "../src/gui/task_queue.hpp"
#include "../src/gui/project_tasks.hpp"
#include "../src/gui/settings_copy_targets.hpp"
#include <wx/init.h>
#include <iostream>

using namespace dewarper::gui;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
Task task(TaskKind kind, const char *source, int priority = 0) {
    Task task;
    task.kind = kind;
    task.source = source;
    task.priority = priority;
    return task;
}
Task waitingExport(const char *source) {
    auto waiting = task(TaskKind::Export, source, 10);
    waiting.after_corrections = true;
    return waiting;
}
bool contains(const std::vector<std::uint64_t> &ids, std::uint64_t id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

void settingsCopyTargets() {
    dewarper::BatchProject project;
    const auto add_image = [&](const char *source, std::size_t frame, std::size_t pages) {
        auto document = std::make_shared<dewarper::Document>();
        document->source_path = source;
        document->source_frame = frame;
        document->pages.resize(pages);
        project.images.emplace_back(std::move(document));
    };
    using Pages = std::vector<std::pair<std::size_t, std::size_t>>;
    using Sources = std::vector<dewarper::SourceKey>;
    add_image("source.tif", 0, 1);
    project.pending_images.push_back({"stack.tif", 0});
    const SettingsCopyTarget whole{{"stack.tif", 0}, 0, true, true};
    auto targets = resolveSettingsCopyTargets(project, {whole});
    require(targets.pages.empty() && targets.waiting == Sources{{"stack.tif", 0}},
            "an uninspected file was omitted from copy targets");

    project.pending_images.clear();
    add_image("stack.tif", 1, 2);
    add_image("stack.tif", 3, 1);
    add_image("other/stack.tif", 0, 1);
    project.pending_images.push_back({"stack.tif", 5, 4, true});
    project.pending_images.push_back({"stack.tif", 7, 4, true});
    project.pending_images.push_back({"unrelated.tif", 0});
    targets = resolveSettingsCopyTargets(project, {whole});
    require(targets.pages == Pages{{1, 0}, {1, 1}, {2, 0}} &&
                targets.waiting == Sources{{"stack.tif", 5}, {"stack.tif", 7}},
            "a whole-file choice lost frames after inspection or selected another path");

    targets = resolveSettingsCopyTargets(project, {{{"stack.tif", 1}, 1, false, false}});
    require(targets.pages == Pages{{1, 1}} && targets.waiting.empty(),
            "an inspected page choice spread to another page or frame");
    targets = resolveSettingsCopyTargets(project, {{{"stack.tif", 5}, 0, true, false}});
    require(targets.pages.empty() && targets.waiting == Sources{{"stack.tif", 5}},
            "an inspected waiting frame choice spread to another frame");
    targets = resolveSettingsCopyTargets(project, {{{"stack.tif", 1}, 0, true, false}});
    require(targets.pages == Pages{{1, 0}, {1, 1}} && targets.waiting.empty(),
            "a waiting frame corrected while choosing did not include both pages");
    targets = resolveSettingsCopyTargets(
        project, {whole, {{"stack.tif", 1}, 1}, {{"stack.tif", 5}, 0, true}, whole});
    require(targets.pages == Pages{{1, 0}, {1, 1}, {2, 0}} &&
                targets.waiting == Sources{{"stack.tif", 5}, {"stack.tif", 7}},
            "overlapping copy choices duplicated ready pages or waiting frames");

    project.active_image = 1;
    project.images[1].page = 1;
    targets = resolveSettingsCopyTargets(project, {whole});
    require(targets.pages == Pages{{1, 0}, {2, 0}},
            "a whole-file copy included its active source page or omitted its sibling");
    targets = resolveSettingsCopyTargets(
        project, {{{"stack.tif", 3}, 99}, {{"stack.tif", 1}, 1}, {{"removed.tif", 0}, 0}});
    require(targets.pages == Pages{{2, 0}} && targets.waiting.empty(),
            "copy targets did not clamp a changed page mode or exclude removed/current pages");

    targets = resolveSettingsCopyTargets(project, {whole}, dewarper::SourceKey{"stack.tif", 5});
    require(targets.pages == Pages{{1, 0}, {1, 1}, {2, 0}} &&
                targets.waiting == Sources{{"stack.tif", 7}},
            "a copy from a waiting image left out the current page or included its source");
    targets = resolveSettingsCopyTargets(project, {whole}, dewarper::SourceKey{"stack.tif", 1});
    require(targets.pages == Pages{{2, 0}} &&
                targets.waiting == Sources{{"stack.tif", 5}, {"stack.tif", 7}},
            "a copy from a waiting image corrected meanwhile included its pages");

    project.pending_images.push_back({"stack.tif", 3, 4, true});
    targets = resolveSettingsCopyTargets(project, {whole});
    require(targets.waiting == Sources{{"stack.tif", 5}, {"stack.tif", 7}},
            "a corrected frame was also counted as waiting");
    targets = resolveSettingsCopyTargets(dewarper::BatchProject{}, {whole});
    require(targets.pages.empty() && targets.waiting.empty(),
            "a removed file survived target resolution in an empty project");
}
} // namespace

int main() {
    try {
        wxInitializer initialized;
        require(bool(initialized), "wx initialization failed");
        wxEvtHandler receiver;
        settingsCopyTargets();
        TaskQueue queue;
        const auto p1 = queue.add(task(TaskKind::SourcePreview, "a"));
        const auto p2 = queue.add(task(TaskKind::SourcePreview, "b"));
        const auto c1 = queue.add(task(TaskKind::Correction, "a"));
        const auto c2 = queue.add(task(TaskKind::Correction, "b"));
        const auto c3 = queue.add(task(TaskKind::Correction, "c"));
        require(queue.add(task(TaskKind::Correction, "b", 5)) == c2 &&
                    queue.find(c2)->priority == 5,
                "a duplicate request did not merge into the queued task");
        const auto first = queue.runnable(4);
        require(first == std::vector<std::uint64_t>({c2, p1, p2, c1, c3}),
                "previews did not have slots of their own beside the corrections");
        for (const auto id : first)
            queue.started(id, std::make_shared<WorkerChannel>(&receiver));
        require(queue.runnable(4).empty(), "more tasks started than slots");
        queue.completed(p1);
        require(!queue.findWork(TaskKind::SourcePreview, "a", 0) &&
                    queue.findWork(TaskKind::SourcePreview, "b", 0) == queue.find(p2),
                "a finished task's work was still found, or another's was not");
        require(queue.completedCount() == 1 && queue.progressTotal() == 5, "wrong progress");

        queue.setPaused(true);
        require(queue.find(c1)->channel->isCancelled() && queue.runnable(4).empty(),
                "pausing did not stop the queue");
        for (const auto id : {c1, c2, c3, p2})
            queue.stopped(id);
        require(queue.find(c1)->state == TaskState::Queued, "a paused task was not requeued");
        auto asked = task(TaskKind::Export, "d", 100);
        asked.requested = true;
        const auto requested = queue.add(asked);
        require(queue.runnable(4) == std::vector<std::uint64_t>({requested}),
                "a paused queue held back work the user asked for");
        queue.started(requested, std::make_shared<WorkerChannel>(&receiver));
        queue.setPaused(true);
        require(!queue.find(requested)->channel->isCancelled(),
                "pausing stopped work the user asked for");
        queue.completed(requested);
        queue.setPaused(false);
        require(queue.runnable(4).size() == 4, "resuming did not restart the queue");

        for (const bool cancel_before_pause : {false, true}) {
            TaskQueue cancelled;
            const auto id = cancelled.add(task(TaskKind::Correction, "cancelled"));
            cancelled.started(id, std::make_shared<WorkerChannel>(&receiver));
            if (cancel_before_pause)
                cancelled.cancel(id);
            cancelled.setPaused(true);
            if (!cancel_before_pause)
                cancelled.cancel(id);
            cancelled.setPaused(true);
            cancelled.stopped(id);
            cancelled.setPaused(false);
            require(cancelled.find(id)->state == TaskState::Cancelled &&
                        cancelled.runnable(1).empty(),
                    "pausing revived an explicitly cancelled running task");
            cancelled.resume(id);
            require(cancelled.runnable(1) == std::vector<std::uint64_t>{id},
                    "an explicitly cancelled task could not be manually resumed");
        }

        TaskQueue replacements;
        auto requested_correction = task(TaskKind::Correction, "replacement", 100);
        requested_correction.requested = true;
        const auto old_id = replacements.add(requested_correction);
        const auto old_channel = std::make_shared<WorkerChannel>(&receiver);
        replacements.started(old_id, old_channel);
        replacements.setPaused(true);
        auto replacement = *replacements.find(old_id);
        replacements.removeIf([old_id](const Task &item) { return item.id == old_id; });
        const auto new_id = replacements.add(std::move(replacement));
        require(new_id != old_id && old_channel->isCancelled() &&
                    !old_channel->post(std::make_unique<wxThreadEvent>()),
                "replacing a correction still accepted its old worker's results");
        require(replacements.find(new_id)->priority == 100 &&
                    replacements.find(new_id)->requested &&
                    replacements.runnable(1) == std::vector<std::uint64_t>{new_id},
                "replacing a requested correction lost its priority or paused it");

        queue.cancel(p2);
        require(queue.find(p2)->state == TaskState::Cancelled, "a queued task was not cancelled");
        queue.started(c3, std::make_shared<WorkerChannel>(&receiver));
        queue.cancel(c3);
        require(queue.find(c3)->channel->isCancelled(), "a running task was not asked to stop");
        queue.stopped(c3);
        require(queue.find(c3)->state == TaskState::Cancelled, "a stopped task was requeued");
        queue.failed(c1, "no staves");
        require(queue.find(c1)->state == TaskState::Failed && queue.find(c1)->error == "no staves",
                "a failure was not recorded");
        queue.resume(c1);
        queue.resume(p2);
        require(queue.find(c1)->state == TaskState::Queued &&
                    queue.find(p2)->state == TaskState::Queued,
                "resumed tasks were not queued");
        require(queue.add(task(TaskKind::Correction, "c")) == c3 &&
                    queue.find(c3)->state == TaskState::Queued,
                "requeueing cancelled work created a second task");

        TaskQueue stopping;
        const auto stopping_id = stopping.add(task(TaskKind::Correction, "stopping"));
        stopping.started(stopping_id, std::make_shared<WorkerChannel>(&receiver));
        stopping.cancel(stopping_id);
        auto again = task(TaskKind::Correction, "stopping", 100);
        again.requested = true;
        require(stopping.add(again) == stopping_id, "a request for stopping work made a new task");
        stopping.stopped(stopping_id);
        require(stopping.find(stopping_id)->state == TaskState::Queued &&
                    stopping.runnable(1) == std::vector<std::uint64_t>{stopping_id},
                "a request made while its task was stopping was lost");
        stopping.started(stopping_id, std::make_shared<WorkerChannel>(&receiver));
        stopping.add(task(TaskKind::Correction, "stopping"));
        stopping.cancel(stopping_id);
        stopping.stopped(stopping_id);
        require(stopping.find(stopping_id)->state == TaskState::Cancelled,
                "a request merged into running work revived it after a later Cancel");

        queue.started(c2, std::make_shared<WorkerChannel>(&receiver));
        const auto channel = queue.find(c2)->channel;
        queue.removeIf([](const Task &task) { return task.source == "b"; });
        require(!queue.find(c2) && !queue.find(p2) && channel->isCancelled(),
                "removing an image's tasks left work behind");
        require(!queue.findWork(TaskKind::Correction, "b", 0) &&
                    queue.findWork(TaskKind::Correction, "c", 0) == queue.find(c3) &&
                    queue.add(task(TaskKind::Correction, "b")) > c3,
                "removed work was still found, or queued again as the old task");
        queue.clear();
        require(!queue.active() && queue.completedCount() == 0, "an idle queue kept progress");

        TaskQueue busy;
        busy.add(task(TaskKind::Correction, "x"));
        busy.add(task(TaskKind::Correction, "y"));
        const auto running = busy.runnable(2);
        for (const auto id : running)
            busy.started(id, std::make_shared<WorkerChannel>(&receiver));
        const auto e1 = busy.add(task(TaskKind::Export, "x", 100));
        const auto e2 = busy.add(task(TaskKind::Export, "y", 100));
        busy.add(task(TaskKind::Correction, "z"));
        require(busy.runnable(2).empty(), "urgent work exceeded the image limit");
        busy.completed(running.front());
        require(busy.runnable(2) == std::vector<std::uint64_t>({e1}),
                "urgent work did not take the freed slot first");
        busy.started(e1, std::make_shared<WorkerChannel>(&receiver));
        require(busy.runnable(2).empty(), "a second urgent task exceeded the image limit");
        busy.completed(running.back());
        require(busy.runnable(2) == std::vector<std::uint64_t>({e2}),
                "the next urgent task did not take the freed slot");

        TaskQueue thumbnails;
        const auto thumbnail_a = thumbnails.add(task(TaskKind::Preview, "a"));
        const auto thumbnail_b = thumbnails.add(task(TaskKind::Preview, "b"));
        const auto thumbnail_c = thumbnails.add(task(TaskKind::SourcePreview, "c"));
        const auto parallel_export = thumbnails.add(task(TaskKind::Export, "export"));
        require(thumbnails.runnable(2) ==
                    std::vector<std::uint64_t>({thumbnail_a, thumbnail_b, parallel_export}),
                "thumbnail work exceeded its slots or blocked independent exports");
        thumbnails.started(thumbnail_a, std::make_shared<WorkerChannel>(&receiver));
        thumbnails.started(thumbnail_b, std::make_shared<WorkerChannel>(&receiver));
        thumbnails.started(parallel_export, std::make_shared<WorkerChannel>(&receiver));
        require(thumbnails.runnable(2).empty(), "running thumbnails were not counted");
        thumbnails.completed(thumbnail_a);
        require(thumbnails.runnable(2) == std::vector<std::uint64_t>({thumbnail_c}),
                "a completed thumbnail did not release its slot");
        require(thumbnails.runnable(1).empty(), "lowering the limit started more work");

        TaskQueue kinds;
        kinds.add(task(TaskKind::Correction, "k1"));
        kinds.add(task(TaskKind::Correction, "k2"));
        const auto correcting = kinds.runnable(2);
        for (const auto id : correcting)
            kinds.started(id, std::make_shared<WorkerChannel>(&receiver));
        const auto waiting_correction = kinds.add(task(TaskKind::Correction, "k3"));
        const auto picture = kinds.add(task(TaskKind::Preview, "k4"));
        const auto source_picture = kinds.add(task(TaskKind::SourcePreview, "k5"));
        kinds.add(task(TaskKind::Preview, "k6"));
        require(correcting.size() == 2 &&
                    kinds.runnable(2) == std::vector<std::uint64_t>({picture, source_picture}),
                "previews waited for the corrections' slots, or exceeded their own");
        kinds.started(picture, std::make_shared<WorkerChannel>(&receiver));
        kinds.started(source_picture, std::make_shared<WorkerChannel>(&receiver));
        kinds.completed(correcting.front());
        require(kinds.runnable(2) == std::vector<std::uint64_t>({waiting_correction}),
                "a correction waited for the previews' slots");

        TaskQueue yielding;
        const auto shown = yielding.add(task(TaskKind::Preview, "s"));
        yielding.started(shown, std::make_shared<WorkerChannel>(&receiver));
        const auto thumbnail = yielding.add(task(TaskKind::Preview, "t"));
        const auto correction_u = yielding.add(task(TaskKind::Correction, "u"));
        auto export_asked = task(TaskKind::Export, "v", 10);
        export_asked.requested = true;
        const auto export_v = yielding.add(export_asked);
        require(yielding.runnable(4, false, true) == std::vector<std::uint64_t>({export_v}) &&
                    !yielding.find(shown)->channel->isCancelled(),
                "the queue did not yield to the page on display, or stopped running work");
        yielding.started(export_v, std::make_shared<WorkerChannel>(&receiver));
        require(yielding.runnable(4) == std::vector<std::uint64_t>({thumbnail, correction_u}),
                "the queue did not start again once the page was shown");
        require(yielding.find(thumbnail)->state == TaskState::Queued,
                "a thumbnail held back was lost");

        TaskQueue first_photograph;
        const auto initial_correction =
            first_photograph.add(task(TaskKind::Correction, "selected", 4));
        const auto photograph = first_photograph.add(task(TaskKind::SourcePreview, "selected", 5));
        require(first_photograph.runnable(1) == std::vector<std::uint64_t>({photograph}) &&
                    first_photograph.runnable(4) == std::vector<std::uint64_t>({photograph}),
                "selected source correction overtook or duplicated its first photograph decode");
        first_photograph.started(photograph, std::make_shared<WorkerChannel>(&receiver));
        require(first_photograph.runnable(4).empty(),
                "selected source correction started before its photograph was shown");
        first_photograph.completed(photograph);
        require(first_photograph.runnable(1) == std::vector<std::uint64_t>({initial_correction}),
                "selected source correction did not resume after its photograph");

        TaskQueue foreground_slot;
        const auto background_job = foreground_slot.add(task(TaskKind::Correction, "background"));
        foreground_slot.started(background_job, std::make_shared<WorkerChannel>(&receiver));
        const auto selected_job = foreground_slot.add(task(TaskKind::SourcePreview, "selected", 5));
        foreground_slot.add(task(TaskKind::Correction, "selected", 4));
        const auto other_background = foreground_slot.add(task(TaskKind::Correction, "other"));
        require(foreground_slot.runnable(1, false, false, selected_job) ==
                    std::vector<std::uint64_t>({selected_job}),
                "selected photograph waited behind the full background-job limit");
        foreground_slot.started(selected_job, std::make_shared<WorkerChannel>(&receiver), true);
        require(foreground_slot.runnable(1, false, false, selected_job).empty(),
                "a foreground job allowed too many background jobs");
        foreground_slot.setPaused(true);
        require(!foreground_slot.find(selected_job)->channel->isCancelled(),
                "pausing background work cancelled the current photograph");
        foreground_slot.setPaused(false);
        foreground_slot.completed(background_job);
        require(foreground_slot.runnable(1, false, false, selected_job) ==
                    std::vector<std::uint64_t>({other_background}),
                "foreground photograph consumed a freed background slot");

        TaskQueue navigation;
        const auto selected_preview = navigation.add(task(TaskKind::Preview, "selected"));
        auto sibling = task(TaskKind::Preview, "selected");
        sibling.page = 1;
        const auto sibling_preview = navigation.add(sibling);
        const auto selected_source = navigation.add(task(TaskKind::SourcePreview, "selected"));
        const auto other_preview = navigation.add(task(TaskKind::SourcePreview, "other"));
        auto requested_preview = task(TaskKind::Preview, "requested");
        requested_preview.requested = true;
        const auto explicit_preview = navigation.add(requested_preview);
        const auto correction_running = navigation.add(task(TaskKind::Correction, "correcting"));
        const auto cancelled_preview = navigation.add(task(TaskKind::Preview, "cancelled"));
        for (const auto &entry : navigation.tasks())
            navigation.started(entry.id, std::make_shared<WorkerChannel>(&receiver),
                               entry.id == selected_source);
        navigation.cancel(cancelled_preview);
        navigation.yieldPreviewsTo("selected", 0, 0);
        for (const auto id : {selected_preview, sibling_preview, other_preview}) {
            require(navigation.find(id)->channel->isCancelled() && navigation.find(id)->requeue,
                    "unrelated automatic thumbnail did not yield to the selected page");
            navigation.stopped(id);
            require(navigation.find(id)->state == TaskState::Queued,
                    "yielding lost a background thumbnail");
        }
        for (const auto id : {selected_source, explicit_preview, correction_running})
            require(!navigation.find(id)->channel->isCancelled(),
                    "navigation interrupted relevant or explicitly requested work");
        TaskQueue pending_navigation;
        const auto pending_source = pending_navigation.add(task(TaskKind::SourcePreview, "new"));
        pending_navigation.started(pending_source, std::make_shared<WorkerChannel>(&receiver));
        pending_navigation.yieldPreviewsTo("new", 0, 0);
        require(pending_navigation.find(pending_source)->channel->isCancelled() &&
                    pending_navigation.find(pending_source)->requeue,
                "selected background decode did not yield to a foreground source read");
        navigation.stopped(cancelled_preview);
        require(navigation.find(cancelled_preview)->state == TaskState::Cancelled,
                "navigation revived a thumbnail the user had cancelled");

        TaskQueue copies;
        const auto page_a = copies.add(task(TaskKind::ApplySettings, "p"));
        auto second_page = task(TaskKind::ApplySettings, "p");
        second_page.page = 1;
        const auto page_b = copies.add(second_page);
        const auto other_image = copies.add(task(TaskKind::ApplySettings, "q"));
        require(copies.runnable(8) == std::vector<std::uint64_t>({page_a, other_image}),
                "an image took two settings copies at once");
        copies.started(page_a, std::make_shared<WorkerChannel>(&receiver));
        require(copies.runnable(8) == std::vector<std::uint64_t>({other_image}),
                "a settings copy did not wait for its image's running one");
        copies.completed(page_a);
        require(copies.runnable(8) == std::vector<std::uint64_t>({page_b, other_image}),
                "an image's next settings copy did not start");
        require(copies.runnable(8, true).empty(),
                "a settings copy started while the project was settling");
        auto batched = task(TaskKind::ApplySettings, "q");
        batched.batch = std::make_shared<ExportBatch>();
        const auto batch_task = copies.add(batched);
        require(batch_task != other_image && copies.add(batched) == batch_task &&
                    copies.findWork(TaskKind::ApplySettings, "q", 0) == copies.find(other_image),
                "work in a batch was merged with other work");

        TaskQueue invisible;
        const auto listed_correction = invisible.add(task(TaskKind::Correction, "l"));
        auto page_correction = task(TaskKind::ApplySettings, "k");
        page_correction.requested = true;
        page_correction.correction = 7;
        const auto hidden = invisible.add(page_correction);
        require(invisible.displayOrder() == std::vector<std::uint64_t>({listed_correction}) &&
                    invisible.listedRemaining() == 1 && invisible.progressTotal() == 1 &&
                    invisible.active() && !invisible.find(hidden)->listed(),
                "a page's own correction was listed or counted in the Queue window");
        const auto held = [](const Task &work) { return work.source == "k"; };
        require(!contains(invisible.runnable(8, false, false, std::nullopt, held), hidden) &&
                    contains(invisible.runnable(8), hidden),
                "a page's correction did not wait while its image was held");
        invisible.started(hidden, std::make_shared<WorkerChannel>(&receiver));
        invisible.completed(hidden);
        require(invisible.completedCount() == 0 && invisible.progressTotal() == 1,
                "a page's own correction counted in the Queue's progress");
        const auto slot = invisible.add(task(TaskKind::Correction, "j"));
        invisible.started(slot, std::make_shared<WorkerChannel>(&receiver));
        invisible.started(listed_correction, std::make_shared<WorkerChannel>(&receiver));
        page_correction.source = "i";
        const auto displayed = invisible.add(page_correction);
        require(invisible.runnable(2).empty() && invisible.runnable(2, false, false, displayed) ==
                                                     std::vector<std::uint64_t>({displayed}),
                "the page on display's correction waited for a slot");

        TaskQueue exports;
        const auto correction = exports.add(task(TaskKind::Correction, "m"));
        const auto copy = exports.add(task(TaskKind::ApplySettings, "n"));
        const auto export_all = exports.add(waitingExport(""));
        const auto export_one = exports.add(waitingExport("o"));
        const auto export_n = exports.add(waitingExport("n"));
        const auto first_exports = exports.runnable(8);
        require(contains(first_exports, export_one) && !contains(first_exports, export_all) &&
                    !contains(first_exports, export_n),
                "an export did not wait for its images' corrections");
        require(exports.runnable(8, true) == std::vector<std::uint64_t>({correction}),
                "an export or a settings copy did not wait for work outside the queue");
        exports.completed(copy);
        const auto after_copying = exports.runnable(8);
        require(contains(after_copying, export_n) && !contains(after_copying, export_all),
                "an export waited for another image's work, or Export All did not wait");
        exports.cancel(correction);
        require(contains(exports.runnable(8), export_all),
                "Export All waited for a cancelled correction");

        TaskQueue selections;
        selections.add(task(TaskKind::Correction, "s"));
        auto second_frame = task(TaskKind::Correction, "t");
        second_frame.frame = 2;
        selections.add(second_frame);
        const auto inspection = selections.add(task(TaskKind::Inspect, "u"));
        const auto selected = [&](std::set<std::pair<std::filesystem::path, std::size_t>> images) {
            auto waiting = waitingExport("");
            waiting.images = std::move(images);
            waiting.batch = std::make_shared<ExportBatch>();
            return selections.add(waiting);
        };
        const auto other_frame = selected({{"v", 0}, {"t", 1}});
        const auto corrected_frame = selected({{"v", 0}, {"t", 2}});
        const auto inspected_file = selected({{"u", 3}, {"w", 0}});
        const auto ready = selections.runnable(8);
        require(contains(ready, other_frame) && !contains(ready, corrected_frame) &&
                    !contains(ready, inspected_file),
                "an export of selected images waited for other images, or not for its own");
        selections.completed(inspection);
        require(contains(selections.runnable(8), inspected_file),
                "an export of selected images waited for an inspection done");
        std::cout << "task queue check passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "task queue check: " << error.what() << '\n';
        return 1;
    }
}
