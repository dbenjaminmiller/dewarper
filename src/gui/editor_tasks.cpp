#include "editor_frame.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "check_tree.hpp"
#include "concurrent_images.hpp"
#include "default_settings.hpp"
#include "page_editing.hpp"
#include "preview_thumbnail.hpp"
#include "settings_copy.hpp"
#include "settings_copy_targets.hpp"
#include "settings_merge.hpp"
#include "dewarper/concurrency.hpp"
#include "dewarper/image_io.hpp"

#include <wx/wx.h>
#include <wx/checklst.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace dewarper::app {
namespace {
SettingsCopy::Started settingsCopyStart(const EditorState &state,
                                        const engine::ProjectImage &image) {
    SettingsCopy::Started started{image, {}};
    for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
        const auto known =
            state.drafts.find({sourceKey(*image.document), pageMode(*image.document), page});
        if (known != state.drafts.end())
            started.drafts.push_back(known->second);
        else {
            auto draft =
                engine::settingsDraftOf(image.analysisOptions(page), image.renderOptions(page));
            draft.pages = engine::pagesChoice(image.document->options);
            started.drafts.push_back(std::move(draft));
        }
    }
    return started;
}
struct SettingsCopied {
    std::uint64_t task = 0;
    SourceKey key;
    engine::ProjectImage started_image;
    std::map<EditorState::DraftKey, SettingsDraft> started_drafts;
    engine::ProjectImage image;
    std::vector<std::size_t> pages;
    std::map<std::size_t, copy_setting::Fields> copied;
    bool orientation_changed = false;
    bool whole_image = false;
};

void applyCopiedSettings(engine::ProjectImage &image, std::size_t target, const SettingsCopy &copy,
                         SettingsCopied &result, const engine::PipelineCallbacks &callbacks,
                         const std::vector<copy_setting::Fields> &allowed = {}) {
    using namespace copy_setting;
    const auto fields_for = [&](std::size_t page) {
        auto fields = copy.copied;
        if (!allowed.empty())
            for (std::size_t field = 0; field < fields.size(); ++field)
                fields[field] = fields[field] && allowed[std::min(page, allowed.size() - 1)][field];
        return fields;
    };
    if (copy.operation != SettingsCopy::Operation::CopySettings) {
        const auto page = std::min(target, image.document->pages.size() - 1);
        if (copy.operation == SettingsCopy::Operation::ResetControlPoints) {
            if (engine::automaticControlPoints(*image.document, page))
                return;
            engine::resetControlPoints(*image.document, page);
        } else {
            const auto options = image.analysisOptions(page);
            result.whole_image = engine::correctsWholeImage(image, page, options);
            const auto crop = image.document->pages[page].custom_crop;
            engine::reanalyzeProjectPage(image, page, options, callbacks);
            if (!result.whole_image)
                restoreCustomCrop(*image.document, page, crop);
        }
        result.pages = {std::min(page, image.document->pages.size() - 1)};
        return;
    }
    std::vector<std::size_t> pages;
    if (target == kWholeImage) {
        const auto chosen = copy.chosen.find(sourceKey(*image.document));
        const auto previous_count = image.document->pages.size();
        const bool entire_image =
            chosen == copy.chosen.end() || chosen->second.size() >= previous_count;
        const bool mode_unchanged =
            allowed.empty() || std::all_of(allowed.begin(), allowed.end(),
                                           [](const auto &fields) { return fields[PageMode]; });
        if (copy.copied[PageMode] && mode_unchanged && copy.delete_boundary)
            engine::deleteBoundary(image, callbacks);
        if (copy.copied[PageMode] && mode_unchanged &&
            !engine::samePagesChoice(image.document->options, copy.analysis)) {
            if (const auto &boundary = copy.analysis.boundary)
                engine::divideImage(image, *boundary, callbacks);
            else
                engine::switchImagePageMode(image, copy.analysis.page_count, callbacks);
        }
        const auto count = image.document->pages.size();
        std::set<std::size_t> resolved;
        if (entire_image)
            for (std::size_t page = 0; page < count; ++page)
                resolved.insert(page);
        else
            for (const auto page : chosen->second)
                resolved.insert(std::min(page, count - 1));
        pages.assign(resolved.begin(), resolved.end());
    } else
        pages.push_back(std::min(target, image.document->pages.size() - 1));
    for (const auto page : pages) {
        if (callbacks.cancelled && callbacks.cancelled())
            throw engine::OperationCancelled();
        const auto copied = fields_for(page);
        const auto previous = image.analysisOptions(page);
        auto options = previous;
        if (copied[CorrectionType])
            options.correction = copy.analysis.correction;
        if (copied[Music])
            options.music = copy.analysis.music;
        if (copied[Crinkles])
            options.crinkled = copy.analysis.crinkled;
        if (copied[AnalysisSize])
            options.analysis_size = copy.analysis.analysis_size;
        if (copied[Orientation])
            options.orientation = copy.analysis.orientation;
        const bool orientation_changed = options.orientation != previous.orientation;
        result.orientation_changed = result.orientation_changed || orientation_changed;
        if (options.music == previous.music && options.correction == previous.correction &&
            options.crinkled == previous.crinkled && !orientation_changed &&
            options.analysis_size == previous.analysis_size)
            continue;
        result.whole_image =
            !orientation_changed && engine::correctsWholeImage(image, page, options);
        const auto crop = image.document->pages[page].custom_crop;
        engine::reanalyzeProjectPage(image, page, options, callbacks);
        if (result.whole_image)
            break;
        if (!orientation_changed && engine::corrects(options) == engine::corrects(previous))
            restoreCustomCrop(*image.document, page, crop);
    }
    if (result.whole_image) {
        pages.resize(image.document->pages.size());
        std::iota(pages.begin(), pages.end(), std::size_t{0});
    }
    for (const auto page : pages) {
        const auto copied = fields_for(page);
        result.copied[page] = copied;
        if (copied[CropMode] || copied[CropMargin] || copied[CropBackground]) {
            auto crop = engine::pageCrop(image, page);
            if (copied[CropMode]) {
                crop.custom = copy.crop_mode == 3;
                if (!crop.custom)
                    crop.automatic = copy.crop_mode;
            }
            if (copied[CropMargin])
                crop.extra_crop_margin = copy.rendering.extra_crop_margin;
            if (copied[CropBackground])
                crop.background = copy.rendering.crop_background;
            applyPageCrop(image, page, crop);
        }
        auto &rendering = image.renderOptions(page);
        if (copied[Rotation])
            rendering.quarter_turns = copy.rendering.quarter_turns;
        if (copied[OutputWidth])
            rendering.width = copy.rendering.width;
        if (copied[OutputScale])
            rendering.scale = copy.rendering.scale;
        if (copied[HeightRatio])
            rendering.height = copy.rendering.height;
    }
    result.pages = std::move(pages);
}
} // namespace

engine::ImportSettings EditorFrame::importSettings(const PendingImage &image) {
    initializeProjectDefaults(document_->state);
    auto settings = engine::importSettings(document_->state, image);
    if (!dewarper::gui::diagnosticsEnabled())
        settings.rendering.diagnostic = false;
    return settings;
}

PendingImage *EditorFrame::pendingImage(const SourceKey &key) const {
    auto &pending = document_->state.pending_images;
    const auto found = std::find_if(pending.begin(), pending.end(), [&](const PendingImage &image) {
        return image.frame == key.second && image.source.native() == key.first.native();
    });
    return found == pending.end() ? nullptr : &*found;
}

void EditorFrame::queueImports() {
    if (closing_)
        return;
    const auto visible = image_list_->visibleRows();
    for (const auto &image : document_->state.pending_images)
        queueImport(image, visible);
    pumpTasks();
}

void EditorFrame::queueImport(const PendingImage &image, std::optional<VisibleRows> visible) {
    using dewarper::gui::TaskKind;
    const auto key = image.key();
    if (sourceIsMissing(key.first) || unchecked_sources_.count(key.first) ||
        deferred_sources_.count(key))
        return;
    const auto add = [&](TaskKind kind) {
        const auto priority = taskPriority(kind, {key.first, key.second, 0}, visible);
        if (const auto *existing = tasks_.findWork(kind, key.first, key.second)) {
            if (!existing->requested)
                tasks_.setPriority(existing->id, priority);
            return;
        }
        dewarper::gui::Task task;
        task.kind = kind;
        task.source = key.first;
        task.frame = key.second;
        task.priority = priority;
        tasks_.add(std::move(task));
    };
    if (!image.inspected)
        add(TaskKind::Inspect);
    else if (!failed_imports_.count(key)) {
        if (!source_preview_seen_.count(key))
            add(TaskKind::SourcePreview);
        add(TaskKind::Correction);
    }
}

int EditorFrame::thumbnailPriority(const PreviewKey &key,
                                   std::optional<VisibleRows> visible) const {
    if (displayed_page_ && key == *displayed_page_)
        return 3;
    const auto row = sidebar_order_.find(key);
    if (row == sidebar_order_.end())
        return 0;
    const auto [first, last] = visible ? *visible : image_list_->visibleRows();
    if (last <= first || last > sidebar_pages_.size())
        return 0;
    if (row->second >= first && row->second < last)
        return 2;
    const auto count = last - first;
    if (row->second >= first - std::min(first, count) &&
        row->second < last + std::min(sidebar_pages_.size() - last, count))
        return 1;
    return 0;
}

int EditorFrame::taskPriority(dewarper::gui::TaskKind kind, const PreviewKey &key,
                              std::optional<VisibleRows> visible) const {
    const int priority = thumbnailPriority(key, visible);
    if (priority == 3) {
        if (kind == dewarper::gui::TaskKind::SourcePreview)
            return 5;
        if (kind == dewarper::gui::TaskKind::Correction)
            return 4;
    }
    return priority;
}

void EditorFrame::prioritizeDisplayedPage() {
    if (!displayed_page_)
        return;
    using dewarper::gui::TaskKind;
    const auto visible = image_list_->visibleRows();
    for (const auto &task : tasks_.tasks()) {
        if (!task.active() || task.requested || task.kind == TaskKind::Export ||
            task.kind == TaskKind::ApplySettings)
            continue;
        tasks_.setPriority(task.id,
                           taskPriority(task.kind, {task.source, task.frame, task.page}, visible));
    }
    const auto &[source, frame, page] = *displayed_page_;
    tasks_.yieldPreviewsTo(source, frame, page);
    pumpTasksSoon();
}

void EditorFrame::prioritizeVisibleRows() {
    using dewarper::gui::TaskKind;
    const auto visible = image_list_->visibleRows();
    const auto [first, last] = visible;
    const auto screen = last - first;
    auto rows = std::exchange(prioritized_rows_, {});
    for (auto row = first - std::min(first, screen);
         row < std::min(sidebar_pages_.size(), last + screen); ++row) {
        const auto &page = sidebar_pages_[row];
        prioritized_rows_.insert({page.source.first, page.source.second, page.page});
    }
    rows.insert(prioritized_rows_.begin(), prioritized_rows_.end());
    for (const auto &key : rows) {
        const auto &[source, frame, page] = key;
        for (const auto kind : {TaskKind::Inspect, TaskKind::SourcePreview, TaskKind::Correction,
                                TaskKind::Preview}) {
            if (kind != TaskKind::Preview && page != 0)
                continue;
            const auto *task = tasks_.findWork(kind, source, frame, page);
            if (task && !task->requested)
                tasks_.setPriority(task->id, taskPriority(kind, key, visible));
        }
    }
}

void EditorFrame::queuePreviews() {
    if (closing_)
        return;
    const auto visible = image_list_->visibleRows();
    for (const auto &image : document_->state.images)
        for (std::size_t page = 0; page < image.document->pages.size(); ++page)
            queuePreview(image, page, visible);
    pumpTasks();
}

bool EditorFrame::previewsPrepared(const engine::ProjectImage &image, std::size_t page) const {
    const PreviewKey key{image.document->source_path, image.document->source_frame, page};
    const auto thumbnail = cached_thumbnails_.find(key);
    const auto prepared = prepared_page_previews_.find(key);
    return thumbnail != cached_thumbnails_.end() && thumbnail->second.IsOk() &&
           prepared != prepared_page_previews_.end() &&
           prepared->second.document.lock() == image.document &&
           sameRendering(prepared->second.options, previewRendering(image.renderOptions(page)));
}

void EditorFrame::queuePreview(const engine::ProjectImage &image, std::size_t page,
                               std::optional<VisibleRows> visible) {
    const auto &document = *image.document;
    if (sourceIsMissing(document.source_path) || unchecked_sources_.count(document.source_path))
        return;
    const PreviewKey key{document.source_path, document.source_frame, page};
    const auto priority = thumbnailPriority(key, visible);
    if (previewsPrepared(image, page))
        return;
    if (const auto *task = tasks_.findWork(dewarper::gui::TaskKind::Preview, document.source_path,
                                           document.source_frame, page)) {
        if (!task->requested)
            tasks_.setPriority(task->id, priority);
        return;
    }
    dewarper::gui::Task task;
    task.kind = dewarper::gui::TaskKind::Preview;
    task.source = document.source_path;
    task.frame = document.source_frame;
    task.page = page;
    task.priority = priority;
    tasks_.add(std::move(task));
}

namespace {
bool stoppedCorrectionWork(const dewarper::gui::Task &task) {
    using dewarper::gui::TaskKind;
    return !task.active() && task.kind != TaskKind::Export && task.kind != TaskKind::ApplySettings;
}
} // namespace

bool EditorFrame::canRequeueCorrections() const {
    using dewarper::gui::TaskKind;
    for (const auto &task : tasks_.tasks())
        if (stoppedCorrectionWork(task))
            return true;
    const auto skipped = [this](const fs::path &source) {
        return sourceIsMissing(source) || unchecked_sources_.count(source);
    };
    for (const auto &image : document_->state.pending_images)
        if (!skipped(image.source) && !deferred_sources_.count(image.key()) &&
            !tasks_.findWork(image.inspected ? TaskKind::Correction : TaskKind::Inspect,
                             image.source, image.frame))
            return true;
    for (const auto &image : document_->state.images) {
        const auto &document = *image.document;
        if (skipped(document.source_path))
            continue;
        for (std::size_t page = 0; page < document.pages.size(); ++page)
            if (!previewsPrepared(image, page) &&
                !tasks_.findWork(TaskKind::Preview, document.source_path, document.source_frame,
                                 page))
                return true;
    }
    return false;
}

void EditorFrame::requeueCorrections() {
    std::vector<std::uint64_t> stopped;
    for (const auto &task : tasks_.tasks())
        if (stoppedCorrectionWork(task))
            stopped.push_back(task.id);
    for (const auto id : stopped)
        tasks_.resume(id);
    failed_imports_.clear();
    queueImports();
    queuePreviews();
    refreshSidebar();
    refreshTaskViews();
}

void EditorFrame::correctAndPreview() {
    const auto *image = selectedPendingImage();
    if (!image || sourceIsMissing(image->source) || busy_)
        return;
    failed_imports_.erase(image->key());
    tasks_.add(urgentImportTask(*image));
    pumpTasks();
    refreshSidebar();
    refreshTaskViews();
}

void EditorFrame::pumpTasks() {
    task_pump_timer_.Stop();
    if (closing_)
        return;
    const bool settling = busy_ || !deferred_imports_.empty();
    bool reading_selected_source = false;
    std::optional<std::uint64_t> foreground_task;
    if (const auto *pending = selectedPendingImage()) {
        const auto channel = crop_preview_channels_.find(pending->key());
        reading_selected_source = channel != crop_preview_channels_.end() && channel->second &&
                                  !channel->second->isCancelled();
        if (const auto *task = tasks_.findWork(dewarper::gui::TaskKind::SourcePreview,
                                               pending->source, pending->frame);
            task && task->active() && !source_preview_seen_.count(pending->key()))
            foreground_task = task->id;
    }
    const auto &state = document_->state;
    if (!foreground_task && displayed_page_ && !selectedPendingImage() && !state.images.empty() &&
        *displayed_page_ == previewKey(state.current()))
        for (const auto &task : tasks_.tasks())
            if (task.kind == dewarper::gui::TaskKind::ApplySettings &&
                task.state == dewarper::gui::TaskState::Queued &&
                SourceKey{task.source, task.frame} == sourceKey(*displayed_page_)) {
                foreground_task = task.id;
                break;
            }
    const bool yielding = display_channel_ || reading_selected_source ||
                          (editing_preview_requested_ && editing_preview_requested_->interactive &&
                           editingPreviewMatches(*editing_preview_requested_));
    const auto edited = [this](const dewarper::gui::Task &task) {
        return page_edits_.count({task.source, task.frame}) != 0;
    };
    for (const auto id : tasks_.runnable(dewarper::gui::loadSimultaneousImages(), settling,
                                         yielding, foreground_task, edited))
        startTask(id);
    if (tasks_.paused() && !tasks_.listedRemaining())
        tasks_.setPaused(false);
    refreshTaskViews();
}

void EditorFrame::pumpTasksSoon() {
    if (!closing_ && !task_pump_timer_.IsRunning())
        task_pump_timer_.StartOnce(10);
}

namespace {
void postTaskEnd(const std::shared_ptr<dewarper::gui::WorkerChannel> &channel, TaskEnd end) {
    postPayload(channel, kTaskEnded, std::make_shared<TaskEnd>(std::move(end)));
}

void postThumbnail(const std::shared_ptr<dewarper::gui::WorkerChannel> &channel, std::uint64_t task,
                   const SourceKey &source, const cv::Mat &shown) {
    auto update = std::make_shared<ImportUpdate>();
    update->kind = ImportUpdate::Kind::Thumbnail;
    update->task = task;
    update->source = source;
    update->previews.push_back(sourcePreview(shown));
    postImportUpdate(channel, std::move(update));
}

// Finding which way up a page is takes far longer than reading it.
engine::InputImage readUpright(const SourceKey &source, std::optional<int> orientation,
                               const engine::SourceInspection *inspection,
                               const std::function<void()> &checkpoint,
                               const std::function<void(const cv::Mat &)> &show) {
    const bool find = !orientation && inspection && !inspection->orientation(source.second);
    auto image = engine::readImage(source.first, source.second, find ? 0 : orientation, inspection,
                                   checkpoint);
    checkpoint();
    show(image.bgr);
    if (find) {
        engine::turnUpright(image, source.second, inspection);
        checkpoint();
        if (image.automatic_quarter_turns != 0)
            show(image.bgr);
    }
    return image;
}

std::function<void()> taskWork(std::shared_ptr<dewarper::gui::WorkerChannel> channel,
                               std::uint64_t id, std::function<void()> work, fs::path source = {}) {
    return [channel = std::move(channel), id, work = std::move(work), source = std::move(source)] {
        const engine::WorkPriorityScope priority(engine::WorkPriority::Background);
        TaskEnd end{id};
        try {
            work();
        } catch (const engine::OperationCancelled &) {
            end.outcome = TaskEnd::Outcome::Stopped;
        } catch (const engine::SourceChanged &error) {
            end.outcome = TaskEnd::Outcome::Failed;
            end.error = engine::describe(error);
            end.source_changed = true;
        } catch (const engine::SourceApparentlyChanged &error) {
            end.outcome = TaskEnd::Outcome::Failed;
            end.error = engine::describe(error);
            end.apparently_changed = true;
        } catch (const std::exception &error) {
            end.outcome = TaskEnd::Outcome::Failed;
            end.error = engine::describe(error);
        } catch (...) {
            end.outcome = TaskEnd::Outcome::Failed;
            end.error = engine::Message("Unexpected processing error.");
        }
        if (end.outcome == TaskEnd::Outcome::Failed && !end.apparently_changed && !source.empty()) {
            if (const auto check = engine::checkSourceReadable(source); !check.present()) {
                end.error = engine::unavailableSourceWarning(source, check);
                end.source_changed = false;
                end.source_unavailable = true;
            }
        }
        postTaskEnd(channel, std::move(end));
    };
}
} // namespace

void EditorFrame::startTask(std::uint64_t id) {
    using dewarper::gui::TaskKind;
    auto *task = tasks_.find(id);
    if (!task)
        return;
    const SourceKey key{task->source, task->frame};
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    const auto stop_if_cancelled = [channel] {
        if (channel->isCancelled())
            throw engine::OperationCancelled();
    };
    std::function<void()> work;
    switch (task->kind) {
    case TaskKind::Inspect: {
        if (!pendingImage(key))
            break;
        const bool ignore_thumbnails = dewarper::gui::ignoreTiffThumbnails();
        work = [channel, id, key, stop_if_cancelled, ignore_thumbnails] {
            stop_if_cancelled();
            engine::PipelineCallbacks callbacks;
            callbacks.cancelled = [channel] { return channel->isCancelled(); };
            auto update = std::make_shared<ImportUpdate>();
            update->kind = ImportUpdate::Kind::Inspected;
            update->task = id;
            update->source = key;
            update->inspection = engine::inspectImageSource(key.first, ignore_thumbnails);
            update->frames = update->inspection->frames();
            postImportUpdate(channel, std::move(update));
        };
        break;
    }
    case TaskKind::SourcePreview: {
        const auto *image = pendingImage(key);
        if (!image || source_preview_seen_.count(key))
            break;
        const auto orientation = importSettings(*image).analysis.orientation;
        const bool interactive = displayed_page_ && sourceKey(*displayed_page_) == key;
        work = [channel, id, key, orientation, inspection = image->inspection, stop_if_cancelled,
                interactive] {
            stop_if_cancelled();
            const engine::WorkPriorityScope priority(
                interactive ? engine::WorkPriority::Display : engine::WorkPriority::Background);
            engine::PipelineCallbacks callbacks;
            callbacks.interactive = interactive;
            callbacks.cancelled = [channel] { return channel->isCancelled(); };
            readUpright(key, orientation, inspection.get(), stop_if_cancelled,
                        [&](const cv::Mat &shown) { postThumbnail(channel, id, key, shown); });
        };
        break;
    }
    case TaskKind::Correction: {
        const auto *image = pendingImage(key);
        if (!image)
            break;
        const bool send_thumbnail = !source_preview_seen_.count(key);
        tasks_.removeIf([&](const dewarper::gui::Task &other) {
            return other.kind == TaskKind::SourcePreview && other.source == key.first &&
                   other.frame == key.second && other.state == dewarper::gui::TaskState::Queued;
        });
        task = tasks_.find(id);
        const auto settings = importSettings(*image);
        const auto applied_settings = image->applied_settings;
        work = [channel, id, key, settings, applied_settings, inspection = image->inspection,
                send_thumbnail, stop_if_cancelled, previews = document_->state.previews] {
            engine::PipelineCallbacks callbacks;
            callbacks.cancelled = [channel] { return channel->isCancelled(); };
            std::vector<ReportedWarning> warnings;
            const auto warn = [&warnings](ReportedWarning warning) {
                if (std::find(warnings.begin(), warnings.end(), warning) == warnings.end())
                    warnings.push_back(std::move(warning));
            };
            callbacks.warning = [&warn, key](const engine::Message &warning) {
                warn({warning, WarnedImage{key, std::nullopt}});
            };
            stop_if_cancelled();
            auto decoded = readUpright(key, settings.analysis.orientation, inspection.get(),
                                       stop_if_cancelled, [&](const cv::Mat &shown) {
                                           if (send_thumbnail)
                                               postThumbnail(channel, id, key, shown);
                                       });
            stop_if_cancelled();
            auto update = std::make_shared<ImportUpdate>();
            update->kind = ImportUpdate::Kind::Corrected;
            update->task = id;
            update->source = key;
            update->applied_settings = applied_settings;
            update->image = engine::correctImage(std::move(decoded), key, settings, callbacks);
            update->layer_crops = settings.rendering.layer_crops;
            update->synthesize_paper = synthesize_paper_preference;
            const auto unavailable = [&key]() -> std::optional<engine::Message> {
                const auto check = engine::checkSource(key.first);
                if (check.present())
                    return std::nullopt;
                return engine::unavailableSourceWarning(key.first, check);
            };
            update->source_unavailable = unavailable();
            const auto name = key.first.filename().u8string();
            for (std::size_t page = 0;
                 !update->source_unavailable && page < update->image.document->pages.size();
                 ++page) {
                auto &diagnostics = update->image.document->pages[page].model.diagnostics;
                diagnostics["processing_warnings"] = nlohmann::json::array();
                auto scoped = callbacks;
                std::vector<engine::Message> page_warnings;
                scoped.warning = [&, page](const engine::Message &warning) {
                    page_warnings.push_back(warning);
                    warn({warning.about(name), WarnedImage{key, page}});
                };
                try {
                    auto rendering = previewRendering(update->image.renderOptions(page));
                    rendering.synthesize_paper = update->synthesize_paper;
                    update->previews.push_back(
                        cachedPreviewWithRendering(update->image.document, page, rendering,
                                                   kDisplayedPreviewSize, scoped, previews));
                } catch (const engine::OperationCancelled &) {
                    throw;
                } catch (const std::exception &error) {
                    update->source_unavailable = unavailable();
                    if (update->source_unavailable) {
                        update->previews.clear();
                        break;
                    }
                    scoped.warning(engine::describe(error));
                    update->previews.push_back(
                        sourcePreview(engine::sourceImage(*update->image.document).bgr));
                }
                diagnostics["processing_warnings"] = englishLines(page_warnings);
                if (!page_warnings.empty() && update->previews.back().source) {
                    const auto &rendering = update->previews.back().source->options;
                    const auto location = previews->location(
                        update->image.document, page, rendering, kDisplayedPreviewSize, scoped);
                    if (!location.identity.empty())
                        location.store->write(location.identity, update->previews.back());
                }
            }
            update->warnings = std::move(warnings);
            postImportUpdate(channel, std::move(update));
        };
        break;
    }
    case TaskKind::Preview: {
        const auto found = findImage(document_->state, key);
        if (found == document_->state.images.end() || task->page >= found->document->pages.size())
            break;
        const auto image = *found;
        const auto document = image.document;
        const auto page = task->page;
        const auto options = found->renderOptions(page);
        work = [channel, id, key, image, document, page, options,
                previews = document_->state.previews] {
            engine::PipelineCallbacks callbacks;
            callbacks.cancelled = [channel] { return channel->isCancelled(); };
            const auto rendering = previewRendering(options);
            const auto format = previews->disk->imageFormat();
            const auto location =
                previews->location(document, page, rendering, {240, 320}, callbacks);
            const auto display_location =
                previews->location(document, page, rendering, kDisplayedPreviewSize, callbacks);
            const bool refresh_pixels =
                location.needsSourceRender() || display_location.needsSourceRender() ||
                display_location.withPurpose("editing-context-1").needsSourceRender();
            const auto publish = [&](const PreparedPreview &preview, bool prepared,
                                     const PreparedPreview &display = PreparedPreview{}) {
                auto result = std::make_shared<TaskPreview>();
                result->task = id;
                result->key = {key.first, key.second, page};
                result->preview = preview;
                result->document = document;
                result->options = rendering;
                result->prepared = prepared;
                result->format = format;
                result->display = display;
                result->source_refreshed = prepared && refresh_pixels;
                postPayload(channel, kTaskPreview, result);
            };
            PreparedPreview thumbnail;
            if (const auto saved = location.read()) {
                thumbnail = PreparedPreview{*saved};
                thumbnail.rgb = dewarper::gui::displayRgb(thumbnail);
                attachDetailSource(thumbnail, document, page, rendering, previews);
                publish(thumbnail, false);
            }
            const auto display = cachedPreviewWithRendering(
                document, page, rendering, kDisplayedPreviewSize, callbacks, previews, true);
            if (thumbnail.bgr.empty() || refresh_pixels) {
                thumbnail = dewarper::gui::resizedPreview(display, {240, 320});
                if (!location.identity.empty())
                    location.store->write(location.identity, thumbnail);
                publish(thumbnail, false);
            }
            if (dewarper::gui::pageHasEditableCrop(*document, page, options)) {
                dewarper::gui::CropEditor::Setup setup;
                dewarper::gui::CropBounds automatic;
                engine::Canvas uncropped;
                (void)cropEditingPreview(image, page, rendering, callbacks, setup, automatic,
                                         uncropped, previews, true);
            }
            if (dewarper::gui::pageHasEditableGeometry(*document, page, options))
                (void)dewarper::gui::pageFoldsView(document, page, callbacks, previews);
            if (channel->isCancelled())
                throw engine::OperationCancelled();
            publish(thumbnail, previews->disk->imageFormat() == format, display);
        };
        break;
    }
    case TaskKind::Export:
        if (task->after_corrections) {
            auto batch = std::get<std::shared_ptr<ExportBatch>>(task->batch);
            tasks_.removeIf([id](const dewarper::gui::Task &other) { return other.id == id; });
            plans_waiting_.push_back(batch);
            CallAfter([this, batch] {
                const auto waiting = std::find(plans_waiting_.begin(), plans_waiting_.end(), batch);
                if (waiting != plans_waiting_.end() && !plan_channel_) {
                    plans_waiting_.erase(waiting);
                    planExportBatch(batch);
                }
                pumpTasks();
            });
            return;
        }
        work = exportTaskWork(*task, channel);
        break;
    case TaskKind::ApplySettings: {
        const auto found = findImage(document_->state, key);
        if (found == document_->state.images.end() ||
            (task->page != kWholeImage && task->page >= found->document->pages.size()))
            break;
        auto image = *found;
        const auto copy = std::get<std::shared_ptr<SettingsCopy>>(task->batch);
        const auto target = task->page;
        const auto current = settingsCopyStart(document_->state, image);
        const auto &initial =
            copy->started.try_emplace(std::make_pair(key, target), current).first->second;
        std::vector<copy_setting::Fields> allowed;
        for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
            const auto old_page = std::min(page, initial.drafts.size() - 1);
            allowed.push_back(dewarper::gui::unchangedCopyFields(initial.image, old_page,
                                                                 initial.drafts[old_page], image,
                                                                 page, current.drafts[page]));
        }
        for (auto &fields : allowed)
            for (const auto field :
                 {copy_setting::PageMode, copy_setting::CorrectionType, copy_setting::Music,
                  copy_setting::Crinkles, copy_setting::AnalysisSize, copy_setting::Orientation})
                fields[field] = true;
        std::map<EditorState::DraftKey, SettingsDraft> started_drafts;
        for (const auto &[draft_key, draft] : document_->state.drafts)
            if (std::get<0>(draft_key) == key)
                started_drafts.emplace(draft_key, draft);
        const bool interactive = displayed_page_ && sourceKey(*displayed_page_) == key;
        work = [channel, id, key, image, started_drafts, copy, target, allowed,
                interactive]() mutable {
            const engine::WorkPriorityScope priority(
                interactive ? engine::WorkPriority::Display : engine::WorkPriority::Background);
            engine::PipelineCallbacks callbacks;
            callbacks.interactive = interactive;
            callbacks.cancelled = [channel] { return channel->isCancelled(); };
            auto result = std::make_shared<SettingsCopied>();
            result->task = id;
            result->key = key;
            result->started_image = image;
            result->started_drafts = std::move(started_drafts);
            image.document = std::make_shared<engine::Document>(*image.document);
            applyCopiedSettings(image, target, *copy, *result, callbacks, allowed);
            result->image = std::move(image);
            postPayload(channel, kSettingsCopied, result);
        };
        break;
    }
    }
    if (!work) {
        tasks_.completed(id);
        pumpTasksSoon();
        return;
    }
    const bool foreground =
        (task->kind == TaskKind::SourcePreview || task->kind == TaskKind::ApplySettings) &&
        displayed_page_ && sourceKey(*displayed_page_) == key;
    const auto place = foreground ? dewarper::gui::JobPlace::Thread
                       : task->kind == TaskKind::SourcePreview || task->kind == TaskKind::Preview
                           ? dewarper::gui::JobPlace::Pictures
                           : dewarper::gui::JobPlace::Images;
    const bool reads_source = task->kind == TaskKind::Inspect ||
                              task->kind == TaskKind::SourcePreview ||
                              task->kind == TaskKind::Correction || task->kind == TaskKind::Preview;
    tasks_.started(id, channel, foreground);
    updatePendingPreviewLoading();
    refreshSidebarStatus(key);
    try {
        application().jobs().launch(
            channel, taskWork(channel, id, std::move(work), reads_source ? key.first : fs::path()),
            place);
    } catch (const std::exception &error) {
        postTaskEnd(channel,
                    {id, TaskEnd::Outcome::Failed,
                     engine::Message("Could not start the task: %s", engine::describe(error))});
    }
}

void EditorFrame::taskEnded(wxThreadEvent &event) {
    using dewarper::gui::TaskKind;
    const auto end = event.GetPayload<std::shared_ptr<TaskEnd>>();
    const auto *task = tasks_.find(end->task);
    if (!task || !task->channel || !task->channel->accepts(event))
        return;
    const auto kind = task->kind;
    const auto batch = task->batch;
    const auto task_page = task->page;
    const auto correction = task->correction;
    const SourceKey key{task->source, task->frame};
    if (end->outcome != TaskEnd::Outcome::Failed || !end->source_changed)
        source_change_retries_.erase(end->task);
    switch (end->outcome) {
    case TaskEnd::Outcome::Done:
        tasks_.completed(end->task);
        if (kind != TaskKind::Export && kind != TaskKind::ApplySettings)
            sourceReadUnchanged(key);
        break;
    case TaskEnd::Outcome::Stopped:
        tasks_.stopped(end->task);
        break;
    case TaskEnd::Outcome::Failed:
        tasks_.failed(end->task, end->error.line());
        if (end->source_unavailable) {
            markSourceUnavailable(key, end->error);
            break;
        }
        if (end->apparently_changed)
            correctChangedImageAgain(key);
        if (kind == TaskKind::Export)
            break;
        if (kind == TaskKind::ApplySettings) {
            const auto copy = std::get<std::shared_ptr<SettingsCopy>>(batch);
            ++copy->failed;
            dropCorrection(correction);
            if (end->apparently_changed)
                break;
            using Operation = SettingsCopy::Operation;
            const auto reason = displayText(end->error.line());
            recordWarning(
                copy->operation == Operation::CorrectAgain
                    ? wxString::Format(_("could not be corrected again: %s"), reason)
                : copy->operation == Operation::ResetControlPoints
                    ? wxString::Format(_("its staff points could not be reset: %s"), reason)
                    : wxString::Format(_("could not apply settings: %s"), reason),
                displayPath(key.first.filename()), {},
                WarnedImage{key, task_page == kWholeImage ? std::nullopt
                                                          : std::optional<std::size_t>(task_page)});
            break;
        }
        if (end->apparently_changed)
            break;
        if (end->source_changed && retryChangedSource(end->task))
            break;
        if (kind != TaskKind::Preview)
            failed_imports_[key] = end->error;
        if (end->source_changed)
            showSourceChange(key, end->error);
        else
            recordWarning(end->error.about(key.first.filename().u8string()),
                          WarnedImage{key, kind == TaskKind::Preview
                                               ? std::optional<std::size_t>(task_page)
                                               : std::nullopt});
        break;
    }
    if (kind == TaskKind::ApplySettings) {
        stale_settings_tasks_.erase(end->task);
        reconcileCorrections();
        settingsCopyTaskEnded(batch);
    }
    if (kind == TaskKind::Preview && end->outcome == TaskEnd::Outcome::Done) {
        const auto image = findImage(document_->state, key);
        if (image != document_->state.images.end() && task_page < image->document->pages.size())
            queuePreview(*image, task_page);
    }
    if (kind == TaskKind::Correction) {
        corrections_done_ += end->outcome == TaskEnd::Outcome::Done;
        corrections_failed_ += end->outcome == TaskEnd::Outcome::Failed;
        if (end->outcome == TaskEnd::Outcome::Done)
            if (const auto *image = pendingImage(key); image && !document_->state.imageOf(key))
                queueImport(*image);
    }
    const bool correcting = std::any_of(
        tasks_.tasks().begin(), tasks_.tasks().end(), [](const dewarper::gui::Task &task) {
            return task.active() &&
                   (task.kind == TaskKind::Inspect || task.kind == TaskKind::Correction);
        });
    if (!correcting && (corrections_done_ || corrections_failed_)) {
        auto message = wxString::Format(wxPLURAL("Automatic correction finished for %zu image.",
                                                 "Automatic correction finished for %zu images.",
                                                 corrections_done_),
                                        corrections_done_);
        if (corrections_failed_)
            message =
                sentences(message, wxString::Format(wxPLURAL("%zu need attention; see Warnings.",
                                                             "%zu need attention; see Warnings.",
                                                             corrections_failed_),
                                                    corrections_failed_));
        SetStatusText(message);
        corrections_done_ = corrections_failed_ = 0;
    }
    if (kind == TaskKind::Export) {
        const auto *after = tasks_.find(end->task);
        exportTaskEnded(batch, !after || !after->active(), end->outcome, key, end->error);
    }
    pumpTasksSoon();
    refreshSidebarStatus(key);
    updatePendingPreviewLoading();
    refreshEditor();
}

void EditorFrame::cancelTask(std::uint64_t id) {
    const auto *task = tasks_.find(id);
    if (!task)
        return;
    const SourceKey key{task->source, task->frame};
    const bool queued = task->state == dewarper::gui::TaskState::Queued;
    const auto batch = task->batch;
    const auto kind = task->kind;
    const bool waiting_export = task->after_corrections;
    tasks_.cancel(id);
    if (queued && kind == dewarper::gui::TaskKind::Export && !waiting_export)
        exportTaskEnded(batch, true, TaskEnd::Outcome::Stopped, key);
    if (queued && kind == dewarper::gui::TaskKind::ApplySettings)
        settingsCopyTaskEnded(batch);
    pumpTasks();
    refreshSidebarStatus(key);
    updatePendingPreviewLoading();
    refreshEditor();
}

bool EditorFrame::retryChangedSource(std::uint64_t id) {
    auto &retries = source_change_retries_[id];
    if (closing_ || retries >= 3) {
        source_change_retries_.erase(id);
        return false;
    }
    ++retries;
    source_changes_due_.push_back(id);
    if (!source_retry_timer_.IsRunning())
        source_retry_timer_.StartOnce(2000);
    return true;
}

void EditorFrame::retryChangedSources() {
    for (const auto id : std::exchange(source_changes_due_, {}))
        resumeTask(id);
}

void EditorFrame::resumeTask(std::uint64_t id) {
    const auto *task = tasks_.find(id);
    if (!task || task->active())
        return;
    const SourceKey key{task->source, task->frame};
    const bool failed = task->state == dewarper::gui::TaskState::Failed;
    if (task->kind == dewarper::gui::TaskKind::ApplySettings && failed &&
        task->batch.index() != 0) {
        auto &copy = *std::get<std::shared_ptr<SettingsCopy>>(task->batch);
        copy.failed = copy.failed ? copy.failed - 1 : 0;
    }
    if (task->kind != dewarper::gui::TaskKind::Export)
        failed_imports_.erase({task->source, task->frame});
    else if (task->batch.index() != 0 && !task->after_corrections) {
        auto &batch = *std::get<std::shared_ptr<ExportBatch>>(task->batch);
        batch.retry(task->page);
    }
    tasks_.resume(id);
    pumpTasks();
    refreshSidebarStatus(key);
    refreshEditor();
}

void EditorFrame::setTasksPaused(bool paused) {
    if (paused && !tasks_.listedRemaining())
        return;
    tasks_.setPaused(paused);
    SetStatusText(paused ? _("Queue paused. Exports and corrections you ask for still run.")
                         : _("Queue resumed."));
    pumpTasks();
    refreshEditor();
    updateProgress();
}

namespace {
void mergeCorrection(EditorState &state, engine::ProjectImage &image, SettingsCopied &result,
                     bool whole, const SettingsCopy &copy) {
    if (whole) {
        const auto shown_page = image.page;
        image = result.image;
        image.page = std::min(shown_page, image.document->pages.size() - 1);
    } else {
        image.document = result.image.document;
        for (const auto page : result.pages) {
            image.analysisOptions(page) = result.image.analysisOptions(page);
            image.renderOptions(page) = result.image.renderOptions(page);
        }
        if (result.orientation_changed)
            for (std::size_t page = 0; page < image.document->pages.size(); ++page)
                image.analysisOptions(page).orientation =
                    result.image.analysisOptions(page).orientation;
        image.one_page = result.image.one_page;
        image.two_page = result.image.two_page;
        image.manual_pages = result.image.manual_pages;
    }
    using namespace copy_setting;
    for (auto &[draft_key, draft] : state.drafts) {
        if (std::get<0>(draft_key) != engine::sourceKey(*image.document))
            continue;
        const auto page = std::get<2>(draft_key);
        const auto started = result.started_drafts.find(draft_key);
        const auto old_page = std::min(page, result.started_image.document->pages.size() - 1);
        const auto old_draft =
            started != result.started_drafts.end()
                ? started->second
                : engine::settingsDraftOf(result.started_image.analysisOptions(old_page),
                                          result.started_image.renderOptions(old_page));
        using dewarper::gui::mergeCopiedDraftField;
        if (result.orientation_changed)
            mergeCopiedDraftField(draft.orientation, old_draft.orientation,
                                  engine::orientationChoice(copy.analysis));
        if (std::get<1>(draft_key) != pageMode(*image.document) ||
            std::find(result.pages.begin(), result.pages.end(), page) == result.pages.end())
            continue;
        const auto fields = result.copied.find(page);
        if (fields == result.copied.end())
            continue;
        const auto &copied = fields->second;
        const auto &options = image.analysisOptions(page);
        const auto &rendering = image.renderOptions(page);
        if (copied[CorrectionType])
            mergeCopiedDraftField(draft.correction, old_draft.correction,
                                  engine::correctionChoice(options));
        if (copied[Music])
            mergeCopiedDraftField(draft.music, old_draft.music, engine::contentChoice(options));
        if (copied[Crinkles])
            mergeCopiedDraftField(draft.crinkles, old_draft.crinkles,
                                  automaticChoice(options.crinkled));
        if (copied[AnalysisSize])
            mergeCopiedDraftField(draft.analysis_size, old_draft.analysis_size,
                                  std::to_string(options.analysis_size));
        if (copied[OutputWidth])
            mergeCopiedDraftField(draft.width, old_draft.width,
                                  rendering.width ? std::to_string(*rendering.width)
                                                  : std::string());
        if (copied[OutputScale])
            mergeCopiedDraftField(draft.scale, old_draft.scale,
                                  utf8(canonicalNumber(rendering.scale)));
        if (copied[HeightRatio])
            mergeCopiedDraftField(draft.height, old_draft.height,
                                  utf8(canonicalNumber(rendering.height)));
        if (copied[Orientation])
            mergeCopiedDraftField(draft.orientation, old_draft.orientation,
                                  engine::orientationChoice(options));
    }
}

bool takeCorrection(EditorState &state, std::uint64_t id) {
    const auto found =
        std::find_if(state.corrections.begin(), state.corrections.end(),
                     [id](const PendingCorrection &correction) { return correction.id == id; });
    if (found == state.corrections.end())
        return false;
    state.corrections.erase(found);
    return true;
}
} // namespace

void EditorFrame::settingsCopied(wxThreadEvent &event) {
    const auto result = event.GetPayload<std::shared_ptr<SettingsCopied>>();
    const auto *task = tasks_.find(result->task);
    if (!task || !task->channel || !task->channel->accepts(event))
        return;
    auto &state = document_->state;
    const auto id = task->correction;
    const auto pending =
        std::find_if(state.corrections.begin(), state.corrections.end(),
                     [id](const PendingCorrection &correction) { return correction.id == id; });
    if (pending == state.corrections.end())
        return;
    const auto found = findImage(state, result->key);
    if (found == state.images.end())
        return;
    if (busy_ || !dewarper::gui::sameImageSettings(*found, result->started_image)) {
        stale_settings_tasks_.insert(result->task);
        return;
    }
    const auto copy = std::get<std::shared_ptr<SettingsCopy>>(task->batch);
    const bool whole = task->page == kWholeImage || result->whole_image;
    state.corrections.erase(pending);
    if (result->pages.empty()) {
        history_.forEachSnapshot([&](EditorState &snapshot) { takeCorrection(snapshot, id); });
        refreshSidebarStatus(result->key);
        refreshEditor();
        return;
    }
    const auto index = static_cast<std::size_t>(found - state.images.begin());
    const bool shown = index == state.active_image && displayed_page_ && !selectedPendingImage() &&
                       sourceKey(*displayed_page_) == result->key;
    const auto before = *found;
    mergeCorrection(state, *found, *result, whole, *copy);
    if (shown)
        displayed_page_ = previewKey(*found);
    history_.forEachSnapshot([&](EditorState &snapshot) {
        const auto held =
            std::find_if(snapshot.corrections.begin(), snapshot.corrections.end(),
                         [id](const PendingCorrection &correction) { return correction.id == id; });
        const auto image = findImage(snapshot, result->key);
        if (held == snapshot.corrections.end() || image == snapshot.images.end() ||
            !dewarper::gui::sameImageSettings(*image, result->started_image))
            return;
        snapshot.corrections.erase(held);
        mergeCorrection(snapshot, *image, *result, whole, *copy);
    });
    copy->applied += result->pages.size();
    document_->Modify(true);
    const auto redrawn = keepUnchangedPictures(before, *found);
    if (shown && redrawn.count(found->page))
        following_picture_ = previewKey(*found);
    queuePreviews();
    if (index == state.active_image) {
        updateSettings();
        if (redrawn.count(found->page))
            refreshCropPreview();
    }
    const auto &boundary = copy->analysis.boundary;
    const bool boundary_edited =
        copy->copied[copy_setting::PageMode] && boundary && !boundary->points.empty();
    if (copy->import && !boundary_edited)
        SetStatusText(displayText(
            (copy->copied[copy_setting::PageMode]
                 ? engine::Message("Page configuration mode changed. Each mode retains its own "
                                   "settings and edits.")
                 : engine::Message("Page correction recomputed. Crop settings retained."))
                .text()));
    refreshSidebar();
    refreshEditor();
}

void EditorFrame::settingsCopyTaskEnded(const dewarper::gui::TaskBatch &batch) {
    const auto &tasks = tasks_.tasks();
    const bool unfinished =
        std::any_of(tasks.begin(), tasks.end(), [&](const dewarper::gui::Task &task) {
            return task.batch == batch && task.active();
        });
    if (unfinished || batch.index() == 0)
        return;
    const auto copy = std::get<std::shared_ptr<SettingsCopy>>(batch);
    if (copy->import && !copy->failed)
        return;
    using Operation = SettingsCopy::Operation;
    wxString message;
    if (copy->import)
        message = wxString();
    else if (copy->operation == Operation::CopySettings)
        message = wxString::FromUTF8(dewarper::gui::settingsCopySummary(*copy).c_str());
    else if (copy->operation == Operation::ResetControlPoints && copy->applied == 0)
        message = _("The staff points were the automatic ones already.");
    else
        message = wxString::Format(
            copy->operation == Operation::CorrectAgain
                ? wxPLURAL("Corrected %zu page again.", "Corrected %zu pages again.", copy->applied)
                : wxPLURAL("Reset the staff points of %zu page.",
                           "Reset the staff points of %zu pages.", copy->applied),
            copy->applied);
    if (copy->failed) {
        const auto failed = wxString::Format(
            wxPLURAL("%zu page could not be updated; see Warnings.",
                     "%zu pages could not be updated; see Warnings.", copy->failed),
            copy->failed);
        message = message.empty() ? failed : sentences(message, failed);
    }
    SetStatusText(message);
}

void EditorFrame::reconcileCorrections() {
    if (closing_)
        return;
    auto &state = document_->state;
    std::set<SourceKey> changed;
    const auto sources = state.sourceIndices();
    state.corrections.erase(
        std::remove_if(state.corrections.begin(), state.corrections.end(),
                       [&](const PendingCorrection &correction) {
                           const auto image = EditorState::imageIndex(sources, correction.image);
                           return !image ||
                                  (correction.page != kWholeImage &&
                                   correction.page >= state.images[*image].document->pages.size());
                       }),
        state.corrections.end());
    std::set<std::uint64_t> pending, queued;
    for (const auto &correction : state.corrections)
        pending.insert(correction.id);
    tasks_.removeIf([&](const dewarper::gui::Task &task) {
        const bool gone =
            task.kind == dewarper::gui::TaskKind::ApplySettings && !pending.count(task.correction);
        if (gone)
            changed.insert({task.source, task.frame});
        return gone;
    });
    for (const auto &task : tasks_.tasks())
        if (task.kind == dewarper::gui::TaskKind::ApplySettings && task.active())
            queued.insert(task.correction);
    for (const auto &correction : state.corrections) {
        if (queued.count(correction.id))
            continue;
        dewarper::gui::Task task;
        task.kind = dewarper::gui::TaskKind::ApplySettings;
        task.source = correction.image.first;
        task.frame = correction.image.second;
        task.page = correction.page;
        task.priority = kSelectedTask;
        task.requested = true;
        task.batch = correction.copy;
        task.correction = correction.id;
        tasks_.add(std::move(task));
        changed.insert(correction.image);
    }
    pumpTasks();
    for (const auto &image : changed)
        refreshSidebarStatus(image);
}

bool EditorFrame::correctionPending(const SourceKey &image) const {
    const auto &corrections = document_->state.corrections;
    return std::any_of(
        corrections.begin(), corrections.end(),
        [&](const PendingCorrection &correction) { return correction.image == image; });
}

bool EditorFrame::correctionPending(const SourceKey &image, std::size_t page) const {
    const auto &corrections = document_->state.corrections;
    return std::any_of(corrections.begin(), corrections.end(),
                       [&](const PendingCorrection &correction) {
                           return correction.image == image &&
                                  (correction.page == page || correction.page == kWholeImage);
                       });
}

void EditorFrame::dropCorrection(std::uint64_t id) {
    takeCorrection(document_->state, id);
    history_.forEachSnapshot([id](EditorState &snapshot) { takeCorrection(snapshot, id); });
    reconcileCorrections();
    updateSettings();
    refreshEditor();
}

bool EditorFrame::canCancelPageCorrections() const {
    const auto &state = document_->state;
    return !busy_ && !state.images.empty() && displayed_page_ && !selectedPendingImage() &&
           *displayed_page_ == previewKey(state.current()) &&
           correctionPending(sourceKey(*state.current().document), state.current().page);
}

void EditorFrame::cancelPageCorrections() {
    if (!canCancelPageCorrections())
        return;
    const auto &current = document_->state.current();
    const auto image = sourceKey(*current.document);
    const auto page = current.page;
    std::vector<std::uint64_t> canceled;
    for (const auto &correction : document_->state.corrections)
        if (correction.image == image &&
            (correction.page == page || correction.page == kWholeImage))
            canceled.push_back(correction.id);
    for (const auto id : canceled)
        dropCorrection(id);
    updateSettings();
    SetStatusText(_("The page's correction was canceled; it keeps its settings."));
}

namespace {
int dialogMargin(wxWindow *dialog) {
#ifdef __WXOSX__
    return dewarper::gui::dipPixels(dialog, 20);
#else
    return dewarper::gui::dipPixels(dialog, 16);
#endif
}

void addTickingButtons(wxWindow *parent, wxSizer *layout, std::function<void(bool)> tick_all) {
    const int spacing = dewarper::gui::dipPixels(parent, 8);
    auto *row = new wxBoxSizer(wxHORIZONTAL);
    auto *select_all = new wxButton(parent, wxID_ANY, buttonLabel(_("Se&lect All")));
    auto *deselect_all = new wxButton(parent, wxID_ANY, buttonLabel(_("&Deselect All")));
    row->Add(select_all, 0, wxRIGHT, spacing);
    row->Add(deselect_all);
    layout->AddSpacer(spacing);
    layout->Add(row, 0, wxLEFT | wxRIGHT, dialogMargin(parent));
    select_all->Bind(wxEVT_BUTTON, [tick_all](wxCommandEvent &) { tick_all(true); });
    deselect_all->Bind(wxEVT_BUTTON, [tick_all](wxCommandEvent &) { tick_all(false); });
}

void addChecklist(wxWindow *parent, wxSizer *layout, wxCheckListBox *list,
                  std::function<void()> changed) {
    layout->Add(list, 1, wxEXPAND | wxLEFT | wxRIGHT, dialogMargin(parent));
    addTickingButtons(parent, layout, [list, changed](bool ticked) {
        for (unsigned int index = 0; index < list->GetCount(); ++index)
            list->Check(index, ticked);
        changed();
    });
    list->Bind(wxEVT_CHECKLISTBOX, [changed](wxCommandEvent &event) {
        changed();
        event.Skip();
    });
}

bool anyChecked(const wxCheckListBox *list) {
    for (unsigned int index = 0; index < list->GetCount(); ++index)
        if (list->IsChecked(index))
            return true;
    return false;
}

using dewarper::gui::CheckGroups;

struct OfferedSettings {
    wxString label;
    std::vector<std::pair<copy_setting::Setting, wxString>> settings;
};

std::vector<OfferedSettings> offeredSettings() {
    using namespace copy_setting;
    return {{_("Import"),
             {{PageMode, _("Page configuration mode (whole image)")},
              {CorrectionType, _("Correction type")},
              {Music, _("Content type")},
              {Crinkles, _("Crinkle correction")},
              {AnalysisSize, _("Maximum analysis dimension")},
              {Orientation, _("Orientation")}}},
            {_("Crop"),
             {{CropMode, _("Crop mode")},
              {CropMargin, _("Crop margin")},
              {CropBackground, _("Crop background")}}},
            {_("Export"),
             {{Rotation, _("Rotation")},
              {OutputScale, _("Output scale")},
              {HeightRatio, _("Height ratio")},
              {OutputWidth, _("Output width")}}}};
}

std::shared_ptr<CheckGroups> settingsChecklist(const std::vector<OfferedSettings> &offered,
                                               bool crop_mode) {
    std::vector<CheckGroups::Group> groups;
    for (const auto &[label, settings] : offered) {
        auto &group = groups.emplace_back();
        group.label = label;
        for (const auto &[setting, name] : settings)
            group.rows.push_back({name, crop_mode || setting != copy_setting::CropMode});
    }
    return std::make_shared<CheckGroups>(std::move(groups));
}

copy_setting::Fields tickedSettings(const std::vector<OfferedSettings> &offered,
                                    const CheckGroups &checklist) {
    copy_setting::Fields fields{};
    for (std::size_t group = 0; group < offered.size(); ++group)
        for (std::size_t row = 0; row < offered[group].settings.size(); ++row)
            fields[offered[group].settings[row].first] = checklist.groups()[group].rows[row].ticked;
    return fields;
}
} // namespace

bool EditorFrame::canCopySettings() const {
    if (!stateSettled() || !displayed_page_)
        return false;
    const auto &state = document_->state;
    return selectedPendingImage() ||
           (!state.images.empty() && *displayed_page_ == previewKey(state.current()));
}

EditorFrame::SettingsCopySource EditorFrame::settingsCopySource() {
    SettingsCopySource source{std::make_shared<SettingsCopy>()};
    auto &copy = *source.copy;
    copy.analysis = draftAnalysis(shownImportSettings());
    const auto &state = document_->state;
    CropSettings crop;
    if (const auto *pending = selectedPendingImage()) {
        source.waiting = pending->key();
        copy.rendering = importSettings(*pending).rendering;
        crop = pendingCrop(state, *pending);
    } else {
        const auto &current = state.current();
        copy.rendering = current.renderOptions(current.page);
        crop = currentCrop(state);
    }
    copy.crop_mode = crop.choice();
    return source;
}

void EditorFrame::applySettingsToImages() {
    enterAnalysisSize();
    applyExportSizing();
    applyCropMargin();
    finishCropEditing(true);
    if (!canCopySettings())
        return;
    SettingsCopySource source;
    try {
        source = settingsCopySource();
    } catch (const std::exception &error) {
        showError(engine::describe(error));
        return;
    }
    const bool custom_crop = source.copy->crop_mode == 3;
    const auto offered = offeredSettings();
    const auto settings = settingsChecklist(offered, !custom_crop);
    wxDialog dialog(this, wxID_ANY, _("Copy Settings to Other Pages"));
    const auto gap = [&dialog](int pixels) { return dewarper::gui::dipPixels(&dialog, pixels); };
    const int margin = dialogMargin(&dialog);
    auto *layout = new wxBoxSizer(wxVERTICAL);
    auto *description = new wxStaticText(
        &dialog, wxID_ANY,
        _("Copy settings of the current page to other pages. Choose the &settings to copy:"));
    description->Wrap(gap(390));
    layout->Add(description, 0, wxLEFT | wxRIGHT | wxTOP, margin);
    layout->AddSpacer(gap(8));
    layout->Add(dewarper::gui::createCheckTree(&dialog, wxSize(gap(390), gap(400)), settings), 1,
                wxEXPAND | wxLEFT | wxRIGHT, margin);
    wxButton *all = nullptr, *selected = nullptr;
    settings->changed = [&settings, &all, &selected] {
        const bool any = settings->anyTicked();
        all->Enable(any);
        selected->Enable(any);
    };
    addTickingButtons(&dialog, layout, [settings](bool ticked) { settings->tickAll(ticked); });
    const auto sidebar_selection = selectedSidebarPages();
    const bool use_sidebar_selection = sidebar_selection.size() > 1;
    auto *hint =
        new wxStaticText(&dialog, wxID_ANY, _("Changing settings resets manual corrections."));
    hint->Wrap(gap(390));
    layout->AddSpacer(gap(16));
    layout->Add(hint, 0, wxLEFT | wxRIGHT, margin);
    auto *buttons = new wxStdDialogButtonSizer;
    all = new wxButton(&dialog, wxID_OK, buttonLabel(_("Copy to &All")));
    selected = new wxButton(
        &dialog, wxID_NO,
        buttonLabel(use_sidebar_selection ? _("Copy to S&elected") : _(L"Copy to S&elected…")));
    buttons->SetAffirmativeButton(all);
    buttons->SetNegativeButton(selected);
    buttons->SetCancelButton(new wxButton(&dialog, wxID_CANCEL));
    arrangeDialogButtons(&dialog, buttons);
    all->SetDefault();
    layout->Add(buttons, 0, wxEXPAND | wxALL, margin);
    dialog.SetSizerAndFit(layout);
    selected->Bind(wxEVT_BUTTON, [&dialog](wxCommandEvent &) { dialog.EndModal(wxID_NO); });
    if (const int action = showSheet(dialog); action == wxID_OK || action == wxID_NO)
        chooseSettingsCopyTargets(source.copy, source.waiting, action == wxID_OK,
                                  tickedSettings(offered, *settings));
}

void EditorFrame::chooseSettingsCopyTargets(std::shared_ptr<SettingsCopy> copy,
                                            const std::optional<SourceKey> &waiting_source,
                                            bool all, const copy_setting::Fields &copied) {
    if (std::find(copied.begin(), copied.end(), true) == copied.end())
        return;
    copy->copied = copied;
    using Choice = dewarper::gui::SettingsCopyTarget;
    const auto &state = document_->state;
    std::vector<Choice> choices;
    for (std::size_t index = 0; index < state.images.size(); ++index) {
        const auto &image = *state.images[index].document;
        if (waiting_source && sourceKey(image) == *waiting_source)
            continue;
        for (std::size_t page = 0; page < image.pages.size(); ++page)
            if (waiting_source || index != state.active_image || page != state.current().page)
                choices.push_back({sourceKey(image), page, false});
    }
    for (const auto &pending : state.pending_images)
        if (!waiting_source || pending.key() != *waiting_source)
            choices.push_back({pending.key(), 0, true, !pending.inspected});
    const auto sidebar_position = [this](const Choice &choice) {
        const auto found =
            sidebar_order_.find({choice.source.first, choice.source.second, choice.page});
        return found == sidebar_order_.end() ? std::numeric_limits<std::size_t>::max()
                                             : found->second;
    };
    std::stable_sort(choices.begin(), choices.end(), [&](const Choice &a, const Choice &b) {
        return sidebar_position(a) < sidebar_position(b);
    });
    if (choices.empty()) {
        SetStatusText(_("Add another image to the project before applying settings to it."));
        return;
    }
    const auto sidebar_selection = selectedSidebarPages();
    const std::set<PreviewKey> highlighted(sidebar_selection.begin(), sidebar_selection.end());
    const auto is_highlighted = [&](const Choice &choice) {
        return highlighted.count({choice.source.first, choice.source.second, choice.page}) > 0;
    };
    std::vector<Choice> chosen;
    if (all)
        chosen = choices;
    else if (sidebar_selection.size() > 1) {
        for (const auto &choice : choices)
            if (is_highlighted(choice))
                chosen.push_back(choice);
    } else {
        const auto gap = [this](int pixels) { return dewarper::gui::dipPixels(this, pixels); };
        wxArrayString names;
        std::vector<wxString> corrected_names;
        for (const auto &choice : choices) {
            auto name = displayName(choice.source.first);
            std::size_t frames = 1, pages = 1;
            if (const auto *pending = choice.waiting ? pendingImage(choice.source) : nullptr)
                frames = pending->frame_count;
            for (const auto &image : state.images)
                if (!choice.waiting && sourceKey(*image.document) == choice.source) {
                    frames = engine::listedFrameCount(*image.document);
                    pages = image.document->pages.size();
                }
            if (frames > 1)
                name += wxS(" — ") + wxString::Format(_("TIFF page %zu"), choice.source.second + 1);
            if (pages == 2)
                name += wxS(" — ") + (choice.page == 0 ? wxGETTEXT_IN_CONTEXT("page of two", "A")
                                                       : wxGETTEXT_IN_CONTEXT("page of two", "B"));
            corrected_names.push_back(name);
            if (choice.waiting)
                name += wxS(" — ") + _("not yet corrected");
            names.Add(name);
        }
        wxDialog selection(this, wxID_ANY, _("Copy Settings to Selected Pages"));
        auto *selection_layout = new wxBoxSizer(wxVERTICAL);
        auto *message = new wxStaticText(&selection, wxID_ANY,
                                         _("Choose the &pages to receive the selected settings:"));
        const int margin = dialogMargin(&selection);
        selection_layout->Add(message, 0, wxLEFT | wxRIGHT | wxTOP, margin);
        selection_layout->AddSpacer(gap(8));
        auto *pages = new wxCheckListBox(&selection, wxID_ANY, wxDefaultPosition,
                                         wxSize(gap(390), gap(280)), names);
        for (std::size_t index = 0; index < choices.size(); ++index)
            pages->Check(static_cast<unsigned int>(index), is_highlighted(choices[index]));
        auto *selection_buttons = new wxStdDialogButtonSizer;
        auto *apply = new wxButton(&selection, wxID_OK, buttonLabel(_("&Copy")));
        selection_buttons->SetAffirmativeButton(apply);
        selection_buttons->SetCancelButton(new wxButton(&selection, wxID_CANCEL));
        arrangeDialogButtons(&selection, selection_buttons);
        apply->SetDefault();
        addChecklist(&selection, selection_layout, pages,
                     [pages, apply] { apply->Enable(anyChecked(pages)); });
        apply->Enable(anyChecked(pages));
        const auto current = sidebar_position(
            waiting_source ? Choice{*waiting_source, 0, true}
                           : Choice{sourceKey(*state.current().document), state.current().page});
        const auto next = static_cast<std::size_t>(
            std::find_if(choices.begin(), choices.end(),
                         [&](const Choice &choice) { return sidebar_position(choice) > current; }) -
            choices.begin());
        auto *following = new wxBoxSizer(wxHORIZONTAL);
        const auto add_following = [&](const wxString &label, std::size_t first, std::size_t step) {
            auto *button = new wxButton(&selection, wxID_ANY, buttonLabel(label));
            button->Enable(first < choices.size());
            button->Bind(wxEVT_BUTTON, [pages, apply, first, step](wxCommandEvent &) {
                for (unsigned int index = 0; index < pages->GetCount(); ++index)
                    pages->Check(index, index >= first && (index - first) % step == 0);
                apply->Enable(anyChecked(pages));
            });
            following->Add(button, 0, following->IsEmpty() ? 0 : wxLEFT, gap(8));
        };
        add_following(_("Select All &Following Pages"), next, 1);
        add_following(_("Select &Every Other Following Page"), next + 1, 2);
        selection_layout->AddSpacer(gap(8));
        selection_layout->Add(following, 0, wxLEFT | wxRIGHT, margin);
        selection_layout->Add(selection_buttons, 0, wxEXPAND | wxALL, margin);
        selection.SetSizerAndFit(selection_layout);
        std::vector<bool> marked;
        for (const auto &choice : choices)
            marked.push_back(choice.waiting);
        wxTimer corrections_watch;
        corrections_watch.Bind(wxEVT_TIMER, [&](wxTimerEvent &) {
            for (std::size_t index = 0; index < choices.size(); ++index)
                if (marked[index] && !pendingImage(choices[index].source)) {
                    const auto item = static_cast<unsigned int>(index);
                    const bool checked = pages->IsChecked(item);
                    pages->SetString(item, corrected_names[index]);
                    pages->Check(item, checked);
                    marked[index] = false;
                }
        });
        corrections_watch.Start(500);
        if (showSheet(selection) != wxID_OK)
            return;
        corrections_watch.Stop();
        for (std::size_t index = 0; index < choices.size(); ++index)
            if (pages->IsChecked(static_cast<unsigned int>(index)))
                chosen.push_back(choices[index]);
    }
    SettingsCopyRequest request{std::move(copy), std::move(chosen), waiting_source};
    if (busy_) {
        deferred_copies_.push_back(std::move(request));
        SetStatusText(_("The settings will be copied once the work under way ends."));
        return;
    }
    copySettings(std::move(request));
}

void EditorFrame::copyDeferredSettings() {
    if (busy_ || closing_)
        return;
    for (auto &request : std::exchange(deferred_copies_, {}))
        copySettings(std::move(request));
}

void EditorFrame::copySettings(SettingsCopyRequest request) {
    using namespace copy_setting;
    const auto resolved = dewarper::gui::resolveSettingsCopyTargets(
        document_->state, request.chosen, request.waiting_source);
    const auto &targets = resolved.pages;
    const auto &waiting = resolved.waiting;
    if (targets.empty() && waiting.empty())
        return;
    rememberState(_("Copy Settings"));
    const auto copy = std::move(request.copy);
    for (const auto &source : waiting) {
        auto *pending = pendingImage(source);
        if (!pending)
            continue;
        const bool restart = dewarper::gui::copyPendingSettings(document_->state, *pending, *copy);
        ++copy->pending;
        if (!restart)
            continue;
        const auto *running =
            tasks_.findWork(dewarper::gui::TaskKind::Correction, source.first, source.second);
        if (running && running->state == dewarper::gui::TaskState::Running) {
            auto replacement = *running;
            replacement.requeue = false;
            tasks_.removeIf(
                [id = running->id](const dewarper::gui::Task &task) { return task.id == id; });
            tasks_.add(std::move(replacement));
        }
    }
    if (copy->pending) {
        document_->Modify(true);
        queueImports();
        if (const auto *shown = selectedPendingImage();
            shown && std::find(waiting.begin(), waiting.end(), shown->key()) != waiting.end())
            updateSettings();
        if (targets.empty()) {
            SetStatusText(wxString::FromUTF8(dewarper::gui::settingsCopySummary(*copy).c_str()));
            return;
        }
    }
    for (const auto &[index, page] : targets)
        copy->chosen[sourceKey(*document_->state.images.at(index).document)].insert(page);
    for (const auto &[source, pages] : copy->chosen) {
        const auto image = findImage(document_->state, source);
        const bool whole = copy->copied[PageMode] &&
                           !engine::samePagesChoice(image->document->options, copy->analysis);
        std::vector<std::size_t> task_pages(pages.begin(), pages.end());
        if (whole)
            task_pages = {kWholeImage};
        for (const auto page : task_pages) {
            copy->started[{source, page}] = settingsCopyStart(document_->state, *image);
            document_->state.corrections.push_back(
                {dewarper::gui::newCorrectionId(), source, page, copy});
        }
    }
    document_->Modify(true);
    reconcileCorrections();
    SetStatusText(wxString::Format(wxPLURAL(L"Copying settings to %zu page…",
                                            L"Copying settings to %zu pages…", targets.size()),
                                   targets.size()));
    refreshSidebar();
    refreshEditor();
}
} // namespace dewarper::app
