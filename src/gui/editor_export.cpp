#include "editor_frame.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "default_settings.hpp"
#include "desktop_integration.hpp"
#include "dewarper/concurrency.hpp"
#include "dewarper/export_policy.hpp"
#include "dewarper/image_io.hpp"

#include <wx/wx.h>
#include <wx/msgdlg.h>
#include <wx/weakref.h>

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace dewarper::app {
bool EditorFrame::canExportCurrent() {
    if (image_list_->GetSelectedCount() > 1)
        return canExportPages(selectedSidebarPages());
    if (busy_)
        return false;
    if (selectedPendingImage())
        return document_->state.gui_state.value("export_despite_warnings", false);
    if (document_->state.images.empty() || !displayed_page_)
        return false;
    return *displayed_page_ == previewKey(document_->state.current());
}

bool EditorFrame::canExportAll() {
    return !busy_ && (!document_->state.images.empty() ||
                      (document_->state.gui_state.value("export_despite_warnings", false) &&
                       !document_->state.pending_images.empty()));
}

void EditorFrame::updateExportSelection() {
    const wxString label = buttonLabel(
        image_list_->GetSelectedCount() > 1 ? _("E&xport Selected Images") : _("E&xport Image"));
    if (export_label_->setLabel(label))
        settings_container_->Layout();
    export_button_->Enable(canExportCurrent());
}

bool EditorFrame::canExportPages(const std::vector<PreviewKey> &pages) const {
    if (busy_)
        return false;
    const bool recovery = document_->state.gui_state.value("export_despite_warnings", false);
    return std::any_of(pages.begin(), pages.end(), [&](const PreviewKey &key) {
        const auto source = sourceKey(key);
        return findImage(document_->state, source) != document_->state.images.end() ||
               (recovery && pendingImage(source));
    });
}

void EditorFrame::exportPages(const std::vector<PreviewKey> &pages) {
    if (!canExportPages(pages))
        return;
    std::set<SourceKey> images;
    for (const auto &key : pages)
        images.insert(sourceKey(key));
    exportImages(false, images);
}

void EditorFrame::changeExportDestination(ExportDestination destination) {
    if (!stateSettled() || projectExportDestination(document_->state) == destination)
        return;
    rememberState(_("Export Destination Change"));
    ++export_revision_;
    document_->state.gui_state["export_destination"] = static_cast<int>(destination);
    document_->Modify(true);
    refreshEditor();
    SetStatusText(_("Export destination updated."));
}

void EditorFrame::exportAllImages() { exportImages(true); }

void EditorFrame::exportImage() { exportPages(commandPages()); }

bool EditorFrame::exportLeavesOutWarnedImages(bool all_images,
                                              const std::set<SourceKey> &selection) {
    const auto &state = document_->state;
    if (state.gui_state.value("export_despite_warnings", false))
        return false;
    const auto wanted = [&](const SourceKey &source) {
        return all_images || selection.count(source);
    };
    for (const auto &image : state.images) {
        if (!wanted(sourceKey(*image.document)) || sourceIsMissing(image.document->source_path))
            continue;
        for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
            if (!image.pageEnabled(page))
                continue;
            try {
                if (!engine::processingWarnings(state, image, page).empty())
                    return true;
            } catch (const std::exception &) {
                return true;
            }
        }
    }
    return std::any_of(
        state.pending_images.begin(), state.pending_images.end(), [&](const PendingImage &image) {
            return image.enabled && wanted(image.key()) && !sourceIsMissing(image.source) &&
                   failed_imports_.count(image.key());
        });
}

void EditorFrame::exportImages(bool all_images, const std::set<SourceKey> &selection) {
    if (busy_ || (document_->state.images.empty() && document_->state.pending_images.empty()))
        return;
    settleEdits();
    applyTypedFields();
    bool despite_warnings = false;
    if ((all_images || selection.size() > 1) &&
        exportLeavesOutWarnedImages(all_images, selection)) {
#ifdef __WXOSX__
        const long icon = wxICON_NONE;
#else
        const long icon = wxICON_WARNING;
#endif
        wxMessageDialog dialog(this, _("Not all images selected will be exported due to warnings."),
                               "Dewarper", wxOK | wxCANCEL | wxCANCEL_DEFAULT | icon);
        dialog.SetExtendedMessage(
            _("Please cancel and review warnings or choose to export anyway."));
        dialog.SetOKCancelLabels(buttonLabel(_("Export &Anyway")), _("Cancel"));
        if (showSheet(dialog) != wxID_OK || busy_)
            return;
        despite_warnings = true;
    }
    if (projectExportDestination(document_->state) == ExportDestination::SelectedFolder &&
        document_->state.output_directory.empty()) {
        wxDirDialog dialog(this, _("Choose Export Folder"));
        if (showSheet(dialog) != wxID_OK || busy_)
            return;
        rememberState(_("Export Folder Change"));
        document_->state.output_directory = filePath(dialog.GetPath());
        output_directory_->SetPath(dialog.GetPath());
        document_->Modify(true);
    }
    syncProjectLocations();
    auto batch = std::make_shared<ExportBatch>();
    batch->all_images = all_images;
    batch->despite_warnings = despite_warnings;
    if (selection.size() > 1)
        batch->selection = selection;
    else if (!all_images) {
        if (!selection.empty())
            batch->image = *selection.begin();
        else if (!displayed_page_)
            return;
        else
            batch->image = sourceKey(*displayed_page_);
    }
    export_batches_.push_back(batch);
    dewarper::gui::prepareNotifications();
    if (show_exports_button_->IsShown()) {
        show_exports_button_->Hide();
        layoutStatusArea();
    }
    batch->priority = batch->image ? kUrgentTask : kSelectedTask;
    dewarper::gui::Task waiting;
    waiting.kind = dewarper::gui::TaskKind::Export;
    if (batch->image) {
        waiting.source = batch->image->first;
        waiting.frame = batch->image->second;
    }
    waiting.images = batch->selection;
    waiting.priority = batch->priority;
    waiting.requested = true;
    waiting.batch = batch;
    waiting.after_corrections = true;
    if (!deferred_imports_.empty() || tasks_.awaitsCorrections(waiting)) {
        tasks_.add(std::move(waiting));
        SetStatusText(
            tasks_.paused()
                ? _("The export will start when the queue is resumed and its corrections finish.")
                : _("The export will start when the queued corrections finish."));
        pumpTasks();
        refreshEditor();
        return;
    }
    planExportBatch(batch);
}

void EditorFrame::planExportBatch(const std::shared_ptr<ExportBatch> &batch) {
    if (closing_)
        return;
    if (plan_channel_) {
        plans_waiting_.push_back(batch);
        return;
    }
    const auto image = batch->image;
    const auto selection = batch->selection;
    const auto wanted = [image, selection](const SourceKey &source) {
        return (!image || *image == source) && (selection.empty() || selection.count(source));
    };
    std::set<SourceKey> queued;
    for (const auto &task : tasks_.tasks())
        if (task.kind == dewarper::gui::TaskKind::Export && task.active() &&
            !task.after_corrections)
            queued.insert({task.source, task.frame});
    tasks_.removeIf([&](const dewarper::gui::Task &task) {
        return task.kind == dewarper::gui::TaskKind::Export && !task.active() &&
               !task.after_corrections && wanted({task.source, task.frame});
    });
    batch->all_images = batch->all_images && queued.empty();
    batch->project = document_->state;
    if (batch->despite_warnings)
        batch->project.gui_state["export_despite_warnings"] = true;
    for (auto &image : batch->project.images)
        for (std::size_t page = 0; page < image.document->pages.size(); ++page)
            image.renderOptions(page).synthesize_paper = synthesize_paper_preference;
    if (!dewarper::gui::diagnosticsEnabled())
        batch->project.diagnostics_directory.clear();
    if (queued.empty())
        export_names_.reset();
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    plan_channel_ = channel;
    SetStatusText(_(L"Preparing the export…"));
    updateProgress();
    auto plan = std::make_shared<engine::ExportPlan>();
    try {
        application().jobs().launch(channel, [this, channel, batch, plan, wanted, queued,
                                              names = export_names_] {
            const engine::WorkPriorityScope priority(engine::WorkPriority::Background);
            std::vector<ReportedWarning> warnings;
            std::optional<engine::WriteError::Reason> failure;
            engine::Message error;
            engine::PipelineCallbacks callbacks;
            callbacks.cancelled = [channel] { return channel->isCancelled(); };
            std::optional<SourceKey> planned;
            callbacks.warning = [&](const engine::Message &warning) {
                warnings.push_back({warning, planned ? std::optional<WarnedImage>(
                                                           WarnedImage{*planned, std::nullopt})
                                                     : std::nullopt});
            };
            try {
                *plan = engine::planExport(
                    batch->project,
                    [&](const SourceKey &source) {
                        planned = source;
                        return wanted(source) && !queued.count(source);
                    },
                    callbacks, names);
                plan->gpu = gpu_exports;
            } catch (const engine::OperationCancelled &) {
                return;
            } catch (const engine::WriteError &write_error) {
                failure = write_error.reason();
                error = write_error.message();
            } catch (const std::exception &plan_error) {
                error = engine::describe(plan_error);
            }
            postUiCall(channel,
                       [this, batch, plan, queued_none = queued.empty(), warnings, failure, error] {
                           batch->plan = std::move(*plan);
                           exportPlanned(batch, queued_none, warnings, failure, error);
                       });
        });
    } catch (const std::exception &error) {
        postUiCall(channel, [this, batch, queued_none = queued.empty(),
                             message = engine::Message("Could not start export planning: %s",
                                                       engine::describe(error))] {
            exportPlanned(batch, queued_none, {}, std::nullopt, message);
        });
    }
}

void EditorFrame::exportPlanned(const std::shared_ptr<ExportBatch> &batch, bool queued_none,
                                const std::vector<ReportedWarning> &warnings,
                                std::optional<engine::WriteError::Reason> failure,
                                const engine::Message &error) {
    plan_channel_.reset();
    const auto next = [this] {
        updateProgress();
        if (plans_waiting_.empty())
            return;
        auto batch = plans_waiting_.front();
        plans_waiting_.pop_front();
        planExportBatch(batch);
    };
    if (failure) {
        showExportStopped(*failure, error);
        return next();
    }
    if (!error.empty()) {
        showError(error);
        return next();
    }
    export_names_ = batch->plan.names;
    recordWarnings(warnings);
    batch->skipped = batch->plan.skipped;
    if (batch->plan.jobs.empty()) {
        SetStatusText(queued_none ? displayText(engine::exportSummary(0, batch->skipped, {}).line())
                                  : _("Already in the queue for export."));
        refreshTaskViews();
        return next();
    }
    for (std::size_t index = 0; index < batch->plan.jobs.size(); ++index) {
        const auto &job = batch->plan.jobs[index];
        dewarper::gui::Task task;
        task.kind = dewarper::gui::TaskKind::Export;
        task.source = job.image ? job.image->document->source_path : job.pending->source;
        task.frame = job.image ? job.image->document->source_frame : job.pending->frame;
        task.page = index;
        task.batch = batch;
        task.priority = batch->priority;
        task.requested = true;
        tasks_.add(std::move(task));
    }
    batch->remaining = batch->plan.jobs.size();
    SetStatusText(wxString::Format(
        wxPLURAL(L"Exporting %zu image…", L"Exporting %zu images…", batch->remaining),
        batch->remaining));
    pumpTasks();
    refreshEditor();
    next();
}

bool EditorFrame::exportActive() const {
    return plan_channel_ || !plans_waiting_.empty() ||
           std::any_of(tasks_.tasks().begin(), tasks_.tasks().end(), [](const auto &task) {
               return task.kind == dewarper::gui::TaskKind::Export && task.active();
           });
}

void EditorFrame::releaseExportNames() {
    std::vector<std::shared_ptr<engine::ExportNames>> names;
    if (export_names_)
        names.push_back(std::move(export_names_));
    for (const auto &batch : export_batches_)
        if (batch->plan.names)
            names.push_back(std::move(batch->plan.names));
    if (names.empty())
        return;
    try {
        application().jobs().launch(std::make_shared<dewarper::gui::WorkerChannel>(this),
                                    [names = std::move(names)]() mutable { names.clear(); });
    } catch (const std::exception &) {
    }
}

void EditorFrame::releaseExportBatches() {
    if (!export_names_ && export_batches_.empty())
        return;
    try {
        application().jobs().launch(
            std::make_shared<dewarper::gui::WorkerChannel>(this),
            [names = std::move(export_names_), batches = std::move(export_batches_)]() mutable {
                names.reset();
                batches.clear();
            });
    } catch (const std::exception &) {
    }
    export_names_.reset();
    export_batches_.clear();
}

std::function<void()>
EditorFrame::exportTaskWork(const dewarper::gui::Task &task,
                            std::shared_ptr<dewarper::gui::WorkerChannel> channel) {
    auto batch = std::get<std::shared_ptr<ExportBatch>>(task.batch);
    const auto index = task.page;
    const bool retry = batch->retry_jobs.erase(index) != 0;
    return [channel, batch, index, retry, previews = document_->state.previews] {
        engine::PipelineCallbacks callbacks;
        callbacks.cancelled = [channel] { return channel->isCancelled(); };
        std::vector<engine::Message> warnings;
        callbacks.warning = [&warnings](const engine::Message &warning) {
            warnings.push_back(warning);
        };
        const auto &job = batch->plan.jobs.at(index);
        const auto key = job.image ? sourceKey(*job.image->document) : job.pending->key();
        const auto keepPlans = [&] {
            if (job.image)
                for (std::size_t page = 0; page < job.image->document->pages.size(); ++page)
                    if (job.image->pageEnabled(page))
                        previews->keepPlan(job.image->document, page,
                                           job.image->renderOptions(page), callbacks);
        };
        keepPlans();
        engine::ExportOutcome outcome;
        if (!retry)
            outcome = engine::exportPlannedImage(batch->project, batch->plan, job, callbacks);
        else {
            try {
                auto plan = engine::planExport(
                    batch->project, [&](const SourceKey &source) { return source == key; },
                    callbacks, batch->plan.names);
                plan.gpu = batch->plan.gpu;
                if (plan.jobs.empty())
                    outcome.skipped = true;
                else
                    outcome = engine::exportPlannedImage(batch->project, plan, plan.jobs.front(),
                                                         callbacks);
            } catch (const engine::WriteError &error) {
                outcome.skipped = true;
                outcome.write_failure = error.reason();
                outcome.write_message = error.message();
            }
        }
        if (outcome.too_large)
            warnings.push_back(
                engine::Message::fromTable(engine::export_too_large_message).about(job.name()));
        if (!outcome.cancelled)
            keepPlans();
        batch->record(outcome, key, job.name(), warnings);
        if (outcome.cancelled)
            throw engine::OperationCancelled();
    };
}

void EditorFrame::exportTaskEnded(const dewarper::gui::TaskBatch &batch_pointer, bool final_end,
                                  TaskEnd::Outcome outcome, const SourceKey &image,
                                  const engine::Message &error) {
    auto &batch = *std::get<std::shared_ptr<ExportBatch>>(batch_pointer);
    auto notices = batch.takeNotices();
    const auto &failure = notices.failure;
    const auto &failure_message = notices.message;
    std::vector<ReportedWarning> warnings;
    for (const auto &[source, warning] : notices.warnings)
        warnings.push_back({warning, WarnedImage{source, std::nullopt}});
    recordWarnings(warnings);
    if (failure) {
        std::vector<std::uint64_t> queued, running;
        std::vector<ReportedWarning> not_exported;
        for (const auto &task : tasks_.tasks())
            if (task.batch == batch_pointer && task.active()) {
                if (task.state != dewarper::gui::TaskState::Queued) {
                    running.push_back(task.id);
                    continue;
                }
                queued.push_back(task.id);
                not_exported.push_back({engine::Message("not exported, since the export stopped "
                                                        "when a file could not be written.")
                                            .about(task.source.filename().u8string()),
                                        WarnedImage{{task.source, task.frame}, std::nullopt}});
            }
        for (const auto id : running)
            tasks_.cancel(id);
        for (const auto id : queued) {
            tasks_.cancel(id);
            if (batch.remaining)
                --batch.remaining;
        }
        {
            std::lock_guard<std::mutex> lock(batch.mutex);
            batch.skipped += queued.size();
        }
        recordWarnings(not_exported);
        CallAfter([this, reason = *failure, failure_message] {
            showExportStopped(reason, failure_message);
        });
    }
    if (!final_end)
        return;
    const auto name = image.first.filename().u8string();
    if (outcome == TaskEnd::Outcome::Failed)
        recordWarning(engine::Message("export failed: %s", error).about(name),
                      WarnedImage{image, std::nullopt});
    else if (outcome == TaskEnd::Outcome::Stopped && !name.empty())
        recordWarning(_("its export stopped before all requested pages were exported."),
                      displayText(name), {}, WarnedImage{image, std::nullopt});
    if (!batch.finishTask(outcome))
        return;
    std::lock_guard<std::mutex> lock(batch.mutex);
    if (batch.completelyExported())
        exported_all_successfully_ = true;
    last_exports_ = batch.files;
    show_exports_button_->Show(!last_exports_.empty());
    layoutStatusArea();
    SetStatusText(
        displayText(engine::exportSummary(batch.pages, batch.skipped, batch.files).line()));
    notifyExportEnded(batch);
}

void EditorFrame::notifyExportEnded(const ExportBatch &batch) {
    if (activeWindow())
        return;
#ifdef __WXMSW__
    const wxString title = batch.stopped_for_failure ? _("Export stopped") : _("Export finished");
#else
    const wxString title = batch.stopped_for_failure ? _("Export Stopped") : _("Export Finished");
#endif
    wxWeakRef<EditorFrame> frame(this);
    dewarper::gui::postNotification(
        title, projectName(*document_),
        displayText(engine::exportSummary(batch.pages, batch.skipped, batch.files).line()),
        [frame] {
            if (!frame)
                return;
            if (frame->IsIconized())
                frame->Iconize(false);
            frame->Raise();
        });
}
} // namespace dewarper::app
