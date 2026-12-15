#include "editor_frame.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "default_settings.hpp"
#include "macos_window.hpp"
#include "project_recovery.hpp"
#include "source_availability.hpp"
#include "dewarper/concurrency.hpp"
#include "dewarper/image_io.hpp"

#include <wx/wx.h>
#include <wx/config.h>
#include <wx/filedlg.h>
#include <wx/filename.h>
#include <wx/msgdlg.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace dewarper::app {
namespace {
void releaseOwnedPixels(EditorState &state) {
    std::map<const engine::Document *, long> references;
    std::vector<std::shared_ptr<engine::Document> *> documents;
    const auto visit = [&](std::shared_ptr<engine::Document> &document) {
        if (document && !document->pixel_store) {
            ++references[document.get()];
            documents.push_back(&document);
        }
    };
    for (auto &image : state.images) {
        visit(image.document);
        for (auto *mode : {&image.one_page, &image.two_page, &image.manual_pages})
            if (*mode)
                visit((*mode)->document);
    }
    for (auto *slot : documents) {
        auto &document = *slot;
        if (!document->pixel_store && document.use_count() == references[document.get()])
            engine::releasePixels(*document);
    }
}
} // namespace

void EditorFrame::rememberState(const wxString &action) {
    history_.record(document_->state, action);
}

void EditorFrame::clearHistory() { history_.clear(); }

void EditorFrame::documentModified(bool modified) {
    if (!modified)
        history_.markSaved();
    else if (!restoring_history_) {
        history_.changedOutsideHistory();
        for (auto &capture : save_captures_)
            if (capture->state == history_.marker())
                capture->left_behind = true;
    }
    if (!modified && !restoring_history_)
        saved_at_ = std::chrono::steady_clock::now();
    updateShutdownBlockReason();
    if (modified) {
        ++modifications_;
        scheduleRecovery();
    } else
        removeRecovery();
}

fs::path EditorFrame::newRecoveryFile() {
    static std::uint64_t files = 0;
    return application().recovery().file("project-" + std::to_string(++files));
}

void EditorFrame::scheduleRecovery() {
    using namespace std::chrono_literals;
    if (closing_ || recovery_file_.empty())
        return;
    if (recovery_writes_.failures() && recovery_timer_.IsRunning())
        return;
    const auto now = std::chrono::steady_clock::now();
    if (!recovery_timer_.IsRunning())
        recovery_pending_since_ = now;
    else if (now - recovery_pending_since_ > 55s)
        return;
    recovery_timer_.StartOnce(5000);
}

void EditorFrame::writeRecovery() {
    if (closing_ || loading_project_ || recovery_file_.empty() || !document_->IsModified() ||
        !recovery_writes_.ready(modifications_))
        return;
    const auto ticket = *recovery_writes_.begin(modifications_);
    recovery_written_ = true;
    try {
        auto state = std::make_shared<const EditorState>(snapshot());
        const auto about = dewarper::gui::recoveryAbout(
            document_->GetDocumentSaved() ? filePath(document_->GetFilename()) : fs::path(),
            document_->GetDocumentSaved() ? utf8(projectName(*document_))
                                          : std::string(wxTRANSLATE("Untitled")));
        writer_.enqueueRecovery(
            [this, channel = write_channel_, state, file = recovery_file_, about, ticket] {
                bool saved = false;
                std::string error;
                try {
                    engine::saveProject(file, *state);
                    auto described = file;
                    engine::writeFileWhole(described.replace_extension(".json"), about.dump());
                    saved = true;
                } catch (const std::exception &failure) {
                    error = engine::describe(failure).line();
                }
                postUiCall(channel,
                           [this, ticket, saved, error] { recoveryEnded(ticket, saved, error); });
            });
    } catch (const std::exception &failure) {
        recoveryEnded(ticket, false, engine::describe(failure).line());
    }
}

void EditorFrame::recoveryEnded(dewarper::gui::RecoveryWriteState::Ticket ticket, bool saved,
                                const std::string &error) {
    if (!recovery_writes_.finish(ticket, saved) || closing_ || !document_->IsModified())
        return;
    if (saved) {
        if (recovery_writes_.ready(modifications_))
            scheduleRecovery();
    } else {
        if (recovery_writes_.failures() == 1)
            recordWarning(wxString::Format(
                _("Recovery could not be saved; Dewarper will retry: %s"), displayText(error)));
        recovery_timer_.StartOnce(recovery_writes_.retryDelayMilliseconds());
    }
}

void EditorFrame::removeRecovery() {
    recovery_timer_.Stop();
    if (recovering_)
        return;
    recovery_writes_.discard(modifications_);
    if (!std::exchange(recovery_written_, false))
        return;
    writer_.enqueue([file = recovery_file_] {
        std::error_code ignored;
        auto described = file;
        std::filesystem::remove(file, ignored);
        std::filesystem::remove(described.replace_extension(".json"), ignored);
    });
}

void EditorFrame::openDialog() {
#ifdef __WXOSX__
    if (!document_->GetDocumentSaved() && !document_->IsModified() &&
        document_->state.images.empty() && document_->state.pending_images.empty()) {
        if (const auto paths = dewarper::gui::chooseOpenFiles(
                this, document_->presenting_dialog, _("Open Photographs or Dewarper Projects"),
                wxString()))
            application().openFilesInto(this, *paths);
        return;
    }
#endif
    application().openDialog(this);
}

int EditorFrame::showSheet(wxDialog &dialog) {
    return showDocumentDialog(dialog, document_->presenting_dialog);
}

void EditorFrame::run(Job job, bool mark_modified,
                      std::shared_ptr<dewarper::gui::WorkerChannel> channel) {
    settleEdits();
    if (busy_)
        return;
    cancelControlPreview();
    discardEditingPreview();
    worker_channel_->disconnect();
    if (!channel)
        channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    worker_channel_ = channel;
    busy_ = true;
    mark_modified_ = mark_modified;
    const WorkerResult::Revision started{settings_revision_, export_revision_, crop_revision_};
    for (const auto &[source, preview_channel] : crop_preview_channels_)
        preview_channel->disconnect();
    crop_preview_channels_.clear();
    stopDisplayedPageRender();
    SetStatusText(_(L"Working…"));
    canvas_->setLoading(true);
    refreshEditor();
    try {
        application().jobs().launch(channel, [channel, started, job = std::move(job)] {
            const engine::WorkPriorityScope priority(engine::WorkPriority::Display);
            auto result = std::make_shared<WorkerResult>();
            JobCallbacks callbacks;
            callbacks.interactive = true;
            callbacks.cancelled = [channel] { return channel->isCancelled(); };
            callbacks.progress = [channel](const engine::Message &message) {
                auto event = std::make_unique<wxThreadEvent>(wxEVT_THREAD, kWorkerProgress);
                event->SetString(displayText(message.line()));
                channel->post(std::move(event));
            };
            std::mutex warnings_mutex;
            std::vector<ReportedWarning> warnings;
            callbacks.image_warning = [&](const ReportedWarning &warning) {
                std::lock_guard<std::mutex> lock(warnings_mutex);
                if (std::find(warnings.begin(), warnings.end(), warning) == warnings.end())
                    warnings.push_back(warning);
            };
            callbacks.warning = [report = callbacks.image_warning](const engine::Message &warning) {
                report({warning, std::nullopt});
            };
            try {
                *result = job(callbacks);
                releaseOwnedPixels(result->state);
                if (channel->isCancelled()) {
                    result->outcome = WorkerResult::Outcome::Cancelled;
                    result->error = engine::Message("Canceled.");
                }
            } catch (const engine::OperationCancelled &) {
                result->outcome = WorkerResult::Outcome::Cancelled;
                result->error = engine::Message("Canceled.");
            } catch (const std::exception &error) {
                result->outcome = WorkerResult::Outcome::Failed;
                result->error = engine::describe(error);
                result->newer_project = dynamic_cast<const engine::NewerProject *>(&error);
            } catch (...) {
                result->outcome = WorkerResult::Outcome::Failed;
                result->error = engine::Message("Unexpected processing error.");
            }
            result->started = started;
            for (auto &warning : warnings)
                if (std::find(result->warnings.begin(), result->warnings.end(), warning) ==
                    result->warnings.end())
                    result->warnings.push_back(std::move(warning));
            postPayload(channel, kWorkerFinished, result);
        });
    } catch (const std::exception &error) {
        auto result = std::make_shared<WorkerResult>();
        result->started = started;
        result->outcome = WorkerResult::Outcome::Failed;
        result->error = engine::Message("Could not start processing: %s", engine::describe(error));
        postPayload(channel, kWorkerFinished, result);
    }
}

void EditorFrame::applyDeferredImports() {
    if (busy_ || closing_)
        return;
    deferred_sources_.clear();
    for (const auto &update : std::exchange(deferred_imports_, {})) {
        if (update->kind == ImportUpdate::Kind::Inspected)
            applyInspection(*update);
        else
            mergeCorrectedImport(*update);
    }
    pumpTasks();
}

void EditorFrame::finished(wxThreadEvent &event) {
    if (!worker_channel_->accepts(event))
        return;
    auto &state = document_->state;
    busy_ = false;
    canvas_->setLoading(false);
    const bool was_loading_project = std::exchange(loading_project_, false);
    if (was_loading_project)
        exported_all_successfully_ = false;
    const bool was_unlisted_project = std::exchange(loading_unlisted_project_, false);
    const bool was_reverting = std::exchange(reverting_, false);
    bool refresh_crop = false, recrop = false;
    const auto result = event.GetPayload<std::shared_ptr<WorkerResult>>();
    if (result->outcome != WorkerResult::Outcome::Done) {
        jobFailed(*result, was_loading_project, was_unlisted_project, was_reverting);
        return;
    }
    if (was_loading_project)
        number_edits_.clear();
    if (result->missing_sources)
        missing_sources_ = *result->missing_sources;
    if (was_loading_project)
        unchecked_sources_ = result->unchecked_sources;
    if (result->replace_state || !result->state.images.empty() ||
        !result->state.pending_images.empty()) {
        auto previous = std::exchange(state, result->state);
        if (!state.layer_crops) {
            engine::setLayerCrops(state, true);
            recrop = true;
        }
        refresh_crop = replayEditsSince(*result, std::move(previous));
        std::set<SourceKey> held;
        for (const auto &image : state.images)
            held.insert(sourceKey(*image.document));
        for (const auto &image : state.pending_images)
            held.insert(image.key());
        tasks_.removeIf([&](const dewarper::gui::Task &task) {
            return task.kind != dewarper::gui::TaskKind::Export &&
                   !held.count({task.source, task.frame});
        });
        if (was_reverting) {
            cached_previews_.clear();
            cached_thumbnails_.clear();
            prepared_page_previews_.clear();
            pending_quality_pages_.clear();
            photograph_thumbnails_.clear();
            source_previews_.clear();
            source_preview_seen_.clear();
        }
        for (const auto &key : result->invalidated_previews)
            forgetPreviews(key);
        publishJobPreview(*result, was_loading_project);
        reconcileCorrections();
        if (was_reverting) {
            clearHistory();
            document_->Modify(false);
        } else
            document_->Modify(mark_modified_ || document_->IsModified());
    }
    if (was_loading_project && recovering_) {
        const auto recovered = *std::exchange(recovering_, std::nullopt);
        if (!recovered.original.empty()) {
            document_->SetFilename(displayPath(recovered.original), true);
            document_->SetDocumentSaved(true);
            SetRepresentedFilename(displayPath(recovered.original));
            if (auto *view = document_->GetFirstView())
                view->OnChangeFilename();
        }
        result->message =
            engine::Message("Restored the unsaved changes of “%s”.", recoveredName(recovered.name));
    }
    applyDeferredImports();
    const auto reviewed_since = [&state](const ReportedWarning &warning) {
        if (!warning.image || !warning.image->page ||
            !engine::isCropReviewWarning(warning.message.english()))
            return false;
        const auto index = state.imageOf(warning.image->source);
        if (!index)
            return false;
        const auto &image = state.images[*index];
        const auto page = *warning.image->page;
        return page < image.document->pages.size() &&
               engine::cropReviewed(state, cropModeKey(image, page));
    };
    std::vector<ReportedWarning> warnings;
    for (const auto &warning : result->warnings)
        if (!reviewed_since(warning))
            warnings.push_back(warning);
    recordWarnings(warnings);
    SetStatusText(result->message.empty() ? _("Ready.") : displayText(result->message.text()));
    if (result->exported_files) {
        last_exports_ = *result->exported_files;
        show_exports_button_->Show(!last_exports_.empty());
        layoutStatusArea();
    }
    updateSettings();
    refreshEditor();
    if (!result->added_points.empty())
        canvas_->selectFirstOf(result->added_points);
    if (selectedPendingImage())
        refreshPendingPreview();
    if (result->resume_imports && !state.pending_images.empty() && !worker_channel_->isCancelled())
        queueImports();
    if (was_loading_project || !result->invalidated_previews.empty())
        queuePreviews();
    if (recrop)
        renderPagesAgain();
    if (refresh_crop && !selectedPendingImage()) {
        editPendingCustomCrop();
        refreshCropPreview();
    }
    if (result->relocations && !result->relocations->empty()) {
        history_.forEachSnapshot(
            [&](EditorState &entry) { relocateEditorState(entry, *result->relocations); });
        const auto relocate = [&](SourceKey &key) {
            for (const auto &relocation : *result->relocations)
                if (key.first == relocation.from)
                    key.first = relocation.to;
        };
        for (auto &request : deferred_copies_) {
            for (auto &choice : request.chosen)
                relocate(choice.source);
            if (request.waiting_source)
                relocate(*request.waiting_source);
        }
        relocateWarnings(*result->relocations);
        if (!state.images.empty() && !selectedPendingImage()) {
            displayed_page_ = previewKey(state.current());
            refreshCropPreview();
        }
        queuePreviews();
        queueImports();
    }
    refreshSidebar();
    updateCorrectPanel();
    if (was_loading_project) {
        if (unchecked_sources_.empty() && !missing_sources_.empty())
            CallAfter([this] { askToLocateSources(); });
        else
            checkRemainingSources();
    }
    copyDeferredSettings();
}

void EditorFrame::jobFailed(const WorkerResult &result, bool was_loading_project,
                            bool was_unlisted_project, bool was_reverting) {
    const auto &state = document_->state;
    const auto recovered =
        was_loading_project ? std::exchange(recovering_, std::nullopt) : std::nullopt;
    if (recovered) {
        recovery_writes_.discard(modifications_);
        recovery_file_ = newRecoveryFile();
        recovery_written_ = false;
    }
    const wxString project_name = recovered ? displayText(recoveredName(recovered->name).text())
                                            : displayName(filePath(document_->GetFilename()));
    if (was_reverting) {
        queueImports();
        queuePreviews();
    }
    if (was_loading_project && !was_reverting) {
        if (was_unlisted_project && !worker_channel_->isCancelled()) {
            auto &manager = *document_->GetDocumentManager();
            if (const auto index = recentProjectIndex(manager, document_->GetFilename())) {
                manager.RemoveFileFromHistory(*index);
                application().recentProjectsChanged();
            }
        }
        document_->SetFilename(wxEmptyString, true);
        document_->SetDocumentSaved(false);
        document_->SetTitle(_("Untitled"));
        SetRepresentedFilename(wxEmptyString);
        if (auto *view = document_->GetFirstView())
            view->OnChangeFilename();
        document_->Modify(false);
    }
    if (!state.images.empty() && !selectedPendingImage()) {
        displayed_page_ = previewKey(state.current());
        const auto preview = cached_previews_.find(*displayed_page_);
        if (preview != cached_previews_.end()) {
            canvas_->setPreview(preview->second);
            if (!displaySized(preview->second))
                renderDisplayedPage();
        }
    }
    updateSettings();
    refreshEditor();
    const bool cancelled = worker_channel_->isCancelled();
    if (cancelled)
        SetStatusText(was_reverting         ? _("Reverting was canceled.")
                      : was_loading_project ? _("Opening the project was canceled.")
                                            : _("Canceled. Completed corrections are preserved."));
    else if (was_loading_project) {
#ifdef __WXOSX__
        const wxString revert_failed = _(L"The document “%s” could not be reverted.");
#else
        const wxString revert_failed = _(L"The project “%s” could not be reverted.");
#endif
        showWriteAlert(
            wxString::Format(was_reverting ? revert_failed
                             : recovered ? _(L"The unsaved changes of “%s” could not be restored.")
                                         : _(L"The project “%s” could not be opened."),
                             project_name),
            displayText(result.error.line()), result.newer_project);
    } else
        showError(result.error);
    applyDeferredImports();
    copyDeferredSettings();
    if (was_loading_project && !was_reverting && !cancelled && waiting_alerts_.empty() &&
        state.images.empty() && state.pending_images.empty()) {
#ifndef __WXOSX__
        if (application().manager()->GetDocuments().GetCount() == 1)
            application().parentFrame()->Show();
#endif
        Close();
    }
}

bool EditorFrame::replayEditsSince(const WorkerResult &result, EditorState previous) {
    auto &state = document_->state;
    const auto &started = result.started;
    auto newer_drafts = std::move(previous.drafts);
    if (export_revision_ != started.exporting) {
        state.output_directory = previous.output_directory;
        state.gui_state["export_destination"] =
            static_cast<int>(projectExportDestination(previous));
        state.gui_state["overwrite_existing"] =
            previous.gui_state.value("overwrite_existing", false);
        state.gui_state["export_despite_warnings"] =
            previous.gui_state.value("export_despite_warnings", false);
    }
    bool refresh_crop = false;
    for (const auto &[key, change] : export_geometry_changes_)
        if (change.first > started.exporting)
            refresh_crop = applyExportGeometryByKey(state, key, change.second) || refresh_crop;
    if (export_revision_ != started.exporting && !newer_drafts.empty())
        state.drafts = newer_drafts;
    for (const auto &[key, change] : crop_changes_) {
        if (change.first > started.crop)
            refresh_crop = applyCropByKey(state, key, change.second) || refresh_crop;
    }
    for (const auto &[key, revision] : crop_reviews_)
        if (revision > started.crop)
            engine::markCropReviewed(state, key);
    if (settings_revision_ != started.settings) {
        state.drafts = newer_drafts;
        state.diagnostics_directory = previous.diagnostics_directory;
    }
    return refresh_crop;
}

void EditorFrame::publishJobPreview(const WorkerResult &result, bool loaded) {
    const auto &state = document_->state;
    for (const auto &[key, preview] : result.sidebar_previews)
        storePreview(key, preview);
    const bool waiting_shown = selectedPendingImage() != nullptr;
    if (state.images.empty() && !waiting_shown) {
        displayed_page_.reset();
        PreparedPreview preview;
        if (!state.pending_images.empty()) {
            const auto &pending = state.pending_images.front();
            displayed_page_ = PreviewKey{pending.source, pending.frame, 0};
            const auto found = cached_previews_.find(*displayed_page_);
            if (found != cached_previews_.end())
                preview = found->second;
        }
        canvas_->setPreview(preview);
    }
    if (!result.preview.bgr.empty() && waiting_shown)
        storePreview(previewKey(state.current()), result.preview);
    else if (!result.preview.bgr.empty()) {
        canvas_->setPreview(result.preview);
        displayed_page_ = previewKey(state.current());
        storePreview(*displayed_page_, result.preview);
    } else if (!waiting_shown && !state.images.empty() && !result.selected_pending_page &&
               (loaded || sourceIsMissing(state.current().document->source_path))) {
        canvas_->setPreview({});
        displayed_page_ = previewKey(state.current());
    }
    if (result.selected_pending_page) {
        displayed_page_ = result.selected_pending_page;
        canvas_->setPreview({});
    }
}

namespace {
EditorState loadEditorProject(const fs::path &path, const fs::path &cache_project,
                              const engine::SettingDefaults &defaults,
                              const engine::PipelineCallbacks &callbacks) {
#ifdef __WXOSX__
    dewarper::gui::preflightProjectOpenAccess(path, cache_project, callbacks);
#endif
    auto previews = std::make_shared<dewarper::gui::PreviewContext>();
    previews->setImageFormat(cached_image_format_preference);
    previews->setProject(cache_project, preview_cache_alongside_preference);
    const auto store = previews->disk;
    const engine::ProjectValidationCache validation{
        [store](const std::string &identity) { return store->readMetadata(identity); },
        [store](const std::string &identity, const nlohmann::json &certificate) {
            store->writeMetadata(identity, certificate);
        }};
    try {
        EditorState state(engine::loadProject(path, callbacks, defaults, validation,
                                              engine::ProjectGeometryValidation::OnUse),
                          defaults);
        state.previews = std::move(previews);
        return state;
    } catch (const engine::NewerProject &newer) {
        const auto &version = newer.savedWith();
        throw engine::NewerProject(
            version.empty()
                ? engine::Message(
                      "It was saved by a newer version of Dewarper. Update Dewarper to open it.")
                : engine::Message("It was saved by a newer version of Dewarper (%s). Update "
                                  "Dewarper to open it.",
                                  version),
            version);
    } catch (const engine::InvalidProject &) {
        throw engine::Error("The file is damaged, or is not a Dewarper project.");
    }
}

std::vector<ReportedWarning> loadWarnings(const EditorState &state) {
    std::map<std::string, std::optional<SourceKey>> named;
    const auto name = [&](const SourceKey &image) {
        const auto [entry, first] = named.emplace(image.first.filename().u8string(), image);
        if (!first)
            entry->second.reset();
    };
    for (const auto &image : state.images)
        name(engine::sourceKey(*image.document));
    for (const auto &image : state.pending_images)
        name(image.key());
    std::vector<ReportedWarning> warnings;
    for (const auto &warning : state.load_warnings) {
        const auto image = named.find(warning.subject());
        warnings.push_back(
            {warning, image != named.end() && image->second
                          ? std::optional<WarnedImage>(WarnedImage{*image->second, std::nullopt})
                          : std::nullopt});
    }
    return warnings;
}

WorkerResult readProject(const fs::path &path, const fs::path &cache_project,
                         const engine::ProjectDefaults &defaults, const JobCallbacks &callbacks,
                         const std::function<void(WorkerResult &)> &choose_page,
                         const engine::Message &rendering = {}) {
    WorkerResult result;
    result.state = loadEditorProject(path, cache_project, defaults, callbacks);
    engine::initializeProjectDefaults(result.state, defaults);
    result.warnings = loadWarnings(result.state);
    result.resume_imports = !result.state.pending_images.empty();
    sortProjectImages(result.state);
    choose_page(result);
#ifdef __WXOSX__
    dewarper::gui::preflightProjectSourceAccess(
        result.state,
        result.selected_pending_page ? std::get<0>(*result.selected_pending_page) : fs::path{},
        callbacks);
#endif
    const auto selected_source =
        result.selected_pending_page           ? std::get<0>(*result.selected_pending_page)
        : !result.state.images.empty()         ? result.state.current().document->source_path
        : !result.state.pending_images.empty() ? result.state.pending_images.front().source
                                               : fs::path{};
    auto availability =
        dewarper::gui::SourceAvailability::selectedFirst(result.state, selected_source);
    result.missing_sources = std::move(availability.missing);
    result.unchecked_sources = std::move(availability.unchecked);
    for (auto &warning : availability.warnings)
        result.warnings.push_back({std::move(warning), std::nullopt});
    if (result.selected_pending_page || result.state.images.empty())
        return result;
    auto &image = result.state.current();
    if (!result.missing_sources->count(image.document->source_path)) {
        if (!rendering.empty() && callbacks.progress)
            callbacks.progress(rendering);
        try {
            result.preview = cachedPreview(
                image.document, image.page, image.renderOptions(image.page), kDisplayedPreviewSize,
                pageCallbacks(result.state, image, image.page,
                              callbacks.about(engine::sourceKey(*image.document), image.page)),
                result.state.previews);
        } catch (const engine::SourceApparentlyChanged &) {
            const auto key = engine::sourceKey(*image.document);
            engine::returnToWaiting(result.state, result.state.active_image);
            for (auto draft = result.state.drafts.begin(); draft != result.state.drafts.end();)
                draft = std::get<0>(draft->first) == key ? result.state.drafts.erase(draft)
                                                         : std::next(draft);
            result.warnings.push_back(
                {engine::sourceApparentlyChangedWarning(key.first.filename().u8string()),
                 WarnedImage{key, std::nullopt}});
            result.resume_imports = true;
            result.selected_pending_page = PreviewKey{key.first, key.second, 0};
        } catch (const engine::Error &error) {
            const auto key = engine::sourceKey(*image.document);
            result.warnings.push_back({error.message().about(key.first.filename().u8string()),
                                       WarnedImage{key, image.page}});
        }
    }
    return result;
}
} // namespace

void EditorFrame::open(const fs::path &path, bool unlisted_project) {
    if (!isProjectFile(path)) {
        wxArrayString paths;
        paths.Add(displayPath(path));
        addImages(paths);
        return;
    }
    const bool continue_last = wxConfigBase::Get()->ReadBool("ContinueFromLastOpenImage", true);
    const auto cache_project = recovering_ ? recovering_->original : path;
    const auto defaults = applicationDefaults();
    if (source_check_channel_)
        source_check_channel_->disconnect();
    loading_project_ = true;
    loading_unlisted_project_ = unlisted_project;
    run(
        [path, cache_project, continue_last, defaults](const JobCallbacks &callbacks) {
            const auto choose_page = [continue_last](WorkerResult &result) {
                if (!continue_last)
                    result.state.active_image = 0;
                else if (result.state.gui_state.contains("selected_pending_image")) {
                    const auto &selection = result.state.gui_state.at("selected_pending_image");
                    const SourceKey key{fs::u8path(selection.at("source").get<std::string>()),
                                        selection.value("frame", std::size_t{0})};
                    for (const auto &pending : result.state.pending_images) {
                        if (pending.key() == key) {
                            result.selected_pending_page = PreviewKey{key.first, key.second, 0};
                            break;
                        }
                    }
                }
            };
            auto result = readProject(path, cache_project, defaults, callbacks, choose_page,
                                      engine::Message("Opening the selected page…"));
            if (result.selected_pending_page)
                return result;
            if (result.state.images.empty()) {
                result.replace_state = true;
                const auto waiting = result.state.pending_images.size();
                result.message =
                    waiting == 0
                        ? engine::Message("Project opened. Add images to begin.")
                        : engine::pluralMessage("Project opened. %zu image still to be corrected.",
                                                "Project opened. %zu images still to be corrected.",
                                                waiting, waiting);
                return result;
            }
            result.message = engine::Message("Automatic correction ready.");
            return result;
        },
        recovering_.has_value());
}

void EditorFrame::checkRemainingSources() {
    if (closing_ || unchecked_sources_.empty())
        return;
    if (source_check_channel_)
        source_check_channel_->disconnect();
    const auto channel = source_check_channel_ =
        std::make_shared<dewarper::gui::WorkerChannel>(this);
    try {
        application().jobs().launch(channel, [this, channel, sources = unchecked_sources_] {
            const engine::WorkPriorityScope priority(engine::WorkPriority::Background);
            std::vector<std::pair<fs::path, bool>> checked;
            std::vector<engine::Message> warnings;
            const auto publish = [&](bool complete) {
                postUiCall(channel, [this, checked, warnings, complete] {
                    for (const auto &[source, missing] : checked) {
                        unchecked_sources_.erase(source);
                        if (missing)
                            missing_sources_.insert(source);
                    }
                    recordWarnings(warnings);
                    for (const auto &[source, missing] : checked)
                        refreshSidebarRows(source);
                    queueImports();
                    queuePreviews();
                    if (complete) {
                        source_check_channel_.reset();
                        const auto current =
                            dewarper::gui::SourceAvailability::sources(document_->state);
                        for (auto source = missing_sources_.begin();
                             source != missing_sources_.end();)
                            if (!current.count(*source))
                                source = missing_sources_.erase(source);
                            else
                                ++source;
                        if (!missing_sources_.empty())
                            CallAfter([this] { askToLocateSources(); });
                    }
                });
                checked.clear();
                warnings.clear();
            };
            for (const auto &source : sources) {
                if (channel->isCancelled())
                    return;
                const auto check = engine::checkSource(source);
                if (check.state == engine::SourceCheck::State::Unexaminable)
                    warnings.push_back(engine::unavailableSourceWarning(source, check));
                checked.emplace_back(source, !check.present());
                if (checked.size() == 32)
                    publish(false);
            }
            if (!channel->isCancelled())
                publish(true);
        });
    } catch (const std::exception &error) {
        channel->disconnect();
        source_check_channel_.reset();
        unchecked_sources_.clear();
        recordWarning(
            wxString::Format(_("Could not check remaining source images: %s"), errorText(error)));
        queueImports();
        queuePreviews();
    }
}

void EditorFrame::checkMissingSources() {
    if (closing_ || loading_project_ || missing_sources_.empty() ||
        (source_check_channel_ && !source_check_channel_->isCancelled()))
        return;
    const auto channel = source_check_channel_ =
        std::make_shared<dewarper::gui::WorkerChannel>(this);
    try {
        application().jobs().launch(channel, [this, channel, sources = missing_sources_] {
            const engine::WorkPriorityScope priority(engine::WorkPriority::Background);
            std::set<fs::path> found;
            for (const auto &source : sources) {
                if (channel->isCancelled())
                    return;
                if (engine::checkSourceReadable(source).present())
                    found.insert(source);
            }
            postUiCall(channel, [this, found] {
                source_check_channel_.reset();
                for (const auto &source : found)
                    if (missing_sources_.erase(source))
                        refreshSidebarRows(source);
                if (found.empty())
                    return;
                updateCorrectPanel();
                refreshEditor();
                queueImports();
                queuePreviews();
                if (!displayed_page_ || !found.count(std::get<0>(*displayed_page_)))
                    return;
                if (selectedPendingImage())
                    refreshPendingPreview();
                else
                    renderDisplayedPage();
            });
        });
    } catch (const std::exception &) {
        channel->disconnect();
        source_check_channel_.reset();
    }
}

void EditorFrame::openRecovered(const fs::path &file, const fs::path &original,
                                const std::string &name) {
    recovering_ = Recovered{original, name};
    recovery_written_ = true;
    open(file);
}

namespace {
struct RevertAlert {
    wxString message, detail;
};
RevertAlert revertAlert(const wxString &name, long seconds) {
#ifdef __WXOSX__
    (void)seconds;
    return {wxString::Format(_(L"Do you want to revert to the most recently saved version of the "
                               L"document “%s”?"),
                             name),
            _("Your current changes will be lost.")};
#elif defined(__WXGTK__)
    seconds = std::max(1L, seconds);
    wxString lost;
    if (seconds < 55)
        lost = wxString::Format(
            wxPLURAL("Changes made to the project in the last %ld second will be permanently "
                     "lost.",
                     "Changes made to the project in the last %ld seconds will be permanently "
                     "lost.",
                     seconds),
            seconds);
    else if (seconds < 75)
        lost = _("Changes made to the project in the last minute will be permanently lost.");
    else if (seconds < 110)
        lost = wxString::Format(
            wxPLURAL("Changes made to the project in the last minute and %ld second will be "
                     "permanently lost.",
                     "Changes made to the project in the last minute and %ld seconds will be "
                     "permanently lost.",
                     seconds - 60),
            seconds - 60);
    else if (seconds < 3600)
        lost = wxString::Format(
            wxPLURAL("Changes made to the project in the last %ld minute will be permanently "
                     "lost.",
                     "Changes made to the project in the last %ld minutes will be permanently "
                     "lost.",
                     seconds / 60),
            seconds / 60);
    else if (seconds < 7200) {
        const long minutes = (seconds - 3600) / 60;
        lost = minutes < 5
                   ? _("Changes made to the project in the last hour will be permanently lost.")
                   : wxString::Format(
                         wxPLURAL("Changes made to the project in the last hour and %ld minute "
                                  "will be permanently lost.",
                                  "Changes made to the project in the last hour and %ld minutes "
                                  "will be permanently lost.",
                                  minutes),
                         minutes);
    } else
        lost = wxString::Format(
            wxPLURAL("Changes made to the project in the last %ld hours will be permanently lost.",
                     "Changes made to the project in the last %ld hours will be permanently lost.",
                     seconds / 3600),
            seconds / 3600);
    return {wxString::Format(_(L"Revert unsaved changes to project “%s”?"), name), lost};
#else
    (void)seconds;
    return {wxString::Format(_("Do you want to revert %s to its last saved version?"), name),
            _("The changes made since it was saved will be lost.")};
#endif
}
} // namespace

bool EditorFrame::revertToSaved() {
    if (closing_ || busy_ || loading_project_ || saving() || !document_->GetDocumentSaved() ||
        !document_->IsModified())
        return false;
    const auto alert = revertAlert(
        projectName(*document_), static_cast<long>(std::chrono::duration_cast<std::chrono::seconds>(
                                                       std::chrono::steady_clock::now() - saved_at_)
                                                       .count()));
#ifdef __WXOSX__
    wxMessageDialog dialog(this, alert.message, "Dewarper", wxOK | wxCANCEL | wxICON_NONE);
    dialog.SetOKCancelLabels(_("Revert"), _("Cancel"));
#elif defined(__WXGTK__)
    wxMessageDialog dialog(this, alert.message, "Dewarper",
                           wxOK | wxCANCEL | wxCANCEL_DEFAULT | wxICON_QUESTION);
    dialog.SetOKCancelLabels(_("&Revert"), _("Cancel"));
#else
    wxMessageDialog dialog(this, alert.message, "Dewarper",
                           wxOK | wxCANCEL | wxCANCEL_DEFAULT | wxICON_WARNING);
    dialog.SetOKCancelLabels(_("&Revert"), _("Cancel"));
#endif
    dialog.SetExtendedMessage(alert.detail);
    if (showSheet(dialog) != wxID_OK || closing_ || busy_ || loading_project_ || saving() ||
        !document_->IsModified())
        return false;
    revertToSavedNow();
    return true;
}

void EditorFrame::revertToSavedNow() {
    if (closing_ || busy_ || loading_project_ || saving() || !document_->GetDocumentSaved())
        return;
    stale_settings_tasks_.clear();
    tasks_.removeIf([](const dewarper::gui::Task &task) {
        return task.kind != dewarper::gui::TaskKind::Export;
    });
    failed_imports_.clear();
    finishCropEditing(false, false);
    const auto path = filePath(document_->GetFilename());
    const auto shown = displayed_page_;
    const auto defaults = applicationDefaults();
    if (source_check_channel_)
        source_check_channel_->disconnect();
    loading_project_ = true;
    reverting_ = true;
    run(
        [path, shown, defaults](const JobCallbacks &callbacks) {
            const auto choose_page = [shown](WorkerResult &result) {
                if (!shown)
                    return;
                const auto source = sourceKey(*shown);
                const auto image = findImage(result.state, source);
                if (image != result.state.images.end()) {
                    result.state.active_image =
                        static_cast<std::size_t>(image - result.state.images.begin());
                    image->page = std::min(std::get<2>(*shown), image->document->pages.size() - 1);
                } else
                    for (const auto &pending : result.state.pending_images)
                        if (pending.key() == source)
                            result.selected_pending_page =
                                PreviewKey{source.first, source.second, 0};
            };
            auto result = readProject(path, path, defaults, callbacks, choose_page);
            result.replace_state = true;
            result.message = engine::Message("Reverted to the saved project.");
            return result;
        },
        false);
}

void EditorFrame::syncProjectLocations() { recordLocations(document_->state); }

void EditorFrame::recordLocations(EditorState &state) const {
    state.output_directory = filePath(output_directory_->GetPath());
    state.diagnostics_directory = filePath(diagnostics_directory_->GetPath());
    auto &gui_state = state.gui_state;
    gui_state.erase("selected_pending_image");
    if (const auto *pending = selectedPendingImage())
        gui_state["selected_pending_image"] = {{"source", pending->source.generic_u8string()},
                                               {"frame", pending->frame}};
}

EditorState EditorFrame::snapshot() const {
    auto state = document_->state;
    recordLocations(state);
    state.storeDrafts();
    return state;
}

void EditorFrame::save(const fs::path &path, std::function<void(bool)> done) {
    settleEdits();
    applyTypedFields();
    auto state = std::make_shared<const EditorState>(snapshot());
    auto capture = std::make_shared<SaveCapture>();
    capture->state = history_.marker();
    save_captures_.push_back(capture);
    SetStatusText(_(L"Saving…"));
    updateProgress();
    writer_.enqueue([this, channel = write_channel_, state, capture, path, done = std::move(done)] {
        bool saved = false;
        auto reason = engine::WriteError::Reason::Other;
        engine::Message message;
        try {
            const auto destination = engine::comparablePath(path);
            const auto refuse_if_source = [&](const fs::path &source) {
                if (engine::comparablePath(source) == destination)
                    throw engine::Error(
                        "Choose a project filename different from every source photograph.");
            };
            for (const auto &image : state->images)
                refuse_if_source(image.document->source_path);
            for (const auto &image : state->pending_images)
                refuse_if_source(image.source);
            engine::saveProject(path, *state);
            saved = true;
        } catch (const engine::WriteError &error) {
            reason = error.reason();
            message = error.message();
        } catch (const std::exception &error) {
            message = engine::describe(error);
        }
        postUiCall(channel, [this, capture, path, saved, reason, message, done] {
            saveEnded(capture, path, saved, reason, message, done);
        });
        if (saved)
            state->previews->setProject(path, preview_cache_alongside_preference);
    });
}

void EditorFrame::saveEnded(const std::shared_ptr<SaveCapture> &capture, const fs::path &path,
                            bool saved, engine::WriteError::Reason reason,
                            const engine::Message &message, const std::function<void(bool)> &done) {
    save_captures_.erase(std::remove(save_captures_.begin(), save_captures_.end(), capture),
                         save_captures_.end());
    if (saved) {
        document_->SetFilename(displayPath(path), true);
        document_->SetDocumentSaved(true);
        if (auto *view = document_->GetFirstView())
            view->OnChangeFilename();
        SetRepresentedFilename(displayPath(path));
        history_.markSaved(capture->left_behind ? std::nullopt
                                                : std::optional<std::uint64_t>(capture->state));
        restoring_history_ = true;
        document_->Modify(history_.modified());
        restoring_history_ = false;
        saved_at_ = std::chrono::steady_clock::now();
        SetStatusText(_("Project saved."));
    } else {
        close_when_saved_ = false;
        showSaveFailed(reason, message);
    }
    updateProgress();
    if (done)
        done(saved);
    const bool close = saved && close_when_saved_ && !saving() && !application().quitWhenSaved();
    if (!saving())
        close_when_saved_ = false;
    application().saveEnded(saved);
    if (close)
        CallAfter([this] {
            if (!closing_)
                Close();
        });
}

namespace {
struct StepPoints {
    bool changes = false;
    std::optional<cv::Point2d> place;
};
StepPoints stepPoints(const engine::ProjectImage &now, const engine::ProjectImage &then,
                      bool redo) {
    StepPoints step;
    if (!now.document || !then.document ||
        engine::sourceKey(*now.document) != engine::sourceKey(*then.document) ||
        now.page != then.page || now.document->pages.size() != then.document->pages.size() ||
        now.page >= now.document->pages.size())
        return step;
    const auto &current = now.document->pages[now.page];
    const auto &restored = then.document->pages[then.page];
    std::map<std::uint64_t, const engine::ControlPoint *> others;
    for (const auto &control : restored.controls)
        others.emplace(control.id, &control);
    std::vector<cv::Point2d> corners, added_or_removed, moved;
    for (const auto &control : current.controls) {
        const auto found = others.find(control.id);
        if (found == others.end()) {
            added_or_removed.push_back(control.position);
            continue;
        }
        const auto &other = *found->second;
        others.erase(found);
        step.changes =
            step.changes || other.position != control.position || other.anchor != control.anchor;
        const auto &edited = redo ? other : control;
        if (control.music_corner >= 0 && control.music_corner < 4) {
            const auto corner = static_cast<std::size_t>(control.music_corner);
            const bool placed = current.placed_corners[corner];
            if (placed != restored.placed_corners[corner] ||
                (placed && current.keystone && restored.keystone &&
                 (*current.keystone)[corner] != (*restored.keystone)[corner]))
                corners.push_back(edited.position);
        } else if (control.edited && other.edited && control.guide_id < 0 && other.guide_id < 0 &&
                   other.position != control.position)
            moved.push_back(edited.position);
    }
    for (const auto &[id, control] : others)
        added_or_removed.push_back(control->position);
    const auto same_folds = [](const engine::BoundingFold &a, const engine::BoundingFold &b) {
        return a.fold.points == b.fold.points && a.fold.editable_points == b.fold.editable_points &&
               a.page_side == b.page_side;
    };
    step.changes =
        step.changes || now.document->options.boundary != then.document->options.boundary ||
        current.folds.has_value() != restored.folds.has_value() ||
        (current.folds && !std::equal(current.folds->begin(), current.folds->end(),
                                      restored.folds->begin(), restored.folds->end(), same_folds));
    for (const auto *places : {&corners, &added_or_removed, &moved})
        if (!places->empty()) {
            step.changes = true;
            if (places->size() == 1)
                step.place = places->front();
            break;
        }
    return step;
}
} // namespace

void EditorFrame::historyRestored(const EditorState &previous) {
    auto &state = document_->state;
    number_edits_.clear();
    bool recrop = false;
    if (!state.layer_crops) {
        engine::setLayerCrops(state, true);
        recrop = true;
    }
    std::set<SourceKey> held;
    for (const auto &image : state.images)
        held.insert(sourceKey(*image.document));
    for (const auto &image : state.pending_images)
        held.insert(image.key());
    tasks_.removeIf([&](const dewarper::gui::Task &task) {
        return task.kind != dewarper::gui::TaskKind::Export &&
               !held.count({task.source, task.frame});
    });
    std::map<SourceKey, const engine::ProjectImage *> previous_images;
    for (const auto &image : previous.images)
        previous_images[sourceKey(*image.document)] = &image;
    for (const auto &image : state.images) {
        const auto old = previous_images.find(sourceKey(*image.document));
        if (old != previous_images.end()) {
            keepUnchangedPictures(*old->second, image);
            continue;
        }
        for (std::size_t page = 0; page < image.document->pages.size(); ++page)
            forgetPreviews({image.document->source_path, image.document->source_frame, page});
    }
    if (!selectedPendingImage()) {
        if (state.images.empty()) {
            displayed_page_.reset();
            canvas_->setPreview({});
            if (!state.pending_images.empty()) {
                const auto &pending = state.pending_images.front();
                displayed_page_ = PreviewKey{pending.source, pending.frame, 0};
                refreshPendingPreview();
            }
        } else {
            const auto key = previewKey(state.current());
            const bool same_page = displayed_page_ == key;
            if (!same_page) {
                discardEditingPreview();
                displayed_page_ = key;
            }
            const auto shown = canvas_->shownDocument();
            const auto cached = cached_previews_.find(key);
            if (sourceIsMissing(state.current().document->source_path)) {
                stopDisplayedPageRender();
                canvas_->setPreview({});
            } else if (same_page && canvas_->hasImage() && shown != state.current().document &&
                       !laggingView()) {
                following_picture_ = key;
                renderDisplayedPage();
            } else if (!same_page || cached == cached_previews_.end()) {
                if (!same_page)
                    canvas_->setPreview(cached != cached_previews_.end() ? cached->second
                                                                         : PreparedPreview{});
                if (cached == cached_previews_.end() || !displaySized(cached->second))
                    renderDisplayedPage();
                else
                    stopDisplayedPageRender();
            }
        }
    } else
        refreshPendingPreview();
    restoring_history_ = true;
    document_->Modify(history_.modified());
    restoring_history_ = false;
    reconcileCorrections();
    SetStatusText(displayText(engine::Message("Edit history restored.").text()));
    updateSettings();
    refreshEditor();
    refreshSidebar();
    updateCorrectPanel();
    if (!state.pending_images.empty())
        queueImports();
    queuePreviews();
    if (recrop)
        renderPagesAgain();
}

void EditorFrame::stepHistory(bool redo) {
    if (crop_editing_) {
        auto &editor = crop_editing_->editor;
        if (editor && (redo ? editor->canRedo() : editor->canUndo())) {
            if (redo)
                editor->redo();
            else
                editor->undo();
            canvas_->showCropSize();
            cropBoxChanged();
        }
        return;
    }
    settleEdits();
    if (busy_ || !(redo ? history_.canRedo() : history_.canUndo()))
        return;
    const auto &restored = redo ? history_.redoSnapshot() : history_.undoSnapshot();
    const auto &state = document_->state;
    if (!state.images.empty() && !restored.images.empty() && !selectedPendingImage() &&
        displayed_page_ == previewKey(state.current())) {
        const auto points = stepPoints(state.current(), restored.current(), redo);
        if (points.changes)
            canvas_->keepView(points.place);
    }
    auto next = restored;
    auto previous = document_->state;
    if (redo)
        history_.acceptRedo(previous);
    else
        history_.acceptUndo(previous);
    document_->state = std::move(next);
    historyRestored(previous);
}
} // namespace dewarper::app
