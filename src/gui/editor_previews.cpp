#include "editor_frame.hpp"
#include "app_text.hpp"
#include "bitmap_memory.hpp"
#include "history_memory.hpp"
#include "../parallel.hpp"
#include "dewarper/concurrency.hpp"
#include "dewarper/image_io.hpp"

#include <wx/wx.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <utility>

namespace dewarper::app {
namespace {
struct CropPreviewResult {
    PreviewKey key;
    std::shared_ptr<engine::Document> document;
    engine::RenderOptions options;
    PreparedPreview preview;
    bool source_preview = false;
    engine::Message error;
    bool apparently_changed = false;
};

struct DisplayedRender {
    PreviewKey key;
    std::shared_ptr<engine::Document> document;
    engine::RenderOptions options;
    PreparedPreview preview;
    engine::Message error;
    bool apparently_changed = false;
    bool interim = false;
};
} // namespace

void EditorFrame::renderPagesAgain() {
    if (closing_)
        return;
    discardEditingPreview();
    tasks_.removeIf([](const dewarper::gui::Task &task) {
        return task.kind == dewarper::gui::TaskKind::Preview;
    });
    std::set<SourceKey> corrected;
    for (const auto &image : document_->state.images)
        corrected.insert(sourceKey(*image.document));
    forgetPreviewsOf(corrected);
    queuePreviews();
    refreshSidebar();
    if (!document_->state.images.empty() && !selectedPendingImage())
        refreshCropPreview(sourceKey(*document_->state.current().document));
}

void EditorFrame::storePreview(const PreviewKey &key, PreparedPreview preview) {
    cached_previews_.set(key, preview);
    cached_thumbnails_[key] = thumbnailBitmap(shownPixels(preview), image_list_);
    refreshSidebarPage(key);
    trimPreviewMemory();
}

void EditorFrame::forgetPreviews(const PreviewKey &key) {
    cached_previews_.erase(key);
    cached_thumbnails_.erase(key);
    prepared_page_previews_.erase(key);
    photograph_thumbnails_.erase(key);
}

void EditorFrame::forgetPreviewsOf(const std::set<SourceKey> &sources) {
    const auto forget = [&](auto &pictures) {
        for (auto it = pictures.begin(); it != pictures.end();)
            it = sources.count(sourceKey(it->first)) ? pictures.erase(it) : std::next(it);
    };
    forget(cached_previews_);
    forget(cached_thumbnails_);
    forget(prepared_page_previews_);
    forget(photograph_thumbnails_);
}

std::set<std::size_t> EditorFrame::keepUnchangedPictures(const engine::ProjectImage &before,
                                                         const engine::ProjectImage &after) {
    std::set<std::size_t> changed;
    const auto &document = *after.document;
    const auto pages = std::max(document.pages.size(),
                                before.document ? before.document->pages.size() : std::size_t{0});
    for (std::size_t page = 0; page < pages; ++page) {
        const PreviewKey key{document.source_path, document.source_frame, page};
        const bool same = page < document.pages.size() && before.document &&
                          page < before.document->pages.size() &&
                          engine::sameRenderedPage(*before.document, document, page) &&
                          sameRendering(before.renderOptions(page), after.renderOptions(page));
        if (!same) {
            forgetPreviews(key);
            changed.insert(page);
            continue;
        }
        if (before.document == after.document)
            continue;
        const auto prepared = prepared_page_previews_.find(key);
        if (prepared != prepared_page_previews_.end() &&
            prepared->second.document.lock() == before.document)
            prepared->second.document = after.document;
        cached_previews_.showsAlso(key, after.document);
        if (displayed_page_ == key && canvas_->shownDocument() == before.document)
            canvas_->showsAlso(after.document);
    }
    return changed;
}

void EditorFrame::trimPreviewMemory() {
    constexpr std::size_t budget = 64u * 1024 * 1024;
    cached_previews_.trim(budget, displayed_page_);
    const auto source =
        displayed_page_ ? std::optional<SourceKey>(sourceKey(*displayed_page_)) : std::nullopt;
    source_previews_.trim(budget, source);
    preview_retention_.setBytes(preview_pixels_.bytes() + preview_metadata_bytes_);
    if (!preview_account_timer_.IsRunning())
        preview_account_timer_.StartOnce(100);
}

void EditorFrame::reconcilePreviewMemory() {
    dewarper::gui::HistoryMemory sources;
    const auto count = [&](const auto &cache) {
        for (const auto &[key, preview] : cache)
            if (preview.source)
                sources.document(preview.source->document);
    };
    count(cached_previews_);
    count(source_previews_);
    preview_metadata_bytes_ = sources.bytes();
    dewarper::gui::BitmapMemory thumbnails;
    for (const auto &[key, bitmap] : cached_thumbnails_)
        thumbnails.add(bitmap);
    for (const auto &[key, bitmap] : photograph_thumbnails_)
        thumbnails.add(bitmap);
    if (image_list_)
        image_list_->accountBitmaps(thumbnails);
    thumbnail_residency_->setBytes(thumbnails.bytes());
    preview_retention_.setBytes(preview_pixels_.bytes() + preview_metadata_bytes_);
}

void EditorFrame::updatePendingPreviewLoading() {
    const auto *pending = selectedPendingImage();
    if (!pending || busy_)
        return;
    const auto key = pending->key();
    for (const auto kind :
         {dewarper::gui::TaskKind::SourcePreview, dewarper::gui::TaskKind::Correction})
        if (const auto *task = tasks_.findWork(kind, key.first, key.second);
            task && task->state == dewarper::gui::TaskState::Running && task->channel &&
            !task->channel->isCancelled()) {
            canvas_->setLoading(true);
            return;
        }
    const auto channel = crop_preview_channels_.find(key);
    canvas_->setLoading(channel != crop_preview_channels_.end() && channel->second &&
                        !channel->second->isCancelled());
}

void EditorFrame::refreshPendingPreview() {
    const auto *pending = selectedPendingImage();
    if (!pending || sourceIsMissing(pending->source))
        return;
    const auto key = pending->key();
    const auto found = source_previews_.find(key);
    if (found == source_previews_.end() || found->second.bgr.empty()) {
        canvas_->setLoading(true);
        bool delivering = false;
        for (const auto kind :
             {dewarper::gui::TaskKind::SourcePreview, dewarper::gui::TaskKind::Correction})
            if (const auto *task = tasks_.findWork(kind, key.first, key.second)) {
                if (task->state == dewarper::gui::TaskState::Running && task->foreground &&
                    task->channel && !task->channel->isCancelled())
                    delivering = true;
                else if (task->state == dewarper::gui::TaskState::Queued)
                    tasks_.setPriority(
                        task->id,
                        std::max(task->priority, taskPriority(kind, {key.first, key.second, 0})));
            }
        if (delivering)
            return;
        auto &channel_slot = crop_preview_channels_[key];
        if (channel_slot)
            channel_slot->disconnect();
        auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
        channel_slot = channel;
        auto &job = crop_preview_jobs_[key];
        if (!job)
            job = std::make_shared<dewarper::gui::BackgroundJobs::LatestJob>();
        const auto orientation = importSettings(*pending).analysis.orientation;
        try {
            application().jobs().launchLatest(
                job, channel, [channel, key, orientation, inspection = pending->inspection] {
                    const engine::WorkPriorityScope priority(engine::WorkPriority::Display);
                    auto result = std::make_shared<CropPreviewResult>();
                    result->key = {key.first, key.second, 0};
                    result->source_preview = true;
                    try {
                        if (channel->isCancelled())
                            return;
                        engine::PipelineCallbacks callbacks;
                        callbacks.interactive = true;
                        callbacks.cancelled = [channel] { return channel->isCancelled(); };
                        result->preview = sourcePreview(
                            engine::readImage(key.first, key.second, orientation, inspection.get(),
                                              [channel] {
                                                  if (channel->isCancelled())
                                                      throw engine::OperationCancelled();
                                              })
                                .bgr);
                        if (channel->isCancelled())
                            return;
                    } catch (const engine::OperationCancelled &) {
                        return;
                    } catch (const std::exception &error) {
                        result->error = engine::describe(error);
                    }
                    postPayload(channel, kCropPreviewFinished, result);
                });
        } catch (const std::exception &error) {
            auto result = std::make_shared<CropPreviewResult>();
            result->key = {key.first, key.second, 0};
            result->source_preview = true;
            result->error =
                engine::Message("Could not start the source preview: %s", engine::describe(error));
            postPayload(channel, kCropPreviewFinished, result);
        }
        return;
    }
    canvas_->setLoading(false);
    source_previews_.touch(key);
    auto geometry = pending->export_geometry;
    if (!geometry) {
        try {
            geometry = exportGeometry(renderOptions());
        } catch (const std::exception &) {
            return;
        }
    }
    const auto &source = found->second.bgr;
    double factor = geometry->scale;
    if (geometry->width)
        factor *= *geometry->width / std::max(1., found->second.canvas.maximum.x);
    const double width = source.cols * factor;
    const double height = source.rows * factor * geometry->height;
    const double shrink = std::min({1., 1600. / width, 1600. / height});
    PreparedPreview preview;
    cv::resize(source, preview.bgr,
               {std::max(1, cvRound(width * shrink)), std::max(1, cvRound(height * shrink))}, 0, 0,
               cv::INTER_AREA);
    preview.canvas.unrotated_size = preview.bgr.size();
    const int turns = (geometry->quarter_turns % 4 + 4) % 4;
    if (turns)
        cv::rotate(preview.bgr, preview.bgr,
                   turns == 1   ? cv::ROTATE_90_COUNTERCLOCKWISE
                   : turns == 2 ? cv::ROTATE_180
                                : cv::ROTATE_90_CLOCKWISE);
    preview.canvas.size = preview.bgr.size();
    preview.canvas.quarter_turns = turns;
    const auto original_size =
        found->second.output_size.empty() ? source.size() : found->second.output_size;
    preview.output_size = {std::max(1, cvRound(original_size.width * factor)),
                           std::max(1, cvRound(original_size.height * factor * geometry->height))};
    if (turns % 2)
        std::swap(preview.output_size.width, preview.output_size.height);
    storePreview({pending->source, pending->frame, 0}, preview);
    canvas_->setPreview(preview);
    updatePendingPreviewLoading();
    refreshSidebar();
}

dewarper::gui::PreviewDisposition
EditorFrame::previewDisposition(const PreviewKey &key, dewarper::gui::PreviewPurpose purpose,
                                const std::shared_ptr<engine::Document> &snapshot,
                                const engine::RenderOptions &options) const {
    const auto &state = document_->state;
    if (purpose == dewarper::gui::PreviewPurpose::EditingContext &&
        (state.images.empty() || selectedPendingImage() || key != previewKey(state.current())))
        return dewarper::gui::PreviewDisposition::Discard;
    const auto index = state.imageOf(sourceKey(key));
    const auto *image = index ? &state.images[*index] : nullptr;
    const auto page = std::get<2>(key);
    const auto applied = image && page < image->document->pages.size()
                             ? previewRendering(image->renderOptions(page))
                             : engine::RenderOptions{};
    return dewarper::gui::previewDisposition(
        key, purpose, snapshot, options, image, applied,
        purpose == dewarper::gui::PreviewPurpose::Original && pendingImage(sourceKey(key)),
        displayed_page_,
        (editingCrop() && canvas_->showsCropEditor()) ||
            (editing_control_points_ && canvas_->showsControlPointPreview()));
}

bool EditorFrame::editingPreviewMatches(const EditingPreviewResult &result) const {
    return previewDisposition(result.key, dewarper::gui::PreviewPurpose::EditingContext,
                              result.document,
                              result.options) == dewarper::gui::PreviewDisposition::Display ||
           (&result == editing_preview_.get() && laggingView());
}

void EditorFrame::discardEditingPreview() {
    const bool pending = editing_preview_requested_ != nullptr;
    if (editing_preview_channel_)
        editing_preview_channel_->disconnect();
    editing_preview_channel_.reset();
    editing_preview_requested_.reset();
    editing_preview_.reset();
    editing_preview_residency_->setBytes(0);
    if (pending)
        pumpTasksSoon();
}

void EditorFrame::prepareEditingPreview() {
    if (closing_ || !modePageEditable()) {
        discardEditingPreview();
        return;
    }
    const bool interactive = editingCrop() || editing_control_points_;
    if (display_channel_ && !interactive) {
        if (editing_preview_requested_ && editing_preview_requested_->interactive)
            discardEditingPreview();
        return;
    }
    if (editing_preview_ && editingPreviewMatches(*editing_preview_))
        return;
    if (editing_preview_requested_ && editingPreviewMatches(*editing_preview_requested_) &&
        editing_preview_requested_->interactive == interactive)
        return;
    discardEditingPreview();
    const auto image = document_->state.current();
    auto result = std::make_shared<EditingPreviewResult>();
    result->interactive = interactive;
    result->key = previewKey(image);
    result->document = image.document;
    result->options = previewRendering(image.renderOptions(image.page));
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    editing_preview_channel_ = channel;
    editing_preview_requested_ = result;
    try {
        application().jobs().launchLatest(
            editing_preview_job_, channel,
            [channel, result, image, previews = document_->state.previews] {
                const engine::WorkPriorityScope priority(result->interactive
                                                             ? engine::WorkPriority::Display
                                                             : engine::WorkPriority::Background);
                engine::PipelineCallbacks callbacks;
                callbacks.interactive = result->interactive;
                callbacks.cancelled = [channel] { return channel->isCancelled(); };
                try {
                    result->preview = cropEditingPreview(
                        image, image.page, result->options, callbacks, result->crop_setup,
                        result->automatic_crop, result->uncropped, previews);
                } catch (const engine::OperationCancelled &) {
                    return;
                } catch (const engine::SourceApparentlyChanged &error) {
                    result->error = engine::describe(error);
                    result->apparently_changed = true;
                } catch (const std::exception &error) {
                    result->error = engine::describe(error);
                }
                postPayload(channel, kEditingPreviewFinished, result);
            });
    } catch (const std::exception &) {
        discardEditingPreview();
        canvas_->setLoading(false);
    }
}

void EditorFrame::editingPreviewFinished(wxThreadEvent &event) {
    if (!editing_preview_channel_ || !editing_preview_channel_->accepts(event))
        return;
    editing_preview_channel_.reset();
    editing_preview_requested_.reset();
    pumpTasksSoon();
    const auto result = event.GetPayload<std::shared_ptr<EditingPreviewResult>>();
    if (result->apparently_changed) {
        correctChangedImageAgain(sourceKey(result->key));
        return;
    }
    if (!editingPreviewMatches(*result))
        return;
    editing_preview_ = result;
    dewarper::gui::HistoryMemory memory;
    memory.document(result->document);
    if (result->preview.source)
        memory.document(result->preview.source->document);
    std::size_t bytes = memory.bytes();
    for (const auto &pixels : {result->preview.bgr, result->preview.alpha, result->preview.rgb})
        bytes += pixels.total() * pixels.elemSize();
    editing_preview_residency_->setBytes(bytes);
    dewarper::detail::CacheMemory::instance().trim();
    showEditingPreview();
    refreshEditor();
}

bool EditorFrame::showEditingPreview() {
    if (!editing_preview_ || !editingPreviewMatches(*editing_preview_) ||
        (!crop_editing_ && !editing_control_points_))
        return false;
    if (canvas_->hasActiveInteraction()) {
        quality_preview_timer_.StartOnce(100);
        return false;
    }
    const auto result = editing_preview_;
    canvas_->setLoading(false);
    if (!result->error.empty()) {
        if (crop_editing_)
            finishCropEditing(false);
        recordWarning(result->error.about(std::get<0>(result->key).filename().u8string()),
                      WarnedImage{sourceKey(result->key), std::get<2>(result->key)});
        showNoStalePicture(result->key);
        return true;
    }
    stopDisplayedPageRender();
    if (crop_editing_) {
        const bool first = !crop_editing_->editor;
        if (first)
            crop_editing_->editor.emplace(result->crop_setup);
        else
            crop_editing_->editor->update(result->crop_setup);
        crop_editing_->uncropped = result->uncropped;
        crop_editing_->automatic = result->automatic_crop;
        const bool field_focused = withFocusedTextField([](auto *) {});
        canvas_->setCropPreview(result->preview, &*crop_editing_->editor,
                                !field_focused && !page_field_focus_);
        cropBoxChanged();
    } else
        canvas_->setControlPointPreview(result->preview, result->crop_setup);
    return true;
}

void EditorFrame::refreshCropPreview(std::optional<SourceKey> source,
                                     const std::optional<std::set<std::size_t>> &only) {
    if (document_->state.images.empty() || (!source && selectedPendingImage()))
        return;
    const auto found = source ? findImage(document_->state, *source)
                              : document_->state.images.begin() + document_->state.active_image;
    if (found == document_->state.images.end())
        return;
    const auto image = *found;
    const auto key = sourceKey(*image.document);
    if (sourceIsMissing(key.first))
        return;
    std::vector<std::size_t> pages{image.page};
    if (source)
        for (std::size_t page = 0; page < image.document->pages.size(); ++page)
            if (page != image.page && (!only || only->count(page)))
                pages.push_back(page);
    for (const auto page : pages) {
        forgetPreviews({key.first, key.second, page});
        queuePreview(image, page);
    }
    prepareEditingPreview();
    const bool interactive = displayed_page_ == previewKey(image);
    auto &previous = crop_preview_channels_[key];
    if (previous)
        previous->disconnect();
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    previous = channel;
    auto &slot = crop_preview_jobs_[key];
    if (!slot)
        slot = std::make_shared<dewarper::gui::BackgroundJobs::LatestJob>();
    try {
        application().jobs().launchLatest(
            slot, channel,
            [channel, image, interactive, pages = std::move(pages),
             previews = document_->state.previews] {
                const auto previewOf = [&](std::size_t page) -> std::shared_ptr<CropPreviewResult> {
                    engine::PipelineCallbacks callbacks;
                    callbacks.cancelled = [channel] { return channel->isCancelled(); };
                    callbacks.interactive = interactive && page == image.page;
                    const engine::WorkPriorityScope priority(
                        callbacks.interactive ? engine::WorkPriority::Display
                                              : engine::WorkPriority::Background);
                    auto result = std::make_shared<CropPreviewResult>();
                    result->key = {image.document->source_path, image.document->source_frame, page};
                    result->document = image.document;
                    result->options = previewRendering(image.renderOptions(page));
                    try {
                        result->preview = cachedPreview(image.document, page, result->options,
                                                        page == image.page ? kDisplayedPreviewSize
                                                                           : kSidebarPreviewSize,
                                                        callbacks, previews);
                    } catch (const engine::OperationCancelled &) {
                        return nullptr;
                    } catch (const engine::SourceApparentlyChanged &error) {
                        result->error = engine::describe(error);
                        result->apparently_changed = true;
                    } catch (const std::exception &error) {
                        result->error = engine::describe(error);
                    }
                    return result;
                };
                std::vector<std::shared_ptr<CropPreviewResult>> siblings(pages.size());
                std::vector<std::exception_ptr> failures(pages.size());
                bool go_on = false;
                engine::detail::runIsolated([&] {
                    engine::detail::TasksBeside beside;
                    if (pages.size() > 1)
                        beside.run([&] {
                            for (std::size_t k = 1; k < pages.size(); ++k) {
                                if (channel->isCancelled())
                                    return;
                                try {
                                    siblings[k] = previewOf(pages[k]);
                                } catch (...) {
                                    failures[k] = std::current_exception();
                                    return;
                                }
                                if (!siblings[k] || siblings[k]->apparently_changed)
                                    return;
                            }
                        });
                    if (channel->isCancelled())
                        return;
                    const auto selected = previewOf(pages.front());
                    if (!selected)
                        return;
                    postPayload(channel, kCropPreviewFinished, selected);
                    go_on = !selected->apparently_changed;
                });
                for (std::size_t k = 1; go_on && k < pages.size(); ++k) {
                    if (failures[k])
                        std::rethrow_exception(failures[k]);
                    if (!siblings[k])
                        break;
                    postPayload(channel, kCropPreviewFinished, siblings[k]);
                    go_on = !siblings[k]->apparently_changed;
                }
            });
    } catch (const std::exception &error) {
        channel->disconnect();
        crop_preview_channels_.erase(key);
        updatePendingPreviewLoading();
        recordWarning(
            wxString::Format(_("could not start preview rendering: %s"), errorText(error)),
            displayPath(key.first.filename()), {}, WarnedImage{key, std::nullopt});
    }
    for (std::size_t page = 0; page < image.document->pages.size(); ++page)
        refreshSidebarPage({key.first, key.second, page});
    pumpTasksSoon();
}

void EditorFrame::cropPreviewFinished(wxThreadEvent &event) {
    const auto result = event.GetPayload<std::shared_ptr<CropPreviewResult>>();
    const auto source = sourceKey(result->key);
    const auto channel = crop_preview_channels_.find(source);
    if (channel == crop_preview_channels_.end() || !channel->second->accepts(event))
        return;
    const auto file_name = source.first.filename().u8string();
    if (result->source_preview) {
        crop_preview_channels_.erase(channel);
        pumpTasksSoon();
        if (previewDisposition(result->key, dewarper::gui::PreviewPurpose::Original) ==
            dewarper::gui::PreviewDisposition::Discard)
            return;
        if (!result->error.empty()) {
            updatePendingPreviewLoading();
            recordWarning(result->error.about(file_name), WarnedImage{source, std::nullopt});
            return;
        }
        source_previews_.set(source, result->preview);
        source_preview_seen_.insert(source);
        trimPreviewMemory();
        if (displayed_page_ && *displayed_page_ == result->key)
            refreshPendingPreview();
        return;
    }
    if (result->apparently_changed) {
        correctChangedImageAgain(source);
        return;
    }
    const auto found =
        std::find_if(document_->state.images.begin(), document_->state.images.end(),
                     [&](const auto &image) { return image.document == result->document; });
    const auto page = std::get<2>(result->key);
    const auto disposition = previewDisposition(
        result->key, dewarper::gui::PreviewPurpose::Corrected, result->document, result->options);
    if (disposition == dewarper::gui::PreviewDisposition::Discard)
        return;
    auto page_warnings = result->preview.warnings;
    if (!result->error.empty())
        page_warnings.push_back(result->error);
    const auto key = cropModeKey(*found, page);
    document_->state.gui_state["processing_warnings"][key] = englishLines(page_warnings);
    updateCropReviewBar();
    const WarnedImage warned{source, page};
    if (!result->error.empty()) {
        recordWarning(result->error.about(file_name), warned);
        if (disposition == dewarper::gui::PreviewDisposition::Display)
            showNoStalePicture(result->key);
        return;
    }
    const bool crop_reviewed = engine::cropReviewed(document_->state, key);
    for (const auto &warning : result->preview.warnings)
        if (!crop_reviewed || !engine::isCropReviewWarning(warning.english()))
            recordWarning(warning.about(file_name), warned);
    storePreview(result->key, result->preview);
    if (disposition == dewarper::gui::PreviewDisposition::Display) {
        canvas_->setPreview(result->preview);
        if ((editingCrop() || editing_control_points_) && modePageEditable())
            canvas_->setLoading(true);
    }
    updateSettings();
    refreshEditor();
}

void EditorFrame::renderDisplayedPage() {
    const auto &state = document_->state;
    if (closing_ || busy_ || state.images.empty() || selectedPendingImage() ||
        sourceIsMissing(state.current().document->source_path)) {
        stopDisplayedPageRender();
        return;
    }
    if ((editingCrop() || editing_control_points_) && modePageEditable()) {
        if (editingCrop()) {
            resumeCropEditing();
            prepareEditingPreview();
            if (crop_editing_ && !canvas_->showsCropEditor())
                canvas_->setLoading(true);
        } else
            resumeControlPreview();
        if (canvas_->showsCropEditor() || canvas_->showsControlPointPreview())
            return;
    }
    const auto &image = state.current();
    if (display_channel_)
        display_channel_->disconnect();
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    display_channel_ = channel;
    canvas_->setLoading(true);
    auto result = std::make_shared<DisplayedRender>();
    result->key = previewKey(image);
    result->document = image.document;
    result->options = previewRendering(image.renderOptions(image.page));
    const bool show_placeholder = !canvas_->hasImage();
    try {
        application().jobs().launchLatest(
            display_job_, channel, [channel, result, show_placeholder, previews = state.previews] {
                const engine::WorkPriorityScope priority(engine::WorkPriority::Display);
                engine::PipelineCallbacks callbacks;
                callbacks.interactive = true;
                callbacks.cancelled = [channel] { return channel->isCancelled(); };
                try {
                    const auto page = std::get<2>(result->key);
                    if (show_placeholder) {
                        const auto location = previews->location(
                            result->document, page, result->options, {240, 320}, callbacks);
                        if (const auto saved = location.read()) {
                            auto interim = std::make_shared<DisplayedRender>(*result);
                            interim->interim = true;
                            interim->preview = PreparedPreview{*saved};
                            interim->preview.rgb = dewarper::gui::displayRgb(interim->preview);
                            attachDetailSource(interim->preview, result->document, page,
                                               result->options, previews);
                            postPayload(channel, kDisplayRendered, std::move(interim));
                        }
                    }
                    result->preview =
                        cachedPreviewWithRendering(result->document, page, result->options,
                                                   kDisplayedPreviewSize, callbacks, previews);
                } catch (const engine::OperationCancelled &) {
                    return;
                } catch (const engine::SourceApparentlyChanged &error) {
                    result->error = engine::describe(error);
                    result->apparently_changed = true;
                } catch (const std::exception &error) {
                    result->error = engine::describe(error);
                }
                postPayload(channel, kDisplayRendered, result);
            });
    } catch (const std::exception &) {
        display_channel_.reset();
        canvas_->setLoading(false);
    }
}

void EditorFrame::displayedPageRendered(wxThreadEvent &event) {
    if (!display_channel_ || !display_channel_->accepts(event))
        return;
    const auto result = event.GetPayload<std::shared_ptr<DisplayedRender>>();
    const auto source = sourceKey(result->key);
    if (!result->interim) {
        display_channel_.reset();
        canvas_->setLoading(false);
    }
    if (result->apparently_changed) {
        correctChangedImageAgain(source);
        pumpTasks();
        return;
    }
    auto &state = document_->state;
    const auto page = std::get<2>(result->key);
    const auto found = findImage(state, source);
    const auto disposition = previewDisposition(
        result->key, dewarper::gui::PreviewPurpose::Corrected, result->document, result->options);
    if (disposition != dewarper::gui::PreviewDisposition::Discard) {
        if (result->interim) {
            if (disposition == dewarper::gui::PreviewDisposition::Display) {
                storePreview(result->key, result->preview);
                canvas_->setPreview(result->preview);
                canvas_->setLoading(true);
            }
            return;
        }
        const auto file_name = source.first.filename().u8string();
        auto page_warnings = result->preview.warnings;
        if (!result->error.empty())
            page_warnings.push_back(result->error);
        const auto key = cropModeKey(*found, page);
        state.gui_state["processing_warnings"][key] = englishLines(page_warnings);
        updateCropReviewBar();
        const WarnedImage warned{source, page};
        if (!result->error.empty()) {
            recordWarning(result->error.about(file_name), warned);
            if (disposition == dewarper::gui::PreviewDisposition::Display)
                showNoStalePicture(result->key);
        } else {
            const bool crop_reviewed = engine::cropReviewed(state, key);
            for (const auto &warning : result->preview.warnings)
                if (!crop_reviewed || !engine::isCropReviewWarning(warning.english()))
                    recordWarning(warning.about(file_name), warned);
            storePreview(result->key, result->preview);
            queuePreview(*found, page);
            if (disposition == dewarper::gui::PreviewDisposition::Display) {
                canvas_->setPreview(result->preview);
                if ((editingCrop() || editing_control_points_) && modePageEditable())
                    canvas_->setLoading(true);
            }
        }
        updateSettings();
        refreshEditor();
    }
    if (result->interim)
        return;
    if (editing_preview_requested_ && (editingCrop() || editing_control_points_) &&
        modePageEditable() && !canvas_->showsCropEditor() && !canvas_->showsControlPointPreview())
        canvas_->setLoading(true);
    pumpTasks();
}

void EditorFrame::showNoStalePicture(const PreviewKey &key) {
    if (following_picture_ != key || displayed_page_ != key)
        return;
    following_picture_.reset();
    canvas_->setPreview({});
    refreshEditor();
}

void EditorFrame::stopDisplayedPageRender() {
    canvas_->setLoading(false);
    if (!display_channel_)
        return;
    display_channel_->disconnect();
    display_channel_.reset();
    CallAfter([this] { pumpTasks(); });
}

void EditorFrame::taskPreviewFinished(wxThreadEvent &event) {
    const auto result = event.GetPayload<std::shared_ptr<TaskPreview>>();
    const auto *task = tasks_.find(result->task);
    if (!task || !task->channel || !task->channel->accepts(event))
        return;
    if (previewDisposition(result->key, dewarper::gui::PreviewPurpose::Corrected,
                           result->document.lock(),
                           result->options) == dewarper::gui::PreviewDisposition::Discard)
        return;
    const bool current_format = result->format == cached_image_format_preference &&
                                result->format == document_->state.previews->disk->imageFormat();
    if (result->prepared && current_format)
        prepared_page_previews_[result->key] = {result->document, result->options};
    if (!result->display.bgr.empty() && current_format &&
        (result->source_refreshed || pending_quality_pages_.count(result->key))) {
        pending_quality_pages_.erase(result->key);
        if (cached_previews_.count(result->key) || displayed_page_ == result->key)
            storePreview(result->key, result->display);
        if (displayed_page_ == result->key) {
            pending_quality_preview_ = result;
            publishQualityPreview();
        }
    }
    if (cached_previews_.count(result->key))
        cached_thumbnails_[result->key] =
            thumbnailBitmap(shownPixels(result->preview), image_list_);
    else
        storePreview(result->key, result->preview);
    refreshSidebarPage(result->key);
}

void EditorFrame::publishQualityPreview() {
    if (closing_)
        return;
    if (canvas_->hasActiveInteraction()) {
        quality_preview_timer_.StartOnce(100);
        return;
    }
    const auto result = std::move(pending_quality_preview_);
    if (!result) {
        showEditingPreview();
        return;
    }
    if (result->format != cached_image_format_preference ||
        result->format != document_->state.previews->disk->imageFormat() ||
        displayed_page_ != result->key)
        return;
    const auto disposition =
        previewDisposition(result->key, dewarper::gui::PreviewPurpose::Corrected,
                           result->document.lock(), result->options);
    if (disposition == dewarper::gui::PreviewDisposition::Discard)
        return;
    if (disposition == dewarper::gui::PreviewDisposition::Display)
        canvas_->setPreview(result->display);
    discardEditingPreview();
    prepareEditingPreview();
}

void EditorFrame::followPreviewCachePreference() {
    const auto path =
        document_->GetDocumentSaved() ? filePath(document_->GetFilename()) : fs::path{};
    const auto previews = document_->state.previews;
    previews->setImageFormat(cached_image_format_preference);
    if (cache_conversion_channel_)
        cache_conversion_channel_->disconnect();
    writer_.enqueue([this, channel = write_channel_, previews, path] {
        previews->setProject(path, preview_cache_alongside_preference);
        postUiCall(channel, [this, previews] {
            if (document_->state.previews == previews)
                refreshPreviewCacheFormat(true);
        });
    });
}

void EditorFrame::refreshPreviewCacheFormat(bool force) {
    if (closing_)
        return;
    const auto previews = document_->state.previews;
    const auto format = cached_image_format_preference.load();
    if (!force && configured_preview_context_.lock() == previews &&
        configured_cache_format_ == format)
        return;
    if (cache_conversion_channel_)
        cache_conversion_channel_->disconnect();
    previews->setImageFormat(format);
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    cache_conversion_channel_ = channel;
    try {
        application().jobs().launchLatest(cache_conversion_job_, channel, [previews, channel] {
            const engine::WorkPriorityScope priority(engine::WorkPriority::Background);
            engine::PipelineCallbacks callbacks;
            callbacks.cancelled = [channel] { return channel->isCancelled(); };
            previews->transcodeExisting(callbacks);
        });
        configured_preview_context_ = previews;
        if (configured_cache_format_ != format) {
            for (const auto &[key, preview] : cached_previews_)
                pending_quality_pages_.insert(key);
            if (displayed_page_)
                pending_quality_pages_.insert(*displayed_page_);
        }
        configured_cache_format_ = format;
        prepared_page_previews_.clear();
        queuePreviews();
    } catch (const std::exception &) {
        cache_conversion_channel_.reset();
    }
}

void EditorFrame::prunePreviewCache() {
    if (closing_ || cache_cleanup_running_ || !document_->state.previews->retirementDue())
        return;
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    cache_cleanup_channel_ = channel;
    cache_cleanup_running_ = true;
    try {
        application().jobs().launch(channel, [this, channel, previews = document_->state.previews] {
            const engine::WorkPriorityScope priority(engine::WorkPriority::Background);
            previews->pruneRetired();
            postUiCall(channel, [this] { cache_cleanup_running_ = false; });
        });
    } catch (const std::exception &) {
        cache_cleanup_running_ = false;
    }
}
} // namespace dewarper::app
