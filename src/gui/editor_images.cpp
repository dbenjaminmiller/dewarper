#include "editor_frame.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "dewarper/export_policy.hpp"

#include <wx/wx.h>
#include <wx/config.h>
#include <wx/filedlg.h>
#include <wx/msgdlg.h>

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace dewarper::app {
namespace {
bool mergeCompletedImport(EditorState &state, const ImportUpdate &update) {
    const auto pending =
        std::find_if(state.pending_images.begin(), state.pending_images.end(),
                     [&](const PendingImage &image) { return image.key() == update.source; });
    if (pending == state.pending_images.end())
        return false;
    const auto draft = pending->draft;
    const auto source = engine::sourceKey(*update.image.document);
    const auto pages = update.image.document->pages.size();
    if (!engine::mergeCorrectedImage(state, update.image, update.applied_settings))
        return false;
    if (draft)
        for (std::size_t page = 0; page < pages; ++page)
            state.drafts[{source, pages, page}] = *draft;
    sortProjectImages(state);
    return true;
}
} // namespace

void EditorFrame::restorePageFieldFocus() {
    if (!page_field_focus_)
        return;
    const auto &pending = *page_field_focus_;
    auto *focus = wxWindow::FindFocus();
    if (!pending.field || displayed_page_ != pending.page ||
        (focus != pending.field.get() && focus != pending.fallback.get())) {
        page_field_focus_.reset();
        return;
    }
    if (!pending.field->IsEnabled())
        return;
    const auto saved = *std::exchange(page_field_focus_, std::nullopt);
    saved.field->SetFocus();
    withTextField(saved.field.get(), [&](auto *field) {
        const long length = field->GetValue().length();
        field->SetSelection(saved.all ? 0 : std::min(saved.from, length),
                            saved.all ? length : std::min(saved.to, length));
    });
}

bool EditorFrame::paneKey(wxKeyEvent &event) {
    if (!pane_navigation_.handle(event, this, {image_list_, canvas_, settings_container_},
                                 settings_tabs_))
        return false;
    page_field_focus_.reset();
    return true;
}

bool EditorFrame::fieldPageKey(wxKeyEvent &event) {
    const int key = event.GetKeyCode();
    if (event.HasAnyModifiers() ||
        (key != WXK_PAGEUP && key != WXK_PAGEDOWN && key != WXK_HOME && key != WXK_END &&
         key != WXK_NUMPAD_PAGEUP && key != WXK_NUMPAD_PAGEDOWN && key != WXK_NUMPAD_HOME &&
         key != WXK_NUMPAD_END))
        return false;
    restorePageFieldFocus();
    auto *field = page_field_focus_ ? page_field_focus_->field.get() : wxWindow::FindFocus();
    if (!field || wxGetTopLevelParent(field) != this)
        return false;
    PageFieldFocus saved;
    if (page_field_focus_)
        saved = *page_field_focus_;
    else if (!withTextField(field, [&](auto *text) {
                 saved.field = field;
                 text->GetSelection(&saved.from, &saved.to);
                 saved.all =
                     saved.from == 0 && saved.to == static_cast<long>(text->GetValue().length());
             }))
        return false;
    page_field_focus_.reset();
    applyTypedFields();
    pageKey(event);
    if (displayed_page_) {
        saved.page = *displayed_page_;
        saved.fallback = wxWindow::FindFocus();
        page_field_focus_ = saved;
        restorePageFieldFocus();
    }
    return true;
}

bool EditorFrame::pageKey(wxKeyEvent &event) {
    if (event.HasAnyModifiers())
        return false;
    switch (event.GetKeyCode()) {
    case WXK_PAGEDOWN:
    case WXK_NUMPAD_PAGEDOWN:
        showPage(PageStep::Next);
        return true;
    case WXK_PAGEUP:
    case WXK_NUMPAD_PAGEUP:
        showPage(PageStep::Previous);
        return true;
    case WXK_HOME:
    case WXK_NUMPAD_HOME:
        showPage(PageStep::First);
        return true;
    case WXK_END:
    case WXK_NUMPAD_END:
        showPage(PageStep::Last);
        return true;
    default:
        return false;
    }
}

void EditorFrame::showPage(PageStep step) {
    const int count = static_cast<int>(sidebar_pages_.size());
    if (count == 0 || busy_)
        return;
    const int current = image_list_->GetCurrent();
    int row = 0;
    switch (step) {
    case PageStep::First:
        row = 0;
        break;
    case PageStep::Last:
        row = count - 1;
        break;
    case PageStep::Next:
        row = current == wxNOT_FOUND ? 0 : std::min(current + 1, count - 1);
        break;
    case PageStep::Previous:
        row = current == wxNOT_FOUND ? count - 1 : std::max(current - 1, 0);
        break;
    }
    if (row == current && selectedSidebarPages().size() == 1) {
        image_list_->selectOnly(row);
        return;
    }
    image_list_->selectOnly(row);
    selectImage();
}

void EditorFrame::showDisplayedRow() {
    if (!displayed_page_)
        return;
    for (std::size_t row = 0; row < sidebar_pages_.size(); ++row) {
        const auto &entry = sidebar_pages_[row];
        if (PreviewKey{entry.source.first, entry.source.second, entry.page} == *displayed_page_) {
            image_list_->DeselectAll();
            image_list_->Select(row);
            image_list_->SetCurrent(static_cast<int>(row));
            return;
        }
    }
}

void EditorFrame::selectImage() {
    const int selection = image_list_->GetCurrent();
    if (selection < 0 || static_cast<std::size_t>(selection) >= sidebar_pages_.size())
        return;
    const auto row = sidebar_pages_[selection];
    const auto image = document_->state.imageOf(row.source);
    if (image ? row.page >= document_->state.images[*image].document->pages.size()
              : !pendingImage(row.source)) {
        refreshSidebar();
        return;
    }
    const PreviewKey page{row.source.first, row.source.second, row.page};
    if (displayed_page_ != page)
        enterAnalysisSize();
    if (image && busy_) {
        showDisplayedRow();
        return;
    }
    if (displayed_page_ != page) {
        applyExportSizing();
        applyCropMargin();
        discardEditingPreview();
        if (displayed_page_) {
            const auto previous = crop_preview_channels_.find(sourceKey(*displayed_page_));
            if (previous != crop_preview_channels_.end())
                previous->second->disconnect();
        }
    }
    if (crop_editing_ && displayed_page_ != page) {
        finishCropEditing(true, false);
        crop_mode_active_ = true;
    }
    const bool was_displayed = displayed_page_ == page;
    if (!was_displayed)
        canvas_->showAnotherPage(wxConfigBase::Get()->ReadBool(kKeepViewKey, false));
    displayed_page_ = page;
    cached_previews_.touch(page);
    if (!was_displayed)
        prioritizeDisplayedPage();
    if (!image) {
        stopDisplayedPageRender();
        const auto preview = cached_previews_.find(page);
        if (preview != cached_previews_.end())
            canvas_->setPreview(preview->second);
        else
            canvas_->setPreview({});
        updateSettings();
        refreshEditor();
        refreshPendingPreview();
        return;
    }
    if (*image == document_->state.active_image && row.page == document_->state.current().page &&
        was_displayed)
        return;
    document_->state.active_image = *image;
    document_->state.current().page = row.page;
    const auto cached = cached_previews_.find(page);
    canvas_->setPreview(cached != cached_previews_.end() ? cached->second : PreparedPreview{});
    if (cached == cached_previews_.end() || !displaySized(cached->second))
        renderDisplayedPage();
    else
        stopDisplayedPageRender();
    updateSettings();
    refreshEditor();
    updateCorrectPanel();
}

void EditorFrame::addImagesDialog() {
    if (busy_)
        return;
#ifdef __WXOSX__
    if (const auto paths = dewarper::gui::chooseOpenFiles(
            this, document_->presenting_dialog, _("Add Images to Project"), kImagePatterns))
        addImages(*paths);
#else
    wxFileDialog dialog(this, _("Add Images to Project"), "", "", imageFilesFilter(),
                        wxFD_OPEN | wxFD_FILE_MUST_EXIST | wxFD_MULTIPLE);
    if (dialog.ShowModal() != wxID_OK)
        return;
    wxArrayString paths;
    dialog.GetPaths(paths);
    addImages(paths);
#endif
}

wxString EditorFrame::correctedSidebarCaption(const engine::ProjectImage &image,
                                              std::size_t page) const {
    wxString caption;
    const auto append = [&](const wxString &part) {
        if (!caption.empty())
            caption += wxS(" · ");
        caption += part;
    };
    const auto &source = *image.document;
    if (engine::listedFrameCount(source) > 1)
        append(wxString::Format(_("TIFF page %zu"), source.source_frame + 1));
    if (source.pages.size() == 2)
        append(page == 0 ? _("Page A") : _("Page B"));
    if (sourceIsMissing(source.source_path))
        append(_("Source Missing"));
    else if (!image.pageEnabled(page))
        append(_("Disabled"));
    const auto key = sourceKey(source);
    bool pending = false, running = false;
    for (const auto &correction : document_->state.corrections)
        if (correction.image == key && (correction.page == page || correction.page == kWholeImage))
            pending = true;
    if (pending) {
        for (const auto &task : tasks_.tasks())
            running = running || (task.kind == dewarper::gui::TaskKind::ApplySettings &&
                                  task.state == dewarper::gui::TaskState::Running &&
                                  SourceKey{task.source, task.frame} == key &&
                                  (task.page == page || task.page == kWholeImage));
        append(running ? _(L"Correcting…") : _(L"Waiting…"));
    }
    return caption;
}

void EditorFrame::refreshSidebarPage(const PreviewKey &key) {
    const auto found = sidebar_order_.find(key);
    if (found == sidebar_order_.end() || found->second >= sidebar_pages_.size())
        return;
    const auto &row = sidebar_pages_[found->second];
    dewarper::gui::ImageSidebarRow shown;
    shown.filename = displayName(std::get<0>(key));
    shown.identity = displayText(nlohmann::json::array({std::get<0>(key).generic_u8string(),
                                                        std::get<1>(key), std::get<2>(key)})
                                     .dump());
    if (const auto index = document_->state.imageOf(row.source)) {
        const auto &image = document_->state.images[*index];
        if (row.page >= image.document->pages.size()) {
            refreshSidebarSoon();
            return;
        }
        shown.caption = correctedSidebarCaption(image, row.page);
        shown.enabled = image.pageEnabled(row.page);
    } else if (const auto *pending = pendingImage(row.source)) {
        shown.caption = pendingSidebarCaption(*pending);
        shown.enabled = pending->enabled;
    } else {
        refreshSidebarSoon();
        return;
    }
    if (const auto thumbnail = cached_thumbnails_.find(key); thumbnail != cached_thumbnails_.end())
        shown.thumbnail = thumbnail->second;
    else if (const auto thumbnail = photograph_thumbnails_.find(key);
             thumbnail != photograph_thumbnails_.end())
        shown.thumbnail = thumbnail->second;
    image_list_->setRow(found->second, std::move(shown));
}

void EditorFrame::refreshSidebarRows(const fs::path &source) {
    for (auto row = sidebar_order_.lower_bound({source, 0, 0});
         row != sidebar_order_.end() && std::get<0>(row->first) == source; ++row)
        refreshSidebarPage(row->first);
}

void EditorFrame::refreshSidebarSelection() {
    if (!displayed_page_)
        return;
    const auto source = sourceKey(*displayed_page_);
    for (auto row = sidebar_order_.lower_bound({source.first, source.second, 0});
         row != sidebar_order_.end() && sourceKey(row->first) == source; ++row)
        refreshSidebarPage(row->first);
}

void EditorFrame::refreshSidebar() {
    sidebar_timer_.Stop();
    if (!canvas_->hasImage())
        canvas_->Refresh();
    const auto selected_pages = selectedSidebarPages();
    const std::set<PreviewKey> selected_keys(selected_pages.begin(), selected_pages.end());
    const bool had_rows = !sidebar_pages_.empty();
    struct Row {
        SidebarPage page;
        wxString order, filename, caption;
        cv::Mat pixels;
        const PreparedPreview *preview = nullptr;
        bool enabled = true;
        bool corrected = false;
    };
    std::vector<Row> rows;
    for (const auto &image : document_->state.images) {
        const auto &source = *image.document;
        for (std::size_t page = 0; page < source.pages.size(); ++page) {
            Row row{{sourceKey(source), page},
                    displayPath(source.source_path.filename()),
                    displayName(source.source_path),
                    {},
                    {}};
            row.caption = correctedSidebarCaption(image, page);
            row.enabled = image.pageEnabled(page);
            row.corrected = true;
            const auto found =
                cached_previews_.find({source.source_path, source.source_frame, page});
            if (found != cached_previews_.end())
                row.preview = &found->second;
            else
                row.pixels = engine::analysisPixelsIfLoaded(source);
            rows.push_back(std::move(row));
        }
    }
    for (const auto &image : document_->state.pending_images) {
        Row row{{image.key(), 0},
                displayPath(image.source.filename()),
                displayName(image.source),
                pendingSidebarCaption(image),
                {}};
        row.enabled = image.enabled;
        const auto found = cached_previews_.find({image.source, image.frame, 0});
        if (found != cached_previews_.end())
            row.pixels = found->second.bgr;
        rows.push_back(std::move(row));
    }
    const auto row_key = [](const Row &row) {
        return PreviewKey{row.page.source.first, row.page.source.second, row.page.page};
    };
    std::set<PreviewKey> row_keys;
    for (const auto &row : rows)
        row_keys.insert(row_key(row));
    const bool same_order = row_keys.size() == rows.size() &&
                            rows.size() == sidebar_order_.size() &&
                            std::all_of(rows.begin(), rows.end(), [&](const Row &row) {
                                const auto place = sidebar_order_.find(row_key(row));
                                return place != sidebar_order_.end() && place->second < rows.size();
                            });
    if (same_order) {
        auto unordered = std::move(rows);
        rows.resize(unordered.size());
        for (auto &row : unordered)
            rows[sidebar_order_.at(row_key(row))] = std::move(row);
    } else {
        std::stable_sort(rows.begin(), rows.end(), [](const Row &left, const Row &right) {
            const int names = left.order.Lower().Cmp(right.order.Lower());
            if (names != 0)
                return names < 0;
            return std::tie(left.page.source.first, left.page.source.second, left.page.page) <
                   std::tie(right.page.source.first, right.page.source.second, right.page.page);
        });
        sidebar_order_.clear();
        for (std::size_t i = 0; i < rows.size(); ++i)
            sidebar_order_[row_key(rows[i])] = i;
    }
    std::optional<PreviewKey> selected = displayed_page_;
    if (!selectedPendingImage() && !document_->state.images.empty())
        selected = previewKey(document_->state.current());
    std::optional<PreviewKey> current_out_of_view;
    if (const int current = image_list_->GetCurrent();
        current >= 0 && static_cast<std::size_t>(current) < sidebar_pages_.size()) {
        const auto row = static_cast<std::size_t>(current);
        const auto [first, last] = image_list_->visibleRows();
        const auto &page = sidebar_pages_[row];
        if (row < first || row >= last)
            current_out_of_view = PreviewKey{page.source.first, page.source.second, page.page};
    }
    const auto scrolled = image_list_->scrolledTo();
    const bool was_updating = updating_settings_;
    updating_settings_ = true;
    sidebar_pages_.clear();
    std::vector<dewarper::gui::ImageSidebarRow> items;
    std::map<PreviewKey, wxBitmap> photographs;
    int selected_row = wxNOT_FOUND;
    for (const auto &row : rows) {
        const auto key = row_key(row);
        if (selected && *selected == key)
            selected_row = static_cast<int>(items.size());
        sidebar_pages_.push_back(row.page);
        wxBitmap thumbnail;
        if (const auto kept = cached_thumbnails_.find(key); kept != cached_thumbnails_.end())
            thumbnail = kept->second;
        else if (row.corrected && !row.preview) {
            const auto shown = photograph_thumbnails_.find(key);
            thumbnail = shown != photograph_thumbnails_.end()
                            ? shown->second
                            : thumbnailBitmap(row.pixels, image_list_);
            if (thumbnail.IsOk())
                photographs[key] = thumbnail;
        } else
            thumbnail = cached_thumbnails_[key] =
                thumbnailBitmap(row.preview ? shownPixels(*row.preview) : row.pixels, image_list_);
        items.push_back({row.filename, row.caption, thumbnail, row.enabled});
        items.back().identity =
            displayText(nlohmann::json::array({std::get<0>(key).generic_u8string(),
                                               std::get<1>(key), std::get<2>(key)})
                            .dump());
    }
    photograph_thumbnails_ = std::move(photographs);
    image_list_->setRows(std::move(items));
    if (!same_order) {
        image_list_->DeselectAll();
        bool restored_selection = false;
        for (std::size_t index = 0; index < sidebar_pages_.size(); ++index) {
            const auto &row = sidebar_pages_[index];
            if (selected_keys.count({row.source.first, row.source.second, row.page})) {
                image_list_->Select(index);
                restored_selection = true;
            }
        }
        if (selected_row >= 0 && (!had_rows || (!selected_keys.empty() && !restored_selection)))
            image_list_->Select(static_cast<std::size_t>(selected_row));
    }
    if (selected_row >= 0 && selected == current_out_of_view)
        image_list_->keepCurrent(selected_row, scrolled);
    else
        image_list_->SetCurrent(selected_row);
    if (!same_order)
        prioritizeVisibleRows();
    updating_settings_ = was_updating;
    trimPreviewMemory();
    refreshWarnings();
}

wxString EditorFrame::pendingSidebarCaption(const PendingImage &image) const {
    wxString status = _("Not corrected");
    const auto *task = tasks_.findWork(image.inspected ? dewarper::gui::TaskKind::Correction
                                                       : dewarper::gui::TaskKind::Inspect,
                                       image.source, image.frame);
    if (sourceIsMissing(image.source))
        status = _("Source Missing");
    else if (failed_imports_.count(image.key()) ||
             (task && task->state == dewarper::gui::TaskState::Failed))
        status = _("Could not be corrected");
    else if (deferred_sources_.count(image.key()) ||
             (task && task->state == dewarper::gui::TaskState::Running))
        status = _(L"Correcting…");
    else if (task && task->state == dewarper::gui::TaskState::Queued)
        status = _(L"Waiting…");
    wxString caption;
    if (image.frame_count > 1)
        caption = wxString::Format(_("TIFF page %zu"), image.frame + 1) + wxS(" · ");
    caption += status;
    if (!image.enabled)
        caption += wxS(" · ") + _("Disabled");
    return caption;
}
void EditorFrame::refreshSidebarStatus(const SourceKey &key) {
    const auto row = sidebar_order_.find({key.first, key.second, 0});
    if (row == sidebar_order_.end())
        return;
    if (const auto *image = pendingImage(key))
        image_list_->setCaption(row->second, pendingSidebarCaption(*image));
    else if (const auto index = document_->state.imageOf(key)) {
        const auto &image = document_->state.images[*index];
        for (auto page = sidebar_order_.lower_bound({key.first, key.second, 0});
             page != sidebar_order_.end() && sourceKey(page->first) == key; ++page)
            if (std::get<2>(page->first) < image.document->pages.size() &&
                page->second < sidebar_pages_.size())
                image_list_->setCaption(page->second,
                                        correctedSidebarCaption(image, std::get<2>(page->first)));
    }
}

void EditorFrame::refreshSidebarSoon() {
    if (!closing_ && !sidebar_timer_.IsRunning())
        sidebar_timer_.StartOnce(100);
}

void EditorFrame::importUpdated(wxThreadEvent &event) {
    const auto update = event.GetPayload<std::shared_ptr<ImportUpdate>>();
    const auto *task = tasks_.find(update->task);
    if (!task || !task->channel || !task->channel->accepts(event))
        return;
    switch (update->kind) {
    case ImportUpdate::Kind::Inspected:
    case ImportUpdate::Kind::Corrected:
        if (busy_) {
            deferred_imports_.push_back(update);
            deferred_sources_.insert(update->source);
        } else if (update->kind == ImportUpdate::Kind::Inspected)
            applyInspection(*update);
        else
            mergeCorrectedImport(*update);
        return;
    case ImportUpdate::Kind::Thumbnail: {
        const auto disposition =
            previewDisposition({update->source.first, update->source.second, 0},
                               dewarper::gui::PreviewPurpose::Original);
        if (disposition == dewarper::gui::PreviewDisposition::Discard)
            return;
        const bool displayed = disposition == dewarper::gui::PreviewDisposition::Display;
        if (!update->previews.empty()) {
            source_previews_.set(update->source, update->previews.front());
            source_preview_seen_.insert(update->source);
            storePreview({update->source.first, update->source.second, 0},
                         update->previews.front());
            trimPreviewMemory();
            if (displayed)
                canvas_->setPreview(update->previews.front());
        }
        if (!displayed) {
            refreshSidebarPage({update->source.first, update->source.second, 0});
            return;
        }
        updateSettings();
        refreshEditor();
        refreshPendingPreview();
        return;
    }
    }
}

void EditorFrame::applyInspection(const ImportUpdate &update) {
    auto &state = document_->state;
    std::vector<PendingImage> listing;
    for (const auto frame : update.frames) {
        listing.push_back({update.source.first, frame, update.frames.size(), true});
        listing.back().inspection = update.inspection;
    }
    const auto expand = [&](EditorState &target) {
        std::set<SourceKey> held;
        for (const auto &image : target.images)
            held.insert(sourceKey(*image.document));
        for (const auto &image : target.pending_images)
            if (image.inspected)
                held.insert(image.key());
        std::vector<PendingImage> lacking;
        for (const auto &image : listing)
            if (!held.count(image.key()))
                lacking.push_back(image);
        if (!lacking.empty())
            engine::expandPendingImages(target, lacking);
        else
            target.pending_images.erase(
                std::remove_if(target.pending_images.begin(), target.pending_images.end(),
                               [&](const PendingImage &image) {
                                   return !image.inspected && image.source == update.source.first;
                               }),
                target.pending_images.end());
    };
    expand(state);
    history_.forEachSnapshot(expand);
    if (!displayed_page_ && !state.pending_images.empty())
        displayed_page_ =
            PreviewKey{state.pending_images.front().source, state.pending_images.front().frame, 0};
    refreshSidebarSoon();
    for (const auto &image : state.pending_images)
        if (image.source == update.source.first)
            queueImport(image);
    pumpTasksSoon();
}

void EditorFrame::mergeCorrectedImport(const ImportUpdate &update) {
    auto &state = document_->state;
    const auto displaying_source = [&] {
        return displayed_page_ && sourceKey(*displayed_page_) == update.source;
    };
    bool crop_override = false;
    for (const auto &image : state.pending_images)
        if (image.key() == update.source)
            crop_override = image.crop_mode.has_value() || image.automatic_crop_mode.has_value() ||
                            image.extra_crop_margin.has_value() ||
                            image.crop_background.has_value() ||
                            image.export_geometry.has_value() || pendingCrop(state, image).custom;
    history_.forEachSnapshot([&](EditorState &history) { mergeCompletedImport(history, update); });
    if (!mergeCompletedImport(state, update))
        return;
    refreshSidebarSoon();
    for (std::size_t page = 0; page < update.previews.size(); ++page)
        storePreview({update.source.first, update.source.second, page}, update.previews[page]);
    source_previews_.erase(update.source);
    document_->Modify(true);
    if (update.source_unavailable) {
        if (displaying_source()) {
            canvas_->setLoading(false);
            canvas_->setPreview({});
            const auto image = findImage(state, update.source);
            if (image != state.images.end()) {
                state.active_image = static_cast<std::size_t>(image - state.images.begin());
                state.current().page =
                    std::min(std::get<2>(*displayed_page_), image->document->pages.size() - 1);
            }
        }
        recordWarnings(update.warnings);
        markSourceUnavailable(update.source, *update.source_unavailable);
        if (displaying_source())
            updateSettings();
        refreshEditor();
        return;
    }
    bool upgrade = false;
    if (displaying_source() && !update.previews.empty()) {
        const auto page = std::min(std::get<2>(*displayed_page_), update.previews.size() - 1);
        canvas_->setPreview(update.previews[page]);
        canvas_->setLoading(false);
        const auto image = findImage(state, update.source);
        if (image != state.images.end()) {
            state.active_image = static_cast<std::size_t>(image - state.images.begin());
            state.current().page = page;
            upgrade = !displaySized(update.previews[page]);
        }
    }
    recordWarnings(update.warnings);
    if (displaying_source())
        updateSettings();
    refreshEditor();
    if (crop_override || update.layer_crops != state.layer_crops ||
        update.synthesize_paper != synthesize_paper_preference) {
        if (displaying_source())
            editPendingCustomCrop();
        refreshCropPreview(update.source);
    } else if (upgrade)
        renderDisplayedPage();
    const auto image = findImage(state, update.source);
    if (image != state.images.end())
        for (std::size_t page = 0; page < image->document->pages.size(); ++page)
            queuePreview(*image, page);
}

void EditorFrame::markSourceUnavailable(const SourceKey &image, const engine::Message &warning) {
    missing_sources_.insert(image.first);
    recordWarning(warning, WarnedImage{image, std::nullopt});
    refreshSidebarRows(image.first);
    updateCorrectPanel();
}

void EditorFrame::askToLocateSources() {
    if (missing_sources_.empty() || closing_ || busy_)
        return;
    wxString names;
    std::size_t listed = 0;
    for (const auto &source : missing_sources_) {
        if (listed == 3)
            break;
        names += (listed++ ? wxS(", ") : wxString()) + displayName(source);
    }
    wxString missing;
    if (const auto more = missing_sources_.size() - listed)
        missing = wxString::Format(
            wxPLURAL("Missing: %s and %zu more.", "Missing: %s and %zu more.", more), names, more);
    else
        missing = wxString::Format(_("Missing: %s."), names);
#ifdef __WXOSX__
    wxMessageDialog dialog(this, _("Source files for this project appear to be missing."),
                           "Dewarper", wxYES_NO | wxYES_DEFAULT | wxICON_NONE);
#else
    wxMessageDialog dialog(this, _("Source files for this project appear to be missing."),
                           "Dewarper", wxYES_NO | wxYES_DEFAULT | wxICON_WARNING);
#endif
    dialog.SetExtendedMessage(missing + "\n\n" +
                              _("Can you provide their location? Until they are found, their "
                                "images are left out of previews and exports."));
    dialog.SetYesNoLabels(_(L"Locate…"), _("Skip"));
    if (showSheet(dialog) == wxID_YES)
        locateSources();
}

void EditorFrame::locateSources() {
    if (missing_sources_.empty() || busy_ || closing_)
        return;
    const wxString message =
        _("Locate the missing source files (one finds the others in its folder)");
    wxArrayString paths;
#ifdef __WXOSX__
    auto chosen_paths =
        dewarper::gui::chooseOpenFiles(this, document_->presenting_dialog, message, kImagePatterns);
    if (!chosen_paths || busy_)
        return;
    paths = std::move(*chosen_paths);
#else
    wxFileDialog dialog(this, message, "", "", imageFilesFilter(),
                        wxFD_OPEN | wxFD_FILE_MUST_EXIST | wxFD_MULTIPLE);
    if (showSheet(dialog) != wxID_OK || busy_)
        return;
    dialog.GetPaths(paths);
#endif
    std::vector<fs::path> chosen;
    for (const auto &path : paths)
        chosen.push_back(filePath(path));
    locateSourcesAmong(chosen);
}

void EditorFrame::locateSourcesAmong(const std::vector<fs::path> &chosen) {
    if (missing_sources_.empty() || busy_ || closing_ || chosen.empty())
        return;
    auto state = document_->state;
    state.storeDrafts();
    run(
        [state, chosen,
         missing = missing_sources_](const engine::PipelineCallbacks &callbacks) mutable {
            WorkerResult result;
            std::vector<engine::Message> warnings;
            const auto relocations =
                engine::locateMissingSources(state, chosen, warnings, callbacks);
            for (const auto &warning : warnings)
                result.warnings.push_back({warning, std::nullopt});
            relocateEditorState(state, relocations);
            result.relocations = relocations;
            result.missing_sources = engine::missingSources(state);
            result.state = std::move(state);
            result.replace_state = true;
            const auto before = missing.size();
            const auto found = static_cast<std::size_t>(
                std::count_if(missing.begin(), missing.end(), [&](const fs::path &source) {
                    return !result.missing_sources->count(source);
                }));
            result.message =
                found == 0 ? engine::Message("No missing source files were found.")
                : found < before
                    ? engine::pluralMessage("%zu of %zu missing source files were found.",
                                            "%zu of %zu missing source files were found.", found,
                                            found, before)
                : found == 1 ? engine::Message("The missing source file was found.")
                             : engine::pluralMessage("All %zu missing source files were found.",
                                                     "All %zu missing source files were found.",
                                                     found, found);
            return result;
        },
        true);
}

bool EditorFrame::dropFiles(const wxArrayString &paths) {
    wxArrayString projects, images;
    for (const auto &path : paths)
        (openedAsProject(filePath(path)) ? projects : images).Add(path);
    if (!projects.empty())
        CallAfter([projects] { application().openFiles(projects); });
    if (images.empty())
        return !projects.empty();
    if (busy_ || loading_project_) {
        SetStatusText(images.size() == 1
                          ? _("The image was not added: wait for the current work to finish or "
                              "cancel it, then drop it again.")
                          : _("The images were not added: wait for the current work to finish or "
                              "cancel it, then drop them again."));
        return !projects.empty();
    }
    addImages(images);
    return true;
}

void EditorFrame::addImages(const wxArrayString &paths) {
    if (busy_ || paths.empty())
        return;
    struct HeldFile {
        std::set<std::size_t> frames;
        std::size_t listed = 0;
        bool waiting = false;
    };
    std::map<fs::path, HeldFile> held;
    for (const auto &image : document_->state.images) {
        const auto &source = *image.document;
        auto &file = held[engine::comparablePath(source.source_path)];
        file.frames.insert(source.source_frame);
        file.listed = std::max(file.listed, engine::listedFrameCount(source));
    }
    for (const auto &image : document_->state.pending_images) {
        auto &file = held[image.source];
        if (!image.inspected)
            file.waiting = true;
        else {
            file.frames.insert(image.frame);
            file.listed = std::max(file.listed, image.frame_count);
        }
    }
    std::vector<fs::path> files;
    std::vector<engine::Message> not_images;
    bool folders = false;
    for (const auto &path : paths) {
        const auto file = filePath(path);
        std::error_code error;
        if (fs::is_directory(file, error)) {
            folders = true;
            std::vector<fs::path> inside;
            try {
                for (const auto &entry :
                     fs::directory_iterator(file, fs::directory_options::skip_permission_denied)) {
                    const auto name = entry.path().filename().u8string();
                    if (!name.empty() && name[0] != '.' && entry.is_regular_file(error) &&
                        hasImageExtension(entry.path()) &&
                        name.find(".dewarped.") == std::string::npos)
                        inside.push_back(entry.path());
                }
            } catch (const fs::filesystem_error &) {
            }
            std::sort(inside.begin(), inside.end());
            files.insert(files.end(), inside.begin(), inside.end());
        } else if (!openedAsProject(file)) {
            if (hasImageExtension(file))
                files.push_back(file);
            else
                not_images.push_back(
                    engine::Message("not an image Dewarper can open, so it was not added.")
                        .about(file.filename().u8string()));
        }
    }
    recordWarnings(not_images);
    std::vector<PendingImage> added;
    std::set<fs::path> chosen;
    std::size_t already = 0;
    for (const auto &file : files) {
        auto source = engine::comparablePath(file);
        if (!chosen.insert(source).second)
            continue;
        std::size_t frame = 0;
        if (const auto found = held.find(source); found != held.end()) {
            const auto &pages = found->second;
            if (pages.waiting || pages.frames.size() >= pages.listed) {
                ++already;
                continue;
            }
            while (pages.frames.count(frame))
                ++frame;
        }
        added.push_back({std::move(source), frame, 1, false});
    }
    if (already)
        SetStatusText(added.empty() && already == 1 ? _("The image is already in the project.")
                      : added.empty()
                          ? _("The images are already in the project.")
                          : wxString::Format(wxPLURAL("%zu image already in the project was "
                                                      "left out.",
                                                      "%zu images already in the project were "
                                                      "left out.",
                                                      already),
                                             already));
    if (added.empty()) {
        if (folders && files.empty())
            SetStatusText(_("The folder holds no images Dewarper can open."));
        return;
    }
    const bool new_project =
        document_->state.images.empty() && document_->state.pending_images.empty();
    if (!new_project)
        rememberState(added.size() == 1 ? _("Add Image") : _("Add Images"));
    for (auto &image : added)
        document_->state.pending_images.push_back(std::move(image));
    auto &pending = document_->state.pending_images;
    std::stable_sort(pending.begin(), pending.end(), [](const auto &left, const auto &right) {
        return displayPath(left.source.filename())
                   .Lower()
                   .Cmp(displayPath(right.source.filename()).Lower()) < 0;
    });
    if (new_project)
        displayed_page_ = PreviewKey{pending.front().source, 0, 0};
    document_->Modify(true);
    refreshSidebar();
    queueImports();
}

std::vector<PreviewKey> EditorFrame::selectedSidebarPages() const {
    std::vector<PreviewKey> selected;
    for (std::size_t row = 0; row < sidebar_pages_.size(); ++row)
        if (image_list_->IsSelected(row)) {
            const auto &page = sidebar_pages_[row];
            selected.emplace_back(page.source.first, page.source.second, page.page);
        }
    return selected;
}

std::vector<PreviewKey> EditorFrame::commandPages() const {
    auto pages = selectedSidebarPages();
    if (pages.size() > 1 || !displayed_page_)
        return pages;
    return {*displayed_page_};
}

bool EditorFrame::canRotatePages(const std::vector<PreviewKey> &pages) {
    if (pages.empty())
        return false;
    if (pages.size() == 1 && displayed_page_ && pages.front() == *displayed_page_)
        return rotate_left_button_->IsEnabled();
    if (busy_ || !stateSettled())
        return false;
    return std::any_of(pages.begin(), pages.end(), [this](const PreviewKey &key) {
        return findImage(document_->state, sourceKey(key)) != document_->state.images.end() ||
               pendingImage(sourceKey(key));
    });
}

void EditorFrame::rotatePages(const std::vector<PreviewKey> &pages, int turns) {
    if (pages.size() == 1 && displayed_page_ && pages.front() == *displayed_page_) {
        rotateExport(turns);
        return;
    }
    if (!canRotatePages(pages))
        return;
    finishCropEditing(true);
    auto &state = document_->state;
    std::size_t rotated = 0;
    const auto remember_once = [&] {
        if (rotated++ == 0)
            rememberState(turns > 0 ? _("Rotate Left") : _("Rotate Right"));
    };
    for (const auto &key : pages) {
        const auto source = sourceKey(key);
        const auto page = std::get<2>(key);
        const bool displayed = displayed_page_ && key == *displayed_page_;
        const auto image = findImage(state, source);
        if (image != state.images.end()) {
            if (page >= image->document->pages.size())
                continue;
            remember_once();
            auto &rendering = image->renderOptions(page);
            rendering.quarter_turns = (rendering.quarter_turns + turns + 4) % 4;
            if (displayed)
                refreshCropPreview();
            else {
                forgetPreviews(key);
                queuePreview(*image, page);
            }
        } else if (auto *pending = pendingImage(source)) {
            auto geometry = pending->export_geometry;
            if (!geometry) {
                try {
                    geometry = exportGeometry(displayed ? renderOptions()
                                                        : importSettings(*pending).rendering);
                } catch (const std::exception &) {
                    continue;
                }
            }
            remember_once();
            geometry->quarter_turns = (geometry->quarter_turns + turns + 4) % 4;
            pending->export_geometry = geometry;
            if (displayed)
                refreshPendingPreview();
        }
    }
    if (!rotated)
        return;
    ++export_revision_;
    document_->Modify(true);
    pumpTasks();
    updateSettings();
    SetStatusText(
        wxString::Format(wxPLURAL("%zu page rotated.", "%zu pages rotated.", rotated), rotated));
}

bool EditorFrame::canCorrectAgain(const std::vector<PreviewKey> &pages) const {
    if (busy_ || !stateSettled())
        return false;
    return std::any_of(pages.begin(), pages.end(), [this](const PreviewKey &key) {
        const auto source = sourceKey(key);
        if (sourceIsMissing(source.first))
            return false;
        if (findImage(document_->state, source) != document_->state.images.end())
            return true;
        const auto *pending = pendingImage(source);
        if (!pending)
            return false;
        const auto *task = tasks_.findWork(pending->inspected ? dewarper::gui::TaskKind::Correction
                                                              : dewarper::gui::TaskKind::Inspect,
                                           pending->source, pending->frame);
        return !task || !task->active() || failed_imports_.count(source);
    });
}

void EditorFrame::correctAgain(const std::vector<PreviewKey> &pages) {
    if (!canCorrectAgain(pages))
        return;
    std::vector<PreviewKey> corrected;
    for (const auto &key : pages) {
        const auto source = sourceKey(key);
        if (sourceIsMissing(source.first))
            continue;
        if (findImage(document_->state, source) != document_->state.images.end())
            corrected.push_back(key);
        else if (const auto *pending = pendingImage(source)) {
            failed_imports_.erase(source);
            auto task = urgentImportTask(*pending);
            task.priority = kSelectedTask;
            tasks_.add(std::move(task));
        }
    }
    if (!corrected.empty())
        queuePageOperations(SettingsCopy::Operation::CorrectAgain, corrected, _("Correct Again"));
    pumpTasks();
    refreshSidebar();
    refreshEditor();
}

bool EditorFrame::canResetControlPoints(const std::vector<PreviewKey> &pages) {
    if (pages.size() == 1 && displayed_page_ && pages.front() == *displayed_page_)
        return canEditCorrections() && !automaticControlPoints();
    if (busy_ || !stateSettled())
        return false;
    const auto &state = document_->state;
    return std::any_of(pages.begin(), pages.end(), [&](const PreviewKey &key) {
        const auto image = findImage(document_->state, sourceKey(key));
        const auto page = std::get<2>(key);
        return image != state.images.end() && page < image->document->pages.size() &&
               (pages.size() > 1 || !engine::automaticControlPoints(*image->document, page));
    });
}

void EditorFrame::resetControlPointsOf(const std::vector<PreviewKey> &pages) {
    if (!canResetControlPoints(pages))
        return;
    if (pages.size() == 1 && displayed_page_ && pages.front() == *displayed_page_) {
        resetControlPoints();
        return;
    }
    queuePageOperations(SettingsCopy::Operation::ResetControlPoints, pages,
                        _("Reset Staff Points"));
    pumpTasks();
    refreshSidebar();
    refreshEditor();
}

void EditorFrame::queuePageOperations(SettingsCopy::Operation operation,
                                      const std::vector<PreviewKey> &pages,
                                      const wxString &action) {
    auto copy = std::make_shared<SettingsCopy>();
    copy->operation = operation;
    std::set<PreviewKey> targets;
    for (const auto &key : pages) {
        const auto image = findImage(document_->state, sourceKey(key));
        if (image != document_->state.images.end() &&
            std::get<2>(key) < image->document->pages.size())
            targets.insert(key);
    }
    if (targets.empty())
        return;
    finishCropEditing(true);
    rememberState(action);
    for (const auto &key : targets) {
        copy->chosen[sourceKey(key)].insert(std::get<2>(key));
        document_->state.corrections.push_back(
            {dewarper::gui::newCorrectionId(), sourceKey(key), std::get<2>(key), copy});
    }
    document_->Modify(true);
    reconcileCorrections();
    SetStatusText(wxString::Format(operation == SettingsCopy::Operation::CorrectAgain
                                       ? wxPLURAL(L"Correcting %zu page again…",
                                                  L"Correcting %zu pages again…", targets.size())
                                       : wxPLURAL(L"Resetting the staff points of %zu page…",
                                                  L"Resetting the staff points of %zu pages…",
                                                  targets.size()),
                                   targets.size()));
}

void EditorFrame::imageContextMenu(wxContextMenuEvent &event) {
    const bool editable = !loading_project_ && !busy_;
    const int selection =
        event.GetPosition() == wxDefaultPosition
            ? image_list_->GetCurrent()
            : image_list_->VirtualHitTest(image_list_->ScreenToClient(event.GetPosition()).y);
    if (selection < 0 || static_cast<std::size_t>(selection) >= sidebar_pages_.size())
        return;
    const auto row = sidebar_pages_[selection];
    bool enabled = true;
    bool spread = false;
    if (const auto index = document_->state.imageOf(row.source)) {
        const auto &image = document_->state.images[*index];
        if (row.page >= image.document->pages.size()) {
            refreshSidebar();
            return;
        }
        spread = image.document->pages.size() == 2;
        enabled = image.pageEnabled(row.page);
    } else if (const auto *pending = pendingImage(row.source))
        enabled = pending->enabled;
    else {
        refreshSidebar();
        return;
    }
    if (!image_list_->IsSelected(static_cast<std::size_t>(selection))) {
        image_list_->DeselectAll();
        image_list_->Select(static_cast<std::size_t>(selection));
        image_list_->SetCurrent(selection);
    }
    const auto popup_position = image_list_->contextMenuPosition(event.GetPosition());
    const auto selected = selectedSidebarPages();
    std::vector<SourceKey> sources;
    for (const auto &page : selected)
        sources.push_back(sourceKey(page));
    wxMenu menu;
    const bool multiple = selected.size() > 1;
#ifdef __WXOSX__
    const wxString reveal_label = _("Reveal in Finder");
#else
    const wxString reveal_label = _("Show File &Location");
#endif
    const bool any_missing =
        std::any_of(sources.begin(), sources.end(),
                    [this](const SourceKey &source) { return sourceIsMissing(source.first); });
    if (any_missing && editable) {
        const int locate_id = wxWindow::NewControlId();
        menu.Append(locate_id, _(L"&Locate…"));
        menu.Bind(wxEVT_MENU, [this](wxCommandEvent &) { locateSources(); }, locate_id);
        menu.AppendSeparator();
    }
    const int reveal_id = wxWindow::NewControlId();
    menu.Append(reveal_id, reveal_label);
    menu.Bind(
        wxEVT_MENU,
        [this, sources](wxCommandEvent &) {
            std::vector<fs::path> files;
            for (const auto &source : sources)
                if (std::find(files.begin(), files.end(), source.first) == files.end())
                    files.push_back(source.first);
            if (!revealFiles(files))
                SetStatusText(files.size() == 1
                                  ? _("The source file is no longer in its folder.")
                                  : _("The source files are no longer in their folders."));
        },
        reveal_id);
    if (!editable) {
        image_list_->PopupMenu(&menu, popup_position);
        return;
    }
    menu.AppendSeparator();
    const auto append = [&menu](const wxString &label, std::function<void()> action) {
        const int id = wxWindow::NewControlId();
        menu.Append(id, label);
        menu.Bind(wxEVT_MENU, [action = std::move(action)](wxCommandEvent &) { action(); }, id);
    };
    const auto count = menu.GetMenuItemCount();
    if (canExportPages(selected))
        append(multiple ? _("E&xport Selected") : _("E&xport"),
               [this, selected] { exportPages(selected); });
    if (canCorrectAgain(selected))
        append(_("Correct &Again"), [this, selected] { correctAgain(selected); });
    if (canResetControlPoints(selected))
        append(_("Reset Staff &Points"), [this, selected] { resetControlPointsOf(selected); });
    if (canRotatePages(selected)) {
        append(_("Rotate Le&ft"), [this, selected] { rotatePages(selected, 1); });
        append(_("Rotate Ri&ght"), [this, selected] { rotatePages(selected, -1); });
    }
    if (menu.GetMenuItemCount() != count)
        menu.AppendSeparator();
    menu.Append(wxID_REMOVE, multiple ? _("&Remove Selected")
                             : spread ? _("&Remove Both")
                                      : _("&Remove"));
    menu.Bind(
        wxEVT_MENU, [this, sources](wxCommandEvent &) { removeSources(sources); }, wxID_REMOVE);
    if (multiple) {
        const int enable_id = wxWindow::NewControlId();
        const int disable_id = wxWindow::NewControlId();
        menu.Append(enable_id, _("&Enable Selected"));
        menu.Append(disable_id, _("&Disable Selected"));
        menu.Bind(
            wxEVT_MENU, [this, selected](wxCommandEvent &) { setPagesEnabled(selected, true); },
            enable_id);
        menu.Bind(
            wxEVT_MENU, [this, selected](wxCommandEvent &) { setPagesEnabled(selected, false); },
            disable_id);
    } else {
        const int toggle_id = wxWindow::NewControlId();
        menu.Append(toggle_id, enabled ? _("&Disable") : _("&Enable"));
        menu.Bind(
            wxEVT_MENU,
            [this, source = row.source, page = row.page](wxCommandEvent &) {
                togglePageEnabled(source, page);
            },
            toggle_id);
    }
    image_list_->PopupMenu(&menu, popup_position);
}

std::optional<bool> EditorFrame::displayedPageEnabled() const {
    if (!displayed_page_)
        return std::nullopt;
    const auto source = sourceKey(*displayed_page_);
    const auto page = std::get<2>(*displayed_page_);
    for (const auto &image : document_->state.images)
        if (sourceKey(*image.document) == source && page < image.document->pages.size())
            return image.pageEnabled(page);
    for (const auto &image : document_->state.pending_images)
        if (image.key() == source)
            return image.enabled;
    return std::nullopt;
}

void EditorFrame::togglePageEnabled(const SourceKey &source, std::size_t page) {
    for (const auto &image : document_->state.images)
        if (sourceKey(*image.document) == source && page < image.document->pages.size()) {
            setPagesEnabled({{source.first, source.second, page}}, !image.pageEnabled(page));
            return;
        }
    for (const auto &image : document_->state.pending_images)
        if (image.key() == source) {
            setPagesEnabled({{source.first, source.second, page}}, !image.enabled);
            return;
        }
}

void EditorFrame::setPagesEnabled(const std::vector<PreviewKey> &pages, bool enabled) {
    if (loading_project_ || busy_)
        return;
    const std::set<PreviewKey> selected(pages.begin(), pages.end());
    std::size_t changed = 0;
    const auto remember_once = [&] {
        if (changed++ == 0)
            rememberState(selected.size() > 1 ? (enabled ? _("Enable Pages") : _("Disable Pages"))
                                              : (enabled ? _("Enable Page") : _("Disable Page")));
    };
    for (auto &image : document_->state.images) {
        const auto source = sourceKey(*image.document);
        for (std::size_t page = 0; page < image.document->pages.size(); ++page)
            if (selected.count({source.first, source.second, page}) &&
                image.pageEnabled(page) != enabled) {
                remember_once();
                image.setPageEnabled(page, enabled);
            }
    }
    for (auto &image : document_->state.pending_images)
        if (selected.count({image.source, image.frame, 0}) && image.enabled != enabled) {
            remember_once();
            image.enabled = enabled;
        }
    if (!changed)
        return;
    document_->Modify(true);
    refreshSidebar();
    refreshEditor();
    SetStatusText(wxString::Format(
        enabled
            ? wxPLURAL("%zu page enabled for export.", "%zu pages enabled for export.", changed)
            : wxPLURAL("%zu page disabled for export.", "%zu pages disabled for export.", changed),
        changed));
}

void EditorFrame::removeImage() {
    std::vector<SourceKey> sources;
    for (const auto &page : selectedSidebarPages())
        sources.push_back(sourceKey(page));
    removeSources(sources);
}

void EditorFrame::removeSources(const std::vector<SourceKey> &sources) {
    if (loading_project_ || busy_)
        return;
    auto &state = document_->state;
    const std::set<SourceKey> requested(sources.begin(), sources.end());
    std::set<SourceKey> removed_sources;
    for (const auto &image : state.images)
        if (requested.count(sourceKey(*image.document)))
            removed_sources.insert(sourceKey(*image.document));
    for (const auto &image : state.pending_images)
        if (requested.count(image.key()))
            removed_sources.insert(image.key());
    if (removed_sources.empty())
        return;
    finishCropEditing(true, false);
    rememberState(_("Remove from Project"));
    std::vector<std::optional<std::size_t>> new_indices(state.images.size());
    std::vector<engine::ProjectImage> remaining_images;
    for (std::size_t index = 0; index < state.images.size(); ++index) {
        if (removed_sources.count(sourceKey(*state.images[index].document)))
            continue;
        new_indices[index] = remaining_images.size();
        remaining_images.push_back(std::move(state.images[index]));
    }
    for (auto draft = state.drafts.begin(); draft != state.drafts.end();)
        draft = removed_sources.count(std::get<0>(draft->first)) ? state.drafts.erase(draft)
                                                                 : std::next(draft);
    const auto previous_active = state.active_image;
    state.images = std::move(remaining_images);
    state.active_image = state.images.empty() ? 0
                         : previous_active < new_indices.size() && new_indices[previous_active]
                             ? *new_indices[previous_active]
                             : std::min(previous_active, state.images.size() - 1);
    state.pending_images.erase(
        std::remove_if(state.pending_images.begin(), state.pending_images.end(),
                       [&](const auto &image) { return removed_sources.count(image.key()); }),
        state.pending_images.end());
    for (const auto &source : removed_sources) {
        failed_imports_.erase(source);
        source_previews_.erase(source);
        source_preview_seen_.erase(source);
    }
    forgetWarningsOf(removed_sources);
    forgetPreviewsOf(removed_sources);
    displayed_page_.reset();
    canvas_->setPreview({});
    if (!state.images.empty()) {
        displayed_page_ = previewKey(state.current());
        const auto preview = cached_previews_.find(*displayed_page_);
        if (preview != cached_previews_.end())
            canvas_->setPreview(preview->second);
        if (preview == cached_previews_.end() || !displaySized(preview->second))
            renderDisplayedPage();
        else
            stopDisplayedPageRender();
    } else {
        stopDisplayedPageRender();
        if (!state.pending_images.empty()) {
            const auto &image = state.pending_images.front();
            displayed_page_ = PreviewKey{image.source, image.frame, 0};
            refreshPendingPreview();
        }
    }
    document_->Modify(true);
    updateSettings();
    refreshSidebar();
    refreshEditor();
    SetStatusText(
        wxString::Format(wxPLURAL("%zu image removed from the project.",
                                  "%zu images removed from the project.", removed_sources.size()),
                         removed_sources.size()));
    tasks_.removeIf([&](const dewarper::gui::Task &task) {
        return task.kind != dewarper::gui::TaskKind::Export &&
               removed_sources.count({task.source, task.frame});
    });
    reconcileCorrections();
    queueImports();
}

void EditorFrame::correctChangedImageAgain(const SourceKey &key) {
    auto &state = document_->state;
    const auto image = findImage(state, key);
    if (image == state.images.end() || !engine::sourceMayApparentlyChange(*image->document))
        return;
    const bool shown = displayed_page_ && sourceKey(*displayed_page_) == key;
    if (shown) {
        if (editing_control_points_)
            toggleControlEditing();
        finishCropEditing(false, false);
    }
    const auto wait = [&](EditorState &target) {
        const auto found = findImage(target, key);
        if (found == target.images.end())
            return;
        engine::returnToWaiting(target, static_cast<std::size_t>(found - target.images.begin()));
        for (auto draft = target.drafts.begin(); draft != target.drafts.end();)
            draft =
                std::get<0>(draft->first) == key ? target.drafts.erase(draft) : std::next(draft);
    };
    history_.forEachSnapshot(wait);
    wait(state);
    failed_imports_.erase(key);
    forgetPreviewsOf({key});
    tasks_.removeIf([&](const dewarper::gui::Task &task) {
        return task.kind == dewarper::gui::TaskKind::Preview && task.source == key.first &&
               task.frame == key.second;
    });
    recordWarning(engine::sourceApparentlyChangedWarning(key.first.filename().u8string()),
                  WarnedImage{key, std::nullopt});
    reconcileCorrections();
    if (shown) {
        stopDisplayedPageRender();
        displayed_page_ = PreviewKey{key.first, key.second, 0};
        canvas_->setPreview({});
        refreshPendingPreview();
    }
    document_->Modify(true);
    updateSettings();
    refreshSidebar();
    refreshEditor();
    queueImports();
}
} // namespace dewarper::app
