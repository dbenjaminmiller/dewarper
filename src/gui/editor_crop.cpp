#include "editor_frame.hpp"
#include "app_text.hpp"
#include "default_settings.hpp"
#include "numeric_values.hpp"
#include "page_editing.hpp"
#include "../pipeline_internal.hpp"

#include <wx/wx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace dewarper::app {
void EditorFrame::applyCustomCrop(std::array<double, 4> bounds) {
    if (!canChangeCropSettings() || selectedPendingImage())
        return;
    rememberState(wxGETTEXT_IN_CONTEXT("undo action", "Crop"));
    const auto &image = document_->state.current();
    auto crop = currentCrop(document_->state);
    crop.custom = true;
    crop.bounds = bounds;
    commitCrop(cropModeKey(image, image.page), crop);
    updateSettings();
    refreshCropPreview();
}

std::optional<std::array<int, 4>>
EditorFrame::customCropPixels(const std::array<double, 4> &bounds) const {
    const auto &state = document_->state;
    if (selectedPendingImage() || state.images.empty() || !state.current().document)
        return std::nullopt;
    const auto &image = state.current();
    try {
        const auto canvas = engine::pageCanvas(*image.document, image.page);
        const int turns = (image.renderOptions(image.page).quarter_turns % 4 + 4) % 4;
        const auto shown = [&](double x, double y) {
            return engine::detail::rotatedPixel((x - canvas.origin.x) * canvas.ppu,
                                                (y - canvas.origin.y) * canvas.yppu, turns,
                                                canvas.size);
        };
        const auto a = shown(bounds[0], bounds[1]), b = shown(bounds[2], bounds[3]);
        const double left = std::min(a.x, b.x), top = std::min(a.y, b.y);
        const std::array<double, 4> values{std::round(left), std::round(top),
                                           std::floor(std::max(a.x, b.x) - left + 1e-6) + 1.,
                                           std::floor(std::max(a.y, b.y) - top + 1e-6) + 1.};
        std::array<int, 4> pixels{};
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            const auto value = dewarper::gui::boundedInteger(values[i]);
            if (!value)
                return std::nullopt;
            pixels[i] = *value;
        }
        return pixels;
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

std::optional<std::array<double, 4>>
EditorFrame::customCropBounds(const std::array<int, 4> &pixels) const {
    const auto &state = document_->state;
    if (selectedPendingImage() || state.images.empty() || !state.current().document)
        return std::nullopt;
    const auto &image = state.current();
    try {
        const auto canvas = engine::pageCanvas(*image.document, image.page);
        const int turns = (image.renderOptions(image.page).quarter_turns % 4 + 4) % 4;
        const auto page = [&](double u, double v) {
            const auto pixel = engine::detail::unrotatedPixel(u, v, turns, canvas.size);
            return canvas.origin + cv::Point2d(pixel.x / canvas.ppu, pixel.y / canvas.yppu);
        };
        const auto a = page(pixels[0], pixels[1]);
        const auto b = page(pixels[0] + std::max(pixels[2] - 1., 1e-3),
                            pixels[1] + std::max(pixels[3] - 1., 1e-3));
        return std::array<double, 4>{std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x),
                                     std::max(a.y, b.y)};
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

void EditorFrame::updateCustomCropFields() {
    const auto *editor = crop_editing_ && crop_editing_->editor ? &*crop_editing_->editor : nullptr;
    const bool custom = dewarper::gui::cropMenuMode(crop_setting_->GetSelection()) == 3;
    std::optional<std::array<int, 4>> pixels;
    if (editor)
        pixels = customCropPixels(editor->box());
    else if (custom && !document_->state.images.empty() && !selectedPendingImage()) {
        const auto crop = currentCrop(document_->state);
        if (crop.custom && crop.bounds)
            pixels = customCropPixels(*crop.bounds);
    }
    const bool available = (editor || (!crop_editing_ && custom)) && !selectedPendingImage() &&
                           !document_->state.images.empty();
    for (std::size_t i = 0; i < custom_crop_fields_.size(); ++i) {
        custom_crop_fields_[i]->changeCanonicalValue(pixels ? wxString::Format("%d", (*pixels)[i])
                                                            : wxString());
        custom_crop_fields_[i]->Enable(available);
    }
    shown_custom_crop_ = pixels;
}

void EditorFrame::applyCustomCropFields() {
    auto *editor = crop_editing_ && crop_editing_->editor ? &*crop_editing_->editor : nullptr;
    if (closing_ || updating_settings_ ||
        (crop_editing_ ? !editor
                       : dewarper::gui::cropMenuMode(crop_setting_->GetSelection()) != 3) ||
        selectedPendingImage() || document_->state.images.empty())
        return;
    std::array<int, 4> pixels{};
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const auto text = custom_crop_fields_[i]->canonicalValue();
        const auto value = i < 2 ? dewarper::gui::signedWholeNumber(text) : fieldWholeNumber(text);
        if (!value)
            return;
        pixels[i] = *value;
    }
    if (shown_custom_crop_ == pixels)
        return;
    if (pixels[2] < 1 || pixels[3] < 1) {
        showProblem(_("A custom crop needs a width and a height of at least 1 pixel."));
        updateCustomCropFields();
        return;
    }
    const auto bounds = customCropBounds(pixels);
    if (!bounds)
        return;
    if (editor) {
        editor->setBox(*bounds);
        canvas_->showCropSize();
        cropBoxChanged();
    } else
        applyCustomCrop(*bounds);
}

void EditorFrame::applyTypedFields() {
    applyCustomCropFields();
    applyCropEditing();
    applyExportSizing();
    applyCropMargin();
}

void EditorFrame::applyCropMargin() {
    crop_margin_timer_.Stop();
    const auto typed =
        dewarper::gui::signedWholeNumber(extra_crop_margin_setting_->canonicalValue());
    if (closing_ || updating_settings_ || crop_setting_->GetSelection() == 0 || !typed)
        return;
    forgetNumberEdit(extra_crop_margin_setting_);
    const long margin = *typed;
    std::optional<long> applied;
    if (const auto *pending = selectedPendingImage())
        applied = pending->extra_crop_margin;
    else if (!document_->state.images.empty()) {
        const auto &image = document_->state.current();
        applied = image.renderOptions(image.page).extra_crop_margin;
    }
    if (applied == margin)
        return;
    setCropMode(appliedCropMode());
}

void EditorFrame::setCropMode(int mode, const wxString &action) {
    if (!canChangeCropSettings())
        return;
    const long margin =
        dewarper::gui::signedWholeNumber(extra_crop_margin_setting_->canonicalValue()).value_or(0);
    auto *pending = selectedPendingImage();
    const auto previous =
        pending ? pendingCrop(document_->state, *pending) : currentCrop(document_->state);
    auto crop = previous;
    crop.custom = mode == 3;
    if (!crop.custom)
        crop.automatic = mode;
    crop.extra_crop_margin = static_cast<int>(margin);
    crop.background = shownCropBackground();
    if (crop.choice() == previous.choice() &&
        crop.extra_crop_margin == previous.extra_crop_margin &&
        crop.background == previous.background)
        return;
    rememberState(!action.empty()                      ? action
                  : crop.choice() != previous.choice() ? _("Crop Change")
                  : crop.extra_crop_margin != previous.extra_crop_margin
                      ? _("Crop Margin Change")
                      : _("Crop Background Change"));
    if (pending) {
        pending->crop_mode = crop.choice();
        pending->automatic_crop_mode =
            crop.custom ? std::optional<int>(crop.automatic) : std::nullopt;
        pending->extra_crop_margin = crop.extra_crop_margin;
        pending->crop_background = crop.background;
        document_->Modify(true);
        updateSettings();
        SetStatusText(wxEmptyString);
        return;
    }
    const auto &image = document_->state.current();
    commitCrop(cropModeKey(image, image.page), crop);
    updateSettings();
    refreshCropPreview();
    if (crop.custom && !crop.bounds)
        editPendingCustomCrop();
}

std::string EditorFrame::shownCropBackground() const {
    return dewarper::gui::cropBackgroundValue(crop_background_setting_->GetSelection(),
                                              crop_colour_setting_->GetColour());
}

void EditorFrame::showCropBackground(const std::string &background) {
    const bool updating = std::exchange(updating_settings_, true);
    crop_background_setting_->SetSelection(dewarper::gui::cropBackgroundIndex(background));
    if (crop_background_setting_->GetSelection() == dewarper::gui::kCustomColorBackground)
        crop_colour_setting_->SetColour(dewarper::gui::cropBackgroundColour(background));
    crop_colour_setting_->Enable(crop_background_setting_->GetSelection() ==
                                 dewarper::gui::kCustomColorBackground);
    updating_settings_ = updating;
}

void EditorFrame::clearCustomCrop() { chooseCropMode(0); }

void EditorFrame::chooseCropMode(int mode) {
    if (crop_editing_) {
        if (mode == 3) {
            auto &editing = *crop_editing_;
            if (editing.editor && !editing.custom && !editing.editor->changed()) {
                const auto crop = currentCrop(document_->state);
                if (!crop.custom && crop.bounds) {
                    editing.editor->setBox(*crop.bounds);
                    canvas_->showCropSize();
                }
            }
            editing.custom = true;
            cropBoxChanged();
            return;
        }
        finishCropEditing(false);
    }
    if (mode == 3 && canEditCrop() && !currentCrop(document_->state).bounds) {
        beginCropEditing(true);
        return;
    }
    setCropMode(mode);
}

void EditorFrame::resetCrop() {
    if (crop_editing_) {
        resetCropBox();
        return;
    }
    if (!canResetCrop())
        return;
    const auto *pending = selectedPendingImage();
    const auto crop =
        pending ? pendingCrop(document_->state, *pending) : currentCrop(document_->state);
    setCropMode(crop.automatic, _("Reset Crop"));
    if (!pending)
        SetStatusText(wxEmptyString);
}

bool EditorFrame::canResetCrop() {
    if (crop_editing_)
        return crop_editing_->editor &&
               (crop_editing_->editor->changed() ||
                dewarper::gui::cropMenuMode(crop_setting_->GetSelection()) == 3);
    if (!canChangeCropSettings())
        return false;
    if (const auto *pending = selectedPendingImage())
        return pendingCrop(document_->state, *pending).custom;
    return currentCrop(document_->state).custom;
}

void EditorFrame::resetCropBox() {
    if (!crop_editing_ || !crop_editing_->editor || !canResetCrop())
        return;
    auto &editing = *crop_editing_;
    auto &editor = *editing.editor;
    editing.custom = false;
    const auto [image, page] = editedCropPage();
    if (image && engine::pageCrop(*image, page).custom) {
        auto crop = engine::pageCrop(*image, page);
        crop.custom = false;
        crop.bounds = editing.automatic;
        rememberState(_("Reset Crop"));
        commitCrop(editing.key, crop);
        requeueEditedPage(*image, page);
        editor.restartAt(editing.automatic);
        SetStatusText(wxEmptyString);
    } else
        editor.reset();
    canvas_->showCropSize();
    cropBoxChanged();
    refreshEditor();
}

void EditorFrame::commitCrop(const std::string &key, const CropSettings &crop) {
    applyCropByKey(document_->state, key, crop);
    crop_changes_[key] = {++crop_revision_, crop};
    markCropReviewed(key);
    document_->Modify(true);
}

void EditorFrame::requeueEditedPage(const engine::ProjectImage &image, std::size_t page) {
    forgetPreviews({image.document->source_path, image.document->source_frame, page});
    queuePreview(image, page);
    pumpTasks();
}

void EditorFrame::recordCropReview(const std::string &key) {
    engine::markCropReviewed(document_->state, key);
    crop_reviews_[key] = ++crop_revision_;
}

void EditorFrame::markCropReviewed(const std::string &key) {
    recordCropReview(key);
    const engine::ProjectImage *reviewed = nullptr;
    std::size_t reviewed_page = 0;
    for (const auto &image : document_->state.images)
        for (std::size_t page = 0; page < image.document->pages.size() && !reviewed; ++page)
            if (cropModeKey(image, page) == key) {
                reviewed = &image;
                reviewed_page = page;
            }
    if (reviewed)
        forgetReviewedCropWarnings(*reviewed, reviewed_page);
    updateCropReviewBar();
}

void EditorFrame::dismissCropWarning() {
    const auto &state = document_->state;
    if (closing_ || !stateSettled() || state.images.empty() || selectedPendingImage())
        return;
    const auto &image = state.current();
    const auto key = cropModeKey(image, image.page);
    if (engine::cropReviewed(state, key))
        return;
    rememberState(_("Dismiss Crop Warning"));
    markCropReviewed(key);
    document_->Modify(true);
    refreshEditor();
}

void EditorFrame::updateCropReviewBar() {
    const auto &state = document_->state;
    bool warned = false;
    if (!loading_project_ && !state.images.empty() && !selectedPendingImage() && displayed_page_ &&
        *displayed_page_ == previewKey(state.current())) {
        const auto &image = state.current();
        try {
            const auto warnings = engine::processingWarnings(state, image, image.page);
            warned = std::any_of(warnings.begin(), warnings.end(), [](const std::string &warning) {
                return engine::isCropReviewWarning(warning);
            });
        } catch (const std::exception &) {
        }
    }
    if (crop_review_bar_->IsShown() == warned)
        return;
    crop_review_bar_->Show(warned);
    crop_review_bar_->GetParent()->Layout();
}

int EditorFrame::appliedCropMode() const {
    const auto &state = document_->state;
    if (!crop_editing_ || state.images.empty())
        return dewarper::gui::cropMenuMode(crop_setting_->GetSelection());
    return currentCrop(state).choice();
}

bool EditorFrame::shownPageAllows(bool crop) const {
    const auto &state = document_->state;
    if (busy_ || !stateSettled() || state.images.empty() || selectedPendingImage() ||
        displayed_page_ != previewKey(state.current()))
        return false;
    const auto &image = state.current();
    const auto &options = image.renderOptions(image.page);
    return !sourceIsMissing(image.document->source_path) &&
           (crop ? dewarper::gui::pageHasEditableCrop(*image.document, image.page, options)
                 : dewarper::gui::pageHasEditableGeometry(*image.document, image.page, options));
}

bool EditorFrame::editablePage() const { return shownPageAllows(false); }

bool EditorFrame::croppablePage() const { return shownPageAllows(true); }

bool EditorFrame::modePageEditable() const {
    return editingCrop() ? croppablePage() : editablePage();
}

bool EditorFrame::canEditCrop() {
    return canChangeCropSettings() && croppablePage() && canvas_->hasImage();
}

void EditorFrame::beginCropEditing(bool custom) {
    if (crop_editing_) {
        if (custom && !crop_editing_->custom) {
            crop_editing_->custom = true;
            cropBoxChanged();
        }
        return;
    }
    if (!canChangeCropSettings() || busy_ ||
        (!selectedPendingImage() &&
         document_->state.current().renderOptions(document_->state.current().page).diagnostic))
        return;
    if (editing_preview_ && !editing_preview_->error.empty())
        discardEditingPreview();
    canvas_->beginEditingTransition();
    crop_mode_active_ = true;
    editing_control_points_ = false;
    SetStatusText(wxEmptyString);
    resumeCropEditing(custom);
    updateSettings();
    refreshEditor();
}

void EditorFrame::resumeCropEditing(bool custom) {
    if (!editingCrop() || crop_editing_ || !canChangeCropSettings() || !croppablePage())
        return;
    const auto &state = document_->state;
    const auto &image = state.current();
    const auto crop = currentCrop(state);
    crop_editing_.emplace();
    crop_editing_->key = cropModeKey(image, image.page);
    crop_editing_->custom = custom || (crop.custom && !crop.bounds);
    updateSettings();
    if (!showEditingPreview()) {
        canvas_->setLoading(true);
        prepareEditingPreview();
    }
}

bool EditorFrame::applyCropEditing() {
    if (!crop_editing_ || !crop_editing_->editor || closing_ || !stateSettled())
        return false;
    auto &editing = *crop_editing_;
    auto &editor = *editing.editor;
    if (!editor.changed() && !editing.custom)
        return false;
    const auto [image, page] = editedCropPage();
    if (!image)
        return false;
    auto crop = engine::pageCrop(*image, page);
    crop.custom = true;
    crop.bounds = editor.box();
    rememberState(wxGETTEXT_IN_CONTEXT("undo action", "Crop"));
    commitCrop(editing.key, crop);
    requeueEditedPage(*image, page);
    editing.custom = false;
    editor.restartHere();
    SetStatusText(wxEmptyString);
    return true;
}

std::pair<engine::ProjectImage *, std::size_t> EditorFrame::editedCropPage() {
    if (crop_editing_)
        for (auto &image : document_->state.images)
            for (std::size_t page = 0; page < image.document->pages.size(); ++page)
                if (cropModeKey(image, page) == crop_editing_->key)
                    return {&image, page};
    return {nullptr, 0};
}

void EditorFrame::finishCropEditing(bool apply, bool show_page) {
    const bool active = std::exchange(crop_mode_active_, false);
    if (!crop_editing_) {
        if (active && show_page && !closing_) {
            updateSettings();
            refreshEditor();
        }
        return;
    }
    if (apply)
        applyCustomCropFields();
    const bool applied = apply && applyCropEditing();
    if (!closing_ && (applied || !show_page))
        canvas_->leaveCropEditor();
    else
        canvas_->hideCropEditor();
    crop_editing_.reset();
    auto &state = document_->state;
    if (!applied)
        SetStatusText(wxEmptyString);
    if (!show_page || closing_)
        return;
    if (!state.images.empty() && !selectedPendingImage() &&
        displayed_page_ == previewKey(state.current())) {
        const auto preview = cached_previews_.find(*displayed_page_);
        if (preview != cached_previews_.end() && displaySized(preview->second))
            canvas_->setPreview(preview->second);
        else
            refreshCropPreview();
    }
    updateSettings();
    refreshEditor();
}

void EditorFrame::cropBoxChanged() {
    if (!crop_editing_)
        return;
    const auto *editor = crop_editing_->editor ? &*crop_editing_->editor : nullptr;
    const bool custom = crop_editing_->custom || (editor && editor->changed());
    const bool updating = std::exchange(updating_settings_, true);
    crop_setting_->SetSelection(dewarper::gui::cropMenuItem(custom ? 3 : appliedCropMode()));
    extra_crop_margin_setting_->Enable(crop_setting_->GetSelection() != 0);
    updating_settings_ = updating;
    updateCustomCropFields();
    const bool resettable = canResetCrop();
    reset_crop_button_->Enable(resettable);
    crop_tab_reset_button_->Enable(resettable);
}

wxString EditorFrame::cropSizeText() const {
    const auto &state = document_->state;
    if (!crop_editing_ || !crop_editing_->editor || state.images.empty())
        return {};
    const auto &image = state.current();
    try {
        const auto size =
            engine::customCropSize(crop_editing_->uncropped, crop_editing_->editor->box(),
                                   image.renderOptions(image.page));
        return wxString::Format(_(L"%d × %d px"), size.width, size.height);
    } catch (const std::exception &) {
        return {};
    }
}

void EditorFrame::cropEditingInterrupted() {
    if (closing_ || !crop_editing_ || canvas_->showsCropEditor())
        return;
    const auto &state = document_->state;
    if (!state.images.empty() && !selectedPendingImage() &&
        displayed_page_ == previewKey(state.current()) &&
        cropModeKey(state.current(), state.current().page) == crop_editing_->key) {
        if (!showEditingPreview())
            prepareEditingPreview();
        return;
    }
    finishCropEditing(true, false);
}

void EditorFrame::editPendingCustomCrop() {
    const auto &state = document_->state;
    if (crop_editing_ || state.images.empty() || selectedPendingImage() || !displayed_page_ ||
        *displayed_page_ != previewKey(state.current()))
        return;
    const auto crop = currentCrop(state);
    if (crop.custom && !crop.bounds)
        beginCropEditing(true);
}
} // namespace dewarper::app
