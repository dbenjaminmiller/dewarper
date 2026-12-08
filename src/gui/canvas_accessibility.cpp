#include "image_canvas.hpp"
#include "numeric_values.hpp"
#include <wx/tokenzr.h>
#include <cmath>

namespace dewarper::gui {
void ImageCanvas::refreshAccessibility() {
    forgetUnavailablePoints();
    AccessibleStructure next;
    next.page = currentPage();
    next.mode = crop_editor_ ? 1 : 2;
    if (next.mode == 2) {
        for (const auto &control : owner_->controls())
            next.controls.emplace_back(control.id, control.music_corner, control.guide_id,
                                       control.guide_axis);
        if (const auto *folds = owner_->pageFolds()) {
            for (const auto &line : folds->controls) {
                auto &indices = next.folds.emplace_back();
                for (const auto &[index, point] : line)
                    indices.push_back(index);
            }
        } else if (next.page == accessible_structure_.page &&
                   next.mode == accessible_structure_.mode) {
            next.folds = accessible_structure_.folds;
        }
    }
    if (!(next == accessible_structure_)) {
        accessible_structure_ = std::move(next);
        ++accessible_generation_;
    }
    notifyAccessibleItems(accessible_items_, true);
}

std::size_t ImageCanvas::accessibleHandleCount() const {
    if (crop_editor_)
        return 8;
    if (!editing_enabled_)
        return 0;
    std::size_t count = owner_->controls().size();
    if (const auto *folds = owner_->pageFolds())
        for (const auto &line : folds->controls)
            count += line.size();
    return count;
}

std::optional<ImageCanvas::AccessibleHandle>
ImageCanvas::accessibleHandle(std::size_t index) const {
    AccessibleHandle handle;
    handle.identity =
        wxString::FromUTF8(currentPage().c_str()) +
        wxString::Format("/edit/%llu", static_cast<unsigned long long>(accessible_generation_));
    if (crop_editor_) {
        if (index >= 8)
            return std::nullopt;
        const auto bounds = crop_editor_->boxRect(cropViewMap());
        const auto middle_x = (bounds.left + bounds.right) / 2;
        const auto middle_y = (bounds.top + bounds.bottom) / 2;
        using Part = CropEditor::Part;
        const std::array<Part, 8> parts{Part::TopLeft,    Part::Top,         Part::TopRight,
                                        Part::Right,      Part::BottomRight, Part::Bottom,
                                        Part::BottomLeft, Part::Left};
        const std::array<const char *, 8> names{
            wxTRANSLATE("Top left crop handle"),     wxTRANSLATE("Top crop handle"),
            wxTRANSLATE("Top right crop handle"),    wxTRANSLATE("Right crop handle"),
            wxTRANSLATE("Bottom right crop handle"), wxTRANSLATE("Bottom crop handle"),
            wxTRANSLATE("Bottom left crop handle"),  wxTRANSLATE("Left crop handle")};
        const std::array<cv::Point2d, 8> positions{{{bounds.left, bounds.top},
                                                    {middle_x, bounds.top},
                                                    {bounds.right, bounds.top},
                                                    {bounds.right, middle_y},
                                                    {bounds.right, bounds.bottom},
                                                    {middle_x, bounds.bottom},
                                                    {bounds.left, bounds.bottom},
                                                    {bounds.left, middle_y}}};
        handle.kind = AccessibleHandle::Kind::Crop;
        handle.part = parts[index];
        handle.position = cropViewMap().page(positions[index]);
        handle.name = wxGetTranslation(names[index]);
        handle.identity += wxString::Format("/crop/%zu", index);
        return handle;
    }
    if (!editing_enabled_)
        return std::nullopt;
    const auto &controls = owner_->controls();
    if (index < controls.size()) {
        const auto &control = controls[index];
        handle.id = control.id;
        handle.position = control.position;
        handle.locked = locked(control);
        if (control.music_corner >= 0 && control.music_corner < 4) {
            const std::array<const char *, 4> names{wxTRANSLATE("Top left perspective corner"),
                                                    wxTRANSLATE("Top right perspective corner"),
                                                    wxTRANSLATE("Bottom right perspective corner"),
                                                    wxTRANSLATE("Bottom left perspective corner")};
            handle.name = wxGetTranslation(names.at(control.music_corner));
        } else if (control.guide_id >= 0)
            handle.name = wxString::Format(control.guide_axis == 0 ? _("Vertical guide %d point")
                                                                   : _("Horizontal guide %d point"),
                                           control.guide_id + 1);
        else
            handle.name = _("Staff point");
        handle.identity +=
            wxString::Format("/control/%llu", static_cast<unsigned long long>(control.id));
        return handle;
    }
    index -= controls.size();
    if (const auto *folds = owner_->pageFolds())
        for (std::size_t line = 0; line < folds->controls.size(); ++line) {
            const auto &points = folds->controls[line];
            if (index >= points.size()) {
                index -= points.size();
                continue;
            }
            handle.kind = AccessibleHandle::Kind::Fold;
            handle.fold = line;
            handle.point = points[index].first;
            handle.position = points[index].second;
            handle.name =
                wxString::Format(_("Page fold %zu point %zu"), line + 1, handle.point + 1);
            handle.identity += wxString::Format("/fold/%zu/%zu", line, handle.point);
            return handle;
        }
    return std::nullopt;
}

std::optional<ImageCanvas::ContextMenuTarget>
ImageCanvas::accessibleContextMenuTarget(std::size_t index) {
    const auto handle = accessibleHandle(index);
    if (!handle || !image_.IsOk() || HasCapture())
        return std::nullopt;
    ContextMenuTarget target;
    target.point = revealPagePoint(handle->position);
    if (handle->kind == AccessibleHandle::Kind::Control) {
        for (const auto &control : owner_->controls())
            if (control.id == handle->id) {
                target.control = control;
                break;
            }
        if (!target.control)
            return std::nullopt;
    } else if (handle->kind == AccessibleHandle::Kind::Fold)
        target.fold = FoldHit{handle->fold, std::nullopt, handle->position, handle->point};
    return target;
}

void ImageCanvas::initializeAccessibility() {
    accessible_items_->window = this;
    accessible_items_->name = _("Image preview");
    accessible_items_->count = [this] { return accessibleHandleCount(); };
    accessible_items_->item = [this](std::size_t index) {
        AccessibleItem item;
        const auto handle = accessibleHandle(index);
        if (!handle)
            return item;
        item.identity = handle->identity;
        item.name = handle->name;
        item.value = wxString::Format(_("%s (page coordinates)"),
                                      canonicalNumber(handle->position.x) + ", " +
                                          canonicalNumber(handle->position.y));
        const auto point = windowPoint(pointOnCanvas(handle->position));
        const int radius = dipPixels(this, 6);
        item.bounds = wxRect(point.x - radius, point.y - radius, 2 * radius, 2 * radius);
        item.selected = handle->kind == AccessibleHandle::Kind::Control && chosen(handle->id);
        item.focused = item.selected && *selected_ == handle->id;
        item.enabled = !owner_->busy() && !owner_->loadingProject() && !waiting_for_correction_ &&
                       !handle->locked;
        return item;
    };
    accessible_items_->select = [this](std::size_t index, AccessibleSelection action) {
        const auto handle = accessibleHandle(index);
        if (!handle)
            return false;
        SetFocus();
        if (handle->kind == AccessibleHandle::Kind::Control) {
            if (action == AccessibleSelection::Replace || action == AccessibleSelection::Focus) {
                selectPoint(handle->id);
                return true;
            }
            if (action == AccessibleSelection::Add) {
                chooseAlso(handle->id);
                revealPagePoint(handle->position);
            } else
                unchoosePoint(handle->id);
            Refresh();
        } else
            revealPagePoint(handle->position);
        return true;
    };
    accessible_items_->show_menu = [this](std::size_t index) {
        const auto target = accessibleContextMenuTarget(index);
        if (!target)
            return false;
        SetFocus();
        return showContextMenu(*target);
    };
    accessible_items_->set_value = [this](std::size_t index, const wxString &value) {
        const auto handle = accessibleHandle(index);
        if (!handle || HasCapture())
            return false;
        const auto coordinates = wxSplit(value.BeforeFirst('(').Strip(wxString::both), ',');
        cv::Point2d point;
        if (coordinates.size() != 2 || !coordinates[0].ToCDouble(&point.x) ||
            !coordinates[1].ToCDouble(&point.y) || !std::isfinite(point.x) ||
            !std::isfinite(point.y))
            return false;
        switch (handle->kind) {
        case AccessibleHandle::Kind::Control:
            owner_->movePoint(handle->id, point);
            break;
        case AccessibleHandle::Kind::Fold:
            owner_->movePageFoldPoint(handle->fold, handle->point, point);
            break;
        case AccessibleHandle::Kind::Crop:
            crop_editor_->beginDrag(handle->part, handle->position);
            crop_editor_->dragTo(point, cropViewMap(), {});
            if (crop_editor_->endDrag())
                owner_->cropBoxChanged();
            Refresh();
            break;
        }
        notifyAccessibleItems(accessible_items_);
        return true;
    };
    installAccessibleItems(accessible_items_);
}
} // namespace dewarper::gui
