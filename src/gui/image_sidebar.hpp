#pragma once

#include "wx_compat.hpp"
#include "bitmap_memory.hpp"
#include "macos_window.hpp"
#include "accessible_items.hpp"
#include "system_colours.hpp"
#include <wx/vlbox.h>
#include <wx/panel.h>
#include <wx/dc.h>
#include <wx/dcclient.h>
#include <wx/control.h>
#include <wx/settings.h>
#if wxUSE_ACCESSIBILITY
#include <wx/access.h>
#endif
#include <algorithm>
#include <functional>
#include <optional>
#include <utility>
#include <vector>
#ifdef __WXOSX__
#include <memory>
#endif

namespace dewarper::gui {
struct ImageSidebarRow {
    wxString filename;
    wxString caption;
    wxBitmap thumbnail;
    bool enabled = true;
    wxBitmap disabled_thumbnail;
    wxString identity;
};

class ImageSidebar final : public wxVListBox {
  public:
    explicit ImageSidebar(wxWindow *parent) {
#ifdef __WXOSX__
        SetBackgroundStyle(wxBG_STYLE_TRANSPARENT);
#endif
        Create(scrollHost(parent), wxID_ANY, wxDefaultPosition, wxDefaultSize,
               wxBORDER_NONE | wxLB_MULTIPLE);
#ifdef __WXOSX__
        Bind(wxEVT_PAINT, [this](wxPaintEvent &) {
            paintRows();
            notifyViewportSoon();
        });
        for (const auto type : {wxEVT_SET_FOCUS, wxEVT_KILL_FOCUS})
            Bind(type, [this](wxFocusEvent &event) {
                Refresh();
                event.Skip();
            });
        PushEventHandler(new WheelToScrollView);
        scroll_view_ = std::make_unique<NativeScrollView>(GetParent(), this, [this](int) {
            return static_cast<int>(GetItemCount()) * OnMeasureItem(0);
        });
        Bind(wxEVT_LISTBOX, [this](wxCommandEvent &event) {
            revealCurrent();
            event.Skip();
        });
#else
        Bind(wxEVT_PAINT, [this](wxPaintEvent &event) {
            notifyViewportSoon();
            event.Skip();
        });
#endif
        const auto select_all = [this] {
            SelectAll();
            SendSelectedEvent();
        };
        Bind(wxEVT_MENU, [select_all](wxCommandEvent &) { select_all(); }, wxID_SELECTALL);
        Bind(wxEVT_KEY_DOWN, [select_all](wxKeyEvent &event) {
            if (event.CmdDown() && event.GetKeyCode() == 'A')
                select_all();
            else
                event.Skip();
        });
        installAccessible();
        Bind(wxEVT_SET_FOCUS, [this](wxFocusEvent &event) {
            announceCurrent(true);
            event.Skip();
        });
        Bind(wxEVT_KEY_UP, [this](wxKeyEvent &event) {
            announceCurrent();
            event.Skip();
        });
        Bind(wxEVT_LEFT_UP, [this](wxMouseEvent &event) {
            announceCurrent();
            event.Skip();
        });
    }

    ~ImageSidebar() override {
        accessible_items_->window = nullptr;
#ifdef __WXOSX__
        PopEventHandler(true);
#endif
    }

    wxWindow *layoutWindow() {
#ifdef __WXOSX__
        return GetParent();
#else
        return this;
#endif
    }

    std::pair<std::size_t, std::size_t> visibleRows() const {
        if (rows_.empty() || !IsShownOnScreen())
            return {0, 0};
#ifdef __WXOSX__
        const auto *host = GetParent();
        const int top = ScreenToClient(host->ClientToScreen(wxPoint(0, 0))).y;
        const int height = OnMeasureItem(0);
        const auto first = static_cast<std::size_t>(std::max(0, top / height));
        const auto last = static_cast<std::size_t>(
            std::max(0, (top + host->GetClientSize().y + height - 1) / height));
        return {std::min(first, rows_.size()), std::min(last, rows_.size())};
#else
        return {GetVisibleRowsBegin(), GetVisibleRowsEnd()};
#endif
    }

    void onVisibleRowsChanged(std::function<void()> changed) {
        viewport_changed_ = std::move(changed);
        notifyViewportSoon(true);
    }

    int GetCurrent() const {
#if wxCHECK_VERSION(3, 3, 0)
        return wxVListBox::GetCurrent();
#else
        for (std::size_t item = 0; item < GetItemCount(); ++item)
            if (IsCurrent(item))
                return static_cast<int>(item);
        return wxNOT_FOUND;
#endif
    }
    void SetCurrent(int current) {
        const bool changed = current != GetCurrent();
        DoSetCurrent(current);
        if (changed) {
            revealCurrent();
            announceCurrent();
        }
    }
    std::size_t scrolledTo() const {
#ifdef __WXOSX__
        return 0;
#else
        return GetVisibleRowsBegin();
#endif
    }
    void keepCurrent(int current, [[maybe_unused]] std::size_t to) {
        const bool changed = current != GetCurrent();
        DoSetCurrent(current);
#ifndef __WXOSX__
        ScrollToRow(to);
#endif
        if (changed)
            announceCurrent();
    }
    void selectOnly(int row) {
        const bool changed = row != GetCurrent();
        DeselectAll();
        Select(static_cast<std::size_t>(row));
        DoSetCurrent(row);
        revealCurrent();
        if (changed)
            announceCurrent();
    }

    wxPoint contextMenuPosition(wxPoint screen_position) {
        if (screen_position != wxDefaultPosition)
            return ScreenToClient(screen_position);
        const int current = GetCurrent();
        if (current == wxNOT_FOUND)
            return GetClientRect().GetPosition();
        revealCurrent();
#ifdef __WXOSX__
        const auto bounds = rowRect(static_cast<std::size_t>(current));
#else
        const auto bounds = GetItemRect(static_cast<std::size_t>(current));
#endif
        return bounds.GetPosition() + wxSize(bounds.width / 2, bounds.height / 2);
    }

    wxString rowDescription(std::size_t index) const {
        const auto &row = rows_.at(index);
        const int position = static_cast<int>(index + 1), count = static_cast<int>(rows_.size());
        if (row.caption.empty())
            return wxString::Format(_("%s, %d of %d"), row.filename, position, count);
        return wxString::Format(_("%s, %s, %d of %d"), row.filename, row.caption, position, count);
    }

    void setRows(std::vector<ImageSidebarRow> rows) {
        const bool resized = rows.size() != rows_.size();
        std::vector<std::size_t> changed;
        for (std::size_t index = 0; index < rows.size(); ++index)
            if (prepareRow(index, rows[index]))
                changed.push_back(index);
        rows_ = std::move(rows);
        notifyAccessibleItems(accessible_items_, true);
        if (resized) {
            SetItemCount(rows_.size());
#ifdef __WXOSX__
            scroll_view_->refit();
#endif
            RefreshAll();
        } else {
            for (const auto index : changed)
                refreshRow(index);
        }
        if (!changed.empty() || resized)
            announceCurrent();
        notifyViewportSoon();
    }

    void setRow(std::size_t index, ImageSidebarRow row) {
        if (index >= rows_.size() || !prepareRow(index, row))
            return;
        rows_[index] = std::move(row);
        refreshRow(index);
        if (static_cast<int>(index) == GetCurrent())
            announceCurrent();
    }

    void accountBitmaps(BitmapMemory &memory) const {
        for (const auto &row : rows_) {
            memory.add(row.thumbnail);
            memory.add(row.disabled_thumbnail);
        }
    }

    void setCaption(std::size_t index, const wxString &caption) {
        if (index >= rows_.size() || rows_[index].caption == caption)
            return;
        rows_[index].caption = caption;
        refreshRow(index);
        if (static_cast<int>(index) == GetCurrent())
            announceCurrent();
    }

  protected:
    wxCoord OnMeasureItem(std::size_t) const override { return dipPixels(this, 100); }

    void OnDrawItem(wxDC &dc, const wxRect &bounds, std::size_t index) const override {
        const auto &row = rows_.at(index);
        const int padding = dipPixels(this, 8);
        const int thumbnail_width = dipPixels(this, 64);
        const auto &thumbnail = row.enabled ? row.thumbnail : row.disabled_thumbnail;
        if (thumbnail.IsOk())
            dc.DrawBitmap(thumbnail, bounds.x + padding,
                          bounds.y + (bounds.height - bitmapLogicalHeight(thumbnail)) / 2, true);
        const int text_x = bounds.x + thumbnail_width + 2 * padding;
        const int available = std::max(1, bounds.GetRight() - text_x - padding);
        const wxColour text_colour = IsSelected(index) ? selectedTextColour()
                                     : row.enabled
                                         ? GetForegroundColour()
                                         : wxSystemSettings::GetColour(wxSYS_COLOUR_GRAYTEXT);
        dc.SetFont(GetFont());
        dc.SetTextForeground(text_colour);
        const auto filename = wxControl::Ellipsize(row.filename, dc, wxELLIPSIZE_MIDDLE, available);
        const int line_height = dc.GetCharHeight();
        dc.DrawText(filename, text_x,
                    bounds.y + bounds.height / 2 - line_height - dipPixels(this, 2));
        dc.SetFont(GetFont().Smaller());
        dc.DrawText(wxControl::Ellipsize(row.caption, dc, wxELLIPSIZE_END, available), text_x,
                    bounds.y + bounds.height / 2 + dipPixels(this, 2));
    }

  private:
    bool prepareRow(std::size_t index, ImageSidebarRow &row) const {
        const bool same_bitmap =
            index < rows_.size() && row.thumbnail.IsSameAs(rows_[index].thumbnail);
        if (same_bitmap)
            row.disabled_thumbnail = rows_[index].disabled_thumbnail;
        if (!row.enabled && row.thumbnail.IsOk() && !row.disabled_thumbnail.IsOk())
            row.disabled_thumbnail = greyscaleBitmap(row.thumbnail);
        return index >= rows_.size() || !same_bitmap || row.identity != rows_[index].identity ||
               row.filename != rows_[index].filename || row.caption != rows_[index].caption ||
               row.enabled != rows_[index].enabled;
    }

    void notifyViewportSoon(bool force = false) {
        viewport_notification_forced_ = viewport_notification_forced_ || force;
        if (viewport_notification_pending_)
            return;
        viewport_notification_pending_ = true;
        CallAfter([this] {
            viewport_notification_pending_ = false;
            const auto visible = visibleRows();
            const bool changed = std::exchange(viewport_notification_forced_, false) ||
                                 !reported_viewport_ || *reported_viewport_ != visible;
            reported_viewport_ = visible;
            if (changed && viewport_changed_)
                viewport_changed_();
        });
    }

    wxColour selectedTextColour() const {
#ifdef __WXOSX__
        return selected_text_;
#elif defined(__WXMSW__)
        return highContrast() ? wxSystemSettings::GetColour(wxSYS_COLOUR_HIGHLIGHTTEXT)
                              : GetForegroundColour();
#else
        return wxSystemSettings::GetColour(wxSYS_COLOUR_HIGHLIGHTTEXT);
#endif
    }
#ifdef __WXOSX__
    wxRect rowRect(std::size_t index) const {
        const int height = OnMeasureItem(0);
        return {0, static_cast<int>(index) * height, GetClientSize().x, height};
    }
    void paintRows() {
        wxPaintDC dc(this);
        const wxRect update = GetUpdateClientRect();
        const auto [highlight, text] = sidebarSelectionColours(HasFocus());
        selected_text_ = text;
        const int inset = dipPixels(this, 4), radius = dipPixels(this, 5);
        const int height = OnMeasureItem(0);
        const auto first = static_cast<std::size_t>(std::max(0, update.y / height));
        const auto last = static_cast<std::size_t>(std::max(0, update.GetBottom() / height));
        for (std::size_t item = first; item <= last && item < GetItemCount(); ++item) {
            const wxRect row = rowRect(item);
            if (IsSelected(item)) {
                dc.SetPen(*wxTRANSPARENT_PEN);
                dc.SetBrush(wxBrush(highlight));
                dc.DrawRoundedRectangle(wxRect(row).Deflate(inset, 1), radius);
            }
            OnDrawItem(dc, row, item);
        }
    }
    wxColour selected_text_;
    class WheelToScrollView final : public wxEvtHandler {
        bool ProcessEvent(wxEvent &event) override {
            return event.GetEventType() != wxEVT_MOUSEWHEEL && wxEvtHandler::ProcessEvent(event);
        }
    };

    static wxWindow *scrollHost(wxWindow *parent) { return new wxPanel(parent); }
    void revealCurrent() {
        if (const int current = GetCurrent(); current != wxNOT_FOUND)
            scroll_view_->scrollToVisible(rowRect(static_cast<std::size_t>(current)));
    }
    void refreshRow(std::size_t index) { RefreshRect(rowRect(index)); }
#else
    static wxWindow *scrollHost(wxWindow *parent) { return parent; }
    void revealCurrent() {
        const int current = GetCurrent();
        if (current == wxNOT_FOUND)
            return;
        const auto row = static_cast<std::size_t>(current);
        if (!IsRowVisible(row))
            ScrollToRow(row);
        else
            while (row + 1 == GetVisibleRowsEnd() && row != GetVisibleRowsBegin() &&
                   ScrollToRow(GetVisibleRowsBegin() + 1)) {
            }
    }
    void refreshRow(std::size_t index) { RefreshRow(index); }
#endif
    void installAccessible();
    void announceCurrent(bool force = false);

    std::function<void()> viewport_changed_;
    std::optional<std::pair<std::size_t, std::size_t>> reported_viewport_;
    bool viewport_notification_pending_ = false;
    bool viewport_notification_forced_ = false;
    std::vector<ImageSidebarRow> rows_;
    wxString announced_;
    std::shared_ptr<AccessibleItems> accessible_items_ = std::make_shared<AccessibleItems>();
#ifdef __WXOSX__
    std::unique_ptr<NativeScrollView> scroll_view_;
#endif
};

inline void ImageSidebar::installAccessible() {
    accessible_items_->window = this;
    accessible_items_->name = _("Project images");
    accessible_items_->list = true;
    accessible_items_->count = [this] { return rows_.size(); };
    accessible_items_->item = [this](std::size_t index) {
        const auto &row = rows_.at(index);
        AccessibleItem item;
        item.identity = row.identity.empty() ? row.filename + "\n" + row.caption : row.identity;
        item.name = rowDescription(index);
        item.bounds = GetItemRect(index);
        item.selected = IsSelected(index);
        item.focused = static_cast<int>(index) == GetCurrent();
        return item;
    };
    accessible_items_->select = [this](std::size_t index, AccessibleSelection action) {
        if (index >= rows_.size())
            return false;
        SetFocus();
        switch (action) {
        case AccessibleSelection::Replace:
            selectOnly(static_cast<int>(index));
            break;
        case AccessibleSelection::Add:
            Select(index);
            SetCurrent(static_cast<int>(index));
            break;
        case AccessibleSelection::Remove:
            Select(index, false);
            break;
        case AccessibleSelection::Focus:
            SetCurrent(static_cast<int>(index));
            break;
        }
        if (action != AccessibleSelection::Focus)
            SendSelectedEvent();
        announceCurrent(true);
        return true;
    };
    accessible_items_->show_menu = [this](std::size_t index) {
        if (index >= rows_.size())
            return false;
        SetFocus();
        if (!IsSelected(index))
            selectOnly(static_cast<int>(index));
        else
            SetCurrent(static_cast<int>(index));
        wxContextMenuEvent event(wxEVT_CONTEXT_MENU, GetId(), wxDefaultPosition);
        event.SetEventObject(this);
        return GetEventHandler()->ProcessEvent(event);
    };
    installAccessibleItems(accessible_items_);
}

inline void ImageSidebar::announceCurrent(bool force) {
    const int current = GetCurrent();
    const wxString description = current == wxNOT_FOUND
                                     ? _("No image selected")
                                     : rowDescription(static_cast<std::size_t>(current));
    if (!force && description == announced_)
        return;
    announced_ = description;
    notifyAccessibleItems(accessible_items_);
}
} // namespace dewarper::gui
