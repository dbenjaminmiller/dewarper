#include "check_tree.hpp"

#include <algorithm>
#ifdef __WXMSW__
#include <wx/dcmemory.h>
#include <wx/renderer.h>
#include <wx/treectrl.h>
#elif !defined(__WXOSX__)
#include <wx/treelist.h>
#endif

namespace dewarper::gui {
namespace {
void tickRows(CheckGroups::Group &group, bool ticked) {
    for (auto &row : group.rows)
        row.ticked = ticked;
}
} // namespace

wxCheckBoxState CheckGroups::state(const Position &position) const {
    const auto &rows = groups_.at(position.group).rows;
    if (position.row)
        return rows.at(*position.row).ticked ? wxCHK_CHECKED : wxCHK_UNCHECKED;
    const auto ticked =
        std::count_if(rows.begin(), rows.end(), [](const Row &row) { return row.ticked; });
    return ticked == 0                                       ? wxCHK_UNCHECKED
           : static_cast<std::size_t>(ticked) == rows.size() ? wxCHK_CHECKED
                                                             : wxCHK_UNDETERMINED;
}

bool CheckGroups::anyTicked() const {
    for (std::size_t group = 0; group < groups_.size(); ++group)
        if (state({group, {}}) != wxCHK_UNCHECKED)
            return true;
    return false;
}

void CheckGroups::press(const Position &position) {
    const bool ticked = state(position) != wxCHK_CHECKED;
    auto &group = groups_[position.group];
    if (position.row)
        group.rows[*position.row].ticked = ticked;
    else
        tickRows(group, ticked);
    report();
}

void CheckGroups::tickAll(bool ticked) {
    for (auto &group : groups_)
        tickRows(group, ticked);
    report();
}

void CheckGroups::report() const {
    if (shown)
        shown();
    if (changed)
        changed();
}

#ifndef __WXOSX__
namespace {
#ifdef __WXMSW__
class NativeTree : public wxTreeCtrl {
  public:
    using Item = wxTreeItemId;
    NativeTree(wxWindow *parent, const wxSize &size)
        : wxTreeCtrl(parent, wxID_ANY, wxDefaultPosition, size,
                     wxTR_HIDE_ROOT | wxTR_HAS_BUTTONS | wxTR_TWIST_BUTTONS | wxTR_LINES_AT_ROOT |
                         wxTR_NO_LINES) {
        SetStateImages(
            {checkBox(0), checkBox(wxCONTROL_CHECKED), checkBox(wxCONTROL_UNDETERMINED)});
        AddRoot({});
        Bind(wxEVT_TREE_STATE_IMAGE_CLICK,
             [this](wxTreeEvent &event) { pressed(event.GetItem()); });
        Bind(wxEVT_CHAR, [this](wxKeyEvent &event) {
            if (event.GetKeyCode() == WXK_SPACE && GetSelection().IsOk())
                pressed(GetSelection());
            else
                event.Skip();
        });
    }

  protected:
    void setState(const Item &item, wxCheckBoxState state) { SetItemState(item, state); }
    virtual void pressed(const Item &item) = 0;

  private:
    wxBitmapBundle checkBox(int flags) {
        const auto size = wxRendererNative::Get().GetCheckBoxSize(this);
        wxBitmap bitmap(size);
        wxMemoryDC dc(bitmap);
        dc.SetBackground(GetBackgroundColour());
        dc.Clear();
        wxRendererNative::Get().DrawCheckBox(this, dc, size, flags);
        dc.SelectObject(wxNullBitmap);
        return bitmap;
    }
};
#else
class NativeTree : public wxTreeListCtrl {
  public:
    using Item = wxTreeListItem;
    NativeTree(wxWindow *parent, const wxSize &size)
        : wxTreeListCtrl(parent, wxID_ANY, wxDefaultPosition, size, wxTL_3STATE | wxTL_NO_HEADER) {
        AppendColumn({});
        Bind(wxEVT_TREELIST_ITEM_CHECKED,
             [this](wxTreeListEvent &event) { pressed(event.GetItem()); });
    }

  protected:
    void setState(const Item &item, wxCheckBoxState state) { CheckItem(item, state); }
    virtual void pressed(const Item &item) = 0;
};
#endif

class CheckTree final : public NativeTree {
  public:
    CheckTree(wxWindow *parent, const wxSize &size, std::shared_ptr<CheckGroups> groups)
        : NativeTree(parent, size), groups_(std::move(groups)) {
        for (const auto &group : groups_->groups()) {
            const std::size_t index = headings_.size();
            headings_.push_back(AppendItem(GetRootItem(), group.label));
            items_.push_back({headings_.back(), {index, {}}});
            for (std::size_t row = 0; row < group.rows.size(); ++row)
                items_.push_back(
                    {AppendItem(headings_.back(), group.rows[row].label), {index, row}});
        }
        show();
        for (const auto &heading : headings_)
            Expand(heading);
        groups_->shown = [this] { show(); };
    }
    ~CheckTree() override { groups_->shown = nullptr; }

  private:
    void show() {
        for (const auto &[item, position] : items_)
            setState(item, groups_->state(position));
    }
    void pressed(const Item &item) override {
        for (const auto &[known, position] : items_)
            if (known == item)
                return groups_->press(position);
    }

    std::shared_ptr<CheckGroups> groups_;
    std::vector<Item> headings_;
    std::vector<std::pair<Item, CheckGroups::Position>> items_;
};
} // namespace

wxWindow *createCheckTree(wxWindow *parent, const wxSize &size,
                          const std::shared_ptr<CheckGroups> &groups) {
    return new CheckTree(parent, size, groups);
}
#endif
} // namespace dewarper::gui
