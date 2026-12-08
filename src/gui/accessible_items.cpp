#include "accessible_items.hpp"
#if defined(__WXMSW__) && wxUSE_ACCESSIBILITY
#include <wx/access.h>
#include <wx/translation.h>
#include <wx/variant.h>

namespace dewarper::gui {
namespace {
wxAccessible *accessibleOf(wxWindow *window) {
    for (auto *child : window->GetChildren())
        accessibleOf(child);
    if (!window->GetAccessible())
        window->SetAccessible(new wxWindowAccessible(window));
    return window->GetAccessible();
}

class ItemsAccessible final : public wxAccessible {
  public:
    explicit ItemsAccessible(const std::shared_ptr<AccessibleItems> &items)
        : wxAccessible(items->window), items_(items) {}
    wxAccStatus GetChildCount(int *count) override {
        const auto items = items_.lock();
        *count = items && items->window
                     ? static_cast<int>(items->count() + items->window->GetChildren().GetCount())
                     : 0;
        return wxACC_OK;
    }
    wxAccStatus GetChild(int child, wxAccessible **object) override {
        *object = child == wxACC_SELF ? this : nullptr;
        if (auto *control = controlAt(child))
            *object = accessibleOf(control);
        return child == wxACC_SELF || *object || get(child) ? wxACC_OK : wxACC_FAIL;
    }
    wxAccStatus GetName(int child, wxString *name) override {
        if (child == wxACC_SELF) {
            const auto items = items_.lock();
            if (!items)
                return wxACC_FAIL;
            *name = items->name;
        } else if (const auto item = get(child))
            *name = item->name;
        else
            return wxACC_FAIL;
        return wxACC_OK;
    }
    wxAccStatus GetValue(int child, wxString *value) override {
        if (const auto item = get(child)) {
            *value = item->value;
            return wxACC_OK;
        }
        return wxACC_NOT_IMPLEMENTED;
    }
    wxAccStatus GetRole(int child, wxAccRole *role) override {
        const auto items = items_.lock();
        if (!items || (child != wxACC_SELF && !get(child)))
            return wxACC_FAIL;
        *role = child == wxACC_SELF ? (items->list ? wxROLE_SYSTEM_LIST : wxROLE_SYSTEM_GROUPING)
                                    : (items->list ? wxROLE_SYSTEM_LISTITEM : wxROLE_SYSTEM_GRIP);
        return wxACC_OK;
    }
    wxAccStatus GetState(int child, long *state) override {
        if (child == wxACC_SELF)
            return wxACC_NOT_IMPLEMENTED;
        const auto item = get(child);
        const auto items = items_.lock();
        if (!item || !items)
            return wxACC_FAIL;
        *state = wxACC_STATE_SYSTEM_SELECTABLE | wxACC_STATE_SYSTEM_FOCUSABLE;
        if (item->selected)
            *state |= wxACC_STATE_SYSTEM_SELECTED;
        if (item->focused && items->window->HasFocus())
            *state |= wxACC_STATE_SYSTEM_FOCUSED;
        if (!item->enabled)
            *state |= wxACC_STATE_SYSTEM_UNAVAILABLE;
        if (!items->window->GetClientRect().Intersects(item->bounds))
            *state |= wxACC_STATE_SYSTEM_OFFSCREEN;
        return wxACC_OK;
    }
    wxAccStatus GetLocation(wxRect &rect, int child) override {
        if (child == wxACC_SELF)
            return wxACC_NOT_IMPLEMENTED;
        const auto item = get(child);
        const auto items = items_.lock();
        if (!item || !items)
            return wxACC_FAIL;
        rect = item->bounds;
        rect.SetPosition(items->window->ClientToScreen(rect.GetPosition()));
        return wxACC_OK;
    }
    wxAccStatus HitTest(const wxPoint &point, int *child, wxAccessible **object) override {
        *child = wxACC_SELF;
        *object = nullptr;
        const auto items = items_.lock();
        if (!items || !items->window)
            return wxACC_FAIL;
        for (auto *control : items->window->GetChildren())
            if (control->IsShown() && control->GetScreenRect().Contains(point)) {
                *object = accessibleOf(control);
                return wxACC_OK;
            }
        const auto local = items->window->ScreenToClient(point);
        for (std::size_t index = 0; index < items->count(); ++index)
            if (items->item(index).bounds.Contains(local)) {
                *child = static_cast<int>(index + 1);
                break;
            }
        return wxACC_OK;
    }
    wxAccStatus GetDefaultAction(int child, wxString *action) override {
        if (!get(child))
            return wxACC_FAIL;
        *action = _("Select");
        return wxACC_OK;
    }
    wxAccStatus DoDefaultAction(int child) override {
        return Select(
            child, static_cast<wxAccSelectionFlags>(wxACC_SEL_TAKEFOCUS | wxACC_SEL_TAKESELECTION));
    }
    wxAccStatus Select(int child, wxAccSelectionFlags flags) override {
        const auto item = get(child);
        const auto items = items_.lock();
        if (!item || !items)
            return wxACC_FAIL;
        auto action = AccessibleSelection::Focus;
        if (flags & wxACC_SEL_TAKESELECTION)
            action = AccessibleSelection::Replace;
        else if (flags & wxACC_SEL_ADDSELECTION)
            action = AccessibleSelection::Add;
        else if (flags & wxACC_SEL_REMOVESELECTION)
            action = AccessibleSelection::Remove;
        else if (flags & wxACC_SEL_EXTENDSELECTION)
            return wxACC_NOT_IMPLEMENTED;
        return items->activate(child - 1, item->identity, action) ? wxACC_OK : wxACC_FAIL;
    }
    wxAccStatus GetSelections(wxVariant *selection) override {
        selection->NullList();
        const auto items = items_.lock();
        if (!items || !items->window)
            return wxACC_FAIL;
        for (std::size_t index = 0; index < items->count(); ++index)
            if (items->item(index).selected)
                selection->Append(wxVariant(static_cast<long>(index + 1)));
        return wxACC_OK;
    }
    wxAccStatus GetFocus(int *child, wxAccessible **object) override {
        *child = wxACC_SELF;
        *object = nullptr;
        const auto items = items_.lock();
        if (!items || !items->window || !items->window->HasFocus())
            return wxACC_OK;
        if (const auto focused = items->focusedIndex())
            *child = static_cast<int>(*focused + 1);
        else
            *object = this;
        return wxACC_OK;
    }

    void notifyFocus() {
        const auto items = items_.lock();
        const auto focused = items ? items->focusedIndex() : std::nullopt;
        if (!focused) {
            announced_focus_.clear();
            return;
        }
        const auto identity = items->get(*focused)->identity;
        if (announced_focus_ != identity) {
            announced_focus_ = identity;
            wxAccessible::NotifyEvent(wxACC_EVENT_OBJECT_FOCUS, items->window, wxOBJID_CLIENT,
                                      static_cast<int>(*focused + 1));
        }
    }

  private:
    wxString announced_focus_;
    wxWindow *controlAt(int child) const {
        const auto items = items_.lock();
        if (!items || !items->window || child <= static_cast<int>(items->count()))
            return nullptr;
        const auto &controls = items->window->GetChildren();
        const auto index = static_cast<std::size_t>(child) - items->count() - 1;
        return index < controls.GetCount() ? controls.Item(index)->GetData() : nullptr;
    }
    std::optional<AccessibleItem> get(int child) const {
        const auto items = items_.lock();
        return items && child > 0 ? items->get(static_cast<std::size_t>(child - 1)) : std::nullopt;
    }
    std::weak_ptr<AccessibleItems> items_;
};
} // namespace
void installAccessibleItems(const std::shared_ptr<AccessibleItems> &items) {
    items->window->SetAccessible(new ItemsAccessible(items));
}
void notifyAccessibleItems(const std::shared_ptr<AccessibleItems> &items, bool structure) {
    if (items && items->window) {
        wxAccessible::NotifyEvent(structure ? wxACC_EVENT_OBJECT_REORDER
                                            : wxACC_EVENT_OBJECT_SELECTION,
                                  items->window, wxOBJID_CLIENT, wxACC_SELF);
        if (items->window)
            static_cast<ItemsAccessible *>(items->window->GetAccessible())->notifyFocus();
    }
}
} // namespace dewarper::gui
#endif
