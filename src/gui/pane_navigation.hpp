#pragma once
#include <wx/event.h>
#include <wx/toplevel.h>
#include <wx/weakref.h>
#include <wx/window.h>
#include <array>
#ifdef __WXMSW__
#include <wx/msw/wrapwin.h>
#endif

namespace dewarper::gui {
inline void revealKeyboardFocus(wxWindow *window) {
#ifdef __WXMSW__
    ::SendMessageW(static_cast<HWND>(window->GetHandle()), WM_CHANGEUISTATE,
                   MAKEWPARAM(UIS_CLEAR, UISF_HIDEFOCUS), 0);
#else
    (void)window;
#endif
}

class PaneNavigation {
  public:
    using Panes = std::array<wxWindow *, 3>;

    wxWindow *destination(const wxKeyEvent &event, wxWindow *focused, wxWindow *owner,
                          const Panes &panes, wxWindow *parameters_default) {
#if defined(__WXMSW__) || defined(__WXGTK__)
        const int modifiers = event.GetModifiers() & ~wxMOD_SHIFT;
#ifdef __WXMSW__
        if (event.GetKeyCode() != WXK_F6 || modifiers != wxMOD_NONE)
            return nullptr;
#else
        if (event.GetKeyCode() != WXK_TAB || modifiers != wxMOD_CONTROL)
            return nullptr;
#endif
        if (!focused || wxGetTopLevelParent(focused) != owner)
            return nullptr;
        std::size_t current = 0;
        for (std::size_t i = 0; i < panes.size(); ++i)
            if (focused == panes[i] || panes[i]->IsDescendant(focused)) {
                current = i;
                last_focus_[i] = focused;
                break;
            }
#ifdef __WXGTK__
        if (current == 2)
            return nullptr;
#endif
        const auto next = (current + (event.ShiftDown() ? panes.size() - 1 : 1)) % panes.size();
        auto *target = last_focus_[next].get();
        if (!available(target, owner))
            target = next == 2 ? parameters_default : panes[next];
        return target;
#else
        (void)event;
        (void)focused;
        (void)owner;
        (void)panes;
        (void)parameters_default;
        return nullptr;
#endif
    }

    bool handle(const wxKeyEvent &event, wxWindow *owner, const Panes &panes,
                wxWindow *parameters_default) {
        auto *target = destination(event, wxWindow::FindFocus(), owner, panes, parameters_default);
        if (!target || wxGetTopLevelParent(target) != owner)
            return false;
        revealKeyboardFocus(target);
        target->SetFocus();
        return true;
    }

  private:
    static bool available(wxWindow *target, wxWindow *owner) {
        if (!target || wxGetTopLevelParent(target) != owner)
            return false;
        for (auto *window = target; window && window != owner; window = window->GetParent())
            if (!window->IsShown() || !window->IsEnabled())
                return false;
        return true;
    }
    std::array<wxWeakRef<wxWindow>, 3> last_focus_;
};
} // namespace dewarper::gui
