#pragma once
#include <wx/spinctrl.h>

#ifdef __WXOSX__
#include <wx/spinbutt.h>
#include <wx/textctrl.h>
#endif

namespace dewarper::gui {
inline void commitSpinText(wxSpinCtrl *control) {
#ifdef __WXOSX__
    wxFocusEvent commit;
    control->OnTextLostFocus(commit);
#else
    control->SetValue(control->GetValue());
#endif
}

#ifdef __WXOSX__
inline void enableSpinArrowKeys(wxSpinCtrl *control) {
    if (!control->HasFlag(wxSP_ARROW_KEYS))
        return;
    wxTextCtrl *text = nullptr;
    wxSpinButton *button = nullptr;
    for (wxWindow *child : control->GetChildren()) {
        if (auto *entry = dynamic_cast<wxTextCtrl *>(child))
            text = entry;
        if (auto *stepper = dynamic_cast<wxSpinButton *>(child))
            button = stepper;
    }
    if (!text || !button)
        return;
    text->Bind(wxEVT_KEY_DOWN, [button](wxKeyEvent &event) {
        if (event.HasAnyModifiers() ||
            (event.GetKeyCode() != WXK_UP && event.GetKeyCode() != WXK_DOWN)) {
            event.Skip();
            return;
        }
        button->TriggerScrollEvent(event.GetKeyCode() == WXK_UP ? wxEVT_SCROLL_LINEUP
                                                                : wxEVT_SCROLL_LINEDOWN);
    });
}
#endif
} // namespace dewarper::gui
