#pragma once

#include "macos_window.hpp"
#include "wx_compat.hpp"
#include <wx/colour.h>
#include <wx/event.h>
#include <wx/settings.h>
#include <wx/window.h>
#ifdef __WXMSW__
#include <wx/msw/wrapwin.h>
#endif

namespace dewarper::gui {
#ifdef __WXMSW__
inline bool highContrast() {
    HIGHCONTRASTW contrast{};
    contrast.cbSize = sizeof contrast;
    return ::SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof contrast, &contrast, 0) &&
           (contrast.dwFlags & HCF_HIGHCONTRASTON);
}
#endif

inline wxColour secondaryTextColour() {
#ifdef __WXOSX__
    return secondaryLabelColour();
#else
#if defined(__WXMSW__) && wxCHECK_VERSION(3, 3, 0)
    if (wxSystemSettings::GetAppearance().IsDark() && !highContrast()) {
        const wxColour text = wxSystemSettings::GetColour(wxSYS_COLOUR_WINDOWTEXT);
        const wxColour back = wxSystemSettings::GetColour(wxSYS_COLOUR_WINDOW);
        const auto mix = [](unsigned char over, unsigned char under) {
            return static_cast<unsigned char>((3 * over + 2 * under + 2) / 5);
        };
        return wxColour(mix(text.Red(), back.Red()), mix(text.Green(), back.Green()),
                        mix(text.Blue(), back.Blue()));
    }
#endif
    return wxSystemSettings::GetColour(wxSYS_COLOUR_GRAYTEXT);
#endif
}

inline void useSecondaryText(wxWindow *window) {
    window->SetForegroundColour(secondaryTextColour());
#ifndef __WXOSX__
    window->Bind(wxEVT_SYS_COLOUR_CHANGED, [window](wxSysColourChangedEvent &event) {
        window->SetForegroundColour(secondaryTextColour());
        window->Refresh();
        event.Skip();
    });
#endif
}

#ifndef __WXOSX__
inline void backFloatingButton(wxWindow *button) {
    auto *panel = button->GetParent();
    panel->SetBackgroundColour(wxSystemSettings::GetColour(wxSYS_COLOUR_BTNFACE));
    panel->Bind(wxEVT_SYS_COLOUR_CHANGED, [panel](wxSysColourChangedEvent &event) {
        panel->SetBackgroundColour(wxSystemSettings::GetColour(wxSYS_COLOUR_BTNFACE));
        panel->Refresh();
        event.Skip();
    });
}
#endif

inline wxColour canvasBackgroundColour() {
#ifdef __WXOSX__
    return documentBackgroundColour();
#elif defined(__WXMSW__)
    return wxSystemSettings::GetColour(wxSYS_COLOUR_APPWORKSPACE);
#else
    return wxColour(38, 41, 46);
#endif
}
} // namespace dewarper::gui
