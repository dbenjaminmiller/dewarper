#pragma once
#include "translations.hpp"
#include <wx/wx.h>
namespace dewarper::gui {
inline void appendZoomItems(wxMenu *menu, bool shortcuts) {
    const auto item = [&](int id, const wxString &label, const char *shortcut) {
        return new wxMenuItem(menu, id, shortcuts ? withShortcut(label, shortcut) : label);
    };
#if defined(__WXOSX__) || !wxCHECK_VERSION(3, 1, 6)
    auto *zoom_in = item(wxID_ZOOM_IN, _("Zoom &In"), "Ctrl+=");
#else
    auto *zoom_in = item(wxID_ZOOM_IN, _("Zoom &In"), "Ctrl++");
#endif
    auto *zoom_out = item(wxID_ZOOM_OUT, _("Zoom &Out"), "Ctrl+-");
#ifdef __WXOSX__
    auto *actual_size = item(wxID_ZOOM_100, _("&Actual Size"), "Ctrl+0");
    auto *fit = item(wxID_ZOOM_FIT, _("Zoom to &Fit"), "Ctrl+9");
    for (auto *zoom : {actual_size, fit, zoom_in, zoom_out})
        menu->Append(zoom);
#else
    auto *actual_size = item(wxID_ZOOM_100, _("&Actual Size"), "Ctrl+1");
    auto *fit = item(wxID_ZOOM_FIT, _("Zoom to &Fit"), "Ctrl+0");
#if wxCHECK_VERSION(3, 1, 6)
    if (shortcuts) {
        zoom_in->AddExtraAccel({wxACCEL_CTRL, WXK_NUMPAD_ADD});
#ifdef __WXMSW__
        zoom_in->AddExtraAccel({wxACCEL_CTRL | wxACCEL_SHIFT, '+'});
#else
        zoom_in->AddExtraAccel({wxACCEL_CTRL, '='});
#endif
        zoom_out->AddExtraAccel({wxACCEL_CTRL, WXK_NUMPAD_SUBTRACT});
        actual_size->AddExtraAccel({wxACCEL_CTRL, WXK_NUMPAD1});
        fit->AddExtraAccel({wxACCEL_CTRL, WXK_NUMPAD0});
    }
#endif
    for (auto *zoom : {zoom_in, zoom_out, actual_size, fit})
        menu->Append(zoom);
#endif
}
} // namespace dewarper::gui
