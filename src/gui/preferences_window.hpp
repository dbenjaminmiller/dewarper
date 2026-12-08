#pragma once

#include "app_namespace.hpp"

#include <wx/dialog.h>
#include <wx/gdicmn.h>
#include <wx/scrolwin.h>
#include <wx/settings.h>
#include <wx/sizer.h>
#include <wx/window.h>

#include <algorithm>
#include <memory>

namespace dewarper::app {
void showPreferences(wxWindow *parent);
#ifdef __WXMSW__
bool closePreferences();
#endif
wxWindow *createGpuPreferences(wxWindow *parent);
#if DEWARPER_UPDATER
wxWindow *createUpdatePreferences(wxWindow *parent);
#endif

#ifndef __WXOSX__
class PreferencesPage final : public wxScrolledWindow {
  public:
    explicit PreferencesPage(wxWindow *parent)
        : wxScrolledWindow(parent, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                           wxVSCROLL | wxHSCROLL) {
        SetScrollRate(dipPixels(this, 12), dipPixels(this, 12));
    }

  protected:
    wxSize DoGetBestSize() const override {
        auto size = GetSizer() ? GetSizer()->CalcMin() : wxSize(0, 0);
        size.x += std::max(0, wxSystemSettings::GetMetric(wxSYS_VSCROLL_X, GetParent()));
        return size + GetWindowBorderSize();
    }
};

std::unique_ptr<wxDialog> createPreferencesDialog(wxWindow *parent);
void fitPreferencesDialog(wxDialog &dialog, const wxRect &work_area, wxWindow *parent = nullptr);
#endif
} // namespace dewarper::app
