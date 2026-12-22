#pragma once

#include "app_namespace.hpp"
#include "wx_compat.hpp"

#include <wx/button.h>
#include <wx/dialog.h>
#include <wx/stattext.h>
#include <wx/string.h>
#include <wx/toplevel.h>
#include <wx/window.h>

#include <filesystem>
#include <vector>

class wxNotebook;

namespace dewarper::app {
wxStaticText *sidebarHeading(wxWindow *parent, const wxString &text);

wxString buttonLabel(const wxString &label);

void plainDialogButtons(wxWindow *dialog);

void arrangeDialogButtons(wxDialog *dialog, wxStdDialogButtonSizer *buttons);

bool revealFiles(const std::vector<fs::path> &paths);

wxTopLevelWindow *activeWindow();

wxBitmapBundle rotateIcon(wxWindow *window, bool clockwise);

#ifndef __WXOSX__
enum class ZoomIcon { Out, In, Menu };
wxBitmapBundle zoomIcon(wxWindow *window, ZoomIcon icon, int points);
#ifdef __WXMSW__
void showZoomGlyph(wxButton *button, ZoomIcon icon, int points);
void omitPagesFrame(wxNotebook *tabs);
#endif

constexpr bool kTextMenuArrow =
#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 1, 0)
    true;
#else
    false;
#endif
wxString zoomMenuLabel(const wxString &zoom, bool text_arrow);
#endif

void bindWindowCloseShortcut(wxTopLevelWindow *window, int command = wxID_CLOSE);

int showDocumentDialog(wxDialog &dialog, bool &presenting);
} // namespace dewarper::app
