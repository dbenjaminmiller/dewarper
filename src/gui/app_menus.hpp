#pragma once

#include "app_namespace.hpp"
#include "zoom_menu.hpp"

#include <wx/menu.h>
#include <wx/string.h>
#include <wx/window.h>

namespace dewarper::app {
using dewarper::gui::appendZoomItems;

void appendStandardEditingItems(wxMenu *menu);
wxString historyItemLabel(bool redo, const wxString &action);

void registerRecentMenu(wxMenu *menu, wxWindow *owner);
void unregisterRecentMenu(wxMenu *menu);

wxMenu *appendRecentMenu(wxMenu *file, wxWindow *owner);

void appendApplicationItems(wxMenu *file);
void appendToolsMenu(wxMenuBar *bar);
void appendPreferencesItem(wxMenu *edit);
void appendWindowAndHelpMenus(wxMenuBar *bar);
wxMenuBar *makeIntroductionMenu(wxWindow *owner);
} // namespace dewarper::app
