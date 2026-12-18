#include "app_menus.hpp"
#include "macos_window.hpp"

#include <wx/wx.h>

namespace dewarper::app {
void appendStandardEditingItems(wxMenu *menu) {
    menu->Append(wxID_CUT, withShortcut(_("Cu&t"), "Ctrl+X"));
    menu->Append(wxID_COPY, withShortcut(_("&Copy"), "Ctrl+C"));
    menu->Append(wxID_PASTE, withShortcut(_("&Paste"), "Ctrl+V"));
    menu->AppendSeparator();
    menu->Append(wxID_SELECTALL, withShortcut(_("Select &All"), "Ctrl+A"));
}

wxString historyItemLabel(bool redo, const wxString &action) {
    wxString label;
    if (action.empty())
        label = redo ? _("&Redo") : _("&Undo");
    else if (redo)
        label = wxString::Format(_("&Redo %s"), action);
    else
        label = wxString::Format(_("&Undo %s"), action);
#if defined(__WXOSX__) || defined(__WXGTK__)
    return withShortcut(label, redo ? "Ctrl+Shift+Z" : "Ctrl+Z");
#else
    return withShortcut(label, redo ? "Ctrl+Y" : "Ctrl+Z");
#endif
}

wxMenu *appendRecentMenu(wxMenu *file, wxWindow *owner) {
    auto *recent = new wxMenu;
#ifdef __WXOSX__
    file->Append(kRecentMenu, _("Open Recent"), recent);
#else
    file->Append(kRecentMenu, _("Recent &Files"), recent);
#endif
    registerRecentMenu(recent, owner);
    return recent;
}

void appendApplicationItems(wxMenu *file) {
#ifdef __WXOSX__
    file->Append(
        wxID_PREFERENCES,
        withShortcut(dewarper::gui::usesSettingsLabel() ? _(L"Settings…") : _(L"Preferences…"),
                     "Ctrl+,"));
    file->Append(wxID_EXIT, withShortcut(_("Quit"), "Ctrl+Q"));
#elif defined(__WXGTK__)
    file->AppendSeparator();
    file->Append(wxID_EXIT, withShortcut(_("&Quit"), "Ctrl+Q"));
#else
    file->AppendSeparator();
    file->Append(wxID_EXIT, _("E&xit"));
#endif
}

void appendToolsMenu(wxMenuBar *bar) {
#ifdef __WXMSW__
    auto *tools = new wxMenu;
    tools->Append(wxID_PREFERENCES, _(L"&Options…"));
    bar->Append(tools, _("&Tools"));
#else
    (void)bar;
#endif
}

void appendPreferencesItem(wxMenu *edit) {
#ifdef __WXGTK__
    if (edit->GetMenuItemCount())
        edit->AppendSeparator();
    edit->Append(wxID_PREFERENCES, withShortcut(_(L"Prefere&nces…"), "Ctrl+,"));
#else
    (void)edit;
#endif
}

void appendWindowAndHelpMenus(wxMenuBar *bar) {
#ifdef __WXOSX__
    auto *window = new wxMenu;
    window->Append(wxID_ICONIZE_FRAME, withShortcut(_("Minimize"), "Ctrl+M"));
    window->Append(kWindowZoom, wxGETTEXT_IN_CONTEXT("Window menu", "Zoom"));
    window->AppendSeparator();
    window->Append(kBringToFront, _("Bring All to Front"));
    window->AppendSeparator();
    window->Append(kShowIntro, _("Show Welcome Window"));
    bar->Append(window, _("&Window"));
    auto *help = new wxMenu;
    help->Append(wxID_HELP, withShortcut(_("Dewarper Help"), "Ctrl+?"));
    help->Append(wxID_ABOUT, _("About Dewarper"));
    bar->Append(help, _("&Help"));
#if DEWARPER_UPDATER
    bar->OSXGetAppleMenu()->Insert(1, kCheckForUpdates, _(L"Check for Updates…"));
#endif
#else
    auto *help = new wxMenu;
    help->Append(wxID_HELP, withShortcut(_("Dewarper &Help"), "F1"));
    help->AppendSeparator();
#if DEWARPER_UPDATER
    help->Append(kCheckForUpdates, _(L"Check for &Updates…"));
    help->AppendSeparator();
#endif
    help->Append(wxID_ABOUT, _("&About Dewarper"));
    bar->Append(help, _("&Help"));
#endif
}

wxMenuBar *makeIntroductionMenu(wxWindow *owner) {
    auto *bar = new wxMenuBar;
    auto *file = new wxMenu;
    file->Append(kNewProject, withShortcut(_("&New"), "Ctrl+N"));
    file->Append(kOpenDocuments, withShortcut(_(L"&Open…"), "Ctrl+O"));
    appendRecentMenu(file, owner);
    file->AppendSeparator();
    file->Append(kCloseIntro, withShortcut(_("&Close"), "Ctrl+W"));
    appendApplicationItems(file);
    bar->Append(file, _("&File"));
#if defined(__WXOSX__) || defined(__WXGTK__)
    auto *edit = new wxMenu;
#ifdef __WXOSX__
    appendStandardEditingItems(edit);
#endif
    appendPreferencesItem(edit);
    bar->Append(edit, _("&Edit"));
#endif
    appendToolsMenu(bar);
    appendWindowAndHelpMenus(bar);
    return bar;
}
} // namespace dewarper::app
