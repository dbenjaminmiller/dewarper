#include "app_widgets.hpp"
#include "app_text.hpp"
#include "desktop_integration.hpp"
#include "macos_window.hpp"
#include "reveal_files.hpp"
#include "system_icons.hpp"

#include <wx/wx.h>
#include <wx/artprov.h>
#include <wx/evtloop.h>
#ifdef __WXMSW__
#include <wx/notebook.h>
#include <wx/msw/wrapcctl.h>
#endif

#include <algorithm>
#include <array>
#include <string>

namespace dewarper::app {
wxStaticText *sidebarHeading(wxWindow *parent, const wxString &text) {
    auto *heading = new wxStaticText(parent, wxID_ANY, text);
#ifdef __WXOSX__
    heading->SetFont(heading->GetFont().Smaller().Bold());
    heading->SetForegroundColour(wxSystemSettings::GetColour(wxSYS_COLOUR_GRAYTEXT));
#else
    heading->SetFont(heading->GetFont().Bold());
#endif
    return heading;
}

wxString buttonLabel(const wxString &label) {
#ifdef __WXOSX__
#if wxCHECK_VERSION(3, 2, 0)
    return wxStripMenuCodes(label, wxStrip_Mnemonics | wxStrip_CJKMnemonics);
#else
    return wxStripMenuCodes(label, wxStrip_Mnemonics);
#endif
#else
    return label;
#endif
}

void plainDialogButtons(wxWindow *dialog) {
#ifdef __WXGTK__
    for (const int id : {wxID_OK, wxID_CANCEL, wxID_CLOSE})
        if (auto *button = dynamic_cast<wxButton *>(dialog->FindWindow(id))) {
            button->SetId(kPlainStockButton);
            button->SetLabel(wxGetStockLabel(id, wxSTOCK_NOFLAGS));
            button->SetId(id);
        }
#else
    (void)dialog;
#endif
}

void arrangeDialogButtons(wxDialog *dialog, wxStdDialogButtonSizer *buttons) {
    plainDialogButtons(dialog);
    buttons->Realize();
#ifdef __WXOSX__
    // wxWidgets indents the row at both ends; AppKit's buttons meet the dialog's margins.
    buttons->Remove(static_cast<int>(buttons->GetItemCount()) - 1);
    buttons->Remove(0);
    if (auto *alternative = buttons->GetNegativeButton())
        buttons->GetItem(alternative)->SetFlag(wxALIGN_CENTRE);
#endif
}

wxBitmapBundle rotateIcon(wxWindow *window, bool clockwise) {
#ifdef __WXOSX__
    (void)window;
    return dewarper::gui::systemSymbolIcon(clockwise ? "rotate.right" : "rotate.left",
                                           clockwise ? _("Rotate right") : _("Rotate left"));
#elif defined(__WXMSW__)
    (void)window;
    (void)clockwise;
    return {};
#else
    return dewarper::gui::themeIcon(clockwise ? "object-rotate-right" : "object-rotate-left",
                                    wxART_BUTTON);
#endif
}

#ifndef __WXOSX__
#ifdef __WXMSW__
namespace {
wchar_t zoomGlyph(ZoomIcon icon) {
    return icon == ZoomIcon::Out ? 0xE71F : icon == ZoomIcon::In ? 0xE8A3 : 0xE70D;
}
} // namespace

void omitPagesFrame(wxNotebook *tabs) {
    const auto clip = [tabs] {
        const auto window = static_cast<HWND>(tabs->GetHWND());
        LONG row = 0;
        for (int i = 0; i < TabCtrl_GetItemCount(window); ++i) {
            RECT item;
            if (TabCtrl_GetItemRect(window, i, &item))
                row = std::max(row, item.bottom);
        }
        if (row <= 0)
            return;
        RECT pages;
        ::GetClientRect(window, &pages);
        const LONG width = pages.right;
        TabCtrl_AdjustRect(window, FALSE, &pages);
        if (pages.bottom <= row + 1 || pages.right <= pages.left)
            return;
        HRGN region = ::CreateRectRgn(0, 0, width, row + 1);
        HRGN inside = ::CreateRectRgn(pages.left, row + 1, pages.right, pages.bottom);
        ::CombineRgn(region, region, inside, RGN_OR);
        ::DeleteObject(inside);
        if (!::SetWindowRgn(window, region, TRUE))
            ::DeleteObject(region);
    };
    tabs->Bind(wxEVT_SIZE, [clip](wxSizeEvent &event) {
        event.Skip();
        clip();
    });
    tabs->CallAfter(clip);
}

void showZoomGlyph(wxButton *button, ZoomIcon icon, int points) {
    const auto glyph = zoomGlyph(icon);
    const auto font = dewarper::gui::windowsIconFont(glyph, points);
    button->SetFont(font.IsOk() ? font : button->GetParent()->GetFont());
    button->SetLabel(font.IsOk()             ? wxString(glyph)
                     : icon == ZoomIcon::In  ? wxS("+")
                     : icon == ZoomIcon::Out ? wxS("−")
                                             : wxS("▾"));
}
#endif

wxBitmapBundle zoomIcon(wxWindow *window, ZoomIcon icon, int points) {
#ifdef __WXMSW__
    (void)window;
    return dewarper::gui::windowsIconGlyph(zoomGlyph(icon), points);
#else
    const auto names = icon == ZoomIcon::Out  ? std::array{"zoom-out", "zoom-out-symbolic"}
                       : icon == ZoomIcon::In ? std::array{"zoom-in", "zoom-in-symbolic"}
                                              : std::array{"pan-down-symbolic", "pan-down"};
    for (const auto *name : names)
        if (auto bitmap =
                dewarper::gui::themeIcon(name, wxART_TOOLBAR, dipSize(window, points, points));
            bitmap.IsOk())
            return bitmap;
    return {};
#endif
}

wxString zoomMenuLabel(const wxString &zoom, bool text_arrow) {
    return text_arrow ? zoom + wxS(" ▾") : zoom;
}
#endif

void bindWindowCloseShortcut(wxTopLevelWindow *window, int command) {
    wxAcceleratorEntry close;
    close.Set(wxACCEL_CMD, 'W', command);
    window->SetAcceleratorTable(wxAcceleratorTable(1, &close));
    window->Bind(wxEVT_MENU, [window](wxCommandEvent &) { window->Close(); }, command);
}

int showDocumentDialog(wxDialog &dialog, bool &presenting) {
    if (presenting)
        return wxID_CANCEL;
    presenting = true;
    struct Reset {
        bool &flag;
        ~Reset() { flag = false; }
    } reset{presenting};
    auto *owner = dynamic_cast<wxTopLevelWindow *>(dialog.GetParent());
    if (owner && owner->IsIconized()) {
        owner->Iconize(false);
        owner->Raise();
    }
    if (!owner || !owner->IsShown())
        return dialog.ShowModal();
#ifdef __WXOSX__
    wxEventLoop loop;
    bool ended = false;
    int choice = wxID_CANCEL;
    dialog.ShowWindowModalThenDo([&](int result) {
        choice = result;
        ended = true;
        loop.ScheduleExit();
    });
    if (!ended)
        loop.Run();
    return choice;
#else
    return dialog.ShowModal();
#endif
}

bool revealFiles(const std::vector<fs::path> &paths) {
    constexpr std::size_t kMaximumWindows = 5;
    const auto folders = dewarper::gui::filesByFolder(paths);
    if (folders.empty())
        return false;
#ifdef __WXOSX__
    wxArrayString files;
    for (const auto &file : dewarper::gui::filesToShow(folders, kMaximumWindows, true))
        files.Add(displayPath(file));
    dewarper::gui::revealInFinder(files);
#elif defined(__WXGTK__)
    std::vector<std::string> shown;
    for (const auto &file : dewarper::gui::filesToShow(folders, kMaximumWindows, false))
        shown.push_back(file.native());
    std::vector<wxString> shown_folders;
    for (std::size_t i = 0; i < folders.size() && i < kMaximumWindows; ++i)
        shown_folders.push_back(displayPath(folders[i].folder));
    dewarper::gui::showItemsInFileManager(shown, [shown_folders] {
        for (const auto &folder : shown_folders)
            wxLaunchDefaultApplication(folder);
    });
#elif defined(__WXMSW__)
    for (auto file : dewarper::gui::filesToShow(folders, kMaximumWindows, false))
        wxExecute("explorer.exe /select,\"" + displayPath(file.make_preferred()) + "\"",
                  wxEXEC_ASYNC);
#else
    for (std::size_t i = 0; i < folders.size() && i < kMaximumWindows; ++i)
        wxLaunchDefaultApplication(displayPath(folders[i].folder));
#endif
    return true;
}

wxTopLevelWindow *activeWindow() {
    for (auto *entry : wxTopLevelWindows) {
        auto *window = dynamic_cast<wxTopLevelWindow *>(entry);
        if (window && window->IsActive())
            return window;
    }
    return nullptr;
}
} // namespace dewarper::app
