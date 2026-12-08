#include "about_window.hpp"
#include "../acknowledgments.hpp"
#include "app_namespace.hpp"
#include "app_widgets.hpp"
#include "application.hpp"
#include "dewarper/pipeline.hpp"
#include "macos_window.hpp"
#include "window_icons.hpp"

#include <wx/wx.h>
#include <wx/hyperlink.h>
#include <wx/statbmp.h>
#include <wx/weakref.h>

#include <memory>

namespace dewarper::app {
namespace {
wxDialog *createAcknowledgmentsDialog(wxWindow *parent, long style) {
    auto *dialog = new wxDialog(parent, wxID_ANY, _("Acknowledgments"), wxDefaultPosition,
                                wxDefaultSize, style | wxRESIZE_BORDER);
    auto *layout = new wxBoxSizer(wxVERTICAL);
    const auto dip = [dialog](int pixels) { return dipPixels(dialog, pixels); };
    auto *notices = new wxTextCtrl(dialog, wxID_ANY, wxString::FromUTF8(kLibraryAcknowledgments),
                                   wxDefaultPosition, wxSize(dip(560), dip(420)),
                                   wxTE_MULTILINE | wxTE_READONLY | wxTE_WORDWRAP);
    layout->Add(notices, 1, wxEXPAND | wxLEFT | wxRIGHT | wxTOP, dip(18));
#ifdef __WXOSX__
    layout->AddSpacer(dip(18));
#else
    layout->Add(dialog->CreateButtonSizer(wxOK), 0, wxEXPAND | wxALL, dip(18));
    plainDialogButtons(dialog);
#endif
    dialog->SetSizerAndFit(layout);
    dewarper::gui::disableNativeTabbing(dialog);
    bindWindowCloseShortcut(dialog);
    return dialog;
}

void showAcknowledgments(wxWindow *about) {
#ifdef __WXOSX__
    (void)about;
    application().showAcknowledgmentsWindow();
#else
    std::unique_ptr<wxDialog> dialog(createAcknowledgmentsDialog(about, wxDEFAULT_DIALOG_STYLE));
    dialog->CentreOnParent();
    dialog->ShowModal();
#endif
}

wxDialog *createAboutDialog(wxWindow *parent, long style) {
    auto *dialog = new wxDialog(parent, wxID_ANY, _("About Dewarper"), wxDefaultPosition,
                                wxDefaultSize, style);
    auto *layout = new wxBoxSizer(wxVERTICAL);
    const auto dip = [dialog](int pixels) { return dipPixels(dialog, pixels); };
#ifdef __WXMSW__
    auto *text = new wxBoxSizer(wxVERTICAL);
    const auto add_line = [&](const wxString &line, int gap) {
        text->Add(new wxStaticText(dialog, wxID_ANY, line), 0, wxTOP, gap);
    };
    auto *identity = new wxBoxSizer(wxHORIZONTAL);
    identity->Add(new wxStaticBitmap(dialog, wxID_ANY, dewarper::gui::applicationIconDrawing(48)),
                  0, wxALIGN_TOP | wxRIGHT, dip(14));
    identity->Add(text, 1, wxEXPAND);
    add_line("Dewarper", 0);
    add_line(wxString::Format(_("Version %s"), wxString::FromUTF8(releaseVersion())), dip(4));
    add_line(wxS("© 2026 Daniel Benjamin Miller"), dip(4));
    auto *acknowledgments =
        new wxHyperlinkCtrl(dialog, wxID_ANY, _("Acknowledgments"), wxEmptyString,
                            wxDefaultPosition, wxDefaultSize, wxHL_ALIGN_LEFT);
    acknowledgments->SetToolTip(_("The notices of the open-source libraries Dewarper includes"));
    acknowledgments->Bind(wxEVT_HYPERLINK,
                          [dialog](wxHyperlinkEvent &) { showAcknowledgments(dialog); });
    text->Add(acknowledgments, 0, wxTOP, dip(14));
    text->SetMinSize(wxSize(dip(300), -1));
    layout->Add(identity, 0, wxEXPAND | wxLEFT | wxRIGHT | wxTOP, dip(18));
    layout->Add(dialog->CreateButtonSizer(wxOK), 0, wxEXPAND | wxALL, dip(11));
#elif defined(__WXOSX__)
    dialog->SetTitle(wxEmptyString);
    layout->AddSpacer(dip(8));
    layout->Add(new wxStaticBitmap(dialog, wxID_ANY, dewarper::gui::applicationIconBitmap(64)), 0,
                wxALIGN_CENTER);
    const auto add_line = [&](const wxString &text, int points, bool bold) {
        auto *label = new wxStaticText(dialog, wxID_ANY, text, wxDefaultPosition, wxDefaultSize,
                                       wxALIGN_CENTER_HORIZONTAL);
        wxFont font = label->GetFont();
        font.SetPointSize(points);
        if (bold)
            font.MakeBold();
        label->SetFont(font);
        layout->Add(label, 0, wxALIGN_CENTER | wxTOP, dip(8));
    };
    add_line("Dewarper", 14, true);
    add_line(wxString::Format(_("Version %s"), wxString::FromUTF8(releaseVersion())), 10, false);
    add_line(wxS("© 2026 Daniel Benjamin Miller"), 10, false);
    auto *acknowledgments = new wxButton(dialog, wxID_ANY, _("Acknowledgments"));
    acknowledgments->SetWindowVariant(wxWINDOW_VARIANT_SMALL);
    acknowledgments->SetToolTip(_("The notices of the open-source libraries Dewarper includes"));
    acknowledgments->Bind(wxEVT_BUTTON,
                          [dialog](wxCommandEvent &) { showAcknowledgments(dialog); });
    layout->Add(acknowledgments, 0, wxALIGN_CENTER | wxTOP, dip(12));
    layout->AddSpacer(dip(20));
    layout->SetMinSize(wxSize(dip(284), -1));
#else
#ifdef __WXGTK__
    const wxBitmapBundle icon = dewarper::gui::applicationIconDrawing(64);
#else
    const wxBitmap icon;
#endif
    if (icon.IsOk())
        layout->Add(new wxStaticBitmap(dialog, wxID_ANY, icon), 0,
                    wxLEFT | wxRIGHT | wxTOP | wxALIGN_CENTER, dip(18));
    auto *title = new wxStaticText(dialog, wxID_ANY, "Dewarper");
    title->SetFont(title->GetFont().Bold().Larger().Larger());
    layout->Add(title, 0, wxLEFT | wxRIGHT | wxTOP | wxALIGN_CENTER, dip(18));
    layout->Add(new wxStaticText(dialog, wxID_ANY, wxString::FromUTF8(releaseVersion())), 0,
                wxALL | wxALIGN_CENTER, dip(10));
    layout->Add(new wxStaticText(dialog, wxID_ANY, wxS("© 2026 Daniel Benjamin Miller")), 0,
                wxLEFT | wxRIGHT | wxBOTTOM | wxALIGN_CENTER, dip(18));
    auto *acknowledgments = new wxButton(dialog, wxID_ANY, buttonLabel(_("&Acknowledgments")));
    acknowledgments->Bind(wxEVT_BUTTON,
                          [dialog](wxCommandEvent &) { showAcknowledgments(dialog); });
    layout->Add(acknowledgments, 0, wxLEFT | wxRIGHT | wxALIGN_CENTER, dip(18));
    layout->Add(dialog->CreateButtonSizer(wxOK), 0, wxEXPAND | wxALL, dip(18));
    plainDialogButtons(dialog);
#endif
    dialog->SetSizerAndFit(layout);
    dewarper::gui::disableNativeTabbing(dialog);
#ifdef __WXOSX__
    dewarper::gui::useSeamlessTitleBar(dialog);
#endif
    bindWindowCloseShortcut(dialog);
    return dialog;
}
} // namespace

void showAbout(wxWindow *parent) {
#ifdef __WXOSX__
    (void)parent;
    application().showAboutWindow();
#else
    std::unique_ptr<wxDialog> dialog(createAboutDialog(parent, wxDEFAULT_DIALOG_STYLE));
    if (parent && parent->IsShown())
        dialog->CentreOnParent();
    else
        dialog->Centre();
    dialog->ShowModal();
#endif
}

#ifdef __WXOSX__
namespace {
void showModelessWindow(wxWeakRef<wxDialog> &window, wxDialog *(*create)(wxWindow *, long)) {
    if (!window) {
        window = create(nullptr, wxDEFAULT_DIALOG_STYLE | wxDIALOG_NO_PARENT);
        window->Bind(wxEVT_CLOSE_WINDOW,
                     [dialog = window.get()](wxCloseEvent &) { dialog->Hide(); });
        window->Centre();
    }
    window->Show();
    window->Raise();
}
} // namespace

void DewarperApp::showAboutWindow() { showModelessWindow(about_, createAboutDialog); }

void DewarperApp::showAcknowledgmentsWindow() {
    showModelessWindow(acknowledgments_, createAcknowledgmentsDialog);
}
#endif
} // namespace dewarper::app
