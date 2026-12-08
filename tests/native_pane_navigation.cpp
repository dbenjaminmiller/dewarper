#include "../src/gui/pane_navigation.hpp"
#include <wx/app.h>
#include <wx/frame.h>
#include <wx/notebook.h>
#include <wx/panel.h>
#include <wx/sizer.h>
#include <wx/textctrl.h>
#ifdef __WXGTK__
#include "native_key_input.hpp"
#endif
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
#ifdef __WXMSW__
class FocusCuePanel final : public wxPanel {
  public:
    using wxPanel::wxPanel;
    bool revealed = false;
    WXLRESULT MSWWindowProc(WXUINT message, WXWPARAM word, WXLPARAM data) override {
        if (message == WM_CHANGEUISTATE && LOWORD(word) == UIS_CLEAR &&
            HIWORD(word) == UISF_HIDEFOCUS)
            revealed = true;
        return wxPanel::MSWWindowProc(message, word, data);
    }
};
#endif

wxKeyEvent paneKey(bool reverse = false) {
    wxKeyEvent event(wxEVT_CHAR_HOOK);
#ifdef __WXMSW__
    event.m_keyCode = WXK_F6;
#else
    event.m_keyCode = WXK_TAB;
    event.SetControlDown(true);
#endif
    event.SetShiftDown(reverse);
    return event;
}
void settle() {
    for (int i = 0; i != 10; ++i) {
        wxYieldIfNeeded();
        wxMilliSleep(5);
    }
}
class PaneTestApp final : public wxApp {
  public:
    bool OnInit() override { return true; }
};
} // namespace
wxIMPLEMENT_APP_NO_MAIN(PaneTestApp);

int main(int argc, char **argv) {
    if (!wxEntryStart(argc, argv) || !wxTheApp->CallOnInit())
        return 1;
    int status = 0;
    try {
        auto frame = std::make_unique<wxFrame>(nullptr, wxID_ANY, "Pane navigation check",
                                               wxDefaultPosition, wxSize(520, 240));
        auto *images = new wxTextCtrl(frame.get(), wxID_ANY, "Images");
        auto *canvas = new wxTextCtrl(frame.get(), wxID_ANY, "Preview");
        auto *parameters = new wxPanel(frame.get());
        auto *notebook = new wxNotebook(parameters, wxID_ANY);
        auto *import_page = new wxPanel(notebook);
        auto *export_page = new wxPanel(notebook);
        notebook->AddPage(import_page, "Import");
        notebook->AddPage(export_page, "Export");
        auto *field = new wxTextCtrl(import_page, wxID_ANY, "12345");
        auto *form = new wxBoxSizer(wxVERTICAL);
        form->Add(field, 1, wxEXPAND);
        import_page->SetSizer(form);
        auto *tabs = new wxBoxSizer(wxVERTICAL);
        tabs->Add(notebook, 1, wxEXPAND);
        parameters->SetSizer(tabs);
        auto *layout = new wxBoxSizer(wxHORIZONTAL);
        for (auto *pane : {static_cast<wxWindow *>(images), static_cast<wxWindow *>(canvas),
                           static_cast<wxWindow *>(parameters)})
            layout->Add(pane, 1, wxEXPAND);
        frame->SetSizer(layout);
        frame->Layout();
        dewarper::gui::PaneNavigation navigation;
        const dewarper::gui::PaneNavigation::Panes panes{images, canvas, parameters};
        const auto target = [&](wxWindow *focused, wxKeyEvent key) {
            return navigation.destination(key, focused, frame.get(), panes, notebook);
        };
        require(target(images, paneKey()) == canvas, "forward navigation did not reach preview");
        require(target(canvas, paneKey(true)) == images, "reverse navigation did not reach images");
        require(target(canvas, paneKey()) == notebook, "preview escape did not reach parameters");
#ifdef __WXMSW__
        auto *focus_cue = new FocusCuePanel(frame.get());
        const auto cue_handle = static_cast<HWND>(focus_cue->GetHandle());
        BOOL always_show_cues = FALSE;
        require(::SystemParametersInfoW(SPI_GETKEYBOARDCUES, 0, &always_show_cues, 0),
                "could not read the native keyboard-cue preference");
        ::SendMessageW(cue_handle, WM_CHANGEUISTATE, MAKEWPARAM(UIS_SET, UISF_HIDEFOCUS), 0);
        if (!always_show_cues)
            require((::SendMessageW(cue_handle, WM_QUERYUISTATE, 0, 0) & UISF_HIDEFOCUS) != 0,
                    "hidden Windows fixture did not enter native hidden-focus state");
        focus_cue->revealed = false;
        dewarper::gui::revealKeyboardFocus(focus_cue);
        require(focus_cue->revealed &&
                    (::SendMessageW(cue_handle, WM_QUERYUISTATE, 0, 0) & UISF_HIDEFOCUS) == 0,
                "keyboard pane navigation did not request and reveal native focus cues");
        if (always_show_cues)
            std::cout << "Native always-show keyboard cues preserved; clear request verified\n";
        require(target(field, paneKey()) == images, "F6 did not leave parameter field");
        require(target(canvas, paneKey()) == field, "F6 did not restore the last parameter field");
        field->SetSelection(1, 3);
        require(target(field, paneKey(true)) == canvas, "Shift+F6 did not return to preview");
        long from = 0, to = 0;
        field->GetSelection(&from, &to);
        require(from == 1 && to == 3, "pane routing changed a number field selection");
        field->Disable();
        require(target(canvas, paneKey()) == notebook,
                "disabled remembered field remained eligible");
        field->Enable();
        require(target(images, paneKey(true)) == field,
                "reverse pane wrap lost the remembered field");
#else
        require(!target(field, paneKey()) && !target(notebook, paneKey(true)),
                "GTK inspector Ctrl+Tab was intercepted instead of left to wx");
#endif
        wxKeyEvent plain(wxEVT_CHAR_HOOK);
        plain.m_keyCode = WXK_TAB;
        require(!target(canvas, plain), "plain Tab no longer reaches control-point navigation");
        plain.m_keyCode = WXK_PAGEDOWN;
        require(!target(field, plain), "pane routing stole the user's page navigation key");
        auto wrong = paneKey();
        wrong.SetAltDown(true);
        require(!target(canvas, wrong), "unrelated shortcut was intercepted");
        wxFrame other(nullptr, wxID_ANY, "Other window");
        require(!target(&other, paneKey()), "pane routing crossed a top-level window boundary");
#ifdef __WXGTK__
        frame->Bind(wxEVT_CHAR_HOOK, [&](wxKeyEvent &event) {
            if (!navigation.handle(event, frame.get(), panes, notebook))
                event.Skip();
        });
        frame->Show();
        frame->Raise();
        images->SetFocus();
        settle();
        require(wxWindow::FindFocus() == images, "private X11 test could not focus images");
        dewarper::test::NativeKeyInput input;
        input.Char(WXK_TAB, wxMOD_CONTROL);
        settle();
        require(wxWindow::FindFocus() == canvas, "native Ctrl+Tab did not reach preview");
        input.Char(WXK_TAB, wxMOD_CONTROL | wxMOD_SHIFT);
        settle();
        require(wxWindow::FindFocus() == images, "native Ctrl+Shift+Tab did not return to images");
        canvas->SetFocus();
        settle();
        input.Char(WXK_TAB, wxMOD_CONTROL);
        settle();
        auto *focused = wxWindow::FindFocus();
        require(focused == notebook || notebook->IsDescendant(focused),
                "native Ctrl+Tab did not escape preview to inspector");
        std::cout << "GTK native key routing and focus passed in private display\n";
#else
        std::cout
            << "Windows hidden routing/control-state checks passed; OS key input not exercised\n";
#endif
        frame.reset();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    wxTheApp->OnExit();
    wxEntryCleanup();
    return status;
}
