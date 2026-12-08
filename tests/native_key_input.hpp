#pragma once

#include <wx/uiaction.h>

#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 1, 0)
#include <wx/dynlib.h>
#include <array>
#include <string>
#include <vector>
#include <utility>
#endif

namespace dewarper::test {
#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 1, 0)
class NativeKeyInput {
  public:
    bool Char(int key, int modifiers = wxMOD_NONE) {
        if (!open_ || !close_ || !symbol_ || !code_ || !send_ || !sync_)
            return false;
        void *display = open_(nullptr);
        if (!display)
            return false;
        const auto keycode = [this, display](const char *name) {
            return static_cast<unsigned int>(code_(display, symbol_(name)));
        };
        const auto name = keyName(key);
        const auto key_code = keycode(name.c_str());
        std::vector<unsigned int> held;
        for (const auto &[flag, modifier] : std::array<std::pair<int, const char *>, 3>{
                 {{wxMOD_CONTROL, "Control_L"}, {wxMOD_ALT, "Alt_L"}, {wxMOD_SHIFT, "Shift_L"}}})
            if (modifiers & flag)
                held.push_back(keycode(modifier));
        bool okay = key_code != 0;
        for (const auto code : held)
            okay = okay && code != 0;
        if (okay) {
            for (const auto code : held)
                okay = send_(display, code, 1, 0) && okay;
            okay = send_(display, key_code, 1, 0) && okay;
            okay = send_(display, key_code, 0, 0) && okay;
            for (auto code = held.rbegin(); code != held.rend(); ++code)
                okay = send_(display, *code, 0, 0) && okay;
            sync_(display, 0);
        }
        close_(display);
        return okay;
    }

  private:
    static std::string keyName(int key) {
        switch (key) {
        case WXK_RETURN:
            return "Return";
        case WXK_ESCAPE:
            return "Escape";
        case WXK_TAB:
            return "Tab";
        case WXK_BACK:
            return "BackSpace";
        case WXK_DELETE:
            return "Delete";
        case WXK_MENU:
            return "Menu";
        case WXK_F10:
            return "F10";
        default:
            return key > 0 && key < 128 ? std::string(1, static_cast<char>(key)) : "";
        }
    }
    template <class Function> static Function load(wxDynamicLibrary &library, const char *name) {
        if (!library.IsLoaded())
            return nullptr;
        bool found = false;
        return reinterpret_cast<Function>(library.GetSymbol(wxString::FromAscii(name), &found));
    }
    wxDynamicLibrary x11_{"libX11.so.6", wxDL_NOW | wxDL_VERBATIM | wxDL_QUIET};
    wxDynamicLibrary xtst_{"libXtst.so.6", wxDL_NOW | wxDL_VERBATIM | wxDL_QUIET};
    void *(*open_)(const char *) = load<decltype(open_)>(x11_, "XOpenDisplay");
    int (*close_)(void *) = load<decltype(close_)>(x11_, "XCloseDisplay");
    unsigned long (*symbol_)(const char *) = load<decltype(symbol_)>(x11_, "XStringToKeysym");
    unsigned char (*code_)(void *, unsigned long) = load<decltype(code_)>(x11_, "XKeysymToKeycode");
    int (*send_)(void *, unsigned int, int,
                 unsigned long) = load<decltype(send_)>(xtst_, "XTestFakeKeyEvent");
    int (*sync_)(void *, int) = load<decltype(sync_)>(x11_, "XSync");
};
#else
using NativeKeyInput = wxUIActionSimulator;
#endif
} // namespace dewarper::test
