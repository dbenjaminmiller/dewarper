#pragma once

#include "macos_window.hpp"
#include <wx/window.h>
#if defined(__WXGTK__)
#include <gtk/gtk.h>
#endif
#if wxUSE_ACCESSIBILITY
#include <wx/access.h>
#endif

namespace dewarper::gui {
#if wxUSE_ACCESSIBILITY
class NamedAccessible final : public wxAccessible {
  public:
    NamedAccessible(wxWindow *window, const wxString &name) : wxAccessible(window), name_(name) {}
    wxAccStatus GetName(int child, wxString *name) override {
        if (child != wxACC_SELF)
            return wxACC_NOT_IMPLEMENTED;
        *name = name_;
        return wxACC_OK;
    }
    wxAccStatus GetValue(int child, wxString *value) override {
        if (child != wxACC_SELF || value_.empty())
            return wxACC_NOT_IMPLEMENTED;
        *value = value_;
        return wxACC_OK;
    }
    void setValue(const wxString &value) { value_ = value; }

  private:
    wxString name_, value_;
};
#endif

inline void setAccessibleName(wxWindow *window, const wxString &name) {
#ifdef __WXOSX__
    setAccessibilityLabel(window, name);
#elif defined(__WXGTK__)
    atk_object_set_name(gtk_widget_get_accessible(GTK_WIDGET(window->GetHandle())),
                        name.utf8_str());
#elif wxUSE_ACCESSIBILITY
    window->SetAccessible(new NamedAccessible(window, name));
#else
    (void)window;
    (void)name;
#endif
}

inline void setAccessibleValue(wxWindow *window, const wxString &value) {
#ifdef __WXOSX__
    setAccessibilityValueDescription(window, value);
#elif defined(__WXGTK__)
    atk_object_set_description(gtk_widget_get_accessible(GTK_WIDGET(window->GetHandle())),
                               value.utf8_str());
#elif wxUSE_ACCESSIBILITY
    if (auto *named = dynamic_cast<NamedAccessible *>(window->GetAccessible()))
        named->setValue(value);
#else
    (void)window;
    (void)value;
#endif
}
} // namespace dewarper::gui
