#pragma once

#include <wx/textctrl.h>
#ifdef __WXOSX__
#include <wx/nativewin.h>
#endif

namespace dewarper::gui {
class NumberField final
#ifdef __WXOSX__
    : public wxNativeWindow {
#else
    : public wxTextCtrl {
#endif
  public:
    enum class Kind { UnsignedInteger, SignedInteger, Decimal };
    NumberField(wxWindow *parent, const wxString &canonical, Kind kind, long style = 0);
    NumberField(wxWindow *parent, const wxString &canonical = {}, bool decimal = false,
                long style = 0);

    wxString canonicalValue() const;
    void changeCanonicalValue(const wxString &value);
    void setCanonicalValue(const wxString &value);

#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 1, 0)
    bool SetHint(const wxString &hint) override;
    wxString GetHint() const override;
#endif

#ifndef __WXOSX__
    wxChar decimalSeparator() const { return separator_; }
#endif

#ifdef __WXOSX__
    ~NumberField() override;
    wxString GetValue() const;
    void ChangeValue(const wxString &value);
    void SetValue(const wxString &value);
    void SetHint(const wxString &hint);
    wxString GetHint() const;
    void GetSelection(long *from, long *to) const;
    void SetSelection(long from, long to);
    void SelectAll();
    void Cut();
    void Copy();
    void Paste();
    bool CanUndo() const;
    bool CanRedo() const;
    void Undo();
    void Redo();

  protected:
    wxSize DoGetBestSize() const override;
#else

  private:
    wxChar separator_;
#endif
};
} // namespace dewarper::gui
