#include "number_field.hpp"

#ifndef __WXOSX__
#include <wx/numformatter.h>
#include <wx/valnum.h>
#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 1, 0)
#include <gtk/gtk.h>
#endif

#ifdef __WXMSW__
#include <wx/msw/wrapwin.h>
#else
#include <langinfo.h>
#include <locale.h>
#endif

#include <cmath>
#include <limits>

namespace dewarper::gui {
namespace {
wxChar regionDecimalSeparator() {
#ifdef __WXMSW__
    wchar_t text[8] = {};
    return GetLocaleInfoEx(LOCALE_NAME_USER_DEFAULT, LOCALE_SDECIMAL, text, 8) > 1
               ? static_cast<wxChar>(text[0])
               : wxChar('.');
#else
    const locale_t locale = newlocale(LC_NUMERIC_MASK, "", static_cast<locale_t>(0));
    if (!locale)
        return wxChar('.');
    const wxString text = wxString::FromUTF8(nl_langinfo_l(RADIXCHAR, locale));
    freelocale(locale);
    return text.empty() ? wxChar('.') : static_cast<wxChar>(text[0].GetValue());
#endif
}

template <typename Validator> class DraftNumberValidator : public Validator {
  public:
    using Validator::Validator;
    wxObject *Clone() const override { return new DraftNumberValidator(*this); }

  private:
    wxString NormalizeString(const wxString &value) const override { return value; }
};

class DecimalDraftValidator final : public DraftNumberValidator<wxFloatingPointValidator<double>> {
  public:
    explicit DecimalDraftValidator(wxChar separator)
        : DraftNumberValidator(nullptr, wxNUM_VAL_NO_TRAILING_ZEROES), separator_(separator) {}
    wxObject *Clone() const override { return new DecimalDraftValidator(*this); }

  private:
    bool IsCharOk(const wxString &value, int, wxChar character) const override {
        if (character >= '0' && character <= '9')
            return true;
        return character == separator_ && value.Find(character) == wxNOT_FOUND;
    }
    wxChar separator_;
};

wxString portableCanonicalValue(const wxString &display, wxChar separator) {
    wxString value = display.Strip(wxString::both);
    if (value.empty())
        return {};

    if (separator != '.') {
        if (value.Find('.') != wxNOT_FOUND)
            return "-";
        value.Replace(wxString(separator), ".");
    }

    double number = 0.;
    if (!value.ToCDouble(&number) || !std::isfinite(number))
        return "-";
    return value;
}

wxString portableDisplayValue(const wxString &canonical, wxChar separator) {
    wxString value = canonical.Strip(wxString::both);
    if (value.empty())
        return {};
    double number = 0.;
    if (!value.ToCDouble(&number) || !std::isfinite(number))
        return "-";

    if (separator != '.')
        value.Replace(".", wxString(separator));
    return value;
}
} // namespace

NumberField::NumberField(wxWindow *parent, const wxString &canonical, bool decimal, long style)
    : NumberField(parent, canonical, decimal ? Kind::Decimal : Kind::UnsignedInteger, style) {}

NumberField::NumberField(wxWindow *parent, const wxString &canonical, Kind kind, long style)
    : wxTextCtrl(parent, wxID_ANY, wxEmptyString, wxDefaultPosition, wxDefaultSize, style),
      separator_(regionDecimalSeparator()) {
    if (kind == Kind::Decimal) {
        DecimalDraftValidator validator(separator_);
        validator.SetMin(0.);
        validator.SetPrecision(std::numeric_limits<double>::max_digits10);
        SetValidator(validator);
    } else if (kind == Kind::SignedInteger) {
        SetValidator(DraftNumberValidator<wxIntegerValidator<int>>());
    } else {
        SetValidator(DraftNumberValidator<wxIntegerValidator<unsigned>>());
#ifdef __WXMSW__
        const auto handle = reinterpret_cast<HWND>(GetHandle());
        const auto native_style = GetWindowLongPtr(handle, GWL_STYLE);
        SetWindowLongPtr(handle, GWL_STYLE, native_style | ES_NUMBER);
#endif
    }
    changeCanonicalValue(canonical);
}

wxString NumberField::canonicalValue() const {
    return portableCanonicalValue(GetValue(), separator_);
}

void NumberField::changeCanonicalValue(const wxString &value) {
    ChangeValue(portableDisplayValue(value, separator_));
}

void NumberField::setCanonicalValue(const wxString &value) {
    SetValue(portableDisplayValue(value, separator_));
}

#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 1, 0)
bool NumberField::SetHint(const wxString &hint) {
#if GTK_CHECK_VERSION(3, 2, 0)
    gtk_entry_set_placeholder_text(GTK_ENTRY(GetHandle()), hint.utf8_str());
    return true;
#else
    return wxTextCtrl::SetHint(hint);
#endif
}

wxString NumberField::GetHint() const {
#if GTK_CHECK_VERSION(3, 2, 0)
    const auto *hint = gtk_entry_get_placeholder_text(GTK_ENTRY(GetHandle()));
    return hint ? wxString::FromUTF8(hint) : wxString();
#else
    return wxTextCtrl::GetHint();
#endif
}
#endif
} // namespace dewarper::gui
#endif
