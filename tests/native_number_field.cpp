#include "../src/gui/concurrent_images.hpp"
#include "../src/gui/default_settings.hpp"
#include "../src/gui/number_field.hpp"

#include <wx/app.h>
#include <wx/choice.h>
#include <wx/clipbrd.h>
#include <wx/dataobj.h>
#include <wx/dialog.h>
#include <wx/fileconf.h>
#include <wx/frame.h>
#include <wx/intl.h>
#include <wx/log.h>
#include <wx/mstream.h>
#include <wx/numformatter.h>
#include <wx/sizer.h>
#include <wx/spinctrl.h>
#include <wx/validate.h>
#ifdef __WXMSW__
#include <wx/msw/wrapwin.h>
#include <commctrl.h>
#elif defined(__WXGTK__)
#include "native_key_input.hpp"
#include <gtk/gtk.h>
#endif

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>

using dewarper::gui::NumberField;

namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}

void settle() { wxYieldIfNeeded(); }

bool acceptsCharacter(NumberField &field, wxChar character) {
    wxKeyEvent event(wxEVT_CHAR);
    event.SetEventObject(&field);
    event.m_keyCode = character;
    event.m_uniChar = character;
    field.GetValidator()->ProcessEvent(event);
    return event.GetSkipped();
}

void focusAway(NumberField &field, NumberField &other) {
    field.SetFocus();
    settle();
    other.SetFocus();
    settle();
}

void paste(NumberField &field, const wxString &text) {
    require(wxTheClipboard->Open(), "could not open the clipboard");
    const bool copied = wxTheClipboard->SetData(new wxTextDataObject(text));
    wxTheClipboard->Close();
    require(copied, "could not set the clipboard fixture");
    field.SetFocus();
    field.SetSelection(-1, -1);
    field.Paste();
    settle();
}

void checkFields(NumberField &integer, NumberField &decimal) {
    integer.changeCanonicalValue("1234");
    integer.SetSelection(1, 3);
    require(acceptsCharacter(integer, '9'), "integer replacement digit was rejected");
    require(!acceptsCharacter(integer, 'a'), "integer validator accepted a letter");
    require(!acceptsCharacter(integer, decimal.decimalSeparator()),
            "integer validator accepted a decimal separator");
    integer.WriteText("9");
    require(integer.canonicalValue() == "194", "selected integer replacement changed value");
#ifdef __WXMSW__
    require(
        (GetWindowLongPtr(reinterpret_cast<HWND>(integer.GetHandle()), GWL_STYLE) & ES_NUMBER) != 0,
        "integer field lacks the native Windows number style");
    require(
        (GetWindowLongPtr(reinterpret_cast<HWND>(decimal.GetHandle()), GWL_STYLE) & ES_NUMBER) == 0,
        "decimal field inherited a digit-only Windows style");
#endif

    NumberField coordinate(integer.GetParent(), "-20", NumberField::Kind::SignedInteger);
    require(coordinate.canonicalValue() == "-20", "signed integer lost its negative origin");
    coordinate.changeCanonicalValue("");
    require(acceptsCharacter(coordinate, '-'), "signed coordinate rejected a minus sign");
#ifdef __WXMSW__
    require((GetWindowLongPtr(reinterpret_cast<HWND>(coordinate.GetHandle()), GWL_STYLE) &
             ES_NUMBER) == 0,
            "signed coordinate inherited the unsigned Windows number style");
#endif
    coordinate.changeCanonicalValue("-2147483648");
    require(coordinate.canonicalValue() == "-2147483648", "signed coordinate lost integer range");

    decimal.changeCanonicalValue("1.25");
    decimal.SetSelection(1, 2);
    const auto separator = decimal.decimalSeparator();
    require(acceptsCharacter(decimal, separator), "selected decimal separator cannot be replaced");
    decimal.SetSelection(4, 4);
    require(!acceptsCharacter(decimal, separator), "second decimal separator was accepted");
    require(!acceptsCharacter(decimal, 'x'), "decimal validator accepted a letter");

    integer.ChangeValue("");
    integer.MarkDirty();
    focusAway(integer, decimal);
    require(integer.GetValue().empty() && integer.canonicalValue().empty(),
            "blank optional width became zero after focus loss");
    decimal.ChangeValue("");
    decimal.MarkDirty();
    focusAway(decimal, integer);
    require(decimal.GetValue().empty() && decimal.canonicalValue().empty(),
            "blank required ratio became an applied number after focus loss");

    integer.changeCanonicalValue("0");
    focusAway(integer, decimal);
    require(integer.GetValue() == "0" && integer.canonicalValue() == "0",
            "zero margin was converted to blank");
    integer.ChangeValue("99999999999999999999");
    integer.MarkDirty();
    focusAway(integer, decimal);
    require(integer.GetValue() == "99999999999999999999",
            "out-of-range integer draft was silently clamped");

    const wxString precise = "0.00000000000000017";
    decimal.changeCanonicalValue(precise);
    focusAway(decimal, integer);
    require(decimal.canonicalValue() == precise, "small precise ratio was rounded or lost");
    decimal.setCanonicalValue("1.2345678901234567");
    settle();
    require(decimal.canonicalValue() == "1.2345678901234567",
            "canonical ratio lost significant digits");

    const wxString invalid = wxString("1") + separator + "2" + separator + "3";
    paste(decimal, invalid);
    require(decimal.GetValue() == invalid && decimal.canonicalValue() == "-",
            "invalid pasted decimal became a valid canonical value");
    focusAway(decimal, integer);
    require(decimal.GetValue() == invalid && decimal.canonicalValue() == "-",
            "invalid pasted draft became a numeric minimum on focus loss");
    double applied = 1.5, candidate = 0.;
    if (decimal.canonicalValue().ToCDouble(&candidate) && std::isfinite(candidate) && candidate > 0)
        applied = candidate;
    require(applied == 1.5, "invalid paste crossed the model's numeric boundary");

    paste(integer, "abc");
    require(integer.GetValue().empty() || integer.canonicalValue() == "-",
            "pasted letters became a valid integer");
    for (const auto &text : {"nan", "inf", "1e999"}) {
        decimal.ChangeValue(text);
        require(decimal.canonicalValue() == "-", "non-finite input crossed the canonical boundary");
        decimal.changeCanonicalValue(text);
        require(decimal.GetValue() == "-", "non-finite restored draft became a displayed value");
    }

    decimal.changeCanonicalValue("1.50");
    require(decimal.canonicalValue() == "1.50", "valid trailing zero spelling was lost");
    decimal.changeCanonicalValue(dewarper::gui::canonicalNumber(0.7));
    require(decimal.GetValue() == wxString("0") + separator + "7",
            "a stored ratio was shown with more digits than it needs");
    std::cout << "Numeric field editing, focus, paste, finite and precision checks passed\n";
}

void checkCommaLocale(wxWindow *parent) {
    wxString previous;
    const bool had_previous = wxGetEnv("LC_ALL", &previous);
    wxSetEnv("LC_ALL", "fr_FR.UTF-8");
    auto *field = new NumberField(parent, "1.25", true);
    if (had_previous)
        wxSetEnv("LC_ALL", previous);
    else
        wxUnsetEnv("LC_ALL");
    require(std::strtod("1.5", nullptr) == 1.5, "the C library's locale changed");
    if (field->decimalSeparator() != ',') {
        delete field;
        std::cout << "SKIP: a French comma Region is not available on this test host\n";
        return;
    }
    require(field->GetValue() == "1,25" && field->canonicalValue() == "1.25",
            "localized display and canonical value disagree");
    field->ChangeValue("0,00000000000000017");
    require(field->canonicalValue() == "0.00000000000000017",
            "comma decimal precision changed at the canonical boundary");
    field->ChangeValue("1.25");
    require(field->canonicalValue() == "-", "foreign grouping punctuation became a decimal");
    field->ChangeValue("1,2,3");
    require(field->canonicalValue() == "-", "multiple comma separators became a number");
    delete field;
    std::cout << "Numeric field comma-locale checks passed\n";
}

void checkJobsStepper(wxSpinCtrl &jobs) {
    const int maximum = static_cast<int>(dewarper::gui::kMaximumSimultaneousImages);
    require(jobs.HasFlag(wxSP_ARROW_KEYS) && !jobs.HasFlag(wxSP_WRAP) && jobs.GetMin() == 1 &&
                jobs.GetMax() == maximum,
            "jobs stepper lost arrow keys, bounds, or nonwrapping behavior");
    auto changes = std::make_shared<int>(0);
    jobs.Bind(wxEVT_SPINCTRL, [changes](wxSpinEvent &event) {
        ++*changes;
        event.Skip();
    });
    const auto key = [&](bool up) {
        jobs.SetFocus();
        settle();
#ifdef __WXMSW__
        const auto spinner = reinterpret_cast<HWND>(jobs.GetHandle());
        const auto buddy = reinterpret_cast<HWND>(SendMessage(spinner, UDM_GETBUDDY, 0, 0));
        require(buddy != nullptr, "native Windows jobs stepper has no edit buddy");
        require((GetWindowLongPtr(spinner, GWL_STYLE) & UDS_ARROWKEYS) != 0,
                "native Windows jobs stepper lacks arrow-key handling");
        SendMessage(buddy, WM_KEYDOWN, up ? VK_UP : VK_DOWN, 1);
        SendMessage(buddy, WM_KEYUP, up ? VK_UP : VK_DOWN, 0xc0000001);
#elif defined(__WXGTK__)
        auto *widget = static_cast<GtkWidget *>(jobs.GetHandle());
        require(GTK_IS_SPIN_BUTTON(widget), "jobs control is not a native GtkSpinButton");
        require(gtk_bindings_activate(G_OBJECT(widget), up ? GDK_KEY_Up : GDK_KEY_Down,
                                      static_cast<GdkModifierType>(0)),
                "native GTK jobs stepper has no Up/Down key binding");
#endif
        settle();
    };
    jobs.SetValue(4);
    key(true);
    require(jobs.GetValue() == 5, "Up did not increase the jobs count by one");
    key(false);
    require(jobs.GetValue() == 4, "Down did not decrease the jobs count by one");
    require(*changes >= 2, "native jobs keyboard changes did not notify the settings owner");
    jobs.SetValue(1);
    key(false);
    require(jobs.GetValue() == 1, "Down wrapped below the minimum jobs count");
    jobs.SetValue(maximum);
    key(true);
    require(jobs.GetValue() == maximum, "Up wrapped above the maximum jobs count");
    std::cout << "Native jobs stepper Up/Down, notifications and bounds checks passed\n";
}

class TestSettingsConfig final {
  public:
    explicit TestSettingsConfig(wxConfigBase &config) {
        dewarper::gui::closeSettingsFlush();
        previous_ = wxConfigBase::Set(&config);
        dewarper::gui::settingsChanged();
    }
    ~TestSettingsConfig() {
        dewarper::gui::closeSettingsFlush();
        wxConfigBase::Set(previous_);
        dewarper::gui::settingsChanged();
    }

  private:
    wxConfigBase *previous_;
};

wxChoice *choiceWith(wxWindow &parent, const wxString &item) {
    for (auto *child : parent.GetChildren()) {
        if (auto *choice = dynamic_cast<wxChoice *>(child);
            choice && choice->FindString(item) != wxNOT_FOUND)
            return choice;
        if (auto *choice = choiceWith(*child, item))
            return choice;
    }
    return nullptr;
}

void checkDefaultsCrop(wxWindow *parent) {
    wxMemoryInputStream empty_config("\n", 1);
    wxFileConfig config(empty_config);
    const TestSettingsConfig settings(config);
    config.Write("/Defaults/Crop", 3L);
    wxDialog dialog(parent, wxID_ANY, "Defaults Crop checks");
    auto *layout = new wxBoxSizer(wxVERTICAL);
    dewarper::gui::appendDefaultSettingsControls(&dialog, layout);
    dialog.SetSizerAndFit(layout);
    auto *crop = choiceWith(dialog, _("Auto (Content Box)"));
    require(crop != nullptr, "the Defaults' Crop choice was not found");
    bool custom = false;
    for (unsigned item = 0; item < crop->GetCount(); ++item)
        custom = custom || crop->GetString(item).StartsWith(_("Custom"));
    require(crop->GetCount() == 4 && !custom,
            "the Defaults' Crop does not offer exactly None and the automatic crops");
    require(crop->GetSelection() == 0, "a stored Custom crop default did not show as None");
    crop->SetSelection(3);
    wxCommandEvent chosen(wxEVT_CHOICE, crop->GetId());
    chosen.SetEventObject(crop);
    crop->GetEventHandler()->ProcessEvent(chosen);
    require(config.ReadLong("/Defaults/Crop", -1) == 4 &&
                dewarper::gui::loadDefaultRendering().crop == "content",
            "the Defaults' last Crop item was not saved as the content box");
    std::cout << "Defaults Crop choice checks passed\n";
}

#ifdef __WXGTK__

NumberField *fieldAfterLabel(wxWindow &parent, const wxString &label) {
    wxString previous_label;
    for (auto *child : parent.GetChildren()) {
        if (auto *text = dynamic_cast<wxStaticText *>(child))
            previous_label = text->GetLabelText();
        else if (auto *field = dynamic_cast<NumberField *>(child)) {
            if (previous_label == label)
                return field;
        }
        if (auto *field = fieldAfterLabel(*child, label))
            return field;
    }
    return nullptr;
}

void nativeFocus(wxTextCtrl &field) {
    auto *widget = static_cast<GtkWidget *>(field.GetHandle());
    require(GTK_IS_ENTRY(widget), "Return fixture is not a native GTK entry");
    auto *window = gtk_widget_get_window(gtk_widget_get_toplevel(widget));
    require(window != nullptr, "Return fixture has no realized native window");
    gdk_window_focus(window, GDK_CURRENT_TIME);
    gdk_display_sync(gtk_widget_get_display(widget));
    field.SetFocus();
    for (int attempt = 0; attempt < 10; ++attempt) {
        wxMilliSleep(5);
        settle();
    }
    require(gtk_widget_has_focus(widget), "Return fixture did not receive native input focus");
}

void nativeReturn(wxTextCtrl &field) {
    nativeFocus(field);
    dewarper::test::NativeKeyInput keyboard;
    require(keyboard.Char(WXK_RETURN), "native Return key injection failed");
    for (int attempt = 0; attempt < 50; ++attempt) {
        wxMilliSleep(10);
        settle();
    }
}

void checkDefaultsEnter(wxWindow *parent) {
    wxMemoryInputStream empty_config("\n", 1);
    wxFileConfig config(empty_config);
    const TestSettingsConfig settings(config);
    config.Write("/Defaults/Crop", 1L);
    wxDialog dialog(parent, wxID_ANY, "Defaults Enter checks");
    auto *layout = new wxBoxSizer(wxVERTICAL);
    dewarper::gui::appendDefaultSettingsControls(&dialog, layout);
    auto *plain = new wxTextCtrl(&dialog, wxID_ANY, "default-button control");
    layout->Add(plain, 0, wxEXPAND | wxALL, 8);
    auto *close = new wxButton(&dialog, wxID_CLOSE, "Close");
    layout->Add(close, 0, wxALIGN_RIGHT | wxALL, 8);
    const auto close_count = std::make_shared<int>(0);
    close->Bind(wxEVT_BUTTON, [&dialog, close_count](wxCommandEvent &) {
        ++*close_count;
        dialog.Hide();
    });
    close->SetDefault();
    dialog.SetSizerAndFit(layout);
    dialog.Show();
    settle();

    nativeReturn(*plain);
    require(*close_count == 1 && !dialog.IsShown(),
            "plain Return did not exercise the default Close path");
    dialog.Show();
    settle();
    const auto stayed_open = [&] {
        require(dialog.IsShown() && *close_count == 1,
                "Return in a Defaults number field activated Close");
    };
    struct FieldCase {
        const char *label;
        const char *key;
        const char *valid;
        const char *invalid;
    };
    for (const auto &item :
         {FieldCase{"Maximum analysis dimension (px)", "AnalysisSize", "4096", "500"},
          FieldCase{"Margin (px)", "ExtraCropMargin", "-12", "1.5"},
          FieldCase{"Output scale", "Scale", "1.25", "0"},
          FieldCase{"Height ratio", "Height", "1.75", "invalid"},
          FieldCase{"Output width (px)", "Width", "1200", "7"}}) {
        auto *field = fieldAfterLabel(dialog, wxString::FromUTF8(item.label));
        require(field != nullptr, "Defaults field was not found by its visible label");
        nativeFocus(*field);
        const auto key = dewarper::gui::default_settings_detail::key(item.key);
        field->setCanonicalValue(wxString::FromUTF8(item.valid));
        const auto before_return = " stored=" + config.Read(key).ToStdString() +
                                   " raw=" + field->GetValue().ToStdString() +
                                   " canonical=" + field->canonicalValue().ToStdString();
        nativeReturn(*field);
        stayed_open();
        const auto observed = config.Read(key);
        const auto persistence_error =
            std::string("valid Defaults number was not persisted: ") + item.label +
            " key=" + key.ToStdString() + " expected=" + item.valid +
            " before Return:" + before_return + " after Return: stored=" + observed.ToStdString() +
            " raw=" + field->GetValue().ToStdString() +
            " canonical=" + field->canonicalValue().ToStdString();
        require(observed == wxString::FromUTF8(item.valid), persistence_error.c_str());
        field->SetValue(wxString::FromUTF8(item.invalid));
        require(field->GetValue() == wxString::FromUTF8(item.invalid),
                "invalid fixture did not remain an editable draft");
        nativeReturn(*field);
        stayed_open();
        require(field->canonicalValue() == wxString::FromUTF8(item.valid) &&
                    config.Read(key) == wxString::FromUTF8(item.valid),
                "Enter did not restore the saved value after an invalid Defaults "
                "draft");
        long start = -1, end = -1;
        field->GetSelection(&start, &end);
        require(start == 0 && end == static_cast<long>(field->GetValue().length()),
                "Enter did not select the committed Defaults number");
    }
    auto *width = fieldAfterLabel(dialog, "Output width (px)");
#if GTK_CHECK_VERSION(3, 2, 0)
    const auto *placeholder = gtk_entry_get_placeholder_text(GTK_ENTRY(width->GetHandle()));
    require(placeholder && wxString::FromUTF8(placeholder) == "Preserve source resolution" &&
                width->GetHint() == "Preserve source resolution",
            "optional width did not retain its native placeholder");
#endif
    const auto width_state = [&] {
        return " raw=" + width->GetValue().ToStdString() +
               " canonical=" + width->canonicalValue().ToStdString() +
               " stored=" + config.Read("/Defaults/Width").ToStdString();
    };
    nativeFocus(*width);
    const auto before_clear = width_state();
    width->SelectAll();
    dewarper::test::NativeKeyInput keyboard;
    require(keyboard.Char(WXK_BACK), "native optional-width deletion failed");
    for (int attempt = 0; attempt < 10; ++attempt) {
        wxMilliSleep(5);
        settle();
    }
    const auto after_clear = width_state();
    nativeReturn(*width);
    stayed_open();
    const auto empty_width_error =
        "Enter changed blank optional width: before clear:" + before_clear +
        " after clear:" + after_clear + " after Return:" + width_state();
    require(width->GetValue().empty() && config.ReadLong("/Defaults/Width", -1) == 0,
            empty_width_error.c_str());
    dialog.Hide();
    std::cout << "Defaults native Return, persistence, invalid restoration and "
                 "blank-width checks passed\n";
}
#endif

class NumberFieldCheckApp final : public wxApp {
  public:
    bool OnInit() override {
        delete wxLog::SetActiveTarget(new wxLogStderr);
        auto *frame = new wxFrame(nullptr, wxID_ANY, "Numeric field checks", wxDefaultPosition,
                                  wxSize(360, 200));
        auto *layout = new wxBoxSizer(wxVERTICAL);
        auto *integer = new NumberField(frame, "1234");
        auto *decimal = new NumberField(frame, "1.25", true);
        auto *jobs = new wxSpinCtrl(frame, wxID_ANY, wxEmptyString, wxDefaultPosition,
                                    wxDefaultSize, wxSP_ARROW_KEYS, 1,
                                    static_cast<int>(dewarper::gui::kMaximumSimultaneousImages), 4);
        layout->Add(integer, 0, wxEXPAND | wxALL, 8);
        layout->Add(decimal, 0, wxEXPAND | wxALL, 8);
        layout->Add(jobs, 0, wxEXPAND | wxALL, 8);
        frame->SetSizer(layout);
        frame->Show();
        CallAfter([this, frame, integer, decimal, jobs] {
            try {
                checkFields(*integer, *decimal);
                checkJobsStepper(*jobs);
                checkDefaultsCrop(frame);
#ifdef __WXGTK__
                checkDefaultsEnter(frame);
#endif
                checkCommaLocale(frame);
                status_ = 0;
            } catch (const std::exception &error) {
                std::cerr << "Numeric field check failed: " << error.what() << '\n';
            }
            frame->Destroy();
            ExitMainLoop();
        });
        return true;
    }
    int OnRun() override {
        wxApp::OnRun();
        return status_;
    }

  private:
    int status_ = 1;
};
} // namespace

wxIMPLEMENT_APP_NO_MAIN(NumberFieldCheckApp);
int main(int argc, char **argv) { return wxEntry(argc, argv); }
