#pragma once

#include "accessibility.hpp"
#include "macos_window.hpp"
#include "settings_cache.hpp"
#include "settings_flush.hpp"
#include "wx_compat.hpp"
#include "number_field.hpp"
#include "numeric_values.hpp"
#include "system_colours.hpp"
#include "translations.hpp"
#include "dewarper/pipeline.hpp"
#include "dewarper/project_batch.hpp"
#include <wx/checkbox.h>
#include <wx/button.h>
#include <wx/choice.h>
#include <wx/clrpicker.h>
#include <wx/config.h>
#include <wx/filepicker.h>
#include <wx/gbsizer.h>
#include <wx/msgdlg.h>
#include <wx/radiobut.h>
#include <wx/settings.h>
#include <wx/sizer.h>
#include <wx/statbox.h>
#include <wx/stattext.h>
#include <wx/textctrl.h>
#include <wx/utils.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <vector>

namespace dewarper::gui {
using ExportDestination = dewarper::ExportDestination;

inline constexpr std::array<int, 5> kCropMenuModes{0, 1, 2, 4, 3};
inline int cropMenuItem(int mode) {
    const auto found = std::find(kCropMenuModes.begin(), kCropMenuModes.end(), mode);
    return found == kCropMenuModes.end() ? 0 : static_cast<int>(found - kCropMenuModes.begin());
}
inline int cropMenuMode(int item) {
    return item >= 0 && item < static_cast<int>(kCropMenuModes.size()) ? kCropMenuModes[item] : 0;
}

namespace default_settings_detail {
constexpr long minimum_analysis_size = 512;
constexpr long minimum_output_width = 8;
constexpr long largest_whole_number = std::numeric_limits<int>::max();
constexpr long smallest_whole_number = std::numeric_limits<int>::min();

inline wxString key(const char *name) { return "/Defaults/" + wxString::FromUTF8(name); }

template <typename Value> inline void persist(const char *name, const Value &value) {
    wxConfigBase::Get()->Write(key(name), value);
    scheduleSettingsFlush();
    settingsChanged();
}

inline void persist(const char *name, double value) { persist(name, canonicalNumber(value)); }

inline long choice(const char *name, long maximum) {
    const auto value = wxConfigBase::Get()->ReadLong(key(name), 0);
    return value >= 0 && value <= maximum ? value : 0;
}

inline int cropChoice() {
    const auto mode = savedCropMode(static_cast<int>(choice("Crop", 5)));
    return mode == 3 ? 0 : mode;
}

inline std::optional<bool> automaticBoolean(const char *name) {
    const auto value = choice(name, 2);
    return value == 0 ? std::nullopt : std::optional<bool>(value == 1);
}

inline bool validRatio(double value) { return std::isfinite(value) && value > 0; }

inline std::optional<int> whole(const wxString &text) {
    return wholeNumber(std::string(text.ToUTF8()));
}

inline std::optional<long> wholeAtLeast(const wxString &text, long minimum) {
    const auto value = whole(text);
    return value && *value >= minimum ? std::optional<long>(*value) : std::nullopt;
}

inline void refuseUnsaved(NumberField *field, const wxString &saved) {
    const auto text = field->canonicalValue().Strip(wxString::both);
    const auto entered_whole = whole(text);
    double entered = 0, stored = 0;
    const bool was_saved =
        text == saved || (entered_whole && entered_whole == whole(saved)) ||
        (text.ToCDouble(&entered) && saved.ToCDouble(&stored) && entered == stored);
    if (!was_saved)
        wxBell();
    field->changeCanonicalValue(saved);
}

inline void bindNumberCommit(NumberField *field, std::function<wxString()> saved_value) {
    const auto commit = [field, saved_value] { refuseUnsaved(field, saved_value()); };
    field->Bind(wxEVT_KILL_FOCUS, [commit](wxFocusEvent &event) {
        commit();
        event.Skip();
    });
    field->Bind(wxEVT_TEXT_ENTER, [field, commit](wxCommandEvent &) {
        commit();
        field->SelectAll();
    });
}

inline double positiveRatio(const char *name) {
    const auto value = wxConfigBase::Get()->ReadDouble(key(name), 1.);
    return validRatio(value) ? value : 1.;
}
} // namespace default_settings_detail

inline void resetDefaultSettings() {
    wxConfigBase::Get()->DeleteGroup("/Defaults");
    settingsChanged();
    scheduleSettingsFlush();
}

inline bool confirmResetDefaults(wxWindow *owner) {
    const auto message = _("Are you sure you want to reset all defaults?");
#ifdef __WXOSX__
    return confirmDestructive(owner, message, _(L"You can’t undo this action."), _("Reset"));
#else
#ifdef __WXMSW__
    const long icon = wxICON_WARNING;
#else
    const long icon = wxICON_QUESTION;
#endif
    wxMessageDialog dialog(owner, message, "Dewarper", wxOK | wxCANCEL | wxCANCEL_DEFAULT | icon);
    dialog.SetExtendedMessage(_("You can't undo this action."));
    dialog.SetOKCancelLabels(_("&Reset"), _("Cancel"));
    return dialog.ShowModal() == wxID_OK;
#endif
}

inline void upgradeOrientationDefault() {
    namespace settings = default_settings_detail;
    auto *config = wxConfigBase::Get();
    bool detect = true;
    if (!config->Read(settings::key("DetectOrientation"), &detect))
        return;
    if (!detect && !config->HasEntry(settings::key("Orientation")))
        config->Write(settings::key("Orientation"), 1L);
    config->DeleteEntry(settings::key("DetectOrientation"));
    settingsChanged();
}

inline void upgradeContentDefault() {
    namespace settings = default_settings_detail;
    auto *config = wxConfigBase::Get();
    if (config->ReadLong(settings::key("Music"), 0) != kUncorrectedContent)
        return;
    if (!config->HasEntry(settings::key("Correction")))
        config->Write(settings::key("Correction"), static_cast<long>(Correction::None));
    config->Write(settings::key("Music"), 0L);
    settingsChanged();
}

inline AnalysisOptions loadDefaultAnalysis() {
    return cachedSetting([] {
        namespace settings = default_settings_detail;
        AnalysisOptions options;
        const auto pages = settings::choice("PageCount", 2);
        if (pages)
            options.page_count = static_cast<int>(pages);
        setCorrectionChoice(options, static_cast<int>(settings::choice("Correction", 2)));
        setContentChoice(options, static_cast<int>(settings::choice("Music", 2)));
        options.crinkled = settings::automaticBoolean("Crinkled");
        setOrientationChoice(options, static_cast<int>(settings::choice("Orientation", 4)));
        const auto size =
            wxConfigBase::Get()->ReadLong(settings::key("AnalysisSize"), options.analysis_size);
        if (size >= settings::minimum_analysis_size && size <= settings::largest_whole_number)
            options.analysis_size = static_cast<int>(size);
        return options;
    });
}

inline RenderOptions loadDefaultRendering() {
    return cachedSetting([] {
        namespace settings = default_settings_detail;
        RenderOptions options;
        options.height = settings::positiveRatio("Height");
        options.scale = settings::positiveRatio("Scale");
        const auto width = wxConfigBase::Get()->ReadLong(settings::key("Width"), 0);
        if (width >= settings::minimum_output_width && width <= settings::largest_whole_number)
            options.width = static_cast<int>(width);
        options.crop = cropModeName(settings::cropChoice());
        const auto margin = wxConfigBase::Get()->ReadLong(settings::key("ExtraCropMargin"), 0);
        if (margin >= settings::smallest_whole_number && margin <= settings::largest_whole_number)
            options.extra_crop_margin = static_cast<int>(margin);
        const auto background = std::string(
            wxConfigBase::Get()->Read(settings::key("CropBackground"), "photographed").ToUTF8());
        if (validCropBackground(background))
            options.crop_background = background;
        options.diagnostic = wxConfigBase::Get()->ReadBool(settings::key("Diagnostic"), false);
        return options;
    });
}

inline wxArrayString correctionChoices() {
    return textChoices({_("Full"), _("Perspective Only"), _("None")});
}
inline wxArrayString contentChoices() {
    return textChoices({_("Automatic"), _("Music"), _("Non-Music")});
}

inline wxArrayString orientationChoices() {
    return textChoices({_("Automatic"), wxS("0°"), wxS("90°"), wxS("180°"), wxS("270°")});
}

enum CropBackgroundChoice {
    kAsPhotographed,
    kTransparentBackground,
    kPaperColorBackground,
    kWhiteBackground,
    kCustomColorBackground
};
inline wxArrayString cropBackgroundChoices() {
    return textChoices(
        {_("As Photographed"), _("Transparent"), _("Paper Color"), _("White"), _("Custom Color")});
}
inline int cropBackgroundIndex(const std::string &background) {
    return background == "transparent"                   ? kTransparentBackground
           : background == "paper"                       ? kPaperColorBackground
           : background == "white"                       ? kWhiteBackground
           : !background.empty() && background[0] == '#' ? kCustomColorBackground
                                                         : kAsPhotographed;
}
inline std::string cropBackgroundValue(int index, const wxColour &custom) {
    switch (index) {
    case kTransparentBackground:
        return "transparent";
    case kPaperColorBackground:
        return "paper";
    case kWhiteBackground:
        return "white";
    case kCustomColorBackground:
        return std::string(custom.GetAsString(wxC2S_HTML_SYNTAX).ToUTF8());
    }
    return "photographed";
}
inline wxColour cropBackgroundColour(const std::string &background) {
    return cropBackgroundIndex(background) == kCustomColorBackground
               ? wxColour(wxString::FromUTF8(background.c_str()))
               : *wxBLACK;
}

inline const char *const kIgnoreTiffThumbnailsKey = "IgnoreTiffThumbnails";
inline bool ignoreTiffThumbnails() {
    return cachedSetting(
        [] { return wxConfigBase::Get()->ReadBool(kIgnoreTiffThumbnailsKey, true); });
}

inline const char *const kSynthesizePaperKey = "SynthesizePaperExpansion";
inline bool synthesizePaperExpansion() {
    return wxConfigBase::Get()->ReadBool(kSynthesizePaperKey, true);
}

inline std::filesystem::path loadDefaultDiagnosticsDirectory() {
    return cachedSetting([] {
        const auto text = wxConfigBase::Get()->Read(
            default_settings_detail::key("DiagnosticsDirectory"), wxEmptyString);
        return std::filesystem::u8path(text.ToUTF8().data());
    });
}

inline bool diagnosticsEnabled() {
    return cachedSetting([] { return wxConfigBase::Get()->ReadBool("EnableDiagnostics", false); });
}
inline RenderOptions appliedDefaultRendering() {
    auto rendering = loadDefaultRendering();
    rendering.diagnostic = rendering.diagnostic && diagnosticsEnabled();
    return rendering;
}
inline std::filesystem::path appliedDefaultDiagnosticsDirectory() {
    return diagnosticsEnabled() ? loadDefaultDiagnosticsDirectory() : std::filesystem::path();
}

inline ExportDestination loadDefaultExportDestination() {
    return cachedSetting([] {
        return static_cast<ExportDestination>(
            default_settings_detail::choice("ExportDestination", 1));
    });
}

inline bool loadDefaultOverwriteExisting() {
    return cachedSetting([] {
        return wxConfigBase::Get()->ReadBool(default_settings_detail::key("OverwriteExisting"),
                                             false);
    });
}
inline bool loadDefaultExportDespiteWarnings() {
    return cachedSetting([] {
        return wxConfigBase::Get()->ReadBool(default_settings_detail::key("ExportDespiteWarnings"),
                                             true);
    });
}

inline const char *const kExportDestinationHeading = wxTRANSLATE("Export to");
inline wxString exportDestinationLabel(ExportDestination destination) {
    switch (destination) {
    case ExportDestination::SourceSubfolder:
        return _("dewarper_out su&bfolder");
    case ExportDestination::SourceFolder:
        return _("S&ource folder(s)");
    case ExportDestination::SelectedFolder:
        break;
    }
    return _("Se&lected folder:");
}
inline const char *const kSubfolderTooltip =
    wxTRANSLATE("A dewarper_out folder inside each source image's folder");
inline const char *const kExportDespiteWarningsLabel =
    wxTRANSLATE("Export image despite w&arnings");
inline const char *const kOverwriteExistingLabel = wxTRANSLATE("Ove&rwrite existing files");

class DefaultSettingsForm {
  public:
    static wxString controlLabel(const wxString &text) {
#ifdef __WXOSX__
        return wxControl::RemoveMnemonics(text);
#else
        return text;
#endif
    }
    DefaultSettingsForm(wxWindow *page, wxSizer *layout) : page_(page), layout_(layout) {
#ifdef __WXOSX__
        grid_ = new wxGridBagSizer(0, dip(6));
        grid_->SetEmptyCellSize(wxSize(0, 0));
        layout_->Add(grid_, 0, wxLEFT | wxRIGHT | wxBOTTOM, dip(20));
#endif
    }
    void explain(const wxString &text) {
        note_ = new wxStaticText(page_, wxID_ANY, text);
#ifdef __WXOSX__
        note_->SetFont(note_->GetFont().Smaller());
        useSecondaryText(note_);
        layout_->Insert(0, note_, 0, wxLEFT | wxRIGHT | wxTOP, dip(20));
        layout_->Insert(1, dip(16), dip(16));
#else
        layout_->Insert(0, note_, 0, wxEXPAND | wxALL, dip(12));
#endif
    }
    void group(const wxString &title) {
#ifdef __WXOSX__
        auto *heading = new wxStaticText(page_, wxID_ANY, title);
        heading->SetFont(heading->GetFont().Bold());
        grid_->Add(heading, wxGBPosition(row_, 0), wxGBSpan(1, 2), wxTOP, row_ ? dip(20) : 0);
        ++row_;
#else
        auto *box = new wxStaticBoxSizer(wxVERTICAL, page_, title);
        parent_ = box->GetStaticBox();
        grid_ = new wxFlexGridSizer(2, dip(8), dip(14));
        grid_->AddGrowableCol(1, 1);
        box->Add(grid_, 0, wxEXPAND | wxALL, dip(10));
        layout_->Add(box, 0, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, dip(12));
#endif
    }
    wxWindow *parent() const { return parent_; }
    wxStaticText *label(const wxString &text) {
#ifdef __WXOSX__
        const auto labelled = wxString::Format(_("%s:"), controlLabel(text));
        label_ = new wxStaticText(parent_, wxID_ANY, labelled);
#else
        label_ = new wxStaticText(parent_, wxID_ANY, text);
#endif
        return label_;
    }
    enum Kind { Field, Toggle, NextToggle, NewToggles };
    void control(wxWindow *control, Kind kind) {
        if (label_ && kind == Field) {
            setAccessibleName(control, label_->GetLabelText());
            if (auto *picker = dynamic_cast<wxDirPickerCtrl *>(control)) {
                if (auto *text = picker->GetTextCtrl())
                    setAccessibleName(text, label_->GetLabelText());
                if (auto *button = picker->GetPickerCtrl()) {
                    const auto name = wxString::Format(_("Choose %s"), label_->GetLabelText());
                    setAccessibleName(button, name);
                }
            }
        }
#ifdef __WXOSX__
        const int row_gap = row_ ? dip(8) : 0;
        const int gap = kind == NextToggle ? dip(6) : kind == NewToggles ? dip(16) : row_gap;
        if (label_)
            grid_->Add(label_, wxGBPosition(row_, 0), wxDefaultSpan,
                       wxALIGN_RIGHT | wxALIGN_CENTER_VERTICAL | wxTOP, gap);
        grid_->Add(control, wxGBPosition(row_, 1), wxDefaultSpan, wxALIGN_CENTER_VERTICAL | wxTOP,
                   gap);
        ++row_;
        if (kind == Field)
            fields_.push_back(control);
#else
        (void)kind;
        if (label_)
            grid_->Add(label_, 0, wxALIGN_CENTER_VERTICAL);
        else
            grid_->AddSpacer(0);
        grid_->Add(control, 0, wxEXPAND);
#endif
        label_ = nullptr;
    }
    void finish() {
#ifdef __WXOSX__
        int width = dip(160);
        for (auto *field : fields_) {
            width = std::max(width, field->GetBestSize().x);
            if (auto *text = dynamic_cast<wxTextCtrl *>(field))
                width = std::max(width, text->GetTextExtent(text->GetHint()).x + dip(16));
            else if (auto *number = dynamic_cast<NumberField *>(field))
                width = std::max(width, number->GetTextExtent(number->GetHint()).x + dip(16));
        }
        for (auto *field : fields_)
            field->SetMinSize(wxSize(width, -1));
        if (note_)
            note_->Wrap(grid_->CalcMin().x);
#else
        if (note_) {
            note_->Hide();
            const int width = layout_->CalcMin().x - 2 * dip(12);
            note_->Show();
            note_->Wrap(std::max(width, dip(240)));
        }
#endif
    }

  private:
    int dip(int value) const { return dipPixels(page_, value); }
    wxWindow *page_;
    wxSizer *layout_;
    wxWindow *parent_ = page_;
    wxStaticText *label_ = nullptr;
    wxStaticText *note_ = nullptr;
#ifdef __WXOSX__
    wxGridBagSizer *grid_ = nullptr;
    int row_ = 0;
    std::vector<wxWindow *> fields_;
#else
    wxFlexGridSizer *grid_ = nullptr;
#endif
};

struct DefaultSettingsActions {
    std::function<void()> refresh_diagnostics;
    std::function<void()> reset;
};

inline DefaultSettingsActions appendDefaultSettingsControls(wxWindow *parent, wxSizer *layout) {
    parent->Bind(wxEVT_DESTROY, [parent](wxWindowDestroyEvent &event) {
        if (event.GetEventObject() == parent)
            flushSettings();
        event.Skip();
    });
    namespace settings = default_settings_detail;
    using Form = DefaultSettingsForm;
    const auto analysis = loadDefaultAnalysis();
    const auto rendering = loadDefaultRendering();
    std::vector<std::function<void()>> reload_controls;
    Form form(parent, layout);
    form.explain(_("These settings are used for new projects and imports. Existing projects are "
                   "not affected."));

    form.group(_("Import"));
    auto add_choice = [&](const char *name, const wxString &label, const wxArrayString &items) {
        form.label(label);
        auto *control =
            new wxChoice(form.parent(), wxID_ANY, wxDefaultPosition, wxDefaultSize, items);
        control->SetSelection(static_cast<int>(settings::choice(name, items.size() - 1)));
        control->Bind(wxEVT_CHOICE, [control, name](wxCommandEvent &event) {
            settings::persist(name, static_cast<long>(control->GetSelection()));
            event.Skip();
        });
        reload_controls.push_back([control, name, maximum = items.size() - 1] {
            control->SetSelection(static_cast<int>(settings::choice(name, maximum)));
        });
        form.control(control, Form::Field);
        return control;
    };
    auto *pages =
        add_choice("PageCount", _("&Page configuration"),
                   textChoices({_("Automatic"), _("One page"), _("Two facing pages (automatic)")}));
    auto *correction = add_choice("Correction", _("Co&rrection type"), correctionChoices());
    auto *content = add_choice("Music", _("Co&ntent type"), contentChoices());
    auto *crinkles = add_choice("Crinkled", _("Crin&kle correction"),
                                textChoices({_("Automatic"), _("Crinkled"), _("Non-Crinkled")}));
    const auto enable_analysis = [pages, correction, content, crinkles] {
        AnalysisOptions chosen;
        setCorrectionChoice(chosen, correction->GetSelection());
        pages->Enable(corrects(chosen));
        content->Enable(corrects(chosen));
        crinkles->Enable(chosen.correction == Correction::Full);
    };
    enable_analysis();
    correction->Bind(wxEVT_CHOICE, [enable_analysis](wxCommandEvent &event) {
        enable_analysis();
        event.Skip();
    });
    reload_controls.push_back(enable_analysis);
    add_choice("Orientation", _("Or&ientation"), orientationChoices());

    auto add_number = [&](const char *name, const wxString &label, const wxString &tooltip,
                          NumberField::Kind kind, auto parse, std::function<wxString()> saved) {
        form.label(label);
        auto *control = new NumberField(form.parent(), saved(), kind, wxTE_PROCESS_ENTER);
        control->SetToolTip(tooltip);
        control->Bind(wxEVT_TEXT, [name, control, parse](wxCommandEvent &event) {
            if (const auto value = parse(control->canonicalValue()))
                settings::persist(name, *value);
            event.Skip();
        });
        settings::bindNumberCommit(control, saved);
        reload_controls.push_back([control, saved] { control->changeCanonicalValue(saved()); });
        form.control(control, Form::Field);
        return control;
    };
    add_number(
        "AnalysisSize", _("Ma&ximum analysis dimension (px)"),
        _("A whole-number value (minimum: 512)"), NumberField::Kind::UnsignedInteger,
        [](const wxString &text) {
            return settings::wholeAtLeast(text, settings::minimum_analysis_size);
        },
        [] { return wxString::Format("%d", loadDefaultAnalysis().analysis_size); });

    std::vector<wxWindow *> diagnostic_rows;
    diagnostic_rows.push_back(form.label(_("Diagnostic output")));
    auto *diagnostic = new wxCheckBox(form.parent(), wxID_ANY,
                                      Form::controlLabel(_("Export a &diagnostic image")));
    diagnostic->SetValue(rendering.diagnostic);
    diagnostic->Bind(wxEVT_CHECKBOX, [diagnostic](wxCommandEvent &) {
        settings::persist("Diagnostic", diagnostic->GetValue());
    });
    reload_controls.push_back(
        [diagnostic] { diagnostic->SetValue(loadDefaultRendering().diagnostic); });
    form.control(diagnostic, Form::Toggle);
    diagnostic_rows.push_back(diagnostic);

    diagnostic_rows.push_back(form.label(_("Diagnostics &folder")));
    auto *diagnostics_directory = new wxDirPickerCtrl(
        form.parent(), wxID_ANY,
        wxString::FromUTF8(loadDefaultDiagnosticsDirectory().u8string().c_str()),
        _("Choose diagnostics folder"), wxDefaultPosition, wxDefaultSize, wxDIRP_USE_TEXTCTRL);
    diagnostics_directory->SetToolTip(
        _("Optional supplementary diagnostics folder for new projects."));
#ifdef __WXOSX__
    if (auto *button = diagnostics_directory->GetPickerCtrl())
        button->SetLabel(_(L"Choose…"));
#endif
    diagnostics_directory->Bind(
        wxEVT_DIRPICKER_CHANGED, [diagnostics_directory](wxFileDirPickerEvent &) {
            settings::persist("DiagnosticsDirectory", diagnostics_directory->GetPath());
        });
    reload_controls.push_back([diagnostics_directory] {
        diagnostics_directory->SetPath(
            wxString::FromUTF8(loadDefaultDiagnosticsDirectory().u8string().c_str()));
    });
    form.control(diagnostics_directory, Form::Field);
    diagnostic_rows.push_back(diagnostics_directory);

    form.group(_("Crop"));
    form.label(_("&Crop"));
    auto *crop = new wxChoice(
        form.parent(), wxID_ANY, wxDefaultPosition, wxDefaultSize,
        textChoices({_("None"), _("Auto (Tight)"), _("Auto (Loose)"), _("Auto (Content Box)")}));
    crop->SetSelection(cropMenuItem(settings::cropChoice()));
    form.control(crop, Form::Field);
    auto *extra_crop_margin = add_number(
        "ExtraCropMargin", _("&Margin (px)"),
        _("A whole-number value (negative values take pixels off the crop)"),
        NumberField::Kind::SignedInteger,
        [](const wxString &text) {
            const auto margin = signedWholeNumber(text);
            return margin ? std::optional<long>(*margin) : std::nullopt;
        },
        [] { return wxString::Format("%d", loadDefaultRendering().extra_crop_margin); });
    extra_crop_margin->Enable(crop->GetSelection() != 0);
    form.label(_("Back&ground"));
    auto *background = new wxChoice(form.parent(), wxID_ANY, wxDefaultPosition, wxDefaultSize,
                                    cropBackgroundChoices());
    background->SetSelection(cropBackgroundIndex(rendering.crop_background));
    form.control(background, Form::Field);
    auto *background_colour = new wxColourPickerCtrl(
        form.parent(), wxID_ANY, cropBackgroundColour(rendering.crop_background));
    background_colour->SetToolTip(_("The custom background color"));
    setAccessibleName(background_colour, _("Custom crop background color"));
    form.control(background_colour, Form::Field);
    const auto enable_background = [background, background_colour] {
        background_colour->Enable(background->GetSelection() == kCustomColorBackground);
    };
    enable_background();
    const auto save_background = [background, background_colour] {
        settings::persist("CropBackground",
                          wxString::FromUTF8(cropBackgroundValue(background->GetSelection(),
                                                                 background_colour->GetColour())
                                                 .c_str()));
    };
    background->Bind(wxEVT_CHOICE, [save_background, enable_background](wxCommandEvent &) {
        save_background();
        enable_background();
    });
    background_colour->Bind(wxEVT_COLOURPICKER_CHANGED,
                            [save_background](wxColourPickerEvent &) { save_background(); });
    crop->Bind(wxEVT_CHOICE, [crop, extra_crop_margin, enable_background](wxCommandEvent &) {
        settings::persist("Crop", static_cast<long>(cropMenuMode(crop->GetSelection())));
        extra_crop_margin->Enable(crop->GetSelection() != 0);
        enable_background();
    });
    reload_controls.push_back(
        [crop, extra_crop_margin, background, background_colour, enable_background] {
            const auto rendering = loadDefaultRendering();
            crop->SetSelection(cropMenuItem(settings::cropChoice()));
            extra_crop_margin->Enable(crop->GetSelection() != 0);
            background->SetSelection(cropBackgroundIndex(rendering.crop_background));
            background_colour->SetColour(cropBackgroundColour(rendering.crop_background));
            enable_background();
        });

    form.group(_("Export"));
    auto add_ratio = [&](const char *name, const wxString &label) {
        add_number(
            name, label, _("A value greater than 0"), NumberField::Kind::Decimal,
            [](const wxString &text) {
                double ratio = 0;
                return text.ToCDouble(&ratio) && settings::validRatio(ratio)
                           ? std::optional<double>(ratio)
                           : std::nullopt;
            },
            [name] { return canonicalNumber(settings::positiveRatio(name)); });
    };
    add_ratio("Scale", _("Output &scale"));
    add_ratio("Height", _("&Height ratio"));

    auto *width = add_number(
        "Width", _("Output &width (px)"),
        _("A whole-number value (minimum: 8), or blank to preserve the resolution"),
        NumberField::Kind::UnsignedInteger,
        [](const wxString &typed) {
            const auto text = typed.Strip(wxString::both);
            return text.empty() ? std::optional<long>(0)
                                : settings::wholeAtLeast(text, settings::minimum_output_width);
        },
        [] {
            const auto value = loadDefaultRendering().width;
            return value ? wxString::Format("%d", *value) : wxString{};
        });
    width->SetHint(_("Preserve source resolution"));

    form.label(wxGetTranslation(kExportDestinationHeading));
    auto *source_subfolder = new wxRadioButton(
        form.parent(), wxID_ANY, exportDestinationLabel(ExportDestination::SourceSubfolder),
        wxDefaultPosition, wxDefaultSize, wxRB_GROUP);
    source_subfolder->SetToolTip(wxGetTranslation(kSubfolderTooltip));
    form.control(source_subfolder, Form::Toggle);
    auto *source_folder = new wxRadioButton(
        form.parent(), wxID_ANY, exportDestinationLabel(ExportDestination::SourceFolder));
    form.control(source_folder, Form::NextToggle);
    const auto destination = loadDefaultExportDestination();
    source_subfolder->SetValue(destination == ExportDestination::SourceSubfolder);
    source_folder->SetValue(destination == ExportDestination::SourceFolder);
    auto bind_destination = [](wxRadioButton *control, ExportDestination destination) {
        control->Bind(wxEVT_RADIOBUTTON, [destination](wxCommandEvent &) {
            settings::persist("ExportDestination", static_cast<long>(destination));
        });
    };
    bind_destination(source_subfolder, ExportDestination::SourceSubfolder);
    bind_destination(source_folder, ExportDestination::SourceFolder);
    reload_controls.push_back([source_subfolder, source_folder] {
        const auto destination = loadDefaultExportDestination();
        source_subfolder->SetValue(destination == ExportDestination::SourceSubfolder);
        source_folder->SetValue(destination == ExportDestination::SourceFolder);
    });

    auto add_export_flag = [&](const char *name, const wxString &label, bool (*load)(),
                               Form::Kind kind) {
        auto *control = new wxCheckBox(form.parent(), wxID_ANY, label);
        control->SetValue(load());
        control->Bind(wxEVT_CHECKBOX, [control, name](wxCommandEvent &) {
            settings::persist(name, control->GetValue());
        });
        reload_controls.push_back([control, load] { control->SetValue(load()); });
        form.control(control, kind);
    };
    add_export_flag("ExportDespiteWarnings", wxGetTranslation(kExportDespiteWarningsLabel),
                    loadDefaultExportDespiteWarnings, Form::NewToggles);
    add_export_flag("OverwriteExisting", wxGetTranslation(kOverwriteExistingLabel),
                    loadDefaultOverwriteExisting, Form::NextToggle);
    form.finish();

    const auto reset_defaults = [parent, reload_controls] {
        if (!confirmResetDefaults(wxGetTopLevelParent(parent)))
            return;
        resetDefaultSettings();
        for (const auto &reload : reload_controls)
            reload();
        parent->Layout();
    };
#ifdef __WXOSX__
    auto *reset = new wxButton(parent, wxID_ANY, _("Reset Defaults"));
    reset->Bind(wxEVT_BUTTON, [reset_defaults](wxCommandEvent &) { reset_defaults(); });
    layout->Add(reset, 0, wxALIGN_RIGHT | wxLEFT | wxRIGHT | wxBOTTOM, dipPixels(parent, 20));
#endif

    const auto refresh_diagnostics = [parent, diagnostic_rows] {
        const bool shown = diagnosticsEnabled();
        for (auto *window : diagnostic_rows)
            window->Show(shown);
        parent->Layout();
    };
    refresh_diagnostics();
    return {refresh_diagnostics, reset_defaults};
}
} // namespace dewarper::gui
