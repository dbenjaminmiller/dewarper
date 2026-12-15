#include "editor_frame.hpp"
#include "accessibility.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "default_settings.hpp"
#include "macos_window.hpp"
#include "system_colours.hpp"

#include <wx/wx.h>
#include <wx/bmpbuttn.h>
#include <wx/clrpicker.h>
#include <wx/filepicker.h>
#include <wx/notebook.h>
#include <wx/radiobut.h>
#include <wx/simplebook.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace dewarper::app {
namespace {
bool showsValue(const wxString &text, const wxString &value) {
    const auto shown = text.Strip(wxString::both);
    double number = 0, expected = 0;
    return shown == value ||
           (shown.ToCDouble(&number) && value.ToCDouble(&expected) && number == expected);
}

constexpr int clockwiseRotationDegrees(int counterclockwise_turns) {
    return ((4 - counterclockwise_turns % 4) % 4) * 90;
}
static_assert(clockwiseRotationDegrees(-1) == 90);
static_assert(clockwiseRotationDegrees(1) == 270);
static_assert(clockwiseRotationDegrees(2) == 180);
static_assert(clockwiseRotationDegrees(3) == 90);
static_assert(clockwiseRotationDegrees(4) == 0);
static_assert(clockwiseRotationDegrees(0) == 0);

void showWholeNumber(NumberField *field, long value) {
    const auto shown = dewarper::gui::signedWholeNumber(field->canonicalValue());
    if (!shown || *shown != value)
        field->changeCanonicalValue(wxString::Format("%ld", value));
}

wxString outputWidthText(const std::optional<int> &width) {
    return width ? wxString::Format("%d", *width) : wxString();
}

SettingsDraft withImportSettings(SettingsDraft draft, const SettingsDraft &settings) {
    draft.pages = settings.pages;
    draft.boundary = settings.boundary;
    draft.correction = settings.correction;
    draft.music = settings.music;
    draft.crinkles = settings.crinkles;
    draft.analysis_size = settings.analysis_size;
    draft.orientation = settings.orientation;
    draft.diagnostic = settings.diagnostic;
    return draft;
}
} // namespace

void EditorFrame::makeSettings(wxWindow *parent) {
    settings_container_ = new wxPanel(parent, wxID_ANY, wxDefaultPosition, dipSize(this, 266, -1));
    settings_container_->SetMinSize(dipSize(this, 266, -1));
    const int side = dipPixels(this, 16), group_gap = dipPixels(this, 14),
              label_gap = dipPixels(this, 6), note_gap = dipPixels(this, 4),
              button_gap = dipPixels(this, 7);
    const auto inset = [side](wxWindow *page, wxBoxSizer *column) {
        auto *outer = new wxBoxSizer(wxVERTICAL);
        outer->Add(column, 1, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, side);
        page->SetSizer(outer);
    };
    auto *container_layout = new wxBoxSizer(wxVERTICAL);
    container_layout->Add(sidebarHeading(settings_container_, _("Parameters")), 0, wxALL,
                          dipPixels(this, 12));
#ifdef __WXOSX__
    auto *pages = new wxSimplebook(settings_container_, wxID_ANY);
    settings_tabs_ = pages;
    auto *tab_control = dewarper::gui::createInspectorTabs(
        settings_container_, {_("Import"), _("Crop"), _("Export")},
        [pages](int index) { pages->SetSelection(static_cast<std::size_t>(index)); });
    container_layout->Add(tab_control, 0, wxALIGN_CENTER_HORIZONTAL | wxLEFT | wxRIGHT | wxBOTTOM,
                          12);
    pages->Bind(wxEVT_BOOKCTRL_PAGE_CHANGED, [tab_control](wxBookCtrlEvent &event) {
        dewarper::gui::selectTab(tab_control, event.GetSelection());
        event.Skip();
    });
#else
    auto *notebook = new wxNotebook(settings_container_, wxID_ANY);
    settings_tabs_ = notebook;
#ifdef __WXMSW__
    omitPagesFrame(notebook);
#endif
#endif
    import_page_ = std::make_unique<dewarper::gui::ScrollingPage>(settings_tabs_);
    crop_page_ = std::make_unique<dewarper::gui::ScrollingPage>(settings_tabs_);
    export_page_ = std::make_unique<dewarper::gui::ScrollingPage>(settings_tabs_);
    settings_ = import_page_->content();
    auto *crop_settings = crop_page_->content();
    auto *export_settings = export_page_->content();
    const auto page_for = [this](wxWindow *parent) {
        for (auto *page : {import_page_.get(), crop_page_.get(), export_page_.get()})
            if (page->content() == parent)
                return page;
        return static_cast<dewarper::gui::ScrollingPage *>(nullptr);
    };
    const auto wrap = [page_for, side](wxWindow *label) {
        page_for(label->GetParent())->wrap(label, 2 * side);
    };
    const auto as_note = [wrap](wxStaticText *note) {
        note->SetFont(note->GetFont().Smaller());
        dewarper::gui::useSecondaryText(note);
        wrap(note);
    };
    settings_tabs_->AddPage(import_page_->page(), _("Import"));
    settings_tabs_->AddPage(crop_page_->page(), _("Crop"));
    settings_tabs_->AddPage(export_page_->page(), _("Export"));
    container_layout->Add(settings_tabs_, 1, wxEXPAND);
    import_page_->page()->SetMinSize(dipSize(this, 220, -1));
    const auto add_label = [wrap, group_gap](wxBoxSizer *layout, wxWindow *parent,
                                             const wxString &text) {
        auto *label = new wxStaticText(parent, wxID_ANY, text);
        wrap(label);
        layout->Add(label, 0, wxTOP, group_gap);
    };
    const auto add_reset_field = [page_for, side, label_gap](
                                     wxBoxSizer *layout, NumberField *control,
                                     const wxString &field, std::function<wxString()> default_value,
                                     std::function<void()> restored = {}) {
        dewarper::gui::setAccessibleName(control, field);
        auto *row = new wxBoxSizer(wxHORIZONTAL);
#ifdef __WXOSX__
        auto *reset =
            new wxBitmapButton(control->GetParent(), wxID_ANY,
                               dewarper::gui::systemSymbolBitmap("arrow.uturn.backward", field, 13),
                               wxDefaultPosition, wxDefaultSize, wxBORDER_NONE);
        reset->SetToolTip(_("Restore Default"));
        reset->Hide();
        row->Add(control, 1, wxALIGN_CENTER_VERTICAL);
        const auto place = [control, reset] {
            const wxRect field_rect = control->GetRect();
            const wxSize size = reset->GetBestSize();
            const int inset = std::max(0, (field_rect.height - size.y) / 2);
            const wxPoint position(field_rect.x + field_rect.width - size.x - inset,
                                   field_rect.y + inset);
            if (reset->GetRect() != wxRect(position, size))
                reset->SetSize(wxRect(position, size));
        };
        control->Bind(wxEVT_SIZE, [place](wxSizeEvent &event) {
            event.Skip();
            place();
        });
        control->Bind(wxEVT_MOVE, [place](wxMoveEvent &event) {
            event.Skip();
            place();
        });
        control->Bind(
            wxEVT_UPDATE_UI, [control, reset, default_value, place](wxUpdateUIEvent &event) {
                event.Skip();
                const bool shown =
                    control->IsEnabled() && !showsValue(control->canonicalValue(), default_value());
                if (reset->IsShown() != shown) {
                    place();
                    reset->Show(shown);
                    reset->Raise();
                }
            });
#else
        auto *reset = new wxButton(control->GetParent(), wxID_ANY, _("Restore Default"));
        row->Add(control, 1, wxALIGN_CENTER_VERTICAL | wxRIGHT, dipPixels(control, 8));
        row->Add(reset, 0, wxALIGN_CENTER_VERTICAL);
        page_for(control->GetParent())
            ->adaptiveRow(row, control, reset, dipPixels(control, 8), 2 * side);
        reset->Bind(wxEVT_UPDATE_UI, [control, default_value](wxUpdateUIEvent &event) {
            event.Enable(control->IsEnabled() &&
                         !showsValue(control->canonicalValue(), default_value()));
        });
#endif
        dewarper::gui::setAccessibleName(reset, wxString::Format(_("Restore Default %s"), field));
        reset->Bind(wxEVT_BUTTON, [control, default_value, restored](wxCommandEvent &) {
            control->setCanonicalValue(default_value());
            if (restored)
                restored();
        });
        layout->Add(row, 0, wxEXPAND | wxTOP, label_gap);
    };

    auto *import_layout = new wxBoxSizer(wxVERTICAL);
    restore_button_ = new wxButton(settings_, wxID_ANY, buttonLabel(_("Restore Tab &Defaults")));
    import_layout->Add(restore_button_, 0, wxEXPAND | wxTOP, side);
    restore_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { restoreTabDefaults(0); });
    const auto import_choice = [&](const wxString &text, const wxArrayString &items) {
        add_label(import_layout, settings_, text);
        auto *control = new wxChoice(settings_, wxID_ANY, wxDefaultPosition, wxDefaultSize, items);
        control->SetSelection(0);
        import_layout->Add(control, 0, wxEXPAND | wxTOP, label_gap);
        return control;
    };
    pages_setting_ =
        import_choice(_("&Page configuration"),
                      textChoices({_("Automatic"), _("One page"), _("Two facing pages (automatic)"),
                                   _("Two facing pages (manual)")}));
    correction_setting_ = import_choice(_("&Correction type"), dewarper::gui::correctionChoices());
    music_setting_ = import_choice(_("C&ontent type"), dewarper::gui::contentChoices());
    music_note_ = new wxStaticText(
        settings_, wxID_ANY,
        _("No staves were found on this page; it has been classified as a non-music page."));
    as_note(music_note_);
    music_note_->Hide();
    import_layout->Add(music_note_, 0, wxEXPAND | wxTOP, note_gap);
    crinkle_setting_ = import_choice(
        _("Crin&kle correction"), textChoices({_("Automatic"), _("Crinkled"), _("Non-Crinkled")}));
    orientation_setting_ = import_choice(_("O&rientation"), dewarper::gui::orientationChoices());
    const auto changed = [this](wxChoice *control) {
        const auto shown = shownImportSettings();
        return control->GetSelection() != (control == pages_setting_        ? shown.pages
                                           : control == correction_setting_ ? shown.correction
                                           : control == music_setting_      ? shown.music
                                           : control == crinkle_setting_    ? shown.crinkles
                                                                            : shown.orientation);
    };
    pages_setting_->Bind(wxEVT_CHOICE, [this, changed](wxCommandEvent &) {
        if (!updating_settings_ && changed(pages_setting_))
            selectPageMode();
    });
    for (auto *control : std::array<wxChoice *, 4>{correction_setting_, music_setting_,
                                                   crinkle_setting_, orientation_setting_})
        control->Bind(wxEVT_CHOICE, [this, control, changed](wxCommandEvent &event) {
            if (control == correction_setting_)
                enableContentSettings();
            if (changed(control))
                importSettingChanged(event.GetId());
        });
    add_label(import_layout, settings_, _("Maximum &analysis dimension (px)"));
    analysis_size_ =
        new NumberField(settings_, "5000", NumberField::Kind::UnsignedInteger, wxTE_PROCESS_ENTER);
    add_reset_field(
        import_layout, analysis_size_, _("Maximum Analysis Dimension"),
        [] { return wxString::Format("%d", dewarper::gui::loadDefaultAnalysis().analysis_size); },
        [this] { enterAnalysisSize(); });
    analysis_size_->Bind(wxEVT_TEXT, [this](wxCommandEvent &event) {
        event.Skip();
        if (!updating_settings_)
            analysis_size_typed_ = true;
    });
    analysis_size_->Bind(wxEVT_TEXT_ENTER, [this](wxCommandEvent &) { enterAnalysisSize(); });
    analysis_size_->Bind(wxEVT_KILL_FOCUS, [this](wxFocusEvent &event) {
        event.Skip();
        enterAnalysisSize();
    });
    diagnostic_setting_ =
        new wxCheckBox(settings_, wxID_ANY, _("Dia&gnostic image instead\nof correction"));
    wrap(diagnostic_setting_);
    import_layout->Add(diagnostic_setting_, 0, wxTOP, group_gap);
    diagnostic_setting_->Bind(
        wxEVT_CHECKBOX, [this](wxCommandEvent &event) { importSettingChanged(event.GetId()); });
    diagnostics_label_ =
        new wxStaticText(settings_, wxID_ANY, _("Supplementary diagnostics fo&lder (optional)"));
    wrap(diagnostics_label_);
    import_layout->Add(diagnostics_label_, 0, wxTOP, group_gap);
    diagnostics_directory_ =
        new wxDirPickerCtrl(settings_, wxID_ANY, wxEmptyString, _("Choose diagnostics folder"),
                            wxDefaultPosition, wxDefaultSize, wxDIRP_USE_TEXTCTRL);
    import_layout->Add(diagnostics_directory_, 0, wxEXPAND | wxTOP, label_gap);
    diagnostics_directory_->Bind(wxEVT_DIRPICKER_CHANGED, [this](wxFileDirPickerEvent &) {
        const auto folder = filePath(diagnostics_directory_->GetPath());
        if (updating_settings_ || loading_project_ ||
            folder == document_->state.diagnostics_directory)
            return;
        rememberState(_("Diagnostics Folder Change"));
        ++settings_revision_;
        document_->state.diagnostics_directory = folder;
        document_->Modify(true);
    });
    auto *import_hint =
        new wxStaticText(settings_, wxID_ANY, _("Changing settings resets manual corrections."));
    as_note(import_hint);
    import_layout->Add(import_hint, 0, wxTOP, group_gap);
    inset(settings_, import_layout);

    auto *crop_layout = new wxBoxSizer(wxVERTICAL);
    restore_crop_button_ =
        new wxButton(crop_settings, wxID_ANY, buttonLabel(_("Restore Tab &Defaults")));
    crop_layout->Add(restore_crop_button_, 0, wxEXPAND | wxTOP, side);
    restore_crop_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { restoreTabDefaults(1); });
    crop_layout->Add(new wxStaticText(crop_settings, wxID_ANY, _("Cro&p")), 0, wxTOP, group_gap);
    crop_setting_ = new wxChoice(crop_settings, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                                 textChoices({_("None"), _("Auto (Tight)"), _("Auto (Loose)"),
                                              _("Auto (Content Box)"), _("Custom")}));
    crop_setting_->SetSelection(0);
    crop_layout->Add(crop_setting_, 0, wxEXPAND | wxTOP, label_gap);
    crop_warning_ = new wxStaticText(crop_settings, wxID_ANY, wxEmptyString);
    as_note(crop_warning_);
    crop_warning_->Hide();
    crop_layout->Add(crop_warning_, 0, wxEXPAND | wxTOP, note_gap);
    auto *crop_margin_label = new wxStaticText(crop_settings, wxID_ANY, _("Ma&rgin (px)"));
    wrap(crop_margin_label);
    crop_layout->Add(crop_margin_label, 0, wxTOP, group_gap);
    extra_crop_margin_setting_ =
        new NumberField(crop_settings, "0", NumberField::Kind::SignedInteger);
    extra_crop_margin_setting_->Enable(false);
    extra_crop_margin_setting_->SetToolTip(
        _("Extra output pixels around any crop; a negative margin takes pixels off it. A crop "
          "left with no pixel, as an empty content crop, is 1x1."));
    crop_layout->Add(extra_crop_margin_setting_, 0, wxEXPAND | wxTOP, label_gap);
    extra_crop_margin_setting_->Bind(wxEVT_TEXT, [this](wxCommandEvent &) {
        if (!updating_settings_) {
            rememberNumberEdit(extra_crop_margin_setting_);
            crop_margin_timer_.StartOnce(300);
        }
    });
    Bind(wxEVT_TIMER, [this](wxTimerEvent &) { applyCropMargin(); }, crop_margin_timer_.GetId());
    extra_crop_margin_setting_->Bind(wxEVT_KILL_FOCUS, [this](wxFocusEvent &event) {
        event.Skip();
        crop_margin_timer_.Stop();
        if (closing_)
            return;
        const auto problem = restoreInvalidField(extra_crop_margin_setting_);
        applyCropMargin();
        if (!problem.empty())
            showProblem(problem);
    });
    auto *background_label = new wxStaticText(crop_settings, wxID_ANY, _("Bac&kground"));
    wrap(background_label);
    crop_layout->Add(background_label, 0, wxTOP, group_gap);
    crop_background_setting_ = new wxChoice(crop_settings, wxID_ANY, wxDefaultPosition,
                                            wxDefaultSize, dewarper::gui::cropBackgroundChoices());
    crop_background_setting_->SetSelection(0);
    crop_layout->Add(crop_background_setting_, 0, wxEXPAND | wxTOP, label_gap);
    crop_colour_setting_ = new wxColourPickerCtrl(crop_settings, wxID_ANY, *wxBLACK);
    crop_colour_setting_->Enable(false);
    crop_colour_setting_->SetToolTip(_("The custom background color"));
    dewarper::gui::setAccessibleName(crop_colour_setting_, _("Custom crop background color"));
    crop_layout->Add(crop_colour_setting_, 0, wxEXPAND | wxTOP, label_gap);
    crop_background_setting_->Bind(wxEVT_CHOICE, [this](wxCommandEvent &) {
        if (!updating_settings_)
            setCropMode(appliedCropMode());
    });
    crop_colour_setting_->Bind(wxEVT_COLOURPICKER_CHANGED, [this](wxColourPickerEvent &) {
        if (!updating_settings_)
            setCropMode(appliedCropMode());
    });
    crop_tab_edit_button_ = new wxButton(crop_settings, wxID_ANY, buttonLabel(_("Edit Crop")));
    crop_tab_reset_button_ = new wxButton(crop_settings, wxID_ANY, buttonLabel(_("Re&set Crop")));
    crop_tab_reset_button_->SetToolTip(
        _("Crop this page automatically again, as before its crop was Custom, keeping its custom "
          "crop for when Custom is chosen again"));
    crop_tab_reset_button_->Enable(false);
    auto *clear_crop = new wxButton(crop_settings, wxID_ANY, buttonLabel(_("C&lear Crop")));
    crop_layout->Add(crop_tab_edit_button_, 0, wxEXPAND | wxTOP, group_gap);
    crop_layout->Add(crop_tab_reset_button_, 0, wxEXPAND | wxTOP, button_gap);
    crop_layout->Add(clear_crop, 0, wxEXPAND | wxTOP, button_gap);
    add_label(crop_layout, crop_settings, _("Custom crop (px)"));
    auto *crop_numbers = new wxFlexGridSizer(4, label_gap, label_gap);
    crop_numbers->AddGrowableCol(1, 1);
    crop_numbers->AddGrowableCol(3, 1);
    const std::array<wxString, 4> crop_names = {_("X"), _("Y"), _("Width"), _("Height")};
    for (std::size_t i = 0; i < crop_names.size(); ++i) {
        crop_numbers->Add(new wxStaticText(crop_settings, wxID_ANY, crop_names[i]), 0,
                          wxALIGN_CENTER_VERTICAL);
        auto *field = new NumberField(crop_settings, {},
                                      i < 2 ? NumberField::Kind::SignedInteger
                                            : NumberField::Kind::UnsignedInteger,
                                      wxTE_PROCESS_ENTER);
        field->SetMinSize(dipSize(this, 40, -1));
        field->SetToolTip(_("In pixels of the corrected page at its own resolution (Output scale "
                            "1 and no Output width), turned as it is shown"));
        dewarper::gui::setAccessibleName(field,
                                         wxString::Format(_("Custom crop %s"), crop_names[i]));
        field->Bind(wxEVT_TEXT_ENTER, [this](wxCommandEvent &) { applyCustomCropFields(); });
        field->Bind(wxEVT_KILL_FOCUS, [this](wxFocusEvent &event) {
            event.Skip();
            applyCustomCropFields();
        });
        custom_crop_fields_[i] = field;
        crop_numbers->Add(field, 1, wxEXPAND);
    }
    crop_layout->Add(crop_numbers, 0, wxEXPAND | wxTOP, label_gap);
    crop_page_->adaptiveGrid(crop_numbers, 2 * side);
    inset(crop_settings, crop_layout);
    crop_tab_edit_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) {
        if (editingCrop())
            finishCropEditing(true);
        else
            beginCropEditing();
    });
    crop_tab_reset_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { resetCrop(); });
    clear_crop->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { clearCustomCrop(); });
    crop_setting_->Bind(wxEVT_CHOICE, [this](wxCommandEvent &) {
        if (!updating_settings_)
            chooseCropMode(dewarper::gui::cropMenuMode(crop_setting_->GetSelection()));
    });

    auto *export_layout = new wxBoxSizer(wxVERTICAL);
    restore_export_button_ =
        new wxButton(export_settings, wxID_ANY, buttonLabel(_("Restore Tab &Defaults")));
    export_layout->Add(restore_export_button_, 0, wxEXPAND | wxTOP, side);
    restore_export_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { restoreTabDefaults(2); });
    add_label(export_layout, export_settings, _("Rotation"));
    auto *rotation_row = new wxBoxSizer(wxHORIZONTAL);
    rotate_left_button_ = new wxButton(export_settings, wxID_ANY, wxS("↶ 90°"));
    rotate_right_button_ = new wxButton(export_settings, wxID_ANY, wxS("↷ 90°"));
    for (auto *button : {rotate_left_button_, rotate_right_button_}) {
        const bool clockwise = button == rotate_right_button_;
        const auto refresh_icon = [button, clockwise] {
            const auto icon = rotateIcon(button, clockwise);
            button->SetBitmap(icon);
            button->SetLabel(icon.IsOk() ? wxString() : clockwise ? wxS("↷ 90°") : wxS("↶ 90°"));
        };
        refresh_icon();
#ifdef __WXOSX__
        if (button->GetBitmap().IsOk())
            dewarper::gui::showImageOnly(button);
#elif defined(__WXMSW__)
        button->Bind(wxEVT_SYS_COLOUR_CHANGED, [refresh_icon](wxSysColourChangedEvent &event) {
            refresh_icon();
            event.Skip();
        });
#if wxCHECK_VERSION(3, 1, 3)
        button->Bind(wxEVT_DPI_CHANGED, [button, refresh_icon](wxDPIChangedEvent &event) {
            event.Skip();
            button->CallAfter(refresh_icon);
        });
#endif
#endif
    }
    rotate_left_button_->SetToolTip(_("Rotate this page 90 degrees counterclockwise"));
    rotate_right_button_->SetToolTip(_("Rotate this page 90 degrees clockwise"));
    dewarper::gui::setAccessibleName(rotate_left_button_, _("Rotate left"));
    dewarper::gui::setAccessibleName(rotate_right_button_, _("Rotate right"));
    rotation_row->Add(rotate_left_button_, 1, wxRIGHT, dipPixels(this, 8));
    rotation_label_ =
        new wxStaticText(export_settings, wxID_ANY, wxS("0°"), wxDefaultPosition, wxDefaultSize,
                         wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
    int rotation_text_width = 0;
    for (const auto *angle : {wxS("0°"), wxS("90°"), wxS("180°"), wxS("270°")})
        rotation_text_width =
            std::max(rotation_text_width, rotation_label_->GetTextExtent(angle).GetWidth());
    rotation_label_->SetMinSize(wxSize(rotation_text_width + dipPixels(this, 16), -1));
    rotation_row->Add(rotation_label_, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, dipPixels(this, 8));
    rotation_row->Add(rotate_right_button_, 1);
    export_layout->Add(rotation_row, 0, wxEXPAND | wxTOP, label_gap);
    rotate_left_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { rotateExport(1); });
    rotate_right_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { rotateExport(-1); });
    add_label(export_layout, export_settings, _("Output &scale"));
    scale_setting_ = new NumberField(export_settings, "1", true);
    add_reset_field(export_layout, scale_setting_, _("Output Scale"),
                    [] { return canonicalNumber(dewarper::gui::loadDefaultRendering().scale); });
    add_label(export_layout, export_settings, _("Hei&ght ratio"));
    height_setting_ = new NumberField(export_settings, "1", true);
    add_reset_field(export_layout, height_setting_, _("Height Ratio"),
                    [] { return canonicalNumber(dewarper::gui::loadDefaultRendering().height); });
    add_label(export_layout, export_settings, _("Out&put width (blank preserves resolution)"));
    width_setting_ = new NumberField(export_settings);
    add_reset_field(export_layout, width_setting_, _("Output Width"),
                    [] { return outputWidthText(dewarper::gui::loadDefaultRendering().width); });
    for (auto *control : {scale_setting_, height_setting_, width_setting_}) {
        control->Bind(wxEVT_TEXT, [this, control](wxCommandEvent &) {
            if (!updating_settings_) {
                rememberNumberEdit(control);
                export_sizing_timer_.StartOnce(300);
            }
        });
        control->Bind(wxEVT_KILL_FOCUS, [this, control](wxFocusEvent &event) {
            event.Skip();
            export_sizing_timer_.Stop();
            if (closing_)
                return;
            const auto problem = restoreInvalidField(control);
            applyExportSizing();
            if (!problem.empty())
                showProblem(problem);
        });
    }
    Bind(
        wxEVT_TIMER, [this](wxTimerEvent &) { applyExportSizing(); }, export_sizing_timer_.GetId());
    export_layout->Add(new wxStaticText(export_settings, wxID_ANY,
                                        wxGetTranslation(dewarper::gui::kExportDestinationHeading)),
                       0, wxTOP, group_gap);
    for (std::size_t index = 0; index < export_destinations_.size(); ++index) {
        const auto destination = static_cast<ExportDestination>(index);
        auto *radio = new wxRadioButton(
            export_settings, wxID_ANY, dewarper::gui::exportDestinationLabel(destination),
            wxDefaultPosition, wxDefaultSize, index == 0 ? wxRB_GROUP : 0);
        export_destinations_[index] = radio;
        if (destination == ExportDestination::SourceSubfolder)
            radio->SetToolTip(wxGetTranslation(dewarper::gui::kSubfolderTooltip));
        export_layout->Add(radio, 0, wxTOP, index == 0 ? label_gap : button_gap);
        radio->Bind(wxEVT_RADIOBUTTON, [this, destination](wxCommandEvent &) {
            if (!updating_settings_)
                changeExportDestination(destination);
        });
    }
    output_directory_ =
        new wxDirPickerCtrl(export_settings, wxID_ANY, wxEmptyString, _("Choose export folder"),
                            wxDefaultPosition, wxDefaultSize, wxDIRP_USE_TEXTCTRL);
    export_layout->Add(output_directory_, 0, wxEXPAND | wxTOP, label_gap);
    output_directory_->Bind(wxEVT_DIRPICKER_CHANGED, [this](wxFileDirPickerEvent &) {
        const auto folder = filePath(output_directory_->GetPath());
        if (updating_settings_ || !stateSettled() || folder == document_->state.output_directory)
            return;
        rememberState(_("Export Folder Change"));
        ++export_revision_;
        document_->state.output_directory = folder;
        document_->Modify(true);
    });
    export_despite_warnings_ = new wxCheckBox(
        export_settings, wxID_ANY, wxGetTranslation(dewarper::gui::kExportDespiteWarningsLabel));
    wrap(export_despite_warnings_);
    export_layout->Add(export_despite_warnings_, 0, wxTOP, group_gap);
    export_despite_warnings_->Bind(wxEVT_CHECKBOX, [this](wxCommandEvent &) {
        if (updating_settings_ || !stateSettled())
            return;
        rememberState(_("Export Option Change"));
        ++export_revision_;
        document_->state.gui_state["export_despite_warnings"] =
            export_despite_warnings_->GetValue();
        document_->Modify(true);
        refreshEditor();
    });
    overwrite_existing_ = new wxCheckBox(export_settings, wxID_ANY,
                                         wxGetTranslation(dewarper::gui::kOverwriteExistingLabel));
    wrap(overwrite_existing_);
    export_layout->Add(overwrite_existing_, 0, wxTOP, button_gap);
    overwrite_existing_->Bind(wxEVT_CHECKBOX, [this](wxCommandEvent &) {
        if (updating_settings_ || !stateSettled())
            return;
        rememberState(_("Export Option Change"));
        ++export_revision_;
        document_->state.gui_state["overwrite_existing"] = overwrite_existing_->GetValue();
        document_->Modify(true);
    });
    auto *export_hint =
        new wxStaticText(export_settings, wxID_ANY,
                         _("Existing files receive numbered names unless overwriting is enabled."));
    as_note(export_hint);
    export_layout->Add(export_hint, 0, wxTOP, note_gap);
    inset(export_settings, export_layout);

    auto *actions_panel = new wxPanel(settings_container_, wxID_ANY);
    auto *actions_layout = new wxBoxSizer(wxVERTICAL);
    apply_settings_button_ =
        new wxButton(actions_panel, wxID_ANY, buttonLabel(_(L"Cop&y Settings To…")));
    actions_layout->Add(apply_settings_button_, 0, wxEXPAND | wxBOTTOM, button_gap);
    apply_settings_button_->Bind(wxEVT_BUTTON,
                                 [this](wxCommandEvent &) { applySettingsToImages(); });
    export_button_ = new wxButton(actions_panel, wxID_ANY, buttonLabel(_("E&xport Image")));
    actions_layout->Add(export_button_, 0, wxEXPAND | wxBOTTOM, button_gap);
    export_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { exportImage(); });
    export_all_button_ =
        new wxButton(actions_panel, wxID_ANY, buttonLabel(_("Export All I&mages")));
    actions_layout->Add(export_all_button_, 0, wxEXPAND);
    export_all_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { exportAllImages(); });
    actions_panel->SetSizer(actions_layout);
    container_layout->Add(actions_panel, 0, wxEXPAND | wxALL, dipPixels(this, 12));
    for (auto *page : {import_page_.get(), crop_page_.get(), export_page_.get()})
        page->refit();
    settings_container_->SetSizer(container_layout);
    int minimum_width = dipPixels(this, 266);
    const int scroll_width =
        std::max(0, wxSystemSettings::GetMetric(wxSYS_VSCROLL_X, settings_container_));
    for (wxWindow *control : std::initializer_list<wxWindow *>{
             pages_setting_, correction_setting_, music_setting_, crinkle_setting_, crop_setting_,
             crop_background_setting_, export_destinations_[0], export_destinations_[1],
             export_destinations_[2]})
        minimum_width = std::max(minimum_width, control->GetBestSize().x + 2 * side +
                                                    dipPixels(this, 2) + scroll_width);
    settings_container_->SetMinSize({minimum_width, -1});
    auto action_labels = std::make_shared<std::vector<dewarper::gui::WrappedLabel>>();
    export_label_ = std::make_unique<dewarper::gui::WrappedLabel>(export_button_);
    for (auto *button : {apply_settings_button_, export_all_button_})
        action_labels->emplace_back(button);
    actions_panel->Bind(wxEVT_SIZE, [this, actions_panel, action_labels](wxSizeEvent &event) {
        for (auto &label : *action_labels)
            label.fit(event.GetSize().x);
        export_label_->fit(event.GetSize().x);
        actions_panel->Layout();
        event.Skip();
    });
    updateDiagnosticsVisibility();
    for (const auto &[button, tab] : {std::pair<wxButton *, int>{restore_button_, 0},
                                      {restore_crop_button_, 1},
                                      {restore_export_button_, 2}})
        button->Bind(wxEVT_UPDATE_UI, [this, tab = tab](wxUpdateUIEvent &event) {
            event.Enable(canRestoreTabDefaults(tab) && !tabShowsDefaults(tab));
        });
    settings_tabs_->Bind(wxEVT_BOOKCTRL_PAGE_CHANGED, [this](wxBookCtrlEvent &event) {
        refreshEditor();
        event.Skip();
    });
}

SettingsDraft EditorFrame::settingsDraft() const {
    SettingsDraft draft;
    draft.pages = pages_setting_->GetSelection();
    draft.correction = correction_setting_->GetSelection();
    draft.music = music_setting_->GetSelection();
    draft.crinkles = crinkle_setting_->GetSelection();
    draft.orientation = orientation_setting_->GetSelection();
    draft.analysis_size = utf8(analysis_size_->canonicalValue());
    draft.height = utf8(height_setting_->canonicalValue());
    draft.scale = utf8(scale_setting_->canonicalValue());
    draft.width = utf8(width_setting_->canonicalValue());
    draft.diagnostic = diagnostic_setting_->GetValue();
    return draft;
}

SettingsDraft EditorFrame::shownImportSettings() const {
    const auto &state = document_->state;
    if (const auto *pending = selectedPendingImage())
        return pending->applied_settings.value_or(importDefaultsDraft(state.gui_state));
    if (state.images.empty())
        return settingsDraft();
    const auto &image = state.current();
    auto analysis = image.analysisOptions(image.page);
    engine::copyPagesChoice(analysis, image.document->options);
    const auto source = sourceKey(*image.document);
    using namespace copy_setting;
    for (const auto &correction : state.corrections) {
        const auto &copy = *correction.copy;
        if (correction.image != source || copy.operation != SettingsCopy::Operation::CopySettings ||
            (correction.page != image.page && correction.page != kWholeImage))
            continue;
        if (copy.copied[PageMode])
            engine::copyPagesChoice(analysis, copy.analysis);
        if (copy.copied[CorrectionType])
            analysis.correction = copy.analysis.correction;
        if (copy.copied[Music])
            analysis.music = copy.analysis.music;
        if (copy.copied[Crinkles])
            analysis.crinkled = copy.analysis.crinkled;
        if (copy.copied[AnalysisSize])
            analysis.analysis_size = copy.analysis.analysis_size;
        if (copy.copied[Orientation])
            analysis.orientation = copy.analysis.orientation;
    }
    return engine::settingsDraftOf(analysis, image.renderOptions(image.page));
}

void EditorFrame::showImportSettings(const SettingsDraft &draft) {
    analysis_size_typed_ = false;
    pages_setting_->SetSelection(draft.pages);
    correction_setting_->SetSelection(draft.correction);
    music_setting_->SetSelection(draft.music);
    crinkle_setting_->SetSelection(draft.crinkles);
    enableContentSettings();
    orientation_setting_->SetSelection(draft.orientation);
    analysis_size_->changeCanonicalValue(displayText(draft.analysis_size));
    diagnostic_setting_->SetValue(draft.diagnostic);
}

void EditorFrame::enableContentSettings() {
    engine::AnalysisOptions chosen;
    engine::setCorrectionChoice(chosen, correction_setting_->GetSelection());
    const bool automatic = engine::corrects(chosen);
    pages_setting_->Enable(automatic || pages_setting_->GetSelection() == engine::kManualPages);
    music_setting_->Enable(automatic);
    crinkle_setting_->Enable(chosen.correction == engine::Correction::Full);
}

void EditorFrame::showExportSize(const SettingsDraft &draft) {
    height_setting_->changeCanonicalValue(displayText(draft.height));
    scale_setting_->changeCanonicalValue(displayText(draft.scale));
    width_setting_->changeCanonicalValue(displayText(draft.width));
}

PendingImage *EditorFrame::selectedPendingImage() const {
    if (!displayed_page_)
        return nullptr;
    return pendingImage(sourceKey(*displayed_page_));
}

bool EditorFrame::canChangeImportSettings() {
    if (loading_project_)
        return false;
    if (selectedPendingImage())
        return !busy_;
    return !busy_ && !document_->state.images.empty();
}

bool EditorFrame::changesImportSettings(const SettingsDraft &requested) const {
    try {
        const auto shown = shownImportSettings();
        const auto analysis = draftAnalysis(requested), applied = draftAnalysis(shown);
        return !engine::samePagesChoice(analysis, applied) || analysis.music != applied.music ||
               analysis.correction != applied.correction || analysis.crinkled != applied.crinkled ||
               analysis.orientation != applied.orientation ||
               analysis.analysis_size != applied.analysis_size ||
               requested.diagnostic != shown.diagnostic;
    } catch (const std::exception &) {
        return false;
    }
}

bool EditorFrame::canChangeCropSettings() {
    if (!stateSettled())
        return false;
    if (selectedPendingImage())
        return !busy_;
    if (document_->state.images.empty() || !displayed_page_)
        return false;
    return *displayed_page_ == previewKey(document_->state.current());
}

engine::RenderOptions EditorFrame::renderOptions() const {
    const auto &state = document_->state;
    const auto rendering = state.images.empty() || selectedPendingImage()
                               ? engine::importDefaultsRendering(state.gui_state.value(
                                     "import_defaults", nlohmann::json::object()))
                               : state.current().renderOptions(state.current().page);
    return dewarper::gui::renderingWithDraft(rendering, settingsDraft());
}

wxString EditorFrame::restoreInvalidField(NumberField *control) {
    if (closing_ || updating_settings_ || !control->IsEnabled())
        return {};
    const auto text = control->canonicalValue().Strip(wxString::both);
    const auto whole_at_least = [&](int low) {
        const auto number = fieldWholeNumber(text);
        return number && *number >= low;
    };
    const auto positive_number = [&] {
        double number = 0.;
        return text.ToCDouble(&number) && std::isfinite(number) && number > 0;
    };
    const auto *pending = selectedPendingImage();
    const auto defaults =
        document_->state.gui_state.value("import_defaults", nlohmann::json::object());
    const bool have_image = !document_->state.images.empty();
    wxString restored, problem;
    if (control == analysis_size_) {
        if (whole_at_least(512))
            return {};
        const auto applied = fieldWholeNumber(displayText(shownImportSettings().analysis_size));
        restored = wxString::Format("%d", applied.value_or(defaults.value("analysis_size", 5000)));
        problem = _("The maximum analysis dimension must be at least 512.");
    } else if (control == extra_crop_margin_setting_) {
        if (dewarper::gui::signedWholeNumber(text))
            return {};
        int margin = defaults.value("extra_crop_margin", 0);
        if (pending)
            margin = pending->extra_crop_margin.value_or(margin);
        else if (have_image) {
            const auto &image = document_->state.current();
            margin = image.renderOptions(image.page).extra_crop_margin;
        }
        restored = wxString::Format("%d", margin);
        problem = _("Margin must be a whole number of pixels.");
    } else {
        ExportGeometry geometry;
        if (pending) {
            const int default_width = defaults.value("width", 0);
            geometry = pending->export_geometry.value_or(ExportGeometry{
                defaults.value("scale", 1.), defaults.value("height", 1.),
                default_width ? std::optional<int>(default_width) : std::nullopt, 0});
        } else if (have_image) {
            const auto &image = document_->state.current();
            geometry = exportGeometry(image.renderOptions(image.page));
        }
        const SettingsDraft *draft = nullptr;
        if (pending && pending->draft)
            draft = &*pending->draft;
        else if (!pending && have_image) {
            const auto found = document_->state.drafts.find(document_->state.draftKey());
            if (found != document_->state.drafts.end())
                draft = &found->second;
        }
        const auto spelled = [draft](const std::string SettingsDraft::*field, double value) {
            double parsed = 0.;
            return draft && displayText(draft->*field).ToCDouble(&parsed) && parsed == value
                       ? displayText(draft->*field)
                       : canonicalNumber(value);
        };
        if (control == scale_setting_) {
            if (positive_number())
                return {};
            restored = spelled(&SettingsDraft::scale, geometry.scale);
            problem = _("Output scale must be a number greater than 0.");
        } else if (control == height_setting_) {
            if (positive_number())
                return {};
            restored = spelled(&SettingsDraft::height, geometry.height);
            problem = _("Height ratio must be a number greater than 0.");
        } else if (control == width_setting_) {
            if (text.empty() || whole_at_least(8))
                return {};
            restored = outputWidthText(geometry.width);
            problem = _("Output width must be a whole number of at least 8, or blank.");
        } else
            return {};
    }
    forgetNumberEdit(control);
    control->changeCanonicalValue(restored);
    return sentences(problem, _("The previous value was restored."));
}

bool EditorFrame::canRestoreTabDefaults(int tab) {
    if (!stateSettled() || (busy_ && (tab != 2 || selectedPendingImage())))
        return false;
    return tab == 0 ? canChangeImportSettings() : tab == 1 ? canChangeCropSettings() : true;
}

bool EditorFrame::tabShowsDefaults(int tab) {
    const auto analysis = dewarper::gui::loadDefaultAnalysis();
    const auto rendering = dewarper::gui::appliedDefaultRendering();
    const auto &state = document_->state;
    const auto *pending = selectedPendingImage();
    const auto *image = !pending && !state.images.empty() ? &state.current() : nullptr;
    if (tab == 0)
        return pages_setting_->GetSelection() == engine::pagesChoice(analysis) &&
               correction_setting_->GetSelection() == engine::correctionChoice(analysis) &&
               music_setting_->GetSelection() == engine::contentChoice(analysis) &&
               crinkle_setting_->GetSelection() == automaticChoice(analysis.crinkled) &&
               orientation_setting_->GetSelection() == engine::orientationChoice(analysis) &&
               showsValue(analysis_size_->canonicalValue(),
                          wxString::Format("%d", analysis.analysis_size)) &&
               diagnostic_setting_->GetValue() == rendering.diagnostic &&
               state.diagnostics_directory == dewarper::gui::appliedDefaultDiagnosticsDirectory();
    if (tab == 1) {
        const int default_mode = cropModeIndex(rendering.crop);
        return dewarper::gui::cropMenuMode(crop_setting_->GetSelection()) == default_mode &&
               showsValue(extra_crop_margin_setting_->canonicalValue(),
                          wxString::Format("%d", rendering.extra_crop_margin)) &&
               shownCropBackground() == rendering.crop_background;
    }
    int turns = 0;
    if (pending && pending->export_geometry)
        turns = pending->export_geometry->quarter_turns;
    else if (image)
        turns = image->renderOptions(image->page).quarter_turns;
    return projectExportDestination(state) == dewarper::gui::loadDefaultExportDestination() &&
           state.gui_state.value("overwrite_existing", false) ==
               dewarper::gui::loadDefaultOverwriteExisting() &&
           state.gui_state.value("export_despite_warnings", false) ==
               dewarper::gui::loadDefaultExportDespiteWarnings() &&
           state.output_directory.empty() && turns == 0 &&
           showsValue(scale_setting_->canonicalValue(), canonicalNumber(rendering.scale)) &&
           showsValue(height_setting_->canonicalValue(), canonicalNumber(rendering.height)) &&
           showsValue(width_setting_->canonicalValue(), outputWidthText(rendering.width));
}

void EditorFrame::updateSettings() {
    refreshPreviewCacheFormat();
    updateSettingsControls();
    updateCustomCropFields();
    crop_tab_reset_button_->Enable(canResetCrop());
}

namespace {
wxString rotationText(int counterclockwise_turns) {
    return wxString::Format(wxS("%d°"), clockwiseRotationDegrees(counterclockwise_turns));
}
} // namespace

std::array<NumberField *, 4> EditorFrame::numberFields() const {
    return {scale_setting_, height_setting_, width_setting_, extra_crop_margin_setting_};
}

std::optional<dewarper::gui::SettingsPage> EditorFrame::numberEditPage() const {
    if (!displayed_page_)
        return std::nullopt;
    const auto &[path, frame, page] = *displayed_page_;
    const auto &state = document_->state;
    const auto *image = !state.images.empty() ? &state.current() : nullptr;
    const auto mode = image && sourceKey(*image->document) == SourceKey{path, frame}
                          ? engine::pageMode(*image->document)
                          : std::size_t{0};
    return dewarper::gui::SettingsPage{path, frame, page, mode};
}

void EditorFrame::rememberNumberEdit(NumberField *field) {
    const auto page = numberEditPage();
    if (closing_ || !page)
        return;
    const auto fields = numberFields();
    for (std::size_t i = 0; i < fields.size(); ++i)
        if (fields[i] == field)
            number_edits_.set(*page, static_cast<dewarper::gui::NumberSetting>(i),
                              field->GetValue());
}

void EditorFrame::forgetNumberEdit(NumberField *field) {
    const auto page = numberEditPage();
    if (!page)
        return;
    const auto fields = numberFields();
    for (std::size_t i = 0; i < fields.size(); ++i)
        if (fields[i] == field)
            number_edits_.erase(*page, static_cast<dewarper::gui::NumberSetting>(i));
}

void EditorFrame::restoreNumberEdits() {
    const auto page = numberEditPage();
    if (!page)
        return;
    const auto fields = numberFields();
    for (std::size_t i = 0; i < fields.size(); ++i)
        if (const auto *edit =
                number_edits_.find(*page, static_cast<dewarper::gui::NumberSetting>(i)))
            fields[i]->ChangeValue(edit->text);
}

void EditorFrame::updateSettingsControls() {
    updating_settings_ = true;
    auto &state = document_->state;
    const auto destination = projectExportDestination(state);
    for (std::size_t index = 0; index < export_destinations_.size(); ++index)
        export_destinations_[index]->SetValue(index == static_cast<std::size_t>(destination));
    output_directory_->SetPath(displayPath(state.output_directory));
    overwrite_existing_->SetValue(state.gui_state.value("overwrite_existing", false));
    export_despite_warnings_->SetValue(state.gui_state.value("export_despite_warnings", false));
    output_directory_->Enable(!loading_project_ &&
                              destination == ExportDestination::SelectedFolder);
    diagnostics_directory_->SetPath(displayPath(state.diagnostics_directory));
    if (const auto *pending = selectedPendingImage()) {
        const auto shown = shownImportSettings();
        showImportSettings(shown);
        showExportSize(pending->draft.value_or(shown));
        const auto crop = pendingCrop(state, *pending);
        crop_setting_->SetSelection(dewarper::gui::cropMenuItem(crop.choice()));
        showWholeNumber(extra_crop_margin_setting_, crop.extra_crop_margin);
        extra_crop_margin_setting_->Enable(crop_setting_->GetSelection() != 0);
        showCropBackground(crop.background);
        rotation_label_->SetLabel(
            rotationText(pending->export_geometry.value_or(ExportGeometry{}).quarter_turns));
        crop_warning_->Hide();
        crop_page_->refit();
        showMusicNote(false);
    } else if (!state.images.empty() && state.current().document) {
        auto &current = state.current();
        const auto &rendering = current.renderOptions(current.page);
        showImportSettings(shownImportSettings());
        const auto draft = state.drafts.find(state.draftKey());
        const auto typed = [&](const std::string SettingsDraft::*field, double value) {
            double number = 0.;
            return draft != state.drafts.end() &&
                           displayText(draft->second.*field).ToCDouble(&number) && number == value
                       ? displayText(draft->second.*field)
                       : canonicalNumber(value);
        };
        height_setting_->changeCanonicalValue(typed(&SettingsDraft::height, rendering.height));
        scale_setting_->changeCanonicalValue(typed(&SettingsDraft::scale, rendering.scale));
        width_setting_->changeCanonicalValue(outputWidthText(rendering.width));
        rotation_label_->SetLabel(rotationText(rendering.quarter_turns));
        crop_setting_->SetSelection(dewarper::gui::cropMenuItem(currentCrop(state).choice()));
        if (crop_editing_ &&
            (crop_editing_->custom || (crop_editing_->editor && crop_editing_->editor->changed())))
            crop_setting_->SetSelection(dewarper::gui::cropMenuItem(3));
        showWholeNumber(extra_crop_margin_setting_, rendering.extra_crop_margin);
        extra_crop_margin_setting_->Enable(crop_setting_->GetSelection() != 0);
        showCropBackground(rendering.crop_background);
        const auto preview = cached_previews_.find(previewKey(current));
        const auto crop_failure = preview == cached_previews_.end()
                                      ? std::string{}
                                      : preview->second.canvas.crop_failure_code;
        crop_warning_->SetLabel(crop_failure.empty()
                                    ? wxString()
                                    : _("No page was found to crop to; the image is not cropped."));
        crop_warning_->Show(!crop_failure.empty());
        crop_page_->refit();
        showMusicNote(
            current.document->pages[current.page].model.diagnostics.contains("music_not_found"));
    } else {
        showMusicNote(false);
    }
    restoreNumberEdits();
    updating_settings_ = false;
    refreshSidebarSelection();
}

void EditorFrame::showMusicNote(bool shown) {
    if (music_note_->IsShown() == shown)
        return;
    music_note_->Show(shown);
    import_page_->refit();
}

void EditorFrame::updateDiagnosticsVisibility() {
    const bool enabled = dewarper::gui::diagnosticsEnabled();
    for (auto *control :
         std::array<wxWindow *, 3>{diagnostic_setting_, diagnostics_label_, diagnostics_directory_})
        control->Show(enabled);
    import_page_->refit();
}

void EditorFrame::restoreTabDefaults(int tab) {
    if (!canRestoreTabDefaults(tab) || tabShowsDefaults(tab))
        return;
    const auto analysis = dewarper::gui::loadDefaultAnalysis();
    const auto rendering = dewarper::gui::appliedDefaultRendering();
    if (tab == 0) {
        const auto folder = dewarper::gui::appliedDefaultDiagnosticsDirectory();
        auto requested = shownImportSettings();
        requested.pages = engine::pagesChoice(analysis);
        requested.correction = engine::correctionChoice(analysis);
        requested.music = engine::contentChoice(analysis);
        requested.crinkles = automaticChoice(analysis.crinkled);
        requested.orientation = engine::orientationChoice(analysis);
        requested.analysis_size = std::to_string(analysis.analysis_size);
        requested.diagnostic = rendering.diagnostic;
        updating_settings_ = true;
        showImportSettings(requested);
        diagnostics_directory_->SetPath(displayPath(folder));
        updating_settings_ = false;
        if (changesImportSettings(requested)) {
            applyImportSettings(_("Restore Tab Defaults"), requested, folder);
            return;
        }
        rememberState(_("Restore Tab Defaults"));
        ++settings_revision_;
        document_->state.diagnostics_directory = folder;
        document_->Modify(true);
        refreshEditor();
        SetStatusText(_("Import defaults restored."));
    } else if (tab == 1) {
        forgetNumberEdit(extra_crop_margin_setting_);
        finishCropEditing(false);
        extra_crop_margin_setting_->changeCanonicalValue(
            wxString::Format("%d", rendering.extra_crop_margin));
        showCropBackground(rendering.crop_background);
        setCropMode(cropModeIndex(rendering.crop), _("Restore Tab Defaults"));
    } else {
        rememberState(_("Restore Tab Defaults"));
        for (auto *field : {scale_setting_, height_setting_, width_setting_})
            forgetNumberEdit(field);
        ++export_revision_;
        document_->state.gui_state["export_destination"] =
            static_cast<int>(dewarper::gui::loadDefaultExportDestination());
        document_->state.gui_state["overwrite_existing"] =
            dewarper::gui::loadDefaultOverwriteExisting();
        document_->state.gui_state["export_despite_warnings"] =
            dewarper::gui::loadDefaultExportDespiteWarnings();
        document_->state.output_directory.clear();
        scale_setting_->changeCanonicalValue(canonicalNumber(rendering.scale));
        height_setting_->changeCanonicalValue(canonicalNumber(rendering.height));
        width_setting_->changeCanonicalValue(outputWidthText(rendering.width));
        bool rotation_changed = false;
        if (auto *pending = selectedPendingImage()) {
            pending->export_geometry = exportGeometry(rendering);
            pending->draft = settingsDraft();
            rotation_changed = true;
        } else if (!document_->state.images.empty()) {
            auto &image = document_->state.current();
            auto &options = image.renderOptions(image.page);
            rotation_changed = options.quarter_turns != 0;
            options.quarter_turns = 0;
        }
        applyExportSizing(false);
        if (rotation_changed) {
            if (selectedPendingImage())
                refreshPendingPreview();
            else {
                recordExportGeometry(document_->state.current());
                refreshCropPreview();
            }
        }
        document_->Modify(true);
        updateSettings();
        refreshEditor();
        SetStatusText(_("Export defaults restored."));
    }
}

void EditorFrame::rotateExport(int turns) {
    if (!exportEditable())
        return;
    std::optional<ExportGeometry> pending_geometry;
    if (auto *pending = selectedPendingImage(); pending && !pending->export_geometry) {
        try {
            pending_geometry = exportGeometry(renderOptions());
        } catch (const std::exception &) {
            return;
        }
    }
    rememberState(turns > 0 ? _("Rotate Left") : _("Rotate Right"));
    int rotation = 0;
    if (auto *pending = selectedPendingImage()) {
        if (!pending->export_geometry)
            pending->export_geometry = pending_geometry;
        rotation = pending->export_geometry->quarter_turns =
            (pending->export_geometry->quarter_turns + turns + 4) % 4;
        ++export_revision_;
        refreshPendingPreview();
    } else {
        auto &image = document_->state.current();
        auto &rendering = image.renderOptions(image.page);
        rotation = rendering.quarter_turns = (rendering.quarter_turns + turns + 4) % 4;
        recordExportGeometry(image);
        refreshCropPreview();
    }
    document_->Modify(true);
    rotation_label_->SetLabel(rotationText(rotation));
    SetStatusText(_("Page rotation updated."));
}

void EditorFrame::recordExportGeometry(const engine::ProjectImage &image) {
    export_geometry_changes_[cropModeKey(image, image.page)] = {
        ++export_revision_, exportGeometry(image.renderOptions(image.page))};
}

void EditorFrame::applyExportSizing(bool remember) {
    if (closing_ || updating_settings_ || !exportEditable())
        return;
    const auto sizing = dewarper::gui::OutputSizing::parse(scale_setting_->canonicalValue(),
                                                           height_setting_->canonicalValue(),
                                                           width_setting_->canonicalValue());
    if (!sizing)
        return;
    const auto scale = sizing->scale, height = sizing->height;
    const auto width = sizing->width;
    export_sizing_timer_.Stop();
    for (auto *field : {scale_setting_, height_setting_, width_setting_})
        forgetNumberEdit(field);
    const auto size_change = [&](const ExportGeometry &before) -> wxString {
        const int changed =
            int(before.scale != scale) + int(before.height != height) + int(before.width != width);
        return changed != 1              ? _("Export Size Change")
               : before.scale != scale   ? _("Output Scale Change")
               : before.height != height ? _("Height Ratio Change")
                                         : _("Output Width Change");
    };
    if (auto *pending = selectedPendingImage()) {
        auto geometry = pending->export_geometry.value_or(ExportGeometry{});
        if (geometry.scale == scale && geometry.height == height && geometry.width == width &&
            pending->draft &&
            displayText(pending->draft->scale) == scale_setting_->canonicalValue() &&
            displayText(pending->draft->height) == height_setting_->canonicalValue() &&
            displayText(pending->draft->width) == width_setting_->canonicalValue())
            return;
        if (remember)
            rememberState(size_change(geometry));
        geometry.scale = scale;
        geometry.height = height;
        geometry.width = width;
        pending->export_geometry = geometry;
        pending->draft = settingsDraft();
        ++export_revision_;
        document_->Modify(true);
        refreshPendingPreview();
        return;
    }
    auto &image = document_->state.current();
    auto &rendering = image.renderOptions(image.page);
    const bool changed_size =
        rendering.scale != scale || rendering.height != height || rendering.width != width;
    const auto key = document_->state.draftKey();
    const auto existing = document_->state.drafts.find(key);
    const bool changed_text =
        existing == document_->state.drafts.end()
            ? scale_setting_->canonicalValue() != canonicalNumber(rendering.scale) ||
                  height_setting_->canonicalValue() != canonicalNumber(rendering.height) ||
                  width_setting_->canonicalValue() != outputWidthText(rendering.width)
            : displayText(existing->second.scale) != scale_setting_->canonicalValue() ||
                  displayText(existing->second.height) != height_setting_->canonicalValue() ||
                  displayText(existing->second.width) != width_setting_->canonicalValue();
    if (!changed_size && !changed_text)
        return;
    if (remember)
        rememberState(size_change(exportGeometry(rendering)));
    rendering.scale = scale;
    rendering.height = height;
    rendering.width = width;
    auto &draft = document_->state.drafts.try_emplace(key, settingsDraft()).first->second;
    draft.scale = utf8(scale_setting_->canonicalValue());
    draft.height = utf8(height_setting_->canonicalValue());
    draft.width = utf8(width_setting_->canonicalValue());
    recordExportGeometry(image);
    document_->Modify(true);
    if (changed_size) {
        SetStatusText(_("Export size updated."));
        refreshCropPreview();
    }
}

void EditorFrame::importSettingChanged(int control_id) {
    if (closing_ || updating_settings_)
        return;
    auto requested = shownImportSettings();
    wxString action;
    if (control_id == pages_setting_->GetId()) {
        requested.pages = pages_setting_->GetSelection();
        action = _("Page Configuration Mode Change");
    } else if (control_id == correction_setting_->GetId()) {
        requested.correction = correction_setting_->GetSelection();
        action = _("Correction Type Change");
    } else if (control_id == music_setting_->GetId()) {
        requested.music = music_setting_->GetSelection();
        action = _("Content Type Change");
    } else if (control_id == crinkle_setting_->GetId()) {
        requested.crinkles = crinkle_setting_->GetSelection();
        action = _("Crinkle Correction Change");
    } else if (control_id == orientation_setting_->GetId()) {
        requested.orientation = orientation_setting_->GetSelection();
        action = _("Orientation Change");
    } else if (control_id == analysis_size_->GetId()) {
        requested.analysis_size = utf8(analysis_size_->canonicalValue());
        action = _("Analysis Dimension Change");
    } else if (control_id == diagnostic_setting_->GetId()) {
        requested.diagnostic = diagnostic_setting_->GetValue();
        action = _("Diagnostic Image Change");
    } else
        return;
    applyImportSettings(action, requested);
}

void EditorFrame::enterAnalysisSize() {
    if (!std::exchange(analysis_size_typed_, false) || closing_ || updating_settings_ ||
        !analysis_size_->IsEnabled())
        return;
    if (const auto problem = restoreInvalidField(analysis_size_); !problem.empty()) {
        showProblem(problem);
        return;
    }
    importSettingChanged(analysis_size_->GetId());
}

void EditorFrame::correctWithSettings(const engine::ProjectImage &image,
                                      const engine::AnalysisOptions &analysis,
                                      const copy_setting::Fields &fields, bool delete_boundary) {
    const auto source = sourceKey(*image.document);
    auto copy = std::make_shared<SettingsCopy>();
    copy->import = true;
    copy->analysis = analysis;
    copy->copied = fields;
    copy->delete_boundary = delete_boundary;
    auto &corrections = document_->state.corrections;
    auto replaced = std::find_if(
        corrections.begin(), corrections.end(), [&](const PendingCorrection &correction) {
            if (correction.image != source || !correction.copy->import)
                return false;
            const auto chosen = correction.copy->chosen.find(source);
            return correction.page == image.page ||
                   (correction.page == kWholeImage && chosen != correction.copy->chosen.end() &&
                    chosen->second.count(image.page));
        });
    if (replaced != corrections.end()) {
        for (std::size_t field = 0; field < copy->copied.size(); ++field)
            copy->copied[field] = copy->copied[field] || replaced->copy->copied[field];
        copy->delete_boundary = copy->delete_boundary || replaced->copy->delete_boundary;
    }
    const bool whole =
        copy->copied[copy_setting::PageMode] || copy->copied[copy_setting::Orientation];
    PendingCorrection correction{dewarper::gui::newCorrectionId(), source,
                                 whole ? kWholeImage : image.page, copy};
    copy->chosen[source].insert(image.page);
    if (replaced != corrections.end())
        *replaced = std::move(correction);
    else
        corrections.push_back(std::move(correction));
    reconcileCorrections();
}

void EditorFrame::applyImportSettings(const wxString &action, const SettingsDraft &requested,
                                      const std::optional<fs::path> &diagnostics_directory) {
    if (!canChangeImportSettings() || !changesImportSettings(requested))
        return;
    finishCropEditing(true);
    try {
        const auto analysis = draftAnalysis(requested);
        if (auto *pending = selectedPendingImage()) {
            const auto source = pending->key();
            failed_imports_.erase(source);
            rememberState(action);
            ++settings_revision_;
            pending->applied_settings =
                withImportSettings(pending->draft.value_or(shownImportSettings()), requested);
            pending->draft.reset();
            if (diagnostics_directory)
                document_->state.diagnostics_directory = *diagnostics_directory;
            tasks_.removeIf([&](const dewarper::gui::Task &task) {
                return task.kind == dewarper::gui::TaskKind::Correction &&
                       task.source == source.first && task.frame == source.second;
            });
            document_->Modify(true);
            tasks_.add(urgentImportTask(*pending));
            queueImports();
            updateSettings();
            SetStatusText(_("The image will be corrected with the new import settings."));
            return;
        }
        using namespace copy_setting;
        const auto shown = shownImportSettings();
        const auto applied = draftAnalysis(shown);
        copy_setting::Fields fields{};
        fields[PageMode] = !engine::samePagesChoice(analysis, applied);
        fields[CorrectionType] = analysis.correction != applied.correction;
        fields[Music] = analysis.music != applied.music;
        fields[Crinkles] = analysis.crinkled != applied.crinkled;
        fields[AnalysisSize] = analysis.analysis_size != applied.analysis_size;
        fields[Orientation] = analysis.orientation != applied.orientation;
        const bool diagnostic = requested.diagnostic != shown.diagnostic;
        rememberState(action);
        ++settings_revision_;
        auto &state = document_->state;
        auto &image = state.current();
        if (diagnostic)
            image.renderOptions(image.page).diagnostic = requested.diagnostic;
        if (diagnostics_directory)
            state.diagnostics_directory = *diagnostics_directory;
        if (std::any_of(fields.begin(), fields.end(), [](bool field) { return field; }))
            correctWithSettings(image, analysis, fields);
        document_->Modify(true);
        if (diagnostic)
            refreshCropPreview();
        updateSettings();
        refreshEditor();
        SetStatusText(fields[PageMode]
                          ? _("The page configuration mode will change once the image is "
                              "corrected again.")
                          : _("The page will be corrected again with the new import "
                              "settings."));
    } catch (const std::exception &error) {
        showError(engine::describe(error));
        updateSettings();
    }
}

void EditorFrame::selectPageMode() {
    if (canChangeImportSettings())
        importSettingChanged(pages_setting_->GetId());
}
} // namespace dewarper::app
