#include "preferences_window.hpp"
#include "accessibility.hpp"
#include "app_previews.hpp"
#include "app_widgets.hpp"
#include "application.hpp"
#include "background_job.hpp"
#include "concurrent_images.hpp"
#include "default_settings.hpp"
#include "macos_window.hpp"
#include "settings_cache.hpp"
#include "spin_keys.hpp"
#include "system_colours.hpp"
#if DEWARPER_UPDATER
#include "updater.hpp"
#endif
#include "dewarper/pipeline.hpp"

#include <wx/wx.h>
#include <wx/bookctrl.h>
#include <wx/config.h>
#include <wx/datetime.h>
#include <wx/display.h>
#include <wx/notebook.h>
#include <wx/preferences.h>
#include <wx/spinctrl.h>

#include <algorithm>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

namespace dewarper::app {
namespace {
wxString preferencesTitle() {
#ifdef __WXOSX__
    return dewarper::gui::usesSettingsLabel() ? _("Settings") : _("Preferences");
#elif defined(__WXGTK__)
    return _("Preferences");
#else
    return _("Options");
#endif
}

struct PaneSpacing {
    int margin, flag_gap, group_gap, label_gap;
};

PaneSpacing paneSpacing(const wxWindow *page) {
#ifdef __WXOSX__
    return {dipPixels(page, 20), dipPixels(page, 6), dipPixels(page, 16), dipPixels(page, 8)};
#else
    return {dipPixels(page, 12), dipPixels(page, 7), dipPixels(page, 14), dipPixels(page, 8)};
#endif
}

auto flagAdder(wxWindow *page, wxSizer *layout) {
    return
        [page, layout](const char *key, bool fallback, const wxString &label, void (*changed)()) {
            auto *flag = new wxCheckBox(page, wxID_ANY, label);
            flag->SetValue(wxConfigBase::Get()->ReadBool(key, fallback));
            flag->Bind(wxEVT_CHECKBOX, [flag, key, changed](wxCommandEvent &) {
                wxConfigBase::Get()->Write(key, flag->GetValue());
                wxConfigBase::Get()->Flush();
                dewarper::gui::settingsChanged();
                if (changed)
                    changed();
            });
            layout->Add(flag, 0, wxTOP, layout->IsEmpty() ? 0 : paneSpacing(page).flag_gap);
        };
}

#ifdef __WXOSX__
void refitPage(wxPanel *page) {
    page->Layout();
    page->InvalidateBestSize();
    if (page->IsShown()) {
        page->Fit();
        if (auto *window = wxGetTopLevelParent(page))
            window->SetClientSize(page->GetSize());
    }
}
#else
wxRect workArea(const wxWindow *window) {
    const int screen = window ? wxDisplay::GetFromWindow(window) : wxNOT_FOUND;
    return wxDisplay(screen == wxNOT_FOUND ? 0 : screen).GetClientArea();
}

void refitPreferencesDialog(wxDialog &dialog) {
    const auto work_area = workArea(&dialog);
    const wxSize available(std::max(1, work_area.width), std::max(1, work_area.height));
    const auto whole = dialog.ClientToWindowSize(dialog.GetSizer()->CalcMin());
    dialog.SetMinSize({std::min(whole.x, available.x), dialog.GetMinSize().y});
    auto size = dialog.GetSize();
    size.IncTo({std::min(whole.x, available.x), std::min(whole.y, available.y)});
    if (size != dialog.GetSize()) {
        const auto position = dialog.GetPosition();
        const wxPoint last(work_area.x + available.x - size.x, work_area.y + available.y - size.y);
        dialog.SetSize(std::max(work_area.x, std::min(position.x, last.x)),
                       std::max(work_area.y, std::min(position.y, last.y)), size.x, size.y);
    }
    dialog.Layout();
}

void refitPage(PreferencesPage *page) {
    page->InvalidateBestSize();
    page->FitInside();
    if (auto *dialog = dynamic_cast<wxDialog *>(wxGetTopLevelParent(page)))
        refitPreferencesDialog(*dialog);
}
#endif

wxWindow *createGeneralPreferences(wxWindow *parent) {
#ifdef __WXOSX__
    auto *page = new wxPanel(parent);
#else
    auto *page = new PreferencesPage(parent);
#endif
    auto *layout = new wxBoxSizer(wxVERTICAL);
    const auto spacing = paneSpacing(page);
    const auto add_flag = flagAdder(page, layout);
    add_flag("ShowIntroWindowOnStartup", true, _("Show &welcome window at launch"), nullptr);
    add_flag("ContinueFromLastOpenImage", true,
             _("&Continue from last open image in saved project"), nullptr);
    add_flag(dewarper::gui::kSynthesizePaperKey, true,
             _("&Synthesize paper expansion for crop margin"),
             [] { application().paperPreferenceChanged(); });
    add_flag(kKeepViewKey, false, _("&Keep zoom and position across pages"), nullptr);
    add_flag(dewarper::gui::kIgnoreTiffThumbnailsKey, true, _("Ignore TIFF &thumbnails"), nullptr);
    add_flag(kApplyDewarpingKey, false, buttonLabel(_("Apply control point changes &immediately")),
             [] { application().dewarpingPreferenceChanged(); });
    add_flag(kPreviewCacheAlongsideKey, true,
             buttonLabel(_("Store image preview c&ache alongside project")),
             [] { application().previewCachePreferenceChanged(); });
    add_flag(kClearCacheAfterExportKey, true,
             buttonLabel(_("Clear cache on close after s&uccessful export of all images")),
             nullptr);
    add_flag("EnableDiagnostics", false, _("Enable &diagnostics"),
             [] { application().diagnosticsPreferenceChanged(); });
    auto *simultaneous_row = new wxBoxSizer(wxHORIZONTAL);
    simultaneous_row->Add(
        new wxStaticText(page, wxID_ANY, _("&Number of images to process simultaneously:")), 0,
        wxALIGN_CENTER_VERTICAL | wxRIGHT, spacing.label_gap);
    auto *simultaneous = new wxSpinCtrl(page, wxID_ANY, wxEmptyString, wxDefaultPosition,
                                        wxDefaultSize, wxSP_ARROW_KEYS | wxTE_PROCESS_ENTER, 1,
                                        static_cast<int>(dewarper::gui::kMaximumSimultaneousImages),
                                        dewarper::gui::loadSimultaneousImages());
    simultaneous->SetInitialSize(
        simultaneous->GetSizeFromTextSize(simultaneous->GetTextExtent("0000").x));
#ifdef __WXOSX__
    dewarper::gui::enableSpinArrowKeys(simultaneous);
#endif
    dewarper::gui::setAccessibleName(simultaneous, _("Number of images to process simultaneously"));
    const auto save_simultaneous = [simultaneous] {
        wxConfigBase::Get()->Write(dewarper::gui::kSimultaneousImagesKey,
                                   static_cast<long>(simultaneous->GetValue()));
        wxConfigBase::Get()->Flush();
        dewarper::gui::settingsChanged();
        application().jobs().setImagesAtOnce(dewarper::gui::loadSimultaneousImages());
    };
    const auto simultaneous_changed = [save_simultaneous](wxCommandEvent &event) {
        save_simultaneous();
        event.Skip();
    };
    simultaneous->Bind(wxEVT_SPINCTRL, simultaneous_changed);
    simultaneous->Bind(wxEVT_TEXT, simultaneous_changed);
    simultaneous->Bind(wxEVT_TEXT_ENTER, [simultaneous, save_simultaneous](wxCommandEvent &) {
        dewarper::gui::commitSpinText(simultaneous);
        save_simultaneous();
        simultaneous->SetSelection(-1, -1);
    });
    simultaneous_row->Add(simultaneous, 0, wxALIGN_CENTER_VERTICAL);
    layout->Add(simultaneous_row, 0, wxTOP, spacing.group_gap);
    auto *format_row = new wxBoxSizer(wxHORIZONTAL);
    format_row->Add(new wxStaticText(page, wxID_ANY, buttonLabel(_("Cached image &format"))), 0,
                    wxALIGN_CENTER_VERTICAL | wxRIGHT, spacing.label_gap);
    const auto jpeg = [](int quality) { return wxString::Format(_("JPEG (%d%%)"), quality); };
    const wxString formats[] = {"PNG", jpeg(100), jpeg(90), jpeg(80), jpeg(60)};
    auto *format = new wxChoice(page, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                                static_cast<int>(std::size(formats)), formats);
    dewarper::gui::setAccessibleName(format, _("Cached image format"));
    format->SetSelection(static_cast<int>(cachedImageFormat()));
    format->Bind(wxEVT_CHOICE, [format](wxCommandEvent &) {
        wxConfigBase::Get()->Write(kCachedImageFormatKey,
                                   static_cast<long>(format->GetSelection()));
        wxConfigBase::Get()->Flush();
        dewarper::gui::settingsChanged();
        application().previewCachePreferenceChanged();
    });
    format_row->Add(format, 0, wxALIGN_CENTER_VERTICAL);
    layout->Add(format_row, 0, wxTOP, spacing.group_gap);
    auto *inset = new wxBoxSizer(wxVERTICAL);
    inset->Add(layout, 1, wxEXPAND | wxALL, spacing.margin);
    page->SetSizer(inset);
#ifndef __WXOSX__
    page->FitInside();
#endif
    return page;
}

wxWindow *createDefaultPreferences(wxWindow *parent,
                                   dewarper::gui::DefaultSettingsActions *actions = nullptr) {
#ifdef __WXOSX__
    auto *page = new wxPanel(parent);
#else
    auto *page = new PreferencesPage(parent);
#endif
    auto *layout = new wxBoxSizer(wxVERTICAL);
    const auto controls = dewarper::gui::appendDefaultSettingsControls(page, layout);
    if (actions)
        *actions = controls;
    const auto refresh = controls.refresh_diagnostics;
    page->SetSizer(layout);
#ifdef __WXOSX__
    application().watchDiagnosticsPreference(page, [page, refresh] {
        refresh();
        refitPage(page);
    });
#else
    page->FitInside();
    application().watchDiagnosticsPreference(page, [page, refresh] {
        refresh();
        page->InvalidateBestSize();
        page->FitInside();
    });
#endif
    return page;
}

class GpuMenu final : public wxChoice {
  public:
    explicit GpuMenu(wxWindow *parent) : wxChoice(parent, wxID_ANY) {
        Disable();
        Bind(wxEVT_CHOICE, [this](wxCommandEvent &) { choose(); });
    }
    void show(std::vector<engine::ListedGpu> gpus) {
        gpus_ = std::move(gpus);
        Clear();
        for (const auto &gpu : gpus_)
            Append(wxString::FromUTF8(gpu.name.c_str()));
        if (gpus_.empty())
            Append(wxGETTEXT_IN_CONTEXT("GPU", "None"));
        shown_ = gpus_.empty() ? 0 : engine::chosenGpu(gpus_, preferredGpu());
        SetSelection(shown_);
        Enable(!gpus_.empty());
    }

  private:
    void choose() {
        if (GetSelection() == shown_)
            return;
        shown_ = GetSelection();
        const auto &gpu = gpus_[shown_];
        auto *config = wxConfigBase::Get();
        if (gpu.rank == 0)
            config->DeleteEntry(kGpuKey);
        else
            config->Write(kGpuKey, wxString::FromUTF8(gpu.id.c_str()));
        config->Flush();
        dewarper::gui::settingsChanged();
        readGpuPreferences();
    }
    std::vector<engine::ListedGpu> gpus_;
    int shown_ = wxNOT_FOUND;
};

#if DEWARPER_UPDATER
wxString lastCheckText() {
    namespace updates = dewarper::gui::updates;
    const auto checked = updates::lastCheck();
    if (!checked)
        return _("Last checked: never");
    const wxDateTime time(*checked);
    return wxString::Format(_("Last checked: %s %s"), time.FormatDate(), time.FormatTime());
}
#endif
} // namespace

wxWindow *createGpuPreferences(wxWindow *parent) {
#ifdef __WXOSX__
    auto *page = new wxPanel(parent);
#else
    auto *page = new PreferencesPage(parent);
#endif
    const auto spacing = paneSpacing(page);
    auto *layout = new wxBoxSizer(wxVERTICAL);
    const auto add_flag = flagAdder(page, layout);
    add_flag(kGpuPreviewsKey, true, _("Use GPU acceleration for &previews"), readGpuPreferences);
    add_flag(kGpuCorrectionsKey, true, _("Use GPU acceleration for co&rrections"),
             readGpuPreferences);
    add_flag(kGpuExportsKey, true, _("Use GPU acceleration for &exports"), readGpuPreferences);
    auto *row = new wxBoxSizer(wxHORIZONTAL);
    auto *label = new wxStaticText(page, wxID_ANY, _("&GPU:"));
    label->Disable();
    row->Add(label, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, spacing.label_gap);
    auto *menu = new GpuMenu(page);
    dewarper::gui::setAccessibleName(menu, _("GPU"));
    row->Add(menu, 0, wxALIGN_CENTER_VERTICAL);
    layout->Add(row, 0, wxTOP, spacing.group_gap);
    auto *inset = new wxBoxSizer(wxVERTICAL);
    inset->Add(layout, 1, wxEXPAND | wxALL, spacing.margin);
    page->SetSizer(inset);
#ifndef __WXOSX__
    page->FitInside();
#endif
    page->Bind(wxEVT_THREAD, [page, label, menu](wxThreadEvent &event) {
        menu->show(event.GetPayload<std::vector<engine::ListedGpu>>());
        label->Enable(menu->IsEnabled());
        refitPage(page);
    });
    const auto channel = std::make_shared<dewarper::gui::WorkerChannel>(page);
    page->Bind(wxEVT_DESTROY, [channel](wxWindowDestroyEvent &event) {
        channel->disconnect();
        event.Skip();
    });
    application().jobs().launch(channel, [channel] {
        auto listed = std::make_unique<wxThreadEvent>();
        listed->SetPayload(engine::listGpus());
        channel->post(std::move(listed));
    });
    return page;
}

#if DEWARPER_UPDATER
wxWindow *createUpdatePreferences(wxWindow *parent) {
    namespace updates = dewarper::gui::updates;
#ifdef __WXOSX__
    auto *page = new wxPanel(parent);
#else
    auto *page = new PreferencesPage(parent);
#endif
    const auto spacing = paneSpacing(page);
    const bool ready = updates::configured();
    auto *layout = new wxBoxSizer(wxVERTICAL);
    if (!ready) {
        auto *note =
            new wxStaticText(page, wxID_ANY,
                             updates::availability() == updates::Availability::NeedsNewerSystem
                                 ? _("Updates need macOS 12 or later.")
                                 : _(L"Updates aren’t set up in this build of Dewarper."));
#ifdef __WXOSX__
        note->SetFont(note->GetFont().Smaller());
        dewarper::gui::useSecondaryText(note);
#endif
        layout->Add(note);
        layout->AddSpacer(spacing.group_gap);
    }
    auto *checks = new wxCheckBox(page, wxID_ANY, _("Check for updates &automatically"));
    layout->Add(checks);
#ifdef __WXOSX__
    const int indent = checks->GetBestSize().x - checks->GetTextExtent(checks->GetLabelText()).x;
#else
    const int indent = dipPixels(page, 18);
#endif
    auto *interval_row = new wxBoxSizer(wxHORIZONTAL);
    auto *frequency = new wxStaticText(page, wxID_ANY, _("&Frequency:"));
    interval_row->Add(frequency, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, spacing.label_gap);
    const wxString intervals[] = {_("Hourly"), _("Daily"), _("Weekly"), _("Monthly")};
    auto *interval = new wxChoice(page, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                                  static_cast<int>(std::size(intervals)), intervals);
    dewarper::gui::setAccessibleName(interval, _("How often to check for updates"));
    interval_row->Add(interval, 0, wxALIGN_CENTER_VERTICAL);
    auto *dependents = new wxBoxSizer(wxVERTICAL);
    dependents->Add(interval_row);
#ifdef __WXOSX__
    auto *downloads =
        new wxCheckBox(page, wxID_ANY, _("Automatically &download and install updates"));
    dependents->Add(downloads, 0, wxTOP, spacing.flag_gap);
    downloads->Bind(wxEVT_CHECKBOX, [](wxCommandEvent &event) {
        updates::setAutomaticDownloads(event.IsChecked());
    });
    downloads->Bind(wxEVT_UPDATE_UI, [ready](wxUpdateUIEvent &event) {
        event.Enable(ready && updates::automaticChecks());
        event.Check(ready && updates::automaticDownloads());
    });
#endif
    layout->AddSpacer(spacing.flag_gap);
    layout->Add(dependents, 0, wxLEFT, indent);
    auto *prereleases = new wxCheckBox(page, wxID_ANY, _("Include &pre-release versions"));
    layout->Add(prereleases, 0, wxTOP, spacing.flag_gap);
    auto *check_row = new wxBoxSizer(wxHORIZONTAL);
    auto *check = new wxButton(page, wxID_ANY, buttonLabel(_("Check &Now")));
    check_row->Add(check, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, spacing.label_gap);
    auto *last = new wxStaticText(page, wxID_ANY, lastCheckText());
    dewarper::gui::useSecondaryText(last);
    const wxDateTime widest(30, wxDateTime::Sep, 2026, 23, 59, 59);
    const auto widest_text =
        wxString::Format(_("Last checked: %s %s"), widest.FormatDate(), widest.FormatTime());
    last->SetMinSize({last->GetTextExtent(widest_text).x, -1});
    check_row->Add(last, 0, wxALIGN_CENTER_VERTICAL);
    layout->Add(check_row, 0, wxTOP, spacing.group_gap);
    checks->Bind(wxEVT_CHECKBOX,
                 [](wxCommandEvent &event) { updates::setAutomaticChecks(event.IsChecked()); });
    interval->Bind(wxEVT_CHOICE, [](wxCommandEvent &event) {
        updates::setCheckInterval(static_cast<updates::Interval>(event.GetSelection()));
    });
    prereleases->Bind(wxEVT_CHECKBOX,
                      [](wxCommandEvent &event) { updates::setPrereleases(event.IsChecked()); });
    check->Bind(wxEVT_BUTTON, [](wxCommandEvent &) { updates::checkNow(); });
    checks->Bind(wxEVT_UPDATE_UI, [ready](wxUpdateUIEvent &event) {
        event.Enable(ready);
        event.Check(ready && updates::automaticChecks());
    });
    frequency->Bind(wxEVT_UPDATE_UI, [ready](wxUpdateUIEvent &event) {
        event.Enable(ready && updates::automaticChecks());
    });
    interval->Bind(wxEVT_UPDATE_UI, [ready, interval](wxUpdateUIEvent &event) {
        event.Enable(ready && updates::automaticChecks());
        const int selection = static_cast<int>(updates::checkInterval());
        if (interval->GetSelection() != selection)
            interval->SetSelection(selection);
    });
    prereleases->Bind(wxEVT_UPDATE_UI, [ready](wxUpdateUIEvent &event) {
        event.Enable(ready);
        event.Check(ready && updates::prereleases());
    });
    check->Bind(wxEVT_UPDATE_UI, [](wxUpdateUIEvent &event) { event.Enable(updates::canCheck()); });
    last->Bind(wxEVT_UPDATE_UI, [last, ready](wxUpdateUIEvent &event) {
        event.Enable(ready);
        const auto text = lastCheckText();
        if (last->GetLabel() != text)
            last->SetLabel(text);
    });
    interval->SetSelection(static_cast<int>(updates::checkInterval()));
    auto *inset = new wxBoxSizer(wxVERTICAL);
    inset->Add(layout, 1, wxEXPAND | wxALL, spacing.margin);
    page->SetSizer(inset);
#ifndef __WXOSX__
    page->FitInside();
#endif
    return page;
}
#endif

namespace {
#ifdef __WXOSX__
class GeneralPreferencesPage final : public wxStockPreferencesPage {
  public:
    GeneralPreferencesPage() : wxStockPreferencesPage(Kind_General) {}
    wxWindow *CreateWindow(wxWindow *parent) override {
        if (auto *window = dynamic_cast<wxTopLevelWindow *>(parent)) {
            dewarper::gui::disableNativeTabbing(window);
            bindWindowCloseShortcut(window);
        }
        return createGeneralPreferences(parent);
    }
};

class DefaultPreferencesPage final : public wxStockPreferencesPage {
  public:
    DefaultPreferencesPage() : wxStockPreferencesPage(Kind_Advanced) {}
    wxString GetName() const override { return _("Defaults"); }
    wxBitmapBundle GetIcon() const override {
        const auto icon = dewarper::gui::systemSymbolIcon("doc", GetName());
        return icon.IsOk() ? icon : wxStockPreferencesPage::GetIcon();
    }
    wxWindow *CreateWindow(wxWindow *parent) override { return createDefaultPreferences(parent); }
};

class GpuPreferencesPage final : public wxStockPreferencesPage {
  public:
    GpuPreferencesPage() : wxStockPreferencesPage(Kind_Advanced) {}
    wxString GetName() const override { return _("GPU Acceleration"); }
    wxBitmapBundle GetIcon() const override {
        const auto icon = dewarper::gui::systemSymbolIcon("cpu", GetName());
        return icon.IsOk() ? icon : wxStockPreferencesPage::GetIcon();
    }
    wxWindow *CreateWindow(wxWindow *parent) override { return createGpuPreferences(parent); }
};

#if DEWARPER_UPDATER
class UpdatePreferencesPage final : public wxPreferencesPage {
  public:
    wxString GetName() const override { return _("Updates"); }
    wxBitmapBundle GetIcon() const override {
        return dewarper::gui::systemSymbolIcon("arrow.triangle.2.circlepath", GetName());
    }
    wxWindow *CreateWindow(wxWindow *parent) override { return createUpdatePreferences(parent); }
};
#endif
#endif
} // namespace

#ifndef __WXOSX__
void fitPreferencesDialog(wxDialog &dialog, const wxRect &work_area, wxWindow *parent) {
    dialog.SetClientSize(dialog.GetSizer()->CalcMin());
    const auto natural = dialog.GetSize();
    const wxSize available(std::max(1, work_area.width), std::max(1, work_area.height));
    dialog.SetMinSize(
        {std::min(natural.x, available.x), std::min(dipPixels(&dialog, 240), available.y)});
    const wxSize size(std::min(natural.x, available.x), std::min(natural.y, available.y));
    dialog.SetSize(size);
    const auto anchor = parent && parent->IsShown() ? parent->GetScreenRect() : work_area;
    const wxPoint center(anchor.x + anchor.width / 2, anchor.y + anchor.height / 2);
    dialog.Move(std::clamp(center.x - size.x / 2, work_area.x, work_area.x + available.x - size.x),
                std::clamp(center.y - size.y / 2, work_area.y, work_area.y + available.y - size.y));
    dialog.Layout();
}

std::unique_ptr<wxDialog> createPreferencesDialog(wxWindow *parent) {
    auto dialog =
        std::make_unique<wxDialog>(parent, wxID_ANY, preferencesTitle(), wxDefaultPosition,
                                   wxDefaultSize, wxDEFAULT_DIALOG_STYLE | wxRESIZE_BORDER);
    auto *layout = new wxBoxSizer(wxVERTICAL);
    auto *tabs = new wxNotebook(dialog.get(), wxID_ANY);
    tabs->AddPage(createGeneralPreferences(tabs), _("General"));
    dewarper::gui::DefaultSettingsActions defaults;
    auto *defaults_page = createDefaultPreferences(tabs, &defaults);
    tabs->AddPage(defaults_page, _("Defaults"));
    if (engine::gpuSupported())
        tabs->AddPage(createGpuPreferences(tabs), _("GPU Acceleration"));
#if DEWARPER_UPDATER
    tabs->AddPage(createUpdatePreferences(tabs), _("Updates"));
#endif
    const int margin = dipPixels(dialog.get(), 12);
    layout->Add(tabs, 1, wxEXPAND | wxALL, margin);
    auto *footer = new wxBoxSizer(wxHORIZONTAL);
    footer->AddStretchSpacer();
    auto *reset = new wxButton(dialog.get(), wxID_ANY, buttonLabel(_("Reset Defaul&ts")));
    reset->Bind(wxEVT_BUTTON,
                [reset_defaults = defaults.reset](wxCommandEvent &) { reset_defaults(); });
    footer->Add(reset, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT | wxRESERVE_SPACE_EVEN_IF_HIDDEN,
                dipPixels(dialog.get(), 8));
    auto *buttons = dialog->CreateStdDialogButtonSizer(wxCLOSE);
    plainDialogButtons(dialog.get());
    footer->Add(buttons, 0, wxALIGN_CENTER_VERTICAL);
    layout->Add(footer, 0, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, margin);
    reset->Show(tabs->GetCurrentPage() == defaults_page);
    tabs->Bind(wxEVT_NOTEBOOK_PAGE_CHANGED,
               [tabs, reset, defaults_page, window = dialog.get()](wxBookCtrlEvent &event) {
                   reset->Show(tabs->GetCurrentPage() == defaults_page);
                   window->Layout();
                   event.Skip();
               });
    dialog->SetAffirmativeId(wxID_NONE);
    dialog->SetEscapeId(wxID_CLOSE);
    dialog->SetSizer(layout);
    fitPreferencesDialog(*dialog, workArea(parent), parent);
    application().watchDiagnosticsPreference(
        dialog.get(), [window = dialog.get()] { refitPreferencesDialog(*window); });
    return dialog;
}
#endif

#ifdef __WXMSW__
namespace {
wxDialog *open_preferences = nullptr;
}

bool closePreferences() {
    if (!open_preferences)
        return false;
    std::exchange(open_preferences, nullptr)->EndModal(wxID_CLOSE);
    return true;
}
#endif

void showPreferences(wxWindow *parent) {
#ifdef __WXOSX__
    (void)parent;
    application().showPreferencesWindow();
#elif defined(__WXMSW__)
    {
        const auto dialog = createPreferencesDialog(parent);
        open_preferences = dialog.get();
        dialog->ShowModal();
        open_preferences = nullptr;
    }
    application().preferencesClosed();
#else
    createPreferencesDialog(parent)->ShowModal();
#endif
}

#ifdef __WXOSX__
void DewarperApp::showPreferencesWindow() {
    if (!preferences_) {
        preferences_ = std::make_unique<wxPreferencesEditor>(preferencesTitle());
        preferences_->AddPage(new GeneralPreferencesPage);
        preferences_->AddPage(new DefaultPreferencesPage);
        if (engine::gpuSupported())
            preferences_->AddPage(new GpuPreferencesPage);
#if DEWARPER_UPDATER
        preferences_->AddPage(new UpdatePreferencesPage);
#endif
    }
    preferences_->Show(nullptr);
}
#endif
} // namespace dewarper::app
