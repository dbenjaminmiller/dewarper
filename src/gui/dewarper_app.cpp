#include "application.hpp"
#include "about_window.hpp"
#include "app_menus.hpp"
#include "app_previews.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "concurrent_images.hpp"
#include "default_settings.hpp"
#include "desktop_integration.hpp"
#include "editor_frame.hpp"
#include "macos_window.hpp"
#include "preferences_window.hpp"
#include "preview_disk_store.hpp"
#include "project_document.hpp"
#include "project_recovery.hpp"
#include "project_writer.hpp"
#include "settings_flush.hpp"
#include "system_memory.hpp"
#include "translations.hpp"
#if DEWARPER_UPDATER
#include "updater.hpp"
#endif
#include "window_icons.hpp"
#include "dewarper/export_policy.hpp"
#include "dewarper/image_io.hpp"
#include "dewarper/orientation.hpp"
#include "dewarper/pipeline.hpp"

#include <wx/wx.h>
#include <wx/artprov.h>
#include <wx/config.h>
#include <wx/docview.h>
#include <wx/evtloop.h>
#include <wx/filedlg.h>
#include <wx/filename.h>
#include <wx/msgdlg.h>
#include <wx/stdpaths.h>
#ifdef __WXGTK__
#include <langinfo.h>
#endif

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <system_error>
#include <utility>
#include <vector>

namespace dewarper::app {
std::optional<std::size_t> recentProjectIndex(const wxDocManager &manager, const wxString &file) {
    for (std::size_t index = 0; index < manager.GetHistoryFilesCount(); ++index)
        if (wxFileName(manager.GetHistoryFile(index)).SameAs(wxFileName(file)))
            return index;
    return std::nullopt;
}

void registerRecentMenu(wxMenu *menu, wxWindow *owner) {
    application().registerRecentMenu(menu, owner);
}
void unregisterRecentMenu(wxMenu *menu) { application().unregisterRecentMenu(menu); }

namespace {
class DocumentManager final : public wxDocManager {
  public:
    void AddFileToHistory(const wxString &file) override {
        wxDocManager::AddFileToHistory(file);
        application().recentProjectsChanged();
    }
};
} // namespace

#ifdef __WXOSX__
int DewarperApp::FilterEvent(wxEvent &event) {
    if (event.GetEventType() != wxEVT_MENU ||
        (event.GetId() != wxID_CLOSE && event.GetId() != kCloseIntro))
        return Event_Skip;
    auto *menu = wxDynamicCast(event.GetEventObject(), wxMenu);
    wxTopLevelWindow *key_window = activeWindow();
    if (!menu || !key_window)
        return Event_Skip;
    wxWindow *menu_owner = menu->GetWindow();
    if (menu_owner && wxGetTopLevelParent(menu_owner) == key_window)
        return Event_Skip;
    auto *dialog = wxDynamicCast(key_window, wxDialog);
    if (dialog && dialog->GetModality() != wxDIALOG_MODALITY_NONE)
        return Event_Skip;
    key_window->Close();
    return Event_Processed;
}
#endif

namespace {
constexpr const char *kRecentProjectsGroup = "/RecentProjects";

void loadRecentProjects(wxDocManager &manager) {
    auto *config = wxConfigBase::Get();
    const auto previous_path = config->GetPath();
    config->SetPath(kRecentProjectsGroup);
    manager.FileHistoryLoad(*config);
    config->SetPath(previous_path);
}

void saveRecentProjects(wxDocManager &manager) {
    auto *config = wxConfigBase::Get();
    const auto previous_path = config->GetPath();
    config->DeleteGroup(kRecentProjectsGroup);
    config->SetPath(kRecentProjectsGroup);
    manager.FileHistorySave(*config);
    config->SetPath(previous_path);
    config->Flush();
}

fs::path temporaryPreviewsFolder() {
#if wxCHECK_VERSION(3, 1, 0)
    const auto caches = wxStandardPaths::Get().GetUserDir(wxStandardPaths::Dir_Cache);
#else
    wxString caches;
    if (!wxGetEnv("XDG_CACHE_HOME", &caches))
        caches = wxGetHomeDir() + "/.cache";
#endif
    return filePath(caches) / "Dewarper" / "Previews";
}
} // namespace

DewarperApp::DewarperApp() {
    dewarper::keepLargeBlocksMapped();
#ifdef __WXGTK__
    const char *locale = std::setlocale(LC_CTYPE, "");
    if (!locale || std::strcmp(nl_langinfo(CODESET), "UTF-8") != 0)
        for (const char *name : {"C.UTF-8", "C.utf8", "en_US.UTF-8"})
            if (std::setlocale(LC_CTYPE, name))
                break;
#endif
}

bool DewarperApp::OnInit() {
    SetAppName("Dewarper");
    SetVendorName("Dewarper");
#ifdef __WXGTK__
    dewarper::gui::nameAfterDesktopEntry();
#endif
    wxArrayString inputs;
    for (int index = 1; index < argc; ++index) {
        wxFileName file(argv[index]);
        file.MakeAbsolute();
        inputs.Add(file.GetFullPath());
    }
#ifndef __WXOSX__
    instance_ = std::make_unique<dewarper::gui::SingleInstance>();
    if (instance_->handOver(inputs)) {
#if wxCHECK_VERSION(3, 2, 7)
        SetErrorExitCode(EXIT_SUCCESS);
#endif
        return false;
    }
    instance_->serve([this](const wxArrayString &files, const wxString &activation) {
        CallAfter([this, files, activation] { openFromAnotherCopy(files, activation); });
    });
#endif
    dewarper::gui::setUpTranslations();
    dewarper::gui::upgradeOrientationDefault();
    dewarper::gui::upgradeContentDefault();
#if defined(__WXMSW__) && wxCHECK_VERSION(3, 3, 0)
    SetAppearance(Appearance::System);
#endif
    recovery_.open();
    const auto previews = temporaryPreviewsFolder();
    dewarper::gui::PreviewDiskStore::useTemporaryFolder(previews);
    jobs_.launch(std::make_shared<dewarper::gui::WorkerChannel>(this), [previews] {
        std::error_code unknown;
        for (const auto &folder : {previews, fs::temp_directory_path(unknown)})
            dewarper::gui::PreviewDiskStore::removeAbandoned(folder);
    });
    engine::raiseOpenFileLimit();
    wxInitAllImageHandlers();
    engine::setPixelMemoryBudget(dewarper::gui::pixelMemoryBudget());
    jobs_.setImagesAtOnce(dewarper::gui::loadSimultaneousImages());
    readGpuPreferences();
    engine::prepareCrops(true);
    cached_image_format_preference = cachedImageFormat();
    apply_dewarping_preference = wxConfigBase::Get()->ReadBool(kApplyDewarpingKey, false);
    synthesize_paper_preference = dewarper::gui::synthesizePaperExpansion();
    preview_cache_alongside_preference =
        wxConfigBase::Get()->ReadBool(kPreviewCacheAlongsideKey, true);
#ifdef __WXOSX__
    SetExitOnFrameDelete(false);
    wxMenuBar::SetAutoWindowMenu(false);
#endif
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { showIntroWindow(); }, kShowIntro);
    Bind(wxEVT_MENU, [](wxCommandEvent &) { dewarper::gui::showHelp(); }, wxID_HELP);
    Bind(
        wxEVT_MENU,
        [](wxCommandEvent &) {
            if (auto *window = activeWindow())
                window->Iconize();
        },
        wxID_ICONIZE_FRAME);
    Bind(
        wxEVT_MENU,
        [](wxCommandEvent &) {
            if (auto *window = activeWindow())
                window->Maximize(!window->IsMaximized());
        },
        kWindowZoom);
    Bind(
        wxEVT_MENU,
        [](wxCommandEvent &) {
            for (auto *entry : wxTopLevelWindows) {
                if (entry->IsShown())
                    entry->Raise();
            }
        },
        kBringToFront);
    manager_ = std::make_unique<DocumentManager>();
    new wxDocTemplate(manager_.get(), "Dewarper document", "*.dewarper", "", "dewarper",
                      "Dewarper document", "Dewarper view", CLASSINFO(DewarperDocument),
                      CLASSINFO(DewarperView));
    loadRecentProjects(*manager_);
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &event) {
            openRecent(static_cast<std::size_t>(event.GetId() - kRecentFirst));
        },
        kRecentFirst, kRecentFirst + kRecentLimit - 1);
    Bind(wxEVT_MENU, [this](wxCommandEvent &) { clearRecentProjects(); }, kClearRecent);
    Bind(wxEVT_ACTIVATE_APP, [this](wxActivateEvent &event) {
        event.Skip();
        if (!event.GetActive() || !manager_)
            return;
        refreshDisplayNames();
        for (auto *entry : manager_->GetDocuments())
            if (auto *frame = static_cast<DewarperDocument *>(entry)->editor())
                frame->checkMissingSources();
    });
    for (int id : {kRecentMenu, kClearRecent})
        Bind(
            wxEVT_UPDATE_UI,
            [this](wxUpdateUIEvent &event) {
                const bool any = manager_ && manager_->GetHistoryFilesCount() > 0;
#ifdef __WXOSX__
                event.Enable(any || event.GetId() == kRecentMenu);
#else
                event.Enable(any);
#endif
            },
            id);
    parent_ = new wxDocParentFrame(manager_.get(), nullptr, wxID_ANY, "Dewarper", wxDefaultPosition,
                                   wxDefaultSize,
                                   wxDEFAULT_FRAME_STYLE & ~(wxRESIZE_BORDER | wxMAXIMIZE_BOX));
    dewarper::gui::disableNativeTabbing(parent_);
#ifndef __WXOSX__
    parent_->SetIcons(dewarper::gui::applicationIcons());
#endif
    parent_->SetMenuBar(makeIntroductionMenu(parent_));
    const auto close_enabled = [this] {
#ifdef __WXOSX__
        if (activeWindow())
            return true;
#endif
        return parent_ && parent_->IsShown();
    };
    const auto bind_menu_commands = [this, close_enabled](wxEvtHandler &handler) {
        handler.Bind(wxEVT_MENU, [this](wxCommandEvent &) { newProject(); }, kNewProject);
        handler.Bind(wxEVT_MENU, [this](wxCommandEvent &) { openDialog(); }, kOpenDocuments);
        handler.Bind(
            wxEVT_UPDATE_UI,
            [close_enabled](wxUpdateUIEvent &event) { event.Enable(close_enabled()); },
            kCloseIntro);
        handler.Bind(wxEVT_MENU, [this](wxCommandEvent &) { showAbout(parent_); }, wxID_ABOUT);
        handler.Bind(
            wxEVT_MENU, [this](wxCommandEvent &) { showPreferences(parent_); }, wxID_PREFERENCES);
        handler.Bind(wxEVT_MENU, [this](wxCommandEvent &) { requestQuit(); }, wxID_EXIT);
#if DEWARPER_UPDATER
        handler.Bind(
            wxEVT_MENU, [](wxCommandEvent &) { dewarper::gui::updates::checkNow(); },
            kCheckForUpdates);
        handler.Bind(
            wxEVT_UPDATE_UI,
            [](wxUpdateUIEvent &event) { event.Enable(dewarper::gui::updates::canCheck()); },
            kCheckForUpdates);
#endif
    };
    bind_menu_commands(*parent_);
    bindWindowCloseShortcut(parent_, kCloseIntro);
#ifdef __WXOSX__
    auto *common_menu = makeIntroductionMenu(nullptr);
    wxMenuBar::MacSetCommonMenuBar(common_menu);
    common_menu->MacInstallMenuBar();
    dewarper::gui::followMenuBarWindowMenu();
    bind_menu_commands(*this);
    Bind(
        wxEVT_MENU,
        [this](wxCommandEvent &) {
            if (parent_)
                parent_->Close();
        },
        kCloseIntro);
#endif
    makeIntroWindow();
    parent_->SetDropTarget(new FileDropTarget);
#ifndef __WXOSX__
    Bind(wxEVT_QUERY_END_SESSION, [this](wxCloseEvent &event) {
        if (event.CanVeto() && wxEventLoopBase::GetActive() != GetMainLoop()) {
            event.Veto();
            return;
        }
        if (!closeAllDocuments() && event.CanVeto())
            event.Veto();
    });
#endif
    parent_->Bind(wxEVT_CLOSE_WINDOW, [this](wxCloseEvent &event) {
#ifdef __WXOSX__
        const bool keep_application_open = true;
#else
        const bool keep_application_open = !manager_->GetDocuments().IsEmpty();
#endif
        if (event.CanVeto() && keep_application_open) {
            parent_->Hide();
            event.Veto();
        } else
            event.Skip();
    });
    SetTopWindow(parent_);
    parent_->Show(welcomeAtLaunch());
    openFiles(inputs);
#ifndef __WXOSX__
    if (!welcomeAtLaunch() && manager_->GetDocuments().IsEmpty()) {
        if (inputs.IsEmpty())
            newProject();
        else
            parent_->Show();
    }
#endif
    CallAfter([this] { offerRecovery(); });
#if DEWARPER_UPDATER
    CallAfter([] { dewarper::gui::updates::start(); });
#endif
    return true;
}

void DewarperApp::offerRecovery() {
    if (!recovery_.active() || !manager_)
        return;
    const auto recoveries = recovery_.abandoned();
    if (recoveries.empty())
        return;
    std::vector<wxString> quoted;
    for (std::size_t index = 0; index < recoveries.size() && index < 3; ++index)
        quoted.push_back(wxString::Format(
            _(L"“%s”"), displayText(recoveredName(recoveries[index].name).text())));
    const auto more = recoveries.size() - quoted.size();
    wxString names = quoted[0];
    if (more)
        names =
            wxString::Format(wxPLURAL("%s, %s, %s and %zu more", "%s, %s, %s and %zu more", more),
                             quoted[0], quoted[1], quoted[2], more);
    else if (quoted.size() == 3)
        names = wxString::Format(_("%s, %s and %s"), quoted[0], quoted[1], quoted[2]);
    else if (quoted.size() == 2)
        names = wxString::Format(_("%s and %s"), quoted[0], quoted[1]);
#ifdef __WXOSX__
    wxMessageDialog alert(nullptr,
                          _("The last time you opened Dewarper, it unexpectedly quit while "
                            "projects had unsaved changes."),
                          "Dewarper", wxYES_NO | wxYES_DEFAULT | wxICON_NONE);
    alert.SetExtendedMessage(
        wxString::Format(_("Do you want to restore the unsaved changes of %s?"), names));
    alert.SetYesNoLabels(_("Restore"), _(L"Don’t Restore"));
#elif defined(__WXMSW__)
    wxMessageDialog alert(nullptr, _("Dewarper closed unexpectedly the last time it was used."),
                          "Dewarper", wxYES_NO | wxYES_DEFAULT | wxICON_WARNING);
    alert.SetExtendedMessage(wxString::Format(
        _("Do you want to recover the unsaved changes of %s? Changes you don't recover are "
          "discarded."),
        names));
    alert.SetYesNoLabels(_("&Recover"), _("&Discard"));
#else
    wxMessageDialog alert(nullptr, _("Recover unsaved changes?"), "Dewarper",
                          wxYES_NO | wxYES_DEFAULT | wxICON_QUESTION);
    alert.SetExtendedMessage(wxString::Format(
        _("Dewarper closed unexpectedly, and the unsaved changes of %s were not saved. Changes "
          "you don't recover are discarded."),
        names));
    alert.SetYesNoLabels(_("&Recover"), _("&Discard"));
#endif
    std::vector<fs::path> kept;
    if (alert.ShowModal() == wxID_YES)
        kept = restore(recoveries);
    recovery_.discardAbandoned(kept);
}

std::vector<fs::path> DewarperApp::restore(const std::vector<dewarper::gui::Recovery> &recoveries) {
    std::vector<fs::path> kept;
    for (const auto &recovery : recoveries) {
        if (auto *twin = recovery.original.empty()
                             ? nullptr
                             : manager_->FindDocumentByPath(displayPath(recovery.original));
            twin && (twin->IsModified() || !manager_->CloseDocument(twin))) {
            kept.push_back(recovery.file.parent_path());
            continue;
        }
        auto *document = dynamic_cast<DewarperDocument *>(manager_->CreateDocument("", wxDOC_NEW));
        auto *frame = document ? document->editor() : nullptr;
        if (!frame) {
            kept.push_back(recovery.file.parent_path());
            continue;
        }
        const auto &target = frame->recoveryFile();
        std::error_code error;
        std::filesystem::rename(recovery.file, target, error);
        if (error) {
            error.clear();
            std::filesystem::copy_file(recovery.file, target,
                                       std::filesystem::copy_options::overwrite_existing, error);
        }
        if (error) {
            kept.push_back(recovery.file.parent_path());
            document->Modify(false);
            document->DeleteAllViews();
            continue;
        }
        try {
            auto described = target;
            engine::writeFileWhole(
                described.replace_extension(".json"),
                dewarper::gui::recoveryAbout(recovery.original, recovery.name).dump());
        } catch (const std::exception &) {
        }
        frame->openRecovered(target, recovery.original, recovery.name);
    }
    if (parent_)
        parent_->Hide();
    return kept;
}

void DewarperApp::registerRecentMenu(wxMenu *menu, wxWindow *owner) {
    recent_menus_.push_back({menu, owner, owner != nullptr});
    rebuildRecentMenus();
}

void DewarperApp::unregisterRecentMenu(wxMenu *menu) {
    recent_menus_.erase(
        std::remove_if(recent_menus_.begin(), recent_menus_.end(),
                       [menu](const RecentMenu &entry) { return entry.menu == menu; }),
        recent_menus_.end());
}

void DewarperApp::rebuildRecentMenus() {
    const std::size_t count =
        manager_ ? std::min<std::size_t>(manager_->GetHistoryFilesCount(), kRecentLimit) : 0;
    wxArrayString names;
    for (std::size_t index = 0; index < count; ++index)
        names.Add(displayName(filePath(manager_->GetHistoryFile(index))));
    recent_menus_.erase(
        std::remove_if(recent_menus_.begin(), recent_menus_.end(),
                       [](const RecentMenu &entry) { return entry.owned && !entry.owner; }),
        recent_menus_.end());
    for (const auto &entry : recent_menus_) {
        auto *menu = entry.menu;
        while (menu->GetMenuItemCount())
            menu->Destroy(menu->FindItemByPosition(0));
        for (std::size_t index = 0; index < count; ++index) {
            auto label = names[index];
            label.Replace("&", "&&");
#ifndef __WXOSX__
            label = wxString::Format("&%d %s", static_cast<int>(index + 1), label);
#endif
            menu->Append(kRecentFirst + static_cast<int>(index), label,
                         manager_->GetHistoryFile(index));
        }
#ifdef __WXOSX__
        if (count)
            menu->AppendSeparator();
        menu->Append(kClearRecent, _("Clear Menu"));
#endif
    }
    if (!intro_recent_list_)
        return;
#ifndef __WXMSW__
    const auto home = wxGetHomeDir();
#endif
    std::vector<RecentProject> projects;
    for (std::size_t index = 0; index < count; ++index) {
        const auto path = manager_->GetHistoryFile(index);
        RecentProject project{path, names[index], wxFileName(path).GetPath()};
#ifndef __WXMSW__
        if (project.folder == home || project.folder.StartsWith(home + "/"))
            project.folder = "~" + project.folder.Mid(home.length());
#endif
        projects.push_back(project);
    }
    const bool unchanged = projects.size() == recent_projects_.size() &&
                           std::equal(projects.begin(), projects.end(), recent_projects_.begin(),
                                      [](const RecentProject &first, const RecentProject &second) {
                                          return first.path == second.path &&
                                                 first.name == second.name &&
                                                 first.folder == second.folder;
                                      });
    if (!unchanged) {
        for (auto &project : projects) {
#ifdef __WXOSX__
            project.icon = dewarper::gui::fileIconBitmap(project.path, 32);
#else
            project.icon = wxArtProvider::GetBitmap(wxART_NORMAL_FILE, wxART_OTHER,
                                                    dipSize(intro_recent_list_, 32, 32));
#endif
        }
        recent_projects_ = std::move(projects);
        intro_recent_list_->DeleteAllItems();
        for (const auto &project : recent_projects_) {
            wxVector<wxVariant> row;
            row.push_back(wxVariant(project.name + "\n" + project.folder));
            intro_recent_list_->AppendItem(row);
        }
    }
    intro_recent_list_->Show(count > 0);
    intro_recent_list_->GetContainingSizer()->Show(intro_no_recent_sizer_, count == 0);
    if (count && !unchanged) {
        intro_recent_list_->SelectRow(0);
        if ((parent_ && parent_->IsShown()) || manager_->GetDocuments().IsEmpty())
            intro_recent_list_->SetFocus();
    }
    intro_recent_list_->GetParent()->Layout();
}

void DewarperApp::recentProjectsChanged() {
    if (!manager_)
        return;
    saveRecentProjects(*manager_);
    rebuildRecentMenus();
}

void DewarperApp::refreshDisplayNames() {
    forgetDisplayNames();
    if (!manager_)
        return;
    for (auto *document : manager_->GetDocuments())
        if (auto *view = static_cast<wxDocument *>(document)->GetFirstView()) {
            view->OnChangeFilename();
            if (auto *frame = dynamic_cast<EditorFrame *>(view->GetFrame()))
                frame->followDisplayNames();
        }
    rebuildRecentMenus();
}

void DewarperApp::openRecent(std::size_t index) {
    if (!manager_ || index >= manager_->GetHistoryFilesCount())
        return;
    const auto path = manager_->GetHistoryFile(index);
    if (!wxFileName::FileExists(path)) {
        manager_->RemoveFileFromHistory(index);
        recentProjectsChanged();
        showStatus(wxString::Format(_(L"“%s” could not be found, so it was removed from the "
                                      L"recent projects."),
                                    displayName(filePath(path))));
        return;
    }
    wxArrayString files;
    files.Add(path);
    openFiles(files);
}

void DewarperApp::clearRecentProjects() {
    if (!manager_)
        return;
    while (manager_->GetHistoryFilesCount())
        manager_->RemoveFileFromHistory(0);
    recentProjectsChanged();
}

void DewarperApp::watchDiagnosticsPreference(wxWindow *window, std::function<void()> refresh) {
    diagnostics_watchers_.emplace_back(window, std::move(refresh));
}

void DewarperApp::projectClosed() {
    jobs_.afterRunningJobs([] {
        try {
            previewCache().forgetGoneDocuments();
        } catch (...) {
        }
        engine::releaseIdlePixels();
        engine::releaseIdleRecognizers();
        dewarper::gui::returnFreedMemory();
    });
}

void DewarperApp::exportProgressChanged() {
    std::set<const EditorFrame *> exporting;
    if (manager_)
        for (auto *entry : manager_->GetDocuments())
            if (auto *frame = static_cast<DewarperDocument *>(entry)->editor())
                if (const auto progress = frame->exportProgress()) {
                    exporting.insert(frame);
                    export_session_[frame] = {progress->done, progress->total};
                }
    if (exporting.empty())
        export_session_.clear();
    std::optional<double> fraction;
    std::size_t done = 0, total = 0;
    for (auto &[frame, images] : export_session_) {
        if (!exporting.count(frame))
            images.first = images.second;
        done += images.first;
        total += images.second;
        fraction = 0.;
    }
    if (fraction && total)
        fraction = static_cast<double>(done) / static_cast<double>(total);
    const auto thousandths = [](const std::optional<double> &value) {
        return value ? std::optional<long>(std::lround(*value * 1000)) : std::nullopt;
    };
    if (thousandths(fraction) == thousandths(shown_export_progress_))
        return;
    shown_export_progress_ = fraction;
    dewarper::gui::showApplicationProgress(fraction);
}

void DewarperApp::paperPreferenceChanged() {
    synthesize_paper_preference = dewarper::gui::synthesizePaperExpansion();
    if (manager_)
        for (auto *entry : manager_->GetDocuments())
            if (auto *frame = static_cast<DewarperDocument *>(entry)->editor())
                frame->renderPagesAgain();
}

void DewarperApp::dewarpingPreferenceChanged() {
    const bool immediately = wxConfigBase::Get()->ReadBool(kApplyDewarpingKey, false);
    if (immediately && manager_)
        for (auto *entry : manager_->GetDocuments())
            if (auto *frame = static_cast<DewarperDocument *>(entry)->editor())
                frame->applyChanges();
    apply_dewarping_preference = immediately;
}

void DewarperApp::previewCachePreferenceChanged() {
    cached_image_format_preference = cachedImageFormat();
    preview_cache_alongside_preference =
        wxConfigBase::Get()->ReadBool(kPreviewCacheAlongsideKey, true);
    if (manager_)
        for (auto *entry : manager_->GetDocuments())
            if (auto *frame = static_cast<DewarperDocument *>(entry)->editor())
                frame->followPreviewCachePreference();
}

void DewarperApp::diagnosticsPreferenceChanged() {
    if (manager_)
        for (auto *entry : manager_->GetDocuments())
            if (auto *frame = static_cast<DewarperDocument *>(entry)->editor())
                frame->updateDiagnosticsVisibility();
    diagnostics_watchers_.erase(std::remove_if(diagnostics_watchers_.begin(),
                                               diagnostics_watchers_.end(),
                                               [](const auto &watcher) { return !watcher.first; }),
                                diagnostics_watchers_.end());
    for (const auto &watcher : diagnostics_watchers_)
        watcher.second();
}

void DewarperApp::requestQuit() {
    if (!closeAllDocuments())
        return;
    if (parent_)
        parent_->Destroy();
    parent_ = nullptr;
    ExitMainLoop();
}

bool DewarperApp::closeAllDocuments() {
    if (closing_all_ || !manager_)
        return false;
    struct Review {
        DewarperApp &app;
        ~Review() {
            if (!app.quit_when_saved_)
                app.forgetQuitReview();
        }
    } review{*this};
    const auto shows_sheet = [](DewarperDocument &document) {
        if (!document.presenting_dialog)
            return false;
        if (auto *frame = document.editor())
            frame->Raise();
        return true;
    };
    for (auto *entry : manager_->GetDocuments())
        if (shows_sheet(*static_cast<DewarperDocument *>(entry)))
            return false;
    closing_all_ = true;
    struct Reset {
        DewarperApp &app;
        ~Reset() {
            app.closing_all_ = false;
            app.closing_document_ = nullptr;
        }
    } reset{*this};
#ifdef __WXOSX__
    if (!quit_reviewed_) {
        if (!reviewUnsavedChanges())
            return false;
        quit_reviewed_ = true;
    }
#endif
    while (!manager_->GetDocuments().IsEmpty()) {
        auto *document =
            static_cast<DewarperDocument *>(manager_->GetDocuments().GetFirst()->GetData());
        if (shows_sheet(*document))
            return false;
        closing_document_ = document;
        if (!manager_->CloseDocument(document, false) ||
            manager_->GetDocuments().Member(document)) {
            if (auto *frame = document->editor(); frame && frame->saving())
                quit_when_saved_ = true;
            return false;
        }
    }
    return true;
}

#ifdef __WXMSW__
void DewarperApp::closeForUpdate(std::function<void(bool closed)> answer) {
    update_answer_ = std::move(answer);
    if (!closePreferences())
        continueUpdate();
}

void DewarperApp::preferencesClosed() {
    CallAfter([this] {
        if (update_answer_)
            continueUpdate();
    });
}

void DewarperApp::continueUpdate() {
    const bool modal = wxEventLoopBase::GetActive() != GetMainLoop();
    const bool closed = !modal && closeAllDocuments();
    if (closed || !quit_when_saved_)
        std::exchange(update_answer_, nullptr)(closed);
}
#endif

void DewarperApp::saveEnded(bool saved) {
    if (!quit_when_saved_)
        return;
    if (!saved) {
        quit_when_saved_ = false;
        forgetQuitReview();
#ifdef __WXMSW__
        if (update_answer_)
            std::exchange(update_answer_, nullptr)(false);
#endif
        return;
    }
    if (manager_)
        for (auto *entry : manager_->GetDocuments())
            if (auto *frame = static_cast<DewarperDocument *>(entry)->editor();
                frame && frame->saving())
                return;
    quit_when_saved_ = false;
    CallAfter([this] {
#ifdef __WXMSW__
        if (update_answer_) {
            continueUpdate();
            return;
        }
#endif
        requestQuit();
    });
}

void DewarperApp::forgetQuitReview() {
    quit_reviewed_ = false;
    if (manager_)
        for (auto *entry : manager_->GetDocuments())
            static_cast<DewarperDocument *>(entry)->discard_changes = false;
}

int DewarperApp::OnExit() {
    dewarper::gui::shutdownNotifications();
#if DEWARPER_UPDATER
    dewarper::gui::updates::stop();
#endif
#ifdef __WXOSX__
    preferences_.reset();
#endif
    dewarper::gui::closeSettingsFlush();
    jobs_.shutdown();
    manager_.reset();
    if (shown_export_progress_)
        dewarper::gui::showApplicationProgress(std::nullopt);
    dewarper::gui::ProjectWriter::waitForAll();
    recovery_.close();
    const int code = wxApp::OnExit();
    if (!jobs_.waitUntilIdle(std::chrono::milliseconds(500))) {
        engine::removeExportStages();
        std::fflush(nullptr);
        std::_Exit(EXIT_SUCCESS);
    }
    engine::stopCropPreparation();
    engine::stopGpu();
    return code;
}

void DewarperApp::openFile(const wxString &filename) {
    if (manager_->CreateDocument(filename, 0) && parent_)
        parent_->Hide();
}

void DewarperApp::newProject() { manager_->CreateDocument("", wxDOC_NEW); }

void DewarperApp::openFiles(const wxArrayString &files) {
    wxArrayString images;
    for (const auto &given : files) {
        wxFileName file(given);
        file.MakeAbsolute();
        const auto filename = file.GetFullPath();
        if (openedAsProject(filePath(filename)))
            openFile(filename);
        else
            images.Add(filename);
    }
    if (images.empty())
        return;
    auto *document = dynamic_cast<DewarperDocument *>(manager_->CreateDocument("", wxDOC_NEW));
    if (!document || !document->editor())
        return;
    document->editor()->addImages(images);
}

void DewarperApp::openFilesInto(EditorFrame *frame, const wxArrayString &files) {
    wxArrayString images, projects;
    for (const auto &filename : files)
        (openedAsProject(filePath(filename)) ? projects : images).Add(filename);
    if (!images.empty()) {
        frame->addImages(images);
        for (const auto &project : projects)
            openFile(project);
        return;
    }
    const wxRect place = frame->GetRect();
    for (std::size_t index = 0; index < projects.size(); ++index) {
        auto *document =
            dynamic_cast<DewarperDocument *>(manager_->CreateDocument(projects[index], 0));
        if (index == 0 && document && document->editor() && document->editor() != frame) {
            document->editor()->SetSize(place);
            frame->Close();
        }
    }
    if (parent_)
        parent_->Hide();
}

void DewarperApp::openDialog(wxWindow *owner) {
#ifdef __WXOSX__
    wxUnusedVar(owner);
    bool presenting = false;
    if (const auto paths = dewarper::gui::chooseOpenFiles(
            nullptr, presenting, _("Open Photographs or Dewarper Projects"), wxString()))
        openFiles(*paths);
#else
    wxFileDialog dialog(owner ? owner : parent_, _("Open Photographs or Dewarper Projects"), "", "",
                        openFilesFilter(), wxFD_OPEN | wxFD_FILE_MUST_EXIST | wxFD_MULTIPLE);
    if (dialog.ShowModal() != wxID_OK)
        return;
    wxArrayString paths;
    dialog.GetPaths(paths);
    openFiles(paths);
#endif
}

#ifndef __WXOSX__
void DewarperApp::openFromAnotherCopy(const wxArrayString &files, const wxString &activation) {
    openFiles(files);
    wxTopLevelWindow *window = parent_;
    if (auto *document = dynamic_cast<DewarperDocument *>(manager_->GetCurrentDocument());
        document && document->editor())
        window = document->editor();
    dewarper::gui::bringToFront(window, activation);
}
#endif

#ifdef __WXOSX__
void DewarperApp::MacReopenApp() {
    wxTopLevelWindow *minimized = nullptr;
    for (auto *entry : wxTopLevelWindows) {
        auto *window = dynamic_cast<wxTopLevelWindow *>(entry);
        if (!window || !window->IsShown())
            continue;
        if (!window->IsIconized())
            return;
        if (!minimized)
            minimized = window;
    }
    for (auto *entry : manager_->GetDocuments()) {
        auto *frame = static_cast<DewarperDocument *>(entry)->editor();
        if (frame && frame->IsShown() && frame->IsIconized()) {
            minimized = frame;
            break;
        }
    }
    if (minimized) {
        minimized->Iconize(false);
        minimized->Raise();
    } else if (welcomeAtLaunch())
        showIntroWindow();
    else
        newProject();
}

void DewarperApp::MacNewFile() {
    if (!welcomeAtLaunch() && manager_->GetDocuments().IsEmpty())
        newProject();
}

void DewarperApp::MacOpenFiles(const wxArrayString &files) { openFiles(files); }

bool DewarperApp::OSXOnShouldTerminate() {
    return !wxDialog::OSXHasModalDialogsOpen() && closeAllDocuments();
}

bool DewarperApp::reviewUnsavedChanges() {
    std::size_t modified = 0;
    for (auto *entry : manager_->GetDocuments())
        if (static_cast<wxDocument *>(entry)->IsModified())
            ++modified;
    if (modified < 2)
        return true;
    wxMessageDialog alert(
        nullptr,
        wxString::Format(wxPLURAL("You have %d Dewarper documents with unsaved changes. "
                                  "Do you want to review these changes before quitting?",
                                  "You have %d Dewarper documents with unsaved changes. "
                                  "Do you want to review these changes before quitting?",
                                  modified),
                         static_cast<int>(modified)),
        "Dewarper", wxYES_NO | wxCANCEL | wxICON_NONE);
    alert.SetExtendedMessage(
        _(L"If you don’t review your documents, all your changes will be lost."));
    alert.SetYesNoCancelLabels(_(L"Review Changes…"), _("Discard Changes"), _("Cancel"));
    switch (alert.ShowModal()) {
    case wxID_YES:
        return true;
    case wxID_NO:
        for (auto *entry : manager_->GetDocuments())
            static_cast<DewarperDocument *>(entry)->discard_changes = true;
        return true;
    default:
        return false;
    }
}
#endif
} // namespace dewarper::app

wxIMPLEMENT_APP(dewarper::app::DewarperApp);
