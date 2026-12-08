#pragma once

#include "app_namespace.hpp"
#include "background_job.hpp"
#include "project_recovery.hpp"
#ifndef __WXOSX__
#include "single_instance.hpp"
#endif
#include "dewarper/concurrency.hpp"

#include <wx/app.h>
#include <wx/bitmap.h>
#include <wx/config.h>
#include <wx/dataview.h>
#include <wx/docview.h>
#include <wx/menu.h>
#include <wx/preferences.h>
#include <wx/sizer.h>
#include <wx/stattext.h>
#include <wx/weakref.h>

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace dewarper::app {
class EditorFrame;

struct RecentProject {
    wxString path, name, folder;
    wxBitmap icon;
};

class DewarperApp final : public wxApp {
  public:
    DewarperApp();
    bool OnInit() override;
    int OnExit() override;
#ifdef __WXOSX__
    int FilterEvent(wxEvent &event) override;
#endif
    void newProject();
    void openFile(const wxString &filename);
    void openFiles(const wxArrayString &files);
    void openFilesInto(EditorFrame *frame, const wxArrayString &files);
    void requestQuit();
    bool closeAllDocuments();
#ifdef __WXMSW__
    void closeForUpdate(std::function<void(bool closed)> answer);
    void preferencesClosed();
#endif
    void saveEnded(bool saved);
    bool quitWhenSaved() const { return quit_when_saved_; }
    bool closingAll() const { return closing_all_; }
    const wxDocument *closingDocument() const { return closing_document_; }
    void showIntroWindow();
    static bool welcomeAtLaunch() {
        return wxConfigBase::Get()->ReadBool("ShowIntroWindowOnStartup", true);
    }
    void openDialog(wxWindow *owner = nullptr);
#ifdef __WXOSX__
    void MacOpenFiles(const wxArrayString &files) override;
    void MacReopenApp() override;
    void MacNewFile() override;
    bool OSXOnShouldTerminate() override;
#endif
    wxDocManager *manager() const { return manager_.get(); }
    wxDocParentFrame *parentFrame() const { return parent_; }
    dewarper::gui::BackgroundJobs &jobs() { return jobs_; }
    dewarper::gui::RecoverySession &recovery() { return recovery_; }
    void registerRecentMenu(wxMenu *menu, wxWindow *owner);
    void unregisterRecentMenu(wxMenu *menu);
    void recentProjectsChanged();
    void refreshDisplayNames();
    void diagnosticsPreferenceChanged();
    void exportProgressChanged();
    void projectClosed();
    void paperPreferenceChanged();
    void dewarpingPreferenceChanged();
    void previewCachePreferenceChanged();
    void watchDiagnosticsPreference(wxWindow *window, std::function<void()> refresh);
#ifdef __WXOSX__
    void showPreferencesWindow();
    void showAboutWindow();
    void showAcknowledgmentsWindow();
#endif

  private:
    void makeIntroWindow();
    void rebuildRecentMenus();
    void openRecent(std::size_t index);
    void clearRecentProjects();
    void showStatus(const wxString &message);
#ifdef __WXOSX__
    bool reviewUnsavedChanges();
#else
    void openFromAnotherCopy(const wxArrayString &files, const wxString &activation);
    std::unique_ptr<dewarper::gui::SingleInstance> instance_;
#endif
    bool closing_all_ = false;
    const wxDocument *closing_document_ = nullptr;
    bool quit_when_saved_ = false;
#ifdef __WXMSW__
    void continueUpdate();
    std::function<void(bool)> update_answer_;
#endif
    bool quit_reviewed_ = false;
    void forgetQuitReview();
    struct RecentMenu {
        wxMenu *menu;
        wxWeakRef<wxWindow> owner;
        bool owned;
    };
    std::vector<RecentMenu> recent_menus_;
    std::vector<std::pair<wxWeakRef<wxWindow>, std::function<void()>>> diagnostics_watchers_;
    std::optional<double> shown_export_progress_;
    std::map<const EditorFrame *, std::pair<std::size_t, std::size_t>> export_session_;
#ifdef __WXOSX__
    std::unique_ptr<wxPreferencesEditor> preferences_;
    wxWeakRef<wxDialog> about_;
    wxWeakRef<wxDialog> acknowledgments_;
#endif
    dewarper::SchedulerScope scheduler_;
    dewarper::gui::BackgroundJobs jobs_;
    dewarper::gui::RecoverySession recovery_;
    void offerRecovery();
    std::vector<fs::path> restore(const std::vector<dewarper::gui::Recovery> &recoveries);
    std::unique_ptr<wxDocManager> manager_;
    wxDocParentFrame *parent_ = nullptr;
    std::vector<RecentProject> recent_projects_;
    wxDataViewListCtrl *intro_recent_list_ = nullptr;
    wxStaticText *intro_no_recent_ = nullptr;
    wxSizer *intro_no_recent_sizer_ = nullptr;
    wxStaticText *intro_status_ = nullptr;
};

inline DewarperApp &application() { return *static_cast<DewarperApp *>(wxTheApp); }

std::optional<std::size_t> recentProjectIndex(const wxDocManager &manager, const wxString &file);
} // namespace dewarper::app
