#include "project_document.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "application.hpp"
#include "editor_frame.hpp"
#include "macos_window.hpp"
#include "project_files.hpp"

#include <wx/wx.h>
#include <wx/docview.h>
#include <wx/filedlg.h>
#include <wx/msgdlg.h>

#include <optional>
#include <system_error>

namespace dewarper::app {
wxIMPLEMENT_DYNAMIC_CLASS(DewarperDocument, wxDocument);
wxIMPLEMENT_DYNAMIC_CLASS(DewarperView, wxView);

wxString projectName(const wxDocument &document) {
    return document.GetDocumentSaved() ? displayName(filePath(document.GetFilename()))
                                       : _("Untitled");
}

engine::Message recoveredName(const std::string &name) {
    return name == wxTRANSLATE("Untitled") ? engine::Message("Untitled")
                                           : engine::Message::verbatim(name);
}

EditorFrame *DewarperDocument::editor() const {
    auto *view = GetFirstView();
    return view ? dynamic_cast<EditorFrame *>(view->GetFrame()) : nullptr;
}

bool DewarperDocument::OnNewDocument() {
    if (!wxDocument::OnNewDocument())
        return false;
    SetFilename(_("Untitled") + ".dewarper", true);
    SetTitle(_("Untitled"));
    if (editor())
        editor()->SetRepresentedFilename(wxEmptyString);
    return true;
}

void DewarperDocument::Modify(bool modified) {
    wxDocument::Modify(modified);
    if (editor()) {
        editor()->OSXSetModified(modified);
        editor()->documentModified(modified);
    }
}

bool DewarperDocument::OnOpenDocument(const wxString &filename) {
    const fs::path path = filePath(filename);
    const bool is_project = isProjectFile(path);
    SetFilename(is_project ? filename : _("Untitled") + ".dewarper", true);
    if (!is_project)
        SetTitle(_("Untitled"));
    SetDocumentSaved(is_project);
    if (auto *view = GetFirstView())
        view->OnChangeFilename();
    Modify(false);
    if (auto *frame = editor()) {
        frame->SetRepresentedFilename(is_project ? filename : wxString());
        frame->open(path, is_project && !recentProjectIndex(*GetDocumentManager(), filename));
        return true;
    }
    return false;
}

namespace {
bool replaceSavedName(DewarperDocument &document, wxWindow *owner, const fs::path &file) {
    const wxString name = displayName(file);
#ifdef __WXMSW__
    wxMessageDialog dialog(owner, wxString::Format(_("%s already exists."), name),
                           _("Confirm Save As"), wxYES_NO | wxNO_DEFAULT | wxICON_WARNING);
    dialog.SetExtendedMessage(_("Do you want to replace it?"));
#else
    wxString folder = displayName(file.parent_path());
    if (folder.empty())
        folder = displayPath(file.parent_path());
#ifdef __WXOSX__
    wxMessageDialog dialog(
        owner, wxString::Format(_(L"“%s” already exists. Do you want to replace it?"), name),
        "Dewarper", wxOK | wxCANCEL | wxCANCEL_DEFAULT | wxICON_NONE);
    dialog.SetExtendedMessage(wxString::Format(
        _(L"A file or folder with the same name already exists in the folder “%s”. Replacing "
          L"it will overwrite its current contents."),
        folder));
    dialog.SetOKCancelLabels(_("Replace"), _("Cancel"));
#else
    wxMessageDialog dialog(
        owner,
        wxString::Format(_(L"A file named “%s” already exists. Do you want to replace it?"), name),
        "Dewarper", wxOK | wxCANCEL | wxCANCEL_DEFAULT | wxICON_QUESTION);
    dialog.SetExtendedMessage(wxString::Format(
        _(L"The file already exists in “%s”. Replacing it will overwrite its contents."), folder));
    dialog.SetOKCancelLabels(_("&Replace"), _("Cancel"));
#endif
#endif
    const int answer = showDocumentDialog(dialog, document.presenting_dialog);
    return answer == wxID_OK || answer == wxID_YES;
}

void hideSavedExtension(DewarperDocument &document, const fs::path &file, bool hidden) {
#ifdef __WXOSX__
    if (!hidden || !dewarper::gui::setFileExtensionHidden(file, true))
        return;
    forgetDisplayNames();
    if (auto *view = document.GetFirstView())
        view->OnChangeFilename();
#else
    (void)document;
    (void)file;
    (void)hidden;
#endif
}
} // namespace

bool DewarperDocument::SaveAs() {
    auto *frame = editor();
    if (!frame || frame->loadingProject())
        return false;
    const auto current = filePath(GetFilename());
    auto name = current.filename();
#ifdef __WXOSX__
    auto folder = current.parent_path();
    const auto hidden =
        GetDocumentSaved() ? dewarper::gui::fileExtensionHidden(current) : std::nullopt;
#else
    wxString offered = GetDocumentTemplate() ? GetDocumentTemplate()->GetDirectory() : wxString();
    if (offered.empty())
        offered = displayPath(current.parent_path());
    if (offered.empty())
        offered = GetDocumentManager()->GetLastDirectory();
    auto folder = filePath(offered);
#endif
    for (;;) {
        bool hide_extension = false;
#ifdef __WXOSX__
        const auto choice = dewarper::gui::chooseSaveFile(
            frame, presenting_dialog, _("Save Dewarper Project"), displayPath(folder),
            displayPath(name), "dewarper", hidden);
        if (!choice)
            return false;
        const auto chosen = filePath(choice->path);
        hide_extension = choice->hide_extension;
#else
        wxFileDialog dialog(frame, _("Save As"), displayPath(folder), displayPath(name),
                            fileFilter(_("Dewarper projects"), kProjectPatterns),
                            wxFD_SAVE | wxFD_OVERWRITE_PROMPT);
        if (showDocumentDialog(dialog, presenting_dialog) != wxID_OK)
            return false;
        const auto chosen = filePath(dialog.GetPath());
#endif
        const auto path = dewarper::gui::withProjectExtension(chosen);
        std::error_code error;
        if (path != chosen && fs::exists(fs::symlink_status(path, error)) &&
            !replaceSavedName(*this, frame, path)) {
            folder = chosen.parent_path();
            name = chosen.filename();
            continue;
        }
        frame->save(path, [this, manager = GetDocumentManager(), path, hide_extension](bool saved) {
            if (!saved)
                return;
            hideSavedExtension(*this, path, hide_extension);
            manager->AddFileToHistory(displayPath(path));
        });
        return true;
    }
}

bool DewarperDocument::Revert() {
    auto *frame = editor();
    return frame && frame->revertToSaved();
}

namespace {
bool refusesClose(const DewarperDocument &document) {
    const auto &app = application();
    const bool refused =
        document.presenting_dialog || (app.closingAll() && app.closingDocument() != &document);
    if (!refused)
        return false;
    if (auto *frame = document.editor())
        frame->Raise();
    return true;
}
} // namespace

bool DewarperDocument::Close() { return !refusesClose(*this) && wxDocument::Close(); }

bool DewarperDocument::OnSaveModified() {
    if (refusesClose(*this))
        return false;
    if (auto *frame = editor(); frame && frame->saving()) {
        frame->closeWhenSaved();
        return false;
    }
    if (auto *frame = editor(); frame && frame->exportActive() && !close_during_export_confirmed) {
#ifdef __WXOSX__
        const long icon = wxICON_NONE;
#else
        const long icon = wxICON_WARNING;
#endif
        wxMessageDialog dialog(
            frame, _("An export is running. Are you sure you want to close this project?"),
            "Dewarper", wxYES_NO | wxNO_DEFAULT | icon);
        dialog.SetExtendedMessage(
            _("Images that have not been exported yet will not be exported."));
        dialog.SetYesNoLabels(buttonLabel(_("&Close")), _("Cancel"));
        if (showDocumentDialog(dialog, presenting_dialog) != wxID_YES)
            return false;
        close_during_export_confirmed = true;
    }
    if (auto *frame = editor()) {
        frame->settleEdits();
        frame->applyTypedFields();
    }
    if (discard_changes)
        Modify(false);
    if (!IsModified())
        return true;
    const wxString name = projectName(*this);
#ifdef __WXOSX__
    const auto message =
        wxString::Format(_(L"Do you want to save the changes made to the document “%s”?"), name);
    wxMessageDialog dialog(editor(), message, "Dewarper", wxYES_NO | wxCANCEL | wxICON_NONE);
    dialog.SetExtendedMessage(_(L"Your changes will be lost if you don’t save them."));
    dialog.SetYesNoCancelLabels(_("Save"), _(L"Don’t Save"), _("Cancel"));
#else
    const auto message = wxString::Format(_("Do you want to save changes to %s?"), name);
    wxMessageDialog dialog(editor(), message, "Dewarper", wxYES_NO | wxCANCEL | wxICON_WARNING);
    dialog.SetYesNoCancelLabels(_("&Save"), _("Do&n't Save"), _("Cancel"));
#endif
    bool close = false;
    switch (showDocumentDialog(dialog, presenting_dialog)) {
    case wxID_YES:
        if (Save() && editor()) {
            editor()->closeWhenSaved();
            return false;
        }
        break;
    case wxID_NO:
        Modify(false);
        close = true;
        break;
    default:
        break;
    }
    if (!close)
        close_during_export_confirmed = false;
    return close;
}

bool DewarperDocument::OnSaveDocument(const wxString &filename) {
    if (!editor() || editor()->loadingProject())
        return false;
    const auto path = filePath(filename);
#ifdef __WXOSX__
    const bool hidden = dewarper::gui::fileExtensionHidden(path).value_or(false);
#else
    const bool hidden = false;
#endif
    editor()->save(path, [this, path, hidden](bool saved) {
        if (saved)
            hideSavedExtension(*this, path, hidden);
    });
    return true;
}

bool DewarperView::OnCreate(wxDocument *document, long) {
    auto *frame = new EditorFrame(static_cast<DewarperDocument *>(document), this,
                                  application().parentFrame());
    SetFrame(frame);
    for (const int id : {wxID_SAVE, wxID_SAVEAS})
        Bind(
            wxEVT_UPDATE_UI,
            [this](wxUpdateUIEvent &event) {
                const auto *editor = dynamic_cast<EditorFrame *>(GetFrame());
                if (editor && editor->loadingProject())
                    event.Enable(false);
                else
                    event.Skip();
            },
            id);
    Bind(
        wxEVT_UPDATE_UI,
        [this](wxUpdateUIEvent &event) {
            const auto *editor = dynamic_cast<EditorFrame *>(GetFrame());
            if (editor && (editor->loadingProject() || editor->jobRunning() || editor->saving()))
                event.Enable(false);
            else
                event.Skip();
        },
        wxID_REVERT);
    frame->Show();
    application().parentFrame()->Hide();
    Activate(true);
    return true;
}

void DewarperView::OnChangeFilename() {
    auto *frame = dynamic_cast<wxTopLevelWindow *>(GetFrame());
    if (!frame)
        return;
    const auto *document = GetDocument();
    const auto name = projectName(*document);
#ifdef __WXOSX__
    const wxString title = name;
#else
    const wxString title = name + (document->IsModified() ? "*" : "") + " - Dewarper";
#endif
    if (frame->GetTitle() != title)
        frame->SetTitle(title);
}

bool DewarperView::OnClose(bool delete_window) {
    auto *frame = dynamic_cast<EditorFrame *>(GetFrame());
    if (!GetDocument()->Close())
        return false;
    if (frame) {
        frame->beginClosing();
        frame->disconnectWorker();
    }
    Activate(false);
    if (delete_window && frame) {
        SetFrame(nullptr);
        frame->Destroy();
    }
#ifndef __WXOSX__
    application().CallAfter([] {
        auto &app = application();
        auto *welcome = app.parentFrame();
        if (welcome && !welcome->IsShown() && app.manager() &&
            app.manager()->GetDocuments().IsEmpty())
            welcome->Close();
    });
#endif
    return true;
}
} // namespace dewarper::app
