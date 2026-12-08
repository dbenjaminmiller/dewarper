#pragma once

#include "app_project.hpp"
#include "dewarper/messages.hpp"

#include <wx/docview.h>
#include <wx/string.h>

#include <string>

namespace dewarper::app {
class EditorFrame;

class DewarperDocument final : public wxDocument {
  public:
    wxDECLARE_DYNAMIC_CLASS(DewarperDocument);
    bool OnOpenDocument(const wxString &filename) override;
    bool OnSaveDocument(const wxString &filename) override;
    bool OnSaveModified() override;
    bool SaveAs() override;
    bool Revert() override;
    bool OnNewDocument() override;
    bool Close() override;
    void Modify(bool modified) override;
    EditorFrame *editor() const;
    EditorState state;
    bool presenting_dialog = false;
    bool close_during_export_confirmed = false;
    bool discard_changes = false;
};

class DewarperView final : public wxView {
  public:
    wxDECLARE_DYNAMIC_CLASS(DewarperView);
    bool OnCreate(wxDocument *document, long flags) override;
    void OnDraw(wxDC *) override {}
    void OnChangeFilename() override;
    bool OnClose(bool delete_window = true) override;
};

wxString projectName(const wxDocument &document);

engine::Message recoveredName(const std::string &name);
} // namespace dewarper::app
