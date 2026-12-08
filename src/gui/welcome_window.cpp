#include "application.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "editor_frame.hpp"
#include "macos_window.hpp"
#include "system_colours.hpp"
#include "window_icons.hpp"

#include <wx/wx.h>
#include <wx/dataview.h>
#include <wx/statbmp.h>
#include <wx/statline.h>

#include <algorithm>
#include <vector>

namespace dewarper::app {
namespace {
class RecentProjectRenderer final : public wxDataViewCustomRenderer {
  public:
    explicit RecentProjectRenderer(const std::vector<RecentProject> &projects)
        : wxDataViewCustomRenderer("string", wxDATAVIEW_CELL_INERT,
                                   wxALIGN_LEFT | wxALIGN_CENTER_VERTICAL),
          projects_(projects) {}
    bool SetValue(const wxVariant &value) override {
        text_ = value.GetString();
        return true;
    }
    bool GetValue(wxVariant &value) const override {
        value = text_;
        return true;
    }
#if wxUSE_ACCESSIBILITY
    wxString GetAccessibleDescription() const override {
        return wxString::Format(_("%s, %s"), text_.BeforeFirst('\n'), text_.AfterFirst('\n'));
    }
#endif
    wxSize GetSize() const override {
        return {std::max(1, GetOwner()->GetWidth()), dipPixels(window(), 44)};
    }
    bool Render(wxRect cell, wxDC *dc, int state) override {
        const wxString name = text_.BeforeFirst('\n'), folder = text_.AfterFirst('\n');
        const int gap = dipPixels(window(), 8);
        int x = cell.x + gap / 2;
        for (const auto &project : projects_)
            if (project.name == name && project.folder == folder && project.icon.IsOk()) {
                const wxSize size = dewarper::gui::bitmapLogicalSize(project.icon);
                dc->DrawBitmap(project.icon, x, cell.y + (cell.height - size.y) / 2, true);
                x += size.x + gap;
                break;
            }
        const int width = std::max(0, cell.GetRight() - x - gap / 2);
        const wxFont name_font = window()->GetFont().Bold();
        const wxFont folder_font = window()->GetFont().Smaller();
        dc->SetFont(name_font);
        const int name_height = dc->GetCharHeight();
        dc->SetFont(folder_font);
        const int folder_height = dc->GetCharHeight();
        const int y = cell.y + (cell.height - name_height - folder_height) / 2;
        dc->SetFont(name_font);
        RenderText(wxControl::Ellipsize(name, *dc, wxELLIPSIZE_END, width), 0,
                   wxRect(x, y, width, name_height), dc, state);
        dc->SetFont(folder_font);
        dc->SetTextForeground(state & wxDATAVIEW_CELL_SELECTED
                                  ? wxSystemSettings::GetColour(wxSYS_COLOUR_HIGHLIGHTTEXT)
                                  : dewarper::gui::secondaryTextColour());
        dc->DrawText(wxControl::Ellipsize(folder, *dc, wxELLIPSIZE_MIDDLE, width), x,
                     y + name_height);
        return true;
    }

  private:
    wxWindow *window() const { return GetOwner()->GetOwner(); }
    const std::vector<RecentProject> &projects_;
    wxString text_;
};
} // namespace

void DewarperApp::makeIntroWindow() {
    auto *panel = new wxPanel(parent_);
    const auto dip = [panel](int pixels) { return dipPixels(panel, pixels); };
    auto *layout = new wxBoxSizer(wxHORIZONTAL);

    auto *identity = new wxBoxSizer(wxVERTICAL);
#ifdef __WXOSX__
    dewarper::gui::useWelcomeWindowStyle(parent_);
    identity->AddSpacer(dip(40));
    const wxBitmapBundle icon = dewarper::gui::applicationIconBitmap(96);
#else
    identity->AddSpacer(dip(24));
    const wxBitmapBundle icon = dewarper::gui::applicationIconDrawing(96);
#endif
    if (icon.IsOk())
        identity->Add(new wxStaticBitmap(panel, wxID_ANY, icon), 0, wxALIGN_CENTER);
    auto *title = new wxStaticText(panel, wxID_ANY, "Dewarper");
    title->SetFont(title->GetFont().Bold().Scaled(2.2f));
    identity->Add(title, 0, wxALIGN_CENTER | wxTOP, dip(12));
    identity->AddStretchSpacer();
    layout->Add(identity, 0, wxEXPAND | wxLEFT | wxRIGHT, dip(40));

    auto *recent = new wxBoxSizer(wxVERTICAL);
    intro_recent_list_ = new wxDataViewListCtrl(panel, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                                                wxDV_NO_HEADER | wxDV_SINGLE | wxBORDER_NONE);
    intro_recent_list_->SetName(_("Recent Projects"));
    auto *column = new wxDataViewColumn(_("Recent Projects"),
                                        new RecentProjectRenderer(recent_projects_), 0, dip(300));
    intro_recent_list_->AppendColumn(column);
    intro_recent_list_->SetRowHeight(dip(52));
    intro_recent_list_->Bind(wxEVT_SIZE, [this, column](wxSizeEvent &event) {
        column->SetWidth(std::max(1, intro_recent_list_->GetClientSize().x));
        event.Skip();
    });
    recent->Add(intro_recent_list_, 1, wxEXPAND);
    intro_no_recent_ = new wxStaticText(panel, wxID_ANY, _("No Recent Projects"), wxDefaultPosition,
                                        wxDefaultSize, wxALIGN_CENTER);
    dewarper::gui::useSecondaryText(intro_no_recent_);
    intro_no_recent_->SetFont(intro_no_recent_->GetFont().Larger());
    intro_no_recent_sizer_ = new wxBoxSizer(wxVERTICAL);
    intro_no_recent_sizer_->AddStretchSpacer();
    intro_no_recent_sizer_->Add(intro_no_recent_, 0, wxEXPAND);
    intro_no_recent_sizer_->AddStretchSpacer();
    recent->Add(intro_no_recent_sizer_, 1, wxEXPAND);
    layout->Add(recent, 1, wxEXPAND);

    auto *new_project = new wxButton(panel, wxID_ANY, buttonLabel(_("&New Project")));
    auto *open = new wxButton(panel, wxID_ANY, buttonLabel(_(L"&Open…")));
    open->SetDefault();
    intro_status_ = new wxStaticText(panel, wxID_ANY, wxEmptyString, wxDefaultPosition,
                                     wxDefaultSize, wxST_ELLIPSIZE_END);
    dewarper::gui::useSecondaryText(intro_status_);
    auto *bar = new wxBoxSizer(wxHORIZONTAL);
    bar->Add(new_project, 0, wxALIGN_CENTER_VERTICAL);
    bar->Add(intro_status_, 1, wxALIGN_CENTER_VERTICAL | wxLEFT | wxRIGHT, dip(16));
    bar->Add(open, 0, wxALIGN_CENTER_VERTICAL);
    auto *window_layout = new wxBoxSizer(wxVERTICAL);
    window_layout->Add(layout, 1, wxEXPAND);
    window_layout->Add(new wxStaticLine(panel), 0, wxEXPAND);
    window_layout->Add(bar, 0, wxEXPAND | wxALL, dip(16));
    panel->SetSizer(window_layout);

    new_project->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { newProject(); });
    open->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { openDialog(); });
    intro_recent_list_->Bind(wxEVT_DATAVIEW_ITEM_ACTIVATED, [this](wxDataViewEvent &event) {
        if (event.GetItem().IsOk())
            openRecent(static_cast<std::size_t>(intro_recent_list_->ItemToRow(event.GetItem())));
    });
    parent_->Bind(wxEVT_CHAR_HOOK, [this](wxKeyEvent &event) {
        const bool enter =
            event.GetKeyCode() == WXK_RETURN || event.GetKeyCode() == WXK_NUMPAD_ENTER;
        auto *focus = wxWindow::FindFocus();
        const bool in_list =
            focus && (focus == intro_recent_list_ || intro_recent_list_->IsDescendant(focus));
        const int row = intro_recent_list_->GetSelectedRow();
        if (enter && in_list && row != wxNOT_FOUND)
            openRecent(static_cast<std::size_t>(row));
        else
            event.Skip();
    });
    intro_recent_list_->Bind(wxEVT_DATAVIEW_ITEM_CONTEXT_MENU, [this](wxDataViewEvent &event) {
        if (!event.GetItem().IsOk())
            return;
        const auto row = static_cast<std::size_t>(intro_recent_list_->ItemToRow(event.GetItem()));
        if (row >= recent_projects_.size())
            return;
        const auto path = recent_projects_[row].path;
        wxMenu menu;
        const int open_id = wxWindow::NewControlId(), reveal_id = wxWindow::NewControlId(),
                  remove_id = wxWindow::NewControlId();
        menu.Append(open_id, _("Open"));
#ifdef __WXOSX__
        menu.Append(reveal_id, _("Show in Finder"));
#else
        menu.Append(reveal_id, _("Show File &Location"));
#endif
        menu.AppendSeparator();
        menu.Append(remove_id, _("Remove from Recent Projects"));
        menu.Bind(wxEVT_MENU, [this, row](wxCommandEvent &) { openRecent(row); }, open_id);
        menu.Bind(
            wxEVT_MENU,
            [this, path](wxCommandEvent &) {
                if (!revealFiles({filePath(path)}))
                    showStatus(wxString::Format(_(L"“%s” could not be found."),
                                                displayName(filePath(path))));
            },
            reveal_id);
        menu.Bind(
            wxEVT_MENU,
            [this, path](wxCommandEvent &) {
                for (std::size_t index = 0; index < manager_->GetHistoryFilesCount(); ++index) {
                    if (manager_->GetHistoryFile(index) == path) {
                        manager_->RemoveFileFromHistory(index);
                        break;
                    }
                }
                recentProjectsChanged();
            },
            remove_id);
        intro_recent_list_->PopupMenu(&menu);
    });
    rebuildRecentMenus();
    parent_->SetClientSize(dipSize(panel, 760, 440));
    parent_->SetName("WelcomeWindow");
    parent_->Centre();
}

void DewarperApp::showStatus(const wxString &message) {
    const bool welcome_in_front = parent_ && parent_->IsShown() && parent_->IsActive();
    auto *view = manager_ && !welcome_in_front ? manager_->GetCurrentView() : nullptr;
    if (auto *frame = view ? dynamic_cast<EditorFrame *>(view->GetFrame()) : nullptr) {
        frame->SetStatusText(message);
        return;
    }
    if (intro_status_) {
        intro_status_->SetLabel(message);
        intro_status_->Wrap(dipPixels(intro_status_, 500));
        intro_status_->GetParent()->Layout();
    }
    showIntroWindow();
}

void DewarperApp::showIntroWindow() {
    if (parent_) {
        parent_->Show();
        parent_->Iconize(false);
        parent_->Raise();
    }
}
} // namespace dewarper::app
