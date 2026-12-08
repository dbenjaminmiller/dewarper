#pragma once

#include "accessibility.hpp"
#include "macos_window.hpp"
#include "system_colours.hpp"
#include "system_icons.hpp"
#include "task_queue.hpp"
#include "wx_compat.hpp"
#include <wx/dataview.h>
#include <wx/frame.h>
#include <wx/config.h>
#include <wx/graphics.h>
#include <wx/menu.h>
#include <wx/panel.h>
#include <wx/persist/toplevel.h>
#if wxCHECK_VERSION(3, 1, 1)
#include <wx/persist/dataview.h>
#endif
#include <wx/settings.h>
#include <wx/sizer.h>
#include <wx/stattext.h>
#include <wx/toolbar.h>
#include <functional>
#include <set>
#include <tuple>
#include <utility>

namespace dewarper::gui {
enum class TaskIcon { Pause, Resume, Cancel, Retry, Requeue };
inline wxBitmapBundle taskIcon(TaskIcon icon, const wxWindow *window) {
#ifdef __WXOSX__
    const char *symbol = icon == TaskIcon::Pause    ? "pause.fill"
                         : icon == TaskIcon::Resume ? "play.fill"
                         : icon == TaskIcon::Cancel ? "xmark.circle"
                         : icon == TaskIcon::Retry  ? "arrow.clockwise"
                                                    : "arrow.triangle.2.circlepath";
    const auto native = systemSymbolBitmap(symbol, wxEmptyString, 17);
    if (native.IsOk())
        return native;
#elif defined(__WXMSW__)
    const wchar_t glyph = icon == TaskIcon::Pause    ? 0xE769
                          : icon == TaskIcon::Resume ? 0xE768
                          : icon == TaskIcon::Cancel ? 0xE711
                          : icon == TaskIcon::Retry  ? 0xE72C
                                                     : 0xE710;
    if (const auto native = windowsIconGlyph(glyph, 16); native.IsOk())
        return native;
#elif defined(__WXGTK__)
    const char *name = icon == TaskIcon::Pause    ? "media-playback-pause"
                       : icon == TaskIcon::Resume ? "media-playback-start"
                       : icon == TaskIcon::Cancel ? "process-stop"
                       : icon == TaskIcon::Retry  ? "view-refresh"
                                                  : "list-add";
    if (const auto native = themeIcon(name, wxART_TOOLBAR); native.IsOk())
        return native;
#endif
    const auto colour = wxSystemSettings::GetColour(wxSYS_COLOUR_BTNTEXT);
    const auto draw = [icon, colour](int size) {
        wxImage image(size, size);
        image.InitAlpha();
        std::fill(image.GetAlpha(), image.GetAlpha() + size * size, static_cast<unsigned char>(0));
        std::unique_ptr<wxGraphicsContext> gc(wxGraphicsContext::Create(image));
        if (gc) {
            gc->SetPen(wxPen(colour, std::max(1., size / 12.)));
            gc->SetBrush(wxBrush(colour));
            const double u = size / 24.;
            auto path = gc->CreatePath();
            switch (icon) {
            case TaskIcon::Pause:
                gc->DrawRectangle(6 * u, 5 * u, 4 * u, 14 * u);
                gc->DrawRectangle(14 * u, 5 * u, 4 * u, 14 * u);
                break;
            case TaskIcon::Resume:
                path.MoveToPoint(7 * u, 5 * u);
                path.AddLineToPoint(19 * u, 12 * u);
                path.AddLineToPoint(7 * u, 19 * u);
                path.CloseSubpath();
                gc->FillPath(path);
                break;
            case TaskIcon::Cancel:
                gc->SetBrush(*wxTRANSPARENT_BRUSH);
                gc->DrawEllipse(3 * u, 3 * u, 18 * u, 18 * u);
                gc->StrokeLine(8.5 * u, 8.5 * u, 15.5 * u, 15.5 * u);
                gc->StrokeLine(15.5 * u, 8.5 * u, 8.5 * u, 15.5 * u);
                break;
            case TaskIcon::Retry:
            case TaskIcon::Requeue:
                gc->SetBrush(*wxTRANSPARENT_BRUSH);
                path.AddArc(12 * u, 12 * u, 7 * u, -0.6, 4.6, true);
                gc->StrokePath(path);
                gc->SetBrush(wxBrush(colour));
                path = gc->CreatePath();
                path.MoveToPoint(17 * u, 2.5 * u);
                path.AddLineToPoint(21.5 * u, 8 * u);
                path.AddLineToPoint(14.5 * u, 9 * u);
                path.CloseSubpath();
                gc->FillPath(path);
                if (icon == TaskIcon::Requeue)
                    gc->DrawEllipse(10.5 * u, 10.5 * u, 3 * u, 3 * u);
                break;
            }
        }
        gc.reset();
        return image;
    };
#ifdef __WXMSW__
    (void)window;
    return wxBitmapBundle::FromImpl(new DrawnIconBundle(24, draw));
#else
    const double scale = contentScale(window);
    return scaledBitmap(draw(static_cast<int>(dipPixels(window, 24) * scale)), scale);
#endif
}

class TaskRows final : public wxDataViewVirtualListModel {
  public:
    struct Row {
        std::uint64_t task = 0;
        TaskState state = TaskState::Queued;
        bool requested = false;
        std::string error;
        wxString kind, image, status;
        std::size_t icon = 0;
        bool can_cancel = false, can_retry = false;
        bool showsAs(const Row &other) const {
            return kind == other.kind && image == other.image && status == other.status &&
                   icon == other.icon;
        }
    };
    std::vector<Row> rows;
    std::vector<wxBitmapBundle> icons;

    TaskRows() : wxDataViewVirtualListModel(0) {}
    unsigned int GetColumnCount() const override { return 3; }
    wxString GetColumnType(unsigned int column) const override {
#ifdef __WXOSX__
        return column == 0 ? "wxDataViewIconText" : "string";
#else
        (void)column;
        return "string";
#endif
    }
    void GetValueByRow(wxVariant &value, unsigned int index, unsigned int column) const override {
        if (index >= rows.size())
            return;
        const auto &row = rows[index];
#ifdef __WXOSX__
        if (column == 0) {
            value << wxDataViewIconText(row.kind, icons.at(row.icon));
            return;
        }
#endif
        value = column == 0 ? row.kind : column == 1 ? row.image : row.status;
    }
    bool SetValueByRow(const wxVariant &, unsigned int, unsigned int) override { return false; }
};

class TaskWindow final : public wxFrame {
  public:
    struct Actions {
        std::function<void(bool)> set_paused;
        std::function<void(std::uint64_t)> cancel, resume, show;
        std::function<void()> requeue_corrections;
        std::function<bool()> can_requeue_corrections;
        std::function<wxString(const Task &)> image_label;
        std::function<wxString(const Task &)> kind_label;
    };

    TaskWindow(wxWindow *parent, const wxString &title, Actions actions)
        : wxFrame(parent, wxID_ANY, title, wxDefaultPosition, dipSize(parent, 560, 420),
                  (wxDEFAULT_FRAME_STYLE & ~(wxMINIMIZE_BOX | wxMAXIMIZE_BOX)) |
                      wxFRAME_TOOL_WINDOW | wxFRAME_FLOAT_ON_PARENT),
          actions_(std::move(actions)) {
        SetName("TaskWindow");
        disableNativeTabbing(this);
        makeToolBar();
        layOutTools(false);
#ifndef __WXOSX__
        Bind(wxEVT_TOOL_RCLICKED, [this](wxCommandEvent &) { showToolbarMenu(); });
        Bind(wxEVT_SYS_COLOUR_CHANGED, [this](wxSysColourChangedEvent &event) {
            CallAfter([this] { layOutTools(GetToolBar()->FindById(kRequeue) != nullptr); });
            event.Skip();
        });
#endif

        auto *panel = new wxPanel(this);
        auto *layout = new wxBoxSizer(wxVERTICAL);
        rows_ = new TaskRows;
#ifdef __WXOSX__
        list_ =
            new wxDataViewCtrl(panel, wxID_ANY, wxDefaultPosition, wxDefaultSize, wxDV_MULTIPLE);
        list_->AssociateModel(rows_);
        list_->AppendIconTextColumn(_("Task"), 0, wxDATAVIEW_CELL_INERT, dipPixels(this, 150));
        using Colour = SymbolColour;
        rows_->icons = {
            systemSymbolIcon("clock", _("Waiting"), Colour::Secondary),
            systemSymbolIcon("pause.circle", _("Paused"), Colour::Secondary),
            systemSymbolIcon("arrow.triangle.2.circlepath", _("Running"), Colour::Accent),
            systemSymbolIcon("stop.circle", _("Stopping"), Colour::Secondary),
            systemSymbolIcon("xmark.circle", _("Canceled"), Colour::Secondary),
            systemSymbolIcon("xmark.octagon.fill", _("Failed"), Colour::Multicolour)};
#else
        list_ = new wxDataViewCtrl(panel, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                                   wxDV_MULTIPLE | wxDV_ROW_LINES);
        list_->AssociateModel(rows_);
        list_->AppendTextColumn(_("Task"), 0, wxDATAVIEW_CELL_INERT, dipPixels(this, 130));
#endif
        rows_->DecRef();
        list_->AppendTextColumn(_("Image"), 1, wxDATAVIEW_CELL_INERT, dipPixels(this, 240));
        list_->AppendTextColumn(_("Status"), 2, wxDATAVIEW_CELL_INERT, dipPixels(this, 160));
#if wxCHECK_VERSION(3, 1, 1)
        wxPersistentRegisterAndRestore(list_, "TaskList");
#endif
        setAccessibleName(list_, _("Tasks"));
        layout->Add(list_, 1, wxEXPAND);
        summary_ = new wxStaticText(panel, wxID_ANY, wxEmptyString);
#ifdef __WXOSX__
        useInsetListStyle(list_);
        list_->SetRowHeight(dipPixels(this, 24));
        summary_->SetWindowVariant(wxWINDOW_VARIANT_SMALL);
        useSecondaryText(summary_);
#endif
        layout->Add(summary_, 0, wxEXPAND | wxALL, dipPixels(this, 8));
        panel->SetSizer(layout);

        Bind(wxEVT_TOOL, [this](wxCommandEvent &) { actions_.set_paused(!paused_); }, kPause);
        Bind(wxEVT_TOOL, [this](wxCommandEvent &) { forSelected(actions_.cancel); }, kCancel);
        Bind(wxEVT_TOOL, [this](wxCommandEvent &) { forSelected(actions_.resume); }, kRetry);
        Bind(wxEVT_TOOL, [this](wxCommandEvent &) { actions_.requeue_corrections(); }, kRequeue);
        list_->Bind(wxEVT_DATAVIEW_SELECTION_CHANGED, [this](wxDataViewEvent &) { updateTools(); });
        list_->Bind(wxEVT_DATAVIEW_ITEM_ACTIVATED, [this](wxDataViewEvent &event) {
            if (event.GetItem().IsOk())
                actions_.show(rowTask(event.GetItem()));
        });
        list_->Bind(wxEVT_DATAVIEW_ITEM_CONTEXT_MENU, [this](wxDataViewEvent &) {
            wxMenu menu;
            menu.Append(kCancel, _("&Cancel"));
            menu.Append(kRetry, _("&Retry"));
            menu.Enable(kCancel, selectionCan(true));
            menu.Enable(kRetry, selectionCan(false));
            PopupMenu(&menu);
        });
        Bind(wxEVT_CHAR_HOOK, [this](wxKeyEvent &event) {
            if (event.GetKeyCode() == WXK_ESCAPE && !event.HasAnyModifiers())
                Close();
            else
                event.Skip();
        });
        wxPersistentRegisterAndRestore(this, "TaskWindow");
    }

    void update(const TaskQueue &queue) {
        const auto ordered = displayOrder(queue);
        auto &shown = rows_->rows;
        const auto rowFor = [&](const Task &task, wxString image) {
            TaskRows::Row row;
            row.task = task.id;
            row.state = task.state;
            row.error = task.error;
            row.requested = task.requested;
            if (actions_.kind_label)
                row.kind = actions_.kind_label(task);
            if (row.kind.empty())
                row.kind = kindLabel(task.kind);
            row.image = std::move(image);
            std::tie(row.status, row.icon) = shownState(task, queue.paused());
            row.can_cancel = task.active() && !stopping(task);
            row.can_retry = !task.active();
            return row;
        };
        const bool same_order =
            ordered.size() == shown.size() &&
            std::equal(ordered.begin(), ordered.end(), shown.begin(),
                       [](const Task *task, const auto &row) { return task->id == row.task; });
        if (same_order) {
            for (std::size_t index = 0; index < ordered.size(); ++index) {
                const auto &task = *ordered[index];
                auto &old = shown[index];
                auto image = actions_.image_label(task);
                if (old.state == task.state && old.error == task.error &&
                    old.requested == task.requested &&
                    old.can_cancel == (task.active() && !stopping(task)) &&
                    paused_ == queue.paused() && old.image == image)
                    continue;
                auto row = rowFor(task, std::move(image));
                const bool redraw = !row.showsAs(old);
                old = std::move(row);
                if (redraw)
                    rows_->RowChanged(static_cast<unsigned int>(index));
            }
        } else {
            std::vector<TaskRows::Row> rows;
            rows.reserve(ordered.size());
            for (const auto *task : ordered)
                rows.push_back(rowFor(*task, actions_.image_label(*task)));
            relist(std::move(rows));
        }
        paused_ = queue.paused();
        has_work_ = queue.listedRemaining() > 0;
        summary_->SetLabel(summaryText(queue));
        updateTools();
    }

  private:
    void relist(std::vector<TaskRows::Row> rows) {
        std::set<std::uint64_t> selected;
        wxDataViewItemArray items;
        list_->GetSelections(items);
        for (const auto &item : items)
            selected.insert(rowTask(item));
        std::size_t top = 0;
#if wxCHECK_VERSION(3, 1, 1)
        if (const auto item = list_->GetTopItem(); item.IsOk())
            top = rows_->GetRow(item);
#endif
        rows_->rows = std::move(rows);
        const auto count = rows_->rows.size();
        rows_->Reset(static_cast<unsigned int>(count));
        wxDataViewItemArray reselected;
        for (std::size_t index = 0; index < count; ++index)
            if (selected.count(rows_->rows[index].task))
                reselected.push_back(rows_->GetItem(static_cast<unsigned int>(index)));
        list_->SetSelections(reselected);
#if wxCHECK_VERSION(3, 1, 1)
        if (top > 0 && top < count) {
            const auto page = static_cast<std::size_t>(std::max(1, list_->GetCountPerPage()));
            list_->EnsureVisible(
                rows_->GetItem(static_cast<unsigned int>(std::min(top + page - 1, count - 1))));
            list_->EnsureVisible(rows_->GetItem(static_cast<unsigned int>(top)));
        }
#endif
    }
    static std::vector<const Task *> displayOrder(const TaskQueue &queue) {
        std::vector<const Task *> tasks;
        for (const auto id : queue.displayOrder())
            tasks.push_back(queue.find(id));
        return tasks;
    }
    static wxString summaryText(const TaskQueue &queue) {
        const auto remaining = queue.listedRemaining();
        if (!remaining)
            return _("No tasks");
        return wxString::Format(
            wxPLURAL("%zu task remaining", "%zu tasks remaining", static_cast<int>(remaining)),
            remaining);
    }

    void bareToolbarIcons() {
#ifdef __WXOSX__
        useBorderlessToolbarItems(this);
#endif
    }

    static constexpr int kPause = wxID_HIGHEST + 501, kCancel = wxID_HIGHEST + 502,
                         kRetry = wxID_HIGHEST + 503, kRequeue = wxID_HIGHEST + 504,
                         kToolbarLabels = wxID_HIGHEST + 505;

    enum ToolbarLabels : int { IconsOnly, IconsAndText, TextOnly };
    static constexpr const char *kToolbarLabelsKey = "QueueToolbarLabels";
    static ToolbarLabels toolbarLabels() {
#ifdef __WXOSX__
        return IconsAndText;
#else
        const long value = wxConfigBase::Get()->ReadLong(kToolbarLabelsKey, IconsOnly);
        return value == IconsAndText || value == TextOnly ? ToolbarLabels(value) : IconsOnly;
#endif
    }
    static long toolbarStyle() {
#ifdef __WXOSX__
        return wxTB_HORIZONTAL | wxTB_FLAT | wxTB_TEXT;
#else
        const auto labels = toolbarLabels();
        return wxTB_HORIZONTAL | wxTB_FLAT | wxTB_NODIVIDER |
               (labels == IconsOnly ? 0 : wxTB_TEXT | wxTB_HORZ_LAYOUT) |
               (labels == TextOnly ? wxTB_NOICONS : 0);
#endif
    }
    void showToolbarMenu() {
        wxMenu menu;
        menu.AppendRadioItem(kToolbarLabels + IconsOnly, _("&Icons Only"));
        menu.AppendRadioItem(kToolbarLabels + IconsAndText, _("Icons &and Text"));
        menu.AppendRadioItem(kToolbarLabels + TextOnly, _("&Text Only"));
        menu.Check(kToolbarLabels + toolbarLabels(), true);
        menu.Bind(
            wxEVT_MENU,
            [this](wxCommandEvent &event) {
                const long labels = event.GetId() - kToolbarLabels;
                CallAfter([this, labels] { setToolbarLabels(labels); });
            },
            kToolbarLabels, kToolbarLabels + TextOnly);
        PopupMenu(&menu);
    }
    void makeToolBar() {
        auto *tools = CreateToolBar(toolbarStyle());
#ifdef __WXGTK__
        tools->Bind(wxEVT_CONTEXT_MENU, [this](wxContextMenuEvent &) { showToolbarMenu(); });
#else
        (void)tools;
#endif
    }
    void setToolbarLabels(long labels) {
        wxConfigBase::Get()->Write(kToolbarLabelsKey, labels);
        wxConfigBase::Get()->Flush();
        auto *old = GetToolBar();
        const bool requeue = old && old->FindById(kRequeue);
        SetToolBar(nullptr);
        if (old)
            old->Destroy();
        makeToolBar();
        layOutTools(requeue);
        SendSizeEvent();
    }
    void layOutTools(bool requeue) {
        auto *tools = GetToolBar();
        tools->ClearTools();
        tools->AddTool(kPause, _("Pause"), pauseIcon());
        tools->AddTool(kCancel, _("Cancel"), taskIcon(TaskIcon::Cancel, this));
        tools->AddTool(kRetry, _("Retry"), taskIcon(TaskIcon::Retry, this));
        if (requeue)
            tools->AddTool(kRequeue, _("Queue Corrections"), taskIcon(TaskIcon::Requeue, this));
        describeTools();
        tools->Realize();
        bareToolbarIcons();
        if (list_)
            enableTools();
    }
    wxBitmapBundle pauseIcon() const {
        return taskIcon(paused_ ? TaskIcon::Resume : TaskIcon::Pause, this);
    }
    void describeTools() {
        auto *tools = GetToolBar();
        const bool named = toolbarLabels() != IconsOnly;
        const auto describe = [&](int id, const wxString &label, const wxString &description) {
            if (auto *tool = tools->FindById(id)) {
                tool->SetLabel(label);
                tool->SetShortHelp(named ? description : label);
            }
        };
        describe(kPause, paused_ ? _("Resume") : _("Pause"),
                 paused_ ? _("Start the queued tasks again")
                         : _("Stop running tasks and start no others"));
        describe(kCancel, _("Cancel"), _("Cancel the selected tasks"));
        describe(kRetry, _("Retry"), _("Queue the selected canceled or failed tasks again"));
        describe(kRequeue, _("Queue Corrections"),
                 _("Queue every image's missing correction and preview"));
        described_paused_ = paused_;
    }

    static wxString kindLabel(TaskKind kind) {
        switch (kind) {
        case TaskKind::Inspect:
            return _("Read File");
        case TaskKind::SourcePreview:
            return _("Load Image");
        case TaskKind::Correction:
            return _("Correct");
        case TaskKind::Preview:
            return _("Render Preview");
        case TaskKind::Export:
            return wxGETTEXT_IN_CONTEXT("task", "Export");
        case TaskKind::ApplySettings:
            return _("Applying Settings");
        }
        return wxEmptyString;
    }
    enum StateIcon : std::size_t {
        WaitingIcon,
        PausedIcon,
        RunningIcon,
        StoppingIcon,
        CancelledIcon,
        FailedIcon
    };
    static std::pair<wxString, StateIcon> shownState(const Task &task, bool paused) {
        switch (task.state) {
        case TaskState::Queued:
            if (paused)
                return {_("Paused"), PausedIcon};
            return {_("Waiting"), WaitingIcon};
        case TaskState::Running:
            if (stopping(task))
                return {_(L"Stopping…"), StoppingIcon};
            return {_(L"Running…"), RunningIcon};
        case TaskState::Cancelled:
            return {_("Canceled"), CancelledIcon};
        case TaskState::Failed: {
            const auto reason = wxString::FromUTF8(task.error.c_str());
            if (task.kind == TaskKind::Inspect || task.kind == TaskKind::Correction)
                return {wxString::Format(_("Could not be corrected: %s"), reason), FailedIcon};
            return {wxString::Format(_("Failed: %s"), reason), FailedIcon};
        }
        }
        return {wxEmptyString, WaitingIcon};
    }
    static bool stopping(const Task &task) { return task.channel && task.channel->isCancelled(); }
    bool selectionCan(bool cancel) const {
        wxDataViewItemArray items;
        list_->GetSelections(items);
        for (const auto &item : items)
            if (const auto *row = rowOf(item); row && (cancel ? row->can_cancel : row->can_retry))
                return true;
        return false;
    }
    void forSelected(const std::function<void(std::uint64_t)> &action) {
        wxDataViewItemArray items;
        list_->GetSelections(items);
        std::vector<std::uint64_t> ids;
        for (const auto &item : items)
            ids.push_back(rowTask(item));
        for (const auto id : ids)
            action(id);
    }
    void updateTools() {
        auto *tools = GetToolBar();
        auto *pause = tools->FindById(kPause);
        if (pause && described_paused_ != paused_) {
            describeTools();
            tools->SetToolNormalBitmap(kPause, pauseIcon());
            tools->Realize();
            bareToolbarIcons();
        }
        enableTools();
        const bool requeue = actions_.can_requeue_corrections();
        if (requeue != bool(tools->FindById(kRequeue)))
            layOutTools(requeue);
    }

    void enableTools() {
        auto *tools = GetToolBar();
        tools->EnableTool(kCancel, selectionCan(true));
        tools->EnableTool(kRetry, selectionCan(false));
        tools->EnableTool(kPause, has_work_);
    }

    const TaskRows::Row *rowOf(const wxDataViewItem &item) const {
        if (!item.IsOk())
            return nullptr;
        const auto row = rows_->GetRow(item);
        return row < rows_->rows.size() ? &rows_->rows[row] : nullptr;
    }
    std::uint64_t rowTask(const wxDataViewItem &item) const {
        const auto *row = rowOf(item);
        return row ? row->task : 0;
    }

    Actions actions_;
    wxDataViewCtrl *list_ = nullptr;
    TaskRows *rows_ = nullptr;
    wxStaticText *summary_ = nullptr;
    bool paused_ = false;
    bool described_paused_ = false;
    bool has_work_ = false;
};
} // namespace dewarper::gui
