#include "editor_frame.hpp"
#include "accessibility.hpp"
#include "app_menus.hpp"
#include "app_text.hpp"
#include "app_widgets.hpp"
#include "default_settings.hpp"
#include "desktop_integration.hpp"
#include "macos_window.hpp"
#include "system_icons.hpp"
#include "window_icons.hpp"

#include <wx/wx.h>
#include <wx/artprov.h>
#include <wx/config.h>
#include <wx/evtloop.h>
#include <wx/persist/toplevel.h>
#include <wx/statbmp.h>
#include <wx/wrapsizer.h>
#ifdef __WXMSW__
#include <wx/msw/wrapcctl.h>
#if wxCHECK_VERSION(3, 1, 0) && wxUSE_TASKBARBUTTON
#include <wx/taskbarbutton.h>
#endif
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <vector>

namespace dewarper::app {
namespace {
struct ZoomChoice {
    wxString label;
    double zoom;
};
const std::vector<ZoomChoice> &zoomChoices() {
    static const std::vector<ZoomChoice> choices{
        {wxTRANSLATE("Zoom to Fit"), 0.},
        {wxTRANSLATE("Actual Size"), 1.},
        {"", -1.},
        {"25%", .25},
        {"50%", .5},
        {"75%", .75},
        {"150%", 1.5},
        {"200%", 2.},
        {"400%", 4.},
        {"800%", 8.},
    };
    return choices;
}
wxString zoomChoiceLabel(const ZoomChoice &choice) {
    return choice.label.empty() ? wxString() : wxGetTranslation(choice.label);
}

class WrappingBar final : public wxPanel {
  public:
    using wxPanel::wxPanel;
#if wxCHECK_VERSION(3, 3, 2)
    wxSize GetMinSizeFromKnownDirection(int direction, int size, int available_other) override {
        auto *sizer = GetSizer();
        return sizer ? sizer->CalcMinSizeFromKnownDirection(direction, size, available_other)
                     : wxDefaultSize;
    }
#else
    bool InformFirstDirection(int direction, int size, int available_other) override {
        auto *sizer = GetSizer();
        if (!sizer || !sizer->InformFirstDirection(direction, size, available_other))
            return false;
        InvalidateBestSize();
        return true;
    }
#endif
};
} // namespace

EditorFrame::EditorFrame(DewarperDocument *document, wxView *view, wxFrame *parent)
    : wxDocChildFrame(document, view, parent, wxID_ANY, "Dewarper"), document_(document) {
    Bind(
        wxEVT_THREAD,
        [this](wxThreadEvent &event) {
            if (!preview_retention_.accepts(event))
                return;
            cached_previews_.clear();
            source_previews_.clear();
            trimPreviewMemory();
        },
        kTrimPreviews);
    initializeProjectDefaults(document_->state);
    document_->state.previews->setImageFormat(cached_image_format_preference);
    engine::setLayerCrops(document_->state, true);
    worker_channel_ = std::make_shared<dewarper::gui::WorkerChannel>(this);
    write_channel_ = std::make_shared<dewarper::gui::WorkerChannel>(this);
    recovery_file_ = newRecoveryFile();
    dewarper::gui::disableNativeTabbing(this);
#ifdef __WXOSX__
    EnableFullScreenView(true);
#endif
    SetMinSize(dipSize(this, 800, 580));
#ifndef __WXOSX__
    SetIcons(dewarper::gui::applicationIcons());
#endif
    makeMenus();
    auto *root = new wxPanel(this);
    auto *horizontal = new wxBoxSizer(wxHORIZONTAL);
    auto *work = new wxPanel(root);
    auto *work_layout = new wxBoxSizer(wxVERTICAL);
    auto *sidebar = new wxPanel(root, wxID_ANY, wxDefaultPosition, dipSize(this, 210, -1));
    auto *sidebar_layout = new wxBoxSizer(wxVERTICAL);
#ifdef __WXOSX__
    dewarper::gui::useSidebarMaterial(sidebar);
#endif
    auto *images_heading = sidebarHeading(sidebar, _("Project Images"));
    sidebar_layout->Add(images_heading, 0, wxALL, dipPixels(this, 12));
    auto heading_label = std::make_shared<dewarper::gui::WrappedLabel>(images_heading);
    sidebar->Bind(wxEVT_SIZE, [heading_label, sidebar](wxSizeEvent &event) {
        heading_label->fit(event.GetSize().x - dipPixels(sidebar, 24));
        event.Skip();
    });
    image_list_ = new dewarper::gui::ImageSidebar(sidebar);
    sidebar_layout->Add(image_list_->layoutWindow(), 1, wxEXPAND | wxLEFT | wxRIGHT,
                        dipPixels(this, 6));
    auto *add_panel = new wxPanel(sidebar, wxID_ANY);
    auto *add_layout = new wxBoxSizer(wxVERTICAL);
    add_images_button_ = new wxButton(add_panel, wxID_ANY, _(L"Add Images…"));
    add_layout->Add(add_images_button_, 0, wxEXPAND);
    add_panel->SetSizer(add_layout);
    sidebar_layout->Add(add_panel, 0, wxEXPAND | wxALL, dipPixels(this, 12));
    sidebar->SetSizer(sidebar_layout);
    sidebar->SetMinSize(dipSize(this, 210, -1));
    horizontal->Add(sidebar, 0, wxEXPAND);
    auto *tools = new WrappingBar(work);
#ifdef __WXOSX__
    dewarper::gui::useBarMaterial(tools);
#endif
    auto *tools_layout = new wxWrapSizer(wxHORIZONTAL, wxREMOVE_LEADING_SPACES);
    const int tool_gap = dipPixels(this, 6);
    edit_controls_button_ = new wxButton(tools, wxID_ANY, buttonLabel(_("Edit &Control Points")));
    edit_crop_button_ = new wxButton(tools, wxID_ANY, buttonLabel(_("Edit Cr&op")));
    for (wxWindow *control :
         std::initializer_list<wxWindow *>{edit_controls_button_, edit_crop_button_})
        tools_layout->Add(control, 0, wxALIGN_CENTER_VERTICAL | wxLEFT | wxTOP | wxBOTTOM,
                          tool_gap);
    tools_layout->AddSpacer(tool_gap);
    auto *zoom_group = makeZoomControls(tools);
    tools_layout->Add(zoom_group, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, tool_gap);
    tools->SetSizer(tools_layout);
    work_layout->Add(tools, 0, wxEXPAND);
    const int full_slider_width = zoom_slider_->GetMinSize().x;
    control_label_ = std::make_unique<dewarper::gui::WrappedLabel>(edit_controls_button_);
    crop_label_ = std::make_unique<dewarper::gui::WrappedLabel>(edit_crop_button_);
    tools->Bind(wxEVT_SIZE, [this, zoom_group, full_slider_width](wxSizeEvent &event) {
        const int available = std::max(1, event.GetSize().x - dipPixels(this, 12));
        if (returning_button_)
            returning_button_->SetMinSize(wxDefaultSize);
        control_label_->fit(available);
        crop_label_->fit(available);
        if (returning_button_)
            returning_button_->SetMinSize({std::min(returning_button_width_, available), -1});
        zoom_group->CalcMin();
        int others = -zoom_slider_->GetMinSize().x;
        for (auto *item : zoom_group->GetChildren())
            others += item->GetMinSizeWithBorder().x;
        const int minimum_slider = dipPixels(this, 40);
        const int gap = dipPixels(this, 6);
        const bool stacked = others + minimum_slider + gap > event.GetSize().x;
        const int fixed_width =
            stacked ? zoom_group->GetItem(std::size_t{0})->GetMinSizeWithBorder().x -
                          zoom_slider_->GetMinSize().x
                    : others;
        const int width =
            std::clamp(event.GetSize().x - fixed_width - gap, minimum_slider, full_slider_width);
        if (width != zoom_slider_->GetMinSize().x)
            zoom_slider_->SetMinSize(wxSize(width, -1));
        zoom_group->SetOrientation(stacked ? wxVERTICAL : wxHORIZONTAL);
        for (auto *item : zoom_group->GetChildren())
            item->SetFlag((item->GetFlag() & ~wxALIGN_CENTER_VERTICAL) |
                          (stacked ? 0 : wxALIGN_CENTER_VERTICAL));
        event.Skip();
    });
    crop_review_bar_ = new wxPanel(work);
#ifdef __WXOSX__
    dewarper::gui::useBarMaterial(crop_review_bar_);
    const wxBitmapBundle review_icon = dewarper::gui::systemSymbolIcon(
        "exclamationmark.triangle.fill", _("Warning"), dewarper::gui::SymbolColour::Multicolour);
#elif wxCHECK_VERSION(3, 1, 6)
    const wxBitmapBundle review_icon = wxArtProvider::GetBitmapBundle(wxART_WARNING, wxART_MENU);
#else
    const wxBitmapBundle review_icon = wxArtProvider::GetBitmap(wxART_WARNING, wxART_MENU);
#endif
    auto *review_layout = new wxBoxSizer(wxHORIZONTAL);
    if (review_icon.IsOk())
        review_layout->Add(new wxStaticBitmap(crop_review_bar_, wxID_ANY, review_icon), 0,
                           wxALIGN_CENTER_VERTICAL | wxLEFT, 2 * tool_gap);
    crop_review_text_ = new wxStaticText(crop_review_bar_, wxID_ANY,
                                         _("The automatic crop would cut into detected content."));
    crop_review_text_->SetMinSize({dipPixels(this, 60), -1});
    review_layout->Add(crop_review_text_, 1, wxALIGN_CENTER_VERTICAL | wxLEFT | wxRIGHT, tool_gap);
    auto *dismiss = new wxButton(crop_review_bar_, wxID_ANY, _("Dismiss"));
    dismiss->SetToolTip(_("Keep this page's crop as it is, and clear its warning"));
    dismiss->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { dismissCropWarning(); });
    review_layout->Add(dismiss, 0, wxALIGN_CENTER_VERTICAL | wxALL, tool_gap);
    crop_review_bar_->SetSizer(review_layout);
    crop_review_bar_->Hide();
    work_layout->Add(crop_review_bar_, 0, wxEXPAND);
    crop_review_label_ = std::make_unique<dewarper::gui::WrappedLabel>(crop_review_text_);
    crop_review_bar_->Bind(wxEVT_SIZE, [this, review_layout, tool_gap](wxSizeEvent &event) {
        int room = event.GetSize().x - 2 * tool_gap;
        for (auto *item : review_layout->GetChildren())
            if (item->GetWindow() != crop_review_text_)
                room -= item->GetMinSizeWithBorder().x;
        const auto shown = crop_review_text_->GetLabel();
        crop_review_label_->fit(room);
        if (crop_review_text_->GetLabel() != shown)
            CallAfter([this] { crop_review_bar_->GetParent()->Layout(); });
        event.Skip();
    });
    correct_panel_ = new wxPanel(work);
    auto *correct_layout = new wxBoxSizer(wxHORIZONTAL);
    correct_message_ = new wxStaticText(correct_panel_, wxID_ANY, wxEmptyString);
    correct_button_ = new wxButton(correct_panel_, wxID_ANY, _("Correct and Preview"));
    correct_button_->SetToolTip(_("Correct this image before the other queued work, and show it"));
    correct_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { correctAndPreview(); });
    locate_button_ = new wxButton(correct_panel_, wxID_ANY, _(L"Locate…"));
    locate_button_->SetToolTip(_("Find the source files that are missing"));
    locate_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { locateSources(); });
    locate_button_->Hide();
    correct_layout->AddStretchSpacer();
    correct_layout->Add(correct_message_, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT,
                        dipPixels(this, 12));
    correct_layout->Add(correct_button_, 0, wxALIGN_CENTER_VERTICAL);
    correct_layout->Add(locate_button_, 0, wxALIGN_CENTER_VERTICAL);
    correct_layout->AddStretchSpacer();
    correct_panel_->SetSizer(correct_layout);
    correct_panel_->Hide();
    work_layout->Add(correct_panel_, 0, wxEXPAND | wxALL, dipPixels(this, 6));
    canvas_ = new ImageCanvas(this, work, application().jobs(), gpu_previews);
    canvas_->Bind(wxEVT_KEY_DOWN, [this](wxKeyEvent &event) {
        if (!pageKey(event))
            event.Skip();
    });
    work_layout->Add(canvas_->view(), 1, wxEXPAND);
    canvas_hints_ = new wxStatusBar(work, wxID_ANY, wxSTB_ELLIPSIZE_END | wxFULL_REPAINT_ON_RESIZE);
#ifdef __WXMSW__
    const auto hints = static_cast<HWND>(canvas_hints_->GetHandle());
    ::SetWindowLong(hints, GWL_STYLE,
                    ::GetWindowLong(hints, GWL_STYLE) | CCS_NOPARENTALIGN | CCS_NORESIZE);
#endif
    canvas_hints_row_height_ = canvas_hints_->GetBestSize().y;
    work_layout->Add(canvas_hints_, 0, wxEXPAND);
    reset_controls_button_ = new wxButton(canvas_hints_, wxID_ANY, _("Reset Staff Points"));
    clear_controls_button_ = new wxButton(canvas_hints_, wxID_ANY, _("Delete All Staff Points"));
    lock_controls_button_ = new wxButton(canvas_hints_, wxID_ANY, _("Lock Staff Points"));
    reset_rectangle_button_ =
        new wxButton(canvas_hints_, wxID_ANY, _("Reset Perspective Rectangle"));
    clear_rectangle_button_ =
        new wxButton(canvas_hints_, wxID_ANY, _("Delete Perspective Rectangle"));
    reset_crop_button_ = new wxButton(canvas_hints_, wxID_ANY, _("Reset Crop"));
    reset_crop_button_->SetToolTip(
        _("Return the box to where it began; a Custom crop to the page's automatic crop, where "
          "the box goes"));
    reset_controls_button_->SetToolTip(
        _("Return this page's staff points to the automatic ones, removing its corrections"));
    clear_controls_button_->SetToolTip(
        _("Delete all of this page's staff points and guides, with their correction; its "
          "perspective rectangle stays"));
    reset_rectangle_button_->SetToolTip(
        _("Return this music page's rectangle to the automatic one, removing its corrections"));
    clear_rectangle_button_->SetToolTip(
        _("Delete this page's perspective rectangle, with its corrections"));
    for (auto *button : {reset_controls_button_, clear_controls_button_, lock_controls_button_,
                         reset_rectangle_button_, clear_rectangle_button_, reset_crop_button_}) {
#ifdef __WXOSX__
        button->SetWindowVariant(wxWINDOW_VARIANT_SMALL);
#endif
        button->Hide();
    }
    wxSize lock_size = lock_controls_button_->GetBestSize();
    lock_controls_button_->SetLabel(_("Unlock Staff Points"));
    lock_controls_button_->InvalidateBestSize();
    lock_size.IncTo(lock_controls_button_->GetBestSize());
    lock_controls_button_->SetMinSize(lock_size);
    reset_crop_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { resetCropBox(); });
    reset_controls_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { resetControlPoints(); });
    clear_controls_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { clearControlPoints(); });
    lock_controls_button_->Bind(wxEVT_BUTTON,
                                [this](wxCommandEvent &) { toggleStaffPointsLock(); });
    reset_rectangle_button_->Bind(wxEVT_BUTTON,
                                  [this](wxCommandEvent &) { resetPerspectiveRectangle(); });
    clear_rectangle_button_->Bind(wxEVT_BUTTON,
                                  [this](wxCommandEvent &) { removePerspectiveRectangle(); });
    corrections_menu_button_ = new wxButton(canvas_hints_, wxID_ANY, _("Corrections"));
#ifdef __WXOSX__
    corrections_menu_button_->SetWindowVariant(wxWINDOW_VARIANT_SMALL);
    const auto menu_arrow = dewarper::gui::systemSymbolBitmap("chevron.down", _("Corrections"), 12);
    const bool text_arrow = !menu_arrow.IsOk();
    corrections_menu_button_->SetLabel(text_arrow ? _("Corrections") + wxS(" ▾")
                                                  : _("Corrections"));
    if (!text_arrow) {
        corrections_menu_button_->SetBitmap(menu_arrow);
        corrections_menu_button_->SetBitmapPosition(wxRIGHT);
    }
#else
    const auto refresh_corrections_icon = [button = corrections_menu_button_] {
        const auto arrow = zoomIcon(button, ZoomIcon::Menu, 12);
        const bool text_arrow = kTextMenuArrow || !arrow.IsOk();
        button->SetLabel(zoomMenuLabel(_("Corrections"), text_arrow));
        button->SetBitmap(text_arrow ? wxBitmapBundle{} : arrow);
        button->SetBitmapPosition(wxRIGHT);
    };
    refresh_corrections_icon();
    corrections_menu_button_->Bind(
        wxEVT_SYS_COLOUR_CHANGED, [this, refresh_corrections_icon](wxSysColourChangedEvent &event) {
            refresh_corrections_icon();
            layoutCanvasHints();
            event.Skip();
        });
#if wxCHECK_VERSION(3, 1, 3)
    corrections_menu_button_->Bind(
        wxEVT_DPI_CHANGED, [this, refresh_corrections_icon](wxDPIChangedEvent &event) {
            event.Skip();
            corrections_menu_button_->CallAfter([this, refresh_corrections_icon] {
                refresh_corrections_icon();
                layoutCanvasHints();
            });
        });
#endif
#endif
    dewarper::gui::setAccessibleName(corrections_menu_button_, _("Corrections"));
    corrections_menu_button_->Hide();
    corrections_menu_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) {
        auto menu = canvasCorrectionsMenu();
        corrections_menu_button_->PopupMenu(menu.get());
    });
    canvas_hints_->Bind(wxEVT_SIZE, [this](wxSizeEvent &event) {
        layoutCanvasHints();
        event.Skip();
    });
    work->SetSizer(work_layout);
    horizontal->Add(work, 1, wxEXPAND);
    makeSettings(root);
#ifdef __WXOSX__
    dewarper::gui::useSidebarMaterial(settings_container_);
#endif
    horizontal->Add(settings_container_, 0, wxEXPAND);
    root->SetSizer(horizontal);
    auto *frame_layout = new wxBoxSizer(wxVERTICAL);
    frame_layout->Add(root, 1, wxEXPAND);
    SetSizer(frame_layout);
    makeStatusArea();
    SetStatusText(wxEmptyString);
    SetDropTarget(new FileDropTarget(this));
    edit_controls_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { toggleControlEditing(); });
    edit_crop_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) {
        if (editingCrop())
            finishCropEditing(true);
        else
            beginCropEditing();
    });
    canvas_->onZoomChanged([this](double) { updateZoomControls(); });
    canvas_->onImageChanged([this] { updateZoomControls(); });
    image_list_->onVisibleRowsChanged([this] {
        if (!closing_)
            prioritizeVisibleRows();
    });
    image_list_->Bind(wxEVT_LISTBOX, [this](wxCommandEvent &) {
        if (!updating_settings_) {
            selectImage();
            updateExportSelection();
        }
    });
    image_list_->Bind(wxEVT_CONTEXT_MENU, &EditorFrame::imageContextMenu, this);
    image_list_->Bind(wxEVT_KEY_DOWN, [this](wxKeyEvent &event) {
        const int key = event.GetKeyCode();
        if ((key == WXK_DELETE || key == WXK_BACK) && !event.AltDown() && !event.ShiftDown())
            removeImage();
        else if (!pageKey(event))
            event.Skip();
    });
    add_images_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { addImagesDialog(); });
    cancel_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { cancelWork(); });
    Bind(wxEVT_CHAR_HOOK, [this](wxKeyEvent &event) {
        if (paneKey(event) || fieldPageKey(event))
            return;
        const bool escape = event.GetKeyCode() == WXK_ESCAPE && event.GetModifiers() == wxMOD_NONE;
#ifdef __WXOSX__
        const bool command_period = event.GetKeyCode() == '.' && event.GetModifiers() == wxMOD_CMD;
#else
        const bool command_period = false;
#endif
        const bool cancel_key = escape || command_period;
        if (cancel_key && editingCrop())
            finishCropEditing(false);
        else if (cancel_key && busy_ && !worker_channel_->isCancelled())
            cancelWork();
        else if (cancel_key && canCancelPageCorrections())
            cancelPageCorrections();
        else
            event.Skip();
    });
    Bind(
        wxEVT_THREAD,
        [this](wxThreadEvent &event) {
            if (worker_channel_->accepts(event))
                SetStatusText(event.GetString());
        },
        kWorkerProgress);
    Bind(wxEVT_THREAD, &EditorFrame::finished, this, kWorkerFinished);
    Bind(wxEVT_THREAD, &EditorFrame::importUpdated, this, kWorkerThumbnail);
    Bind(wxEVT_THREAD, &EditorFrame::cropPreviewFinished, this, kCropPreviewFinished);
    Bind(wxEVT_THREAD, &EditorFrame::displayedPageRendered, this, kDisplayRendered);
    Bind(wxEVT_THREAD, &EditorFrame::editingPreviewFinished, this, kEditingPreviewFinished);
    Bind(wxEVT_THREAD, &EditorFrame::pageEdited, this, kPageEdited);
    Bind(wxEVT_THREAD, &EditorFrame::pageFoldsFound, this, kPageFoldsFound);
    Bind(wxEVT_THREAD, &EditorFrame::taskEnded, this, kTaskEnded);
    Bind(wxEVT_THREAD, &EditorFrame::taskPreviewFinished, this, kTaskPreview);
    Bind(wxEVT_THREAD, &EditorFrame::settingsCopied, this, kSettingsCopied);
    Bind(
        wxEVT_THREAD,
        [](wxThreadEvent &event) {
            const auto call = event.GetPayload<std::shared_ptr<UiCall>>();
            if (call->channel->accepts(event))
                call->call();
        },
        kUiCall);
    Bind(wxEVT_TIMER, [this](wxTimerEvent &) { updateTaskViews(); }, task_view_timer_.GetId());
    Bind(wxEVT_TIMER, [this](wxTimerEvent &) { refreshSidebar(); }, sidebar_timer_.GetId());
    Bind(
        wxEVT_TIMER, [this](wxTimerEvent &) { reconcilePreviewMemory(); },
        preview_account_timer_.GetId());
    Bind(
        wxEVT_TIMER, [this](wxTimerEvent &) { publishQualityPreview(); },
        quality_preview_timer_.GetId());
    Bind(wxEVT_TIMER, [this](wxTimerEvent &) { pumpTasks(); }, task_pump_timer_.GetId());
    Bind(
        wxEVT_TIMER, [this](wxTimerEvent &) { retryChangedSources(); },
        source_retry_timer_.GetId());
    Bind(wxEVT_TIMER, [this](wxTimerEvent &) { writeRecovery(); }, recovery_timer_.GetId());
    Bind(wxEVT_TIMER, [this](wxTimerEvent &) { showWaitingAlerts(); }, alert_timer_.GetId());
    Bind(
        wxEVT_TIMER, [this](wxTimerEvent &) { prunePreviewCache(); }, cache_cleanup_timer_.GetId());
    cache_cleanup_timer_.Start(1000);
    refreshEditor();
    SetSize(dipSize(this, 1280, 880));
    SetName("ProjectWindow");
    wxPersistentRegisterAndRestore(this);
    const auto covers_another = [this] {
        for (auto *other : wxTopLevelWindows)
            if (other != this && dynamic_cast<EditorFrame *>(other) &&
                other->GetPosition() == GetPosition())
                return true;
        return false;
    };
    for (int attempt = 0; attempt < 20 && covers_another(); ++attempt)
        SetPosition(GetPosition() + wxPoint(dipPixels(this, 24), dipPixels(this, 24)));
}

EditorFrame::~EditorFrame() {
    unregisterRecentMenu(recent_menu_);
    disconnectWorker();
    if (wxTheApp && wxEventLoopBase::GetActive())
        writer_.enqueue([] { wxTheApp->CallAfter([] { application().projectClosed(); }); });
}

void EditorFrame::makeStatusArea() {
#ifdef __WXOSX__
    const wxString reveal_label = _("Show in Finder");
#elif defined(__WXMSW__)
    const wxString reveal_label = _("Show in File Explorer");
#else
    const wxString reveal_label = _("Open Folder");
#endif
    auto *bar = CreateStatusBar(6);
    progress_ = new wxGauge(bar, wxID_ANY, 100, wxDefaultPosition, wxDefaultSize,
                            wxGA_HORIZONTAL | wxGA_SMOOTH);
    cancel_button_ = new wxButton(bar, wxID_ANY, _(L"Canceling…"));
    tasks_button_ = new wxButton(bar, wxID_ANY, buttonLabel(_("&Queue")));
    show_exports_button_ = new wxButton(bar, wxID_ANY, reveal_label);
    warnings_button_ = new wxButton(bar, wxID_ANY, buttonLabel(_("&Warnings")));
#ifdef __WXOSX__
    for (wxWindow *control : std::initializer_list<wxWindow *>{
             progress_, cancel_button_, tasks_button_, show_exports_button_, warnings_button_})
        control->SetWindowVariant(wxWINDOW_VARIANT_SMALL);
#endif
    cancel_button_->SetMinSize(cancel_button_->GetBestSize());
    cancel_button_->SetLabel(_("Cancel"));
#ifdef __WXOSX__
    cancel_button_->SetToolTip(_(L"Stop the current work (Esc or ⌘.)"));
#else
    cancel_button_->SetToolTip(_("Stop the current work (Esc)"));
#endif
    progress_->Hide();
    cancel_button_->Hide();
    bar->SetMinHeight(warnings_button_->GetBestSize().y);
    bar->Bind(wxEVT_SIZE, [this](wxSizeEvent &event) {
        const int height = event.GetSize().y;
        if (height > 0 && height != canvas_hints_height_) {
            canvas_hints_height_ = height;
            layoutCanvasHints();
        }
        layoutStatusArea();
        event.Skip();
    });
    Bind(wxEVT_TIMER, [this](wxTimerEvent &) { progress_->Pulse(); }, progress_timer_.GetId());
    tasks_button_->SetToolTip(_("Show the queue of corrections, previews and exports"));
    tasks_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { showTasks(); });
    show_exports_button_->Hide();
    warnings_button_->Hide();
    show_exports_button_->SetToolTip(_("Show the files written by the last export"));
    show_exports_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { revealExports(); });
    warnings_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { showWarnings(); });
    layoutStatusArea();
}

void EditorFrame::layoutStatusArea() {
    auto *bar = GetStatusBar();
    if (!bar)
        return;
    const int padding = dipPixels(this, 8);
    const std::array<wxWindow *, 5> controls{show_exports_button_, warnings_button_, progress_,
                                             cancel_button_, tasks_button_};
    const std::array<int, 5> preferred{
        show_exports_button_->GetBestSize().x, warnings_button_->GetBestSize().x,
        dipPixels(this, 120), cancel_button_->GetMinSize().x, tasks_button_->GetBestSize().x};
    int widths[6] = {-1, 0, 0, 0, 0, 0};
    for (std::size_t index = 0; index < controls.size(); ++index)
        widths[index + 1] = controls[index]->IsShown() ? preferred[index] + padding : 0;
    bar->SetStatusWidths(6, widths);
    for (std::size_t index = 0; index < controls.size(); ++index) {
        wxRect field;
        if (controls[index]->IsShown() && bar->GetFieldRect(static_cast<int>(index + 1), field))
            controls[index]->SetSize(field.Deflate(padding / 4, 1));
    }
}

void EditorFrame::layoutCanvasHints() {
    if (laying_out_canvas_hints_)
        return;
    using Row = std::vector<wxButton *>;
    std::vector<Row> groups;
    if (canvas_control_actions_)
        groups = {{reset_controls_button_, clear_controls_button_, lock_controls_button_},
                  {reset_rectangle_button_, clear_rectangle_button_}};
    if (canvas_crop_actions_)
        groups.push_back({reset_crop_button_});
    const int padding = dipPixels(this, 8);
    const auto row_width = [padding](const Row &row) {
        int width = 0;
        for (auto *button : row)
            width += button->GetBestSize().x + padding;
        return width;
    };
    Row all;
    for (const auto &group : groups)
        all.insert(all.end(), group.begin(), group.end());
    const int width = canvas_hints_->GetClientSize().x;
    std::vector<Row> rows;
    if (!all.empty() && (width <= 0 || row_width(all) <= width))
        rows.push_back(all);
    else
        for (const auto &group : groups) {
            if (row_width(group) <= width)
                rows.push_back(group);
            else
                for (auto *button : group)
                    rows.push_back({button});
        }
    const bool overflow = canvas_control_actions_ &&
                          (std::any_of(all.begin(), all.end(),
                                       [width, padding](wxButton *button) {
                                           return button->GetBestSize().x + padding > width;
                                       }) ||
                           rows.size() * std::max(1, canvas_hints_height_) >
                               canvas_hints_->GetParent()->GetClientSize().y / 3);
    for (auto *button : {reset_controls_button_, clear_controls_button_, lock_controls_button_,
                         reset_rectangle_button_, clear_rectangle_button_})
        button->Show(canvas_control_actions_ && !overflow);
    reset_crop_button_->Show(canvas_crop_actions_);
    corrections_menu_button_->Show(overflow);
    if (overflow)
        rows = {{corrections_menu_button_}};
    int block = 0;
    for (const auto &row : rows)
        block = std::max(block, row_width(row));
    const int base = canvas_hints_height_ > 0 ? canvas_hints_height_ : canvas_hints_row_height_;
    const int count = static_cast<int>(rows.size());
    const int height = base * std::max(count, 1);
    const int fields = rows.empty() ? 1 : 2;
    const int widths[2] = {-1, block};
    if (canvas_hints_->GetFieldsCount() != fields)
        canvas_hints_->SetFieldsCount(fields, widths);
    else
        canvas_hints_->SetStatusWidths(fields, widths);
    if (height != canvas_hints_->GetMinSize().y) {
        canvas_hints_->SetMinSize(wxSize(-1, height));
        laying_out_canvas_hints_ = true;
        canvas_hints_->GetParent()->Layout();
        laying_out_canvas_hints_ = false;
    }
    wxRect field;
    if (rows.empty() || !canvas_hints_->GetFieldRect(1, field))
        return;
    for (int index = 0; index < count; ++index) {
        const int top = field.y + field.height * index / count;
        const int bottom = field.y + field.height * (index + 1) / count;
        int left = field.GetRight() + 1 - row_width(rows[index]);
        for (auto *button : rows[index]) {
            const int slot = button->GetBestSize().x + padding;
            button->SetSize(wxRect(left, top, slot, bottom - top).Deflate(padding / 4, 1));
            left += slot;
        }
    }
}

std::unique_ptr<wxMenu> EditorFrame::canvasCorrectionsMenu() {
    auto menu = std::make_unique<wxMenu>();
    for (auto *button : {reset_controls_button_, clear_controls_button_, lock_controls_button_,
                         reset_rectangle_button_, clear_rectangle_button_}) {
        const int id = button->GetId();
        menu->Append(id, button->GetLabel())->Enable(button->IsEnabled());
        menu->Bind(
            wxEVT_MENU,
            [this, button](wxCommandEvent &) {
                if (!canvas_control_actions_ || !button->IsEnabled())
                    return;
                wxCommandEvent command(wxEVT_BUTTON, button->GetId());
                command.SetEventObject(button);
                button->GetEventHandler()->ProcessEvent(command);
            },
            id);
    }
    return menu;
}

void EditorFrame::updateProgress() {
    const auto total = tasks_.progressTotal();
    const bool pulse = busy_ || saving() || plan_channel_;
    const bool show = total > 0 || pulse;
    if (total) {
        progress_timer_.Stop();
        progress_->SetValue(static_cast<int>(100 * tasks_.completedCount() / total));
        const wxString running = wxPLURAL("%zu of %zu tasks done", "%zu of %zu tasks done", total);
        const wxString paused = wxPLURAL("Queue paused: %zu of %zu tasks done",
                                         "Queue paused: %zu of %zu tasks done", total);
        progress_->SetToolTip(
            wxString::Format(tasks_.paused() ? paused : running, tasks_.completedCount(), total));
    } else if (pulse) {
        if (!progress_timer_.IsRunning()) {
            progress_->Pulse();
            progress_timer_.Start(100);
        }
        progress_->UnsetToolTip();
    } else {
        progress_timer_.Stop();
        progress_->SetValue(0);
    }
    if (progress_->IsShown() != show) {
        progress_->Show(show);
        layoutStatusArea();
    }
#ifdef __WXOSX__
    const bool working = pulse || (tasks_.active() && !tasks_.paused());
    if (working && !working_)
        working_ = std::make_unique<dewarper::gui::UserActivity>("Correcting and exporting images");
    else if (!working)
        working_.reset();
#endif
    showExportProgress();
}

void EditorFrame::showExportProgress() {
    if (!exportActive()) {
        releaseExportNames();
        export_batches_.clear();
    }
    const auto progress = exportProgress();
    if (progress == shown_export_progress_)
        return;
    shown_export_progress_ = progress;
#if defined(__WXMSW__) && wxCHECK_VERSION(3, 1, 0) && wxUSE_TASKBARBUTTON
    if (auto *button = MSWGetTaskBarButton()) {
        if (!progress)
            button->SetProgressState(wxTASKBAR_BUTTON_NO_PROGRESS);
        else if (progress->done == progress->total)
            button->SetProgressState(wxTASKBAR_BUTTON_INDETERMINATE);
        else {
            button->SetProgressState(wxTASKBAR_BUTTON_NORMAL);
            button->SetProgressRange(static_cast<int>(progress->total));
            button->SetProgressValue(static_cast<int>(progress->done));
        }
    }
#endif
    application().exportProgressChanged();
    updateShutdownBlockReason();
}

std::optional<EditorFrame::ExportProgress> EditorFrame::exportProgress() const {
    if (closing_ || !exportActive())
        return std::nullopt;
    ExportProgress progress;
    for (const auto &task : tasks_.tasks())
        progress.waiting = progress.waiting || (task.kind == dewarper::gui::TaskKind::Export &&
                                                task.active() && task.after_corrections);
    for (const auto &batch : export_batches_) {
        const auto planned = batch->plan.jobs.size();
        progress.total += planned;
        progress.done += planned - std::min(planned, batch->remaining);
    }
    return progress;
}

void EditorFrame::updateShutdownBlockReason() {
#ifdef __WXMSW__
    wxString reason;
    if (!closing_) {
        const bool unsaved = document_->IsModified(), exporting = exportActive();
        reason = unsaved && exporting
                     ? _("This project has unsaved changes, and its export is still running.")
                 : unsaved   ? _("This project has unsaved changes.")
                 : exporting ? _("This project's export is still running.")
                             : wxString();
    }
    if (reason == shutdown_block_reason_)
        return;
    shutdown_block_reason_ = reason;
    dewarper::gui::setShutdownBlockReason(this, reason);
#endif
}

void EditorFrame::refreshTaskViews() {
    if (!closing_ && !task_view_timer_.IsRunning())
        task_view_timer_.StartOnce(200);
}

void EditorFrame::updateTaskViews() {
    if (closing_)
        return;
    updateProgress();
    if (task_window_)
        task_window_->update(tasks_);
    updateCorrectPanel();
}

void EditorFrame::updateCorrectPanel() {
    wxString message;
    bool missing = false;
    if (displayed_page_ && sourceIsMissing(std::get<0>(*displayed_page_))) {
        missing = true;
        message = _("The source file of this image is missing.");
    } else if (const auto *image = selectedPendingImage()) {
        const auto *task = tasks_.findWork(image->inspected ? dewarper::gui::TaskKind::Correction
                                                            : dewarper::gui::TaskKind::Inspect,
                                           image->source, image->frame);
        if (!deferred_sources_.count(image->key()) && (!task || !task->active())) {
            const auto failure = failed_imports_.find(image->key());
            if (failure != failed_imports_.end())
                message = wxString::Format(_("This image could not be corrected: %s"),
                                           displayText(failure->second.text()));
            else if (task && task->state == dewarper::gui::TaskState::Failed)
                message = _("This image could not be corrected.");
            else
                message = _("This image has not been corrected.");
        }
    }
    const bool show = !message.empty();
    if (correct_message_->GetLabel() != message)
        correct_message_->SetLabel(message);
    correct_button_->Enable(!busy_);
    if (correct_button_->IsShown() == missing || locate_button_->IsShown() != missing) {
        correct_button_->Show(!missing);
        locate_button_->Show(missing);
        correct_panel_->Layout();
    }
    if (correct_panel_->IsShown() != show) {
        correct_panel_->Show(show);
        correct_panel_->GetParent()->Layout();
    }
}

void EditorFrame::SetTitle(const wxString &title) {
    wxDocChildFrame::SetTitle(title);
    retitleTasks();
}

void EditorFrame::retitleTasks() {
    if (task_window_)
        task_window_->SetTitle(wxString::Format(_(L"Queue — %s"), projectName(*document_)));
}

void EditorFrame::showTasks() {
    if (!task_window_) {
        dewarper::gui::TaskWindow::Actions actions;
        actions.set_paused = [this](bool paused) { setTasksPaused(paused); };
        actions.cancel = [this](std::uint64_t id) { cancelTask(id); };
        actions.resume = [this](std::uint64_t id) { resumeTask(id); };
        actions.show = [this](std::uint64_t id) { showTaskImage(id); };
        actions.requeue_corrections = [this] { requeueCorrections(); };
        actions.can_requeue_corrections = [this] { return canRequeueCorrections(); };
        actions.image_label = [this](const dewarper::gui::Task &task) {
            if (!task.images.empty())
                return wxString::Format(
                    wxPLURAL("%zu Selected Images", "%zu Selected Images", task.images.size()),
                    task.images.size());
            if (task.source.empty())
                return _("All Images");
            auto label = displayName(task.source);
            if (task.kind != dewarper::gui::TaskKind::Inspect && task.frame > 0)
                label += wxS(" · ") + wxString::Format(_("TIFF page %zu"), task.frame + 1);
            if ((task.kind == dewarper::gui::TaskKind::Preview ||
                 task.kind == dewarper::gui::TaskKind::ApplySettings) &&
                task.page < 2)
                for (const auto &image : document_->state.images)
                    if (sourceKey(*image.document) == SourceKey{task.source, task.frame} &&
                        image.document->pages.size() == 2) {
                        label += wxS(" · ") + (task.page ? _("Page B") : _("Page A"));
                        break;
                    }
            return label;
        };
        actions.kind_label = [](const dewarper::gui::Task &task) {
            if (task.kind != dewarper::gui::TaskKind::ApplySettings || task.batch.index() == 0)
                return wxString();
            switch (std::get<std::shared_ptr<SettingsCopy>>(task.batch)->operation) {
            case SettingsCopy::Operation::CorrectAgain:
                return _("Correct Again");
            case SettingsCopy::Operation::ResetControlPoints:
                return _("Reset Staff Points");
            default:
                return wxString();
            }
        };
        task_window_ = new dewarper::gui::TaskWindow(this, _("Queue"), std::move(actions));
    }
    retitleTasks();
    task_window_->update(tasks_);
    task_window_->Show();
    task_window_->Raise();
}

void EditorFrame::showTaskImage(std::uint64_t id) {
    const auto *task = tasks_.find(id);
    if (!task || busy_)
        return;
    for (std::size_t row = 0; row < sidebar_pages_.size(); ++row)
        if (sidebar_pages_[row].source == SourceKey{task->source, task->frame}) {
            image_list_->selectOnly(static_cast<int>(row));
            selectImage();
            Raise();
            return;
        }
}

void EditorFrame::cancelWork() {
    if (!busy_) {
        cancelPageCorrections();
        return;
    }
    if (worker_channel_->isCancelled())
        return;
    worker_channel_->cancel();
    SetStatusText(_(L"Canceling at the next processing boundary…"));
    refreshEditor();
}

#ifdef __WXOSX__
void EditorFrame::SetRepresentedFilename(const wxString &filename) {
    wxDocChildFrame::SetRepresentedFilename(filename);
    dewarper::gui::useProjectIcon(this);
}
#endif

void EditorFrame::revealExports() {
    if (!revealFiles(last_exports_))
        SetStatusText(_("The exported files are no longer in their folders."));
}

void EditorFrame::beginClosing() {
    task_pump_timer_.Stop();
    source_retry_timer_.Stop();
    alert_timer_.Stop();
    closing_ = true;
    cache_cleanup_timer_.Stop();
    if (cache_conversion_channel_)
        cache_conversion_channel_->disconnect();
    if (cache_cleanup_channel_)
        cache_cleanup_channel_->disconnect();
    if (exported_all_successfully_ &&
        wxConfigBase::Get()->ReadBool(kClearCacheAfterExportKey, true))
        writer_.enqueue([previews = document_->state.previews] { previews->clearAndSuspend(); });
    canvas_->setPreview({});
    canvas_->setEditingEnabled(false);
    crop_editing_.reset();
    crop_mode_active_ = false;
    export_sizing_timer_.Stop();
    crop_margin_timer_.Stop();
    task_view_timer_.Stop();
    sidebar_timer_.Stop();
    preview_account_timer_.Stop();
    quality_preview_timer_.Stop();
    pending_quality_preview_.reset();
    pending_quality_pages_.clear();
    progress_timer_.Stop();
    tasks_.clear();
    deferred_imports_.clear();
    deferred_sources_.clear();
    plans_waiting_.clear();
    removeRecovery();
#ifdef __WXOSX__
    working_.reset();
#endif
    releaseExportBatches();
    application().exportProgressChanged();
    updateShutdownBlockReason();
    if (task_window_)
        task_window_->Destroy();
}

void EditorFrame::disconnectWorker() {
    task_pump_timer_.Stop();
    preview_account_timer_.Stop();
    quality_preview_timer_.Stop();
    pending_quality_preview_.reset();
    pending_quality_pages_.clear();
    if (live_control_channel_)
        live_control_channel_->disconnect();
    cache_cleanup_timer_.Stop();
    if (cache_cleanup_channel_)
        cache_cleanup_channel_->disconnect();
    if (cache_conversion_channel_)
        cache_conversion_channel_->disconnect();
    discardEditingPreview();
    preview_retention_.disconnect();
    for (const auto &[source, channel] : crop_preview_channels_)
        channel->disconnect();
    crop_preview_channels_.clear();
    if (display_channel_)
        display_channel_->disconnect();
    if (source_check_channel_)
        source_check_channel_->disconnect();
    if (worker_channel_)
        worker_channel_->disconnect();
    if (page_folds_channel_)
        page_folds_channel_->disconnect();
    for (const auto &[image, edit] : page_edits_)
        edit.channel->disconnect();
    if (plan_channel_)
        plan_channel_->disconnect();
    if (write_channel_)
        write_channel_->disconnect();
}

void EditorFrame::refreshEditor() {
    updateEnabledState();
    reconcileEditorWork();
    restorePageFieldFocus();
}

void EditorFrame::updateEnabledState() {
    canvas_->setWaitingForCorrection(selectedPendingImage() &&
                                     (editing_control_points_ || editingCrop()));
    auto &state = document_->state;
    const bool current_is_displayed =
        !state.images.empty() && displayed_page_ && *displayed_page_ == previewKey(state.current());
    const bool ready = !busy_ && current_is_displayed;
    const bool state_settled = stateSettled(), export_editable = exportEditable();
    for (auto *control : {scale_setting_, height_setting_, width_setting_})
        control->Enable(export_editable);
    rotate_left_button_->Enable(export_editable);
    rotate_right_button_->Enable(export_editable);
    settings_->Enable(canChangeImportSettings());
    crop_page_->content()->Enable(canChangeCropSettings());
    export_page_->content()->Enable(state_settled);
    apply_settings_button_->Enable(canCopySettings());
    updateExportSelection();
    export_all_button_->Enable(canExportAll());
    image_list_->Enable(true);
    add_images_button_->Enable(!busy_);
    const bool cancelling = busy_ && worker_channel_->isCancelled();
    const bool cancellable = busy_ || canCancelPageCorrections();
    if (cancel_button_->IsShown() != cancellable) {
        cancel_button_->Show(cancellable);
        layoutStatusArea();
    }
    cancel_button_->Enable(!cancelling);
    const wxString cancel_label = cancelling ? _(L"Canceling…") : _("Cancel");
    if (cancel_button_->GetLabel() != cancel_label)
        cancel_button_->SetLabel(cancel_label);
    updateProgress();
    output_directory_->Enable(state_settled &&
                              projectExportDestination(state) == ExportDestination::SelectedFolder);
    updateCorrectPanel();
    const bool mode_available =
        (state_settled && !busy_ && selectedPendingImage()) ||
        (ready && !state.current().renderOptions(state.current().page).diagnostic);
    const bool changing = pageChanging();
    if (following_picture_ && !pictureFollows())
        following_picture_.reset();
    if (changing || shown_changing_)
        canvas_->setLoading(changing || display_channel_ ||
                            (editing_preview_requested_ &&
                             (editingCrop() || editing_control_points_) &&
                             !canvas_->showsCropEditor() && !canvas_->showsControlPointPreview()));
    shown_changing_ = changing;
    const bool controls_available = editablePage() && !changing;
    edit_controls_button_->Enable(editing_control_points_ || mode_available);
    edit_crop_button_->Enable(editingCrop() || mode_available);
#ifdef __WXOSX__
    const wxString edit_shortcut = wxS(" (⌘↩)"), crop_shortcut = wxS(" (⌘K)");
#else
    const wxString edit_shortcut = " (Ctrl+Enter)", crop_shortcut = " (Ctrl+K)";
#endif
    wxButton *const returning = editingCrop()             ? edit_crop_button_
                                : editing_control_points_ ? edit_controls_button_
                                                          : nullptr;
    if (returning != returning_button_) {
        auto *const tools = edit_controls_button_->GetParent();
        if (returning_button_) {
            control_label_->setLabel(buttonLabel(_("Edit &Control Points")));
            crop_label_->setLabel(buttonLabel(_("Edit Cr&op")));
            for (auto *button : {edit_controls_button_, edit_crop_button_}) {
                button->SetMinSize(wxDefaultSize);
                button->InvalidateBestSize();
                button->Show();
            }
            tools->Layout();
        }
        if (returning) {
            const wxRect points = edit_controls_button_->GetRect();
            const wxRect crop = edit_crop_button_->GetRect();
            const int width =
                points.y == crop.y ? crop.GetRight() - points.GetLeft() + 1 : points.width;
            auto *const other =
                returning == edit_crop_button_ ? edit_controls_button_ : edit_crop_button_;
            if (FindFocus() == other)
                returning->SetFocus();
            other->Hide();
            (returning == edit_controls_button_ ? control_label_ : crop_label_)
                ->setLabel(_("Return to Preview"));
            returning->InvalidateBestSize();
            returning_button_width_ = std::max(width, returning->GetBestSize().x);
            returning->SetMinSize(wxSize(returning_button_width_, -1));
        }
        returning_button_ = returning;
        tools->GetParent()->Layout();
        tools->Layout();
    }
    const wxString edit_tip = returning == edit_controls_button_
                                  ? _("Return to the corrected preview") + edit_shortcut
                                  : _("Edit the correction's control points") + edit_shortcut;
    if (edit_controls_button_->GetToolTipText() != edit_tip)
        edit_controls_button_->SetToolTip(edit_tip);
    const wxString crop_tip = returning == edit_crop_button_
                                  ? _("Apply the crop and return to the preview") + crop_shortcut
                                  : _("Adjust the page's crop") + crop_shortcut;
    if (edit_crop_button_->GetToolTipText() != crop_tip)
        edit_crop_button_->SetToolTip(crop_tip);
    const wxString crop_tab_label = editingCrop() ? _("Done") : buttonLabel(_("Edit Crop"));
    if (crop_tab_edit_button_->GetLabel() != crop_tab_label)
        crop_tab_edit_button_->SetLabel(crop_tab_label);
    if (crop_tab_edit_button_->GetToolTipText() != crop_tip)
        crop_tab_edit_button_->SetToolTip(crop_tip);
    crop_tab_edit_button_->Enable(edit_crop_button_->IsEnabled());
    crop_tab_reset_button_->Enable(canResetCrop());
    canvas_->setEditingEnabled(controls_available && editing_control_points_);
    canvas_->showApplyChanges(laggingView() != nullptr);
    const bool locked = canvas_->staffPointsLocked();
    const wxString lock_label = locked ? _("Unlock Staff Points") : _("Lock Staff Points");
    if (lock_controls_button_->GetLabel() != lock_label)
        lock_controls_button_->SetLabel(lock_label);
    const wxString lock_tip =
        locked ? _("Let the staff points be chosen, moved, deleted and added")
               : _("Keep the staff points from being chosen, moved, deleted or added, so that a "
                   "drag on the perspective rectangle's side bends it");
    if (lock_controls_button_->GetToolTipText() != lock_tip)
        lock_controls_button_->SetToolTip(lock_tip);
    const bool editing = editing_control_points_ && controls_available;
    const bool cropping = canvas_->showsCropEditor();
    if (canvas_control_actions_ != editing || canvas_crop_actions_ != cropping) {
        canvas_control_actions_ = editing;
        canvas_crop_actions_ = cropping;
        layoutCanvasHints();
    }
    if (editing) {
        const auto &image = state.current();
        reset_controls_button_->Enable(controls_available && !automaticControlPoints());
        clear_controls_button_->Enable(controls_available &&
                                       engine::controlPointsClearable(*image.document, image.page));
        reset_rectangle_button_->Enable(
            controls_available &&
            engine::perspectiveRectangleResettable(*image.document, image.page));
        clear_rectangle_button_->Enable(
            controls_available && engine::perspectiveRectangleShown(*image.document, image.page));
    }
    updateCropReviewBar();
}

void EditorFrame::reconcileEditorWork() {
    if (closing_)
        return;
    prepareEditingPreview();
    refreshPageFolds();
    resumeCropEditing();
    resumeControlPreview();
}

wxBoxSizer *EditorFrame::makeZoomControls(wxWindow *parent) {
    auto *row = new wxBoxSizer(wxHORIZONTAL);
    auto *adjustments = new wxBoxSizer(wxHORIZONTAL);
    row->Add(adjustments, 0, wxALIGN_CENTER_VERTICAL);
    auto *part = adjustments;
    const int gap = dipPixels(this, 6);
    const auto add = [&](wxWindow *control) {
        part->Add(control, 0, wxALIGN_CENTER_VERTICAL | wxLEFT | wxTOP | wxBOTTOM, gap);
    };
    const auto add_slider = [&](int width) {
        zoom_slider_ = new wxSlider(parent, wxID_ANY, kZoomSliderFit, 0, kZoomSliderPositions,
                                    wxDefaultPosition, dipSize(this, width, -1),
                                    wxSL_HORIZONTAL | wxSL_TICKS | wxSL_BOTTOM);
#ifdef __WXOSX__
        dewarper::gui::configureZoomSlider(zoom_slider_);
#else
        zoom_slider_->ClearTicks();
        zoom_slider_->SetTick(kZoomSliderFit);
#endif
        zoom_slider_->SetLineSize(25);
        zoom_slider_->SetPageSize(100);
        zoom_slider_->SetToolTip(_("Zoom (center tick: Zoom to Fit)"));
        dewarper::gui::setAccessibleName(zoom_slider_, _("Zoom"));
        zoom_slider_->Bind(wxEVT_SLIDER, [this](wxCommandEvent &) {
            const int position = zoom_slider_->GetValue();
            const double fit = canvas_->fitZoom();
            const double zoom = zoomAtSliderPosition(position, fit);
            const int previous = zoomSliderPosition(canvas_->zoom(), fit);
            const bool crossed_fit = (previous < kZoomSliderFit && position > kZoomSliderFit) ||
                                     (previous > kZoomSliderFit && position < kZoomSliderFit);
            const bool dragging = wxGetMouseState().LeftIsDown();
            const int tolerance = std::max(1, kZoomSliderPositions * dipPixels(zoom_slider_, 2) /
                                                  std::max(1, zoom_slider_->GetClientSize().x));
            if (zoom == fit || (dragging && std::abs(position - kZoomSliderFit) <= tolerance) ||
                (!dragging && crossed_fit))
                canvas_->fitToWindow();
            else
                canvas_->setZoom(zoom);
        });
        zoom_slider_->Bind(wxEVT_LEFT_DOWN, [this](wxMouseEvent &event) {
            const int centre = zoom_slider_->GetClientSize().x / 2;
            if (std::abs(event.GetX() - centre) <= dipPixels(zoom_slider_, 3)) {
                zoom_slider_->SetFocus();
                canvas_->fitToWindow();
            }
            event.Skip();
        });
        add(zoom_slider_);
    };
    wxString widest = wxString::Format("%d%%", wxRound(kMaximumZoom * 100));
    for (const wxString &title : {_("Zoom to Fit"), _("Actual Size")})
        if (parent->GetTextExtent(title).x > parent->GetTextExtent(widest).x)
            widest = title;
#ifdef __WXOSX__
    zoom_segments_ = dewarper::gui::createZoomSegments(parent, [this](bool in) { stepZoom(in); });
    add(zoom_segments_);
    add_slider(160);
    std::vector<wxString> labels;
    for (const auto &choice : zoomChoices())
        labels.push_back(zoomChoiceLabel(choice));
    zoom_menu_ = dewarper::gui::createPullDownButton(parent, labels, widest, [this](int choice) {
        chooseZoom(static_cast<std::size_t>(choice));
    });
    zoom_menu_->SetToolTip(_("Zoom"));
    dewarper::gui::setAccessibilityLabel(zoom_menu_, _("Zoom level"));
    part = row;
    add(zoom_menu_);
#else
    const auto zoom_button = [&](bool in) {
        auto *button = new wxButton(parent, wxID_ANY, wxEmptyString, wxDefaultPosition,
                                    wxDefaultSize, wxBU_EXACTFIT);
        const auto icon = in ? ZoomIcon::In : ZoomIcon::Out;
        const auto refresh_icon = [button, icon, in] {
#ifdef __WXMSW__
            (void)in;
            showZoomGlyph(button, icon, 16);
#else
            const auto bitmap = zoomIcon(button, icon, 16);
#if defined(__WXGTK__) && !wxCHECK_VERSION(3, 3, 0)
            dewarper::gui::setLegacyGtkButtonIcon(button, bitmap, in ? wxS("+") : wxS("−"));
#else
            button->SetBitmap(bitmap);
            button->SetLabel(bitmap.IsOk() ? wxString() : in ? wxS("+") : wxS("−"));
#endif
#endif
            button->SetMinSize(wxDefaultSize);
            const auto best = button->GetBestSize();
            button->SetMinSize(wxSize(std::max(best.x, best.y + dipPixels(button, 4)), best.y));
        };
        refresh_icon();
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
        button->SetToolTip(in ? _("Zoom In") : _("Zoom Out"));
        dewarper::gui::setAccessibleName(button, in ? _("Zoom in") : _("Zoom out"));
        button->Bind(wxEVT_BUTTON, [this, in](wxCommandEvent &) { stepZoom(in); });
        return button;
    };
    zoom_out_button_ = zoom_button(false);
    zoom_in_button_ = zoom_button(true);
    add(zoom_out_button_);
    adjustments->Add(zoom_in_button_, 0, wxALIGN_CENTER_VERTICAL | wxTOP | wxBOTTOM, gap);
    add_slider(160);
    zoom_menu_button_ = new wxButton(parent, wxID_ANY, widest);
    const auto arrow = zoomIcon(zoom_menu_button_, ZoomIcon::Menu, 12);
    zoom_text_arrow_ = kTextMenuArrow || !arrow.IsOk();
    zoom_menu_button_->SetLabel(zoomMenuLabel(widest, zoom_text_arrow_));
    if (!zoom_text_arrow_) {
        zoom_menu_button_->SetBitmap(arrow);
        zoom_menu_button_->SetBitmapPosition(wxRIGHT);
        zoom_menu_button_->Bind(wxEVT_SYS_COLOUR_CHANGED, [this](wxSysColourChangedEvent &event) {
            zoom_menu_button_->SetBitmap(zoomIcon(zoom_menu_button_, ZoomIcon::Menu, 12));
            event.Skip();
        });
    }
    zoom_menu_button_->SetMinSize(zoom_menu_button_->GetBestSize());
    zoom_menu_button_->SetToolTip(_("Zoom"));
    dewarper::gui::setAccessibleName(zoom_menu_button_, _("Zoom level"));
    zoom_menu_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) { showZoomMenu(); });
    part = row;
    add(zoom_menu_button_);
#endif
    return row;
}

void EditorFrame::stepZoom(bool in) { canvas_->setZoom(steppedZoom(canvas_->zoom(), in)); }

void EditorFrame::chooseZoom(std::size_t choice) {
    const auto &choices = zoomChoices();
    if (choice >= choices.size() || choices[choice].zoom < 0. || !canvas_->hasImage())
        return;
    if (choices[choice].zoom == 0.)
        canvas_->fitToWindow();
    else if (choices[choice].zoom == 1.)
        canvas_->actualSize();
    else
        canvas_->setZoom(choices[choice].zoom);
}

void EditorFrame::showZoomMenu() {
    if (!zoom_menu_button_)
        return;
    wxMenu menu;
    const auto &choices = zoomChoices();
    for (std::size_t index = 0; index < choices.size(); ++index) {
        if (choices[index].label.empty()) {
            menu.AppendSeparator();
            continue;
        }
        const int id = wxWindow::NewControlId();
        menu.Append(id, zoomChoiceLabel(choices[index]));
        menu.Bind(wxEVT_MENU, [this, index](wxCommandEvent &) { chooseZoom(index); }, id);
    }
    zoom_menu_button_->PopupMenu(&menu, 0, zoom_menu_button_->GetSize().y);
}

void EditorFrame::updateZoomControls() {
    const bool shown = canvas_->hasImage();
    const double zoom = canvas_->zoom();
    const double fit = canvas_->fitZoom();
    const bool fitted = canvas_->fitMode() && std::abs(zoom - fit) <= fit * 1e-9;
    const wxString percent = shown ? wxString::Format("%d%%", wxRound(zoom * 100.)) : wxString();
    const wxString text = fitted                      ? _("Zoom to Fit")
                          : canvas_->actualSizeMode() ? _("Actual Size")
                                                      : percent;
    const bool zoom_out = shown && zoom > kMinimumZoom * 1.0001;
    const bool zoom_in = shown && zoom < kMaximumZoom * .9999;
    if (zoom_slider_) {
        zoom_slider_->Enable(shown);
        if (shown)
            zoom_slider_->SetValue(zoomSliderPosition(zoom, fit));
        dewarper::gui::setAccessibleValue(
            zoom_slider_, fitted ? wxString::Format(_("Zoom to Fit, %s"), percent) : percent);
    }
#ifdef __WXOSX__
    dewarper::gui::enableZoomSegments(zoom_segments_, zoom_out, zoom_in);
    zoom_menu_->Enable(shown);
    dewarper::gui::setPullDownTitle(zoom_menu_, text);
#else
    zoom_out_button_->Enable(zoom_out);
    zoom_in_button_->Enable(zoom_in);
    zoom_menu_button_->Enable(shown);
    if (zoom_menu_button_->GetLabel() != zoomMenuLabel(text, zoom_text_arrow_))
        zoom_menu_button_->SetLabel(zoomMenuLabel(text, zoom_text_arrow_));
#endif
}
} // namespace dewarper::app
