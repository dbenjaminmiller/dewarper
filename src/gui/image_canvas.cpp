#include "image_canvas.hpp"
#include "display_pixels.hpp"
#include "bitmap_memory.hpp"
#include "history_memory.hpp"
#include "editor_commands.hpp"
#include "zoom_menu.hpp"
#include "system_colours.hpp"
#include "../pipeline_internal.hpp"
#include "dewarper/concurrency.hpp"
#include <wx/dcbuffer.h>
#include <wx/graphics.h>
#include <wx/renderer.h>
#include <opencv2/imgproc.hpp>
#include <complex>
#include <limits>
#if defined(__WXGTK__) && defined(DEWARPER_GDK_CURSORS)
#include <gtk/gtk.h>
#endif

namespace dewarper::gui {
using namespace command;
cv::Point2d pixelAtPage(const engine::Canvas &canvas, cv::Point2d point);
wxColour overlayEdge() { return wxColour(28, 30, 34); }
wxColour foldColour() { return wxColour(236, 72, 153); }
wxCursor panCursor(bool dragging) {
#ifdef __WXOSX__
    return wxCursor(dragging ? wxCURSOR_CLOSED_HAND : wxCURSOR_OPEN_HAND);
#else
    (void)dragging;
    return wxCursor(wxCURSOR_SIZING);
#endif
}

ImageCanvas::ImageCanvas(CanvasCommands *owner, wxWindow *parent, BackgroundJobs &jobs,
                         const std::atomic<bool> &gpu_previews)
#ifdef __WXOSX__
    : wxWindow(new wxPanel(parent), wxID_ANY, wxDefaultPosition, wxDefaultSize,
               wxBORDER_NONE | wxWANTS_CHARS),
#else
    : wxScrolledCanvas(parent, wxID_ANY, wxDefaultPosition, wxDefaultSize,
                       wxHSCROLL | wxVSCROLL | wxBORDER_NONE | wxWANTS_CHARS),
#endif
      owner_(owner), jobs_(jobs), gpu_previews_(gpu_previews) {
    initializeAccessibility();
    SetBackgroundStyle(wxBG_STYLE_PAINT);
    SetBackgroundColour(dewarper::gui::canvasBackgroundColour());
    loading_indicator_ = new LoadingIndicator(this, wxID_ANY);
    loading_indicator_->Hide();
    apply_bar_ = new wxPanel(this);
    apply_bar_->Hide();
    apply_button_ = new wxButton(apply_bar_, wxID_ANY, _("Apply Changes"));
    apply_button_->SetSize(wxRect(apply_button_->GetBestSize()));
    apply_bar_->SetSize(apply_button_->GetSize());
    dewarper::gui::backFloatingButton(apply_button_);
    apply_button_->SetToolTip(_("Show the picture with the changes made while editing"));
    apply_button_->Bind(wxEVT_BUTTON, [this](wxCommandEvent &) {
        SetFocus();
        owner_->applyChanges();
    });
    Bind(wxEVT_SYS_COLOUR_CHANGED, [this](wxSysColourChangedEvent &event) {
#ifndef __WXOSX__
        SetBackgroundColour(dewarper::gui::canvasBackgroundColour());
#endif
        zoomed_ = wxBitmap();
        accountMemory();
        Refresh();
        event.Skip();
    });
#ifdef __WXOSX__
    GetParent()->SetBackgroundColour(GetBackgroundColour());
    scroller_ = std::make_unique<dewarper::gui::NativeDocumentScroller>(GetParent(), this,
                                                                        GetBackgroundColour());
    scroller_->onResized([this] { viewportResized(); });
    scroller_->onScrolled([this] { viewportScrolled(); });
#else
    SetScrollRate(1, 1);
#endif
    Bind(wxEVT_KEY_DOWN, &ImageCanvas::scrollKey, this);
    Bind(wxEVT_KEY_DOWN, &ImageCanvas::editingKey, this);
    Bind(
        wxEVT_TIMER,
        [this](wxTimerEvent &) {
            if (!editing_view_)
                return;
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       editing_view_->settle_at - std::chrono::steady_clock::now())
                                       .count();
            if (remaining > 0)
                editing_view_timer_.StartOnce(static_cast<int>(remaining) + 1);
            else
                cancelEditingView();
        },
        editing_view_timer_.GetId());
    Bind(wxEVT_TIMER, [this](wxTimerEvent &) { applyNudge(); }, nudge_timer_.GetId());
    Bind(
        wxEVT_TIMER,
        [this](wxTimerEvent &) {
            if (live_preview_running_)
                return;
            auto operation = std::exchange(live_preview_operation_, {});
            if (operation && liveControlDrag() && owner_->liveControlPreviewsEnabled()) {
                live_preview_running_ = true;
                owner_->previewControlEdit(std::move(operation));
            }
        },
        live_preview_timer_.GetId());
    Bind(
        wxEVT_TIMER,
        [this](wxTimerEvent &) {
            view_changing_ = false;
            Refresh();
            requestDetail();
        },
        detail_timer_.GetId());
    Bind(wxEVT_THREAD, &ImageCanvas::detailRendered, this);
#ifndef __WXOSX__
    Bind(wxEVT_SET_FOCUS, [this](wxFocusEvent &event) {
        Refresh(false);
        event.Skip();
    });
#endif
    Bind(wxEVT_KILL_FOCUS, [this](wxFocusEvent &event) {
        applyNudge();
        space_held_ = false;
#ifndef __WXOSX__
        Refresh(false);
#endif
        event.Skip();
    });
    Bind(wxEVT_PAINT, &ImageCanvas::paint, this);
    Bind(wxEVT_LEFT_DOWN, &ImageCanvas::leftDown, this);
    Bind(wxEVT_MOTION, &ImageCanvas::mouseMove, this);
    Bind(wxEVT_LEFT_UP, &ImageCanvas::leftUp, this);
    Bind(wxEVT_CONTEXT_MENU, &ImageCanvas::contextMenu, this);
    Bind(wxEVT_LEFT_DCLICK, &ImageCanvas::doubleClick, this);
    for (const auto type : {wxEVT_ENTER_WINDOW, wxEVT_LEAVE_WINDOW})
        Bind(type, [this](wxMouseEvent &event) {
            pointer_inside_ = event.GetEventType() == wxEVT_ENTER_WINDOW;
            event.Skip();
        });
#ifdef __WXOSX__
    Bind(wxEVT_MAGNIFY, [this](wxMouseEvent &event) {
        zoomAt(zoom() * (1. + event.GetMagnification()), event.GetPosition());
    });
    smart_zoom_ = std::make_unique<dewarper::gui::SmartZoomMonitor>(
        this, [this](wxPoint point) { smartZoom(point); });
#elif wxCHECK_VERSION(3, 1, 0)
    EnableTouchEvents(wxTOUCH_ZOOM_GESTURE);
    Bind(wxEVT_GESTURE_ZOOM, [this](wxZoomGestureEvent &event) {
        if (event.IsGestureStart())
            gesture_start_zoom_ = zoom();
        zoomAt(gesture_start_zoom_ * event.GetZoomFactor(), event.GetPosition());
    });
#endif
    Bind(wxEVT_MOUSEWHEEL, [this](wxMouseEvent &event) {
        cancelEditingView();
        const double steps = double(event.GetWheelRotation()) / std::max(1, event.GetWheelDelta());
        if (event.ControlDown() || event.CmdDown()) {
            zoomAt(zoom() * std::pow(1.15, steps), event.GetPosition());
            return;
        }
        kept_.reset();
#ifdef __WXOSX__
        event.Skip();
#else
        const bool across =
            event.GetWheelAxis() == wxMOUSE_WHEEL_HORIZONTAL || event.ShiftDown();
        const wxSize view = GetClientSize();
        const double step = event.IsPageScroll()
                                ? (across ? view.x : view.y) * .9
                                : std::max(1, event.GetLinesPerAction()) * dipPixels(this, 32);
        double &pending = wheel_rotation_[across];
        pending += (event.GetWheelAxis() == wxMOUSE_WHEEL_HORIZONTAL ? steps : -steps) * step;
        const int distance = static_cast<int>(pending);
        pending -= distance;
        if (distance) {
            wxPoint origin = scrollOrigin();
            (across ? origin.x : origin.y) += distance;
            scrollTo(origin);
        }
#endif
    });

    Bind(wxEVT_MOUSE_CAPTURE_LOST, [this](wxMouseCaptureLostEvent &) {
        cancelLiveControlPreview();
        applyNudge();
        abandonDrags();
        pan_start_.reset();
        if (crop_editor_ && crop_dragging_)
            crop_editor_->cancelDrag();
        crop_pressed_ = crop_dragging_ = false;
        Refresh();
    });
    Bind(wxEVT_SET_CURSOR, [this](wxSetCursorEvent &event) {
        if (!crop_editor_ || pan_start_) {
            event.Skip();
            return;
        }
        if (!crop_pressed_) {
            const wxPoint at = documentPoint(wxPoint(event.GetX(), event.GetY()));
            crop_part_ = crop_editor_->partAt(cv::Point2d(at.x, at.y), cropViewMap(),
                                              dipPixels(this, 8), dipPixels(this, 16));
        }
        applyCropPointer(&event);
    });
    Bind(wxEVT_KEY_UP, [this](wxKeyEvent &event) {
        if (event.GetKeyCode() == WXK_SPACE && space_held_) {
            space_held_ = false;
            if (crop_editor_ && !pan_start_)
                showCropPointer(ScreenToClient(wxGetMousePosition()));
        }
        event.Skip();
    });
    Bind(
        wxEVT_TIMER,
        [this](wxTimerEvent &) {
            crop_size_shown_ = false;
            Refresh();
        },
        crop_size_timer_.GetId());
#ifndef __WXOSX__
    Bind(wxEVT_SIZE, [this](wxSizeEvent &event) {
        viewportResized();
        event.Skip();
    });
#endif
#if wxCHECK_VERSION(3, 1, 3)
    Bind(wxEVT_DPI_CHANGED, [this](wxDPIChangedEvent &event) {
        cancelEditingView();
        kept_.reset();
        event.Skip();
        zoomed_ = wxBitmap();
        if (!image_.IsOk())
            return;
        if (fit_mode_)
            fitToWindow();
#ifndef wxHAS_DPI_INDEPENDENT_PIXELS
        else if (event.GetOldDPI().y > 0) {
            const auto centre = centreFraction();
            zoom_ *= double(event.GetNewDPI().y) / event.GetOldDPI().y;
            if (zoom_changed_)
                zoom_changed_(zoom());
            updateExtent();
            centreOn(centre);
        }
#endif
        viewChanged();
    });
#endif
}

ImageCanvas::~ImageCanvas() {
    accessible_items_->window = nullptr;
    live_preview_timer_.Stop();
    editing_view_timer_.Stop();
    detail_timer_.Stop();
    dropDetailRequest(false);
}

wxWindow *ImageCanvas::view() {
#ifdef __WXOSX__
    return GetParent();
#else
    return this;
#endif
}

wxSize ImageCanvas::viewportSize() const {
#ifdef __WXOSX__
    return scroller_->visibleSize();
#else
    return GetClientSize();
#endif
}

wxSize ImageCanvas::availableSize() const {
#ifdef __WXOSX__
    return scroller_->availableSize();
#else
    return GetSize();
#endif
}

void ImageCanvas::viewportResized() {
    const auto size = availableSize();
    const bool changed = size != available_size_;
    available_size_ = size;
    if (editing_view_ && wxGetTopLevelParent(this)->GetSize() != editing_view_->window_size)
        cancelEditingView();
    if (editing_view_ && !restoring_editing_view_)
        restoreEditingView();
    else if (const auto place = kept_ && !editing_view_ ? keptPlace() : std::nullopt)
        scrollToAnchor(*place, kept_->anchor);
    else if (changed && fit_mode_ && !editing_view_)
        fitToWindow();
    if (changed && zoom_changed_)
        zoom_changed_(zoom());
    viewChanged();
}

void ImageCanvas::viewportScrolled() {
    if (editing_view_ && !restoring_editing_view_ &&
        viewportSize() == editing_view_->viewport_size && scrollOrigin() != editing_view_->scroll)
        cancelEditingView();
    viewChanged();
}

wxPoint ImageCanvas::scrollOrigin() const {
#ifdef __WXOSX__
    return scroller_->visibleOrigin();
#else
    return CalcUnscrolledPosition(wxPoint(0, 0));
#endif
}

void ImageCanvas::scrollTo(wxPoint origin) {
#ifdef __WXOSX__
    scroller_->scrollTo(origin);
#else
    int step_x, step_y;
    GetScrollPixelsPerUnit(&step_x, &step_y);
    Scroll(std::max(0, wxRound(double(origin.x) / std::max(1, step_x))),
           std::max(0, wxRound(double(origin.y) / std::max(1, step_y))));
#endif
}

#ifndef __WXOSX__
void ImageCanvas::ScrollWindow(int dx, int dy, const wxRect *rect) {
    ImageCanvasBase::ScrollWindow(dx, dy, rect);
    viewportScrolled();
}
#endif

void ImageCanvas::setDocumentSize(wxSize size) {
#ifdef __WXOSX__
    scroller_->setDocumentSize(size);
#else
    SetVirtualSize(size.x > 0 && size.y > 0 ? size : GetClientSize());
#endif
}

wxPoint ImageCanvas::documentPoint(wxPoint window_point) const {
#ifdef __WXOSX__
    return window_point;
#else
    return CalcUnscrolledPosition(window_point);
#endif
}

wxPoint ImageCanvas::windowPoint(wxPoint document_point) const {
#ifdef __WXOSX__
    return document_point;
#else
    return CalcScrolledPosition(document_point);
#endif
}

wxPoint ImageCanvas::viewportPoint(wxPoint window_point) const {
#ifdef __WXOSX__
    return window_point - scrollOrigin();
#else
    return window_point;
#endif
}

wxRect ImageCanvas::visibleRect() const {
#ifdef __WXOSX__
    return {scrollOrigin(), viewportSize()};
#else
    return GetClientRect();
#endif
}

void ImageCanvas::scrollKey(wxKeyEvent &event) {
    if (event.HasAnyModifiers()) {
        event.Skip();
        return;
    }
    const int line = dipPixels(this, 40);
    wxPoint origin = scrollOrigin();
    switch (event.GetKeyCode()) {
    case WXK_UP:
        origin.y -= line;
        break;
    case WXK_DOWN:
        origin.y += line;
        break;
    case WXK_LEFT:
        origin.x -= line;
        break;
    case WXK_RIGHT:
        origin.x += line;
        break;
    default:
        event.Skip();
        return;
    }
    cancelEditingView();
    kept_.reset();
    scrollTo(origin);
}

constexpr int kCanvasMargin = 24;

void ImageCanvas::setPreview(const PreparedPreview &preview) {
    cancelLiveControlPreview();
    cancelEditingView();
    const std::optional<cv::Point2d> centre_before =
        image_.IsOk() && bitmap_.IsOk() && !fit_mode_ ? std::optional<cv::Point2d>(centreFraction())
                                                      : std::nullopt;
    crop_left_.reset();
    control_crop_.reset();
    kept_room_.reset();
    if (crop_editor_) {
        hideCropEditor();
        owner_->canvasCropReplaced();
    }
    ++zoom_revision_;
    pan_start_.reset();
    nudge_timer_.Stop();
    nudging_ = false;
    abandonDrags();
    if (HasCapture())
        ReleaseMouse();
    SetCursor(wxNullCursor);
    bitmap_ = wxBitmap();
    zoomed_ = wxBitmap();
    ++preview_generation_;
    dropDetailRequest(true);
    const double zoom_before = zoom();
    if (preview.bgr.empty()) {
        kept_.reset();
        image_ = wxImage();
        canvas_ = {};
        source_.reset();
        setDocumentSize({});
        Refresh();
    } else {
        image_ = imageFromRgb(preview.rgb.empty() ? displayRgb(preview) : preview.rgb);
        canvas_ = preview.canvas;
        output_size_ = preview.output_size.empty() ? preview.bgr.size() : preview.output_size;
        reduction_ = std::min(1., double(preview.bgr.cols) / std::max(1, output_size_.width));
        source_ = preview.source;
        if (const auto view = std::exchange(next_view_, std::nullopt); view && !view->fit) {
            fit_mode_ = false;
            actual_size_ = view->actual;
            zoom_ = dewarper::gui::windowPixels(
                        std::clamp(view->zoom, std::min(kMinimumZoom, fitZoom()), kMaximumZoom),
                        display()) /
                    reduction_;
            if (zoom_changed_)
                zoom_changed_(zoom());
            updateExtent();
            centreOn(view->centre);
            reanchorAfterLayout([this, centre = view->centre] { centreOn(centre); });
        } else if (view || fit_mode_)
            fitToWindow();
        else {
            zoom_ = dewarper::gui::windowPixels(zoom_before, display()) / reduction_;
            if (zoom_changed_)
                zoom_changed_(zoom());
            const auto place = keptPlace();
            kept_room_ = place;
            updateExtent();
            if (place) {
                const auto anchor = kept_->anchor;
                scrollToAnchor(*place, anchor);
                reanchorAfterLayout(
                    [this, place = *place, anchor] { scrollToAnchor(place, anchor); });
            } else if (centre_before) {
                centreOn(*centre_before);
                reanchorAfterLayout([this, centre = *centre_before] { centreOn(centre); });
            }
        }
    }
    HistoryMemory metadata;
    if (source_)
        metadata.document(source_->document);
    source_metadata_bytes_ = metadata.bytes();
    accountMemory();
    updateLoadingIndicator();
    refreshAccessibility();
    if (image_changed_)
        image_changed_();
}

void ImageCanvas::setLoading(bool loading) {
    loading_ = loading;
    updateLoadingIndicator();
}

void ImageCanvas::setWaitingForCorrection(bool waiting) {
    if (waiting_for_correction_ != waiting) {
        waiting_for_correction_ = waiting;
        Refresh();
    }
}

void ImageCanvas::updateLoadingIndicator() {
    const bool shown = loading_;
    if (shown) {
        const auto visible = visibleRect();
        const auto size = loading_indicator_->GetBestSize();
        loading_indicator_->SetSize(visible.x + (visible.width - size.x) / 2,
                                    visible.y + (visible.height - size.y) / 2, size.x, size.y);
    }
    if (loading_indicator_->IsShown() == shown)
        return;
    loading_indicator_->Show(shown);
    if (shown)
        loading_indicator_->Start();
    else
        loading_indicator_->Stop();
}

void ImageCanvas::showApplyChanges(bool shown) {
    if (apply_bar_->IsShown() == shown)
        return;
    apply_bar_->Show(shown);
    placeApplyButton();
    notifyAccessibleItems(accessible_items_, true);
}

void ImageCanvas::placeApplyButton() {
    if (!apply_bar_->IsShown())
        return;
    const auto visible = visibleRect();
    const int margin = dipPixels(this, 12);
    const auto size = apply_button_->GetBestSize();
    apply_button_->SetSize(size);
    apply_bar_->SetSize(visible.GetRight() + 1 - margin - size.x,
                        visible.GetBottom() + 1 - margin - size.y, size.x, size.y);
}

void ImageCanvas::accountMemory() {
    BitmapMemory bitmaps;
    bitmaps.add(bitmap_);
    bitmaps.add(zoomed_);
    if (detail_)
        bitmaps.add(detail_->bitmap);
    if (live_preview_)
        bitmaps.add(live_preview_->bitmap);
    const std::size_t bytes =
        (image_.IsOk() ? std::size_t(image_.GetWidth()) * image_.GetHeight() * 3 : 0) +
        bitmaps.bytes() + source_metadata_bytes_;
    if (bytes != residency_->bytes()) {
        residency_->setBytes(bytes);
        detail::CacheMemory::instance().trim();
    }
}

bool ImageCanvas::liveControlDrag() const {
    return editing_enabled_ && !nudging_ && (dragged_ || side_drag_ || guide_drag_);
}

void ImageCanvas::queueLiveControlPreview(
    std::function<void(engine::Document &, std::size_t)> operation) {
    if (!liveControlDrag() || !owner_->liveControlPreviewsEnabled()) {
        cancelLiveControlPreview();
        return;
    }
    live_preview_requested_ = true;
    live_preview_operation_ = std::move(operation);
    detail_timer_.Stop();
    dropDetailRequest(true);
    accountMemory();
    if (!live_preview_running_ && !live_preview_timer_.IsRunning())
        live_preview_timer_.StartOnce(50);
}

void ImageCanvas::cancelLiveControlPreview() {
    live_preview_timer_.Stop();
    live_preview_operation_ = {};
    live_preview_running_ = false;
    const bool requested = std::exchange(live_preview_requested_, false);
    if (requested)
        owner_->cancelControlPreview();
    clearLiveControlPreview();
    if (requested)
        viewChanged();
}

void ImageCanvas::liveControlPreviewFinished() {
    live_preview_running_ = false;
    if (live_preview_operation_ && liveControlDrag() && owner_->liveControlPreviewsEnabled() &&
        !live_preview_timer_.IsRunning())
        live_preview_timer_.StartOnce(50);
}

void ImageCanvas::setLiveControlPreview(const PreparedPreview &preview) {
    liveControlPreviewFinished();
    if (!liveControlDrag() || !live_preview_requested_ || !owner_->liveControlPreviewsEnabled() ||
        preview.bgr.empty())
        return;
    auto canvas = preview.canvas;
    canvas.page_mask.release();
    live_preview_ =
        LivePreview{wxBitmap(imageFromRgb(preview.rgb.empty() ? displayRgb(preview) : preview.rgb)),
                    std::move(canvas)};
    accountMemory();
    Refresh();
}

void ImageCanvas::clearLiveControlPreview() {
    liveControlPreviewFinished();
    if (!live_preview_)
        return;
    live_preview_.reset();
    accountMemory();
    viewChanged();
    Refresh();
}

void ImageCanvas::beginEditingTransition() {
    if (!image_.IsOk() || next_view_ || editing_view_)
        return;
    const auto view = viewportSize();
    const wxPoint anchor(view.x / 2, view.y / 2);
    editing_view_ = EditingView{pageAt(windowPoint(scrollOrigin() + anchor)), anchor,
                                scrollOrigin(), wxGetTopLevelParent(this)->GetSize(), view};
    restoreEditingView();
}

void ImageCanvas::setControlPointPreview(const PreparedPreview &preview,
                                         const CropEditor::Setup &crop) {
    setEditingPreview(preview, [this, &crop] { control_crop_.emplace(crop); });
}

void ImageCanvas::setCropPreview(const PreparedPreview &preview, CropEditor *editor,
                                 bool take_focus) {
    setEditingPreview(preview,
                      [this, editor, take_focus] { showCropEditor(editor, false, take_focus); });
}

void ImageCanvas::setEditingPreview(const PreparedPreview &preview,
                                    const std::function<void()> &configure) {
    const wxSize view = viewportSize();
    const bool preserve = image_.IsOk() && !next_view_;
    const auto kept = preserve ? keptPlace() : std::nullopt;
    const wxPoint anchor = kept                        ? kept_->anchor
                           : preserve && editing_view_ ? editing_view_->anchor
                                                       : wxPoint(view.x / 2, view.y / 2);
    auto centre = kept       ? kept
                  : preserve ? std::optional<cv::Point2d>(
                                   editing_view_ ? editing_view_->centre
                                                 : pageAt(windowPoint(scrollOrigin() + anchor)))
                             : std::nullopt;
    const double page_scale = zoom_ * canvas_.ppu;
    const bool fitted = fit_mode_, actual = actual_size_;
    const auto shown_before = shownDocument();
    if (preserve)
        fit_mode_ = false;
    setPreview(preview);
    if (!preserve && image_.IsOk() && !fit_mode_)
        centre = pageAt(windowPoint(scrollOrigin() + anchor));
    const bool same_document = shown_before && shown_before == shownDocument();
    if (kept && kept_)
        if (const auto place = keptPlace())
            centre = place;
    configure();
    kept_room_.reset();
    if (centre && image_.IsOk()) {
        editing_view_ = EditingView{*centre, anchor, scrollOrigin(),
                                    wxGetTopLevelParent(this)->GetSize(), viewportSize()};
        if (preserve) {
            fit_mode_ = fitted;
            if (same_document)
                zoom_ = page_scale / canvas_.ppu;
            actual_size_ = actual && std::abs(zoom() - 1.) < 1e-9;
            if (zoom_changed_)
                zoom_changed_(zoom());
        }
        restoreEditingView();
        reanchorAfterLayout([this] { restoreEditingView(); });
    } else if (fit_mode_)
        fitToWindow();
    if (kept && kept_ && kept_->shown)
        kept_.reset();
    Refresh();
}

void ImageCanvas::restoreEditingView() {
    if (!editing_view_ || restoring_editing_view_)
        return;
    const auto view = *editing_view_;
    restoring_editing_view_ = true;
    updateExtent();
    if (editing_view_) {
        scrollToAnchor(view.centre, view.anchor);
        editing_view_->scroll = scrollOrigin();
        editing_view_->viewport_size = viewportSize();
    }
    restoring_editing_view_ = false;
    if (editing_view_) {
        editing_view_->settle_at =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        editing_view_timer_.StartOnce(100);
    }
}

void ImageCanvas::cancelEditingView() {
    editing_view_timer_.Stop();
    if (editing_view_) {
        editing_view_.reset();
        ++zoom_revision_;
    }
}

void ImageCanvas::showAnotherPage(bool keep) {
    kept_.reset();
    if (!keep || fit_mode_) {
        next_view_ = NextView{};
        return;
    }
    if (!image_.IsOk()) {
        if (!next_view_)
            next_view_ = NextView{false, zoom(), {.5, .5}, actual_size_};
        return;
    }
    next_view_ = NextView{false, zoom(), centreFraction(), actual_size_};
}

cv::Point2d ImageCanvas::centreFraction() const {
    const wxRect visible(scrollOrigin(), viewportSize());
    const wxPoint origin = imageOrigin();
    const wxSize size = extent();
    return {std::clamp((visible.x + visible.width / 2. - origin.x) / size.x, 0., 1.),
            std::clamp((visible.y + visible.height / 2. - origin.y) / size.y, 0., 1.)};
}

void ImageCanvas::centreOn(cv::Point2d fraction) {
    const wxPoint origin = imageOrigin();
    const wxSize view = viewportSize(), size = extent();
    scrollTo({std::max(0, origin.x + wxRound(fraction.x * size.x) - view.x / 2),
              std::max(0, origin.y + wxRound(fraction.y * size.y) - view.y / 2)});
}

void ImageCanvas::setZoom(double zoom) {
    const wxRect visible = visibleRect();
    zoomAt(zoom, visible.GetPosition() + wxSize(visible.width / 2, visible.height / 2));
}

void ImageCanvas::actualSize() {
    const wxRect visible = visibleRect();
    actualSize(visible.GetPosition() + wxSize(visible.width / 2, visible.height / 2));
}

void ImageCanvas::actualSize(wxPoint window_anchor) {
    zoomAt(1., window_anchor);
    if (!image_.IsOk())
        return;
    actual_size_ = true;
    if (zoom_changed_)
        zoom_changed_(zoom());
}

void ImageCanvas::zoomAt(double zoom, wxPoint window_anchor) {
    if (!image_.IsOk() || !std::isfinite(zoom) || zoom <= 0.)
        return;
    const cv::Point2d anchored_point = pageAt(window_anchor);
    const wxPoint anchor = viewportPoint(window_anchor);
    cancelEditingView();
    if (kept_ && kept_->shown)
        kept_.reset();
    fit_mode_ = false;
    actual_size_ = false;
    zoom_ = dewarper::gui::windowPixels(
                std::clamp(zoom, std::min(kMinimumZoom, fitZoom()), kMaximumZoom), display()) /
            reduction_;
    if (zoom_changed_)
        zoom_changed_(this->zoom());
    updateExtent();
    scrollToAnchor(anchored_point, anchor);
    reanchorAfterLayout([this, anchored_point, anchor] { scrollToAnchor(anchored_point, anchor); });
}

void ImageCanvas::smartZoom(wxPoint window_point) {
    if (!image_.IsOk())
        return;
    const double fit = fitZoom();
    if (!fit_mode_ && zoom() > fit * 1.001)
        fitToWindow();
    else if (fit < .999)
        actualSize(window_point);
    else
        zoomAt(std::min(2. * fit, kMaximumZoom), window_point);
}

void ImageCanvas::scrollToAnchor(cv::Point2d page_point, wxPoint anchor) {
    const auto pixel = pixelAtPage(canvas_, page_point);
    const auto origin = imageOrigin();
    const auto coordinate = [](double offset, int origin, int anchor) {
        const double value = origin + std::round(offset) - anchor;
        return std::isnan(value) ? 0
                                 : static_cast<int>(std::clamp(
                                       value, 0., double(std::numeric_limits<int>::max())));
    };
    scrollTo({coordinate(pixel.x * zoom_, origin.x, anchor.x),
              coordinate(pixel.y * zoom_, origin.y, anchor.y)});
}

void ImageCanvas::reanchorAfterLayout(std::function<void()> reanchor) {
    const auto revision = ++zoom_revision_;
    CallAfter([this, revision, reanchor = std::move(reanchor)] {
        if (revision == zoom_revision_)
            reanchor();
    });
}

dewarper::gui::DisplayScale ImageCanvas::display() const {
    return {dewarper::gui::dipScale(this), GetContentScaleFactor()};
}

wxSize ImageCanvas::extent() const {
    const double scale = zoom_ * reduction_;
    return {std::max(1, wxRound(output_size_.width * scale)),
            std::max(1, wxRound(output_size_.height * scale))};
}

double ImageCanvas::fitZoom() const {
    if (!image_.IsOk())
        return 1.;
    const wxSize available = availableSize();
    const int margins = 2 * dipPixels(this, kCanvasMargin);
    cv::Size2d fitted(output_size_);
    if (control_crop_) {
        const auto &box = control_crop_->box();
        const auto &setup = control_crop_->setup();
        const int margin = std::max(0, setup.margin);
        const double x = margin / setup.ppu, y = margin / setup.yppu;
        const auto first = pixelAtPage(canvas_, {box[0] - x, box[1] - y});
        const auto last = pixelAtPage(canvas_, {box[2] + x, box[3] + y});
        fitted = {std::abs(last.x - first.x) / reduction_ + 1.,
                  std::abs(last.y - first.y) / reduction_ + 1.};
    }
    return dewarper::gui::fittingZoom(fitted.width, fitted.height,
                                      std::max(1, available.x - margins),
                                      std::max(1, available.y - margins), display());
}

void ImageCanvas::fitToWindow() {
    cancelEditingView();
    kept_.reset();
    kept_room_.reset();
    fit_mode_ = true;
    actual_size_ = false;
    ++zoom_revision_;
    if (!image_.IsOk())
        return;
    zoom_ = dewarper::gui::windowPixels(fitZoom(), display()) / reduction_;
    if (zoom_changed_)
        zoom_changed_(zoom());
    updateExtent();
    if (control_crop_) {
        const auto &box = control_crop_->box();
        const wxSize view = viewportSize();
        scrollToAnchor({(box[0] + box[2]) / 2., (box[1] + box[3]) / 2.}, {view.x / 2, view.y / 2});
    } else
        centreOn({.5, .5});
}

void ImageCanvas::updateExtent() {
    if (!image_.IsOk())
        return;
    const wxSize size = extent();
    if (!bitmap_.IsOk())
        bitmap_ = wxBitmap(image_);
    const auto padding = imagePadding();
    setDocumentSize({size.x + 2 * padding.x, size.y + 2 * padding.y});
    Refresh();
    viewChanged();
}

void ImageCanvas::showCropEditor(dewarper::gui::CropEditor *editor, bool fit, bool take_focus) {
    crop_editor_ = editor;
    crop_pressed_ = crop_dragging_ = false;
    setEditingEnabled(false);
    if (fit)
        fitToWindow();
    if (take_focus)
        SetFocus();
    showCropPointer(ScreenToClient(wxGetMousePosition()));
    Refresh();
}

void ImageCanvas::hideCropEditor() {
    if (!crop_editor_)
        return;
    if (crop_dragging_)
        crop_editor_->cancelDrag();
    crop_editor_ = nullptr;
    refreshAccessibility();
    crop_pressed_ = crop_dragging_ = crop_size_shown_ = false;
    crop_size_timer_.Stop();
    if (HasCapture())
        ReleaseMouse();
    SetCursor(editing_enabled_ ? wxCursor(wxCURSOR_ARROW) : panCursor(false));
    Refresh();
}

void ImageCanvas::leaveCropEditor() {
    if (!crop_editor_)
        return;
    auto left = *crop_editor_;
    hideCropEditor();
    crop_left_ = std::move(left);
    Refresh();
}

void ImageCanvas::showCropSize() {
    crop_size_shown_ = true;
    crop_size_timer_.StartOnce(1200);
    Refresh();
}

void ImageCanvas::setEditingEnabled(bool enabled) {
    if (!enabled)
        cancelLiveControlPreview();
    if (!enabled && editing_enabled_)
        applyNudge();
    editing_enabled_ = enabled;
    if (enabled)
        dropped_boundary_.reset();
    if (!owner_->busy() && (!enabled || !keptPlace())) {
        kept_.reset();
        if (kept_room_ && image_.IsOk()) {
            const auto place = *kept_room_;
            const auto anchor = viewportPoint(windowPoint(pointOnCanvas(place)));
            kept_room_.reset();
            updateExtent();
            scrollToAnchor(place, anchor);
        }
    }
    refreshAccessibility();
    if (!enabled && abandonDrags() && HasCapture())
        ReleaseMouse();
    if (crop_editor_)
        showCropPointer(ScreenToClient(wxGetMousePosition()));
    else
        SetCursor(enabled ? wxCursor(wxCURSOR_ARROW) : panCursor(false));
    Refresh();
}

void ImageCanvas::setStaffPointsLocked(bool locked) {
    if (locked == staff_points_locked_)
        return;
    if (locked)
        applyNudge();
    staff_points_locked_ = locked;
    if (locked && selected_page_ != currentPage())
        clearChosen();
    forgetUnavailablePoints();
    notifyAccessibleItems(accessible_items_);
    Refresh();
}

wxSize ImageCanvas::imagePadding() const {
    const int margin = dipPixels(this, kCanvasMargin);
    cv::Size2d padding(margin, margin);
    const auto overhang = [this](double first, double last, int size) {
        return std::ceil(std::max({0., -first, -last, first - (size - 1.), last - (size - 1.)}) *
                         zoom_);
    };
    const auto *crop = crop_editor_    ? crop_editor_
                       : control_crop_ ? &*control_crop_
                       : crop_left_    ? &*crop_left_
                                       : nullptr;
    if (crop) {
        const auto view = availableSize();
        const auto &setup = crop->setup();
        const int crop_margin = std::max(0, setup.margin);
        const double x = crop_margin / setup.ppu, y = crop_margin / setup.yppu;
        const auto first = pixelAtPage(canvas_, {setup.extent[0] - x, setup.extent[1] - y});
        const auto last = pixelAtPage(canvas_, {setup.extent[2] + x, setup.extent[3] + y});
        padding = {margin + view.x / 2. + overhang(first.x, last.x, canvas_.size.width),
                   margin + view.y / 2. + overhang(first.y, last.y, canvas_.size.height)};
    } else if (kept_room_) {
        const auto view = availableSize();
        const auto kept = pixelAtPage(canvas_, *kept_room_);
        padding = {margin + view.x + overhang(kept.x, kept.x, canvas_.size.width),
                   margin + view.y + overhang(kept.y, kept.y, canvas_.size.height)};
    }
    const auto bounded = [](double padding, int extent) {
        const int maximum = (std::numeric_limits<int>::max() - extent) / 2;
        return static_cast<int>(std::clamp(padding, 0., double(maximum)));
    };
    const auto size = extent();
    return {bounded(padding.width, size.x), bounded(padding.height, size.y)};
}

wxPoint ImageCanvas::imageOrigin() const {
    const auto padding = imagePadding();
    if (!bitmap_.IsOk())
        return {padding.x, padding.y};
    const wxSize size = extent();
    return {std::max(padding.x, (GetClientSize().x - size.x) / 2),
            std::max(padding.y, (GetClientSize().y - size.y) / 2)};
}

cv::Point2d pageAtPixel(const engine::Canvas &canvas, cv::Point2d pixel) {
    const auto size = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
    pixel =
        engine::detail::unrotatedPixel(pixel.x, pixel.y, (canvas.quarter_turns % 4 + 4) % 4, size);
    return canvas.origin + cv::Point2d(pixel.x / canvas.ppu, pixel.y / canvas.yppu);
}

cv::Point2d pixelAtPage(const engine::Canvas &canvas, cv::Point2d point) {
    const auto size = canvas.unrotated_size.empty() ? canvas.size : canvas.unrotated_size;
    return engine::detail::rotatedPixel((point.x - canvas.origin.x) * canvas.ppu,
                                        (point.y - canvas.origin.y) * canvas.yppu,
                                        (canvas.quarter_turns % 4 + 4) % 4, size);
}

cv::Point2d ImageCanvas::pageAt(wxPoint point) const {
    const wxPoint document_point = documentPoint(point);
    const wxPoint origin = imageOrigin();
    return pageAtPixel(
        canvas_, {(document_point.x - origin.x) / zoom_, (document_point.y - origin.y) / zoom_});
}

wxPoint ImageCanvas::pointOnCanvas(cv::Point2d point) const {
    const wxPoint origin = imageOrigin();
    const auto pixel = pixelAtPage(canvas_, point);
    return {origin.x + wxRound(pixel.x * zoom_), origin.y + wxRound(pixel.y * zoom_)};
}

wxRect2DDouble ImageCanvas::placement(const engine::Canvas &canvas, wxSize pixels) const {
    const wxPoint origin = imageOrigin();
    const auto first = pixelAtPage(canvas_, pageAtPixel(canvas, {0, 0}));
    const auto step = pixelAtPage(canvas_, pageAtPixel(canvas, {1, 1})) - first;
    return {origin.x + (first.x - step.x / 2) * zoom_, origin.y + (first.y - step.y / 2) * zoom_,
            pixels.x * step.x * zoom_, pixels.y * step.y * zoom_};
}

bool ImageCanvas::locked(const engine::ControlPoint &control) const {
    return staff_points_locked_ && control.music_corner < 0 && control.guide_id < 0;
}

std::optional<engine::ControlPoint> ImageCanvas::hitTest(wxPoint point) const {
    const wxPoint document_point = documentPoint(point);
    const int x = document_point.x, y = document_point.y;
    double best_distance = dipPixels(this, 13);
    std::optional<engine::ControlPoint> result;
    const auto consider = [&](const engine::ControlPoint &control) {
        const wxPoint location = pointOnCanvas(control.position);
        const double distance = std::hypot(location.x - x, location.y - y);
        if (distance < best_distance) {
            best_distance = distance;
            result = control;
        }
    };
    const auto &controls = owner_->controls();
    for (const auto &control : controls)
        if (control.music_corner >= 0)
            consider(control);
    if (result)
        return result;
    for (const auto &control : controls)
        if (!locked(control))
            consider(control);
    return result;
}

std::optional<std::pair<engine::ControlPoint, engine::ControlPoint>>
ImageCanvas::sideCorners(int side) const {
    static constexpr int ends[4][2] = {{0, 1}, {1, 2}, {3, 2}, {0, 3}};
    std::optional<engine::ControlPoint> first, second;
    for (const auto &control : owner_->controls()) {
        if (control.music_corner == ends[side][0])
            first = control;
        else if (control.music_corner == ends[side][1])
            second = control;
    }
    if (!first || !second)
        return std::nullopt;
    return std::make_pair(*first, *second);
}

namespace {
struct SegmentDistance {
    double distance, t;
};
SegmentDistance segmentDistance(cv::Point2d point, wxPoint a, wxPoint b) {
    const cv::Point2d start(a.x, a.y), along(b.x - a.x, b.y - a.y);
    const double length_squared = along.dot(along);
    const double t =
        length_squared > 0. ? std::clamp((point - start).dot(along) / length_squared, 0., 1.) : 0.;
    return {cv::norm(point - (start + along * t)), t};
}
} // namespace

std::vector<engine::ControlPoint> ImageCanvas::sideLine(int side) const {
    const auto corners = sideCorners(side);
    if (!corners)
        return {};
    const auto first = corners->first.position, along = corners->second.position - first;
    const auto at = [&](const engine::ControlPoint &control) {
        return (control.position - first).dot(along) / along.dot(along);
    };
    std::vector<engine::ControlPoint> line;
    for (const auto &control : owner_->controls())
        if (control.rectangle_side == side && control.music_corner < 0 && at(control) > .005 &&
            at(control) < .995)
            line.push_back(control);
    if (side_drag_ && side_drag_->side == side) {
        engine::ControlPoint dragged{};
        dragged.position = side_drag_->to;
        line.push_back(dragged);
    }
    std::sort(line.begin(), line.end(),
              [&at](const auto &a, const auto &b) { return at(a) < at(b); });
    line.insert(line.begin(), corners->first);
    line.push_back(corners->second);
    return line;
}

std::optional<ImageCanvas::SideDrag> ImageCanvas::sideAt(wxPoint point) const {
    const wxPoint document_point = documentPoint(point);
    const cv::Point2d pointer(document_point.x, document_point.y);
    const double corner_reach = dipPixels(this, 13);
    std::optional<SideDrag> result;
    double best = dipPixels(this, 6);
    for (int side = 0; side < 4; ++side) {
        const auto line = sideLine(side);
        if (line.empty())
            return std::nullopt;
        const auto from_corner = [this](cv::Point2d place, const engine::ControlPoint &corner) {
            const auto at = pointOnCanvas(corner.position);
            return std::hypot(place.x - at.x, place.y - at.y);
        };
        for (std::size_t i = 1; i < line.size(); ++i) {
            const auto &first = line[i - 1].position, &second = line[i].position;
            const wxPoint a = pointOnCanvas(first), b = pointOnCanvas(second);
            const auto [distance, t] = segmentDistance(pointer, a, b);
            const cv::Point2d nearest(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
            if (distance < best && from_corner(nearest, line.front()) > corner_reach &&
                from_corner(nearest, line.back()) > corner_reach) {
                best = distance;
                const auto on_side = first + (second - first) * t;
                result = SideDrag{side, on_side, on_side};
            }
        }
    }
    return result;
}

std::optional<int> ImageCanvas::movableGuideAt(wxPoint point) const {
    const auto guide = guideLineAt(point);
    const auto &controls = owner_->controls();
    const bool of_rectangle =
        guide && std::any_of(controls.begin(), controls.end(), [&guide](const auto &control) {
            return control.guide_id == *guide && control.rectangle_side >= 0;
        });
    return of_rectangle ? std::nullopt : guide;
}

std::optional<int> ImageCanvas::guideLineAt(wxPoint point, bool observed) const {
    const wxPoint document_point = documentPoint(point);
    const cv::Point2d pointer(document_point.x, document_point.y);
    std::map<int, std::vector<const engine::ControlPoint *>> guides;
    for (const auto &control : owner_->controls())
        if (observed ? control.guide_id >= 0 && control.music_corner < 0
                     : engine::straightGuidePoint(control))
            guides[control.guide_id].push_back(&control);
    double best = dipPixels(this, 6);
    std::optional<int> result;
    for (auto &[id, points] : guides) {
        const int axis = points.front()->guide_axis;
        const auto along = [axis, observed](const engine::ControlPoint *control) {
            const auto &at = observed ? control->anchor : control->position;
            return axis == 1 ? at.x : at.y;
        };
        std::sort(points.begin(), points.end(),
                  [&along](const auto *a, const auto *b) { return along(a) < along(b); });
        for (std::size_t i = 1; i < points.size(); ++i) {
            const double distance = segmentDistance(pointer, pointOnCanvas(points[i - 1]->position),
                                                    pointOnCanvas(points[i]->position))
                                        .distance;
            if (distance < best) {
                best = distance;
                result = id;
            }
        }
    }
    return result;
}

std::optional<std::pair<engine::ControlPoint, engine::ControlPoint>>
ImageCanvas::guideEnds(int guide) const {
    std::vector<engine::ControlPoint> points;
    for (const auto &control : owner_->controls())
        if (control.guide_id == guide && engine::straightGuidePoint(control))
            points.push_back(control);
    if (points.size() < 2)
        return std::nullopt;
    const int axis = points.front().guide_axis;
    const auto [first, last] =
        std::minmax_element(points.begin(), points.end(), [axis](const auto &a, const auto &b) {
            return axis == 1 ? a.position.x < b.position.x : a.position.y < b.position.y;
        });
    return std::make_pair(*first, *last);
}

std::vector<cv::Point2d> ImageCanvas::shownFold(std::size_t fold) const {
    const auto *folds = owner_->pageFolds();
    if (!folds || fold >= folds->lines.size())
        return {};
    const auto &image = owner_->canvasProject().current();
    return shownLine(folds->lines[fold], image.document->pages.at(image.page).model);
}

std::vector<cv::Point2d> ImageCanvas::shownLine(const std::vector<cv::Point2d> &line,
                                                const engine::PageModel &model) const {
    if (!image_.IsOk())
        return {};
    const auto size = canvas_.unrotated_size.empty() ? canvas_.size : canvas_.unrotated_size;
    double top = canvas_.origin.y, bottom = canvas_.origin.y + (size.height - 1.) / canvas_.yppu;
    if (canvas_.crop.is_null()) {
        const auto &bounds = model.music_bounds;
        const double beyond = (bounds[3] - bounds[1]) / 4.;
        top = std::max(top, bounds[1] - beyond);
        bottom = std::min(bottom, bounds[3] + beyond);
    }
    std::vector<cv::Point2d> shown;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const auto &point = line[i];
        if (i > 0) {
            const auto &previous = line[i - 1];
            std::vector<double> crossings;
            for (const double edge : {top, bottom})
                if ((previous.y - edge) * (point.y - edge) < 0.)
                    crossings.push_back((edge - previous.y) / (point.y - previous.y));
            std::sort(crossings.begin(), crossings.end());
            for (const double t : crossings)
                shown.push_back(previous + (point - previous) * t);
        }
        if (point.y >= top && point.y <= bottom)
            shown.push_back(point);
    }
    return shown;
}

std::optional<ImageCanvas::FoldHit> ImageCanvas::foldAt(wxPoint point) const {
    const auto *folds = owner_->pageFolds();
    if (!folds || showsCropEditor())
        return std::nullopt;
    const wxPoint document_point = documentPoint(point);
    const cv::Point2d pointer(document_point.x, document_point.y);
    std::vector<std::vector<cv::Point2d>> shown;
    for (std::size_t fold = 0; fold < folds->lines.size(); ++fold)
        shown.push_back(shownFold(fold));
    std::optional<FoldHit> result;
    double best = dipPixels(this, 13);
    for (std::size_t fold = 0; fold < folds->controls.size(); ++fold)
        for (const auto &[index, position] : folds->controls[fold]) {
            const wxPoint at = pointOnCanvas(position);
            const double distance = std::hypot(at.x - pointer.x, at.y - pointer.y);
            if (distance < best) {
                best = distance;
                result = FoldHit{fold, std::nullopt, position, index};
            }
        }
    if (result)
        return result;
    for (std::size_t fold = 0; fold < shown.size(); ++fold)
        if (shown[fold].size() >= 2)
            for (const bool first : {true, false}) {
                const auto &end = first ? shown[fold].front() : shown[fold].back();
                const wxPoint at = pointOnCanvas(end);
                const double distance = std::hypot(at.x - pointer.x, at.y - pointer.y);
                if (distance < best) {
                    best = distance;
                    result = FoldHit{fold, first ? shown[fold].back() : shown[fold].front(), end};
                }
            }
    if (result)
        return result;
    best = dipPixels(this, 6);
    for (std::size_t fold = 0; fold < shown.size(); ++fold)
        for (std::size_t i = 1; i < shown[fold].size(); ++i) {
            const double distance = segmentDistance(pointer, pointOnCanvas(shown[fold][i - 1]),
                                                    pointOnCanvas(shown[fold][i]))
                                        .distance;
            if (distance < best) {
                best = distance;
                result = FoldHit{fold, std::nullopt, pageAt(point)};
            }
        }
    return result;
}

std::optional<wxCursor> ImageCanvas::foldCursor(wxPoint point) const {
    const auto hit = foldAt(point);
    if (!hit)
        return std::nullopt;
    if (hit->pivot || hit->point)
        return wxCursor(wxCURSOR_SIZING);
    return wxCursor(canvas_.quarter_turns % 2 != 0 ? wxCURSOR_SIZENS : wxCURSOR_SIZEWE);
}

bool runsAcross(cv::Point2d first, cv::Point2d last) {
    return std::abs(last.x - first.x) > std::abs(last.y - first.y);
}

std::optional<double> foldLean(cv::Point2d pivot, cv::Point2d from, cv::Point2d to) {
    if (runsAcross(pivot, from))
        for (auto *point : {&pivot, &from, &to})
            std::swap(point->x, point->y);
    if (std::abs(pivot.y - from.y) < 1e-9 || std::abs(to.y - pivot.y) < 1e-9)
        return std::nullopt;
    const double through = from.x + (pivot.x - from.x) * (to.y - from.y) / (pivot.y - from.y);
    const double lean = (to.x - through) / (to.y - pivot.y);
    const double end = from.x + lean * (from.y - pivot.y);
    if (std::abs(end - pivot.x) > std::abs(from.y - pivot.y))
        return std::nullopt;
    return lean;
}

FoldShape ImageCanvas::foldShape(std::size_t fold) const {
    const auto *folds = owner_->pageFolds();
    FoldShape shape{shownFold(fold), {}};
    auto &[shown, handles] = shape;
    if (shown.size() < 2)
        return shape;
    if (fold < folds->controls.size())
        handles = folds->controls[fold];
    if (!fold_drag_ || fold_drag_->fold != fold)
        return shape;
    auto drag = *fold_drag_;
    const bool across = runsAcross(shown.front(), shown.back());
    const auto turn = [&] {
        for (auto &point : shown)
            std::swap(point.x, point.y);
        for (auto &[index, point] : handles)
            std::swap(point.x, point.y);
    };
    if (across) {
        turn();
        for (auto *point : {&drag.from, &drag.to})
            std::swap(point->x, point->y);
        if (drag.pivot)
            std::swap(drag.pivot->x, drag.pivot->y);
    }
    if (drag.point) {
        const auto chosen = std::find_if(handles.begin(), handles.end(), [&](const auto &handle) {
            return handle.first == *drag.point;
        });
        if (chosen != handles.end()) {
            const auto before = chosen == handles.begin() ? shown.front() : (chosen - 1)->second;
            const auto after = chosen + 1 == handles.end() ? shown.back() : (chosen + 1)->second;
            auto to = drag.to;
            if (before.y < after.y)
                to.y = std::clamp(to.y, before.y, after.y);
            for (auto &point : shown) {
                const double span =
                    point.y < drag.from.y ? drag.from.y - before.y : after.y - drag.from.y;
                const double distance =
                    point.y < drag.from.y ? point.y - before.y : after.y - point.y;
                const double weight = span > 0. ? std::clamp(distance / span, 0., 1.) : 0.;
                point += (to - drag.from) * weight;
            }
            chosen->second = to;
        }
    } else if (!drag.pivot) {
        for (auto &point : shown)
            point.x += drag.to.x - drag.from.x;
        for (auto &[index, point] : handles)
            point.x += drag.to.x - drag.from.x;
    } else if (const auto lean = foldLean(*drag.pivot, drag.from, drag.to)) {
        for (auto &point : shown)
            point.x += *lean * (point.y - drag.pivot->y);
        for (auto &[index, point] : handles)
            point.x += *lean * (point.y - drag.pivot->y);
    }
    if (across)
        turn();
    return shape;
}

void ImageCanvas::drawFold(wxDC &dc, const FoldShape &shape) {
    if (shape.line.size() < 2)
        return;
    std::vector<wxPoint> line;
    for (const auto &point : shape.line)
        line.push_back(pointOnCanvas(point));
    dc.SetBrush(*wxTRANSPARENT_BRUSH);
    for (const auto &pen : {wxPen(overlayEdge(), dipPixels(this, 4)),
                            wxPen(foldColour(), dipPixels(this, 2), wxPENSTYLE_LONG_DASH)}) {
        dc.SetPen(pen);
        dc.DrawLines(static_cast<int>(line.size()), line.data());
    }
    const int half = dipPixels(this, 5);
    dc.SetPen(wxPen(*wxWHITE, dipPixels(this, 2)));
    dc.SetBrush(wxBrush(foldColour()));
    for (const auto &end : {line.front(), line.back()})
        dc.DrawRectangle(end.x - half, end.y - half, 2 * half + 1, 2 * half + 1);
    for (const auto &[index, point] : shape.handles)
        dc.DrawCircle(pointOnCanvas(point), half);
}

void ImageCanvas::drawFolds(wxDC &dc) {
    const auto *folds = owner_->pageFolds();
    if (!folds || showsCropEditor())
        return;
    for (std::size_t fold = 0; fold < folds->lines.size(); ++fold)
        drawFold(dc, foldShape(fold));
}

std::vector<cv::Point2d> ImageCanvas::uprightLine(double x) const {
    const auto size = canvas_.unrotated_size.empty() ? canvas_.size : canvas_.unrotated_size;
    const auto &image = owner_->canvasProject().current();
    return shownLine(
        {{x, canvas_.origin.y}, {x, canvas_.origin.y + (size.height - 1.) / canvas_.yppu}},
        image.document->pages.at(image.page).model);
}

FoldShape ImageCanvas::changingBoundary() const {
    const auto document = shownDocument();
    if (!document || !owner_->busy())
        return {};
    if (auto asked = owner_->changingBoundary(*document)) {
        const auto page =
            std::min(owner_->canvasProject().current().page, document->pages.size() - 1);
        asked->line = shownLine(asked->line, document->pages[page].model);
        return std::move(*asked);
    }
    return dropped_boundary_ && dropped_boundary_->document.lock() == document &&
                   dropped_boundary_->page == photographedPage()
               ? dropped_boundary_->shape
               : FoldShape{};
}

void ImageCanvas::drawImage(wxDC &dc, bool use_cache) {
    if (live_preview_) {
        const auto shown = placement(live_preview_->canvas, live_preview_->bitmap.GetSize());
        if (auto graphics = std::unique_ptr<wxGraphicsContext>(graphicsContextFor(dc))) {
            graphics->SetInterpolationQuality(wxINTERPOLATION_FAST);
            graphics->DrawBitmap(live_preview_->bitmap, shown.m_x, shown.m_y, shown.m_width,
                                 shown.m_height);
        }
        return;
    }
    const wxPoint origin = imageOrigin();
    const auto shown = placement(canvas_, image_.GetSize());
    const double width = shown.m_width, height = shown.m_height;
    const double scale = GetContentScaleFactor();
    constexpr double kMaximumCachedPixels = 16e6;
    const auto draw = [&](wxGraphicsContext &graphics, double x, double y) {
        graphics.SetInterpolationQuality(view_changing_ ? wxINTERPOLATION_FAST
                                                        : wxINTERPOLATION_BEST);
        graphics.DrawBitmap(bitmap_, x, y, width, height);
    };
    const auto detail =
        detail_ ? placement(detail_->canvas, detail_->bitmap.GetSize()) : wxRect2DDouble();
    const auto draw_detail = [&](wxGraphicsContext &graphics) {
        if (!detail_)
            return;
        graphics.SetInterpolationQuality(detail.m_width * scale >= 2 * detail_->bitmap.GetWidth()
                                             ? wxINTERPOLATION_NONE
                                             : wxINTERPOLATION_BEST);
        graphics.DrawBitmap(detail_->bitmap, detail.m_x, detail.m_y, detail.m_width,
                            detail.m_height);
    };
    if (!use_cache || view_changing_ || width * height * scale * scale > kMaximumCachedPixels) {
        zoomed_ = wxBitmap();
        accountMemory();
        if (auto graphics =
                std::unique_ptr<wxGraphicsContext>(dewarper::gui::graphicsContextFor(dc))) {
            const wxRect visible(scrollOrigin(), viewportSize());
            if (!detail_ || !detail.Contains(wxRect2DDouble(visible.x, visible.y, visible.width,
                                                            visible.height)))
                draw(*graphics, shown.m_x, shown.m_y);
            draw_detail(*graphics);
        }
        return;
    }
    if (!zoomed_.IsOk() || zoomed_zoom_ != zoom_ || zoomed_scale_ != scale) {
        wxBitmap zoomed;
        dewarper::gui::createBitmapWithLogicalSize(
            zoomed, wxSize(std::max(1, wxRound(width)) + 2, std::max(1, wxRound(height)) + 2),
            scale);
        wxMemoryDC memory(zoomed);
        memory.SetBackground(wxBrush(GetBackgroundColour()));
        memory.Clear();
        if (auto graphics = std::unique_ptr<wxGraphicsContext>(wxGraphicsContext::Create(memory)))
            draw(*graphics, shown.m_x - origin.x + 1, shown.m_y - origin.y + 1);
        memory.SelectObject(wxNullBitmap);
        zoomed_ = zoomed;
        zoomed_zoom_ = zoom_;
        zoomed_scale_ = scale;
        accountMemory();
    }
    dc.DrawBitmap(zoomed_, origin - wxPoint(1, 1));
    if (detail_)
        if (auto graphics =
                std::unique_ptr<wxGraphicsContext>(dewarper::gui::graphicsContextFor(dc)))
            draw_detail(*graphics);
}

void ImageCanvas::drawWaitingOverlay(wxDC &dc) {
    if (auto graphics = std::unique_ptr<wxGraphicsContext>(graphicsContextFor(dc))) {
        const auto shown = placement(canvas_, image_.GetSize());
        graphics->SetPen(*wxTRANSPARENT_PEN);
        graphics->SetBrush(wxBrush(wxColour(32, 32, 32, 112)));
        graphics->DrawRectangle(shown.m_x, shown.m_y, shown.m_width, shown.m_height);
    }
}

void ImageCanvas::drawEmptyProjectHint(wxDC &dc) {
    const auto &state = owner_->canvasProject();
    if (!state.images.empty() || !state.pending_images.empty() || owner_->loadingProject())
        return;
    const wxRect visible = visibleRect();
    const int width = std::max(1, visible.width - 2 * dipPixels(this, kCanvasMargin));
    dc.SetFont(GetFont().Larger().Larger());
    dc.SetTextForeground(wxColour(160, 163, 168));
    wxString text, line;
    for (const auto &word : wxSplit(_("Drag images here to add to project"), ' ')) {
        const wxString longer = line.empty() ? word : line + " " + word;
        if (!line.empty() && dc.GetTextExtent(longer).x > width) {
            text += line + "\n";
            line = word;
        } else
            line = longer;
    }
    dc.DrawLabel(text + line, visible, wxALIGN_CENTER);
}

void ImageCanvas::viewChanged() {
    updateLoadingIndicator();
    placeApplyButton();
    dropDetailRequest(false);
    if (image_.IsOk()) {
        view_changing_ = true;
        detail_timer_.StartOnce(150);
    }
}

void ImageCanvas::requestDetail() {
    if (!image_.IsOk() || live_preview_requested_ || live_preview_)
        return;
    const double scale = GetContentScaleFactor();
    const bool wanted =
        source_ && !source_->options.diagnostic && reduction_ < .999 && zoom_ * scale > 1.02;
    if (!wanted) {
        if (detail_ || detail_requested_) {
            dropDetailRequest(true);
            Refresh();
        }
        return;
    }
    const wxRect visible(scrollOrigin(), viewportSize());
    const wxPoint origin = imageOrigin();
    const double per_pixel = zoom_ * reduction_;
    const cv::Rect2d in_view((visible.x - origin.x) / per_pixel, (visible.y - origin.y) / per_pixel,
                             visible.width / per_pixel, visible.height / per_pixel);
    const auto within = [&](double margin) {
        return cv::Rect(cv::Point(int(std::floor(in_view.x - margin)),
                                  int(std::floor(in_view.y - margin))),
                        cv::Point(int(std::ceil(in_view.br().x + margin)),
                                  int(std::ceil(in_view.br().y + margin)))) &
               cv::Rect({0, 0}, output_size_);
    };
    const double slack = 1. / reduction_ + 1.;
    const cv::Rect needed = within(slack);
    if (needed.empty())
        return;
    double density = dewarper::gui::detailDensity(zoom(), display());
    const auto covers = [&](const cv::Rect &region, double rendered) {
        return (region & needed) == needed && rendered >= .95 * density;
    };
    if ((detail_ && covers(detail_->region, detail_->density)) ||
        (detail_requested_ && covers(detail_requested_->first, detail_requested_->second)))
        return;
    constexpr double kMaximumPixels = 32e6;
    const auto area = [](const cv::Rect &rect) { return double(rect.width) * rect.height; };
    cv::Rect region = within(slack + std::max(in_view.width, in_view.height) / 8);
    if (area(region) * density * density > kMaximumPixels)
        region = needed;
    if (area(region) * density * density > kMaximumPixels)
        density = std::sqrt(kMaximumPixels / area(region));
    dropDetailRequest(false);
    auto channel = std::make_shared<dewarper::gui::WorkerChannel>(this);
    detail_channel_ = channel;
    detail_requested_ = std::make_pair(region, density);
    const double square = 8. * density / reduction_;
    const cv::Point2d offset(region.x * density, region.y * density);
    try {
        jobs_.launchLatest(
            detail_job_, channel,
            [channel, source = *source_, generation = preview_generation_, region, density, square,
             offset, gpu = gpu_previews_.load()] {
                const engine::WorkPriorityScope priority(engine::WorkPriority::Display);
                auto result = std::make_shared<RenderedDetail>();
                result->generation = generation;
                result->region = region;
                result->density = density;
                try {
                    engine::PipelineCallbacks callbacks;
                    callbacks.cancelled = [channel] { return channel->isCancelled(); };
                    callbacks.interactive = true;
                    auto options = source.options;
                    options.gpu = gpu;
                    const auto location = source.detail_cache_location
                                              ? source.detail_cache_location(callbacks)
                                              : PreviewCacheLocation{};
                    const auto regional = location.region(region, density);
                    const auto &key = regional.identity;
                    if (channel->isCancelled())
                        return;
                    auto stored = regional.needsSourceRender() ? std::optional<engine::Preview>{}
                                                               : regional.read();
                    if (channel->isCancelled())
                        return;
                    auto part = stored ? std::move(*stored)
                                       : engine::renderRegion(*source.document, source.page,
                                                              options, region, density, callbacks);
                    if (channel->isCancelled())
                        return;
                    if (!stored && location.store && !key.empty())
                        location.store->write(key, part);
                    if (channel->isCancelled())
                        return;
                    result->rgb = dewarper::gui::displayRgb(part, square, offset);
                    part.canvas.page_mask.release();
                    result->canvas = part.canvas;
                } catch (const engine::OperationCancelled &) {
                    return;
                } catch (const std::exception &) {
                }
                auto event = std::make_unique<wxThreadEvent>(wxEVT_THREAD);
                event->SetPayload(result);
                channel->post(std::move(event));
            });
    } catch (const std::exception &) {
        dropDetailRequest(false);
    }
}

void ImageCanvas::dropDetailRequest(bool discard_pixels) {
    if (detail_channel_)
        detail_channel_->disconnect();
    detail_channel_.reset();
    detail_requested_.reset();
    if (discard_pixels)
        detail_.reset();
}

void ImageCanvas::detailRendered(wxThreadEvent &event) {
    if (!detail_channel_ || !detail_channel_->accepts(event))
        return;
    const auto result = event.GetPayload<std::shared_ptr<RenderedDetail>>();
    if (result->generation != preview_generation_ || !detail_requested_ ||
        detail_requested_->first != result->region || detail_requested_->second != result->density)
        return;
    detail_requested_.reset();
    if (result->rgb.empty())
        return;
    detail_ = Detail{wxBitmap(imageFromRgb(result->rgb)), result->canvas, result->region,
                     result->density};
    accountMemory();
    Refresh();
}

void ImageCanvas::paint(wxPaintEvent &) {
    wxAutoBufferedPaintDC dc(this);
    dc.SetBackground(wxBrush(GetBackgroundColour()));
    dc.Clear();
    PrepareDC(dc);
    drawContent(dc);
    drawFocusCue(dc);
}

void ImageCanvas::drawFocusCue(wxDC &dc) {
#ifndef __WXOSX__
    if (!HasFocus() || !IsEnabled())
        return;
#ifdef __WXMSW__
    if (::SendMessageW(static_cast<HWND>(GetHandle()), WM_QUERYUISTATE, 0, 0) & UISF_HIDEFOCUS)
        return;
#endif
    const auto bounds = GetClientRect().Deflate(dipPixels(this, 2));
    if (bounds.IsEmpty())
        return;
    const auto origin = dc.GetDeviceOrigin();
    dc.SetDeviceOrigin(0, 0);
    wxRendererNative::Get().DrawFocusRect(this, dc, bounds);
    dc.SetDeviceOrigin(origin.x, origin.y);
#else
    (void)dc;
#endif
}

void ImageCanvas::drawContent(wxDC &dc) {
    if (!bitmap_.IsOk()) {
        drawEmptyProjectHint(dc);
        return;
    }
    drawImage(dc);
    if (waiting_for_correction_) {
        drawWaitingOverlay(dc);
        return;
    }
    if (crop_editor_ || crop_left_) {
        drawCropEditor(dc);
        return;
    }
    if (!editing_enabled_) {
        drawFold(dc, changingBoundary());
        return;
    }
    if (control_crop_)
        drawCropOverlay(dc, *control_crop_, false);
    const auto &state = owner_->canvasProject();
    if (state.images.empty())
        return;
    const auto &current = state.current();
    const auto &controls = owner_->controls();
    if (guides_document_.lock() != current.document || guides_page_ != current.page ||
        guides_controls_ != controls.data()) {
        guides_.clear();
        guide_handles_.clear();
        for (const auto &control : controls)
            if (control.guide_id >= 0)
                guides_[control.guide_id].push_back(&control);
        for (auto &[id, points] : guides_) {
            const int axis = points.front()->guide_axis;
            std::sort(points.begin(), points.end(), [axis](auto a, auto b) {
                return axis == 1 ? a->anchor.x < b->anchor.x : a->anchor.y < b->anchor.y;
            });
            guide_handles_.insert(points.front()->id);
            guide_handles_.insert(points[points.size() / 2]->id);
            guide_handles_.insert(points.back()->id);
        }
        guides_document_ = current.document;
        guides_page_ = current.page;
        guides_controls_ = controls.data();
    }
    drawFolds(dc);
    const auto in_group = [this](const engine::ControlPoint &control) {
        return dragged_ && group_ && group_->ids.count(control.id);
    };
    const auto is_dragged = [this, &in_group](const engine::ControlPoint &control) {
        return (dragged_ && dragged_->id == control.id) || in_group(control);
    };
    const auto drawn_at = [&](const engine::ControlPoint &control) {
        if (guide_drag_ && control.guide_id == guide_drag_->guide &&
            engine::straightGuidePoint(control))
            return pointOnCanvas(control.position + guide_drag_->to - guide_drag_->from);
        if (in_group(control))
            return pointOnCanvas(control.position + groupOffset());
        return pointOnCanvas(is_dragged(control) ? dragged_->position : control.position);
    };
    for (const auto &[id, points] : guides_) {
        if (const int side = points.front()->rectangle_side; side >= 0 && sideCorners(side))
            continue;
        const bool across = (points.front()->guide_axis == 1) != (canvas_.quarter_turns % 2 != 0);
        std::vector<wxPoint> line;
        for (const auto *point : points)
            line.push_back(drawn_at(*point));
        const bool straight = std::any_of(points.begin(), points.end(), [](const auto *point) {
            return engine::straightGuidePoint(*point);
        });
        for (const auto &pen : {wxPen(overlayEdge(), dipPixels(this, straight ? 4 : 3)),
                                wxPen(across ? wxColour(50, 170, 95) : wxColour(0, 155, 205),
                                      dipPixels(this, straight ? 2 : 1))}) {
            dc.SetPen(pen);
            for (std::size_t i = 1; i < line.size(); ++i)
                dc.DrawLine(line[i - 1], line[i]);
        }
    }
    std::array<std::optional<wxPoint>, 4> music_corners;
    for (const auto &control : controls)
        if (control.music_corner >= 0 && control.music_corner < 4)
            music_corners[control.music_corner] = drawn_at(control);
    std::array<std::vector<wxPoint>, 4> sides;
    std::set<std::uint64_t> on_sides;
    for (int side = 0; side < 4; ++side)
        for (const auto &control : sideLine(side)) {
            sides[side].push_back(drawn_at(control));
            on_sides.insert(control.id);
        }
    for (const auto &pen :
         {wxPen(overlayEdge(), dipPixels(this, 4)),
          wxPen(wxColour(255, 183, 77), dipPixels(this, 2), wxPENSTYLE_SHORT_DASH)}) {
        dc.SetPen(pen);
        for (const auto &line : sides)
            for (std::size_t i = 1; i < line.size(); ++i)
                dc.DrawLine(line[i - 1], line[i]);
    }
    const wxColour side_point(175, 82, 222);
    if (side_drag_) {
        dc.SetPen(wxPen(*wxWHITE, dipPixels(this, 2)));
        dc.SetBrush(wxBrush(side_point));
        dc.DrawCircle(pointOnCanvas(side_drag_->to), dipPixels(this, 6));
    }
    for (const auto &control : controls) {
        const int side = control.rectangle_side;
        const bool side_end = side >= 0 && !sides[side].empty() && !on_sides.count(control.id);
        if (control.music_corner >= 0 || side_end)
            continue;
        const bool active = is_dragged(control);
        const wxPoint location = drawn_at(control);
        dc.SetPen(active || control.edited ? wxPen(wxColour(255, 255, 255), dipPixels(this, 2))
                                           : *wxTRANSPARENT_PEN);
        dc.SetBrush(wxBrush(side >= 0         ? side_point
                            : active          ? wxColour(255, 169, 67)
                            : locked(control) ? dewarper::gui::secondaryTextColour()
                                              : wxColour(0, 124, 166)));
        const int radius = active || control.edited           ? 6
                           : guide_handles_.count(control.id) ? 4
                           : zoom_ < 1.                       ? 1
                                                              : 2;
        dc.DrawCircle(location, dipPixels(this, radius));
    }
    for (const auto &location : music_corners)
        if (location) {
            const int half = dipPixels(this, 6);
            dc.SetPen(wxPen(*wxWHITE, dipPixels(this, 2)));
            dc.SetBrush(wxBrush(wxColour(255, 169, 67)));
            dc.DrawRectangle(location->x - half, location->y - half, 2 * half + 1, 2 * half + 1);
        }
    const auto highlight = wxSystemSettings::GetColour(wxSYS_COLOUR_HIGHLIGHT);
    for (const auto &selected : chosenPoints()) {
        const wxPoint location = drawn_at(selected);
        const int radius = dipPixels(this, 11);
        dc.SetBrush(*wxTRANSPARENT_BRUSH);
        for (const auto &pen :
             {wxPen(overlayEdge(), dipPixels(this, 5)), wxPen(highlight, dipPixels(this, 3))}) {
            dc.SetPen(pen);
            if (selected.music_corner >= 0)
                dc.DrawRectangle(location.x - radius, location.y - radius, 2 * radius + 1,
                                 2 * radius + 1);
            else
                dc.DrawCircle(location, radius);
        }
    }
    if (band_)
        if (const auto graphics = std::unique_ptr<wxGraphicsContext>(graphicsContextFor(dc))) {
            const wxRect area(band_->from, band_->to);
            graphics->SetPen(wxPen(highlight, dipPixels(this, 1)));
            graphics->SetBrush(
                wxBrush(wxColour(highlight.Red(), highlight.Green(), highlight.Blue(), 48)));
            graphics->DrawRectangle(area.x, area.y, area.width - 1, area.height - 1);
        }
}

void ImageCanvas::leftDown(wxMouseEvent &event) {
    cancelEditingView();
    if (!bitmap_.IsOk())
        return;
    SetFocus();
    if (crop_editor_ && !space_held_) {
        cropPress(event);
        return;
    }
    press_ = event.GetPosition();
    if (editing_enabled_)
        applyNudge();
    if (editing_enabled_) {
        const auto hit = hitTest(event.GetPosition());
        guide_drag_.reset();
        fold_drag_.reset();
        side_drag_.reset();
        group_.reset();
        if (hit && event.CmdDown()) {
            if (chosen(hit->id))
                unchoosePoint(hit->id);
            else
                chooseAlso(hit->id);
            Refresh();
            return;
        }
        if (!hit && event.ShiftDown()) {
            const wxPoint at = documentPoint(event.GetPosition());
            band_ = Band{at, at, event.CmdDown()};
            CaptureMouse();
            Refresh();
            return;
        }
        dragged_ = hit;
        if (dragged_) {
            group_ = groupOf(*dragged_);
            if (chosen(dragged_->id) && chosenPoints().size() > 1)
                chooseAlso(dragged_->id);
            else
                choosePoint(dragged_->id);
        } else {
            if (!event.CmdDown())
                clearChosen();
            const auto fold = foldAt(event.GetPosition());
            side_drag_ = fold && fold->point ? std::nullopt : sideAt(event.GetPosition());
            if (fold && fold->point)
                fold_drag_ = FoldDrag{fold->fold, fold->pivot, fold->at, fold->at, fold->point};
            if (!side_drag_ && !fold_drag_)
                if (const auto guide = movableGuideAt(event.GetPosition())) {
                    const auto at = pageAt(event.GetPosition());
                    guide_drag_ = GuideDrag{*guide, at, at};
                }
            if (!side_drag_ && !guide_drag_ && !fold_drag_)
                if (fold)
                    fold_drag_ = FoldDrag{fold->fold, fold->pivot, fold->at, fold->at, fold->point};
        }
    }
    if (dragged_ || side_drag_ || guide_drag_ || fold_drag_) {
        CaptureMouse();
        Refresh();
        return;
    }
    pan_start_ = ClientToScreen(event.GetPosition());
    pan_scroll_origin_ = scrollOrigin();
    CaptureMouse();
    SetCursor(panCursor(true));
}

void ImageCanvas::mouseMove(wxMouseEvent &event) {
    pointer_inside_ = visibleRect().Contains(event.GetPosition());
    const bool left_drag = event.Dragging() && event.LeftIsDown();
    if (left_drag && pan_start_) {
        const wxPoint movement = *pan_start_ - ClientToScreen(event.GetPosition());
        if (movement != wxPoint())
            kept_.reset();
        scrollTo(pan_scroll_origin_ + movement);
        return;
    }
    if (crop_editor_) {
        cropDrag(event);
        return;
    }
    if (left_drag && band_) {
        band_->to = documentPoint(event.GetPosition());
        Refresh();
        return;
    }
    if (left_drag && dragged_) {
        dragged_->position = pageAt(event.GetPosition());
        if (group_) {
            if (!group_->straight)
                queueLiveControlPreview(
                    [ids = std::vector<std::uint64_t>(group_->ids.begin(), group_->ids.end()),
                     offset = groupOffset()](engine::Document &document, std::size_t page) {
                        engine::moveControlPoints(document, page, ids, offset);
                    });
        } else if (dragged_->music_corner < 0 && !engine::straightGuidePoint(*dragged_))
            queueLiveControlPreview([id = dragged_->id, position = dragged_->position](
                                        engine::Document &document, std::size_t page) {
                engine::moveControlPoint(document, page, id, position);
            });
        Refresh();
        return;
    }
    if (left_drag && side_drag_) {
        side_drag_->to = pageAt(event.GetPosition());
        Refresh();
        return;
    }
    if (left_drag && guide_drag_) {
        guide_drag_->to = pageAt(event.GetPosition());
        Refresh();
        return;
    }
    if (left_drag && fold_drag_) {
        fold_drag_->to = pageAt(event.GetPosition());
        Refresh();
        return;
    }
    if (editing_enabled_ && !showsCropEditor() && !event.Dragging()) {
        const bool on_point = hitTest(event.GetPosition()).has_value();
        const auto fold_hit = foldAt(event.GetPosition());
        const bool on_fold_point = fold_hit && fold_hit->point;
        const auto side = on_point || on_fold_point ? std::nullopt : sideAt(event.GetPosition());
        const bool across = (side && side->side % 2 == 0) != (canvas_.quarter_turns % 2 != 0);
        const bool on_guide =
            !on_point && !on_fold_point && !side && movableGuideAt(event.GetPosition());
        const auto fold =
            on_point || side || on_guide ? std::nullopt : foldCursor(event.GetPosition());
        SetCursor(side       ? wxCursor(across ? wxCURSOR_SIZENS : wxCURSOR_SIZEWE)
                  : on_guide ? wxCursor(wxCURSOR_SIZING)
                  : fold     ? *fold
                             : wxCursor(wxCURSOR_ARROW));
    }
}

void ImageCanvas::leftUp(wxMouseEvent &event) {
    cancelLiveControlPreview();
    if (pan_start_) {
        pan_start_.reset();
        if (HasCapture())
            ReleaseMouse();
        if (crop_editor_)
            showCropPointer(event.GetPosition());
        else
            SetCursor(editing_enabled_ ? wxCursor(wxCURSOR_ARROW) : panCursor(false));
        return;
    }
    if (crop_editor_) {
        cropRelease(event);
        return;
    }
    const wxPoint at = event.GetPosition();
    if (const auto band = std::exchange(band_, std::nullopt)) {
        if (HasCapture())
            ReleaseMouse();
        selectPointsIn(wxRect(windowPoint(band->from), at), band->add);
        return;
    }
    if (const auto guide = std::exchange(guide_drag_, std::nullopt)) {
        if (releaseDrag(press_, at)) {
            std::optional<KeptView> handle;
            if (const auto ends = guideEnds(guide->guide))
                handle = KeptView{true,
                                  ends->first.id,
                                  ends->second.id,
                                  ends->first.position,
                                  ends->second.position,
                                  guide->from};
            beginEdit(handle, at,
                      [&] { owner_->moveGuide(guide->guide, pageAt(at) - guide->from); });
        }
    } else if (fold_drag_) {
        const auto to = fold_drag_->to = pageAt(at);
        const auto shape = foldShape(fold_drag_->fold);
        const auto fold = std::exchange(fold_drag_, std::nullopt);
        if (releaseDrag(press_, at)) {
            const auto move = [&] {
                if (fold->point)
                    owner_->movePageFoldPoint(fold->fold, *fold->point, to);
                else if (!fold->pivot)
                    owner_->movePageFold(fold->fold, fold->from, to);
                else
                    owner_->tiltPageFold(fold->fold, *fold->pivot, fold->from, to);
            };
            if (!fold->point && fold->pivot && !foldLean(*fold->pivot, fold->from, to))
                wxBell();
            else if (const auto *folds = owner_->pageFolds();
                     folds && folds->boundary == fold->fold)
                editBoundary(shape, at, move);
            else
                beginEdit(std::nullopt, at, move);
        }
    } else if (const auto side = std::exchange(side_drag_, std::nullopt)) {
        const auto to = pageAt(at);
        if (releaseDrag(pointOnCanvas(side->from), pointOnCanvas(to))) {
            std::optional<KeptView> handle;
            if (const auto corners = sideCorners(side->side)) {
                const auto first = corners->first.position,
                           along = corners->second.position - first;
                const double t =
                    along.dot(along) > 0. ? (to - first).dot(along) / along.dot(along) : 0.;
                handle = KeptView{true,
                                  corners->first.id,
                                  corners->second.id,
                                  corners->first.position,
                                  corners->second.position,
                                  first + along * std::clamp(t, .02, .98)};
            }
            beginEdit(handle, at, [&] { owner_->bendMusicSide(side->side, side->from, to); });
        }
    } else if (nudging_) {
        applyNudge();
        return;
    } else if (const auto control = std::exchange(dragged_, std::nullopt)) {
        const auto group = std::exchange(group_, std::nullopt);
        if (releaseDrag(press_, at)) {
            if (group)
                applyGroupMove(*group, control->id, pageAt(at));
            else
                applyMove(*control, pageAt(at));
        }
    } else {
        if (HasCapture())
            ReleaseMouse();
        return;
    }
    Refresh();
}

bool ImageCanvas::abandonDrags() {
    const bool dragging = dragged_ || side_drag_ || guide_drag_ || fold_drag_ || band_;
    dragged_.reset();
    group_.reset();
    band_.reset();
    side_drag_.reset();
    guide_drag_.reset();
    fold_drag_.reset();
    return dragging;
}

bool ImageCanvas::releaseDrag(wxPoint from, wxPoint to) {
    if (HasCapture())
        ReleaseMouse();
    const wxPoint moved = to - from;
    return std::hypot(moved.x, moved.y) >= dipPixels(this, 3);
}

void ImageCanvas::applyMove(const engine::ControlPoint &control, cv::Point2d position) {
    beginEdit(KeptView{true, control.id, control.id, position, position, position},
              windowPoint(pointOnCanvas(position)),
              [&] { owner_->movePoint(control.id, position); });
}

void ImageCanvas::applyGroupMove(const GroupDrag &group, std::uint64_t grabbed,
                                 cv::Point2d position) {
    beginEdit(KeptView{true, grabbed, grabbed, position, position, position},
              windowPoint(pointOnCanvas(position)), [&] {
                  owner_->movePoints({group.ids.begin(), group.ids.end()}, position - group.from);
              });
}

void ImageCanvas::beginEdit(std::optional<KeptView> handle, wxPoint at,
                            const std::function<void()> &edit) {
    auto view = handle.value_or(KeptView{});
    view.anchor = viewportPoint(at);
    view.kept = pageAt(at);
    edit_anchor_ = std::move(view);
    edit();
    edit_anchor_.reset();
}

void ImageCanvas::editBoundary(const FoldShape &dropped, wxPoint at,
                               const std::function<void()> &edit) {
    const auto document = shownDocument();
    KeptView view;
    if (document)
        view.photographed = engine::pageToSource(
            *document, std::min(owner_->canvasProject().current().page, document->pages.size() - 1),
            pageAt(at));
    dropped_boundary_ = DroppedBoundary{dropped, document, photographedPage()};
    beginEdit(view, at, edit);
    if (editing_enabled_)
        dropped_boundary_.reset();
}

void ImageCanvas::bindEdit(wxMenu &menu, int id, wxPoint at, std::function<void()> edit) {
    menu.Bind(
        wxEVT_MENU,
        [this, at, edit = std::move(edit)](wxCommandEvent &) { beginEdit(std::nullopt, at, edit); },
        id);
}

void ImageCanvas::keepView(std::optional<cv::Point2d> changed) {
    kept_.reset();
    const auto &state = owner_->canvasProject();
    if (fit_mode_ || !image_.IsOk() || state.images.empty())
        return;
    auto view = edit_anchor_.value_or(KeptView{});
    if (!edit_anchor_) {
        const auto shown =
            changed ? std::optional<wxPoint>(windowPoint(pointOnCanvas(*changed))) : std::nullopt;
        if (shown && visibleRect().Contains(*shown)) {
            view.anchor = viewportPoint(*shown);
            view.kept = *changed;
        } else {
            const auto size = viewportSize();
            view.anchor = wxPoint(size.x / 2, size.y / 2);
            view.kept = pageAt(windowPoint(scrollOrigin() + view.anchor));
        }
    }
    view.page = view.photographed ? photographedPage() : currentPage();
    view.before = state.current().document;
    kept_ = std::move(view);
}

std::optional<cv::Point2d> ImageCanvas::keptPlace() {
    if (!kept_)
        return std::nullopt;
    const auto &state = owner_->canvasProject();
    const auto document = state.images.empty() ? nullptr : state.current().document;
    if (document && kept_->page == (kept_->photographed ? photographedPage() : currentPage())) {
        const bool unchanged = document == kept_->before.lock();
        const auto picture = shownDocument();
        if (owner_->busy() && !kept_->shown && picture && picture == kept_->before.lock())
            return kept_->kept;
        if (!kept_->shown || document == kept_->after.lock()) {
            kept_->shown = true;
            kept_->after = document;
            if (kept_->photographed && !unchanged)
                if (const auto place =
                        engine::sourceToPage(*document, state.current().page, *kept_->photographed);
                    std::isfinite(place.x) && std::isfinite(place.y))
                    return place;
            std::optional<cv::Point2d> first, second;
            if (kept_->handle && !unchanged)
                for (const auto &control : owner_->controls()) {
                    if (control.id == kept_->first)
                        first = control.position;
                    if (control.id == kept_->second)
                        second = control.position;
                }
            if (!first || !second)
                return kept_->kept;
            using Point = std::complex<double>;
            const auto point = [](cv::Point2d p) { return Point(p.x, p.y); };
            const Point from = point(kept_->first_at), to = point(*first);
            const Point along = point(kept_->second_at) - from;
            const Point scale = along == Point() ? Point(1.) : (point(*second) - to) / along;
            const Point place = to + (point(kept_->grabbed) - from) * scale;
            return cv::Point2d(place.real(), place.imag());
        }
    }
    kept_.reset();
    return std::nullopt;
}

std::optional<engine::ControlPoint> ImageCanvas::selectedControl() const {
    if (!selected_ || selected_page_ != currentPage())
        return std::nullopt;
    for (const auto &control : owner_->controls())
        if (control.id == *selected_)
            return control;
    return std::nullopt;
}

std::string ImageCanvas::currentPage() const {
    const auto &state = owner_->canvasProject();
    if (state.images.empty() || !state.current().document)
        return {};
    return cropModeKey(state.current(), state.current().page);
}

std::string ImageCanvas::photographedPage() const {
    const auto &state = owner_->canvasProject();
    if (state.images.empty() || !state.current().document)
        return {};
    const auto &document = *state.current().document;
    return nlohmann::json::array({document.source_path.generic_u8string(), document.source_frame,
                                  state.current().page})
        .dump();
}

bool ImageCanvas::chosen(std::uint64_t id) const {
    return selected_ && selected_page_ == currentPage() &&
           (*selected_ == id || also_selected_.count(id));
}

std::vector<engine::ControlPoint> ImageCanvas::chosenPoints() const {
    std::vector<engine::ControlPoint> points;
    if (!editing_enabled_ || !selected_ || selected_page_ != currentPage())
        return points;
    for (const auto &control : owner_->controls())
        if (control.id == *selected_ || also_selected_.count(control.id))
            points.push_back(control);
    return points;
}

std::vector<std::uint64_t> ImageCanvas::deletablePoints() const {
    std::vector<std::uint64_t> ids;
    for (const auto &control : chosenPoints())
        if (control.music_corner < 0)
            ids.push_back(control.id);
    return ids;
}

void ImageCanvas::choosePoint(std::uint64_t id) {
    selected_ = id;
    also_selected_.clear();
    selected_page_ = currentPage();
    notifyAccessibleItems(accessible_items_);
}

void ImageCanvas::chooseAlso(std::uint64_t id) {
    if (!selected_ || selected_page_ != currentPage()) {
        choosePoint(id);
        return;
    }
    if (selectedControl())
        also_selected_.insert(*selected_);
    also_selected_.erase(id);
    selected_ = id;
    notifyAccessibleItems(accessible_items_);
}

void ImageCanvas::unchoosePoint(std::uint64_t id) {
    if (!chosen(id))
        return;
    also_selected_.erase(id);
    if (*selected_ == id)
        refocusChosen();
    notifyAccessibleItems(accessible_items_);
}

void ImageCanvas::refocusChosen() {
    selected_.reset();
    for (const auto &control : tabOrder())
        if (also_selected_.erase(control.id)) {
            selected_ = control.id;
            break;
        }
    if (!selected_)
        also_selected_.clear();
}

void ImageCanvas::forgetUnavailablePoints() {
    if (!selected_ || selected_page_ != currentPage())
        return;
    std::set<std::uint64_t> present;
    for (const auto &control : owner_->controls())
        if (!locked(control))
            present.insert(control.id);
    for (auto id = also_selected_.begin(); id != also_selected_.end();)
        id = present.count(*id) ? std::next(id) : also_selected_.erase(id);
    if (!present.count(*selected_))
        refocusChosen();
}

void ImageCanvas::clearChosen() {
    if (!selected_ && also_selected_.empty())
        return;
    selected_.reset();
    also_selected_.clear();
    notifyAccessibleItems(accessible_items_);
}

void ImageCanvas::selectPointsIn(wxRect rect, bool add) {
    const wxRect area(documentPoint(rect.GetTopLeft()), rect.GetSize());
    selectPoints(
        [&](const engine::ControlPoint &control) {
            return area.Contains(pointOnCanvas(control.position));
        },
        add);
}

void ImageCanvas::selectPoints(const std::function<bool(const engine::ControlPoint &)> &which,
                               bool add) {
    applyNudge();
    std::vector<std::uint64_t> points, corners;
    for (const auto &control : tabOrder())
        if (which(control))
            (control.music_corner < 0 ? points : corners).push_back(control.id);
    points.insert(points.end(), corners.begin(), corners.end());
    if (!add || !selected_ || selected_page_ != currentPage()) {
        selected_.reset();
        also_selected_.clear();
        if (!points.empty()) {
            selected_ = points.front();
            selected_page_ = currentPage();
        }
    }
    for (const auto id : points)
        if (selected_ != id)
            also_selected_.insert(id);
    notifyAccessibleItems(accessible_items_);
    Refresh();
}

void ImageCanvas::selectAllPoints() {
    if (editing_enabled_ && !crop_editor_ && image_.IsOk())
        selectPoints([](const engine::ControlPoint &) { return true; }, true);
}

std::optional<ImageCanvas::GroupDrag>
ImageCanvas::groupOf(const engine::ControlPoint &grabbed) const {
    if (grabbed.music_corner >= 0 || !chosen(grabbed.id))
        return std::nullopt;
    GroupDrag group{{}, grabbed.position};
    for (const auto &control : chosenPoints())
        if (control.music_corner < 0) {
            group.ids.insert(control.id);
            group.straight = group.straight || engine::straightGuidePoint(control);
        }
    return group.ids.size() > 1 ? std::optional<GroupDrag>(std::move(group)) : std::nullopt;
}

void ImageCanvas::selectPoint(std::uint64_t id) {
    choosePoint(id);
    if (const auto chosen = selectedControl())
        revealPagePoint(chosen->position);
    Refresh();
}

void ImageCanvas::releasePoint() {
    selected_.reset();
    also_selected_.clear();
    notifyAccessibleItems(accessible_items_);
    Refresh();
}

bool ImageCanvas::canStraightenGuide(int guide) const {
    const auto &controls = owner_->controls();
    return guide >= 0 &&
           std::count_if(controls.begin(), controls.end(), [guide](const auto &control) {
               return control.guide_id == guide && control.music_corner < 0;
           }) >= 2;
}

void ImageCanvas::selectGuideEndpoint(int guide) {
    const auto selected = selectedControl();
    if (!selected || selected->guide_id != guide)
        return;
    const auto along = [axis = selected->guide_axis](const auto &control) {
        return axis == 0 ? control.position.y : control.position.x;
    };
    const engine::ControlPoint *first = nullptr, *last = nullptr;
    for (const auto &control : owner_->controls()) {
        if (control.guide_id != guide || control.music_corner >= 0)
            continue;
        if (!first || along(control) < along(*first))
            first = &control;
        if (!last || along(control) >= along(*last))
            last = &control;
    }
    if (first && last && selected->id != first->id && selected->id != last->id)
        selectPoint(cv::norm(selected->position - first->position) <=
                            cv::norm(selected->position - last->position)
                        ? first->id
                        : last->id);
}

std::optional<cv::Point2d> ImageCanvas::commandPosition() const {
    if (!image_.IsOk())
        return std::nullopt;
    const wxRect shown = wxRect(windowPoint(imageOrigin()), extent()).Intersect(visibleRect());
    if (shown.IsEmpty())
        return std::nullopt;
    if (pointer_inside_) {
        const wxPoint pointer = ScreenToClient(wxGetMousePosition());
        if (shown.Contains(pointer))
            return pageAt(pointer);
    }
    return pageAt(shown.GetPosition() + wxSize(shown.width / 2, shown.height / 2));
}

ImageCanvas::NewGuide ImageCanvas::guideThrough(cv::Point2d position, bool horizontal) const {
    const bool turned = canvas_.quarter_turns % 2 != 0;
    const int axis = horizontal == turned ? 0 : 1;
    const auto along = [axis](auto &point) -> auto & { return axis == 0 ? point.y : point.x; };
    const wxRect image(windowPoint(imageOrigin()), extent());
    wxRect shown = image.Intersect(visibleRect());
    if (shown.IsEmpty())
        shown = image;
    const auto range = [&] {
        const auto first = pageAt(shown.GetPosition()),
                   last = pageAt(shown.GetPosition() + shown.GetSize());
        return std::minmax({along(first), along(last)});
    };
    const auto [start, end] = range();
    const double half = (end - start) / 4.;
    const int margin = dipPixels(this, 20);
    shown.Deflate(std::min(margin, shown.width / 4), std::min(margin, shown.height / 4));
    const auto [low, high] = range();
    along(position) = std::max(low + half, std::min(along(position), high - half));
    cv::Point2d from = position, to = position;
    along(from) -= half;
    along(to) += half;
    return {from, to, axis};
}

void ImageCanvas::editingKey(wxKeyEvent &event) {
    const int key = event.GetKeyCode();
    const bool plain = !(event.GetModifiers() & ~wxMOD_SHIFT);
    if (key == WXK_ESCAPE && plain && (liveControlDrag() || fold_drag_ || band_)) {
        cancelLiveControlPreview();
        abandonDrags();
        if (HasCapture())
            ReleaseMouse();
        Refresh();
        return;
    }
    if (crop_editor_ && cropKey(event))
        return;
    if (key == WXK_TAB) {
        if (editing_enabled_ && plain && !tabOrder().empty())
            selectNextPoint(!event.ShiftDown());
        else
            Navigate(event.ShiftDown() ? wxNavigationKeyEvent::IsBackward
                                       : wxNavigationKeyEvent::IsForward);
        return;
    }
    const auto chosen_points = chosenPoints();
    if (chosen_points.empty() || !plain) {
        event.Skip();
        return;
    }
    if (!selectedControl())
        chooseAlso(chosen_points.front().id);
    const auto selected = selectedControl();
    const int step = event.ShiftDown() ? 10 : 1;
    switch (key) {
    case WXK_LEFT:
        nudge(-step, 0);
        return;
    case WXK_RIGHT:
        nudge(step, 0);
        return;
    case WXK_UP:
        nudge(0, -step);
        return;
    case WXK_DOWN:
        nudge(0, step);
        return;
    case WXK_ESCAPE:
        applyNudge();
        clearChosen();
        Refresh();
        return;
    case WXK_DELETE:
    case WXK_BACK: {
        if (HasCapture()) {
            cancelLiveControlPreview();
            abandonDrags();
            ReleaseMouse();
        }
        const bool nudged = std::exchange(nudging_, false);
        nudge_timer_.Stop();
        dragged_.reset();
        group_.reset();
        const auto target = *selected;
        const wxPoint at = windowPoint(pointOnCanvas(target.position));
        const auto ids = deletablePoints();
        if (chosen_points.size() > 1) {
            if (ids.empty()) {
                if (!nudged)
                    wxBell();
            } else {
                clearChosen();
                beginEdit(std::nullopt, at, [&] {
                    if (ids.size() > 1)
                        owner_->removePoints(ids);
                    else
                        owner_->removePoint(ids.front());
                });
            }
        } else if (target.music_corner >= 0) {
            if (target.edited || owner_->musicCornerCorrected(target.music_corner))
                beginEdit(std::nullopt, at, [&] { owner_->resetPoint(target.id); });
            else if (!nudged)
                wxBell();
        } else {
            clearChosen();
            beginEdit(std::nullopt, at, [&] { owner_->removePoint(target.id); });
        }
        Refresh();
        return;
    }
    default:
        event.Skip();
    }
}

std::vector<engine::ControlPoint> ImageCanvas::tabOrder() const {
    std::vector<engine::ControlPoint> order;
    for (int corner = 0; corner < 4; ++corner)
        for (const auto &control : owner_->controls())
            if (control.music_corner == corner)
                order.push_back(control);
    std::vector<engine::ControlPoint> others;
    for (const auto &control : owner_->controls())
        if (control.music_corner < 0 && !locked(control))
            others.push_back(control);
    std::stable_sort(others.begin(), others.end(),
                     [this](const engine::ControlPoint &a, const engine::ControlPoint &b) {
                         const wxPoint p = pointOnCanvas(a.position), q = pointOnCanvas(b.position);
                         return p.y != q.y ? p.y < q.y : p.x < q.x;
                     });
    order.insert(order.end(), others.begin(), others.end());
    return order;
}

void ImageCanvas::selectFirstOf(const std::vector<std::uint64_t> &ids) {
    for (const auto &control : tabOrder())
        if (std::find(ids.begin(), ids.end(), control.id) != ids.end()) {
            choosePoint(control.id);
            if (control.music_corner >= 0)
                revealPagePoint(control.position);
            Refresh();
            return;
        }
}

void ImageCanvas::selectNextPoint(bool forward) {
    applyNudge();
    const auto order = tabOrder();
    if (order.empty())
        return;
    std::size_t next = forward ? 0 : order.size() - 1;
    if (const auto selected = selectedControl())
        for (std::size_t i = 0; i < order.size(); ++i)
            if (order[i].id == selected->id) {
                next = forward ? (i + 1) % order.size() : (i + order.size() - 1) % order.size();
                break;
            }
    choosePoint(order[next].id);
    revealPagePoint(order[next].position);
    Refresh();
}

void ImageCanvas::nudge(int dx, int dy) {
    if (HasCapture())
        return;
    if (!nudging_) {
        const auto selected = selectedControl();
        if (!selected)
            return;
        dragged_ = selected;
        group_ = groupOf(*selected);
        nudging_ = true;
    }
    const wxPoint drawn = windowPoint(pointOnCanvas(dragged_->position));
    const auto origin = pageAt(drawn);
    dragged_->position += (pageAt(drawn + wxPoint(1, 0)) - origin) * dx +
                          (pageAt(drawn + wxPoint(0, 1)) - origin) * dy;
    nudge_timer_.StartOnce(400);
    Refresh();
}

void ImageCanvas::applyNudge() {
    nudge_timer_.Stop();
    if (!nudging_)
        return;
    nudging_ = false;
    if (!dragged_)
        return;
    const auto control = *dragged_;
    dragged_.reset();
    const auto group = std::exchange(group_, std::nullopt);
    const auto original = selectedControl();
    if (original && original->position != control.position) {
        if (group)
            applyGroupMove(*group, original->id, control.position);
        else
            applyMove(*original, control.position);
    }
    Refresh();
}

bool ImageCanvas::appendStraightenGuide(wxMenu &menu, int guide, wxPoint point) {
    if (!canStraightenGuide(guide))
        return false;
    menu.Append(wxID_APPLY, _("&Straighten Guide"));
    bindEdit(menu, wxID_APPLY, point, [this, guide] { owner_->straightenGuide(guide); });
    return true;
}

void ImageCanvas::appendDeleteGuide(wxMenu &menu, int guide, wxPoint point) {
    menu.Append(wxID_REMOVE, _("Delete G&uide"));
    bindEdit(menu, wxID_REMOVE, point, [this, guide] { owner_->removeGuide(guide); });
}

wxPoint ImageCanvas::revealPagePoint(cv::Point2d position) {
    const auto point = pointOnCanvas(position);
    if (!visibleRect().Contains(windowPoint(point))) {
        kept_.reset();
        scrollTo(point - wxSize(viewportSize().x / 2, viewportSize().y / 2));
    }
    return windowPoint(pointOnCanvas(position));
}

ImageCanvas::ContextMenuTarget ImageCanvas::contextMenuTarget(wxPoint screen_position) {
    ContextMenuTarget target;
    if (screen_position != wxDefaultPosition) {
        target.point = ScreenToClient(screen_position);
        target.control = hitTest(target.point);
        if (!target.control)
            target.fold = foldAt(target.point);
    } else if (const auto selected = chosenPoint()) {
        target.point = revealPagePoint(selected->position);
        target.control = selected;
    } else {
        auto shown = wxRect(windowPoint(imageOrigin()), extent()).Intersect(visibleRect());
        if (shown.IsEmpty())
            shown = visibleRect();
        target.point = shown.GetPosition() + wxSize(shown.width / 2, shown.height / 2);
    }
    return target;
}

void ImageCanvas::contextMenu(wxContextMenuEvent &event) {
    if (image_.IsOk() && !crop_dragging_)
        showContextMenu(contextMenuTarget(event.GetPosition()));
}

bool ImageCanvas::showContextMenu(const ContextMenuTarget &target) {
    if (!image_.IsOk() || crop_dragging_)
        return false;
    wxMenu menu;
    populateContextMenu(menu, target);
    return PopupMenu(&menu, target.point);
}

void ImageCanvas::populateContextMenu(wxMenu &menu, const ContextMenuTarget &target) {
    const auto point = target.point;
    if (editing_enabled_ && !crop_editor_ && !owner_->busy()) {
        if (const auto &control = target.control) {
            if (control->music_corner < 0 && appendStraightenGuide(menu, control->guide_id, point))
                menu.AppendSeparator();
            if (control->music_corner >= 0) {
                menu.Append(kResetCorner, _("&Reset Corner"));
                menu.Enable(kResetCorner,
                            control->edited || owner_->musicCornerCorrected(control->music_corner));
                bindEdit(menu, kResetCorner, point,
                         [this, id = control->id] { owner_->resetPoint(id); });
                menu.Append(kRemoveRectangle, _("&Delete Perspective Rectangle"));
                bindEdit(menu, kRemoveRectangle, point,
                         [this] { owner_->removePerspectiveRectangle(); });
            } else {
                if (const auto ids = deletablePoints(); chosen(control->id) && ids.size() > 1) {
                    menu.Append(wxID_DELETE, _("&Delete Staff Points"));
                    bindEdit(menu, wxID_DELETE, point, [this, ids] {
                        clearChosen();
                        owner_->removePoints(ids);
                    });
                } else {
                    const bool straight = engine::straightGuidePoint(*control);
                    menu.Append(wxID_DELETE,
                                straight ? _("&Delete Point") : _("&Delete Staff Point"));
                    bindEdit(menu, wxID_DELETE, point,
                             [this, id = control->id] { owner_->removePoint(id); });
                }
                if (control->guide_id >= 0)
                    appendDeleteGuide(menu, control->guide_id, point);
                if (control->guide_id >= 0 && owner_->guideResettable(control->guide_id)) {
                    menu.Append(kResetGuide, _("&Reset Guide"));
                    bindEdit(menu, kResetGuide, point,
                             [this, id = control->guide_id] { owner_->resetGuide(id); });
                }
            }
        } else {
            const cv::Point2d position = pageAt(point);
            const bool on_fold = target.fold.has_value();
            if (on_fold)
                appendFoldItems(menu, *target.fold, point);
            if (sideAt(point)) {
                menu.Append(kRemoveRectangle, _("&Delete Perspective Rectangle"));
                bindEdit(menu, kRemoveRectangle, point,
                         [this] { owner_->removePerspectiveRectangle(); });
                menu.AppendSeparator();
            }
            if (const auto guide = guideLineAt(point)) {
                menu.Append(kAddGuidePoint, _("A&dd Point to Guide"));
                bindEdit(menu, kAddGuidePoint, point, [this, guide = *guide, position] {
                    owner_->addGuidePoint(guide, position);
                });
                appendStraightenGuide(menu, *guide, point);
                appendDeleteGuide(menu, *guide, point);
                menu.AppendSeparator();
            } else if (const auto observed = guideLineAt(point, true)) {
                appendStraightenGuide(menu, *observed, point);
                appendDeleteGuide(menu, *observed, point);
                menu.AppendSeparator();
            }
            menu.Append(wxID_ADD, _("Add Staff Poi&nt"));
            menu.Enable(wxID_ADD, !staff_points_locked_);
            bindEdit(menu, wxID_ADD, point, [this, position] { owner_->addPoint(position); });
            menu.Append(kAddHorizontalGuide, _("Add &Horizontal Guide"));
            menu.Append(kAddVerticalGuide, _("Add &Vertical Guide"));
            for (const bool horizontal : {true, false})
                bindEdit(menu, horizontal ? kAddHorizontalGuide : kAddVerticalGuide, point,
                         [this, guide = guideThrough(position, horizontal), horizontal] {
                             owner_->addGuide(guide.from, guide.to, guide.axis, horizontal);
                         });
            const auto &controls = owner_->controls();
            if (std::none_of(controls.begin(), controls.end(),
                             [](const auto &control) { return control.music_corner >= 0; })) {
                menu.Append(kAddRectangle, _("Add Perspective &Rectangle"));
                bindEdit(menu, kAddRectangle, point, [this] { owner_->addPerspectiveRectangle(); });
            }
            if (!on_fold)
                appendPageFoldItems(menu, point);
        }
        menu.AppendSeparator();
    }
    appendZoomItems(&menu, false);
    menu.AppendSeparator();
    menu.AppendCheckItem(kEditControls, _("Edit &Control Points"));
    menu.AppendCheckItem(kCustomCrop, _("Edit Cro&p"));
    menu.Append(kResetCrop, _("Rese&t Crop"));
}

void ImageCanvas::appendFoldItems(wxMenu &menu, const FoldHit &fold, wxPoint point) {
    const auto *folds = owner_->pageFolds();
    const bool boundary = folds->boundary == fold.fold;
    const bool manual =
        boundary && owner_->canvasProject().current().document->options.boundary.has_value();
    if (fold.point) {
        menu.Append(kRemoveFoldPoint, _("&Delete Point"));
        bindEdit(menu, kRemoveFoldPoint, point, [this, index = fold.fold, handle = *fold.point] {
            owner_->removePageFoldPoint(index, handle);
        });
    } else {
        menu.Append(kAddFoldPoint,
                    boundary ? _("A&dd Point to Page Boundary") : _("A&dd Point to Page Fold"));
        bindEdit(menu, kAddFoldPoint, point, [this, index = fold.fold, position = pageAt(point)] {
            owner_->addPageFoldPoint(index, position);
        });
    }
    menu.Append(kStraightenFold,
                boundary ? _("&Straighten Page Boundary") : _("&Straighten Page Fold"));
    bindEdit(menu, kStraightenFold, point,
             [this, index = fold.fold] { owner_->straightenPageFold(index); });
    if (manual || fold.fold < folds->own) {
        menu.Append(kRemoveFold, manual ? _("D&elete Page Boundary") : _("D&elete Page Fold"));
        bindEdit(menu, kRemoveFold, point,
                 [this, index = fold.fold] { owner_->removePageFold(index); });
    }
    if (folds->automatic)
        menu.Append(kResetFold, _("Reset Page Fo&ld"));
    menu.AppendSeparator();
}

void ImageCanvas::appendPageFoldItems(wxMenu &menu, wxPoint point) {
    const auto *folds = owner_->pageFolds();
    if (!folds || showsCropEditor())
        return;
    menu.AppendSeparator();
    menu.Append(kAddFold, _("Add Pa&ge Fold"));
    menu.Enable(kAddFold, folds->own < engine::kMaximumPageFolds);
    bindEdit(menu, kAddFold, point,
             [this, position = pageAt(point)] { owner_->addPageFold(position); });
    if (folds->automatic)
        menu.Append(kResetFold, _("Reset Page Fo&ld"));
    if (!owner_->canvasProject().current().document->options.boundary) {
        menu.Append(kSplitPages, _("Split into T&wo Pages"));
        menu.Bind(
            wxEVT_MENU,
            [this, point, position = pageAt(point)](wxCommandEvent &) {
                editBoundary({uprightLine(position.x), {}}, point,
                             [&] { owner_->splitPages(position); });
            },
            kSplitPages);
    }
}

void ImageCanvas::doubleClick(wxMouseEvent &event) {
    if (!image_.IsOk() || !editing_enabled_ || owner_->busy() || crop_editor_ ||
        hitTest(event.GetPosition()))
        return;
    const auto position = pageAt(event.GetPosition());
    beginEdit(std::nullopt, event.GetPosition(), [&] {
        if (const auto fold = foldAt(event.GetPosition())) {
            if (!fold->point)
                owner_->addPageFoldPoint(fold->fold, position);
        } else if (const auto guide = guideLineAt(event.GetPosition()))
            owner_->addGuidePoint(*guide, position);
        else
            owner_->addPoint(position);
    });
}

dewarper::gui::CropViewMap ImageCanvas::cropViewMap() const {
    return dewarper::gui::CropViewMap([this](cv::Point2d view) {
        return pageAt(windowPoint(wxPoint(wxRound(view.x), wxRound(view.y))));
    });
}

dewarper::gui::CropEditor::Modifiers cropModifiers(const wxMouseState &state) {
#ifdef __WXGTK__
    return {state.ShiftDown(), state.AltDown() || state.ControlDown()};
#else
    return {state.ShiftDown(), state.AltDown()};
#endif
}

void ImageCanvas::cropPress(wxMouseEvent &event) {
    press_ = event.GetPosition();
    const wxPoint at = documentPoint(event.GetPosition());
    crop_part_ = crop_editor_->partAt(cv::Point2d(at.x, at.y), cropViewMap(), dipPixels(this, 8),
                                      dipPixels(this, 16));
    crop_pressed_ = true;
    crop_dragging_ = false;
    CaptureMouse();
    applyCropPointer();
}

void ImageCanvas::cropDrag(wxMouseEvent &event) {
    if (!crop_pressed_ || !event.Dragging() || !event.LeftIsDown())
        return;
    if (!crop_dragging_) {
        const wxPoint moved = event.GetPosition() - press_;
        if (std::hypot(moved.x, moved.y) < dipPixels(this, 3))
            return;
        crop_dragging_ = true;
        crop_editor_->beginDrag(crop_part_, pageAt(press_));
        applyCropPointer();
    }
    crop_editor_->dragTo(pageAt(event.GetPosition()), cropViewMap(), cropModifiers(event));
    owner_->cropBoxChanged();
    Refresh();
}

void ImageCanvas::cropRelease(wxMouseEvent &event) {
    if (HasCapture())
        ReleaseMouse();
    crop_pressed_ = false;
    if (std::exchange(crop_dragging_, false)) {
        crop_editor_->dragTo(pageAt(event.GetPosition()), cropViewMap(), cropModifiers(event));
        crop_editor_->endDrag();
        owner_->cropBoxChanged();
        showCropSize();
    }
    showCropPointer(event.GetPosition());
    Refresh();
}

bool ImageCanvas::cropKey(wxKeyEvent &event) {
    const int key = event.GetKeyCode();
    if (crop_dragging_ && (key == WXK_SHIFT || key == WXK_ALT || key == WXK_CONTROL)) {
        const auto state = wxGetMouseState();
        crop_editor_->dragTo(pageAt(ScreenToClient(state.GetPosition())), cropViewMap(),
                             cropModifiers(state));
        owner_->cropBoxChanged();
        Refresh();
        return true;
    }
    if (event.HasAnyModifiers() && !(key >= WXK_LEFT && key <= WXK_DOWN))
        return false;
    if (key == WXK_SPACE) {
        if (!space_held_ && !crop_pressed_) {
            space_held_ = true;
            applyCropPointer();
        }
        return true;
    }
    if (key == WXK_RETURN || key == WXK_NUMPAD_ENTER) {
        owner_->finishCropEditing(true);
        return true;
    }
    if ((event.GetModifiers() & ~wxMOD_SHIFT) != 0 || crop_pressed_)
        return false;
    int across = 0, down = 0;
    switch (key) {
    case WXK_LEFT:
        across = -1;
        break;
    case WXK_RIGHT:
        across = 1;
        break;
    case WXK_UP:
        down = -1;
        break;
    case WXK_DOWN:
        down = 1;
        break;
    default:
        return false;
    }
    const auto map = cropViewMap();
    const auto &setup = crop_editor_->setup();
    const int pixels = event.ShiftDown() ? 10 : 1;
    cv::Point2d step;
    for (const auto &[view_axis, direction] : {std::pair{0, across}, std::pair{1, down}})
        if (direction) {
            const int axis = map.pageAxis(view_axis);
            (axis ? step.y : step.x) = (map.grows(view_axis) ? direction : -direction) * pixels /
                                       (axis ? setup.yppu : setup.ppu);
        }
    if (crop_editor_->nudge(step)) {
        owner_->cropBoxChanged();
        showCropSize();
    }
    return true;
}

void ImageCanvas::showCropPointer(wxPoint point) {
    if (!crop_editor_)
        return;
    if (!crop_pressed_) {
        const wxPoint at = documentPoint(point);
        crop_part_ = crop_editor_->partAt(cv::Point2d(at.x, at.y), cropViewMap(),
                                          dipPixels(this, 8), dipPixels(this, 16));
    }
    applyCropPointer();
}

#if defined(__WXGTK__) && defined(DEWARPER_GDK_CURSORS)
bool setNamedCursor(wxWindow *window, const char *name) {
    GdkWindow *target = window->GTKGetDrawingWindow();
    if (!target)
        return false;
    GdkCursor *cursor = gdk_cursor_new_from_name(gdk_window_get_display(target), name);
    if (!cursor)
        return false;
    gdk_window_set_cursor(target, cursor);
    g_object_unref(cursor);
    return true;
}
#endif

void ImageCanvas::applyCropPointer(wxSetCursorEvent *event) {
    using Part = dewarper::gui::CropEditor::Part;
    const auto use = [this, event](const wxCursor &cursor) {
        if (event)
            event->SetCursor(cursor);
        else {
            SetCursor(wxNullCursor);
            SetCursor(cursor);
        }
    };
    if (space_held_)
        return use(panCursor(false));
    const auto part = crop_editor_->dragged().value_or(crop_part_);
    if (part == Part::Outside)
        return use(wxCursor(wxCURSOR_CROSS));
    if (part == Part::Inside)
        return use(panCursor(crop_dragging_));
    const int position = dewarper::gui::cropFramePosition(part);
    const bool falling = position == (1 | 2) || position == (4 | 8);
#ifdef __WXOSX__
    if (dewarper::gui::setFrameResizeCursor(position,
                                            crop_editor_->directions(part, cropViewMap())))
        return;
#elif defined(__WXGTK__) && defined(DEWARPER_GDK_CURSORS)
    if ((position & 5) && (position & 10) &&
        setNamedCursor(this, falling ? "nwse-resize" : "nesw-resize"))
        return;
#endif
    use(wxCursor(position == 1 || position == 4   ? wxCURSOR_SIZENS
                 : position == 2 || position == 8 ? wxCURSOR_SIZEWE
                 : falling                        ? wxCURSOR_SIZENWSE
                                                  : wxCURSOR_SIZENESW));
}

void ImageCanvas::drawCropEditor(wxDC &dc) {
    drawCropOverlay(dc, crop_editor_ ? *crop_editor_ : *crop_left_, crop_editor_ != nullptr);
}

void ImageCanvas::drawCropOverlay(wxDC &dc, const CropEditor &editor, bool editing) {
    const auto graphics = std::unique_ptr<wxGraphicsContext>(dewarper::gui::graphicsContextFor(dc));
    if (!graphics)
        return;
    const wxPoint origin = imageOrigin();
    const dewarper::gui::CropEditor::Rect image{double(origin.x), double(origin.y),
                                                origin.x + image_.GetWidth() * zoom_,
                                                origin.y + image_.GetHeight() * zoom_};
    const wxRect visible = visibleRect();
    const wxPoint top_left = documentPoint(visible.GetTopLeft());
    const dewarper::gui::CropEditor::Rect shown{double(top_left.x), double(top_left.y),
                                                double(top_left.x + visible.width),
                                                double(top_left.y + visible.height)};
    dewarper::gui::drawCropEditor(
        *graphics, editor, cropViewMap(), image, shown, dipPixels(this, 1000) / 1000.,
        editing && (crop_dragging_ || crop_size_shown_) ? owner_->cropSizeText() : wxString(),
        editing);
}
} // namespace dewarper::gui
