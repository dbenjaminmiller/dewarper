#pragma once
#include "dewarper/project_batch.hpp"
#include "background_job.hpp"
#include "crop_editor.hpp"
#include "macos_window.hpp"
#include "preview_cache.hpp"
#include "page_folds_view.hpp"
#include "zoom.hpp"
#include "accessible_items.hpp"
#include "loading_indicator.hpp"
#include <wx/wx.h>
#include <wx/scrolwin.h>
#include <chrono>
#include <map>
#include <set>
#include <tuple>

namespace dewarper::gui {
namespace engine = dewarper;

class CanvasCommands {
  public:
    virtual ~CanvasCommands() = default;
    virtual const BatchProject &canvasProject() const = 0;
    virtual bool busy() const = 0;
    virtual bool loadingProject() const = 0;
    virtual const std::vector<ControlPoint> &controls() const = 0;
    virtual const PageFoldsView *pageFolds() const = 0;
    virtual std::optional<FoldShape> changingBoundary(const engine::Document &picture) const = 0;
    virtual bool liveControlPreviewsEnabled() const = 0;
    virtual void previewControlEdit(std::function<void(engine::Document &, std::size_t)>) = 0;
    virtual void cancelControlPreview() = 0;
    virtual void movePoint(std::uint64_t, cv::Point2d) = 0;
    virtual void movePoints(const std::vector<std::uint64_t> &, cv::Point2d) = 0;
    virtual void resetPoint(std::uint64_t) = 0;
    virtual bool musicCornerCorrected(int) const = 0;
    virtual bool guideResettable(int) const = 0;
    virtual void straightenGuide(int) = 0;
    virtual void resetGuide(int) = 0;
    virtual void addGuide(cv::Point2d, cv::Point2d, int, bool) = 0;
    virtual void addGuidePoint(int, cv::Point2d) = 0;
    virtual void moveGuide(int, cv::Point2d) = 0;
    virtual void bendMusicSide(int, cv::Point2d, cv::Point2d) = 0;
    virtual void removeGuide(int) = 0;
    virtual void removePoint(std::uint64_t) = 0;
    virtual void removePoints(const std::vector<std::uint64_t> &) = 0;
    virtual void addPerspectiveRectangle() = 0;
    virtual void removePerspectiveRectangle() = 0;
    virtual void addPageFold(cv::Point2d) = 0;
    virtual void addPageFoldPoint(std::size_t, cv::Point2d) = 0;
    virtual void movePageFoldPoint(std::size_t, std::size_t, cv::Point2d) = 0;
    virtual void removePageFoldPoint(std::size_t, std::size_t) = 0;
    virtual void straightenPageFold(std::size_t) = 0;
    virtual void movePageFold(std::size_t, cv::Point2d, cv::Point2d) = 0;
    virtual void tiltPageFold(std::size_t, cv::Point2d, cv::Point2d, cv::Point2d) = 0;
    virtual void removePageFold(std::size_t) = 0;
    virtual void splitPages(std::optional<cv::Point2d>) = 0;
    virtual void addPoint(cv::Point2d) = 0;
    virtual void applyChanges() = 0;
    virtual void finishCropEditing(bool, bool show_page = true) = 0;
    virtual void cropBoxChanged() = 0;
    virtual void canvasCropReplaced() = 0;
    virtual wxString cropSizeText() const = 0;
};
#ifdef __WXOSX__
using ImageCanvasBase = wxWindow;
#else
using ImageCanvasBase = wxScrolledCanvas;
#endif
class ImageCanvas final : public ImageCanvasBase {
  public:
    explicit ImageCanvas(CanvasCommands *owner, wxWindow *parent, BackgroundJobs &jobs,
                         const std::atomic<bool> &gpu_previews);
    ~ImageCanvas() override;
    wxWindow *view();
    void setPreview(const PreparedPreview &preview);
    void beginEditingTransition();
    void setLiveControlPreview(const PreparedPreview &preview);
    void clearLiveControlPreview();
    void setControlPointPreview(const PreparedPreview &preview, const CropEditor::Setup &crop);
    void setCropPreview(const PreparedPreview &preview, CropEditor *editor, bool take_focus = true);
    bool showsControlPointPreview() const { return control_crop_.has_value(); }
    void setLoading(bool loading);
    void showApplyChanges(bool shown);
    void setWaitingForCorrection(bool waiting);
    void setZoom(double zoom);
    void actualSize();
    void actualSize(wxPoint window_anchor);
    bool fitMode() const { return fit_mode_; }
    bool actualSizeMode() const { return actual_size_; }
    double fitZoom() const;
    double zoom() const {
        return dewarper::gui::zoomForWindowPixels(zoom_ * reduction_, display());
    }
    bool hasImage() const { return image_.IsOk(); }
    std::shared_ptr<const engine::Document> shownDocument() const {
        if (!source_)
            return nullptr;
        if (auto shows = source_->shows.lock())
            return shows;
        return source_->document;
    }
    void showsAlso(const std::shared_ptr<const engine::Document> &document) {
        if (source_)
            source_->shows = document;
    }
    bool hasActiveInteraction() const {
        return HasCapture() || dragged_ || side_drag_ || guide_drag_ || fold_drag_ || band_ ||
               nudging_ || pan_start_ || crop_pressed_ || crop_dragging_;
    }
    void onZoomChanged(std::function<void(double)> callback) {
        zoom_changed_ = std::move(callback);
        if (zoom_changed_)
            zoom_changed_(zoom());
    }
    void onImageChanged(std::function<void()> callback) { image_changed_ = std::move(callback); }
    void zoomAt(double zoom, wxPoint anchor);
    void fitToWindow();
    void smartZoom(wxPoint window_point);
    void showAnotherPage(bool keep);
    void keepView(std::optional<cv::Point2d> changed = std::nullopt);
    void setEditingEnabled(bool enabled);
    void setStaffPointsLocked(bool locked);
    bool staffPointsLocked() const { return staff_points_locked_; }
    void refreshAccessibility();
    void showCropEditor(dewarper::gui::CropEditor *editor, bool fit, bool take_focus = true);
    void hideCropEditor();
    bool showsCropEditor() const { return crop_editor_ != nullptr; }
    void leaveCropEditor();
    void showCropSize();
    bool hasSelectedPoint() const { return editing_enabled_ && selectedControl().has_value(); }
    std::optional<engine::ControlPoint> chosenPoint() const {
        return editing_enabled_ ? selectedControl() : std::nullopt;
    }
    std::vector<engine::ControlPoint> chosenPoints() const;
    std::vector<std::uint64_t> deletablePoints() const;
    void selectPoint(std::uint64_t id);
    void selectAllPoints();
    void releasePoint();
    bool canStraightenGuide(int guide) const;
    void selectGuideEndpoint(int guide);
    void selectFirstOf(const std::vector<std::uint64_t> &ids);
    std::optional<cv::Point2d> commandPosition() const;
    struct NewGuide {
        cv::Point2d from, to;
        int axis = 0;
    };
    NewGuide guideThrough(cv::Point2d position, bool horizontal) const;

  private:
    void setEditingPreview(const PreparedPreview &preview, const std::function<void()> &configure);
    void restoreEditingView();
    void cancelEditingView();
    void viewportScrolled();
    bool liveControlDrag() const;
    void queueLiveControlPreview(std::function<void(engine::Document &, std::size_t)> operation);
    void cancelLiveControlPreview();
    void liveControlPreviewFinished();
    void paint(wxPaintEvent &event);
    void drawContent(wxDC &dc);
    void drawFocusCue(wxDC &dc);
    void accountMemory();
    void drawImage(wxDC &dc, bool use_cache = true);
    void drawWaitingOverlay(wxDC &dc);
    void drawEmptyProjectHint(wxDC &dc);
    void updateLoadingIndicator();
    void placeApplyButton();
    wxRect2DDouble placement(const engine::Canvas &canvas, wxSize pixels) const;
    void viewChanged();
    void requestDetail();
    void detailRendered(wxThreadEvent &event);
    void dropDetailRequest(bool discard_pixels);
    void leftDown(wxMouseEvent &event);
    void mouseMove(wxMouseEvent &event);
    void leftUp(wxMouseEvent &event);
    bool abandonDrags();
    void selectPointsIn(wxRect rect, bool add);
    void selectPoints(const std::function<bool(const engine::ControlPoint &)> &which, bool add);
    bool releaseDrag(wxPoint from, wxPoint to);
    void contextMenu(wxContextMenuEvent &event);
    bool appendStraightenGuide(wxMenu &menu, int guide, wxPoint point);
    void appendDeleteGuide(wxMenu &menu, int guide, wxPoint point);
    void doubleClick(wxMouseEvent &event);
    wxPoint imageOrigin() const;
    wxSize imagePadding() const;
    cv::Point2d pageAt(wxPoint point) const;
    wxPoint pointOnCanvas(cv::Point2d page_point) const;
    bool locked(const engine::ControlPoint &control) const;
    std::optional<engine::ControlPoint> hitTest(wxPoint point) const;
    // side: 0 top, 1 right, 2 bottom, 3 left
    struct SideDrag {
        int side;
        cv::Point2d from, to;
    };
    std::optional<SideDrag> sideAt(wxPoint point) const;
    std::vector<engine::ControlPoint> sideLine(int side) const;
    std::optional<int> movableGuideAt(wxPoint point) const;
    std::optional<std::pair<engine::ControlPoint, engine::ControlPoint>>
    sideCorners(int side) const;
    std::optional<int> guideLineAt(wxPoint point, bool observed = false) const;
    std::optional<std::pair<engine::ControlPoint, engine::ControlPoint>> guideEnds(int guide) const;
    std::vector<cv::Point2d> shownFold(std::size_t fold) const;
    std::vector<cv::Point2d> shownLine(const std::vector<cv::Point2d> &line,
                                       const engine::PageModel &model) const;
    std::vector<cv::Point2d> uprightLine(double x) const;
    FoldShape foldShape(std::size_t fold) const;
    FoldShape changingBoundary() const;
    struct FoldHit {
        std::size_t fold;
        std::optional<cv::Point2d> pivot;
        cv::Point2d at;
        std::optional<std::size_t> point;
    };
    std::optional<FoldHit> foldAt(wxPoint point) const;
    struct ContextMenuTarget {
        wxPoint point;
        std::optional<engine::ControlPoint> control;
        std::optional<FoldHit> fold;
    };
    ContextMenuTarget contextMenuTarget(wxPoint screen_position);
    void populateContextMenu(wxMenu &menu, const ContextMenuTarget &target);
    bool showContextMenu(const ContextMenuTarget &target);
    std::optional<wxCursor> foldCursor(wxPoint point) const;
    void drawFold(wxDC &dc, const FoldShape &shape);
    void drawFolds(wxDC &dc);
    void appendFoldItems(wxMenu &menu, const FoldHit &fold, wxPoint point);
    void appendPageFoldItems(wxMenu &menu, wxPoint point);
    void updateExtent();
    void scrollToAnchor(cv::Point2d page_point, wxPoint anchor);
    wxPoint revealPagePoint(cv::Point2d position);
    void reanchorAfterLayout(std::function<void()> reanchor);
    dewarper::gui::DisplayScale display() const;
    wxSize extent() const;
    cv::Point2d centreFraction() const;
    void centreOn(cv::Point2d fraction);
    wxSize viewportSize() const;
    wxSize availableSize() const;
    void viewportResized();
    wxPoint scrollOrigin() const;
    void scrollTo(wxPoint origin);
    void setDocumentSize(wxSize size);
    wxPoint documentPoint(wxPoint window_point) const;
    wxPoint windowPoint(wxPoint document_point) const;
    wxPoint viewportPoint(wxPoint window_point) const;
    wxRect visibleRect() const;
    void editingKey(wxKeyEvent &event);
    std::vector<engine::ControlPoint> tabOrder() const;
    void selectNextPoint(bool forward);
    void nudge(int dx, int dy);
    void applyNudge();
    void applyMove(const engine::ControlPoint &control, cv::Point2d position);
    struct KeptView {
        bool handle = false;
        std::uint64_t first = 0, second = 0;
        cv::Point2d first_at, second_at, grabbed;
        cv::Point2d kept;
        std::optional<cv::Point2d> photographed;
        wxPoint anchor;
        std::string page;
        std::weak_ptr<engine::Document> before, after;
        bool shown = false;
    };
    std::optional<KeptView> kept_;
    std::optional<cv::Point2d> kept_room_;
    void beginEdit(std::optional<KeptView> handle, wxPoint at, const std::function<void()> &edit);
    std::optional<KeptView> edit_anchor_;
    void editBoundary(const FoldShape &dropped, wxPoint at, const std::function<void()> &edit);
    struct DroppedBoundary {
        FoldShape shape;
        std::weak_ptr<const engine::Document> document;
        std::string page;
    };
    std::optional<DroppedBoundary> dropped_boundary_;
    void bindEdit(wxMenu &menu, int id, wxPoint at, std::function<void()> edit);
    std::optional<cv::Point2d> keptPlace();
    std::optional<engine::ControlPoint> selectedControl() const;
    void scrollKey(wxKeyEvent &event);
    dewarper::gui::CropViewMap cropViewMap() const;
    void cropPress(wxMouseEvent &event);
    void cropDrag(wxMouseEvent &event);
    void cropRelease(wxMouseEvent &event);
    bool cropKey(wxKeyEvent &event);
    void showCropPointer(wxPoint point);
    void applyCropPointer(wxSetCursorEvent *event = nullptr);
    void drawCropEditor(wxDC &dc);
    void drawCropOverlay(wxDC &dc, const CropEditor &editor, bool editing);
#ifdef __WXOSX__
    std::unique_ptr<dewarper::gui::NativeDocumentScroller> scroller_;
#else
    double wheel_rotation_[2] = {0., 0.};
    void ScrollWindow(int dx, int dy, const wxRect *rect = nullptr) override;
#endif

    struct AccessibleHandle {
        enum class Kind { Control, Fold, Crop } kind = Kind::Control;
        wxString identity, name;
        cv::Point2d position;
        std::uint64_t id = 0;
        std::size_t fold = 0, point = 0;
        CropEditor::Part part = CropEditor::Part::Outside;
        bool locked = false;
    };
    std::size_t accessibleHandleCount() const;
    std::optional<AccessibleHandle> accessibleHandle(std::size_t index) const;
    std::optional<ContextMenuTarget> accessibleContextMenuTarget(std::size_t index);
    void initializeAccessibility();
    struct AccessibleStructure {
        std::string page;
        int mode = 0;
        std::vector<std::tuple<std::uint64_t, int, int, int>> controls;
        std::vector<std::vector<std::size_t>> folds;
        bool operator==(const AccessibleStructure &other) const {
            return std::tie(page, mode, controls, folds) ==
                   std::tie(other.page, other.mode, other.controls, other.folds);
        }
    } accessible_structure_;
    std::uint64_t accessible_generation_ = 0;
    std::shared_ptr<AccessibleItems> accessible_items_ = std::make_shared<AccessibleItems>();

    CanvasCommands *owner_;
    BackgroundJobs &jobs_;
    const std::atomic<bool> &gpu_previews_;
    wxImage image_;
    std::shared_ptr<detail::CacheResidency> residency_ =
        detail::CacheResidency::track([] { return false; });
    wxBitmap bitmap_;
    wxBitmap zoomed_;
    double zoomed_zoom_ = 0., zoomed_scale_ = 0.;
    bool view_changing_ = false;
    bool loading_ = false;
    bool waiting_for_correction_ = false;
    LoadingIndicator *loading_indicator_ = nullptr;
    wxPanel *apply_bar_ = nullptr;
    wxButton *apply_button_ = nullptr;
    engine::Canvas canvas_;
    double zoom_ = 1.;      // logical pixels per preview pixel
    double reduction_ = 1.; // preview pixels per output pixel
    cv::Size output_size_;
    std::size_t zoom_revision_ = 0;
    struct NextView {
        bool fit = true;
        double zoom = 1.;
        cv::Point2d centre;
        bool actual = false;
    };
    std::optional<NextView> next_view_;
    std::optional<PreviewSource> source_;
    std::size_t source_metadata_bytes_ = 0;
    std::uint64_t preview_generation_ = 0;
    struct Detail {
        wxBitmap bitmap;
        engine::Canvas canvas;
        cv::Rect region;
        double density = 1.;
    };
    struct RenderedDetail {
        std::uint64_t generation = 0;
        engine::Canvas canvas;
        cv::Mat rgb;
        cv::Rect region;
        double density = 1.;
    };
    struct LivePreview {
        wxBitmap bitmap;
        engine::Canvas canvas;
    };
    std::optional<LivePreview> live_preview_;
    bool live_preview_requested_ = false, live_preview_running_ = false;
    std::function<void(engine::Document &, std::size_t)> live_preview_operation_;
    wxTimer live_preview_timer_{this};
    std::optional<Detail> detail_;
    std::optional<std::pair<cv::Rect, double>> detail_requested_;
    wxTimer detail_timer_{this};
    std::shared_ptr<dewarper::gui::WorkerChannel> detail_channel_;
    std::shared_ptr<dewarper::gui::BackgroundJobs::LatestJob> detail_job_ =
        std::make_shared<dewarper::gui::BackgroundJobs::LatestJob>();
#if !defined(__WXOSX__) && wxCHECK_VERSION(3, 1, 0)
    double gesture_start_zoom_ = 1.;
#endif
#ifdef __WXOSX__
    std::unique_ptr<dewarper::gui::SmartZoomMonitor> smart_zoom_;
#endif
    std::function<void(double)> zoom_changed_;
    std::function<void()> image_changed_;
    bool fit_mode_ = true;
    struct EditingView {
        cv::Point2d centre;
        wxPoint anchor, scroll;
        wxSize window_size, viewport_size;
        std::chrono::steady_clock::time_point settle_at;
    };
    std::optional<EditingView> editing_view_;
    wxTimer editing_view_timer_{this};
    bool restoring_editing_view_ = false;
    wxSize available_size_ = wxDefaultSize;
    bool actual_size_ = false;
    bool editing_enabled_ = false;
    bool staff_points_locked_ = true;
    std::optional<engine::ControlPoint> dragged_;
    std::optional<SideDrag> side_drag_;
    struct GuideDrag {
        int guide;
        cv::Point2d from, to;
    };
    std::optional<GuideDrag> guide_drag_;
    struct FoldDrag {
        std::size_t fold;
        std::optional<cv::Point2d> pivot;
        cv::Point2d from, to;
        std::optional<std::size_t> point;
    };
    std::optional<FoldDrag> fold_drag_;
    std::optional<std::uint64_t> selected_;
    std::set<std::uint64_t> also_selected_;
    std::string selected_page_;
    std::string currentPage() const;
    std::string photographedPage() const;
    bool chosen(std::uint64_t id) const;
    void choosePoint(std::uint64_t id);
    void chooseAlso(std::uint64_t id);
    void unchoosePoint(std::uint64_t id);
    void clearChosen();
    void refocusChosen();
    void forgetUnavailablePoints();
    struct GroupDrag {
        std::set<std::uint64_t> ids;
        cv::Point2d from;
        bool straight = false;
    };
    std::optional<GroupDrag> group_;
    std::optional<GroupDrag> groupOf(const engine::ControlPoint &grabbed) const;
    cv::Point2d groupOffset() const { return dragged_->position - group_->from; }
    void applyGroupMove(const GroupDrag &group, std::uint64_t grabbed, cv::Point2d position);
    struct Band {
        wxPoint from, to;
        bool add = false;
    };
    std::optional<Band> band_;
    wxPoint press_;
    bool nudging_ = false;
    wxTimer nudge_timer_{this};
    std::optional<wxPoint> pan_start_;
    wxPoint pan_scroll_origin_;
    bool pointer_inside_ = false;
    dewarper::gui::CropEditor *crop_editor_ = nullptr;
    std::optional<CropEditor> control_crop_;
    std::optional<dewarper::gui::CropEditor> crop_left_;
    dewarper::gui::CropEditor::Part crop_part_ = dewarper::gui::CropEditor::Part::Outside;
    bool crop_pressed_ = false, crop_dragging_ = false, space_held_ = false;
    bool crop_size_shown_ = false;
    wxTimer crop_size_timer_{this};
    std::weak_ptr<engine::Document> guides_document_;
    const engine::ControlPoint *guides_controls_ = nullptr;
    std::size_t guides_page_ = 0;
    std::map<int, std::vector<const engine::ControlPoint *>> guides_;
    std::set<std::uint64_t> guide_handles_;
};
} // namespace dewarper::gui
