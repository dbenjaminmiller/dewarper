#pragma once

#include "adaptive_layout.hpp"
#include "app_namespace.hpp"
#include "app_previews.hpp"
#include "app_project.hpp"
#include "application.hpp"
#include "background_job.hpp"
#include "crop_editor.hpp"
#include "editor_history.hpp"
#include "frame_previews.hpp"
#include "image_canvas.hpp"
#include "image_sidebar.hpp"
#include "macos_window.hpp"
#include "page_folds_view.hpp"
#include "pane_navigation.hpp"
#include "preview_context.hpp"
#include "preview_publication.hpp"
#include "preview_retention.hpp"
#include "project_document.hpp"
#include "project_tasks.hpp"
#include "project_writer.hpp"
#include "recovery_write.hpp"
#include "scrolling_page.hpp"
#include "settings_copy_targets.hpp"
#include "settings_editor.hpp"
#include "task_queue.hpp"
#include "task_window.hpp"
#include "../cache_memory.hpp"
#include "dewarper/export_policy.hpp"
#include "dewarper/pipeline.hpp"
#include "dewarper/project_batch.hpp"

#include <wx/wx.h>
#include <wx/bookctrl.h>
#include <wx/clrpicker.h>
#include <wx/dataview.h>
#include <wx/treectrl.h>
#include <wx/dnd.h>
#include <wx/docview.h>
#include <wx/filepicker.h>
#include <wx/radiobut.h>
#include <wx/weakref.h>

#include <opencv2/core.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace dewarper::app {
struct WarnedImage {
    SourceKey source;
    std::optional<std::size_t> page;
    friend bool operator==(const WarnedImage &first, const WarnedImage &second) {
        return first.source == second.source && first.page == second.page;
    }
    friend bool operator!=(const WarnedImage &first, const WarnedImage &second) {
        return !(first == second);
    }
};

struct ShownWarning {
    wxString subject, text;
    std::string english;
    std::optional<WarnedImage> image;
    wxString line() const {
        return subject.empty() || text.Contains(subject)
                   ? text
                   : wxString::Format(_("%s: %s"), subject, text);
    }
    friend bool operator==(const ShownWarning &first, const ShownWarning &second) {
        return first.subject == second.subject && first.text == second.text &&
               first.image == second.image;
    }
};

struct ReportedWarning {
    engine::Message message;
    std::optional<WarnedImage> image;
    friend bool operator==(const ReportedWarning &first, const ReportedWarning &second) {
        return first.message == second.message && first.image == second.image;
    }
};

struct JobCallbacks : engine::PipelineCallbacks {
    std::function<void(const ReportedWarning &)> image_warning;
    engine::PipelineCallbacks about(const SourceKey &image,
                                    std::optional<std::size_t> page = std::nullopt) const {
        engine::PipelineCallbacks callbacks = *this;
        if (image_warning)
            callbacks.warning =
                [report = image_warning, concerned = WarnedImage{image, page},
                 name = image.first.filename().u8string()](const engine::Message &warning) {
                    report({warning.about(name), concerned});
                };
        return callbacks;
    }
};

struct WorkerResult {
    enum class Outcome { Done, Cancelled, Failed } outcome = Outcome::Done;
    struct Revision {
        std::size_t settings, exporting, crop;
    } started{};
    EditorState state;
    PreparedPreview preview;
    std::optional<PreviewKey> selected_pending_page;
    std::map<PreviewKey, PreparedPreview> sidebar_previews;
    std::set<PreviewKey> invalidated_previews;
    bool replace_state = false;
    engine::Message message;
    engine::Message error;
    bool newer_project = false;
    bool resume_imports = false;
    std::vector<ReportedWarning> warnings;
    std::optional<std::vector<fs::path>> exported_files;
    std::optional<std::set<fs::path>> missing_sources;
    std::set<fs::path> unchecked_sources;
    std::optional<std::vector<engine::SourceRelocation>> relocations;
    std::vector<std::uint64_t> added_points;
};

using dewarper::gui::PageFoldsView;

struct PageEdited {
    std::shared_ptr<engine::Document> document;
    std::optional<engine::ProjectImage> divided;
    std::vector<std::uint64_t> added_points;
    engine::Message error;
    bool cancelled = false;
};

struct EditingPreviewResult {
    PreviewKey key;
    std::shared_ptr<engine::Document> document;
    engine::RenderOptions options;
    PreparedPreview preview;
    dewarper::gui::CropEditor::Setup crop_setup;
    dewarper::gui::CropBounds automatic_crop{};
    engine::Canvas uncropped;
    engine::Message error;
    bool apparently_changed = false;
    bool interactive = false;
};

template <class Payload>
void postPayload(const std::shared_ptr<dewarper::gui::WorkerChannel> &channel, int id,
                 Payload payload) {
    auto event = std::make_unique<wxThreadEvent>(wxEVT_THREAD, id);
    event->SetPayload(payload);
    channel->post(std::move(event));
}

struct ImportUpdate {
    enum class Kind { Inspected, Thumbnail, Corrected } kind;
    std::uint64_t task = 0;
    std::vector<std::size_t> frames{0};
    std::shared_ptr<const engine::SourceInspection> inspection;
    engine::Message error;
    SourceKey source;
    engine::ProjectImage image;
    std::optional<SettingsDraft> applied_settings;
    std::vector<PreparedPreview> previews;
    bool layer_crops = false;
    bool synthesize_paper = true;
    std::vector<ReportedWarning> warnings;
    std::optional<engine::Message> source_unavailable;
};
inline void postImportUpdate(const std::shared_ptr<dewarper::gui::WorkerChannel> &channel,
                             std::shared_ptr<ImportUpdate> update) {
    postPayload(channel, kWorkerThumbnail, std::move(update));
}

struct UiCall {
    std::shared_ptr<dewarper::gui::WorkerChannel> channel;
    std::function<void()> call;
};
inline void postUiCall(const std::shared_ptr<dewarper::gui::WorkerChannel> &channel,
                       std::function<void()> call) {
    postPayload(channel, kUiCall, std::make_shared<UiCall>(UiCall{channel, std::move(call)}));
}

using TaskEnd = dewarper::gui::TaskCompletion;
struct TaskPreview {
    std::uint64_t task = 0;
    PreviewKey key;
    PreparedPreview preview;
    std::weak_ptr<engine::Document> document;
    engine::RenderOptions options;
    bool prepared = false;
    CacheImageFormat format = CacheImageFormat::Jpeg80;
    PreparedPreview display;
    bool source_refreshed = false;
};
struct PreparedPagePreviews {
    std::weak_ptr<engine::Document> document;
    engine::RenderOptions options;
};
using dewarper::gui::ExportBatch;
using dewarper::gui::kWholeImage;
using dewarper::gui::PendingCorrection;
using dewarper::gui::SettingsCopy;
namespace copy_setting = dewarper::gui::copy_setting;

using dewarper::gui::ImageCanvas;

class EditorFrame final : public wxDocChildFrame, public dewarper::gui::CanvasCommands {
  public:
#ifdef __WXOSX__
    void SetRepresentedFilename(const wxString &filename) override;
#endif
    EditorFrame(DewarperDocument *document, wxView *view, wxFrame *parent);
    ~EditorFrame() override;
    void SetTitle(const wxString &title) override;
    bool busy() const override { return busy_ || pageChanging(); }
    bool jobRunning() const { return busy_; }
    bool pageChanging() const;
    void settleEdits();
    bool loadingProject() const override { return loading_project_; }
    void save(const fs::path &path, std::function<void(bool)> done = {});
    bool saving() const { return !save_captures_.empty(); }
    void closeWhenSaved() { close_when_saved_ = true; }
    bool exportActive() const;
    struct ExportProgress {
        std::size_t done = 0, total = 0;
        bool waiting = false;
        bool operator==(const ExportProgress &other) const {
            return done == other.done && total == other.total && waiting == other.waiting;
        }
    };
    std::optional<ExportProgress> exportProgress() const;
    DewarperDocument *document() const { return document_; }
    const engine::BatchProject &canvasProject() const override { return document_->state; }
    const std::vector<engine::ControlPoint> &controls() const override;
    void open(const fs::path &path, bool unlisted_project = false);
    void movePoint(std::uint64_t id, cv::Point2d position) override;
    void movePoints(const std::vector<std::uint64_t> &ids, cv::Point2d offset) override;
    bool liveControlPreviewsEnabled() const override { return live_control_previews_preference; }
    void
    previewControlEdit(std::function<void(engine::Document &, std::size_t)> operation) override;
    void cancelControlPreview() override;
    void resetPoint(std::uint64_t id) override;
    bool musicCornerCorrected(int corner) const override;
    void straightenGuide(int id) override;
    void resetGuide(int id) override;
    bool guideResettable(int id) const override;
    void addGuide(cv::Point2d from, cv::Point2d to, int axis, bool horizontal) override;
    void addGuidePoint(int id, cv::Point2d position) override;
    void moveGuide(int id, cv::Point2d offset) override;
    void bendMusicSide(int side, cv::Point2d from, cv::Point2d to) override;
    void removeGuide(int id) override;
    void removePoint(std::uint64_t id) override;
    void removePoints(const std::vector<std::uint64_t> &ids) override;
    void resetControlPoints();
    void clearControlPoints();
    void addPerspectiveRectangle() override;
    void removePerspectiveRectangle() override;
    void resetPerspectiveRectangle();
    const PageFoldsView *pageFolds() const override;
    std::optional<dewarper::gui::FoldShape>
    changingBoundary(const engine::Document &picture) const override;
    bool pageFoldsEditable() const;
    bool onPageBoundary(std::size_t fold) const;
    void addPageFold(cv::Point2d position) override;
    void addPageFoldPoint(std::size_t fold, cv::Point2d position) override;
    void movePageFoldPoint(std::size_t fold, std::size_t point, cv::Point2d position) override;
    void removePageFoldPoint(std::size_t fold, std::size_t point) override;
    void straightenPageFold(std::size_t fold) override;
    void movePageFold(std::size_t fold, cv::Point2d from, cv::Point2d to) override;
    void tiltPageFold(std::size_t fold, cv::Point2d pivot, cv::Point2d from,
                      cv::Point2d to) override;
    void removePageFold(std::size_t fold) override;
    void splitPages(std::optional<cv::Point2d> position = std::nullopt) override;
    void removePageFolds();
    void resetPageFolds();
    void addPoint(cv::Point2d position) override;
    void applyChanges() override;
    void showError(const engine::Message &message);
    void showSaveFailed(engine::WriteError::Reason reason, const engine::Message &message);
    void openDialog();
    int showSheet(wxDialog &dialog);
    void applyCustomCrop(std::array<double, 4> bounds);
    std::optional<std::array<int, 4>> customCropPixels(const std::array<double, 4> &bounds) const;
    std::optional<std::array<double, 4>> customCropBounds(const std::array<int, 4> &pixels) const;
    void updateCustomCropFields();
    std::array<NumberField *, 4> numberFields() const;
    std::optional<dewarper::gui::SettingsPage> numberEditPage() const;
    void rememberNumberEdit(NumberField *field);
    void forgetNumberEdit(NumberField *field);
    void restoreNumberEdits();
    void applyCustomCropFields();
    void applyTypedFields();
    void clearCustomCrop();
    void beginCropEditing(bool custom = false);
    void resumeCropEditing(bool custom = false);
    void resumeControlPreview();
    dewarper::gui::PreviewDisposition
    previewDisposition(const PreviewKey &key, dewarper::gui::PreviewPurpose purpose,
                       const std::shared_ptr<engine::Document> &document = {},
                       const engine::RenderOptions &options = {}) const;
    bool editingPreviewMatches(const EditingPreviewResult &result) const;
    void prepareEditingPreview();
    void editingPreviewFinished(wxThreadEvent &event);
    bool showEditingPreview();
    void discardEditingPreview();
    void finishCropEditing(bool apply, bool show_page = true) override;
    bool editingCrop() const { return crop_mode_active_; }
    bool applyCropEditing();
    std::pair<engine::ProjectImage *, std::size_t> editedCropPage();
    void cropBoxChanged() override;
    wxString cropSizeText() const override;
    void cropEditingInterrupted();
    void canvasCropReplaced() override {
        CallAfter([this] { cropEditingInterrupted(); });
    }
    void addImages(const wxArrayString &paths);
    bool dropFiles(const wxArrayString &paths);
    void syncProjectLocations();
    void documentModified(bool modified);
    bool revertToSaved();
    void beginClosing();
    void disconnectWorker();
    void updateDiagnosticsVisibility();
    void renderPagesAgain();
    void followPreviewCachePreference();
    void followDisplayNames() {
        refreshSidebarSoon();
        refreshTaskViews();
    }
    void checkMissingSources();
    void refreshPreviewCacheFormat(bool force = false);
    void prunePreviewCache();
    void SetStatusText(const wxString &text) {
        if (GetStatusBar())
            wxDocChildFrame::SetStatusText(text, 0);
    }

  private:
    using Job = std::function<WorkerResult(const JobCallbacks &)>;
    void run(Job job, bool mark_modified = true,
             std::shared_ptr<dewarper::gui::WorkerChannel> channel = {});
    void finished(wxThreadEvent &event);
    void jobFailed(const WorkerResult &result, bool was_loading_project, bool was_unlisted_project,
                   bool was_reverting);
    bool replayEditsSince(const WorkerResult &result, EditorState previous);
    void publishJobPreview(const WorkerResult &result, bool loaded);
    void revertToSavedNow();
    void correctWithSettings(const engine::ProjectImage &image,
                             const engine::AnalysisOptions &analysis,
                             const copy_setting::Fields &fields, bool delete_boundary = false);
    void applyImportSettings(const wxString &action, const SettingsDraft &requested,
                             const std::optional<fs::path> &diagnostics_directory = std::nullopt);
    void reconcileCorrections();
    bool correctionPending(const SourceKey &image) const;
    bool correctionPending(const SourceKey &image, std::size_t page) const;
    void dropCorrection(std::uint64_t id);
    bool canCancelPageCorrections() const;
    void cancelPageCorrections();
    void setCropMode(int mode, const wxString &action = {});
    void chooseCropMode(int mode);
    void resetCrop();
    bool canResetCrop();
    void resetCropBox();
    void commitCrop(const std::string &key, const CropSettings &crop);
    void requeueEditedPage(const engine::ProjectImage &image, std::size_t page);
    void markCropReviewed(const std::string &key);
    void recordCropReview(const std::string &key);
    void dismissCropWarning();
    void updateCropReviewBar();
    int appliedCropMode() const;
    bool canEditCrop();
    void editPendingCustomCrop();
    std::string shownCropBackground() const;
    void showCropBackground(const std::string &background);
    void refreshCropPreview(std::optional<SourceKey> source = std::nullopt,
                            const std::optional<std::set<std::size_t>> &pages = std::nullopt);
    void cropPreviewFinished(wxThreadEvent &event);
    void renderDisplayedPage();
    void displayedPageRendered(wxThreadEvent &event);
    void stopDisplayedPageRender();
    void exportImage();
    void selectPageMode();
    void selectImage();
    void showDisplayedRow();
    enum class PageStep { First, Previous, Next, Last };
    void showPage(PageStep step);
    bool pageKey(wxKeyEvent &event);
    bool fieldPageKey(wxKeyEvent &event);
    bool paneKey(wxKeyEvent &event);
    dewarper::gui::PaneNavigation pane_navigation_;
    void restorePageFieldFocus();
    void addImagesDialog();
    void removeImage();
    void removeSources(const std::vector<SourceKey> &sources);
    void correctChangedImageAgain(const SourceKey &key);
    std::vector<PreviewKey> selectedSidebarPages() const;
    std::vector<PreviewKey> commandPages() const;
    bool canRotatePages(const std::vector<PreviewKey> &pages);
    void rotatePages(const std::vector<PreviewKey> &pages, int turns);
    bool canCorrectAgain(const std::vector<PreviewKey> &pages) const;
    void correctAgain(const std::vector<PreviewKey> &pages);
    bool canResetControlPoints(const std::vector<PreviewKey> &pages);
    void resetControlPointsOf(const std::vector<PreviewKey> &pages);
    bool canExportPages(const std::vector<PreviewKey> &pages) const;
    void exportPages(const std::vector<PreviewKey> &pages);
    void queuePageOperations(SettingsCopy::Operation operation,
                             const std::vector<PreviewKey> &pages, const wxString &action);
    bool shownPageAllows(bool crop) const;
    bool editablePage() const;
    bool croppablePage() const;
    bool modePageEditable() const;
    bool canEditCorrections() const { return editablePage() && !editingCrop() && !pageChanging(); }
    void showControlPoints();
    std::optional<bool> displayedPageEnabled() const;
    void setPagesEnabled(const std::vector<PreviewKey> &pages, bool enabled);
    void togglePageEnabled(const SourceKey &source, std::size_t page);
    void imageContextMenu(wxContextMenuEvent &event);
    bool canCopySettings() const;
    struct SettingsCopySource {
        std::shared_ptr<SettingsCopy> copy;
        std::optional<SourceKey> waiting;
    };
    SettingsCopySource settingsCopySource();
    void applySettingsToImages();
    struct SettingsCopyRequest {
        std::shared_ptr<SettingsCopy> copy;
        std::vector<dewarper::gui::SettingsCopyTarget> chosen;
        std::optional<SourceKey> waiting_source;
    };
    void chooseSettingsCopyTargets(std::shared_ptr<SettingsCopy> copy,
                                   const std::optional<SourceKey> &waiting_source, bool all,
                                   const copy_setting::Fields &copied);
    void copySettings(SettingsCopyRequest request);
    void copyDeferredSettings();
    std::vector<SettingsCopyRequest> deferred_copies_;
    void exportAllImages();
    void exportImages(bool all_images, const std::set<SourceKey> &selection = {});
    bool exportLeavesOutWarnedImages(bool all_images, const std::set<SourceKey> &selection);
    void planExportBatch(const std::shared_ptr<ExportBatch> &batch);
    void exportPlanned(const std::shared_ptr<ExportBatch> &batch, bool queued_none,
                       const std::vector<ReportedWarning> &warnings,
                       std::optional<engine::WriteError::Reason> failure,
                       const engine::Message &error);
    void releaseExportNames();
    void releaseExportBatches();
    void changeExportDestination(ExportDestination destination);
    void stepHistory(bool redo);
    void bindHistoryItem(int id, bool redo);
    void historyRestored(const EditorState &previous);
    void edit(const wxString &action,
              const std::function<void(engine::Document &, std::size_t)> &operation,
              bool choose_added = false);
    struct PageEdit {
        std::size_t page = 0;
        std::shared_ptr<engine::Document> before;
        wxString action;
        bool choose_added = false;
        std::shared_ptr<dewarper::gui::WorkerChannel> channel;
        std::shared_future<std::shared_ptr<PageEdited>> result;
    };
    std::map<SourceKey, PageEdit> page_edits_;
    void pageEdited(wxThreadEvent &event);
    void applyPageEdit(const SourceKey &image, const std::shared_ptr<PageEdited> &result);
    std::optional<PreviewKey> following_picture_;
    bool pictureFollows() const;
    void showNoStalePicture(const PreviewKey &key);
    bool shown_changing_ = false;
    void makeMenus();
    wxMenu *makeCorrectionsMenu();
    void makeSettings(wxWindow *parent);
    void updateSettings();
    void checkRemainingSources();
    void refreshSidebar();
    void refreshSidebarPage(const PreviewKey &key);
    void refreshSidebarRows(const fs::path &source);
    void refreshSidebarSelection();
    wxString correctedSidebarCaption(const engine::ProjectImage &image, std::size_t page) const;
    void refreshSidebarSoon();
    wxString pendingSidebarCaption(const PendingImage &image) const;
    void refreshSidebarStatus(const SourceKey &key);
    engine::ImportSettings importSettings(const PendingImage &image);
    PendingImage *pendingImage(const SourceKey &key) const;
    void queueImports();
    using VisibleRows = std::pair<std::size_t, std::size_t>;
    void queueImport(const PendingImage &image, std::optional<VisibleRows> visible = {});
    int thumbnailPriority(const PreviewKey &key, std::optional<VisibleRows> visible = {}) const;
    int taskPriority(dewarper::gui::TaskKind kind, const PreviewKey &key,
                     std::optional<VisibleRows> visible = {}) const;
    void prioritizeDisplayedPage();
    void prioritizeVisibleRows();
    void queuePreviews();
    void queuePreview(const engine::ProjectImage &image, std::size_t page,
                      std::optional<VisibleRows> visible = {});
    bool previewsPrepared(const engine::ProjectImage &image, std::size_t page) const;
    bool canRequeueCorrections() const;
    void requeueCorrections();
    void correctAndPreview();
    bool sourceIsMissing(const fs::path &source) const { return missing_sources_.count(source); }
    void markSourceUnavailable(const SourceKey &image, const engine::Message &warning);
    void askToLocateSources();
    void locateSources();
    void locateSourcesAmong(const std::vector<fs::path> &chosen);
    void pumpTasks();
    void pumpTasksSoon();
    void startTask(std::uint64_t id);
    void taskEnded(wxThreadEvent &event);
    void taskPreviewFinished(wxThreadEvent &event);
    void publishQualityPreview();
    void settingsCopied(wxThreadEvent &event);
    void settingsCopyTaskEnded(const dewarper::gui::TaskBatch &batch);
    std::set<std::uint64_t> stale_settings_tasks_;
    void cancelTask(std::uint64_t id);
    void resumeTask(std::uint64_t id);
    bool retryChangedSource(std::uint64_t id);
    void retryChangedSources();
    void setTasksPaused(bool paused);
    void applyInspection(const ImportUpdate &update);
    void mergeCorrectedImport(const ImportUpdate &update);
    std::function<void()> exportTaskWork(const dewarper::gui::Task &task,
                                         std::shared_ptr<dewarper::gui::WorkerChannel> channel);
    void exportTaskEnded(const dewarper::gui::TaskBatch &batch, bool final_end,
                         TaskEnd::Outcome outcome, const SourceKey &image,
                         const engine::Message &error = {});
    void notifyExportEnded(const ExportBatch &batch);
    void refreshTaskViews();
    void updateTaskViews();
    void updateCorrectPanel();
    void showTasks();
    void retitleTasks();
    void showTaskImage(std::uint64_t id);
    void applyDeferredImports();
    void updateProgress();
    void showExportProgress();
    void updateShutdownBlockReason();
    void importUpdated(wxThreadEvent &event);
    void refreshEditor();
    void updateEnabledState();
    void reconcileEditorWork();
    void updateExportSelection();
    wxBoxSizer *makeZoomControls(wxWindow *parent);
    void stepZoom(bool in);
    void chooseZoom(std::size_t choice);
    void showZoomMenu();
    void updateZoomControls();
    void toggleControlEditing();
    void toggleStaffPointsLock();
    void importSettingChanged(int control_id);
    void enterAnalysisSize();
    void applyExportSizing(bool remember = true);
    void applyCropMargin();
    void rotateExport(int turns);
    void recordExportGeometry(const engine::ProjectImage &image);
    void refreshPendingPreview();
    void updatePendingPreviewLoading();
    void storePreview(const PreviewKey &key, PreparedPreview preview);
    void forgetPreviews(const PreviewKey &key);
    void forgetPreviewsOf(const std::set<SourceKey> &sources);
    std::set<std::size_t> keepUnchangedPictures(const engine::ProjectImage &before,
                                                const engine::ProjectImage &after);
    void trimPreviewMemory();
    void reconcilePreviewMemory();
    void restoreTabDefaults(int tab);
    void recordWarning(const engine::Message &message,
                       const std::optional<WarnedImage> &image = std::nullopt);
    void recordWarning(const wxString &text, const wxString &subject = wxString(),
                       const std::string &english = {},
                       const std::optional<WarnedImage> &image = std::nullopt);
    void recordWarning(const std::string &) = delete;
    void recordWarnings(const std::vector<ReportedWarning> &warnings);
    void recordWarnings(const std::vector<engine::Message> &messages);
    void forgetReviewedCropWarnings(const engine::ProjectImage &image, std::size_t page);
    std::function<bool(const ShownWarning &)> warningShown() const;
    void clearWarnings();
    void forgetWarnings(const std::function<bool(const ShownWarning &)> &which);
    void forgetWarningsOf(const std::set<SourceKey> &images);
    void relocateWarnings(const std::vector<engine::SourceRelocation> &relocations);
    void showSourceChange(const SourceKey &key, const engine::Message &error);
    void sourceReadUnchanged(const SourceKey &key);
    void showExportStopped(engine::WriteError::Reason reason, const engine::Message &message);
    void showWriteAlert(const wxString &what, const wxString &cause, bool newer_project = false);
    void showWaitingAlerts();
    struct WaitingAlert {
        wxString what, cause;
        bool newer_project = false;
    };
    std::deque<WaitingAlert> waiting_alerts_;
    wxTimer alert_timer_{this};
    void showWarnings();
    void refreshWarnings();
    void makeStatusArea();
    void layoutStatusArea();
    void layoutCanvasHints();
    std::unique_ptr<wxMenu> canvasCorrectionsMenu();
    bool automaticControlPoints();
    void refreshPageFolds();
    void pageFoldsFound(wxThreadEvent &event);
    void addPageFoldInView();
    void cancelWork();
    void revealExports();
    void rememberState(const wxString &action);
    void clearHistory();
    PendingImage *selectedPendingImage() const;
    bool stateSettled() const { return !loading_project_; }
    bool exportEditable() const {
        return stateSettled() &&
               (selectedPendingImage() ? !busy_ : !document_->state.images.empty());
    }
    bool canChangeImportSettings();
    bool changesImportSettings(const SettingsDraft &requested) const;
    bool canChangeCropSettings();
    bool canRestoreTabDefaults(int tab);
    bool tabShowsDefaults(int tab);
    bool canExportCurrent();
    bool canExportAll();
    wxString restoreInvalidField(NumberField *control);
    void showProblem(const wxString &problem) {
        wxBell();
        SetStatusText(problem);
    }
    void updateSettingsControls();
    void showMusicNote(bool shown);
    SettingsDraft settingsDraft() const;
    SettingsDraft shownImportSettings() const;
    void showImportSettings(const SettingsDraft &draft);
    void enableContentSettings();
    void showExportSize(const SettingsDraft &draft);
    engine::RenderOptions renderOptions() const;

    DewarperDocument *document_;
    wxMenu *recent_menu_ = nullptr;
    ImageCanvas *canvas_ = nullptr;
    wxPanel *settings_container_ = nullptr;
    std::unique_ptr<dewarper::gui::WrappedLabel> control_label_, crop_label_, export_label_;
    wxBookCtrlBase *settings_tabs_ = nullptr;
    std::unique_ptr<dewarper::gui::ScrollingPage> import_page_, crop_page_, export_page_;
    wxWindow *settings_ = nullptr;
    dewarper::gui::ImageSidebar *image_list_ = nullptr;
    struct SidebarPage {
        SourceKey source;
        std::size_t page = 0;
    };
    std::vector<SidebarPage> sidebar_pages_;
    wxTimer sidebar_timer_{this};
    wxTimer task_pump_timer_{this};
    dewarper::gui::PreviewPixelMemory preview_pixels_;
    dewarper::gui::FramePreviews<PreviewKey> cached_previews_{preview_pixels_};
    dewarper::gui::PreviewRetention preview_retention_{this, kTrimPreviews};
    dewarper::gui::FramePreviews<SourceKey> source_previews_{preview_pixels_};
    std::map<PreviewKey, wxBitmap> cached_thumbnails_;
    std::map<PreviewKey, PreparedPagePreviews> prepared_page_previews_;
    std::shared_ptr<dewarper::detail::CacheResidency> thumbnail_residency_ =
        dewarper::detail::CacheResidency::track([] { return false; });
    std::map<PreviewKey, wxBitmap> photograph_thumbnails_;
    std::set<SourceKey> source_preview_seen_;
    std::map<PreviewKey, std::size_t> sidebar_order_;
    std::set<PreviewKey> prioritized_rows_;
    wxTimer preview_account_timer_{this};
    wxTimer quality_preview_timer_{this};
    std::shared_ptr<TaskPreview> pending_quality_preview_;
    std::set<PreviewKey> pending_quality_pages_;
    std::size_t preview_metadata_bytes_ = 0;
    std::map<std::string, std::pair<std::size_t, ExportGeometry>> export_geometry_changes_;
    std::optional<PreviewKey> displayed_page_;
    dewarper::gui::TaskQueue tasks_;
    std::vector<std::shared_ptr<ImportUpdate>> deferred_imports_;
    std::set<SourceKey> deferred_sources_;
    std::shared_ptr<engine::ExportNames> export_names_;
    std::vector<std::shared_ptr<ExportBatch>> export_batches_;
    std::optional<ExportProgress> shown_export_progress_;
    std::shared_ptr<dewarper::gui::WorkerChannel> plan_channel_;
    std::deque<std::shared_ptr<ExportBatch>> plans_waiting_;
    std::size_t corrections_done_ = 0, corrections_failed_ = 0;
    bool loading_project_ = false;
    bool loading_unlisted_project_ = false;
    wxButton *add_images_button_ = nullptr;
    wxDirPickerCtrl *output_directory_ = nullptr;
    std::array<wxRadioButton *, 3> export_destinations_{};
    wxCheckBox *overwrite_existing_ = nullptr;
    wxButton *rotate_left_button_ = nullptr, *rotate_right_button_ = nullptr;
    wxStaticText *rotation_label_ = nullptr;
    wxCheckBox *export_despite_warnings_ = nullptr;
    wxChoice *pages_setting_ = nullptr;
    wxChoice *correction_setting_ = nullptr;
    wxChoice *music_setting_ = nullptr;
    wxStaticText *music_note_ = nullptr;
    wxChoice *crinkle_setting_ = nullptr;
    wxChoice *orientation_setting_ = nullptr;
    wxChoice *crop_setting_ = nullptr;
    wxChoice *crop_background_setting_ = nullptr;
    wxColourPickerCtrl *crop_colour_setting_ = nullptr;
    NumberField *extra_crop_margin_setting_ = nullptr;
    wxStaticText *crop_warning_ = nullptr;
    NumberField *analysis_size_ = nullptr;
    NumberField *height_setting_ = nullptr;
    NumberField *scale_setting_ = nullptr;
    NumberField *width_setting_ = nullptr;
    std::array<NumberField *, 4> custom_crop_fields_{};
    std::optional<std::array<int, 4>> shown_custom_crop_;
    wxCheckBox *diagnostic_setting_ = nullptr;
    wxDirPickerCtrl *diagnostics_directory_ = nullptr;
    wxStaticText *diagnostics_label_ = nullptr;
    dewarper::gui::NumberEdits number_edits_;
    wxTimer export_sizing_timer_{this};
    wxTimer crop_margin_timer_{this};
    wxButton *restore_button_ = nullptr;
    wxButton *restore_crop_button_ = nullptr;
    wxButton *restore_export_button_ = nullptr;
    wxButton *apply_settings_button_ = nullptr;
    wxButton *export_button_ = nullptr;
    wxButton *export_all_button_ = nullptr;
    wxButton *cancel_button_ = nullptr;
    wxButton *edit_controls_button_ = nullptr;
    wxButton *edit_crop_button_ = nullptr, *crop_tab_edit_button_ = nullptr;
    wxButton *crop_tab_reset_button_ = nullptr;
    wxButton *returning_button_ = nullptr;
    int returning_button_width_ = 0;
    wxWindow *zoom_segments_ = nullptr, *zoom_menu_ = nullptr;
    wxButton *zoom_out_button_ = nullptr, *zoom_in_button_ = nullptr;
    wxButton *zoom_menu_button_ = nullptr;
#ifndef __WXOSX__
    bool zoom_text_arrow_ = false;
#endif
    wxSlider *zoom_slider_ = nullptr;
    wxStatusBar *canvas_hints_ = nullptr;
    int canvas_hints_height_ = 0;
    int canvas_hints_row_height_ = 0;
    bool laying_out_canvas_hints_ = false;
    bool canvas_control_actions_ = false, canvas_crop_actions_ = false;
    wxButton *corrections_menu_button_ = nullptr;
    wxButton *reset_controls_button_ = nullptr, *clear_controls_button_ = nullptr;
    wxButton *lock_controls_button_ = nullptr;
    wxButton *reset_rectangle_button_ = nullptr, *clear_rectangle_button_ = nullptr;
    wxButton *reset_crop_button_ = nullptr;
    struct LaggingView;
    mutable std::shared_ptr<LaggingView> lagging_view_;
    LaggingView *laggingView() const;
    cv::Point2d documentPlace(cv::Point2d shown) const;
    std::weak_ptr<const engine::Document> automatic_controls_document_;
    std::size_t automatic_controls_page_ = 0;
    bool automatic_controls_ = true;
    std::shared_ptr<const PageFoldsView> page_folds_;
    std::shared_ptr<dewarper::gui::WorkerChannel> page_folds_channel_;
    std::shared_ptr<dewarper::gui::BackgroundJobs::LatestJob> page_folds_job_;
    std::weak_ptr<const engine::Document> page_folds_asked_;
    std::size_t page_folds_asked_page_ = 0;
    int page_folds_failures_ = 0;
    struct LiveControlPixels {
        engine::InputImage source;
        cv::Mat analysis, gray;
    };
    std::shared_ptr<LiveControlPixels> live_control_pixels_;
    std::shared_ptr<dewarper::gui::WorkerChannel> live_control_channel_;
    std::shared_ptr<dewarper::gui::BackgroundJobs::LatestJob> live_control_job_ =
        std::make_shared<dewarper::gui::BackgroundJobs::LatestJob>();
    bool editing_control_points_ = false;
    bool crop_mode_active_ = false;
    std::shared_ptr<EditingPreviewResult> editing_preview_, editing_preview_requested_;
    std::shared_ptr<dewarper::gui::WorkerChannel> editing_preview_channel_;
    std::shared_ptr<dewarper::gui::BackgroundJobs::LatestJob> editing_preview_job_ =
        std::make_shared<dewarper::gui::BackgroundJobs::LatestJob>();
    std::shared_ptr<dewarper::detail::CacheResidency> editing_preview_residency_ =
        dewarper::detail::CacheResidency::track([] { return false; });
    struct PageFieldFocus {
        wxWeakRef<wxWindow> field, fallback;
        PreviewKey page;
        long from = 0, to = 0;
        bool all = false;
    };
    std::optional<PageFieldFocus> page_field_focus_;
    wxButton *warnings_button_ = nullptr;
    wxButton *show_exports_button_ = nullptr;
    wxButton *tasks_button_ = nullptr;
    wxWeakRef<dewarper::gui::TaskWindow> task_window_;
    wxTimer task_view_timer_{this};
    wxPanel *correct_panel_ = nullptr;
    wxStaticText *correct_message_ = nullptr;
    wxButton *correct_button_ = nullptr, *locate_button_ = nullptr;
    wxPanel *crop_review_bar_ = nullptr;
    wxStaticText *crop_review_text_ = nullptr;
    std::unique_ptr<dewarper::gui::WrappedLabel> crop_review_label_;
    std::set<fs::path> missing_sources_, unchecked_sources_;
    std::shared_ptr<dewarper::gui::WorkerChannel> source_check_channel_;
    std::vector<fs::path> last_exports_;
    wxGauge *progress_ = nullptr;
    wxTimer progress_timer_{this};
#ifdef __WXOSX__
    std::unique_ptr<dewarper::gui::UserActivity> working_;
#endif
    wxTopLevelWindow *warnings_window_ = nullptr;
#ifdef __WXMSW__
    using WarningRow = wxTreeItemId;
    wxTreeCtrl *warnings_tree_ = nullptr;
#else
    using WarningRow = wxDataViewItem;
    wxDataViewTreeCtrl *warnings_tree_ = nullptr;
#endif
    wxStaticText *warnings_count_ = nullptr;
    std::vector<ShownWarning> warnings_;
    std::vector<std::size_t> shown_warnings_;
    std::vector<std::size_t> warnings_listed_;
    std::map<wxString, WarningRow> warning_groups_;
    void clearWarningRows();
    void listWarning(const ShownWarning &warning);
    void showWarningMenu(const std::optional<WarnedImage> &target);
    void copySelectedWarnings();
    std::optional<WarnedImage> warningTarget(const WarningRow &row) const;
    void revealWarnedImage(const WarnedImage &warned);
    std::map<SourceKey, engine::Message> failed_imports_;
    bool exported_all_successfully_ = false;
    wxTimer cache_cleanup_timer_{this};
    std::shared_ptr<dewarper::gui::WorkerChannel> cache_cleanup_channel_;
    bool cache_cleanup_running_ = false;
    std::shared_ptr<dewarper::gui::WorkerChannel> cache_conversion_channel_;
    std::shared_ptr<dewarper::gui::BackgroundJobs::LatestJob> cache_conversion_job_ =
        std::make_shared<dewarper::gui::BackgroundJobs::LatestJob>();
    std::weak_ptr<dewarper::gui::PreviewContext> configured_preview_context_;
    CacheImageFormat configured_cache_format_ = CacheImageFormat::Jpeg80;
    std::shared_ptr<dewarper::gui::WorkerChannel> worker_channel_;
    std::map<SourceKey, std::shared_ptr<dewarper::gui::WorkerChannel>> crop_preview_channels_;
    std::map<SourceKey, std::shared_ptr<dewarper::gui::BackgroundJobs::LatestJob>>
        crop_preview_jobs_;
    std::shared_ptr<dewarper::gui::WorkerChannel> display_channel_;
    std::shared_ptr<dewarper::gui::BackgroundJobs::LatestJob> display_job_ =
        std::make_shared<dewarper::gui::BackgroundJobs::LatestJob>();
    std::size_t export_revision_ = 0;
    std::size_t crop_revision_ = 0;
    struct CropEditing {
        std::string key;
        bool custom = false;
        std::optional<dewarper::gui::CropEditor> editor;
        engine::Canvas uncropped;
        dewarper::gui::CropBounds automatic{};
    };
    std::optional<CropEditing> crop_editing_;
    std::map<std::string, std::pair<std::size_t, CropSettings>> crop_changes_;
    std::map<std::uint64_t, int> source_change_retries_;
    std::vector<std::uint64_t> source_changes_due_;
    wxTimer source_retry_timer_{this};
    struct SourceChangeWarning {
        ShownWarning warning;
        std::set<SourceKey> images;
    };
    std::map<fs::path, SourceChangeWarning> source_change_warnings_;
    std::map<std::string, std::size_t> crop_reviews_;
    bool closing_ = false;
#ifdef __WXMSW__
    wxString shutdown_block_reason_;
#endif
    bool busy_ = false;
    std::size_t settings_revision_ = 0;
    bool updating_settings_ = false;
    bool analysis_size_typed_ = false;
    bool mark_modified_ = true;
    bool reverting_ = false;
    std::chrono::steady_clock::time_point saved_at_ = std::chrono::steady_clock::now();
    dewarper::gui::EditorHistory history_;
    bool restoring_history_ = false;
    struct SaveCapture {
        std::uint64_t state = 0;
        bool left_behind = false;
    };
    std::vector<std::shared_ptr<SaveCapture>> save_captures_;
    void saveEnded(const std::shared_ptr<SaveCapture> &capture, const fs::path &path, bool saved,
                   engine::WriteError::Reason reason, const engine::Message &message,
                   const std::function<void(bool)> &done);
    bool close_when_saved_ = false;
    dewarper::gui::ProjectWriter writer_;
    std::shared_ptr<dewarper::gui::WorkerChannel> write_channel_;
    EditorState snapshot() const;
    void recordLocations(EditorState &state) const;
    void scheduleRecovery();
    void writeRecovery();
    void recoveryEnded(dewarper::gui::RecoveryWriteState::Ticket ticket, bool saved,
                       const std::string &error);
    void removeRecovery();
    static fs::path newRecoveryFile();
    wxTimer recovery_timer_{this};
    std::chrono::steady_clock::time_point recovery_pending_since_;
    std::uint64_t modifications_ = 0;
    dewarper::gui::RecoveryWriteState recovery_writes_;
    fs::path recovery_file_;
    bool recovery_written_ = false;
    struct Recovered {
        fs::path original;
        std::string name;
    };
    std::optional<Recovered> recovering_;

  public:
    void openRecovered(const fs::path &file, const fs::path &original, const std::string &name);
    const fs::path &recoveryFile() const { return recovery_file_; }
};

class FileDropTarget final : public wxFileDropTarget {
  public:
    explicit FileDropTarget(EditorFrame *owner = nullptr) : owner_(owner) {}
    bool OnDropFiles(wxCoord, wxCoord, const wxArrayString &filenames) override {
        if (owner_)
            return owner_->dropFiles(filenames);
        application().openFiles(filenames);
        return true;
    }

  private:
    EditorFrame *owner_;
};
} // namespace dewarper::app
