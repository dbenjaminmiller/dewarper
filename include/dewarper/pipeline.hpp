#pragma once

#include "dewarper/document_detection.hpp"
#include "dewarper/image_io.hpp"
#include "dewarper/messages.hpp"
#include "dewarper/page_folds.hpp"
#include "dewarper/staff_detection.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <memory>
#include <string>
#include <string_view>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dewarper {
namespace detail {
struct DocumentRenderCache;
std::shared_ptr<DocumentRenderCache> makeDocumentRenderCache();
struct PixelStore;
} // namespace detail

enum class Correction { Full, Perspective, None, Rotation };

struct AnalysisOptions {
    std::optional<int> page_count;
    std::optional<PageBoundary> boundary;
    std::optional<bool> music, crinkled;
    int analysis_size = 5000;
    std::optional<int> orientation; // counterclockwise quarter turns, -1 to 2
    Correction correction = Correction::Full;
};
inline bool corrects(const AnalysisOptions &options) {
    return options.correction != Correction::None;
}
inline bool flattens(const AnalysisOptions &options) {
    return options.correction == Correction::Perspective ||
           options.correction == Correction::Rotation;
}
inline int correctionChoice(const AnalysisOptions &options) {
    return static_cast<int>(options.correction);
}
inline void setCorrectionChoice(AnalysisOptions &options, int choice) {
    options.correction = choice == 1   ? Correction::Perspective
                         : choice == 2 ? Correction::None
                         : choice == 3 ? Correction::Rotation
                                       : Correction::Full;
}
inline const char *correctionName(Correction correction) {
    return correction == Correction::Perspective ? "perspective"
           : correction == Correction::None      ? "none"
           : correction == Correction::Rotation  ? "rotation"
                                                 : "full";
}
inline std::optional<Correction> namedCorrection(std::string_view name) {
    for (const auto correction :
         {Correction::Full, Correction::Perspective, Correction::None, Correction::Rotation})
        if (name == correctionName(correction))
            return correction;
    return std::nullopt;
}
// 0 automatic, 1 one page, 2 facing, 3 facing (manual)
inline constexpr int kManualPages = 3;
inline int pagesChoice(const AnalysisOptions &options) {
    return options.boundary ? kManualPages : options.page_count.value_or(0);
}
inline void setPagesChoice(AnalysisOptions &options, int choice, PageBoundary boundary = {}) {
    options.page_count = choice ? std::optional<int>(std::min(choice, 2)) : std::nullopt;
    options.boundary =
        choice == kManualPages ? std::optional<PageBoundary>(std::move(boundary)) : std::nullopt;
}
inline void copyPagesChoice(AnalysisOptions &options, const AnalysisOptions &from) {
    options.page_count = from.page_count;
    options.boundary = from.boundary;
}
inline bool samePagesChoice(const AnalysisOptions &a, const AnalysisOptions &b) {
    return a.page_count == b.page_count && a.boundary == b.boundary;
}
// 0 automatic, then 0°, 90°, 180°, 270° clockwise
inline int orientationChoice(const AnalysisOptions &options) {
    return options.orientation ? 1 + (4 - *options.orientation) % 4 : 0;
}
inline void setOrientationChoice(AnalysisOptions &options, int choice) {
    constexpr int turns[] = {0, -1, 2, 1};
    options.orientation = choice ? std::optional<int>(turns[choice - 1]) : std::nullopt;
}
inline int contentChoice(const AnalysisOptions &options) {
    return options.music ? (*options.music ? 1 : 2) : 0;
}
inline constexpr int kUncorrectedContent = 3;
inline void setContentChoice(AnalysisOptions &options, int choice) {
    if (choice == kUncorrectedContent)
        options.correction = Correction::None;
    options.music = choice == 1   ? std::optional<bool>(true)
                    : choice == 2 ? std::optional<bool>(false)
                                  : std::nullopt;
}

struct RenderOptions {
    std::optional<int> width;
    double height = 1., scale = 1.;
    std::string crop;
    bool diagnostic = false;
    int extra_crop_margin = 0; // output pixels
    int quarter_turns = 0;     // counterclockwise
    bool layer_crops = true, content_handwriting = false;
    std::string crop_background = "photographed";
    bool gpu = false;
    bool synthesize_paper = true;
};
bool validCrop(const std::string &crop);
inline bool contentCrop(std::string_view crop) {
    return crop == "content" || crop == "content-layer";
}
bool validCropBackground(const std::string &background);

struct OperationCancelled : std::runtime_error {
    OperationCancelled() : std::runtime_error("operation canceled") {}
};

struct PipelineCallbacks {
    std::function<void(const Message &)> progress;
    std::function<bool()> cancelled;
    std::function<void(const Message &)> warning;
    std::function<void(const Message &)> note;
    bool interactive = false;
};

struct GpuStatus {
    bool available = false;
    Message description;
};
bool gpuSupported();
void prepareGpu();
GpuStatus gpuStatus();
struct ListedGpu {
    std::string id, name;
    std::size_t rank = 0;
};
std::vector<ListedGpu> listGpus();
int chosenGpu(const std::vector<ListedGpu> &gpus, const std::string &id);
void chooseGpu(const std::string &id);
void setGpuAnalysis(bool enabled);
bool gpuAnalysis();
void stopGpu();
void prepareCrops(bool content);
void stopCropPreparation();

struct ControlPoint {
    std::uint64_t id = 0;
    cv::Point2d anchor, position;
    bool edited = false;
    int music_corner = -1;              // 0-3: TL, TR, BR, BL
    int guide_id = -1, guide_axis = -1; // axis: 0 vertical, 1 horizontal
    int rectangle_side = -1;
    bool marker = false;
    bool local = false;
};
inline bool straightGuidePoint(const ControlPoint &control) {
    return control.edited && control.guide_id >= 0 && control.music_corner < 0 &&
           (control.guide_axis == 0 || control.guide_axis == 1);
}

struct PageResult {
    std::vector<StaffTrace> staves;
    PageModel model;
    std::optional<DocumentEvidence> evidence;
    std::vector<ControlPoint> controls;
    std::optional<std::array<double, 4>> custom_crop;
    std::optional<std::array<cv::Point2d, 4>> keystone;
    std::array<bool, 4> placed_corners{};
    std::optional<PageModel> automatic_model{};
    std::optional<std::vector<BoundingFold>> folds{};
    bool custom_crop_active = false;
    std::shared_ptr<const PageResult> seen_by_facing{};
};

struct Document {
    std::filesystem::path source_path;
    std::size_t source_frame = 0, source_frame_count = 1;
    std::size_t source_listed_frames = 0;
    InputImage image;
    cv::Mat analysis_bgr, gray;
    double analysis_scale = 1.;
    AnalysisOptions options;
    nlohmann::json assessment;
    std::vector<PageResult> pages;
    bool validate_geometry_on_use = false;
    std::shared_ptr<detail::DocumentRenderCache> render_cache = detail::makeDocumentRenderCache();
    std::shared_ptr<detail::PixelStore> pixel_store;
};
inline std::size_t pageMode(const Document &document) {
    return document.options.boundary ? kManualPages : document.pages.size();
}
inline std::size_t listedFrameCount(const Document &document) {
    return document.source_listed_frames ? document.source_listed_frames
                                         : document.source_frame_count;
}

InputImage sourceImage(const Document &document);
cv::Mat analysisPixels(const Document &document);
cv::Mat grayPixels(const Document &document);
cv::Size sourceSize(const Document &document);
cv::Size analysisSize(const Document &document);
std::optional<double> focalPrior(const Document &document);
cv::Mat analysisPixelsIfLoaded(const Document &document);
std::optional<std::string> correctedFromFingerprint(const Document &document);
std::string fileContentsFingerprint(const std::filesystem::path &path);
void relocateSource(Document &document, const std::filesystem::path &path);
class SourceApparentlyChanged : public Error {
  public:
    using Error::Error;
};
Message sourceApparentlyChangedWarning(const std::string &name);
bool sourceMayApparentlyChange(const Document &document);
void verifyCorrectedSource(const Document &document);
bool holdsCorrection(const Document &document, const std::filesystem::path &path);
void releasePixels(Document &document);
void releaseIdlePixels() noexcept;
void setPixelMemoryBudget(std::size_t bytes);

struct Canvas {
    cv::Point2d origin, minimum, maximum;
    double ppu = 1., yppu = 1., height_ratio = 1., output_scale = 1., conservative_ppu = 1.;
    bool explicit_width = false;
    cv::Size size;
    nlohmann::json crop = nullptr;
    std::vector<Message> warnings;
    std::string crop_failure_code;
    int quarter_turns = 0;
    cv::Size unrotated_size;
    cv::Mat page_mask;
    std::optional<cv::Rect2d> crop_footprint;
    nlohmann::json report() const;
};

struct Preview {
    cv::Mat bgr;
    cv::Mat alpha;
    Canvas canvas;
    std::vector<Message> warnings;
    cv::Size output_size;
};

bool isCropReviewWarning(std::string_view english);

struct ExportedPage {
    std::filesystem::path output;
    std::string side;
    cv::Size size;
    std::string passthrough_reason;
    std::vector<Message> warnings;
};

Document openDocument(const std::filesystem::path &source, const AnalysisOptions &options = {},
                      const PipelineCallbacks &callbacks = {}, std::size_t source_frame = 0);
Document openDocument(InputImage image, const std::filesystem::path &source,
                      const AnalysisOptions &options = {}, const PipelineCallbacks &callbacks = {},
                      std::size_t source_frame = 0);
Document reanalyzeDocument(const Document &document, const AnalysisOptions &options,
                           const PipelineCallbacks &callbacks = {});

Canvas planCanvas(const Document &document, std::size_t page, const RenderOptions &options = {},
                  const PipelineCallbacks &callbacks = {});
std::string planEngineIdentity();
std::string modelsIdentity();
std::optional<std::vector<std::uint8_t>> savedPlan(const Document &document, std::size_t page,
                                                   const RenderOptions &options);
bool restorePlan(const Document &document, std::size_t page, const RenderOptions &options,
                 const std::function<std::optional<std::vector<std::uint8_t>>()> &saved);
Canvas pageCanvas(const Document &document, std::size_t page);
cv::Size customCropSize(const Canvas &uncropped, const std::array<double, 4> &bounds,
                        const RenderOptions &options);
Preview renderPreview(const Document &document, std::size_t page, const RenderOptions &options = {},
                      cv::Size maximum = {1400, 1700}, const PipelineCallbacks &callbacks = {});
Preview renderRegion(const Document &document, std::size_t page, const RenderOptions &options,
                     cv::Rect region, double density = 1., const PipelineCallbacks &callbacks = {});
struct PageRender {
    cv::Mat bgr, alpha;
    Canvas canvas;
    ImageMetadata metadata;
    nlohmann::json report;
};
PageRender renderPage(const Document &document, std::size_t page, const RenderOptions &options = {},
                      const PipelineCallbacks &callbacks = {});
nlohmann::json staffObservations(const Document &document, std::size_t page);
std::vector<ExportedPage> exportDocument(const Document &document,
                                         const std::filesystem::path &output,
                                         const RenderOptions &options = {},
                                         const std::filesystem::path &diagnostics = {},
                                         const PipelineCallbacks &callbacks = {});
std::filesystem::path defaultOutputPath(const std::filesystem::path &input);
std::filesystem::path tiffOutputPath(const std::filesystem::path &output);

void setControlPoints(Document &document, std::size_t page,
                      const std::vector<ControlPoint> &controls);
std::uint64_t addControlPoint(Document &document, std::size_t page, cv::Point2d position);
void moveControlPoint(Document &document, std::size_t page, std::uint64_t id, cv::Point2d position);
void moveControlPoints(Document &document, std::size_t page, const std::vector<std::uint64_t> &ids,
                       cv::Point2d offset);
void moveControlPointsTo(Document &document, std::size_t page,
                         const std::vector<std::pair<std::uint64_t, cv::Point2d>> &positions);
void resetControlPoint(Document &document, std::size_t page, std::uint64_t id);
bool musicCornerCorrected(const Document &document, std::size_t page, int corner);
void removeControlPoint(Document &document, std::size_t page, std::uint64_t id);
void removeControlPoints(Document &document, std::size_t page,
                         const std::vector<std::uint64_t> &ids);
int addGuide(Document &document, std::size_t page, cv::Point2d from, cv::Point2d to, int axis,
             bool straighten = true);
void moveGuide(Document &document, std::size_t page, int guide, cv::Point2d offset);
std::uint64_t addGuidePoint(Document &document, std::size_t page, int guide, cv::Point2d position);
void straightenGuide(Document &document, std::size_t page, int guide);
bool guideResettable(const Document &document, std::size_t page, int guide);
void resetGuide(Document &document, std::size_t page, int guide);
void removeGuide(Document &document, std::size_t page, int guide);
// side: 0 top, 1 right, 2 bottom, 3 left
int bendMusicSide(Document &document, std::size_t page, int side, cv::Point2d from, cv::Point2d to);
void resetControlPoints(Document &document, std::size_t page);
void clearControlPoints(Document &document, std::size_t page);
bool controlPointsClearable(const Document &document, std::size_t page);
bool automaticControlPoints(const Document &document, std::size_t page);
bool perspectiveRectangleShown(const Document &document, std::size_t page);
void addPerspectiveRectangle(Document &document, std::size_t page);
void removePerspectiveRectangle(Document &document, std::size_t page);
void resetPerspectiveRectangle(Document &document, std::size_t page);
bool perspectiveRectangleResettable(const Document &document, std::size_t page);
void setCustomCrop(Document &document, std::size_t page,
                   std::optional<std::array<double, 4>> bounds);

std::vector<BoundingFold> automaticPageFolds(const Document &document, std::size_t page,
                                             const PipelineCallbacks &callbacks = {});
std::vector<BoundingFold> pageFolds(const Document &document, std::size_t page,
                                    const PipelineCallbacks &callbacks = {});
std::vector<BoundingFold> boundingFolds(const Document &document, std::size_t page,
                                        const std::vector<PageFold> &found,
                                        const std::vector<cv::Point> &print, double clearance,
                                        nlohmann::json *diagnostics = nullptr,
                                        const PipelineCallbacks &callbacks = {});
struct ShownFolds {
    std::vector<BoundingFold> folds;
    std::optional<std::size_t> boundary;
    std::size_t own = 0;
};
ShownFolds shownPageFolds(const Document &document, std::size_t page,
                          const PipelineCallbacks &callbacks = {});
void setPageFolds(Document &document, std::size_t page,
                  std::optional<std::vector<BoundingFold>> folds);
void addPageFold(Document &document, std::size_t page, cv::Point2d position);
void movePageFold(Document &document, std::size_t page, std::size_t fold, cv::Point2d from,
                  cv::Point2d to);
void tiltPageFold(Document &document, std::size_t page, std::size_t fold, cv::Point2d pivot,
                  cv::Point2d from, cv::Point2d to);
void addPageFoldPoint(Document &document, std::size_t page, std::size_t fold, cv::Point2d position);
void movePageFoldPoint(Document &document, std::size_t page, std::size_t fold, std::size_t point,
                       cv::Point2d position);
void removePageFoldPoint(Document &document, std::size_t page, std::size_t fold, std::size_t point);
void straightenPageFold(Document &document, std::size_t page, std::size_t fold);
std::vector<std::vector<std::pair<std::size_t, cv::Point2d>>>
pageFoldControlPoints(const Document &document, std::size_t page,
                      const std::vector<BoundingFold> &folds);
void removePageFold(Document &document, std::size_t page, std::size_t fold);
void removePageFolds(Document &document, std::size_t page);
void splitPages(Document &document, std::size_t page, std::optional<cv::Point2d> position);
void resetPageFolds(Document &document, std::size_t page);
bool pageFoldsResettable(const Document &document, std::size_t page,
                         const PipelineCallbacks &callbacks = {});
std::vector<std::vector<cv::Point2d>> pageFoldLines(const Document &document, std::size_t page,
                                                    const std::vector<BoundingFold> &folds);

cv::Point2d sourceToPage(const Document &document, std::size_t page, cv::Point2d source_pixel);
cv::Point2d pageToSource(const Document &document, std::size_t page, cv::Point2d page_point);

struct SettingDefaults {
    AnalysisOptions analysis;
    RenderOptions rendering;
    std::filesystem::path diagnostics_directory;
};

void saveSession(const std::filesystem::path &path, const Document &document,
                 const RenderOptions &render_options = {});
Document loadSession(const std::filesystem::path &path, RenderOptions *render_options = nullptr,
                     const PipelineCallbacks &callbacks = {}, const SettingDefaults &defaults = {});

struct PageModeState {
    std::shared_ptr<Document> document;
    RenderOptions rendering;
    std::size_t page = 0;
    std::vector<RenderOptions> page_rendering;
    std::vector<AnalysisOptions> page_analysis;
    std::vector<bool> page_enabled;
};
struct ProjectImage : PageModeState {
    ProjectImage() = default;
    ProjectImage(std::shared_ptr<Document> source, RenderOptions options = {},
                 std::size_t selected_page = 0)
        : PageModeState{std::move(source), std::move(options), selected_page, {}, {}, {}} {}
    std::optional<PageModeState> one_page, two_page, manual_pages;
    RenderOptions &renderOptions(std::size_t page);
    const RenderOptions &renderOptions(std::size_t page) const;
    AnalysisOptions &analysisOptions(std::size_t page);
    const AnalysisOptions &analysisOptions(std::size_t page) const;
    bool pageEnabled(std::size_t page) const;
    void setPageEnabled(std::size_t page, bool enabled);
};
void reanalyzeProjectPage(ProjectImage &image, std::size_t page, const AnalysisOptions &options,
                          const PipelineCallbacks &callbacks = {});
bool correctsWholeImage(const ProjectImage &image, std::size_t page,
                        const AnalysisOptions &options);
bool sameRenderedPage(const Document &a, const Document &b, std::size_t page);
void switchImagePageMode(ProjectImage &image, std::optional<int> count,
                         const PipelineCallbacks &callbacks = {});
void divideImage(ProjectImage &image, const PageBoundary &boundary,
                 const PipelineCallbacks &callbacks = {});
void deleteBoundary(ProjectImage &image, const PipelineCallbacks &callbacks = {});
bool boundaryMovesFreely(const Document &document, const PageBoundary &boundary);
std::vector<ExportedPage> exportProjectImage(const ProjectImage &image,
                                             const std::filesystem::path &output,
                                             const std::filesystem::path &diagnostics = {},
                                             const PipelineCallbacks &callbacks = {},
                                             const std::filesystem::path &published = {});
struct Project {
    std::vector<ProjectImage> images;
    std::size_t active_image = 0;
    std::string created_with;
    std::filesystem::path output_directory, diagnostics_directory;
    bool layer_crops = true;
    nlohmann::json gui_state = nlohmann::json::object();
    std::vector<Message> load_warnings;
    std::size_t corrections_lost = 0;
    std::size_t apparently_changed = 0;
    ProjectImage &current() { return images.at(active_image); }
    const ProjectImage &current() const { return images.at(active_image); }
};
void setLayerCrops(Project &project, bool layer_crops);
void setLayerCrops(ProjectImage &image, bool layer_crops);
const char *releaseVersion();
class InvalidProject : public Error {
  public:
    using Error::Error;
};
class NewerProject : public Error {
  public:
    NewerProject(Message message, std::string saved_with)
        : Error(std::move(message)), saved_with_(std::move(saved_with)) {}
    const std::string &savedWith() const { return saved_with_; }

  private:
    std::string saved_with_;
};
nlohmann::json readProjectJson(const std::filesystem::path &path);
std::string readProjectText(const std::filesystem::path &path, std::size_t limit);
void writeProjectJson(const std::filesystem::path &path, const nlohmann::json &value);
void saveProject(const std::filesystem::path &path, const Project &project);
enum class ProjectGeometryValidation { Eager, OnUse };
struct ProjectValidationCache {
    std::function<std::optional<nlohmann::json>(const std::string &)> read;
    std::function<void(const std::string &, const nlohmann::json &)> write;
};
Project
loadProject(const std::filesystem::path &path, const PipelineCallbacks &callbacks = {},
            const SettingDefaults &defaults = {},
            const ProjectValidationCache &validation_cache = {},
            ProjectGeometryValidation geometry_validation = ProjectGeometryValidation::Eager);
} // namespace dewarper
