#pragma once
#include "dewarper/pipeline.hpp"
#include "dewarper/paper_detection.hpp"
#include "output_names.hpp"
#include <functional>
#include <memory>
#include <mutex>

namespace dewarper {
struct LayerMeasurements;
}

namespace dewarper::detail {
using json = nlohmann::json;
namespace fs = std::filesystem;
struct Options : AnalysisOptions, RenderOptions {
    fs::path input, output, diagnostics;
};

class EditMap {
  public:
    EditMap(const std::vector<ControlPoint> &controls, const std::array<double, 4> &reference);
    bool identity() const;
    cv::Point2d toBase(cv::Point2d edited) const;
    cv::Point2d fromBase(cv::Point2d base) const;
    double determinant(cv::Point2d edited) const;
    struct Spline {
        cv::Point2d center;
        double scale = 1.;
        std::vector<cv::Point2d> sites, weights;
        std::array<cv::Point2d, 3> affine;
    };
    std::optional<Spline> spline() const;

  private:
    struct Data;
    std::shared_ptr<const Data> data_;
};

class PageProjection : public PageModel {
  public:
    explicit PageProjection(const PageResult &page);
    PageProjection(const PageResult &page, const EditMap &edits);
    explicit PageProjection(const PageModel &model);
    cv::Point2d forward(cv::Point2d point) const; // flat -> analysis pixels
    cv::Point2d inverse(cv::Point2d point) const; // analysis pixels -> flat
    std::vector<cv::Point2d> forward(const std::vector<cv::Point2d> &points) const;
    std::vector<cv::Point2d> inverse(const std::vector<cv::Point2d> &points) const;
    bool hasEdits() const;
    double editDeterminant(cv::Point2d point) const;
    const EditMap &edits() const { return edits_; }
    const std::optional<cv::Matx33d> &keystone() const { return keystone_; }

  private:
    cv::Point2d toBase(cv::Point2d edited) const;
    cv::Point2d fromBase(cv::Point2d base) const;

    EditMap edits_;
    std::optional<cv::Matx33d> keystone_, keystone_inverse_;
};

std::array<cv::Point2d, 4> musicRectangle(const PageModel &model);
std::optional<cv::Matx33d> keystoneHomography(const PageResult &page);
cv::Point2d applyHomography(const cv::Matx33d &homography, cv::Point2d point);

std::shared_ptr<const PageProjection> preparedProjection(const Document &document,
                                                         std::size_t page);
Options combinedOptions(const Document &document, const RenderOptions &render,
                        const fs::path &output = {}, const fs::path &diagnostics = {});
void checkCancelled(const PipelineCallbacks &callbacks);
inline std::optional<bool> assessedBlank(const PageResult &fit, const Document &document) {
    const auto &diagnostics = fit.model.diagnostics;
    const auto &assessment = diagnostics.contains("content_assessment")
                                 ? diagnostics.at("content_assessment")
                                 : document.assessment;
    if (!assessment.is_object())
        return std::nullopt;
    const auto reason = assessment.find("reason");
    return reason != assessment.end() && *reason == "blank";
}
inline bool assessedBlankForContentCrop(const PageResult &fit, const Document &document) {
    if (const auto blank = assessedBlank(fit, document))
        return *blank;
    throw PaperAreaNotFound("cannot auto-crop: the page's content assessment is unreadable");
}
void progress(const PipelineCallbacks &callbacks, const Message &message);
PipelineCallbacks serializedCallbacks(const PipelineCallbacks &callbacks, std::mutex &mutex);
void prepareAnalysis(Document &document);
void forgetRenderCacheRasters(DocumentRenderCache &cache);
std::shared_ptr<const std::vector<PageFold>> foundPageFolds(const Document &document);

inline const PageResult &pageSeenFrom(const Document &document, std::size_t page,
                                      std::size_t other) {
    const auto &candidate = document.pages.at(other);
    return other != page && candidate.seen_by_facing ? *candidate.seen_by_facing : candidate;
}
inline std::shared_ptr<const PageResult> seenPart(const PageResult &page) {
    PageResult seen;
    seen.staves = page.staves;
    seen.model = page.model;
    seen.evidence = page.evidence;
    return std::make_shared<const PageResult>(std::move(seen));
}
inline void keepSeenByFacing(const Document &document, std::size_t page, PageResult &changed) {
    const auto &before = document.pages.at(page);
    changed.seen_by_facing = document.pages.size() != 2 ? nullptr
                             : before.seen_by_facing    ? before.seen_by_facing
                                                        : seenPart(before);
}
inline void replacePageAlone(Document &document, std::size_t page, PageResult changed) {
    keepSeenByFacing(document, page, changed);
    if (document.pages.size() == 2)
        document.pages[1 - page].seen_by_facing.reset();
    document.pages.at(page) = std::move(changed);
}

std::vector<cv::Point2d> mixedTextEnds(const PageModel &model);
std::vector<cv::Point> printOutline(const PageResult &page);
std::vector<cv::Point> targetInkOutline(const PageResult &page,
                                        const std::vector<PageFold> &possible_folds = {},
                                        double near_fold = 0.);
double distanceToPaperEdges(const PageResult &page, cv::Point2d point);
double foldColumn(const PageFold &fold, double y);

double analysisScale(cv::Size source, int analysis_size);
cv::Size scaledAnalysisSize(cv::Size source, double scale);
void analysisImages(const cv::Mat &source, double scale, cv::Mat &analysis, cv::Mat &gray);
bool bilevelPixels(const cv::Mat &source);
struct SourceFingerprints {
    std::string bytes;
    std::string content;
    std::string verified;
    bool known(const std::string &file) const {
        return file == bytes || (!verified.empty() && file == verified);
    }
};
inline constexpr const char *content_fingerprint_algorithm = "fnv1a64-bgr8";
struct LazySource {
    fs::path path;
    std::size_t frame = 0;
    int quarter_turns = 0;
    cv::Size size;
    double analysis_scale = 1.;
    SourceFingerprints fingerprints;
    std::optional<std::size_t> frame_count;
    TextScript script = TextScript::Latin;
};
std::shared_ptr<PixelStore> lazyPixelStore(const LazySource &source);
std::optional<SourceFingerprints> sourceFingerprints(const Document &document);
void readDecodedFingerprints(const InputImage &image, const fs::path &path);
void checkOlderSource(const Document &document);
std::string fileFingerprint(const fs::path &path);
std::string contentFingerprint(const cv::Mat &pixels);
std::string cachedFileFingerprint(const fs::path &path);

bool finite(cv::Point2d point);
json point(cv::Point2d value);
int savedOrientation(const json &saved, int fallback);
json points(const std::vector<cv::Point2d> &values);

struct CanvasGeometry {
    cv::Point2d low, high;
    double conservative = 1.;
    bool bounded = false;
};
struct PhysicalCropGeometry {
    std::vector<cv::Point2d> flat;
    cv::Point2d low, high;
    double uncertainty = 0.;
};
struct InteriorCrop;
struct ContentCropGeometry {
    cv::Point2d low, high;
    cv::Point2d robust_low, robust_high;
    std::size_t robust_samples = 0;
    cv::Point2d protected_low, protected_high;
    std::vector<cv::Point2d> protected_samples;
};
struct MusicSampling {
    double conservative, least_stretch, guard;
};
MusicSampling musicSampling(const PageProjection &model, const PipelineCallbacks &callbacks);
CanvasGeometry measureCanvasGeometry(const PageProjection &projection, cv::Size source_size,
                                     double analysis_scale,
                                     const PipelineCallbacks &callbacks = {});
Canvas canvasForGeometry(const CanvasGeometry &geometry, const Options &options);
Canvas canvasForImage(const PageProjection &projection, cv::Size source_size, double analysis_scale,
                      const Options &options);
PhysicalCropGeometry measurePhysicalCrop(const PaperOutline &paper,
                                         const PageProjection &projection,
                                         const PipelineCallbacks &callbacks = {});
InteriorCrop measureInteriorCrop(const PhysicalCropGeometry &geometry,
                                 const PipelineCallbacks &callbacks = {},
                                 const ContentCropGeometry *protected_content = nullptr);
bool cutsMarks(const cv::Rect2d &rectangle, const std::vector<cv::Point2d> &samples,
               double tolerance);
ContentCropGeometry measureContentCrop(const PrintedContent &content,
                                       const PageProjection &projection, double analysis_scale);
std::vector<NonMusicLine> nonMusicLines(const cv::Mat &gray, const std::vector<StaffTrace> &staves,
                                        bool include_rules = true);
PaperOutline measureCropPaper(const Document &document, std::size_t page,
                              const PipelineCallbacks &callbacks = {});
using OutlineReady = std::function<void(const std::vector<cv::Point> &)>;
LayerMeasurements measureLayersWithPaper(const Document &document, std::size_t page,
                                         const PaperOutline *physical,
                                         const PipelineCallbacks &callbacks = {},
                                         const OutlineReady &outline_ready = {});
Canvas classicCropCanvas(Canvas canvas, const PaperOutline &paper, const PageProjection &projection,
                         const Options &options, const PhysicalCropGeometry *prepared = nullptr,
                         const PipelineCallbacks &callbacks = {});
Canvas cropCanvas(Canvas canvas, const PaperOutline &paper, const PageProjection &projection,
                  const Options &options, const PhysicalCropGeometry *prepared = nullptr,
                  const InteriorCrop *prepared_interior = nullptr,
                  const PipelineCallbacks &callbacks = {});
Canvas contentCropCanvas(Canvas canvas, const PrintedContent &content,
                         const PageProjection &projection, double analysis_scale,
                         const Options &options, const ContentCropGeometry *prepared = nullptr);
Canvas expandedCropCanvas(Canvas canvas, int extra_margin_pixels);
Canvas reducedCanvas(Canvas canvas, int maximum_width, int maximum_height);
Canvas regionCanvas(Canvas canvas, cv::Rect region, double density);
Canvas detailCanvas(Canvas canvas, const PageProjection &projection, cv::Size analysis_size);

class PaperSynthesis;
struct CropBackdrop {
    cv::Mat page;
    std::optional<cv::Rect> retained;
    bool whole = false;
    bool transparent = true;
    cv::Vec3b colour{255, 255, 255};
    std::shared_ptr<const PaperSynthesis> paper;
    nlohmann::json report;
};
std::optional<CropBackdrop> cropBackdrop(const Document &document, const PageProjection &projection,
                                         const Canvas &planned, const Canvas &canvas,
                                         const RenderOptions &options, std::size_t page);
cv::Mat backdropped(const cv::Mat &bgr, const cv::Mat &page, const CropBackdrop &backdrop,
                    int first_row);
cv::Mat renderRows(const cv::Mat &source, const PageProjection &projection, double scale,
                   const Canvas &canvas, int first_row, int row_count,
                   const CropBackdrop *backdrop = nullptr);
cv::Mat render(const cv::Mat &source, const PageProjection &projection, double scale,
               const Canvas &canvas, const PipelineCallbacks &callbacks = {},
               const CropBackdrop *backdrop = nullptr, bool gpu = false,
               SourcePyramid *kept = nullptr);
cv::Mat warpedRows(const cv::Mat &source, const PageProjection &projection, double scale,
                   const Canvas &canvas, int first_row, int row_count,
                   const cv::Mat &page_mask = {});
class GpuRender;
class CanvasRows {
  public:
    CanvasRows(const cv::Mat &source, const PageProjection &projection, double scale,
               const Canvas &canvas, const CropBackdrop *backdrop, bool gpu,
               const PipelineCallbacks &callbacks, SourcePyramid *kept = nullptr);
    ~CanvasRows();
    cv::Mat rows(int first_row, int row_count);

  private:
    const PageProjection &projection_;
    double scale_;
    const Canvas &canvas_;
    const CropBackdrop *backdrop_;
    const PipelineCallbacks &callbacks_;
    cv::Mat block_levels_;
    std::vector<cv::Mat> pyramid_;
    int first_level_ = 0;
    std::vector<std::unique_ptr<GpuRender>> gpu_;
    std::vector<cv::Mat> bands_;
    int band_row_ = 0;
};

cv::Mat overlay(const cv::Mat &gray, const std::vector<StaffTrace> &staves,
                const PageProjection &projection, const std::optional<DocumentEvidence> &evidence);
json pageReport(const std::vector<StaffTrace> &staves, const PageProjection &projection,
                const Canvas &canvas, const std::optional<DocumentEvidence> &evidence,
                double analysis_scale);
json staffObservations(const std::vector<StaffTrace> &staves, cv::Size source, double scale);
fs::path saveDiagnostics(const fs::path &folder, const fs::path &source_path, const cv::Mat &gray,
                         const std::vector<StaffTrace> &staves, const PageProjection &projection,
                         const Canvas &canvas, const cv::Mat &preview,
                         const std::optional<DocumentEvidence> &evidence, cv::Size source_size,
                         double analysis_scale, bool diagnostic,
                         const cv::Mat &rendered_detail = {});

Canvas rotatedCanvas(Canvas canvas, int quarter_turns);
cv::Mat rotatedPixels(const cv::Mat &source, int quarter_turns);
ImageMetadata rotatedMetadata(ImageMetadata metadata, int quarter_turns);
double canvasMagnification(const Canvas &canvas);
ImageMetadata exportMetadata(ImageMetadata metadata, double magnification, int quarter_turns);
inline cv::Point2d unrotatedPixel(double x, double y, int turns, cv::Size size) {
    switch (turns) {
    case 1:
        return {size.width - 1 - y, x};
    case 2:
        return {size.width - 1 - x, size.height - 1 - y};
    case 3:
        return {y, size.height - 1 - x};
    }
    return {x, y};
}
inline cv::Point2d rotatedPixel(double x, double y, int turns, cv::Size size) {
    switch (turns) {
    case 1:
        return {y, size.width - 1 - x};
    case 2:
        return {size.width - 1 - x, size.height - 1 - y};
    case 3:
        return {size.height - 1 - y, x};
    }
    return {x, y};
}
inline cv::Rect unrotatedRect(const cv::Rect &rect, int turns, cv::Size size) {
    switch (turns) {
    case 1:
        return {size.width - rect.y - rect.height, rect.x, rect.height, rect.width};
    case 2:
        return {size.width - rect.x - rect.width, size.height - rect.y - rect.height, rect.width,
                rect.height};
    case 3:
        return {rect.y, size.height - rect.x - rect.width, rect.height, rect.width};
    }
    return rect;
}
inline cv::Rect rotatedRect(const cv::Rect &rect, int turns, cv::Size size) {
    switch (turns) {
    case 1:
        return {rect.y, size.width - rect.x - rect.width, rect.height, rect.width};
    case 2:
        return {size.width - rect.x - rect.width, size.height - rect.y - rect.height, rect.width,
                rect.height};
    case 3:
        return {size.height - rect.y - rect.height, rect.x, rect.height, rect.width};
    }
    return rect;
}
cv::Size scaledSize(const Options &options, cv::Size source_size);
double pyramidLevel(double footprint);
cv::Mat resizedRegion(const cv::Mat &source, cv::Size full, cv::Rect region, cv::Size size,
                      const PipelineCallbacks &callbacks = {}, SourcePyramid *kept = nullptr);
Canvas resizedRegionCanvas(const Canvas &full, cv::Rect region, cv::Size size);
cv::Mat resizedRows(const std::vector<cv::Mat> &pyramid, cv::Size size, int first_row,
                    int row_count);
cv::Mat resizedPreview(const cv::Mat &source, cv::Size full_size);
std::pair<cv::Mat, cv::Size> writeUnwarped(const cv::Mat &pixels, const InputImage &image,
                                           const Options &options, const fs::path &path,
                                           const PipelineCallbacks &callbacks, bool staged = false);
fs::path passthrough(const InputImage &image, const Options &options, const json &assessment,
                     const PipelineCallbacks &callbacks);
json passthroughReport(const InputImage &image, const Options &options, const json &assessment,
                       cv::Size size);
PageResult unwarpedFit(cv::Size analysis_size);
inline constexpr const char *kNoAutoCorrection = "no_auto_correction";
PageResult uncorrectedFit(cv::Size analysis_size);
inline bool withoutAutoCorrection(const PageResult &page) {
    const auto &diagnostics = page.model.diagnostics;
    if (!diagnostics.is_object())
        return false;
    const auto reason = diagnostics.find("reason");
    return reason != diagnostics.end() && *reason == kNoAutoCorrection;
}

std::vector<ControlPoint> initialControls(const PageResult &page);
void addMissingMusicCorners(PageResult &page);
void addRectangleCorners(PageResult &page);
void markRectangleSides(std::vector<ControlPoint> &controls);
EditMap validatePage(const Document &document, const PageResult &page);
std::optional<std::array<double, 4>>
followedCrop(const Document &document, const PageResult &before, const PageResult &after);

struct PreparedRenderPage;
struct PreparedContentCrop;
bool singlePixelTiff(const Document &document);
std::shared_ptr<const CanvasGeometry> canvasGeometry(const Document &document,
                                                     PreparedRenderPage &prepared,
                                                     const PipelineCallbacks &callbacks);
bool boundedCanvas(const Document &document, PreparedRenderPage &prepared,
                   const PipelineCallbacks &callbacks);
Canvas croppedWithin(Canvas crop, const Canvas &uncropped);
PreparedContentCrop measurePreparedContent(const Document &document, const PageResult &fit,
                                           const PaperOutline &paper,
                                           const PageProjection &projection,
                                           const PipelineCallbacks &callbacks);
cv::Mat outlinePageMask(cv::Size size, const std::vector<cv::Point2d> &outline);
bool croppedToPage(const Canvas &canvas);
void keepPlacedFolds(std::vector<BoundingFold> &folds);
double outlineArea(const std::vector<cv::Point2d> &outline);
Canvas planLayerCrop(const Document &document, std::size_t page, Canvas canvas,
                     const Options &combined, const RenderOptions &options,
                     PreparedRenderPage &prepared, const PipelineCallbacks &given,
                     bool stage1 = false);
Canvas planClassicCrop(const Document &document, std::size_t page, Canvas canvas,
                       const Options &combined, const RenderOptions &options,
                       PreparedRenderPage &prepared, const PipelineCallbacks &callbacks);
std::optional<Canvas> unrotatedPlan(const Document &document, std::size_t page,
                                    const RenderOptions &options, PreparedRenderPage &prepared,
                                    const PipelineCallbacks &callbacks, bool asked);
std::vector<ExportedPage> exportPages(const Document &document,
                                      const std::filesystem::path &requested_output,
                                      const std::vector<RenderOptions> &render_options,
                                      const std::vector<AnalysisOptions> &analysis_options,
                                      const std::filesystem::path &diagnostics,
                                      const PipelineCallbacks &callbacks,
                                      const std::vector<bool> &enabled = {}, bool staged = false,
                                      const std::filesystem::path &published = {});
} // namespace dewarper::detail
