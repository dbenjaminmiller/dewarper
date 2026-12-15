#pragma once

#include "dewarper/pipeline.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace dewarper {
using SourceKey = std::pair<std::filesystem::path, std::size_t>;
SourceKey sourceKey(const Document &document);

enum class ExportDestination { SourceSubfolder = 0, SourceFolder = 1, SelectedFolder = 2 };

struct SettingsDraft {
    int pages = 0, correction = 0, music = 0, crinkles = 0, orientation = 0;
    PageBoundary boundary;
    std::string analysis_size = "5000", height = "1", scale = "1";
    std::string width;
    bool diagnostic = false;
};
nlohmann::json settingsJson(const SettingsDraft &draft);
SettingsDraft settingsFromJson(const nlohmann::json &entry, const SettingsDraft &defaults = {});
SettingsDraft settingsDraftOf(const AnalysisOptions &analysis, const RenderOptions &rendering);
SettingsDraft importDefaultsDraft(const nlohmann::json &gui_state,
                                  const SettingsDraft &defaults = {});
std::optional<int> wholeNumber(const std::string &text);
RenderOptions importDefaultsRendering(const nlohmann::json &defaults,
                                      const RenderOptions &fallback = {});
AnalysisOptions draftAnalysis(const SettingsDraft &draft);
RenderOptions draftRendering(const SettingsDraft &draft, const std::string &crop,
                             int extra_crop_margin = 0,
                             const std::string &crop_background = "photographed");

struct ExportGeometry {
    double scale = 1., height = 1.;
    std::optional<int> width;
    int quarter_turns = 0;
    void apply(RenderOptions &rendering) const {
        rendering.scale = scale;
        rendering.height = height;
        rendering.width = width;
        rendering.quarter_turns = quarter_turns;
    }
};
ExportGeometry exportGeometry(const RenderOptions &rendering);

struct PendingImage {
    std::filesystem::path source;
    std::size_t frame = 0;
    std::size_t frame_count = 1;
    bool inspected = false;
    std::optional<SettingsDraft> applied_settings;
    std::optional<SettingsDraft> draft;
    bool enabled = true;
    std::optional<int> crop_mode;
    std::optional<int> automatic_crop_mode;
    std::optional<int> extra_crop_margin;
    std::optional<std::string> crop_background;
    std::optional<ExportGeometry> export_geometry;
    std::shared_ptr<const SourceInspection> inspection;
    SourceKey key() const { return {source, frame}; }
};
nlohmann::json pendingImageJson(const PendingImage &image);
PendingImage pendingImageFromJson(const nlohmann::json &entry,
                                  const SettingDefaults &defaults = {});

struct BatchProject : Project {
    std::vector<PendingImage> pending_images;
    BatchProject() = default;
    explicit BatchProject(Project project, const SettingDefaults &defaults = {});
    void storePendingImages();
};
void returnToWaiting(BatchProject &project, std::size_t index);
void expandPendingImages(BatchProject &project, const std::vector<PendingImage> &listing);

struct ProjectDefaults : SettingDefaults {
    ExportDestination destination = ExportDestination::SourceSubfolder;
    bool overwrite_existing = false, export_despite_warnings = false;
};
void initializeProjectDefaults(BatchProject &project, const ProjectDefaults &defaults);

struct ImportSettings {
    AnalysisOptions analysis;
    RenderOptions rendering;
};
ImportSettings importSettings(const Project &project, const PendingImage &image);
ProjectImage correctImage(InputImage decoded, const SourceKey &source,
                          const ImportSettings &settings, const PipelineCallbacks &callbacks = {});

// 0 none, 1 tight, 2 loose, 3 custom, 4 content box
struct CropSettings {
    int automatic = 0; // 0, 1, 2 or 4
    bool custom = false;
    std::optional<std::array<double, 4>> bounds;
    int extra_crop_margin = 0;
    std::string background = "photographed";
    int choice() const { return custom ? 3 : automatic; }
};
// 5: the former content layer
inline int savedCropMode(int mode) { return mode == 5 ? 4 : mode; }
inline std::string savedCrop(std::string crop) {
    return crop == "content-layer" ? "content" : crop;
}
int cropModeIndex(const std::string &crop);
const char *cropModeName(int mode);
std::string cropModeKey(const ProjectImage &image, std::size_t page);
CropSettings pageCrop(const ProjectImage &image, std::size_t page);
void applyPageCrop(PageModeState &image, std::size_t page, const CropSettings &crop);
bool cropReviewed(const Project &project, const std::string &key);
void markCropReviewed(Project &project, const std::string &key);

bool mergeCorrectedImage(BatchProject &project, const ProjectImage &corrected,
                         const std::optional<SettingsDraft> &applied_settings);
std::vector<std::size_t> sortProjectImages(BatchProject &project);

Message notAnImageWarning(const std::filesystem::path &file);
struct Corrections {
    std::size_t problems = 0, skipped = 0;
};
Corrections correctPendingImages(BatchProject &project, int jobs, bool skip_non_images,
                                 bool ignore_thumbnails, const PipelineCallbacks &callbacks = {});

ExportDestination projectExportDestination(const Project &project);
std::filesystem::path exportDirectory(const Project &project, const Document &image);
std::filesystem::path imageOutputPath(const Document &document);
std::filesystem::path pageOutputPath(const std::filesystem::path &output, std::size_t pages,
                                     std::size_t page);
std::filesystem::path originalOutputPath(const std::filesystem::path &output);
std::vector<std::string> processingWarnings(const Project &project, const ProjectImage &image,
                                            std::size_t page);

class ExportNames {
  public:
    ExportNames(const BatchProject &project, bool overwrite);
    ~ExportNames();
    void publish(const std::filesystem::path &staged, const std::filesystem::path &target);
    void protectSources(const BatchProject &project);
    std::filesystem::path reserve(const std::filesystem::path &wanted,
                                  const ProjectImage *image = nullptr);

  private:
    std::filesystem::path identity(const std::filesystem::path &path,
                                   std::filesystem::file_status status);
    std::mutex mutex_;
    std::set<std::filesystem::path> reserved_;
    std::map<std::filesystem::path, std::filesystem::path> folders_;
    std::map<std::filesystem::path, std::filesystem::path> reservations_;
    std::vector<std::filesystem::path> sources_;
    bool overwrite_;
};
struct ExportJob {
    std::optional<ProjectImage> image;
    std::optional<PendingImage> pending;
    std::filesystem::path destination, original;
    std::filesystem::path diagnostics;
    std::vector<std::string> prior_warnings;
    std::set<std::size_t> reviewed_crops;
    std::string name() const;
};
struct ExportPlan {
    std::vector<ExportJob> jobs;
    std::size_t skipped = 0;
    bool recover = false;
    std::shared_ptr<ExportNames> names;
    bool gpu = false;
};
ExportPlan planExport(const BatchProject &project,
                      const std::function<bool(const SourceKey &)> &included,
                      const PipelineCallbacks &callbacks,
                      std::shared_ptr<ExportNames> names = nullptr);
struct ExportPageOutcome {
    enum class Status { Written, Recovered, Failed };
    std::size_t page = 0;
    Status status = Status::Failed;
    std::vector<std::filesystem::path> files;
    Message message;
};
struct ExportOutcome {
    std::vector<ExportPageOutcome> pages;
    bool cancelled = false;
    bool partial = false;
    std::vector<std::filesystem::path> files;
    bool skipped = false;
    bool too_large = false;
    std::optional<WriteError::Reason> write_failure;
    Message write_message;
};
ExportOutcome exportPlannedImage(const BatchProject &project, const ExportPlan &plan,
                                 const ExportJob &job, const PipelineCallbacks &callbacks);
void exportPlannedImages(
    const BatchProject &project, const ExportPlan &plan, int jobs,
    const PipelineCallbacks &callbacks,
    const std::function<void(const ExportJob &, const ExportOutcome &)> &exported);
Message exportSummary(std::size_t count, std::size_t skipped,
                      const std::vector<std::filesystem::path> &files);

bool isProjectFile(const std::filesystem::path &path);

struct SourceCheck {
    enum class State { Present, Missing, Unexaminable };
    State state = State::Present;
    std::error_code error;
    bool present() const { return state == State::Present; }
};
SourceCheck checkSource(const std::filesystem::path &source) noexcept;
SourceCheck checkSourceReadable(const std::filesystem::path &source) noexcept;
Message examinationReason(const std::error_code &error);
Message unavailableSourceWarning(const std::filesystem::path &source, const SourceCheck &check);
std::set<std::filesystem::path> missingSources(const BatchProject &project,
                                               std::vector<Message> *warnings = nullptr);
struct SourceRelocation {
    std::filesystem::path from, to;
};
std::vector<SourceRelocation> locateMissingSources(const BatchProject &project,
                                                   const std::vector<std::filesystem::path> &chosen,
                                                   std::vector<Message> &warnings,
                                                   const PipelineCallbacks &callbacks = {});
void relocateProjectRecords(nlohmann::json &state,
                            const std::vector<SourceRelocation> &relocations);
void applyRelocations(BatchProject &project, const std::vector<SourceRelocation> &relocations);
} // namespace dewarper
