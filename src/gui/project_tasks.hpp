#pragma once

#include "settings_merge.hpp"
#include "dewarper/project_batch.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace dewarper::gui {
enum class TaskOutcome { Done, Stopped, Failed };
struct TaskCompletion {
    using Outcome = TaskOutcome;
    std::uint64_t task = 0;
    Outcome outcome = Outcome::Done;
    dewarper::Message error;
    bool source_changed = false;
    bool apparently_changed = false;
    bool source_unavailable = false;
};

struct ExportBatch {
    bool all_images = false;
    std::optional<SourceKey> image;
    std::set<SourceKey> selection;
    bool despite_warnings = false;
    int priority = 0;
    dewarper::BatchProject project;
    dewarper::ExportPlan plan;
    std::mutex mutex;
    std::size_t count = 0, skipped = 0;
    std::size_t pages = 0;
    std::vector<std::filesystem::path> files;
    using ImageWarnings = std::vector<std::pair<dewarper::SourceKey, dewarper::Message>>;
    ImageWarnings warnings;
    std::optional<dewarper::WriteError::Reason> write_failure;
    dewarper::Message write_message;
    bool stopped_for_failure = false;
    std::size_t remaining = 0;
    std::set<std::size_t> retry_jobs;

    struct Notices {
        ImageWarnings warnings;
        std::optional<dewarper::WriteError::Reason> failure;
        dewarper::Message message;
    };
    void record(const dewarper::ExportOutcome &outcome, const dewarper::SourceKey &image,
                const std::string &name, const std::vector<dewarper::Message> &notes) {
        std::lock_guard<std::mutex> lock(mutex);
        files.insert(files.end(), outcome.files.begin(), outcome.files.end());
        count += !outcome.skipped && !outcome.files.empty();
        if (!outcome.skipped)
            pages += outcome.files.size();
        skipped += outcome.skipped && !outcome.cancelled;
        for (const auto &note : notes)
            warnings.emplace_back(image, note);
        if (outcome.write_failure && !write_failure) {
            write_failure = outcome.write_failure;
            write_message = outcome.write_message;
        } else if (outcome.write_failure)
            warnings.emplace_back(image, outcome.write_message.about(name));
    }
    Notices takeNotices() {
        std::lock_guard<std::mutex> lock(mutex);
        Notices result;
        result.warnings.swap(warnings);
        if (write_failure && !stopped_for_failure) {
            stopped_for_failure = true;
            result.failure = write_failure;
            result.message = write_message;
        }
        return result;
    }
    void retry(std::size_t job) {
        retry_jobs.insert(job);
        std::lock_guard<std::mutex> lock(mutex);
        ++remaining;
        if (skipped)
            --skipped;
    }
    bool finishTask(TaskOutcome outcome) {
        std::lock_guard<std::mutex> lock(mutex);
        switch (outcome) {
        case TaskOutcome::Done:
            break;
        case TaskOutcome::Stopped:
        case TaskOutcome::Failed:
            ++skipped;
            break;
        }
        return remaining == 0 || --remaining == 0;
    }
    bool completelyExported() const {
        return all_images && !plan.jobs.empty() && count == plan.jobs.size() && skipped == 0 &&
               !write_failure && !stopped_for_failure;
    }
};

inline constexpr std::size_t kWholeImage = std::numeric_limits<std::size_t>::max();
struct SettingsCopy {
    enum class Operation { CopySettings, CorrectAgain, ResetControlPoints };
    Operation operation = Operation::CopySettings;
    bool import = false;
    std::array<bool, copy_setting::Count> copied{};
    dewarper::AnalysisOptions analysis;
    bool delete_boundary = false;
    dewarper::RenderOptions rendering;
    int crop_mode = 0;
    std::map<SourceKey, std::set<std::size_t>> chosen;
    struct Started {
        dewarper::ProjectImage image;
        std::vector<SettingsDraft> drafts;
    };
    std::map<std::pair<SourceKey, std::size_t>, Started> started;
    std::size_t applied = 0, pending = 0, failed = 0;
};

struct PendingCorrection {
    std::uint64_t id = 0;
    SourceKey image;
    std::size_t page = 0;
    std::shared_ptr<SettingsCopy> copy;
};
inline std::uint64_t newCorrectionId() {
    static std::atomic<std::uint64_t> next{0};
    return ++next;
}

inline const std::array<const char *, copy_setting::Count> &copiedSettingNames() {
    static const std::array<const char *, copy_setting::Count> names{
        "page_mode",    "correction",   "content",     "crinkles",        "analysis_size",
        "orientation",  "crop_mode",    "crop_margin", "crop_background", "rotation",
        "output_scale", "height_ratio", "output_width"};
    return names;
}

inline nlohmann::json pendingCorrectionJson(const PendingCorrection &correction) {
    const auto &copy = *correction.copy;
    nlohmann::json copied = nlohmann::json::array();
    for (std::size_t field = 0; field < copy.copied.size(); ++field)
        if (copy.copied[field])
            copied.push_back(copiedSettingNames()[field]);
    auto analysis = settingsJson(settingsDraftOf(copy.analysis, {}));
    for (const char *key : {"height", "scale", "width", "diagnostic"})
        analysis.erase(key);
    nlohmann::json entry = {
        {"source", correction.image.first.generic_u8string()},
        {"frame", correction.image.second},
        {"page", correction.page == kWholeImage ? nlohmann::json(nullptr)
                                                : nlohmann::json(correction.page)},
        {"operation", copy.operation == SettingsCopy::Operation::CorrectAgain ? "correct_again"
                      : copy.operation == SettingsCopy::Operation::ResetControlPoints
                          ? "reset_control_points"
                          : "copy_settings"},
        {"import", copy.import},
        {"delete_boundary", copy.delete_boundary},
        {"copied", std::move(copied)},
        {"analysis", std::move(analysis)},
        {"crop_mode", copy.crop_mode},
        {"crop_margin", copy.rendering.extra_crop_margin},
        {"crop_background", copy.rendering.crop_background},
        {"rotation", copy.rendering.quarter_turns},
        {"scale", copy.rendering.scale},
        {"height", copy.rendering.height},
        {"width",
         copy.rendering.width ? nlohmann::json(*copy.rendering.width) : nlohmann::json(nullptr)}};
    const auto chosen = copy.chosen.find(correction.image);
    if (correction.page == kWholeImage && chosen != copy.chosen.end())
        entry["chosen"] = chosen->second;
    return entry;
}

inline std::optional<PendingCorrection> pendingCorrectionFromJson(const nlohmann::json &entry) {
    try {
        PendingCorrection correction;
        correction.id = newCorrectionId();
        correction.image = {std::filesystem::u8path(entry.at("source").get<std::string>()),
                            entry.value("frame", std::size_t{0})};
        const auto &page = entry.at("page");
        correction.page = page.is_null() ? kWholeImage : page.get<std::size_t>();
        auto copy = std::make_shared<SettingsCopy>();
        const auto operation = entry.value("operation", std::string("copy_settings"));
        copy->operation = operation == "correct_again" ? SettingsCopy::Operation::CorrectAgain
                          : operation == "reset_control_points"
                              ? SettingsCopy::Operation::ResetControlPoints
                              : SettingsCopy::Operation::CopySettings;
        copy->import = entry.value("import", false);
        copy->delete_boundary = entry.value("delete_boundary", false);
        for (const auto &name : entry.value("copied", nlohmann::json::array())) {
            const auto &names = copiedSettingNames();
            const auto found = std::find(names.begin(), names.end(), name.get<std::string>());
            if (found != names.end())
                copy->copied[static_cast<std::size_t>(found - names.begin())] = true;
        }
        const auto saved_analysis = entry.value("analysis", nlohmann::json::object());
        if (copy->copied[copy_setting::Music] && !saved_analysis.contains("correction"))
            copy->copied[copy_setting::CorrectionType] = true;
        copy->analysis = draftAnalysis(settingsFromJson(saved_analysis));
        copy->crop_mode = savedCropMode(entry.value("crop_mode", 0));
        copy->rendering.extra_crop_margin = entry.value("crop_margin", 0);
        copy->rendering.crop_background =
            entry.value("crop_background", copy->rendering.crop_background);
        copy->rendering.quarter_turns = entry.value("rotation", 0);
        copy->rendering.scale = entry.value("scale", 1.);
        copy->rendering.height = entry.value("height", 1.);
        if (entry.contains("width") && entry.at("width").is_number_integer())
            copy->rendering.width = entry.at("width").get<int>();
        if (correction.page == kWholeImage && entry.contains("chosen"))
            copy->chosen[correction.image] = entry.at("chosen").get<std::set<std::size_t>>();
        if (!(copy->rendering.scale > 0) || !(copy->rendering.height > 0))
            return std::nullopt;
        correction.copy = std::move(copy);
        return correction;
    } catch (const std::exception &) {
        return std::nullopt;
    }
}
} // namespace dewarper::gui
