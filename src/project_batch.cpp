#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "dewarper/project_batch.hpp"
#include "dewarper/export_policy.hpp"
#include "output_names.hpp"
#include "page_boundary.hpp"
#include "parallel.hpp"
#include "pipeline_internal.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cwctype>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <set>
#include <system_error>
#include <thread>

namespace dewarper {
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {
bool parseDouble(const std::string &text, double &value) {
    const char *begin = text.c_str();
    char *end = nullptr;
    errno = 0;
    const double parsed = std::strtod(begin, &end);
    if (end == begin || *end || errno == ERANGE)
        return false;
    value = parsed;
    return true;
}
std::string trimmed(const std::string &text) {
    const auto first = text.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string::npos)
        return {};
    return text.substr(first, text.find_last_not_of(" \t\n\r\f\v") - first + 1);
}
void createExportFolder(const fs::path &folder) {
    try {
        fs::create_directories(folder);
    } catch (const fs::filesystem_error &error) {
        throwWriteError(error, folder.parent_path());
    }
}
void applyPendingRendering(RenderOptions &rendering, const PendingImage &image) {
    if (image.crop_mode && *image.crop_mode != 3)
        rendering.crop = cropModeName(*image.crop_mode);
    else if (image.automatic_crop_mode)
        rendering.crop = cropModeName(*image.automatic_crop_mode);
    if (image.extra_crop_margin)
        rendering.extra_crop_margin = *image.extra_crop_margin;
    if (image.crop_background)
        rendering.crop_background = *image.crop_background;
    if (image.export_geometry)
        image.export_geometry->apply(rendering);
}
} // namespace

RenderOptions importDefaultsRendering(const json &defaults, const RenderOptions &fallback) {
    RenderOptions rendering;
    rendering.height = defaults.value("height", fallback.height);
    rendering.scale = defaults.value("scale", fallback.scale);
    if (!defaults.contains("width"))
        rendering.width = fallback.width;
    else if (const int width = defaults.value("width", 0))
        rendering.width = width;
    rendering.diagnostic = defaults.value("diagnostic", fallback.diagnostic);
    rendering.crop = savedCrop(defaults.value("crop", fallback.crop));
    rendering.extra_crop_margin = defaults.value("extra_crop_margin", fallback.extra_crop_margin);
    rendering.crop_background = defaults.value("crop_background", fallback.crop_background);
    if (!validCropBackground(rendering.crop_background))
        rendering.crop_background = fallback.crop_background;
    return rendering;
}

int detail::savedOrientation(const json &saved, int fallback) {
    const int choice = saved.contains("detect_orientation")
                           ? (saved.at("detect_orientation").get<bool>() ? 0 : 1)
                           : saved.value("orientation", fallback);
    return choice >= 0 && choice <= 4 ? choice : fallback;
}

SourceKey sourceKey(const Document &document) {
    return {document.source_path, document.source_frame};
}

json settingsJson(const SettingsDraft &draft) {
    json entry = {{"pages", draft.pages},
                  {"correction", draft.correction},
                  {"music", draft.music},
                  {"crinkles", draft.crinkles},
                  {"orientation", draft.orientation},
                  {"analysis_size", draft.analysis_size},
                  {"height", draft.height},
                  {"scale", draft.scale},
                  {"width", draft.width},
                  {"diagnostic", draft.diagnostic}};
    if (draft.pages == kManualPages)
        entry["page_boundary"] = detail::boundaryJson(draft.boundary);
    return entry;
}

SettingsDraft settingsFromJson(const json &entry, const SettingsDraft &defaults) {
    SettingsDraft draft;
    draft.pages = entry.value("pages", defaults.pages);
    if (draft.pages == kManualPages && entry.contains("page_boundary"))
        draft.boundary = detail::boundaryFromJson(entry.at("page_boundary"));
    draft.correction = entry.value("correction", defaults.correction);
    draft.music = entry.value("music", defaults.music);
    if (draft.music == kUncorrectedContent) {
        draft.correction = static_cast<int>(Correction::None);
        draft.music = 0;
    }
    draft.crinkles = entry.value("crinkles", defaults.crinkles);
    draft.orientation = detail::savedOrientation(entry, defaults.orientation);
    const auto numberText = [&](const char *key, const std::string &fallback) {
        if (!entry.contains(key))
            return fallback;
        const auto &value = entry.at(key);
        if (value.is_string())
            return value.get<std::string>();
        if (value.is_number_float()) {
            const double number = value.get<double>();
            if (std::isfinite(number) && number == std::floor(number) && std::abs(number) < 1e15)
                return std::to_string(static_cast<long long>(number));
        }
        return value.dump();
    };
    draft.analysis_size = numberText("analysis_size", defaults.analysis_size);
    draft.height = numberText("height", defaults.height);
    draft.scale = numberText("scale", defaults.scale);
    draft.width = numberText("width", defaults.width);
    if (entry.contains("width") && entry.at("width").is_number() && entry.at("width") == 0)
        draft.width.clear();
    draft.diagnostic = entry.value("diagnostic", defaults.diagnostic);
    return draft;
}

SettingsDraft settingsDraftOf(const AnalysisOptions &analysis, const RenderOptions &rendering) {
    const auto choice = [](const std::optional<bool> &flag) { return flag ? (*flag ? 1 : 2) : 0; };
    auto draft = settingsFromJson(
        {{"pages", pagesChoice(analysis)},
         {"correction", correctionChoice(analysis)},
         {"music", contentChoice(analysis)},
         {"crinkles", choice(analysis.crinkled)},
         {"analysis_size", analysis.analysis_size},
         {"orientation", orientationChoice(analysis)},
         {"height", rendering.height},
         {"scale", rendering.scale},
         {"diagnostic", rendering.diagnostic},
         {"width", rendering.width ? std::to_string(*rendering.width) : std::string{}}});
    draft.boundary = analysis.boundary.value_or(PageBoundary{});
    return draft;
}

SettingsDraft importDefaultsDraft(const json &gui_state, const SettingsDraft &defaults) {
    auto recorded = gui_state.value("import_defaults", json::object());
    if (recorded.contains("crinkled"))
        recorded["crinkles"] = recorded.at("crinkled");
    if (recorded.contains("width")) {
        const auto width = recorded.value("width", 0);
        recorded["width"] = width ? std::to_string(width) : std::string{};
    }
    return settingsFromJson(recorded, defaults);
}

std::optional<int> wholeNumber(const std::string &text) {
    const auto digits = trimmed(text);
    if (digits.empty() ||
        !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; }))
        return std::nullopt;
    long long value = 0;
    for (const char digit : digits) {
        value = value * 10 + (digit - '0');
        if (value > std::numeric_limits<int>::max())
            return std::numeric_limits<int>::max();
    }
    return static_cast<int>(value);
}

AnalysisOptions draftAnalysis(const SettingsDraft &draft) {
    AnalysisOptions options;
    setPagesChoice(options, draft.pages, draft.boundary);
    setCorrectionChoice(options, draft.correction);
    setContentChoice(options, draft.music);
    if (draft.crinkles)
        options.crinkled = draft.crinkles == 1;
    const auto size = wholeNumber(draft.analysis_size);
    if (!size || *size < 512)
        throw Error("The maximum analysis dimension must be at least 512.");
    options.analysis_size = *size;
    setOrientationChoice(options, draft.orientation);
    return options;
}

RenderOptions draftRendering(const SettingsDraft &draft, const std::string &crop,
                             int extra_crop_margin, const std::string &crop_background) {
    RenderOptions options;
    const auto ratio = [](const std::string &text, const char *refusal) {
        double value = 0.;
        if (!parseDouble(text, value) || !std::isfinite(value) || value <= 0)
            throw Error(Message::fromTable(refusal));
        return value;
    };
    options.height = ratio(draft.height, N_("Height ratio must be a number greater than 0."));
    options.scale = ratio(draft.scale, N_("Output scale must be a number greater than 0."));
    options.diagnostic = draft.diagnostic;
    options.crop = crop;
    options.extra_crop_margin = extra_crop_margin;
    options.crop_background = crop_background;
    const auto width = trimmed(draft.width);
    if (!width.empty()) {
        const auto value = wholeNumber(width);
        if (!value || *value < 8)
            throw Error("Output width must be a whole number of at least 8, or blank.");
        options.width = *value;
    }
    return options;
}

ExportGeometry exportGeometry(const RenderOptions &rendering) {
    return {rendering.scale, rendering.height, rendering.width, rendering.quarter_turns};
}

json pendingImageJson(const PendingImage &image) {
    json entry = {{"source", image.source.generic_u8string()},
                  {"frame", image.frame},
                  {"frame_count", image.frame_count},
                  {"inspected", image.inspected},
                  {"enabled", image.enabled}};
    if (image.crop_mode)
        entry["crop_mode"] = *image.crop_mode;
    if (image.automatic_crop_mode)
        entry["automatic_crop_mode"] = *image.automatic_crop_mode;
    if (image.extra_crop_margin)
        entry["extra_crop_margin"] = *image.extra_crop_margin;
    if (image.crop_background)
        entry["crop_background"] = *image.crop_background;
    if (image.export_geometry) {
        const auto &geometry = *image.export_geometry;
        entry["export_geometry"] = {{"scale", geometry.scale},
                                    {"height", geometry.height},
                                    {"width", geometry.width.value_or(0)},
                                    {"quarter_turns", geometry.quarter_turns}};
    }
    if (image.applied_settings)
        entry["settings"] = settingsJson(*image.applied_settings);
    if (image.draft)
        entry["draft"] = settingsJson(*image.draft);
    return entry;
}

PendingImage pendingImageFromJson(const json &entry, const SettingDefaults &defaults) {
    PendingImage image;
    image.source = fs::u8path(entry.at("source").get<std::string>());
    image.frame = entry.value("frame", std::size_t{0});
    image.frame_count = entry.value("frame_count", std::size_t{1});
    image.inspected = entry.value("inspected", false);
    image.enabled = entry.value("enabled", true);
    const auto automatic = [](int mode) { return mode == 0 || *cropModeName(mode) != '\0'; };
    if (entry.contains("crop_mode")) {
        const int mode = savedCropMode(entry.at("crop_mode").get<int>());
        if (!automatic(mode) && mode != 3)
            throw Error("Invalid pending crop mode.");
        image.crop_mode = mode;
    }
    if (entry.contains("automatic_crop_mode")) {
        const int mode = savedCropMode(entry.at("automatic_crop_mode").get<int>());
        if (!automatic(mode))
            throw Error("Invalid pending automatic crop mode.");
        image.automatic_crop_mode = mode;
    }
    if (entry.contains("extra_crop_margin"))
        image.extra_crop_margin = entry.at("extra_crop_margin").get<int>();
    if (entry.contains("crop_background")) {
        auto background = entry.at("crop_background").get<std::string>();
        if (!validCropBackground(background))
            throw Error("Invalid pending crop background.");
        image.crop_background = std::move(background);
    }
    if (entry.contains("export_geometry")) {
        const auto &value = entry.at("export_geometry");
        const auto &fallback = defaults.rendering;
        ExportGeometry geometry;
        geometry.scale = value.value("scale", fallback.scale);
        geometry.height = value.value("height", fallback.height);
        const int width =
            value.contains("width") ? value.value("width", 0) : fallback.width.value_or(0);
        if (width)
            geometry.width = width;
        geometry.quarter_turns = (value.value("quarter_turns", fallback.quarter_turns) % 4 + 4) % 4;
        if (!std::isfinite(geometry.scale) || geometry.scale <= 0 ||
            !std::isfinite(geometry.height) || geometry.height <= 0 || (width && width < 8))
            throw Error("Invalid pending export geometry.");
        image.export_geometry = geometry;
    }
    if (entry.contains("settings") || entry.contains("draft")) {
        const auto draft_defaults = settingsDraftOf(defaults.analysis, defaults.rendering);
        if (entry.contains("settings"))
            image.applied_settings = settingsFromJson(entry.at("settings"), draft_defaults);
        if (entry.contains("draft"))
            image.draft = settingsFromJson(entry.at("draft"), draft_defaults);
    }
    return image;
}

void expandPendingImages(BatchProject &project, const std::vector<PendingImage> &listing) {
    std::vector<PendingImage> expanded;
    for (const auto &original : project.pending_images) {
        if (original.inspected) {
            expanded.push_back(original);
            continue;
        }
        bool listed_source = false;
        for (const auto &listed : listing) {
            if (listed.source != original.source)
                continue;
            listed_source = true;
            PendingImage image = original;
            image.source = listed.source;
            image.frame = listed.frame;
            image.frame_count = listed.frame_count;
            image.inspection = listed.inspection;
            image.inspected = true;
            expanded.push_back(std::move(image));
        }
        if (!listed_source)
            expanded.push_back(original);
    }
    project.pending_images = std::move(expanded);
}

BatchProject::BatchProject(Project project, const SettingDefaults &defaults)
    : Project(std::move(project)) {
    if (!gui_state.contains("export_destination") && !output_directory.empty())
        gui_state["export_destination"] = static_cast<int>(ExportDestination::SelectedFolder);
    try {
        for (const auto &entry : gui_state.value("pending_images", json::array()))
            pending_images.push_back(pendingImageFromJson(entry, defaults));
    } catch (const json::exception &) {
        throw InvalidProject(Message("Project file appears invalid."));
    }
    const auto modes = gui_state.find("custom_crop_modes");
    if (modes == gui_state.end())
        return;
    const auto custom = [&](const ProjectImage &identity, std::size_t page) {
        const auto found =
            modes->is_object() ? modes->find(cropModeKey(identity, page)) : modes->end();
        return found != modes->end() && found->is_boolean() && found->get<bool>() &&
               !identity.document->pages[page].custom_crop_active;
    };
    const auto migrate = [&](PageModeState &state) {
        if (!state.document)
            return;
        const ProjectImage identity(state.document);
        std::shared_ptr<Document> migrated;
        for (std::size_t page = 0; page < state.document->pages.size(); ++page) {
            if (!custom(identity, page))
                continue;
            if (!migrated) {
                migrated = std::make_shared<Document>(*state.document);
                state.page_rendering.resize(migrated->pages.size(), state.rendering);
            }
            migrated->pages[page].custom_crop_active = true;
            auto &rendering = state.page_rendering[page];
            if (rendering.crop.empty())
                rendering.crop = defaults.rendering.crop;
        }
        if (migrated)
            state.document = std::move(migrated);
    };
    for (auto &image : images) {
        migrate(image);
        for (auto *mode : {&image.one_page, &image.two_page, &image.manual_pages})
            if (*mode)
                migrate(**mode);
    }
    gui_state.erase(modes);
}

void BatchProject::storePendingImages() {
    auto pending = json::array();
    for (const auto &image : pending_images)
        pending.push_back(pendingImageJson(image));
    gui_state["pending_images"] = std::move(pending);
}

void initializeProjectDefaults(BatchProject &project, const ProjectDefaults &defaults) {
    auto &gui_state = project.gui_state;
    if (!gui_state.contains("export_destination"))
        gui_state["export_destination"] = static_cast<int>(defaults.destination);
    if (!gui_state.contains("overwrite_existing"))
        gui_state["overwrite_existing"] = defaults.overwrite_existing;
    if (!gui_state.contains("export_despite_warnings"))
        gui_state["export_despite_warnings"] = defaults.export_despite_warnings;
    const auto &analysis = defaults.analysis;
    const auto &rendering = defaults.rendering;
    const json values = {{"pages", analysis.page_count.value_or(0)},
                         {"correction", correctionChoice(analysis)},
                         {"music", contentChoice(analysis)},
                         {"crinkled", analysis.crinkled ? (*analysis.crinkled ? 1 : 2) : 0},
                         {"analysis_size", analysis.analysis_size},
                         {"orientation", orientationChoice(analysis)},
                         {"height", rendering.height},
                         {"scale", rendering.scale},
                         {"width", rendering.width.value_or(0)},
                         {"diagnostic", rendering.diagnostic},
                         {"crop", rendering.crop},
                         {"extra_crop_margin", rendering.extra_crop_margin},
                         {"crop_background", rendering.crop_background}};
    const bool first =
        !gui_state.contains("import_defaults") || !gui_state.at("import_defaults").is_object();
    if (first)
        gui_state["import_defaults"] = json::object();
    auto &recorded = gui_state["import_defaults"];
    recorded["orientation"] = detail::savedOrientation(recorded, orientationChoice(analysis));
    recorded.erase("detect_orientation");
    if (recorded.value("music", 0) == kUncorrectedContent) {
        recorded["music"] = 0;
        recorded["correction"] = static_cast<int>(Correction::None);
    }
    for (const auto &[key, value] : values.items())
        if (!recorded.contains(key))
            recorded[key] = value;
    if (first && project.images.empty())
        project.diagnostics_directory = defaults.diagnostics_directory;
}

ImportSettings importSettings(const Project &project, const PendingImage &image) {
    const auto defaults = project.gui_state.value("import_defaults", json::object());
    const AnalysisOptions built_in;
    ImportSettings settings;
    auto &analysis = settings.analysis;
    if (const int pages = defaults.value("pages", built_in.page_count.value_or(0)))
        analysis.page_count = pages;
    setCorrectionChoice(analysis, defaults.value("correction", 0));
    setContentChoice(analysis, defaults.value("music", 0));
    if (const int crinkles = defaults.value("crinkled", 0))
        analysis.crinkled = crinkles == 1;
    analysis.analysis_size = defaults.value("analysis_size", built_in.analysis_size);
    setOrientationChoice(analysis, detail::savedOrientation(defaults, 0));
    settings.rendering = importDefaultsRendering(defaults);
    auto &rendering = settings.rendering;
    if (image.applied_settings) {
        analysis = draftAnalysis(*image.applied_settings);
        rendering = draftRendering(*image.applied_settings, rendering.crop,
                                   rendering.extra_crop_margin, rendering.crop_background);
    }
    applyPendingRendering(rendering, image);
    rendering.layer_crops = project.layer_crops;
    return settings;
}

ProjectImage correctImage(InputImage decoded, const SourceKey &source,
                          const ImportSettings &settings, const PipelineCallbacks &callbacks) {
    detail::readDecodedFingerprints(decoded, source.first);
    ProjectImage image(std::make_shared<Document>(openDocument(
        std::move(decoded), source.first, settings.analysis, callbacks, source.second)));
    releasePixels(*image.document);
    image.rendering = settings.rendering;
    return image;
}

int cropModeIndex(const std::string &crop) {
    return crop == "tight" ? 1 : crop == "loose" ? 2 : contentCrop(crop) ? 4 : 0;
}
const char *cropModeName(int mode) {
    return mode == 1 ? "tight" : mode == 2 ? "loose" : mode == 4 ? "content" : "";
}
bool cropReviewed(const Project &project, const std::string &key) {
    const auto reviewed = project.gui_state.find("reviewed_crops");
    if (reviewed == project.gui_state.end() || !reviewed->is_object())
        return false;
    const auto page = reviewed->find(key);
    return page != reviewed->end() && page->is_boolean() && page->get<bool>();
}
void markCropReviewed(Project &project, const std::string &key) {
    auto &reviewed = project.gui_state["reviewed_crops"];
    if (!reviewed.is_object())
        reviewed = json::object();
    reviewed[key] = true;
}
std::string cropModeKey(const ProjectImage &image, std::size_t page) {
    return json::array({image.document->source_path.generic_u8string(),
                        image.document->source_frame, pageMode(*image.document), page})
        .dump();
}
CropSettings pageCrop(const ProjectImage &image, std::size_t page) {
    const auto &rendering = image.renderOptions(page);
    const auto &fit = image.document->pages.at(page);
    return {cropModeIndex(rendering.crop), fit.custom_crop_active, fit.custom_crop,
            rendering.extra_crop_margin, rendering.crop_background};
}
void applyPageCrop(PageModeState &image, std::size_t page, const CropSettings &crop) {
    image.document = std::make_shared<Document>(*image.document);
    setCustomCrop(*image.document, page, crop.bounds);
    image.document->pages.at(page).custom_crop_active = crop.custom;
    if (image.page_rendering.size() < image.document->pages.size())
        image.page_rendering.resize(image.document->pages.size(), image.rendering);
    auto &rendering = image.page_rendering.at(page);
    rendering.crop = cropModeName(crop.automatic);
    rendering.extra_crop_margin = crop.extra_crop_margin;
    rendering.crop_background = crop.background;
}

bool mergeCorrectedImage(BatchProject &project, const ProjectImage &corrected,
                         const std::optional<SettingsDraft> &applied_settings) {
    const auto source = sourceKey(*corrected.document);
    const auto pending =
        std::find_if(project.pending_images.begin(), project.pending_images.end(),
                     [&](const PendingImage &image) { return image.key() == source; });
    if (pending == project.pending_images.end())
        return false;
    if (std::any_of(project.images.begin(), project.images.end(), [&](const ProjectImage &image) {
            return sourceKey(*image.document) == source;
        }))
        return false;
    const auto as_json = [](const std::optional<SettingsDraft> &draft) {
        return draft ? settingsJson(*draft) : json(nullptr);
    };
    if (as_json(pending->applied_settings) != as_json(applied_settings))
        return false;
    project.images.push_back(corrected);
    auto &image = project.images.back();
    setLayerCrops(image, project.layer_crops);
    if (pending->frame_count < image.document->source_frame_count)
        image.document->source_listed_frames = pending->frame_count;
    for (const char *records : {"processing_warnings", "reviewed_crops"}) {
        const auto stored = project.gui_state.find(records);
        if (stored != project.gui_state.end() && stored->is_object())
            for (std::size_t page = 0; page < image.document->pages.size(); ++page)
                stored->erase(cropModeKey(image, page));
    }
    if (pending->crop_mode || pending->automatic_crop_mode || pending->extra_crop_margin ||
        pending->crop_background || pending->export_geometry) {
        for (std::size_t page = 0; page < image.document->pages.size(); ++page)
            applyPendingRendering(image.renderOptions(page), *pending);
    }
    if (!pending->enabled) {
        for (std::size_t page = 0; page < image.document->pages.size(); ++page)
            image.setPageEnabled(page, false);
    }
    const bool custom_default =
        project.gui_state.value("import_defaults", json::object()).value("custom_crop", false);
    if (pending->crop_mode || custom_default) {
        for (std::size_t page = 0; page < image.document->pages.size(); ++page) {
            auto crop = pageCrop(image, page);
            crop.custom = pending->crop_mode ? *pending->crop_mode == 3 : custom_default;
            crop.bounds.reset();
            applyPageCrop(image, page, crop);
        }
    }
    project.pending_images.erase(pending);
    return true;
}

std::vector<std::size_t> sortProjectImages(BatchProject &project) {
    std::vector<std::wstring> names;
    names.reserve(project.images.size());
    for (const auto &image : project.images) {
        auto text = image.document->source_path.filename().wstring();
        for (auto &character : text)
            character = static_cast<wchar_t>(std::towlower(static_cast<wint_t>(character)));
        names.push_back(std::move(text));
    }
    std::vector<std::size_t> order(project.images.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
        if (names[left] != names[right])
            return names[left] < names[right];
        return project.images[left].document->source_frame <
               project.images[right].document->source_frame;
    });
    std::vector<std::size_t> new_index(order.size());
    std::vector<ProjectImage> sorted;
    sorted.reserve(order.size());
    for (std::size_t index = 0; index < order.size(); ++index) {
        new_index[order[index]] = index;
        sorted.push_back(std::move(project.images[order[index]]));
    }
    project.images = std::move(sorted);
    if (project.active_image < new_index.size())
        project.active_image = new_index[project.active_image];
    return new_index;
}

Message notAnImageWarning(const fs::path &file) {
    return Message("%s did not load as an image file. Skipping.", file.u8string());
}

Corrections correctPendingImages(BatchProject &project, int jobs, bool skip_non_images,
                                 bool ignore_thumbnails, const PipelineCallbacks &given) {
    std::mutex callback_mutex;
    const auto callbacks = detail::serializedCallbacks(given, callback_mutex);
    const auto warn = [&](const Message &message) {
        if (callbacks.warning)
            callbacks.warning(message);
    };
    std::atomic<std::size_t> problems{0}, skipped{0};
    std::set<SourceKey> left_out;
    std::mutex left_out_mutex;
    const auto skipImage = [&](const fs::path &source, std::size_t frame,
                               const std::exception &error, const std::string &name) {
        if (dynamic_cast<const NotAnImage *>(&error)) {
            warn(notAnImageWarning(source));
        } else {
            warn(describe(error).about(name));
            ++problems;
            ++skipped;
        }
        std::lock_guard<std::mutex> lock(left_out_mutex);
        left_out.insert({source, frame});
    };
    std::vector<PendingImage> listing;
    std::map<fs::path, std::shared_ptr<const SourceInspection>> inspections;
    for (const auto &pending : project.pending_images) {
        if (pending.inspected)
            continue;
        detail::checkCancelled(callbacks);
        try {
            const auto inspected = inspectImageSource(pending.source, ignore_thumbnails);
            inspections[pending.source] = inspected;
            const auto &frames = inspected->frames();
            for (const auto frame : frames) {
                auto &listed = listing.emplace_back();
                listed.source = pending.source;
                listed.frame = frame;
                listed.frame_count = frames.size();
                listed.inspected = true;
            }
        } catch (const std::exception &error) {
            const auto name = pending.source.filename().u8string();
            if (skip_non_images)
                skipImage(pending.source, pending.frame, error, name);
            else
                warn(describe(error).about(name));
        }
    }
    expandPendingImages(project, listing);
    for (auto &pending : project.pending_images)
        if (const auto found = inspections.find(pending.source); found != inspections.end())
            pending.inspection = found->second;
    std::vector<PendingImage> waiting;
    for (const auto &pending : project.pending_images)
        if (pending.inspected && !left_out.count(pending.key()))
            waiting.push_back(pending);
    std::vector<std::optional<ProjectImage>> corrected(waiting.size());
    forEachConcurrently(waiting.size(), jobs, [&](std::size_t i) {
        const auto &pending = waiting[i];
        const auto name = pending.frame_count > 1
                              ? Message("%s (TIFF page %zu)", pending.source.filename().u8string(),
                                        pending.frame + 1)
                                    .text()
                              : pending.source.filename().u8string();
        PipelineCallbacks scoped;
        scoped.cancelled = callbacks.cancelled;
        scoped.warning = [&](const Message &message) { warn(message.about(name)); };
        std::optional<InputImage> decoded;
        ImportSettings settings;
        try {
            settings = importSettings(project, pending);
            decoded = readImage(pending.source, pending.frame, settings.analysis.orientation,
                                pending.inspection.get(), [&] { detail::checkCancelled(scoped); });
        } catch (const OperationCancelled &) {
            throw;
        } catch (const std::exception &error) {
            if (skip_non_images)
                skipImage(pending.source, pending.frame, error, name);
            else {
                warn(describe(error).about(name));
                ++problems;
            }
            return;
        }
        try {
            detail::progress(callbacks, Message("Correcting %s…", name));
            corrected[i] = correctImage(std::move(*decoded), pending.key(), settings, scoped);
        } catch (const OperationCancelled &) {
            throw;
        } catch (const std::exception &error) {
            warn(describe(error).about(name));
            ++problems;
        }
    });
    project.pending_images.erase(
        std::remove_if(project.pending_images.begin(), project.pending_images.end(),
                       [&](const PendingImage &pending) { return left_out.count(pending.key()); }),
        project.pending_images.end());
    for (std::size_t i = 0; i < waiting.size(); ++i)
        if (corrected[i])
            mergeCorrectedImage(project, *corrected[i], waiting[i].applied_settings);
    sortProjectImages(project);
    return {problems.load(), skipped.load()};
}

ProjectImage unwarpedExportImage(const Document &source, std::size_t page,
                                 RenderOptions rendering) {
    auto document = std::make_shared<Document>(source);
    const auto size = analysisSize(*document);
    PageModel model(cv::Matx33d::eye(), {0, 0, 1}, 1, {size.width * .5, size.height * .5}, 0, 0, 1);
    model.music_bounds = {-size.width * .5, -size.height * .5, size.width * .5 - 1,
                          size.height * .5 - 1};
    model.diagnostics = {{"mode", "passthrough"}, {"geometry", "identity"}};
    document->assessment["action"] = "passthrough";
    document->assessment["reason"] = "export_recovery";
    if (source.pages.size() > 1) {
        const auto &diagnostics = source.pages.at(page).model.diagnostics;
        if (!diagnostics.contains("source_region"))
            throw Error("No reliable page region for unwarped recovery");
        const auto &region = diagnostics.at("source_region");
        model.music_bounds = {region.at(0).get<double>() - size.width * .5,
                              region.at(1).get<double>() - size.height * .5,
                              region.at(2).get<double>() - size.width * .5,
                              region.at(3).get<double>() - size.height * .5};
        PageResult side;
        side.model = model;
        side.custom_crop = model.music_bounds;
        side.custom_crop_active = true;
        document->pages = {std::move(side)};
    } else {
        PageResult whole;
        whole.model = model;
        document->pages = {std::move(whole)};
    }
    return ProjectImage(document, rendering);
}

void exportUnprocessedTiff(const InputImage &source, const fs::path &target,
                           const PipelineCallbacks &callbacks, ExportNames &names) {
    const OutputStage stage(target.parent_path(), OutputStage::Export);
    const auto staged = stage.path() / target.filename();
    const auto &pixels = source.bgr;
    writeTiffRowsUnpublished(
        staged, pixels.size(), source.metadata,
        [&](int row, int count) { return pixels.rowRange(row, row + count); }, pixels.channels());
    exportCheckCancelled(callbacks);
    names.publish(staged, target);
}

namespace {
constexpr int export_attempts = 7, unwarped_attempt = 6;

bool endsExport(const std::exception &error) {
    return dynamic_cast<const OperationCancelled *>(&error) ||
           dynamic_cast<const WriteError *>(&error) || dynamic_cast<const ExportTooLarge *>(&error);
}

std::optional<ProjectImage> attemptImage(const ProjectImage &image, std::size_t page, int attempt) {
    auto rendering = image.renderOptions(page);
    if (attempt >= unwarped_attempt) {
        rendering.diagnostic = false;
        if (image.document->pages[page].custom_crop_active)
            rendering.crop.clear();
        if (rendering.crop.empty() && image.document->pages.size() == 1 && rendering.scale == 1. &&
            rendering.height == 1. && !rendering.width && rendering.quarter_turns % 4 == 0)
            return std::nullopt;
        return unwarpedExportImage(*image.document, page, rendering);
    }
    ProjectImage candidate = image;
    candidate.document = std::make_shared<Document>(*image.document);
    candidate.page_enabled.assign(image.document->pages.size(), false);
    candidate.setPageEnabled(page, true);
    auto &fit = candidate.document->pages[page];
    if (attempt >= 2)
        rendering.diagnostic = false;
    if (attempt == 3) {
        rendering.crop.clear();
        fit.custom_crop.reset();
        fit.custom_crop_active = false;
        rendering.extra_crop_margin = 0;
    }
    if (attempt >= 4) {
        rendering.scale = 1.;
        rendering.height = 1.;
        rendering.width.reset();
    }
    if (attempt == 5)
        fit.controls.clear();
    candidate.renderOptions(page) = rendering;
    return candidate;
}

void publishPage(std::vector<ExportedPage> results, const std::vector<Message> &warnings,
                 const fs::path &folder, const fs::path &source, ExportNames &names,
                 ExportOutcome &outcome, ExportPageOutcome &page,
                 std::vector<ExportedPage> &exported) {
    for (const auto &result : results)
        if (sameFile(folder / result.output.filename(), source))
            throw Error("Input and output must be different files");
    for (auto &result : results) {
        const auto target = folder / result.output.filename();
        names.publish(result.output, target);
        outcome.files.push_back(target);
        page.files.push_back(target);
        result.output = target;
        result.warnings.insert(result.warnings.end(), warnings.begin(), warnings.end());
        exported.push_back(std::move(result));
    }
}
} // namespace

std::vector<ExportedPage> exportWithRecovery(const ProjectImage &image, const fs::path &destination,
                                             const fs::path &diagnostics,
                                             const fs::path &original_copy, bool allow_warnings,
                                             const std::vector<std::string> &prior_warnings,
                                             ExportNames &names, ExportOutcome &outcome,
                                             const PipelineCallbacks &given,
                                             const std::set<std::size_t> &reviewed_crops) {
    std::mutex callback_mutex;
    const auto callbacks = detail::serializedCallbacks(given, callback_mutex);
    exportCheckCancelled(callbacks);
    outcome.pages.clear();
    for (std::size_t page = 0; page < image.document->pages.size(); ++page)
        if (image.pageEnabled(page))
            outcome.pages.push_back(
                {page, ExportPageOutcome::Status::Failed, {}, Message("Not exported")});
    if (!allow_warnings && !prior_warnings.empty()) {
        exportWarning(callbacks, Message("Skipped export: processing warnings remain. Enable "
                                         "exporting despite warnings to override."));
        return {};
    }
    const auto folder = destination.parent_path();
    std::vector<ExportedPage> exported;
    bool needs_original = false;
    fs::path diagnostics_folder;
    std::vector<std::size_t> later_pages;
    for (std::size_t k = 1; k < outcome.pages.size(); ++k)
        later_pages.push_back(outcome.pages[k].page);
    std::atomic<bool> ended{false};
    PipelineCallbacks planning;
    planning.cancelled = [&] {
        return ended.load() || (callbacks.cancelled && callbacks.cancelled());
    };
    detail::runIsolated([&] {
        detail::TasksBeside beside;
        const struct End {
            std::atomic<bool> &ended;
            detail::TasksBeside &beside;
            ~End() {
                ended = true;
                beside.wait();
            }
        } end{ended, beside};
        if (!later_pages.empty())
            beside.run([&] {
                for (const auto page : later_pages)
                    try {
                        (void)planCanvas(*image.document, page, image.renderOptions(page),
                                         planning);
                    } catch (...) {
                    }
            });
        for (auto &page_outcome : outcome.pages) {
            const auto page = page_outcome.page;
            bool completed = false;
            const bool crop_reviewed = reviewed_crops.count(page) != 0;
            std::set<std::string> reported;
            const auto warn = [&](const Message &message) {
                if (reported.insert(message.englishLine()).second)
                    exportWarning(callbacks, message);
            };
            const int attempts = allow_warnings ? export_attempts : 1;
            int source_retries = 0;
            for (int attempt = 0; attempt < attempts; ++attempt) {
                exportCheckCancelled(callbacks);
                try {
                    const auto candidate = attemptImage(image, page, attempt);
                    if (!candidate)
                        break;
                    const bool unwarped_side =
                        attempt >= unwarped_attempt && image.document->pages.size() == 2;
                    const auto staged_name =
                        detail::pageOutputPath(destination, unwarped_side, page).filename();
                    const bool supplement = attempt == 0 && !diagnostics.empty();
                    const OutputStage stage(folder, OutputStage::Export);
                    auto attempt_callbacks = callbacks;
                    std::vector<Message> warnings;
                    attempt_callbacks.warning = [&](const Message &message) {
                        if (crop_reviewed && isCropReviewWarning(message.english()))
                            return;
                        warnings.push_back(message);
                        if (!allow_warnings)
                            throw Error(message);
                    };
                    auto results =
                        exportProjectImage(*candidate, stage.path() / staged_name,
                                           supplement ? stage.path() / "diagnostics" : fs::path{},
                                           attempt_callbacks, folder);
                    exportCheckCancelled(callbacks);
                    if (supplement) {
                        try {
                            if (diagnostics_folder.empty()) {
                                if (diagnostics.has_parent_path())
                                    createExportFolder(diagnostics.parent_path());
                                diagnostics_folder = uniqueOutputDirectory(diagnostics);
                            }
                            auto target = diagnostics_folder;
                            if (image.document->pages.size() > 1)
                                target /= "page-" + std::to_string(page + 1);
                            fs::create_directories(target);
                            publishDiagnostics(stage.path() / "diagnostics", target);
                        } catch (const std::exception &error) {
                            if (!allow_warnings)
                                throw;
                            warn(Message("Supplementary diagnostics failed: %s", describe(error)));
                        }
                    }
                    publishPage(std::move(results), warnings, folder, image.document->source_path,
                                names, outcome, page_outcome, exported);
                    for (const auto &message : warnings)
                        warn(message);
                    if (attempt > 0)
                        warn(Message("Exported page %zu with the available processing steps.",
                                     page + 1));
                    page_outcome.status = attempt ? ExportPageOutcome::Status::Recovered
                                                  : ExportPageOutcome::Status::Written;
                    page_outcome.message =
                        attempt ? Message("Exported with reduced processing") : Message();
                    completed = true;
                    break;
                } catch (const std::exception &error) {
                    if (dynamic_cast<const SourceChanged *>(&error) && source_retries < 2) {
                        ++source_retries;
                        std::this_thread::sleep_for(
                            std::chrono::milliseconds(500 * source_retries));
                        --attempt;
                        continue;
                    }
                    page_outcome.message = dynamic_cast<const OperationCancelled *>(&error)
                                               ? Message("Canceled")
                                               : describe(error);
                    if (endsExport(error))
                        throw;
                    warn(Message("Page %zu: %s", page + 1, describe(error)));
                }
            }
            if (!completed && allow_warnings)
                needs_original = true;
        }
    });
    if (needs_original) {
        exportCheckCancelled(callbacks);
        if (sameFile(original_copy, image.document->source_path))
            throw Error("Input and original-copy output must be different files");
        exportUnprocessedTiff(sourceImage(*image.document), original_copy, callbacks, names);
        outcome.files.push_back(original_copy);
        for (auto &page : outcome.pages)
            if (page.status == ExportPageOutcome::Status::Failed) {
                page.status = ExportPageOutcome::Status::Recovered;
                page.files.push_back(original_copy);
                page.message = Message("Exported unprocessed original");
            }
        exported.push_back(
            {original_copy, "original", sourceSize(*image.document), "processing_failed", {}});
        exportWarning(callbacks, Message("Exported the unprocessed original as a TIFF for a page "
                                         "whose processing failed."));
    }
    return exported;
}

ExportDestination projectExportDestination(const Project &project) {
    const int choice = project.gui_state.value("export_destination", 0);
    if (choice < 0 || choice > 2)
        return ExportDestination::SourceSubfolder;
    return static_cast<ExportDestination>(choice);
}

fs::path exportDirectory(const Project &project, const Document &image) {
    const auto source_folder = fs::absolute(image.source_path).parent_path();
    switch (projectExportDestination(project)) {
    case ExportDestination::SourceFolder:
        return source_folder;
    case ExportDestination::SelectedFolder:
        if (project.output_directory.empty())
            throw Error("Choose an export folder first.");
        return fs::absolute(project.output_directory);
    case ExportDestination::SourceSubfolder:
        return source_folder / "dewarper_out";
    }
    throw std::runtime_error("Invalid export destination.");
}

fs::path imageOutputPath(const Document &document) {
    auto source = document.source_path;
    if (listedFrameCount(document) > 1)
        source =
            detail::withStemSuffix(source, ".page-" + std::to_string(document.source_frame + 1));
    return defaultOutputPath(source);
}

fs::path pageOutputPath(const fs::path &output, std::size_t pages, std::size_t page) {
    return detail::pageOutputPath(output, pages == 2, page);
}

fs::path originalOutputPath(const fs::path &output) {
    return detail::withStemSuffix(output, ".original");
}

std::vector<std::string> processingWarnings(const Project &project, const ProjectImage &image,
                                            std::size_t page) {
    const auto key = cropModeKey(image, page);
    auto warnings = [&] {
        const auto stored = project.gui_state.find("processing_warnings");
        if (stored != project.gui_state.end()) {
            const auto found = stored->find(key);
            if (found != stored->end())
                return found->get<std::vector<std::string>>();
        }
        return image.document->pages.at(page).model.diagnostics.value("processing_warnings",
                                                                      std::vector<std::string>{});
    }();
    if (cropReviewed(project, key))
        warnings.erase(
            std::remove_if(warnings.begin(), warnings.end(),
                           [](const std::string &warning) { return isCropReviewWarning(warning); }),
            warnings.end());
    return warnings;
}

ExportNames::ExportNames(const BatchProject &project, bool overwrite) : overwrite_(overwrite) {
    protectSources(project);
}

ExportNames::~ExportNames() {
    for (const auto &[folder, reservation] : reservations_) {
        std::error_code ignored;
        fs::remove_all(reservation, ignored);
    }
}

void ExportNames::protectSources(const BatchProject &project) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto protect = [&](const fs::path &source) {
        std::error_code error;
        reserved_.insert(identity(source, fs::symlink_status(source, error)));
        if (std::find(sources_.begin(), sources_.end(), source) == sources_.end())
            sources_.push_back(source);
    };
    for (const auto &image : project.images)
        protect(image.document->source_path);
    for (const auto &pending : project.pending_images)
        protect(pending.source);
}

fs::path ExportNames::identity(const fs::path &path, fs::file_status status) {
    if (fs::is_symlink(status))
        return comparablePath(path);
    const auto folder = path.has_parent_path() ? path.parent_path() : fs::path(".");
    auto found = folders_.find(folder);
    if (found == folders_.end())
        found = folders_.emplace(folder, comparablePath(folder)).first;
    return found->second / path.filename();
}

void ExportNames::publish(const fs::path &staged, const fs::path &target) {
    std::vector<fs::path> sources;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        sources = sources_;
    }
    if (!publishOutputFile(staged, target, overwrite_, sources))
        throw WriteError(
            WriteError::Reason::Other,
            Message("Another file now occupies the export destination: %s", target.u8string()));
}

fs::path ExportNames::reserve(const fs::path &wanted, const ProjectImage *image) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto folder =
        comparablePath(wanted.has_parent_path() ? wanted.parent_path() : fs::path("."));
    auto reservation = reservations_.find(folder);
    if (reservation == reservations_.end())
        reservation =
            reservations_.emplace(folder, uniqueOutputDirectory(folder / ".dewarper-reservations"))
                .first;
    for (std::size_t attempt = 0;; ++attempt) {
        const auto candidate = detail::numberedPath(wanted, attempt);
        std::vector<fs::path> paths{candidate};
        if (image && image->document->pages.size() == 2) {
            paths.clear();
            for (std::size_t page = 0; page < 2; ++page)
                if (image->pageEnabled(page))
                    paths.push_back(detail::pageOutputPath(candidate, true, page));
        }
        std::vector<fs::path> claims;
        bool taken = false;
        try {
            for (const auto &path : paths) {
                const auto status = fs::symlink_status(path);
                const auto held = fs::is_symlink(status) ? fs::status(path) : status;
                if (reserved_.count(identity(path, status)) ||
                    (fs::exists(status) && (!overwrite_ || !fs::is_regular_file(held))) ||
                    (fs::exists(held) &&
                     std::any_of(sources_.begin(), sources_.end(),
                                 [&](const auto &source) { return sameFile(path, source); }))) {
                    taken = true;
                    break;
                }
                const auto claim = reservation->second / path.filename();
                if (!fs::create_directory(claim)) {
                    taken = true;
                    break;
                }
                claims.push_back(claim);
            }
        } catch (...) {
            for (const auto &claim : claims) {
                std::error_code ignored;
                fs::remove(claim, ignored);
            }
            throw;
        }
        if (!taken)
            return candidate;
        for (const auto &claim : claims)
            fs::remove(claim);
    }
}

std::string ExportJob::name() const {
    return (image ? image->document->source_path : pending->source).filename().u8string();
}

ExportPlan planExport(const BatchProject &project,
                      const std::function<bool(const SourceKey &)> &included,
                      const PipelineCallbacks &callbacks, std::shared_ptr<ExportNames> names) {
    ExportPlan plan;
    plan.recover = project.gui_state.value("export_despite_warnings", false);
    plan.names = names ? std::move(names)
                       : std::make_shared<ExportNames>(
                             project, project.gui_state.value("overwrite_existing", false));
    plan.names->protectSources(project);
    std::set<fs::path> folders;
    const auto source_available = [&](const fs::path &source) {
        const auto check = checkSource(source);
        if (check.present())
            return true;
        exportWarning(callbacks,
                      (check.state == SourceCheck::State::Missing
                           ? Message("its source file is missing, so it was not exported.")
                           : Message("its source file could not be examined (%s), so it was not "
                                     "exported.",
                                     examinationReason(check.error)))
                          .about(source.filename().u8string()));
        ++plan.skipped;
        return false;
    };
    for (const auto &image : project.images) {
        const auto &source = *image.document;
        if (!included(sourceKey(source)))
            continue;
        bool enabled = false;
        for (std::size_t page = 0; page < source.pages.size(); ++page)
            enabled = enabled || image.pageEnabled(page);
        if (!enabled)
            continue;
        if (!source_available(source.source_path))
            continue;
        try {
            exportCheckCancelled(callbacks);
            const auto folder = exportDirectory(project, source);
            if (folders.insert(folder).second)
                createExportFolder(folder);
            ExportJob job;
            job.image = image;
            job.destination =
                plan.names->reserve(folder / imageOutputPath(source).filename(), &image);
            job.original = plan.names->reserve(originalOutputPath(job.destination));
            for (std::size_t page = 0; page < source.pages.size(); ++page) {
                if (!image.pageEnabled(page))
                    continue;
                for (const auto &warning : processingWarnings(project, image, page))
                    job.prior_warnings.push_back(warning);
                if (cropReviewed(project, cropModeKey(image, page)))
                    job.reviewed_crops.insert(page);
            }
            if (!project.diagnostics_directory.empty()) {
                auto name = source.source_path.filename().u8string();
                if (source.source_frame_count > 1)
                    name += ".page-" + std::to_string(source.source_frame + 1);
                job.diagnostics = project.diagnostics_directory / fs::u8path(name);
            }
            plan.jobs.push_back(std::move(job));
        } catch (const std::exception &error) {
            if (endsExport(error))
                throw;
            exportWarning(callbacks,
                          describe(error).about(source.source_path.filename().u8string()));
            ++plan.skipped;
        }
    }
    for (const auto &pending : project.pending_images) {
        if (!pending.enabled || !included(pending.key()))
            continue;
        if (!source_available(pending.source))
            continue;
        if (!plan.recover) {
            exportWarning(callbacks, Message("Skipped export: not corrected yet. Correct it first, "
                                             "or enable exporting despite warnings to override.")
                                         .about(pending.source.filename().u8string()));
            ++plan.skipped;
            continue;
        }
        ExportJob job;
        job.pending = pending;
        plan.jobs.push_back(std::move(job));
    }
    return plan;
}

namespace {
void exportPendingRecovery(const BatchProject &project, const ExportPlan &plan,
                           const PendingImage &pending, const PipelineCallbacks &callbacks,
                           const PipelineCallbacks &scoped, ExportOutcome &outcome) {
    Document source;
    source.source_path = pending.source;
    source.source_frame = pending.frame;
    source.source_frame_count = pending.frame_count;
    const auto folder = exportDirectory(project, source);
    createExportFolder(folder);
    const auto original = originalOutputPath(folder / imageOutputPath(source).filename());
    std::optional<fs::path> original_tiff;
    const auto originalTiff = [&] {
        if (!original_tiff)
            original_tiff = plan.names->reserve(original);
        return *original_tiff;
    };
    try {
        auto rendering =
            importDefaultsRendering(project.gui_state.value("import_defaults", json::object()));
        if (pending.applied_settings)
            rendering = draftRendering(*pending.applied_settings, rendering.crop,
                                       rendering.extra_crop_margin, rendering.crop_background);
        if (pending.crop_mode)
            rendering.crop = cropModeName(*pending.crop_mode);
        rendering.extra_crop_margin =
            pending.extra_crop_margin.value_or(rendering.extra_crop_margin);
        rendering.crop_background = pending.crop_background.value_or(rendering.crop_background);
        if (pending.export_geometry)
            pending.export_geometry->apply(rendering);
        rendering.layer_crops = project.layer_crops;
        rendering.gpu = plan.gpu;
        auto recovered =
            std::make_shared<Document>(openDocument(pending.source, {}, scoped, pending.frame));
        ProjectImage image(recovered, rendering);
        const auto destination =
            plan.names->reserve(folder / imageOutputPath(*recovered).filename(), &image);
        exportWithRecovery(image, destination, {}, originalTiff(), true, {}, *plan.names, outcome,
                           scoped);
        scoped.warning(Message("Exported available processing after an import failure."));
    } catch (const std::exception &error) {
        if (endsExport(error))
            throw;
        std::optional<InputImage> decoded;
        try {
            decoded = readImage(pending.source, pending.frame, std::nullopt, nullptr, [&] {
                if (callbacks.cancelled && callbacks.cancelled())
                    throw OperationCancelled();
            });
        } catch (const OperationCancelled &) {
            throw;
        } catch (const std::exception &) {
        }
        if (decoded) {
            exportUnprocessedTiff(*decoded, originalTiff(), callbacks, *plan.names);
            outcome.files.push_back(originalTiff());
            scoped.warning(
                Message("All processing failed; exported the unprocessed original as a TIFF."));
        } else {
            const bool first =
                std::none_of(plan.jobs.begin(), plan.jobs.end(), [&](const ExportJob &job) {
                    return job.pending && job.pending->source == pending.source &&
                           job.pending->frame < pending.frame;
                });
            if (!first) {
                scoped.warning(
                    Message("TIFF page %zu could not be decoded, so it was not exported.",
                            pending.frame + 1));
                return;
            }
            const auto copy = plan.names->reserve(
                fs::path(original).replace_extension(pending.source.extension()));
            const OutputStage stage(folder, OutputStage::Export);
            const auto temporary = stage.path() / copy.filename();
            const bool readable = std::ifstream(pending.source, std::ios::binary).is_open();
            try {
                fs::copy_file(pending.source, temporary);
            } catch (const fs::filesystem_error &error) {
                if (!readable)
                    throw;
                throwWriteError(error, folder);
            }
            exportCheckCancelled(callbacks);
            plan.names->publish(temporary, copy);
            outcome.files.push_back(copy);
            scoped.warning(Message("The original could not be decoded; exported an unchanged "
                                   "copy in its own format."));
        }
    }
}
} // namespace

ExportOutcome exportPlannedImage(const BatchProject &project, const ExportPlan &plan,
                                 const ExportJob &job, const PipelineCallbacks &callbacks) {
    auto scoped = callbacks;
    scoped.warning = [&](const Message &message) {
        exportWarning(callbacks, message.about(job.name()));
    };
    ExportOutcome outcome;
    try {
        exportCheckCancelled(callbacks);
        if (job.pending) {
            exportPendingRecovery(project, plan, *job.pending, callbacks, scoped, outcome);
            outcome.skipped = outcome.files.empty();
            return outcome;
        }
        auto image = *job.image;
        for (std::size_t page = 0; page < image.document->pages.size(); ++page)
            image.renderOptions(page).gpu = plan.gpu;
        exportWithRecovery(image, job.destination, job.diagnostics, job.original, plan.recover,
                           job.prior_warnings, *plan.names, outcome, scoped, job.reviewed_crops);
        outcome.skipped =
            outcome.files.empty() ||
            std::any_of(outcome.pages.begin(), outcome.pages.end(), [](const auto &page) {
                return page.status == ExportPageOutcome::Status::Failed;
            });
    } catch (const OperationCancelled &) {
        outcome.skipped = outcome.cancelled = true;
    } catch (const ExportTooLarge &) {
        outcome.skipped = outcome.too_large = true;
    } catch (const WriteError &error) {
        outcome.skipped = true;
        outcome.write_failure = error.reason();
        outcome.write_message = error.message();
    } catch (const std::exception &error) {
        scoped.warning(describe(error));
        outcome.skipped = true;
    }
    outcome.partial = outcome.skipped && !outcome.files.empty();
    return outcome;
}

void exportPlannedImages(
    const BatchProject &project, const ExportPlan &plan, int jobs, const PipelineCallbacks &given,
    const std::function<void(const ExportJob &, const ExportOutcome &)> &exported) {
    std::mutex callback_mutex;
    const auto callbacks = detail::serializedCallbacks(given, callback_mutex);
    auto job_callbacks = callbacks;
    job_callbacks.progress = nullptr;
    forEachConcurrently(plan.jobs.size(), jobs, [&](std::size_t i) {
        const auto &job = plan.jobs[i];
        detail::progress(callbacks, Message("Exporting %s…", job.name()));
        const auto outcome = exportPlannedImage(project, plan, job, job_callbacks);
        std::lock_guard<std::mutex> lock(callback_mutex);
        exported(job, outcome);
    });
}

Message exportSummary(std::size_t count, std::size_t skipped, const std::vector<fs::path> &files) {
    std::set<fs::path> folders;
    for (const auto &file : files)
        folders.insert(file.parent_path());
    const auto exported =
        folders.empty()
            ? pluralMessage("Exported %zu image.", "Exported %zu images.", count, count)
            : pluralMessage("Exported %zu image to %s.", "Exported %zu images to %s.", count, count,
                            folders.size() == 1 ? Message::verbatim(folders.begin()->u8string())
                                                : pluralMessage("%zu folder", "%zu folders",
                                                                folders.size(), folders.size()));
    if (!skipped)
        return exported;
    return contextMessage("sentences", "%s %s", exported,
                          pluralMessage("%zu incomplete or skipped; see Warnings.",
                                        "%zu incomplete or skipped; see Warnings.", skipped,
                                        skipped));
}

namespace {
class ProjectFormatReader final : public nlohmann::json_sax<json> {
  public:
    std::string format;

    bool null() override { return value(); }
    bool boolean(bool) override { return value(); }
    bool number_integer(number_integer_t) override { return value(); }
    bool number_unsigned(number_unsigned_t) override { return value(); }
    bool number_float(number_float_t, const string_t &) override { return value(); }
    bool binary(binary_t &) override { return value(); }
    bool string(string_t &text) override {
        if (!format_next_)
            return true;
        format = text;
        return false;
    }
    bool key(string_t &name) override {
        format_next_ = depth_ == 1 && name == "format";
        return true;
    }
    bool start_object(std::size_t) override { return open(); }
    bool start_array(std::size_t) override { return open(); }
    bool end_object() override { return close(); }
    bool end_array() override { return close(); }
    bool parse_error(std::size_t, const std::string &,
                     const nlohmann::detail::exception &) override {
        return false;
    }

  private:
    bool value() {
        format_next_ = false;
        return true;
    }
    bool open() {
        ++depth_;
        return value();
    }
    bool close() {
        --depth_;
        return true;
    }
    int depth_ = 0;
    bool format_next_ = false;
};
} // namespace

bool isProjectFile(const fs::path &path) {
    if (path.extension() == ".dewarper")
        return true;
    std::string head;
    try {
        head = readProjectText(path, std::size_t(1) << 16);
    } catch (const std::exception &) {
        return false;
    }
    const bool has_bom = head.compare(0, 3, "\xEF\xBB\xBF") == 0;
    const auto start = head.find_first_not_of(" \t\r\n", has_bom ? 3 : 0);
    if (start == std::string::npos || head[start] != '{')
        return false;
    ProjectFormatReader reader;
    json::sax_parse(head, &reader);
    return reader.format == "dewarper-project" || reader.format == "dewarper-session";
}

SourceCheck checkSource(const fs::path &source) noexcept {
    std::error_code error;
    const bool regular = fs::is_regular_file(source, error);
    SourceCheck check;
    if (error && error != std::errc::no_such_file_or_directory &&
        error != std::errc::not_a_directory) {
        check.state = SourceCheck::State::Unexaminable;
        check.error = error;
    } else if (!regular)
        check.state = SourceCheck::State::Missing;
    return check;
}

SourceCheck checkSourceReadable(const fs::path &source) noexcept {
    auto check = checkSource(source);
    if (!check.present())
        return check;
#ifdef _WIN32
    std::FILE *file = _wfopen(source.c_str(), L"rb");
#else
    std::FILE *file = std::fopen(source.c_str(), "rb");
#endif
    int error = file ? 0 : errno;
    if (file) {
        unsigned char byte;
        if (std::fread(&byte, 1, 1, file) != 1 && std::ferror(file))
            error = errno ? errno : EIO;
        std::fclose(file);
    }
    if (error == ENOENT || error == ENOTDIR)
        check.state = SourceCheck::State::Missing;
    else if (error) {
        check.state = SourceCheck::State::Unexaminable;
        check.error = std::error_code(error, std::generic_category());
    }
    return check;
}

Message examinationReason(const std::error_code &error) {
    const auto condition = error.default_error_condition();
    if (condition == std::errc::permission_denied ||
        condition == std::errc::operation_not_permitted)
        return Message("permission was denied");
    if (condition == std::errc::io_error)
        return Message("the disk reported an error");
    for (const auto unreachable :
         {std::errc::timed_out, std::errc::host_unreachable, std::errc::network_down,
          std::errc::network_unreachable, std::errc::not_connected, std::errc::connection_reset,
          std::errc::connection_aborted})
        if (condition == unreachable)
            return Message("its network volume could not be reached");
    return Message::verbatim(error.message());
}

Message unavailableSourceWarning(const fs::path &source, const SourceCheck &check) {
    const auto name = source.filename().u8string();
    if (check.state == SourceCheck::State::Unexaminable)
        return Message("the file could not be examined (%s), so it is treated as missing until it "
                       "is located.",
                       examinationReason(check.error))
            .about(name);
    return Message(
               "the file can no longer be found, so it is treated as missing until it is located.")
        .about(name);
}

std::set<fs::path> missingSources(const BatchProject &project, std::vector<Message> *warnings) {
    std::set<fs::path> sources, missing;
    for (const auto &image : project.images)
        sources.insert(image.document->source_path);
    for (const auto &pending : project.pending_images)
        sources.insert(pending.source);
    for (const auto &source : sources) {
        const auto check = checkSource(source);
        if (check.present())
            continue;
        missing.insert(source);
        if (warnings && check.state == SourceCheck::State::Unexaminable)
            warnings->push_back(unavailableSourceWarning(source, check));
    }
    return missing;
}

namespace {
std::string lowerName(const fs::path &path) {
    auto name = path.filename().u8string();
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name;
}
} // namespace

std::vector<SourceRelocation> locateMissingSources(const BatchProject &project,
                                                   const std::vector<fs::path> &chosen,
                                                   std::vector<Message> &warnings,
                                                   const PipelineCallbacks &callbacks) {
    const auto missing = missingSources(project);
    std::set<std::string> wanted;
    for (const auto &source : missing)
        wanted.insert(lowerName(source));
    std::set<fs::path> passed_over;
    const auto pass_over = [&](const fs::path &file, Message reason) {
        if (passed_over.insert(file).second)
            warnings.push_back(reason.about(file.filename().u8string()));
    };
    const auto examinable = [&](const fs::path &file) {
        const auto check = checkSource(file);
        if (check.state == SourceCheck::State::Unexaminable)
            pass_over(file, Message("the file could not be examined (%s), so it was not used.",
                                    examinationReason(check.error)));
        return check.present();
    };
    std::map<std::string, std::vector<fs::path>> candidates;
    std::set<fs::path> folders;
    const auto offer = [&](const fs::path &file) {
        auto &list = candidates[lowerName(file)];
        if (std::find(list.begin(), list.end(), file) == list.end())
            list.push_back(file);
    };
    for (const auto &file : chosen) {
        offer(file);
        folders.insert(file.parent_path());
    }
    for (const auto &folder : folders) {
        std::error_code error;
        for (fs::directory_iterator
                 entry(folder, fs::directory_options::skip_permission_denied, error),
             end;
             !error && entry != end; entry.increment(error))
            if (wanted.count(lowerName(entry->path())) && examinable(entry->path()))
                offer(entry->path());
    }
    std::vector<SourceRelocation> found;
    for (const auto &source : missing) {
        if (callbacks.cancelled && callbacks.cancelled())
            throw OperationCancelled();
        const auto options = candidates.find(lowerName(source));
        if (options == candidates.end())
            continue;
        std::vector<const Document *> corrected;
        for (const auto &image : project.images)
            if (image.document->source_path == source)
                corrected.push_back(image.document.get());
        std::optional<fs::path> match;
        bool other = false;
        for (const auto &candidate : options->second) {
            if (!examinable(candidate))
                continue;
            bool same = true;
            try {
                for (const auto *document : corrected)
                    same = same && holdsCorrection(*document, candidate);
            } catch (const std::exception &) {
                if (examinable(candidate))
                    pass_over(candidate,
                              Message("the file could not be read, so it was not used."));
                continue;
            }
            if (same) {
                match = candidate;
                break;
            }
            other = true;
        }
        if (match)
            found.push_back({source, comparablePath(*match)});
        else if (other)
            warnings.push_back(Message("the file of that name holds another photograph than the "
                                       "one its correction was made from, so it was not used.")
                                   .about(source.filename().u8string()));
    }
    return found;
}

void relocateProjectRecords(json &state, const std::vector<SourceRelocation> &relocations) {
    const auto moved = [&](const std::string &path) {
        for (const auto &relocation : relocations)
            if (fs::u8path(path) == relocation.from)
                return relocation.to.generic_u8string();
        return path;
    };
    const auto moveEntry = [&](json &entry) {
        if (entry.is_object() && entry.contains("source") && entry["source"].is_string())
            entry["source"] = moved(entry["source"].get<std::string>());
    };
    for (const char *key : {"pending_images", "settings_drafts", "pending_corrections"})
        if (state.contains(key) && state[key].is_array())
            for (auto &entry : state[key])
                moveEntry(entry);
    if (state.contains("selected_pending_image"))
        moveEntry(state["selected_pending_image"]);
    for (const char *key : {"processing_warnings", "reviewed_crops", "custom_crop_modes"}) {
        if (!state.contains(key) || !state[key].is_object())
            continue;
        json records = json::object();
        for (const auto &[name, value] : state[key].items()) {
            auto parts = json::parse(name, nullptr, false);
            if (parts.is_array() && !parts.empty() && parts[0].is_string()) {
                parts[0] = moved(parts[0].get<std::string>());
                records[parts.dump()] = value;
            } else
                records[name] = value;
        }
        state[key] = std::move(records);
    }
}

void applyRelocations(BatchProject &project, const std::vector<SourceRelocation> &relocations) {
    relocateProjectRecords(project.gui_state, relocations);
    for (const auto &relocation : relocations) {
        const auto move = [&](std::shared_ptr<Document> &document) {
            if (!document || document->source_path != relocation.from)
                return;
            document = std::make_shared<Document>(*document);
            relocateSource(*document, relocation.to);
        };
        for (auto &image : project.images) {
            move(image.document);
            for (auto *mode : {&image.one_page, &image.two_page, &image.manual_pages})
                if (*mode)
                    move((*mode)->document);
        }
        for (auto &pending : project.pending_images)
            if (pending.source == relocation.from)
                pending.source = relocation.to;
    }
}
} // namespace dewarper
