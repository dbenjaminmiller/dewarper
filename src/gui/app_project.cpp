#include "app_project.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <tuple>
#include <utility>

namespace dewarper::app {
CropSettings currentCrop(const EditorState &state) {
    return engine::pageCrop(state.current(), state.current().page);
}

CropSettings pendingCrop(const EditorState &state, const PendingImage &image) {
    const auto defaults = state.gui_state.value("import_defaults", nlohmann::json::object());
    CropSettings crop;
    crop.custom = image.crop_mode ? *image.crop_mode == 3 : defaults.value("custom_crop", false);
    crop.automatic = image.crop_mode && *image.crop_mode != 3
                         ? *image.crop_mode
                         : image.automatic_crop_mode.value_or(
                               cropModeIndex(defaults.value("crop", std::string{})));
    crop.extra_crop_margin =
        image.extra_crop_margin.value_or(defaults.value("extra_crop_margin", 0));
    crop.background =
        image.crop_background.value_or(engine::importDefaultsRendering(defaults).crop_background);
    return crop;
}

engine::ProjectDefaults applicationDefaults() {
    engine::ProjectDefaults defaults;
    defaults.analysis = dewarper::gui::loadDefaultAnalysis();
    defaults.rendering = dewarper::gui::appliedDefaultRendering();
    defaults.destination = dewarper::gui::loadDefaultExportDestination();
    defaults.overwrite_existing = dewarper::gui::loadDefaultOverwriteExisting();
    defaults.export_despite_warnings = dewarper::gui::loadDefaultExportDespiteWarnings();
    defaults.diagnostics_directory = dewarper::gui::appliedDefaultDiagnosticsDirectory();
    return defaults;
}

void initializeProjectDefaults(EditorState &state) {
    engine::initializeProjectDefaults(state, applicationDefaults());
}

void relocateEditorState(EditorState &state,
                         const std::vector<engine::SourceRelocation> &relocations) {
    engine::applyRelocations(state, relocations);
    std::map<EditorState::DraftKey, SettingsDraft> drafts;
    for (auto &[key, draft] : state.drafts) {
        auto moved = key;
        for (const auto &relocation : relocations)
            if (std::get<0>(key).first == relocation.from)
                std::get<0>(moved).first = relocation.to;
        drafts[moved] = std::move(draft);
    }
    state.drafts = std::move(drafts);
    for (auto &correction : state.corrections)
        for (const auto &relocation : relocations)
            if (correction.image.first == relocation.from) {
                correction.image.first = relocation.to;
                break;
            }
}

void sortProjectImages(EditorState &state) { engine::sortProjectImages(state); }

namespace {
template <class Apply> bool applyByKey(EditorState &state, const std::string &key, Apply apply) {
    bool applied = false;
    for (auto &image : state.images) {
        const auto visit = [&](engine::PageModeState &mode) {
            if (!mode.document)
                return;
            const engine::ProjectImage identity(mode.document);
            for (std::size_t page = 0; page < mode.document->pages.size(); ++page)
                if (cropModeKey(identity, page) == key) {
                    apply(mode, page);
                    applied = true;
                }
        };
        visit(image);
        for (auto *mode : {&image.one_page, &image.two_page, &image.manual_pages})
            if (*mode)
                visit(**mode);
    }
    return applied;
}
} // namespace

bool applyCropByKey(EditorState &state, const std::string &key, const CropSettings &crop) {
    return applyByKey(state, key, [&](engine::PageModeState &mode, std::size_t page) {
        applyPageCrop(mode, page, crop);
    });
}

bool applyExportGeometryByKey(EditorState &state, const std::string &key,
                              const ExportGeometry &geometry) {
    return applyByKey(state, key, [&](engine::PageModeState &mode, std::size_t page) {
        if (mode.page_rendering.size() < mode.document->pages.size())
            mode.page_rendering.resize(mode.document->pages.size(), mode.rendering);
        geometry.apply(mode.page_rendering[page]);
    });
}

void restoreCustomCrop(engine::Document &document, std::size_t page,
                       const std::optional<std::array<double, 4>> &bounds) {
    const bool custom = document.pages.at(page).custom_crop_active;
    engine::setCustomCrop(document, page, bounds);
    document.pages.at(page).custom_crop_active = custom;
}

std::vector<engine::ProjectImage>::iterator findImage(EditorState &state, const SourceKey &source) {
    return std::find_if(
        state.images.begin(), state.images.end(),
        [&](const engine::ProjectImage &image) { return sourceKey(*image.document) == source; });
}

int automaticChoice(const std::optional<bool> &flag) { return flag ? (*flag ? 1 : 2) : 0; }

dewarper::gui::Task urgentImportTask(const PendingImage &image) {
    dewarper::gui::Task task;
    task.kind =
        image.inspected ? dewarper::gui::TaskKind::Correction : dewarper::gui::TaskKind::Inspect;
    task.source = image.source;
    task.frame = image.frame;
    task.priority = kUrgentTask;
    task.requested = true;
    return task;
}
} // namespace dewarper::app
