#pragma once

#include "project_tasks.hpp"

namespace dewarper::gui {
inline bool copyPendingSettings(const Project &project, PendingImage &pending,
                                const SettingsCopy &copy) {
    using namespace copy_setting;
    const auto before = importSettings(project, pending);
    const auto &fields = copy.copied;
    const auto source = settingsDraftOf(copy.analysis, copy.rendering);
    const auto copy_analysis = [&](SettingsDraft &draft) {
        if (fields[PageMode]) {
            draft.pages = source.pages;
            draft.boundary = source.boundary;
        }
        if (fields[CorrectionType])
            draft.correction = source.correction;
        if (fields[Music])
            draft.music = source.music;
        if (fields[Crinkles])
            draft.crinkles = source.crinkles;
        if (fields[AnalysisSize])
            draft.analysis_size = source.analysis_size;
        if (fields[Orientation])
            draft.orientation = source.orientation;
    };
    const bool analysis_copied = fields[PageMode] || fields[CorrectionType] || fields[Music] ||
                                 fields[Crinkles] || fields[AnalysisSize] || fields[Orientation];
    const bool size_copied = fields[OutputScale] || fields[HeightRatio] || fields[OutputWidth];
    if (analysis_copied || size_copied) {
        if (!pending.draft)
            pending.draft = settingsDraftOf(before.analysis, before.rendering);
        auto &draft = *pending.draft;
        copy_analysis(draft);
        if (fields[OutputScale])
            draft.scale = source.scale;
        if (fields[HeightRatio])
            draft.height = source.height;
        if (fields[OutputWidth])
            draft.width = source.width;
    }
    if (fields[Rotation] || size_copied) {
        auto geometry = exportGeometry(before.rendering);
        if (fields[Rotation])
            geometry.quarter_turns = copy.rendering.quarter_turns;
        if (fields[OutputScale])
            geometry.scale = copy.rendering.scale;
        if (fields[HeightRatio])
            geometry.height = copy.rendering.height;
        if (fields[OutputWidth])
            geometry.width = copy.rendering.width;
        pending.export_geometry = geometry;
    }
    if (fields[CropMode]) {
        pending.automatic_crop_mode = copy.crop_mode == 3
                                          ? std::optional<int>(cropModeIndex(before.rendering.crop))
                                          : std::nullopt;
        pending.crop_mode = copy.crop_mode;
    }
    if (fields[CropMargin])
        pending.extra_crop_margin = copy.rendering.extra_crop_margin;
    if (fields[CropBackground])
        pending.crop_background = copy.rendering.crop_background;
    if (!analysis_copied)
        return false;
    auto applied = pending.applied_settings.value_or(importDefaultsDraft(project.gui_state));
    copy_analysis(applied);
    if (sameAnalysisSettings(before.analysis, draftAnalysis(applied)))
        return false;
    pending.applied_settings = std::move(applied);
    return true;
}

inline std::string settingsCopySummary(const SettingsCopy &copy) {
    if (!copy.pending)
        return pluralMessage("Copied settings to %zu page.", "Copied settings to %zu pages.",
                             copy.applied, copy.applied)
            .text();
    if (!copy.applied)
        return pluralMessage("Saved settings for %zu image awaiting processing.",
                             "Saved settings for %zu images awaiting processing.", copy.pending,
                             copy.pending)
            .text();
    return Message("Copied settings to %s and %s.",
                   pluralMessage("%zu page", "%zu pages", copy.applied, copy.applied),
                   pluralMessage("%zu image awaiting processing", "%zu images awaiting processing",
                                 copy.pending, copy.pending))
        .text();
}
} // namespace dewarper::gui
