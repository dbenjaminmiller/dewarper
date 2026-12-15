#pragma once

#include "dewarper/project_batch.hpp"
#include <array>
#include <tuple>

namespace dewarper::gui {
namespace copy_setting {
enum Setting {
    PageMode,
    CorrectionType,
    Music,
    Crinkles,
    AnalysisSize,
    Orientation,
    CropMode,
    CropMargin,
    CropBackground,
    Rotation,
    OutputScale,
    HeightRatio,
    OutputWidth,
    Count
};
using Fields = std::array<bool, Count>;
} // namespace copy_setting

inline bool sameAnalysisSettings(const AnalysisOptions &a, const AnalysisOptions &b) {
    const auto settings = [](const AnalysisOptions &options) {
        return std::tie(options.page_count, options.boundary, options.music, options.crinkled,
                        options.analysis_size, options.orientation, options.correction);
    };
    return settings(a) == settings(b);
}
inline bool sameRenderSettings(const RenderOptions &a, const RenderOptions &b) {
    return std::tie(a.width, a.height, a.scale, a.crop, a.diagnostic, a.extra_crop_margin,
                    a.quarter_turns, a.layer_crops, a.content_handwriting, a.crop_background, a.gpu,
                    a.synthesize_paper) ==
           std::tie(b.width, b.height, b.scale, b.crop, b.diagnostic, b.extra_crop_margin,
                    b.quarter_turns, b.layer_crops, b.content_handwriting, b.crop_background, b.gpu,
                    b.synthesize_paper);
}
inline bool samePageModeSettings(const PageModeState &a, const PageModeState &b) {
    if (a.document != b.document || !sameRenderSettings(a.rendering, b.rendering) ||
        a.page_enabled != b.page_enabled || a.page_rendering.size() != b.page_rendering.size() ||
        a.page_analysis.size() != b.page_analysis.size())
        return false;
    for (std::size_t i = 0; i < a.page_rendering.size(); ++i)
        if (!sameRenderSettings(a.page_rendering[i], b.page_rendering[i]))
            return false;
    for (std::size_t i = 0; i < a.page_analysis.size(); ++i)
        if (!sameAnalysisSettings(a.page_analysis[i], b.page_analysis[i]))
            return false;
    return true;
}
inline bool sameImageSettings(const ProjectImage &a, const ProjectImage &b) {
    const auto same_mode = [](const auto &x, const auto &y) {
        return x.has_value() == y.has_value() && (!x || samePageModeSettings(*x, *y));
    };
    return samePageModeSettings(a, b) && same_mode(a.one_page, b.one_page) &&
           same_mode(a.two_page, b.two_page) && same_mode(a.manual_pages, b.manual_pages);
}

inline copy_setting::Fields unchangedCopyFields(const ProjectImage &before, std::size_t old_page,
                                                const SettingsDraft &old_draft,
                                                const ProjectImage &now, std::size_t page,
                                                const SettingsDraft &draft) {
    using namespace copy_setting;
    const auto &old_analysis = before.analysisOptions(old_page),
               &analysis = now.analysisOptions(page);
    const auto &old_rendering = before.renderOptions(old_page),
               &rendering = now.renderOptions(page);
    const auto old_crop = pageCrop(before, old_page), crop = pageCrop(now, page);
    Fields fields{};
    fields[PageMode] = samePagesChoice(before.document->options, now.document->options) &&
                       old_draft.pages == draft.pages;
    fields[CorrectionType] =
        old_analysis.correction == analysis.correction && old_draft.correction == draft.correction;
    fields[Music] = old_analysis.music == analysis.music && old_draft.music == draft.music;
    fields[Crinkles] =
        old_analysis.crinkled == analysis.crinkled && old_draft.crinkles == draft.crinkles;
    fields[AnalysisSize] = old_analysis.analysis_size == analysis.analysis_size &&
                           old_draft.analysis_size == draft.analysis_size;
    fields[Orientation] = old_analysis.orientation == analysis.orientation &&
                          old_draft.orientation == draft.orientation;
    fields[CropMode] = old_crop.choice() == crop.choice();
    fields[CropMargin] = old_rendering.extra_crop_margin == rendering.extra_crop_margin;
    fields[CropBackground] = old_rendering.crop_background == rendering.crop_background;
    fields[Rotation] = old_rendering.quarter_turns == rendering.quarter_turns;
    fields[OutputScale] = old_rendering.scale == rendering.scale && old_draft.scale == draft.scale;
    fields[HeightRatio] =
        old_rendering.height == rendering.height && old_draft.height == draft.height;
    fields[OutputWidth] = old_rendering.width == rendering.width && old_draft.width == draft.width;
    return fields;
}

template <class Value>
void mergeCopiedDraftField(Value &current, const Value &started, const Value &copied) {
    if (current == started)
        current = copied;
}
} // namespace dewarper::gui
