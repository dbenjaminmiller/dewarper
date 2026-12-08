#pragma once
#include "preview_cache.hpp"
#include "dewarper/project_batch.hpp"
#include <optional>
#include <tuple>

namespace dewarper::gui {
using PreviewPage = std::tuple<std::filesystem::path, std::size_t, std::size_t>;
enum class PreviewPurpose { Original, Corrected, EditingContext };
enum class PreviewDisposition { Discard, Retain, Display };

inline PreviewDisposition
previewDisposition(const PreviewPage &page, PreviewPurpose purpose,
                   const std::shared_ptr<Document> &snapshot, const RenderOptions &rendered,
                   const ProjectImage *current, const RenderOptions &applied, bool pending,
                   const std::optional<PreviewPage> &displayed, bool editing_context_visible) {
    if (purpose == PreviewPurpose::Original) {
        if (!pending || current)
            return PreviewDisposition::Discard;
    } else {
        const auto index = std::get<2>(page);
        if (!current || !snapshot || current->document != snapshot ||
            index >= snapshot->pages.size() ||
            sourceKey(*snapshot) != SourceKey{std::get<0>(page), std::get<1>(page)} ||
            !sameRendering(rendered, applied))
            return PreviewDisposition::Discard;
    }
    if (displayed != page || (purpose == PreviewPurpose::Corrected && editing_context_visible))
        return PreviewDisposition::Retain;
    return PreviewDisposition::Display;
}
} // namespace dewarper::gui
