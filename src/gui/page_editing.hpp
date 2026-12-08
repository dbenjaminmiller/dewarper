#pragma once

#include "dewarper/pipeline.hpp"

namespace dewarper::gui {
inline bool pageHasEditableCrop(const Document &document, std::size_t page,
                                const RenderOptions &options) {
    const auto size = sourceSize(document);
    return !options.diagnostic && page < document.pages.size() && size.width >= 2 &&
           size.height >= 2;
}

inline bool pageHasEditableGeometry(const Document &document, std::size_t page,
                                    const RenderOptions &options) {
    if (!pageHasEditableCrop(document, page, options))
        return false;
    const auto &diagnostics = document.pages[page].model.diagnostics;
    const auto blank = [](const nlohmann::json &assessment) {
        const auto reason = assessment.find("reason");
        return reason != assessment.end() && *reason == "blank";
    };
    const auto mode = diagnostics.find("mode");
    if (mode != diagnostics.end() && *mode == "passthrough") {
        const auto assessment = diagnostics.find("content_assessment");
        if (blank(diagnostics) || (assessment != diagnostics.end() && blank(*assessment)) ||
            (document.pages.size() == 1 && blank(document.assessment)))
            return false;
    }
    return true;
}
} // namespace dewarper::gui
