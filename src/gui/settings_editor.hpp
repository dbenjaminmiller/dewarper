#pragma once
#include "numeric_values.hpp"
#include "dewarper/project_batch.hpp"
#include <array>
#include <map>
#include <tuple>

namespace dewarper::gui {
using SettingsPage = std::tuple<std::filesystem::path, std::size_t, std::size_t, std::size_t>;
enum class NumberSetting { Scale, Height, Width, Margin };

struct OutputSizing {
    double scale = 1., height = 1.;
    std::optional<int> width;

    static bool ratio(const wxString &text, double &value) {
        return text.ToCDouble(&value) && std::isfinite(value) && value > 0.;
    }
    static std::optional<OutputSizing>
    parse(const wxString &scale_text, const wxString &height_text, const wxString &width_text) {
        OutputSizing result;
        if (!ratio(scale_text, result.scale) || !ratio(height_text, result.height))
            return std::nullopt;
        const auto width = width_text.Strip(wxString::both);
        if (!width.empty()) {
            result.width = signedWholeNumber(width);
            if (!result.width || *result.width < 8)
                return std::nullopt;
        }
        return result;
    }
};

inline RenderOptions renderingWithDraft(RenderOptions baseline, const SettingsDraft &draft) {
    const auto parsed = draftRendering(draft, baseline.crop);
    baseline.scale = parsed.scale;
    baseline.height = parsed.height;
    baseline.width = parsed.width;
    baseline.diagnostic = parsed.diagnostic;
    return baseline;
}

class NumberEdits {
  public:
    struct Value {
        wxString text;
    };
    void set(const SettingsPage &page, NumberSetting field, const wxString &text) {
        edits_[{page, field}] = {text};
    }
    const Value *find(const SettingsPage &page, NumberSetting field) const {
        const auto found = edits_.find({page, field});
        return found == edits_.end() ? nullptr : &found->second;
    }
    void erase(const SettingsPage &page, NumberSetting field) { edits_.erase({page, field}); }
    void clear() { edits_.clear(); }

  private:
    std::map<std::pair<SettingsPage, NumberSetting>, Value> edits_;
};
} // namespace dewarper::gui
