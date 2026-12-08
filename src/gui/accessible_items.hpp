#pragma once

#include <wx/window.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

namespace dewarper::gui {
enum class AccessibleSelection { Replace, Add, Remove, Focus };
struct AccessibleItem {
    wxString identity, name, value;
    wxRect bounds;
    bool selected = false;
    bool enabled = true;
    bool focused = false;
};
struct AccessibleItems {
    wxWindow *window = nullptr;
    wxString name;
    bool list = false;
    std::function<std::size_t()> count;
    std::function<AccessibleItem(std::size_t)> item;
    std::function<bool(std::size_t, AccessibleSelection)> select;
    std::function<bool(std::size_t, const wxString &)> set_value;
    std::function<bool(std::size_t)> show_menu;

    std::optional<AccessibleItem> get(std::size_t index) const {
        if (!window || !count || !item || index >= count())
            return std::nullopt;
        auto result = item(index);
        result.enabled = result.enabled && window->IsEnabled();
        return result;
    }
    std::optional<AccessibleItem> current(std::size_t index, const wxString &identity) const {
        auto result = get(index);
        if (!result || result->identity != identity || !result->enabled)
            return std::nullopt;
        return result;
    }
    std::optional<std::size_t> focusedIndex() const {
        if (window && window->HasFocus())
            for (std::size_t index = 0; index < count(); ++index)
                if (const auto found = get(index); found && found->focused)
                    return index;
        return std::nullopt;
    }
    bool activate(std::size_t index, const wxString &identity, AccessibleSelection action) const {
        return current(index, identity) && select && select(index, action);
    }
    bool change(std::size_t index, const wxString &identity, const wxString &value) const {
        return current(index, identity) && set_value && set_value(index, value);
    }
    bool showMenu(std::size_t index, const wxString &identity) const {
        return current(index, identity) && show_menu && show_menu(index);
    }
};

inline bool queueAccessibleMenu(const std::shared_ptr<AccessibleItems> &items, std::size_t index,
                                const wxString &identity) {
    if (!items || !items->current(index, identity) || !items->show_menu)
        return false;
    items->window->CallAfter([weak = std::weak_ptr<AccessibleItems>(items), index, identity] {
        if (const auto current = weak.lock())
            current->showMenu(index, identity);
    });
    return true;
}

void installAccessibleItems(const std::shared_ptr<AccessibleItems> &items);
void notifyAccessibleItems(const std::shared_ptr<AccessibleItems> &items, bool structure = false);
} // namespace dewarper::gui
