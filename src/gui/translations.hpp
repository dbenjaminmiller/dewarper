#pragma once

#include "../message_catalog.hpp"

#include <wx/arrstr.h>
#include <wx/string.h>

#include <cstddef>
#include <initializer_list>

namespace dewarper::gui {
using detail::EmbeddedCatalog;
extern const EmbeddedCatalog wx_catalogs[];
extern const std::size_t wx_catalogs_count;

void setUpTranslations();

inline wxString withShortcut(const wxString &label, const char *shortcut) {
    return label + "\t" + shortcut;
}

inline wxArrayString textChoices(std::initializer_list<wxString> items) {
    wxArrayString result;
    for (const auto &item : items)
        result.Add(item);
    return result;
}
} // namespace dewarper::gui
