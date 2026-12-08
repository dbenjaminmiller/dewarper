#pragma once

#include "app_namespace.hpp"
#include "dewarper/messages.hpp"

#include <wx/string.h>
#include <wx/textentry.h>
#include <wx/window.h>

#include <nlohmann/json.hpp>

#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace dewarper::app {
fs::path filePath(const wxString &text);
wxString displayPath(const fs::path &path);
wxString displayName(const fs::path &file);
void forgetDisplayNames();
wxString displayText(const std::string &text);
std::string utf8(const wxString &text);
wxString errorText(const std::exception &error);
wxString sentences(const wxString &first, const wxString &second);
nlohmann::json englishLines(const std::vector<engine::Message> &messages);

template <typename Action> bool withTextField(wxWindow *focus, Action action) {
    if (auto *text = dynamic_cast<wxTextEntry *>(focus)) {
        action(text);
        return true;
    }
    if (auto *number = dynamic_cast<NumberField *>(focus)) {
        action(number);
        return true;
    }
    return false;
}

template <typename Action> bool withFocusedTextField(Action action) {
    return withTextField(wxWindow::FindFocus(), action);
}

std::optional<int> fieldWholeNumber(const wxString &text);

constexpr const char *kImagePatterns = "*.tif;*.tiff;*.jpg;*.jpeg;*.png;*.jp2;*.bmp;*.webp;*.heic;"
                                       "*.heif;*.avif;*.exr;*.miff;*.gif";
constexpr const char *kProjectPatterns = "*.dewarper";

wxString fileFilter(const wxString &description, const wxString &patterns);
wxString openFilesFilter();
wxString imageFilesFilter();
bool hasImageExtension(const fs::path &file);
bool openedAsProject(const fs::path &file);
} // namespace dewarper::app
