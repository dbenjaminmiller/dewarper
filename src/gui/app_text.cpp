#include "app_text.hpp"
#include "desktop_integration.hpp"
#include "dewarper/project_batch.hpp"

#include <wx/wx.h>

#include <unordered_map>

namespace dewarper::app {
fs::path filePath(const wxString &text) { return fs::u8path(text.ToUTF8().data()); }
wxString displayPath(const fs::path &path) { return wxString::FromUTF8(path.u8string().c_str()); }

namespace {
std::unordered_map<fs::path::string_type, wxString> &knownDisplayNames() {
    static std::unordered_map<fs::path::string_type, wxString> names;
    return names;
}
} // namespace

wxString displayName(const fs::path &file) {
    auto &known = knownDisplayNames();
    if (const auto found = known.find(file.native()); found != known.end())
        return found->second;
    const auto name = dewarper::gui::systemFileName(file);
    if (name.empty())
        return displayPath(file.filename());
    known.emplace(file.native(), name);
    return name;
}

void forgetDisplayNames() { knownDisplayNames().clear(); }

wxString displayText(const std::string &text) { return wxString::FromUTF8(text.c_str()); }
std::string utf8(const wxString &text) { return std::string(text.ToUTF8()); }

wxString errorText(const std::exception &error) {
    return displayText(engine::describe(error).line());
}

wxString sentences(const wxString &first, const wxString &second) {
    return wxString::Format(wxGETTEXT_IN_CONTEXT("sentences", "%s %s"), first, second);
}

nlohmann::json englishLines(const std::vector<engine::Message> &messages) {
    auto lines = nlohmann::json::array();
    for (const auto &message : messages)
        lines.push_back(message.englishLine());
    return lines;
}

std::optional<int> fieldWholeNumber(const wxString &text) {
    return engine::wholeNumber(utf8(text));
}

wxString fileFilter(const wxString &description, const wxString &patterns) {
#ifdef __WXOSX__
    return description + "|" + patterns;
#elif defined(__WXGTK__)
    return description + " (" + patterns + ")|" + patterns + ";" + patterns.Upper();
#else
    return description + " (" + patterns + ")|" + patterns;
#endif
}

namespace {
wxString allFilesFilter() {
#ifdef __WXMSW__
    return fileFilter(_("All files"), "*.*");
#else
    return fileFilter(_("All files"), "*");
#endif
}
} // namespace

wxString openFilesFilter() {
    return fileFilter(_("Images and Dewarper projects"),
                      wxString(kProjectPatterns) + ";" + kImagePatterns) +
           "|" + fileFilter(_("Dewarper projects"), kProjectPatterns) + "|" +
           fileFilter(_("Images"), kImagePatterns) + "|" + allFilesFilter();
}

wxString imageFilesFilter() { return fileFilter(_("Images"), kImagePatterns); }

bool hasImageExtension(const fs::path &file) {
    const auto extension = displayPath(file.extension()).Lower();
    if (extension.empty())
        return false;
    for (const auto &pattern : wxSplit(kImagePatterns, ';'))
        if (pattern.Mid(1) == extension)
            return true;
    return false;
}

bool openedAsProject(const fs::path &file) {
    return file.extension() == ".dewarper" ||
           (!hasImageExtension(file) && engine::isProjectFile(file));
}
} // namespace dewarper::app
