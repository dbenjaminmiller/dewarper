#include "translations.hpp"

#include "dewarper/messages.hpp"

#include <wx/app.h>
#include <wx/intl.h>
#include <wx/log.h>
#include <wx/translation.h>
#include <wx/utils.h>

#include <clocale>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

namespace dewarper::gui {
namespace {
wxMsgCatalog *catalogFrom(const char *data, std::size_t size, const wxString &domain) {
    return wxMsgCatalog::CreateFromData(wxScopedCharBuffer::CreateNonOwned(data, size), domain);
}

class CatalogLoader final : public wxTranslationsLoader {
  public:
    wxMsgCatalog *LoadCatalog(const wxString &domain, const wxString &language) override {
        if (domain == "dewarper") {
            const auto data = catalogData(std::string(language.ToUTF8()));
            return data.empty() ? nullptr : catalogFrom(data.data(), data.size(), domain);
        }
        for (std::size_t i = 0; i < wx_catalogs_count; ++i)
            if (language == wx_catalogs[i].language)
                return catalogFrom(reinterpret_cast<const char *>(wx_catalogs[i].data),
                                   wx_catalogs[i].size, domain);
        return files_.LoadCatalog(domain, language);
    }

    wxArrayString GetAvailableTranslations(const wxString &domain) const override {
        wxArrayString languages;
        if (domain == "dewarper") {
            for (const auto &language : catalogLanguages())
                languages.Add(wxString::FromUTF8(language.c_str()));
            return languages;
        }
        languages = files_.GetAvailableTranslations(domain);
        for (std::size_t i = 0; i < wx_catalogs_count; ++i)
            if (languages.Index(wx_catalogs[i].language) == wxNOT_FOUND)
                languages.Add(wx_catalogs[i].language);
        return languages;
    }

  private:
    wxFileTranslationsLoader files_;
};
} // namespace

void setUpTranslations() {
    wxString folder;
    if (wxGetEnv("DEWARPER_LOCALEDIR", &folder) && !folder.empty())
        setCatalogFolder(std::filesystem::u8path(std::string(folder.ToUTF8())));
    wxLogNull quiet;
    auto *translations = new wxTranslations;
    translations->SetLoader(new CatalogLoader);
    wxString wanted;
    if (!wxGetEnv("DEWARPER_LANGUAGE", &wanted))
        wanted = translations->GetBestTranslation("dewarper", wxLANGUAGE_ENGLISH_US);
    if (wanted.empty())
        wanted = "en_US";
    setMessageLanguage(std::string(wanted.ToUTF8()));
    const auto language = wxString::FromUTF8(messageLanguage().c_str());
    translations->SetLanguage(language.empty() ? wxString("en_US") : language);
    wxTranslations::Set(translations);
    translations->AddStdCatalog();
    translations->AddCatalog("dewarper", wxLANGUAGE_ENGLISH_US);
#ifdef __WXOSX__
    wxApp::s_macHelpMenuTitleName = _("&Help");
    wxApp::s_macWindowMenuTitleName = _("&Window");
#endif
#ifdef __WXGTK__
    if (!language.empty()) {
        wxSetEnv("LANGUAGE", language);
        const char *messages = std::setlocale(LC_MESSAGES, "");
        if (!messages || std::strcmp(messages, "C") == 0 || std::strcmp(messages, "POSIX") == 0)
            for (const char *name : {"C.UTF-8", "C.utf8"})
                if (std::setlocale(LC_MESSAGES, name))
                    break;
    }
#endif
}
} // namespace dewarper::gui
