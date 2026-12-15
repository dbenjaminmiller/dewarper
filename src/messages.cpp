#include "dewarper/messages.hpp"
#include "message_catalog.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace dewarper {
namespace {
struct Catalogs {
    std::mutex mutex;
    fs::path folder;
    std::map<std::string, std::string> folder_data;
    std::map<std::string, std::unique_ptr<const detail::MessageCatalog>> loaded;
    std::string language;
};
Catalogs &catalogs() {
    static auto *instance = new Catalogs;
    return *instance;
}
std::atomic<const detail::MessageCatalog *> active_catalog{nullptr};

std::string normalizedLanguage(std::string language) {
    language = language.substr(0, language.find_first_of(".@"));
    std::replace(language.begin(), language.end(), '-', '_');
    std::string result, region, script;
    std::istringstream stream(language);
    for (std::string part; std::getline(stream, part, '_');) {
        if (part.empty())
            continue;
        const auto upper = [&] {
            for (auto &c : part)
                c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            return part;
        };
        if (result.empty()) {
            for (auto &c : part)
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            result = part;
        } else if (part.size() == 4)
            script = upper();
        else
            region = upper();
    }
    if (result == "zh" && region.empty() && !script.empty())
        region = script == "HANT" ? "TW" : "CN";
    return region.empty() ? result : result + "_" + region;
}

std::string baseLanguage(const std::string &language) {
    return language.substr(0, language.find('_'));
}

std::string folderCatalogPath(const fs::path &folder, const std::string &language) {
    return (folder / fs::u8path(language) / "LC_MESSAGES" / "dewarper.mo").u8string();
}

std::vector<std::string> availableLanguages(const Catalogs &registry) {
    std::vector<std::string> languages;
    for (std::size_t i = 0; i < detail::embedded_catalogs_count; ++i)
        languages.push_back(detail::embedded_catalogs[i].language);
    std::error_code error;
    if (!registry.folder.empty())
        for (const auto &entry : fs::directory_iterator(registry.folder, error))
            if (fs::is_regular_file(entry.path() / "LC_MESSAGES" / "dewarper.mo", error))
                languages.push_back(entry.path().filename().u8string());
    std::sort(languages.begin(), languages.end());
    languages.erase(std::unique(languages.begin(), languages.end()), languages.end());
    return languages;
}

std::string catalogLanguageFor(const std::string &wanted,
                               const std::vector<std::string> &available) {
    if (wanted.empty() || wanted == "c" || wanted == "posix")
        return {};
    const auto base = baseLanguage(wanted);
    for (const auto &language : available)
        if (normalizedLanguage(language) == wanted)
            return language;
    if (base == "en")
        return {};
    for (const auto &language : available)
        if (normalizedLanguage(language) == base)
            return language;
    for (const auto &language : available)
        if (baseLanguage(normalizedLanguage(language)) == base)
            return language;
    return {};
}

std::string_view catalogBytes(Catalogs &registry, const std::string &language) {
    if (!registry.folder.empty()) {
        auto found = registry.folder_data.find(language);
        if (found == registry.folder_data.end()) {
            std::ifstream stream(fs::u8path(folderCatalogPath(registry.folder, language)),
                                 std::ios::binary);
            if (stream) {
                std::ostringstream data;
                data << stream.rdbuf();
                found = registry.folder_data.emplace(language, data.str()).first;
            }
        }
        if (found != registry.folder_data.end())
            return found->second;
    }
    for (std::size_t i = 0; i < detail::embedded_catalogs_count; ++i)
        if (language == detail::embedded_catalogs[i].language)
            return {reinterpret_cast<const char *>(detail::embedded_catalogs[i].data),
                    detail::embedded_catalogs[i].size};
    return {};
}

const detail::MessageCatalog *activeCatalog() {
    return active_catalog.load(std::memory_order_acquire);
}

std::string printed(const char *format, ...) {
    va_list arguments, again;
    va_start(arguments, format);
    va_copy(again, arguments);
    char buffer[256];
    const int length = std::vsnprintf(buffer, sizeof buffer, format, arguments);
    va_end(arguments);
    std::string result;
    if (length >= 0 && static_cast<std::size_t>(length) < sizeof buffer)
        result.assign(buffer, length);
    else if (length >= 0) {
        result.resize(static_cast<std::size_t>(length) + 1);
        std::vsnprintf(result.data(), result.size(), format, again);
        result.resize(static_cast<std::size_t>(length));
    }
    va_end(again);
    return result;
}

std::string formattedArgument(const detail::MessageArgument &argument, const std::string &spec,
                              char conversion, bool translated) {
    using Kind = detail::MessageArgument::Kind;
    const auto kind = argument.kind();
    if (kind == Kind::Text) {
        const auto &text = argument.text(translated);
        if (conversion != 's' || spec == "%")
            return text;
        return printed((spec + "s").c_str(), text.c_str());
    }
    const auto real = kind == Kind::Real     ? argument.real()
                      : kind == Kind::Signed ? static_cast<double>(argument.whole())
                                             : static_cast<double>(argument.unsignedWhole());
    switch (conversion) {
    case 's':
        if (kind == Kind::Real)
            return printed((spec + "g").c_str(), real);
        [[fallthrough]];
    case 'd':
    case 'i':
        if (kind == Kind::Unsigned)
            return printed((spec + "llu").c_str(), argument.unsignedWhole());
        return printed((spec + "lld").c_str(),
                       kind == Kind::Real ? static_cast<long long>(real) : argument.whole());
    case 'u':
    case 'o':
    case 'x':
    case 'X':
        return printed((spec + "ll" + conversion).c_str(),
                       kind == Kind::Real     ? static_cast<unsigned long long>(real)
                       : kind == Kind::Signed ? static_cast<unsigned long long>(argument.whole())
                                              : argument.unsignedWhole());
    case 'c':
        return std::string(1, static_cast<char>(argument.whole()));
    default:
        return printed((spec + conversion).c_str(), real);
    }
}

std::string formatted(std::string_view pattern,
                      const std::vector<detail::MessageArgument> &arguments, bool translated) {
    std::string result;
    result.reserve(pattern.size());
    std::size_t next = 0;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] != '%') {
            result += pattern[i];
            continue;
        }
        if (i + 1 < pattern.size() && pattern[i + 1] == '%') {
            result += '%';
            ++i;
            continue;
        }
        const auto digit = [&](std::size_t at) {
            return at < pattern.size() && std::isdigit(static_cast<unsigned char>(pattern[at]));
        };
        std::size_t at = i + 1, position = 0;
        auto end = at;
        while (digit(end))
            ++end;
        if (end > at && end < pattern.size() && pattern[end] == '$') {
            position = std::stoul(std::string(pattern.substr(at, end - at)));
            at = end + 1;
        }
        std::string spec = "%";
        for (; at < pattern.size() && std::strchr("-+ #0'", pattern[at]); ++at)
            if (pattern[at] != '\'')
                spec += pattern[at];
        while (digit(at))
            spec += pattern[at++];
        if (at < pattern.size() && pattern[at] == '.') {
            spec += pattern[at++];
            while (digit(at))
                spec += pattern[at++];
        }
        while (at < pattern.size() && std::strchr("hlLqjzt", pattern[at]))
            ++at;
        if (at >= pattern.size() || !std::strchr("diouxXeEfFgGaAcs", pattern[at])) {
            result.append(pattern.substr(i, at - i + (at < pattern.size())));
            i = at;
            continue;
        }
        const auto index = position ? position - 1 : next++;
        if (index < arguments.size())
            result += formattedArgument(arguments[index], spec, pattern[at], translated);
        i = at;
    }
    return result;
}

std::vector<std::string> preferredSystemLanguages() {
    std::vector<std::string> languages;
#ifdef __APPLE__
    if (const auto list = CFLocaleCopyPreferredLanguages()) {
        for (CFIndex i = 0; i < CFArrayGetCount(list); ++i) {
            const auto name = static_cast<CFStringRef>(CFArrayGetValueAtIndex(list, i));
            char buffer[64];
            if (CFStringGetCString(name, buffer, sizeof buffer, kCFStringEncodingUTF8))
                languages.push_back(buffer);
        }
        CFRelease(list);
    }
#elif defined(_WIN32)
    ULONG count = 0, size = 0;
    if (GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &count, nullptr, &size) && size) {
        std::wstring names(size, L'\0');
        if (GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &count, names.data(), &size))
            for (const wchar_t *name = names.c_str(); *name; name += wcslen(name) + 1)
                languages.push_back(fs::path(name).u8string());
    }
#endif
    return languages;
}
} // namespace

namespace detail {
MessageArgument::MessageArgument(const Message &message)
    : kind_(Kind::Text), english_(message.englishLine()), translated_(message.line()),
      from_message_(true) {}
} // namespace detail

Message::Message(const char *context, const char *msgid, const char *plural,
                 unsigned long long count, std::vector<detail::MessageArgument> arguments) {
    const char *english_pattern = plural && count != 1 ? plural : msgid;
    english_ = formatted(english_pattern, arguments, false);
    std::string_view translation;
    if (const auto *catalog = activeCatalog())
        translation = catalog->find(context ? context : "", msgid, plural != nullptr, count);
    text_ = formatted(translation.empty() ? std::string_view(english_pattern) : translation,
                      arguments, true);
}

Message Message::verbatim(std::string text) {
    Message message;
    message.english_ = text;
    message.text_ = std::move(text);
    return message;
}

Message Message::fromEnglish(std::string english) {
    Message message;
    message.text_ = translate(english.c_str());
    message.english_ = std::move(english);
    return message;
}

Message Message::about(std::string subject) const {
    auto message = *this;
    message.subject_ = std::move(subject);
    return message;
}

std::string Message::line() const {
    if (subject_.empty() || text_.find(subject_) != std::string::npos)
        return text_;
    return Message("%s: %s", subject_, verbatim(text_)).text();
}

std::string Message::englishLine() const {
    return subject_.empty() || english_.find(subject_) != std::string::npos
               ? english_
               : subject_ + ": " + english_;
}

std::string translate(const char *msgid) {
    if (const auto *catalog = activeCatalog()) {
        const auto translation = catalog->find("", msgid, false, 0);
        if (!translation.empty())
            return std::string(translation);
    }
    return msgid;
}

Error::Error(Message message)
    : std::runtime_error(message.englishLine()), message_(std::move(message)) {}

Message describe(const std::exception &error) {
    if (const auto *described = dynamic_cast<const Error *>(&error))
        return described->message();
    if (dynamic_cast<const std::bad_alloc *>(&error))
        return Message("There is not enough memory. Process fewer images at once, or lower the "
                       "maximum analysis dimension.");
    return Message::verbatim(error.what());
}

void setMessageLanguage(const std::string &language) {
    auto &registry = catalogs();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto chosen =
        catalogLanguageFor(normalizedLanguage(language), availableLanguages(registry));
    const detail::MessageCatalog *catalog = nullptr;
    if (!chosen.empty()) {
        auto loaded = registry.loaded.find(chosen);
        if (loaded == registry.loaded.end()) {
            try {
                const auto bytes = catalogBytes(registry, chosen);
                loaded = registry.loaded
                             .emplace(chosen,
                                      std::make_unique<detail::MessageCatalog>(std::string(bytes)))
                             .first;
            } catch (const std::exception &) {
            }
        }
        if (loaded != registry.loaded.end())
            catalog = loaded->second.get();
    }
    registry.language = catalog ? chosen : std::string();
    active_catalog.store(catalog, std::memory_order_release);
}

const std::string &messageLanguage() { return catalogs().language; }

void setCatalogFolder(const fs::path &folder) {
    auto &registry = catalogs();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.folder = folder;
    registry.folder_data.clear();
}

std::vector<std::string> catalogLanguages() {
    auto &registry = catalogs();
    std::lock_guard<std::mutex> lock(registry.mutex);
    return availableLanguages(registry);
}

std::string_view catalogData(const std::string &language) {
    auto &registry = catalogs();
    std::lock_guard<std::mutex> lock(registry.mutex);
    return catalogBytes(registry, language);
}

std::string preferredMessageLanguage() {
    const auto available = catalogLanguages();
    if (const char *forced = std::getenv("DEWARPER_LANGUAGE"))
        return catalogLanguageFor(normalizedLanguage(forced), available);
    std::vector<std::string> wanted;
    const char *locale = nullptr;
    for (const char *name : {"LC_ALL", "LC_MESSAGES", "LANG"})
        if (const char *value = std::getenv(name); value && *value) {
            locale = value;
            break;
        }
    if (locale) {
        const auto normalized = normalizedLanguage(locale);
        if (normalized == "c" || normalized == "posix")
            return {};
        if (const char *list = std::getenv("LANGUAGE"); list && *list) {
            std::istringstream stream(list);
            for (std::string language; std::getline(stream, language, ':');)
                if (!language.empty())
                    wanted.push_back(language);
        }
        wanted.push_back(locale);
    } else
        wanted = preferredSystemLanguages();
    for (const auto &language : wanted) {
        const auto normalized = normalizedLanguage(language);
        if (const auto chosen = catalogLanguageFor(normalized, available); !chosen.empty())
            return chosen;
        if (baseLanguage(normalized) == "en")
            return {};
    }
    return {};
}
} // namespace dewarper
