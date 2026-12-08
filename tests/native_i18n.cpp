#include "dewarper/messages.hpp"
#include "../src/message_catalog.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

void requireEqual(const std::string &actual, const std::string &expected, const std::string &what) {
    if (actual != expected)
        throw std::runtime_error(what + ": \"" + actual + "\", expected \"" + expected + "\"");
}

struct Entry {
    std::string context, msgid, plural;
    std::vector<std::string> forms;
};

const char *const kOutOfMemory =
    "There is not enough memory. Process fewer images at once, or lower the maximum analysis "
    "dimension.";

const char *const kPolish =
    "nplurals=3; plural=(n==1 ? 0 : n%10>=2 && n%10<=4 && (n%100<10 || n%100>=20) ? 1 : 2);";

std::string catalogBytes(std::vector<Entry> entries, const std::string &plural_forms,
                         bool big_endian) {
    entries.push_back(
        {"",
         "",
         "",
         {"Content-Type: text/plain; charset=UTF-8\nPlural-Forms: " + plural_forms + "\n"}});
    std::vector<std::pair<std::string, std::string>> pairs;
    for (const auto &entry : entries) {
        auto key = (entry.context.empty() ? "" : entry.context + '\4') + entry.msgid;
        if (!entry.plural.empty())
            key += std::string(1, '\0') + entry.plural;
        std::string value;
        for (std::size_t i = 0; i < entry.forms.size(); ++i)
            value += (i ? std::string(1, '\0') : std::string()) + entry.forms[i];
        pairs.emplace_back(key, value);
    }
    std::sort(pairs.begin(), pairs.end());
    std::string bytes;
    const auto word = [&](std::uint32_t value) {
        for (int i = 0; i < 4; ++i)
            bytes += static_cast<char>(big_endian ? value >> (8 * (3 - i)) : value >> (8 * i));
    };
    const auto count = static_cast<std::uint32_t>(pairs.size());
    const std::uint32_t originals = 28, translations = originals + 8 * count;
    std::uint32_t offset = translations + 8 * count;
    word(0x950412de);
    word(0);
    word(count);
    word(originals);
    word(translations);
    word(0);
    word(offset);
    std::string data;
    for (const bool translated : {false, true})
        for (const auto &pair : pairs) {
            const auto &text = translated ? pair.second : pair.first;
            word(static_cast<std::uint32_t>(text.size()));
            word(offset + static_cast<std::uint32_t>(data.size()));
            data += text + '\0';
        }
    return bytes + data;
}

void writeCatalog(const fs::path &folder, const std::string &language, const std::string &bytes) {
    fs::create_directories(folder / language / "LC_MESSAGES");
    std::ofstream(folder / language / "LC_MESSAGES" / "dewarper.mo", std::ios::binary) << bytes;
}

void setVariable(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

void checkPluralRules() {
    using detail::evaluatePluralRule;
    require(evaluatePluralRule("n != 1", 1) == 0 && evaluatePluralRule("n != 1", 0) == 1,
            "English plural rule");
    require(evaluatePluralRule("n>1", 1) == 0 && evaluatePluralRule("n>1", 0) == 0 &&
                evaluatePluralRule("n>1", 2) == 1,
            "French plural rule");
    require(evaluatePluralRule("0", 7) == 0, "Japanese plural rule");
    const std::string polish = "(n==1 ? 0 : n%10>=2 && n%10<=4 && (n%100<10 || n%100>=20) ? 1 : 2)";
    for (const auto &[n, form] : std::vector<std::pair<unsigned long long, unsigned long long>>{
             {1, 0}, {2, 1}, {4, 1}, {5, 2}, {12, 2}, {22, 1}, {25, 2}, {112, 2}, {0, 2}})
        require(evaluatePluralRule(polish, n) == form,
                "Polish plural rule for " + std::to_string(n));
    const std::string arabic = "n==0 ? 0 : n==1 ? 1 : n==2 ? 2 : n%100>=3 && n%100<=10 ? 3 : "
                               "n%100>=11 ? 4 : 5";
    for (const auto &[n, form] : std::vector<std::pair<unsigned long long, unsigned long long>>{
             {0, 0}, {1, 1}, {2, 2}, {3, 3}, {10, 3}, {11, 4}, {99, 4}, {100, 5}, {102, 5}})
        require(evaluatePluralRule(arabic, n) == form,
                "Arabic plural rule for " + std::to_string(n));
    require(evaluatePluralRule("!(n%10) || n/0", 20) == 1 && evaluatePluralRule("n/0", 3) == 0,
            "negation or division by zero");
    bool rejected = false;
    try {
        evaluatePluralRule("n ==", 1);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "an unreadable plural rule was accepted");
    std::cout << "Plural rules checked\n";
}

void checkFormatting() {
    setMessageLanguage("");
    requireEqual(Message("plain").english(), "plain", "a message without directives");
    requireEqual(Message("%s and %d, %zu, %u%%", "text", -3, std::size_t(7), 2u).text(),
                 "text and -3, 7, 2%", "text and whole numbers");
    requireEqual(Message("%.2f|%g|%e|%5.1f", 1.25, 0.5, 1500.0, 2.26).text(),
                 "1.25|0.5|1.500000e+03|  2.3", "real numbers");
    requireEqual(Message("%2$s before %1$s", "one", "two").text(), "two before one",
                 "numbered arguments");
    requireEqual(Message("%5s|%-4d|", "ab", 7).text(), "   ab|7   |", "widths and flags");
    requireEqual(Message("%d and %s", "text").text(), "text and ", "a missing argument");
    requireEqual(Message("only %s", "one", "two").text(), "only one", "an extra argument");
    requireEqual(Message("%y%").text(), "%y%", "a directive that is not one");
    requireEqual(Message("%s", 2.5).text(), "2.5", "a number given to %s");
    requireEqual(Message("× %s…", "ü").text(), "× ü…", "UTF-8 text");
    requireEqual(pluralMessage("%zu image", "%zu images", 1, std::size_t(1)).english(), "1 image",
                 "English singular");
    requireEqual(pluralMessage("%zu image", "%zu images", 0, std::size_t(0)).english(), "0 images",
                 "English plural");
    const auto about = Message("could not be read").about("IMG_1.tif");
    requireEqual(about.englishLine(), "IMG_1.tif: could not be read", "a message's subject");
    requireEqual(about.line(), "IMG_1.tif: could not be read", "its line in English");
    const Error error("cannot open %s", "a.tif");
    requireEqual(error.what(), "cannot open a.tif", "an Error's what()");
    requireEqual(describe(error).text(), "cannot open a.tif", "an Error described");
    requireEqual(describe(std::runtime_error("internal")).text(), "internal",
                 "another exception described");
    requireEqual(describe(std::bad_alloc()).text(), kOutOfMemory,
                 "running out of memory described");
    std::cout << "English messages checked\n";
}

void checkCatalogs(const fs::path &folder) {
    const std::vector<Entry> entries{
        {"", "Hello %s", "", {"Bonjour %s"}},
        {"", "plain", "", {"simple"}},
        {"", "%2$s before %1$s", "", {"%1$s après %2$s"}},
        {"", "%zu image", "%zu images", {"%zu obraz", "%zu obrazy", "%zu obrazów"}},
        {"tab", "Crop", "", {"Recadrage"}},
        {"", "Crop", "", {"Recadrer"}},
        {"", "Inner", "", {"Intérieur"}},
        {"", "Outer %s", "", {"Extérieur %s"}},
        {"", "%s: %s", "", {"%s : %s"}},
        {"", "could not be read", "", {"illisible"}},
        {"", "table entry", "", {"entrée"}},
        {"", "untranslated", "", {""}},
        {"", kOutOfMemory, "", {"Mémoire insuffisante."}},
    };
    writeCatalog(folder, "xx", catalogBytes(entries, kPolish, false));
    writeCatalog(folder, "yy_YY", catalogBytes(entries, "nplurals=2; plural=n>1;", true));
    writeCatalog(folder, "zz", "not a catalog");
    setCatalogFolder(folder);
    const auto languages = catalogLanguages();
    require(std::count(languages.begin(), languages.end(), "xx") == 1 &&
                std::count(languages.begin(), languages.end(), "yy_YY") == 1,
            "the catalog folder's languages were not listed");
    require(catalogData("xx").size() > 28 && catalogData("none").empty(),
            "a catalog's bytes were not served");

    setMessageLanguage("xx_XX.UTF-8@euro");
    requireEqual(messageLanguage(), "xx", "a regional language took its base language's catalog");
    const auto hello = Message("Hello %s", "le monde");
    requireEqual(hello.english(), "Hello le monde", "the English kept beside a translation");
    requireEqual(hello.text(), "Bonjour le monde", "a translation with an argument");
    requireEqual(translate("plain"), "simple", "translate()");
    const char *table[] = {N_("table entry")};
    requireEqual(translate(table[0]), "entrée", "a table entry");
    requireEqual(Message::fromTable(table[0]).text(), "entrée", "a table entry's message");
    requireEqual(Message("%2$s before %1$s", "a", "b").text(), "a après b",
                 "reordered numbered arguments");
    for (const auto &[n, text] : std::vector<std::pair<std::size_t, std::string>>{
             {1, "1 obraz"}, {3, "3 obrazy"}, {5, "5 obrazów"}, {22, "22 obrazy"}})
        requireEqual(pluralMessage("%zu image", "%zu images", n, n).text(), text,
                     "a plural form for " + std::to_string(n));
    requireEqual(contextMessage("tab", "Crop").text(), "Recadrage", "a message in context");
    requireEqual(Message("Crop").text(), "Recadrer", "the same msgid without context");
    requireEqual(contextMessage("menu", "Crop").text(), "Crop", "a context the catalog lacks");
    const auto nested = Message("Outer %s", Message("Inner"));
    requireEqual(nested.english(), "Outer Inner", "a nested message's English");
    requireEqual(nested.text(), "Extérieur Intérieur", "a nested message's translation");
    const auto about = Message("could not be read").about("IMG_1.tif");
    requireEqual(about.line(), "IMG_1.tif : illisible", "a subject's line, translated");
    requireEqual(about.englishLine(), "IMG_1.tif: could not be read", "and in English");
    requireEqual(Message("untranslated").text(), "untranslated", "an empty translation");
    requireEqual(Message("not in the catalog %d", 3).text(), "not in the catalog 3",
                 "a message the catalog lacks");
    requireEqual(Message::fromEnglish("plain").text(), "simple", "stored English, translated");
    requireEqual(Message::fromEnglish("Hello you").text(), "Hello you",
                 "stored English that is no msgid");
    const Error error("Hello %s", "error");
    requireEqual(error.what(), "Hello error", "what() stays English");
    requireEqual(describe(error).text(), "Bonjour error", "an Error's translation");
    requireEqual(describe(std::bad_alloc()).text(), "Mémoire insuffisante.",
                 "running out of memory, translated");

    setMessageLanguage("yy_YY");
    requireEqual(Message("plain").text(), "simple", "a big-endian catalog");
    requireEqual(pluralMessage("%zu image", "%zu images", 1, std::size_t(1)).text(), "1 obraz",
                 "a big-endian catalog's singular");
    requireEqual(pluralMessage("%zu image", "%zu images", 0, std::size_t(0)).text(), "0 obraz",
                 "French-style rule: 0 takes the singular");

    setMessageLanguage("zz");
    requireEqual(messageLanguage(), "", "an unreadable catalog was used");
    requireEqual(Message("plain").text(), "plain", "an unreadable catalog left English");
    setMessageLanguage("en_US");
    requireEqual(Message("plain").text(), "plain", "US English took a catalog");
    std::cout << "Catalogs checked\n";
}

void checkLanguageChoice() {
    for (const char *name : {"DEWARPER_LANGUAGE", "LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"})
        setVariable(name, nullptr);
    setVariable("DEWARPER_LANGUAGE", "xx");
    requireEqual(preferredMessageLanguage(), "xx", "DEWARPER_LANGUAGE");
    setVariable("DEWARPER_LANGUAGE", "en_US");
    requireEqual(preferredMessageLanguage(), "", "DEWARPER_LANGUAGE=en_US");
    setVariable("DEWARPER_LANGUAGE", nullptr);
    setVariable("LANG", "xx_XX.UTF-8");
    requireEqual(preferredMessageLanguage(), "xx", "LANG");
    setVariable("LANGUAGE", "qq:yy_YY:xx");
    requireEqual(preferredMessageLanguage(), "yy_YY", "the LANGUAGE list");
    setVariable("LANGUAGE", "en:xx");
    requireEqual(preferredMessageLanguage(), "", "English first in the LANGUAGE list");
    setVariable("LANGUAGE", "xx");
    setVariable("LC_ALL", "C");
    requireEqual(preferredMessageLanguage(), "", "LC_ALL=C, which LANGUAGE does not override");
    setVariable("LC_ALL", nullptr);
    setVariable("LANGUAGE", nullptr);
    setVariable("LC_MESSAGES", "qq_QQ");
    requireEqual(preferredMessageLanguage(), "", "a language without a catalog");
    setVariable("LC_MESSAGES", nullptr);
    setVariable("LANG", nullptr);
    std::cout << "Language choice checked\n";
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "dewarper-i18n-check";
        fs::create_directories(folder);
        checkPluralRules();
        checkFormatting();
        checkCatalogs(folder / "locale");
        checkLanguageChoice();
        setMessageLanguage("");
        std::cout << "Message translation checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
