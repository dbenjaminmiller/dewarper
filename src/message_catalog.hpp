#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

namespace dewarper::detail {
class PluralRule;

class MessageCatalog {
  public:
    explicit MessageCatalog(std::string bytes);
    ~MessageCatalog();
    MessageCatalog(const MessageCatalog &) = delete;
    MessageCatalog &operator=(const MessageCatalog &) = delete;

    std::string_view find(std::string_view context, std::string_view msgid, bool plural,
                          unsigned long long count) const;
    std::size_t pluralForm(unsigned long long count) const;
    std::size_t forms() const { return forms_; }

  private:
    std::string bytes_;
    std::unordered_map<std::string_view, std::string_view> entries_;
    std::unique_ptr<const PluralRule> rule_;
    std::size_t forms_ = 2;
};

unsigned long long evaluatePluralRule(std::string_view expression, unsigned long long n);

struct EmbeddedCatalog {
    const char *language;
    const unsigned char *data;
    std::size_t size;
};
extern const EmbeddedCatalog embedded_catalogs[];
extern const std::size_t embedded_catalogs_count;
} // namespace dewarper::detail
