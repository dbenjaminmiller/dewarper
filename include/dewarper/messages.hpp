#pragma once

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef N_
#define N_(text) text
#endif

namespace dewarper {
class Message;

namespace detail {
class MessageArgument {
  public:
    template <typename Integer,
              std::enable_if_t<std::is_integral_v<Integer> && !std::is_same_v<Integer, bool> &&
                                   !std::is_same_v<Integer, char>,
                               int> = 0>
    MessageArgument(Integer value)
        : kind_(std::is_signed_v<Integer> ? Kind::Signed : Kind::Unsigned),
          signed_(static_cast<long long>(value)),
          unsigned_(static_cast<unsigned long long>(value)) {}
    MessageArgument(double value) : kind_(Kind::Real), real_(value) {}
    MessageArgument(const char *text) : kind_(Kind::Text), english_(text) {}
    MessageArgument(std::string text) : kind_(Kind::Text), english_(std::move(text)) {}
    MessageArgument(std::string_view text) : kind_(Kind::Text), english_(text) {}
    MessageArgument(const Message &message);
    MessageArgument(const std::filesystem::path &) = delete;
    MessageArgument(bool) = delete;

    enum class Kind { Text, Signed, Unsigned, Real };
    Kind kind() const { return kind_; }
    long long whole() const { return signed_; }
    unsigned long long unsignedWhole() const { return unsigned_; }
    double real() const { return real_; }
    const std::string &text(bool translated) const {
        return translated && from_message_ ? translated_ : english_;
    }

  private:
    Kind kind_;
    long long signed_ = 0;
    unsigned long long unsigned_ = 0;
    double real_ = 0.;
    std::string english_, translated_;
    bool from_message_ = false;
};
} // namespace detail

class Message {
  public:
    Message() = default;
    template <std::size_t Size, typename... Arguments>
    explicit Message(const char (&msgid)[Size], const Arguments &...arguments)
        : Message(nullptr, msgid, nullptr, 0, {detail::MessageArgument(arguments)...}) {}
    template <typename... Arguments>
    static Message fromTable(const char *msgid, const Arguments &...arguments) {
        return Message(nullptr, msgid, nullptr, 0, {detail::MessageArgument(arguments)...});
    }
    static Message verbatim(std::string text);
    static Message fromEnglish(std::string english);

    Message about(std::string subject) const;

    const std::string &english() const { return english_; }
    const std::string &text() const { return text_; }
    const std::string &subject() const { return subject_; }
    std::string line() const;
    std::string englishLine() const;
    bool empty() const { return english_.empty() && subject_.empty(); }

    friend bool operator==(const Message &first, const Message &second) {
        return first.subject_ == second.subject_ && first.english_ == second.english_;
    }
    friend bool operator!=(const Message &first, const Message &second) {
        return !(first == second);
    }

  private:
    template <std::size_t Singular, std::size_t Plural, typename... Arguments>
    friend Message pluralMessage(const char (&)[Singular], const char (&)[Plural],
                                 unsigned long long, const Arguments &...);
    template <std::size_t Context, std::size_t Size, typename... Arguments>
    friend Message contextMessage(const char (&)[Context], const char (&)[Size],
                                  const Arguments &...);
    Message(const char *context, const char *msgid, const char *plural, unsigned long long count,
            std::vector<detail::MessageArgument> arguments);

    std::string english_, text_, subject_;
};

template <std::size_t Singular, std::size_t Plural, typename... Arguments>
Message pluralMessage(const char (&singular)[Singular], const char (&plural)[Plural],
                      unsigned long long count, const Arguments &...arguments) {
    return Message(nullptr, singular, plural, count, {detail::MessageArgument(arguments)...});
}
template <std::size_t Context, std::size_t Size, typename... Arguments>
Message contextMessage(const char (&context)[Context], const char (&msgid)[Size],
                       const Arguments &...arguments) {
    return Message(context, msgid, nullptr, 0, {detail::MessageArgument(arguments)...});
}

std::string translate(const char *msgid);

class Error : public std::runtime_error {
  public:
    explicit Error(Message message);
    template <std::size_t Size, typename... Arguments>
    explicit Error(const char (&msgid)[Size], const Arguments &...arguments)
        : Error(Message(msgid, arguments...)) {}
    const Message &message() const { return message_; }

  private:
    Message message_;
};
Message describe(const std::exception &error);

void setMessageLanguage(const std::string &language);
const std::string &messageLanguage();
void setCatalogFolder(const std::filesystem::path &folder);
std::vector<std::string> catalogLanguages();
std::string_view catalogData(const std::string &language);
std::string preferredMessageLanguage();
} // namespace dewarper
