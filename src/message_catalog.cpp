#include "message_catalog.hpp"

#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace dewarper::detail {
class PluralRule {
  public:
    static std::unique_ptr<const PluralRule> parse(std::string_view expression) {
        Parser parser{expression};
        auto rule = parser.ternary();
        parser.skipSpace();
        if (parser.position != expression.size())
            parser.fail();
        return rule;
    }

    unsigned long long evaluate(unsigned long long n) const {
        switch (operation_) {
        case Operation::Number:
            return value_;
        case Operation::N:
            return n;
        case Operation::Not:
            return !first_->evaluate(n);
        case Operation::Choice:
            return first_->evaluate(n) ? second_->evaluate(n) : third_->evaluate(n);
        default:
            break;
        }
        const auto left = first_->evaluate(n);
        if (operation_ == Operation::And)
            return left && second_->evaluate(n);
        if (operation_ == Operation::Or)
            return left || second_->evaluate(n);
        const auto right = second_->evaluate(n);
        switch (operation_) {
        case Operation::Multiply:
            return left * right;
        case Operation::Divide:
            return right ? left / right : 0;
        case Operation::Remainder:
            return right ? left % right : 0;
        case Operation::Add:
            return left + right;
        case Operation::Subtract:
            return left - right;
        case Operation::Less:
            return left < right;
        case Operation::LessOrEqual:
            return left <= right;
        case Operation::Greater:
            return left > right;
        case Operation::GreaterOrEqual:
            return left >= right;
        case Operation::Equal:
            return left == right;
        case Operation::NotEqual:
            return left != right;
        default:
            return 0;
        }
    }

  private:
    enum class Operation {
        Number,
        N,
        Not,
        Multiply,
        Divide,
        Remainder,
        Add,
        Subtract,
        Less,
        LessOrEqual,
        Greater,
        GreaterOrEqual,
        Equal,
        NotEqual,
        And,
        Or,
        Choice
    };

    PluralRule(Operation operation, std::unique_ptr<const PluralRule> first = {},
               std::unique_ptr<const PluralRule> second = {},
               std::unique_ptr<const PluralRule> third = {}, unsigned long long value = 0)
        : operation_(operation), value_(value), first_(std::move(first)),
          second_(std::move(second)), third_(std::move(third)) {}

    using Rule = std::unique_ptr<const PluralRule>;
    static Rule make(Operation operation, Rule first, Rule second = {}, Rule third = {}) {
        return Rule(
            new PluralRule(operation, std::move(first), std::move(second), std::move(third)));
    }

    struct Parser {
        std::string_view text;
        std::size_t position = 0;

        [[noreturn]] void fail() const {
            throw std::runtime_error("unreadable plural rule: " + std::string(text));
        }
        void skipSpace() {
            while (position < text.size() &&
                   std::isspace(static_cast<unsigned char>(text[position])))
                ++position;
        }
        bool take(std::string_view token) {
            skipSpace();
            if (text.substr(position, token.size()) != token)
                return false;
            position += token.size();
            return true;
        }
        Rule ternary() {
            auto condition = logicalOr();
            if (!take("?"))
                return condition;
            auto chosen = ternary();
            if (!take(":"))
                fail();
            auto otherwise = ternary();
            return make(Operation::Choice, std::move(condition), std::move(chosen),
                        std::move(otherwise));
        }
        Rule logicalOr() {
            auto rule = logicalAnd();
            while (take("||"))
                rule = make(Operation::Or, std::move(rule), logicalAnd());
            return rule;
        }
        Rule logicalAnd() {
            auto rule = equality();
            while (take("&&"))
                rule = make(Operation::And, std::move(rule), equality());
            return rule;
        }
        Rule equality() {
            auto rule = relation();
            for (;;) {
                if (take("=="))
                    rule = make(Operation::Equal, std::move(rule), relation());
                else if (take("!="))
                    rule = make(Operation::NotEqual, std::move(rule), relation());
                else
                    return rule;
            }
        }
        Rule relation() {
            auto rule = sum();
            for (;;) {
                if (take("<="))
                    rule = make(Operation::LessOrEqual, std::move(rule), sum());
                else if (take(">="))
                    rule = make(Operation::GreaterOrEqual, std::move(rule), sum());
                else if (take("<"))
                    rule = make(Operation::Less, std::move(rule), sum());
                else if (take(">"))
                    rule = make(Operation::Greater, std::move(rule), sum());
                else
                    return rule;
            }
        }
        Rule sum() {
            auto rule = product();
            for (;;) {
                if (take("+"))
                    rule = make(Operation::Add, std::move(rule), product());
                else if (take("-"))
                    rule = make(Operation::Subtract, std::move(rule), product());
                else
                    return rule;
            }
        }
        Rule product() {
            auto rule = unary();
            for (;;) {
                if (take("*"))
                    rule = make(Operation::Multiply, std::move(rule), unary());
                else if (take("/"))
                    rule = make(Operation::Divide, std::move(rule), unary());
                else if (take("%"))
                    rule = make(Operation::Remainder, std::move(rule), unary());
                else
                    return rule;
            }
        }
        Rule unary() {
            skipSpace();
            if (text.substr(position, 1) == "!" && text.substr(position, 2) != "!=") {
                ++position;
                return make(Operation::Not, unary());
            }
            return primary();
        }
        Rule primary() {
            if (take("(")) {
                auto rule = ternary();
                if (!take(")"))
                    fail();
                return rule;
            }
            skipSpace();
            if (take("n"))
                return Rule(new PluralRule(Operation::N));
            const auto start = position;
            unsigned long long value = 0;
            while (position < text.size() &&
                   std::isdigit(static_cast<unsigned char>(text[position])))
                value = value * 10 + static_cast<unsigned>(text[position++] - '0');
            if (position == start)
                fail();
            return Rule(new PluralRule(Operation::Number, {}, {}, {}, value));
        }
    };

    Operation operation_;
    unsigned long long value_;
    std::unique_ptr<const PluralRule> first_, second_, third_;
};

unsigned long long evaluatePluralRule(std::string_view expression, unsigned long long n) {
    return PluralRule::parse(expression)->evaluate(n);
}

namespace {
std::uint32_t readWord(const std::string &bytes, std::size_t offset, bool swapped) {
    if (offset > bytes.size() || bytes.size() - offset < 4)
        throw std::runtime_error("truncated message catalog");
    std::uint32_t word = 0;
    for (int i = 0; i < 4; ++i)
        word |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[offset + i]))
                << (swapped ? 8 * (3 - i) : 8 * i);
    return word;
}

std::string_view headerField(std::string_view header, std::string_view name) {
    for (std::size_t start = 0; start < header.size();) {
        auto end = header.find('\n', start);
        if (end == std::string_view::npos)
            end = header.size();
        const auto line = header.substr(start, end - start);
        if (line.size() > name.size() && line.substr(0, name.size()) == name &&
            line[name.size()] == ':')
            return line.substr(name.size() + 1);
        start = end + 1;
    }
    return {};
}
} // namespace

MessageCatalog::MessageCatalog(std::string bytes) : bytes_(std::move(bytes)) {
    const auto magic = readWord(bytes_, 0, false);
    const bool swapped = magic == 0xde120495u;
    if (!swapped && magic != 0x950412deu)
        throw std::runtime_error("not a message catalog");
    const auto revision = readWord(bytes_, 4, swapped);
    if (revision >> 16 > 1)
        throw std::runtime_error("unsupported message catalog revision");
    const auto count = readWord(bytes_, 8, swapped);
    const auto originals = readWord(bytes_, 12, swapped);
    const auto translations = readWord(bytes_, 16, swapped);
    const auto text = [&](std::uint32_t table, std::uint32_t index) {
        const std::size_t entry = table + std::size_t(8) * index;
        const auto length = readWord(bytes_, entry, swapped);
        const auto offset = readWord(bytes_, entry + 4, swapped);
        if (offset > bytes_.size() || bytes_.size() - offset <= length)
            throw std::runtime_error("truncated message catalog");
        return std::string_view(bytes_).substr(offset, length);
    };
    for (std::uint32_t index = 0; index < count; ++index) {
        auto original = text(originals, index);
        original = original.substr(0, original.find('\0'));
        const auto translation = text(translations, index);
        if (original.empty()) {
            const auto type = headerField(translation, "Content-Type");
            const auto charset = type.find("charset=");
            if (charset != std::string_view::npos) {
                auto name = std::string(type.substr(charset + 8));
                name = name.substr(0, name.find_first_of(" ;\r"));
                for (auto &c : name)
                    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                if (name != "UTF-8" && name != "ASCII" && name != "US-ASCII" && name != "CHARSET")
                    throw std::runtime_error("message catalog is not UTF-8");
            }
            const auto forms = headerField(translation, "Plural-Forms");
            const auto count_field = forms.find("nplurals=");
            const auto rule_field =
                forms.find("plural=", count_field == std::string_view::npos ? 0 : count_field + 9);
            if (count_field != std::string_view::npos && rule_field != std::string_view::npos) {
                forms_ = std::stoul(std::string(forms.substr(count_field + 9)));
                auto rule = forms.substr(rule_field + 7);
                rule = rule.substr(0, rule.find(';'));
                rule_ = PluralRule::parse(rule);
            }
            continue;
        }
        if (!translation.empty())
            entries_.emplace(original,
                             std::string_view(translation.data(), translation.size() + 1));
    }
    if (forms_ == 0)
        forms_ = 1;
}

MessageCatalog::~MessageCatalog() = default;

std::size_t MessageCatalog::pluralForm(unsigned long long count) const {
    const auto form = rule_ ? rule_->evaluate(count) : (count != 1 ? 1 : 0);
    return form < forms_ ? static_cast<std::size_t>(form) : forms_ - 1;
}

std::string_view MessageCatalog::find(std::string_view context, std::string_view msgid, bool plural,
                                      unsigned long long count) const {
    std::string key;
    if (!context.empty()) {
        key.reserve(context.size() + 1 + msgid.size());
        key.append(context).append(1, '\4');
    }
    key.append(msgid);
    const auto found = entries_.find(key);
    if (found == entries_.end())
        return {};
    auto forms = found->second;
    for (std::size_t form = plural ? pluralForm(count) : 0; form > 0; --form) {
        const auto end = forms.find('\0');
        if (end + 1 >= forms.size())
            break;
        forms.remove_prefix(end + 1);
    }
    return forms.substr(0, forms.find('\0'));
}
} // namespace dewarper::detail
