#pragma once

#include <wx/string.h>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <string>

namespace dewarper::gui {
inline wxString canonicalNumber(double value) {
    std::string text;
    for (int digits = std::numeric_limits<double>::digits10;
         digits <= std::numeric_limits<double>::max_digits10; ++digits) {
        std::ostringstream output;
        output.imbue(std::locale::classic());
        output << std::setprecision(digits) << value;
        text = output.str();
        std::istringstream input(text);
        input.imbue(std::locale::classic());
        double parsed = 0.;
        if (input >> parsed && parsed == value)
            break;
    }
    return wxString::FromUTF8(text.c_str());
}

inline std::optional<int> signedWholeNumber(const wxString &text) {
    const auto number = text.Strip(wxString::both);
    long long value = 0;
    if (number == "-" || number == "+" || !number.ToLongLong(&value) ||
        value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
        return std::nullopt;
    return static_cast<int>(value);
}

inline std::optional<int> boundedInteger(double value) {
    if (!std::isfinite(value) || std::trunc(value) != value ||
        value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
        return std::nullopt;
    return static_cast<int>(value);
}
} // namespace dewarper::gui
