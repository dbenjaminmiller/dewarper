#pragma once
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dewarper {
enum class TextScript { Latin, Hebrew, Arabic, Han, Japanese, Hangul, Greek, Cyrillic };
const char *scriptName(TextScript script);
std::optional<TextScript> namedScript(std::string_view name);

struct PageOrientation {
    int quarter_turns = 0; // counterclockwise, -1 to 2
    TextScript script = TextScript::Latin;
};
PageOrientation detectOrientation(const cv::Mat &image);
int detectQuarterTurn(const cv::Mat &image);
void applyQuarterTurn(cv::Mat &image, int quarter_turns);
enum class TextLayout { Line, Word, Character };
struct RecognizedWord {
    std::string text;
    double confidence = 0.;
    cv::Rect box;
};
std::vector<RecognizedWord> recognizeWords(const cv::Mat &gray, TextLayout layout,
                                           const std::string &characters = {});
void releaseIdleRecognizers() noexcept;
} // namespace dewarper
