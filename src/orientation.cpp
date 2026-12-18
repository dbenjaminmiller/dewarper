#include "dewarper/orientation.hpp"
#include "dewarper/staff_detection.hpp"
#include "model_data.hpp"
#include "parallel.hpp"
#include "gpu_analysis.hpp"
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <tesseract/baseapi.h>
#include <tesseract/resultiterator.h>
#if TESSERACT_MAJOR_VERSION < 5
#include <tesseract/genericvector.h>
#include <tesseract/strngs.h>
#endif
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef DEWARPER_ORIENTATION_MODELS_DIR
#define DEWARPER_ORIENTATION_MODELS_DIR ""
#endif

namespace dewarper {
namespace {
struct RowAlignment {
    int baseline_pairs = 0;
    int topline_pairs = 0;
    int aligned_pairs = 0;
    int axis_pairs = 0;
    int aligned_glyphs = 0;
};

std::vector<cv::Rect> glyphBounds(const cv::Mat &gray) {
    cv::Mat ink;
    cv::adaptiveThreshold(gray, ink, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 41,
                          15);
    cv::Mat labels, statistics, centroids;
    const int count = cv::connectedComponentsWithStats(ink, labels, statistics, centroids);
    std::vector<cv::Rect> glyphs;
    for (int label = 1; label < count; ++label) {
        const int x = statistics.at<int>(label, cv::CC_STAT_LEFT);
        const int y = statistics.at<int>(label, cv::CC_STAT_TOP);
        const int width = statistics.at<int>(label, cv::CC_STAT_WIDTH);
        const int height = statistics.at<int>(label, cv::CC_STAT_HEIGHT);
        const int area = statistics.at<int>(label, cv::CC_STAT_AREA);
        if (width < 2 || width > 60 || height < 3 || height > 60 || area < 6 ||
            area < width * height * .1 || area >= width * height * .95 || width < height * .08 ||
            width >= height * 8.)
            continue;
        glyphs.emplace_back(x, y, width, height);
    }
    return glyphs;
}

std::vector<cv::Rect> sortedGlyphs(std::vector<cv::Rect> glyphs) {
    std::sort(glyphs.begin(), glyphs.end(),
              [](const auto &left, const auto &right) { return left.x < right.x; });
    return glyphs;
}

RowAlignment measureRows(const std::vector<cv::Rect> &glyphs, double slope = 0.) {
    RowAlignment result;
    std::vector<bool> supported(glyphs.size(), false);
    for (const auto &glyph : glyphs) {
        const double maximum_gap = std::max(15., glyph.height * 2.);
        const int first_x = glyph.br().x - 1;
        auto next = std::lower_bound(glyphs.begin(), glyphs.end(), first_x,
                                     [](const auto &item, int x) { return item.x < x; });
        for (; next != glyphs.end() && next->x < glyph.br().x + maximum_gap; ++next) {
            if (next->height <= glyph.height * .5 || next->height >= glyph.height * 2.)
                continue;
            const double row_rise =
                slope * ((next->x + next->width * .5) - (glyph.x + glyph.width * .5));
            const double tolerance = std::max(1.5, glyph.height * .16);
            const bool bottom_aligned =
                std::abs(next->br().y - glyph.br().y - row_rise) < tolerance;
            const bool top_aligned = std::abs(next->y - glyph.y - row_rise) < tolerance;
            if (bottom_aligned || top_aligned) {
                ++result.axis_pairs;
                supported[&glyph - glyphs.data()] = true;
                supported[next - glyphs.begin()] = true;
            }
            if (std::abs(next->height - glyph.height) <= std::max(1., glyph.height * .18))
                continue;
            result.aligned_pairs += bottom_aligned || top_aligned;
            result.baseline_pairs += bottom_aligned && !top_aligned;
            result.topline_pairs += top_aligned && !bottom_aligned;
        }
    }
    result.aligned_glyphs = static_cast<int>(std::count(supported.begin(), supported.end(), true));
    return result;
}

RowAlignment strongestSkewedRows(const std::vector<cv::Rect> &glyphs) {
    RowAlignment best;
    for (int degrees = -10; degrees <= 10; ++degrees) {
        const auto candidate = measureRows(glyphs, std::tan(degrees * CV_PI / 180.));
        if (candidate.axis_pairs > best.axis_pairs)
            best = candidate;
    }
    return best;
}

unsigned int nextCodepoint(const unsigned char *&character) {
    unsigned int codepoint = *character++;
    int continuation = 0;
    if (codepoint >= 0xc0 && codepoint < 0xe0) {
        codepoint &= 0x1f;
        continuation = 1;
    } else if (codepoint >= 0xe0 && codepoint < 0xf0) {
        codepoint &= 0x0f;
        continuation = 2;
    } else if (codepoint >= 0xf0) {
        codepoint &= 0x07;
        continuation = 3;
    }
    while (continuation-- > 0 && (*character & 0xc0) == 0x80)
        codepoint = (codepoint << 6) | (*character++ & 0x3f);
    return codepoint;
}

bool isLatinLetter(unsigned int codepoint) {
    return (codepoint >= 'A' && codepoint <= 'Z') || (codepoint >= 'a' && codepoint <= 'z') ||
           (codepoint >= 0xc0 && codepoint <= 0x24f && codepoint != 0xd7 && codepoint != 0xf7) ||
           (codepoint >= 0x1e00 && codepoint <= 0x1eff) ||
           (codepoint >= 0xfb00 && codepoint <= 0xfb06);
}

bool isHebrewLetter(unsigned int codepoint) { return codepoint >= 0x5d0 && codepoint <= 0x5ea; }

bool isArabicLetter(unsigned int codepoint) {
    return (codepoint >= 0x620 && codepoint <= 0x64a) || (codepoint >= 0x671 && codepoint <= 0x6d3);
}

bool isHanCharacter(unsigned int codepoint) {
    return (codepoint >= 0x3400 && codepoint <= 0x4dbf) ||
           (codepoint >= 0x4e00 && codepoint <= 0x9fff) ||
           (codepoint >= 0xf900 && codepoint <= 0xfaff) ||
           (codepoint >= 0x20000 && codepoint <= 0x2fa1f);
}

bool isJapaneseCharacter(unsigned int codepoint) {
    return (codepoint >= 0x3041 && codepoint <= 0x30ff) || isHanCharacter(codepoint);
}

bool isHangulSyllable(unsigned int codepoint) { return codepoint >= 0xac00 && codepoint <= 0xd7a3; }

bool isGreekLetter(unsigned int codepoint) {
    return codepoint >= 0x386 && codepoint <= 0x3ff && codepoint != 0x387;
}

bool isCyrillicLetter(unsigned int codepoint) { return codepoint >= 0x400 && codepoint <= 0x4ff; }

struct Script {
    TextScript script;
    const char *language;
    bool (*letter)(unsigned int);
    int shortest_word;
};
constexpr Script latin{TextScript::Latin, "eng", isLatinLetter, 3};
constexpr Script other_scripts[] = {
    {TextScript::Hebrew, "heb", isHebrewLetter, 2},
    {TextScript::Arabic, "ara", isArabicLetter, 2},
    {TextScript::Han, "chi_tra", isHanCharacter, 1},
    {TextScript::Japanese, "jpn", isJapaneseCharacter, 1},
    {TextScript::Hangul, "kor", isHangulSyllable, 1},
    {TextScript::Greek, "ell", isGreekLetter, 3},
    {TextScript::Cyrillic, "rus", isCyrillicLetter, 3},
};
constexpr std::pair<TextScript, const char *> script_names[] = {
    {TextScript::Latin, "latin"},       {TextScript::Hebrew, "hebrew"},
    {TextScript::Arabic, "arabic"},     {TextScript::Han, "han"},
    {TextScript::Japanese, "japanese"}, {TextScript::Hangul, "hangul"},
    {TextScript::Greek, "greek"},       {TextScript::Cyrillic, "cyrillic"},
};

std::filesystem::path modelFolder(const std::string &file) {
    std::error_code error;
    for (const auto &folder : {detail::models::carriedFolder(),
                               std::filesystem::u8path(DEWARPER_ORIENTATION_MODELS_DIR)})
        if (!folder.empty() && std::filesystem::is_regular_file(folder / file, error))
            return folder;
    return {};
}

struct RecognizedText {
    double score = 0.;
    int words = 0;
    int letters = 0;
    int characters = 0;
};

class OrientationRecognizer {
  public:
    explicit OrientationRecognizer(const Script &script) : script_(script) {
        const auto file = std::string(script.language) + ".traineddata";
        const auto embedded = detail::models::embeddedModel(file);
#if TESSERACT_MAJOR_VERSION < 5
        GenericVector<STRING> variables;
        GenericVector<STRING> values;
        for (const char *name : {"load_system_dawg", "load_freq_dawg", "load_unambig_dawg"}) {
            variables.push_back(STRING(name));
            values.push_back(STRING("0"));
        }
#else
        const std::vector<std::string> variables{"load_system_dawg", "load_freq_dawg",
                                                 "load_unambig_dawg"};
        const std::vector<std::string> values{"0", "0", "0"};
#endif
        if (embedded.data)
            initialized_ = embedded.size <= static_cast<std::size_t>(INT_MAX) &&
                           api_.Init(reinterpret_cast<const char *>(embedded.data),
                                     static_cast<int>(embedded.size), script.language,
                                     tesseract::OEM_LSTM_ONLY, nullptr, 0, &variables, &values,
                                     false, nullptr) == 0;
        else if (const auto folder = modelFolder(file); !folder.empty())
            initialized_ =
                api_.Init(folder.u8string().c_str(), script.language, tesseract::OEM_LSTM_ONLY,
                          nullptr, 0, &variables, &values, false) == 0;
        if (initialized_)
            api_.SetPageSegMode(tesseract::PSM_SPARSE_TEXT);
    }

    void silenceReports() {
        if (!initialized_)
            return;
#ifdef _WIN32
        api_.SetVariable("debug_file", "nul");
#else
        api_.SetVariable("debug_file", "/dev/null");
#endif
    }

    RecognizedText recognize(const cv::Mat &gray) {
        RecognizedText result;
        if (!initialized_)
            return result;
        api_.SetImage(gray.data, gray.cols, gray.rows, 1, static_cast<int>(gray.step));
        struct ClearOnExit {
            tesseract::TessBaseAPI &api;
            ~ClearOnExit() { api.Clear(); }
        } clear_on_exit{api_};
        api_.SetSourceResolution(300);
        if (api_.Recognize(nullptr) != 0)
            return result;
        std::unique_ptr<tesseract::ResultIterator> iterator(api_.GetIterator());
        if (!iterator)
            return result;
        do {
            const std::unique_ptr<char[]> text(iterator->GetUTF8Text(tesseract::RIL_WORD));
            if (!text)
                continue;
            int letters = 0, digits = 0;
            const auto *character = reinterpret_cast<const unsigned char *>(text.get());
            while (*character) {
                const unsigned int codepoint = nextCodepoint(character);
                ++result.characters;
                if (script_.letter(codepoint))
                    ++letters;
                else if (codepoint >= '0' && codepoint <= '9')
                    ++digits;
            }
            const double confidence = iterator->Confidence(tesseract::RIL_WORD);
            if (confidence < 80. || letters < script_.shortest_word || digits > letters / 2)
                continue;
            const double reliability = (confidence - 60.) / 40.;
            result.score += std::min(letters, 12) * reliability;
            result.letters += letters;
            ++result.words;
        } while (iterator->Next(tesseract::RIL_WORD));
        return result;
    }

  private:
    const Script &script_;
    tesseract::TessBaseAPI api_;
    bool initialized_ = false;
};

class RecognizerPool {
  public:
    static RecognizerPool &instance() {
        static RecognizerPool pool;
        return pool;
    }
    static RecognizerPool *made() { return made_.load(); }
    void releaseIdle() {
        std::vector<std::unique_ptr<OrientationRecognizer>> idle;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            idle.swap(idle_);
        }
    }
    RecognizedText recognize(const cv::Mat &gray) {
        std::unique_ptr<OrientationRecognizer> recognizer;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!idle_.empty()) {
                recognizer = std::move(idle_.back());
                idle_.pop_back();
            }
        }
        if (!recognizer)
            recognizer = std::make_unique<OrientationRecognizer>(latin);
        const auto result = recognizer->recognize(gray);
        std::lock_guard<std::mutex> lock(mutex_);
        idle_.push_back(std::move(recognizer));
        return result;
    }

  private:
    RecognizerPool() {
        silenceLeptonica();
        auto first = std::make_unique<OrientationRecognizer>(latin);
        first->silenceReports();
        idle_.push_back(std::move(first));
        made_ = this;
    }
    static void silenceLeptonica() {
#ifndef _WIN32
        constexpr int kNoMessages = 6;
        if (auto *set_severity =
                reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "setMsgSeverity")))
            set_severity(kNoMessages);
#endif
    }
    std::mutex mutex_;
    std::vector<std::unique_ptr<OrientationRecognizer>> idle_;
    inline static std::atomic<RecognizerPool *> made_{nullptr};
};

cv::Mat turned(const cv::Mat &gray, int turn) {
    if (turn == 0)
        return gray;
    cv::Mat result;
    cv::rotate(gray, result,
               turn == 1   ? cv::ROTATE_90_COUNTERCLOCKWISE
               : turn == 2 ? cv::ROTATE_180
                           : cv::ROTATE_90_CLOCKWISE);
    return result;
}

int signedTurn(int turn) { return turn == 3 ? -1 : turn; }

std::optional<int> confidentTurn(const std::array<RecognizedText, 4> &results) {
    int best = 0;
    for (int turn = 1; turn < 4; ++turn)
        if (results[turn].score > results[best].score)
            best = turn;
    double runner_up = 0.;
    for (int turn = 0; turn < 4; ++turn)
        if (turn != best)
            runner_up = std::max(runner_up, results[turn].score);
    const auto &winner = results[best];
    if (winner.words >= 2 && winner.letters >= 10 && winner.score >= 7. &&
        winner.score > runner_up * 1.45 && winner.score - runner_up >= 4.)
        return best;
    return std::nullopt;
}

int recognizedOrientation(const cv::Mat &gray, int geometric_orientation, int preferred_axis,
                          bool require_preferred_axis = false, bool *read = nullptr,
                          std::array<RecognizedText, 4> *readings = nullptr) {
    if (read)
        *read = true;
    std::array<RecognizedText, 4> own;
    auto &results = readings ? *readings : own;
    results = {};
    const auto recognize_turns = [&](const std::vector<int> &turns) {
        detail::parallelChunks(static_cast<int>(turns.size()), 1, [&](int begin, int end) {
            for (int i = begin; i < end; ++i)
                results[turns[i]] = RecognizerPool::instance().recognize(turned(gray, turns[i]));
        });
    };
    const auto confident_winner = [&]() -> std::optional<int> {
        if (const auto winner = confidentTurn(results))
            return signedTurn(*winner);
        return std::nullopt;
    };
    if (preferred_axis >= 0) {
        recognize_turns({preferred_axis, preferred_axis + 2});
        if (const auto winner = confident_winner())
            return *winner;
        if (preferred_axis == 1) {
            const bool counterclockwise = results[1].score > results[3].score;
            const auto &reading = results[counterclockwise ? 1 : 3],
                       &other = results[counterclockwise ? 3 : 1];
            if (reading.letters >= 8 && reading.score >= 5. && other.words == 0)
                return counterclockwise ? 1 : -1;
        }
        if (require_preferred_axis) {
            if (read)
                *read = false;
            return geometric_orientation;
        }
    }
    std::vector<int> remaining;
    for (int turn = 0; turn < 4; ++turn)
        if (preferred_axis < 0 || turn % 2 != preferred_axis)
            remaining.push_back(turn);
    recognize_turns(remaining);
    if (const auto winner = confident_winner())
        return *winner;
    if (read)
        *read = false;
    return geometric_orientation;
}

class OrientationStaves {
  public:
    explicit OrientationStaves(const cv::Mat &image) : gray(image) {}
    const std::vector<StaffTrace> &traces() {
        if (!detected_) {
            try {
                detected_ = detectStaves(gray);
            } catch (const std::exception &) {
                detected_.emplace();
            }
        }
        return *detected_;
    }
    const cv::Mat gray;

  private:
    std::optional<std::vector<StaffTrace>> detected_;
};

void extendRowSpan(const StaffTrace &staff, double &top, double &bottom) {
    for (const auto &column : staff.y)
        for (const double y : column)
            if (std::isfinite(y)) {
                top = std::min(top, y);
                bottom = std::max(bottom, y);
            }
}

double substantialStaffEvidence(OrientationStaves &evidence) {
    const auto &gray = evidence.gray;
    try {
        const auto &staves = evidence.traces();
        double left = gray.cols, right = 0., top = gray.rows, bottom = 0.;
        double ruled_area = 0.;
        for (const auto &staff : staves) {
            left = std::min(left, staff.x.front());
            right = std::max(right, staff.x.back());
            ruled_area += (staff.x.back() - staff.x.front()) * staff.spacing() * 4.;
            extendRowSpan(staff, top, bottom);
        }
        const double image_area = static_cast<double>(gray.total());
        if ((right - left) * (bottom - top) < image_area * .25 || ruled_area < image_area * .04)
            return 0.;
        return ruled_area / image_area;
    } catch (const std::exception &) {
        return 0.;
    }
}

struct StaffEnds {
    double outside_left = 0., outside_right = 0.;
    int left_votes = 0, right_votes = 0;
    int measured = 0;
    int faint = 0, dark = 0;
};

enum class StaffClarity { Clear, Faint, Dark };
StaffClarity staffClarity(const StaffTrace &staff, const cv::Mat &ink) {
    int lines = 0, inked_lines = 0, spaces = 0, inked_spaces = 0;
    const auto inked = [&](double x, double y, int reach) {
        const int column = cvRound(x), row = cvRound(y);
        for (int near = std::max(0, row - reach); near <= std::min(ink.rows - 1, row + reach);
             ++near)
            if (ink.at<std::uint8_t>(near, column))
                return true;
        return false;
    };
    for (std::size_t i = 0; i < staff.x.size() && i < staff.y.size(); ++i) {
        const double x = staff.x[i];
        if (!(x >= 0. && x <= ink.cols - 1.))
            continue;
        for (int line = 0; line < 5; ++line) {
            const double y = staff.y[i][line];
            if (!(y >= 0. && y <= ink.rows - 1.))
                continue;
            ++lines;
            inked_lines += inked(x, y, 1);
            const double next = line < 4 ? staff.y[i][line + 1] : NAN;
            if (next >= 0. && next <= ink.rows - 1.) {
                ++spaces;
                inked_spaces += inked(x, (y + next) / 2., 0);
            }
        }
    }
    if (lines == 0 || spaces == 0)
        return StaffClarity::Faint;
    if (inked_spaces > .5 * spaces)
        return StaffClarity::Dark;
    return inked_lines >= .8 * lines ? StaffClarity::Clear : StaffClarity::Faint;
}

StaffEnds staffEnds(OrientationStaves &evidence, bool clear_only = false) {
    const auto &gray = evidence.gray;
    StaffEnds ends;
    try {
        const auto &staves = evidence.traces();
        cv::Mat ink;
        cv::threshold(gray, ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        for (const auto &staff : staves) {
            const double spacing = staff.spacing();
            if (staff.x.size() < 2 || !(spacing > 0))
                continue;
            double top = gray.rows, bottom = 0.;
            extendRowSpan(staff, top, bottom);
            const auto density = [&](double from, double to) {
                const cv::Rect box = cv::Rect(static_cast<int>(from), static_cast<int>(top),
                                              std::max(1, static_cast<int>(to - from)),
                                              static_cast<int>(bottom - top) + 1) &
                                     cv::Rect(0, 0, gray.cols, gray.rows);
                return box.area() > 0 ? cv::countNonZero(ink(box)) / double(box.area()) : 0.;
            };
            const double first = staff.x.front(), last = staff.x.back();
            if (clear_only) {
                const bool surrounded =
                    (density(first - 4. * spacing, first - .5 * spacing) > .6 &&
                     density(first - 8. * spacing, first - 4. * spacing) > .6) ||
                    (density(last + .5 * spacing, last + 4. * spacing) > .6 &&
                     density(last + 4. * spacing, last + 8. * spacing) > .6);
                auto clarity = staffClarity(staff, ink);
                if (clarity == StaffClarity::Clear && surrounded)
                    clarity = StaffClarity::Dark;
                if (clarity != StaffClarity::Clear) {
                    ++(clarity == StaffClarity::Dark ? ends.dark : ends.faint);
                    continue;
                }
            }
            ends.outside_left += density(first - 4. * spacing, first - .5 * spacing);
            ends.outside_right += density(last + .5 * spacing, last + 4. * spacing);
            const double opening = density(first, first + 5. * spacing),
                         close = density(last - 5. * spacing, last);
            if (opening > close * 1.25)
                ++ends.left_votes;
            else if (close > opening * 1.25)
                ++ends.right_votes;
            ++ends.measured;
        }
    } catch (const std::exception &) {
    }
    return ends;
}

int systemsOpenLeft(const StaffEnds &ends) {
    if (ends.measured >= 2) {
        const double least = std::min(ends.outside_left, ends.outside_right),
                     most = std::max(ends.outside_left, ends.outside_right);
        if (most > 1.8 * least && most - least >= .025 * ends.measured)
            return ends.outside_left > ends.outside_right ? 1 : -1;
    }
    if (ends.left_votes >= 2 && ends.left_votes > ends.right_votes * 2)
        return 1;
    if (ends.right_votes >= 2 && ends.right_votes > ends.left_votes * 2)
        return -1;
    return 0;
}

double staffWriting(const StaffTrace &staff, const cv::Mat &gray) {
    if (staff.x.size() < 2 || staff.x.size() != staff.y.size())
        return -1.;
    const double span = staff.x.back() - staff.x.front();
    if (span < .35 * gray.cols || staff.spacing() < 5.)
        return -1.;
    std::array<int, 256> levels{};
    int count = 0;
    for (std::size_t i = 1; i < staff.x.size(); ++i) {
        const auto &a = staff.y[i - 1], &b = staff.y[i];
        const double left = staff.x[i - 1], right = staff.x[i];
        const int first = cvCeil(std::max({0., left, staff.x.front() + .06 * span}));
        const int last =
            cvCeil(std::min({static_cast<double>(gray.cols), right, staff.x.back() - .06 * span}));
        for (int x = first; x < last; ++x) {
            const double t = (x - left) / (right - left);
            const double top = (1. - t) * a.front() + t * b.front();
            const double bottom = (1. - t) * a.back() + t * b.back();
            for (const double p : {-2.4, -1.6, -.8, .5, 1.5, 2.5, 3.5, 4.8, 5.6, 6.4}) {
                const double y = top + .25 * p * (bottom - top);
                if (y >= 0. && y < gray.rows - .5) {
                    ++levels[gray.at<std::uint8_t>(cvRound(y), x)];
                    ++count;
                }
            }
        }
    }
    if (count < 6. * span)
        return -1.;
    int paper = 0;
    for (int seen = 0; seen + levels[paper] < count / 2; ++paper)
        seen += levels[paper];
    if (paper < 100)
        return -1.;
    int dark = 0;
    for (int i = 0; i < .73 * paper; ++i)
        dark += levels[i];
    return static_cast<double>(dark) / count;
}

int trailingStaves(OrientationStaves &evidence) {
    const auto &staves = evidence.traces();
    if (staves.size() < 6)
        return 0;
    std::vector<double> writing;
    double previous = -1.;
    for (const auto &staff : staves) {
        double top = evidence.gray.rows, bottom = 0.;
        extendRowSpan(staff, top, bottom);
        if (top <= previous)
            return 0;
        previous = bottom;
        const double share = staffWriting(staff, evidence.gray);
        if (share < 0.)
            return 0;
        writing.push_back(share);
    }
    const auto filled = [](double value) { return value >= .012; };
    const auto count = std::count_if(writing.begin(), writing.end(), filled);
    if (count < 2)
        return 0;
    const auto trails = [&] {
        const double last = writing.back(), next = writing[writing.size() - 2];
        if (last + next < .012 && count >= 3 &&
            std::count_if(writing.begin(), writing.begin() + 3, filled) >= 2)
            return true;
        return writing.size() >= 10 &&
               std::all_of(writing.begin() + writing.size() / 2, writing.end(),
                           [](double value) { return value < .002; });
    };
    const bool bottom = trails();
    std::reverse(writing.begin(), writing.end());
    return bottom ? 1 : trails() ? -1 : 0;
}

int repeatedClefs(OrientationStaves &music, bool right);

int sidewaysScoreTurn(const cv::Mat &gray, OrientationStaves &turned_music, bool clear_staves) {
    const bool substantial = substantialStaffEvidence(turned_music) > 0.;
    const auto music = staffEnds(turned_music);
    if (music.measured >= 6 && (substantial || music.measured < 8)) {
        for (bool right : {false, true}) {
            const int votes = right ? music.right_votes : music.left_votes;
            if (4 * votes >= 3 * music.measured &&
                repeatedClefs(turned_music, right) >=
                    (music.measured >= 8 ? (music.measured + 1) / 2 : music.measured - 1) &&
                repeatedClefs(turned_music, !right) < 2)
                return right ? -1 : 1;
        }
    }
    if (!substantial)
        return 0;
    if (const int read = recognizedOrientation(gray, 0, 1, true); read % 2)
        return read;
    if (const int turn = trailingStaves(turned_music))
        return turn;
    const auto ends = clear_staves ? staffEnds(turned_music, true) : music;
    if (ends.faint > 0 || 3 * ends.dark > ends.measured)
        return 0;
    return systemsOpenLeft(ends);
}

bool systemsUpsideDown(const StaffEnds &ends) {
    return ends.measured >= 3 && ends.right_votes >= 3 && ends.right_votes >= 3 * ends.left_votes &&
           ends.outside_right > 1.8 * ends.outside_left &&
           ends.outside_right - ends.outside_left >= .025 * ends.measured;
}

cv::Mat staffEndPatch(const cv::Mat &gray, cv::Point2d end, double pitch, double offset,
                      int columns) {
    if (!(pitch >= 5. && pitch <= gray.rows / 8.))
        return {};
    end.x += offset * pitch;
    const double width = columns * .25 * pitch;
    if (!(end.x >= .5 * width && end.x < gray.cols - .5 * width && end.y >= 3.5 * pitch &&
          end.y < gray.rows - 3.5 * pitch))
        return {};
    cv::Mat patch, sample;
    cv::getRectSubPix(gray, {cvRound(width), cvRound(7. * pitch)}, end, patch);
    cv::resize(patch, sample, {columns, 28}, 0., 0., cv::INTER_AREA);
    return sample;
}

int repeatedClefs(OrientationStaves &music, bool right) {
    std::vector<cv::Mat> marks;
    for (const auto &staff : music.traces()) {
        const auto &end = right ? staff.right : staff.left;
        if (!end || staff.x.size() < 2 || staff.x.back() - staff.x.front() < .35 * music.gray.cols)
            continue;
        const double pitch = staff.spacing();
        cv::Mat sample = staffEndPatch(music.gray, *end, pitch, right ? -2.5 : 2.5, 16);
        if (sample.empty())
            continue;
        double low = 0., high = 0.;
        cv::minMaxLoc(sample, &low, &high);
        if (high < 100. || low > .62 * high)
            continue;
        const cv::Mat ink = sample < high * .73;
        const auto top = cv::moments(ink.rowRange(0, 4), true);
        const auto bottom = cv::moments(ink.rowRange(24, 28), true);
        if (top.m00 < 3. || bottom.m00 < 3. || cv::countNonZero(ink.rowRange(6, 22)) < 30)
            continue;
        const double a = top.m10 / top.m00, b = bottom.m10 / bottom.m00;
        if (a - b < .75 || a - b > 9.)
            continue;
        double light = 0., dark = 255.;
        for (int y : {8, 12, 16, 20}) {
            const double level = cv::mean(sample.rowRange(y - 1, y + 1))[0];
            light = std::max(light, level);
            dark = std::min(dark, level);
        }
        if (light - dark < .06 * high)
            continue;

        cv::Mat centered;
        cv::getRectSubPix(sample, {12, 28}, cv::Point2d((a + b) * .5, 13.5), centered);
        centered.convertTo(sample, CV_32F, 1., -cv::mean(centered)[0]);
        cv::normalize(sample, sample);
        marks.push_back(sample);
    }
    int most = 0;
    for (const auto &mark : marks) {
        int matches = 0;
        for (const auto &other : marks)
            matches += mark.dot(other) >= .65;
        most = std::max(most, matches);
    }
    return most;
}

int pairedBrackets(OrientationStaves &music, bool right) {
    std::optional<cv::Point2d> open;
    int pairs = 0;
    for (const auto &staff : music.traces()) {
        const auto &end = right ? staff.right : staff.left;
        if (!end || staffWriting(staff, music.gray) < .012)
            continue;
        const double pitch = staff.spacing();
        cv::Mat sample = staffEndPatch(music.gray, *end, pitch, right ? -1. : 1., 24);
        if (sample.empty())
            continue;
        if (right)
            cv::flip(sample, sample, 1);
        double high = 0.;
        cv::minMaxLoc(sample, nullptr, &high);
        const cv::Mat ink = sample < high * .73;
        int spaces = 0;
        for (int y : {8, 12, 16, 20})
            spaces += cv::countNonZero(ink.row(y).colRange(13, 23)) >= 2;
        if (spaces < 2)
            continue;
        int above = 0, below = 0;
        for (int x = 0; x < 12; ++x) {
            const auto col = ink.col(x);
            if (cv::countNonZero(col.rowRange(6, 22)) < 14)
                continue;
            const int top = cv::countNonZero(col.rowRange(0, 5));
            const int bottom = cv::countNonZero(col.rowRange(23, 28));
            above += top >= 4 && bottom <= 1;
            below += bottom >= 4 && top <= 1;
        }
        if (open && above >= 2 && std::abs(open->x - end->x) < 2. * pitch &&
            end->y - open->y > 6. * pitch && end->y - open->y < 19. * pitch)
            ++pairs;
        open = below >= 2 ? end : std::nullopt;
    }
    return pairs;
}

int bassClefs(OrientationStaves &music, bool right) {
    int count = 0;
    for (const auto &staff : music.traces()) {
        const auto &end = right ? staff.right : staff.left;
        if (!end || staff.x.size() < 2 || staff.x.back() - staff.x.front() < .35 * music.gray.cols)
            continue;
        cv::Mat sample = staffEndPatch(music.gray, *end, staff.spacing(), right ? -1.75 : 1.75, 28);
        if (sample.empty())
            continue;
        if (right)
            cv::flip(sample, sample, -1);
        double high = 0.;
        cv::minMaxLoc(sample, nullptr, &high);
        if (high < 100.)
            continue;
        cv::Mat avg;
        cv::reduce(sample, avg, 1, cv::REDUCE_AVG, CV_8U);
        cv::subtract(cv::repeat(avg, 1, sample.cols), sample, sample);
        const auto found = [&] {
            for (int y = 6; y <= 8; ++y) {
                for (int x = 13; x <= 24; ++x) {
                    const auto at = [&](int dx, int dy, int w = 2, int h = 2) {
                        return cv::mean(sample(cv::Rect(x + dx, y + dy, w, h)))[0];
                    };
                    const double dots = std::min(at(0, 0), at(0, 4));
                    if (dots < .14 * high)
                        continue;
                    const double arc =
                        std::min(std::max(at(-4, 0), at(-3, 0)), std::max(at(-4, 4), at(-3, 4)));
                    const double bulb = std::max(at(-10, 1, 3, 4), at(-9, 1, 3, 4));
                    const double gap = std::max({at(0, 8), at(2, 0), at(2, 4), at(-9, 8)});
                    if (std::min({dots, arc, bulb}) > gap + .14 * high)
                        return true;
                }
            }
            return false;
        };
        count += found();
    }
    return count;
}

bool clefsOnRight(OrientationStaves &music, const StaffEnds &ends) {
    if (ends.measured < 4 || ends.right_votes < ends.left_votes)
        return false;
    const int right = repeatedClefs(music, true);
    if (ends.measured >= 8 && 3 * ends.right_votes >= ends.measured) {
        const int bass = bassClefs(music, true);
        if (bass >= 3 &&
            ((right >= 2 && 3 * (right + bass) >= ends.measured) ||
             (bass >= 4 && 2 * bass >= ends.measured)) &&
            repeatedClefs(music, false) < 2 && bassClefs(music, false) < 2)
            return true;
    }
    const bool denser = ends.right_votes >= 3 && ends.right_votes > 2 * ends.left_votes;
    if ((right >= 4 && 2 * right >= ends.measured) ||
        (denser && right >= 3 && 4 * right >= ends.measured))
        return repeatedClefs(music, false) < 2;
    if (ends.measured < 6 || ends.right_votes < 3 || ends.right_votes <= ends.left_votes)
        return false;
    const int pairs = pairedBrackets(music, true);
    return pairs >= 3 && (denser ? 4 : 3) * pairs >= ends.measured &&
           !pairedBrackets(music, false) && repeatedClefs(music, false) < 2;
}

bool endRepeat(const cv::Mat &gray, const StaffTrace &staff) {
    if (!staff.right)
        return false;
    auto patch = staffEndPatch(gray, *staff.right, staff.spacing(), -.75, 20);
    if (patch.empty())
        return false;
    double white = 0.;
    cv::minMaxLoc(patch, nullptr, &white);
    if (white < 100.)
        return false;
    cv::Mat bars = patch < white * .76;
    const auto bar = [&](int x) { return cv::countNonZero(bars.col(x).rowRange(7, 21)) >= 11; };
    for (int x = 7; x <= 14; ++x) {
        if (!bar(x))
            continue;
        bool second = false;
        for (int j = x + 2; j <= std::min(x + 6, 19); ++j)
            second |= bar(j) && !bar(j - 1);
        if (!second)
            continue;
        for (int j = x - 7; j <= x - 3; ++j) {
            const auto level = [&](int y) { return cv::mean(patch(cv::Rect(j, y - 1, 2, 2)))[0]; };
            if (std::max(level(12), level(16)) + .22 * white < std::min(level(8), level(20)))
                return true;
        }
    }
    return false;
}

bool consistentReversedSystems(OrientationStaves &music, const StaffEnds &ends) {
    if (ends.measured < 12 || ends.left_votes != 0 || 5 * ends.right_votes < 4 * ends.measured ||
        ends.outside_right <= 1.8 * ends.outside_left ||
        ends.outside_right - ends.outside_left < .0035 * ends.measured ||
        ends.outside_right >= .18 * ends.measured)
        return false;
    const auto &staves = music.traces();
    const auto written = std::count_if(staves.begin(), staves.end(), [&](const StaffTrace &staff) {
        return staffWriting(staff, music.gray) >= .025;
    });
    if (3 * written < ends.measured)
        return false;
    const auto repeats = std::count_if(staves.begin(), staves.end(), [&](const StaffTrace &staff) {
        return endRepeat(music.gray, staff);
    });
    return 2 * repeats < ends.measured;
}

bool readsUpsideDown(const std::array<RecognizedText, 4> &readings) {
    return readings[2].letters >= 5 && readings[2].score >= 3. &&
           readings[2].score > 2. * readings[0].score;
}

bool wellRead(const RecognizedText &reading) { return reading.letters >= .4 * reading.characters; }

using ScriptReadings = std::array<std::array<RecognizedText, 4>, std::size(other_scripts)>;

bool readsNoScript(const ScriptReadings &results, int axis) {
    bool text = false;
    for (const auto &readings : results)
        for (const int turn : {axis, axis + 2}) {
            const auto &reading = readings[turn];
            // Vertical CJK read upright yields few letters among few characters.
            if (reading.letters >= 10 ||
                (reading.letters >= 5 && reading.letters * 8 >= reading.characters))
                return false;
            text = text || reading.characters >= 30;
        }
    return text;
}

std::optional<PageOrientation> otherScriptOrientation(const cv::Mat &gray, int axis,
                                                      const std::array<RecognizedText, 4> &latin) {
    double strongest = 0.;
    for (const auto &reading : latin)
        strongest = std::max(strongest, reading.score);
    ScriptReadings results{};
    const auto read_axis = [&](int turn_axis) -> std::optional<PageOrientation> {
        const auto read = [&](const cv::Mat &upright, const cv::Mat &inverted) {
            detail::parallelChunks(
                static_cast<int>(std::size(other_scripts)), 1, [&](int begin, int end) {
                    for (int i = begin; i < end; ++i) {
                        OrientationRecognizer recognizer(other_scripts[i]);
                        results[i][turn_axis] = recognizer.recognize(upright);
                        results[i][turn_axis + 2] = recognizer.recognize(inverted);
                    }
                });
        };
        const cv::Mat upright = turned(gray, turn_axis), inverted = turned(gray, turn_axis + 2);
        const cv::Rect band(0, upright.rows * 2 / 5, upright.cols, upright.rows / 5);
        read(upright(band), inverted(band));
        if (readsNoScript(results, turn_axis))
            return std::nullopt;
        const auto center = results;
        read(upright, inverted);
        const auto supported = [&](std::size_t i, int turn) {
            const auto &reading = results[i][turn];
            if (wellRead(reading))
                return true;
            const auto &band_reading = center[i][turn];
            return turn % 2 == turn_axis && reading.letters >= 60 &&
                   4 * reading.letters >= reading.characters &&
                   reading.letters >= band_reading.letters + 24 &&
                   reading.score > 4. * results[i][(turn + 2) % 4].score &&
                   4 * band_reading.letters >= band_reading.characters &&
                   confidentTurn(center[i]) == turn;
        };
        std::optional<PageOrientation> chosen;
        for (std::size_t i = 0; i < std::size(other_scripts); ++i)
            if (const auto turn = confidentTurn(results[i]);
                turn && supported(i, *turn) && results[i][*turn].score > strongest) {
                strongest = results[i][*turn].score;
                chosen = PageOrientation{signedTurn(*turn), other_scripts[i].script};
            }
        return chosen;
    };
    if (const auto turn = read_axis(std::max(axis, 0)); turn || axis >= 0)
        return turn;
    return read_axis(1);
}

bool manyUprightLines(const cv::Mat &gray) {
    cv::Mat small, ink, lines;
    const double scale = std::min(1., 1000. / std::max(gray.cols, gray.rows));
    detail::resizeArea(gray, small, {}, scale);
    cv::threshold(small, ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    cv::dilate(ink, ink, cv::getStructuringElement(cv::MORPH_RECT, {3, 1}));
    cv::morphologyEx(ink, lines, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, {1, std::max(8, small.rows / 8)}));
    cv::Mat columns;
    cv::reduce(lines, columns, 0, cv::REDUCE_MAX);
    int count = 0;
    for (int x = 0; x < columns.cols; ++x)
        count += columns.at<std::uint8_t>(0, x) && (x == 0 || !columns.at<std::uint8_t>(0, x - 1));
    return count >= 15;
}

bool withoutMusic(OrientationStaves &native, OrientationStaves &turned) {
    return !manyUprightLines(native.gray) && !manyUprightLines(turned.gray) &&
           native.traces().empty() && turned.traces().empty();
}

int geometricOrientation(const cv::Mat &gray, int &preferred_axis, int &aligned_glyphs) {
    auto glyphs = glyphBounds(gray);
    const auto native_glyphs = sortedGlyphs(glyphs);
    const auto native = measureRows(native_glyphs);
    for (auto &glyph : glyphs)
        glyph = {glyph.y, gray.cols - glyph.x - glyph.width, glyph.height, glyph.width};
    const auto sideways_glyphs = sortedGlyphs(glyphs);
    const auto sideways = measureRows(sideways_glyphs);
    aligned_glyphs = std::max(native.aligned_glyphs, sideways.aligned_glyphs);
    if (native.axis_pairs > std::max(1, sideways.axis_pairs) * 3 && native.aligned_glyphs >= 18)
        preferred_axis = 0;
    else if (sideways.axis_pairs > std::max(1, native.axis_pairs) * 3 &&
             sideways.aligned_glyphs >= 18)
        preferred_axis = 1;
    const int stronger = std::max(sideways.baseline_pairs, sideways.topline_pairs);
    const int weaker = std::min(sideways.baseline_pairs, sideways.topline_pairs);
    if (sideways.aligned_pairs >= 50 &&
        sideways.aligned_pairs > std::max(1, native.aligned_pairs) * 3 &&
        stronger > weaker * 1.25 && stronger - weaker >= 18)
        return sideways.baseline_pairs > sideways.topline_pairs ? 1 : -1;

    if (sideways.axis_pairs < 24 || sideways.aligned_glyphs < 18 ||
        sideways.axis_pairs <= std::max(1, native.axis_pairs) * 1.7)
        return 0;
    const auto skewed_sideways = strongestSkewedRows(sideways_glyphs);
    const auto skewed_native = strongestSkewedRows(native_glyphs);
    const int direction_votes =
        std::max(skewed_sideways.baseline_pairs, skewed_sideways.topline_pairs);
    const int opposing_votes =
        std::min(skewed_sideways.baseline_pairs, skewed_sideways.topline_pairs);
    if (skewed_sideways.axis_pairs <= std::max(1, skewed_native.axis_pairs) * 3 ||
        skewed_sideways.aligned_glyphs < 18 || direction_votes < 10 ||
        direction_votes < opposing_votes * 1.5 || direction_votes - opposing_votes < 6)
        return 0;
    return skewed_sideways.baseline_pairs > skewed_sideways.topline_pairs ? 1 : -1;
}

cv::Mat shrunkTo(const cv::Mat &image, double longest) {
    const double scale = std::min(1., longest / std::max(image.cols, image.rows));
    if (cvRound(image.cols * scale) < 1 || cvRound(image.rows * scale) < 1)
        return {};
    if (scale < 1.) {
        cv::Mat shrunk;
        cv::resize(image, shrunk, {}, scale, scale, cv::INTER_LINEAR);
        return shrunk;
    }
    return image;
}
} // namespace

PageOrientation detectOrientation(const cv::Mat &image) {
    if (image.empty() || image.cols < 64 || image.rows < 64)
        return {};
    const cv::Mat preview = shrunkTo(image, 2200.);
    if (preview.empty())
        return {};
    cv::Mat gray;
    if (preview.channels() == 1)
        gray = preview;
    else
        cv::cvtColor(preview, gray, cv::COLOR_BGR2GRAY);
    double minimum = 0., maximum = 0.;
    cv::minMaxLoc(gray, &minimum, &maximum);
    if (maximum - minimum < 8.)
        return {};
    const cv::Mat geometry_preview = shrunkTo(gray, 1600.);
    if (geometry_preview.empty())
        return {};
    int preferred_axis = -1, aligned_glyphs = 0;
    const int geometric_orientation =
        geometricOrientation(geometry_preview, preferred_axis, aligned_glyphs);
    bool read = false;
    std::array<RecognizedText, 4> readings;
    int candidate =
        recognizedOrientation(gray, geometric_orientation, preferred_axis, false, &read, &readings);
    OrientationStaves native_music(gray), turned_music(turned(gray, 1));
    std::optional<double> native_staves;
    if (candidate % 2) {
        native_staves = substantialStaffEvidence(native_music);
        if (*native_staves > 0.) {
            if (*native_staves > substantialStaffEvidence(turned_music) * 3.)
                candidate = recognizedOrientation(gray, 0, 0, true, &read, &readings);
        } else if (!read) {
            if (const int turn = sidewaysScoreTurn(gray, turned_music, true))
                candidate = turn;
        }
    } else if ((preferred_axis != 0 || manyUprightLines(gray)) &&
               substantialStaffEvidence(native_music) == 0.) {
        if (const int turn = sidewaysScoreTurn(gray, turned_music, false))
            return {turn};
    }
    if (!candidate && !read && preferred_axis == 0 && gray.cols > gray.rows &&
        substantialStaffEvidence(native_music) == 0. &&
        substantialStaffEvidence(turned_music) > 0.) {
        if (const int turn = trailingStaves(turned_music))
            return {turn};
    }
    if (candidate == 0 && !read) {
        if (!native_staves)
            native_staves = substantialStaffEvidence(native_music);
        if (*native_staves > 0.) {
            const auto ends = staffEnds(native_music);
            if ((readsUpsideDown(readings) && systemsUpsideDown(ends)) ||
                (*native_staves >= .10 && consistentReversedSystems(native_music, ends)) ||
                clefsOnRight(native_music, ends))
                return {2};
        }
    }
    if (!(read && wellRead(readings[(candidate + 4) % 4])) && aligned_glyphs >= 60 &&
        withoutMusic(native_music, turned_music)) {
        const int axis = preferred_axis >= 0 ? preferred_axis : read ? (candidate + 4) % 2 : -1;
        if (const auto other = otherScriptOrientation(gray, axis, readings))
            return *other;
    }
    return {candidate};
}

int detectQuarterTurn(const cv::Mat &image) { return detectOrientation(image).quarter_turns; }

const char *scriptName(TextScript script) {
    for (const auto &[named, name] : script_names)
        if (named == script)
            return name;
    return "latin";
}

std::optional<TextScript> namedScript(std::string_view name) {
    for (const auto &[script, named] : script_names)
        if (name == named)
            return script;
    return std::nullopt;
}

void applyQuarterTurn(cv::Mat &image, int quarter_turns) {
    if (quarter_turns == 1)
        cv::rotate(image, image, cv::ROTATE_90_COUNTERCLOCKWISE);
    else if (quarter_turns == -1)
        cv::rotate(image, image, cv::ROTATE_90_CLOCKWISE);
    else if (quarter_turns == 2 || quarter_turns == -2)
        cv::rotate(image, image, cv::ROTATE_180);
    else if (quarter_turns != 0)
        throw std::invalid_argument("quarter turns must be between -2 and 2");
}

void releaseIdleRecognizers() noexcept {
    try {
        if (auto *pool = RecognizerPool::made())
            pool->releaseIdle();
    } catch (...) {
    }
}
} // namespace dewarper
