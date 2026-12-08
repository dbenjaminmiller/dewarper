#include "dewarper/orientation.hpp"
#include "dewarper/staff_detection.hpp"
#include "parallel.hpp"
#include <opencv2/imgproc.hpp>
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
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

namespace dewarper {
namespace detail {
const unsigned char *orientationModelData();
std::size_t orientationModelSize();
} // namespace detail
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

struct RecognizedText {
    double score = 0.;
    int words = 0;
    int letters = 0;
};

class OrientationRecognizer {
  public:
    OrientationRecognizer() {
        const auto size = detail::orientationModelSize();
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
        initialized_ = size > 0 && size <= static_cast<std::size_t>(INT_MAX) &&
                       api_.Init(reinterpret_cast<const char *>(detail::orientationModelData()),
                                 static_cast<int>(size), "eng", tesseract::OEM_LSTM_ONLY, nullptr,
                                 0, &variables, &values, false, nullptr) == 0;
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
            const double confidence = iterator->Confidence(tesseract::RIL_WORD);
            if (confidence < 80.)
                continue;
            const std::unique_ptr<char[]> text(iterator->GetUTF8Text(tesseract::RIL_WORD));
            if (!text)
                continue;
            int letters = 0, digits = 0;
            const auto *character = reinterpret_cast<const unsigned char *>(text.get());
            while (*character) {
                const unsigned int codepoint = nextCodepoint(character);
                if (isLatinLetter(codepoint))
                    ++letters;
                else if (codepoint >= '0' && codepoint <= '9')
                    ++digits;
            }
            if (letters < 3 || digits > letters / 2)
                continue;
            const double reliability = (confidence - 60.) / 40.;
            result.score += std::min(letters, 12) * reliability;
            result.letters += letters;
            ++result.words;
        } while (iterator->Next(tesseract::RIL_WORD));
        return result;
    }

  private:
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
            recognizer = std::make_unique<OrientationRecognizer>();
        const auto result = recognizer->recognize(gray);
        std::lock_guard<std::mutex> lock(mutex_);
        idle_.push_back(std::move(recognizer));
        return result;
    }

  private:
    RecognizerPool() {
        silenceLeptonica();
        auto first = std::make_unique<OrientationRecognizer>();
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
            for (int i = begin; i < end; ++i) {
                const int turn = turns[i];
                cv::Mat candidate;
                if (turn == 0)
                    candidate = gray;
                else
                    cv::rotate(gray, candidate,
                               turn == 1   ? cv::ROTATE_90_COUNTERCLOCKWISE
                               : turn == 2 ? cv::ROTATE_180
                                           : cv::ROTATE_90_CLOCKWISE);
                results[turn] = RecognizerPool::instance().recognize(candidate);
            }
        });
    };
    const auto confident_winner = [&]() -> std::optional<int> {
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
            return best == 3 ? -1 : best;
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
        if (!detected_)
            detected_ = detectStaves(gray);
        return *detected_;
    }
    const cv::Mat &gray;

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

int sidewaysScoreTurn(const cv::Mat &gray, bool clear_staves) {
    cv::Mat turned;
    cv::rotate(gray, turned, cv::ROTATE_90_COUNTERCLOCKWISE);
    OrientationStaves turned_music(turned);
    if (substantialStaffEvidence(turned_music) == 0.)
        return 0;
    if (const int read = recognizedOrientation(gray, 0, 1, true); read % 2)
        return read;
    const auto ends = staffEnds(turned_music, clear_staves);
    if (ends.faint > 0 || 3 * ends.dark > ends.measured)
        return 0;
    return systemsOpenLeft(ends);
}

bool systemsUpsideDown(const StaffEnds &ends) {
    return ends.measured >= 3 && ends.right_votes >= 3 && ends.right_votes >= 3 * ends.left_votes &&
           ends.outside_right > 1.8 * ends.outside_left &&
           ends.outside_right - ends.outside_left >= .025 * ends.measured;
}

bool readsUpsideDown(const std::array<RecognizedText, 4> &readings) {
    return readings[2].letters >= 5 && readings[2].score >= 3. &&
           readings[2].score > 2. * readings[0].score;
}

bool manyUprightLines(const cv::Mat &gray) {
    cv::Mat small, ink, lines;
    const double scale = std::min(1., 1000. / std::max(gray.cols, gray.rows));
    cv::resize(gray, small, {}, scale, scale, cv::INTER_AREA);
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

int geometricOrientation(const cv::Mat &gray, int &preferred_axis) {
    auto glyphs = glyphBounds(gray);
    const auto native_glyphs = sortedGlyphs(glyphs);
    const auto native = measureRows(native_glyphs);
    for (auto &glyph : glyphs)
        glyph = {glyph.y, gray.cols - glyph.x - glyph.width, glyph.height, glyph.width};
    const auto sideways_glyphs = sortedGlyphs(glyphs);
    const auto sideways = measureRows(sideways_glyphs);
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

int detectQuarterTurn(const cv::Mat &image) {
    if (image.empty() || image.cols < 64 || image.rows < 64)
        return 0;
    const cv::Mat preview = shrunkTo(image, 2200.);
    if (preview.empty())
        return 0;
    cv::Mat gray;
    if (preview.channels() == 1)
        gray = preview;
    else
        cv::cvtColor(preview, gray, cv::COLOR_BGR2GRAY);
    double minimum = 0., maximum = 0.;
    cv::minMaxLoc(gray, &minimum, &maximum);
    if (maximum - minimum < 8.)
        return 0;
    const cv::Mat geometry_preview = shrunkTo(gray, 1600.);
    if (geometry_preview.empty())
        return 0;
    int preferred_axis = -1;
    const int geometric_orientation = geometricOrientation(geometry_preview, preferred_axis);
    bool read = false;
    std::array<RecognizedText, 4> readings;
    int candidate =
        recognizedOrientation(gray, geometric_orientation, preferred_axis, false, &read, &readings);
    OrientationStaves native_music(gray);
    std::optional<double> native_staves;
    if (candidate % 2) {
        native_staves = substantialStaffEvidence(native_music);
        if (*native_staves > 0.) {
            cv::Mat turned;
            cv::rotate(gray, turned, cv::ROTATE_90_COUNTERCLOCKWISE);
            OrientationStaves turned_music(turned);
            if (*native_staves > substantialStaffEvidence(turned_music) * 3.)
                candidate = recognizedOrientation(gray, 0, 0, true, &read, &readings);
        } else if (!read) {
            if (const int turn = sidewaysScoreTurn(gray, true))
                candidate = turn;
        }
    } else if ((preferred_axis != 0 || manyUprightLines(gray)) &&
               substantialStaffEvidence(native_music) == 0.) {
        if (const int turn = sidewaysScoreTurn(gray, false))
            return turn;
    }
    if (candidate == 0 && !read && readsUpsideDown(readings)) {
        if (!native_staves)
            native_staves = substantialStaffEvidence(native_music);
        if (*native_staves > 0. && systemsUpsideDown(staffEnds(native_music)))
            return 2;
    }
    return candidate;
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
