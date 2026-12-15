#include "dewarper/orientation.hpp"
#include "dewarper/pipeline.hpp"
#include <opencv2/imgproc.hpp>
#include <tiffio.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <chrono>

namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
cv::Mat textPage(bool landscape = false) {
    cv::Mat image(landscape ? 850 : 1200, landscape ? 1200 : 850, CV_8UC3,
                  cv::Scalar(245, 245, 245));
    for (int y = 100; y < image.rows - 100; y += 40)
        cv::putText(image, "The little birds fly above the old field.", {80, y},
                    cv::FONT_HERSHEY_SIMPLEX, .65, cv::Scalar(25, 25, 25), 1, cv::LINE_AA);
    return image;
}
cv::Mat musicPage() {
    auto image = textPage();
    image.setTo(cv::Scalar(245, 245, 245));
    for (int y = 130; y < 1050; y += 145) {
        for (int row = 0; row < 5; ++row)
            cv::line(image, {80, y + row * 10}, {770, y + row * 10}, cv::Scalar(30, 30, 30), 1,
                     cv::LINE_AA);
        for (int x = 110; x < 750; x += 90) {
            cv::ellipse(image, {x, y + 25}, {6, 4}, -20, 0, 360, cv::Scalar(25, 25, 25), cv::FILLED,
                        cv::LINE_AA);
            cv::line(image, {x + 6, y + 25}, {x + 6, y - 10}, cv::Scalar(25, 25, 25));
        }
        cv::putText(image, "The little birds fly above the old field.", {90, y + 70},
                    cv::FONT_HERSHEY_SIMPLEX, .65, cv::Scalar(25, 25, 25), 1, cv::LINE_AA);
    }
    return image;
}
enum class ScoreLettering { Tempo, None, Dynamics };
cv::Mat bareScore(ScoreLettering lettering) {
    cv::Mat image(1200, 850, CV_8UC3, cv::Scalar(245, 245, 245));
    const cv::Scalar ink(25, 25, 25);
    for (int system = 0; system < 4; ++system) {
        const int top = 110 + system * 270;
        for (int staff = 0; staff < 2; ++staff) {
            const int y = top + staff * 110;
            for (int line = 0; line < 5; ++line)
                cv::line(image, {90, y + line * 12}, {790, y + line * 12}, ink, 1, cv::LINE_AA);
            cv::ellipse(image, {112, y + 28}, {9, 20}, 0, 0, 360, ink, 4, cv::LINE_AA);
            cv::line(image, {118, y - 14}, {106, y + 62}, ink, 3, cv::LINE_AA);
            for (int sharp = 0; sharp < 3; ++sharp) {
                const int x = 140 + sharp * 12, height = y + 6 + sharp * 8;
                cv::line(image, {x, height - 10}, {x, height + 12}, ink, 2, cv::LINE_AA);
                cv::line(image, {x + 6, height - 12}, {x + 6, height + 10}, ink, 2, cv::LINE_AA);
                cv::line(image, {x - 3, height - 2}, {x + 9, height - 5}, ink, 3, cv::LINE_AA);
                cv::line(image, {x - 3, height + 5}, {x + 9, height + 2}, ink, 3, cv::LINE_AA);
            }
            for (int x = 200, step = 0; x < 770; x += 48, ++step) {
                const int head = y + 6 * (step % 7);
                cv::ellipse(image, {x, head}, {6, 4}, -20, 0, 360, ink, cv::FILLED, cv::LINE_AA);
                cv::line(image, {x + 5, head}, {x + 5, head - 34}, ink, 1, cv::LINE_AA);
            }
            for (int x : {440, 789})
                cv::line(image, {x, y}, {x, y + 48}, ink, 2);
            if (lettering == ScoreLettering::Dynamics)
                for (int x : {210, 396, 582})
                    cv::putText(image, "mp", {x, y + 80},
                                cv::FONT_HERSHEY_SIMPLEX | cv::FONT_ITALIC, .8, ink, 2,
                                cv::LINE_AA);
        }
        cv::line(image, {90, top}, {90, top + 158}, ink, 2);
        cv::ellipse(image, {82, top + 79}, {7, 79}, 0, 90, 270, ink, 4, cv::LINE_AA);
    }
    if (lettering == ScoreLettering::Tempo)
        cv::putText(image, "Allegretto", {100, 72}, cv::FONT_HERSHEY_DUPLEX, 1., ink, 2,
                    cv::LINE_AA);
    return image;
}
cv::Mat paleScore() {
    cv::Mat image;
    bareScore(ScoreLettering::None).convertTo(image, CV_8UC3, .34, 245. * .66);
    for (int system = 0; system < 4; ++system)
        for (int staff = 0; staff < 2; ++staff) {
            const int y = 110 + system * 270 + staff * 110;
            cv::line(image, {789, y}, {789, y + 48}, cv::Scalar(25, 25, 25), 3);
        }
    cv::rectangle(image, {810, 0}, {image.cols - 1, image.rows - 1}, cv::Scalar(40, 40, 40),
                  cv::FILLED);
    return image;
}
} // namespace
int main(int argc, char **argv) {
    using namespace dewarper;
    try {
        if (argc > 1) {
            for (int i = 1; i < argc; ++i) {
                const auto raw = readImage(argv[i], 0, 0);
                const auto found = detectOrientation(raw.bgr);
                std::cout << nlohmann::json({{"input", argv[i]},
                                             {"quarter_turns", found.quarter_turns},
                                             {"script", scriptName(found.script)}})
                                 .dump()
                          << '\n';
            }
            return 0;
        }
        releaseIdleRecognizers();
        for (const auto size : {cv::Size(300000, 64), cv::Size(64, 300000)})
            require(detectQuarterTurn(cv::Mat(size, CV_8UC1, cv::Scalar(235))) == 0,
                    "a featureless thin scan supplied orientation evidence");
        for (const auto &page : {textPage(), textPage(true), musicPage()}) {
            require(detectQuarterTurn(page) == 0, "upright printed page was rotated");
            for (int turn : {-1, 1, 2}) {
                cv::Mat sideways = page.clone();
                applyQuarterTurn(sideways, turn);
                require(detectQuarterTurn(sideways) == (turn == 2 ? 2 : -turn),
                        "sideways printed page direction was not recognized");
                applyQuarterTurn(sideways, -turn);
                require(cv::norm(sideways, page, cv::NORM_INF) == 0,
                        "quarter-turn correction altered image samples");
            }
        }
        {
            auto turned = textPage();
            applyQuarterTurn(turned, 1);
            const int before = detectQuarterTurn(turned);
            releaseIdleRecognizers();
            const int after = detectQuarterTurn(turned);
            releaseIdleRecognizers();
            releaseIdleRecognizers();
            require(before == -1 && after == before && detectQuarterTurn(turned) == before,
                    "a detection after the recognizers were let go of read the page otherwise");
        }
        for (const auto lettering :
             {ScoreLettering::Tempo, ScoreLettering::None, ScoreLettering::Dynamics}) {
            const std::string name = lettering == ScoreLettering::Tempo  ? "one tempo word"
                                     : lettering == ScoreLettering::None ? "no lettering"
                                                                         : "only dynamics";
            const auto score = bareScore(lettering);
            require(detectQuarterTurn(score) == 0, "an upright score with " + name + " was turned");
            for (int turn : {-1, 1, 2}) {
                if (turn == 2 && lettering != ScoreLettering::Tempo)
                    continue;
                cv::Mat turned = score.clone();
                applyQuarterTurn(turned, turn);
                require(detectQuarterTurn(turned) == (turn == 2 ? 2 : -turn),
                        "a score with " + name + " turned by " + std::to_string(turn) +
                            " was not set upright");
            }
        }
        require(detectQuarterTurn(paleScore()) == 0,
                "an upright pale score beside dark surroundings was turned");
        for (const int value : {0, 245, 255})
            require(detectQuarterTurn(
                        cv::Mat(800, 1200, CV_8UC3, cv::Scalar(value, value, value))) == 0,
                    "blank image was rotated");
        cv::Mat tiny_gradient(24, 40, CV_8U);
        for (int y = 0; y < tiny_gradient.rows; ++y)
            for (int x = 0; x < tiny_gradient.cols; ++x)
                tiny_gradient.at<unsigned char>(y, x) = static_cast<unsigned char>(x * 6);
        require(detectQuarterTurn(tiny_gradient) == 0, "tiny non-text image was rotated");
        cv::Mat rules(800, 1200, CV_8U, cv::Scalar(245));
        for (int x = 90; x < 1150; x += 20)
            cv::line(rules, {x, 60}, {x, 740}, 25);
        require(detectQuarterTurn(rules) == 0, "ambiguous vertical rules were rotated");

        const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto folder = std::filesystem::temp_directory_path() /
                            ("dewarper-orientation-" + std::to_string(unique));
        std::filesystem::create_directories(folder);
        auto sideways = textPage();
        applyQuarterTurn(sideways, -1);
        const auto source = folder / "sideways.tif";
        const auto session_path = folder / "page.dewarper";
        writeTiff(source, sideways, ImageMetadata{150., 300., {}});
        const auto metadata_source = folder / "metadata-oriented.tif";
        writeTiff(metadata_source, sideways, ImageMetadata{150., 300., {}});
#ifdef _WIN32
        auto *tagged = TIFFOpenW(metadata_source.c_str(), "r+");
#else
        auto *tagged = TIFFOpen(metadata_source.c_str(), "r+");
#endif
        require(tagged != nullptr, "cannot create metadata orientation fixture");
        TIFFSetField(tagged, TIFFTAG_ORIENTATION, ORIENTATION_LEFTBOT);
        const bool rewritten = TIFFRewriteDirectory(tagged) != 0;
        TIFFClose(tagged);
        require(rewritten, "cannot write metadata orientation fixture");
        const auto metadata_decoded = readImage(metadata_source);
        require(metadata_decoded.automatic_quarter_turns == 0 &&
                    metadata_decoded.bgr.size() == textPage().size() &&
                    metadata_decoded.metadata.x_dpi == 300. &&
                    metadata_decoded.metadata.y_dpi == 150.,
                "metadata-corrected image was rotated twice or lost its resolution axes");
        const auto decoded = readImage(source);
        require(decoded.automatic_quarter_turns == 1 && decoded.metadata.x_dpi == 300. &&
                    decoded.metadata.y_dpi == 150.,
                "decoded orientation or resolution axes were not corrected");
        AnalysisOptions options;
        options.music = false;
        options.crinkled = false;
        options.page_count = 1;
        auto scripted = decoded;
        scripted.script = TextScript::Hangul;
        saveSession(session_path, openDocument(std::move(scripted), source, options));
        require(loadSession(session_path).image.script == TextScript::Hangul,
                "a saved project lost the script its page was read in");
        auto document = openDocument(source, options);
        saveSession(session_path, document);
        const auto reopened = loadSession(session_path);
        require(reopened.image.automatic_quarter_turns == 1 &&
                    reopened.image.bgr.size() == document.image.bgr.size() &&
                    cv::norm(reopened.image.bgr, document.image.bgr, cv::NORM_INF) == 0,
                "saved project did not retain the chosen source orientation");

        Document unrotated;
        unrotated.source_path = source;
        unrotated.image = readImage(source, 0, 0);
        unrotated = reanalyzeDocument(unrotated, options);
        saveSession(session_path, unrotated);
        auto old_session = readProjectJson(session_path);
        old_session["source"].erase("quarter_turns");
        {
            std::ofstream stream(session_path);
            stream << old_session;
        }
        const auto legacy = loadSession(session_path);
        require(legacy.image.automatic_quarter_turns == 0 &&
                    legacy.image.bgr.size() == sideways.size(),
                "legacy saved project source coordinates were rotated");
        std::filesystem::remove_all(folder);
        std::cout << "Quarter-turn, blank, landscape, released-recognizer and saved-coordinate "
                     "checks passed.\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
