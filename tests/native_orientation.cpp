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
cv::Mat lowParts(bool clefs) {
    cv::Mat image(1500, 1160, CV_8UC3, cv::Scalar::all(232));
    const auto ink = cv::Scalar::all(28);
    for (int top = 84; top < 1370; top += 112) {
        for (int j = 0; j < 5; ++j)
            cv::line(image, {110, top + j * 12}, {1050, top + j * 12}, ink, 1, cv::LINE_AA);
        for (int x : {110, 396, 643, 844, 1050})
            cv::line(image, {x, top}, {x, top + 48}, ink, 2);
        for (int x = 215; x < 990; x += 80) {
            cv::ellipse(image, {x, top + 18}, {7, 5}, -20, 0, 360, ink, cv::FILLED, cv::LINE_AA);
            cv::line(image, {x - 6, top + 18}, {x - 6, top + 54}, ink, 2);
        }
        if (clefs) {
            cv::circle(image, {122, top + 12}, 6, ink, cv::FILLED, cv::LINE_AA);
            cv::ellipse(image, {128, top + 13}, {12, 13}, 0, 184, 380, ink, 3, cv::LINE_AA);
            cv::line(image, {139, top + 9}, {139, top + 21}, ink, 4, cv::LINE_AA);
            cv::line(image, {139, top + 21}, {118, top + 41}, ink, 2, cv::LINE_AA);
            for (int y : {6, 18})
                cv::circle(image, {149, top + y}, 3, ink, cv::FILLED, cv::LINE_AA);
        } else {
            cv::line(image, {1038, top}, {1038, top + 48}, ink, 4);
            for (int y : {18, 30})
                cv::circle(image, {1026, top + y}, 3, ink, cv::FILLED, cv::LINE_AA);
        }
    }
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
cv::Mat unfinishedScore(int used, bool title = false) {
    cv::Mat sheet(1540, 1060, CV_8UC3, cv::Scalar(215, 229, 240));
    const cv::Scalar ink(24, 27, 29);
    for (int i = 0; i < 12; ++i) {
        const int y = 116 + 114 * i;
        for (int row = 0; row < 5; ++row)
            cv::line(sheet, {154, y + row * 10}, {906, y + row * 10}, ink, 1, cv::LINE_AA);
        if (title && (i == 3 || i == 4))
            cv::ellipse(sheet, {465, y - 16}, {66, 14}, 0, 0, 360, ink, 3, cv::LINE_AA);
        if (i >= used)
            continue;
        for (int x = 218; x < 870; x += 58) {
            cv::ellipse(sheet, {x, y + 18}, {6, 4}, -20, 0, 360, ink, cv::FILLED, cv::LINE_AA);
            cv::line(sheet, {x + 5, y + 17}, {x + 5, y - 17}, ink, 2);
        }
    }
    cv::Mat photo(2200, 1460, CV_8UC3, cv::Scalar(35, 30, 35));
    sheet.copyTo(photo(cv::Rect(200, 330, sheet.cols, sheet.rows)));
    return photo;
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
        cv::Mat divider(1500, 1000, CV_8U, cv::Scalar(228));
        cv::putText(divider, "PRELUDE", {351, 755}, cv::FONT_HERSHEY_SIMPLEX, 2., 26, 4,
                    cv::LINE_AA);
        require(!detectQuarterTurn(divider), "upright divider turned");
        cv::rotate(divider, divider, cv::ROTATE_180);
        require(detectQuarterTurn(divider) == 2, "inverted centered heading overlooked");
        cv::Mat part(1500, 1200, CV_8U, cv::Scalar(255));
        cv::putText(part, "Violoncello", {165, 325}, cv::FONT_HERSHEY_SIMPLEX, 1.6, 0, 3,
                    cv::LINE_AA);
        require(!detectQuarterTurn(part), "upright part title turned");
        cv::rotate(part, part, cv::ROTATE_180);
        require(detectQuarterTurn(part) == 2, "inverted part title overlooked");
        cv::Mat mark(1500, 1000, CV_8U, cv::Scalar(228));
        cv::putText(mark, "LIBRARY", {35, 105}, cv::FONT_HERSHEY_SIMPLEX, 2., 26, 4, cv::LINE_AA);
        cv::rotate(mark, mark, cv::ROTATE_180);
        require(!detectQuarterTurn(mark), "a marginal stamp turned the page");
        cv::Mat cover(1350, 1050, CV_8UC3, cv::Scalar(161, 203, 244));
        const cv::Scalar print(35, 95, 238);
        cv::putText(cover, "A Book of Songs", {90, 320}, cv::FONT_HERSHEY_TRIPLEX, 2.8, print, 4);
        cv::putText(cover, "For the voice and piano", {95, 470}, cv::FONT_HERSHEY_TRIPLEX, 1.6,
                    print, 3);
        cv::putText(cover, "Printed in New York", {240, 1080}, cv::FONT_HERSHEY_TRIPLEX, 1.2, print,
                    2);
        cv::rotate(cover, cover, cv::ROTATE_90_COUNTERCLOCKWISE);
        cv::putText(cover, "box", {85, 930}, cv::FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6,
                    cv::Scalar::all(105), 2);
        require(detectQuarterTurn(cover) == -1, "a marginal note displaced the printed title");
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
                cv::Mat turned = score.clone();
                applyQuarterTurn(turned, turn);
                require(detectQuarterTurn(turned) == (turn == 2 ? 2 : -turn),
                        "a score with " + name + " turned by " + std::to_string(turn) +
                            " was not set upright");
            }
        }
        for (int turn : {-1, 1}) {
            auto sheet = unfinishedScore(9);
            applyQuarterTurn(sheet, turn);
            require(detectQuarterTurn(sheet) == -turn, "the unused staves did not end the score");
            auto sparse = unfinishedScore(0, true);
            applyQuarterTurn(sparse, turn);
            require(detectQuarterTurn(sparse) == -turn, "writing between staves was overlooked");
            auto blank = unfinishedScore(0);
            applyQuarterTurn(blank, turn);
            require(!detectQuarterTurn(blank), "a blank ruled sheet supplied a direction");
        }
        for (int turn : {-1, 1}) {
            cv::Mat spread(1800, 3600, CV_8UC1, cv::Scalar(240));
            for (int i = 0; i < 12; ++i) {
                const int y = 180 + i * 120;
                for (int j = -2; j <= 2; ++j)
                    cv::line(spread, {2020, y + j * 10}, {3360, y + j * 10}, 32, 2);
            }
            auto margin = spread.clone();
            cv::Mat label(180, 1600, CV_8UC1, cv::Scalar(240));
            cv::putText(label, "MUSIC PUBLISHERS", {80, 115}, cv::FONT_HERSHEY_SIMPLEX, 3., 20, 5,
                        cv::LINE_AA);
            applyQuarterTurn(label, turn);
            label.copyTo(margin(cv::Rect(1690, 100, 180, 1600)));
            require(!detectQuarterTurn(margin), "a sideways imprint overruled one ruled leaf");
            auto blank = spread.clone();
            applyQuarterTurn(blank, turn);
            require(!detectQuarterTurn(blank), "blank facing leaves supplied a direction");
            for (int i = 0; i < 12; ++i) {
                const int y = 180 + i * 120;
                cv::ellipse(spread, {2009, y}, {10, 17}, 0, 65, 290, 32, 3, cv::LINE_AA);
                cv::line(spread, {2020, y - 20}, {2020, y + 20}, 32, 3);
            }
            applyQuarterTurn(spread, turn);
            require(detectQuarterTurn(spread) == -turn, "external staff openings were missed");
        }
        auto bass = lowParts(true);
        require(detectQuarterTurn(bass) == 0, "upright bass parts were inverted");
        applyQuarterTurn(bass, 2);
        require(detectQuarterTurn(bass) == 2, "inverted bass clefs were ignored");
        require(detectQuarterTurn(lowParts(false)) == 0, "repeat dots were treated as clefs");
        cv::Mat dense;
        const auto fragment = bareScore(ScoreLettering::None);
        for (int turn : {-1, 1}) {
            cv::Mat spread(1550, 2320, CV_8UC3, cv::Scalar::all(245));
            fragment.copyTo(spread(cv::Rect(1300, 160, fragment.cols, fragment.rows)));
            applyQuarterTurn(spread, turn);
            require(detectQuarterTurn(spread) == -turn,
                    "a blank facing leaf obscured repeated clefs");
        }
        cv::vconcat(fragment, fragment, dense);
        require(detectQuarterTurn(dense) == 0, "repeated upright systems were reversed");
        applyQuarterTurn(dense, 2);
        require(detectQuarterTurn(dense) == 2, "consistent inverted clefs were ignored");
        auto plate = dense.clone();
        cv::putText(plate, "PLATE 3486", {260, 80}, cv::FONT_HERSHEY_DUPLEX, 1.2,
                    cv::Scalar::all(25), 2, cv::LINE_AA);
        for (int turn : {-1, 1}) {
            auto sideways = plate.clone();
            applyQuarterTurn(sideways, turn);
            require(detectQuarterTurn(sideways) == turn,
                    "a short inverted imprint overruled repeated clefs");
        }
        for (int turn : {-1, 1}) {
            cv::Mat short_page(2160, 1220, CV_8UC3, cv::Scalar::all(245));
            fragment.rowRange(0, 856).copyTo(short_page(cv::Rect(100, 100, fragment.cols, 856)));
            applyQuarterTurn(short_page, turn);
            require(detectQuarterTurn(short_page) == -turn,
                    "six repeated clefs on a short final page failed to orient the music");
        }
        for (int turn : {-1, 1}) {
            for (int height : {538, 740}) {
                cv::Mat short_page(2160, 1220, CV_8UC3, cv::Scalar::all(245));
                const cv::Rect print(100, 100, fragment.cols, height);
                fragment.rowRange(0, height).copyTo(short_page(print));
                applyQuarterTurn(short_page, turn);
                require(detectQuarterTurn(short_page) == -turn,
                        "Four or five agreeing systems failed to orient a short last page");
            }
        }
        auto unused = unfinishedScore(0);
        applyQuarterTurn(unused, 2);
        require(detectQuarterTurn(unused) == 0, "unused manuscript paper forced a half turn");
        auto bracketed = fragment.clone();
        for (int system = 0; system < 4; ++system) {
            const int top = 110 + system * 270;
            cv::line(bracketed, {81, top}, {81, top + 158}, cv::Scalar::all(25), 5);
            for (int y : {top, top + 110}) {
                cv::rectangle(bracketed, {96, y - 18}, {129, y + 68}, cv::Scalar::all(245),
                              cv::FILLED);
                for (int line = 0; line < 5; ++line)
                    cv::line(bracketed, {96, y + line * 12}, {129, y + line * 12},
                             cv::Scalar::all(25), 1);
                cv::ellipse(bracketed, {108, y + 19}, {9, 16}, 0., -120., 80., cv::Scalar::all(25),
                            4);
            }
        }
        require(!detectQuarterTurn(bracketed), "paired staves were turned upside down");
        applyQuarterTurn(bracketed, 2);
        require(detectQuarterTurn(bracketed) == 2, "repeated system brackets were ignored");
        cv::Mat full;
        cv::vconcat(bracketed, bracketed, full);
        for (int y = 0; y < full.rows; ++y) {
            const double gain = .52 + .45 * y / full.rows;
            full.row(y).convertTo(full.row(y), -1, gain);
        }
        require(detectQuarterTurn(full) == 2,
                "inverted brackets disappeared under uneven lighting");
        applyQuarterTurn(full, 2);
        require(!detectQuarterTurn(full), "uneven lighting reversed an upright score");
        auto final_bars = fragment.clone();
        const cv::Scalar ink(25, 25, 25);
        for (int system = 0; system < 4; ++system)
            for (int staff = 0; staff < 2; ++staff) {
                const int y = 110 + system * 270 + staff * 110;
                cv::rectangle(final_bars, {60, y - 28}, {190, y + 84}, cv::Scalar(245, 245, 245),
                              cv::FILLED);
                for (int line = 0; line < 5; ++line)
                    cv::line(final_bars, {90, y + line * 12}, {191, y + line * 12}, ink, 1);
                cv::line(final_bars, {765, y - 14}, {765, y + 62}, ink, 6);
                cv::line(final_bars, {776, y - 14}, {776, y + 62}, ink, 3);
            }
        require(!detectQuarterTurn(final_bars), "a repeated final bar was mistaken for a clef");

        cv::Mat skewed;
        const cv::Matx23d shear(1., -.055, 33., 0., 1., 0.);
        cv::warpAffine(final_bars, skewed, shear, final_bars.size(), cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar::all(245));
        require(!detectQuarterTurn(skewed), "slanting final bars were mistaken for clefs");
        for (int system = 0; system < 4; ++system) {
            const int top = 110 + system * 270;
            cv::rectangle(final_bars, {741, top - 25}, {824, top + 185}, cv::Scalar::all(245),
                          cv::FILLED);
            for (int y : {top, top + 110})
                for (int line = 0; line < 5; ++line)
                    cv::line(final_bars, {740, y + line * 12}, {789, y + line * 12}, ink, 1);
            cv::line(final_bars, {779, top}, {779, top + 158}, ink, 2);
            cv::line(final_bars, {789, top}, {789, top + 158}, ink, 7);
        }
        require(!detectQuarterTurn(final_bars), "connected final bars were mistaken for brackets");
        cv::Mat ambiguous;
        cv::Mat inverted = fragment.clone();
        applyQuarterTurn(inverted, 2);
        cv::vconcat(fragment, inverted, ambiguous);
        require(detectQuarterTurn(ambiguous) == 0, "conflicting system directions forced a turn");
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
        const auto inspection = inspectImageSource(source, false);
        auto turned_later = readImage(source, 0, 0, inspection.get());
        require(!inspection->orientation(0), "a given orientation was kept as a found one");
        turnUpright(turned_later, 0, inspection.get());
        require(turned_later.automatic_quarter_turns == 1 && turned_later.metadata.x_dpi == 300. &&
                    cv::norm(turned_later.bgr, decoded.bgr, cv::NORM_INF) == 0,
                "an image turned upright after it was read differs from one read upright");
        inspection->keepOrientation(0, {-1, TextScript::Hangul});
        const auto recalled = readImage(source, 0, std::nullopt, inspection.get());
        require(recalled.automatic_quarter_turns == -1 && recalled.script == TextScript::Hangul,
                "an orientation already found was looked for again");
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
        cv::Mat folio(90, 260, CV_8U, cv::Scalar(255));
        cv::putText(folio, "247", {40, 68}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar(0), 5,
                    cv::LINE_AA);
        for (const auto layout : {TextLayout::Line, TextLayout::Word}) {
            const auto words = recognizeWords(folio, layout, "0123456789");
            std::string read;
            for (const auto &word : words)
                read += "[" + word.text + " " + std::to_string(word.confidence) + "]";
            require(words.size() == 1 && words.front().text == "247" &&
                        words.front().confidence > 0 && words.front().box.x >= 30 &&
                        words.front().box.br().x <= 230,
                    "a printed folio was read as " + read);
        }
        cv::Mat single(90, 90, CV_8U, cv::Scalar(255));
        cv::putText(single, "2", {25, 68}, cv::FONT_HERSHEY_SIMPLEX, 2., cv::Scalar(0), 5,
                    cv::LINE_AA);
        const auto digit = recognizeWords(single, TextLayout::Character, "0123456789");
        require(digit.size() == 1 && digit.front().text == "2", "a single digit was not read");
        require(recognizeWords(cv::Mat(60, 60, CV_8U, cv::Scalar(255)), TextLayout::Word).empty(),
                "a blank patch was read as text");
        std::filesystem::remove_all(folder);
        std::cout << "Quarter-turn, blank, landscape, released-recognizer, saved-coordinate and "
                     "word checks passed.\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
