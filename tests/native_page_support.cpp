#include "../src/page_support.hpp"
#include "../src/fold_material.hpp"
#include "../src/pipeline_internal.hpp"
#include "dewarper/layer_separation.hpp"

namespace dewarper {
using json = nlohmann::json;
cv::Mat contiguousPageExtension(const cv::Mat &page, const cv::Mat &measured,
                                const cv::Mat &outward, double span, json &diagnostics,
                                const FitCheckpoint &checkpoint, const cv::Mat &blocked = {}) {
    cv::Mat core;
    cv::erode(page, core, cv::Mat::ones(21, 21, CV_8U));
    return detail::measuredPageExtension(page, measured, outward, core, blocked, span, diagnostics,
                                         checkpoint);
}
} // namespace dewarper
#include <iostream>

int main() {
    const auto require = [](bool condition, const char *message) {
        if (!condition)
            throw std::runtime_error(message);
    };
    for (const int scale : {1, 2}) {
        using dewarper::detail::scanBedSheet;
        cv::Mat image(1400 * scale, 1000 * scale, CV_8UC3, cv::Scalar(212, 209, 204));
        const auto fill = [&](int left, int top, int right, int bottom, const cv::Scalar &color) {
            image(
                cv::Rect(left * scale, top * scale, (right - left) * scale, (bottom - top) * scale))
                .setTo(color);
        };
        fill(50, 0, 960, 1370, {133, 185, 219});
        fill(350, 100, 900, 1000, {36, 48, 190});
        auto measured = scanBedSheet(image);
        require(measured && measured->boundary.front().y == 0. &&
                    std::abs(measured->boundary.front().x - 50 * scale) < 3 &&
                    std::abs(measured->boundary[256].y - 1370 * scale) < 3,
                "An interior print displaced the sides of a scanned sheet");
        cv::flip(image, image, -1);
        measured = scanBedSheet(image);
        require(measured && std::abs(measured->boundary.front().y - 30 * scale) < 3,
                "The top margin of an inverted scan was lost");
        fill(0, 0, 70, 1400, {120, 126, 170});
        require(!scanBedSheet(image), "A colored margin supplied a scanner edge");
        image.setTo(cv::Scalar::all(255));
        fill(20, 55, 950, 1380, {110, 161, 208});
        require(!scanBedSheet(image), "An illustration on white paper displaced the sheet");
        image.setTo(cv::Scalar(212, 209, 204));
        for (int y = 25; y < 1370; ++y) {
            const int x = 89 - y / 45 + (y / 27 % 2 ? 3 : -3);
            fill(x, y, 956, y + 1, {133, 185, 219});
        }
        measured = scanBedSheet(image);
        require(measured && measured->boundary.front().x <= 88 * scale &&
                    measured->boundary[384].x < 59 * scale,
                "a worn spine lost the sheet");
        fill(925, 25, 970, 1370, {212, 209, 204});
        for (int y = 25; y < 1370; ++y)
            fill(924, y, 956 + (y / 17 % 2 ? 5 : -5), y + 1, {133, 185, 219});
        require(!scanBedSheet(image), "two broken sides supplied a sheet");
        using dewarper::detail::colorArtwork;
        image.setTo(cv::Scalar::all(12));
        fill(28, 48, 950, 1360, {24, 20, 61});
        fill(235, 580, 770, 803, {225, 222, 212});
        require(!colorArtwork(image), "a paper label made a solid board into artwork");
        for (int y = 95; y < 1330; y += 135)
            fill(48, y, 925, y + 5, {35, 29, 155});
        measured = colorArtwork(image);
        require(measured && std::abs(measured->boundary.front().y - 48 * scale) < 4 &&
                    std::abs(measured->boundary[256].x - 950 * scale) < 4 &&
                    measured->content_boundary == measured->boundary,
                "a light title panel displaced a dark color sheet");
        image.setTo(cv::Scalar(215, 218, 240));
        for (int y = 20; y < 1400; y += 70)
            fill(0, y, 1000, y + 28, {31, 36, 102});
        measured = colorArtwork(image);
        require(measured && measured->boundary.front() == cv::Point2d(0., 0.) &&
                    measured->boundary[256] == cv::Point2d(image.cols - 1., image.rows - 1.),
                "color printing across all four sides was cut");
        fill(0, 0, 135, 1400, {215, 218, 240});
        require(!colorArtwork(image), "an interior design filled the scan");
        image.setTo(cv::Scalar(36, 34, 80));
        require(!colorArtwork(image), "a plain board became a printed cover");
        fill(0, 0, 42, 1400, {140, 180, 211});
        fill(0, 1310, 1000, 1400, {140, 180, 211});
        require(!colorArtwork(image), "a plain board with two margins became an illustration");
        for (int x = 48; x < 990; x += 27)
            fill(x, 0, x + 8, 1310, {73, 115, 139});
        measured = colorArtwork(image);
        require(measured && measured->boundary.front() == cv::Point2d(0., 0.) &&
                    measured->boundary[256] == cv::Point2d(image.cols - 1., image.rows - 1.),
                "the surviving corner of an illustration was cut");
    }
    for (const int scale : {1, 2}) {
        using dewarper::detail::framedPrint;
        cv::Mat image(1400 * scale, 1000 * scale, CV_8U, cv::Scalar(225));
        image(cv::Rect(20 * scale, 3 * scale, 910 * scale, 8 * scale)).setTo(15);
        const auto line = [&](int x) {
            cv::rectangle(image, cv::Rect(x * scale, 130 * scale, 5 * scale, 1100 * scale), 40,
                          cv::FILLED);
        };
        line(94);
        require(!framedPrint(image), "a single line became a frame");
        line(895);
        cv::rectangle(image, cv::Rect(62 * scale, 85 * scale, 24 * scale, 24 * scale), 40,
                      cv::FILLED);
        const auto measured = framedPrint(image);
        require(measured && measured->boundary.front().y > 10 * scale &&
                    measured->content_boundary.front().x <= 62 * scale &&
                    measured->content_boundary[256].x >= 899 * scale,
                "a fragmented border lost the marginal number");
        using dewarper::detail::denseFramedPrint;
        require(!denseFramedPrint(image), "isolated rules became an engraving");
        auto hatch = image.clone();
        for (int y = 130; y < 1200; y += 10)
            cv::rectangle(hatch, cv::Rect(97 * scale, y * scale, 799 * scale, 5 * scale), 0,
                          cv::FILLED);
        require(denseFramedPrint(hatch), "crosshatching lost the frame");
        image.rowRange(0, 60 * scale).setTo(225);
        require(!framedPrint(image), "columns without a scanner edge became a plate");
        image.setTo(224);
        const auto box = [&](int x, int y, int w, int h, int width) {
            cv::rectangle(image, cv::Rect(x * scale, y * scale, w * scale, h * scale), 28,
                          width * scale);
        };
        box(310, 320, 414, 610, 6);
        box(245, 1100, 485, 25, 4);
        require(!framedPrint(image), "a single panel and caption supplied a plate");
        box(105, 140, 162, 250, 3);
        box(530, 5, 8, 10, 1);
        box(560, 7, 12, 18, 1);
        const auto plate = framedPrint(image);
        require(plate && plate->content_boundary.front().x < 106 * scale &&
                    plate->content_boundary.front().y <= 5 * scale &&
                    plate->content_boundary[256].y >= 1124 * scale,
                "the ornament or small number above the panel was cut");
    }
    for (const int scale : {1, 2}) {
        using dewarper::detail::printedPlate;
        cv::Mat image(1400 * scale, 1000 * scale, CV_8U, cv::Scalar(255));
        image.rowRange(0, 720 * scale).setTo(0);
        require(!printedPlate(image), "a solid block supplied a page");
        cv::circle(image, {280 * scale, 300 * scale}, 202 * scale, 255, cv::FILLED);
        require(!printedPlate(image), "a half page panel forced the crop");
        image.rowRange(1310 * scale, 1390 * scale).setTo(0);
        const auto page = printedPlate(image);
        require(page && page->content_boundary.front().y == 0 &&
                    page->content_boundary[256].y >= 1390 * scale - 1,
                "a detached lower panel was lost");
        image.setTo(0);
        image(cv::Rect(50, 58, 8, 9)).setTo(255);
        const auto empty = printedPlate(image);
        require(empty && empty->content_boundary.empty(), "a speck defined a page");
        cv::rectangle(image, cv::Rect(85 * scale, 60 * scale, 400 * scale, 1250 * scale), 255,
                      13 * scale);
        require(!printedPlate(image), "a single narrow white label supplied a frame");
        cv::rectangle(image, cv::Rect(515 * scale, 60 * scale, 400 * scale, 1250 * scale), 255,
                      13 * scale);
        require(printedPlate(image).has_value(), "paired negative frames were cropped");
    }
    for (const int scale : {1, 2}) {
        using dewarper::detail::scannedArtwork;
        cv::Mat page(1400 * scale, 1000 * scale, CV_8U, cv::Scalar(155));
        const auto box = [&](int x, int y, int w, int h) {
            return cv::Rect(x * scale, y * scale, w * scale, h * scale);
        };
        const auto frame = box(90, 165, 820, 1100);
        cv::rectangle(page, frame, 25, 5 * scale);
        require(!scannedArtwork(page), "a colored border without scan margins forced a flat page");
        page(box(24, 4, 950, 7)).setTo(40);
        page(box(905, 87, 34, 25)).setTo(39);
        const auto separated = scannedArtwork(page);
        require(separated && separated->boundary.front().y > 11 * scale &&
                    separated->content_boundary.front().y <= 87 * scale &&
                    separated->content_boundary[128].x >= 939 * scale - 1,
                "the scanner strip or the price was misclassified");
        cv::rectangle(page, box(82, 7, 836, 1260), 23, 5 * scale);
        const auto attached = scannedArtwork(page);
        require(attached && attached->boundary.front().y == 0.,
                "a printed frame touching the rim was cut");
        page.colRange(0, 23 * scale).setTo(20);
        require(!scannedArtwork(page), "a dark binding counted as a clean margin");
        page.setTo(255);
        const auto label = box(300, 500, 400, 420);
        page(label).setTo(0);
        require(!scannedArtwork(page), "a solid block became an illustration");
        page(box(320, 638, 360, 262)).setTo(255);
        const auto plate = scannedArtwork(page);
        require(plate && plate->content_boundary.front().x == label.x &&
                    plate->content_boundary.front().y == label.y,
                "the bookplate was cut");
        page(box(185, 130, 550, 35)).setTo(0);
        require(!scannedArtwork(page), "detached text was discarded around a small panel");
    }
    for (const int scale : {1, 2}) {
        cv::Mat image(1400 * scale, 1100 * scale, CV_8UC3, cv::Scalar(105, 145, 180));
        dewarper::PaperOutline sheet;
        sheet.boundary = dewarper::detail::perimeter(
            {50. * scale, 100. * scale, 1050. * scale, 1300. * scale}, 8);
        const cv::Scalar pigment(28, 35, 124);
        for (int x = 220; x < 850; x += 50)
            cv::rectangle(image, cv::Rect(x * scale, 570 * scale, 20 * scale, 100 * scale), pigment,
                          cv::FILLED);
        for (int x : {130, 155, 180}) {
            cv::rectangle(image, cv::Rect(x * scale, 97 * scale, 13 * scale, 25 * scale), pigment,
                          cv::FILLED);
            auto trial = sheet;
            dewarper::detail::protectMarginType(image, trial);
            if (x < 180)
                require(!trial.diagnostics.contains("margin_type"),
                        "isolated color spots enlarged the crop");
            else
                require(trial.diagnostics.at("margin_type").size() == 3,
                        "repeated color lettering at the paper edge disappeared");
        }
        image.rowRange(400 * scale, 800 * scale).setTo(cv::Scalar(105, 145, 180));
        dewarper::detail::protectMarginType(image, sheet);
        require(!sheet.diagnostics.contains("margin_type"), "edge marks without matching print");
    }
    {
        using dewarper::detail::perimeter;
        using dewarper::detail::supportBehindLabel;
        dewarper::PaperOutline outline;
        outline.boundary = perimeter({90., 5., 1110., 1690.}, 4);
        const auto strip = perimeter({430., 5., 770., 1690.}, 4);
        cv::Mat page(1700, 1200, CV_8U, cv::Scalar(16));
        page(cv::Rect(155, 380, 890, 1100)).setTo(95);
        const cv::Rect slip(380, 700, 440, 310);
        page(slip).setTo(195);
        require(!supportBehindLabel(outline, strip, page), "blank field replaced the folds");
        cv::putText(page, "Music", {430, 855}, cv::FONT_HERSHEY_SIMPLEX, 2., 25, 6);
        const auto wide = perimeter({190., 5., 1010., 1690.}, 4);
        require(!supportBehindLabel(outline, wide, page), "full leaf treated as an inset");
        auto recovered = outline;
        require(supportBehindLabel(recovered, strip, page) &&
                    recovered.diagnostics.contains("label_on_backing") &&
                    !recovered.content_boundary.empty(),
                "folds on a label hid its backing");
        page.setTo(16);
        page(slip).setTo(195);
        cv::putText(page, "Music", {430, 855}, cv::FONT_HERSHEY_SIMPLEX, 2., 25, 6);
        require(!supportBehindLabel(outline, strip, page), "loose label acquired a backing");
        outline.diagnostics["target_paper_on_sheet"] = .08;
        require(supportBehindLabel(outline, strip, page), "sheet lost to inset folds");
        require(!supportBehindLabel(outline, wide, page), "gutter on a broad sheet was ignored");
    }
    {
        using dewarper::detail::adjacentSheets;
        const cv::Rect2d leaf(0., 0., 400., 600.);
        require(adjacentSheets(leaf, {395., 2., 410., 610.}), "a gutter was taken for the page");
        require(adjacentSheets({0., 598., 405., 594.}, leaf), "a turned pair was intersected");
        require(!adjacentSheets(leaf, {18., 0., 372., 598.}), "overlapping sheets were separated");
        require(!adjacentSheets(leaf, {20., 604., 320., 60.}),
                "a narrow strip became a facing leaf");
    }
    {
        using dewarper::detail::darkSheet;
        dewarper::PageModel model(cv::Matx33d::eye(), {0., 0., 1.}, 1200., {600., 850.}, 0., 0.,
                                  1200.);
        cv::Mat page(1700, 1200, CV_8U, cv::Scalar(186));
        dewarper::DocumentEvidence evidence;
        evidence.reference_boundary = "paper edges";
        auto &edges = evidence.physical_page_edges;
        for (int i = 0; i <= 40; ++i) {
            edges["left"].emplace_back(150, 150 + 35 * i);
            edges["right"].emplace_back(1050, 150 + 35 * i);
            edges["top"].emplace_back(150 + 22.5 * i, 150);
            edges["bottom"].emplace_back(150 + 22.5 * i, 1550);
        }
        page(cv::Rect(150, 150, 901, 1401)).setTo(42);
        for (int y : {350, 610, 1100}) {
            cv::putText(page, "TITLE", {340, y}, cv::FONT_HERSHEY_SIMPLEX, 2., 214, 4);
            evidence.text_baselines.push_back(
                {{350., double(y)}, {440., double(y)}, {500., double(y)}});
        }
        require(bool(darkSheet(page, model, evidence)), "light print lost its dark sheet");
        evidence.text_baselines.back().back().x = 1090.;
        require(!darkSheet(page, model, evidence), "measured sheet cut through the title");
        evidence.text_baselines.back().back().x = 500.;
        page.setTo(42);
        require(!darkSheet(page, model, evidence), "an internal frame became a paper edge");
    }
    {
        using dewarper::detail::labeledCover;
        dewarper::PageModel model(cv::Matx33d::eye(), {0., 0., 1.}, 1200., {600., 850.}, 0., 0.,
                                  1200.);
        cv::Mat page(1700, 1200, CV_8UC3, cv::Scalar(15, 15, 15));
        const cv::Rect cloth(135, 160, 920, 1400), slip(350, 1020, 500, 375);
        cv::RNG noise(4384);
        auto fabric = page(cloth);
        noise.fill(fabric, cv::RNG::UNIFORM, cv::Scalar(17, 23, 35), cv::Scalar(32, 47, 64));
        const auto detect = [&] {
            cv::Mat gray;
            cv::cvtColor(page, gray, cv::COLOR_BGR2GRAY);
            return labeledCover(page, gray, model);
        };
        const auto print = [&](const char *s, cv::Point p, cv::Scalar ink) {
            cv::putText(page, s, p, cv::FONT_HERSHEY_SIMPLEX, 1.65, ink, 4);
        };
        const auto label = [&](cv::Scalar color) {
            page(slip).setTo(color);
            print("PARTS", {425, 1160}, cv::Scalar::all(22));
        };
        const cv::Scalar gilt(20, 152, 225);
        label({76, 136, 181});
        require(!detect(), "a loose printed slip was treated as a book");
        print("STRINGS", {758, 340}, gilt);
        require(!detect(), "one stray line established a binding");
        print("ORCHESTRAL SUITE", {265, 865}, gilt);
        const auto cover = detect();
        require(bool(cover), "the faded label hid the cover title");
        for (const auto &outline : {cover->boundary, cover->content_boundary}) {
            std::vector<cv::Point> pixels;
            for (const auto &p : outline)
                pixels.emplace_back(cvRound(p.x), cvRound(p.y));
            const auto box = cv::boundingRect(pixels);
            require(box.x < 265 && box.y < 305 && box.br().x > 952 && box.br().y >= slip.br().y,
                    "part of the lettering or the notice was clipped");
            require((box & cloth) == box, "the binding extended into the background");
        }
        label({228, 234, 237});
        require(bool(detect()), "a white printed label hid the title");
        page(slip).setTo(cv::Scalar::all(220));
        require(!detect(), "an unmarked highlight was used as a printed slip");
        page(slip).setTo(cv::Scalar::all(20));
        require(!detect(), "isolated lettering was treated as a labeled book");
    }
    {
        using dewarper::detail::continuousPaper;
        cv::Mat page(180, 480, CV_8UC3), labels(180, 480, CV_8U, cv::Scalar(2));
        for (int x = 0; x < page.cols; ++x)
            page.col(x).setTo(cv::Scalar(150, 170, 200) - cv::Scalar::all(x / 14.));
        require(continuousPaper(page, labels, 2, {20, 90}, {450, 90}),
                "a smooth shadow stopped the page");
        labels.colRange(300, 340).setTo(3);
        require(!continuousPaper(page, labels, 2, {450, 90}, {20, 90}),
                "paper extended beyond a known boundary");
        labels.setTo(2);
        page.colRange(115, 480) -= cv::Scalar(0, 0, 27);
        require(!continuousPaper(page, labels, 2, {20, 90}, {450, 90}),
                "a color transition was mistaken for a shadow");
    }
    {
        using dewarper::detail::clippedGutterPrint;
        for (const int s : {1, 2, 3}) {
            cv::Mat strip(1500 * s, 52 * s, CV_8U);
            for (int x = 0; x < strip.cols; ++x)
                strip.col(x).setTo(100 + 80. * x / strip.cols);
            cv::rectangle(strip, {2 * s, 270 * s, 12 * s, 19 * s}, 16, cv::FILLED);
            cv::circle(strip, {26 * s, 540 * s}, s, 16, cv::FILLED);
            require(!clippedGutterPrint(strip), "shadow or facing print moved the crop");
            cv::ellipse(strip, {28 * s, 650 * s}, {5 * s, 7 * s}, 0., 50., 310., 20, 2 * s);
            const auto add = clippedGutterPrint(strip);
            require(add >= 4 * s && add < 9 * s, "a gutter label was cut");
        }
    }
    {
        using dewarper::detail::cutAtGutter;
        cv::Mat strip(1410, 91, CV_8U, cv::Scalar(224));
        require(!cutAtGutter(strip, 45), "an empty gutter moved");
        cv::ellipse(strip, {45, 225}, {13, 20}, 0., 0., 360., cv::Scalar(45), 4);
        require(!cutAtGutter(strip, 45), "one marginal mark expanded the page");
        cv::line(strip, {32, 440}, {67, 478}, cv::Scalar(201), 5);
        require(!cutAtGutter(strip, 45), "a faint fold was mistaken for a second letter");
        cv::line(strip, {32, 440}, {67, 478}, cv::Scalar(60), 5);
        require(cutAtGutter(strip, 45), "repeated labels were cut at the gutter");
        strip.colRange(0, 23).setTo(65);
        require(!cutAtGutter(strip, 45), "a dark binding was included");
    }
    {
        using dewarper::detail::cutAtGutter;
        cv::Mat strip(2100, 112, CV_8U, cv::Scalar(210));
        cv::ellipse(strip, {19, 710}, {10, 14}, 0., 45., 310., cv::Scalar(53), 3);
        require(!cutAtGutter(strip, 8), "one isolated arc moved the crop");
        cv::line(strip, {38, 693}, {38, 724}, cv::Scalar(52), 4);
        cv::line(strip, {38, 724}, {48, 724}, cv::Scalar(52), 4);
        cv::ellipse(strip, {65, 710}, {10, 14}, 0., 0., 360., cv::Scalar(53), 3);
        require(cutAtGutter(strip, 8), "a tightly spaced instrument label was lost");
        require(!cutAtGutter(strip, 3), "space before a label moved the crop");
    }
    {
        using dewarper::detail::repairedBinding;
        cv::Mat sheet(1600, 1392, CV_8UC3, cv::Scalar(185, 214, 238));
        const cv::Rect strip(1210, 66, 125, 1450);
        sheet(strip).setTo(cv::Scalar(71, 123, 169));
        require(repairedBinding(sheet).empty(),
                "a coloured strip without a fold extended the page");
        cv::line(sheet, {1270, 66}, {1276, 1516}, cv::Scalar(50, 86, 117), 7);
        const auto whole = repairedBinding(sheet);
        require(whole.width > 1255 && whole.width < 1270 && whole.height == sheet.rows,
                "the binding did not end inside the fold");
        sheet(cv::Rect(1250, 0, 142, 6)).setTo(cv::Scalar(30, 30, 30));
        const auto corner = repairedBinding(sheet);
        require(corner.width > 1250 && corner.y > 6 && corner.br().y == sheet.rows,
                "the binding exposed a corner of the desk");
        cv::circle(sheet, {683, 9}, 4, cv::Scalar(12, 12, 12), cv::FILLED);
        require(repairedBinding(sheet).empty(), "the fold sacrificed a mark in the top margin");
        sheet(strip).setTo(cv::Scalar(32, 32, 32));
        require(repairedBinding(sheet).empty(), "the binding extended into a black table");
    }
    {
        using dewarper::detail::clippedMusicEdge;
        cv::Mat strip(2400, 108, CV_8U, cv::Scalar(204));
        const auto brace = [&](int y) {
            cv::line(strip, {53, y}, {42, y + 84}, cv::Scalar(45), 3);
            cv::line(strip, {42, y + 84}, {53, y + 168}, cv::Scalar(45), 3);
        };
        brace(250);
        require(!clippedMusicEdge(strip, false), "an isolated mark expanded the side");
        brace(1280);
        require(clippedMusicEdge(strip, false) >= 17, "missing piano braces");
        require(!clippedMusicEdge(strip, true), "braces were mistaken for a printed frame");
        strip.colRange(0, 9).setTo(74);
        require(!clippedMusicEdge(strip, false), "a binding entered the side");
        strip.setTo(202);
        cv::line(strip, {43, 150}, {56, 2100}, cv::Scalar(91), 2);
        require(!clippedMusicEdge(strip, true), "an isolated line expanded the frame");
        cv::line(strip, {57, 150}, {70, 2100}, cv::Scalar(110), 2);
        require(clippedMusicEdge(strip, true) >= 15, "the paired rules lost their outer edge");
        require(!clippedMusicEdge(strip, false), "the frame was mistaken for braces");
        cv::line(strip, {8, 151}, {63, 151}, cv::Scalar(59), 2);
        require(clippedMusicEdge(strip, true) < 38, "one strike moved both rules");
        cv::line(strip, {8, 163}, {63, 163}, cv::Scalar(59), 2);
        require(clippedMusicEdge(strip, true) >= 48, "paired overhanging rules were clipped");
        strip.colRange(0, 8).setTo(255);
        require(!clippedMusicEdge(strip, true), "the frame escaped the image");
    }
    {
        using dewarper::detail::blankFrameInset;
        cv::Mat band(64, 2000, CV_8UC3, cv::Scalar(107, 121, 150));
        require(!blankFrameInset(band, 48), "fully sampled paper was trimmed");
        for (int x = 200; x < band.cols; ++x)
            band.col(x).rowRange(0, (x - 200) * 48 / 1799).setTo(cv::Scalar::all(255));
        require(blankFrameInset(band, 48) == 50, "unsampled corner remained on blank paper");
        require(!blankFrameInset(band, 32), "a white page boundary replaced sensor evidence");
        cv::Mat crease = band.clone();
        for (const auto p : std::array<cv::Point, 6>{
                 {{280, 22}, {281, 22}, {282, 22}, {283, 22}, {283, 21}, {284, 20}}})
            crease.at<cv::Vec3b>(p) -= cv::Vec3b(32, 32, 32);
        require(blankFrameInset(crease, 48) == 50, "weak scattered grain held the crop open");
        cv::line(crease, {310, 27}, {316, 21}, cv::Scalar(75, 89, 118), 1);
        require(!blankFrameInset(crease, 48), "a short ink stroke was removed");
        cv::Mat dotted = band.clone();
        cv::circle(dotted, {170, 20}, 2, cv::Scalar(80, 94, 123), cv::FILLED);
        require(!blankFrameInset(dotted, 48), "a faint dot was removed");
        cv::line(band, {350, 27}, {360, 18}, cv::Scalar(55, 71, 93), 2);
        require(!blankFrameInset(band, 48), "a sloped edge clipped a pencil mark");
    }
    {
        using dewarper::detail::clippedBracket;
        const cv::Scalar paper(129, 131, 132), dark(21, 23, 29);
        cv::Mat strip(3200, 241, CV_8UC3, paper);
        cv::rectangle(strip, {47, 300, 19, 920}, dark, cv::FILLED);
        require(!clippedBracket(strip, 40), "a single binding changed the page");
        cv::rectangle(strip, {77, 300, 7, 920}, dark, cv::FILLED);
        require(!clippedBracket(strip, 40), "two binding lines changed the page");
        for (int k = 0; k < 5; ++k)
            cv::line(strip, {62, 300 + 30 * k}, {240, 300 + 30 * k}, dark, 3);
        const int add = clippedBracket(strip, 40);
        require(add >= 37 && add <= 41, "an outer bracket was clipped");
        strip.colRange(37, 46).setTo(dark);
        require(!clippedBracket(strip, 40), "a binding entered with a bracket");
        strip.setTo(paper);
        cv::rectangle(strip, {124, 300, 17, 920}, dark, cv::FILLED);
        cv::rectangle(strip, {149, 300, 6, 920}, dark, cv::FILLED);
        for (int k = 0; k < 5; ++k)
            cv::line(strip, {154, 330 + 30 * k}, {240, 330 + 30 * k}, dark, 3);
        cv::ellipse(strip, {117, 456}, {33, 142}, 0., 90., 270., dark, 8);
        const int tip = clippedBracket(strip, 40);
        require(tip >= 5 && tip <= 9, "a brace touched the boundary");
    }
    {
        using dewarper::detail::clippedFolio;
        const cv::Scalar paper(210, 218, 229), pencil(153, 169, 174);
        cv::Mat strip(2700, 121, CV_8UC3, paper);
        cv::ellipse(strip, {32, 89}, {15, 30}, 0., 0., 360., pencil, 3);
        require(!clippedFolio(strip, 24), "an isolated mark expanded the page");
        cv::ellipse(strip, {68, 94}, {14, 25}, 0., 0., 360., pencil, 3);
        const int add = clippedFolio(strip, 24);
        require(add >= 9 && add <= 13, "a faint folio was cut");
        cv::flip(strip, strip, 0);
        require(clippedFolio(strip, 24) == add, "bottom folio was cut");
        strip(cv::Rect(10, 200, 8, 1600)).setTo(cv::Scalar(107, 167, 225));
        require(!clippedFolio(strip, 24), "a wooden support entered the crop");
        strip(cv::Rect(10, 200, 8, 1600)).setTo(cv::Scalar(65, 62, 58));
        require(!clippedFolio(strip, 24), "a binding entered the crop");
        strip.setTo(paper);
        cv::line(strip, {38, 0}, {15, 23}, pencil, 4);
        require(!clippedFolio(strip, 24), "a single diagonal expanded the crop");
        cv::line(strip, {15, 23}, {62, 48}, pencil, 4);
        require(clippedFolio(strip, 24) >= 11, "the crop divided a corner mark");
        strip(cv::Rect(10, 200, 8, 1600)).setTo(cv::Scalar(65, 62, 58));
        require(!clippedFolio(strip, 24), "a divided mark admitted a binding");
    }
    {
        using dewarper::detail::printedEdgeInset;
        const cv::Scalar paper(210, 238, 246), dark(40, 40, 40), binding(12, 16, 147);
        cv::Mat strip(30, 1000, CV_8UC3, paper);
        require(!printedEdgeInset(strip, false), "a blank margin moved");
        strip(cv::Rect(51, 12, 4, 10)).setTo(dark);
        require(printedEdgeInset(strip, false) == -10, "a near-edge descender lost its clearance");
        strip.rowRange(0, 3).setTo(binding);
        require(!printedEdgeInset(strip, false), "a binding was allowed into the crop");
        strip.setTo(paper);
        strip.rowRange(14, 28).setTo(dark);
        require(printedEdgeInset(strip, true) == 4, "a solid frame retained its outer fringe");
        strip.colRange(220, 440).setTo(paper);
        require(!printedEdgeInset(strip, true), "a broken line was mistaken for a solid frame");
    }
    {
        cv::Mat image(900, 600, CV_8U, cv::Scalar(0));
        require(!dewarper::detail::lightPrintOnBlack(image), "empty black image was a scan");
        cv::putText(image, "NOCTURNE", {90, 310}, cv::FONT_HERSHEY_SIMPLEX, 2., 255, 6);
        cv::rectangle(image, {80, 80}, {520, 820}, 255, 2);
        cv::putText(image, "Paris", {240, 760}, cv::FONT_HERSHEY_SIMPLEX, 1., 255, 3);
        require(dewarper::detail::lightPrintOnBlack(image), "white lettering lost its page");
        require(!dewarper::detail::lightPrintOnBlack(~image), "black text was read as white");
        cv::rectangle(image, {235, 270}, {340, 380}, 255, cv::FILLED);
        require(!dewarper::detail::lightPrintOnBlack(image), "white slip on black was enlarged");
    }
    {
        cv::Mat gray(1200, 800, CV_8U), bgr;
        cv::RNG noise(2431);
        noise.fill(gray, cv::RNG::UNIFORM, 0, 80);
        cv::cvtColor(gray, bgr, cv::COLOR_GRAY2BGR);
        const cv::Rect book(102, 191, 670, 840);
        bgr(book).setTo(cv::Scalar(16, 22, 89));
        bgr(cv::Rect(310, 358, 250, 340)).setTo(cv::Scalar(19, 23, 34));
        dewarper::PaperOutline all;
        all.boundary = dewarper::detail::perimeter({0., 0., 799., 1199.}, 8);
        auto page = all;
        dewarper::detail::checkPlatenOutline(bgr, page);
        require(page.diagnostics.contains("textured_platen") &&
                    cv::norm(cv::boundingRect(page.observed_mask).tl() - book.tl()) < 7.,
                "a red cloth binding was lost on the scan bed");
        auto paper = page;
        dewarper::detail::checkPlatenOutline(bgr, paper);
        require(paper.boundary == page.boundary, "the measured page moved");
        auto sliver = all;
        sliver.boundary = dewarper::detail::perimeter({704., 191., 772., 1031.}, 8);
        dewarper::detail::checkPlatenOutline(bgr, sliver);
        require(sliver.diagnostics.contains("platen_strip") &&
                    cv::boundingRect(sliver.observed_mask).width > 600,
                "a binding strip was mistaken for the entire leaf");
        auto ruled = all;
        dewarper::detail::checkPlatenOutline(bgr, ruled, {107, 224, 658, 720});
        require(ruled.diagnostics.contains("projecting_frame") &&
                    ruled.observed_mask.at<uchar>(224, 107) &&
                    ruled.observed_mask.at<uchar>(944, 765),
                "the tips of the printed border were trimmed");
        bgr.setTo(cv::Scalar(19, 23, 34));
        bgr(book).setTo(cv::Scalar(243, 225, 170));
        dewarper::detail::checkPlatenOutline(bgr, all);
        require(!all.diagnostics.contains("textured_platen"), "a flat dark frame was clipped");
    }
    {
        cv::Mat bgr(1500, 1100, CV_8UC3, cv::Scalar::all(220));
        dewarper::PaperOutline page;
        page.boundary = dewarper::detail::perimeter({85., 85., 1015., 1415.}, 64);
        std::map<std::string, std::vector<cv::Point2d>> edges;
        for (int i = 1; i <= 50; ++i) {
            edges["left"].emplace_back(85., 115. + i * 25.);
            edges["right"].emplace_back(1015., 115. + i * 25.);
            edges["top"].emplace_back(120. + i * 17., 85.);
            edges["bottom"].emplace_back(120. + i * 17., 1415.);
        }
        cv::rectangle(bgr, {85, 85}, {1015, 1415}, cv::Scalar::all(30), 2);
        dewarper::detail::checkPairedFrame(bgr, edges, page);
        require(!page.diagnostics.contains("paired_frame_sides"), "a single rule became a frame");
        cv::rectangle(bgr, {70, 70}, {1030, 1430}, cv::Scalar::all(30), 12);
        dewarper::detail::checkPairedFrame(bgr, edges, page);
        require(page.diagnostics.at("paired_frame_sides") == 4 &&
                    page.observed_mask.at<uchar>(70, 70) && !page.observed_mask.at<uchar>(55, 55),
                "the outside of a double border was cropped");
        const double t = .012, c = std::cos(t), s = std::sin(t);
        dewarper::PageModel tilted({c, -s, 0., s, c, 0., 0., 0., 1.}, {0., 0., 1.}, 930.,
                                   {550., 750.}, 0., 0., 930.);
        tilted.diagnostics["physical_rectangle_fallback"] = true;
        dewarper::DocumentFit fit{tilted, {{}, edges, edges, "paper edges", {}}};
        auto incomplete = bgr.clone();
        incomplete.colRange(55, 80).setTo(cv::Scalar::all(220));
        auto three = fit;
        dewarper::detail::alignPairedFrame(three, incomplete, {});
        require(three.first.diagnostics.at("paired_frame_alignment").at("unpaired_side") == "left",
                "a gutter was mistaken for the missing side of a double border");
        incomplete.rowRange(55, 80).setTo(cv::Scalar::all(220));
        dewarper::detail::alignPairedFrame(fit, incomplete, {});
        require(fit.first.height_grid.empty(), "two sides were treated as a surrounding frame");
        dewarper::detail::alignPairedFrame(fit, bgr, {});
        const auto leveled = fit.first.inverse(edges.at("top"));
        require(fit.first.diagnostics.contains("paired_frame_alignment") &&
                    std::abs(leveled.front().y - leveled.back().y) * 930. < 1.,
                "a double rule remained tilted against the crop");
        bgr.setTo(cv::Scalar(77, 121, 183));
        auto amber = page;
        amber.diagnostics.erase("paired_frame_sides");
        cv::rectangle(bgr, {70, 70}, {1030, 1430}, cv::Scalar(16, 49, 94), 3);
        cv::rectangle(bgr, {76, 76}, {1024, 1424}, cv::Scalar(16, 49, 94), 1);
        auto open = bgr.clone();
        open.rowRange(1418, 1435).setTo(cv::Scalar(77, 121, 183));
        dewarper::detail::checkPairedFrame(open, edges, amber);
        require(!amber.diagnostics.contains("paired_frame_sides"),
                "an incomplete tinted border was imposed");
        dewarper::detail::checkPairedFrame(bgr, edges, amber);
        require(amber.diagnostics.at("paired_frame_sides") == 4 &&
                    amber.observed_mask.at<uchar>(70, 70) &&
                    amber.observed_mask.at<uchar>(57, 57) && !amber.observed_mask.at<uchar>(53, 53),
                "a tinted double rule was missed");
    }
    {
        cv::Mat platen(1600, 1200, CV_8U, cv::Scalar(35));
        const cv::Rect book(120, 250, 920, 1150);
        platen(book).setTo(215);
        cv::Mat blocked = cv::Mat::zeros(platen.size(), CV_8U);
        cv::Mat page = blocked.clone();
        page(cv::Rect(255, 435, 620, 900)).setTo(255);
        const cv::Mat clipped = page.clone();
        nlohmann::json support = {{"status", "measured"}};
        dewarper::detail::recoverPlatenPage(platen, blocked, page, support);
        require((cv::boundingRect(page) & book).area() > .95 * book.area(),
                "an interior frame cropped a sheet with four clear edges");
        blocked.colRange(250, 1030).setTo(255);
        page = clipped.clone();
        dewarper::detail::recoverPlatenPage(platen, blocked, page, support);
        require(cv::norm(page, clipped, cv::NORM_INF) == 0., "a blocked page was enlarged");
        blocked.setTo(0);
        page.setTo(255);
        dewarper::detail::recoverPlatenPage(platen, blocked, page, support);
        const auto trimmed = cv::boundingRect(page);
        require(trimmed.area() < 1.04 * book.area() && (trimmed & book).area() > .98 * book.area(),
                "the dark scan bed remained in the page");
        platen(cv::Rect(0, 250, 120, 1150)).setTo(215);
        platen(cv::Rect(116, 250, 5, 1150)).setTo(90);
        page.setTo(0);
        page(cv::Rect(0, 250, 1040, 1150)).setTo(255);
        dewarper::detail::recoverPlatenPage(platen, blocked, page, support);
        require(cv::boundingRect(page).x > 100 && cv::boundingRect(page).x < 124,
                "the opposing leaf was not separated at the binding");
        platen.setTo(31);
        platen(cv::Rect(80, 310, 1120, 1290)).setTo(247);
        platen(cv::Rect(352, 310, 848, 1290)).setTo(210);
        platen(cv::Rect(352, 310, 4, 1290)).setTo(108);
        platen(cv::Rect(1094, 310, 3, 1290)).setTo(64);
        page.setTo(0);
        page.colRange(80, 1200).setTo(255);
        dewarper::detail::recoverPlatenPage(platen, blocked, page, support);
        const auto volume = cv::boundingRect(page);
        require(volume.x > 340 && volume.x < 354 && volume.br().x > 1090 && volume.br().x < 1112,
                "A bright support and neighbouring page survived a measured binding");
        platen(cv::Rect(170, 600, 30, 50)).setTo(50);
        require(dewarper::detail::backingEdge(platen, false, 82, 314, 1600) == 82,
                "Ink on a bright margin was mistaken for a blank support");
        platen.setTo(35);
        platen.rowRange(518, 1235).setTo(122);
        page.setTo(255);
        dewarper::detail::recoverPlatenPage(platen, blocked, page, support);
        require(cv::boundingRect(page).y > 510 && cv::boundingRect(page).br().y < 1250,
                "The scan bed remained at both ends of a landscape cover");
        platen.rowRange(10, 140).setTo(125);
        page.setTo(255);
        dewarper::detail::recoverPlatenPage(platen, blocked, page, support);
        require(cv::countNonZero(page) == static_cast<int>(page.total()),
                "A second bright strip was discarded as a dark margin");
        platen.setTo(245);
        page = clipped.clone();
        dewarper::detail::recoverPlatenPage(platen, blocked, page, support);
        require(cv::norm(page, clipped, cv::NORM_INF) == 0., "a bright background moved the crop");
    }
    cv::Mat attached_band(200, 160, CV_8U, cv::Scalar(0));
    attached_band.colRange(0, 20).setTo(255);
    cv::Mat content_band = attached_band.clone();
    cv::putText(content_band, "SONGS", {55, 25}, cv::FONT_HERSHEY_SIMPLEX, .45, 255, 1);
    cv::putText(content_band, "BOOSEY", {55, 190}, cv::FONT_HERSHEY_SIMPLEX, .45, 255, 1);
    const auto endpoints = [](const cv::Mat &band) {
        std::vector<int> result(band.rows, -1);
        for (int row = 0; row < band.rows; ++row)
            for (int column = band.cols - 1; column >= 0; --column)
                if (band.at<unsigned char>(row, column)) {
                    result[row] = column;
                    break;
                }
        return result;
    };
    std::vector<int> band_rows;
    for (int row = 0; row < content_band.rows; ++row)
        band_rows.push_back(row);
    const auto attached_end = endpoints(attached_band), content_end = endpoints(content_band);
    require(
        dewarper::detail::sideCandidatePreservesContent(45., 0., 99.5, band_rows, attached_end) &&
            !dewarper::detail::sideCandidatePreservesContent(45., 0., 99.5, band_rows, content_end),
        "A final music edge cut detached heading/imprint measured beyond the staff core");
    require(dewarper::detail::sideCandidatePreservesContent(145., 0., 99.5, band_rows, content_end),
            "A farther measured edge preserving all detached content was rejected");
    for (const double edge : {45., 60., 75.})
        require(dewarper::detail::sideCandidatePreservesContent(edge, 0., 99.5, band_rows,
                                                                attached_end),
                "The content veto disabled a genuine nearer stacked-leaf edge");
    require(
        !dewarper::detail::sideCandidatePreservesContent(120., -.3, 99.5, band_rows, content_end),
        "A tilted final edge clipped end-row content");

    using dewarper::detail::weakLayerBoundary;
    require(weakLayerBoundary(1.25, .8, true, .004, .6, 90, 100),
            "A supported stroke across unchanged paper was mistaken for a material edge");
    require(!weakLayerBoundary(1.25, .8, true, .2, .6, 90, 100),
            "A real luminance step was weakened by line support");
    require(!weakLayerBoundary(1.25, .8, true, .004, 20., 90, 100),
            "A real chromatic material boundary was weakened");
    require(!weakLayerBoundary(1.25, .8, false, .004, .6, 90, 100),
            "An explicitly selected nearer sheet edge was overridden");
    require(!weakLayerBoundary(1.25, .8, true, .004, .6, 20, 100) &&
                !weakLayerBoundary(1.25, .8, true, .004, .6, 0, 0) &&
                !weakLayerBoundary(1.25, .8, true, std::nan(""), .6, 90, 100) &&
                !weakLayerBoundary(1.25, .8, true, .004, std::nan(""), 90, 100),
            "Missing or invalid strip measurements were treated as unchanged material");
    require(!weakLayerBoundary(2.5, .8, true, .004, .6, 90, 100),
            "A strongly measured layer side was weakened");
    dewarper::json side = {
        {"observations", 90}, {"inlier_fraction", .9}, {"scatter_analysis_px", 1.}};
    dewarper::json physical = {{"boundary_refinement", {{"left", side}}}};
    require(dewarper::detail::hasMeasuredPaperSide(physical, "left", {200, 240}),
            "Valid physical side measurements were rejected");
    for (auto malformed : {dewarper::json(), dewarper::json("wrong"), dewarper::json::array()}) {
        physical["boundary_refinement"]["left"] = malformed;
        require(!dewarper::detail::hasMeasuredPaperSide(physical, "left", {200, 240}),
                "Malformed side diagnostics were accepted");
        physical["boundary_refinement"] = malformed;
        require(!dewarper::detail::hasMeasuredPaperSide(physical, "left", {200, 240}),
                "Malformed boundary diagnostics were accepted");
        physical = {{"boundary_refinement", {{"left", side}}}};
    }
    for (const char *key : {"observations", "inlier_fraction", "scatter_analysis_px"}) {
        physical["boundary_refinement"]["left"][key] = "wrong";
        require(!dewarper::detail::hasMeasuredPaperSide(physical, "left", {200, 240}),
                "Nonnumeric physical side measurements were accepted");
        physical["boundary_refinement"]["left"] = side;
    }
    dewarper::PageFold material_fold;
    material_fold.points = {{104, 0}, {104, 239}};
    material_fold.support = .95;
    material_fold.diagnostics = {{"first_end", .95}, {"last_end", .95}, {"in_margins", .95}};
    {
        dewarper::PageFold ridge;
        ridge.points = {{600., 40.}, {600., 559.}};
        ridge.support = .72;
        ridge.diagnostics = {{"first_end", .4}, {"last_end", .8}, {"in_margins", .6}};
        cv::Mat ruled(600, 800, CV_8U, cv::Scalar(220));
        for (int y = 90; y < 520; y += 55)
            for (int line = 0; line < 5; ++line)
                cv::line(ruled, {120, y + 6 * line}, {600, y + 6 * line}, 40, 1);
        cv::line(ruled, {600, 70}, {600, 540}, 35, 1);
        dewarper::json profile;
        require(dewarper::detail::narrowDarkRidgeOnPaper(ruled, ridge, profile),
                "A hairline end barline across similar paper was not recognized");
        auto decorated = cv::Mat(600, 800, CV_8U, cv::Scalar(220));
        cv::rectangle(decorated, {100, 70}, {600, 540}, 35, 1);
        require(dewarper::detail::narrowDarkRidgeOnPaper(decorated, ridge, profile),
                "A decorative frame was mistaken for a material step");
        cv::Mat adjacent_rule(600, 800, CV_8U, cv::Scalar(220));
        adjacent_rule.col(603).setTo(25);
        require(!dewarper::detail::narrowDarkRidgeOnPaper(adjacent_rule, ridge, profile),
                "A nearby ink rule was attributed to the candidate fold itself");
        cv::Mat changing_light = ruled.clone();
        for (int y = 0; y < changing_light.rows; ++y)
            for (int x = 0; x < changing_light.cols; ++x)
                changing_light.at<unsigned char>(y, x) = cv::saturate_cast<unsigned char>(
                    changing_light.at<unsigned char>(y, x) * (.65 + .3 * y / 600.));
        require(dewarper::detail::narrowDarkRidgeOnPaper(changing_light, ridge, profile),
                "Smooth illumination hid an otherwise identical printed ridge");
        cv::Mat sheet_edge(600, 800, CV_8U, cv::Scalar(220));
        sheet_edge.colRange(600, 800).setTo(145);
        require(!dewarper::detail::narrowDarkRidgeOnPaper(sheet_edge, ridge, profile),
                "A true sheet brightness step was identified as a thin ink rule");
        cv::Mat dark_art(600, 800, CV_8U, cv::Scalar(220));
        dark_art(cv::Rect(400, 40, 201, 520)).setTo(35);
        require(!dewarper::detail::narrowDarkRidgeOnPaper(dark_art, ridge, profile),
                "A broad dark artwork edge supplied a narrow-ridge verdict");
        cv::Mat gutter(600, 800, CV_8U);
        for (int y = 0; y < gutter.rows; ++y)
            for (int x = 0; x < gutter.cols; ++x)
                gutter.at<unsigned char>(y, x) = cv::saturate_cast<unsigned char>(
                    220. - 75. * std::exp(-std::abs(x - 600.) / 12.));
        require(!dewarper::detail::narrowDarkRidgeOnPaper(gutter, ridge, profile),
                "A broad similar-stock gutter shadow was rejected as an ink rule");

        dewarper::Document page;
        page.gray = ruled;
        page.pages.push_back(dewarper::detail::unwarpedFit(ruled.size()));
        const std::vector<cv::Point> inside{{120, 90}, {570, 90}, {570, 540}, {120, 540}};
        require(!dewarper::foldsBoundingPrint({ridge}, inside, 10.).empty() &&
                    dewarper::boundingFolds(page, 0, {ridge}, inside, 10.).empty(),
                "Hull clearance alone allowed an ink barline to exclude continuous paper");
        auto strong_gutter = ridge;
        strong_gutter.support = .95;
        strong_gutter.diagnostics = {{"first_end", .95}, {"last_end", .95}, {"in_margins", .95}};
        require(dewarper::boundingFolds(page, 0, {strong_gutter}, inside, 10.).size() == 1,
                "The ink-profile check overrode independently strong fold observations");
        page.gray = gutter;
        require(dewarper::boundingFolds(page, 0, {ridge}, inside, 10.).size() == 1,
                "A non-ink-shaped weak shadow lost its existing automatic ownership");
        page.gray = sheet_edge.clone();
        page.gray.col(600).setTo(20);
        require(dewarper::boundingFolds(page, 0, {ridge}, inside, 10.).size() == 1,
                "A genuine sheet step with a crisp dark edge was rejected");
        auto adjacent_to_material = ridge;
        adjacent_to_material.points = {{603., 40.}, {603., 559.}};
        int corroborated_ink_profiles = 0;
        for (const int outside_level : {145, 160, 175, 190, 250}) {
            page.gray = cv::Mat(600, 800, CV_8U, cv::Scalar(220));
            page.gray.colRange(600, 800).setTo(outside_level);
            page.gray.col(603).setTo(20);
            dewarper::json step_profile;
            const bool nearby_ink =
                dewarper::detail::narrowDarkRidgeOnPaper(page.gray, adjacent_to_material, profile);
            const bool nearby_material = dewarper::detail::sustainedFoldMaterialStep(
                page.gray, adjacent_to_material, step_profile);
            const auto nearby_bounds =
                dewarper::boundingFolds(page, 0, {adjacent_to_material}, inside, 10.);
            if (!nearby_material || nearby_bounds.size() != 1)
                std::cerr << "Nearby-ink material level=" << outside_level << " ink=" << nearby_ink
                          << " material=" << nearby_material << " bounds=" << nearby_bounds.size()
                          << '\n'
                          << profile.dump(2) << '\n'
                          << step_profile.dump(2) << '\n';
            require(nearby_material && nearby_bounds.size() == 1,
                    "Material evidence was lost beside an ink-shaped contrast endpoint");
            corroborated_ink_profiles += nearby_ink;
        }
        require(corroborated_ink_profiles > 0,
                "Nearby-ink controls never exercised material precedence over an ink profile");
        page.gray = ruled;
        page.pages[0].folds = std::vector<dewarper::BoundingFold>{{ridge, -1, {{"user", true}}}};
        require(dewarper::boundingFolds(page, 0, {}, inside, 10.).size() == 1,
                "Automatic ridge classification changed an explicit manual fold");
        bool stopped = false;
        try {
            dewarper::detail::narrowDarkRidgeOnPaper(
                ruled, ridge, profile, [] { throw std::runtime_error("cancel ridge scan"); });
        } catch (const std::runtime_error &error) {
            stopped = std::string(error.what()) == "cancel ridge scan";
        }
        require(stopped, "Ridge-profile sampling swallowed cancellation");
        auto malformed = ridge;
        malformed.points[0].x = std::nan("");
        require(!dewarper::detail::narrowDarkRidgeOnPaper(ruled, malformed, profile),
                "A nonfinite ridge path was sampled");
        malformed.points = {{600., 100.}, {600., 100.}};
        require(!dewarper::detail::narrowDarkRidgeOnPaper(ruled, malformed, profile),
                "A zero-span ridge acquired material evidence");
    }
    cv::Mat material(240, 200, CV_8U, cv::Scalar(220));
    material.colRange(104, 200).setTo(155);
    dewarper::json material_evidence;
    require(dewarper::detail::sustainedFoldMaterialStep(material, material_fold, material_evidence),
            "Differently lit facing paper did not corroborate a sustained observed fold");
    auto repeated_endpoint = material_fold;
    repeated_endpoint.points.push_back(repeated_endpoint.points.back());
    require(
        dewarper::detail::sustainedFoldMaterialStep(material, repeated_endpoint, material_evidence),
        "A duplicate final detector sample disabled valid material corroboration");
    repeated_endpoint.points.back().x += 1.;
    require(!dewarper::detail::sustainedFoldMaterialStep(material, repeated_endpoint,
                                                         material_evidence),
            "Two different fold columns at the same row were accepted");
    cv::Mat barline(240, 200, CV_8U, cv::Scalar(220));
    barline.colRange(103, 106).setTo(30);
    require(!dewarper::detail::sustainedFoldMaterialStep(barline, material_fold, material_evidence),
            "A printed barline on unchanged paper became independent material evidence");
    cv::Mat ramp(240, 200, CV_8U), crease(240, 200, CV_8U);
    for (int y = 0; y < ramp.rows; ++y)
        for (int x = 0; x < ramp.cols; ++x) {
            ramp.at<unsigned char>(y, x) = 80 + x / 2;
            crease.at<unsigned char>(y, x) =
                cv::saturate_cast<unsigned char>(220. - 90. * std::exp(-std::abs(x - 104.) / 8.));
        }
    require(
        !dewarper::detail::sustainedFoldMaterialStep(ramp, material_fold, material_evidence) &&
            !dewarper::detail::sustainedFoldMaterialStep(crease, material_fold, material_evidence),
        "A continuous illumination gradient or internal crease became a sheet boundary");
    cv::Mat isolated(240, 200, CV_8U, cv::Scalar(220));
    isolated(cv::Rect(104, 90, 96, 40)).setTo(155);
    require(
        !dewarper::detail::sustainedFoldMaterialStep(isolated, material_fold, material_evidence),
        "A short dark mark provided sustained material support");
    cv::Mat conflicting = material.clone();
    for (int y = 0; y < conflicting.rows; ++y)
        if ((y / 30) % 2)
            conflicting.row(y).colRange(104, 200).setTo(250);
    require(
        !dewarper::detail::sustainedFoldMaterialStep(conflicting, material_fold, material_evidence),
        "Contradictory material transitions formed one consistent seam");
    dewarper::Document folded;
    folded.analysis_scale = 1.;
    folded.gray = material;
    cv::cvtColor(material, folded.image.bgr, cv::COLOR_GRAY2BGR);
    folded.analysis_bgr = folded.image.bgr;
    folded.pages.push_back(dewarper::detail::unwarpedFit(material.size()));
    const std::vector<cv::Point> touching_ink{{20, 20}, {100, 20}, {100, 220}, {20, 220}};
    require(dewarper::foldsBoundingPrint({material_fold}, touching_ink, 10.).empty() &&
                dewarper::boundingFolds(folded, 0, {material_fold}, touching_ink, 10.).size() == 1,
            "Measured material did not resolve sub-clearance contact at a real fold");
    folded.gray = barline;
    require(dewarper::boundingFolds(folded, 0, {material_fold}, touching_ink, 10.).empty(),
            "A near-staff printed barline acquired page ownership");
    folded.gray = material;
    const std::vector<cv::Point> interior_ink{{20, 20}, {180, 20}, {180, 220}, {20, 220}};
    require(dewarper::boundingFolds(folded, 0, {material_fold}, interior_ink, 10.).empty(),
            "Material corroboration cut a fold through the target's interior");
    auto weak_fold = material_fold;
    weak_fold.diagnostics["last_end"] = .4;
    require(dewarper::boundingFolds(folded, 0, {weak_fold}, touching_ink, 10.).empty(),
            "Weak observed fold geometry was promoted by material evidence alone");
    bool material_canceled = false;
    try {
        dewarper::detail::sustainedFoldMaterialStep(material, material_fold, material_evidence, [] {
            throw std::runtime_error("cancel material scan");
        });
    } catch (const std::runtime_error &error) {
        material_canceled = std::string(error.what()) == "cancel material scan";
    }
    require(material_canceled, "Material-fold cancellation was swallowed");
    dewarper::PageModel left_model(cv::Matx33d::eye(), {0., 0., 1.}, 1., {0., 0.}, 0., 0., 1.);
    left_model.music_bounds = {20, 20, 80, 180};
    auto right_model = left_model;
    right_model.music_bounds = {120, 40, 180, 200};
    const std::vector<cv::Point> left_ink{{20, 20}, {80, 20}, {80, 180}, {20, 180}},
        right_ink{{120, 40}, {180, 40}, {180, 200}, {120, 200}};
    const auto assignment = dewarper::detail::facingPageAssignment(left_model, right_model);
    const auto assigned =
        dewarper::detail::assignedPageMask(assignment, {200, 240}, left_ink, right_ink, 5.);
    const auto opposite = dewarper::detail::assignedPageMask(
        dewarper::detail::facingPageAssignment(right_model, left_model), {200, 240}, right_ink,
        left_ink, 5.);
    require(!assigned.empty() && !opposite.empty() && !cv::countNonZero(assigned & opposite) &&
                cv::countNonZero(assigned | opposite) == assigned.total() &&
                assigned.at<unsigned char>(100, 80) && !assigned.at<unsigned char>(100, 110),
            "Two fitted pages did not receive complementary ownership of their gap");
    auto crossing_ink = left_ink;
    crossing_ink[1].x = crossing_ink[2].x = 102;
    require(dewarper::detail::assignedPageMask(assignment, {200, 240}, crossing_ink, right_ink, 5.)
                .empty(),
            "A page-assignment separator sacrificed observed target ink");
    auto overlapping = right_model;
    overlapping.music_bounds = {70, 40, 180, 200};
    require(
        dewarper::detail::facingPageAssignment(left_model, overlapping).points.empty() &&
            dewarper::detail::assignedPageMask(assignment, {200, 240}, {}, right_ink, 5.).empty(),
        "Overlapping or unsupported fits invented a page assignment");
    dewarper::PaperOutline blank;
    blank.confidence = .92;
    blank.diagnostics = {{"method", "observed paper foreground and physical binding"},
                         {"color_evidence", true},
                         {"printed_area_added", false},
                         {"frame_filled", false},
                         {"target_reference_coverage", 1.}};
    blank.observed_mask = cv::Mat::zeros(240, 200, CV_8U);
    blank.observed_mask(cv::Rect(20, 20, 150, 200)).setTo(255);
    blank.observed_mask(cv::Rect(35, 35, 10, 10)).setTo(0);
    cv::Mat blank_blocked = cv::Mat::zeros(blank.observed_mask.size(), CV_8U);
    blank_blocked(cv::Rect(140, 0, 60, 240)).setTo(255);
    const auto blank_candidate = [&](const dewarper::PaperOutline &proposal, bool assessed = true,
                                     bool ink = false, bool classic_empty = true,
                                     std::size_t count = 1) {
        return dewarper::detail::observedBlankPage(proposal, blank.observed_mask.size(), {90, 120},
                                                   blank_blocked, assessed, ink, classic_empty,
                                                   count);
    };
    const auto blank_selected = blank_candidate(blank);
    require(!blank_selected.empty() && !cv::countNonZero(blank_selected & ~blank.observed_mask) &&
                !cv::countNonZero(blank_selected & blank_blocked) &&
                !blank_selected.at<unsigned char>(40, 40),
            "Blank physical selection filled a hole or crossed excluded fold ownership");
    require(blank_candidate(blank, false).empty() && blank_candidate(blank, true, true).empty() &&
                blank_candidate(blank, true, false, false).empty() &&
                blank_candidate(blank, true, false, true, 2).empty(),
            "Blank replacement ignored content, assessment or another fitted page");
    auto disconnected_blank = blank;
    disconnected_blank.observed_mask = blank.observed_mask.clone();
    disconnected_blank.observed_mask(cv::Rect(180, 40, 10, 20)).setTo(255);
    require(blank_candidate(disconnected_blank).empty(),
            "Disconnected observed sheets were accepted as one blank target");
    auto frame_blank = blank;
    frame_blank.diagnostics["frame_filled"] = true;
    require(blank_candidate(frame_blank).empty(), "Frame-filled blank behavior changed");
    auto weak_blank = blank;
    weak_blank.confidence = .7;
    require(blank_candidate(weak_blank).empty(), "A fallback silhouette replaced a blank fit");
    weak_blank = blank;
    weak_blank.diagnostics["color_evidence"] = false;
    require(blank_candidate(weak_blank).empty(), "Missing independent color evidence was accepted");
    weak_blank = blank;
    weak_blank.diagnostics["target_reference_coverage"] = nullptr;
    require(blank_candidate(weak_blank).empty(), "Invalid target coverage was accepted");
    weak_blank = blank;
    weak_blank.diagnostics["printed_area_added"] = true;
    require(blank_candidate(weak_blank).empty(),
            "Borrowed printed-area geometry established a blank sheet");
    const auto blank_document = [](bool faint_content) {
        dewarper::Document document;
        document.assessment = {{"action", "passthrough"}, {"reason", "blank"}};
        document.image.bgr = cv::Mat(320, 256, CV_8UC3, cv::Scalar::all(60));
        document.image.bgr(cv::Rect(25, 25, 206, 270)).setTo(cv::Scalar::all(235));
        if (faint_content)
            for (int y : {110, 155, 200})
                cv::putText(document.image.bgr, "Faint text", {45, y}, cv::FONT_HERSHEY_SIMPLEX, .6,
                            cv::Scalar::all(180), 1, cv::LINE_AA);
        document.analysis_bgr = document.image.bgr;
        cv::cvtColor(document.image.bgr, document.gray, cv::COLOR_BGR2GRAY);
        document.analysis_scale = 1.;
        document.pages.push_back(dewarper::detail::unwarpedFit(document.gray.size()));
        return document;
    };
    const auto blank_document_paper = [&] {
        auto proposal = blank;
        proposal.observed_mask = cv::Mat::zeros(320, 256, CV_8U);
        proposal.observed_mask(cv::Rect(25, 25, 206, 270)).setTo(255);
        proposal.boundary = {{25, 25}, {230, 25}, {230, 294}, {25, 294}};
        return proposal;
    }();
    const auto genuinely_blank = blank_document(false);
    const auto blank_layers =
        dewarper::detail::measureLayersWithPaper(genuinely_blank, 0, &blank_document_paper, {});
    require(blank_layers.diagnostics.at("page_support")
                .at("blank_physical_selection")
                .at("selected")
                .get<bool>(),
            "A measured connected blank sheet was not selected by the complete producer");
    const auto misassessed_blank = blank_document(true);
    const auto faint_layers =
        dewarper::detail::measureLayersWithPaper(misassessed_blank, 0, &blank_document_paper, {});
    require(!faint_layers.diagnostics.at("page_support")
                    .at("blank_physical_selection")
                    .at("classic_content_empty")
                    .get<bool>() &&
                !faint_layers.diagnostics.at("page_support")
                     .at("blank_physical_selection")
                     .at("selected")
                     .get<bool>(),
            "A blank assessment erased independently detected faint text");
    cv::Mat page = cv::Mat::zeros(240, 200, CV_8U);
    page(cv::Rect(40, 90, 120, 110)).setTo(255);
    cv::Mat measured = page.clone();
    measured(cv::Rect(40, 40, 120, 50)).setTo(255);
    cv::Mat outward = cv::Mat::zeros(page.size(), CV_8U);
    outward(cv::Rect(0, 0, 200, 90)).setTo(255);
    dewarper::json diagnostics;
    auto extension =
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, {});
    require(cv::countNonZero(extension) == 6000,
            "Continuous paper beyond a weak side was not recovered");
    require(cv::countNonZero(extension & page) == 0, "Recovery modified existing page membership");
    auto inset = measured.clone();
    inset(cv::Rect(40, 160, 120, 40)).setTo(0);
    require(dewarper::contiguousPageExtension(page, inset, outward, 120., diagnostics, {}).empty(),
            "A conflicting physical detector was allowed to replace the layer page");
    auto remote = page.clone();
    remote(cv::Rect(40, 10, 120, 50)).setTo(255);
    require(dewarper::contiguousPageExtension(page, remote, outward, 120., diagnostics, {}).empty(),
            "Detached remote paper was allowed to enlarge the page");
    auto point_touch = page.clone();
    point_touch(cv::Rect(0, 0, 40, 90)).setTo(255);
    require(dewarper::contiguousPageExtension(page, point_touch, outward, 120., diagnostics, {})
                .empty(),
            "Paper meeting only at one corner was treated as a continuous sheet");
    auto thin_bridge = page.clone();
    thin_bridge(cv::Rect(40, 40, 120, 40)).setTo(255);
    thin_bridge(cv::Rect(99, 80, 2, 10)).setTo(255);
    require(dewarper::contiguousPageExtension(page, thin_bridge, outward, 120., diagnostics, {})
                .empty(),
            "A narrow bridge to remote paper was treated as sustained sheet support");
    auto fragmented = measured.clone();
    fragmented(cv::Rect(0, 0, 30, 80)).setTo(255);
    const auto without_remote =
        dewarper::contiguousPageExtension(page, fragmented, outward, 120., diagnostics, {});
    require(cv::countNonZero(without_remote) == 6000 &&
                !cv::countNonZero(without_remote(cv::Rect(0, 0, 30, 80))),
            "Detached paper was retained alongside the continuous extension");
    auto wrong_side = page.clone();
    wrong_side(cv::Rect(40, 200, 120, 35)).setTo(255);
    require(
        dewarper::contiguousPageExtension(page, wrong_side, outward, 120., diagnostics, {}).empty(),
        "Strongly observed sides were overridden by the optional detector");
    auto almost_outward = measured.clone();
    almost_outward(cv::Rect(39, 40, 1, 160)).setTo(255);
    const auto clipped =
        dewarper::contiguousPageExtension(page, almost_outward, outward, 120., diagnostics, {});
    require(!clipped.empty() && cv::countNonZero(clipped & ~outward) == 0,
            "A tolerated wrong-side sliver was restored outside the eligible extension");
    cv::Mat blocked = cv::Mat::zeros(page.size(), CV_8U);
    blocked(cv::Rect(40, 40, 30, 50)).setTo(255);
    const auto beside_fold =
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, {}, blocked);
    require(cv::countNonZero(beside_fold) == 4500 && cv::countNonZero(beside_fold & blocked) == 0,
            "Recovery restored paper beyond an existing fold exclusion");
    blocked.setTo(0);
    blocked(cv::Rect(40, 85, 120, 5)).setTo(255);
    require(
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, {}, blocked)
            .empty(),
        "Recovery crossed a fold separating the added surface from the page");
    blocked.setTo(0);
    blocked(cv::Rect(40, 60, 120, 5)).setTo(255);
    const auto split_by_fold =
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, {}, blocked);
    require(cv::countNonZero(split_by_fold) == 3000 &&
                !cv::countNonZero(split_by_fold(cv::Rect(40, 40, 120, 20))),
            "Fold clipping left a detached island in the recovered page");
    auto alias = page.clone();
    alias(cv::Rect(40, 89, 120, 1)).setTo(255);
    require(dewarper::contiguousPageExtension(page, alias, outward, 120., diagnostics, {}).empty(),
            "Substantial recovery was inferred from boundary rasterization noise");
    auto two_sides = measured.clone();
    two_sides(cv::Rect(10, 90, 30, 110)).setTo(255);
    auto both_outward = outward.clone();
    both_outward(cv::Rect(0, 90, 40, 150)).setTo(255);
    require(cv::countNonZero(dewarper::contiguousPageExtension(page, two_sides, both_outward, 110.,
                                                               diagnostics, {})) == 9300,
            "Two independently supported weak sides were not recovered");
    auto hole_page = page.clone();
    hole_page(cv::Rect(70, 120, 20, 20)).setTo(0);
    cv::Mat all_allowed(page.size(), CV_8U, cv::Scalar(255));
    const auto hole_extension =
        dewarper::contiguousPageExtension(hole_page, measured, all_allowed, 120., diagnostics, {});
    require(!hole_extension.empty() && !cv::countNonZero(hole_extension(cv::Rect(70, 120, 20, 20))),
            "Independent exterior support filled an existing enclosed hole");
    auto cut_measured = measured.clone();
    cut_measured(cv::Rect(80, 40, 4, 25)).setTo(0);
    const auto notched =
        dewarper::contiguousPageExtension(page, cut_measured, outward, 120., diagnostics, {});
    require(!notched.empty() && !cv::countNonZero(notched(cv::Rect(80, 40, 4, 25))),
            "A genuine notch in the measured extension was filled");
    auto uncertain_measurement = measured.clone();
    uncertain_measurement(cv::Rect(160, 90, 30, 110)).setTo(255);
    cv::Mat extra = uncertain_measurement & ~page;
    cv::Mat owners = cv::Mat::zeros(page.size(), CV_8U);
    owners(cv::Rect(40, 40, 120, 50)).setTo(1 << 2);
    owners(cv::Rect(160, 90, 30, 110)).setTo(1 << 1);
    const auto guarded = dewarper::detail::guardedPageExtension(uncertain_measurement, extra,
                                                                owners, {2., 30., 2., 2.});
    cv::Mat tight = page | guarded;
    require(!cv::countNonZero(page & ~tight),
            "An uncertain distant recovered side shrank the original layer page");
    require(cv::countNonZero(guarded(cv::Rect(40, 40, 120, 50))) == 6000,
            "Right-side uncertainty was applied to unrelated top recovery");
    require(!cv::countNonZero(guarded(cv::Rect(162, 90, 28, 110))) &&
                cv::countNonZero(guarded(cv::Rect(160, 120, 2, 20))) > 0,
            "New right-side support did not retain its measured uncertainty inset");
    require(tight.at<unsigned char>(199, 159) && tight.at<unsigned char>(90, 40),
            "Unchanged original top or bottom shrank from added-side uncertainty");
    const dewarper::json uncertain_binding = {
        {"bindings", {{{"side", "right"}, {"uncertainty_px", 30.}}}}};
    require(dewarper::detail::measuredSupportUncertainty(uncertain_binding, "right", {200, 240},
                                                         30.) == 30. &&
                dewarper::detail::measuredSupportUncertainty(uncertain_binding, "top", {200, 240},
                                                             30.) == 2.,
            "A known right binding propagated its uncertainty to another side");
    require(dewarper::detail::measuredSupportUncertainty(uncertain_binding, "top", {200, 240},
                                                         40.) == 40.,
            "Unexplained physical uncertainty was discarded");
    int polls = 0;
    bool canceled = false;
    try {
        dewarper::contiguousPageExtension(page, measured, outward, 120., diagnostics, [&] {
            if (++polls == 3)
                throw std::runtime_error("cancel measured support");
        });
    } catch (const std::runtime_error &error) {
        canceled = std::string(error.what()) == "cancel measured support";
    }
    require(canceled && polls == 3, "Page-support cancellation was swallowed or delayed");
    std::cout << "connected paper-support contracts passed\n";
}
