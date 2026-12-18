#include "dewarper/document_detection.hpp"
#include "dewarper/pipeline.hpp"
#include "../src/geometry_math.hpp"
#include "../src/document_analysis.hpp"
#include "../src/pipeline_internal.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <filesystem>
#include <functional>
#include <iostream>

using namespace dewarper;
namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
cv::Mat spread(bool supported_right) {
    cv::Mat image(800, 1200, CV_8UC1, cv::Scalar(30));
    cv::rectangle(image, {0, 0}, {500, 680}, 235, cv::FILLED);
    cv::rectangle(image, supported_right ? cv::Point(650, 80) : cv::Point(650, 0),
                  supported_right ? cv::Point(1120, 720) : cv::Point(1199, 680), 235, cv::FILLED);
    if (supported_right)
        for (int y : {250, 400, 550})
            for (int x = 710; x < 1050; x += 18) {
                cv::line(image, {x, y}, {x, y + 22}, 20, 3);
                cv::line(image, {x + 10, y}, {x + 10, y + 22}, 20, 3);
                cv::line(image, {x, y + 10}, {x + 10, y + 10}, 20, 3);
            }
    return image;
}
void checkAlignedTextBand() {
    using Line = std::vector<cv::Point2d>;
    const Line column{{10., 5.}, {14., 44.}, {18., 86.}, {19., 107.}, {25., 164.}, {33., 242.}};
    Line indented = column;
    for (std::size_t i = 3; i < indented.size(); ++i)
        indented[i].x += 23.;
    require(!detail::steppedMargin(column, 1000.) && detail::steppedMargin(indented, 1000.),
            "an indent was treated as a continuous perspective guide");
    const auto row = [](double x, double y, double slope) {
        Line points;
        for (int i = 0; i < 12; ++i)
            points.emplace_back(x + i * 12., y + i * 12. * slope);
        return points;
    };
    const auto left = row(110., 600., .018), center = row(450., 640., .023),
               right = row(730., 625., .021), mark = row(460., 660., -.021),
               heading = row(600., 105., .019);
    require(detail::alignedTextBand({heading, left, center, mark, right}, 1000.) ==
                std::vector<Line>{left, center, right},
            "isolated title or handwritten mark influenced the aligned print band");
    require(detail::alignedTextBand({heading, left, center, mark}, 1000.).empty() &&
                detail::alignedTextBand({left, center, row(280., 610., .018)}, 1000.).empty(),
            "short or narrow text cluster acquired a full-width reference");
}

void checkRegionFallback() {
    const cv::Mat image = spread(true);
    bool rejected_without_fallback = false;
    try {
        (void)fitDocumentPages(image, 2, false);
    } catch (const InsufficientDocumentGeometry &) {
        rejected_without_fallback = true;
    }
    require(rejected_without_fallback,
            "fixture does not exercise a detected spread with an unsupported leaf");
    for (const std::optional<int> count : {std::optional<int>{}, std::optional<int>{2}}) {
        int calls = 0;
        cv::Rect missing;
        const auto fits = fitDocumentPages(image, count, false, {}, [&](const cv::Rect &region) {
            ++calls;
            missing = region;
            return detail::unwarpedFit(image.size()).model;
        });
        require(fits.size() == 2 && calls == 1 && missing.x == 0,
                "one unsupported leaf discarded the detected spread");
        auto expected = fitDocumentRegion(
            image, {missing.br().x, 0, image.cols - missing.br().x, image.rows}, false);
        auto diagnostics = fits[1].first.diagnostics;
        diagnostics.erase("page_side");
        require(diagnostics == expected.first.diagnostics &&
                    fits[1].second.toJson() == expected.second.toJson(),
                "fallback changed the supported sibling's fit or observations");
        require(fits[0].first.diagnostics.value("mode", "") == "passthrough",
                "unsupported corner acquired invented perspective");
    }
    int fallback_calls = 0;
    bool canceled = false;
    try {
        (void)fitDocumentPages(image, 2, false, {}, [&](const cv::Rect &) -> PageModel {
            ++fallback_calls;
            throw OperationCancelled();
        });
    } catch (const OperationCancelled &) {
        canceled = true;
    }
    require(canceled && fallback_calls == 1, "canceled fallback was caught as missing geometry");
    fallback_calls = 0;
    canceled = false;
    try {
        (void)fitDocumentPages(
            image, 2, false, [] { throw OperationCancelled(); },
            [&](const cv::Rect &) {
                ++fallback_calls;
                return detail::unwarpedFit(image.size()).model;
            });
    } catch (const OperationCancelled &) {
        canceled = true;
    }
    require(canceled && !fallback_calls, "canceled fitting invoked a fallback");
    const auto unsupported = spread(false);
    for (const std::optional<int> count : {std::optional<int>{}, std::optional<int>{2}}) {
        int calls = 0;
        std::string without_error, with_error;
        std::vector<DocumentFit> without, with;
        try {
            without = fitDocumentPages(unsupported, count, false);
        } catch (const InsufficientDocumentGeometry &error) {
            without_error = error.what();
        }
        try {
            with = fitDocumentPages(unsupported, count, false, {}, [&](const cv::Rect &) {
                ++calls;
                return detail::unwarpedFit(unsupported.size()).model;
            });
        } catch (const InsufficientDocumentGeometry &error) {
            with_error = error.what();
        }
        require(!calls && without_error == with_error && without.size() == with.size(),
                "all-unsupported regions changed the existing fallback policy");
        for (std::size_t i = 0; i < with.size(); ++i)
            require(with[i].first.diagnostics == without[i].first.diagnostics &&
                        with[i].second.toJson() == without[i].second.toJson(),
                    "all-unsupported regions changed the full-photo result");
    }
}
cv::Mat sideViewSpread(bool both_sideways) {
    cv::Mat image(1500, 2300, CV_8UC1, cv::Scalar(60));
    const auto sideways = [&](float outer, float inner, float vanishing) {
        const float fraction = (inner - outer) / (vanishing - outer);
        const std::vector<cv::Point2f> corners{{outer, 150.f},
                                               {inner, 150.f + 600.f * fraction},
                                               {inner, 1350.f - 600.f * fraction},
                                               {outer, 1350.f}},
            flat{{0.f, 0.f}, {1000.f, 0.f}, {1000.f, 1400.f}, {0.f, 1400.f}};
        cv::Mat page(1400, 1000, CV_8UC1, cv::Scalar(255)), seen;
        for (int y = 150; y < 1300; y += 48)
            cv::putText(page, "THE TEXT OF A PAGE SEEN FROM ITS SIDE", {60, y},
                        cv::FONT_HERSHEY_SIMPLEX, 1.1, 0, 3, cv::LINE_AA);
        cv::warpPerspective(page, seen, cv::getPerspectiveTransform(flat, corners), image.size(),
                            cv::INTER_LINEAR, cv::BORDER_CONSTANT, 255);
        cv::Mat sheet(image.size(), CV_8UC1, cv::Scalar(0));
        std::vector<cv::Point> outline;
        for (const auto &corner : corners)
            outline.emplace_back(cvRound(corner.x), cvRound(corner.y));
        cv::fillPoly(sheet, std::vector<std::vector<cv::Point>>{outline}, 255);
        image.setTo(228, sheet);
        image.setTo(30, sheet & (seen < 128));
    };
    sideways(100.f, 1000.f, 1300.f);
    if (both_sideways) {
        sideways(2200.f, 1300.f, 1000.f);
        return image;
    }
    cv::rectangle(image, {1250, 250}, {2150, 1350}, 228, cv::FILLED);
    for (int y = 340; y < 1300; y += 42)
        cv::putText(image, "AN ORDINARY PAGE OF PRINTED TEXT", {1300, y}, cv::FONT_HERSHEY_SIMPLEX,
                    .9, 30, 2, cv::LINE_AA);
    return image;
}
void checkUnstableLeaf() {
    const auto image = sideViewSpread(false);
    int calls = 0;
    const auto preserve = [&](const cv::Rect &) {
        ++calls;
        return detail::unwarpedFit(image.size()).model;
    };
    const auto fits = fitDocumentPages(image, 2, false, {}, preserve);
    require(fits.size() == 2 && calls == 1, "an unstable leaf ended its facing leaf's fit");
    require(fits[0].first.diagnostics.value("mode", "") == "passthrough" &&
                fits[0].first.diagnostics.value("document_fit_failure", "") ==
                    "a document-page projection cannot cover the complete photograph",
            "the unstable leaf was not preserved with its failure");
    require(fits[1].first.diagnostics.value("mode", "") == "document",
            "the stable leaf lost its document fit");
    const auto automatic = fitDocumentPages(image, std::nullopt, false, {}, preserve);
    require(automatic.size() == 2 && calls == 2 &&
                automatic[0].first.diagnostics.value("document_fit_failure", "") ==
                    "a document-page projection cannot cover the complete photograph" &&
                automatic[1].first.diagnostics.value("mode", "") == "document",
            "an unstable leaf ended its facing leaf's fit in a spread found automatically");
    bool failed = false;
    try {
        (void)fitDocumentPages(sideViewSpread(true), 2, false, {}, preserve);
    } catch (const Error &error) {
        failed = std::string(error.what()) ==
                 "a document-page projection cannot cover the complete photograph";
    }
    require(failed, "two unstable leaves' failure was lost");
}
void checkSmallPrint() {
    cv::Mat page(4000, 3000, CV_8UC1, cv::Scalar(232));
    for (int y = 1400; y < 2400; y += 40)
        cv::putText(page, "a narrow column of small print set in lines", {1200, y},
                    cv::FONT_HERSHEY_SIMPLEX, .6, 40, 1, cv::LINE_AA);
    require(assessContent(page)["action"] == "analyze",
            "print too small for the assessment's reduced view left its page uncorrected");
}
void checkMarginNotes() {
    cv::Mat page(1240, 960, CV_8UC1, cv::Scalar(36));
    cv::rectangle(page, {85, 75}, {875, 1165}, 235, cv::FILLED);
    for (int y = 280; y < 1100; y += 55)
        cv::putText(page, "WORDS AND MUSIC FOR THE STAGE", {163, y}, cv::FONT_HERSHEY_COMPLEX, .83,
                    28, 2, cv::LINE_AA);
    const auto measure = [&](int rise) {
        auto marked = page.clone();
        for (int i = 0; i < 14; ++i)
            cv::putText(marked, "H", {135 + 20 * i, 202 - rise * i}, cv::FONT_HERSHEY_SIMPLEX, .72,
                        61, 2, cv::LINE_AA);
        return fitDocument(marked, false).second.text_baselines;
    };
    const auto title = measure(0);
    const auto note = measure(3);
    require(note.size() >= 12 && title.size() == note.size() + 1 && title.front().front().y < 220 &&
                note.front().front().y > 250,
            "a marginal note steered the page or the printed heading was lost");
    cv::rectangle(page, {85, 75}, {875, 1165}, 235, cv::FILLED);
    for (int y : {580, 640})
        cv::putText(page, "MUSIC FOR THE STAGE", {256, y}, cv::FONT_HERSHEY_COMPLEX, .88, 28, 2,
                    cv::LINE_AA);
    const auto sparse_title = measure(0);
    const auto sparse_note = measure(3);
    require(sparse_title.size() == 3 && sparse_note.size() == 2 &&
                sparse_note.front().front().y > 550,
            "a two-line title was aligned with a marginal note");
}

void checkRaggedMargins() {
    cv::Mat page(1240, 960, CV_8UC1, cv::Scalar(36));
    cv::rectangle(page, {85, 75}, {875, 1165}, 235, cv::FILLED);
    for (int i = 0; i < 15; ++i) {
        const int inset = 4 * (7 * i % 5 - 2);
        cv::putText(page, "WORDS AND MUSIC FOR THE STAGE", {163 + inset, 280 + 55 * i},
                    cv::FONT_HERSHEY_COMPLEX, .83, 28, 2, cv::LINE_AA);
    }
    const auto [fit, evidence] = fitDocument(page, false);
    require(evidence.text_baselines.size() >= 12, "a ragged margin discarded the printed lines");
    for (int x : {180, 480, 780}) {
        std::vector<cv::Point2d> column;
        for (int i = 0; i < 15; ++i)
            column.emplace_back(x, 280 + 55 * i);
        const auto flat = fit.inverse(column);
        const auto [lo, hi] =
            std::minmax_element(flat.begin(), flat.end(), [](auto a, auto b) { return a.x < b.x; });
        require((hi->x - lo->x) * fit.pixel_scale < .5, "ragged line endings bent a straight page");
    }
}
void checkNonMusicFlatness() {
    cv::Mat image(1600, 1200, CV_8UC1, cv::Scalar(40));
    cv::rectangle(image, {150, 120}, {1050, 1480}, 232, cv::FILLED);
    for (int y = 300; y < 1300; y += 50)
        cv::putText(image, "LINES OF TEXT PRINTED STRAIGHT AND LEVEL", {260, y},
                    cv::FONT_HERSHEY_SIMPLEX, .9, 30, 2, cv::LINE_AA);
    const auto lines = detectNonMusicLines(image);
    const auto count = [](const std::vector<NonMusicLine> &found, NonMusicLine::Kind kind) {
        return std::count_if(found.begin(), found.end(),
                             [&](const auto &line) { return line.kind == kind; });
    };
    require(count(lines, NonMusicLine::Kind::text) >= 18 &&
                count(lines, NonMusicLine::Kind::paper_edge) == 4,
            "the text rows and the paper's four edges were not all measured");
    const auto upper = detectNonMusicLines(image, [](cv::Point2d point) { return point.y > 800; });
    require(count(upper, NonMusicLine::Kind::text) >= 8 &&
                count(upper, NonMusicLine::Kind::text) <=
                    count(lines, NonMusicLine::Kind::text) / 2 + 1,
            "lines under the music were kept");
    const auto flat = detail::unwarpedFit(image.size()).model;
    const auto level = nonMusicFlatness(flat, lines, image.size());
    require(level.lines == lines.size() && level.support > 5. && level.departure() < .004,
            "a flat page's straight lines were not measured as flat");
    const cv::Point2d centre(600., 800.);
    auto turned = lines, bowed = lines;
    for (auto &line : turned)
        for (auto &point : line.points) {
            const auto relative = point - centre;
            point = centre + cv::Point2d(relative.x * std::cos(.05) - relative.y * std::sin(.05),
                                         relative.x * std::sin(.05) + relative.y * std::cos(.05));
        }
    for (auto &line : bowed)
        for (auto &point : line.points)
            point.y += 40. * std::pow((point.x - centre.x) / 450., 2);
    const auto lean = nonMusicFlatness(flat, turned, image.size());
    const auto bow = nonMusicFlatness(flat, bowed, image.size());
    require(lean.lean > .03 && lean.lean < .055 && lean.bow < level.bow + .002,
            "lines turned by 0.05 rad were not measured as leaning");
    require(bow.bow > level.bow + .01 && bow.departure() > 5. * level.departure(),
            "bowed rows were not measured as bowed");
}
using Seen = std::function<cv::Point(double, double)>;
cv::Mat leaf(const PageModel &truth, const std::function<void(cv::Mat &, const Seen &)> &print) {
    cv::Mat image(1600, 1200, CV_8UC1, cv::Scalar(40));
    const Seen seen = [&](double x, double y) {
        const auto point = truth.forward(cv::Point2d(x, y));
        return cv::Point(cvRound(point.x * 8), cvRound(point.y * 8));
    };
    std::vector<cv::Point> sheet;
    for (int i = 0; i <= 40; ++i)
        sheet.push_back(seen(-.5 + i / 40., -.68));
    for (int i = 0; i <= 40; ++i)
        sheet.push_back(seen(.5 - i / 40., .68));
    cv::fillPoly(image, std::vector<std::vector<cv::Point>>{sheet}, 232, cv::LINE_AA, 3);
    print(image, seen);
    return image;
}
void letter(cv::Mat &image, const Seen &seen, double x, double y) {
    cv::line(image, seen(x, y), seen(x, y + .02), 30, 2, cv::LINE_AA, 3);
    cv::line(image, seen(x + .014, y), seen(x + .014, y + .02), 30, 2, cv::LINE_AA, 3);
    cv::line(image, seen(x, y + .01), seen(x + .014, y + .01), 30, 2, cv::LINE_AA, 3);
}
cv::Mat curledLeaf(const PageModel &truth) {
    return leaf(truth, [](cv::Mat &image, const Seen &seen) {
        for (double y = -.5; y < .5; y += .05)
            for (double x = -.38; x < .37; x += .03)
                letter(image, seen, x, y);
    });
}
cv::Mat framedTitle(const PageModel &truth, double arc) {
    return leaf(truth, [&](cv::Mat &image, const Seen &seen) {
        const double inset = .42, span = .3;
        std::vector<cv::Point> frame;
        for (int i = 0; i <= 40; ++i)
            frame.push_back(seen(-inset + 2 * inset * i / 40., -inset - .16));
        for (int i = 0; i <= 40; ++i)
            frame.push_back(seen(inset - 2 * inset * i / 40., inset + .16));
        cv::polylines(image, std::vector<std::vector<cv::Point>>{frame}, true, 30, 3, cv::LINE_AA,
                      3);
        for (double x = -span; x < span; x += .03)
            letter(image, seen, x, -.4 - arc * (1. - x * x / (span * span)));
        for (const double y : {-.1, .0})
            for (double x = -.12; x < .12; x += .03)
                letter(image, seen, x, y);
        for (const double y : {.25, .45})
            for (double x = -span; x < span; x += .03)
                letter(image, seen, x, y);
    });
}
double widthError(const PageModel &fit, const PageModel &truth) {
    std::vector<cv::Point2d> row;
    for (int i = 0; i <= 16; ++i)
        row.emplace_back(-.4 + i * .05, 0.);
    const auto recovered = fit.inverse(truth.forward(row));
    const double scale = (recovered.back().x - recovered.front().x) / .8;
    double worst = 0.;
    for (std::size_t i = 0; i < row.size(); ++i)
        worst = std::max(worst, std::abs((recovered[i].x - recovered.front().x) / scale -
                                         (row[i].x - row.front().x)));
    return worst;
}
void checkCurvedPaper() {
    const auto rotation = geometry_math::rotationFromVector(cv::Vec3d(.08, -.12, .02));
    for (const double curvature : {-.54, .54}) {
        const PageModel truth(rotation, {0., 0., 1600. / 820.}, 1600., {600., 800.}, curvature, 0.,
                              820.);
        const auto page = leaf(truth, [](cv::Mat &image, const Seen &seen) {
            for (const double y : {-.38, -.08, .08, .43})
                for (double x = -.24; x < .24; x += .03)
                    letter(image, seen, x, y);
        });
        const auto [fit, evidence] = fitDocument(page, false);
        require(evidence.text_baselines.size() >= 3 && evidence.page_edges.size() == 4,
                "smooth paper edges were discarded on a sparse page");
        require(fit.curvature * curvature > 0. && widthError(fit, truth) < .005,
                "sparse print did not preserve the bend or the widths of the page");
        for (const double y : {-.57, .57}) {
            std::vector<cv::Point2d> line;
            for (int i = 0; i <= 20; ++i)
                line.emplace_back(-.4 + .04 * i, y);
            const auto recovered = fit.inverse(truth.forward(line));
            const auto [low, high] = std::minmax_element(recovered.begin(), recovered.end(),
                                                         [](auto a, auto b) { return a.y < b.y; });
            require(high->y - low->y < .005, "an unprinted part of the paper remained bent");
        }
    }
}
void checkLongLens() {
    const auto rotation = geometry_math::rotationFromVector(cv::Vec3d(-.61, .04, .022));
    cv::Mat page(1200, 900, CV_8U, cv::Scalar(227));
    for (int i = 0; i < 22; ++i)
        cv::putText(page,
                    i % 2 ? "Over the river, the moon is rising." : "Paper and song on the shelf.",
                    {150, 180 + i * 38}, 0, .85, cv::Scalar(25), 2, cv::LINE_AA);
    const cv::Matx33d camera(5250., 0., 630., 0., 5250., 750., 0., 0., 1.);
    const cv::Matx33d plane(rotation(0, 0), rotation(0, 1), 0., rotation(1, 0), rotation(1, 1), 0.,
                            rotation(2, 0), rotation(2, 1), 5250. * 1.13);
    const cv::Matx33d offset(1., 0., -450., 0., 1., -600., 0., 0., 1.);
    cv::Mat seen;
    cv::warpPerspective(page, seen, camera * plane * offset, {1260, 1500}, cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, 55);
    const auto fit = fitDocument(seen).first;
    const std::vector<cv::Point2d> paper{{0., 0.}, {900., 0.}, {0., 1200.}};
    std::vector<cv::Point2d> image;
    cv::perspectiveTransform(paper, image, camera * plane * offset);
    const auto points = fit.inverse(image);
    const double aspect =
        cv::norm(points[1] - points[0]) / (cv::norm(points[2] - points[0]) * fit.height_scale);
    require(std::abs(aspect / .75 - 1.) < .04, "strong perspective stretched a long-lens view");
}
void checkGutterCurl() {
    const PageModel truth(geometry_math::rotationFromVector(cv::Vec3d(.22, -.06, .01)),
                          {0., 0., 1600. / 760.}, 1600., {600., 800.}, .1, 0., 760., 7.);
    const auto fit = fitDocument(curledLeaf(truth), false).first;
    require(fit.bend_rate != 0. && widthError(fit, truth) < .001,
            "a leaf's curl toward the gutter was left in its widths");
}
void checkLongLineCurl() {
    const auto rotation = geometry_math::rotationFromVector(cv::Vec3d(.22, -.06, .01));
    const PageModel curled(rotation, {0., 0., 1600. / 760.}, 1600., {600., 800.}, .16, .12, 760.,
                           6.);
    const auto fit = fitDocument(framedTitle(curled, 0.), false).first;
    require(fit.bend_rate != 0. && widthError(fit, curled) < .002,
            "a framed title page's curl was left in its widths");
    const PageModel flat(rotation, {0., 0., 1600. / 760.}, 1600., {600., 800.}, 0., 0., 760.);
    const auto arched = fitDocument(framedTitle(flat, .03), false).first;
    require(arched.bend_rate == 0. && arched.curvature == 0.,
            "a title set on an arc bent a flat page");
}
void checkThinStrips(const std::filesystem::path &folder) {
    std::vector<std::pair<std::string, cv::Mat>> strips{
        {"white-1000x2", cv::Mat(2, 1000, CV_8UC1, cv::Scalar(255))},
        {"white-2x1000", cv::Mat(1000, 2, CV_8UC1, cv::Scalar(255))}};
    for (int height : {2, 3}) {
        cv::Mat spread(height, 1200, CV_8UC1, cv::Scalar(255));
        spread.colRange(590, 610).setTo(0);
        strips.emplace_back("split-1200x" + std::to_string(height), spread);
    }
    for (const auto &[name, strip] : strips) {
        for (const std::optional<int> count : {std::optional<int>{}, std::optional<int>{2}}) {
            bool insufficient = false;
            try {
                (void)fitDocumentPages(strip, count);
            } catch (const InsufficientDocumentGeometry &) {
                insufficient = true;
            }
            require(insufficient, "a strip a few pixels thick acquired document geometry");
        }
        const auto path = folder / (name + ".png");
        require(cv::imwrite(path.string(), strip), "could not save a generated strip");
        const auto document = openDocument(path);
        require(document.pages.size() == 1 &&
                    document.pages[0].model.diagnostics.value("mode", "") == "passthrough",
                "a strip a few pixels thick was not passed through");
        const auto exported = exportDocument(document, folder / (name + ".tif"), {},
                                             folder / (name + "-diagnostics"));
        require(exported.size() == 1 && exported[0].size == strip.size(),
                "a strip a few pixels thick changed size on export");
    }
}
void checkPipeline(const std::filesystem::path &folder) {
    const auto path = folder / "unsupported-corner-spread.png";
    require(cv::imwrite(path.string(), spread(true)), "could not save generated spread");
    for (const std::optional<int> count : {std::optional<int>{}, std::optional<int>{2}}) {
        AnalysisOptions options;
        options.page_count = count;
        options.music = false;
        options.crinkled = false;
        options.orientation = 0;
        options.analysis_size = 1200;
        const auto document = openDocument(path, options);
        require(document.pages.size() == 2, "pipeline discarded a detected spread");
        const auto &left = document.pages[0];
        require(left.model.diagnostics.value("mode", "") == "passthrough" &&
                    left.model.diagnostics.value("reason", "") ==
                        "insufficient_foreground_geometry",
                "pipeline did not preserve the unsupported leaf without perspective");
        require(!left.evidence, "a pass-through leaf acquired fabricated document evidence");
        require(left.model.music_bounds[2] > left.model.music_bounds[0] &&
                    left.model.music_bounds[3] > left.model.music_bounds[1],
                "fallback reference is degenerate");
        require(document.pages[1].model.diagnostics.value("mode", "") != "passthrough",
                "supported sibling was passed through unnecessarily");
        for (std::size_t page = 0; page < document.pages.size(); ++page) {
            RenderOptions render;
            render.width = 400;
            const auto reference = planCanvas(document, page, render);
            for (double height : {.8, 1., 1.2}) {
                render.height = height;
                const auto scaled = planCanvas(document, page, render);
                require(scaled.ppu == reference.ppu && scaled.yppu == reference.yppu * height,
                        "manual height was not applied at final output scale");
            }
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        const auto folder = argc > 1 ? std::filesystem::path(argv[1])
                                     : std::filesystem::current_path() / "document-support";
        std::filesystem::create_directories(folder);
        checkAlignedTextBand();
        checkRegionFallback();
        checkUnstableLeaf();
        checkSmallPrint();
        checkMarginNotes();
        checkRaggedMargins();
        checkNonMusicFlatness();
        checkCurvedPaper();
        checkLongLens();
        checkGutterCurl();
        checkLongLineCurl();
        checkThinStrips(folder);
        checkPipeline(folder);
        std::cout << "Document region support checks passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
